// moex/tools/ling3/ling3_stream_convert.cu - Single-pass streaming FP8 -> FP8-calibrated imatrix ->
// IQ2_M split GGUF converter for Ling-3.2-flash (architecture bailingmoe3 + NextN MTP).
//
// Provenance: tensor naming, metadata keys, kv_b -> (attn_k_b, attn_v_b) split, and A_log -> exp(A_log)
// follow llama.cpp's bailingmoe3 GGUF conversion (MIT); the FP8 calibration forward pass follows
// inclusionAI/Ling-3.2-flash's modeling_bailing_moe_v3_vl.py (Apache-2.0; see THIRD_PARTY_NOTICES.md).
//
// Runs as a stateful worker driven on stdin by moex/tools/ling3/stream_pipeline.py so only 1-2 FP8 shards
// need to be on disk at any time:
//   INIT                  : embed calibration tokens into X[N_tok, 4096], write token_embd.weight (Q8_0)
//   RESUME <last_il>      : restore hidden_state.bin (verified against its embedded layer header), imatrix, and hashes
//   LAYER <il>            : exact GPU FP8 calibration forward pass + FP64 imatrix + multi-thread ggml_quantize_chunk
//                           + direct-offset 4096-aligned pwrite into output GGUF shard(s)
//   CLOSE_SHARD <name>    : close FD and drop cached header so the driver can unlink the FP8 shard immediately
//   HEAD                  : write output_norm.weight (F32) + output.weight (Q8_0) + compute FP8 calibration PPL
//   FINALIZE              : fsync, rename .partial -> .gguf (skipping already-renamed shards on restart), verify via strata::GgufModel
//   QUIT                  : exit 0
#include "ggml.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/x/bailingmoe3_kernels.hpp"
#include "strata/x/hy4_kernels.hpp"
#include "strata/x/json_lite.hpp"
#include "strata/x/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace js = strata::json;
namespace sx = strata::x;

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "ling3_stream_convert: FATAL: %s\n", msg.c_str());
    std::fflush(stderr);
    std::exit(1);
}

#define CUDA_CHECK(call)                                                                                           \
    do {                                                                                                           \
        cudaError_t _e = (call);                                                                                   \
        if (_e != cudaSuccess)                                                                                     \
            die(std::string(#call) + " failed: " + cudaGetErrorString(_e));                                        \
    } while (0)

#define CUBLAS_CHECK(call)                                                                                         \
    do {                                                                                                           \
        cublasStatus_t _s = (call);                                                                                \
        if (_s != CUBLAS_STATUS_SUCCESS)                                                                           \
            die(std::string(#call) + " failed: cublas status " + std::to_string((int) _s));                        \
    } while (0)

constexpr uint64_t kAlign = 4096;

// Fixed Ling-3.2-flash / BailingMoE3 text backbone geometry
constexpr int64_t kN = 4096;
constexpr int64_t kVocab = 157184;
constexpr int64_t kDenseFF = 10240;
constexpr int64_t kMoeFF = 1280;
constexpr int64_t kShFF = 1280;
constexpr int64_t kE = 512;
constexpr int64_t kUsed = 8;
constexpr int64_t kNGroup = 8;
constexpr int64_t kTopKGroup = 4;
constexpr int64_t kH = 64;
constexpr int64_t kD = 128;
constexpr int64_t kDin = kH * kD;   // 8192
constexpr int64_t kDConv = 4;
constexpr int64_t kLq = 1536;
constexpr int64_t kLkv = 512;
constexpr int64_t kDn = 128;
constexpr int64_t kDr = 64;
constexpr int64_t kDk = kDn + kDr;   // 192
constexpr int64_t kDv = 128;
constexpr int64_t kRow = kLkv + kDr; // 576
constexpr int64_t kFirstDense = 4;
constexpr float kEps = 1e-6f;
constexpr float kRopeBase = 6000000.0f;
constexpr float kKdaLb = -5.0f;
constexpr float kScaleExp = 2.5f;

inline bool is_full_attn(int il) {
    return il >= 72 || (il + 1) % 8 == 0;
}

inline float clamp_exp_of(int il) {
    return (il >= 64 && il < 72) ? 10.0f : 0.0f;
}

inline float clamp_sh_of(int il) {
    return (il >= 64 && il < 72) ? 10.0f : 0.0f;
}

// IQ2_M mixed-precision expert recipe (matching Ling-3.1-flash IQ2_M per-layer quant layout for 72 trunk + blk.72 MTP)
inline void expert_types_of(int il, ggml_type& tg, ggml_type& tu, ggml_type& td) {
    if (il == 72) {
        tg = tu = td = GGML_TYPE_Q4_0;
    } else if (il >= 4 && il <= 17) {
        tg = GGML_TYPE_IQ2_S;
        tu = GGML_TYPE_IQ4_XS;
        td = GGML_TYPE_IQ3_S;
    } else if (il == 54 || il == 55 || il == 56 || il == 57 || il == 63) {
        tg = GGML_TYPE_IQ2_S;
        tu = GGML_TYPE_IQ2_S;
        td = GGML_TYPE_IQ3_S;
    } else if (il == 71) {
        tg = tu = td = GGML_TYPE_IQ4_XS;
    } else {
        tg = tu = td = GGML_TYPE_IQ2_S;
    }
}

uint64_t row_bytes(ggml_type t, int64_t n) { return (uint64_t) ggml_row_size(t, n); }

uint64_t fnv1a(const uint8_t* p, uint64_t n, uint64_t h = 1469598103934665603ull) {
    for (uint64_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

void pread_all(int fd, void* dst, uint64_t n, uint64_t off) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    while (n) {
        const ssize_t r = ::pread(fd, d, (size_t) std::min<uint64_t>(n, 1u << 30), (off_t) off);
        if (r <= 0) die("short pread at offset " + std::to_string(off));
        d += r;
        off += (uint64_t) r;
        n -= (uint64_t) r;
    }
}

void pwrite_all(int fd, const void* src, uint64_t n, uint64_t off) {
    const uint8_t* s = static_cast<const uint8_t*>(src);
    while (n) {
        const ssize_t w = ::pwrite(fd, s, (size_t) std::min<uint64_t>(n, 1u << 30), (off_t) off);
        if (w <= 0) die("short pwrite at offset " + std::to_string(off));
        s += w;
        off += (uint64_t) w;
        n -= (uint64_t) w;
    }
}

// ------------------------------------------------------------------ FP8 E4M3FN lookup + GPU kernels

float g_e4m3[256];
__constant__ float c_e4m3[256];

void init_e4m3() {
    for (int c = 0; c < 256; ++c) {
        const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
        float v;
        if (e == 15 && m == 7) v = NAN;
        else if (e == 0) v = std::ldexp((float) m, -9);
        else v = std::ldexp(1.0f + m / 8.0f, e - 7);
        g_e4m3[c] = s ? -v : v;
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_e4m3, g_e4m3, sizeof(g_e4m3)));
}

__global__ void k_dequant_fp8_128x128(const uint8_t* __restrict__ raw, const float* __restrict__ scale,
                                      float* __restrict__ out, int64_t rows, int64_t cols, int64_t bc) {
    const int64_t total = rows * cols;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = idx / cols;
        const int64_t c = idx - r * cols;
        out[idx] = c_e4m3[raw[idx]] * scale[(r >> 7) * bc + (c >> 7)];
    }
}

__global__ void k_dequant_bf16_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const uint32_t u = (uint32_t) src[i] << 16;
        dst[i] = __uint_as_float(u);
    }
}

__global__ void k_permute_abc_f32(const float* __restrict__ src, float* __restrict__ dst, int A, int B, int C) {
    const int64_t total = (int64_t) A * B * C;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (idx % C);
        const int64_t ab = idx / C;
        const int b = (int) (ab % B);
        const int a = (int) (ab / B);
        dst[((int64_t) b * A + a) * C + c] = src[idx];
    }
}

__global__ void k_sum_sq_cols_f64(const float* __restrict__ x, double* __restrict__ dst, int M, int K) {
    const int k = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    double acc = 0.0;
    for (int r = 0; r < M; ++r) {
        const double v = (double) x[(int64_t) r * K + k];
        acc += v * v;
    }
    dst[k] += acc;
}

// ------------------------------------------------------------------ Lazy Streaming Safetensors Reader

enum class StType : uint8_t { F32, BF16, F16, F8_E4M3, Unknown };

StType parse_st_type(const std::string& s) {
    if (s == "F32") return StType::F32;
    if (s == "BF16") return StType::BF16;
    if (s == "F16") return StType::F16;
    if (s == "F8_E4M3") return StType::F8_E4M3;
    return StType::Unknown;
}

struct StTensor {
    std::string shard;
    StType dtype = StType::Unknown;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    int64_t numel() const {
        int64_t p = 1;
        for (int64_t d : shape) p *= d;
        return p;
    }
};

struct OpenShard {
    int fd = -1;
    std::unordered_map<std::string, StTensor> tensors;
};

class StreamSafetensors {
public:
    void open_index(const std::string& dir) {
        dir_ = dir;
        std::string txt;
        {
            const std::string p = dir + "/model.safetensors.index.json";
            FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) die(p + ": cannot open");
            char buf[65536];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, n);
            std::fclose(f);
        }
        js::Value root;
        std::string err;
        if (!js::parse(txt.data(), txt.size(), root, err)) die("index.json: " + err);
        const js::Value* wm = root.find("weight_map");
        if (!wm || !wm->is_obj()) die("index.json: missing weight_map");
        for (const auto& kv : wm->obj) {
            if (kv.second.is_str()) weight_map_[kv.first] = kv.second.str;
        }
    }

    void ensure_shard(const std::string& shard) {
        std::lock_guard<std::mutex> lk(mu_);
        if (open_.count(shard)) return;
        const std::string path = dir_ + "/" + shard;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) die(path + ": cannot open shard");
        uint64_t hlen = 0;
        pread_all(fd, &hlen, 8, 0);
        if (hlen == 0 || hlen > (256ull << 20)) die(path + ": invalid safetensors header length");
        std::string hjson((size_t) hlen, '\0');
        pread_all(fd, &hjson[0], hlen, 8);
        js::Value hdr;
        std::string err;
        if (!js::parse(hjson.data(), hjson.size(), hdr, err)) die(path + " header: " + err);
        if (!hdr.is_obj()) die(path + ": header is not JSON object");
        const uint64_t data_base = 8 + hlen;
        OpenShard os;
        os.fd = fd;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            const js::Value& v = kv.second;
            const js::Value* dt = v.find("dtype");
            const js::Value* sh = v.find("shape");
            const js::Value* of = v.find("data_offsets");
            if (!dt || !sh || !of || of->arr.size() != 2) continue;
            StTensor t;
            t.shard = shard;
            t.dtype = parse_st_type(dt->str);
            for (const js::Value& d : sh->arr) t.shape.push_back(d.i);
            const uint64_t a = (uint64_t) of->arr[0].i;
            const uint64_t b = (uint64_t) of->arr[1].i;
            t.offset = data_base + a;
            t.nbytes = b - a;
            os.tensors.emplace(kv.first, std::move(t));
        }
        open_.emplace(shard, std::move(os));
    }

    void close_shard(const std::string& shard) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = open_.find(shard);
        if (it == open_.end()) return;
        if (it->second.fd >= 0) {
            ::posix_fadvise(it->second.fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(it->second.fd);
        }
        open_.erase(it);
    }

    void close_all() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : open_) {
            if (kv.second.fd >= 0) ::close(kv.second.fd);
        }
        open_.clear();
    }

    // Thread-safe lookup after ensure_shard has been called for required shards
    const StTensor& find_tensor(const std::string& name, int& fd_out) {
        auto wit = weight_map_.find(name);
        if (wit == weight_map_.end()) die("weight_map missing tensor: " + name);
        ensure_shard(wit->second);
        std::lock_guard<std::mutex> lk(mu_);
        const OpenShard& os = open_.at(wit->second);
        auto tit = os.tensors.find(name);
        if (tit == os.tensors.end()) die("shard " + wit->second + " missing tensor: " + name);
        fd_out = os.fd;
        return tit->second;
    }

    void read_raw(const std::string& name, StTensor& meta_out, std::vector<uint8_t>& buf) {
        int fd = -1;
        meta_out = find_tensor(name, fd);
        buf.resize((size_t) meta_out.nbytes);
        pread_all(fd, buf.data(), meta_out.nbytes, meta_out.offset);
    }

    // Dequantize any 1D/2D/3D tensor into contiguous F32 (handles F8_E4M3 + 128x128 _scale_inv, BF16, F16, F32).
    std::vector<float> read_f32(const std::string& name, std::vector<int64_t>* shape_out = nullptr) {
        StTensor t;
        std::vector<uint8_t> raw;
        read_raw(name, t, raw);
        if (shape_out) *shape_out = t.shape;
        const int64_t n = t.numel();
        std::vector<float> out((size_t) n);
        if (t.dtype == StType::F8_E4M3) {
            if (t.shape.size() != 2) die(name + ": F8_E4M3 tensor must be 2D");
            const int64_t rows = t.shape[0], cols = t.shape[1];
            const int64_t br = (rows + 127) / 128, bc = (cols + 127) / 128;
            StTensor s;
            std::vector<uint8_t> sraw;
            read_raw(name + "_scale_inv", s, sraw);
            if (s.dtype != StType::F32 || s.shape.size() != 2 || s.shape[0] != br || s.shape[1] != bc)
                die(name + "_scale_inv: unexpected shape/dtype");
            const float* sc = reinterpret_cast<const float*>(sraw.data());
            for (int64_t r = 0; r < rows; ++r) {
                const float* sr = sc + (r >> 7) * bc;
                const uint8_t* rr = raw.data() + r * cols;
                float* dr = out.data() + r * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    dr[c] = g_e4m3[rr[c]] * sr[c >> 7];
                }
            }
        } else if (t.dtype == StType::BF16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t u = (uint32_t) p[i] << 16;
                std::memcpy(&out[(size_t) i], &u, 4);
            }
        } else if (t.dtype == StType::F16) {
            const ggml_fp16_t* p = reinterpret_cast<const ggml_fp16_t*>(raw.data());
            for (int64_t i = 0; i < n; ++i) out[(size_t) i] = ggml_fp16_to_fp32(p[i]);
        } else if (t.dtype == StType::F32) {
            std::memcpy(out.data(), raw.data(), (size_t) n * 4);
        } else {
            die(name + ": unsupported safetensors dtype");
        }
        // Quick NaN/Inf check
        for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(out[(size_t) i]))
                die(name + ": non-finite value at index " + std::to_string(i));
        }
        return out;
    }

private:
    std::string dir_;
    std::unordered_map<std::string, std::string> weight_map_;
    std::mutex mu_;
    std::unordered_map<std::string, OpenShard> open_;
};

// ------------------------------------------------------------------ Split GGUF Planner & Direct-Offset Writer

template <class T> void put_le(std::vector<uint8_t>& b, T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof v);
}

void put_gguf_str(std::vector<uint8_t>& b, const std::string& s) {
    put_le<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

enum : uint32_t { kGgufU16 = 2, kGgufU32 = 4, kGgufI32 = 5, kGgufStr = 8 };

struct OutTensor {
    std::string name;
    ggml_type type = GGML_TYPE_F32;
    std::vector<int64_t> ne;   // ggml order (ne[0] fastest)
    uint64_t nbytes = 0;
    int file = 0;
    uint64_t off = 0;          // relative to shard's data_offset
    uint64_t hash = 0;
    bool written = false;
};

struct GgufSplitWriter {
    std::string prefix;
    std::vector<OutTensor> plan;
    std::unordered_map<std::string, size_t> by_name;
    std::vector<std::vector<size_t>> file_tensors;
    std::vector<uint64_t> header_sizes;
    std::vector<uint64_t> data_sizes;
    std::vector<int> fds;
    std::vector<uint8_t> meta_raw;   // raw serialized KV entries (without leading u32 count)
    uint32_t meta_count = 0;
    std::mutex write_mu;

    void load_meta_kvs(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) die(path + ": cannot open meta_kvs.bin");
        if (std::fread(&meta_count, 4, 1, f) != 1) die(path + ": truncated header");
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0)
            meta_raw.insert(meta_raw.end(), buf, buf + n);
        std::fclose(f);
    }

    void add(const std::string& name, ggml_type type, std::vector<int64_t> ne) {
        OutTensor t;
        t.name = name;
        t.type = type;
        t.ne = std::move(ne);
        t.nbytes = row_bytes(type, t.ne[0]);
        for (size_t d = 1; d < t.ne.size(); ++d) t.nbytes *= (uint64_t) t.ne[d];
        by_name[t.name] = plan.size();
        plan.push_back(std::move(t));
    }

    void build_plan(int n_trunk, bool include_mtp, double split_gb) {
        add("token_embd.weight", GGML_TYPE_Q8_0, {kN, kVocab});
        for (int il = 0; il < n_trunk; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            add(b + "attn_norm.weight", GGML_TYPE_F32, {kN});
            add(b + "ffn_norm.weight", GGML_TYPE_F32, {kN});
            if (!is_full_attn(il)) {
                add(b + "attn_q.weight", GGML_TYPE_Q8_0, {kN, kDin});
                add(b + "attn_k.weight", GGML_TYPE_Q8_0, {kN, kDin});
                add(b + "attn_v.weight", GGML_TYPE_Q8_0, {kN, kDin});
                add(b + "attn_output.weight", GGML_TYPE_Q8_0, {kDin, kN});
                add(b + "ssm_conv1d_q.weight", GGML_TYPE_F32, {kDConv, 1, kDin});
                add(b + "ssm_conv1d_k.weight", GGML_TYPE_F32, {kDConv, 1, kDin});
                add(b + "ssm_conv1d_v.weight", GGML_TYPE_F32, {kDConv, 1, kDin});
                add(b + "ssm_f_a.weight", GGML_TYPE_Q8_0, {kN, kDin});
                add(b + "ssm_g_a.weight", GGML_TYPE_Q8_0, {kN, kDin});
                add(b + "ssm_beta.weight", GGML_TYPE_F32, {kN, kH});
                add(b + "ssm_a", GGML_TYPE_F32, {1, kH});
                add(b + "ssm_dt.bias", GGML_TYPE_F32, {kDin});
                add(b + "ssm_norm.weight", GGML_TYPE_F32, {kD});
            } else {
                add(b + "attn_q_a.weight", GGML_TYPE_Q8_0, {kN, kLq});
                add(b + "attn_q_a_norm.weight", GGML_TYPE_F32, {kLq});
                add(b + "attn_q_b.weight", GGML_TYPE_Q8_0, {kLq, kH * kDk});
                add(b + "attn_kv_a_mqa.weight", GGML_TYPE_Q8_0, {kN, kRow});
                add(b + "attn_kv_a_norm.weight", GGML_TYPE_F32, {kLkv});
                add(b + "attn_k_b.weight", GGML_TYPE_Q8_0, {kDn, kLkv, kH});
                add(b + "attn_v_b.weight", GGML_TYPE_Q8_0, {kLkv, kDv, kH});
                add(b + "attn_gate.weight", GGML_TYPE_F32, {kN, kH});
                add(b + "attn_output.weight", GGML_TYPE_Q8_0, {kH * kDv, kN});
            }
            if (il < kFirstDense) {
                add(b + "ffn_gate.weight", GGML_TYPE_Q8_0, {kN, kDenseFF});
                add(b + "ffn_up.weight", GGML_TYPE_Q8_0, {kN, kDenseFF});
                add(b + "ffn_down.weight", GGML_TYPE_Q8_0, {kDenseFF, kN});
            } else {
                add(b + "ffn_gate_inp.weight", GGML_TYPE_F32, {kN, kE});
                add(b + "exp_probs_b.bias", GGML_TYPE_F32, {kE});
                add(b + "ffn_gate_shexp.weight", GGML_TYPE_Q8_0, {kN, kShFF});
                add(b + "ffn_up_shexp.weight", GGML_TYPE_Q8_0, {kN, kShFF});
                add(b + "ffn_down_shexp.weight", GGML_TYPE_Q8_0, {kShFF, kN});
                ggml_type tg, tu, td;
                expert_types_of(il, tg, tu, td);
                add(b + "ffn_gate_exps.weight", tg, {kN, kMoeFF, kE});
                add(b + "ffn_up_exps.weight", tu, {kN, kMoeFF, kE});
                add(b + "ffn_down_exps.weight", td, {kMoeFF, kN, kE});
            }
        }
        add("output_norm.weight", GGML_TYPE_F32, {kN});
        add("output.weight", GGML_TYPE_Q8_0, {kN, kVocab});
        if (include_mtp) {
            const std::string b = "blk." + std::to_string(n_trunk) + ".";
            add(b + "attn_norm.weight", GGML_TYPE_F32, {kN});
            add(b + "ffn_norm.weight", GGML_TYPE_F32, {kN});
            add(b + "nextn.eh_proj.weight", GGML_TYPE_Q4_0, {2 * kN, kN});
            add(b + "nextn.enorm.weight", GGML_TYPE_F32, {kN});
            add(b + "nextn.hnorm.weight", GGML_TYPE_F32, {kN});
            add(b + "layer_output_norm.weight", GGML_TYPE_F32, {kN});
            add(b + "attn_q_a.weight", GGML_TYPE_Q4_0, {kN, kLq});
            add(b + "attn_q_a_norm.weight", GGML_TYPE_F32, {kLq});
            add(b + "attn_q_b.weight", GGML_TYPE_Q4_0, {kLq, kH * kDk});
            add(b + "attn_kv_a_mqa.weight", GGML_TYPE_Q4_0, {kN, kRow});
            add(b + "attn_kv_a_norm.weight", GGML_TYPE_F32, {kLkv});
            add(b + "attn_k_b.weight", GGML_TYPE_Q4_0, {kDn, kLkv, kH});
            add(b + "attn_v_b.weight", GGML_TYPE_Q4_0, {kLkv, kDv, kH});
            add(b + "attn_gate.weight", GGML_TYPE_Q4_0, {kN, kH});
            add(b + "attn_output.weight", GGML_TYPE_Q4_0, {kH * kDv, kN});
            add(b + "ffn_gate_inp.weight", GGML_TYPE_F32, {kN, kE});
            add(b + "exp_probs_b.bias", GGML_TYPE_F32, {kE});
            add(b + "ffn_gate_shexp.weight", GGML_TYPE_Q4_0, {kN, kShFF});
            add(b + "ffn_up_shexp.weight", GGML_TYPE_Q4_0, {kN, kShFF});
            add(b + "ffn_down_shexp.weight", GGML_TYPE_Q4_0, {kShFF, kN});
            add(b + "ffn_gate_exps.weight", GGML_TYPE_Q4_0, {kN, kMoeFF, kE});
            add(b + "ffn_up_exps.weight", GGML_TYPE_Q4_0, {kN, kMoeFF, kE});
            add(b + "ffn_down_exps.weight", GGML_TYPE_Q4_0, {kMoeFF, kN, kE});
        }

        // Partition into split shards <= split_gb, 4096-aligned offsets
        const uint64_t cap = (uint64_t) (split_gb * 1e9);
        file_tensors.assign(1, {});
        uint64_t used = 0;
        for (size_t i = 0; i < plan.size(); ++i) {
            const uint64_t sz = (plan[i].nbytes + kAlign - 1) / kAlign * kAlign;
            if (used > 0 && used + sz > cap) {
                file_tensors.emplace_back();
                used = 0;
            }
            plan[i].file = (int) file_tensors.size() - 1;
            plan[i].off = used;
            used += sz;
            file_tensors.back().push_back(i);
        }
        const size_t K = file_tensors.size();
        header_sizes.assign(K, 0);
        data_sizes.assign(K, 0);
        fds.assign(K, -1);
        for (size_t k = 0; k < K; ++k) {
            const auto& h = build_header((int) k);
            header_sizes[k] = h.size();
            if (!file_tensors[k].empty()) {
                const OutTensor& last = plan[file_tensors[k].back()];
                data_sizes[k] = last.off + last.nbytes;
            }
        }
    }

    std::string final_path(int k) const {
        const int K = (int) file_tensors.size();
        if (K == 1) return prefix + ".gguf";
        char buf[64];
        std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", k + 1, K);
        return prefix + buf;
    }

    std::string partial_path(int k) const { return final_path(k) + ".partial"; }

    std::vector<uint8_t> build_header(int k) const {
        const int K = (int) file_tensors.size();
        std::vector<uint8_t> h;
        put_le<uint32_t>(h, 0x46554747u);   // "GGUF"
        put_le<uint32_t>(h, 3);
        put_le<uint64_t>(h, file_tensors[(size_t) k].size());

        std::vector<uint8_t> extra_kv;
        uint32_t extra_cnt = 0;
        auto add_u32 = [&](const std::string& key, uint32_t v) {
            put_gguf_str(extra_kv, key);
            put_le<uint32_t>(extra_kv, kGgufU32);
            put_le<uint32_t>(extra_kv, v);
            ++extra_cnt;
        };
        auto add_u16 = [&](const std::string& key, uint16_t v) {
            put_gguf_str(extra_kv, key);
            put_le<uint32_t>(extra_kv, kGgufU16);
            put_le<uint16_t>(extra_kv, v);
            ++extra_cnt;
        };
        auto add_i32 = [&](const std::string& key, int32_t v) {
            put_gguf_str(extra_kv, key);
            put_le<uint32_t>(extra_kv, kGgufI32);
            put_le<int32_t>(extra_kv, v);
            ++extra_cnt;
        };
        if (k > 0) add_u32("general.alignment", (uint32_t) kAlign);
        if (K > 1) {
            add_u16("split.no", (uint16_t) k);
            add_u16("split.count", (uint16_t) K);
            add_i32("split.tensors.count", (int32_t) plan.size());
        }

        const uint64_t total_kv = (k == 0 ? (uint64_t) meta_count : 0ull) + extra_cnt;
        put_le<uint64_t>(h, total_kv);
        if (k == 0) h.insert(h.end(), meta_raw.begin(), meta_raw.end());
        h.insert(h.end(), extra_kv.begin(), extra_kv.end());

        for (size_t idx : file_tensors[(size_t) k]) {
            const OutTensor& t = plan[idx];
            put_gguf_str(h, t.name);
            put_le<uint32_t>(h, (uint32_t) t.ne.size());
            for (int64_t d : t.ne) put_le<uint64_t>(h, (uint64_t) d);
            put_le<uint32_t>(h, (uint32_t) t.type);
            put_le<uint64_t>(h, t.off);
        }
        while (h.size() % kAlign) h.push_back(0);
        return h;
    }

    int ensure_shard_open(int k) {
        if (fds[(size_t) k] >= 0) return fds[(size_t) k];
        const std::string p = partial_path(k);
        // Open O_RDWR | O_CREAT (do NOT truncate on resume!)
        const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) die(p + ": cannot open/create output shard");
        // Write deterministic header at offset 0 (idempotent across resumes)
        const auto h = build_header(k);
        pwrite_all(fd, h.data(), h.size(), 0);
        fds[(size_t) k] = fd;
        return fd;
    }

    void write_tensor(const std::string& name, const uint8_t* data, uint64_t nbytes, const std::string& hash_log_path) {
        auto it = by_name.find(name);
        if (it == by_name.end()) die("write_tensor: unknown tensor " + name);
        OutTensor& t = plan[it->second];
        if (t.nbytes != nbytes)
            die("write_tensor(" + name + "): size mismatch " + std::to_string(nbytes) + " vs " + std::to_string(t.nbytes));
        const uint64_t h = fnv1a(data, nbytes);
        std::lock_guard<std::mutex> lk(write_mu);
        const int fd = ensure_shard_open(t.file);
        const uint64_t foff = header_sizes[(size_t) t.file] + t.off;
        pwrite_all(fd, data, nbytes, foff);
        ::posix_fadvise(fd, (off_t) foff, (off_t) nbytes, POSIX_FADV_DONTNEED);
        t.hash = h;
        t.written = true;
        if (!hash_log_path.empty()) {
            FILE* hf = std::fopen(hash_log_path.c_str(), "a");
            if (!hf) die(hash_log_path + ": cannot append");
            std::fprintf(hf, "%s\t%016llx\n", name.c_str(), (unsigned long long) h);
            std::fclose(hf);
        }
    }

    void load_hashes(const std::string& hash_log_path) {
        FILE* hf = std::fopen(hash_log_path.c_str(), "r");
        if (!hf) return;
        char name_buf[256];
        unsigned long long h = 0;
        while (std::fscanf(hf, "%255s\t%llx\n", name_buf, &h) == 2) {
            auto it = by_name.find(name_buf);
            if (it != by_name.end()) {
                plan[it->second].hash = (uint64_t) h;
                plan[it->second].written = true;
            }
        }
        std::fclose(hf);
    }

    bool has_written(const std::string& name) const {
        auto it = by_name.find(name);
        return it != by_name.end() && plan[it->second].written;
    }

    void finalize_and_verify() {
        const size_t K = file_tensors.size();
        for (const OutTensor& t : plan) {
            if (!t.written) die("finalize: tensor was never written: " + t.name);
        }
        for (size_t k = 0; k < K; ++k) {
            const uint64_t target_sz = header_sizes[k] + data_sizes[k];
            const std::string ppath = partial_path((int) k);
            const std::string fpath = final_path((int) k);
            struct stat pst {}, fst {};
            const bool has_partial = (::stat(ppath.c_str(), &pst) == 0);
            const bool has_final = (::stat(fpath.c_str(), &fst) == 0);
            if (has_partial) {
                // Open existing .partial without O_CREAT so we can never fabricate a zero-filled shard
                int fd = fds[k];
                if (fd < 0) {
                    fd = ::open(ppath.c_str(), O_RDWR | O_CLOEXEC);
                    if (fd < 0) die(ppath + ": cannot open partial shard for finalize");
                    const auto h = build_header((int) k);
                    pwrite_all(fd, h.data(), h.size(), 0);
                }
                if (::ftruncate(fd, (off_t) target_sz) != 0) die(ppath + ": ftruncate failed");
                if (::fsync(fd) != 0 || ::close(fd) != 0) die(ppath + ": fsync/close failed");
                fds[k] = -1;
                if (std::rename(ppath.c_str(), fpath.c_str()) != 0)
                    die(fpath + ": rename failed");
            } else if (has_final && (uint64_t) fst.st_size == target_sz) {
                // Prior FINALIZE already renamed this shard before an interrupted verify; never overwrite it
                if (fds[k] >= 0) {
                    ::close(fds[k]);
                    fds[k] = -1;
                }
            } else {
                die("finalize: missing partial shard " + ppath + " and no valid final shard " + fpath);
            }
        }
        // Re-read and verify every single tensor through strata::GgufModel
        std::fprintf(stderr, "ling3_stream_convert: verifying %zu shard(s), %zu tensors via strata::GgufModel...\n",
                     K, plan.size());
        strata::GgufModel gm = strata::GgufModel::open(final_path(0));
        if (gm.size() != K)
            die("verify: GgufModel opened " + std::to_string(gm.size()) + " shards, expected " + std::to_string(K));
        int bad = 0;
        for (const OutTensor& t : plan) {
            size_t sh = 0;
            const strata::TensorInfo* ti = gm.find(t.name, &sh);
            if (!ti || (int) sh != t.file || ti->type != (uint32_t) t.type ||
                strata::tensor_payload_bytes(*ti) != t.nbytes || !gm.in_bounds(*ti, sh)) {
                std::fprintf(stderr, "  VERIFY MISMATCH (header/bounds): %s\n", t.name.c_str());
                ++bad;
                continue;
            }
            const uint8_t* ptr = gm.shard(sh).tensor_data(*ti);
            const uint64_t got = fnv1a(ptr, t.nbytes);
            if (got != t.hash) {
                std::fprintf(stderr, "  VERIFY MISMATCH (hash): %s got=%016llx want=%016llx\n",
                             t.name.c_str(), (unsigned long long) got, (unsigned long long) t.hash);
                ++bad;
            }
        }
        if (bad) die("verify failed on " + std::to_string(bad) + " tensors");
        std::fprintf(stderr, "ling3_stream_convert: VERIFIED ALL %zu TENSORS (100%% hash match, 4096-aligned)\n",
                     plan.size());
    }
};

// ------------------------------------------------------------------ CPU Multithreaded Quantize Helper

void quantize_2d_mt(ggml_type type, const float* src, uint8_t* dst, int64_t rows, int64_t cols,
                    const float* imw, int threads) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) (rows * cols) * sizeof(float));
        return;
    }
    const uint64_t rb = row_bytes(type, cols);
    const int nth = std::max(1, std::min<int>(threads, (int) rows));
    if (nth == 1) {
        const size_t got = ggml_quantize_chunk(type, src, dst, 0, rows, cols, imw);
        if (got != rb * (uint64_t) rows) die("ggml_quantize_chunk size mismatch");
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) nth);
    for (int wk = 0; wk < nth; ++wk) {
        th.emplace_back([=, &rb] {
            const int64_t r0 = rows * wk / nth;
            const int64_t r1 = rows * (wk + 1) / nth;
            if (r1 <= r0) return;
            const size_t got = ggml_quantize_chunk(type, src + r0 * cols, dst + (uint64_t) r0 * rb,
                                                   0, r1 - r0, cols, imw);
            if (got != rb * (uint64_t) (r1 - r0)) die("ggml_quantize_chunk MT size mismatch");
        });
    }
    for (auto& x : th) x.join();
}

// ------------------------------------------------------------------ GPU Workspace & Calibration Context

struct GpuBuf {
    void* ptr = nullptr;
    size_t cap = 0;
    void ensure(size_t bytes) {
        if (bytes <= cap) return;
        if (ptr) CUDA_CHECK(cudaFree(ptr));
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        cap = bytes;
    }
    template <class T> T* as() { return static_cast<T*>(ptr); }
    ~GpuBuf() {
        if (ptr) cudaFree(ptr);
    }
};

struct CalibGpu {
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    // Sequence buffers (L tokens)
    GpuBuf d_x, d_cur, d_out;
    // KDA scratch
    GpuBuf d_pq, d_pk, d_pv, d_cq, d_ck, d_cv, d_g, d_g2, d_beta, d_o, d_y;
    GpuBuf d_S, d_conv;
    // MLA scratch
    GpuBuf d_qr, d_q, d_hkv, d_hgate, d_kv_cache, d_q_hm, d_hqf, d_qabs_hm, d_ctx, d_ctx_hm, d_o2_hm, d_o2;
    // FFN / MoE scratch
    GpuBuf d_ffn_g, d_ffn_u, d_logits, d_ids, d_wts;
    // Expert batching scratch (capped at kExpMB tokens/slice)
    static constexpr int kExpMB = 2048;
    GpuBuf d_xe, d_eg, d_eu, d_eh, d_ey;
    GpuBuf d_imx_gu, d_imx_dn;
    // GPU FP8 dequant scratch (reused per weight)
    GpuBuf d_raw, d_sc;
    // Reusable dense weight slots on GPU
    GpuBuf w_attn_norm, w_ffn_norm;
    GpuBuf w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12;
    GpuBuf w_eg, w_eu, w_ed;

    // Pinned host staging for fast expert gather/scatter
    float* h_xe = nullptr;
    float* h_ey = nullptr;

    void init(int gpu_id, int L) {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        // Exact FP32 math for numerical precision
        CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_PEDANTIC_MATH));

        d_x.ensure((size_t) L * kN * 4);
        d_cur.ensure((size_t) L * kN * 4);
        d_out.ensure((size_t) L * kN * 4);

        d_pq.ensure((size_t) L * kDin * 4);
        d_pk.ensure((size_t) L * kDin * 4);
        d_pv.ensure((size_t) L * kDin * 4);
        d_cq.ensure((size_t) L * kDin * 4);
        d_ck.ensure((size_t) L * kDin * 4);
        d_cv.ensure((size_t) L * kDin * 4);
        d_g.ensure((size_t) L * kDin * 4);
        d_g2.ensure((size_t) L * kDin * 4);
        d_beta.ensure((size_t) L * kH * 4);
        d_o.ensure((size_t) L * kDin * 4);
        d_y.ensure((size_t) L * kDin * 4);
        d_S.ensure((size_t) kD * kDin * 4);
        d_conv.ensure((size_t) 3 * kDin * (kDConv - 1) * 4);

        d_qr.ensure((size_t) L * kLq * 4);
        d_q.ensure((size_t) L * kH * kDk * 4);
        d_hkv.ensure((size_t) L * kRow * 4);
        d_hgate.ensure((size_t) L * kH * 4);
        d_kv_cache.ensure((size_t) L * kRow * 2);
        d_q_hm.ensure((size_t) kH * L * kDn * 4);
        d_hqf.ensure((size_t) L * kH * kRow * 4);
        d_qabs_hm.ensure((size_t) kH * L * kLkv * 4);
        d_ctx.ensure((size_t) L * kH * kLkv * 4);
        d_ctx_hm.ensure((size_t) kH * L * kLkv * 4);
        d_o2_hm.ensure((size_t) kH * L * kDv * 4);
        d_o2.ensure((size_t) L * kH * kDv * 4);

        d_ffn_g.ensure((size_t) L * kDenseFF * 4);
        d_ffn_u.ensure((size_t) L * kDenseFF * 4);
        d_logits.ensure((size_t) L * kE * 4);
        d_ids.ensure((size_t) L * kUsed * sizeof(int32_t));
        d_wts.ensure((size_t) L * kUsed * sizeof(float));

        d_xe.ensure((size_t) kExpMB * kN * 4);
        d_eg.ensure((size_t) kExpMB * kMoeFF * 4);
        d_eu.ensure((size_t) kExpMB * kMoeFF * 4);
        d_eh.ensure((size_t) kExpMB * kMoeFF * 4);
        d_ey.ensure((size_t) kExpMB * kN * 4);
        d_imx_gu.ensure((size_t) kN * sizeof(double));
        d_imx_dn.ensure((size_t) kMoeFF * sizeof(double));

        CUDA_CHECK(cudaMallocHost(&h_xe, (size_t) kExpMB * kN * 4));
        CUDA_CHECK(cudaMallocHost(&h_ey, (size_t) kExpMB * kN * 4));
    }

    // Y[T, N] = X[T, K] @ W[N, K]^T
    void gemm(const float* X, const float* W, float* Y, int T, int N, int K) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 N, T, K, &alpha, W, K, X, K, &beta, Y, N));
    }

    // Upload raw safetensors weight and dequantize directly on GPU into F32 [rows, cols]
    void upload_weight_f32(StreamSafetensors& st, const std::string& name, GpuBuf& dst,
                           std::vector<uint8_t>& h_raw, std::vector<uint8_t>& h_sc) {
        StTensor t;
        st.read_raw(name, t, h_raw);
        const int64_t n = t.numel();
        dst.ensure((size_t) n * 4);
        if (t.dtype == StType::F8_E4M3) {
            if (t.shape.size() != 2) die(name + ": GPU FP8 upload expects 2D");
            const int64_t rows = t.shape[0], cols = t.shape[1];
            const int64_t br = (rows + 127) / 128, bc = (cols + 127) / 128;
            StTensor s;
            st.read_raw(name + "_scale_inv", s, h_sc);
            if (s.dtype != StType::F32 || s.shape.size() != 2 || s.shape[0] != br || s.shape[1] != bc)
                die(name + "_scale_inv: unexpected shape/dtype on GPU upload");
            d_raw.ensure(h_raw.size());
            d_sc.ensure(h_sc.size());
            CUDA_CHECK(cudaMemcpyAsync(d_raw.ptr, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_sc.ptr, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice, stream));
            const int blk = 256;
            const int grd = (int) std::min<int64_t>(4096, (n + blk - 1) / blk);
            k_dequant_fp8_128x128<<<grd, blk, 0, stream>>>(d_raw.as<uint8_t>(), d_sc.as<float>(),
                                                           dst.as<float>(), rows, cols, bc);
        } else if (t.dtype == StType::BF16) {
            d_raw.ensure(h_raw.size());
            CUDA_CHECK(cudaMemcpyAsync(d_raw.ptr, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice, stream));
            const int blk = 256;
            const int grd = (int) std::min<int64_t>(4096, (n + blk - 1) / blk);
            k_dequant_bf16_f32<<<grd, blk, 0, stream>>>(d_raw.as<uint16_t>(), dst.as<float>(), n);
        } else if (t.dtype == StType::F32) {
            CUDA_CHECK(cudaMemcpyAsync(dst.ptr, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice, stream));
        } else {
            // Fallback via CPU F32
            auto v = st.read_f32(name);
            CUDA_CHECK(cudaMemcpyAsync(dst.ptr, v.data(), v.size() * 4, cudaMemcpyHostToDevice, stream));
        }
    }

    void upload_vec(const std::vector<float>& v, GpuBuf& dst) {
        dst.ensure(v.size() * 4);
        CUDA_CHECK(cudaMemcpyAsync(dst.ptr, v.data(), v.size() * 4, cudaMemcpyHostToDevice, stream));
    }

    ~CalibGpu() {
        if (h_xe) cudaFreeHost(h_xe);
        if (h_ey) cudaFreeHost(h_ey);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }
};

// ------------------------------------------------------------------ ERN55IMX-compatible Imatrix storage

struct ImxStore {
    uint32_t n_layer = 72;
    uint32_t n_expert = (uint32_t) kE;
    uint32_t d_in = (uint32_t) kN;
    uint32_t d_ff = (uint32_t) kMoeFF;
    std::vector<double> gu;     // [n_layer * n_expert * d_in]
    std::vector<double> dn;     // [n_layer * n_expert * d_ff]
    std::vector<uint64_t> cnt;  // [n_layer * n_expert]

    void init(uint32_t nl) {
        n_layer = nl;
        const size_t ne = (size_t) n_layer * n_expert;
        gu.assign(ne * d_in, 0.0);
        dn.assign(ne * d_ff, 0.0);
        cnt.assign(ne, 0);
    }

    void save(const std::string& path) const {
        const std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) die(tmp + ": cannot write imatrix");
        const char mg[8] = {'E', 'R', 'N', '5', '5', 'I', 'M', 'X'};
        const uint32_t ver = 1;
        std::fwrite(mg, 1, 8, f);
        std::fwrite(&ver, 4, 1, f);
        std::fwrite(&n_layer, 4, 1, f);
        std::fwrite(&n_expert, 4, 1, f);
        std::fwrite(&d_in, 4, 1, f);
        std::fwrite(&d_ff, 4, 1, f);
        const size_t ne = (size_t) n_layer * n_expert;
        for (size_t i = 0; i < ne; ++i) {
            std::fwrite(&gu[i * d_in], 8, d_in, f);
            std::fwrite(&dn[i * d_ff], 8, d_ff, f);
            std::fwrite(&cnt[i], 8, 1, f);
        }
        std::fclose(f);
        if (std::rename(tmp.c_str(), path.c_str()) != 0) die(path + ": rename imatrix failed");
    }

    // Fast 5ms per-layer checkpoint update directly at layer il's exact file offset in ERN55IMX v1
    void save_layer(const std::string& path, uint32_t il) const {
        const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            save(path);
            return;
        }
        const uint64_t rec_bytes = ((uint64_t) d_in + (uint64_t) d_ff + 1ull) * 8ull;
        const uint64_t layer_off = 28ull + (uint64_t) il * (uint64_t) n_expert * rec_bytes;
        std::vector<uint8_t> buf((size_t) (n_expert * rec_bytes));
        uint8_t* p = buf.data();
        for (uint32_t e = 0; e < n_expert; ++e) {
            const size_t i = (size_t) il * n_expert + e;
            std::memcpy(p, &gu[i * d_in], (size_t) d_in * 8); p += (size_t) d_in * 8;
            std::memcpy(p, &dn[i * d_ff], (size_t) d_ff * 8); p += (size_t) d_ff * 8;
            std::memcpy(p, &cnt[i], 8);                       p += 8;
        }
        pwrite_all(fd, buf.data(), buf.size(), layer_off);
        ::close(fd);
    }

    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        char mg[8];
        uint32_t ver = 0, nl = 0, ne_ = 0, di = 0, df = 0;
        bool ok = std::fread(mg, 1, 8, f) == 8 && std::memcmp(mg, "ERN55IMX", 8) == 0 &&
                  std::fread(&ver, 4, 1, f) == 1 && ver == 1 &&
                  std::fread(&nl, 4, 1, f) == 1 && std::fread(&ne_, 4, 1, f) == 1 &&
                  std::fread(&di, 4, 1, f) == 1 && std::fread(&df, 4, 1, f) == 1 &&
                  nl == n_layer && ne_ == n_expert && di == d_in && df == d_ff;
        if (ok) {
            const size_t ne = (size_t) n_layer * n_expert;
            for (size_t i = 0; ok && i < ne; ++i) {
                ok = std::fread(&gu[i * d_in], 8, d_in, f) == d_in &&
                     std::fread(&dn[i * d_ff], 8, d_ff, f) == d_ff &&
                     std::fread(&cnt[i], 8, 1, f) == 1;
            }
        }
        std::fclose(f);
        return ok;
    }

    void write_expert_profile(const std::string& path) const {
        struct Entry { int il; int e; uint64_t c; };
        std::vector<Entry> all;
        uint64_t tot = 0;
        for (uint32_t il = (uint32_t) kFirstDense; il < n_layer; ++il) {
            for (uint32_t e = 0; e < n_expert; ++e) {
                const uint64_t c = cnt[(size_t) il * n_expert + e];
                tot += c;
                all.push_back({(int) il, (int) e, c});
            }
        }
        std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) {
            if (a.c != b.c) return a.c > b.c;
            if (a.il != b.il) return a.il < b.il;
            return a.e < b.e;
        });
        const std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "w");
        if (!f) die(tmp + ": cannot write expert profile");
        std::fprintf(f, "# strata-x expert profile: n_layer %u n_expert %u, %zu experts, %llu calibration routings\n",
                     n_layer, n_expert, all.size(), (unsigned long long) tot);
        for (const Entry& x : all) {
            std::fprintf(f, "%d %d %.1f 0.0000\n", x.il, x.e, (double) x.c);
        }
        std::fclose(f);
        if (std::rename(tmp.c_str(), path.c_str()) != 0) die(path + ": rename profile failed");
    }
};

// Helper to compute RMS norm of host hidden states for sanity diagnostics
double host_rms(const std::vector<float>& x, int& nonfinite) {
    double s = 0.0;
    nonfinite = 0;
    for (float v : x) {
        if (!std::isfinite(v)) ++nonfinite;
        else s += (double) v * (double) v;
    }
    return std::sqrt(s / std::max<size_t>(1, x.size()));
}

constexpr char kHiddenMagic[8] = {'L', '3', 'H', 'S', 0, 0, 0, 1};

void save_hidden_state(const std::string& path, const std::vector<float>& X, int64_t saved_layer) {
    const std::string tmp = path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) die(tmp + ": cannot create hidden_state");
    uint8_t hdr[16];
    std::memcpy(hdr, kHiddenMagic, 8);
    std::memcpy(hdr + 8, &saved_layer, 8);
    pwrite_all(fd, hdr, sizeof hdr, 0);
    pwrite_all(fd, X.data(), X.size() * sizeof(float), sizeof hdr);
    ::posix_fadvise(fd, 0, (off_t) (sizeof hdr + X.size() * sizeof(float)), POSIX_FADV_DONTNEED);
    if (::fsync(fd) != 0 || ::close(fd) != 0) die(tmp + ": fsync/close failed");
    if (std::rename(tmp.c_str(), path.c_str()) != 0) die(path + ": rename failed");
}

int64_t load_hidden_state(const std::string& path, std::vector<float>& X) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) die(path + ": cannot open hidden_state");
    struct stat st {};
    if (::fstat(fd, &st) != 0) die(path + ": fstat failed");
    const uint64_t payload = X.size() * sizeof(float);
    if ((uint64_t) st.st_size != 16 + payload)
        die(path + ": unexpected hidden_state size " + std::to_string(st.st_size) +
            " (expected " + std::to_string(16 + payload) + " with L3HS header)");
    uint8_t hdr[16];
    pread_all(fd, hdr, sizeof hdr, 0);
    if (std::memcmp(hdr, kHiddenMagic, 8) != 0)
        die(path + ": invalid hidden_state magic");
    int64_t saved_layer = -2;
    std::memcpy(&saved_layer, hdr + 8, 8);
    pread_all(fd, X.data(), payload, sizeof hdr);
    ::close(fd);
    return saved_layer;
}

// Quantize a single dense tensor from safetensors and write to GGUF
void convert_dense_tensor(StreamSafetensors& st, GgufSplitWriter& wr, const std::string& hash_log,
                          const std::string& src_name, const std::string& dst_name,
                          ggml_type type, int threads, int64_t expect_rows, int64_t expect_cols) {
    std::vector<int64_t> sh;
    std::vector<float> v = st.read_f32(src_name, &sh);
    if ((int64_t) v.size() != expect_rows * expect_cols)
        die(src_name + ": element count " + std::to_string(v.size()) + " != " +
            std::to_string(expect_rows * expect_cols));
    std::vector<uint8_t> q(row_bytes(type, expect_cols) * (uint64_t) expect_rows);
    quantize_2d_mt(type, v.data(), q.data(), expect_rows, expect_cols, nullptr, threads);
    wr.write_tensor(dst_name, q.data(), q.size(), hash_log);
}

// Split kv_b_proj [H*(Dn+Dv), Lkv] into attn_k_b [H, Lkv, Dn] (ggml {Dn, Lkv, H}) and attn_v_b [H, Dv, Lkv] ({Lkv, Dv, H})
void split_kv_b(const std::vector<float>& kvb, std::vector<float>& k_b, std::vector<float>& v_b) {
    if ((int64_t) kvb.size() != kH * (kDn + kDv) * kLkv)
        die("kv_b_proj unexpected element count");
    k_b.resize((size_t) (kH * kLkv * kDn));
    v_b.resize((size_t) (kH * kDv * kLkv));
    for (int64_t h = 0; h < kH; ++h) {
        // k_b[h][r][d] = kvb[(h*(Dn+Dv) + d) * Lkv + r]
        for (int64_t r = 0; r < kLkv; ++r) {
            for (int64_t d = 0; d < kDn; ++d) {
                k_b[(size_t) ((h * kLkv + r) * kDn + d)] =
                    kvb[(size_t) ((h * (kDn + kDv) + d) * kLkv + r)];
            }
        }
        // v_b[h][j][r] = kvb[(h*(Dn+Dv) + Dn + j) * Lkv + r]
        for (int64_t j = 0; j < kDv; ++j) {
            for (int64_t r = 0; r < kLkv; ++r) {
                v_b[(size_t) ((h * kDv + j) * kLkv + r)] =
                    kvb[(size_t) ((h * (kDn + kDv) + kDn + j) * kLkv + r)];
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir, meta_kvs, calib_path, out_prefix, state_dir;
    int n_trunk = 72;
    bool include_mtp = true;
    double split_gb = 38.0;
    int threads = 19;
    int gpu_id = 0;
    bool dry_run = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value after " + a);
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = next();
        else if (a == "--meta-kvs") meta_kvs = next();
        else if (a == "--calib-tokens") calib_path = next();
        else if (a == "--out") out_prefix = next();
        else if (a == "--state-dir") state_dir = next();
        else if (a == "--layers") n_trunk = std::atoi(next().c_str());
        else if (a == "--no-mtp") include_mtp = false;
        else if (a == "--split-gb") split_gb = std::atof(next().c_str());
        else if (a == "--threads") threads = std::max(1, std::atoi(next().c_str()));
        else if (a == "--gpu") gpu_id = std::atoi(next().c_str());
        else if (a == "--dry-run") dry_run = true;
        else die("unknown argument: " + a);
    }
    if (model_dir.empty() || meta_kvs.empty() || calib_path.empty() || out_prefix.empty() || state_dir.empty())
        die("required: --model-dir --meta-kvs --calib-tokens --out --state-dir");
    if (n_trunk < 1 || n_trunk > 72)
        die("--layers must be in 1..72 (Ling-3.2-flash 72-layer backbone)");
    if (include_mtp && n_trunk != 72)
        die("--layers != 72 requires --no-mtp (NextN MTP is fixed at blk.72)");

    // Initialize ggml quantization tables BEFORE spawning threads!
    for (ggml_type t : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS})
        ggml_quantize_init(t);

    GgufSplitWriter writer;
    writer.prefix = out_prefix;
    writer.load_meta_kvs(meta_kvs);
    writer.build_plan(n_trunk, include_mtp, split_gb);

    uint64_t total_bytes = 0;
    for (const auto& t : writer.plan) total_bytes += t.nbytes;
    std::fprintf(stderr, "ling3_stream_convert: plan: %zu tensors, %.2f GB (%.2f GiB), %zu shard(s), %d trunk%s\n",
                 writer.plan.size(), total_bytes / 1e9, total_bytes / 1073741824.0,
                 writer.file_tensors.size(), n_trunk, include_mtp ? " + MTP blk.72" : "");
    for (size_t k = 0; k < writer.file_tensors.size(); ++k) {
        std::fprintf(stderr, "  shard %zu: %s (%.2f GiB, %zu tensors)\n",
                     k, writer.final_path((int) k).c_str(),
                     (writer.header_sizes[k] + writer.data_sizes[k]) / 1073741824.0,
                     writer.file_tensors[k].size());
    }
    if (dry_run) return 0;

    // Load calibration tokens
    uint32_t N_seq = 0, L = 0;
    std::vector<int32_t> cal_tokens;
    {
        FILE* f = std::fopen(calib_path.c_str(), "rb");
        if (!f) die(calib_path + ": cannot open");
        if (std::fread(&N_seq, 4, 1, f) != 1 || std::fread(&L, 4, 1, f) != 1 || N_seq == 0 || L == 0)
            die(calib_path + ": invalid header");
        cal_tokens.resize((size_t) N_seq * L);
        if (std::fread(cal_tokens.data(), 4, cal_tokens.size(), f) != cal_tokens.size())
            die(calib_path + ": truncated token array");
        std::fclose(f);
    }
    const size_t N_tok = (size_t) N_seq * L;
    std::fprintf(stderr, "ling3_stream_convert: calib tokens: %u x %u = %zu tokens\n", N_seq, L, N_tok);

    init_e4m3();
    CalibGpu gpu;
    gpu.init(gpu_id, (int) L);

    StreamSafetensors st;
    st.open_index(model_dir);

    ImxStore imx;
    imx.init((uint32_t) n_trunk);

    const std::string hidden_path = state_dir + "/hidden_state.bin";
    const std::string imx_path = state_dir + "/ling32-fp8.imx";
    const std::string profile_path = state_dir + "/ling32-expert-profile-iq2m.txt";
    const std::string hash_log_path = state_dir + "/hashes.tsv";

    std::vector<float> H_X(N_tok * (size_t) kN, 0.0f);
    std::vector<float> H_cur(N_tok * (size_t) kN, 0.0f);
    std::vector<int32_t> H_ids(N_tok * (size_t) kUsed, 0);
    std::vector<float> H_wts(N_tok * (size_t) kUsed, 0.0f);
    std::vector<uint8_t> h_raw_tmp, h_sc_tmp;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        const auto t_cmd0 = std::chrono::steady_clock::now();

        if (cmd == "INIT") {
            // Embed calibration tokens + write token_embd.weight (Q8_0)
            std::vector<int64_t> sh;
            std::vector<float> emb = st.read_f32("model.word_embeddings.weight", &sh);
            if (sh.size() != 2 || sh[0] != kVocab || sh[1] != kN)
                die("model.word_embeddings.weight unexpected shape");
            for (size_t t = 0; t < N_tok; ++t) {
                const int32_t tid = cal_tokens[t];
                if (tid < 0 || tid >= kVocab) die("token id out of range");
                std::memcpy(H_X.data() + t * (size_t) kN, emb.data() + (size_t) tid * (size_t) kN, (size_t) kN * 4);
            }
            std::vector<uint8_t> q(row_bytes(GGML_TYPE_Q8_0, kN) * (uint64_t) kVocab);
            quantize_2d_mt(GGML_TYPE_Q8_0, emb.data(), q.data(), kVocab, kN, nullptr, threads);
            writer.write_tensor("token_embd.weight", q.data(), q.size(), hash_log_path);
            save_hidden_state(hidden_path, H_X, -1);
            imx.save(imx_path);
            int nf = 0;
            const double rms = host_rms(H_X, nf);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cmd0).count();
            std::fprintf(stderr, "  INIT done in %.1f s: emb rms=%.5f nonfinite=%d\n", dt, rms, nf);
            std::printf("OK INIT\n");
            std::fflush(stdout);
        } else if (cmd == "RESUME") {
            int want_il = -1;
            iss >> want_il;
            const int64_t saved_il = load_hidden_state(hidden_path, H_X);
            if (!imx.load(imx_path)) die("RESUME: failed loading " + imx_path);
            writer.load_hashes(hash_log_path);
            int actual_il = want_il;
            if (want_il == n_trunk && include_mtp && saved_il == n_trunk - 1) {
                // MTP blk.72 does not modify trunk hidden_state.bin
                actual_il = want_il;
            } else if (saved_il == (int64_t) want_il) {
                actual_il = want_il;
            } else if (saved_il == (int64_t) want_il + 1 && saved_il >= 0 && saved_il < n_trunk) {
                // Worker saved hidden_state.bin and layer tensors before driver wrote pipeline_state.json
                const std::string b = "blk." + std::to_string(saved_il) + ".";
                const bool layer_complete = writer.has_written(b + "ffn_norm.weight") &&
                    (saved_il < kFirstDense ? writer.has_written(b + "ffn_down.weight")
                                            : writer.has_written(b + "ffn_down_exps.weight"));
                if (!layer_complete)
                    die("RESUME: hidden_state is at layer " + std::to_string(saved_il) +
                        " but its quantized tensors are incomplete (refusing to double-apply layer)");
                actual_il = (int) saved_il;
                std::fprintf(stderr, "  RESUME: advancing driver state %d -> %d (hidden_state + tensors already committed)\n",
                             want_il, actual_il);
            } else {
                die("RESUME: hidden_state layer mismatch: file has " + std::to_string(saved_il) +
                    ", driver requested " + std::to_string(want_il) + " (refusing to run layer twice)");
            }
            int nf = 0;
            const double rms = host_rms(H_X, nf);
            std::fprintf(stderr, "  RESUME from layer %d: hidden rms=%.5f nonfinite=%d\n", actual_il, rms, nf);
            if (nf > 0) die("RESUME: hidden_state has non-finite values");
            std::printf("OK RESUME %d\n", actual_il);
            std::fflush(stdout);
        } else if (cmd == "LAYER") {
            int il = -1;
            iss >> il;
            if (il < 0 || il > n_trunk || (il == n_trunk && !include_mtp))
                die("LAYER out of range: " + std::to_string(il));

            const std::string p = "model.layers." + std::to_string(il) + ".";
            const std::string b = "blk." + std::to_string(il) + ".";

            // ---- Special fast path: NextN MTP (il == n_trunk == 72): direct Q4_0 / F32 conversion (no calibration needed)
            if (il == n_trunk) {
                const auto t0 = std::chrono::steady_clock::now();
                convert_dense_tensor(st, writer, hash_log_path, p + "input_layernorm.weight", b + "attn_norm.weight", GGML_TYPE_F32, threads, 1, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "post_attention_layernorm.weight", b + "ffn_norm.weight", GGML_TYPE_F32, threads, 1, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "eh_proj.weight", b + "nextn.eh_proj.weight", GGML_TYPE_Q4_0, threads, kN, 2 * kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "enorm.weight", b + "nextn.enorm.weight", GGML_TYPE_F32, threads, 1, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "hnorm.weight", b + "nextn.hnorm.weight", GGML_TYPE_F32, threads, 1, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "final_layernorm.weight", b + "layer_output_norm.weight", GGML_TYPE_F32, threads, 1, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_a_proj.weight", b + "attn_q_a.weight", GGML_TYPE_Q4_0, threads, kLq, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_a_layernorm.weight", b + "attn_q_a_norm.weight", GGML_TYPE_F32, threads, 1, kLq);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_b_proj.weight", b + "attn_q_b.weight", GGML_TYPE_Q4_0, threads, kH * kDk, kLq);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.kv_a_proj_with_mqa.weight", b + "attn_kv_a_mqa.weight", GGML_TYPE_Q4_0, threads, kRow, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.kv_a_layernorm.weight", b + "attn_kv_a_norm.weight", GGML_TYPE_F32, threads, 1, kLkv);
                {
                    auto kvb = st.read_f32(p + "attention.kv_b_proj.weight");
                    std::vector<float> kb, vb;
                    split_kv_b(kvb, kb, vb);
                    std::vector<uint8_t> qk(row_bytes(GGML_TYPE_Q4_0, kDn) * (uint64_t) (kH * kLkv));
                    quantize_2d_mt(GGML_TYPE_Q4_0, kb.data(), qk.data(), kH * kLkv, kDn, nullptr, threads);
                    writer.write_tensor(b + "attn_k_b.weight", qk.data(), qk.size(), hash_log_path);
                    std::vector<uint8_t> qv(row_bytes(GGML_TYPE_Q4_0, kLkv) * (uint64_t) (kH * kDv));
                    quantize_2d_mt(GGML_TYPE_Q4_0, vb.data(), qv.data(), kH * kDv, kLkv, nullptr, threads);
                    writer.write_tensor(b + "attn_v_b.weight", qv.data(), qv.size(), hash_log_path);
                }
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.g_proj.weight", b + "attn_gate.weight", GGML_TYPE_Q4_0, threads, kH, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.dense.weight", b + "attn_output.weight", GGML_TYPE_Q4_0, threads, kN, kH * kDv);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.gate.weight", b + "ffn_gate_inp.weight", GGML_TYPE_F32, threads, kE, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.gate.expert_bias", b + "exp_probs_b.bias", GGML_TYPE_F32, threads, 1, kE);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.shared_experts.gate_proj.weight", b + "ffn_gate_shexp.weight", GGML_TYPE_Q4_0, threads, kShFF, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.shared_experts.up_proj.weight", b + "ffn_up_shexp.weight", GGML_TYPE_Q4_0, threads, kShFF, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.shared_experts.down_proj.weight", b + "ffn_down_shexp.weight", GGML_TYPE_Q4_0, threads, kN, kShFF);

                for (const char* role : {"gate", "up", "down"}) {
                    const std::string proj = std::string(role) + "_proj";
                    const bool is_dn = std::string(role) == "down";
                    const int64_t rows = is_dn ? kN : kMoeFF;
                    const int64_t cols = is_dn ? kMoeFF : kN;
                    const uint64_t slice = row_bytes(GGML_TYPE_Q4_0, cols) * (uint64_t) rows;
                    std::vector<uint8_t> dst(slice * (uint64_t) kE);
                    std::atomic<int64_t> next_e{0};
                    std::vector<std::thread> pool;
                    for (int wk = 0; wk < threads; ++wk) {
                        pool.emplace_back([&] {
                            for (int64_t e; (e = next_e.fetch_add(1)) < kE;) {
                                const std::string tn = p + "mlp.experts." + std::to_string(e) + "." + proj + ".weight";
                                auto v = st.read_f32(tn);
                                const size_t got = ggml_quantize_chunk(GGML_TYPE_Q4_0, v.data(), dst.data() + (uint64_t) e * slice,
                                                                       0, rows, cols, nullptr);
                                if (got != slice) die("MTP Q4_0 quant size mismatch");
                            }
                        });
                    }
                    for (auto& x : pool) x.join();
                    writer.write_tensor(b + "ffn_" + role + "_exps.weight", dst.data(), dst.size(), hash_log_path);
                }
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "  LAYER %d (MTP Q4_0) done in %.1f s\n", il, dt);
                std::printf("OK LAYER %d\n", il);
                std::fflush(stdout);
                continue;
            }

            // ---- Trunk layer il (0..n_trunk-1):
            // Phase 1: Upload dense layer weights -> GPU exact FP8 forward pass (attention + dense FFN or shared + router)
            const auto t_cal0 = std::chrono::steady_clock::now();
            const bool full_attn = is_full_attn(il);
            auto attn_norm_v = st.read_f32(p + "input_layernorm.weight");
            auto ffn_norm_v = st.read_f32(p + "post_attention_layernorm.weight");
            gpu.upload_vec(attn_norm_v, gpu.w_attn_norm);
            gpu.upload_vec(ffn_norm_v, gpu.w_ffn_norm);

            // Cache transformed KDA/MLA auxiliary tensors on CPU too for immediate GGUF writing
            std::vector<float> kda_a_exp, mla_kb, mla_vb;
            if (!full_attn) {
                gpu.upload_weight_f32(st, p + "attention.q_proj.weight", gpu.w0, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.k_proj.weight", gpu.w1, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.v_proj.weight", gpu.w2, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.o_proj.weight", gpu.w3, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.f_proj.weight", gpu.w4, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.g_proj.weight", gpu.w5, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.b_proj.weight", gpu.w6, h_raw_tmp, h_sc_tmp);
                gpu.upload_vec(st.read_f32(p + "attention.q_conv1d.weight"), gpu.w7);
                gpu.upload_vec(st.read_f32(p + "attention.k_conv1d.weight"), gpu.w8);
                gpu.upload_vec(st.read_f32(p + "attention.v_conv1d.weight"), gpu.w9);
                gpu.upload_vec(st.read_f32(p + "attention.dt_bias"), gpu.w10);
                kda_a_exp = st.read_f32(p + "attention.A_log");
                for (float& v : kda_a_exp) v = std::exp(v);
                gpu.upload_vec(kda_a_exp, gpu.w11);
                gpu.upload_vec(st.read_f32(p + "attention.o_norm.weight"), gpu.w12);
            } else {
                gpu.upload_weight_f32(st, p + "attention.q_a_proj.weight", gpu.w0, h_raw_tmp, h_sc_tmp);
                gpu.upload_vec(st.read_f32(p + "attention.q_a_layernorm.weight"), gpu.w1);
                gpu.upload_weight_f32(st, p + "attention.q_b_proj.weight", gpu.w2, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.kv_a_proj_with_mqa.weight", gpu.w3, h_raw_tmp, h_sc_tmp);
                gpu.upload_vec(st.read_f32(p + "attention.kv_a_layernorm.weight"), gpu.w4);
                auto kvb = st.read_f32(p + "attention.kv_b_proj.weight");
                split_kv_b(kvb, mla_kb, mla_vb);
                gpu.upload_vec(mla_kb, gpu.w5);
                gpu.upload_vec(mla_vb, gpu.w6);
                gpu.upload_weight_f32(st, p + "attention.g_proj.weight", gpu.w7, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "attention.dense.weight", gpu.w8, h_raw_tmp, h_sc_tmp);
            }

            // Upload FFN / Shared-expert + Router weights (reusing w_eg/w_eu/w_ed + w9/w10 on MLA or separate buffers)
            GpuBuf w_ffn_g, w_ffn_u, w_ffn_d, w_router, w_bias;
            if (il < kFirstDense) {
                gpu.upload_weight_f32(st, p + "mlp.gate_proj.weight", w_ffn_g, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "mlp.up_proj.weight", w_ffn_u, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "mlp.down_proj.weight", w_ffn_d, h_raw_tmp, h_sc_tmp);
            } else {
                gpu.upload_weight_f32(st, p + "mlp.shared_experts.gate_proj.weight", w_ffn_g, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "mlp.shared_experts.up_proj.weight", w_ffn_u, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "mlp.shared_experts.down_proj.weight", w_ffn_d, h_raw_tmp, h_sc_tmp);
                gpu.upload_weight_f32(st, p + "mlp.gate.weight", w_router, h_raw_tmp, h_sc_tmp);
                gpu.upload_vec(st.read_f32(p + "mlp.gate.expert_bias"), w_bias);
            }

            const int T = (int) L;
            for (uint32_t seq = 0; seq < N_seq; ++seq) {
                const size_t tok0 = (size_t) seq * L;
                CUDA_CHECK(cudaMemcpyAsync(gpu.d_x.ptr, H_X.data() + tok0 * (size_t) kN,
                                           (size_t) T * kN * 4, cudaMemcpyHostToDevice, gpu.stream));
                sx::rms_norm(gpu.d_x.as<float>(), gpu.w_attn_norm.as<float>(), gpu.d_cur.as<float>(),
                             T, (int) kN, kEps, gpu.stream);

                if (!full_attn) {
                    CUDA_CHECK(cudaMemsetAsync(gpu.d_S.ptr, 0, (size_t) kD * kDin * 4, gpu.stream));
                    CUDA_CHECK(cudaMemsetAsync(gpu.d_conv.ptr, 0, (size_t) 3 * kDin * (kDConv - 1) * 4, gpu.stream));
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w0.as<float>(), gpu.d_pq.as<float>(), T, (int) kDin, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w1.as<float>(), gpu.d_pk.as<float>(), T, (int) kDin, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w2.as<float>(), gpu.d_pv.as<float>(), T, (int) kDin, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w4.as<float>(), gpu.d_g.as<float>(), T, (int) kDin, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w5.as<float>(), gpu.d_g2.as<float>(), T, (int) kDin, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w6.as<float>(), gpu.d_beta.as<float>(), T, (int) kH, (int) kN);

                    sx::bailingmoe3_kda_conv_qkv_w(gpu.d_conv.as<float>(), gpu.d_pq.as<float>(), gpu.d_pk.as<float>(),
                                                   gpu.d_pv.as<float>(), gpu.w7.as<float>(), gpu.w8.as<float>(),
                                                   gpu.w9.as<float>(), gpu.d_cq.as<float>(), gpu.d_ck.as<float>(),
                                                   gpu.d_cv.as<float>(), (int) kDin, (int) kDConv, T, gpu.stream);
                    sx::bailingmoe3_kda_gates_w(gpu.d_g.as<float>(), gpu.w10.as<float>(), gpu.w11.as<float>(),
                                                kKdaLb, gpu.d_beta.as<float>(), (int) kH, (int) kD, T, gpu.stream);
                    sx::bailingmoe3_kda_l2norm_qk(gpu.d_cq.as<float>(), gpu.d_ck.as<float>(),
                                                  T * (int) kH, (int) kD, kEps, 1.0f / std::sqrt((float) kD), 1.0f,
                                                  gpu.stream);
                    sx::bailingmoe3_kda_scan_save(gpu.d_S.as<float>(), gpu.d_cq.as<float>(), gpu.d_ck.as<float>(),
                                                  gpu.d_cv.as<float>(), gpu.d_g.as<float>(), gpu.d_beta.as<float>(),
                                                  gpu.d_o.as<float>(), (int) kH, (int) kD, T, nullptr, gpu.stream);
                    sx::kda_out_gate(gpu.d_o.as<float>(), gpu.d_g2.as<float>(), gpu.w12.as<float>(),
                                     gpu.d_y.as<float>(), T * (int) kH, (int) kD, kEps, gpu.stream);
                    gpu.gemm(gpu.d_y.as<float>(), gpu.w3.as<float>(), gpu.d_out.as<float>(), T, (int) kN, (int) kDin);
                } else {
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w0.as<float>(), gpu.d_qr.as<float>(), T, (int) kLq, (int) kN);
                    sx::rms_norm(gpu.d_qr.as<float>(), gpu.w1.as<float>(), gpu.d_qr.as<float>(), T, (int) kLq, kEps, gpu.stream);
                    gpu.gemm(gpu.d_qr.as<float>(), gpu.w2.as<float>(), gpu.d_q.as<float>(), T, (int) (kH * kDk), (int) kLq);
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w3.as<float>(), gpu.d_hkv.as<float>(), T, (int) kRow, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), gpu.w7.as<float>(), gpu.d_hgate.as<float>(), T, (int) kH, (int) kN);

                    sx::hy4_kv_row_w(gpu.d_hkv.as<float>(), gpu.w4.as<float>(), kEps, kRopeBase,
                                     gpu.d_kv_cache.as<uint16_t>(), (int64_t) T, 0, T, gpu.stream);
                    sx::hy4_rope_w(gpu.d_q.as<float>(), (int) (kH * kDk), 0, (int) kH, (int) kDk, (int) kDn, (int) kDr,
                                   kRopeBase, 0, T, gpu.stream);
                    sx::bailingmoe3_q_split(gpu.d_q.as<float>(), gpu.d_q_hm.as<float>(), gpu.d_hqf.as<float>(),
                                            (int) kH, (int) kDn, (int) kDr, T, gpu.stream);

                    const float alpha = 1.0f, beta = 0.0f;
                    CUBLAS_CHECK(cublasSgemmStridedBatched(
                        gpu.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) kLkv, T, (int) kDn,
                        &alpha,
                        gpu.w5.as<float>(), (int) kDn, (long long) (kLkv * kDn),
                        gpu.d_q_hm.as<float>(), (int) kDn, (long long) (T * kDn),
                        &beta,
                        gpu.d_qabs_hm.as<float>(), (int) kLkv, (long long) (T * kLkv),
                        (int) kH));
                    sx::hy4_q_join(gpu.d_qabs_hm.as<float>(), gpu.d_hqf.as<float>(), (int) kH, T, gpu.stream);
                    sx::bailingmoe3_attend_w(gpu.d_hqf.as<float>(), gpu.d_kv_cache.as<uint16_t>(), (int64_t) T,
                                             1.0f / std::sqrt((float) kDk), gpu.d_ctx.as<float>(), nullptr, 1,
                                             (int) kH, 0, T, gpu.stream);
                    {
                        const int blk = 256;
                        const int grd = (int) std::min<int64_t>(4096, ((int64_t) T * kH * kLkv + blk - 1) / blk);
                        k_permute_abc_f32<<<grd, blk, 0, gpu.stream>>>(gpu.d_ctx.as<float>(), gpu.d_ctx_hm.as<float>(),
                                                                       T, (int) kH, (int) kLkv);
                    }
                    CUBLAS_CHECK(cublasSgemmStridedBatched(
                        gpu.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) kDv, T, (int) kLkv,
                        &alpha,
                        gpu.w6.as<float>(), (int) kLkv, (long long) (kDv * kLkv),
                        gpu.d_ctx_hm.as<float>(), (int) kLkv, (long long) (T * kLkv),
                        &beta,
                        gpu.d_o2_hm.as<float>(), (int) kDv, (long long) (T * kDv),
                        (int) kH));
                    {
                        const int blk = 256;
                        const int grd = (int) std::min<int64_t>(4096, ((int64_t) kH * T * kDv + blk - 1) / blk);
                        k_permute_abc_f32<<<grd, blk, 0, gpu.stream>>>(gpu.d_o2_hm.as<float>(), gpu.d_o2.as<float>(),
                                                                       (int) kH, T, (int) kDv);
                    }
                    sx::bailingmoe3_head_gate_mul(gpu.d_o2.as<float>(), gpu.d_hgate.as<float>(), T, (int) kH, (int) kDv, gpu.stream);
                    gpu.gemm(gpu.d_o2.as<float>(), gpu.w8.as<float>(), gpu.d_out.as<float>(), T, (int) kN, (int) (kH * kDv));
                }

                // Residual add after attention, then post_attention_layernorm
                sx::add_f32(gpu.d_x.as<float>(), gpu.d_out.as<float>(), gpu.d_x.as<float>(), T * (int) kN, gpu.stream);
                sx::rms_norm(gpu.d_x.as<float>(), gpu.w_ffn_norm.as<float>(), gpu.d_cur.as<float>(),
                             T, (int) kN, kEps, gpu.stream);

                if (il < kFirstDense) {
                    gpu.gemm(gpu.d_cur.as<float>(), w_ffn_g.as<float>(), gpu.d_ffn_g.as<float>(), T, (int) kDenseFF, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), w_ffn_u.as<float>(), gpu.d_ffn_u.as<float>(), T, (int) kDenseFF, (int) kN);
                    sx::bailingmoe3_swiglu_clamp(gpu.d_ffn_g.as<float>(), gpu.d_ffn_u.as<float>(),
                                                 gpu.d_ffn_g.as<float>(), (int64_t) T * kDenseFF, 0.0f, gpu.stream);
                    gpu.gemm(gpu.d_ffn_g.as<float>(), w_ffn_d.as<float>(), gpu.d_out.as<float>(), T, (int) kN, (int) kDenseFF);
                    sx::add_f32(gpu.d_x.as<float>(), gpu.d_out.as<float>(), gpu.d_x.as<float>(), T * (int) kN, gpu.stream);
                    CUDA_CHECK(cudaMemcpyAsync(H_X.data() + tok0 * (size_t) kN, gpu.d_x.ptr,
                                               (size_t) T * kN * 4, cudaMemcpyDeviceToHost, gpu.stream));
                } else {
                    // Shared expert + router
                    gpu.gemm(gpu.d_cur.as<float>(), w_ffn_g.as<float>(), gpu.d_ffn_g.as<float>(), T, (int) kShFF, (int) kN);
                    gpu.gemm(gpu.d_cur.as<float>(), w_ffn_u.as<float>(), gpu.d_ffn_u.as<float>(), T, (int) kShFF, (int) kN);
                    sx::bailingmoe3_swiglu_clamp(gpu.d_ffn_g.as<float>(), gpu.d_ffn_u.as<float>(),
                                                 gpu.d_ffn_g.as<float>(), (int64_t) T * kShFF, clamp_sh_of(il), gpu.stream);
                    gpu.gemm(gpu.d_ffn_g.as<float>(), w_ffn_d.as<float>(), gpu.d_out.as<float>(), T, (int) kN, (int) kShFF);
                    sx::add_f32(gpu.d_x.as<float>(), gpu.d_out.as<float>(), gpu.d_x.as<float>(), T * (int) kN, gpu.stream);

                    gpu.gemm(gpu.d_cur.as<float>(), w_router.as<float>(), gpu.d_logits.as<float>(), T, (int) kE, (int) kN);
                    sx::bailingmoe3_route_w(gpu.d_logits.as<float>(), w_bias.as<float>(),
                                            (int) kE, (int) kUsed, (int) kNGroup, (int) kTopKGroup,
                                            true, kScaleExp, gpu.d_ids.as<int32_t>(), gpu.d_wts.as<float>(),
                                            T, gpu.stream);
                    CUDA_CHECK(cudaMemcpyAsync(H_X.data() + tok0 * (size_t) kN, gpu.d_x.ptr,
                                               (size_t) T * kN * 4, cudaMemcpyDeviceToHost, gpu.stream));
                    CUDA_CHECK(cudaMemcpyAsync(H_cur.data() + tok0 * (size_t) kN, gpu.d_cur.ptr,
                                               (size_t) T * kN * 4, cudaMemcpyDeviceToHost, gpu.stream));
                    CUDA_CHECK(cudaMemcpyAsync(H_ids.data() + tok0 * (size_t) kUsed, gpu.d_ids.ptr,
                                               (size_t) T * kUsed * sizeof(int32_t), cudaMemcpyDeviceToHost, gpu.stream));
                    CUDA_CHECK(cudaMemcpyAsync(H_wts.data() + tok0 * (size_t) kUsed, gpu.d_wts.ptr,
                                               (size_t) T * kUsed * sizeof(float), cudaMemcpyDeviceToHost, gpu.stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(gpu.stream));

            // Phase 2 (MoE layers): GPU FP8 routed-expert forward pass + exact FP64 imatrix accumulation
            int seen_experts = 0;
            uint64_t min_hit = UINT64_MAX, max_hit = 0;
            if (il >= kFirstDense) {
                std::vector<std::vector<std::pair<uint32_t, float>>> lists((size_t) kE);
                for (size_t t = 0; t < N_tok; ++t) {
                    for (int k = 0; k < kUsed; ++k) {
                        const int32_t eid = H_ids[t * (size_t) kUsed + (size_t) k];
                        const float wt = H_wts[t * (size_t) kUsed + (size_t) k];
                        if (eid < 0 || eid >= kE) die("router produced out-of-range expert id");
                        lists[(size_t) eid].push_back({(uint32_t) t, wt});
                    }
                }
                const float cl_exp = clamp_exp_of(il);
                for (int e = 0; e < kE; ++e) {
                    const auto& lst = lists[(size_t) e];
                    const size_t kidx = (size_t) il * (size_t) kE + (size_t) e;
                    imx.cnt[kidx] = (uint64_t) lst.size();
                    if (lst.empty()) continue;
                    ++seen_experts;
                    min_hit = std::min<uint64_t>(min_hit, lst.size());
                    max_hit = std::max<uint64_t>(max_hit, lst.size());

                    const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                    gpu.upload_weight_f32(st, ep + "gate_proj.weight", gpu.w_eg, h_raw_tmp, h_sc_tmp);
                    gpu.upload_weight_f32(st, ep + "up_proj.weight", gpu.w_eu, h_raw_tmp, h_sc_tmp);
                    gpu.upload_weight_f32(st, ep + "down_proj.weight", gpu.w_ed, h_raw_tmp, h_sc_tmp);

                    CUDA_CHECK(cudaMemsetAsync(gpu.d_imx_gu.ptr, 0, (size_t) kN * sizeof(double), gpu.stream));
                    CUDA_CHECK(cudaMemsetAsync(gpu.d_imx_dn.ptr, 0, (size_t) kMoeFF * sizeof(double), gpu.stream));

                    for (size_t off = 0; off < lst.size(); off += (size_t) CalibGpu::kExpMB) {
                        const int m = (int) std::min<size_t>((size_t) CalibGpu::kExpMB, lst.size() - off);
                        for (int r = 0; r < m; ++r) {
                            const uint32_t tok = lst[off + (size_t) r].first;
                            std::memcpy(gpu.h_xe + (size_t) r * (size_t) kN,
                                        H_cur.data() + (size_t) tok * (size_t) kN, (size_t) kN * 4);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(gpu.d_xe.ptr, gpu.h_xe, (size_t) m * kN * 4,
                                                   cudaMemcpyHostToDevice, gpu.stream));
                        k_sum_sq_cols_f64<<<(int) ((kN + 255) / 256), 256, 0, gpu.stream>>>(
                            gpu.d_xe.as<float>(), gpu.d_imx_gu.as<double>(), m, (int) kN);

                        gpu.gemm(gpu.d_xe.as<float>(), gpu.w_eg.as<float>(), gpu.d_eg.as<float>(), m, (int) kMoeFF, (int) kN);
                        gpu.gemm(gpu.d_xe.as<float>(), gpu.w_eu.as<float>(), gpu.d_eu.as<float>(), m, (int) kMoeFF, (int) kN);
                        sx::bailingmoe3_swiglu_clamp(gpu.d_eg.as<float>(), gpu.d_eu.as<float>(), gpu.d_eh.as<float>(),
                                                     (int64_t) m * kMoeFF, cl_exp, gpu.stream);
                        k_sum_sq_cols_f64<<<(int) ((kMoeFF + 255) / 256), 256, 0, gpu.stream>>>(
                            gpu.d_eh.as<float>(), gpu.d_imx_dn.as<double>(), m, (int) kMoeFF);

                        gpu.gemm(gpu.d_eh.as<float>(), gpu.w_ed.as<float>(), gpu.d_ey.as<float>(), m, (int) kN, (int) kMoeFF);
                        CUDA_CHECK(cudaMemcpyAsync(gpu.h_ey, gpu.d_ey.ptr, (size_t) m * kN * 4,
                                                   cudaMemcpyDeviceToHost, gpu.stream));
                        CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
                        for (int r = 0; r < m; ++r) {
                            const uint32_t tok = lst[off + (size_t) r].first;
                            const float wt = lst[off + (size_t) r].second;
                            float* dst_row = H_X.data() + (size_t) tok * (size_t) kN;
                            const float* src_row = gpu.h_ey + (size_t) r * (size_t) kN;
                            for (int64_t j = 0; j < kN; ++j) dst_row[j] += wt * src_row[j];
                        }
                    }
                    CUDA_CHECK(cudaMemcpy(&imx.gu[kidx * (size_t) kN], gpu.d_imx_gu.ptr,
                                          (size_t) kN * sizeof(double), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&imx.dn[kidx * (size_t) kMoeFF], gpu.d_imx_dn.ptr,
                                          (size_t) kMoeFF * sizeof(double), cudaMemcpyDeviceToHost));
                }
            }
            const double t_cal = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();

            // Check numerical sanity of hidden state after layer il
            int nf = 0;
            const double rms = host_rms(H_X, nf);
            if (nf > 0 || rms == 0.0 || rms > 1e6)
                die("layer " + std::to_string(il) + " numerical sanity failed: rms=" + std::to_string(rms) +
                    " nonfinite=" + std::to_string(nf));

            // Phase 3: Quantize & write layer il dense + routed experts to output GGUF shard(s)
            const auto t_q0 = std::chrono::steady_clock::now();
            writer.write_tensor(b + "attn_norm.weight", reinterpret_cast<const uint8_t*>(attn_norm_v.data()),
                                attn_norm_v.size() * 4, hash_log_path);
            writer.write_tensor(b + "ffn_norm.weight", reinterpret_cast<const uint8_t*>(ffn_norm_v.data()),
                                ffn_norm_v.size() * 4, hash_log_path);

            if (!full_attn) {
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_proj.weight", b + "attn_q.weight", GGML_TYPE_Q8_0, threads, kDin, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.k_proj.weight", b + "attn_k.weight", GGML_TYPE_Q8_0, threads, kDin, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.v_proj.weight", b + "attn_v.weight", GGML_TYPE_Q8_0, threads, kDin, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.o_proj.weight", b + "attn_output.weight", GGML_TYPE_Q8_0, threads, kN, kDin);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_conv1d.weight", b + "ssm_conv1d_q.weight", GGML_TYPE_F32, threads, kDin, kDConv);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.k_conv1d.weight", b + "ssm_conv1d_k.weight", GGML_TYPE_F32, threads, kDin, kDConv);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.v_conv1d.weight", b + "ssm_conv1d_v.weight", GGML_TYPE_F32, threads, kDin, kDConv);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.f_proj.weight", b + "ssm_f_a.weight", GGML_TYPE_Q8_0, threads, kDin, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.g_proj.weight", b + "ssm_g_a.weight", GGML_TYPE_Q8_0, threads, kDin, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.b_proj.weight", b + "ssm_beta.weight", GGML_TYPE_F32, threads, kH, kN);
                writer.write_tensor(b + "ssm_a", reinterpret_cast<const uint8_t*>(kda_a_exp.data()),
                                    kda_a_exp.size() * 4, hash_log_path);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.dt_bias", b + "ssm_dt.bias", GGML_TYPE_F32, threads, 1, kDin);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.o_norm.weight", b + "ssm_norm.weight", GGML_TYPE_F32, threads, 1, kD);
            } else {
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_a_proj.weight", b + "attn_q_a.weight", GGML_TYPE_Q8_0, threads, kLq, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_a_layernorm.weight", b + "attn_q_a_norm.weight", GGML_TYPE_F32, threads, 1, kLq);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.q_b_proj.weight", b + "attn_q_b.weight", GGML_TYPE_Q8_0, threads, kH * kDk, kLq);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.kv_a_proj_with_mqa.weight", b + "attn_kv_a_mqa.weight", GGML_TYPE_Q8_0, threads, kRow, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.kv_a_layernorm.weight", b + "attn_kv_a_norm.weight", GGML_TYPE_F32, threads, 1, kLkv);
                {
                    std::vector<uint8_t> qk(row_bytes(GGML_TYPE_Q8_0, kDn) * (uint64_t) (kH * kLkv));
                    quantize_2d_mt(GGML_TYPE_Q8_0, mla_kb.data(), qk.data(), kH * kLkv, kDn, nullptr, threads);
                    writer.write_tensor(b + "attn_k_b.weight", qk.data(), qk.size(), hash_log_path);
                    std::vector<uint8_t> qv(row_bytes(GGML_TYPE_Q8_0, kLkv) * (uint64_t) (kH * kDv));
                    quantize_2d_mt(GGML_TYPE_Q8_0, mla_vb.data(), qv.data(), kH * kDv, kLkv, nullptr, threads);
                    writer.write_tensor(b + "attn_v_b.weight", qv.data(), qv.size(), hash_log_path);
                }
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.g_proj.weight", b + "attn_gate.weight", GGML_TYPE_F32, threads, kH, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "attention.dense.weight", b + "attn_output.weight", GGML_TYPE_Q8_0, threads, kN, kH * kDv);
            }

            if (il < kFirstDense) {
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.gate_proj.weight", b + "ffn_gate.weight", GGML_TYPE_Q8_0, threads, kDenseFF, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.up_proj.weight", b + "ffn_up.weight", GGML_TYPE_Q8_0, threads, kDenseFF, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.down_proj.weight", b + "ffn_down.weight", GGML_TYPE_Q8_0, threads, kN, kDenseFF);
            } else {
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.gate.weight", b + "ffn_gate_inp.weight", GGML_TYPE_F32, threads, kE, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.gate.expert_bias", b + "exp_probs_b.bias", GGML_TYPE_F32, threads, 1, kE);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.shared_experts.gate_proj.weight", b + "ffn_gate_shexp.weight", GGML_TYPE_Q8_0, threads, kShFF, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.shared_experts.up_proj.weight", b + "ffn_up_shexp.weight", GGML_TYPE_Q8_0, threads, kShFF, kN);
                convert_dense_tensor(st, writer, hash_log_path, p + "mlp.shared_experts.down_proj.weight", b + "ffn_down_shexp.weight", GGML_TYPE_Q8_0, threads, kN, kShFF);

                // Compute layer-average imatrix fallback for any expert with cnt == 0
                std::vector<float> avg_gu((size_t) kN, 1.0f), avg_dn((size_t) kMoeFF, 1.0f);
                uint64_t tot_cnt = 0;
                std::vector<double> sum_gu((size_t) kN, 0.0), sum_dn((size_t) kMoeFF, 0.0);
                for (int e = 0; e < kE; ++e) {
                    const size_t kidx = (size_t) il * (size_t) kE + (size_t) e;
                    if (imx.cnt[kidx] == 0) continue;
                    tot_cnt += imx.cnt[kidx];
                    for (int64_t j = 0; j < kN; ++j) sum_gu[(size_t) j] += imx.gu[kidx * (size_t) kN + (size_t) j];
                    for (int64_t j = 0; j < kMoeFF; ++j) sum_dn[(size_t) j] += imx.dn[kidx * (size_t) kMoeFF + (size_t) j];
                }
                if (tot_cnt > 0) {
                    for (int64_t j = 0; j < kN; ++j) avg_gu[(size_t) j] = (float) std::max(1e-12, sum_gu[(size_t) j] / (double) tot_cnt);
                    for (int64_t j = 0; j < kMoeFF; ++j) avg_dn[(size_t) j] = (float) std::max(1e-12, sum_dn[(size_t) j] / (double) tot_cnt);
                }

                ggml_type tg, tu, td;
                expert_types_of(il, tg, tu, td);
                const struct { const char* role; const char* proj; ggml_type type; bool is_dn; } roles[3] = {
                    {"gate", "gate_proj", tg, false},
                    {"up",   "up_proj",   tu, false},
                    {"down", "down_proj", td, true},
                };
                for (const auto& R : roles) {
                    const int64_t rows = R.is_dn ? kN : kMoeFF;
                    const int64_t cols = R.is_dn ? kMoeFF : kN;
                    const uint64_t slice = row_bytes(R.type, cols) * (uint64_t) rows;
                    std::vector<uint8_t> dst(slice * (uint64_t) kE);
                    std::atomic<int64_t> next_e{0};
                    std::vector<std::thread> pool;
                    for (int wk = 0; wk < threads; ++wk) {
                        pool.emplace_back([&] {
                            std::vector<float> imw((size_t) cols);
                            for (int64_t e; (e = next_e.fetch_add(1)) < kE;) {
                                const std::string tn = p + "mlp.experts." + std::to_string(e) + "." + R.proj + ".weight";
                                auto v = st.read_f32(tn);
                                const size_t kidx = (size_t) il * (size_t) kE + (size_t) e;
                                const uint64_t c = imx.cnt[kidx];
                                if (c > 0) {
                                    const double* s = R.is_dn ? &imx.dn[kidx * (size_t) kMoeFF] : &imx.gu[kidx * (size_t) kN];
                                    for (int64_t j = 0; j < cols; ++j)
                                        imw[(size_t) j] = (float) std::max(1e-12, s[j] / (double) c);
                                } else {
                                    const auto& fb = R.is_dn ? avg_dn : avg_gu;
                                    std::memcpy(imw.data(), fb.data(), (size_t) cols * sizeof(float));
                                }
                                const size_t got = ggml_quantize_chunk(R.type, v.data(), dst.data() + (uint64_t) e * slice,
                                                                       0, rows, cols, imw.data());
                                if (got != slice) die("expert quant size mismatch");
                            }
                        });
                    }
                    for (auto& x : pool) x.join();
                    writer.write_tensor(b + "ffn_" + R.role + "_exps.weight", dst.data(), dst.size(), hash_log_path);
                }
            }
            const double t_q = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_q0).count();

            // Checkpoint layer imatrix first, then atomically commit hidden state (with layer index header)
            if (il >= kFirstDense) imx.save_layer(imx_path, (uint32_t) il);
            save_hidden_state(hidden_path, H_X, (int64_t) il);

            if (il < kFirstDense) {
                std::fprintf(stderr, "  LAYER %2d (%s dense) rms=%.4f cal=%.2fs quant=%.1fs\n",
                             il, full_attn ? "MLA" : "KDA", rms, t_cal, t_q);
            } else {
                ggml_type tg, tu, td;
                expert_types_of(il, tg, tu, td);
                std::fprintf(stderr, "  LAYER %2d (%s %s/%s/%s) rms=%.4f seen=%d/512 min=%llu max=%llu cal=%.2fs quant=%.1fs\n",
                             il, full_attn ? "MLA" : "KDA",
                             ggml_type_name(tg), ggml_type_name(tu), ggml_type_name(td),
                             rms, seen_experts,
                             (unsigned long long) (seen_experts ? min_hit : 0),
                             (unsigned long long) max_hit, t_cal, t_q);
            }
            std::printf("OK LAYER %d\n", il);
            std::fflush(stdout);
        } else if (cmd == "CLOSE_SHARD") {
            std::string sh;
            iss >> sh;
            st.close_shard(sh);
            std::printf("OK CLOSE_SHARD %s\n", sh.c_str());
            std::fflush(stdout);
        } else if (cmd == "HEAD") {
            auto norm_w = st.read_f32("model.norm.weight");
            writer.write_tensor("output_norm.weight", reinterpret_cast<const uint8_t*>(norm_w.data()),
                                norm_w.size() * 4, hash_log_path);
            auto lm_w = st.read_f32("lm_head.weight");
            // Evaluate exact FP8 calibration cross-entropy on the first 4 sequences (2044 next-token predictions)
            // as an end-to-end numerical sanity check of our 72-layer FP8 forward pass!
            if (n_trunk == 72) {
                gpu.upload_vec(norm_w, gpu.w_attn_norm);
                // Compute logits for up to 4 sequences in chunks of 256 rows of lm_head
                const uint32_t eval_seqs = std::min<uint32_t>(4, N_seq);
                GpuBuf d_lm;
                d_lm.ensure((size_t) kVocab * kN * 4);
                CUDA_CHECK(cudaMemcpy(d_lm.ptr, lm_w.data(), lm_w.size() * 4, cudaMemcpyHostToDevice));
                GpuBuf d_log;
                d_log.ensure((size_t) L * kVocab * 4);
                std::vector<float> h_log((size_t) L * kVocab);
                double nll = 0.0;
                int64_t n_pred = 0, n_top1 = 0;
                for (uint32_t seq = 0; seq < eval_seqs; ++seq) {
                    const size_t tok0 = (size_t) seq * L;
                    CUDA_CHECK(cudaMemcpy(gpu.d_x.ptr, H_X.data() + tok0 * (size_t) kN,
                                          (size_t) L * kN * 4, cudaMemcpyHostToDevice));
                    sx::rms_norm(gpu.d_x.as<float>(), gpu.w_attn_norm.as<float>(), gpu.d_cur.as<float>(),
                                 (int) L, (int) kN, kEps, gpu.stream);
                    gpu.gemm(gpu.d_cur.as<float>(), d_lm.as<float>(), d_log.as<float>(), (int) L, (int) kVocab, (int) kN);
                    CUDA_CHECK(cudaMemcpyAsync(h_log.data(), d_log.ptr, h_log.size() * 4, cudaMemcpyDeviceToHost, gpu.stream));
                    CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
                    for (uint32_t t = 0; t + 1 < L; ++t) {
                        const int32_t target = cal_tokens[tok0 + t + 1];
                        const float* row = h_log.data() + (size_t) t * kVocab;
                        float mx = row[0];
                        int32_t best = 0;
                        for (int32_t v = 1; v < kVocab; ++v) {
                            if (row[v] > mx) { mx = row[v]; best = v; }
                        }
                        double sum_e = 0.0;
                        for (int32_t v = 0; v < kVocab; ++v) sum_e += std::exp((double) (row[v] - mx));
                        const double logp = (double) (row[target] - mx) - std::log(sum_e);
                        nll -= logp;
                        if (best == target) ++n_top1;
                        ++n_pred;
                    }
                }
                const double ppl = std::exp(nll / (double) n_pred);
                std::fprintf(stderr, "  FP8 CALIBRATION SANITY CHECK (%lld tokens): NLL=%.4f, PPL=%.3f, top1=%.1f%%\n",
                             (long long) n_pred, nll / (double) n_pred, ppl, 100.0 * (double) n_top1 / (double) n_pred);
            }
            std::vector<uint8_t> q(row_bytes(GGML_TYPE_Q8_0, kN) * (uint64_t) kVocab);
            quantize_2d_mt(GGML_TYPE_Q8_0, lm_w.data(), q.data(), kVocab, kN, nullptr, threads);
            writer.write_tensor("output.weight", q.data(), q.size(), hash_log_path);
            imx.save(imx_path);
            imx.write_expert_profile(profile_path);
            std::printf("OK HEAD\n");
            std::fflush(stdout);
        } else if (cmd == "FINALIZE") {
            st.close_all();
            writer.finalize_and_verify();
            std::printf("OK FINALIZE\n");
            std::fflush(stdout);
        } else if (cmd == "QUIT") {
            st.close_all();
            std::printf("OK QUIT\n");
            std::fflush(stdout);
            break;
        } else {
            die("unknown command: " + cmd);
        }
    }
    return 0;
}
