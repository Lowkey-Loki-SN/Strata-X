// moex/tools/mistral5/convert_gguf.cpp - Mistral 5 (NemoChonk Nano & Flash) consolidated safetensors
// into lossless strata-x GGUF set (general.architecture = "mistral5") + optional standalone vision.safetensors.
//
//   convert_gguf_mistral5 --model DIR --out PREFIX [--vision-out FILE] [--layers N] [--no-mtp]
//                         [--split-gb 48] [--threads N] [--dry-run]
//
// Lossless conversions:
//   - Routed experts (layers.L.experts.E.w{1,2}.{weight,weight_scale}, mtp_layers.0.experts.E.w{1,2}.*):
//     OCP packed MXFP4 (U8 [rows, K/2] interleaved nibbles + U8 [rows, K/32] E8M0 scales) bit-repacked
//     losslessly into ggml GGML_TYPE_MXFP4 ([K, rows, E]) as blk.B.ffn_up_exps.weight and blk.B.ffn_down_exps.weight
//     (non-gated 2-matrix layout; no ffn_gate_exps.weight).
//   - Dense weights paired with F32 power-of-two qscale_weight (Sparse MQA, DSA wq_b, dense FFN, shared experts,
//     mtp_linear): quantized to OCP FP8 E4M3FN with qscale_weight and stored as exact BF16 values so strata-x's
//     bf16_pack_fp8_block packs them bit-for-bit into kDtFP8 (48% smaller, exact arithmetic).
//   - Unscaled dense projections (GDP, latent MoE projections, router, token_embd, output): stored verbatim as BF16.
//   - Norms, biases, wide-residual logits, GDP A_log/dt_bias, stacked conv1d [4, C]: stored as F32.
//   - Optional --vision-out FILE: extracts vision_encoder.*, pre_mm_projector_norm.*, patch_merger.*,
//     vision_language_adapter.* verbatim into a standalone safetensors file for Mistral5Vision.
//
// Follows mistral/Mistral5-NemoChonk-Preview (Apache-2.0) sublayer-to-block fusion and quantization semantics.
#include "ggml.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/x/json_lite.hpp"
#include "strata/x/safetensors.hpp"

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
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace st = strata::st;
namespace js = strata::json;

namespace {

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "convert_gguf_mistral5: %s\n", m.c_str());
    std::exit(1);
}

constexpr uint64_t kAlign = 4096;

uint64_t fnv(const uint8_t* p, uint64_t n, uint64_t h = 1469598103934665603ull) {
    for (uint64_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

std::string read_text(const std::string& p) {
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) die("cannot open " + p);
    struct stat sb {};
    if (::fstat(fd, &sb) != 0) die("fstat failed: " + p);
    std::string out((size_t) sb.st_size, '\0');
    size_t got = 0;
    while (got < out.size()) {
        ssize_t r = ::pread(fd, out.data() + got, out.size() - got, (off_t) got);
        if (r <= 0) die("short read: " + p);
        got += (size_t) r;
    }
    ::close(fd);
    return out;
}

void write_all(int fd, const void* p, uint64_t n) {
    const uint8_t* c = static_cast<const uint8_t*>(p);
    while (n) {
        const ssize_t w = ::write(fd, c, (size_t) std::min<uint64_t>(n, 1u << 30));
        if (w <= 0) die("short write");
        c += w;
        n -= (uint64_t) w;
    }
}

// ------------------------------------------------------------------------------------------------ FP8 E4M3FN / BF16

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);   // NaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

// Round float32 to OCP FP8 E4M3FN (max 448.0, subnormal step 2^-9) using RTNE, returning exact float32 value.
inline float round_e4m3fn_rtne(float x) {
    const bool neg = std::signbit(x);
    float ax = std::fabs(x);
    if (ax > 448.0f) ax = 448.0f;
    float out = 0.0f;
    if (ax < 0.015625f) {   // subnormal (< 2^-6): multiples of 2^-9
        out = std::nearbyint(ax * 512.0f) * (1.0f / 512.0f);
    } else {
        int exp = 0;
        const float mant = std::frexp(ax, &exp);   // mant in [0.5, 1.0), ax = mant * 2^exp
        float m_round = std::nearbyint((mant * 2.0f - 1.0f) * 8.0f);
        int e_adj = exp - 1;
        if (m_round >= 8.0f) {
            m_round = 0.0f;
            e_adj = exp;
        }
        out = std::ldexp(1.0f + m_round * 0.125f, e_adj);
        if (out > 448.0f) out = 448.0f;
    }
    return neg ? -out : out;
}

inline bool e4m3fn_is_nan(uint8_t c) { return (c & 0x7Fu) == 0x7Fu; }

// Decode OCP FP8 E4M3FN byte to exact float32 (max 448.0, subnormal step 2^-9). 0x7F/0xFF is NaN: the callers refuse it.
inline float e4m3fn_to_f32(uint8_t c) {
    const uint32_t s = (uint32_t) (c & 0x80u) << 24;
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 0x7u;
    if (e == 0u) {
        const float v = (float) m * (1.0f / 512.0f);
        return s ? -v : v;
    }
    if (e4m3fn_is_nan(c)) return std::numeric_limits<float>::quiet_NaN();
    const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Decode an OCP E8M0 scale byte to exact float32: 2^(e - 127), 0 included (2^-127, a subnormal). 255 is NaN: the callers refuse it.
inline float e8m0_to_f32(uint8_t e) {
    const uint32_t bits = e == 255u ? 0x7FC00000u : e == 0u ? 0x00400000u : (uint32_t) e << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// A positive, finite power of two?
inline bool is_pow2(float x) {
    int e = 0;
    return std::isfinite(x) && x > 0.0f && std::frexp(x, &e) == 0.5f;
}

// Dequantize OCP MXFP8 (F8_E4M3 [rows, cols] + power-of-two qscale_weight [qs_m, qs_n]) into exact BF16 values
// (every E4M3FN * 2^k normal value has <= 3 mantissa bits, so BF16 holds it bit-exact for strata-x's kDtFP8 packer).
// Dies on what would not come out exact: a NaN code, a scale that is no power of two over a non-zero weight, a value past
// BF16's range or below its smallest steps (the product is compared in double, which holds every code times every scale).
void dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const float* qscale, int64_t rows, int64_t cols,
                           int64_t qs_m, int64_t qs_n, uint16_t* out_bf16, const std::string& name = "weight") {
    if (qs_m <= 0 || qs_n <= 0 || rows % qs_m != 0 || cols % qs_n != 0)
        die("MXFP8 qscale_weight shape does not divide weight [rows, cols]");
    const int64_t bm = rows / qs_m;
    const int64_t bn = cols / qs_n;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* wr = w_fp8 + r * cols;
        const float* sr = qscale + (r / bm) * qs_n;
        uint16_t* dr = out_bf16 + r * cols;
        for (int64_t b = 0; b < qs_n; ++b) {
            const float sc = sr[b];
            const bool sc_ok = is_pow2(sc);
            const int64_t c0 = b * bn;
            for (int64_t i = 0; i < bn; ++i) {
                const uint8_t c = wr[c0 + i];
                const double v = (c & 0x7Fu) ? (double) e4m3fn_to_f32(c) * (double) sc : (c ? -0.0 : 0.0);
                const uint16_t o = f32_to_bf16_rtne((float) v);
                if (e4m3fn_is_nan(c)) die(name + ": a NaN weight");
                if ((c & 0x7Fu) && !sc_ok) die(name + ": a scale that is not a power of two");
                if ((double) bf16_to_f32(o) != v) die(name + ": a value BF16 does not hold exactly");
                dr[c0 + i] = o;
            }
        }
    }
}

// Quantize BF16 weight [rows, cols] with power-of-two F32 qscale_weight [qs_m, qs_n] (broadcast by
// bm = rows / qs_m, bn = cols / qs_n, matching ref/model.py) into exact OCP E4M3FN * scale values stored as exact BF16
// (so strata-x's bf16_pack_fp8_block recovers the exact E4M3 + E8M0 kDtFP8 matrix).  A weight past FP8's range at its scale
// saturates.  Dies on a weight that is no finite number, a scale that is no power of two over a non-zero weight, and a result
// BF16 does not hold exactly.  In double, which holds each quotient and product here (a scale's own reciprocal may not fit
// FP32).
void quant_bf16_with_qscale_to_fp8_bf16(const uint16_t* w_bf16, const float* qscale, int64_t rows, int64_t cols,
                                        int64_t qs_m, int64_t qs_n, uint16_t* out_bf16, const std::string& name = "weight") {
    if (qs_m <= 0 || qs_n <= 0 || rows % qs_m != 0 || cols % qs_n != 0)
        die("qscale_weight shape does not divide weight [rows, cols]");
    const int64_t bm = rows / qs_m;
    const int64_t bn = cols / qs_n;
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t* wr = w_bf16 + r * cols;
        const float* sr = qscale + (r / bm) * qs_n;
        uint16_t* dr = out_bf16 + r * cols;
        for (int64_t b = 0; b < qs_n; ++b) {
            const float sc = sr[b];
            const bool sc_ok = is_pow2(sc);
            const int64_t c0 = b * bn;
            for (int64_t i = 0; i < bn; ++i) {
                const float v = bf16_to_f32(wr[c0 + i]);
                if (!std::isfinite(v)) die(name + ": a weight that is not a finite number");
                if (v == 0.0f) {   // (either sign, whatever the scale)
                    dr[c0 + i] = wr[c0 + i];
                    continue;
                }
                if (!sc_ok) die(name + ": a scale that is not a power of two");
                const double x = std::min(std::max((double) v / (double) sc, -448.0), 448.0);
                const double q = (double) round_e4m3fn_rtne((float) x) * (double) sc;
                const uint16_t o = f32_to_bf16_rtne((float) q);
                if ((double) bf16_to_f32(o) != q) die(name + ": a value BF16 does not hold exactly");
                dr[c0 + i] = o;
            }
        }
    }
}

// Lossless bit-repack of OCP MXFP4 (w: U8 [rows, K/2] with even in low nibble, odd in high nibble;
// s: U8 [rows, K/32] E8M0) into ggml block_mxfp4 ([rows, K/32] of { uint8_t e; uint8_t qs[16]; }
// where qs[j] = code(j) | (code(j+16) << 4)). Dies on the scale byte 255 (NaN).
void repack_mxfp4_ocp_to_ggml(const uint8_t* w, const uint8_t* s, int64_t rows, int64_t k, uint8_t* dst,
                              const std::string& name = "weight") {
    if (k % 32 != 0) die("MXFP4 K not divisible by 32");
    const int64_t nb = k / 32;
    const int64_t half_k = k / 2;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* wr = w + r * half_k;
        const uint8_t* sr = s + r * nb;
        uint8_t* dr = dst + r * nb * 17;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* wb = wr + b * 16;
            uint8_t* db = dr + b * 17;
            if (sr[b] == 255u) die(name + ": a block whose scale is NaN");
            db[0] = sr[b];
            // Unpack 32 nibbles: codes[2*i] = wb[i] & 0x0F, codes[2*i+1] = wb[i] >> 4
            // Repack: db[1 + j] = codes[j] | (codes[j + 16] << 4)
            // For j = 2*m:   codes[2*m]   = wb[m] & 0xF,  codes[2*m+16] = wb[m+8] & 0xF
            // For j = 2*m+1: codes[2*m+1] = wb[m] >> 4,   codes[2*m+17] = wb[m+8] >> 4
            for (int m = 0; m < 8; ++m) {
                const uint8_t lo = wb[m];
                const uint8_t hi = wb[m + 8];
                db[1 + 2 * m] = (uint8_t) ((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                db[1 + 2 * m + 1] = (uint8_t) ((lo >> 4) | (hi & 0xF0u));
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ params.json

struct BlockMap {
    int block_idx = 0;
    int sub_mixer = -1;
    int sub_ffn = -1;
    bool is_mqa = false;   // true: Sparse MQA, false: GDP
    int ffn_type = 0;      // 0: none, 1: dense, 2: moe
};

struct Params {
    int64_t dim = 0, hidden_dim = 0, vocab_size = 0, max_ctx = 1048576;
    int64_t n_heads = 0, n_kv_heads = 1, head_dim = 256;
    float rms_eps = 1e-5f;
    // GDP
    int64_t gdp_heads = 0, gdp_dk = 128, gdp_dv = 64, gdp_conv = 4, gdp_hh = 3;
    float gdp_decay_lb = 0.0f;   // 0.0 = none; < 0.0 = clamp (e.g. -20.0)
    // DSA
    int64_t idx_heads = 0, idx_dim = 128, idx_topk = 2048;
    float idx_norm_eps = 1e-6f;
    bool fp8_indexer = true, fp8_kv_cache = true;
    // Wide residual
    int64_t n_res = 3;
    float max_forget = 0.1f;
    // MoE
    int64_t n_expert = 512, n_used = 10, n_ff_exp = 0, n_ex = 0, n_shared = 1;
    float routed_scale = 3.16f, relu2_clamp = 16.0f;
    bool bias_on_logits = false;
    bool has_pruned_experts = false;
    std::map<int, int64_t> pruned_ff_exp;   // fused block_idx -> narrowed expert hidden dim (ml5_mxfp4_pruned_v1)
    int64_t ff_exp_of(int bi) const {
        auto it = pruned_ff_exp.find(bi);
        return it != pruned_ff_exp.end() ? it->second : n_ff_exp;
    }
    // MTP
    bool has_mtp = false, mtp_is_moe = true, mtp_shortcut = false;
    bool mtp_fp8_indexer = true, mtp_fp8_kv_cache = false;
    int64_t mtp_layers = 0, mtp_depth = 3;
    std::string pattern;
    std::vector<BlockMap> blocks;
};

static int64_t jint(const js::Value& o, const char* k, int64_t def = -1, bool req = true) {
    const js::Value* v = o.find(k);
    if (!v || !v->is_num()) {
        if (req) die(std::string("params.json missing ") + k);
        return def;
    }
    return v->is_int ? v->i : (int64_t) v->num;
}

static float jflt(const js::Value& o, const char* k, float def = 0.0f, bool req = false) {
    const js::Value* v = o.find(k);
    if (!v || !v->is_num()) {
        if (req) die(std::string("params.json missing ") + k);
        return def;
    }
    return (float) v->num;
}

static bool jbool(const js::Value& o, const char* k, bool def = false) {
    const js::Value* v = o.find(k);
    if (!v || !v->is_bool()) return def;
    return v->b;
}

Params load_params(const std::string& dir) {
    std::string txt = read_text(dir + "/params.json");
    js::Value root;
    std::string err;
    if (!js::parse(txt.data(), txt.size(), root, err) || !root.is_obj())
        die("params.json parse error: " + err);
    Params p;
    p.dim = jint(root, "dim");
    p.hidden_dim = jint(root, "hidden_dim");
    p.vocab_size = jint(root, "vocab_size");
    p.max_ctx = std::max<int64_t>(jint(root, "max_position_embeddings", 0, false),
                                  jint(root, "max_seq_len", 1048576, false));
    p.n_heads = jint(root, "n_heads");
    p.n_kv_heads = jint(root, "n_kv_heads", 1, false);
    p.head_dim = jint(root, "head_dim", 256, false);
    p.rms_eps = jflt(root, "norm_eps", 1e-5f);
    p.relu2_clamp = jflt(root, "squared_relu_tanh_clamp_scale", 16.0f);

    const js::Value* pat = root.find("hybrid_layer_pattern");
    if (!pat || !pat->is_str() || pat->str.empty()) die("params.json missing hybrid_layer_pattern");
    p.pattern = pat->str;
    int bi = -1;
    for (int si = 0; si < (int) p.pattern.size(); ++si) {
        const char ch = p.pattern[(size_t) si];
        if (ch == 'M' || ch == '*') {
            ++bi;
            p.blocks.push_back(BlockMap{bi, si, -1, ch == '*', 0});
        } else if (ch == '-' || ch == 'E') {
            if (bi < 0 || p.blocks.back().ffn_type != 0) die("malformed hybrid_layer_pattern");
            p.blocks.back().sub_ffn = si;
            p.blocks.back().ffn_type = (ch == '-') ? 1 : 2;
        } else {
            die(std::string("unexpected symbol in hybrid_layer_pattern: ") + ch);
        }
    }

    if (const js::Value* gdp = root.find("gdp"); gdp && gdp->is_obj()) {
        p.gdp_heads = jint(*gdp, "n_qk_heads");
        p.gdp_dk = jint(*gdp, "qk_head_dim", 128, false);
        p.gdp_dv = jint(*gdp, "v_head_dim", 64, false);
        p.gdp_conv = jint(*gdp, "conv_kernel_size", 4, false);
        p.gdp_hh = jint(*gdp, "num_householder", 3, false);
        if (const js::Value* dec = gdp->find("decay"); dec && dec->is_obj()) {
            const js::Value* lb = dec->find("lower_bound");
            if (lb && lb->is_num()) p.gdp_decay_lb = (float) lb->num;
        }
    } else {
        die("params.json missing gdp");
    }

    if (const js::Value* dsa = root.find("dsa"); dsa && dsa->is_obj()) {
        p.idx_heads = jint(*dsa, "n_heads");
        p.idx_dim = jint(*dsa, "head_dim", 128, false);
        p.idx_topk = jint(*dsa, "topk", 2048, false);
        p.idx_norm_eps = jflt(*dsa, "norm_eps", 1e-6f);
        p.fp8_indexer = jbool(*dsa, "fp8_indexer", true);
        p.fp8_kv_cache = jbool(*dsa, "fp8_kv_cache", true);
    } else {
        die("params.json missing dsa");
    }

    if (const js::Value* res = root.find("residual"); res && res->is_obj()) {
        if (const js::Value* wr = res->find("wide_residual"); wr && wr->is_obj()) {
            p.n_res = jint(*wr, "num_residuals", 3, false);
            if (const js::Value* ret = wr->find("retention"); ret && ret->is_obj())
                p.max_forget = jflt(*ret, "max_forget", 0.1f);
        }
    }

    if (const js::Value* moe = root.find("moe"); moe && moe->is_obj()) {
        p.n_expert = jint(*moe, "num_experts");
        p.n_used = jint(*moe, "num_experts_per_tok");
        p.n_ff_exp = jint(*moe, "expert_hidden_dim");
        p.n_ex = jint(*moe, "expert_latent_dim");
        p.n_shared = jint(*moe, "num_shared_experts", 1, false);
        p.routed_scale = jflt(*moe, "routed_scale", 3.16f);
        if (const js::Value* bs = moe->find("router_bias_space"); bs && bs->is_str())
            p.bias_on_logits = (bs->str == "logit");
    } else {
        die("params.json missing moe");
    }

    if (const js::Value* mtp = root.find("mtp"); mtp && mtp->is_obj()) {
        p.mtp_layers = jint(*mtp, "n_layers", 0, false);
        p.mtp_depth = jint(*mtp, "depth", 3, false);
        p.mtp_is_moe = jbool(*mtp, "is_moe", true);
        p.mtp_shortcut = jbool(*mtp, "shortcut_moe", false);
        p.mtp_fp8_indexer = p.fp8_indexer;
        p.mtp_fp8_kv_cache = p.fp8_kv_cache;
        if (const js::Value* mdsa = mtp->find("dsa"); mdsa && mdsa->is_obj()) {
            p.mtp_fp8_indexer = jbool(*mdsa, "fp8_indexer", p.fp8_indexer);
            p.mtp_fp8_kv_cache = jbool(*mdsa, "fp8_kv_cache", false);
        }
        p.has_mtp = p.mtp_layers > 0;
    }

    if (const js::Value* pr = root.find("mxfp4_pruned_experts"); pr && pr->is_obj()) {
        const js::Value* fmt = pr->find("format");
        if (!fmt || !fmt->is_str() || fmt->str != "ml5_mxfp4_pruned_v1")
            die("params.json: unsupported mxfp4_pruned_experts.format");
        const js::Value* blks = pr->find("blocks");
        if (!blks || !blks->is_obj()) die("params.json: mxfp4_pruned_experts missing blocks");
        for (const auto& [k, v] : blks->obj) {
            const int bi = std::atoi(k.c_str());
            if (bi < 0 || bi >= (int) p.blocks.size() || p.blocks[(size_t) bi].ffn_type != 2)
                die("params.json: mxfp4_pruned_experts block " + k + " is not a trunk MoE block");
            if (!v.is_arr() || v.arr.size() != 1 || !v.arr[0].is_arr() || v.arr[0].arr.size() != 2)
                die("params.json: mxfp4_pruned_experts block " + k + " must have a single [E, width] bucket");
            const int64_t be = v.arr[0].arr[0].is_int ? v.arr[0].arr[0].i : (int64_t) v.arr[0].arr[0].num;
            const int64_t bw = v.arr[0].arr[1].is_int ? v.arr[0].arr[1].i : (int64_t) v.arr[0].arr[1].num;
            if (be != p.n_expert || bw <= 0 || bw % 32 != 0 || bw > p.n_ff_exp)
                die("params.json: invalid mxfp4_pruned_experts bucket for block " + k);
            p.pruned_ff_exp[bi] = bw;
            p.has_pruned_experts = true;
        }
    }
    return p;
}

// ------------------------------------------------------------------------------------------------ source checkpoint

struct Src {
    st::Checkpoint ck;
    std::vector<int> fd;
    void open(const std::string& dir) {
        std::string err;
        if (!ck.open(dir, err, false)) die(err);
        fd.assign(ck.files().size(), -1);
        for (size_t f = 0; f < ck.files().size(); ++f) {
            fd[f] = ::open(ck.path((int) f).c_str(), O_RDONLY | O_CLOEXEC);
            if (fd[f] < 0) die("cannot open " + ck.path((int) f));
        }
    }
    ~Src() {
        for (int f : fd)
            if (f >= 0) ::close(f);
    }
    bool has(const std::string& name) const { return ck.find(name) != nullptr; }
    const st::Tensor& t(const std::string& name) const {
        const st::Tensor* p = ck.find(name);
        if (!p) die("missing tensor: " + name);
        return *p;
    }
    void read_raw(const st::Tensor& t, void* dst) const {
        uint8_t* d = static_cast<uint8_t*>(dst);
        uint64_t off = t.offset, n = t.nbytes;
        while (n) {
            const ssize_t r = ::pread(fd[(size_t) t.file], d, (size_t) std::min<uint64_t>(n, 1u << 30), (off_t) off);
            if (r <= 0) die("short pread");
            d += r;
            off += (uint64_t) r;
            n -= (uint64_t) r;
        }
    }
    static bool is_scale(const std::string& name) {
        static const std::string suf = ".qscale_weight";
        return name.size() > suf.size() && name.compare(name.size() - suf.size(), suf.size(), suf) == 0;
    }
    std::vector<float> read_f32(const std::string& name) const {
        const st::Tensor& ts = t(name);
        std::vector<float> out((size_t) ts.numel());
        std::vector<uint8_t> raw(ts.nbytes);
        read_raw(ts, raw.data());
        if (ts.dtype == st::DType::F32) {
            std::memcpy(out.data(), raw.data(), ts.nbytes);
        } else if (ts.dtype == st::DType::BF16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(p[i]);
        } else if ((ts.dtype == st::DType::U8 || ts.dtype == st::DType::F8_E8M0) && is_scale(name)) {   // powers of two
            for (size_t i = 0; i < out.size(); ++i) {
                if (raw[i] == 255u) die(name + ": a NaN scale (E8M0 255)");
                out[i] = e8m0_to_f32(raw[i]);
            }
        } else {
            die(name + ": unsupported dtype for f32 conversion: " + st::dtype_name(ts.dtype));
        }
        return out;
    }
};

// ------------------------------------------------------------------------------------------------ GGUF writer

struct KV {
    std::string key;
    uint32_t type;
    std::vector<uint8_t> val;
};
enum : uint32_t { kU8 = 0, kI8 = 1, kU16 = 2, kI16 = 3, kU32 = 4, kI32 = 5, kF32 = 6, kBool = 7, kStr = 8, kArr = 9 };

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof v);
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Meta {
    std::vector<KV> kv;
    void u16(const std::string& k, uint16_t v) { KV x{k, kU16, {}}; put(x.val, v); kv.push_back(x); }
    void u32(const std::string& k, uint32_t v) { KV x{k, kU32, {}}; put(x.val, v); kv.push_back(x); }
    void i32(const std::string& k, int32_t v) { KV x{k, kI32, {}}; put(x.val, v); kv.push_back(x); }
    void f32(const std::string& k, float v) { KV x{k, kF32, {}}; put(x.val, v); kv.push_back(x); }
    void b(const std::string& k, bool v) { KV x{k, kBool, {}}; x.val.push_back(v ? 1 : 0); kv.push_back(x); }
    void str(const std::string& k, const std::string& v) { KV x{k, kStr, {}}; put_str(x.val, v); kv.push_back(x); }
    void arr_u32(const std::string& k, const std::vector<uint32_t>& v) {
        KV x{k, kArr, {}};
        put<uint32_t>(x.val, kU32);
        put<uint64_t>(x.val, v.size());
        for (uint32_t e : v) put(x.val, e);
        kv.push_back(x);
    }
};

struct OutT {
    std::string name;
    ggml_type type;
    std::vector<int64_t> ne;
    uint64_t nbytes = 0;
    int file = 0;
    uint64_t off = 0;
    std::function<void(uint8_t*)> fill;
    uint64_t hash = 0;
};

std::vector<uint8_t> build_header(const std::vector<KV>& kvs, const std::vector<OutT*>& ts) {
    std::vector<uint8_t> h;
    put<uint32_t>(h, 0x46554747u);
    put<uint32_t>(h, 3u);
    put<uint64_t>(h, ts.size());
    put<uint64_t>(h, kvs.size());
    for (const KV& k : kvs) {
        put_str(h, k.key);
        put<uint32_t>(h, k.type);
        h.insert(h.end(), k.val.begin(), k.val.end());
    }
    for (const OutT* t : ts) {
        put_str(h, t->name);
        put<uint32_t>(h, (uint32_t) t->ne.size());
        for (int64_t d : t->ne) put<uint64_t>(h, (uint64_t) d);
        put<uint32_t>(h, (uint32_t) t->type);
        put<uint64_t>(h, t->off);
    }
    while (h.size() % kAlign) h.push_back(0);
    return h;
}

// Extract vision tensors into standalone safetensors file (exact bytes, zero re-encoding).
void write_vision_safetensors(const Src& src, const std::string& out_path) {
    std::vector<std::string> vnames;
    for (const auto& kv : src.ck.tensors()) {
        const std::string& k = kv.first;
        if (k.rfind("vision_encoder.", 0) == 0 || k.rfind("patch_merger.", 0) == 0 ||
            k.rfind("pre_mm_projector_norm.", 0) == 0 || k.rfind("vision_language_adapter.", 0) == 0) {
            vnames.push_back(k);
        }
    }
    std::sort(vnames.begin(), vnames.end());
    if (vnames.empty()) die("no vision tensors found in checkpoint for --vision-out");

    // Build JSON header
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < vnames.size(); ++i) {
        const st::Tensor& ts = src.t(vnames[i]);
        if (i) hdr += ",";
        hdr += "\"" + vnames[i] + "\":{\"dtype\":\"" + st::dtype_name(ts.dtype) + "\",\"shape\":[";
        for (size_t d = 0; d < ts.shape.size(); ++d) {
            if (d) hdr += ",";
            hdr += std::to_string(ts.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts.nbytes) + "]}";
        off += ts.nbytes;
    }
    hdr += "}";
    while ((8 + hdr.size()) % 64 != 0) hdr.push_back(' ');

    std::string tmp = out_path + ".part";
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) die("cannot open " + tmp);
    uint64_t hlen = hdr.size();
    write_all(fd, &hlen, 8);
    write_all(fd, hdr.data(), hlen);
    std::vector<uint8_t> buf;
    for (const std::string& name : vnames) {
        const st::Tensor& ts = src.t(name);
        buf.resize(ts.nbytes);
        src.read_raw(ts, buf.data());
        write_all(fd, buf.data(), ts.nbytes);
    }
    ::fsync(fd);
    ::close(fd);
    if (::rename(tmp.c_str(), out_path.c_str()) != 0) die("rename failed: " + out_path);
    std::fprintf(stderr, "convert_gguf_mistral5: wrote %zu vision tensors (%.2f GiB) to %s\n",
                 vnames.size(), (double) off / (1024.0 * 1024.0 * 1024.0), out_path.c_str());
}

void self_test_repack() {
    // Verify OCP MXFP4 -> ggml block_mxfp4 nibble mapping on known 32-element block
    uint8_t w[16], s[1] = {127};
    for (int i = 0; i < 16; ++i) w[i] = (uint8_t) (((2 * i) & 0xF) | (((2 * i + 1) & 0xF) << 4));
    uint8_t out[17] = {};
    repack_mxfp4_ocp_to_ggml(w, s, 1, 32, out);
    if (out[0] != 127) die("self-test: scale byte mismatch");
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = out[1 + j] & 0xF;
        const uint8_t hi = out[1 + j] >> 4;
        if (lo != (uint8_t) (j & 0xF) || hi != (uint8_t) ((j + 16) & 0xF))
            die("self-test: nibble repack mismatch at j=" + std::to_string(j));
    }
    // Verify OCP FP8 E4M3FN -> BF16 dequantization on normals, subnormals, max (448), NaN (0x7F/0xFF), and sign
    if (e4m3fn_to_f32(0x00u) != 0.0f || e4m3fn_to_f32(0x7Eu) != 448.0f || e4m3fn_to_f32(0xFEu) != -448.0f ||
        e4m3fn_to_f32(0x01u) != (1.0f / 512.0f) || !std::isnan(e4m3fn_to_f32(0x7Fu)) || !std::isnan(e4m3fn_to_f32(0xFFu)) ||
        !e4m3fn_is_nan(0x7Fu) || !e4m3fn_is_nan(0xFFu) || e4m3fn_is_nan(0x7Eu))
        die("self-test: e4m3fn_to_f32 mismatch");
    // ... and the scale bytes: 2^(e - 127), 0 included
    if (e8m0_to_f32(127) != 1.0f || e8m0_to_f32(1) != std::ldexp(1.0f, -126) || e8m0_to_f32(0) != std::ldexp(1.0f, -127) ||
        !is_pow2(e8m0_to_f32(0)) || !is_pow2(e8m0_to_f32(254)) || is_pow2(e8m0_to_f32(255)) || is_pow2(0.75f) || is_pow2(0.0f))
        die("self-test: e8m0_to_f32 mismatch");
    const uint8_t fp8_in[2] = {0x38u, 0xB9u};   // +1.0, -1.125
    const float qs_in[1] = {0.25f};
    uint16_t bf_out[2] = {};
    dequant_mxfp8_to_bf16(fp8_in, qs_in, 1, 2, 1, 1, bf_out);
    if (bf16_to_f32(bf_out[0]) != 0.25f || bf16_to_f32(bf_out[1]) != -0.28125f)
        die("self-test: dequant_mxfp8_to_bf16 mismatch");
    // ... and BF16 weights rounded to FP8 at their scale: a tie to even, a value past the range, -0, one that is held
    const uint16_t bf_in[4] = {f32_to_bf16_rtne(1.0625f), f32_to_bf16_rtne(-1000.0f), 0x8000u, f32_to_bf16_rtne(-0.28125f)};
    const float qs_one[1] = {1.0f};
    uint16_t bf_q[4] = {};
    quant_bf16_with_qscale_to_fp8_bf16(bf_in, qs_one, 1, 4, 1, 1, bf_q);
    if (bf16_to_f32(bf_q[0]) != 1.0f || bf16_to_f32(bf_q[1]) != -448.0f || bf_q[2] != 0x8000u || bf16_to_f32(bf_q[3]) != -0.28125f)
        die("self-test: quant_bf16_with_qscale_to_fp8_bf16 mismatch");
}

}  // namespace

int main(int argc, char** argv) {
    self_test_repack();
    std::string model_dir, out_prefix, vision_out, model_name;
    int max_layers = -1;
    bool include_mtp = true;
    bool dry_run = false;
    double split_gb = 48.0;
    int threads = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) die(std::string("missing argument after ") + f);
            return argv[++i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--out") out_prefix = need("--out");
        else if (a == "--vision-out") vision_out = need("--vision-out");
        else if (a == "--name") model_name = need("--name");
        else if (a == "--layers") max_layers = std::atoi(need("--layers").c_str());
        else if (a == "--no-mtp") include_mtp = false;
        else if (a == "--split-gb") split_gb = std::atof(need("--split-gb").c_str());
        else if (a == "--threads") threads = std::max(1, std::atoi(need("--threads").c_str()));
        else if (a == "--dry-run") dry_run = true;
        else die("unknown arg: " + a);
    }
    if (model_dir.empty() || (out_prefix.empty() && vision_out.empty())) {
        std::fprintf(stderr,
                     "usage: convert_gguf_mistral5 --model DIR --out PREFIX [--vision-out FILE] [--layers N] "
                     "[--no-mtp] [--split-gb 48] [--threads N] [--dry-run]\n");
        return 1;
    }

    const Params p = load_params(model_dir);
    Src src;
    src.open(model_dir);

    if (!vision_out.empty() && !dry_run) {
        write_vision_safetensors(src, vision_out);
        if (out_prefix.empty()) return 0;
    }

    const int n_blocks_all = (int) p.blocks.size();
    const int n_blocks = (max_layers > 0 && max_layers < n_blocks_all) ? max_layers : n_blocks_all;
    const bool do_mtp = include_mtp && p.has_mtp && src.has("mtp_linear.weight");
    const int n_total_blocks = n_blocks + (do_mtp ? 1 : 0);

    std::fprintf(stderr,
                 "convert_gguf_mistral5: dim=%lld blocks=%d/%d (mtp=%d) heads=%lld/%lld hd=%lld gdp_h=%lld E=%lld "
                 "lat=%lld ff_exp=%lld%s\n",
                 (long long) p.dim, n_blocks, n_blocks_all, do_mtp ? 1 : 0, (long long) p.n_heads,
                 (long long) p.n_kv_heads, (long long) p.head_dim, (long long) p.gdp_heads,
                 (long long) p.n_expert, (long long) p.n_ex, (long long) p.n_ff_exp,
                 p.has_pruned_experts ? (" (pruned=" + std::to_string(p.pruned_ff_exp.size()) + " blocks)").c_str() : "");

    std::vector<OutT> outs;
    outs.reserve(2048);

    // a tensor stored as it is, though the release has a scale for it: a rounding this converter would leave out
    auto no_scale = [&](const std::string& sname) {
        static const std::string suf = ".weight";
        if (sname.size() <= suf.size() || sname.compare(sname.size() - suf.size(), suf.size(), suf) != 0) return;
        const std::string qn = sname.substr(0, sname.size() - suf.size()) + ".qscale_weight";
        if (src.has(qn)) die(qn + ": a scale this converter does not know how to use");
    };
    auto add_f32_1d = [&](const std::string& gname, const std::string& sname, int64_t len) {
        const st::Tensor& ts = src.t(sname);
        no_scale(sname);
        if (ts.numel() != len) die(sname + ": expected numel " + std::to_string(len) + ", got " + std::to_string(ts.numel()));
        OutT o;
        o.name = gname;
        o.type = GGML_TYPE_F32;
        o.ne = {len};
        o.nbytes = (uint64_t) len * 4;
        o.fill = [&src, sname](uint8_t* dst) {
            auto v = src.read_f32(sname);
            std::memcpy(dst, v.data(), v.size() * 4);
        };
        outs.push_back(std::move(o));
    };

    int n_mxfp8_total = 0;
    // marker: the release runs the matrix in BF16 as it is, whatever scale is beside it
    auto add_bf16_2d = [&](const std::string& gname, const std::string& sname, int64_t rows, int64_t cols,
                           const std::string& qscale_name = "", bool* out_fp8 = nullptr, bool marker = false) {
        const st::Tensor& ts = src.t(sname);
        if (qscale_name.empty() && !marker) no_scale(sname);
        if (ts.shape.size() != 2 || ts.shape[0] != rows || ts.shape[1] != cols)
            die(sname + ": shape mismatch");
        const bool is_fp8 = ts.dtype == st::DType::F8_E4M3;
        if (ts.dtype != st::DType::BF16 && !is_fp8)
            die(sname + ": expected BF16 or F8_E4M3, got " + st::dtype_name(ts.dtype));
        const bool has_qs = !qscale_name.empty() && src.has(qscale_name);
        if (is_fp8 && !has_qs) die(sname + ": F8_E4M3 weight missing qscale_weight (" + qscale_name + ")");
        if (is_fp8) ++n_mxfp8_total;
        if (out_fp8) *out_fp8 = is_fp8 || has_qs;
        int64_t qs_m = 0, qs_n = 0;
        if (has_qs) {
            const st::Tensor& qst = src.t(qscale_name);
            if (qst.shape.size() == 2) { qs_m = qst.shape[0]; qs_n = qst.shape[1]; }
            else if (qst.shape.size() == 1 && qst.shape[0] == 1) { qs_m = 1; qs_n = 1; }
            else if (qst.shape.empty() && qst.numel() == 1) { qs_m = 1; qs_n = 1; }
            else die(qscale_name + ": unsupported qscale_weight rank");
            if (qs_m <= 0 || qs_n <= 0 || rows % qs_m != 0 || cols % qs_n != 0)
                die(qscale_name + ": scale shape does not divide weight shape");
        }
        OutT o;
        o.name = gname;
        o.type = GGML_TYPE_BF16;
        o.ne = {cols, rows};   // ggml order: ne0 = cols, ne1 = rows
        o.nbytes = (uint64_t) rows * cols * 2;
        o.fill = [&src, sname, qscale_name, is_fp8, has_qs, rows, cols, qs_m, qs_n](uint8_t* dst) {
            const st::Tensor& wts = src.t(sname);
            if (is_fp8) {
                std::vector<uint8_t> raw((size_t) (rows * cols));
                src.read_raw(wts, raw.data());
                auto qs = src.read_f32(qscale_name);
                if ((int64_t) qs.size() != qs_m * qs_n) die(qscale_name + ": scale numel mismatch");
                dequant_mxfp8_to_bf16(raw.data(), qs.data(), rows, cols, qs_m, qs_n, reinterpret_cast<uint16_t*>(dst), sname);
            } else if (!has_qs) {
                src.read_raw(wts, dst);
            } else {
                std::vector<uint16_t> raw((size_t) (rows * cols));
                src.read_raw(wts, raw.data());
                auto qs = src.read_f32(qscale_name);
                if ((int64_t) qs.size() != qs_m * qs_n) die(qscale_name + ": scale numel mismatch");
                quant_bf16_with_qscale_to_fp8_bf16(raw.data(), qs.data(), rows, cols, qs_m, qs_n,
                                                   reinterpret_cast<uint16_t*>(dst), sname);
            }
        };
        outs.push_back(std::move(o));
    };

    auto add_mxfp4_exps = [&](const std::string& gname, const std::string& prefix, const char* mat,
                              int64_t rows, int64_t k, int64_t E) {
        const uint64_t expert_bytes = (uint64_t) rows * (uint64_t) (k / 32) * 17ull;
        for (int64_t e = 0; e < E; ++e) {   // every expert's shape, before anything is written (--dry-run too)
            const std::string wn = prefix + std::to_string(e) + "." + mat + ".weight";
            const st::Tensor& wt = src.t(wn);
            const st::Tensor& stt = src.t(wn + "_scale");
            if (wt.shape.size() != 2 || wt.shape[0] != rows || wt.shape[1] != k / 2 || stt.shape.size() != 2 ||
                stt.shape[0] != rows || stt.shape[1] != k / 32)
                die(wn + ": shape mismatch (expected " + std::to_string(rows) + " rows of " + std::to_string(k) + " values)");
        }
        OutT o;
        o.name = gname;
        o.type = GGML_TYPE_MXFP4;
        o.ne = {k, rows, E};   // ggml order: ne0 = in_dim, ne1 = out_dim, ne2 = E
        o.nbytes = expert_bytes * (uint64_t) E;
        o.fill = [&src, prefix, mat, rows, k, E, expert_bytes, threads](uint8_t* dst) {
            std::atomic<int64_t> next{0};
            const int nw = std::min<int>(threads, (int) E);
            std::vector<std::thread> pool;
            pool.reserve((size_t) nw);
            for (int wi = 0; wi < nw; ++wi) {
                pool.emplace_back([&]() {
                    std::vector<uint8_t> wbuf((size_t) (rows * (k / 2)));
                    std::vector<uint8_t> sbuf((size_t) (rows * (k / 32)));
                    while (true) {
                        const int64_t e = next.fetch_add(1);
                        if (e >= E) break;
                        const std::string wn = prefix + std::to_string(e) + "." + mat + ".weight";
                        const std::string sn = prefix + std::to_string(e) + "." + mat + ".weight_scale";
                        const st::Tensor& wt = src.t(wn);
                        const st::Tensor& stt = src.t(sn);
                        if (wt.dtype != st::DType::U8 || stt.dtype != st::DType::U8 ||
                            wt.nbytes != wbuf.size() || stt.nbytes != sbuf.size())
                            die(wn + ": unexpected MXFP4 tensor dtype/size");
                        src.read_raw(wt, wbuf.data());
                        src.read_raw(stt, sbuf.data());
                        repack_mxfp4_ocp_to_ggml(wbuf.data(), sbuf.data(), rows, k, dst + (uint64_t) e * expert_bytes, wn);
                    }
                });
            }
            for (auto& th : pool) th.join();
        };
        outs.push_back(std::move(o));
    };

    // Top-level weights
    add_bf16_2d("token_embd.weight", "tok_embeddings.weight", p.vocab_size, p.dim);
    add_f32_1d("wide_readout.read_logit", "wide_residual_readout.read_logit", p.n_res);
    add_f32_1d("output_norm.weight", "norm.weight", p.dim);
    add_bf16_2d("output.weight", "output.weight", p.vocab_size, p.dim);

    std::vector<uint32_t> head_kv_arr((size_t) n_total_blocks, 0u);
    std::vector<uint32_t> ffn_type_arr((size_t) n_total_blocks, 0u);
    std::vector<uint32_t> ff_exp_arr((size_t) n_total_blocks, 0u);
    bool any_gdp_lat_fp8 = false;
    bool any_idx_q_fp8 = false;

    const int64_t q_dim_gdp = p.gdp_heads * p.gdp_dk;
    const int64_t k_dim_gdp = p.gdp_heads * p.gdp_hh * p.gdp_dk;
    const int64_t v_dim_gdp = p.gdp_heads * p.gdp_hh * p.gdp_dv;
    const int64_t o_dim_gdp = p.gdp_heads * p.gdp_dv;
    const int64_t conv_dim_gdp = q_dim_gdp + k_dim_gdp + v_dim_gdp;

    for (int bi = 0; bi < n_blocks; ++bi) {
        const BlockMap& bm = p.blocks[(size_t) bi];
        const std::string gp = "blk." + std::to_string(bi) + ".";
        const std::string sm = "layers." + std::to_string(bm.sub_mixer) + ".";
        head_kv_arr[(size_t) bi] = bm.is_mqa ? (uint32_t) p.n_kv_heads : 0u;
        ffn_type_arr[(size_t) bi] = (uint32_t) bm.ffn_type;

        // Mixer wide-residual + norm
        add_f32_1d(gp + "attn_norm.weight", sm + "attention_norm.weight", p.dim);
        add_f32_1d(gp + "attn_wr_read", sm + "attention_connection.reader.read_logit", p.n_res);
        add_f32_1d(gp + "attn_wr_write", sm + "attention_connection.writer.write_logit", p.n_res);
        add_f32_1d(gp + "attn_wr_ret", sm + "attention_connection.writer.discount.retention_logit", p.n_res);

        if (!bm.is_mqa) {
            // GDP linear attention (MXFP8 on TTGAI Flash; w_decay/w_beta remain verbatim BF16: its model card leaves both
            // untouched, and the scales it has beside them only mark the layers for its loader)
            bool fp8 = false;
            add_bf16_2d(gp + "gdp_wq.weight", sm + "attention.wq.weight", q_dim_gdp, p.dim, sm + "attention.wq.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            add_bf16_2d(gp + "gdp_wk.weight", sm + "attention.wk.weight", k_dim_gdp, p.dim, sm + "attention.wk.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            add_bf16_2d(gp + "gdp_wv.weight", sm + "attention.wv.weight", v_dim_gdp, p.dim, sm + "attention.wv.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            add_bf16_2d(gp + "gdp_wgate.weight", sm + "attention.wo_gate.weight", o_dim_gdp, p.dim, sm + "attention.wo_gate.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            add_bf16_2d(gp + "gdp_wdecay.weight", sm + "attention.w_decay.weight", p.gdp_heads, p.dim, "", nullptr, true);
            add_bf16_2d(gp + "gdp_wbeta.weight", sm + "attention.w_beta.weight", p.gdp_heads * p.gdp_hh, p.dim, "", nullptr, true);
            add_bf16_2d(gp + "gdp_wo.weight", sm + "attention.wo.weight", p.dim, o_dim_gdp, sm + "attention.wo.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            add_f32_1d(gp + "gdp_a_log", sm + "attention.decay.A_log", p.gdp_heads);
            add_f32_1d(gp + "gdp_dt_bias", sm + "attention.decay.dt_bias", p.gdp_heads);
            add_f32_1d(gp + "gdp_o_norm.weight", sm + "attention.o_norm.weight", o_dim_gdp);
            // Stacked causal conv1d [4, conv_dim_gdp] in ggml order (rows = channels, cols = kernel_size)
            const int64_t q_conv_n = q_dim_gdp * p.gdp_conv;
            const int64_t k_conv_n = k_dim_gdp * p.gdp_conv;
            const int64_t v_conv_n = v_dim_gdp * p.gdp_conv;
            if (src.t(sm + "attention.q_conv1d.weight").numel() != q_conv_n ||
                src.t(sm + "attention.k_conv1d.weight").numel() != k_conv_n ||
                src.t(sm + "attention.v_conv1d.weight").numel() != v_conv_n)
                die(sm + "attention.{q,k,v}_conv1d.weight: numel mismatch");
            OutT cv;
            cv.name = gp + "gdp_conv.weight";
            cv.type = GGML_TYPE_F32;
            cv.ne = {p.gdp_conv, conv_dim_gdp};
            cv.nbytes = (uint64_t) conv_dim_gdp * (uint64_t) p.gdp_conv * 4;
            cv.fill = [&src, sm, q_conv_n, k_conv_n, v_conv_n](uint8_t* dst) {
                auto q = src.read_f32(sm + "attention.q_conv1d.weight");
                auto k = src.read_f32(sm + "attention.k_conv1d.weight");
                auto v = src.read_f32(sm + "attention.v_conv1d.weight");
                if ((int64_t) q.size() != q_conv_n || (int64_t) k.size() != k_conv_n || (int64_t) v.size() != v_conv_n)
                    die(sm + "attention.{q,k,v}_conv1d.weight: read numel mismatch");
                std::memcpy(dst, q.data(), q.size() * 4);
                std::memcpy(dst + q.size() * 4, k.data(), k.size() * 4);
                std::memcpy(dst + (q.size() + k.size()) * 4, v.data(), v.size() * 4);
            };
            outs.push_back(std::move(cv));
        } else {
            // Sparse MQA + DSA Indexer
            add_bf16_2d(gp + "attn_q.weight", sm + "attention.wq.weight", p.n_heads * p.head_dim, p.dim, sm + "attention.wq.qscale_weight");
            add_bf16_2d(gp + "attn_k.weight", sm + "attention.wk.weight", p.n_kv_heads * p.head_dim, p.dim, sm + "attention.wk.qscale_weight");
            add_bf16_2d(gp + "attn_v.weight", sm + "attention.wv.weight", p.n_kv_heads * p.head_dim, p.dim, sm + "attention.wv.qscale_weight");
            add_bf16_2d(gp + "attn_output.weight", sm + "attention.wo.weight", p.dim, p.n_heads * p.head_dim, sm + "attention.wo.qscale_weight");
            add_f32_1d(gp + "idx_q_norm.weight", sm + "attention.indexer.q_input_norm.weight", p.dim);
            add_f32_1d(gp + "idx_q_norm.bias", sm + "attention.indexer.q_input_norm.bias", p.dim);
            bool idx_fp8 = false;
            add_bf16_2d(gp + "idx_wq_b.weight", sm + "attention.indexer.wq_b.weight", p.idx_heads * p.idx_dim, p.dim,
                        sm + "attention.indexer.wq_b.qscale_weight", &idx_fp8);
            any_idx_q_fp8 |= idx_fp8;
            add_bf16_2d(gp + "idx_wk.weight", sm + "attention.indexer.wk.weight", p.idx_dim, p.dim);
            add_f32_1d(gp + "idx_k_norm.weight", sm + "attention.indexer.k_norm.weight", p.idx_dim);
            add_f32_1d(gp + "idx_k_norm.bias", sm + "attention.indexer.k_norm.bias", p.idx_dim);
            add_bf16_2d(gp + "idx_wproj.weight", sm + "attention.indexer.weights_proj.weight", p.idx_heads, p.dim);
        }

        if (bm.ffn_type == 1) {
            // Dense clamped ReLU^2 FFN (lives under layers.{sub_ffn}.*)
            const std::string sf = "layers." + std::to_string(bm.sub_ffn) + ".";
            add_f32_1d(gp + "ffn_norm.weight", sf + "ffn_norm.weight", p.dim);
            add_f32_1d(gp + "ffn_wr_read", sf + "ffn_connection.reader.read_logit", p.n_res);
            add_f32_1d(gp + "ffn_wr_write", sf + "ffn_connection.writer.write_logit", p.n_res);
            add_f32_1d(gp + "ffn_wr_ret", sf + "ffn_connection.writer.discount.retention_logit", p.n_res);
            add_bf16_2d(gp + "ffn_up.weight", sf + "ffn.ffn.w1.weight", p.hidden_dim, p.dim, sf + "ffn.ffn.w1.qscale_weight");
            add_bf16_2d(gp + "ffn_down.weight", sf + "ffn.ffn.w2.weight", p.dim, p.hidden_dim, sf + "ffn.ffn.w2.qscale_weight");
        } else if (bm.ffn_type == 2) {
            // Shortcut Latent MoE (merged into layers.{sub_mixer}.* in Mistral's checkpoint; fallback to sub_ffn if separate)
            const std::string sf = src.has(sm + "gate.weight") ? sm : ("layers." + std::to_string(bm.sub_ffn) + ".");
            add_f32_1d(gp + "ffn_norm.weight", sf + "ffn_norm.weight", p.dim);
            add_f32_1d(gp + "ffn_wr_read", sf + "ffn_connection.reader.read_logit", p.n_res);
            add_f32_1d(gp + "ffn_wr_write", sf + "ffn_connection.writer.write_logit", p.n_res);
            add_f32_1d(gp + "ffn_wr_ret", sf + "ffn_connection.writer.discount.retention_logit", p.n_res);
            add_f32_1d(gp + "sc_norm.weight", sf + "shortcut_moe_pre_norm.weight", p.dim);
            add_f32_1d(gp + "sc_wr_read", sf + "shortcut_moe_reader.read_logit", p.n_res);
            add_bf16_2d(gp + "ffn_gate_inp.weight", sf + "gate.weight", p.n_expert, p.dim);
            add_f32_1d(gp + "exp_probs_b.bias", sf + "router_biases", p.n_expert);
            bool fp8 = false;
            add_bf16_2d(gp + "ffn_down_lat.weight", sf + "routed_expert_down_proj.weight", p.n_ex, p.dim,
                        sf + "routed_expert_down_proj.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            add_f32_1d(gp + "ffn_lat_norm.weight", sf + "routed_expert_norm.weight", p.n_ex);
            add_bf16_2d(gp + "ffn_up_lat.weight", sf + "routed_expert_up_proj.weight", p.dim, p.n_ex,
                        sf + "routed_expert_up_proj.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            if (p.n_shared > 0) {
                add_bf16_2d(gp + "ffn_up_shexp.weight", sf + "shared_experts.w1.weight", p.n_ff_exp * p.n_shared, p.dim,
                            sf + "shared_experts.w1.qscale_weight");
                add_bf16_2d(gp + "ffn_down_shexp.weight", sf + "shared_experts.w2.weight", p.dim, p.n_ff_exp * p.n_shared,
                            sf + "shared_experts.w2.qscale_weight");
            }
            const int64_t ff_b = p.ff_exp_of(bi);
            ff_exp_arr[(size_t) bi] = (uint32_t) ff_b;
            add_mxfp4_exps(gp + "ffn_up_exps.weight", sf + "experts.", "w1", ff_b, p.n_ex, p.n_expert);
            add_mxfp4_exps(gp + "ffn_down_exps.weight", sf + "experts.", "w2", p.n_ex, ff_b, p.n_expert);
        }
    }

    if (do_mtp) {
        const int bi = n_blocks;
        const std::string gp = "blk." + std::to_string(bi) + ".";
        const std::string sm = "mtp_layers.0.";
        head_kv_arr[(size_t) bi] = (uint32_t) p.n_kv_heads;
        ffn_type_arr[(size_t) bi] = p.mtp_is_moe ? 2u : 1u;

        add_f32_1d("nextn.enorm.weight", "mtp_norm_e.weight", p.dim);
        add_f32_1d("nextn.hnorm.weight", "mtp_norm_h.weight", p.dim);
        add_bf16_2d("nextn.eh_proj.weight", "mtp_linear.weight", p.dim, 2 * p.dim, "mtp_linear.qscale_weight");
        add_f32_1d("nextn.shared_head_norm.weight", "mtp_norm.weight", p.dim);

        add_f32_1d(gp + "attn_norm.weight", sm + "attention_norm.weight", p.dim);
        add_bf16_2d(gp + "attn_q.weight", sm + "attention.wq.weight", p.n_heads * p.head_dim, p.dim, sm + "attention.wq.qscale_weight");
        add_bf16_2d(gp + "attn_k.weight", sm + "attention.wk.weight", p.n_kv_heads * p.head_dim, p.dim, sm + "attention.wk.qscale_weight");
        add_bf16_2d(gp + "attn_v.weight", sm + "attention.wv.weight", p.n_kv_heads * p.head_dim, p.dim, sm + "attention.wv.qscale_weight");
        add_bf16_2d(gp + "attn_output.weight", sm + "attention.wo.weight", p.dim, p.n_heads * p.head_dim, sm + "attention.wo.qscale_weight");
        add_f32_1d(gp + "idx_q_norm.weight", sm + "attention.indexer.q_input_norm.weight", p.dim);
        add_f32_1d(gp + "idx_q_norm.bias", sm + "attention.indexer.q_input_norm.bias", p.dim);
        add_bf16_2d(gp + "idx_wq_b.weight", sm + "attention.indexer.wq_b.weight", p.idx_heads * p.idx_dim, p.dim,
                    sm + "attention.indexer.wq_b.qscale_weight");
        add_bf16_2d(gp + "idx_wk.weight", sm + "attention.indexer.wk.weight", p.idx_dim, p.dim);
        add_f32_1d(gp + "idx_k_norm.weight", sm + "attention.indexer.k_norm.weight", p.idx_dim);
        add_f32_1d(gp + "idx_k_norm.bias", sm + "attention.indexer.k_norm.bias", p.idx_dim);
        add_bf16_2d(gp + "idx_wproj.weight", sm + "attention.indexer.weights_proj.weight", p.idx_heads, p.dim);

        add_f32_1d(gp + "ffn_norm.weight", sm + "ffn_norm.weight", p.dim);
        if (p.mtp_is_moe) {
            if (p.mtp_shortcut) add_f32_1d(gp + "sc_norm.weight", sm + "shortcut_moe_pre_norm.weight", p.dim);
            add_bf16_2d(gp + "ffn_gate_inp.weight", sm + "gate.weight", p.n_expert, p.dim);
            add_f32_1d(gp + "exp_probs_b.bias", sm + "router_biases", p.n_expert);
            bool fp8 = false;
            add_bf16_2d(gp + "ffn_down_lat.weight", sm + "routed_expert_down_proj.weight", p.n_ex, p.dim,
                        sm + "routed_expert_down_proj.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            add_f32_1d(gp + "ffn_lat_norm.weight", sm + "routed_expert_norm.weight", p.n_ex);
            add_bf16_2d(gp + "ffn_up_lat.weight", sm + "routed_expert_up_proj.weight", p.dim, p.n_ex,
                        sm + "routed_expert_up_proj.qscale_weight", &fp8);
            any_gdp_lat_fp8 |= fp8;
            if (p.n_shared > 0) {
                add_bf16_2d(gp + "ffn_up_shexp.weight", sm + "shared_experts.w1.weight", p.n_ff_exp * p.n_shared, p.dim,
                            sm + "shared_experts.w1.qscale_weight");
                add_bf16_2d(gp + "ffn_down_shexp.weight", sm + "shared_experts.w2.weight", p.dim, p.n_ff_exp * p.n_shared,
                            sm + "shared_experts.w2.qscale_weight");
            }
            ff_exp_arr[(size_t) bi] = (uint32_t) p.n_ff_exp;
            add_mxfp4_exps(gp + "ffn_up_exps.weight", sm + "experts.", "w1", p.n_ff_exp, p.n_ex, p.n_expert);
            add_mxfp4_exps(gp + "ffn_down_exps.weight", sm + "experts.", "w2", p.n_ex, p.n_ff_exp, p.n_expert);
        } else {
            add_bf16_2d(gp + "ffn_up.weight", sm + "feed_forward.w1.weight", p.hidden_dim, p.dim, sm + "feed_forward.w1.qscale_weight");
            add_bf16_2d(gp + "ffn_down.weight", sm + "feed_forward.w2.weight", p.dim, p.hidden_dim, sm + "feed_forward.w2.qscale_weight");
        }
    }

    // Partition into shards <= split_gb
    const uint64_t cap = (uint64_t) (split_gb * 1e9);
    std::vector<std::vector<OutT*>> shards;
    uint64_t total_bytes = 0;
    for (OutT& o : outs) {
        const uint64_t aligned = (o.nbytes + kAlign - 1) / kAlign * kAlign;
        if (shards.empty() || (shards.back().back()->off + ((shards.back().back()->nbytes + kAlign - 1) / kAlign * kAlign) + aligned > cap)) {
            shards.emplace_back();
            o.off = 0;
        } else {
            const OutT* prev = shards.back().back();
            o.off = prev->off + ((prev->nbytes + kAlign - 1) / kAlign * kAlign);
        }
        o.file = (int) shards.size() - 1;
        shards.back().push_back(&o);
        total_bytes += o.nbytes;
    }

    std::fprintf(stderr, "convert_gguf_mistral5: %zu tensors, %.3f GiB across %zu shard(s)%s\n",
                 outs.size(), (double) total_bytes / (1024.0 * 1024.0 * 1024.0), shards.size(),
                 n_mxfp8_total ? (", " + std::to_string(n_mxfp8_total) + " MXFP8 dense linears -> exact BF16").c_str() : "");
    if (dry_run) return 0;

    // Metadata for shard 0
    const std::string def_name = p.has_pruned_experts ? "Mistral-5-Flash-Pruned-MXFP4"
                                 : (p.dim > 4096 ? "Mistral-5-Flash-MXFP4" : "Mistral-5-Nano-Preview-MXFP4");
    Meta meta0;
    meta0.u32("general.alignment", (uint32_t) kAlign);
    meta0.str("general.architecture", "mistral5");
    meta0.str("general.name", model_name.empty() ? def_name : model_name);
    meta0.u32("mistral5.vocab_size", (uint32_t) p.vocab_size);
    meta0.u32("mistral5.context_length", (uint32_t) p.max_ctx);
    meta0.u32("mistral5.embedding_length", (uint32_t) p.dim);
    meta0.u32("mistral5.block_count", (uint32_t) n_total_blocks);
    meta0.u32("mistral5.nextn_predict_layers", do_mtp ? 1u : 0u);
    meta0.u32("mistral5.nextn_depth", (uint32_t) p.mtp_depth);
    meta0.u32("mistral5.feed_forward_length", (uint32_t) p.hidden_dim);
    meta0.u32("mistral5.attention.head_count", (uint32_t) p.n_heads);
    meta0.arr_u32("mistral5.attention.head_count_kv", head_kv_arr);
    meta0.u32("mistral5.attention.key_length", (uint32_t) p.head_dim);
    meta0.u32("mistral5.attention.value_length", (uint32_t) p.head_dim);
    meta0.f32("mistral5.attention.layer_norm_rms_epsilon", p.rms_eps);
    meta0.u32("mistral5.attention.indexer.head_count", (uint32_t) p.idx_heads);
    meta0.u32("mistral5.attention.indexer.key_length", (uint32_t) p.idx_dim);
    meta0.u32("mistral5.attention.indexer.top_k", (uint32_t) p.idx_topk);
    meta0.f32("mistral5.attention.indexer.norm_eps", p.idx_norm_eps);
    meta0.b("mistral5.attention.indexer.fp8", p.fp8_indexer);
    meta0.b("mistral5.attention.fp8_kv_cache", p.fp8_kv_cache);
    meta0.u32("mistral5.gdp.head_count", (uint32_t) p.gdp_heads);
    meta0.u32("mistral5.gdp.key_length", (uint32_t) p.gdp_dk);
    meta0.u32("mistral5.gdp.value_length", (uint32_t) p.gdp_dv);
    meta0.u32("mistral5.gdp.conv_kernel", (uint32_t) p.gdp_conv);
    meta0.u32("mistral5.gdp.num_householder", (uint32_t) p.gdp_hh);
    meta0.f32("mistral5.gdp.decay_lower_bound", p.gdp_decay_lb);
    meta0.u32("mistral5.wide_residual.count", (uint32_t) p.n_res);
    meta0.f32("mistral5.wide_residual.max_forget", p.max_forget);
    meta0.arr_u32("mistral5.ffn_layer_types", ffn_type_arr);
    meta0.u32("mistral5.expert_count", (uint32_t) p.n_expert);
    meta0.u32("mistral5.expert_used_count", (uint32_t) p.n_used);
    meta0.u32("mistral5.expert_feed_forward_length", (uint32_t) p.n_ff_exp);
    if (p.has_pruned_experts) meta0.arr_u32("mistral5.expert_feed_forward_lengths", ff_exp_arr);
    if (any_gdp_lat_fp8) meta0.b("mistral5.dense_mxfp8", true);
    if (!any_idx_q_fp8) meta0.b("mistral5.idx_q_fp8", false);
    meta0.u32("mistral5.expert_latent_length", (uint32_t) p.n_ex);
    meta0.u32("mistral5.expert_shared_count", (uint32_t) p.n_shared);
    meta0.f32("mistral5.expert_weights_scale", p.routed_scale);
    meta0.b("mistral5.router_bias_on_logits", p.bias_on_logits);
    meta0.f32("mistral5.relu2_clamp_scale", p.relu2_clamp);
    meta0.b("mistral5.mtp.shortcut_moe", p.mtp_shortcut);
    meta0.b("mistral5.mtp.fp8_indexer", p.mtp_fp8_indexer);
    meta0.b("mistral5.mtp.fp8_kv_cache", p.mtp_fp8_kv_cache);
    meta0.u32("tokenizer.ggml.bos_token_id", 1u);
    meta0.u32("tokenizer.ggml.eos_token_id", 2u);

    auto shard_path = [&](size_t si) -> std::string {
        if (shards.size() == 1) return out_prefix + ".gguf";
        char buf[64];
        std::snprintf(buf, sizeof buf, "-%05zu-of-%05zu.gguf", si + 1, shards.size());
        return out_prefix + buf;
    };

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> pad_zeros(kAlign, 0);
    std::vector<uint8_t> buf;
    for (size_t si = 0; si < shards.size(); ++si) {
        Meta m;
        if (si == 0) {
            m = meta0;
        } else {
            m.u32("general.alignment", (uint32_t) kAlign);
        }
        if (shards.size() > 1) {
            m.u16("split.no", (uint16_t) si);
            m.u16("split.count", (uint16_t) shards.size());
            m.i32("split.tensors.count", (int32_t) outs.size());
        }
        const std::vector<uint8_t> hdr = build_header(m.kv, shards[si]);
        const std::string path = shard_path(si);
        const std::string tmp = path + ".part";
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) die("cannot open " + tmp);
        write_all(fd, hdr.data(), hdr.size());
        for (OutT* o : shards[si]) {
            buf.resize(o->nbytes);
            o->fill(buf.data());
            o->hash = fnv(buf.data(), o->nbytes);
            write_all(fd, buf.data(), o->nbytes);
            const uint64_t rem = o->nbytes % kAlign;
            if (rem) write_all(fd, pad_zeros.data(), kAlign - rem);
        }
        ::fsync(fd);
        ::close(fd);
        if (::rename(tmp.c_str(), path.c_str()) != 0) die("rename failed: " + path);
        std::fprintf(stderr, "convert_gguf_mistral5: wrote %s (%zu tensors)\n", path.c_str(), shards[si].size());
    }

    // Read-back verification through Strata's own GGUF reader
    strata::GgufModel gm = strata::GgufModel::open(shard_path(0));
    for (const OutT& o : outs) {
        size_t sh = 0;
        const strata::TensorInfo* ti = gm.find(o.name, &sh);
        if (!ti) die("verification missing tensor: " + o.name);
        if ((int) ti->type != (int) o.type || strata::tensor_payload_bytes(*ti) != o.nbytes)
            die("verification type/size mismatch: " + o.name);
        const uint8_t* ptr = gm.shard(sh).tensor_data(*ti);
        if (fnv(ptr, o.nbytes) != o.hash) die("verification hash mismatch: " + o.name);
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "convert_gguf_mistral5: verified %zu tensors in %.1f s (%.2f GB/s)\n",
                 outs.size(), sec, (double) total_bytes / 1e9 / std::max(1e-6, sec));
    return 0;
}
