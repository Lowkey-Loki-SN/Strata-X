// src/x/mistral5_vision.cu - Pixtral GPU vision encoder for Mistral 5 (include/strata/x/mistral5_vision.hpp).
// Follows mistral/Mistral5-NemoChonk-Preview pixtral.py (Apache-2.0; see THIRD_PARTY_NOTICES.md).
// Weights stay in pinned host RAM (~3.11 GiB BF16) and stream layer-by-layer into the caller's temporary GPU
// workspace via double-buffered H2D transfers; zero permanent VRAM is held between calls.
#include "strata/x/mistral5_vision.hpp"
#include "strata/x/safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::x {
namespace {

using V = Mistral5Vision;
constexpr int kQkv = 3 * V::kDim;                      // 6144
constexpr int kSumBlock = 256;                         // K-blocked deterministic cuBLAS SGEMM
constexpr int kMlpChunk = 4096;                        // patch chunk for SwiGLU MLP (bounds workspace)
constexpr float kRmsEps = 1e-5f;                       // Pixtral norm_eps
constexpr float kRopeTheta = 10000.0f;                 // 2D ViT RoPE base
constexpr float kSqrt2OverPi = 0.79788456080286535588f;

// P0 (F32, uploaded once per encode): patch_conv [2048, 588], ln_pre [2048], pre_mm_projector_norm [2048]
constexpr size_t kPeW = 0;
constexpr size_t kLnPre = kPeW + (size_t) V::kDim * V::kPatchIn;
constexpr size_t kPreProjNorm = kLnPre + V::kDim;
constexpr size_t kP0Floats = kPreProjNorm + V::kDim;

// Per ViT block (30x): BF16 [wq, wk, wv, wo, w1, w3, w2], then F32 [attn_norm, ffn_norm]
constexpr size_t kWqkv = 0;                                                   // [3*D, D]
constexpr size_t kWo = kWqkv + (size_t) kQkv * V::kDim;                       // [D, D]
constexpr size_t kW1 = kWo + (size_t) V::kDim * V::kDim;                      // [I, D]
constexpr size_t kW3 = kW1 + (size_t) V::kInter * V::kDim;                    // [I, D]
constexpr size_t kW2 = kW3 + (size_t) V::kInter * V::kDim;                    // [D, I]
constexpr size_t kBlockMats = kW2 + (size_t) V::kDim * V::kInter;             // 54,525,952 BF16 elems
constexpr size_t kBlockVecs = 2 * V::kDim;                                    // 4,096 F32 elems
constexpr size_t kBlockBytes = kBlockMats * 2 + kBlockVecs * 4;               // ~104.016 MiB
static_assert((kBlockMats * 2) % 16 == 0, "block alignment");

size_t al256(size_t b) { return (b + 255) & ~(size_t) 255; }

size_t proj_bytes(int out_dim) {
    // BF16: merging_layer [D, 4*D] + w_in [out_dim, D] + w_out [out_dim, out_dim]
    return ((size_t) V::kDim * V::kMergeIn + (size_t) out_dim * V::kDim + (size_t) out_dim * out_dim) * 2;
}

size_t stage_bytes_for(int out_dim) {
    return std::max(kBlockBytes, proj_bytes(out_dim));
}

size_t wf_floats_for(int out_dim) {
    // Largest single matrix widened to F32 at a time: max(wqkv/w1/w3/w2, merging_layer, w_out)
    return std::max<size_t>({(size_t) kQkv * V::kDim, (size_t) V::kInter * V::kDim,
                             (size_t) V::kDim * V::kMergeIn, (size_t) out_dim * out_dim});
}

struct Plan {
    int64_t n = 0, L = 0;
    int out_dim = 3072;
    size_t x = 0, t = 0, big = 0, mlp_u = 0, st[2] = {0, 0}, wf = 0, w0 = 0, total = 0;
};

Plan plan_of(int gh, int gw, int out_dim) {
    Plan p;
    if (gh < V::kMerge || gw < V::kMerge || gh % V::kMerge || gw % V::kMerge ||
        gh > V::kMaxGrid || gw > V::kMaxGrid || (int64_t) gh * gw > V::kMaxPatches || out_dim <= 0)
        return p;
    p.n = (int64_t) gh * gw;
    p.L = p.n / (V::kMerge * V::kMerge);
    p.out_dim = out_dim;
    const size_t n = (size_t) p.n, L = (size_t) p.L;
    const size_t big_f = std::max<size_t>({n * V::kPatchIn, n * kQkv, (size_t) std::min<int64_t>(p.n, kMlpChunk) * V::kInter,
                                           L * V::kMergeIn, L * (size_t) out_dim});
    const size_t mlpu_f = std::max<size_t>((size_t) std::min<int64_t>(p.n, kMlpChunk) * V::kInter, L * (size_t) out_dim);
    size_t o = 0;
    auto take = [&](size_t bytes) {
        const size_t at = o;
        o += al256(bytes);
        return at;
    };
    p.x = take(n * V::kDim * sizeof(float));
    p.t = take(n * V::kDim * sizeof(float));
    p.big = take(big_f * sizeof(float));
    p.mlp_u = take(mlpu_f * sizeof(float));
    const size_t sb = stage_bytes_for(out_dim);
    p.st[0] = take(sb);
    p.st[1] = take(sb);
    p.wf = take(wf_floats_for(out_dim) * sizeof(float));
    p.w0 = take(kP0Floats * sizeof(float));
    p.total = o;
    return p;
}

inline unsigned grid_of(int64_t n, int threads) {
    return (unsigned) std::min<int64_t>(65535, std::max<int64_t>(1, (n + threads - 1) / threads));
}

// ------------------------------------------------------------------------------------------------ CUDA kernels

__global__ void k_widen_bf16(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = __uint_as_float((uint32_t) in[i] << 16);
}

__global__ void k_add_inplace(float* __restrict__ x, const float* __restrict__ t, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = __fadd_rn(x[i], t[i]);
}

__global__ void k_silu_mul(float* __restrict__ g, const float* __restrict__ u, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float x = g[i];
        const float sig = x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
        g[i] = __fmul_rn(__fmul_rn(x, sig), u[i]);
    }
}

__global__ void k_gelu_tanh(float* __restrict__ h, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = h[i];
        const float v3 = __fmul_rn(__fmul_rn(v, v), v);
        const float inner = __fmul_rn(kSqrt2OverPi, __fadd_rn(v, __fmul_rn(0.044715f, v3)));
        h[i] = __fmul_rn(__fmul_rn(0.5f, v), __fadd_rn(1.0f, tanhf(inner)));
    }
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

/// RMSNorm (eps = 1e-5) on rows of kDim = 2048 (safe in-place: no __restrict__ aliasing).
__global__ void k_rmsnorm_2048(const float* x, const float* __restrict__ w, float* y) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;   // 256 threads, 8 elements each
    const float* xr = x + (size_t) r * V::kDim;
    float* yr = y + (size_t) r * V::kDim;
    float v[8], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = xr[tid + k * 256];
        ss = __fadd_rn(ss, __fmul_rn(v[k], v[k]));
    }
    ss = warp_sum_f(ss);
    __shared__ float red[8];
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < 8 ? red[tid] : 0.0f;
        t = warp_sum_f(t);
        if (tid == 0) red[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(t, (float) V::kDim), kRmsEps)));
    }
    __syncthreads();
    const float inv = red[0];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int j = tid + k * 256;
        yr[j] = __fmul_rn(__fmul_rn(v[k], inv), w[j]);
    }
}

/// Pixtral 2D RoPE on Q and K inside [n, 3 * kDim] qkv buffer (row-major patches gh x gw).
/// freqs[k] = theta^(-2k / 128), k = 0..63; pairs 0..31 use even freqs[2*j] * row; pairs 32..63 use odd freqs[2*j+1] * col.
__global__ void k_rope_2d_pixtral(float* __restrict__ qkv, int n, int gw) {
    constexpr int kAxisPairs = V::kHeadDim / 4;   // 32
    const int64_t total = (int64_t) n * V::kHeads * kAxisPairs;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int j = (int) (idx % kAxisPairs);
        const int64_t ph = idx / kAxisPairs;
        const int h = (int) (ph % V::kHeads);
        const int p = (int) (ph / V::kHeads);
        const int row = p / gw;
        const int col = p % gw;
        const float fh = 1.0f / powf(kRopeTheta, (2.0f * (float) (2 * j)) / (float) V::kHeadDim);
        const float fw = 1.0f / powf(kRopeTheta, (2.0f * (float) (2 * j + 1)) / (float) V::kHeadDim);
        float sh, ch, sw, cw;
        sincosf((float) row * fh, &sh, &ch);
        sincosf((float) col * fw, &sw, &cw);
        const int ih = 2 * j;
        const int iw = 64 + 2 * j;
        for (int qk = 0; qk < 2; ++qk) {
            float* v = qkv + (size_t) p * kQkv + (size_t) qk * V::kDim + (size_t) h * V::kHeadDim;
            const float x0 = v[ih], x1 = v[ih + 1];
            v[ih] = __fsub_rn(__fmul_rn(x0, ch), __fmul_rn(x1, sh));
            v[ih + 1] = __fadd_rn(__fmul_rn(x0, sh), __fmul_rn(x1, ch));
            const float y0 = v[iw], y1 = v[iw + 1];
            v[iw] = __fsub_rn(__fmul_rn(y0, cw), __fmul_rn(y1, sw));
            v[iw + 1] = __fadd_rn(__fmul_rn(y0, sw), __fmul_rn(y1, cw));
        }
    }
}

/// Fused FP32 online-softmax bidirectional self-attention for head_dim = 128, 16 heads.
/// Block: 8 warps = 8 query rows of head h; key/value tile = 32 rows in 32 KiB shared memory.
__global__ void __launch_bounds__(256) k_attn_pixtral_128(const float* __restrict__ qkv, float* __restrict__ out,
                                                          int n, float scale) {
    constexpr int kTileK = 32;
    constexpr int kHd = V::kHeadDim;   // 128
    __shared__ float sk[kTileK][kHd];
    __shared__ float sv[kTileK][kHd];

    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qi = blockIdx.x * 8 + warp;
    const bool valid_q = (qi < n);

    float qreg[4], acc[4];
    if (valid_q) {
        const float* qp = qkv + (size_t) qi * kQkv + (size_t) h * kHd;
#pragma unroll
        for (int e = 0; e < 4; ++e) qreg[e] = __fmul_rn(qp[e * 32 + lane], scale);
    } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) qreg[e] = 0.0f;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int k0 = 0; k0 < n; k0 += kTileK) {
        const int nk = min(kTileK, n - k0);
        // 256 threads load 32 * 32 float4s (4 float4/thread)
        for (int idx = threadIdx.x; idx < kTileK * (kHd / 4); idx += 256) {
            const int r = idx / (kHd / 4);
            const int c4 = idx % (kHd / 4);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv = kv;
            if (r < nk) {
                const float* row = qkv + (size_t) (k0 + r) * kQkv + (size_t) h * kHd;
                kv = reinterpret_cast<const float4*>(row + V::kDim)[c4];
                vv = reinterpret_cast<const float4*>(row + 2 * V::kDim)[c4];
            }
            reinterpret_cast<float4*>(sk[r])[c4] = kv;
            reinterpret_cast<float4*>(sv[r])[c4] = vv;
        }
        __syncthreads();

        if (valid_q) {
            for (int j = 0; j < nk; ++j) {
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) dot = fmaf(qreg[e], sk[j][e * 32 + lane], dot);
                const float score = warp_sum_f(dot);
                const float new_m = fmaxf(m_max, score);
                const float alpha = isfinite(m_max) ? expf(__fsub_rn(m_max, new_m)) : 0.0f;
                const float pw = expf(__fsub_rn(score, new_m));
                l_sum = fmaf(l_sum, alpha, pw);
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[e] = fmaf(acc[e], alpha, pw * sv[j][e * 32 + lane]);
                m_max = new_m;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv = l_sum > 0.0f ? __fdiv_rn(1.0f, l_sum) : 0.0f;
        float* op = out + (size_t) qi * V::kDim + (size_t) h * kHd;
#pragma unroll
        for (int e = 0; e < 4; ++e) op[e * 32 + lane] = __fmul_rn(acc[e], inv);
    }
}

/// 2x2 channel-major patch unfold: x [gh, gw, D] -> dst [L, D, 2, 2] flattened as [L, 4*D].
__global__ void k_unfold_2x2_chan_major(const float* __restrict__ x, float* __restrict__ dst, int gh, int gw) {
    const int mh_tot = gh / 2, mw_tot = gw / 2;
    const int64_t total = (int64_t) mh_tot * mw_tot * V::kMergeIn;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int64_t m = idx / V::kMergeIn;
        const int rem = (int) (idx % V::kMergeIn);
        const int d = rem >> 2;
        const int ky = (rem >> 1) & 1;
        const int kx = rem & 1;
        const int mh = (int) (m / mw_tot);
        const int mw = (int) (m % mw_tot);
        const int p = (mh * 2 + ky) * gw + (mw * 2 + kx);
        dst[idx] = x[(size_t) p * V::kDim + d];
    }
}

// ------------------------------------------------------------------------------------------------ host helpers

struct Guard {
    cublasHandle_t h = nullptr;
    cudaStream_t s = nullptr, cs = nullptr;
    cublasMath_t math = CUBLAS_DEFAULT_MATH;
    bool math_set = false;
    cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
    ~Guard() {
        if (s) cudaStreamSynchronize(s);
        if (cs) cudaStreamSynchronize(cs);
        for (cudaEvent_t e : ev)
            if (e) cudaEventDestroy(e);
        if (math_set) cublasSetMathMode(h, math);
    }
};

bool cuda_ok(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string("Mistral5Vision: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t st, const char* what, std::string& err) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string("Mistral5Vision: cuBLAS refused ") + what + " (status " + std::to_string((int) st) + ")";
    return false;
}

bool linear_f32(cublasHandle_t h, const float* x, int ldx, const float* w, int ldw, int in, int out, int64_t rows,
                float* y, int ldy, const char* what, std::string& err) {
    const float one = 1.0f, zero = 0.0f;
    for (int k0 = 0; k0 < in; k0 += kSumBlock) {
        const int kb = std::min(kSumBlock, in - k0);
        if (!blas_ok(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, out, (int) rows, kb, &one, w + k0, ldw, x + k0, ldx,
                                 k0 ? &one : &zero, y, ldy),
                     what, err))
            return false;
    }
    return true;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t bias = 0x00007fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + bias) >> 16);
}

}  // namespace

Mistral5Vision::Mistral5Vision(HostAlloc alloc, HostFree free) : alloc_(std::move(alloc)), free_(std::move(free)) {}

Mistral5Vision::~Mistral5Vision() {
    if (host_ && free_) free_(host_);
    host_ = nullptr;
    host_bytes_ = 0;
}

size_t Mistral5Vision::workspace_bytes(int gh, int gw, int out_dim) {
    return plan_of(gh, gw, out_dim).total;
}

bool Mistral5Vision::load(const std::string& safetensors_path, int expected_out_dim, std::string& err) {
    if (host_) return true;
    strata::st::Checkpoint ck;
    if (!ck.open(safetensors_path, err, false)) return false;

    const strata::st::Tensor* wout_t = ck.find("vision_language_adapter.w_out.weight");
    if (!wout_t || wout_t->shape.size() != 2 || wout_t->shape[0] != wout_t->shape[1]) {
        err = "Mistral5Vision: missing or invalid vision_language_adapter.w_out.weight";
        return false;
    }
    out_dim_ = (int) wout_t->shape[0];
    if (expected_out_dim > 0 && out_dim_ != expected_out_dim) {
        err = "Mistral5Vision: vision_language_adapter output dim " + std::to_string(out_dim_) +
              " != model embedding_length " + std::to_string(expected_out_dim);
        return false;
    }

    const size_t p0_bytes = al256(kP0Floats * sizeof(float));
    const size_t blks_bytes = (size_t) kLayers * kBlockBytes;
    const size_t pb = proj_bytes(out_dim_);
    const size_t total_host = p0_bytes + blks_bytes + pb;

    uint8_t* buf = static_cast<uint8_t*>(alloc_(total_host));
    if (!buf) {
        err = "Mistral5Vision: failed to allocate " + std::to_string(total_host >> 20) + " MiB pinned host buffer";
        return false;
    }

    std::vector<int> fds(ck.files().size(), -1);
    auto close_all = [&]() {
        for (int fd : fds)
            if (fd >= 0) ::close(fd);
    };
    for (size_t i = 0; i < ck.files().size(); ++i) {
        fds[i] = ::open(ck.path((int) i).c_str(), O_RDONLY | O_CLOEXEC);
        if (fds[i] < 0) {
            close_all();
            free_(buf);
            err = "Mistral5Vision: cannot open " + ck.path((int) i);
            return false;
        }
    }

    std::vector<uint8_t> tmp;
    auto read_raw = [&](const strata::st::Tensor& ts, void* dst) -> bool {
        uint8_t* d = static_cast<uint8_t*>(dst);
        uint64_t off = ts.offset, rem = ts.nbytes;
        while (rem) {
            const ssize_t r = ::pread(fds[(size_t) ts.file], d, (size_t) std::min<uint64_t>(rem, 1u << 30), (off_t) off);
            if (r <= 0) return false;
            d += r;
            off += (uint64_t) r;
            rem -= (uint64_t) r;
        }
        return true;
    };
    auto read_f32 = [&](const std::string& name, float* dst, int64_t want_numel) -> bool {
        const strata::st::Tensor* ts = ck.find(name);
        if (!ts || ts->numel() != want_numel) {
            err = "Mistral5Vision: missing or wrong-shape tensor " + name;
            return false;
        }
        tmp.resize(ts->nbytes);
        if (!read_raw(*ts, tmp.data())) {
            err = "Mistral5Vision: short read of " + name;
            return false;
        }
        if (ts->dtype == strata::st::DType::F32) {
            std::memcpy(dst, tmp.data(), ts->nbytes);
        } else if (ts->dtype == strata::st::DType::BF16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(tmp.data());
            for (int64_t i = 0; i < want_numel; ++i) dst[i] = bf16_to_f32(p[i]);
        } else {
            err = "Mistral5Vision: unsupported dtype for " + name;
            return false;
        }
        return true;
    };
    auto read_bf16 = [&](const std::string& name, uint16_t* dst, int64_t rows, int64_t cols) -> bool {
        const strata::st::Tensor* ts = ck.find(name);
        if (!ts || ts->shape.size() != 2 || ts->shape[0] != rows || ts->shape[1] != cols) {
            err = "Mistral5Vision: missing or wrong-shape matrix " + name;
            return false;
        }
        if (ts->dtype == strata::st::DType::BF16) {
            if (!read_raw(*ts, dst)) {
                err = "Mistral5Vision: short read of " + name;
                return false;
            }
        } else if (ts->dtype == strata::st::DType::F32) {
            tmp.resize(ts->nbytes);
            if (!read_raw(*ts, tmp.data())) {
                err = "Mistral5Vision: short read of " + name;
                return false;
            }
            const float* p = reinterpret_cast<const float*>(tmp.data());
            for (int64_t i = 0; i < rows * cols; ++i) dst[i] = f32_to_bf16(p[i]);
        } else {
            err = "Mistral5Vision: unsupported matrix dtype for " + name;
            return false;
        }
        return true;
    };

    bool ok = true;
    float* p0 = reinterpret_cast<float*>(buf);
    ok = ok && read_f32("vision_encoder.patch_conv.weight", p0 + kPeW, (int64_t) kDim * kPatchIn);
    ok = ok && read_f32("vision_encoder.ln_pre.weight", p0 + kLnPre, kDim);
    ok = ok && read_f32("pre_mm_projector_norm.weight", p0 + kPreProjNorm, kDim);

    uint8_t* bbase = buf + p0_bytes;
    for (int li = 0; li < kLayers && ok; ++li) {
        const std::string lp = "vision_encoder.transformer.layers." + std::to_string(li) + ".";
        uint8_t* blk = bbase + (size_t) li * kBlockBytes;
        uint16_t* bm = reinterpret_cast<uint16_t*>(blk);
        float* bv = reinterpret_cast<float*>(blk + kBlockMats * 2);
        ok = ok && read_bf16(lp + "attention.wq.weight", bm + kWqkv, kDim, kDim);
        ok = ok && read_bf16(lp + "attention.wk.weight", bm + kWqkv + (size_t) kDim * kDim, kDim, kDim);
        ok = ok && read_bf16(lp + "attention.wv.weight", bm + kWqkv + (size_t) 2 * kDim * kDim, kDim, kDim);
        ok = ok && read_bf16(lp + "attention.wo.weight", bm + kWo, kDim, kDim);
        ok = ok && read_bf16(lp + "feed_forward.w1.weight", bm + kW1, kInter, kDim);
        ok = ok && read_bf16(lp + "feed_forward.w3.weight", bm + kW3, kInter, kDim);
        ok = ok && read_bf16(lp + "feed_forward.w2.weight", bm + kW2, kDim, kInter);
        ok = ok && read_f32(lp + "attention_norm.weight", bv, kDim);
        ok = ok && read_f32(lp + "ffn_norm.weight", bv + kDim, kDim);
    }

    if (ok) {
        uint16_t* pm = reinterpret_cast<uint16_t*>(bbase + blks_bytes);
        ok = ok && read_bf16("patch_merger.merging_layer.weight", pm, kDim, kMergeIn);
        pm += (size_t) kDim * kMergeIn;
        ok = ok && read_bf16("vision_language_adapter.w_in.weight", pm, out_dim_, kDim);
        pm += (size_t) out_dim_ * kDim;
        ok = ok && read_bf16("vision_language_adapter.w_out.weight", pm, out_dim_, out_dim_);
    }

    close_all();
    if (!ok) {
        free_(buf);
        return false;
    }
    host_ = buf;
    host_bytes_ = total_host;
    return true;
}

bool Mistral5Vision::encode(void* blas_v, void* stream_v, void* copy_stream_v, void* workspace, size_t ws_bytes,
                            const float* patches, int gh, int gw, float* rows, std::string& err) {
    if (!host_) {
        err = "Mistral5Vision: weights not loaded";
        return false;
    }
    const Plan p = plan_of(gh, gw, out_dim_);
    if (p.total == 0) {
        err = "Mistral5Vision: invalid patch grid " + std::to_string(gh) + "x" + std::to_string(gw);
        return false;
    }
    if (ws_bytes < p.total) {
        err = "Mistral5Vision: workspace too small (" + std::to_string(ws_bytes) + " < " + std::to_string(p.total) + ")";
        return false;
    }

    cublasHandle_t blas = static_cast<cublasHandle_t>(blas_v);
    cudaStream_t s = static_cast<cudaStream_t>(stream_v);
    cudaStream_t cs = static_cast<cudaStream_t>(copy_stream_v);
    Guard gd{blas, s, cs};
    if (!blas_ok(cublasSetStream(blas, s), "set stream", err)) return false;
    if (cublasGetMathMode(blas, &gd.math) == CUBLAS_STATUS_SUCCESS) {
        gd.math_set = (cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH) == CUBLAS_STATUS_SUCCESS);
    }
    for (int i = 0; i < 4; ++i) {
        if (cudaEventCreateWithFlags(&gd.ev[i], cudaEventDisableTiming) != cudaSuccess) {
            err = "Mistral5Vision: failed creating sync events";
            return false;
        }
    }

    uint8_t* wb = static_cast<uint8_t*>(workspace);
    float* x = reinterpret_cast<float*>(wb + p.x);
    float* t = reinterpret_cast<float*>(wb + p.t);
    float* big = reinterpret_cast<float*>(wb + p.big);
    float* mlp_u = reinterpret_cast<float*>(wb + p.mlp_u);
    uint8_t* st[2] = {wb + p.st[0], wb + p.st[1]};
    float* wf = reinterpret_cast<float*>(wb + p.wf);
    float* w0 = reinterpret_cast<float*>(wb + p.w0);

    const size_t p0_bytes = al256(kP0Floats * sizeof(float));
    const uint8_t* h_blks = host_ + p0_bytes;
    const uint8_t* h_proj = h_blks + (size_t) kLayers * kBlockBytes;
    const size_t pb = proj_bytes(out_dim_);

    // Piece i in [0..kLayers-1] = block i; piece kLayers = projector
    auto issue = [&](int piece) -> bool {
        const int slot = piece & 1;
        const uint8_t* src = (piece < kLayers) ? (h_blks + (size_t) piece * kBlockBytes) : h_proj;
        const size_t len = (piece < kLayers) ? kBlockBytes : pb;
        if (piece >= 2 && cudaStreamWaitEvent(cs, gd.ev[2 + slot], 0) != cudaSuccess) {
            err = "Mistral5Vision: wait reuse event failed";
            return false;
        }
        if (cudaMemcpyAsync(st[slot], src, len, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaEventRecord(gd.ev[slot], cs) != cudaSuccess) {
            err = "Mistral5Vision: async weight H2D failed";
            return false;
        }
        return true;
    };

    // Upload P0 + patches, and prefetch block 0 on copy stream concurrently
    if (cudaMemcpyAsync(w0, host_, kP0Floats * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(big, patches, (size_t) p.n * kPatchIn * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        err = "Mistral5Vision: P0 / patches H2D failed";
        return false;
    }
    if (!issue(0)) return false;

    // 1. patch_conv + ln_pre
    if (!linear_f32(blas, big, kPatchIn, w0 + kPeW, kPatchIn, kPatchIn, kDim, p.n, x, kDim, "patch_conv", err))
        return false;
    k_rmsnorm_2048<<<(unsigned) p.n, 256, 0, s>>>(x, w0 + kLnPre, x);
    if (!cuda_ok("ln_pre", err)) return false;

    // 2. 30 Pixtral ViT blocks
    const float attn_scale = 1.0f / std::sqrt((float) kHeadDim);
    for (int li = 0; li < kLayers; ++li) {
        const int slot = li & 1;
        if (li + 1 <= kLayers && !issue(li + 1)) return false;   // overlap next block (or projector) copy
        if (cudaStreamWaitEvent(s, gd.ev[slot], 0) != cudaSuccess) {
            err = "Mistral5Vision: wait block copy failed";
            return false;
        }
        const uint16_t* bm = reinterpret_cast<const uint16_t*>(st[slot]);
        const float* bv = reinterpret_cast<const float*>(st[slot] + kBlockMats * 2);

        // Attention pre-norm + QKV
        k_rmsnorm_2048<<<(unsigned) p.n, 256, 0, s>>>(x, bv, t);
        k_widen_bf16<<<grid_of((int64_t) kQkv * kDim, 256), 256, 0, s>>>(bm + kWqkv, wf, (int64_t) kQkv * kDim);
        if (!linear_f32(blas, t, kDim, wf, kDim, kDim, kQkv, p.n, big, kQkv, "qkv", err)) return false;
        k_rope_2d_pixtral<<<grid_of(p.n * kHeads * (kHeadDim / 4), 256), 256, 0, s>>>(big, (int) p.n, gw);
        if (!cuda_ok("rope2d", err)) return false;

        // Bidirectional online-softmax self-attention
        const dim3 ag((unsigned) ((p.n + 7) / 8), (unsigned) kHeads);
        k_attn_pixtral_128<<<ag, 256, 0, s>>>(big, t, (int) p.n, attn_scale);
        if (!cuda_ok("attn", err)) return false;

        // Attention output projection + residual
        k_widen_bf16<<<grid_of((int64_t) kDim * kDim, 256), 256, 0, s>>>(bm + kWo, wf, (int64_t) kDim * kDim);
        if (!linear_f32(blas, t, kDim, wf, kDim, kDim, kDim, p.n, big, kDim, "wo", err)) return false;
        k_add_inplace<<<grid_of(p.n * kDim, 256), 256, 0, s>>>(x, big, p.n * kDim);

        // SwiGLU MLP (w1, w3, w2) in chunks of <= kMlpChunk patches to keep workspace small
        k_rmsnorm_2048<<<(unsigned) p.n, 256, 0, s>>>(x, bv + kDim, t);
        for (int64_t r0 = 0; r0 < p.n; r0 += kMlpChunk) {
            const int64_t nr = std::min<int64_t>(kMlpChunk, p.n - r0);
            const float* tr = t + (size_t) r0 * kDim;
            k_widen_bf16<<<grid_of((int64_t) kInter * kDim, 256), 256, 0, s>>>(bm + kW1, wf, (int64_t) kInter * kDim);
            if (!linear_f32(blas, tr, kDim, wf, kDim, kDim, kInter, nr, big, kInter, "w1", err)) return false;
            k_widen_bf16<<<grid_of((int64_t) kInter * kDim, 256), 256, 0, s>>>(bm + kW3, wf, (int64_t) kInter * kDim);
            if (!linear_f32(blas, tr, kDim, wf, kDim, kDim, kInter, nr, mlp_u, kInter, "w3", err)) return false;
            k_silu_mul<<<grid_of(nr * kInter, 256), 256, 0, s>>>(big, mlp_u, nr * kInter);
            k_widen_bf16<<<grid_of((int64_t) kDim * kInter, 256), 256, 0, s>>>(bm + kW2, wf, (int64_t) kDim * kInter);
            if (!linear_f32(blas, big, kInter, wf, kInter, kInter, kDim, nr, mlp_u, kDim, "w2", err)) return false;
            k_add_inplace<<<grid_of(nr * kDim, 256), 256, 0, s>>>(x + (size_t) r0 * kDim, mlp_u, nr * kDim);
        }

        if (cudaEventRecord(gd.ev[2 + slot], s) != cudaSuccess) {
            err = "Mistral5Vision: record block reuse event failed";
            return false;
        }
    }

    // 3. pre_mm_projector_norm -> 2x2 channel-major unfold -> patch_merger -> adapter (w_in -> GELU(tanh) -> w_out)
    const int pslot = kLayers & 1;
    if (cudaStreamWaitEvent(s, gd.ev[pslot], 0) != cudaSuccess) {
        err = "Mistral5Vision: wait projector copy failed";
        return false;
    }
    const uint16_t* pm = reinterpret_cast<const uint16_t*>(st[pslot]);
    const uint16_t* w_merge = pm;
    const uint16_t* w_in = w_merge + (size_t) kDim * kMergeIn;
    const uint16_t* w_out = w_in + (size_t) out_dim_ * kDim;

    k_rmsnorm_2048<<<(unsigned) p.n, 256, 0, s>>>(x, w0 + kPreProjNorm, x);
    k_unfold_2x2_chan_major<<<grid_of(p.L * kMergeIn, 256), 256, 0, s>>>(x, big, gh, gw);
    if (!cuda_ok("unfold", err)) return false;

    k_widen_bf16<<<grid_of((int64_t) kDim * kMergeIn, 256), 256, 0, s>>>(w_merge, wf, (int64_t) kDim * kMergeIn);
    if (!linear_f32(blas, big, kMergeIn, wf, kMergeIn, kMergeIn, kDim, p.L, t, kDim, "patch_merger", err)) return false;

    k_widen_bf16<<<grid_of((int64_t) out_dim_ * kDim, 256), 256, 0, s>>>(w_in, wf, (int64_t) out_dim_ * kDim);
    if (!linear_f32(blas, t, kDim, wf, kDim, kDim, out_dim_, p.L, big, out_dim_, "adapter_w_in", err)) return false;
    k_gelu_tanh<<<grid_of(p.L * out_dim_, 256), 256, 0, s>>>(big, p.L * out_dim_);
    if (!cuda_ok("adapter_gelu", err)) return false;

    k_widen_bf16<<<grid_of((int64_t) out_dim_ * out_dim_, 256), 256, 0, s>>>(w_out, wf, (int64_t) out_dim_ * out_dim_);
    if (!linear_f32(blas, big, out_dim_, wf, out_dim_, out_dim_, out_dim_, p.L, mlp_u, out_dim_, "adapter_w_out", err))
        return false;

    if (cudaMemcpyAsync(rows, mlp_u, (size_t) p.L * (size_t) out_dim_ * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        err = "Mistral5Vision: output D2H failed";
        return false;
    }
    return true;
}

}  // namespace strata::x
