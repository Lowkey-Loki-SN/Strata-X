// src/x/ling32_vision.cu - moex: Ling-3.2-flash's image encoder on the GPU (include/strata/x/ling32_vision.hpp).
// Follows inclusionAI/Ling-3.2-flash's modeling_bailing_moe_v3_vl.py (BailingMoeV3VLVisionModel + linear_proj,
// Apache-2.0; see THIRD_PARTY_NOTICES.md) in deterministic fp32, using the streaming workspace design of
// inkling2_vision.cu / hy4_vision.cu: weights stay in pinned host memory and stream block/chunk by block/chunk
// through double-buffered device staging into K-blocked pedantic cuBLAS SGEMMs and fused fp32 online-softmax attention.
#include "strata/x/ling32_vision.hpp"
#include "strata/x/json_lite.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::x {
namespace {

using V = Ling32Vision;
constexpr int kQkv = 3 * V::kDim;                     // 3,456: q | k | v, each 16 heads of 72
constexpr int kChunk = 512;                           // projector BF16 rows per streaming chunk
constexpr int kSumBlock = 128;                        // K-blocked pedantic SGEMM accumulation (deterministic)
constexpr size_t kScoreBytes = 160ull << 20;          // fallback SGEMM attention score tile budget
constexpr float kLnEps = 1e-6f;                       // LayerNorm epsilon (modeling_bailing_moe_v3_vl.py)
constexpr float kRopeTheta = 10000.0f;                // 2D ViT RoPE base
constexpr float kSqrtHalf = 0.70710678118654752440f;  // 1 / sqrt(2) for exact GELU_ERF (linear_proj)
constexpr float kSqrt2OverPi = 0.79788456080286535588f; // sqrt(2 / pi) for gelu_pytorch_tanh (ViT blocks)
static_assert(V::kProjHid % kChunk == 0 && V::kOut % kChunk == 0, "projector chunk divisibility");

// HOST PINNED LAYOUT:
//   P0 (f32, uploaded once):
//     patch_embed.proj.weight [1152, 1536], patch_embed.proj.bias [1152],
//     merger.norm.weight [1152], merger.norm.bias [1152],
//     linear_proj.0.bias [4096], linear_proj.2.bias [4096]
//   Grid (f32, host-only for fast_pos_embed_interpolate): pos_embed.weight [2304, 1152]
//   Blocks (27x): BF16 matrices [wqkv, wo, wfc1, wfc2], then F32 vectors [ln1w, ln1b, bqkv, bo, ln2w, ln2b, bfc1, bfc2]
//   Projector (BF16): linear_proj.0.weight [4096, 4608], linear_proj.2.weight [4096, 4096]
constexpr size_t kPeW = 0,
                 kPeB = kPeW + (size_t) V::kDim * V::kPatchIn,
                 kMNormW = kPeB + V::kDim,
                 kMNormB = kMNormW + V::kDim,
                 kProj0B = kMNormB + V::kDim,
                 kProj2B = kProj0B + V::kProjHid,
                 kP0Floats = kProj2B + V::kOut;
constexpr size_t kGridFloats = (size_t) V::kGrid * V::kGrid * V::kDim;

// Per-block BF16 matrices (elements)
constexpr size_t kWqkv = 0,
                 kWo = kWqkv + (size_t) kQkv * V::kDim,
                 kWfc1 = kWo + (size_t) V::kDim * V::kDim,
                 kWfc2 = kWfc1 + (size_t) V::kInter * V::kDim,
                 kMats = kWfc2 + (size_t) V::kDim * V::kInter;
// Per-block F32 vectors (floats)
constexpr size_t kLn1w = 0,
                 kLn1b = kLn1w + V::kDim,
                 kBqkv = kLn1b + V::kDim,
                 kBo = kBqkv + kQkv,
                 kLn2w = kBo + V::kDim,
                 kLn2b = kLn2w + V::kDim,
                 kBfc1 = kLn2b + V::kDim,
                 kBfc2 = kBfc1 + V::kInter,
                 kVecs = kBfc2 + V::kDim;
constexpr size_t kBlockBytes = kMats * 2 + kVecs * 4;
static_assert(kMats * 2 % 16 == 0, "block vector alignment");

constexpr int kM1Chunks = V::kProjHid / kChunk;   // 8
constexpr int kM2Chunks = V::kOut / kChunk;       // 8
constexpr size_t kM1ChunkElems = (size_t) kChunk * V::kMergeIn;  // 512 * 4608
constexpr size_t kM2ChunkElems = (size_t) kChunk * V::kProjHid;  // 512 * 4096
constexpr size_t kM1ChunkBytes = kM1ChunkElems * 2;
constexpr size_t kM2ChunkBytes = kM2ChunkElems * 2;
constexpr int kPieces = V::kLayers + kM1Chunks + kM2Chunks;      // 43
constexpr size_t kStageBytes = std::max({kBlockBytes, kM1ChunkBytes, kM2ChunkBytes});
constexpr size_t kWfFloats = std::max({kMats + kVecs, kM1ChunkElems, kM2ChunkElems});

constexpr size_t kHostP0 = 0,
                 kHostGrid = kHostP0 + kP0Floats * 4,
                 kHostBlocks = kHostGrid + kGridFloats * 4,
                 kHostM1 = kHostBlocks + (size_t) V::kLayers * kBlockBytes,
                 kHostM2 = kHostM1 + (size_t) V::kProjHid * V::kMergeIn * 2,
                 kHostBytes = kHostM2 + (size_t) V::kOut * V::kProjHid * 2;

size_t al256(size_t b) { return (b + 255) & ~(size_t) 255; }

bool venc_fused() {
    static const bool on = [] { const char* e = std::getenv("STRATA_LING32_VENC_FUSED"); return !(e && e[0] == '0'); }();
    return on;
}

struct Plan {
    int64_t n = 0, L = 0;
    int qc = 0;
    size_t x = 0, t = 0, big = 0, sc = 0, st[2] = {0, 0}, wf = 0, w0 = 0, total = 0;
};

Plan plan_of(int gh, int gw) {
    Plan p;
    if (gh < V::kMerge || gw < V::kMerge || gh % V::kMerge || gw % V::kMerge || (int64_t) gh * gw > V::kMaxPatches) return p;
    p.n = (int64_t) gh * gw;
    p.L = p.n / (V::kMerge * V::kMerge);
    const size_t n = (size_t) p.n, L = (size_t) p.L;
    int qc = (int) std::min<size_t>(n, std::max<size_t>(1, kScoreBytes / (sizeof(float) * V::kHeads * n)));
    if (qc < (int) n) qc = std::max(32, qc / 32 * 32);
    p.qc = qc;
    const size_t big = std::max({n * V::kPatchIn, n * kQkv, n * V::kInter, L * (size_t) (V::kProjHid + V::kOut)});
    size_t o = 0;
    auto take = [&](size_t bytes) {
        const size_t at = o;
        o += al256(bytes);
        return at;
    };
    p.x = take(n * V::kDim * sizeof(float));
    p.t = take(n * V::kDim * sizeof(float));
    p.big = take(big * sizeof(float));
    p.sc = take(venc_fused() ? 0 : (size_t) V::kHeads * (size_t) qc * n * sizeof(float));
    p.st[0] = take(kStageBytes);
    p.st[1] = take(kStageBytes);
    p.wf = take(kWfFloats * sizeof(float));
    p.w0 = take(kP0Floats * sizeof(float));
    p.total = o;
    return p;
}

int grid_of(int64_t n, int threads) { return (int) std::min<int64_t>((n + threads - 1) / threads, 65535); }

// ------------------------------------------------------------------------------------------------ CUDA kernels

__global__ void k_widen(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = __uint_as_float((uint32_t) in[i] << 16);
}

__global__ void k_bias(float* __restrict__ y, const float* __restrict__ b, int64_t rows, int width) {
    const int64_t n = rows * width;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __fadd_rn(y[i], b[i % width]);
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ t, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = __fadd_rn(x[i], t[i]);
}

/// Residual with bias: x[i] = x[i] + t[i] + b[i % width]
__global__ void k_residual_bias(float* __restrict__ x, const float* __restrict__ t, const float* __restrict__ b, int64_t rows,
                                int width) {
    const int64_t n = rows * width;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = __fadd_rn(x[i], __fadd_rn(t[i], b[i % width]));
}

/// Deterministic sum over 192 threads (6 warps)
__device__ float sum192(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) t = __fadd_rn(t, red[i]);
    __syncthreads();
    return t;
}

/// LayerNorm (eps 1e-6) on rows of kDim = 1152 = 192 * 6 (safe in-place: reads whole row before writing)
__global__ void __launch_bounds__(192) k_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                                                   const float* __restrict__ b, float* __restrict__ y) {
    __shared__ float red[6];
    const float* xr = x + (int64_t) blockIdx.x * V::kDim;
    float v[6];
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        v[k] = xr[threadIdx.x + 192 * k];
        s = __fadd_rn(s, v[k]);
    }
    const float mean = __fdiv_rn(sum192(s, red), (float) V::kDim);
    float d[6], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        d[k] = __fsub_rn(v[k], mean);
        ss = __fadd_rn(ss, __fmul_rn(d[k], d[k]));
    }
    const float var = __fdiv_rn(sum192(ss, red), (float) V::kDim);
    const float rs = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, kLnEps)));
    float* yr = y + (int64_t) blockIdx.x * V::kDim;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int j = threadIdx.x + 192 * k;
        yr[j] = __fadd_rn(__fmul_rn(__fmul_rn(d[k], rs), w[j]), b[j]);
    }
}

/// 2D ViT RoPE on Q and K in-place inside [n, 3 * kDim] qkv buffer (modeling_bailing_moe_v3_vl.py):
/// Tokens are in 2x2 merge-block order (mh, mw, kh, kw), so token p has:
///   row = ((p / 4) / (gw / 2)) * 2 + ((p % 4) / 2),  col = ((p / 4) % (gw / 2)) * 2 + (p % 2).
/// head_dim = 72, rot_dim = 36 = 18 row freqs [0..17] + 18 col freqs [18..35] (theta = 10000),
/// applied via rotate_half (split-half pairing d with d + 36).
__global__ void k_rope_2d(float* __restrict__ qkv, int n, int gw) {
    constexpr int kHalf = V::kHeadDim / 2;   // 36
    constexpr int kFreqs = kHalf / 2;        // 18
    const int merged_w = gw / V::kMerge;
    const int64_t total = (int64_t) n * V::kHeads * kFreqs;
    for (int64_t idx = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int j = (int) (idx % kFreqs);
        const int64_t ph = idx / kFreqs;
        const int h = (int) (ph % V::kHeads);
        const int p = (int) (ph / V::kHeads);
        const int blk = p >> 2;
        const int sub = p & 3;
        const int row = (blk / merged_w) * 2 + (sub >> 1);
        const int col = (blk % merged_w) * 2 + (sub & 1);
        const float inv_freq = 1.0f / powf(kRopeTheta, (2.0f * (float) j) / (float) kHalf);
        float sr, cr, sc, cc;
        sincosf((float) row * inv_freq, &sr, &cr);
        sincosf((float) col * inv_freq, &sc, &cc);
        const int r0 = j, r1 = j + kHalf;
        const int c0 = kFreqs + j, c1 = c0 + kHalf;
        for (int qk = 0; qk < 2; ++qk) {
            float* v = qkv + (size_t) p * kQkv + (size_t) qk * V::kDim + h * V::kHeadDim;
            const float xr0 = v[r0], xr1 = v[r1];
            v[r0] = __fsub_rn(__fmul_rn(xr0, cr), __fmul_rn(xr1, sr));
            v[r1] = __fadd_rn(__fmul_rn(xr1, cr), __fmul_rn(xr0, sr));
            const float xc0 = v[c0], xc1 = v[c1];
            v[c0] = __fsub_rn(__fmul_rn(xc0, cc), __fmul_rn(xc1, sc));
            v[c1] = __fadd_rn(__fmul_rn(xc1, cc), __fmul_rn(xc0, sc));
        }
    }
}

/// Fallback softmax kernel (for STRATA_LING32_VENC_FUSED=0)
__global__ void __launch_bounds__(512) k_softmax(float* __restrict__ s, int n) {
    extern __shared__ float row[];
    __shared__ float red[16];
    __shared__ float res;
    float* g = s + (int64_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 512) {
        const float v = g[i];
        row[i] = v;
        m = fmaxf(m, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 16 ? red[threadIdx.x] : -INFINITY;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) res = v;
    }
    __syncthreads();
    const float mx = res;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += 512) {
        const float e = expf(__fsub_rn(row[i], mx));
        row[i] = e;
        sum = __fadd_rn(sum, e);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 16 ? red[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) res = v;
    }
    __syncthreads();
    const float tot = res;
    for (int i = threadIdx.x; i < n; i += 512) g[i] = __fdiv_rn(row[i], tot);
}

/// Fused FP32 online-softmax bidirectional attention for kHeadDim = 72 (16 heads).
/// Block: 64 queries of one head (8 warps, 8 queries/warp, 2 queries/lane-group of 8 lanes), keys 64 at a time.
constexpr int kFq = 64, kFk = 64, kFd = V::kHeadDim, kSkStride = kFd + 4;   // 76 floats: 16-byte aligned, low bank conflicts
constexpr size_t kFusedSmem = (size_t) (kFq * kFd + kFk * kSkStride + kFk * kFd) * sizeof(float);   // 56,320 B
static_assert(kFd == 72 && V::kDim % 4 == 0 && kQkv % 4 == 0, "fused attention head_dim=72");
__global__ void __launch_bounds__(256) k_attn_fused(const float* __restrict__ qkv, float* __restrict__ out, int n, float scale) {
    extern __shared__ __align__(16) float fsm[];
    float* sq = fsm;                    // [kFq][kFd]
    float* sk = sq + kFq * kFd;         // [kFk][kSkStride]
    float* sv = sk + kFk * kSkStride;   // [kFk][kFd]
    const int h = (int) blockIdx.y;
    const int64_t q0 = (int64_t) blockIdx.x * kFq;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, lk = lane & 7;
    const int qr0 = warp * 8 + (lane >> 3) * 2;
    constexpr int F4 = kFd / 4;   // 18 float4 per row
    for (int e = tid; e < kFq * F4; e += 256) {
        const int r = e / F4, c = e % F4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q0 + r < n) v = reinterpret_cast<const float4*>(qkv + (size_t) (q0 + r) * kQkv + h * kFd)[c];
        reinterpret_cast<float4*>(sq + r * kFd)[c] = v;
    }
    float o[2][9], m[2], l[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int c = 0; c < 9; ++c) o[i][c] = 0.0f;
    }
    for (int64_t k0 = 0; k0 < n; k0 += kFk) {
        const int nk = n - k0 < kFk ? (int) (n - k0) : kFk;
        __syncthreads();
        for (int e = tid; e < kFk * F4; e += 256) {
            const int r = e / F4, c = e % F4;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = kv;
            if (r < nk) {
                const float* row = qkv + (size_t) (k0 + r) * kQkv + h * kFd;
                kv = reinterpret_cast<const float4*>(row + V::kDim)[c];
                vv = reinterpret_cast<const float4*>(row + 2 * V::kDim)[c];
            }
            reinterpret_cast<float4*>(sk + r * kSkStride)[c] = kv;
            reinterpret_cast<float4*>(sv + r * kFd)[c] = vv;
        }
        __syncthreads();
        float s[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) s[i][jj] = 0.0f;
#pragma unroll 2
        for (int d4 = 0; d4 < F4; ++d4) {
            float4 qa[2];
            qa[0] = reinterpret_cast<const float4*>(sq + qr0 * kFd)[d4];
            qa[1] = reinterpret_cast<const float4*>(sq + (qr0 + 1) * kFd)[d4];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const float4 kb = reinterpret_cast<const float4*>(sk + (lk + 8 * jj) * kSkStride)[d4];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    s[i][jj] = fmaf(qa[i].x, kb.x, s[i][jj]);
                    s[i][jj] = fmaf(qa[i].y, kb.y, s[i][jj]);
                    s[i][jj] = fmaf(qa[i].z, kb.z, s[i][jj]);
                    s[i][jj] = fmaf(qa[i].w, kb.w, s[i][jj]);
                }
            }
        }
        float corr[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                s[i][jj] = lk + 8 * jj < nk ? __fmul_rn(s[i][jj], scale) : -INFINITY;
                mx = fmaxf(mx, s[i][jj]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            const float mn = fmaxf(m[i], mx);
            corr[i] = expf(__fsub_rn(m[i], mn));
            float ls = 0.0f;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                s[i][jj] = expf(__fsub_rn(s[i][jj], mn));
                ls = __fadd_rn(ls, s[i][jj]);
            }
            ls = __fadd_rn(ls, __shfl_xor_sync(0xffffffffu, ls, 1));
            ls = __fadd_rn(ls, __shfl_xor_sync(0xffffffffu, ls, 2));
            ls = __fadd_rn(ls, __shfl_xor_sync(0xffffffffu, ls, 4));
            l[i] = __fadd_rn(__fmul_rn(l[i], corr[i]), ls);
            m[i] = mn;
        }
        float tv[2][9];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int c = 0; c < 9; ++c) tv[i][c] = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int n_src = nk - 8 * jj < 8 ? nk - 8 * jj : 8;
#pragma unroll 2
            for (int src = 0; src < n_src; ++src) {
                const int key = src + 8 * jj;
                const float pv0 = __shfl_sync(0xffffffffu, s[0][jj], (lane & ~7) | src);
                const float pv1 = __shfl_sync(0xffffffffu, s[1][jj], (lane & ~7) | src);
                const float* vr = sv + key * kFd;
#pragma unroll
                for (int c = 0; c < 9; ++c) {
                    const float vc = vr[c * 8 + lk];
                    tv[0][c] = fmaf(pv0, vc, tv[0][c]);
                    tv[1][c] = fmaf(pv1, vc, tv[1][c]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int c = 0; c < 9; ++c) o[i][c] = __fadd_rn(__fmul_rn(o[i][c], corr[i]), tv[i][c]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int64_t qi = q0 + qr0 + i;
        if (qi >= n) continue;
        float* orow = out + (size_t) qi * V::kDim + h * kFd;
#pragma unroll
        for (int c = 0; c < 9; ++c) orow[c * 8 + lk] = __fdiv_rn(o[i][c], l[i]);
    }
}

/// h = gelu_pytorch_tanh(h + b): 0.5 * v * (1 + tanh(sqrt(2/pi) * (v + 0.044715 * v^3)))
__global__ void k_gelu_tanh(float* __restrict__ h, const float* __restrict__ b, int64_t rows, int width) {
    const int64_t n = rows * width;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = b ? __fadd_rn(h[i], b[i % width]) : h[i];
        const float v3 = __fmul_rn(__fmul_rn(v, v), v);
        const float inner = __fmul_rn(kSqrt2OverPi, __fadd_rn(v, __fmul_rn(0.044715f, v3)));
        h[i] = __fmul_rn(__fmul_rn(0.5f, v), __fadd_rn(1.0f, tanhf(inner)));
    }
}

/// h = gelu_erf(h + b): 0.5 * v * (1 + erf(v / sqrt(2)))
__global__ void k_gelu_erf(float* __restrict__ h, const float* __restrict__ b, int64_t rows, int width) {
    const int64_t n = rows * width;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = b ? __fadd_rn(h[i], b[i % width]) : h[i];
        h[i] = __fmul_rn(__fmul_rn(0.5f, v), __fadd_rn(1.0f, erff(__fmul_rn(v, kSqrtHalf))));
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
    err = std::string("the image encoder on the GPU: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t st, const char* what, std::string& err) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string("the image encoder on the GPU: cuBLAS refused ") + what + " (status " + std::to_string((int) st) + ")";
    return false;
}

bool linear(cublasHandle_t h, const float* x, int ldx, const float* w, int ldw, int in, int out, int64_t rows, float* y, int ldy,
            const char* what, std::string& err) {
    const float one = 1.0f, zero = 0.0f;
    for (int k0 = 0; k0 < in; k0 += kSumBlock) {
        const int kb = std::min(kSumBlock, in - k0);
        if (!blas_ok(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, out, (int) rows, kb, &one, w + k0, ldw, x + k0, ldx, k0 ? &one : &zero, y,
                                 ldy),
                     what, err))
            return false;
    }
    return true;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t bias = 0x00007fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + bias) >> 16);
}

/// Bilinear interpolation of the 48 x 48 learned pos_embed to gh x gw matching BailingMoeV3VLVisionModel.fast_pos_embed_interpolate
/// (torch.linspace(0, 47, h/w)), directly permuted into 2 x 2 merge-block order (mh, mw, kh, kw).
void interpolate_pos_embed(const float* grid, int gh, int gw, float* out) {
    struct Axis {
        int i0, i1;
        float l0, l1;
    };
    auto axis = [](int n_out) {
        std::vector<Axis> a((size_t) n_out);
        for (int i = 0; i < n_out; ++i) {
            const float idx = n_out > 1 ? (float) i * (float) (V::kGrid - 1) / (float) (n_out - 1) : 0.0f;
            const int i0 = std::min((int) idx, V::kGrid - 1);
            const int i1 = std::min(i0 + 1, V::kGrid - 1);
            const float d = idx - (float) i0;
            a[(size_t) i] = {i0, i1, 1.0f - d, d};
        }
        return a;
    };
    const std::vector<Axis> ah = axis(gh), aw = axis(gw);
    const int mh_n = gh / V::kMerge, mw_n = gw / V::kMerge;
    int64_t p = 0;
    for (int mh = 0; mh < mh_n; ++mh) {
        for (int mw = 0; mw < mw_n; ++mw) {
            for (int kh = 0; kh < V::kMerge; ++kh) {
                for (int kw = 0; kw < V::kMerge; ++kw, ++p) {
                    const Axis& h = ah[(size_t) (mh * 2 + kh)];
                    const Axis& w = aw[(size_t) (mw * 2 + kw)];
                    const float w00 = h.l0 * w.l0, w01 = h.l0 * w.l1, w10 = h.l1 * w.l0, w11 = h.l1 * w.l1;
                    const float* p00 = grid + ((size_t) h.i0 * V::kGrid + w.i0) * V::kDim;
                    const float* p01 = grid + ((size_t) h.i0 * V::kGrid + w.i1) * V::kDim;
                    const float* p10 = grid + ((size_t) h.i1 * V::kGrid + w.i0) * V::kDim;
                    const float* p11 = grid + ((size_t) h.i1 * V::kGrid + w.i1) * V::kDim;
                    float* o = out + (size_t) p * V::kDim;
                    for (int c = 0; c < V::kDim; ++c) o[c] = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
                }
            }
        }
    }
}

}  // namespace

Ling32Vision::Ling32Vision(HostAlloc alloc, HostFree free) : alloc_(std::move(alloc)), free_(std::move(free)) {}

Ling32Vision::~Ling32Vision() {
    if (host_ && free_) free_(host_);
}

size_t Ling32Vision::workspace_bytes(int gh, int gw) { return plan_of(gh, gw).total; }

bool Ling32Vision::load(const std::string& path, std::string& err) {
    if (host_) return true;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "the image encoder's weights: cannot open " + path;
        return false;
    }
    struct FileGuard {
        FILE* f = nullptr;
        ~FileGuard() {
            if (f) std::fclose(f);
        }
    } fg{f};

    if (std::fseek(f, 0, SEEK_END) != 0) {
        err = "the image encoder's weights: cannot seek " + path;
        return false;
    }
    const long long file_sz = std::ftell(f);
    if (file_sz < 16 || std::fseek(f, 0, SEEK_SET) != 0) {
        err = "the image encoder's weights: " + path + " is empty or truncated";
        return false;
    }
    uint64_t hdr_len = 0;
    if (std::fread(&hdr_len, 8, 1, f) != 1 || hdr_len == 0 || hdr_len > (64ull << 20) || 8 + hdr_len > (uint64_t) file_sz) {
        err = "the image encoder's weights: " + path + " has an invalid safetensors header";
        return false;
    }
    std::string hdr_str((size_t) hdr_len, '\0');
    if (std::fread(hdr_str.data(), 1, (size_t) hdr_len, f) != (size_t) hdr_len) {
        err = "the image encoder's weights: short read on safetensors header";
        return false;
    }
    strata::json::Value root;
    std::string jerr;
    if (!strata::json::parse(hdr_str.data(), hdr_str.size(), root, jerr) || !root.is_obj()) {
        err = "the image encoder's weights: invalid safetensors JSON (" + jerr + ")";
        return false;
    }
    const uint64_t data_base = 8 + hdr_len;

    uint8_t* host = static_cast<uint8_t*>(alloc_ ? alloc_(kHostBytes) : nullptr);
    if (!host) {
        err = "the image encoder's weights: " + std::to_string(kHostBytes >> 20) + " MiB of pinned memory refused";
        return false;
    }
    auto fail = [&](const std::string& why) {
        free_(host);
        err = "the image encoder's weights (" + path + "): " + why;
        return false;
    };

    std::vector<uint8_t> tmp;
    auto read_tensor = [&](const std::string& name, std::vector<int64_t> want_shape, bool dst_bf16, uint8_t* dst) -> bool {
        const strata::json::Value* tv = root.find(name);
        if (!tv || !tv->is_obj()) return fail("missing tensor " + name);
        const std::string dtype = tv->str_or("dtype", "");
        const bool src_bf16 = (dtype == "BF16");
        const bool src_f32 = (dtype == "F32");
        if (!src_bf16 && !src_f32) return fail(name + " has unsupported dtype " + dtype + " (expected BF16 or F32)");
        const strata::json::Value* sv = tv->find("shape");
        const strata::json::Value* ov = tv->find("data_offsets");
        if (!sv || !sv->is_arr() || !ov || !ov->is_arr() || ov->arr.size() != 2 || !ov->arr[0].is_int || !ov->arr[1].is_int)
            return fail(name + " has malformed shape or data_offsets");
        if (sv->arr.size() != want_shape.size()) return fail(name + " rank mismatch");
        uint64_t elems = 1;
        for (size_t i = 0; i < want_shape.size(); ++i) {
            if (!sv->arr[i].is_int || sv->arr[i].i != want_shape[i]) return fail(name + " shape mismatch");
            elems *= (uint64_t) want_shape[i];
        }
        const int64_t off0 = ov->arr[0].i, off1 = ov->arr[1].i;
        const uint64_t elem_b = src_bf16 ? 2 : 4;
        if (off0 < 0 || off1 < off0 || (uint64_t) (off1 - off0) != elems * elem_b ||
            data_base + (uint64_t) off1 > (uint64_t) file_sz)
            return fail(name + " data_offsets out of bounds");
        if (fseeko(f, (off_t) (data_base + (uint64_t) off0), SEEK_SET) != 0) return fail("seek failed for " + name);
        const size_t nbytes = (size_t) (elems * elem_b);
        if (src_bf16 == dst_bf16) {
            if (std::fread(dst, 1, nbytes, f) != nbytes) return fail("short read for " + name);
            return true;
        }
        tmp.resize(nbytes);
        if (std::fread(tmp.data(), 1, nbytes, f) != nbytes) return fail("short read for " + name);
        if (src_bf16 && !dst_bf16) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(tmp.data());
            float* d = reinterpret_cast<float*>(dst);
            for (uint64_t i = 0; i < elems; ++i) d[i] = bf16_to_f32(s[i]);
        } else {
            const float* s = reinterpret_cast<const float*>(tmp.data());
            uint16_t* d = reinterpret_cast<uint16_t*>(dst);
            for (uint64_t i = 0; i < elems; ++i) d[i] = f32_to_bf16(s[i]);
        }
        return true;
    };

    float* p0 = reinterpret_cast<float*>(host + kHostP0);
    const int64_t D = kDim;
    if (!read_tensor("model.visual.patch_embed.proj.weight", {D, 3, kTemporal, kPatch, kPatch}, false,
                     reinterpret_cast<uint8_t*>(p0 + kPeW)) ||
        !read_tensor("model.visual.patch_embed.proj.bias", {D}, false, reinterpret_cast<uint8_t*>(p0 + kPeB)) ||
        !read_tensor("model.visual.merger.norm.weight", {D}, false, reinterpret_cast<uint8_t*>(p0 + kMNormW)) ||
        !read_tensor("model.visual.merger.norm.bias", {D}, false, reinterpret_cast<uint8_t*>(p0 + kMNormB)) ||
        !read_tensor("linear_proj.0.bias", {kProjHid}, false, reinterpret_cast<uint8_t*>(p0 + kProj0B)) ||
        !read_tensor("linear_proj.2.bias", {kOut}, false, reinterpret_cast<uint8_t*>(p0 + kProj2B)) ||
        !read_tensor("model.visual.pos_embed.weight", {(int64_t) kGrid * kGrid, D}, false, host + kHostGrid) ||
        !read_tensor("linear_proj.0.weight", {kProjHid, kMergeIn}, true, host + kHostM1) ||
        !read_tensor("linear_proj.2.weight", {kOut, kProjHid}, true, host + kHostM2))
        return false;

    for (int i = 0; i < kLayers; ++i) {
        const std::string b = "model.visual.blocks." + std::to_string(i) + ".";
        uint8_t* blk = host + kHostBlocks + (size_t) i * kBlockBytes;
        uint16_t* m = reinterpret_cast<uint16_t*>(blk);
        float* v = reinterpret_cast<float*>(blk + kMats * 2);
        auto mat = [&](size_t at) { return reinterpret_cast<uint8_t*>(m + at); };
        auto vec = [&](size_t at) { return reinterpret_cast<uint8_t*>(v + at); };
        if (!read_tensor(b + "attn.qkv.weight", {kQkv, D}, true, mat(kWqkv)) ||
            !read_tensor(b + "attn.proj.weight", {D, D}, true, mat(kWo)) ||
            !read_tensor(b + "mlp.linear_fc1.weight", {kInter, D}, true, mat(kWfc1)) ||
            !read_tensor(b + "mlp.linear_fc2.weight", {D, kInter}, true, mat(kWfc2)) ||
            !read_tensor(b + "norm1.weight", {D}, false, vec(kLn1w)) ||
            !read_tensor(b + "norm1.bias", {D}, false, vec(kLn1b)) ||
            !read_tensor(b + "attn.qkv.bias", {kQkv}, false, vec(kBqkv)) ||
            !read_tensor(b + "attn.proj.bias", {D}, false, vec(kBo)) ||
            !read_tensor(b + "norm2.weight", {D}, false, vec(kLn2w)) ||
            !read_tensor(b + "norm2.bias", {D}, false, vec(kLn2b)) ||
            !read_tensor(b + "mlp.linear_fc1.bias", {kInter}, false, vec(kBfc1)) ||
            !read_tensor(b + "mlp.linear_fc2.bias", {D}, false, vec(kBfc2)))
            return false;
    }

    host_ = host;
    host_bytes_ = kHostBytes;
    return true;
}

bool Ling32Vision::encode(void* blas, void* stream, void* copy_stream, void* workspace, size_t ws_bytes, const float* patches, int gh,
                          int gw, float* rows, std::string& err) {
    if (!host_) {
        err = "the image encoder's weights are not loaded";
        return false;
    }
    const Plan p = plan_of(gh, gw);
    if (p.total == 0) {
        err = "a picture of " + std::to_string(gh) + " x " + std::to_string(gw) +
              " patches is not one the encoder takes (both sides even, >= 2, at most " + std::to_string(kMaxPatches) + " patches)";
        return false;
    }
    if (ws_bytes < p.total) {
        err = "the image encoder's workspace is " + std::to_string(ws_bytes >> 20) + " MiB, the picture needs " +
              std::to_string(p.total >> 20);
        return false;
    }
    const int64_t n = p.n, L = p.L;
    Guard g;
    g.h = static_cast<cublasHandle_t>(blas);
    g.s = static_cast<cudaStream_t>(stream);
    g.cs = static_cast<cudaStream_t>(copy_stream);
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    float* x = reinterpret_cast<float*>(ws + p.x);
    float* t = reinterpret_cast<float*>(ws + p.t);
    float* big = reinterpret_cast<float*>(ws + p.big);
    float* sc = reinterpret_cast<float*>(ws + p.sc);
    uint8_t* st[2] = {ws + p.st[0], ws + p.st[1]};
    float* wf = reinterpret_cast<float*>(ws + p.wf);
    float* w0 = reinterpret_cast<float*>(ws + p.w0);

    if (!blas_ok(cublasSetStream(g.h, g.s), "its stream", err) || !blas_ok(cublasGetMathMode(g.h, &g.math), "its math mode", err))
        return false;
    if (!blas_ok(cublasSetMathMode(g.h, CUBLAS_PEDANTIC_MATH), "pedantic math", err)) return false;
    g.math_set = true;
    for (cudaEvent_t& e : g.ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return cuda_ok("its events", err);
    cudaEvent_t* copied = g.ev;
    cudaEvent_t* released = g.ev + 2;

    auto piece = [&](int k, size_t& bytes) -> const uint8_t* {
        if (k < kLayers) {
            bytes = kBlockBytes;
            return host_ + kHostBlocks + (size_t) k * kBlockBytes;
        }
        const int c = k - kLayers;
        if (c < kM1Chunks) {
            bytes = kM1ChunkBytes;
            return host_ + kHostM1 + (size_t) c * kM1ChunkBytes;
        }
        bytes = kM2ChunkBytes;
        return host_ + kHostM2 + (size_t) (c - kM1Chunks) * kM2ChunkBytes;
    };
    auto issue = [&](int k) {
        size_t bytes = 0;
        const uint8_t* srcp = piece(k, bytes);
        if (k >= 2) cudaStreamWaitEvent(g.cs, released[k & 1], 0);
        cudaMemcpyAsync(st[k & 1], srcp, bytes, cudaMemcpyHostToDevice, g.cs);
        cudaEventRecord(copied[k & 1], g.cs);
    };
    auto done = [&](int k) {
        cudaEventRecord(released[k & 1], g.s);
        if (k + 2 < kPieces) issue(k + 2);
    };
    auto block_in = [&](int k) -> bool {
        cudaStreamWaitEvent(g.s, copied[k & 1], 0);
        k_widen<<<grid_of((int64_t) kMats, 256), 256, 0, g.s>>>(reinterpret_cast<const uint16_t*>(st[k & 1]), wf, (int64_t) kMats);
        cudaMemcpyAsync(wf + kMats, st[k & 1] + kMats * 2, kVecs * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
        done(k);
        return cuda_ok("a block's weights", err);
    };
    auto proj_chunk_in = [&](int k, size_t elems) -> bool {
        cudaStreamWaitEvent(g.s, copied[k & 1], 0);
        k_widen<<<grid_of((int64_t) elems, 256), 256, 0, g.s>>>(reinterpret_cast<const uint16_t*>(st[k & 1]), wf, (int64_t) elems);
        done(k);
        return cuda_ok("a projector chunk", err);
    };

    // Upload P0, prefetch first 2 ViT blocks, upload patches and interpolated 2D pos_embed
    cudaMemcpyAsync(w0, host_ + kHostP0, kP0Floats * sizeof(float), cudaMemcpyHostToDevice, g.s);
    issue(0);
    issue(1);
    cudaMemcpyAsync(big, patches, (size_t) n * kPatchIn * sizeof(float), cudaMemcpyHostToDevice, g.s);
    {
        std::vector<float> pos((size_t) n * kDim);
        interpolate_pos_embed(reinterpret_cast<const float*>(host_ + kHostGrid), gh, gw, pos.data());
        cudaMemcpyAsync(t, pos.data(), pos.size() * sizeof(float), cudaMemcpyHostToDevice, g.s);
        if (cudaStreamSynchronize(g.s) != cudaSuccess) return cuda_ok("the patches' upload", err);
    }
    if (!cuda_ok("the patches", err)) return false;

    // 1. Patch embedding + bias + interpolated pos_embed
    if (!linear(g.h, big, kPatchIn, w0 + kPeW, kPatchIn, kPatchIn, kDim, n, x, kDim, "the patch embedding", err)) return false;
    k_bias<<<grid_of(n * kDim, 256), 256, 0, g.s>>>(x, w0 + kPeB, n, kDim);
    k_add<<<grid_of(n * kDim, 256), 256, 0, g.s>>>(x, t, n * kDim);
    if (!cuda_ok("the patch embedding and pos_embed", err)) return false;

    const float one = 1.0f, zero = 0.0f, scale = (float) (1.0 / std::sqrt((double) kHeadDim));
    const size_t smem = (size_t) n * sizeof(float);
    if (!venc_fused() && smem > (48u << 10) &&
        cudaFuncSetAttribute(k_softmax, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess)
        return cuda_ok("the softmax's shared memory", err);
    if (venc_fused() && cudaFuncSetAttribute(k_attn_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kFusedSmem) != cudaSuccess)
        return cuda_ok("the fused attention's shared memory", err);

    // 2. 27 ViT blocks
    for (int il = 0; il < kLayers; ++il) {
        if (!block_in(il)) return false;
        const float *wqkv = wf + kWqkv, *wo = wf + kWo, *wfc1 = wf + kWfc1, *wfc2 = wf + kWfc2, *vv = wf + kMats;
        // norm1 -> qkv + bias -> 2D RoPE on q and k
        k_layernorm<<<(unsigned) n, 192, 0, g.s>>>(x, vv + kLn1w, vv + kLn1b, t);
        if (!linear(g.h, t, kDim, wqkv, kDim, kDim, kQkv, n, big, kQkv, "the attention's qkv", err)) return false;
        k_bias<<<grid_of(n * kQkv, 256), 256, 0, g.s>>>(big, vv + kBqkv, n, kQkv);
        k_rope_2d<<<grid_of(n * kHeads * (kHeadDim / 4), 256), 256, 0, g.s>>>(big, (int) n, gw);
        if (!cuda_ok("qkv bias and 2D RoPE", err)) return false;

        // Bidirectional 16-head attention (head_dim = 72)
        const float* q = big;
        const float* k = big + kDim;
        const float* v = big + 2 * kDim;
        if (venc_fused()) {
            k_attn_fused<<<dim3((unsigned) ((n + kFq - 1) / kFq), (unsigned) kHeads), 256, kFusedSmem, g.s>>>(big, t, (int) n, scale);
            if (!cuda_ok("the attention", err)) return false;
        }
        for (int64_t q0 = 0; q0 < n && !venc_fused(); q0 += p.qc) {
            const int qb = (int) std::min<int64_t>(p.qc, n - q0);
            if (!blas_ok(cublasSgemmStridedBatched(g.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, qb, kHeadDim, &scale, k, kQkv, kHeadDim,
                                                   q + q0 * kQkv, kQkv, kHeadDim, &zero, sc, (int) n, (long long) qb * n, kHeads),
                         "the attention's scores", err))
                return false;
            k_softmax<<<(unsigned) (kHeads * qb), 512, smem, g.s>>>(sc, (int) n);
            if (!cuda_ok("the attention's softmax", err)) return false;
            for (int64_t j0 = 0; j0 < n; j0 += kSumBlock) {
                const int kb = (int) std::min<int64_t>(kSumBlock, n - j0);
                if (!blas_ok(cublasSgemmStridedBatched(g.h, CUBLAS_OP_N, CUBLAS_OP_N, kHeadDim, qb, kb, &one, v + j0 * kQkv, kQkv,
                                                       kHeadDim, sc + j0, (int) n, (long long) qb * n, j0 ? &one : &zero,
                                                       t + q0 * kDim, kDim, kHeadDim, kHeads),
                             "the attention's output", err))
                    return false;
            }
        }
        // Output projection + bias + residual
        if (!linear(g.h, t, kDim, wo, kDim, kDim, kDim, n, big, kDim, "the attention's output projection", err)) return false;
        k_residual_bias<<<grid_of(n * kDim, 256), 256, 0, g.s>>>(x, big, vv + kBo, n, kDim);

        // norm2 -> fc1 + bias -> gelu_pytorch_tanh -> fc2 + bias + residual
        k_layernorm<<<(unsigned) n, 192, 0, g.s>>>(x, vv + kLn2w, vv + kLn2b, t);
        if (!linear(g.h, t, kDim, wfc1, kDim, kDim, kInter, n, big, kInter, "the mlp's fc1", err)) return false;
        k_gelu_tanh<<<grid_of(n * kInter, 256), 256, 0, g.s>>>(big, vv + kBfc1, n, kInter);
        if (!linear(g.h, big, kInter, wfc2, kInter, kInter, kDim, n, t, kDim, "the mlp's fc2", err)) return false;
        k_residual_bias<<<grid_of(n * kDim, 256), 256, 0, g.s>>>(x, t, vv + kBfc2, n, kDim);
        if (!cuda_ok("a block", err)) return false;
    }

    // 3. merger.norm (pre-merge LayerNorm on [n, 1152] -> t, already contiguous [L, 4608]) ->
    //    linear_proj.0 (4608 -> 4096 + bias) -> GELU (erf) -> linear_proj.2 (4096 -> 4096 + bias)
    k_layernorm<<<(unsigned) n, 192, 0, g.s>>>(x, w0 + kMNormW, w0 + kMNormB, t);
    if (!cuda_ok("merger.norm", err)) return false;
    float* hid = big;
    float* out = hid + L * kProjHid;
    for (int c = 0; c < kM1Chunks; ++c) {
        if (!proj_chunk_in(kLayers + c, kM1ChunkElems)) return false;
        if (!linear(g.h, t, kMergeIn, wf, kMergeIn, kMergeIn, kChunk, L, hid + (size_t) c * kChunk, kProjHid, "linear_proj.0", err))
            return false;
    }
    k_gelu_erf<<<grid_of(L * kProjHid, 256), 256, 0, g.s>>>(hid, w0 + kProj0B, L, kProjHid);
    for (int c = 0; c < kM2Chunks; ++c) {
        if (!proj_chunk_in(kLayers + kM1Chunks + c, kM2ChunkElems)) return false;
        if (!linear(g.h, hid, kProjHid, wf, kProjHid, kProjHid, kChunk, L, out + (size_t) c * kChunk, kOut, "linear_proj.2", err))
            return false;
    }
    k_bias<<<grid_of(L * kOut, 256), 256, 0, g.s>>>(out, w0 + kProj2B, L, kOut);
    if (!cuda_ok("linear_proj", err)) return false;

    cudaMemcpyAsync(rows, out, (size_t) L * kOut * sizeof(float), cudaMemcpyDeviceToHost, g.s);
    if (cudaStreamSynchronize(g.s) != cudaSuccess || cudaStreamSynchronize(g.cs) != cudaSuccess) return cuda_ok("the rows' copy", err);
    return cuda_ok("the encode", err);
}

}  // namespace strata::x
