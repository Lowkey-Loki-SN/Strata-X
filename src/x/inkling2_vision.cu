// src/x/inkling2_vision.cu - moex: Inkling 2 Small's image encoder on the GPU (include/strata/x/inkling2_vision.hpp).
// Follows llama.cpp's tools/mtmd/models/inkling2v.cpp and Thinking Machines Lab's Inkling-2-Small vision tower in fp32,
// using the streaming workspace design of hy4_vision.cu: weights streamed a block/chunk at a time through two staging
// buffers, linear layers as K-blocked pedantic cuBLAS SGEMMs, and fused fp32 online-softmax attention.
// Attributions: Thinking Machines Lab (Apache-2.0), llama.cpp / ggml (MIT); see THIRD_PARTY_NOTICES.md.
#include "strata/x/inkling2_vision.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::x {
namespace {

using V = Inkling2Vision;
constexpr int kQkv = 3 * V::kDim;            // 3,072: q | k | v, each 16 heads of 64
constexpr int kChunk = 512;                  // projector BF16 weights streamed 512 output rows at a time
constexpr int kSumBlock = 128;               // K-blocked pedantic SGEMM accumulation (deterministic)
constexpr size_t kScoreBytes = 160ull << 20; // fallback SGEMM attention score tile budget
constexpr float kLnEps = 1e-5f;              // LayerNorm epsilon
constexpr float kRopeTheta = 10000.0f;       // 2D RoPE frequency base
constexpr float kSqrtHalf = 0.70710678118654752440f;   // 1 / sqrt(2) for exact GELU_ERF
static_assert(V::kProjHid % kChunk == 0 && V::kOut % kChunk == 0, "projector chunk divisibility");

// HOST PINNED LAYOUT (bytes):
//   P0 (f32): patch_embd.weight [1024, 1200], cls_combined [1024], pre_ln.weight [1024], pre_ln.bias [1024]
//   Grid (f32, host-only): position_embd.weight [32*32, 1024]
//   Blocks (23x): BF16 matrices [wqkv, wo, wup, wdown], then F32 vectors [ln1w, ln1b, bqkv, bo, ls1, ln2w, ln2b, bup, bdown, ls2]
//   Projector (BF16): mm.1.weight [4096, 4096], mm.2.weight [4608, 4096]
constexpr size_t kPeW = 0, kCls = kPeW + (size_t) V::kDim * V::kPatchIn, kPreLnW = kCls + V::kDim,
                 kPreLnB = kPreLnW + V::kDim, kP0Floats = kPreLnB + V::kDim;
constexpr size_t kGridFloats = (size_t) V::kGrid * V::kGrid * V::kDim;

// Per-block BF16 matrices (elements)
constexpr size_t kWqkv = 0, kWo = kWqkv + (size_t) kQkv * V::kDim, kWup = kWo + (size_t) V::kDim * V::kDim,
                 kWdown = kWup + (size_t) V::kInter * V::kDim, kMats = kWdown + (size_t) V::kDim * V::kInter;
// Per-block F32 vectors (floats)
constexpr size_t kLn1w = 0, kLn1b = kLn1w + V::kDim, kBqkv = kLn1b + V::kDim, kBo = kBqkv + kQkv, kLs1 = kBo + V::kDim,
                 kLn2w = kLs1 + V::kDim, kLn2b = kLn2w + V::kDim, kBup = kLn2b + V::kDim, kBdown = kBup + V::kInter,
                 kLs2 = kBdown + V::kDim, kVecs = kLs2 + V::kDim;
constexpr size_t kBlockBytes = kMats * 2 + kVecs * 4;
constexpr size_t kChunkElems = (size_t) kChunk * V::kMergeIn;   // 512 * 4096 (same for mm.1 and mm.2 since kMergeIn == kProjHid == 4096)
constexpr size_t kChunkBytes = kChunkElems * 2;                 // BF16 on host/staging
static_assert(V::kMergeIn == V::kProjHid, "projector chunk input width");

constexpr size_t kHostP0 = 0, kHostGrid = kHostP0 + kP0Floats * 4, kHostBlocks = kHostGrid + kGridFloats * 4,
                 kHostM1 = kHostBlocks + (size_t) V::kLayers * kBlockBytes,
                 kHostM2 = kHostM1 + (size_t) V::kProjHid * V::kMergeIn * 2,
                 kHostBytes = kHostM2 + (size_t) V::kOut * V::kProjHid * 2;

constexpr int kM1Chunks = V::kProjHid / kChunk;   // 8
constexpr int kM2Chunks = V::kOut / kChunk;       // 9
constexpr int kPieces = V::kLayers + kM1Chunks + kM2Chunks;
constexpr size_t kStageBytes = std::max(kBlockBytes, kChunkBytes);
constexpr size_t kWfFloats = std::max(kMats + kVecs, kChunkElems);
static_assert(kMats * 2 % 16 == 0, "block vector alignment");

size_t al256(size_t b) { return (b + 255) & ~(size_t) 255; }

bool venc_fused() {
    static const bool on = [] { const char* e = std::getenv("STRATA_INKLING2_VENC_FUSED"); return !(e && e[0] == '0'); }();
    return on;
}

struct Plan {
    int64_t n = 0, n_pos = 0, L = 0;
    int qc = 0;
    size_t x = 0, t = 0, big = 0, sc = 0, st[2] = {0, 0}, wf = 0, w0 = 0, total = 0;
};

Plan plan_of(int gh, int gw) {
    Plan p;
    if (gh < V::kMerge || gw < V::kMerge || gh % V::kMerge || gw % V::kMerge || (int64_t) gh * gw > V::kMaxPatches) return p;
    p.n = (int64_t) gh * gw;
    p.n_pos = p.n + 1;
    p.L = p.n / (V::kMerge * V::kMerge);
    const size_t n = (size_t) p.n, np = (size_t) p.n_pos, L = (size_t) p.L;
    int qc = (int) std::min<size_t>(np, std::max<size_t>(1, kScoreBytes / (sizeof(float) * V::kHeads * np)));
    if (qc < (int) np) qc = std::max(32, qc / 32 * 32);
    p.qc = qc;
    const size_t big = std::max({n * V::kPatchIn, np * kQkv, np * V::kInter, L * (size_t) (V::kMergeIn + V::kProjHid + V::kOut)});
    size_t o = 0;
    auto take = [&](size_t bytes) {
        const size_t at = o;
        o += al256(bytes);
        return at;
    };
    p.x = take(np * V::kDim * sizeof(float));
    p.t = take(np * V::kDim * sizeof(float));
    p.big = take(big * sizeof(float));
    p.sc = take(venc_fused() ? 0 : (size_t) V::kHeads * (size_t) qc * np * sizeof(float));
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

/// Residual with bias and LayerScale: x[i] = x[i] + (t[i] + b[c]) * ls[c]
__global__ void k_residual_ls(float* __restrict__ x, const float* __restrict__ t, const float* __restrict__ b,
                              const float* __restrict__ ls, int64_t rows, int width) {
    const int64_t n = rows * width;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i % width);
        x[i] = __fadd_rn(x[i], __fmul_rn(__fadd_rn(t[i], b[c]), ls[c]));
    }
}

/// Deterministic sum over 256 threads (8 warps)
__device__ float sum256(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t = __fadd_rn(t, red[i]);
    __syncthreads();
    return t;
}

/// LayerNorm (eps 1e-5) on rows of kDim=1024 (safe in-place: reads whole row before writing)
__global__ void __launch_bounds__(256) k_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                                                   const float* __restrict__ b, float* __restrict__ y) {
    __shared__ float red[8];
    const float* xr = x + (int64_t) blockIdx.x * V::kDim;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = xr[threadIdx.x + 256 * k];
    const float s0 = __fadd_rn(__fadd_rn(v[0], v[1]), __fadd_rn(v[2], v[3]));
    const float mean = __fdiv_rn(sum256(s0, red), (float) V::kDim);
    float d[4], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        d[k] = __fsub_rn(v[k], mean);
        ss = __fadd_rn(ss, __fmul_rn(d[k], d[k]));
    }
    const float var = __fdiv_rn(sum256(ss, red), (float) V::kDim);
    const float rs = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, kLnEps)));
    float* yr = y + (int64_t) blockIdx.x * V::kDim;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = threadIdx.x + 256 * k;
        yr[j] = __fadd_rn(__fmul_rn(__fmul_rn(d[k], rs), w[j]), b[j]);
    }
}

/// 2D RoPE on Q and K in-place inside interleaved [n_pos, 3 * kDim] qkv buffer:
/// CLS (p == 0) has pos_w=0, pos_h=0 (identity); patch (py, px) has pos_w=px+1, pos_h=py+1.
/// Standard paired rotation (2i, 2i+1) on [0..31] with pos_w and [32..63] with pos_h (theta = 10000).
__global__ void k_rope_2d(float* __restrict__ qkv, int n_pos, int gw) {
    constexpr int kPairs = V::kHeadDim / 4;   // 16 pairs per half (32 dims)
    const int64_t total = (int64_t) n_pos * V::kHeads * kPairs;
    for (int64_t idx = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int pair = (int) (idx & 15);
        const int h = (int) ((idx >> 4) & 15);
        const int p = (int) (idx >> 8);
        if (p == 0) continue;   // CLS token: (0, 0) -> cos=1, sin=0
        const int patch = p - 1;
        const float pw = (float) (patch % gw + 1);
        const float ph = (float) (patch / gw + 1);
        const float inv_freq = powf(kRopeTheta, -2.0f * (float) pair / (float) (V::kHeadDim / 2));
        float sw, cw, sh, ch;
        sincosf(pw * inv_freq, &sw, &cw);
        sincosf(ph * inv_freq, &sh, &ch);
        const int d0 = 2 * pair, d1 = d0 + 1;
        const int h0 = (V::kHeadDim / 2) + d0, h1 = h0 + 1;
        for (int qk = 0; qk < 2; ++qk) {
            float* v = qkv + (size_t) p * kQkv + (size_t) qk * V::kDim + h * V::kHeadDim;
            const float x0 = v[d0], x1 = v[d1];
            v[d0] = __fsub_rn(__fmul_rn(x0, cw), __fmul_rn(x1, sw));
            v[d1] = __fadd_rn(__fmul_rn(x0, sw), __fmul_rn(x1, cw));
            const float y0 = v[h0], y1 = v[h1];
            v[h0] = __fsub_rn(__fmul_rn(y0, ch), __fmul_rn(y1, sh));
            v[h1] = __fadd_rn(__fmul_rn(y0, sh), __fmul_rn(y1, ch));
        }
    }
}

/// Fallback softmax kernel (for STRATA_INKLING2_VENC_FUSED=0)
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

/// Fused FP32 online-softmax bidirectional attention for kHeadDim = 64 (16 heads).
/// Block: 128 queries of one head (8 warps, 16 queries/warp, 4 queries/lane, 8 lanes/group), keys 64 at a time.
constexpr int kFq = 128, kFk = 64, kFd = V::kHeadDim, kSkStride = kFd + 4;   // 68 floats: bank-conflict-free float4 loads
constexpr size_t kFusedSmem = (size_t) (kFq * kFd + kFk * kSkStride + kFk * kFd) * sizeof(float);   // 66,560 B
static_assert(kFd == 64 && V::kDim % 4 == 0 && kQkv % 4 == 0, "fused attention head_dim=64");
__global__ void __launch_bounds__(256) k_attn_fused(const float* __restrict__ qkv, float* __restrict__ out, int n, float scale) {
    extern __shared__ __align__(16) float fsm[];
    float* sq = fsm;                    // [kFq][kFd]
    float* sk = sq + kFq * kFd;         // [kFk][kSkStride]
    float* sv = sk + kFk * kSkStride;   // [kFk][kFd]
    const int h = (int) blockIdx.y;
    const int64_t q0 = (int64_t) blockIdx.x * kFq;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, lk = lane & 7;
    const int qr0 = warp * 16 + (lane >> 3) * 4;
    constexpr int F4 = kFd / 4;   // 16 float4 per row
    for (int e = tid; e < kFq * F4; e += 256) {
        const int r = e / F4, c = e % F4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q0 + r < n) v = reinterpret_cast<const float4*>(qkv + (size_t) (q0 + r) * kQkv + h * kFd)[c];
        reinterpret_cast<float4*>(sq + r * kFd)[c] = v;
    }
    float o[4][8], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) o[i][c] = 0.0f;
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
        float s[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) s[i][jj] = 0.0f;
#pragma unroll 2
        for (int d4 = 0; d4 < F4; ++d4) {
            float4 qa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) qa[i] = reinterpret_cast<const float4*>(sq + (qr0 + i) * kFd)[d4];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const float4 kb = reinterpret_cast<const float4*>(sk + (lk + 8 * jj) * kSkStride)[d4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[i][jj] = fmaf(qa[i].x, kb.x, s[i][jj]);
                    s[i][jj] = fmaf(qa[i].y, kb.y, s[i][jj]);
                    s[i][jj] = fmaf(qa[i].z, kb.z, s[i][jj]);
                    s[i][jj] = fmaf(qa[i].w, kb.w, s[i][jj]);
                }
            }
        }
        float corr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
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
        float tv[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 8; ++c) tv[i][c] = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int n_src = nk - 8 * jj < 8 ? nk - 8 * jj : 8;
#pragma unroll 2
            for (int src = 0; src < n_src; ++src) {
                const int key = src + 8 * jj;
                float pv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) pv[i] = __shfl_sync(0xffffffffu, s[i][jj], (lane & ~7) | src);
                const float* vr = sv + key * kFd;
                const float4 va = reinterpret_cast<const float4*>(vr)[lk];
                const float4 vb = reinterpret_cast<const float4*>(vr + 32)[lk];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tv[i][0] = fmaf(pv[i], va.x, tv[i][0]);
                    tv[i][1] = fmaf(pv[i], va.y, tv[i][1]);
                    tv[i][2] = fmaf(pv[i], va.z, tv[i][2]);
                    tv[i][3] = fmaf(pv[i], va.w, tv[i][3]);
                    tv[i][4] = fmaf(pv[i], vb.x, tv[i][4]);
                    tv[i][5] = fmaf(pv[i], vb.y, tv[i][5]);
                    tv[i][6] = fmaf(pv[i], vb.z, tv[i][6]);
                    tv[i][7] = fmaf(pv[i], vb.w, tv[i][7]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 8; ++c) o[i][c] = __fadd_rn(__fmul_rn(o[i][c], corr[i]), tv[i][c]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t qi = q0 + qr0 + i;
        if (qi >= n) continue;
        float* orow = out + (size_t) qi * V::kDim + h * kFd;
        reinterpret_cast<float4*>(orow)[lk] = make_float4(__fdiv_rn(o[i][0], l[i]), __fdiv_rn(o[i][1], l[i]),
                                                          __fdiv_rn(o[i][2], l[i]), __fdiv_rn(o[i][3], l[i]));
        reinterpret_cast<float4*>(orow + 32)[lk] = make_float4(__fdiv_rn(o[i][4], l[i]), __fdiv_rn(o[i][5], l[i]),
                                                               __fdiv_rn(o[i][6], l[i]), __fdiv_rn(o[i][7], l[i]));
    }
}

/// h = gelu_erf(h + b) when b != nullptr, else gelu_erf(h)
__global__ void k_gelu_erf(float* __restrict__ h, const float* __restrict__ b, int64_t rows, int width) {
    const int64_t n = rows * width;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = b ? __fadd_rn(h[i], b[i % width]) : h[i];
        h[i] = __fmul_rn(__fmul_rn(v, 0.5f), __fadd_rn(1.0f, erff(__fmul_rn(v, kSqrtHalf))));
    }
}

/// 2 x 2 spatial merge (llama.cpp build_patch_merge_permute): patch grid [gh, gw, kDim] -> merged cells [L, 4 * kDim]
/// with cell (my, mx) concatenating [patch(2*my, 2*mx), patch(2*my, 2*mx+1), patch(2*my+1, 2*mx), patch(2*my+1, 2*mx+1)].
__global__ void k_merge(const float* __restrict__ patches, float* __restrict__ u, int gw, int64_t cells) {
    const int ow = gw / V::kMerge;
    const int64_t n = cells * V::kMergeIn;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t l = i / V::kMergeIn;
        const int col = (int) (i % V::kMergeIn);
        const int sub = col / V::kDim;   // 0..3: (ky << 1) | kx
        const int c = col % V::kDim;
        const int y = 2 * (int) (l / ow) + (sub >> 1);
        const int x = 2 * (int) (l % ow) + (sub & 1);
        u[i] = patches[((int64_t) y * gw + x) * V::kDim + c];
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

/// Bilinear resampling of the 32 x 32 position grid to gh x gw matching ggml_compute_forward_upscale_f32
/// (GGML_SCALE_MODE_BILINEAR, align_corners=False, pixel_offset=0.5f).
void resample_grid(const float* grid, int gh, int gw, float* out) {
    if (gh == V::kGrid && gw == V::kGrid) {
        std::memcpy(out, grid, (size_t) V::kGrid * V::kGrid * V::kDim * sizeof(float));
        return;
    }
    struct Axis {
        int i0, i1;
        float l0, l1;
    };
    auto axis = [](int n_out) {
        std::vector<Axis> a((size_t) n_out);
        const float sf = (float) n_out / (float) V::kGrid;
        for (int i = 0; i < n_out; ++i) {
            const float src = ((float) i + 0.5f) / sf - 0.5f;
            int i0 = (int) std::floor(src);
            int i1 = i0 + 1;
            i0 = std::max(0, std::min(i0, V::kGrid - 1));
            i1 = std::max(0, std::min(i1, V::kGrid - 1));
            const float l1 = std::max(0.0f, std::min(src - (float) i0, 1.0f));
            a[(size_t) i] = {i0, i1, 1.0f - l1, l1};
        }
        return a;
    };
    const std::vector<Axis> ah = axis(gh), aw = axis(gw);
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
            const Axis& h = ah[(size_t) y];
            const Axis& w = aw[(size_t) x];
            const float w00 = h.l0 * w.l0, w01 = h.l0 * w.l1, w10 = h.l1 * w.l0, w11 = h.l1 * w.l1;
            const float* p00 = grid + ((size_t) h.i0 * V::kGrid + w.i0) * V::kDim;
            const float* p01 = grid + ((size_t) h.i0 * V::kGrid + w.i1) * V::kDim;
            const float* p10 = grid + ((size_t) h.i1 * V::kGrid + w.i0) * V::kDim;
            const float* p11 = grid + ((size_t) h.i1 * V::kGrid + w.i1) * V::kDim;
            float* o = out + ((size_t) y * gw + x) * V::kDim;
            for (int c = 0; c < V::kDim; ++c) o[c] = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
        }
}

}  // namespace

Inkling2Vision::Inkling2Vision(HostAlloc alloc, HostFree free) : alloc_(std::move(alloc)), free_(std::move(free)) {}

Inkling2Vision::~Inkling2Vision() {
    if (host_ && free_) free_(host_);
}

size_t Inkling2Vision::workspace_bytes(int gh, int gw) { return plan_of(gh, gw).total; }

bool Inkling2Vision::load(const TensorSource& src, std::string& err) {
    if (host_) return true;
    uint8_t* host = static_cast<uint8_t*>(alloc_ ? alloc_(kHostBytes) : nullptr);
    if (!host) {
        err = "the image encoder's weights: " + std::to_string(kHostBytes >> 20) + " MiB of pinned memory refused";
        return false;
    }
    auto fail = [&](const std::string& why) {
        free_(host);
        err = "the image encoder's weights (the mmproj): " + why;
        return false;
    };
    auto take = [&](const std::string& name, uint32_t want_type, std::vector<uint64_t> want_shape, uint8_t* dst) -> bool {
        uint32_t type = 0;
        std::vector<uint64_t> shape;
        const uint8_t* data = nullptr;
        if (!src(name, type, shape, data) || !data) return fail("it has no " + name);
        if (type != want_type || shape != want_shape) {
            std::string s;
            for (uint64_t d : shape) s += (s.empty() ? "" : " x ") + std::to_string(d);
            return fail(name + " is ggml type " + std::to_string(type) + " [" + s + "], not the encoder's");
        }
        uint64_t elems = 1;
        for (uint64_t d : shape) elems *= d;
        std::memcpy(dst, data, (size_t) elems * (type == 30 ? 2 : 4));
        return true;
    };
    float* p0 = reinterpret_cast<float*>(host + kHostP0);
    const uint64_t D = kDim;
    std::vector<float> cls_pos(kDim);
    if (!take("v.patch_embd.weight", 0, {kPatch, kPatch, 3, D}, reinterpret_cast<uint8_t*>(p0 + kPeW)) ||
        !take("v.class_embd", 0, {D}, reinterpret_cast<uint8_t*>(p0 + kCls)) ||
        !take("v.class_position_embd.weight", 0, {D}, reinterpret_cast<uint8_t*>(cls_pos.data())) ||
        !take("v.pre_ln.weight", 0, {D}, reinterpret_cast<uint8_t*>(p0 + kPreLnW)) ||
        !take("v.pre_ln.bias", 0, {D}, reinterpret_cast<uint8_t*>(p0 + kPreLnB)) ||
        !take("v.position_embd.weight", 0, {D, (uint64_t) kGrid * kGrid}, host + kHostGrid) ||
        !take("mm.1.weight", 30, {(uint64_t) kMergeIn, (uint64_t) kProjHid}, host + kHostM1) ||
        !take("mm.2.weight", 30, {(uint64_t) kProjHid, (uint64_t) kOut}, host + kHostM2))
        return false;
    for (int c = 0; c < kDim; ++c) p0[kCls + c] += cls_pos[(size_t) c];

    for (int i = 0; i < kLayers; ++i) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        uint8_t* blk = host + kHostBlocks + (size_t) i * kBlockBytes;
        uint16_t* m = reinterpret_cast<uint16_t*>(blk);
        float* v = reinterpret_cast<float*>(blk + kMats * 2);
        auto mat = [&](size_t at) { return reinterpret_cast<uint8_t*>(m + at); };
        auto vec = [&](size_t at) { return reinterpret_cast<uint8_t*>(v + at); };
        if (!take(b + "attn_q.weight", 30, {D, D}, mat(kWqkv)) ||
            !take(b + "attn_k.weight", 30, {D, D}, mat(kWqkv + D * D)) ||
            !take(b + "attn_v.weight", 30, {D, D}, mat(kWqkv + 2 * D * D)) ||
            !take(b + "attn_out.weight", 30, {D, D}, mat(kWo)) ||
            !take(b + "ffn_up.weight", 30, {D, (uint64_t) kInter}, mat(kWup)) ||
            !take(b + "ffn_down.weight", 30, {(uint64_t) kInter, D}, mat(kWdown)) ||
            !take(b + "ln1.weight", 0, {D}, vec(kLn1w)) || !take(b + "ln1.bias", 0, {D}, vec(kLn1b)) ||
            !take(b + "attn_q.bias", 0, {D}, vec(kBqkv)) || !take(b + "attn_k.bias", 0, {D}, vec(kBqkv + D)) ||
            !take(b + "attn_v.bias", 0, {D}, vec(kBqkv + 2 * D)) || !take(b + "attn_out.bias", 0, {D}, vec(kBo)) ||
            !take(b + "ls1.weight", 0, {D}, vec(kLs1)) || !take(b + "ln2.weight", 0, {D}, vec(kLn2w)) ||
            !take(b + "ln2.bias", 0, {D}, vec(kLn2b)) || !take(b + "ffn_up.bias", 0, {(uint64_t) kInter}, vec(kBup)) ||
            !take(b + "ffn_down.bias", 0, {D}, vec(kBdown)) || !take(b + "ls2.weight", 0, {D}, vec(kLs2)))
            return false;
    }
    host_ = host;
    host_bytes_ = kHostBytes;
    return true;
}

bool Inkling2Vision::encode(void* blas, void* stream, void* copy_stream, void* workspace, size_t ws_bytes, const float* patches, int gh,
                            int gw, float* rows, std::string& err) {
    if (!host_) {
        err = "the image encoder's weights are not loaded";
        return false;
    }
    const Plan p = plan_of(gh, gw);
    if (p.total == 0) {
        err = "a picture of " + std::to_string(gh) + " x " + std::to_string(gw) +
              " patches is not one the encoder takes (both sides even, at most " + std::to_string(kMaxPatches) + " patches)";
        return false;
    }
    if (ws_bytes < p.total) {
        err = "the image encoder's workspace is " + std::to_string(ws_bytes >> 20) + " MiB, the picture needs " +
              std::to_string(p.total >> 20);
        return false;
    }
    const int64_t n = p.n, np = p.n_pos, L = p.L;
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
        bytes = kChunkBytes;
        const int c = k - kLayers;
        return c < kM1Chunks ? host_ + kHostM1 + (size_t) c * kChunkBytes : host_ + kHostM2 + (size_t) (c - kM1Chunks) * kChunkBytes;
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
    auto proj_chunk_in = [&](int k) -> bool {
        cudaStreamWaitEvent(g.s, copied[k & 1], 0);
        k_widen<<<grid_of((int64_t) kChunkElems, 256), 256, 0, g.s>>>(reinterpret_cast<const uint16_t*>(st[k & 1]), wf,
                                                                      (int64_t) kChunkElems);
        done(k);
        return cuda_ok("a projector chunk", err);
    };

    // Upload P0, start streaming first 2 blocks, upload patches and resampled 2D position embeddings
    cudaMemcpyAsync(w0, host_ + kHostP0, kP0Floats * sizeof(float), cudaMemcpyHostToDevice, g.s);
    issue(0);
    issue(1);
    cudaMemcpyAsync(big, patches, (size_t) n * kPatchIn * sizeof(float), cudaMemcpyHostToDevice, g.s);
    {
        std::vector<float> pos((size_t) n * kDim);
        resample_grid(reinterpret_cast<const float*>(host_ + kHostGrid), gh, gw, pos.data());
        cudaMemcpyAsync(t, pos.data(), pos.size() * sizeof(float), cudaMemcpyHostToDevice, g.s);
        if (cudaStreamSynchronize(g.s) != cudaSuccess) return cuda_ok("the patches' upload", err);
    }
    if (!cuda_ok("the patches", err)) return false;

    // 1. Patch embedding -> x[1..n], add resampled pos_embd, prepend CLS -> x[0], apply pre_ln
    if (!linear(g.h, big, kPatchIn, w0 + kPeW, kPatchIn, kPatchIn, kDim, n, x + kDim, kDim, "the patch embedding", err)) return false;
    k_add<<<grid_of(n * kDim, 256), 256, 0, g.s>>>(x + kDim, t, n * kDim);
    cudaMemcpyAsync(x, w0 + kCls, (size_t) kDim * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
    k_layernorm<<<(unsigned) np, 256, 0, g.s>>>(x, w0 + kPreLnW, w0 + kPreLnB, x);
    if (!cuda_ok("the patch embedding and pre_ln", err)) return false;

    const float one = 1.0f, zero = 0.0f, scale = (float) (1.0 / std::sqrt((double) kHeadDim));
    const size_t smem = (size_t) np * sizeof(float);
    if (!venc_fused() && smem > (48u << 10) &&
        cudaFuncSetAttribute(k_softmax, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess)
        return cuda_ok("the softmax's shared memory", err);
    if (venc_fused() && cudaFuncSetAttribute(k_attn_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kFusedSmem) != cudaSuccess)
        return cuda_ok("the fused attention's shared memory", err);

    // 2. 23 ViT blocks
    for (int il = 0; il < kLayers; ++il) {
        if (!block_in(il)) return false;
        const float *wqkv = wf + kWqkv, *wo = wf + kWo, *wup = wf + kWup, *wdown = wf + kWdown, *vv = wf + kMats;
        // ln1 -> qkv + bias -> 2D RoPE on q and k
        k_layernorm<<<(unsigned) np, 256, 0, g.s>>>(x, vv + kLn1w, vv + kLn1b, t);
        if (!linear(g.h, t, kDim, wqkv, kDim, kDim, kQkv, np, big, kQkv, "the attention's qkv", err)) return false;
        k_bias<<<grid_of(np * kQkv, 256), 256, 0, g.s>>>(big, vv + kBqkv, np, kQkv);
        k_rope_2d<<<grid_of(np * kHeads * (kHeadDim / 4), 256), 256, 0, g.s>>>(big, (int) np, gw);
        if (!cuda_ok("qkv bias and 2D RoPE", err)) return false;

        // Bidirectional 16-head attention
        const float* q = big;
        const float* k = big + kDim;
        const float* v = big + 2 * kDim;
        if (venc_fused()) {
            k_attn_fused<<<dim3((unsigned) ((np + kFq - 1) / kFq), (unsigned) kHeads), 256, kFusedSmem, g.s>>>(big, t, (int) np, scale);
            if (!cuda_ok("the attention", err)) return false;
        }
        for (int64_t q0 = 0; q0 < np && !venc_fused(); q0 += p.qc) {
            const int qb = (int) std::min<int64_t>(p.qc, np - q0);
            if (!blas_ok(cublasSgemmStridedBatched(g.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) np, qb, kHeadDim, &scale, k, kQkv, kHeadDim,
                                                   q + q0 * kQkv, kQkv, kHeadDim, &zero, sc, (int) np, (long long) qb * np, kHeads),
                         "the attention's scores", err))
                return false;
            k_softmax<<<(unsigned) (kHeads * qb), 512, smem, g.s>>>(sc, (int) np);
            if (!cuda_ok("the attention's softmax", err)) return false;
            for (int64_t j0 = 0; j0 < np; j0 += kSumBlock) {
                const int kb = (int) std::min<int64_t>(kSumBlock, np - j0);
                if (!blas_ok(cublasSgemmStridedBatched(g.h, CUBLAS_OP_N, CUBLAS_OP_N, kHeadDim, qb, kb, &one, v + j0 * kQkv, kQkv,
                                                       kHeadDim, sc + j0, (int) np, (long long) qb * np, j0 ? &one : &zero,
                                                       t + q0 * kDim, kDim, kHeadDim, kHeads),
                             "the attention's output", err))
                    return false;
            }
        }
        // Output projection + bias, scaled by ls1, + residual
        if (!linear(g.h, t, kDim, wo, kDim, kDim, kDim, np, big, kDim, "the attention's output projection", err)) return false;
        k_residual_ls<<<grid_of(np * kDim, 256), 256, 0, g.s>>>(x, big, vv + kBo, vv + kLs1, np, kDim);

        // ln2 -> ffn_up + bias -> GELU_ERF -> ffn_down + bias, scaled by ls2, + residual
        k_layernorm<<<(unsigned) np, 256, 0, g.s>>>(x, vv + kLn2w, vv + kLn2b, t);
        if (!linear(g.h, t, kDim, wup, kDim, kDim, kInter, np, big, kInter, "the mlp's up", err)) return false;
        k_gelu_erf<<<grid_of(np * kInter, 256), 256, 0, g.s>>>(big, vv + kBup, np, kInter);
        if (!linear(g.h, big, kInter, wdown, kInter, kInter, kDim, np, t, kDim, "the mlp's down", err)) return false;
        k_residual_ls<<<grid_of(np * kDim, 256), 256, 0, g.s>>>(x, t, vv + kBdown, vv + kLs2, np, kDim);
        if (!cuda_ok("a block", err)) return false;
    }

    // 3. Drop CLS (x + kDim), 2 x 2 spatial merge -> u [L, 4096], mm.1 -> GELU_ERF -> mm.2 (no biases)
    float* u = big;
    float* hid = u + L * kMergeIn;
    float* out = hid + L * kProjHid;
    k_merge<<<grid_of(L * kMergeIn, 256), 256, 0, g.s>>>(x + kDim, u, gw, L);
    if (!cuda_ok("the projector's spatial merge", err)) return false;
    for (int c = 0; c < kM1Chunks; ++c) {
        if (!proj_chunk_in(kLayers + c)) return false;
        if (!linear(g.h, u, kMergeIn, wf, kMergeIn, kMergeIn, kChunk, L, hid + (size_t) c * kChunk, kProjHid, "the projector's mm.1", err))
            return false;
    }
    k_gelu_erf<<<grid_of(L * kProjHid, 256), 256, 0, g.s>>>(hid, nullptr, L, kProjHid);
    for (int c = 0; c < kM2Chunks; ++c) {
        if (!proj_chunk_in(kLayers + kM1Chunks + c)) return false;
        if (!linear(g.h, hid, kProjHid, wf, kProjHid, kProjHid, kChunk, L, out + (size_t) c * kChunk, kOut, "the projector's mm.2", err))
            return false;
    }
    if (!cuda_ok("the projector", err)) return false;

    cudaMemcpyAsync(rows, out, (size_t) L * kOut * sizeof(float), cudaMemcpyDeviceToHost, g.s);
    if (cudaStreamSynchronize(g.s) != cudaSuccess || cudaStreamSynchronize(g.cs) != cudaSuccess) return cuda_ok("the rows' copy", err);
    return cuda_ok("the encode", err);
}

}  // namespace strata::x
