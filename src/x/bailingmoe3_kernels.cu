// src/x/bailingmoe3_kernels.cu - CUDA kernels for Ling-3 / BailingMoE3 (Arch::bailingmoe3).
// Compiled into strata_bailingmoe3_kernels so existing model SASS stays unchanged.
// Reference: inclusionAI/Ling-3.1-flash modeling_bailing_moe_v3.py and llama.cpp/src/models/bailingmoe3.cpp (MIT).
#include "strata/x/bailingmoe3_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::x {
namespace {

inline cudaStream_t st(void* s) { return static_cast<cudaStream_t>(s); }
inline int blocks(int64_t n, int bs) { return (int) ((n + bs - 1) / bs); }
inline void check_launch(const char* name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_rn(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))); }
__device__ __forceinline__ int64_t pos_of(const int64_t* pos_dev, int64_t pos0) { return pos_dev ? *pos_dev : pos0; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ------------------------------------------------------------------ KDA gates (positive A, no negation)

__global__ void b3_kda_gates_w_kernel(float* __restrict__ g, const float* __restrict__ dt,
                                      const float* __restrict__ A, float lb, float* __restrict__ beta,
                                      int H, int S, int T) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        float& b = beta[(size_t) t * H + i];
        b = sigmoid_f(b);
    }
    const int HS = H * S;
    if (i >= HS) return;
    const int h = i / S;
    float* gr = g + (size_t) t * HS;
    float v = gr[i] + dt[i];
    if (lb > -INFINITY) {
        v = lb * sigmoid_f(v * A[h]);
    } else {
        v = -(v > 20.0f ? v : log1pf(expf(v))) * A[h];
    }
    gr[i] = v;
}

// ------------------------------------------------------------------ MLA Q split & head-wise gate

constexpr int kLat = 512;
constexpr int kRope = 64;
constexpr int kRow = kLat + kRope;   // 576
constexpr int kPart = kLat + 2;      // 514 (512 latent accumulators + m + l)
constexpr int kAc = 32;              // cache rows per shared-memory tile
constexpr int kAh = 16;              // attention heads per block (2 per warp, 8 warps = 256 threads)

__global__ void b3_q_split_kernel(const float* __restrict__ q, float* __restrict__ qn,
                                  float* __restrict__ qf, int H, int Dn, int Dr, int T) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int Dk = Dn + Dr;
    const float* src = q + ((size_t) t * H + h) * Dk;
    for (int i = threadIdx.x; i < Dk; i += blockDim.x) {
        if (i < Dn) qn[((size_t) h * T + t) * Dn + i] = src[i];
        else qf[((size_t) t * H + h) * kRow + kLat + (i - Dn)] = src[i];
    }
}

__global__ void b3_head_gate_mul_kernel(float* __restrict__ o, const float* __restrict__ gate,
                                        int T, int H, int Dv) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) T * H * Dv;
    if (idx >= tot) return;
    const int64_t th = idx / Dv;
    o[idx] = __fmul_rn(o[idx], sigmoid_rn(gate[th]));
}

// ------------------------------------------------------------------ Full-context causal absorbed MLA attention

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define STRATA_B3_MMA 1
#else
#define STRATA_B3_MMA 0
#endif

__device__ __forceinline__ void b3_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if STRATA_B3_MMA
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void b3_ldsm_x4(uint32_t* r, const void* p) {
#if STRATA_B3_MMA
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#endif
}

__device__ __forceinline__ void b3_ldsm_x2(uint32_t* r, const void* p) {
#if STRATA_B3_MMA
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
#endif
}

__device__ __forceinline__ void b3_ldsm_x4_t(uint32_t* r, const void* p) {
#if STRATA_B3_MMA
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#endif
}

__device__ __forceinline__ void b3_cp16(void* smem, const void* gmem, bool valid) {
#if STRATA_B3_MMA
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}

__device__ __forceinline__ void b3_cp_commit() {
#if STRATA_B3_MMA
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void b3_cp_wait() {
#if STRATA_B3_MMA
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ uint32_t b3_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

constexpr int kB3AmCh = 32;
constexpr int kB3AmDims = 128;
constexpr int kB3AmRope = 16;
constexpr int kB3AmStride = kB3AmDims + kB3AmRope + 8;   // 152 halfs = 304 bytes (bank-conflict-free for ldmatrix)
constexpr float kB3Log2e = 1.4426950408889634f;

struct B3AmSmem {
    __half kv[4][kB3AmCh][kB3AmStride];   // 38,912 B: per-warp [128 latent | 16 rope]
    union {
        float part[4][16][kB3AmCh + 1];   // 8,448 B: partial scores from the 4 warps
        float p[16][kB3AmCh + 1];         // 2,112 B: softmax weights (written per-(r,c) strictly after reading part)
    } u;
    float alpha[16], lsum[16], mrow[16], qmax[4];   // 208 B -> total 47,568 B <= 48 KiB static smem
};

/// Ampere+ Tensor Core (mma.sync m16n8k16) FlashMLA kernel for BailingMoE3 (D_k = 576 = 512 latent + 64 rope, D_v = 512).
/// 4 warps = 128 threads, 16 heads per block, 2 blocks/SM. Each warp owns 128 latent dims + 16 rope dims.
/// HI_LO=true splits Q and P into hi+lo FP16 pairs (~22-bit precision, matching FP32); HI_LO=false uses single FP16.
/// L2-friendly grid:
///   n_split > 1 (decode):  grid(T, H/16, n_split) -> all T*(H/16) blocks of a split-K chunk execute together in L2
///   n_split == 1 (prefill): grid(H/16, T, 1)      -> all 4 head groups of adjacent tokens share KV rows in L2
template <bool HI_LO>
__global__ void __launch_bounds__(128, 2)
b3_attend_mma_kernel(const float* __restrict__ q, const __half* __restrict__ cache, int64_t rows,
                     float scale, float* __restrict__ ctx, float* __restrict__ partial,
                     int n_split, int H, int64_t pos0_arg, const int64_t* __restrict__ pos_dev) {
#if STRATA_B3_MMA
    __shared__ __align__(16) B3AmSmem S;
    const int s = (n_split > 1) ? (int) blockIdx.z : 0;
    const int hg = (n_split > 1) ? (int) blockIdx.y : (int) blockIdx.x;
    const int t = (n_split > 1) ? (int) blockIdx.x : (int) blockIdx.y;
    const int64_t p = pos_of(pos_dev, pos0_arg) + t;
    const int nc_all = (int) (p + 1 < rows ? p + 1 : rows);
    const int n_chunks = (nc_all + kB3AmCh - 1) / kB3AmCh;
    const int cps = (n_chunks + n_split - 1) / n_split;
    const int c_begin = s * cps;
    const int c_end = n_chunks < c_begin + cps ? n_chunks : c_begin + cps;
    if (c_begin >= c_end) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * kB3AmDims;
    const int rope0 = kLat + warp * kB3AmRope;
    const float* qb = q + ((size_t) t * H + (size_t) hg * 16) * kRow;

    float2 qf[9][4];
    float qm = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
        const int cbase = kk < 8 ? (dim0 + kk * 16) : rope0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8;
            const int col = cbase + 2 * tig + (r >> 1) * 8;
            qf[kk][r] = *reinterpret_cast<const float2*>(qb + (size_t) row * kRow + col);
            qm = fmaxf(qm, fmaxf(fabsf(qf[kk][r].x), fabsf(qf[kk][r].y)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (tid < 16) {
        S.mrow[tid] = -INFINITY;
        S.lsum[tid] = 0.0f;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale * kB3Log2e, qe - 14);
    uint32_t qh[9][4], ql[9][4];
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float2 x = qf[kk][r];
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            if constexpr (HI_LO) {
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
                ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
            }
        }
    }

    auto issue = [&](int kc0) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = lane + 32 * j;
            const int c = idx >> 4;
            const int pc = idx & 15;
            const bool ok = (kc0 + c) < nc_all;
            const __half* src = cache + (size_t) (ok ? (kc0 + c) : 0) * kRow + dim0 + pc * 8;
            b3_cp16(&S.kv[warp][c][pc * 8], src, ok);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = lane + 32 * j;
            const int c = idx >> 1;
            const int pc = idx & 1;
            const bool ok = (kc0 + c) < nc_all;
            const __half* src = cache + (size_t) (ok ? (kc0 + c) : 0) * kRow + rope0 + pc * 8;
            b3_cp16(&S.kv[warp][c][kB3AmDims + pc * 8], src, ok);
        }
        b3_cp_commit();
    };

    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    issue(c_begin * kB3AmCh);

    for (int ci = c_begin; ci < c_end; ++ci) {
        const int k0 = ci * kB3AmCh;
        b3_cp_wait<0>();
        __syncwarp();
        // Q * K^T over this warp's 128 latent + 16 rope dims
        {
            const __half* Kt = &S.kv[warp][0][0];
#pragma unroll
            for (int nt = 0; nt < kB3AmCh / 8; ++nt) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk2 = 0; kk2 < 4; ++kk2) {
                    uint32_t b[4];
                    b3_ldsm_x4(b, Kt + (nt * 8 + (lane & 7)) * kB3AmStride + kk2 * 32 + (lane >> 3) * 8);
                    b3_mma16816(tg, qh[2 * kk2], b);
                    if constexpr (HI_LO) b3_mma16816(tg, ql[2 * kk2], b);
                    b3_mma16816(tg, qh[2 * kk2 + 1], b + 2);
                    if constexpr (HI_LO) b3_mma16816(tg, ql[2 * kk2 + 1], b + 2);
                }
                {
                    uint32_t br[2];
                    b3_ldsm_x2(br, Kt + (nt * 8 + (lane & 7)) * kB3AmStride + kB3AmDims + ((lane >> 3) & 1) * 8);
                    b3_mma16816(tg, qh[8], br);
                    if constexpr (HI_LO) b3_mma16816(tg, ql[8], br);
                }
                const int c = nt * 8 + 2 * tig;
                S.u.part[warp][gid][c] = tg[0];
                S.u.part[warp][gid][c + 1] = tg[1];
                S.u.part[warp][gid + 8][c] = tg[2];
                S.u.part[warp][gid + 8][c + 1] = tg[3];
            }
        }
        __syncthreads();
        // Online softmax across the 4 warps' summed partial scores (8 threads per head row)
        {
            const int r = tid >> 3, sub = tid & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = (k0 + c < nc_all)
                           ? (((S.u.part[0][r][c] + S.u.part[1][r][c]) + S.u.part[2][r][c]) + S.u.part[3][r][c]) * qdown
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.u.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // P * V over this warp's 128 latent output dims
        {
            const __half* Vt = &S.kv[warp][0][0];
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] *= a0;
                acc[j][1] *= a0;
                acc[j][2] *= a1;
                acc[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kB3AmCh / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float p00 = S.u.p[gid][cA] * 16384.0f, p01 = S.u.p[gid][cA + 1] * 16384.0f;
                const float p10 = S.u.p[gid + 8][cA] * 16384.0f, p11 = S.u.p[gid + 8][cA + 1] * 16384.0f;
                const float p02 = S.u.p[gid][cB] * 16384.0f, p03 = S.u.p[gid][cB + 1] * 16384.0f;
                const float p12 = S.u.p[gid + 8][cB] * 16384.0f, p13 = S.u.p[gid + 8][cB + 1] * 16384.0f;
                uint32_t ah[4], al[4];
                ah[0] = b3_pack_h2(p00, p01);
                ah[1] = b3_pack_h2(p10, p11);
                ah[2] = b3_pack_h2(p02, p03);
                ah[3] = b3_pack_h2(p12, p13);
                if constexpr (HI_LO) {
                    const __half2* hh = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(hh[0]); al[0] = b3_pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(hh[1]); al[1] = b3_pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(hh[2]); al[2] = b3_pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(hh[3]); al[3] = b3_pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j2 = 0; j2 < 8; ++j2) {
                    uint32_t b[4];
                    const int m = lane >> 3;
                    b3_ldsm_x4_t(b, Vt + (ks * 16 + (lane & 7) + (m & 1) * 8) * kB3AmStride + (j2 * 2 + (m >> 1)) * 8);
                    b3_mma16816(acc[2 * j2], ah, b);
                    if constexpr (HI_LO) b3_mma16816(acc[2 * j2], al, b);
                    b3_mma16816(acc[2 * j2 + 1], ah, b + 2);
                    if constexpr (HI_LO) b3_mma16816(acc[2 * j2 + 1], al, b + 2);
                }
            }
        }
        __syncwarp();
        if (ci + 1 < c_end) {
            issue((ci + 1) * kB3AmCh);
            __syncthreads();   // finish every warp's S.u.p reads before next iteration writes S.u.part[0]
        }
    }
    __syncthreads();
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = gid + 8 * half, h = hg * 16 + r;
        const float mr = S.mrow[r], lr = S.lsum[r];
        if (n_split == 1) {
            const float inv = (1.0f / 16384.0f) / lr;
            float* o = ctx + ((size_t) t * H + h) * kLat;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = dim0 + j * 8 + 2 * tig;
                *reinterpret_cast<float2*>(o + d) = make_float2(acc[j][2 * half] * inv, acc[j][2 * half + 1] * inv);
            }
        } else {
            float* pp = partial + (((size_t) t * H + h) * n_split + s) * kPart;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = dim0 + j * 8 + 2 * tig;
                *reinterpret_cast<float2*>(pp + d) =
                    make_float2(acc[j][2 * half] * (1.0f / 16384.0f), acc[j][2 * half + 1] * (1.0f / 16384.0f));
            }
            if (warp == 0 && tig == 0) {
                pp[kLat] = mr;   // log2 domain
                pp[kLat + 1] = lr;
            }
        }
    }
    b3_cp_wait<0>();
#else
    __trap();
#endif
}

__device__ __forceinline__ int chunk_span(int nc_all, int n_chunks) {
    // Round rows-per-chunk up to a multiple of kAc (32) so every chunk walks aligned tiles.
    const int raw = (nc_all + n_chunks - 1) / n_chunks;
    const int per = ((raw + kAc - 1) / kAc) * kAc;
    return per > kAc ? per : kAc;
}

/// grid (n_chunks, H / 16, T), 256 threads.
/// n_chunks == 1: each block walks [0, p + 1) and writes normalized ctx directly.
/// n_chunks > 1:  split-K across [0, p + 1) in stripes of `chunk_span(p + 1, n_chunks)` rows into `partial`.
__global__ void __launch_bounds__(256)
b3_attend_kernel(const float* __restrict__ q, const __half* __restrict__ cache, int64_t rows,
                 float scale, float* __restrict__ ctx, float* __restrict__ partial,
                 int n_chunks, int H, int64_t pos0_arg, const int64_t* __restrict__ pos_dev) {
    __shared__ __align__(16) __half tile[kAc][kRow];
    const int chunk = blockIdx.x;
    const int hg = blockIdx.y;
    const int t = blockIdx.z;
    const int64_t p = pos_of(pos_dev, pos0_arg) + t;
    const int nc_all = (int) (p + 1 < rows ? p + 1 : rows);
    int c_begin = 0, c_end = nc_all;
    if (n_chunks > 1) {
        const int per = chunk_span(nc_all, n_chunks);
        c_begin = chunk * per;
        c_end = nc_all < c_begin + per ? nc_all : c_begin + per;
        if (c_begin >= c_end) return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int PK = kRow / 32;   // 18 floats per lane
    constexpr int PV = kLat / 32;   // 16 floats per lane
    float qr[2][PK], acc[2][PV], m[2], l[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int h = hg * kAh + warp * 2 + hh;
        const float* qh = q + ((size_t) t * H + h) * kRow;
#pragma unroll
        for (int i = 0; i < PK; ++i) qr[hh][i] = qh[lane + 32 * i];
#pragma unroll
        for (int i = 0; i < PV; ++i) acc[hh][i] = 0.0f;
        m[hh] = -INFINITY;
        l[hh] = 0.0f;
    }
    for (int c0 = c_begin; c0 < c_end; c0 += kAc) {
        const int nc = (c_end - c0) < kAc ? (c_end - c0) : kAc;
        __syncthreads();
        for (int e = threadIdx.x; e < kAc * (kRow / 8); e += 256) {
            const int c = e / (kRow / 8);
            const int part = e % (kRow / 8);
            uint4 val = make_uint4(0, 0, 0, 0);
            if (c < nc) {
                val = reinterpret_cast<const uint4*>(cache + (size_t) (c0 + c) * kRow)[part];
            }
            reinterpret_cast<uint4*>(&tile[c][0])[part] = val;
        }
        __syncthreads();
        for (int c = 0; c < nc; ++c) {
            float kv[PK];
#pragma unroll
            for (int i = 0; i < PK; ++i) kv[i] = __half2float(tile[c][lane + 32 * i]);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float sv = 0.0f;
#pragma unroll
                for (int i = 0; i < PK; ++i) sv = fmaf(qr[hh][i], kv[i], sv);
                sv = warp_sum(sv) * scale;
                const float mn = fmaxf(m[hh], sv);
                const float corr = expf(m[hh] - mn);
                const float pr = expf(sv - mn);
                l[hh] = l[hh] * corr + pr;
#pragma unroll
                for (int i = 0; i < PV; ++i) acc[hh][i] = acc[hh][i] * corr + pr * kv[i];
                m[hh] = mn;
            }
        }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int h = hg * kAh + warp * 2 + hh;
        if (n_chunks == 1) {
            const float inv = 1.0f / l[hh];
            float* o = ctx + ((size_t) t * H + h) * kLat;
#pragma unroll
            for (int i = 0; i < PV; ++i) o[lane + 32 * i] = acc[hh][i] * inv;
        } else {
            float* o = partial + (((size_t) t * H + h) * n_chunks + chunk) * kPart;
#pragma unroll
            for (int i = 0; i < PV; ++i) o[lane + 32 * i] = acc[hh][i];
            if (lane == 0) {
                o[kLat] = m[hh];
                o[kLat + 1] = l[hh];
            }
        }
    }
}

/// grid (H, T), 256 threads: merge active split-K chunks for full-context causal MLA.
template <bool LOG2 = false>
__global__ void __launch_bounds__(256)
b3_attend_merge_kernel(const float* __restrict__ partial, float* __restrict__ ctx,
                       int n_chunks, int H, int T_span, int64_t rows, int64_t pos0_arg,
                       const int64_t* __restrict__ pos_dev) {
    __shared__ float sw[32];
    __shared__ float s_inv;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int64_t p0 = pos_of(pos_dev, pos0_arg);
    const int64_t p_end = (T_span > 1) ? (p0 + T_span) : (p0 + t + 1);
    const int nc_all = (int) (p_end < rows ? p_end : rows);
    int active;
    if constexpr (LOG2) {
        const int nc = (nc_all + kB3AmCh - 1) / kB3AmCh;
        const int cps = (nc + n_chunks - 1) / n_chunks;
        active = (nc + cps - 1) / cps;
    } else {
        const int per = chunk_span(nc_all, n_chunks);
        active = (nc_all + per - 1) / per;
    }
    const float* base = partial + ((size_t) t * H + h) * n_chunks * kPart;
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const float mc = lane < active ? base[(size_t) lane * kPart + kLat] : -INFINITY;
        float M = mc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float w = (lane < active && mc > -INFINITY) ? (LOG2 ? exp2f(mc - M) : expf(mc - M)) : 0.0f;
        sw[lane] = w;
        const float lc = (lane < active && mc > -INFINITY) ? base[(size_t) lane * kPart + kLat + 1] : 0.0f;
        const float L = warp_sum(w * lc);
        if (lane == 0) s_inv = 1.0f / L;
    }
    __syncthreads();
    const float inv = s_inv;
    float* out = ctx + ((size_t) t * H + h) * kLat;
    for (int d = threadIdx.x; d < kLat; d += 256) {
        float a = 0.0f;
        for (int c = 0; c < active; ++c) a = fmaf(sw[c], base[(size_t) c * kPart + d], a);
        out[d] = a * inv;
    }
}

// ------------------------------------------------------------------ Post-SiLU clamped SwiGLU

__device__ __forceinline__ float post_silu_swiglu(float gv, float uv, float limit) {
    float sv = gv / (1.0f + expf(-gv));
    if (limit > 0.0f) {
        sv = fminf(sv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return sv * uv;
}

__global__ void b3_swiglu_clamp_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                       float* out, int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = post_silu_swiglu(g[i], u[i], limit);
}

__global__ void b3_swiglu_clamp_split_kernel(const float* __restrict__ gu, float* __restrict__ h,
                                             int64_t rows, int nf, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nf) return;
    const int64_t r = i / nf, c = i % nf;
    const float* row = gu + r * (2 * (int64_t) nf);
    h[i] = post_silu_swiglu(row[c], row[nf + c], limit);
}

__global__ void b3_swiglu_clamp_inplace_kernel(float* gu, int64_t rows, int nf, int64_t ld, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nf) return;
    const int64_t r = i / nf, c = i % nf;
    float* row = gu + r * ld;
    row[c] = post_silu_swiglu(row[c], row[nf + c], limit);
}

// ------------------------------------------------------------------ Grouped Sigmoid MoE Router

/// Warp-cooperative helper: mask experts outside the top `topk_group` groups (scored by sum of top-2 scores per group).
/// Matches llama.cpp's DeepSeek-V3 / BailingMoE3 grouped routing.
template <int EPL>
__device__ __forceinline__ void apply_group_mask(float sc[EPL], int E, int n_group, int topk_group, int lane) {
    if (n_group <= 1 || topk_group >= n_group) return;
    const int per_g = E / n_group;
    float my_gscore = -INFINITY;
    for (int g = 0; g < n_group; ++g) {
        const int g0 = g * per_g;
        const int g1 = g0 + per_g;
        // Top-1 in group g
        float v1 = -INFINITY;
        int e1 = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            const int e = lane + 32 * i;
            if (e >= g0 && e < g1 && sc[i] > v1) {
                v1 = sc[i];
                e1 = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v1, o);
            const int oe = __shfl_xor_sync(0xffffffffu, e1, o);
            if (ov > v1 || (ov == v1 && oe < e1)) {
                v1 = ov;
                e1 = oe;
            }
        }
        // Top-2 in group g (excluding e1)
        float v2 = -INFINITY;
        int e2 = 0x7fffffff;
        if (per_g >= 2) {
#pragma unroll
            for (int i = 0; i < EPL; ++i) {
                const int e = lane + 32 * i;
                if (e >= g0 && e < g1 && e != e1 && sc[i] > v2) {
                    v2 = sc[i];
                    e2 = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v2, o);
                const int oe = __shfl_xor_sync(0xffffffffu, e2, o);
                if (ov > v2 || (ov == v2 && oe < e2)) {
                    v2 = ov;
                    e2 = oe;
                }
            }
        } else {
            v2 = 0.0f;
        }
        if (lane == g) my_gscore = v1 + v2;
    }
    // Select top `topk_group` groups (n_group <= 32, one group score per lane)
    uint32_t gmask = 0u;
    float gs = lane < n_group ? my_gscore : -INFINITY;
    for (int r = 0; r < topk_group; ++r) {
        float bv = gs;
        int bg = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int og = __shfl_xor_sync(0xffffffffu, bg, o);
            if (ov > bv || (ov == bv && og < bg)) {
                bv = ov;
                bg = og;
            }
        }
        gmask |= (1u << bg);
        if (lane == bg) gs = -INFINITY;
    }
    // Mask out experts outside selected groups
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const int e = lane + 32 * i;
        if (e < E) {
            const int g = e / per_g;
            if (((gmask >> g) & 1u) == 0u) sc[i] = -INFINITY;
        }
    }
}

template <int EPL>
__global__ void __launch_bounds__(128)
b3_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int k,
                int n_group, int topk_group, int ew_norm, float scale,
                int32_t* __restrict__ ids, float* __restrict__ weights, int T,
                const float* __restrict__ pen) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + (size_t) t * E;
    float pr[EPL], sc[EPL];
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const int e = lane + 32 * i;
        if (e < E) {
            const float p = sigmoid_f(lg[e]);
            const float pv = isnan(p) ? -FLT_MAX : p;
            pr[i] = pv;
            const float u = bias ? pv + bias[e] : pv;
            sc[i] = pen ? u - pen[e] : u;
        } else {
            pr[i] = 0.0f;
            sc[i] = -INFINITY;
        }
    }
    apply_group_mask<EPL>(sc, E, n_group, topk_group, lane);

    int32_t* id_out = ids + (size_t) t * k;
    float* wt_out = weights + (size_t) t * k;
    float my_w = 0.0f;
    for (int r = 0; r < k; ++r) {
        float bv = sc[0], bp = pr[0];
        int be = lane;
#pragma unroll
        for (int i = 1; i < EPL; ++i) {
            const int e = lane + 32 * i;
            if (e < E && sc[i] > bv) {
                bv = sc[i];
                bp = pr[i];
                be = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                bp = op;
                be = oe;
            }
        }
        if ((be & 31) == lane) {
#pragma unroll
            for (int i = 0; i < EPL; ++i)
                if (i == (be >> 5)) sc[i] = -INFINITY;
        }
        if (lane == r) {
            id_out[r] = be;
            my_w = bp;
        }
    }
    if (ew_norm) {
        const float wsum = warp_sum(lane < k ? my_w : 0.0f);
        if (lane < k) wt_out[lane] = my_w * (scale / fmaxf(wsum, 6.103515625e-5f));
    } else {
        if (lane < k) wt_out[lane] = my_w * scale;
    }
}

template <int EPL, bool STRONG>
__global__ void __launch_bounds__(1024)
b3_route_publish_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int k,
                        int n_group, int topk_group, int ew_norm, float scale,
                        int32_t* __restrict__ ids, float* __restrict__ weights, int T,
                        const float* __restrict__ pen, const float* __restrict__ x, int n_x,
                        int32_t* __restrict__ m_ids, float* __restrict__ m_x,
                        volatile uint32_t* __restrict__ m_seq, uint32_t* __restrict__ d_cnt,
                        uint8_t* __restrict__ m_strong, float strong_margin) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (wid < T) {
        const int t = wid;
        const float* lg = logits + (size_t) t * E;
        float pr[EPL], sc[EPL];
        uint32_t pen_mask = 0u;
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            const int e = lane + 32 * i;
            if (e < E) {
                const float p = sigmoid_f(lg[e]);
                const float pv = isnan(p) ? -FLT_MAX : p;
                pr[i] = pv;
                const float u = bias ? pv + bias[e] : pv;
                const float pn = pen ? pen[e] : 0.0f;
                if constexpr (STRONG)
                    if (pn > 0.0f) pen_mask |= (1u << i);
                sc[i] = u - pn;
            } else {
                pr[i] = 0.0f;
                sc[i] = -INFINITY;
            }
        }
        apply_group_mask<EPL>(sc, E, n_group, topk_group, lane);

        int32_t* id_out = ids + (size_t) t * k;
        float* wt_out = weights + (size_t) t * k;
        int32_t* mid_out = m_ids + (size_t) t * k;
        float my_w = 0.0f, my_s = -INFINITY;
        int my_e = -1;
        for (int r = 0; r < k; ++r) {
            float bv = sc[0], bp = pr[0];
            int be = lane;
#pragma unroll
            for (int i = 1; i < EPL; ++i) {
                const int e = lane + 32 * i;
                if (e < E && sc[i] > bv) {
                    bv = sc[i];
                    bp = pr[i];
                    be = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const float op = __shfl_xor_sync(0xffffffffu, bp, o);
                const int oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov;
                    bp = op;
                    be = oe;
                }
            }
            if ((be & 31) == lane) {
#pragma unroll
                for (int i = 0; i < EPL; ++i)
                    if (i == (be >> 5)) sc[i] = -INFINITY;
            }
            if (lane == r) {
                id_out[r] = be;
                mid_out[r] = be;
                my_w = bp;
                if constexpr (STRONG) my_s = bv;
                my_e = be;
            }
        }
        if (ew_norm) {
            const float wsum = warp_sum(lane < k ? my_w : 0.0f);
            if (lane < k) wt_out[lane] = my_w * (scale / fmaxf(wsum, 6.103515625e-5f));
        } else {
            if (lane < k) wt_out[lane] = my_w * scale;
        }
        if constexpr (STRONG) {
            uint8_t is_strong = 1u;
            if (pen != nullptr) {
                float r7 = -INFINITY;
#pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    const int e = lane + 32 * i;
                    if (e < E && ((pen_mask >> i) & 1u) == 0u && sc[i] > r7) r7 = sc[i];
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) r7 = fmaxf(r7, __shfl_xor_sync(0xffffffffu, r7, o));
                if (lane < k) {
                    const float op = pen[my_e];
                    is_strong = (op > 0.0f || (my_s - r7 > strong_margin)) ? 1u : 0u;
                }
            }
            if (lane < k) m_strong[(size_t) t * k + lane] = is_strong;
        }
    } else if (x && m_x) {
        const int copy_tid = tid - T * 32;
        const int copy_nt = (32 - T) * 32;
        const int tot = T * n_x;
        for (int i = copy_tid; i < tot; i += copy_nt) m_x[i] = x[i];
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t seq = (*d_cnt) + 1u;
        *d_cnt = seq;
        *m_seq = seq;
        __threadfence_system();
    }
}

template <int EPL>
__global__ void __launch_bounds__(128)
b3_strong_mark_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int k,
                      int n_group, int topk_group, int T, float margin, uint8_t* __restrict__ mark) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + (size_t) t * E;
    float sw[EPL];
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const int e = lane + 32 * i;
        if (e < E) {
            const float p = sigmoid_f(lg[e]);
            const float pv = isnan(p) ? -FLT_MAX : p;
            sw[i] = bias ? pv + bias[e] : pv;
        } else {
            sw[i] = -INFINITY;
        }
    }
    apply_group_mask<EPL>(sw, E, n_group, topk_group, lane);

    float my_v = -INFINITY, last = -INFINITY;
    int my_e = -1;
    for (int r = 0; r <= k; ++r) {
        float bv = sw[0];
        int be = lane;
#pragma unroll
        for (int i = 1; i < EPL; ++i) {
            const int e = lane + 32 * i;
            if (e < E && sw[i] > bv) {
                bv = sw[i];
                be = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
            }
        }
        if (r == k) {
            last = bv;
            break;
        }
        if ((be & 31) == lane) {
#pragma unroll
            for (int i = 0; i < EPL; ++i)
                if (i == (be >> 5)) sw[i] = -INFINITY;
        }
        if (lane == r) {
            my_v = bv;
            my_e = be;
        }
    }
    if (lane < k && my_e >= 0 && my_e < E && my_v - last > margin) mark[my_e] = 1;
}

// ------------------------------------------------------------------ Mixed gate/up group gather

constexpr int kMixGatherMax = 16;
struct MixGroupArgs {
    const uint8_t* blob[kMixGatherMax];
    int64_t up_off, down_off;
};

__global__ void b3_gather_mixed16_kernel(MixGroupArgs ga, int first, int64_t ng, int64_t nu, int64_t nd,
                                         uint4* __restrict__ g_dst, uint4* __restrict__ u_dst,
                                         uint4* __restrict__ d_dst) {
    const int q = first + (int) blockIdx.y;
    const uint4* src = reinterpret_cast<const uint4*>(ga.blob[q]);
    uint4* gd = g_dst + (int64_t) q * ng;
    uint4* ud = u_dst + (int64_t) q * nu;
    uint4* dd = d_dst + (int64_t) q * nd;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) gd[i] = src[i];
    else if (i < ng + nu) ud[i - ng] = src[ga.up_off + (i - ng)];
    else if (i < ng + nu + nd) dd[i - ng - nu] = src[ga.down_off + (i - ng - nu)];
}

__global__ void b3_gather_mixed1_kernel(MixGroupArgs ga, int first, int64_t ng, int64_t nu, int64_t nd,
                                        uint8_t* __restrict__ g_dst, uint8_t* __restrict__ u_dst,
                                        uint8_t* __restrict__ d_dst) {
    const int q = first + (int) blockIdx.y;
    const uint8_t* src = ga.blob[q];
    uint8_t* gd = g_dst + (int64_t) q * ng;
    uint8_t* ud = u_dst + (int64_t) q * nu;
    uint8_t* dd = d_dst + (int64_t) q * nd;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) gd[i] = src[i];
    else if (i < ng + nu) ud[i - ng] = src[ga.up_off + (i - ng)];
    else if (i < ng + nu + nd) dd[i - ng - nu] = src[ga.down_off + (i - ng - nu)];
}

}  // namespace

// ------------------------------------------------------------------ Host launch wrappers

void bailingmoe3_kda_gates_w(float* g, const float* dt_bias, const float* A, float lower_bound,
                             float* beta, int H, int S, int T, void* stream) {
    if (T <= 0) return;
    const int HS = H * S;
    b3_kda_gates_w_kernel<<<dim3(blocks(HS, 256), T), 256, 0, st(stream)>>>(
        g, dt_bias, A, lower_bound, beta, H, S, T);
    check_launch("bailingmoe3_kda_gates_w");
}

void bailingmoe3_q_split(const float* q, float* q_nope_hm, float* qf, int H, int Dn, int Dr, int T, void* stream) {
    if (T <= 0) return;
    if (Dr != kRope) throw std::runtime_error("bailingmoe3_q_split: expected Dr == 64");
    b3_q_split_kernel<<<dim3(H, T), 256, 0, st(stream)>>>(q, q_nope_hm, qf, H, Dn, Dr, T);
    check_launch("bailingmoe3_q_split");
}

int bailingmoe3_attend_chunks(int64_t max_rows) {
    if (max_rows <= 256) return 1;
    const int c = (int) ((max_rows + 31) / 32);
    return std::min(32, c);
}

static bool b3_dev_has_mma() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static int cc[32] = {};
    if (dev >= 0 && dev < 32 && cc[dev] != 0) return cc[dev] >= 80;
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    const int v = maj * 10 + min;
    if (dev >= 0 && dev < 32) cc[dev] = v;
    return v >= 80;
}

void bailingmoe3_attend_w(const float* q, const uint16_t* cache, int64_t rows, float scale,
                          float* ctx, float* partial, int n_chunks, int H, int64_t pos0, int T,
                          void* stream, const int64_t* pos_dev) {
    if (T <= 0) return;
    if (H % kAh != 0) throw std::runtime_error("bailingmoe3_attend_w: H must be a multiple of 16");
    const int chunks = (partial && n_chunks > 1) ? n_chunks : 1;
    const __half* ch = reinterpret_cast<const __half*>(cache);
    static const bool mma_off = std::getenv("STRATA_B3_NO_MLA_MMA") && std::getenv("STRATA_B3_NO_MLA_MMA")[0] == '1';
    static const bool fast_fp16 = std::getenv("STRATA_B3_MLA_FAST_FP16") && std::getenv("STRATA_B3_MLA_FAST_FP16")[0] == '1';
    if (!mma_off && b3_dev_has_mma()) {
        const dim3 grid = (chunks > 1) ? dim3((unsigned) T, (unsigned) (H / kAh), (unsigned) chunks)
                                       : dim3((unsigned) (H / kAh), (unsigned) T, 1);
        if (fast_fp16) {
            b3_attend_mma_kernel<false><<<grid, 128, 0, st(stream)>>>(
                q, ch, rows, scale, ctx, partial, chunks, H, pos0, pos_dev);
        } else {
            b3_attend_mma_kernel<true><<<grid, 128, 0, st(stream)>>>(
                q, ch, rows, scale, ctx, partial, chunks, H, pos0, pos_dev);
        }
        check_launch("bailingmoe3_attend_mma");
        if (chunks > 1) {
            b3_attend_merge_kernel<true><<<dim3(H, T), 256, 0, st(stream)>>>(
                partial, ctx, chunks, H, 1, rows, pos0, pos_dev);
            check_launch("bailingmoe3_attend_merge_log2");
        }
        return;
    }
    b3_attend_kernel<<<dim3(chunks, H / kAh, T), 256, 0, st(stream)>>>(
        q, ch, rows, scale, ctx, partial, chunks, H, pos0, pos_dev);
    check_launch("bailingmoe3_attend_w");
    if (chunks > 1) {
        b3_attend_merge_kernel<false><<<dim3(H, T), 256, 0, st(stream)>>>(
            partial, ctx, chunks, H, 1, rows, pos0, pos_dev);
        check_launch("bailingmoe3_attend_merge");
    }
}

void bailingmoe3_head_gate_mul(float* o, const float* gate, int T, int H, int Dv, void* stream) {
    if (T <= 0) return;
    const int64_t tot = (int64_t) T * H * Dv;
    b3_head_gate_mul_kernel<<<blocks(tot, 256), 256, 0, st(stream)>>>(o, gate, T, H, Dv);
    check_launch("bailingmoe3_head_gate_mul");
}

void bailingmoe3_swiglu_clamp(const float* g, const float* u, float* out, int64_t n, float limit, void* stream) {
    if (n <= 0) return;
    b3_swiglu_clamp_kernel<<<blocks(n, 256), 256, 0, st(stream)>>>(g, u, out, n, limit);
    check_launch("bailingmoe3_swiglu_clamp");
}

void bailingmoe3_swiglu_clamp_split(const float* gu, float* h, int64_t rows, int nf, float limit, void* stream) {
    if (rows <= 0) return;
    b3_swiglu_clamp_split_kernel<<<blocks(rows * nf, 256), 256, 0, st(stream)>>>(gu, h, rows, nf, limit);
    check_launch("bailingmoe3_swiglu_clamp_split");
}

void bailingmoe3_swiglu_clamp_inplace(float* gu, int64_t rows, int nf, float limit, void* stream, int64_t ld) {
    if (rows <= 0) return;
    b3_swiglu_clamp_inplace_kernel<<<blocks(rows * nf, 256), 256, 0, st(stream)>>>(
        gu, rows, nf, ld > 0 ? ld : 2 * (int64_t) nf, limit);
    check_launch("bailingmoe3_swiglu_clamp_inplace");
}

void bailingmoe3_route_w(const float* logits, const float* bias, int E, int k, int n_group, int topk_group,
                         bool ew_norm, float scale, int32_t* ids, float* weights, int T, void* stream,
                         const float* pen) {
    if (T <= 0) return;
    if (E < 1 || E > 1024 || k < 1 || k > 32 || k > E)
        throw std::runtime_error("bailingmoe3_route_w: 1 <= k <= min(32, E), E <= 1024");
    if (n_group > 32 || (n_group > 1 && (E % n_group != 0 || topk_group < 1 || topk_group > n_group)))
        throw std::runtime_error("bailingmoe3_route_w: invalid n_group / topk_group");
    const int nb = (T + 3) / 4;
    if (E <= 512)
        b3_route_kernel<16><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, n_group, topk_group, ew_norm ? 1 : 0, scale,
                                                        ids, weights, T, pen);
    else
        b3_route_kernel<32><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, n_group, topk_group, ew_norm ? 1 : 0, scale,
                                                        ids, weights, T, pen);
    check_launch("bailingmoe3_route_w");
}

bool bailingmoe3_route_publish(const float* logits, const float* bias, int E, int k, int n_group, int topk_group,
                               bool ew_norm, float scale, int32_t* ids, float* weights, int T, void* stream,
                               const float* pen, const float* x, int n_x, int32_t* m_ids, float* m_x,
                               volatile uint32_t* m_seq, uint32_t* d_cnt,
                               uint8_t* m_strong, float strong_margin) {
    if (T <= 0 || T > 16 || E < 1 || E > 1024 || k < 1 || k > 32 || k > E) return false;
    if (n_group > 32 || (n_group > 1 && (E % n_group != 0 || topk_group < 1 || topk_group > n_group))) return false;
    const bool strong = m_strong != nullptr;
    if (E <= 512) {
        if (strong)
            b3_route_publish_kernel<16, true><<<1, 1024, 0, st(stream)>>>(
                logits, bias, E, k, n_group, topk_group, ew_norm ? 1 : 0, scale, ids, weights, T, pen, x, n_x,
                m_ids, m_x, m_seq, d_cnt, m_strong, strong_margin);
        else
            b3_route_publish_kernel<16, false><<<1, 1024, 0, st(stream)>>>(
                logits, bias, E, k, n_group, topk_group, ew_norm ? 1 : 0, scale, ids, weights, T, pen, x, n_x,
                m_ids, m_x, m_seq, d_cnt, nullptr, 0.0f);
    } else {
        if (strong)
            b3_route_publish_kernel<32, true><<<1, 1024, 0, st(stream)>>>(
                logits, bias, E, k, n_group, topk_group, ew_norm ? 1 : 0, scale, ids, weights, T, pen, x, n_x,
                m_ids, m_x, m_seq, d_cnt, m_strong, strong_margin);
        else
            b3_route_publish_kernel<32, false><<<1, 1024, 0, st(stream)>>>(
                logits, bias, E, k, n_group, topk_group, ew_norm ? 1 : 0, scale, ids, weights, T, pen, x, n_x,
                m_ids, m_x, m_seq, d_cnt, nullptr, 0.0f);
    }
    check_launch("bailingmoe3_route_publish");
    return true;
}

void bailingmoe3_strong_mark(const float* logits, const float* bias, int E, int k, int n_group, int topk_group,
                             int T, float margin, uint8_t* mark, void* stream) {
    if (T <= 0) return;
    if (E < 2 || E > 1024 || k < 1 || k >= 32 || k >= E)
        throw std::runtime_error("bailingmoe3_strong_mark: 1 <= k < 32, k < E <= 1024");
    if (n_group > 32 || (n_group > 1 && (E % n_group != 0 || topk_group < 1 || topk_group > n_group)))
        throw std::runtime_error("bailingmoe3_strong_mark: invalid n_group / topk_group");
    const int nb = (T + 3) / 4;
    if (E <= 512)
        b3_strong_mark_kernel<16><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, n_group, topk_group, T, margin, mark);
    else
        b3_strong_mark_kernel<32><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, n_group, topk_group, T, margin, mark);
    check_launch("bailingmoe3_strong_mark");
}

void bailingmoe3_gather_mixed_group(const uint8_t* const* blobs, int first, int n,
                                    size_t up_off, size_t g_bytes, size_t u_bytes,
                                    size_t down_off, size_t d_bytes,
                                    void* g_dst, void* u_dst, void* d_dst, void* stream) {
    if (first < 0 || n <= first || n > kMixGatherMax)
        throw std::runtime_error("bailingmoe3_gather_mixed_group: invalid group range");
    uintptr_t a = (uintptr_t) g_dst | (uintptr_t) u_dst | (uintptr_t) d_dst | up_off | g_bytes | u_bytes | down_off | d_bytes;
    MixGroupArgs ga{};
    for (int q = first; q < n; ++q) {
        ga.blob[q] = blobs[q];
        a |= (uintptr_t) blobs[q];
    }
    if (a % 16 == 0) {
        ga.up_off = (int64_t) up_off / 16;
        ga.down_off = (int64_t) down_off / 16;
        const int64_t ng = (int64_t) g_bytes / 16, nu = (int64_t) u_bytes / 16, nd = (int64_t) d_bytes / 16;
        b3_gather_mixed16_kernel<<<dim3(blocks(ng + nu + nd, 256), (unsigned) (n - first)), 256, 0, st(stream)>>>(
            ga, first, ng, nu, nd, reinterpret_cast<uint4*>(g_dst), reinterpret_cast<uint4*>(u_dst),
            reinterpret_cast<uint4*>(d_dst));
    } else {
        ga.up_off = (int64_t) up_off;
        ga.down_off = (int64_t) down_off;
        const int64_t ng = (int64_t) g_bytes, nu = (int64_t) u_bytes, nd = (int64_t) d_bytes;
        b3_gather_mixed1_kernel<<<dim3(blocks(ng + nu + nd, 256), (unsigned) (n - first)), 256, 0, st(stream)>>>(
            ga, first, ng, nu, nd, reinterpret_cast<uint8_t*>(g_dst), reinterpret_cast<uint8_t*>(u_dst),
            reinterpret_cast<uint8_t*>(d_dst));
    }
    check_launch("bailingmoe3_gather_mixed_group");
}

// ------------------------------------------------------------------ Fused KDA conv1d (Q+K+V) & L2-norm (Q+K)

namespace {

__device__ __forceinline__ float silu_f_b3(float x) { return x / (1.0f + expf(-x)); }

__global__ void b3_kda_conv_qkv_w_kernel(float* __restrict__ cs,
                                         const float* __restrict__ pq, const float* __restrict__ pk, const float* __restrict__ pv,
                                         const float* __restrict__ wq, const float* __restrict__ wk, const float* __restrict__ wv,
                                         float* __restrict__ cq, float* __restrict__ ck, float* __restrict__ cv,
                                         float* __restrict__ conv_prev, float* __restrict__ conv_in,
                                         int C, int dc, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int which = blockIdx.y;   // 0=Q, 1=K, 2=V
    const float* x = which == 0 ? pq : which == 1 ? pk : pv;
    const float* w = which == 0 ? wq : which == 1 ? wk : wv;
    float* out = which == 0 ? cq : which == 1 ? ck : cv;
    const size_t s_off = ((size_t) which * C + c) * (dc - 1);
    float* s = cs + s_off;
    const float* wc = w + (size_t) c * dc;
    float win[8];
    for (int t = 0; t < dc - 1; ++t) {
        const float sv = s[t];
        win[t] = sv;
        if (conv_prev) conv_prev[s_off + t] = sv;
    }
    for (int t = 0; t < T; ++t) {
        const float xv = x[(size_t) t * C + c];
        if (conv_in) conv_in[((size_t) t * 3 + which) * C + c] = xv;
        win[dc - 1] = xv;
        float acc = 0.0f;
        for (int k = 0; k < dc; ++k) acc += win[k] * wc[k];
        out[(size_t) t * C + c] = silu_f_b3(acc);
        for (int k = 0; k < dc - 1; ++k) win[k] = win[k + 1];
    }
    for (int t = 0; t < dc - 1; ++t) s[t] = win[t];
}

__global__ void b3_kda_conv_rollback_qkv_kernel(const float* __restrict__ conv_prev,
                                                const float* __restrict__ conv_in,
                                                float* __restrict__ cs,
                                                int C, int dc, int n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int which = blockIdx.y;   // 0=Q, 1=K, 2=V
    const int w = dc - 1;
    const size_t s_off = ((size_t) which * C + c) * w;
    float* dst = cs + s_off;
    const float* prev = conv_prev + s_off;
    for (int i = 0; i < w; ++i) {
        const int idx = i + n_keep;   // index into [prev[0..w-1], in[0..n_keep-1]]
        if (idx < w) dst[i] = prev[idx];
        else dst[i] = conv_in[((size_t) (idx - w) * 3 + which) * C + c];
    }
}

__global__ void b3_kda_rb_pack_kernel(const float* __restrict__ k,
                                      const float* __restrict__ v, const float* __restrict__ g,
                                      const float* __restrict__ beta, float* __restrict__ dst,
                                      int din, int H, int T) {
    const int stride = 3 * din + H;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (idx >= stride || t >= T) return;
    float* row = dst + (size_t) t * stride;
    if (idx < din) row[idx] = k[(size_t) t * din + idx];
    else if (idx < 2 * din) row[idx] = v[(size_t) t * din + (idx - din)];
    else if (idx < 3 * din) row[idx] = g[(size_t) t * din + (idx - 2 * din)];
    else row[idx] = beta[(size_t) t * H + (idx - 3 * din)];
}

template <int S>
__global__ void __launch_bounds__(32)
b3_kda_scan_save_kernel(float* __restrict__ state, const float* __restrict__ q,
                        const float* __restrict__ k, const float* __restrict__ v,
                        const float* __restrict__ g, const float* __restrict__ beta,
                        float* __restrict__ o, int H, int T, float* __restrict__ state_prev) {
    constexpr int PER = S / 4;
    __shared__ float ks[S], qs[S], ds[S];
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int jj = lane & 7, part = lane >> 3;
    const int j = blockIdx.x * 8 + jj;
    const size_t stride = (size_t) H * S;
    const size_t col_off = (size_t) h * S + j;
    float* col = state + col_off;
    const int i0 = part * PER;
    float c[PER];
#pragma unroll
    for (int t = 0; t < PER; ++t) c[t] = col[(size_t) (i0 + t) * stride];
    if (state_prev) {
        float* sp = state_prev + col_off;
#pragma unroll
        for (int t = 0; t < PER; ++t) sp[(size_t) (i0 + t) * stride] = c[t];
    }
    for (int tok = 0; tok < T; ++tok) {
        const size_t base = (size_t) tok * stride + (size_t) h * S;
        __syncwarp();
        for (int i = lane; i < S; i += 32) {
            ks[i] = k[base + i];
            qs[i] = q[base + i];
            ds[i] = expf(g[base + i]);
        }
        __syncwarp();
        const float b = beta[(size_t) tok * H + h];
        float sk = 0.0f;
#pragma unroll
        for (int t = 0; t < PER; ++t) {
            c[t] = c[t] * ds[i0 + t];
            sk += c[t] * ks[i0 + t];
        }
        sk += __shfl_xor_sync(0xffffffffu, sk, 8);
        sk += __shfl_xor_sync(0xffffffffu, sk, 16);
        const float d = (v[base + j] - sk) * b;
        float dot = 0.0f;
#pragma unroll
        for (int t = 0; t < PER; ++t) {
            c[t] = fmaf(ks[i0 + t], d, c[t]);
            dot += c[t] * qs[i0 + t];
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        if (part == 0) o[base + j] = dot;
    }
#pragma unroll
    for (int t = 0; t < PER; ++t) col[(size_t) (i0 + t) * stride] = c[t];
}

template <int S>
__global__ void __launch_bounds__(32)
b3_kda_scan_replay_kernel(const float* __restrict__ state_prev, float* __restrict__ state,
                          const float* __restrict__ rb_qkvg, int H, int n_keep) {
    constexpr int PER = S / 4;
    __shared__ float ks[S], ds[S];
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int jj = lane & 7, part = lane >> 3;
    const int j = blockIdx.x * 8 + jj;
    const size_t stride = (size_t) H * S;
    const size_t col_off = (size_t) h * S + j;
    const float* sp = state_prev + col_off;
    float* col = state + col_off;
    const int i0 = part * PER;
    float c[PER];
#pragma unroll
    for (int t = 0; t < PER; ++t) c[t] = sp[(size_t) (i0 + t) * stride];
    const size_t row_stride = 3 * stride + (size_t) H;
    for (int tok = 0; tok < n_keep; ++tok) {
        const float* row = rb_qkvg + (size_t) tok * row_stride;
        const float* k_row = row + (size_t) h * S;
        const float* v_row = row + stride + (size_t) h * S;
        const float* g_row = row + 2 * stride + (size_t) h * S;
        const float b = row[3 * stride + h];
        __syncwarp();
        for (int i = lane; i < S; i += 32) {
            ks[i] = k_row[i];
            ds[i] = expf(g_row[i]);
        }
        __syncwarp();
        float sk = 0.0f;
#pragma unroll
        for (int t = 0; t < PER; ++t) {
            c[t] = c[t] * ds[i0 + t];
            sk += c[t] * ks[i0 + t];
        }
        sk += __shfl_xor_sync(0xffffffffu, sk, 8);
        sk += __shfl_xor_sync(0xffffffffu, sk, 16);
        const float d = (v_row[j] - sk) * b;
#pragma unroll
        for (int t = 0; t < PER; ++t) {
            c[t] = fmaf(ks[i0 + t], d, c[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < PER; ++t) col[(size_t) (i0 + t) * stride] = c[t];
}

__global__ void __launch_bounds__(128)
b3_kda_l2norm_qk_kernel(float* __restrict__ q, float* __restrict__ k, int cols, float eps,
                        float scale_q, float scale_k) {
    float* p = (blockIdx.y == 0 ? q : k) + (size_t) blockIdx.x * cols;
    const float scale = blockIdx.y == 0 ? scale_q : scale_k;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += 128) s += p[i] * p[i];
    // 4-warp block reduction matching kernels.cu block_sum<128>
    __shared__ float ws[4];
    s = warp_sum(s);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    if (warp == 0) {
        s = lane < 4 ? ws[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) ws[0] = s;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(ws[0] + eps) * scale;
    for (int i = threadIdx.x; i < cols; i += 128) p[i] *= inv;
}

// ------------------------------------------------------------------ Batched per-head IQ4_NL / Q4_0 x Q8_1

struct B3Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct B3Small4Block {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(B3Q81Block) == 36, "Q8_1 block size");
static_assert(sizeof(B3Small4Block) == 18, "Q4_0/IQ4_NL block size");

// IQ4_NL lookup table, unaligned 2-byte load, nibble lookup, and Q4_0/IQ4_NL dot formulas
// adapted from llama.cpp/ggml-cuda (MIT): kvalues_iq4nl, get_int_b2, get_int_from_table_16,
// vec_dot_q4_0_q8_1, vec_dot_iq4_nl_q8_1.
__device__ __align__(4) const int8_t b3_iq4nl_vals[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int b3_load_int_b2(const void* ptr, int i32) {
    const uint16_t* x = static_cast<const uint16_t*>(ptr);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

__device__ __forceinline__ int2 b3_iq4_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(b3_iq4nl_vals);
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], (uint32_t) q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], (uint32_t) q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel >> shift);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

/// 128 threads = 4 warps = 16 output rows per block (4 rows per warp, 8 threads per row).
/// Each thread handles 1 half-block (iqs = 0 or 2) per step; tiles up to 8 tokens in registers so
/// each weight block is loaded once per 8 tokens.
template <bool IS_IQ4NL>
__global__ void __launch_bounds__(128)
b3_heads_small_kernel(const B3Small4Block* __restrict__ w, const B3Q81Block* __restrict__ x,
                      float* __restrict__ y, int H, int n_in, int n_out, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_warp = lane >> 3;   // 0..3
    const int sub = lane & 7;            // 0..7 (8 threads per row)
    if ((int) blockIdx.x * 16 + warp * 4 >= n_out) return;   // warp-uniform exit so shuffles always have 32 active lanes
    const int row = (int) blockIdx.x * 16 + warp * 4 + row_in_warp;
    const bool valid = row < n_out;
    const int h = (int) blockIdx.y;
    const int t0 = (int) blockIdx.z * 8;
    const int nt = (T - t0) < 8 ? (T - t0) : 8;
    const int n_blocks = n_in / 32;
    const B3Q81Block* xh = x + ((size_t) h * T + t0) * n_blocks;
    const int iqs = 2 * (sub & 1);
    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
    if (valid) {
        const B3Small4Block* wr = w + ((size_t) h * n_out + row) * n_blocks;
        for (int kbx = sub >> 1; kbx < n_blocks; kbx += 4) {
            const B3Small4Block* blk = wr + kbx;
            const float dw = __half2float(blk->d);
            if constexpr (IS_IQ4NL) {
                int2 v0 = b3_iq4_lookup(b3_load_int_b2(blk->qs, iqs + 0));
                int2 v1 = b3_iq4_lookup(b3_load_int_b2(blk->qs, iqs + 1));
                for (int c = 0; c < nt; ++c) {
                    const B3Q81Block* xb = xh + (size_t) c * n_blocks + kbx;
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + iqs;
                    int sumi = 0;
                    sumi = __dp4a(v0.x, q8[0], sumi);
                    sumi = __dp4a(v0.y, q8[4], sumi);
                    sumi = __dp4a(v1.x, q8[1], sumi);
                    sumi = __dp4a(v1.y, q8[5], sumi);
                    acc[c] += (dw * __low2float(xb->ds)) * (float) sumi;
                }
            } else {
                const int w0 = b3_load_int_b2(blk->qs, iqs + 0);
                const int w1 = b3_load_int_b2(blk->qs, iqs + 1);
                const int vi0_0 = (w0 >> 0) & 0x0f0f0f0f;
                const int vi1_0 = (w0 >> 4) & 0x0f0f0f0f;
                const int vi0_1 = (w1 >> 0) & 0x0f0f0f0f;
                const int vi1_1 = (w1 >> 4) & 0x0f0f0f0f;
                for (int c = 0; c < nt; ++c) {
                    const B3Q81Block* xb = xh + (size_t) c * n_blocks + kbx;
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + iqs;
                    int sumi = 0;
                    sumi = __dp4a(vi0_0, q8[0], sumi);
                    sumi = __dp4a(vi1_0, q8[4], sumi);
                    sumi = __dp4a(vi0_1, q8[1], sumi);
                    sumi = __dp4a(vi1_1, q8[5], sumi);
                    const float2 ds = __half22float2(xb->ds);
                    acc[c] += dw * ((float) sumi * ds.x - 4.0f * ds.y);
                }
            }
        }
    }
    for (int c = 0; c < nt; ++c) {
        float v = acc[c];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (valid && sub == 0) y[((size_t) h * T + (t0 + c)) * n_out + row] = v;
    }
}

}  // namespace

void bailingmoe3_kda_conv_qkv_w(float* conv_state, const float* pq, const float* pk, const float* pv,
                                const float* wq, const float* wk, const float* wv,
                                float* cq, float* ck, float* cv, int channels, int d_conv, int T, void* stream,
                                float* conv_prev, float* conv_in) {
    if (d_conv < 2 || d_conv > 8) throw std::runtime_error("bailingmoe3_kda_conv_qkv_w: d_conv out of range");
    b3_kda_conv_qkv_w_kernel<<<dim3(blocks(channels, 256), 3), 256, 0, st(stream)>>>(
        conv_state, pq, pk, pv, wq, wk, wv, cq, ck, cv, conv_prev, conv_in, channels, d_conv, T);
    check_launch("bailingmoe3_kda_conv_qkv_w");
}

void bailingmoe3_kda_conv_rollback_qkv(const float* conv_prev, const float* conv_in, float* conv_state,
                                       int channels, int d_conv, int n_keep, void* stream) {
    if (d_conv < 2 || d_conv > 8) throw std::runtime_error("bailingmoe3_kda_conv_rollback_qkv: d_conv out of range");
    b3_kda_conv_rollback_qkv_kernel<<<dim3(blocks(channels, 256), 3), 256, 0, st(stream)>>>(
        conv_prev, conv_in, conv_state, channels, d_conv, n_keep);
    check_launch("bailingmoe3_kda_conv_rollback_qkv");
}

void bailingmoe3_kda_rb_pack(const float* k, const float* v, const float* g, const float* beta,
                             float* dst, int din, int H, int T, void* stream) {
    const int stride = 3 * din + H;
    b3_kda_rb_pack_kernel<<<dim3(blocks(stride, 256), (unsigned) T), 256, 0, st(stream)>>>(
        k, v, g, beta, dst, din, H, T);
    check_launch("bailingmoe3_kda_rb_pack");
}

void bailingmoe3_kda_scan_save(float* state, const float* q, const float* k, const float* v,
                               const float* g, const float* beta, float* o, int H, int S, int T,
                               float* state_prev, void* stream) {
    if (S != 128) throw std::runtime_error("bailingmoe3_kda_scan_save: S must be 128");
    b3_kda_scan_save_kernel<128><<<dim3(S / 8, H), 32, 0, st(stream)>>>(
        state, q, k, v, g, beta, o, H, T, state_prev);
    check_launch("bailingmoe3_kda_scan_save");
}

void bailingmoe3_kda_scan_replay(const float* state_prev, float* state, const float* rb_qkvg,
                                 int H, int S, int n_keep, void* stream) {
    if (S != 128) throw std::runtime_error("bailingmoe3_kda_scan_replay: S must be 128");
    b3_kda_scan_replay_kernel<128><<<dim3(S / 8, H), 32, 0, st(stream)>>>(
        state_prev, state, rb_qkvg, H, n_keep);
    check_launch("bailingmoe3_kda_scan_replay");
}

void bailingmoe3_kda_l2norm_qk(float* q, float* k, int rows, int cols, float eps, float scale_q, float scale_k,
                               void* stream) {
    b3_kda_l2norm_qk_kernel<<<dim3((unsigned) rows, 2), 128, 0, st(stream)>>>(q, k, cols, eps, scale_q, scale_k);
    check_launch("bailingmoe3_kda_l2norm_qk");
}

void bailingmoe3_heads_small(int ggml_type, const void* w, const void* x_q8_1, float* y,
                             int H, int n_in, int n_out, int T, void* stream) {
    if ((ggml_type != 20 && ggml_type != 2) || n_in <= 0 || n_in % 32 != 0 || n_out <= 0 || H <= 0 || T <= 0)
        throw std::runtime_error("bailingmoe3_heads_small: invalid type or shape");
    const dim3 grid(blocks(n_out, 16), (unsigned) H, blocks(T, 8));
    if (ggml_type == 20)
        b3_heads_small_kernel<true><<<grid, 128, 0, st(stream)>>>(
            static_cast<const B3Small4Block*>(w), static_cast<const B3Q81Block*>(x_q8_1), y, H, n_in, n_out, T);
    else
        b3_heads_small_kernel<false><<<grid, 128, 0, st(stream)>>>(
            static_cast<const B3Small4Block*>(w), static_cast<const B3Q81Block*>(x_q8_1), y, H, n_in, n_out, T);
    check_launch("bailingmoe3_heads_small");
}

// ------------------------------------------------------------------ Ling-3.2 video_rope 3D M-RoPE ([8, 12, 12])

namespace {

/// Ling-3.2 video_rope coordinate lookup (modeling_bailing_moe_v3_vl.py apply_video_rope with mrope_section = [8, 12, 12]):
/// pairs k in [0..23] interleave H (even k -> axis 1) and W (odd k -> axis 2); pairs k in [24..31] use T (axis 0).
__device__ __forceinline__ int64_t b3_mrope_coord(const int64_t* __restrict__ mpos, int64_t p, int k) {
    if (!mpos) return p;
    const int64_t b = mpos[0], e = mpos[1];
    if (p < b) return p;
    if (p >= e) return p - mpos[2];
    const int axis = k < 24 ? (1 + (k & 1)) : 0;
    return reinterpret_cast<const int32_t*>(mpos + 4)[(p - b) * 3 + axis];
}

__device__ __forceinline__ void b3_rot_pair(float* v, float theta, float attn_scale) {
    const float c = __fmul_rn(cosf(theta), attn_scale), s = __fmul_rn(sinf(theta), attn_scale);
    const float x0 = v[0], x1 = v[1];
    v[0] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
    v[1] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
}

__device__ float b3_block_sum(float v) {
    __shared__ float red[32];
    __shared__ float total;
    v = warp_sum(v);
    const int nw = (int) (blockDim.x >> 5);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (int) threadIdx.x < nw ? red[threadIdx.x] : 0.0f;
        w = warp_sum(w);
        if (threadIdx.x == 0) total = w;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void b3_rope_mrope_kernel(float* __restrict__ x, int row_stride, int head_off, int n_heads, int head_dim,
                                     int rot_off, int n_rot, float theta_scale, int64_t pos0,
                                     const int64_t* __restrict__ pos_dev, const int64_t* __restrict__ mpos,
                                     const float* __restrict__ inv_freq, float attn_scale) {
    const int t = blockIdx.y;
    const int64_t p = pos_of(pos_dev, pos0) + t;
    const int half = n_rot / 2, pairs = n_heads * half;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
        const int h = i / half, k = i % half;
        float* v = x + (size_t) t * row_stride + head_off + (size_t) h * head_dim + rot_off + 2 * k;
        const float freq = inv_freq ? inv_freq[k] : powf(theta_scale, (float) k);
        b3_rot_pair(v, (float) b3_mrope_coord(mpos, p, k) * freq, attn_scale);
    }
}

__global__ void __launch_bounds__(256) b3_kv_row_mrope_kernel(float* __restrict__ kv, const float* __restrict__ nw,
                                                              float eps, float theta_scale, __half* __restrict__ cache,
                                                              int64_t rows, int64_t pos0,
                                                              const int64_t* __restrict__ pos_dev,
                                                              const int64_t* __restrict__ mpos,
                                                              const float* __restrict__ inv_freq, float attn_scale) {
    constexpr int kLat = 512, kRope = 64, kRow = kLat + kRope;
    const int t = blockIdx.x, i = threadIdx.x;
    const int64_t p = pos_of(pos_dev, pos0) + t;
    float* r = kv + (size_t) t * kRow;
    const float a = r[i], b = r[i + 256];
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(b3_block_sum(__fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b))), (float) kLat), eps)));
    __half* c = cache ? cache + (size_t) (p % rows) * kRow : nullptr;
    const float ya = __fmul_rn(__fmul_rn(a, scale), nw[i]), yb = __fmul_rn(__fmul_rn(b, scale), nw[i + 256]);
    r[i] = ya;
    r[i + 256] = yb;
    if (c) {
        c[i] = __float2half_rn(ya);
        c[i + 256] = __float2half_rn(yb);
    }
    if (i < kRope / 2) {
        float* v = r + kLat + 2 * i;
        const float freq = inv_freq ? inv_freq[i] : powf(theta_scale, (float) i);
        b3_rot_pair(v, (float) b3_mrope_coord(mpos, p, i) * freq, attn_scale);
        if (c) {
            c[kLat + 2 * i] = __float2half_rn(v[0]);
            c[kLat + 2 * i + 1] = __float2half_rn(v[1]);
        }
    }
}

}  // namespace

void bailingmoe3_kv_row_mrope_w(float* kv, const float* norm_w, float eps, float rope_base,
                                void* cache, int64_t rows, int64_t pos0, int T,
                                void* stream, const int64_t* pos_dev, const int64_t* mpos,
                                const float* inv_freq, float attn_scale) {
    if (T <= 0) return;
    const float theta_scale = powf(rope_base, -2.0f / 64.0f);
    b3_kv_row_mrope_kernel<<<(unsigned) T, 256, 0, st(stream)>>>(
        kv, norm_w, eps, theta_scale, static_cast<__half*>(cache), rows, pos0, pos_dev, mpos, inv_freq, attn_scale);
    check_launch("bailingmoe3_kv_row_mrope_w");
}

void bailingmoe3_rope_mrope_w(float* x, int row_stride, int head_off, int n_heads, int head_dim,
                              int rot_off, int n_rot, float rope_base, int64_t pos0, int T,
                              void* stream, const int64_t* pos_dev, const int64_t* mpos,
                              const float* inv_freq, float attn_scale) {
    if (T <= 0 || n_heads <= 0 || n_rot <= 0) return;
    if (n_rot % 2 || rot_off + n_rot > head_dim)
        throw std::runtime_error("bailingmoe3_rope_mrope_w: the rotated pairs leave the head");
    if ((mpos || inv_freq) && n_rot != 64)
        throw std::runtime_error("bailingmoe3_rope_mrope_w: M-RoPE/YaRN require n_rot == 64");
    const float theta_scale = powf(rope_base, -2.0f / (float) n_rot);
    const int pairs = n_heads * (n_rot / 2);
    b3_rope_mrope_kernel<<<dim3(blocks(pairs, 256), (unsigned) T), 256, 0, st(stream)>>>(
        x, row_stride, head_off, n_heads, head_dim, rot_off, n_rot, theta_scale, pos0, pos_dev, mpos, inv_freq, attn_scale);
    check_launch("bailingmoe3_rope_mrope_w");
}

}  // namespace strata::x
