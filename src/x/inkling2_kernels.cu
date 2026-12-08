// src/x/inkling2_kernels.cu - CUDA kernels for Inkling 2 (Arch::inkling2).
//
// Algorithm follows thinkingmachines/Inkling-2-Small and llama.cpp/src/models/inkling2.cpp (MIT).
// Compiled into its own static library so existing model kernels keep identical device code.
#include "strata/x/inkling2_kernels.hpp"

#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define STRATA_IK_MMA 1
#else
#define STRATA_IK_MMA 0
#endif

namespace strata::x {
namespace {

inline cudaStream_t st(void* s) { return static_cast<cudaStream_t>(s); }

inline int blocks(int n, int t) { return (n + t - 1) / t; }

inline void check_launch(const char* name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ------------------------------------------------------------------ Block Attention Residuals

constexpr int kMaxAttnResStates = 32;   // up to 31 blocks + cur (48L / 6 = 8 blocks -> 9 states)

__global__ void __launch_bounds__(256)
attn_res_mix_kernel(const float* __restrict__ blocks, const float* __restrict__ cur,
                    const float* __restrict__ query, float* __restrict__ out,
                    int T, int n, int n_blk, int blk_stride, int n_q, float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int M = n_blk + 1;

    __shared__ float smem[8];
    __shared__ float inv_rms[kMaxAttnResStates];
    __shared__ float wts[3][kMaxAttnResStates];

    auto state_ptr = [&](int m) -> const float* {
        if (m < n_blk) return blocks + ((size_t) t * blk_stride + m) * n;
        return cur + (size_t) t * n;
    };

    // 1. Unit RMSNorm inverse RMS for each state m = 0..M-1
    for (int m = 0; m < M; ++m) {
        const float* xm = state_ptr(m);
        float s2 = 0.0f;
        for (int i = tid; i < n; i += 256) {
            const float v = xm[i];
            s2 += v * v;
        }
        s2 = warp_sum(s2);
        if (lane == 0) smem[wid] = s2;
        __syncthreads();
        if (wid == 0) {
            float tot = lane < 8 ? smem[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) inv_rms[m] = rsqrtf(tot / (float) n + eps);
        }
        __syncthreads();
    }

    // 2. Scores = (normed_states @ query^T) / sqrt(n), then softmax per query
    const float inv_sqrt_n = rsqrtf((float) n);
    for (int q = 0; q < n_q; ++q) {
        const float* qq = query + (size_t) q * n;
        for (int m = 0; m < M; ++m) {
            const float* xm = state_ptr(m);
            const float ir = inv_rms[m];
            float dot = 0.0f;
            for (int i = tid; i < n; i += 256) dot += (xm[i] * ir) * qq[i];
            dot = warp_sum(dot);
            if (lane == 0) smem[wid] = dot;
            __syncthreads();
            if (wid == 0) {
                float tot = lane < 8 ? smem[lane] : 0.0f;
                tot = warp_sum(tot);
                if (lane == 0) wts[q][m] = tot * inv_sqrt_n;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float mx = wts[q][0];
            for (int m = 1; m < M; ++m) mx = fmaxf(mx, wts[q][m]);
            float sum = 0.0f;
            for (int m = 0; m < M; ++m) {
                wts[q][m] = expf(wts[q][m] - mx);
                sum += wts[q][m];
            }
            const float inv = 1.0f / sum;
            for (int m = 0; m < M; ++m) wts[q][m] *= inv;
        }
        __syncthreads();
    }

    // 3. Weighted sum of normalized states (query-major output: out[q, t, i])
    for (int i = tid; i < n; i += 256) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float xv = state_ptr(m)[i] * inv_rms[m];
            acc0 += wts[0][m] * xv;
            if (n_q > 1) acc1 += wts[1][m] * xv;
            if (n_q > 2) acc2 += wts[2][m] * xv;
        }
        out[(size_t) t * n + i] = acc0;
        if (n_q > 1) out[((size_t) T + t) * n + i] = acc1;
        if (n_q > 2) out[((size_t) 2 * T + t) * n + i] = acc2;
    }
}

// Parallel-M float4 fused AttnRes mix + trailing per-query RMSNorm (n % 4 == 0, 16B aligned).
// Each of the M = n_blk + 1 states gets GSZ threads in Pass 1 (all M states reduced in parallel),
// then Pass 2 fuses the weighted sum + RMSNorm in registers without a global round-trip.
template <int NQ, int GSZ>
__global__ void attn_res_mix_norm_f4_kernel(
    const float* __restrict__ blocks, const float* __restrict__ cur, const float* __restrict__ query,
    const float* __restrict__ norm0, const float* __restrict__ norm1, const float* __restrict__ norm2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    int T, int n, int n_blk, int blk_stride, float res_eps, float rms_eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int M = n_blk + 1;
    const int tid = threadIdx.x;
    const int B = blockDim.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n4 = n >> 2;

    __shared__ float sm_s2[kMaxAttnResStates][8];
    __shared__ float sm_d[NQ][kMaxAttnResStates][8];
    __shared__ float eff_w[NQ][kMaxAttnResStates];
    __shared__ float red_out[NQ][32];

    auto state_ptr4 = [&](int m) -> const float4* {
        const float* p = (m < n_blk) ? (blocks + ((size_t) t * blk_stride + m) * n) : (cur + (size_t) t * n);
        return reinterpret_cast<const float4*>(p);
    };

    // Pass 1: all M states reduced in parallel (GSZ threads per state).
    const int m_id = tid / GSZ;
    if (m_id < M) {
        const int lid = tid - m_id * GSZ;
        const int lw = lid >> 5;
        const float4* xm = state_ptr4(m_id);
        const float4* q0 = reinterpret_cast<const float4*>(query);
        const float4* q1 = (NQ > 1) ? reinterpret_cast<const float4*>(query + n) : nullptr;
        const float4* q2 = (NQ > 2) ? reinterpret_cast<const float4*>(query + 2 * n) : nullptr;
        float s2 = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (int i = lid; i < n4; i += GSZ) {
            const float4 v = xm[i];
            s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            const float4 w0 = q0[i];
            d0 += v.x * w0.x + v.y * w0.y + v.z * w0.z + v.w * w0.w;
            if constexpr (NQ > 1) {
                const float4 w1 = q1[i];
                d1 += v.x * w1.x + v.y * w1.y + v.z * w1.z + v.w * w1.w;
            }
            if constexpr (NQ > 2) {
                const float4 w2 = q2[i];
                d2 += v.x * w2.x + v.y * w2.y + v.z * w2.z + v.w * w2.w;
            }
        }
        s2 = warp_sum(s2);
        d0 = warp_sum(d0);
        if constexpr (NQ > 1) d1 = warp_sum(d1);
        if constexpr (NQ > 2) d2 = warp_sum(d2);
        if (lane == 0) {
            sm_s2[m_id][lw] = s2;
            sm_d[0][m_id][lw] = d0;
            if constexpr (NQ > 1) sm_d[1][m_id][lw] = d1;
            if constexpr (NQ > 2) sm_d[2][m_id][lw] = d2;
        }
    }
    __syncthreads();

    // Softmax weights per query q (threads 0..NQ-1 in parallel).
    if (tid < NQ) {
        const int q = tid;
        constexpr int nw_m = GSZ >> 5;
        const float inv_sqrt_n = rsqrtf((float) n);
        float sc[kMaxAttnResStates], ir[kMaxAttnResStates];
        float mx = -INFINITY;
        for (int m = 0; m < M; ++m) {
            float s2_m = 0.0f, d_m = 0.0f;
#pragma unroll
            for (int w = 0; w < nw_m; ++w) {
                s2_m += sm_s2[m][w];
                d_m += sm_d[q][m][w];
            }
            ir[m] = rsqrtf(s2_m / (float) n + res_eps);
            sc[m] = (d_m * ir[m]) * inv_sqrt_n;
            mx = fmaxf(mx, sc[m]);
        }
        float sum = 0.0f;
        for (int m = 0; m < M; ++m) {
            sc[m] = expf(sc[m] - mx);
            sum += sc[m];
        }
        const float inv = 1.0f / sum;
        for (int m = 0; m < M; ++m) eff_w[q][m] = (sc[m] * inv) * ir[m];
    }
    __syncthreads();

    float4* o0 = reinterpret_cast<float4*>(out0 + (size_t) t * n);
    float4* o1 = (NQ > 1) ? reinterpret_cast<float4*>(out1 + (size_t) t * n) : nullptr;
    float4* o2 = (NQ > 2) ? reinterpret_cast<float4*>(out2 + (size_t) t * n) : nullptr;
    const bool do_norm = (norm0 != nullptr);
    if (!do_norm) {
        for (int i = tid; i < n4; i += B) {
            float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 r2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int m = 0; m < M; ++m) {
                const float4 v = state_ptr4(m)[i];
                const float w0 = eff_w[0][m];
                r0.x += w0 * v.x; r0.y += w0 * v.y; r0.z += w0 * v.z; r0.w += w0 * v.w;
                if constexpr (NQ > 1) {
                    const float w1 = eff_w[1][m];
                    r1.x += w1 * v.x; r1.y += w1 * v.y; r1.z += w1 * v.z; r1.w += w1 * v.w;
                }
                if constexpr (NQ > 2) {
                    const float w2 = eff_w[2][m];
                    r2.x += w2 * v.x; r2.y += w2 * v.y; r2.z += w2 * v.z; r2.w += w2 * v.w;
                }
            }
            o0[i] = r0;
            if constexpr (NQ > 1) o1[i] = r1;
            if constexpr (NQ > 2) o2[i] = r2;
        }
        return;
    }

    constexpr int kMaxReg = (NQ == 1) ? 6 : 4;
    float4 a0[kMaxReg], a1[kMaxReg], a2[kMaxReg];
    float os0 = 0.0f, os1 = 0.0f, os2 = 0.0f;
    const int iters = (n4 + B - 1) / B;
    const bool in_reg = (iters <= kMaxReg);
    for (int k = 0, i = tid; i < n4; i += B, ++k) {
        float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < M; ++m) {
            const float4 v = state_ptr4(m)[i];
            const float w0 = eff_w[0][m];
            r0.x += w0 * v.x; r0.y += w0 * v.y; r0.z += w0 * v.z; r0.w += w0 * v.w;
            if constexpr (NQ > 1) {
                const float w1 = eff_w[1][m];
                r1.x += w1 * v.x; r1.y += w1 * v.y; r1.z += w1 * v.z; r1.w += w1 * v.w;
            }
            if constexpr (NQ > 2) {
                const float w2 = eff_w[2][m];
                r2.x += w2 * v.x; r2.y += w2 * v.y; r2.z += w2 * v.z; r2.w += w2 * v.w;
            }
        }
        os0 += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
        if constexpr (NQ > 1) os1 += r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
        if constexpr (NQ > 2) os2 += r2.x * r2.x + r2.y * r2.y + r2.z * r2.z + r2.w * r2.w;
        if (in_reg) {
            a0[k] = r0;
            if constexpr (NQ > 1) a1[k] = r1;
            if constexpr (NQ > 2) a2[k] = r2;
        } else {
            o0[i] = r0;
            if constexpr (NQ > 1) o1[i] = r1;
            if constexpr (NQ > 2) o2[i] = r2;
        }
    }
    os0 = warp_sum(os0);
    if constexpr (NQ > 1) os1 = warp_sum(os1);
    if constexpr (NQ > 2) os2 = warp_sum(os2);
    if (lane == 0) {
        red_out[0][wid] = os0;
        if constexpr (NQ > 1) red_out[1][wid] = os1;
        if constexpr (NQ > 2) red_out[2][wid] = os2;
    }
    __syncthreads();
    const int nwarps = B >> 5;
    if (wid == 0) {
        float s0 = lane < nwarps ? red_out[0][lane] : 0.0f;
        s0 = warp_sum(s0);
        if (lane == 0) red_out[0][0] = rsqrtf(s0 / (float) n + rms_eps);
        if constexpr (NQ > 1) {
            float s1 = lane < nwarps ? red_out[1][lane] : 0.0f;
            s1 = warp_sum(s1);
            if (lane == 0) red_out[1][0] = rsqrtf(s1 / (float) n + rms_eps);
        }
        if constexpr (NQ > 2) {
            float s2 = lane < nwarps ? red_out[2][lane] : 0.0f;
            s2 = warp_sum(s2);
            if (lane == 0) red_out[2][0] = rsqrtf(s2 / (float) n + rms_eps);
        }
    }
    __syncthreads();
    const float ir0 = red_out[0][0];
    const float ir1 = (NQ > 1) ? red_out[1][0] : 0.0f;
    const float ir2 = (NQ > 2) ? red_out[2][0] : 0.0f;
    const float4* nw0 = reinterpret_cast<const float4*>(norm0);
    const float4* nw1 = (NQ > 1) ? reinterpret_cast<const float4*>(norm1) : nullptr;
    const float4* nw2 = (NQ > 2) ? reinterpret_cast<const float4*>(norm2) : nullptr;
    for (int k = 0, i = tid; i < n4; i += B, ++k) {
        const float4 r0 = in_reg ? a0[k] : o0[i];
        const float4 g0 = nw0[i];
        o0[i] = make_float4(r0.x * ir0 * g0.x, r0.y * ir0 * g0.y, r0.z * ir0 * g0.z, r0.w * ir0 * g0.w);
        if constexpr (NQ > 1) {
            const float4 r1 = in_reg ? a1[k] : o1[i];
            const float4 g1 = nw1[i];
            o1[i] = make_float4(r1.x * ir1 * g1.x, r1.y * ir1 * g1.y, r1.z * ir1 * g1.z, r1.w * ir1 * g1.w);
        }
        if constexpr (NQ > 2) {
            const float4 r2 = in_reg ? a2[k] : o2[i];
            const float4 g2 = nw2[i];
            o2[i] = make_float4(r2.x * ir2 * g2.x, r2.y * ir2 * g2.y, r2.z * ir2 * g2.z, r2.w * ir2 * g2.w);
        }
    }
}

__global__ void __launch_bounds__(256)
ik_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                   int T, int n, float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* xr = x + (size_t) t * n;
    float* yr = out + (size_t) t * n;
    float s2 = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = xr[i];
        s2 += v * v;
    }
    s2 = warp_sum(s2);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = s2;
    __syncthreads();
    if (wid == 0) {
        float tot = lane < 8 ? sm[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / (float) n + eps);
    }
    __syncthreads();
    const float ir = sm[0];
    for (int i = tid; i < n; i += 256) yr[i] = xr[i] * ir * w[i];
}

__global__ void push_block_kernel(const float* __restrict__ cur, float* __restrict__ blocks,
                                  int T, int n, int blk_idx, int blk_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n || t >= T) return;
    blocks[((size_t) t * blk_stride + blk_idx) * n + i] = cur[(size_t) t * n + i];
}

// ------------------------------------------------------------------ Short Convolutions

// Specialized fast path for n_conv == 4 (all Inkling 2 models); generic fallback handles 2..16.
__global__ void short_conv4_kernel(const float* __restrict__ cur, const float* __restrict__ w,
                                   const float* __restrict__ dynamic, float* __restrict__ state,
                                   float* __restrict__ out, int T, int C, int head_dim, int n_head_dyn,
                                   float scale, float* __restrict__ save_prev, float* __restrict__ save_in) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float* st_c = state + (size_t) c * 3;
    float x0 = st_c[0], x1 = st_c[1], x2 = st_c[2];
    if (save_prev) {
        float* sp = save_prev + (size_t) c * 3;
        sp[0] = x0;
        sp[1] = x1;
        sp[2] = x2;
    }

    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const int h = dynamic ? (c / head_dim) : 0;

    for (int t = 0; t < T; ++t) {
        const float x3 = cur[(size_t) t * C + c];
        if (save_in) save_in[(size_t) t * C + c] = x3;

        float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (dynamic) {
            // llama.cpp inkling2.cpp: lag=0 multiplies x3 (cur), lag=1 -> x2, lag=2 -> x1, lag=3 -> x0
            const float* dy = dynamic + ((size_t) t * n_head_dyn + h) * 4;
            acc += x3 * dy[0] + x2 * dy[1] + x1 * dy[2] + x0 * dy[3];
        }
        out[(size_t) t * C + c] = (x3 + acc) * scale;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }

    st_c[0] = x0;
    st_c[1] = x1;
    st_c[2] = x2;
}

__global__ void short_conv4_pair_kernel(
    float* __restrict__ cur0, const float* __restrict__ w0, float* __restrict__ state0,
    float* __restrict__ save_prev0, float* __restrict__ save_in0,
    float* __restrict__ cur1, const float* __restrict__ w1, float* __restrict__ state1,
    float* __restrict__ save_prev1, float* __restrict__ save_in1,
    int T, int C, float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * C) return;
    const bool sec = idx >= C;
    const int c = sec ? (idx - C) : idx;
    float* cur = sec ? cur1 : cur0;
    const float* w = sec ? w1 : w0;
    float* state = sec ? state1 : state0;
    float* save_prev = sec ? save_prev1 : save_prev0;
    float* save_in = sec ? save_in1 : save_in0;

    float* st_c = state + (size_t) c * 3;
    float x0 = st_c[0], x1 = st_c[1], x2 = st_c[2];
    if (save_prev) {
        float* sp = save_prev + (size_t) c * 3;
        sp[0] = x0;
        sp[1] = x1;
        sp[2] = x2;
    }
    const float* wc = w + (size_t) c * 4;
    const float fw0 = wc[0], fw1 = wc[1], fw2 = wc[2], fw3 = wc[3];
    for (int t = 0; t < T; ++t) {
        const float x3 = cur[(size_t) t * C + c];
        if (save_in) save_in[(size_t) t * C + c] = x3;
        const float acc = x0 * fw0 + x1 * fw1 + x2 * fw2 + x3 * fw3;
        cur[(size_t) t * C + c] = (x3 + acc) * scale;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    st_c[0] = x0;
    st_c[1] = x1;
    st_c[2] = x2;
}

__global__ void short_conv4_mix_out_kernel(
    const float* __restrict__ cur, const float* __restrict__ w, float* __restrict__ state,
    float* __restrict__ Rr, float* __restrict__ blk_dst, int T, int C, int blk_idx, int blk_stride,
    float scale, float* __restrict__ save_prev, float* __restrict__ save_in) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float* st_c = state + (size_t) c * 3;
    float x0 = st_c[0], x1 = st_c[1], x2 = st_c[2];
    if (save_prev) {
        float* sp = save_prev + (size_t) c * 3;
        sp[0] = x0;
        sp[1] = x1;
        sp[2] = x2;
    }
    const float* wc = w + (size_t) c * 4;
    const float fw0 = wc[0], fw1 = wc[1], fw2 = wc[2], fw3 = wc[3];
    for (int t = 0; t < T; ++t) {
        const float x3 = cur[(size_t) t * C + c];
        if (save_in) save_in[(size_t) t * C + c] = x3;
        const float y = __fmul_rn(x3 + (x0 * fw0 + x1 * fw1 + x2 * fw2 + x3 * fw3), scale);
        const size_t rc = (size_t) t * C + c;
        if (blk_dst) {
            blk_dst[((size_t) t * blk_stride + blk_idx) * C + c] = Rr[rc];
            Rr[rc] = y;
        } else {
            Rr[rc] = __fadd_rn(Rr[rc], y);
        }
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    st_c[0] = x0;
    st_c[1] = x1;
    st_c[2] = x2;
}

__global__ void short_conv_gen_kernel(const float* __restrict__ cur, const float* __restrict__ w,
                                      const float* __restrict__ dynamic, float* __restrict__ state,
                                      float* __restrict__ out, int T, int C, int n_conv, int head_dim, int n_head_dyn,
                                      float scale, float* __restrict__ save_prev, float* __restrict__ save_in) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int P = n_conv - 1;
    float hist[16];
    float* st_c = state + (size_t) c * P;
    for (int i = 0; i < P; ++i) {
        hist[i] = st_c[i];
        if (save_prev) save_prev[(size_t) c * P + i] = hist[i];
    }
    const float* wc = w + (size_t) c * n_conv;
    const int h = dynamic ? (c / head_dim) : 0;
    for (int t = 0; t < T; ++t) {
        const float xt = cur[(size_t) t * C + c];
        if (save_in) save_in[(size_t) t * C + c] = xt;
        float acc = xt * wc[P];
        for (int k = 0; k < P; ++k) acc += hist[k] * wc[k];
        if (dynamic) {
            const float* dy = dynamic + ((size_t) t * n_head_dyn + h) * n_conv;
            acc += xt * dy[0];
            for (int lag = 1; lag < n_conv; ++lag) acc += hist[P - lag] * dy[lag];
        }
        out[(size_t) t * C + c] = (xt + acc) * scale;
        for (int k = 0; k + 1 < P; ++k) hist[k] = hist[k + 1];
        if (P > 0) hist[P - 1] = xt;
    }
    for (int i = 0; i < P; ++i) st_c[i] = hist[i];
}

__global__ void short_conv_rollback_kernel(const float* __restrict__ save_prev, const float* __restrict__ save_in,
                                           float* __restrict__ state, int accepted, int C, int n_conv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int P = n_conv - 1;
    float* st_c = state + (size_t) c * P;
    const float* sp = save_prev + (size_t) c * P;
    for (int m = 0; m < P; ++m) {
        const int idx = accepted + m;   // index into [save_prev[0..P-1], save_in[0..accepted-1]]
        st_c[m] = idx < P ? sp[idx] : save_in[(size_t) (idx - P) * C + c];
    }
}

// ------------------------------------------------------------------ Clip, Tau, V-Norm, KV Store

__global__ void __launch_bounds__(128)
clip_and_tau_kernel(float* __restrict__ x, const float* __restrict__ scale, int T, int H, int D,
                    float threshold, int64_t pos0, const int64_t* __restrict__ gpos,
                    int64_t log_floor, float log_alpha) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= T * H) return;
    const int lane = threadIdx.x & 31;
    const int t = idx / H;
    const int h = idx - t * H;
    float* row = x + (size_t) idx * D;
    const float* sc = scale ? scale + (size_t) h * D : nullptr;

    float s2 = 0.0f;
    for (int d = lane; d < D; d += 32) {
        float v = row[d];
        if (sc) v *= sc[d];
        row[d] = v;
        s2 += v * v;
    }
    s2 = warp_sum(s2);
    float factor = fminf(1.0f, threshold / (sqrtf(s2) + 1e-6f));
    if (log_alpha > 0.0f && log_floor > 0) {
        const int64_t pos = (gpos ? *gpos : pos0) + t;
        const float ratio = (float) (pos + 1) / (float) log_floor;
        const float tau = 1.0f + log_alpha * logf(fmaxf(1.0f, ratio));
        factor *= tau;
    }
    for (int d = lane; d < D; d += 32) row[d] *= factor;
}

__global__ void __launch_bounds__(128)
v_rms_norm_kernel(float* __restrict__ v, int T, int H_kv, int D, float eps) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= T * H_kv) return;
    const int lane = threadIdx.x & 31;
    float* row = v + (size_t) idx * D;
    float s2 = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float x = row[d];
        s2 += x * x;
    }
    const float ir = rsqrtf(warp_sum(s2) / (float) D + eps);
    for (int d = lane; d < D; d += 32) row[d] *= ir;
}

__global__ void kv_store_kernel(const float* __restrict__ K, const float* __restrict__ V,
                                uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                                int T, int W, int64_t kv_rows, bool is_swa,
                                int64_t pos0, const int64_t* __restrict__ gpos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= W || t >= T) return;
    const int64_t pos = (gpos ? *gpos : pos0) + t;
    const int64_t row = is_swa ? (pos % kv_rows) : pos;
    const size_t src = (size_t) t * W + i;
    const size_t dst = (size_t) row * W + i;
    reinterpret_cast<__half*>(kc)[dst] = __float2half(K[src]);
    reinterpret_cast<__half*>(vc)[dst] = __float2half(V[src]);
}

// Fused Q/R scale + L2-clip + log-tau (in place) + K L2-clip -> FP16 k_cache + V unit RMSNorm -> FP16 v_cache.
// One warp per head: [0..T*H) Q, [T*H..2*T*H) R, [2*T*H..2*T*H+T*H_kv) K->kc, [..+T*H_kv) V->vc.
// Requires D <= 256 and n_rel <= 32.
__global__ void __launch_bounds__(128)
clip_tau_vnorm_kvstore_kernel(float* __restrict__ Q, const float* __restrict__ q_scale,
                              float* __restrict__ R, const float* __restrict__ rel_scale,
                              const float* __restrict__ K, const float* __restrict__ V,
                              uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                              int T, int H, int H_kv, int D, int n_rel,
                              float qk_thresh, float rel_thresh, float rms_eps,
                              int64_t kv_rows, bool is_swa, int64_t pos0, const int64_t* __restrict__ gpos,
                              int64_t log_floor, float log_alpha) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int n_q = T * H;
    const int n_kv = T * H_kv;
    const int total = 2 * n_q + 2 * n_kv;
    if (idx >= total) return;
    const int lane = threadIdx.x & 31;

    if (idx < n_q) {
        // Q: scale + L2-clip + optional log-tau (in place)
        const int t = idx / H;
        const int h = idx - t * H;
        float* row = Q + (size_t) idx * D;
        const float* sc = q_scale ? q_scale + (size_t) h * D : nullptr;
        float vals[8];
        float s2 = 0.0f;
        for (int k = 0, d = lane; d < D; d += 32, ++k) {
            float v = row[d];
            if (sc) v *= sc[d];
            vals[k] = v;
            s2 += v * v;
        }
        float factor = fminf(1.0f, qk_thresh / (sqrtf(warp_sum(s2)) + 1e-6f));
        if (log_alpha > 0.0f && log_floor > 0) {
            const int64_t pos = (gpos ? *gpos : pos0) + t;
            const float ratio = (float) (pos + 1) / (float) log_floor;
            factor *= 1.0f + log_alpha * logf(fmaxf(1.0f, ratio));
        }
        for (int k = 0, d = lane; d < D; d += 32, ++k) row[d] = vals[k] * factor;
        return;
    }

    if (idx < 2 * n_q) {
        // R: scale + L2-clip + optional log-tau (in place, n_rel <= 32)
        const int r_idx = idx - n_q;
        const int t = r_idx / H;
        const int h = r_idx - t * H;
        float* row = R + (size_t) r_idx * n_rel;
        const float* sc = rel_scale ? rel_scale + (size_t) h * n_rel : nullptr;
        float v = 0.0f;
        if (lane < n_rel) {
            v = row[lane];
            if (sc) v *= sc[lane];
        }
        float factor = fminf(1.0f, rel_thresh / (sqrtf(warp_sum(v * v)) + 1e-6f));
        if (log_alpha > 0.0f && log_floor > 0) {
            const int64_t pos = (gpos ? *gpos : pos0) + t;
            const float ratio = (float) (pos + 1) / (float) log_floor;
            factor *= 1.0f + log_alpha * logf(fmaxf(1.0f, ratio));
        }
        if (lane < n_rel) row[lane] = v * factor;
        return;
    }

    if (idx < 2 * n_q + n_kv) {
        // K: L2-clip -> FP16 k_cache directly
        const int k_idx = idx - 2 * n_q;
        const int t = k_idx / H_kv;
        const int hkv = k_idx - t * H_kv;
        const float* row = K + (size_t) k_idx * D;
        float vals[8];
        float s2 = 0.0f;
        for (int k = 0, d = lane; d < D; d += 32, ++k) {
            const float v = row[d];
            vals[k] = v;
            s2 += v * v;
        }
        const float factor = fminf(1.0f, qk_thresh / (sqrtf(warp_sum(s2)) + 1e-6f));
        const int64_t pos = (gpos ? *gpos : pos0) + t;
        const int64_t kv_row = is_swa ? (pos % kv_rows) : pos;
        __half* dst = reinterpret_cast<__half*>(kc) + ((size_t) kv_row * H_kv + hkv) * D;
        for (int k = 0, d = lane; d < D; d += 32, ++k) dst[d] = __float2half(vals[k] * factor);
        return;
    }

    // V: unit RMSNorm -> FP16 v_cache directly
    const int v_idx = idx - 2 * n_q - n_kv;
    const int t = v_idx / H_kv;
    const int hkv = v_idx - t * H_kv;
    const float* row = V + (size_t) v_idx * D;
    float vals[8];
    float s2 = 0.0f;
    for (int k = 0, d = lane; d < D; d += 32, ++k) {
        const float v = row[d];
        vals[k] = v;
        s2 += v * v;
    }
    const float ir = rsqrtf(warp_sum(s2) / (float) D + rms_eps);
    const int64_t pos = (gpos ? *gpos : pos0) + t;
    const int64_t kv_row = is_swa ? (pos % kv_rows) : pos;
    __half* dst = reinterpret_cast<__half*>(vc) + ((size_t) kv_row * H_kv + hkv) * D;
    for (int k = 0, d = lane; d < D; d += 32, ++k) dst[d] = __float2half(vals[k] * ir);
}

// ------------------------------------------------------------------ GQA Attention + RelBias + Sinks

// Grouped-KV tiled GQA kernel for D = 128, n_rel <= 32, gqa_ratio <= 8 (Inkling 2: H=48, H_kv=8 -> 6 warps/block).
// Loads each K/V tile of kTileK keys ONCE into shared memory and shares it across all `gqa` query heads in the group.
// Inline relative-position bias dot(R[t,h], rel_bias[dist]) is folded into the same warp reduction as Q.K with zero
// extra scratch VRAM and zero extra synchronizations.
constexpr int kTileK = 16;

template <int GQA, int D_HEAD>
__global__ void __launch_bounds__(GQA * 32)
inkling2_attend_tile_kernel(const float* __restrict__ Q, const float* __restrict__ R,
                            const float* __restrict__ sinks, const float* __restrict__ rel_bias,
                            const __half* __restrict__ kc, const __half* __restrict__ vc,
                            int64_t kv_rows, int H, int H_kv, int n_rel, int n_extent,
                            int window, float scale, float* __restrict__ out, float* __restrict__ partials,
                            int chunks, int64_t pos0, int T, const int64_t* __restrict__ gpos,
                            bool non_causal) {
    static_assert(D_HEAD == 128, "specialized for D=128");
    const int kvh = blockIdx.x;
    const int ch = blockIdx.y;
    const int t = blockIdx.z;
    if (kvh >= H_kv || ch >= chunks || t >= T) return;

    const int wid = threadIdx.x >> 5;   // 0..GQA-1
    const int lane = threadIdx.x & 31;
    const int h = kvh * GQA + wid;
    const int64_t pos_base = gpos ? *gpos : pos0;
    const int64_t pos_q = pos_base + t;
    const int64_t anchor_lo = non_causal ? pos_base : pos_q;
    const int64_t j_lo = (window > 0 && anchor_lo - window + 1 > 0) ? (anchor_lo - window + 1) : 0;
    const int64_t j_end = non_causal ? (pos_base + T) : (pos_q + 1);
    const int64_t total = j_end - j_lo;

    const int64_t per = (total + chunks - 1) / chunks;
    const int64_t jb = j_lo + (int64_t) ch * per;
    const int64_t je = (jb + per < j_end) ? (jb + per) : j_end;

    // Load query head (4 floats/lane) and optional relative query (1 float in lanes 0..n_rel-1) into registers
    const float* qh = Q + ((size_t) t * H + h) * D_HEAD;
    const float q0 = qh[lane] * scale;
    const float q1 = qh[lane + 32] * scale;
    const float q2 = qh[lane + 64] * scale;
    const float q3 = qh[lane + 96] * scale;

    const bool use_rel = (R != nullptr && rel_bias != nullptr && n_rel > 0 && n_extent > 0);
    const float* rh = use_rel ? (R + ((size_t) t * H + h) * n_rel) : nullptr;
    const float rq = (use_rel && lane < n_rel) ? rh[lane] : 0.0f;

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (chunks == 1 && sinks != nullptr) {
        m = sinks[(size_t) t * H + h];
        l = 1.0f;
    }

    __shared__ __half sK[kTileK][D_HEAD];
    __shared__ __half sV[kTileK][D_HEAD];

    const int nthreads = GQA * 32;
    const size_t kv_stride = (size_t) H_kv * D_HEAD;
    const size_t kvh_off = (size_t) kvh * D_HEAD;

    for (int64_t tile = jb; tile < je; tile += kTileK) {
        const int nt = (int) ((je - tile < (int64_t) kTileK) ? (je - tile) : (int64_t) kTileK);
        // Cooperatively load K and V tiles (nt * 128 halfs = nt * 64 uint32 / half2)
        const int elems = nt * (D_HEAD / 2);
        for (int idx = threadIdx.x; idx < elems; idx += nthreads) {
            const int tk = idx >> 6;        // / 64
            const int d2 = idx & 63;        // 0..63 (pair of halfs)
            const int64_t j = tile + tk;
            const int64_t row = window > 0 ? (j % kv_rows) : j;
            const size_t base = (size_t) row * kv_stride + kvh_off;
            reinterpret_cast<uint32_t*>(sK[tk])[d2] = reinterpret_cast<const uint32_t*>(kc + base)[d2];
            reinterpret_cast<uint32_t*>(sV[tk])[d2] = reinterpret_cast<const uint32_t*>(vc + base)[d2];
        }
        __syncthreads();

        for (int tk = 0; tk < nt; ++tk) {
            const int64_t j = tile + tk;
            const __half* kj = sK[tk];
            float dot = q0 * __half2float(kj[lane]) +
                        q1 * __half2float(kj[lane + 32]) +
                        q2 * __half2float(kj[lane + 64]) +
                        q3 * __half2float(kj[lane + 96]);
            if (use_rel) {
                const int64_t dist = pos_q - j;
                if (dist >= 0 && dist < n_extent && lane < n_rel) {
                    dot += rq * rel_bias[(size_t) dist * n_rel + lane];
                }
            }
            const float sc = warp_sum(dot);
            const float nm = fmaxf(m, sc);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - nm);
            const float beta = expf(sc - nm);
            l = l * alpha + beta;
            const __half* vj = sV[tk];
            o0 = o0 * alpha + beta * __half2float(vj[lane]);
            o1 = o1 * alpha + beta * __half2float(vj[lane + 32]);
            o2 = o2 * alpha + beta * __half2float(vj[lane + 64]);
            o3 = o3 * alpha + beta * __half2float(vj[lane + 96]);
            m = nm;
        }
        __syncthreads();
    }

    if (chunks == 1) {
        const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
        float* oh = out + ((size_t) t * H + h) * D_HEAD;
        oh[lane] = o0 * inv;
        oh[lane + 32] = o1 * inv;
        oh[lane + 64] = o2 * inv;
        oh[lane + 96] = o3 * inv;
    } else {
        float* p = partials + (((size_t) t * H + h) * chunks + ch) * (D_HEAD + 2);
        if (lane == 0) {
            p[0] = m;
            p[1] = l;
        }
        p[2 + lane] = o0;
        p[2 + lane + 32] = o1;
        p[2 + lane + 64] = o2;
        p[2 + lane + 96] = o3;
    }
}

// ------------------------------------------------------------------ Tensor-Core FlashAttention Prefill (SM 8.0+)
// Follows src/x/kernels.cu's gqa_prefill_mma_kernel numerics (FP16 hi+lo split, per-row power-of-two prescale,
// fresh FP32 accumulators per 32-key tile, cp.async double-buffering) specialized for Inkling 2's geometry
// (D=128, GQA=6, per-token sinks, and relative-position bias dot(R[t,h], rel_bias[dist])).

__device__ __forceinline__ void ik_mma(float* c, const uint32_t* a, const uint32_t* b) {
#if STRATA_IK_MMA
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ void ik_ldsm(uint32_t* r, const void* p) {
#if STRATA_IK_MMA
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
__device__ __forceinline__ void ik_ldsm_t(uint32_t* r, const void* p) {
#if STRATA_IK_MMA
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
__device__ __forceinline__ void ik_cp16(void* smem, const void* gmem, bool valid) {
#if STRATA_IK_MMA
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void ik_commit() {
#if STRATA_IK_MMA
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void ik_wait() {
#if STRATA_IK_MMA
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ uint32_t ik_pack(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

constexpr int kIkCh = 32, kIkD = 128, kIkS = kIkD + 8;   // 272-byte padded smem rows

template <int G>
__global__ void __launch_bounds__(G * 32, 1)
inkling2_attend_prefill_mma_kernel(const float* __restrict__ Q, const float* __restrict__ R,
                                   const float* __restrict__ sinks, const float* __restrict__ rel_bias,
                                   const __half* __restrict__ kc, const __half* __restrict__ vc,
                                   int64_t kv_rows, int H, int H_kv, int n_rel, int n_extent,
                                   int window, float scale, float* __restrict__ out, int64_t pos0, int T) {
#if STRATA_IK_MMA
    constexpr int BQ = 16, NT = G * 32;
    constexpr float kL2e = 1.4426950408889634f;
    __shared__ __align__(16) __half Ks[2][kIkCh][kIkS];
    __shared__ __align__(16) __half Vs[2][kIkCh][kIkS];
    __shared__ float sR[G][BQ][16];
    __shared__ float sRel[48][16];

    const int t0 = blockIdx.x * BQ;
    const int gk = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int h = gk * G + w;

    const int ta = t0 + gid, tb = t0 + gid + 8;
    const int ta_c = ta < T ? ta : T - 1;
    const int tb_c = tb < T ? tb : T - 1;
    const int64_t pa = pos0 + ta_c, pb = pos0 + tb_c;
    const int64_t loa = (window > 0 && pa - window + 1 > 0) ? (pa - window + 1) : 0;
    const int64_t lob = (window > 0 && pb - window + 1 > 0) ? (pb - window + 1) : 0;

    const int tl = (t0 + BQ < T ? t0 + BQ : T) - 1;
    const int64_t pos_t0 = pos0 + t0;
    const int64_t k_lo = (window > 0 && pos_t0 - window + 1 > 0) ? (pos_t0 - window + 1) : 0;
    const int64_t k_hi = pos0 + tl + 1;

    // Preload R[t0..t0+15, gk*G..gk*G+G-1, 0..n_rel-1] scaled by log2(e) into shared memory
    const bool use_rel = (R != nullptr && rel_bias != nullptr && n_rel > 0 && n_rel <= 16 && n_extent > 0);
    if (use_rel) {
        const int tot_r = G * BQ * n_rel;
        for (int i = tid; i < tot_r; i += NT) {
            const int wi = i / (BQ * n_rel);
            const int rem = i - wi * (BQ * n_rel);
            const int qi = rem / n_rel;
            const int fi = rem - qi * n_rel;
            const int tc = (t0 + qi < T) ? (t0 + qi) : (T - 1);
            sR[wi][qi][fi] = R[((size_t) tc * H + (gk * G + wi)) * n_rel + fi] * kL2e;
        }
    }

    // Load Q into A fragments (per-row power-of-two prescale + FP16 hi/lo split)
    const float* qa = Q + ((size_t) ta_c * H + h) * kIkD;
    const float* qb = Q + ((size_t) tb_c * H + h) * kIkD;
    float ma = 0.0f, mb = 0.0f;
#pragma unroll
    for (int kk = 0; kk < kIkD / 16; ++kk)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int c = kk * 16 + 2 * tig + hf * 8;
            const float2 xa = *reinterpret_cast<const float2*>(qa + c);
            const float2 xb = *reinterpret_cast<const float2*>(qb + c);
            ma = fmaxf(ma, fmaxf(fabsf(xa.x), fabsf(xa.y)));
            mb = fmaxf(mb, fmaxf(fabsf(xb.x), fabsf(xb.y)));
        }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    }
    int ea = 0, eb = 0;
    if (ma > 0.0f) frexpf(ma, &ea);
    if (mb > 0.0f) frexpf(mb, &eb);
    const float upa = ldexpf(1.0f, 14 - ea), upb = ldexpf(1.0f, 14 - eb);
    const float dna = ldexpf(scale * kL2e, ea - 14), dnb = ldexpf(scale * kL2e, eb - 14);
    uint32_t qh[kIkD / 16][4], ql[kIkD / 16][4];
#pragma unroll
    for (int kk = 0; kk < kIkD / 16; ++kk)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int c = kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = *reinterpret_cast<const float2*>(((r & 1) ? qb : qa) + c);
            const float up = (r & 1) ? upb : upa;
            x.x *= up;
            x.y *= up;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }

    const size_t kv_stride = (size_t) H_kv * kIkD;
    const size_t kvh_off = (size_t) gk * kIkD;
    auto issue = [&](int64_t j0, int st) {
        for (int i = tid; i < kIkCh * (kIkD / 8); i += NT) {
            const int j = i / (kIkD / 8), c = i % (kIkD / 8);
            const int64_t key = j0 + j;
            const bool ok = key < k_hi;
            const int64_t r = ok ? (window > 0 ? key % kv_rows : key) : 0;
            ik_cp16(&Ks[st][j][c * 8], kc + (size_t) r * kv_stride + kvh_off + c * 8, ok);
        }
        for (int i = tid; i < kIkCh * (kIkD / 8); i += NT) {
            const int j = i / (kIkD / 8), c = i % (kIkD / 8);
            const int64_t key = j0 + j;
            const bool ok = key < k_hi;
            const int64_t r = ok ? (window > 0 ? key % kv_rows : key) : 0;
            ik_cp16(&Vs[st][j][c * 8], vc + (size_t) r * kv_stride + kvh_off + c * 8, ok);
        }
        ik_commit();
    };

    float acc[kIkD / 8][4];
#pragma unroll
    for (int j = 0; j < kIkD / 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;
    const int n_ch = (int) ((k_hi - k_lo + kIkCh - 1) / kIkCh);
    issue(k_lo, 0);
    for (int ci = 0; ci < n_ch; ++ci) {
        const int st = ci & 1;
        const int64_t j0 = k_lo + (int64_t) ci * kIkCh;
        if (ci + 1 < n_ch) {
            issue(j0 + kIkCh, st ^ 1);
            ik_wait<1>();
        } else {
            ik_wait<0>();
        }
        // Cooperatively stage up to 47 relative-bias rows for this 32-key tile if within n_extent
        const int64_t d0 = pos_t0 - (j0 + kIkCh - 1);
        const bool rel_active = use_rel && d0 < (int64_t) n_extent && (d0 + 46) >= 0;
        if (rel_active) {
            const int tot = 47 * n_rel;
            for (int i = tid; i < tot; i += NT) {
                const int di = i / n_rel;
                const int fi = i - di * n_rel;
                const int64_t dist = d0 + di;
                sRel[di][fi] = (dist >= 0 && dist < n_extent) ? rel_bias[(size_t) dist * n_rel + fi] : 0.0f;
            }
        }
        __syncthreads();

        // s = Q @ K^T (4 n-tiles of 8 keys, 4 k-steps of 32 dims via ldmatrix.x4, hi + lo)
        float s[kIkCh / 8][4];
#pragma unroll
        for (int nt = 0; nt < kIkCh / 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
            for (int kk2 = 0; kk2 < kIkD / 32; ++kk2) {
                uint32_t b[4];
                ik_ldsm(b, &Ks[st][nt * 8 + (lane & 7)][kk2 * 32 + (lane >> 3) * 8]);
                ik_mma(s[nt], qh[2 * kk2], b);
                ik_mma(s[nt], ql[2 * kk2], b);
                ik_mma(s[nt], qh[2 * kk2 + 1], b + 2);
                ik_mma(s[nt], ql[2 * kk2 + 1], b + 2);
            }
        }

        // Apply scale, relative-position bias, causal/window mask, and row maxima over the quad
        float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < kIkCh / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int64_t key = j0 + nt * 8 + 2 * tig + e;
                if (key >= loa && key <= pa) {
                    float v = s[nt][e] * dna;
                    if (rel_active) {
                        const int di = (int) (pa - key - d0);
                        float rb = 0.0f;
                        for (int fi = 0; fi < n_rel; ++fi) rb = fmaf(sR[w][gid][fi], sRel[di][fi], rb);
                        v += rb;
                    }
                    s[nt][e] = v;
                    mxa = fmaxf(mxa, v);
                } else {
                    s[nt][e] = -INFINITY;
                }
                if (key >= lob && key <= pb) {
                    float v = s[nt][2 + e] * dnb;
                    if (rel_active) {
                        const int di = (int) (pb - key - d0);
                        float rb = 0.0f;
                        for (int fi = 0; fi < n_rel; ++fi) rb = fmaf(sR[w][gid + 8][fi], sRel[di][fi], rb);
                        v += rb;
                    }
                    s[nt][2 + e] = v;
                    mxb = fmaxf(mxb, v);
                } else {
                    s[nt][2 + e] = -INFINITY;
                }
            }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
        }
        const float na = fmaxf(m_a, mxa), nb = fmaxf(m_b, mxb);
        const float ba = na == -INFINITY ? 0.0f : na, bb = nb == -INFINITY ? 0.0f : nb;
        const float aa = exp2f(m_a - ba), ab = exp2f(m_b - bb);
        m_a = na;
        m_b = nb;
        float sa = 0.0f, sb = 0.0f;
#pragma unroll
        for (int nt = 0; nt < kIkCh / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                s[nt][e] = exp2f(s[nt][e] - ba);
                s[nt][2 + e] = exp2f(s[nt][2 + e] - bb);
                sa += s[nt][e];
                sb += s[nt][2 + e];
            }
        l_a = fmaf(l_a, aa, sa);
        l_b = fmaf(l_b, ab, sb);
#pragma unroll
        for (int j = 0; j < kIkD / 8; ++j) {
            acc[j][0] *= aa;
            acc[j][1] *= aa;
            acc[j][2] *= ab;
            acc[j][3] *= ab;
        }
        // acc += P @ V (hi + lo, fresh accumulators added in FP32)
#pragma unroll
        for (int ks = 0; ks < kIkCh / 16; ++ks) {
            const float x[8] = {s[2 * ks][0] * 16384.0f,     s[2 * ks][1] * 16384.0f,     s[2 * ks][2] * 16384.0f,
                                s[2 * ks][3] * 16384.0f,     s[2 * ks + 1][0] * 16384.0f, s[2 * ks + 1][1] * 16384.0f,
                                s[2 * ks + 1][2] * 16384.0f, s[2 * ks + 1][3] * 16384.0f};
            uint32_t ah[4], al[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const __half2 hi = __floats2half2_rn(x[2 * r], x[2 * r + 1]);
                const float2 hf = __half22float2(hi);
                ah[r] = *reinterpret_cast<const uint32_t*>(&hi);
                al[r] = ik_pack(x[2 * r] - hf.x, x[2 * r + 1] - hf.y);
            }
            const int mq = lane >> 3;
#pragma unroll
            for (int j2 = 0; j2 < kIkD / 16; ++j2) {
                uint32_t b[4];
                ik_ldsm_t(b, &Vs[st][ks * 16 + (lane & 7) + (mq & 1) * 8][(j2 * 2 + (mq >> 1)) * 8]);
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ik_mma(d0, ah, b);
                ik_mma(d0, al, b);
                ik_mma(d1, ah, b + 2);
                ik_mma(d1, al, b + 2);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[2 * j2][i] += d0[i];
                    acc[2 * j2 + 1][i] += d1[i];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        l_a += __shfl_xor_sync(0xffffffffu, l_a, o);
        l_b += __shfl_xor_sync(0xffffffffu, l_b, o);
    }
    // Per-token sink (log2 domain) + final output write (skip out-of-range tail rows)
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int t = half ? tb : ta;
        if (t >= T) continue;
        const float m = half ? m_b : m_a, l = half ? l_b : l_a;
        float M = m, L = l, f = 1.0f;
        if (sinks) {
            const float sk = sinks[(size_t) t * H + h] * kL2e;
            M = fmaxf(m, sk);
            f = m == -INFINITY ? 0.0f : exp2f(m - M);
            L = l * f + exp2f(sk - M);
        }
        const float inv = L > 0.0f ? f / (16384.0f * L) : 0.0f;
        float* o = out + ((size_t) t * H + h) * kIkD + 2 * tig;
#pragma unroll
        for (int j = 0; j < kIkD / 8; ++j)
            *reinterpret_cast<float2*>(o + 8 * j) = make_float2(acc[j][2 * half] * inv, acc[j][2 * half + 1] * inv);
    }
    ik_wait<0>();
#else
    __trap();
#endif
}

bool ik_device_sm80_ok() {
    static int cache[16] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (cache[dev] == 0) {
        int maj = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cache[dev] = (maj >= 8) ? 1 : -1;
    }
    return cache[dev] > 0;
}

// ------------------------------------------------------------------ Shared-KV Multi-T Tensor-Core Decode (SM 8.0+)
// Packs all T * G query vectors (T <= 8, G in {4, 6, 8}) of one KV head into NW = ceil(T * G / 16) warps of
// mma.sync.aligned.m16n8k16 so each block (kvh, chunk) streams K/V from DRAM ONCE across all T decode/verify/DSpark
// rows instead of T separate times. Uses the same FP16 hi+lo split and per-row power-of-two prescale as prefill MMA
// for full FP32 precision, writes standard natural-log partials for inkling2_attend_reduce_kernel when chunks > 1, and
// supports CUDA-graph dynamic positions (gpos), causal/non-causal masking, sliding windows, sinks, and relative bias.
template <int G, int NW, int KT, bool USE_REL>
__global__ void __launch_bounds__(NW * 32)
inkling2_attend_decode_mma_kernel(const float* __restrict__ Q, const float* __restrict__ R,
                                  const float* __restrict__ sinks, const float* __restrict__ rel_bias,
                                  const __half* __restrict__ kc, const __half* __restrict__ vc,
                                  int64_t kv_rows, int H, int H_kv, int n_rel, int n_extent,
                                  int window, float scale, float* __restrict__ out, float* __restrict__ partials,
                                  int chunks, int64_t pos0, int T, const int64_t* __restrict__ gpos,
                                  bool non_causal) {
#if STRATA_IK_MMA
    static_assert(KT == 16 || KT == 32, "KT must be 16 or 32");
    constexpr int NT = NW * 32;
    constexpr float kL2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    __shared__ __align__(16) __half Ks[2][KT][kIkS];
    __shared__ __align__(16) __half Vs[2][KT][kIkS];
    __shared__ float sR[USE_REL ? (NW * 16) : 1][USE_REL ? 16 : 1];
    __shared__ float sRel[USE_REL ? (KT + 8) : 1][USE_REL ? 16 : 1];

    const int kvh = blockIdx.x;
    const int ch = blockIdx.y;
    if (kvh >= H_kv || ch >= chunks) return;

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int total_q = T * G;
    const int ma_idx = w * 16 + gid;
    const int mb_idx = ma_idx + 8;
    const int ma_c = ma_idx < total_q ? ma_idx : (total_q - 1);
    const int mb_c = mb_idx < total_q ? mb_idx : (total_q - 1);
    const int ta = ma_c / G, ha = kvh * G + (ma_c - ta * G);
    const int tb = mb_c / G, hb = kvh * G + (mb_c - tb * G);

    const int64_t pos_base = gpos ? *gpos : pos0;
    const int64_t k_lo = (window > 0 && pos_base - window + 1 > 0) ? (pos_base - window + 1) : 0;
    const int64_t k_hi = pos_base + T;
    const int64_t total_k = k_hi - k_lo;
    const int64_t per = (total_k + chunks - 1) / chunks;
    const int64_t jb = k_lo + (int64_t) ch * per;
    const int64_t je = (jb + per < k_hi) ? (jb + per) : k_hi;

    const int64_t pa = pos_base + ta, pb = pos_base + tb;
    const int64_t anca = non_causal ? pos_base : pa;
    const int64_t ancb = non_causal ? pos_base : pb;
    const int64_t loa = (window > 0 && anca - window + 1 > 0) ? (anca - window + 1) : 0;
    const int64_t lob = (window > 0 && ancb - window + 1 > 0) ? (ancb - window + 1) : 0;
    const int64_t hia = non_causal ? k_hi : (pa + 1);
    const int64_t hib = non_causal ? k_hi : (pb + 1);
    const int64_t eff_loa = loa > jb ? loa : jb;
    const int64_t eff_lob = lob > jb ? lob : jb;
    const int64_t eff_hia = hia < je ? hia : je;
    const int64_t eff_hib = hib < je ? hib : je;

    float acc[kIkD / 8][4];
#pragma unroll
    for (int j = 0; j < kIkD / 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;

    const int n_ch = (jb < je) ? (int) ((je - jb + KT - 1) / KT) : 0;
    if (n_ch > 0) {
        if constexpr (USE_REL) {
            const int tot_r = total_q * n_rel;
            for (int i = tid; i < tot_r; i += NT) {
                const int mi = i / n_rel;
                const int fi = i - mi * n_rel;
                const int ti = mi / G;
                const int hi = kvh * G + (mi - ti * G);
                sR[mi][fi] = R[((size_t) ti * H + hi) * n_rel + fi] * kL2e;
            }
        }

        // Load Q into A fragments (per-row power-of-two prescale + FP16 hi/lo split)
        const float* qa = Q + ((size_t) ta * H + ha) * kIkD;
        const float* qb = Q + ((size_t) tb * H + hb) * kIkD;
        float ma = 0.0f, mb = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kIkD / 16; ++kk)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int c = kk * 16 + 2 * tig + hf * 8;
                const float2 xa = *reinterpret_cast<const float2*>(qa + c);
                const float2 xb = *reinterpret_cast<const float2*>(qb + c);
                ma = fmaxf(ma, fmaxf(fabsf(xa.x), fabsf(xa.y)));
                mb = fmaxf(mb, fmaxf(fabsf(xb.x), fabsf(xb.y)));
            }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
        }
        int ea = 0, eb = 0;
        if (ma > 0.0f) frexpf(ma, &ea);
        if (mb > 0.0f) frexpf(mb, &eb);
        const float upa = ldexpf(1.0f, 14 - ea), upb = ldexpf(1.0f, 14 - eb);
        const float dna = ldexpf(scale * kL2e, ea - 14), dnb = ldexpf(scale * kL2e, eb - 14);
        uint32_t qh[kIkD / 16][4], ql[kIkD / 16][4];
#pragma unroll
        for (int kk = 0; kk < kIkD / 16; ++kk)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int c = kk * 16 + 2 * tig + (r >> 1) * 8;
                float2 x = *reinterpret_cast<const float2*>(((r & 1) ? qb : qa) + c);
                const float up = (r & 1) ? upb : upa;
                x.x *= up;
                x.y *= up;
                const __half2 hi = __floats2half2_rn(x.x, x.y);
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
                qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
                ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
            }

        const size_t kv_stride = (size_t) H_kv * kIkD;
        const size_t kvh_off = (size_t) kvh * kIkD;
        auto issue = [&](int64_t j0, int st) {
            for (int i = tid; i < KT * (kIkD / 8); i += NT) {
                const int j = i / (kIkD / 8), c = i % (kIkD / 8);
                const int64_t key = j0 + j;
                const bool ok = key < je;
                const int64_t r = ok ? (window > 0 ? key % kv_rows : key) : 0;
                ik_cp16(&Ks[st][j][c * 8], kc + (size_t) r * kv_stride + kvh_off + c * 8, ok);
            }
            for (int i = tid; i < KT * (kIkD / 8); i += NT) {
                const int j = i / (kIkD / 8), c = i % (kIkD / 8);
                const int64_t key = j0 + j;
                const bool ok = key < je;
                const int64_t r = ok ? (window > 0 ? key % kv_rows : key) : 0;
                ik_cp16(&Vs[st][j][c * 8], vc + (size_t) r * kv_stride + kvh_off + c * 8, ok);
            }
            ik_commit();
        };

        issue(jb, 0);
        for (int ci = 0; ci < n_ch; ++ci) {
            const int st = ci & 1;
            const int64_t j0 = jb + (int64_t) ci * KT;
            if (ci + 1 < n_ch) {
                issue(j0 + KT, st ^ 1);
                ik_wait<1>();
            } else {
                ik_wait<0>();
            }
            int64_t d0 = 0;
            bool rel_active = false;
            if constexpr (USE_REL) {
                d0 = pos_base - (j0 + KT - 1);
                const int rel_span = KT + T - 1;
                rel_active = d0 < (int64_t) n_extent && (d0 + rel_span - 1) >= 0;
                if (rel_active) {
                    const int tot = rel_span * n_rel;
                    for (int i = tid; i < tot; i += NT) {
                        const int di = i / n_rel;
                        const int fi = i - di * n_rel;
                        const int64_t dist = d0 + di;
                        sRel[di][fi] = (dist >= 0 && dist < n_extent) ? rel_bias[(size_t) dist * n_rel + fi] : 0.0f;
                    }
                }
            }
            __syncthreads();

            float s[KT / 8][4];
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
                for (int kk2 = 0; kk2 < kIkD / 32; ++kk2) {
                    uint32_t b[4];
                    ik_ldsm(b, &Ks[st][nt * 8 + (lane & 7)][kk2 * 32 + (lane >> 3) * 8]);
                    ik_mma(s[nt], qh[2 * kk2], b);
                    ik_mma(s[nt], ql[2 * kk2], b);
                    ik_mma(s[nt], qh[2 * kk2 + 1], b + 2);
                    ik_mma(s[nt], ql[2 * kk2 + 1], b + 2);
                }
            }

            float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int64_t key = j0 + nt * 8 + 2 * tig + e;
                    if (key >= eff_loa && key < eff_hia) {
                        float v = s[nt][e] * dna;
                        if constexpr (USE_REL) {
                            if (rel_active) {
                                const int di = (int) (pa - key - d0);
                                float rb = 0.0f;
                                for (int fi = 0; fi < n_rel; ++fi) rb = fmaf(sR[ma_c][fi], sRel[di][fi], rb);
                                v += rb;
                            }
                        }
                        s[nt][e] = v;
                        mxa = fmaxf(mxa, v);
                    } else {
                        s[nt][e] = -INFINITY;
                    }
                    if (key >= eff_lob && key < eff_hib) {
                        float v = s[nt][2 + e] * dnb;
                        if constexpr (USE_REL) {
                            if (rel_active) {
                                const int di = (int) (pb - key - d0);
                                float rb = 0.0f;
                                for (int fi = 0; fi < n_rel; ++fi) rb = fmaf(sR[mb_c][fi], sRel[di][fi], rb);
                                v += rb;
                            }
                        }
                        s[nt][2 + e] = v;
                        mxb = fmaxf(mxb, v);
                    } else {
                        s[nt][2 + e] = -INFINITY;
                    }
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
            }
            const float na = fmaxf(m_a, mxa), nb = fmaxf(m_b, mxb);
            const float ba = na == -INFINITY ? 0.0f : na, bb = nb == -INFINITY ? 0.0f : nb;
            const float aa = m_a == -INFINITY ? 0.0f : exp2f(m_a - ba);
            const float ab = m_b == -INFINITY ? 0.0f : exp2f(m_b - bb);
            m_a = na;
            m_b = nb;
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    s[nt][e] = (s[nt][e] == -INFINITY) ? 0.0f : exp2f(s[nt][e] - ba);
                    s[nt][2 + e] = (s[nt][2 + e] == -INFINITY) ? 0.0f : exp2f(s[nt][2 + e] - bb);
                    sa += s[nt][e];
                    sb += s[nt][2 + e];
                }
            l_a = fmaf(l_a, aa, sa);
            l_b = fmaf(l_b, ab, sb);
#pragma unroll
            for (int j = 0; j < kIkD / 8; ++j) {
                acc[j][0] *= aa;
                acc[j][1] *= aa;
                acc[j][2] *= ab;
                acc[j][3] *= ab;
            }
#pragma unroll
            for (int ks = 0; ks < KT / 16; ++ks) {
                const float x[8] = {s[2 * ks][0] * 16384.0f,     s[2 * ks][1] * 16384.0f,     s[2 * ks][2] * 16384.0f,
                                    s[2 * ks][3] * 16384.0f,     s[2 * ks + 1][0] * 16384.0f, s[2 * ks + 1][1] * 16384.0f,
                                    s[2 * ks + 1][2] * 16384.0f, s[2 * ks + 1][3] * 16384.0f};
                uint32_t ah[4], al[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const __half2 hi = __floats2half2_rn(x[2 * r], x[2 * r + 1]);
                    const float2 hf = __half22float2(hi);
                    ah[r] = *reinterpret_cast<const uint32_t*>(&hi);
                    al[r] = ik_pack(x[2 * r] - hf.x, x[2 * r + 1] - hf.y);
                }
                const int mq = lane >> 3;
#pragma unroll
                for (int j2 = 0; j2 < kIkD / 16; ++j2) {
                    uint32_t b[4];
                    ik_ldsm_t(b, &Vs[st][ks * 16 + (lane & 7) + (mq & 1) * 8][(j2 * 2 + (mq >> 1)) * 8]);
                    float d0_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, d1_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    ik_mma(d0_acc, ah, b);
                    ik_mma(d0_acc, al, b);
                    ik_mma(d1_acc, ah, b + 2);
                    ik_mma(d1_acc, al, b + 2);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[2 * j2][i] += d0_acc[i];
                        acc[2 * j2 + 1][i] += d1_acc[i];
                    }
                }
            }
            __syncthreads();
        }
        ik_wait<0>();
    }

#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        l_a += __shfl_xor_sync(0xffffffffu, l_a, o);
        l_b += __shfl_xor_sync(0xffffffffu, l_b, o);
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int m_idx = half ? mb_idx : ma_idx;
        if (m_idx >= total_q) continue;
        const int t = half ? tb : ta;
        const int h = half ? hb : ha;
        const float m = half ? m_b : m_a, l = half ? l_b : l_a;
        if (chunks == 1) {
            float M = m, L = l, f = 1.0f;
            if (sinks) {
                const float sk = sinks[(size_t) t * H + h] * kL2e;
                M = fmaxf(m, sk);
                f = m == -INFINITY ? 0.0f : exp2f(m - M);
                L = l * f + exp2f(sk - M);
            }
            const float inv = L > 0.0f ? f / (16384.0f * L) : 0.0f;
            float* o = out + ((size_t) t * H + h) * kIkD + 2 * tig;
#pragma unroll
            for (int j = 0; j < kIkD / 8; ++j)
                *reinterpret_cast<float2*>(o + 8 * j) = make_float2(acc[j][2 * half] * inv, acc[j][2 * half + 1] * inv);
        } else {
            float* p = partials + (((size_t) t * H + h) * chunks + ch) * (kIkD + 2);
            if (tig == 0) {
                p[0] = (m == -INFINITY) ? -INFINITY : (m * kLn2);
                p[1] = l;
            }
            constexpr float inv16k = 1.0f / 16384.0f;
            float* po = p + 2 + 2 * tig;
#pragma unroll
            for (int j = 0; j < kIkD / 8; ++j)
                *reinterpret_cast<float2*>(po + 8 * j) =
                    make_float2(acc[j][2 * half] * inv16k, acc[j][2 * half + 1] * inv16k);
        }
    }
#else
    __trap();
#endif
}

template <int G, int NW, int KT, bool USE_REL>
inline void launch_ik_decode_mma(const float* Q, const float* R, const float* sinks, const float* rel_bias,
                                 const __half* kc, const __half* vc, int64_t kv_rows, int H, int H_kv,
                                 int n_rel, int n_extent, int window, float scale, float* out, float* partials,
                                 int chunks, int64_t pos0, int T, void* stream, const int64_t* gpos, bool non_causal) {
    static bool carveout_set[16] = {false};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !carveout_set[dev]) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st(stream), &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(inkling2_attend_decode_mma_kernel<G, NW, KT, USE_REL>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            carveout_set[dev] = true;
        }
    }
    const dim3 grid(H_kv, chunks);
    inkling2_attend_decode_mma_kernel<G, NW, KT, USE_REL><<<grid, NW * 32, 0, st(stream)>>>(
        Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent, window, scale, out, partials,
        chunks, pos0, T, gpos, non_causal);
}

template <int G, int KT, bool USE_REL>
inline void dispatch_ik_decode_mma_nw(int nw, const float* Q, const float* R, const float* sinks, const float* rel_bias,
                                      const __half* kc, const __half* vc, int64_t kv_rows, int H, int H_kv,
                                      int n_rel, int n_extent, int window, float scale, float* out, float* partials,
                                      int chunks, int64_t pos0, int T, void* stream, const int64_t* gpos,
                                      bool non_causal) {
    if (nw <= 1) {
        launch_ik_decode_mma<G, 1, KT, USE_REL>(Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent,
                                                window, scale, out, partials, chunks, pos0, T, stream, gpos, non_causal);
    } else if (nw == 2) {
        launch_ik_decode_mma<G, 2, KT, USE_REL>(Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent,
                                                window, scale, out, partials, chunks, pos0, T, stream, gpos, non_causal);
    } else if constexpr (G >= 6) {
        if (nw == 3) {
            launch_ik_decode_mma<G, 3, KT, USE_REL>(Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent,
                                                    window, scale, out, partials, chunks, pos0, T, stream, gpos,
                                                    non_causal);
        } else if constexpr (G >= 8) {
            launch_ik_decode_mma<G, 4, KT, USE_REL>(Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent,
                                                    window, scale, out, partials, chunks, pos0, T, stream, gpos,
                                                    non_causal);
        }
    }
}

template <int G>
inline void dispatch_ik_decode_mma(int nw, int kt, bool use_rel, const float* Q, const float* R, const float* sinks,
                                   const float* rel_bias, const __half* kc, const __half* vc, int64_t kv_rows,
                                   int H, int H_kv, int n_rel, int n_extent, int window, float scale, float* out,
                                   float* partials, int chunks, int64_t pos0, int T, void* stream,
                                   const int64_t* gpos, bool non_causal) {
    if (kt == 32) {
        if (use_rel)
            dispatch_ik_decode_mma_nw<G, 32, true>(nw, Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel,
                                                   n_extent, window, scale, out, partials, chunks, pos0, T, stream,
                                                   gpos, non_causal);
        else
            dispatch_ik_decode_mma_nw<G, 32, false>(nw, Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel,
                                                    n_extent, window, scale, out, partials, chunks, pos0, T, stream,
                                                    gpos, non_causal);
    } else {
        if (use_rel)
            dispatch_ik_decode_mma_nw<G, 16, true>(nw, Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel,
                                                   n_extent, window, scale, out, partials, chunks, pos0, T, stream,
                                                   gpos, non_causal);
        else
            dispatch_ik_decode_mma_nw<G, 16, false>(nw, Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel,
                                                    n_extent, window, scale, out, partials, chunks, pos0, T, stream,
                                                    gpos, non_causal);
    }
}

// Generic single-warp-per-head fallback (for any GQA ratio or D != 128)
__global__ void __launch_bounds__(128)
inkling2_attend_gen_kernel(const float* __restrict__ Q, const float* __restrict__ R,
                           const float* __restrict__ sinks, const float* __restrict__ rel_bias,
                           const __half* __restrict__ kc, const __half* __restrict__ vc,
                           int64_t kv_rows, int H, int H_kv, int D, int n_rel, int n_extent,
                           int window, float scale, float* __restrict__ out, float* __restrict__ partials,
                           int chunks, int64_t pos0, int T, const int64_t* __restrict__ gpos,
                           bool non_causal) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int ch = blockIdx.y;
    if (idx >= T * H || ch >= chunks) return;
    const int lane = threadIdx.x & 31;
    const int t = idx / H;
    const int h = idx - t * H;
    const int kvh = h / (H / H_kv);
    const int64_t pos_base = gpos ? *gpos : pos0;
    const int64_t pos_q = pos_base + t;
    const int64_t anchor_lo = non_causal ? pos_base : pos_q;
    const int64_t j_lo = (window > 0 && anchor_lo - window + 1 > 0) ? (anchor_lo - window + 1) : 0;
    const int64_t j_end = non_causal ? (pos_base + T) : (pos_q + 1);
    const int64_t total = j_end - j_lo;
    const int64_t per = (total + chunks - 1) / chunks;
    const int64_t jb = j_lo + (int64_t) ch * per;
    const int64_t je = (jb + per < j_end) ? (jb + per) : j_end;

    const float* qh = Q + (size_t) idx * D;
    const bool use_rel = (R != nullptr && rel_bias != nullptr && n_rel > 0 && n_extent > 0);
    const float* rh = use_rel ? (R + (size_t) idx * n_rel) : nullptr;
    const size_t kv_stride = (size_t) H_kv * D;
    const size_t kvh_off = (size_t) kvh * D;

    float m = (chunks == 1 && sinks != nullptr) ? sinks[idx] : -INFINITY;
    float l = (chunks == 1 && sinks != nullptr) ? 1.0f : 0.0f;
    float acc[8] = {0};   // supports D <= 256
    const int iters = (D + 31) / 32;

    for (int64_t j = jb; j < je; ++j) {
        const int64_t row = window > 0 ? (j % kv_rows) : j;
        const __half* kj = kc + (size_t) row * kv_stride + kvh_off;
        float dot = 0.0f;
        for (int k = 0; k < iters; ++k) {
            const int d = lane + k * 32;
            if (d < D) dot += qh[d] * __half2float(kj[d]);
        }
        dot *= scale;
        if (use_rel) {
            const int64_t dist = pos_q - j;
            if (dist >= 0 && dist < n_extent) {
                for (int r = lane; r < n_rel; r += 32) dot += rh[r] * rel_bias[(size_t) dist * n_rel + r];
            }
        }
        const float sc = warp_sum(dot);
        const float nm = fmaxf(m, sc);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float beta = expf(sc - nm);
        l = l * alpha + beta;
        const __half* vj = vc + (size_t) row * kv_stride + kvh_off;
        for (int k = 0; k < iters; ++k) {
            const int d = lane + k * 32;
            if (d < D) acc[k] = acc[k] * alpha + beta * __half2float(vj[d]);
        }
        m = nm;
    }

    if (chunks == 1) {
        const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
        float* oh = out + (size_t) idx * D;
        for (int k = 0; k < iters; ++k) {
            const int d = lane + k * 32;
            if (d < D) oh[d] = acc[k] * inv;
        }
    } else {
        float* p = partials + ((size_t) idx * chunks + ch) * (D + 2);
        if (lane == 0) {
            p[0] = m;
            p[1] = l;
        }
        for (int k = 0; k < iters; ++k) {
            const int d = lane + k * 32;
            if (d < D) p[2 + d] = acc[k];
        }
    }
}

__global__ void __launch_bounds__(128)
inkling2_attend_reduce_kernel(const float* __restrict__ partials, const float* __restrict__ sinks,
                              float* __restrict__ out, int T, int H, int D, int chunks) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= T * H) return;
    const int lane = threadIdx.x & 31;
    const float* base = partials + (size_t) idx * chunks * (D + 2);
    const bool has_sink = sinks != nullptr;
    const float sink_v = has_sink ? sinks[idx] : -INFINITY;

    float M = sink_v;
    for (int c = 0; c < chunks; ++c) {
        const float mc = base[(size_t) c * (D + 2)];
        if (mc > M) M = mc;
    }
    float L = has_sink ? expf(sink_v - M) : 0.0f;
    float acc[8] = {0};
    const int iters = (D + 31) / 32;
    for (int c = 0; c < chunks; ++c) {
        const float* p = base + (size_t) c * (D + 2);
        const float mc = p[0], lc = p[1];
        if (lc <= 0.0f) continue;
        const float w = expf(mc - M);
        L += lc * w;
        for (int k = 0; k < iters; ++k) {
            const int d = lane + k * 32;
            if (d < D) acc[k] += p[2 + d] * w;
        }
    }
    const float inv = L > 0.0f ? (1.0f / L) : 0.0f;
    float* oh = out + (size_t) idx * D;
    for (int k = 0; k < iters; ++k) {
        const int d = lane + k * 32;
        if (d < D) oh[d] = acc[k] * inv;
    }
}

// ------------------------------------------------------------------ Gate, Routing, Softcap

__global__ void attn_gate_mul_kernel(float* __restrict__ out, const float* __restrict__ gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= sigmoid_f(gate[i]);
}

template <int EPL>
__global__ void __launch_bounds__(128)
sigmoid_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int k,
                     float scale, int32_t* __restrict__ ids, float* __restrict__ weights, int T,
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
            float s = bias ? pv + bias[e] : pv;
            if (pen) s -= pen[e];
            sc[i] = s;
        } else {
            pr[i] = 0.0f;
            sc[i] = -INFINITY;
        }
    }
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
    const float wsum = warp_sum(lane < k ? my_w : 0.0f);
    if (lane < k) wt_out[lane] = my_w * (scale / fmaxf(wsum, 1e-20f));
}

template <int EPL, bool STRONG>
__global__ void __launch_bounds__(1024)
sigmoid_route_publish_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int k,
                             float scale, int32_t* __restrict__ ids, float* __restrict__ weights, int T,
                             const float* __restrict__ pen, const float* __restrict__ x, int n_x,
                             int32_t* __restrict__ m_ids, float* __restrict__ m_x,
                             volatile uint32_t* __restrict__ m_seq, uint32_t* __restrict__ d_cnt,
                             uint8_t* __restrict__ m_strong, float strong_margin) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // First T warps route tokens 0..T-1; remaining warps (wid >= T) copy activations x -> m_x concurrently.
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
        const float wsum = warp_sum(lane < k ? my_w : 0.0f);
        if (lane < k) wt_out[lane] = my_w * (scale / fmaxf(wsum, 1e-20f));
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
sigmoid_strong_mark_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int k,
                           int T, float margin, uint8_t* __restrict__ mark) {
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

__global__ void logit_softcap_kernel(float* __restrict__ x, int64_t n, float cap, float inv_cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] * inv_cap);
}

// ------------------------------------------------------------------ DFlare / DSpark Speculator Kernels

__global__ void __launch_bounds__(256)
dflare_mix_norm_kernel(const float* __restrict__ targets, const float* __restrict__ alpha,
                       const float* __restrict__ w, float* __restrict__ out,
                       int n_taps, int n, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = targets + (size_t) row * (size_t) n_taps * (size_t) n;
    float* dst = out + (size_t) row * (size_t) n;

    __shared__ float sa[32];
    if (tid < n_taps) sa[tid] = alpha[tid];
    __syncthreads();

    float sum_sq = 0.0f;
    for (int j = tid; j < n; j += 256) {
        float acc = 0.0f;
        for (int t = 0; t < n_taps; ++t) acc += sa[t] * src[(size_t) t * (size_t) n + j];
        dst[j] = acc;
        sum_sq += acc * acc;
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sum_sq;
    __syncthreads();
    __shared__ float s_inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w_i = 0; w_i < 8; ++w_i) tot += sw[w_i];
        s_inv_rms = rsqrtf(tot / (float) n + eps);
    }
    __syncthreads();

    const float ir = s_inv_rms;
    for (int j = tid; j < n; j += 256) dst[j] = dst[j] * ir * w[j];
}

__global__ void __launch_bounds__(256)
markov_rnn_inputs_kernel(const float* __restrict__ state, const int32_t* __restrict__ prev_tok,
                         const uint16_t* __restrict__ w1_bf16, const float* __restrict__ hidden_i,
                         const float* __restrict__ f_rnn, float* __restrict__ out, int rank, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int total = 2 * rank + 2 * n;
    if (i >= total) return;
    if (i < rank) {
        out[i] = state[i];
    } else if (i < 2 * rank) {
        const int64_t tok = (int64_t) (*prev_tok);
        const uint32_t bits = (uint32_t) w1_bf16[tok * (int64_t) rank + (i - rank)] << 16;
        out[i] = __uint_as_float(bits);
    } else if (i < 2 * rank + n) {
        out[i] = hidden_i[i - 2 * rank];
    } else {
        out[i] = f_rnn[i - 2 * rank - n];
    }
}

// Gate update follows SGLang python/sglang/srt/models/dspark.py (commit f4284f2, RNNHead._rnn_step, Apache-2.0).
__global__ void __launch_bounds__(256)
markov_rnn_gates_kernel(const float* __restrict__ proj, const float* __restrict__ bias,
                        float* __restrict__ state, float* __restrict__ latent, int rank) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rank) return;
    const float g_raw = proj[i] + (bias ? bias[i] : 0.0f);
    const float c_raw = proj[rank + i] + (bias ? bias[rank + i] : 0.0f);
    const float o_raw = proj[2 * rank + i] + (bias ? bias[2 * rank + i] : 0.0f);
    const float gate = sigmoid_f(g_raw);
    state[i] = gate * state[i] + (1.0f - gate) * tanhf(c_raw);
    latent[i] = tanhf(o_raw);
}

__global__ void __launch_bounds__(256)
vec_add2_kernel(const float* __restrict__ a, const float* __restrict__ b,
                const float* __restrict__ c, float* __restrict__ out, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i] + (c ? c[i] : 0.0f);
}

struct IkQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(IkQ81Block) == 36, "Q8_1 block size must match native_mmvq");

__global__ void __launch_bounds__(256)
attn_gate_mul_quant_kernel(const float* __restrict__ att, const float* __restrict__ gate,
                           IkQ81Block* __restrict__ xq, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float xi = att[i] * sigmoid_f(gate[i]);
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    xq[i >> 5].qs[i & 31] = strata::kernels::q8_1_quant(xi, d, amax);
    if ((i & 31) == 0) xq[i >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

// Coalesced warp-staged Q6_K x Q8_1 INT8 tensor-core projection (SM 8.0+, 1 <= ncols <= 8, n_in % 256 == 0).
// Each warp stages 16 rows x 1 Q6_K superblock (210B -> 212B padded) with coalesced 16-bit warp loads
// and computes 16-weight sub-blocks via mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32.
template <int NW>
__global__ void __launch_bounds__(NW * 32)
q6k_mma_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ xq,
               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_IK_MMA
    constexpr int R = 16;
    constexpr int SM_STRIDE = 212;
    __shared__ __align__(16) uint8_t sm[NW][R * SM_STRIDE];
    __shared__ float red[NW > 1 ? NW - 1 : 1][32][4];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nsb = n_in / 256;
    const int nb8 = n_in / 32;
    const size_t row_bytes = (size_t) nsb * 210;
    const int sb0 = (nsb * warp) / NW;
    const int sb1 = (nsb * (warp + 1)) / NW;
    const int row0 = blockIdx.x * R;
    const int nrows = (n_out - row0 < R) ? (n_out - row0) : R;

    const bool bok = gid < ncols;
    const uint8_t* xb_col = xq + (size_t) (bok ? gid : 0) * nb8 * 36;
    const int c0 = 2 * tig, c1 = 2 * tig + 1;
    const uint8_t* xd0 = xq + (size_t) (c0 < ncols ? c0 : 0) * nb8 * 36;
    const uint8_t* xd1 = xq + (size_t) (c1 < ncols ? c1 : 0) * nb8 * 36;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto unpack_q6 = [&](uint32_t ql_v, uint32_t qh_v, int ql_sh, int qh_sh) -> uint32_t {
        const uint32_t lo = (ql_v >> ql_sh) & 0x0F0F0F0Fu;
        const uint32_t hi = ((qh_v >> qh_sh) << 4) & 0x30303030u;
        return __vsub4(lo | hi, 0x20202020u);
    };

    uint8_t* smw = sm[warp];
    const uint8_t* qa = smw + gid * SM_STRIDE;
    const uint8_t* qb = qa + 8 * SM_STRIDE;

    for (int sb = sb0; sb < sb1; ++sb) {
        const size_t sb_off = (size_t) sb * 210;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* src = w + (size_t) (row0 + (r < nrows ? r : 0)) * row_bytes + sb_off;
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(smw + r * SM_STRIDE);
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
            dst16[lane] = src16[lane];
            dst16[lane + 32] = src16[lane + 32];
            dst16[lane + 64] = src16[lane + 64];
            if (lane < 9) dst16[lane + 96] = src16[lane + 96];
        }
        __syncwarp();

        float sba0 = 0.0f, sba1 = 0.0f, sba2 = 0.0f, sba3 = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t b0_q[4], b1_q[4];
            float dx0_q[4], dx1_q[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int kb = sb * 8 + half * 4 + q;
                const uint8_t* xb = xb_col + (size_t) kb * 36 + 4;
                b0_q[q] = bok ? *reinterpret_cast<const uint32_t*>(xb + tig * 4) : 0u;
                b1_q[q] = bok ? *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4) : 0u;
                dx0_q[q] = __half2float(*reinterpret_cast<const __half*>(xd0 + (size_t) kb * 36));
                dx1_q[q] = __half2float(*reinterpret_cast<const __half*>(xd1 + (size_t) kb * 36));
            }

            const int ql_off = half * 64 + tig * 4;
            const int qh_off = 128 + half * 32 + tig * 4;
            const uint32_t qla0 = *reinterpret_cast<const uint32_t*>(qa + ql_off);
            const uint32_t qla1 = *reinterpret_cast<const uint32_t*>(qa + ql_off + 16);
            const uint32_t qla2 = *reinterpret_cast<const uint32_t*>(qa + ql_off + 32);
            const uint32_t qla3 = *reinterpret_cast<const uint32_t*>(qa + ql_off + 48);
            const uint32_t qha0 = *reinterpret_cast<const uint32_t*>(qa + qh_off);
            const uint32_t qha1 = *reinterpret_cast<const uint32_t*>(qa + qh_off + 16);

            const uint32_t qlb0 = *reinterpret_cast<const uint32_t*>(qb + ql_off);
            const uint32_t qlb1 = *reinterpret_cast<const uint32_t*>(qb + ql_off + 16);
            const uint32_t qlb2 = *reinterpret_cast<const uint32_t*>(qb + ql_off + 32);
            const uint32_t qlb3 = *reinterpret_cast<const uint32_t*>(qb + ql_off + 48);
            const uint32_t qhb0 = *reinterpret_cast<const uint32_t*>(qb + qh_off);
            const uint32_t qhb1 = *reinterpret_cast<const uint32_t*>(qb + qh_off + 16);

            const int8_t* sca = reinterpret_cast<const int8_t*>(qa + 192 + half * 8);
            const int8_t* scb = reinterpret_cast<const int8_t*>(qb + 192 + half * 8);

            auto do_quad = [&](int q, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
                int c0_[4] = {0, 0, 0, 0};
                int c1_[4] = {0, 0, 0, 0};
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+r"(c0_[0]), "+r"(c0_[1]), "+r"(c0_[2]), "+r"(c0_[3])
                             : "r"(a0), "r"(a1), "r"(b0_q[q]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+r"(c1_[0]), "+r"(c1_[1]), "+r"(c1_[2]), "+r"(c1_[3])
                             : "r"(a2), "r"(a3), "r"(b1_q[q]));
                const int s0a = sca[2 * q], s1a = sca[2 * q + 1];
                const int s0b = scb[2 * q], s1b = scb[2 * q + 1];
                sba0 += dx0_q[q] * (float) (s0a * c0_[0] + s1a * c1_[0]);
                sba1 += dx1_q[q] * (float) (s0a * c0_[1] + s1a * c1_[1]);
                sba2 += dx0_q[q] * (float) (s0b * c0_[2] + s1b * c1_[2]);
                sba3 += dx1_q[q] * (float) (s0b * c0_[3] + s1b * c1_[3]);
            };

            do_quad(0, unpack_q6(qla0, qha0, 0, 0), unpack_q6(qlb0, qhb0, 0, 0),
                    unpack_q6(qla1, qha1, 0, 0), unpack_q6(qlb1, qhb1, 0, 0));
            do_quad(1, unpack_q6(qla2, qha0, 0, 2), unpack_q6(qlb2, qhb0, 0, 2),
                    unpack_q6(qla3, qha1, 0, 2), unpack_q6(qlb3, qhb1, 0, 2));
            do_quad(2, unpack_q6(qla0, qha0, 4, 4), unpack_q6(qlb0, qhb0, 4, 4),
                    unpack_q6(qla1, qha1, 4, 4), unpack_q6(qlb1, qhb1, 4, 4));
            do_quad(3, unpack_q6(qla2, qha0, 4, 6), unpack_q6(qlb2, qhb0, 4, 6),
                    unpack_q6(qla3, qha1, 4, 6), unpack_q6(qlb3, qhb1, 4, 6));
        }

        const float da = __half2float(*reinterpret_cast<const __half*>(qa + 208));
        const float db = __half2float(*reinterpret_cast<const __half*>(qb + 208));
        acc0 += da * sba0;
        acc1 += da * sba1;
        acc2 += db * sba2;
        acc3 += db * sba3;
        __syncwarp();
    }

    if constexpr (NW > 1) {
        if (warp > 0) {
            red[warp - 1][lane][0] = acc0;
            red[warp - 1][lane][1] = acc1;
            red[warp - 1][lane][2] = acc2;
            red[warp - 1][lane][3] = acc3;
        }
        __syncthreads();
        if (warp > 0) return;
#pragma unroll
        for (int v = 0; v < NW - 1; ++v) {
            acc0 += red[v][lane][0];
            acc1 += red[v][lane][1];
            acc2 += red[v][lane][2];
            acc3 += red[v][lane][3];
        }
    }

    const int ra = gid, rb = gid + 8;
    if (c0 < ncols) {
        if (ra < nrows) y[(size_t) c0 * n_out + row0 + ra] = acc0;
        if (rb < nrows) y[(size_t) c0 * n_out + row0 + rb] = acc2;
    }
    if (c1 < ncols) {
        if (ra < nrows) y[(size_t) c1 * n_out + row0 + ra] = acc1;
        if (rb < nrows) y[(size_t) c1 * n_out + row0 + rb] = acc3;
    }
#else
    __trap();
#endif
}

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

template <int NQ>
void launch_attn_res_mix_norm_f4(const float* blocks, const float* cur, const float* query,
                                 const float* norm0, const float* norm1, const float* norm2,
                                 float* out0, float* out1, float* out2,
                                 int T, int n, int n_blk, int blk_stride, float res_eps, float rms_eps, void* stream) {
    const int M = n_blk + 1;
    if (M <= 4) {
        const int B = std::max(512, M * 256);
        attn_res_mix_norm_f4_kernel<NQ, 256><<<T, B, 0, st(stream)>>>(
            blocks, cur, query, norm0, norm1, norm2, out0, out1, out2, T, n, n_blk, blk_stride, res_eps, rms_eps);
    } else if (M <= 8) {
        attn_res_mix_norm_f4_kernel<NQ, 128><<<T, M * 128, 0, st(stream)>>>(
            blocks, cur, query, norm0, norm1, norm2, out0, out1, out2, T, n, n_blk, blk_stride, res_eps, rms_eps);
    } else if (M <= 16) {
        attn_res_mix_norm_f4_kernel<NQ, 64><<<T, M * 64, 0, st(stream)>>>(
            blocks, cur, query, norm0, norm1, norm2, out0, out1, out2, T, n, n_blk, blk_stride, res_eps, rms_eps);
    } else {
        attn_res_mix_norm_f4_kernel<NQ, 32><<<T, M * 32, 0, st(stream)>>>(
            blocks, cur, query, norm0, norm1, norm2, out0, out1, out2, T, n, n_blk, blk_stride, res_eps, rms_eps);
    }
}

}  // namespace

void inkling2_attn_res_mix_norm(const float* blocks, const float* cur, const float* query,
                                const float* norm0, const float* norm1, const float* norm2,
                                float* out0, float* out1, float* out2,
                                int T, int n, int n_blk, int blk_stride, int n_q,
                                float res_eps, float rms_eps, void* stream) {
    if (T <= 0) return;
    if (n_blk < 0 || n_blk + 1 > kMaxAttnResStates || (n_q != 1 && n_q != 3))
        throw std::runtime_error("inkling2_attn_res_mix_norm: unsupported n_blk or n_q");
    const bool f4_ok = (n % 4 == 0) &&
                       (n_blk == 0 || is_aligned16(blocks)) &&
                       is_aligned16(cur) && is_aligned16(query) && is_aligned16(out0) &&
                       (norm0 == nullptr || is_aligned16(norm0)) &&
                       (n_q == 1 || (is_aligned16(out1) && is_aligned16(out2) &&
                                     (norm0 == nullptr || (is_aligned16(norm1) && is_aligned16(norm2)))));
    if (f4_ok) {
        if (n_q == 1)
            launch_attn_res_mix_norm_f4<1>(blocks, cur, query, norm0, nullptr, nullptr, out0, nullptr, nullptr,
                                           T, n, n_blk, blk_stride, res_eps, rms_eps, stream);
        else
            launch_attn_res_mix_norm_f4<3>(blocks, cur, query, norm0, norm1, norm2, out0, out1, out2,
                                           T, n, n_blk, blk_stride, res_eps, rms_eps, stream);
        check_launch("inkling2_attn_res_mix_norm");
        return;
    }
    // Scalar fallback for unaligned or n % 4 != 0 shapes.
    if (n_q == 1) {
        attn_res_mix_kernel<<<T, 256, 0, st(stream)>>>(blocks, cur, query, out0, T, n, n_blk, blk_stride, 1, res_eps);
        check_launch("inkling2_attn_res_mix");
        if (norm0) {
            ik_rms_norm_kernel<<<T, 256, 0, st(stream)>>>(out0, norm0, out0, T, n, rms_eps);
            check_launch("ik_rms_norm");
        }
    } else {
        // Compute each query separately when outputs are non-contiguous.
        attn_res_mix_kernel<<<T, 256, 0, st(stream)>>>(blocks, cur, query, out0, T, n, n_blk, blk_stride, 1, res_eps);
        attn_res_mix_kernel<<<T, 256, 0, st(stream)>>>(blocks, cur, query + n, out1, T, n, n_blk, blk_stride, 1, res_eps);
        attn_res_mix_kernel<<<T, 256, 0, st(stream)>>>(blocks, cur, query + 2 * n, out2, T, n, n_blk, blk_stride, 1, res_eps);
        check_launch("inkling2_attn_res_mix");
        if (norm0) {
            ik_rms_norm_kernel<<<T, 256, 0, st(stream)>>>(out0, norm0, out0, T, n, rms_eps);
            ik_rms_norm_kernel<<<T, 256, 0, st(stream)>>>(out1, norm1, out1, T, n, rms_eps);
            ik_rms_norm_kernel<<<T, 256, 0, st(stream)>>>(out2, norm2, out2, T, n, rms_eps);
            check_launch("ik_rms_norm");
        }
    }
}

void inkling2_attn_res_mix(const float* blocks, const float* cur, const float* query, float* out,
                           int T, int n, int n_blk, int blk_stride, int n_q, float eps, void* stream) {
    if (T <= 0) return;
    if (n_blk < 0 || n_blk + 1 > kMaxAttnResStates || n_q < 1 || n_q > 3)
        throw std::runtime_error("inkling2_attn_res_mix: unsupported n_blk or n_q");
    if (n_q == 1 || n_q == 3) {
        inkling2_attn_res_mix_norm(blocks, cur, query, nullptr, nullptr, nullptr,
                                   out, n_q == 3 ? out + (size_t) T * n : nullptr,
                                   n_q == 3 ? out + (size_t) 2 * T * n : nullptr,
                                   T, n, n_blk, blk_stride, n_q, eps, eps, stream);
        return;
    }
    attn_res_mix_kernel<<<T, 256, 0, st(stream)>>>(blocks, cur, query, out, T, n, n_blk, blk_stride, n_q, eps);
    check_launch("inkling2_attn_res_mix");
}

void inkling2_push_block(const float* cur, float* blk_dst, int T, int n, int blk_idx, int blk_stride, void* stream) {
    if (T <= 0) return;
    const dim3 grid(blocks(n, 256), T);
    push_block_kernel<<<grid, 256, 0, st(stream)>>>(cur, blk_dst, T, n, blk_idx, blk_stride);
    check_launch("inkling2_push_block");
}

void inkling2_short_conv(const float* cur, const float* w, const float* dynamic, float* state,
                         float* out, int T, int C, int n_conv, int n_head_dyn,
                         float* save_prev, float* save_in, void* stream) {
    if (T <= 0) return;
    if (n_conv < 2 || n_conv > 16) throw std::runtime_error("inkling2_short_conv: unsupported n_conv");
    const float scale = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * n_conv + 1));
    const int head_dim = dynamic ? (C / n_head_dyn) : C;
    if (n_conv == 4) {
        short_conv4_kernel<<<blocks(C, 256), 256, 0, st(stream)>>>(
            cur, w, dynamic, state, out, T, C, head_dim, n_head_dyn, scale, save_prev, save_in);
    } else {
        short_conv_gen_kernel<<<blocks(C, 256), 256, 0, st(stream)>>>(
            cur, w, dynamic, state, out, T, C, n_conv, head_dim, n_head_dyn, scale, save_prev, save_in);
    }
    check_launch("inkling2_short_conv");
}

void inkling2_short_conv_pair(float* cur0, const float* w0, float* state0, float* save_prev0, float* save_in0,
                              float* cur1, const float* w1, float* state1, float* save_prev1, float* save_in1,
                              int T, int C, int n_conv, void* stream) {
    if (T <= 0 || C <= 0) return;
    if (n_conv == 4) {
        const float scale = 1.0f / std::sqrt(5.0f);
        short_conv4_pair_kernel<<<blocks(2 * C, 256), 256, 0, st(stream)>>>(
            cur0, w0, state0, save_prev0, save_in0, cur1, w1, state1, save_prev1, save_in1, T, C, scale);
        check_launch("inkling2_short_conv_pair");
        return;
    }
    inkling2_short_conv(cur0, w0, nullptr, state0, cur0, T, C, n_conv, 0, save_prev0, save_in0, stream);
    inkling2_short_conv(cur1, w1, nullptr, state1, cur1, T, C, n_conv, 0, save_prev1, save_in1, stream);
}

void inkling2_short_conv_mix_out(const float* cur, const float* w, float* state,
                                 float* Rr, float* blk_dst, int T, int C, int n_conv,
                                 int blk_idx, int blk_stride, float* save_prev, float* save_in, void* stream) {
    if (T <= 0 || C <= 0) return;
    if (n_conv != 4) throw std::runtime_error("inkling2_short_conv_mix_out: requires n_conv == 4");
    const float scale = 1.0f / std::sqrt(5.0f);
    short_conv4_mix_out_kernel<<<blocks(C, 256), 256, 0, st(stream)>>>(
        cur, w, state, Rr, blk_dst, T, C, blk_idx, blk_stride, scale, save_prev, save_in);
    check_launch("inkling2_short_conv_mix_out");
}

void inkling2_short_conv_rollback(const float* save_prev, const float* save_in, float* state,
                                  int accepted, int C, int n_conv, void* stream) {
    if (C <= 0 || n_conv < 2) return;
    short_conv_rollback_kernel<<<blocks(C, 256), 256, 0, st(stream)>>>(save_prev, save_in, state, accepted, C, n_conv);
    check_launch("inkling2_short_conv_rollback");
}

void inkling2_clip_and_tau(float* x, const float* scale, int T, int H, int D, float threshold,
                           int64_t pos0, const int64_t* gpos, int64_t log_floor, float log_alpha, void* stream) {
    if (T <= 0 || H <= 0) return;
    clip_and_tau_kernel<<<blocks(T * H, 4), 128, 0, st(stream)>>>(
        x, scale, T, H, D, threshold, pos0, gpos, log_floor, log_alpha);
    check_launch("inkling2_clip_and_tau");
}

void inkling2_v_rms_norm(float* v, int T, int H_kv, int D, float eps, void* stream) {
    if (T <= 0 || H_kv <= 0) return;
    v_rms_norm_kernel<<<blocks(T * H_kv, 4), 128, 0, st(stream)>>>(v, T, H_kv, D, eps);
    check_launch("inkling2_v_rms_norm");
}

void inkling2_kv_store(const float* K, const float* V, uint16_t* k_cache, uint16_t* v_cache,
                       int T, int H_kv, int D, int64_t kv_rows, bool is_swa,
                       int64_t pos0, const int64_t* gpos, void* stream) {
    if (T <= 0) return;
    const int W = H_kv * D;
    const dim3 grid(blocks(W, 256), T);
    kv_store_kernel<<<grid, 256, 0, st(stream)>>>(K, V, k_cache, v_cache, T, W, kv_rows, is_swa, pos0, gpos);
    check_launch("inkling2_kv_store");
}

void inkling2_clip_tau_vnorm_kvstore(float* Q, const float* q_scale, float* R, const float* rel_scale,
                                     const float* K, const float* V, uint16_t* k_cache, uint16_t* v_cache,
                                     int T, int H, int H_kv, int D, int n_rel,
                                     float qk_thresh, float rel_thresh, float rms_eps,
                                     int64_t kv_rows, bool is_swa, int64_t pos0, const int64_t* gpos,
                                     int64_t log_floor, float log_alpha, void* stream) {
    if (T <= 0 || H <= 0 || H_kv <= 0) return;
    if (D <= 256 && n_rel <= 32) {
        const int total_warps = 2 * T * H + 2 * T * H_kv;
        clip_tau_vnorm_kvstore_kernel<<<blocks(total_warps, 4), 128, 0, st(stream)>>>(
            Q, q_scale, R, rel_scale, K, V, k_cache, v_cache, T, H, H_kv, D, n_rel,
            qk_thresh, rel_thresh, rms_eps, kv_rows, is_swa, pos0, gpos, log_floor, log_alpha);
        check_launch("inkling2_clip_tau_vnorm_kvstore");
        return;
    }
    throw std::runtime_error("inkling2_clip_tau_vnorm_kvstore: requires D <= 256 and n_rel <= 32");
}

void inkling2_attend_w(const float* Q, const float* R, const float* sinks, const float* rel_bias,
                       const uint16_t* k_cache, const uint16_t* v_cache, int64_t kv_rows,
                       int H, int H_kv, int D, int n_rel, int n_extent, int window, float scale,
                       float* out, float* partials, int chunks, int64_t pos0, int T,
                       void* stream, const int64_t* gpos, bool non_causal) {
    if (T <= 0) return;
    const int gqa = H / H_kv;
    const __half* kc = reinterpret_cast<const __half*>(k_cache);
    const __half* vc = reinterpret_cast<const __half*>(v_cache);
    chunks = std::max(1, chunks);
    static const bool fa_off = [] {
        const char* e = std::getenv("STRATA_INKLING2_FA");
        return e && e[0] == '0';
    }();
    static const bool dec_mma_off = [] {
        const char* e = std::getenv("STRATA_INKLING2_DECODE_MMA");
        return e && e[0] == '0';
    }();
    static const int dec_kt_override = [] {
        const char* e = std::getenv("STRATA_INKLING2_DECODE_KT");
        if (!e || !e[0]) return 0;
        const int v = std::atoi(e);
        return (v == 16 || v == 32) ? v : 0;
    }();
    if (!fa_off && T >= 16 && chunks == 1 && !non_causal && gpos == nullptr && D == 128 && n_rel <= 16 &&
        (gqa == 6 || gqa == 4 || gqa == 8) && ik_device_sm80_ok()) {
        const dim3 grid((T + 15) / 16, H_kv);
        if (gqa == 6)
            inkling2_attend_prefill_mma_kernel<6><<<grid, 6 * 32, 0, st(stream)>>>(
                Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent, window, scale, out, pos0, T);
        else if (gqa == 4)
            inkling2_attend_prefill_mma_kernel<4><<<grid, 4 * 32, 0, st(stream)>>>(
                Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent, window, scale, out, pos0, T);
        else
            inkling2_attend_prefill_mma_kernel<8><<<grid, 8 * 32, 0, st(stream)>>>(
                Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent, window, scale, out, pos0, T);
        check_launch("inkling2_attend_prefill_mma");
        return;
    }
    const bool want_dec_mma = !dec_mma_off && T >= 1 && T <= 8 && D == 128 && n_rel <= 16 &&
                              (gqa == 6 || gqa == 4 || gqa == 8) && ik_device_sm80_ok();
    if (want_dec_mma) {
        const int nw = (T * gqa + 15) / 16;
        const bool use_rel = (R != nullptr && rel_bias != nullptr && n_rel > 0 && n_extent > 0);
        const int dec_kt = dec_kt_override ? dec_kt_override : ((nw >= 3 && use_rel) ? 32 : 16);
        if (gqa == 6)
            dispatch_ik_decode_mma<6>(nw, dec_kt, use_rel, Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel,
                                      n_extent, window, scale, out, partials, chunks, pos0, T, stream, gpos,
                                      non_causal);
        else if (gqa == 4)
            dispatch_ik_decode_mma<4>(nw, dec_kt, use_rel, Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel,
                                      n_extent, window, scale, out, partials, chunks, pos0, T, stream, gpos,
                                      non_causal);
        else
            dispatch_ik_decode_mma<8>(nw, dec_kt, use_rel, Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel,
                                      n_extent, window, scale, out, partials, chunks, pos0, T, stream, gpos,
                                      non_causal);
    } else if (D == 128 && n_rel <= 32 && gqa == 6) {
        const dim3 grid(H_kv, chunks, T);
        inkling2_attend_tile_kernel<6, 128><<<grid, 6 * 32, 0, st(stream)>>>(
            Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent, window, scale, out, partials, chunks, pos0, T, gpos, non_causal);
    } else if (D == 128 && n_rel <= 32 && gqa == 4) {
        const dim3 grid(H_kv, chunks, T);
        inkling2_attend_tile_kernel<4, 128><<<grid, 4 * 32, 0, st(stream)>>>(
            Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent, window, scale, out, partials, chunks, pos0, T, gpos, non_causal);
    } else if (D == 128 && n_rel <= 32 && gqa == 8) {
        const dim3 grid(H_kv, chunks, T);
        inkling2_attend_tile_kernel<8, 128><<<grid, 8 * 32, 0, st(stream)>>>(
            Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, n_rel, n_extent, window, scale, out, partials, chunks, pos0, T, gpos, non_causal);
    } else {
        if (D <= 0 || D > 256) throw std::runtime_error("inkling2_attend_w: head dim D must be in 1..256");
        const dim3 grid(blocks(T * H, 4), chunks);
        inkling2_attend_gen_kernel<<<grid, 128, 0, st(stream)>>>(
            Q, R, sinks, rel_bias, kc, vc, kv_rows, H, H_kv, D, n_rel, n_extent, window, scale, out, partials, chunks, pos0, T, gpos, non_causal);
    }
    check_launch("inkling2_attend_w");
    if (chunks > 1) {
        inkling2_attend_reduce_kernel<<<blocks(T * H, 4), 128, 0, st(stream)>>>(partials, sinks, out, T, H, D, chunks);
        check_launch("inkling2_attend_reduce");
    }
}

void inkling2_attn_gate_mul(float* out, const float* gate, int n, void* stream) {
    if (n <= 0) return;
    attn_gate_mul_kernel<<<blocks(n, 256), 256, 0, st(stream)>>>(out, gate, n);
    check_launch("inkling2_attn_gate_mul");
}

void inkling2_attn_gate_mul_quant(const float* att, const float* gate, void* xq, int n, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) throw std::runtime_error("inkling2_attn_gate_mul_quant: requires n % 32 == 0");
    attn_gate_mul_quant_kernel<<<blocks(n, 256), 256, 0, st(stream)>>>(att, gate, static_cast<IkQ81Block*>(xq), n);
    check_launch("inkling2_attn_gate_mul_quant");
}

bool inkling2_q6k_mma(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 1 || ncols > 8 || n_in <= 0 || n_in % 256 != 0 || n_out <= 0 ||
        (reinterpret_cast<uintptr_t>(w) & 1u) != 0u || !ik_device_sm80_ok())
        return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* xb = static_cast<const uint8_t*>(x_q8_1);
    const int nsb = n_in / 256;
    const unsigned nb = (unsigned) ((n_out + 15) / 16);
    if (n_out > 16384 || nsb < 2) {
        q6k_mma_kernel<1><<<nb, 32, 0, st(stream)>>>(wb, xb, y, n_in, n_out, ncols);
    } else if (nsb >= 6 && nsb % 3 == 0) {
        q6k_mma_kernel<3><<<nb, 96, 0, st(stream)>>>(wb, xb, y, n_in, n_out, ncols);
    } else if (nsb >= 4) {
        q6k_mma_kernel<4><<<nb, 128, 0, st(stream)>>>(wb, xb, y, n_in, n_out, ncols);
    } else {
        q6k_mma_kernel<2><<<nb, 64, 0, st(stream)>>>(wb, xb, y, n_in, n_out, ncols);
    }
    check_launch("inkling2_q6k_mma");
    return true;
}

void inkling2_route(const float* logits, const float* bias, int E, int k, float scale,
                    int32_t* ids, float* weights, int T, void* stream, const float* pen) {
    if (T <= 0) return;
    if (E < 1 || E > 1024 || k < 1 || k > 32 || k > E)
        throw std::runtime_error("inkling2_route: 1 <= k <= 32, k <= E <= 1024");
    const int nb = blocks(T, 4);
    const int epl = (E + 31) / 32;
    if (epl <= 1) sigmoid_route_kernel<1><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, scale, ids, weights, T, pen);
    else if (epl <= 2) sigmoid_route_kernel<2><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, scale, ids, weights, T, pen);
    else if (epl <= 4) sigmoid_route_kernel<4><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, scale, ids, weights, T, pen);
    else if (epl <= 8) sigmoid_route_kernel<8><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, scale, ids, weights, T, pen);
    else if (epl <= 16) sigmoid_route_kernel<16><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, scale, ids, weights, T, pen);
    else sigmoid_route_kernel<32><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, scale, ids, weights, T, pen);
    check_launch("inkling2_route");
}

bool inkling2_route_publish(const float* logits, const float* bias, int E, int k, float scale,
                            int32_t* ids, float* weights, int T, void* stream, const float* pen,
                            const float* x, int n_x, int32_t* m_ids, float* m_x,
                            volatile uint32_t* m_seq, uint32_t* d_cnt,
                            uint8_t* m_strong, float strong_margin) {
    if (E < 1 || E > 1024 || k < 1 || k > 32 || k > E)
        throw std::runtime_error("inkling2_route_publish: 1 <= k <= 32, k <= E <= 1024");
    if (T <= 0 || T > 16) return false;
    const int epl = (E + 31) / 32;
#define IK_RP_ARGS logits, bias, E, k, scale, ids, weights, T, pen, x, n_x, m_ids, m_x, m_seq, d_cnt, m_strong, strong_margin
    if (m_strong != nullptr) {
        if (epl <= 1) sigmoid_route_publish_kernel<1, true><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 2) sigmoid_route_publish_kernel<2, true><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 4) sigmoid_route_publish_kernel<4, true><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 8) sigmoid_route_publish_kernel<8, true><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 16) sigmoid_route_publish_kernel<16, true><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else sigmoid_route_publish_kernel<32, true><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
    } else {
        if (epl <= 1) sigmoid_route_publish_kernel<1, false><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 2) sigmoid_route_publish_kernel<2, false><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 4) sigmoid_route_publish_kernel<4, false><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 8) sigmoid_route_publish_kernel<8, false><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else if (epl <= 16) sigmoid_route_publish_kernel<16, false><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
        else sigmoid_route_publish_kernel<32, false><<<1, 1024, 0, st(stream)>>>(IK_RP_ARGS);
    }
#undef IK_RP_ARGS
    check_launch("inkling2_route_publish");
    return true;
}

void inkling2_strong_mark(const float* logits, const float* bias, int E, int k, int T, float margin,
                          uint8_t* mark, void* stream) {
    if (E < 2 || E > 1024 || k < 1 || k >= 32 || k >= E)
        throw std::runtime_error("inkling2_strong_mark: 1 <= k < 32, k < E <= 1024");
    if (T <= 0) return;
    const int nb = blocks(T, 4);
    if (E <= 512) sigmoid_strong_mark_kernel<16><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, T, margin, mark);
    else sigmoid_strong_mark_kernel<32><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, T, margin, mark);
    check_launch("inkling2_strong_mark");
}

void inkling2_logit_softcap(float* x, int64_t n, float cap, void* stream) {
    if (n <= 0 || cap <= 0.0f) return;
    const int64_t nb = (n + 255) / 256;
    logit_softcap_kernel<<<(unsigned) nb, 256, 0, st(stream)>>>(x, n, cap, 1.0f / cap);
    check_launch("inkling2_logit_softcap");
}

void inkling2_dflare_mix_norm(const float* targets, const float* alpha, const float* w, float* out,
                              int rows, int n_taps, int n, float eps, void* stream) {
    if (rows <= 0 || n <= 0) return;
    if (n_taps < 1 || n_taps > 32) throw std::runtime_error("inkling2_dflare_mix_norm: 1 <= n_taps <= 32");
    dflare_mix_norm_kernel<<<rows, 256, 0, st(stream)>>>(targets, alpha, w, out, n_taps, n, eps);
    check_launch("inkling2_dflare_mix_norm");
}

void inkling2_markov_rnn_inputs(const float* state, const int32_t* prev_tok, const uint16_t* w1_bf16,
                                const float* hidden_i, const float* f_rnn, float* out,
                                int rank, int n, void* stream) {
    const int total = 2 * rank + 2 * n;
    if (total <= 0) return;
    markov_rnn_inputs_kernel<<<blocks(total, 256), 256, 0, st(stream)>>>(state, prev_tok, w1_bf16, hidden_i, f_rnn, out, rank, n);
    check_launch("inkling2_markov_rnn_inputs");
}

void inkling2_markov_rnn_gates(const float* proj, const float* bias, float* state, float* latent,
                               int rank, void* stream) {
    if (rank <= 0) return;
    markov_rnn_gates_kernel<<<blocks(rank, 256), 256, 0, st(stream)>>>(proj, bias, state, latent, rank);
    check_launch("inkling2_markov_rnn_gates");
}

void inkling2_vec_add2(const float* a, const float* b, const float* c, float* out, int n, void* stream) {
    if (n <= 0) return;
    vec_add2_kernel<<<blocks(n, 256), 256, 0, st(stream)>>>(a, b, c, out, n);
    check_launch("inkling2_vec_add2");
}

}  // namespace strata::x
