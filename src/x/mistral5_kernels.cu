// src/x/mistral5_kernels.cu - CUDA kernels for Mistral 5 (NemoChonk Nano & Flash, Arch::mistral5).
// Algorithms follow mistral/Mistral5-NemoChonk-Preview (Apache-2.0; see THIRD_PARTY_NOTICES.md).
#include "strata/x/mistral5_kernels.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::x {
namespace {

inline cudaStream_t st(void* s) { return static_cast<cudaStream_t>(s); }

inline void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5_kernels ") + what + ": " + cudaGetErrorString(e));
}

inline unsigned grid_of(int64_t n, int threads) {
    return (unsigned) std::max<int64_t>(1, (n + threads - 1) / threads);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float silu_f(float x) { return x * sigmoid_f(x); }

__device__ __forceinline__ float softplus_f(float x) {
    return x <= 20.0f ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// OCP FP8 E4M3FN encode/decode (exact RTNE, max 448.0, subnormal step 2^-9, no infinities)
__device__ __forceinline__ uint8_t f32_to_e4m3fn(float x) {
    if (isnan(x)) return 0u;
    const uint8_t sign = signbit(x) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 0.015625f) {   // subnormal (< 2^-6)
        const int m = (int) rintf(ax * 512.0f);
        if (m >= 8) return (uint8_t) (sign | 0x08u);   // rounds up to smallest normal 2^-6
        return (uint8_t) (sign | (uint8_t) (m & 7));
    }
    const uint32_t u = __float_as_uint(ax);
    int exp = (int) ((u >> 23) & 0xFFu) - 127;   // in [-6, 8]
    const float mant = (float) (u & 0x7FFFFFu) * (1.0f / 8388608.0f);   // in [0, 1)
    int m = (int) rintf(mant * 8.0f);
    if (m >= 8) {
        m = 0;
        ++exp;
    }
    int e_bias = exp + 7;
    if (e_bias > 15) { e_bias = 15; m = 6; }
    if (e_bias == 15 && m > 6) m = 6;
    return (uint8_t) (sign | ((uint8_t) e_bias << 3) | (uint8_t) (m & 7));
}

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t c) {
    const uint32_t s = (uint32_t) (c & 0x80u) << 24;
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 0x7u;
    if (e == 0u) {
        const float v = (float) m * (1.0f / 512.0f);
        return s ? -v : v;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue8m0_scale_dev(float amax, float amax_floor) {
    const float a = fmaxf(amax, amax_floor);
    const float s = a * (1.0f / 448.0f);
    const uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// ------------------------------------------------------------------------------------------------ Wide Residual

__global__ void m5_wide_init_kernel(const float* __restrict__ x, float* __restrict__ streams, int T, int n, int S) {
    const int64_t total = (int64_t) T * S * n;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int col = (int) (idx % n);
        const int t = (int) (idx / ((int64_t) S * n));
        streams[idx] = x[(size_t) t * n + col];
    }
}

__global__ void m5_wide_read_rms_kernel(const float* __restrict__ streams, const float* __restrict__ read_logit,
                                        const float* __restrict__ norm_w, float* __restrict__ out,
                                        int n, int S, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sf[8];
    if (tid < S) sf[tid] = sigmoid_f(read_logit[tid]);
    __syncthreads();

    const float* st_t = streams + (size_t) t * S * n;
    float* out_t = out + (size_t) t * n;
    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < S; ++s) mix = fmaf(sf[s], st_t[(size_t) s * n + i], mix);
        out_t[i] = mix;
        sum_sq = fmaf(mix, mix, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float wsum[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) wsum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = lane < (blockDim.x >> 5) ? wsum[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) wsum[0] = rsqrtf(v / (float) n + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    for (int i = tid; i < n; i += blockDim.x) out_t[i] = out_t[i] * inv * norm_w[i];
}

/// m5_wide_read_rms_kernel with each thread's values held in registers (n <= 256 * MAXI, S <= SMAX): every stream value and
/// norm weight loaded up front instead of one element at a time, then the same fmaf chain over s, the same per-thread order
/// of the squares (i = tid + 256 j, ascending j), the same warp and block sums, and (mix * inv) * w as before (the old kernel
/// stored mix and read it back: the same float) - the same bits, without the serial load latency of a one-block launch.
template <int MAXI, int SMAX>
__global__ void __launch_bounds__(256) m5_wide_read_rms_reg_kernel(const float* __restrict__ streams,
                                                                  const float* __restrict__ read_logit,
                                                                  const float* __restrict__ norm_w, float* __restrict__ out,
                                                                  int n, int S, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sf[8];
    if (tid < S) sf[tid] = sigmoid_f(read_logit[tid]);
    const float* st_t = streams + (size_t) t * S * n;
    float* out_t = out + (size_t) t * n;
    float xv[MAXI][SMAX], wv[MAXI];
#pragma unroll
    for (int j = 0; j < MAXI; ++j) {
        const int i = tid + 256 * j;
#pragma unroll
        for (int s = 0; s < SMAX; ++s) xv[j][s] = (i < n && s < S) ? st_t[(size_t) s * n + i] : 0.0f;
        wv[j] = i < n ? norm_w[i] : 0.0f;
    }
    __syncthreads();
    float v[MAXI];
    float sum_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXI; ++j) {
        float mix = 0.0f;
#pragma unroll
        for (int s = 0; s < SMAX; ++s)
            if (s < S) mix = fmaf(sf[s], xv[j][s], mix);
        v[j] = mix;
        if (tid + 256 * j < n) sum_sq = fmaf(mix, mix, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float wsum[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) wsum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float r = lane < (blockDim.x >> 5) ? wsum[lane] : 0.0f;
        r = warp_sum(r);
        if (lane == 0) wsum[0] = rsqrtf(r / (float) n + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
#pragma unroll
    for (int j = 0; j < MAXI; ++j) {
        const int i = tid + 256 * j;
        if (i < n) out_t[i] = v[j] * inv * wv[j];
    }
}

__global__ void m5_wide_write_kernel(float* __restrict__ streams, const float* __restrict__ update,
                                     const float* __restrict__ extra, const float* __restrict__ write_logit,
                                     const float* __restrict__ ret_logit, float max_forget,
                                     int T, int n, int S) {
    const int64_t total = (int64_t) T * n;
    __shared__ float sw[8], sr[8];
    if (threadIdx.x < S) {
        sw[threadIdx.x] = 2.0f * sigmoid_f(write_logit[threadIdx.x]);
        sr[threadIdx.x] = fmaf(-max_forget, sigmoid_f(-ret_logit[threadIdx.x]), 1.0f);
    }
    __syncthreads();
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / n);
        const int col = (int) (idx % n);
        const float u = extra ? (update[idx] + extra[idx]) : update[idx];
        float* base = streams + (size_t) t * S * n + col;
        for (int s = 0; s < S; ++s) {
            base[(size_t) s * n] = fmaf(sw[s], u, sr[s] * base[(size_t) s * n]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ Clamped ReLU^2

__global__ void m5_clamped_relu2_kernel(const float* in, float* out, int64_t n,
                                        float clamp_scale, float inv_clamp) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float x = in[i];
        const float r = x > 0.0f ? (clamp_scale > 0.0f ? (clamp_scale * tanhf(x * inv_clamp)) : x) : 0.0f;
        out[i] = r * r;
    }
}

struct Q81BlockDev {
    half2 ds;
    int8_t qs[32];
};

__global__ void m5_clamped_relu2_quant_masked_kernel(const float* __restrict__ in, Q81BlockDev* __restrict__ out,
                                                     const int32_t* __restrict__ hslot, int n_pairs, int nf,
                                                     float clamp_scale, float inv_clamp) {
    const int pair = blockIdx.y;
    if (pair >= n_pairs || hslot[pair] < 0) return;
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nb = nf >> 5;
    if (blk >= nb) return;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t) pair * nf + blk * 32 + lane;
    const float x = in[idx];
    const float r = x > 0.0f ? (clamp_scale > 0.0f ? (clamp_scale * tanhf(x * inv_clamp)) : x) : 0.0f;
    const float v = r * r;
    const float amax = warp_max(fabsf(v));
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const float s = warp_sum(v);
    Q81BlockDev& dst = out[(size_t) pair * nb + blk];
    dst.qs[lane] = strata::kernels::q8_1_quant(v, d, amax);
    if (lane == 0) dst.ds = strata::kernels::q8_1_ds(d, s);
}

// ------------------------------------------------------------------------------------------------ GDP Linear Attention

__global__ void m5_gdp_conv_silu_kernel(const float* __restrict__ mixed_qkv, const float* __restrict__ conv_w,
                                        float* __restrict__ conv_state, float* __restrict__ conv_snap,
                                        float* __restrict__ out, int C, int K_conv, int T, bool keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = K_conv - 1;   // 3 for K_conv=4
    float w[8];
    const float* wc = conv_w + (size_t) c * K_conv;
    for (int j = 0; j < K_conv; ++j) w[j] = wc[j];

    float st_buf[7];
    float* sc = conv_state + (size_t) c * hist;
    for (int j = 0; j < hist; ++j) st_buf[j] = sc[j];

    for (int t = 0; t < T; ++t) {
        const float x = mixed_qkv[(size_t) t * C + c];
        float acc = 0.0f;
        for (int j = 0; j < hist; ++j) acc = fmaf(w[j], st_buf[j], acc);
        acc = fmaf(w[hist], x, acc);
        out[(size_t) t * C + c] = silu_f(acc);
        for (int j = 0; j < hist - 1; ++j) st_buf[j] = st_buf[j + 1];
        if (hist > 0) st_buf[hist - 1] = x;
        if (keep && conv_snap) {
            float* sn = conv_snap + ((size_t) t * C + c) * hist;
            for (int j = 0; j < hist; ++j) sn[j] = st_buf[j];
        }
    }
    for (int j = 0; j < hist; ++j) sc[j] = st_buf[j];
}

// Each block handles (h, v_tile) with 8 warps = 8 V-rows per block; each 32-lane warp owns 1 V-row of Dk=128 (4 elems/lane).
// All 3 Householder updates + token loop keep S in registers (4 floats/lane).
template <int DK, int WARPS_PER_BLK>
__global__ void m5_gdp_recur_kernel(const float* __restrict__ qkv_conv, const float* __restrict__ decay,
                                    const float* __restrict__ beta_logits, const float* __restrict__ a_log,
                                    const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
                                    float* __restrict__ ssm_snap, float* __restrict__ out,
                                    int H, int Dv, int n_hh, float decay_lb, int T, bool keep) {
    static_assert(DK % 32 == 0, "DK must be a multiple of 32");
    constexpr int E = DK / 32;   // 4 for DK=128
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_idx = blockIdx.x * WARPS_PER_BLK + warp;
    const bool valid_v = (v_idx < Dv);

    const int q_dim = H * DK;
    const int k_dim = H * n_hh * DK;
    const int v_dim = H * n_hh * Dv;
    const int C = q_dim + k_dim + v_dim;
    const float q_scale = rsqrtf((float) DK);
    const float neg_exp_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    // Load S[h, v_idx, :] into registers
    float sreg[E];
    const size_t state_head_off = (size_t) h * Dv * DK;
    if (valid_v) {
        const float* sp = ssm_state + state_head_off + (size_t) v_idx * DK;
#pragma unroll
        for (int e = 0; e < E; ++e) sreg[e] = sp[e * 32 + lane];
    } else {
#pragma unroll
        for (int e = 0; e < E; ++e) sreg[e] = 0.0f;
    }

    // Shared memory for normalized q and k[0..n_hh-1] (max n_hh <= 4 -> 5 * DK floats = 2.5 KiB)
    __shared__ float sq[DK];
    __shared__ float sk[4 * DK];
    __shared__ float s_exp_g;
    __shared__ float s_beta[4];

    for (int t = 0; t < T; ++t) {
        const float* row = qkv_conv + (size_t) t * C;
        const float* q_ptr = row + (size_t) h * DK;
        const float* k_ptr = row + q_dim + (size_t) h * n_hh * DK;
        const float* v_ptr = row + q_dim + k_dim + (size_t) h * n_hh * Dv;

        // Warp 0 normalizes q; warps 1..n_hh normalize k[0..n_hh-1] (convergent across all warps!)
        if (warp == 0) {
            float qv[E];
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                qv[e] = q_ptr[e * 32 + lane];
                ss = fmaf(qv[e], qv[e], ss);
            }
            const float inv = rsqrtf(warp_sum(ss) + 1e-6f) * q_scale;
#pragma unroll
            for (int e = 0; e < E; ++e) sq[e * 32 + lane] = qv[e] * inv;
            if (lane == 0) {
                float g = neg_exp_a * softplus_f(decay[(size_t) t * H + h] + dt_b);
                if (decay_lb < 0.0f && g < decay_lb) g = decay_lb;
                s_exp_g = expf(g);
            }
            if (lane < n_hh) {
                s_beta[lane] = sigmoid_f(beta_logits[((size_t) t * H + h) * n_hh + lane]);
            }
        } else if (warp <= n_hh) {
            const int hh = warp - 1;
            const float* kh = k_ptr + (size_t) hh * DK;
            float kv[E];
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                kv[e] = kh[e * 32 + lane];
                ss = fmaf(kv[e], kv[e], ss);
            }
            const float inv = rsqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
            for (int e = 0; e < E; ++e) sk[hh * DK + e * 32 + lane] = kv[e] * inv;
        }
        __syncthreads();

        // Decay state once before Householder update 0
        const float eg = s_exp_g;
#pragma unroll
        for (int e = 0; e < E; ++e) sreg[e] *= eg;

        // Householder updates hh = 0..n_hh-1
        for (int hh = 0; hh < n_hh; ++hh) {
            float dot = 0.0f;
            float kv[E];
#pragma unroll
            for (int e = 0; e < E; ++e) {
                kv[e] = sk[hh * DK + e * 32 + lane];
                dot = fmaf(sreg[e], kv[e], dot);
            }
            const float v_pred = warp_sum(dot);
            const float vt = valid_v ? v_ptr[(size_t) hh * Dv + v_idx] : 0.0f;
            const float delta = s_beta[hh] * (vt - v_pred);
#pragma unroll
            for (int e = 0; e < E; ++e) sreg[e] = fmaf(delta, kv[e], sreg[e]);
        }

        // Read output o = S @ q
        float odot = 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) odot = fmaf(sreg[e], sq[e * 32 + lane], odot);
        const float o_val = warp_sum(odot);
        if (valid_v && lane == 0) out[((size_t) t * H + h) * Dv + v_idx] = o_val;

        if (keep && ssm_snap && valid_v) {
            float* sn = ssm_snap + ((size_t) t * H * Dv + (size_t) h * Dv + v_idx) * DK;
#pragma unroll
            for (int e = 0; e < E; ++e) sn[e * 32 + lane] = sreg[e];
        }
        __syncthreads();
    }

    if (valid_v) {
        float* sp = ssm_state + state_head_off + (size_t) v_idx * DK;
#pragma unroll
        for (int e = 0; e < E; ++e) sp[e * 32 + lane] = sreg[e];
    }
}

__global__ void m5_gdp_gated_rmsnorm_kernel(const float* o, const float* __restrict__ gate,
                                            const float* __restrict__ o_norm_w, float* out,
                                            int T, int H, int Dv, float eps) {
    const int th = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (th >= T * H) return;
    const int t = th / H;
    const int h = th % H;
    const int lane = threadIdx.x & 31;
    const size_t base = ((size_t) t * H + h) * Dv;
    const float* w = o_norm_w + (size_t) h * Dv;
    float ss = 0.0f;
    for (int d = lane; d < Dv; d += 32) {
        const float u = o[base + d] * silu_f(gate[base + d]);
        out[base + d] = u;
        ss = fmaf(u, u, ss);
    }
    const float inv = rsqrtf(warp_sum(ss) / (float) Dv + eps);
    for (int d = lane; d < Dv; d += 32) out[base + d] = out[base + d] * inv * w[d];
}

// ------------------------------------------------------------------------------------------------ LayerNorm + DSA Indexer

__global__ void m5_layernorm_kernel(const float* x, const float* __restrict__ w,
                                    const float* __restrict__ b, float* out, int D, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xt = x + (size_t) t * D;
    float* ot = out + (size_t) t * D;

    float sm = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) sm += xt[i];
    sm = warp_sum(sm);
    __shared__ float sbuf[8];
    __shared__ float s_mean;
    __shared__ float s_rstd;
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sbuf[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        float v = lane < (blockDim.x >> 5) ? sbuf[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_mean = v / (float) D;
    }
    __syncthreads();
    const float mean = s_mean;

    float sv = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float d = xt[i] - mean;
        sv = fmaf(d, d, sv);
    }
    sv = warp_sum(sv);
    if (lane == 0) sbuf[warp] = sv;
    __syncthreads();
    if (warp == 0) {
        float v = lane < (blockDim.x >> 5) ? sbuf[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_rstd = rsqrtf(v / (float) D + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;
    for (int i = tid; i < D; i += blockDim.x) {
        ot[i] = fmaf((xt[i] - mean) * rstd, w[i], b ? b[i] : 0.0f);
    }
}

__global__ void m5_idx_q_prep_kernel(const float* iq, const float* iw,
                                     float* iq_out, float* iw_out,
                                     int T, int IH, int ID, float w_scale, bool fp8) {
    const int th = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (th >= T * IH) return;
    const int lane = threadIdx.x & 31;
    const float* src = iq + (size_t) th * ID;
    float* dst = iq_out + (size_t) th * ID;

    if (!fp8) {
        for (int d = lane; d < ID; d += 32) dst[d] = src[d];
        if (lane == 0) iw_out[th] = iw[th] * w_scale;
        return;
    }
    float amax = 0.0f;
    for (int d = lane; d < ID; d += 32) amax = fmaxf(amax, fabsf(src[d]));
    amax = warp_max(amax);
    const float sc = ue8m0_scale_dev(amax, 1e-10f);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    for (int d = lane; d < ID; d += 32) dst[d] = e4m3fn_to_f32(f32_to_e4m3fn(src[d] * inv)) * sc;
    if (lane == 0) iw_out[th] = iw[th] * w_scale;
}

__global__ void m5_idx_k_store_kernel(const float* __restrict__ ik, void* __restrict__ cache_q,
                                      float* __restrict__ cache_s, int T, int ID,
                                      int64_t pos0, const int64_t* gpos, bool fp8) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const int64_t p = (gpos ? *gpos : pos0) + t;
    const float* src = ik + (size_t) t * ID;

    if (!fp8) {
        uint16_t* dst = static_cast<uint16_t*>(cache_q) + (size_t) p * ID;
        for (int d = lane; d < ID; d += 32) dst[d] = __half_as_ushort(__float2half(src[d]));
        return;
    }
    float amax = 0.0f;
    for (int d = lane; d < ID; d += 32) amax = fmaxf(amax, fabsf(src[d]));
    amax = warp_max(amax);
    const float sc = ue8m0_scale_dev(amax, 1e-10f);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint8_t* dst = static_cast<uint8_t*>(cache_q) + (size_t) p * ID;
    for (int d = lane; d < ID; d += 32) dst[d] = f32_to_e4m3fn(src[d] * inv);
    if (lane == 0) cache_s[p] = sc;
}

// Compute indexer scores for all visible positions m in [0, pos_t] when pos_t + 1 > topk.
// Grid-stride over warps so captured CUDA graphs stay fast from 1K up to 1M context without empty-block launch overhead.
__global__ void m5_idx_scores_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                     const void* __restrict__ cache_q, const float* __restrict__ cache_s,
                                     float* __restrict__ scores, int T, int IH, int ID, int topk,
                                     int64_t max_ctx, int64_t pos0, const int64_t* gpos, bool fp8) {
    const int t = blockIdx.y;
    const int64_t vis = (gpos ? *gpos : pos0) + t + 1;
    if (vis <= topk) return;
    const int64_t w_per_blk = blockDim.x >> 5;
    const int64_t w_stride = (int64_t) gridDim.x * w_per_blk;
    const int64_t w0 = (int64_t) blockIdx.x * w_per_blk + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    for (int64_t m = w0; m < vis; m += w_stride) {
        float kreg[4];   // ID <= 128
        if (fp8) {
            const uint8_t* kp = static_cast<const uint8_t*>(cache_q) + (size_t) m * ID;
            const float ks = cache_s[m];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = e * 32 + lane;
                kreg[e] = d < ID ? (e4m3fn_to_f32(kp[d]) * ks) : 0.0f;
            }
        } else {
            const uint16_t* kp = static_cast<const uint16_t*>(cache_q) + (size_t) m * ID;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = e * 32 + lane;
                kreg[e] = d < ID ? __half2float(__ushort_as_half(kp[d])) : 0.0f;
            }
        }

        float total = 0.0f;
        for (int h = 0; h < IH; ++h) {
            const float* qh = iq + ((size_t) t * IH + h) * ID;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = e * 32 + lane;
                if (d < ID) dot = fmaf(qh[d], kreg[e], dot);
            }
            dot = warp_sum(dot);
            if (lane == 0 && dot > 0.0f) total = fmaf(iw[(size_t) t * IH + h], dot, total);
        }
        if (lane == 0) scores[(size_t) t * max_ctx + m] = total;
    }
}

/// moex: m5_idx_scores_kernel for IHT heads known at compile time - the row's queries held in registers (loaded once, not
/// per position) and the heads' four multiply-adds and butterfly sums interleaved; per head the same fmaf chain over e, the
/// same xor butterfly, and on lane 0 the same relu-gated fmaf over the heads in ascending order: the same bits.
template <int IHT>
__global__ void m5_idx_scores_u_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                       const void* __restrict__ cache_q, const float* __restrict__ cache_s,
                                       float* __restrict__ scores, int T, int ID, int topk,
                                       int64_t max_ctx, int64_t pos0, const int64_t* gpos, bool fp8) {
    const int t = blockIdx.y;
    const int64_t vis = (gpos ? *gpos : pos0) + t + 1;
    if (vis <= topk) return;
    const int64_t w_per_blk = blockDim.x >> 5;
    const int64_t w_stride = (int64_t) gridDim.x * w_per_blk;
    const int64_t w0 = (int64_t) blockIdx.x * w_per_blk + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    float qreg[IHT][4], wv[IHT];
#pragma unroll
    for (int h = 0; h < IHT; ++h) {
        const float* qh = iq + ((size_t) t * IHT + h) * ID;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = e * 32 + lane;
            qreg[h][e] = d < ID ? qh[d] : 0.0f;
        }
        wv[h] = iw[(size_t) t * IHT + h];
    }
    for (int64_t m = w0; m < vis; m += w_stride) {
        float kreg[4];
        if (fp8) {
            const uint8_t* kp = static_cast<const uint8_t*>(cache_q) + (size_t) m * ID;
            const float ks = cache_s[m];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = e * 32 + lane;
                kreg[e] = d < ID ? (e4m3fn_to_f32(kp[d]) * ks) : 0.0f;
            }
        } else {
            const uint16_t* kp = static_cast<const uint16_t*>(cache_q) + (size_t) m * ID;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = e * 32 + lane;
                kreg[e] = d < ID ? __half2float(__ushort_as_half(kp[d])) : 0.0f;
            }
        }
        float dot[IHT];
#pragma unroll
        for (int h = 0; h < IHT; ++h) {
            float a = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (e * 32 + lane < ID) a = fmaf(qreg[h][e], kreg[e], a);
            dot[h] = a;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int h = 0; h < IHT; ++h) dot[h] += __shfl_xor_sync(0xFFFFFFFFu, dot[h], off);
        if (lane == 0) {
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < IHT; ++h)
                if (dot[h] > 0.0f) total = fmaf(wv[h], dot[h], total);
            scores[(size_t) t * max_ctx + m] = total;
        }
    }
}

/// moex: the indexer's scores for 4 heads x 128 FP8 dims with a group of 4 lanes on kM5KgKeys positions at a time instead of
/// a warp on one, the rows of a call (up to kM5KgRows: a prompt block) sharing each key's loads and conversions. Lane j of a
/// group holds the dims e * 32 + j + 4 i (slice e = 0..3, i = 0..7), the dims lane l = j + 4 i of the 32-lane kernels holds,
/// so each of its eight fmaf chains over e is that lane's chain; the butterfly's xor 16 / 8 / 4 steps pair l with
/// l ^ 16 / 8 / 4 - i with i ^ 4 / 2 / 1, inside the thread - and its xor 2 / 1 steps are shuffles inside the group; then
/// lane 0's relu-gated fmaf over the heads in ascending order: every score the same bits as m5_idx_scores_u_kernel<4>
/// (STRATA_M5_IDX_SCORES_KG=0: that kernel). FP8 keys only, converted to e4m3fn_to_f32's values.
constexpr int kM5KgRows = 32;
constexpr int kM5KgKeys = 2;   // positions a group holds at a time: each query read from shared memory serves both

/// e4m3fn_to_f32's value for every code (c in 0..255) in a few operations: the 7 magnitude bits placed as an FP32 pattern
/// with the exponent field e - 127 are 2^(e-127) (1 + m / 8) for e > 0 and the denormal m 2^-149 for e = 0; times 2^120
/// (exact: a power of two, normal results) that is the E4M3 magnitude 2^(e-7) (1 + m / 8), resp. m 2^-9. Then the sign
/// bit (-0 for code 0x80, as e4m3fn_to_f32), and code 0x7F / 0xFF (NaN) gives +0 as there. Needs denormals kept (no
/// flush-to-zero: this library builds without fast math); the parity tool checks every code through the kernel.
__device__ __forceinline__ float e4m3fn_to_f32_mm(uint32_t c) {
    const uint32_t em = c & 0x7Fu;
    const float mag = __uint_as_float(em << 20) * 0x1p120f;
    const float v = __uint_as_float(__float_as_uint(mag) | ((c & 0x80u) << 24));
    return em == 0x7Fu ? 0.0f : v;
}

template <int NT>
__global__ void __launch_bounds__(NT) m5_idx_scores_kg_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                                              const uint8_t* __restrict__ cache_q,
                                                              const float* __restrict__ cache_s,
                                                              float* __restrict__ scores, int T, int topk,
                                                              int64_t max_ctx, int64_t pos0, const int64_t* gpos) {
    extern __shared__ float4 m5_kg_smem[];   // [T][4 heads][8 i][4 j]: slices 0..3 at dim l = j + 4 i (a group's 4 lanes read 64
                                             // consecutive bytes: no bank conflict); then the weights [T][4]
    float* ws = reinterpret_cast<float*>(m5_kg_smem + (size_t) T * 128);
    for (int idx = threadIdx.x; idx < T * 512; idx += NT) {
        const int th = idx >> 7, d = idx & 127, e = d >> 5, l = d & 31;
        reinterpret_cast<float*>(m5_kg_smem)[((size_t) th * 32 + (l >> 2) * 4 + (l & 3)) * 4 + e] = iq[(size_t) th * 128 + d];
    }
    for (int idx = threadIdx.x; idx < T * 4; idx += NT) ws[idx] = iw[idx];
    __syncthreads();
    const int64_t base = gpos ? *gpos : pos0;
    const int64_t end = base + T;   // the positions the last row sees
    const int lane = threadIdx.x & 31, j = lane & 3;
    const unsigned gmask = 0xFu << (lane & ~3);
    const int64_t step = (((int64_t) gridDim.x * NT) >> 2) * kM5KgKeys;
    for (int64_t m0 = (((int64_t) blockIdx.x * NT + threadIdx.x) >> 2) * kM5KgKeys; m0 < end; m0 += step) {
        float kf[kM5KgKeys][4][8];
#pragma unroll
        for (int kp = 0; kp < kM5KgKeys; ++kp) {
            const int64_t mk = m0 + kp < end ? m0 + kp : end - 1;   // (a position past the end: loaded, never stored)
            const uint4* kq = reinterpret_cast<const uint4*>(cache_q + (size_t) mk * 128);
            const float ks = cache_s[mk];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint4 w0 = kq[2 * e], w1 = kq[2 * e + 1];
                const uint32_t wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) kf[kp][e][i] = e4m3fn_to_f32_mm((wd[i] >> (8 * j)) & 0xFFu) * ks;
            }
        }
        for (int t = 0; t < T; ++t) {
            const int64_t vis = base + t + 1;
            if (vis <= topk || m0 >= vis) continue;   // the 32-lane kernels write no scores for a row with vis <= topk
            float dot[kM5KgKeys][4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4* qp = m5_kg_smem + (size_t) (t * 4 + h) * 32 + j;
                float a[kM5KgKeys][8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 q = qp[i * 4];
#pragma unroll
                    for (int kp = 0; kp < kM5KgKeys; ++kp) {
                        float acc = fmaf(q.x, kf[kp][0][i], 0.0f);
                        acc = fmaf(q.y, kf[kp][1][i], acc);
                        acc = fmaf(q.z, kf[kp][2][i], acc);
                        acc = fmaf(q.w, kf[kp][3][i], acc);
                        a[kp][i] = acc;
                    }
                }
#pragma unroll
                for (int kp = 0; kp < kM5KgKeys; ++kp) {
                    const float b0 = a[kp][0] + a[kp][4], b1 = a[kp][1] + a[kp][5], b2 = a[kp][2] + a[kp][6],
                                b3 = a[kp][3] + a[kp][7];                                                 // xor 16
                    const float c0 = b0 + b2, c1 = b1 + b3;                                              // xor 8
                    float sum = c0 + c1;                                                                 // xor 4
                    sum += __shfl_xor_sync(gmask, sum, 2);
                    sum += __shfl_xor_sync(gmask, sum, 1);
                    dot[kp][h] = sum;
                }
            }
            if (j == 0) {
#pragma unroll
                for (int kp = 0; kp < kM5KgKeys; ++kp) {
                    if (m0 + kp >= vis) break;
                    float total = 0.0f;
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                        if (dot[kp][h] > 0.0f) total = fmaf(ws[t * 4 + h], dot[kp][h], total);
                    scores[(size_t) t * max_ctx + m0 + kp] = total;
                }
            }
        }
    }
}

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define STRATA_M5_MMA 1
#else
#define STRATA_M5_MMA 0
#endif

__device__ __forceinline__ void m5_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if STRATA_M5_MMA
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void m5_ldsm_x4(uint32_t* r, const void* p) {
#if STRATA_M5_MMA
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#endif
}

__device__ __forceinline__ void m5_cp16(void* smem, const void* gmem, bool valid) {
#if STRATA_M5_MMA
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}

__device__ __forceinline__ void m5_cp_commit() {
#if STRATA_M5_MMA
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void m5_cp_wait() {
#if STRATA_M5_MMA
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ uint32_t m5_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

constexpr int kM5MmaToks = 8;        ///< prompt tokens per CTA (8 x 4 heads = 32 M-rows = 2 m-tiles)
constexpr int kM5MmaRows = 32;       ///< M-rows per CTA
constexpr int kM5MmaKeys = 64;       ///< K-rows per tile (4 warps x 16 keys = 2 n-tiles/warp)
constexpr int kM5MmaStride = 136;    ///< halves per staged key row (128 + 8 pad for bank-conflict-free ldmatrix.x4)

/// Opt-in (STRATA_M5_IDX_MMA=1): FP16 tensor-core DSA indexer for 4 heads x 128 FP8 dims on prompt blocks (sm_80+), the
/// scheme of dsv4_kernels.cu's lid_scores_mma_kernel.  NOT the default kernel's bits: the tensor cores sum in another order
/// and the epilogue differs, so the selected blocks - and the output - can change.
/// Both iq (per-row power-of-2 normalized into FP16 normal range) and ik_cache_q (unscaled E4M3FN in [-448, 448]) are
/// represented in FP16 with zero input rounding; mma.m16n8k16 accumulates in FP32 and scales post-ReLU by q_sc * k_sc > 0.
/// The 4 heads of each (token, key) sit at lanes (lane, lane^4, lane^8, lane^12), so the 4-head sum runs in registers.
__global__ void __launch_bounds__(128)
m5_idx_scores_mma_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                         const uint8_t* __restrict__ cache_q, const float* __restrict__ cache_s,
                         float* __restrict__ scores, int T, int topk, int64_t max_ctx, int64_t pos0) {
#if STRATA_M5_MMA
    const int t0 = (int) blockIdx.x * kM5MmaToks;
    if (t0 >= T) return;
    const int t_last = (t0 + kM5MmaToks < T ? t0 + kM5MmaToks : T) - 1;
    const int64_t max_vis = pos0 + t_last + 1;
    if (max_vis <= topk) return;
    const int n_tiles = (int) ((max_vis + kM5MmaKeys - 1) / kM5MmaKeys);
    if ((int) blockIdx.y >= n_tiles) return;

    __shared__ __align__(16) uint8_t pk[2][kM5MmaKeys][128];
    __shared__ __align__(16) __half ksh[kM5MmaKeys][kM5MmaStride];
    __shared__ float ksc[2][kM5MmaKeys];
    __shared__ float qsc[kM5MmaRows];
    __shared__ float qinv[kM5MmaRows];
    __shared__ float wsh[kM5MmaRows];

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // 1. Per-(token, head) exact power-of-2 scale so iq * qinv fits FP16 normal range [2^-9, 512) with zero rounding.
    for (int row = warp; row < kM5MmaRows; row += 4) {
        const int t = t0 + (row >> 2);
        const int h = row & 3;
        float amax = 0.0f;
        if (t < T) {
            const float* qp = iq + ((size_t) t * 4 + h) * 128;
#pragma unroll
            for (int e = 0; e < 4; ++e) amax = fmaxf(amax, fabsf(qp[e * 32 + lane]));
            amax = warp_max(amax);
        }
        if (lane == 0) {
            if (t < T && amax > 0.0f) {
                const int exp_raw = (int) ((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
                int s_exp = exp_raw - 8;
                if (s_exp < -126) s_exp = -126;
                if (s_exp > 126) s_exp = 126;
                qsc[row] = __uint_as_float((uint32_t) (s_exp + 127) << 23);
                qinv[row] = __uint_as_float((uint32_t) (127 - s_exp) << 23);
                wsh[row] = iw[(size_t) t * 4 + h];
            } else {
                qsc[row] = 0.0f;
                qinv[row] = 0.0f;
                wsh[row] = 0.0f;
            }
        }
    }
    __syncthreads();

    auto stage = [&](int tile, int b) {
        const int64_t m0 = (int64_t) tile * kM5MmaKeys;
#pragma unroll
        for (int e = tid; e < kM5MmaKeys * 8; e += 128) {
            const int r = e >> 3, c16 = e & 7;
            const int64_t mk = m0 + r;
            const bool valid = mk < max_vis;
            m5_cp16(&pk[b][r][c16 * 16], cache_q + (size_t) (valid ? mk : 0) * 128 + c16 * 16, valid);
        }
        m5_cp_commit();
        if (tid < kM5MmaKeys) {
            const int64_t mk = m0 + tid;
            ksc[b][tid] = mk < max_vis ? cache_s[mk] : 0.0f;
        }
    };

    stage((int) blockIdx.y, 0);

    // 2. Load scaled A fragments (32 rows x 128 dims -> 2 m-tiles x 8 k-steps x 4 uint32) into registers once per CTA.
    uint32_t af[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = 16 * mt + gid + (r & 1) * 8;
                const int col = kk * 16 + 2 * tig + (r >> 1) * 8;
                const int t = t0 + (row >> 2);
                const float inv = qinv[row];
                if (t < T && inv > 0.0f) {
                    const float2 x = *reinterpret_cast<const float2*>(iq + ((size_t) t * 4 + (row & 3)) * 128 + col);
                    af[mt][kk][r] = m5_pack_h2(x.x * inv, x.y * inv);
                } else {
                    af[mt][kk][r] = 0u;
                }
            }

    const int key0 = 16 * warp;
    int b = 0;
    for (int tile = (int) blockIdx.y; tile < n_tiles; tile += (int) gridDim.y, b ^= 1) {
        m5_cp_wait<0>();
        __syncthreads();
        // Unpack staged FP8 keys pk[b][64][128] -> FP16 ksh[64][136] losslessly.
#pragma unroll
        for (int e = tid; e < kM5MmaKeys * 16; e += 128) {
            const int r = e >> 4, c8 = e & 15;
            const uint2 q2 = *reinterpret_cast<const uint2*>(&pk[b][r][c8 * 8]);
            const uint32_t h0 = m5_pack_h2(e4m3fn_to_f32_mm(q2.x & 0xFFu), e4m3fn_to_f32_mm((q2.x >> 8) & 0xFFu));
            const uint32_t h1 = m5_pack_h2(e4m3fn_to_f32_mm((q2.x >> 16) & 0xFFu), e4m3fn_to_f32_mm(q2.x >> 24));
            const uint32_t h2 = m5_pack_h2(e4m3fn_to_f32_mm(q2.y & 0xFFu), e4m3fn_to_f32_mm((q2.y >> 8) & 0xFFu));
            const uint32_t h3 = m5_pack_h2(e4m3fn_to_f32_mm((q2.y >> 16) & 0xFFu), e4m3fn_to_f32_mm(q2.y >> 24));
            *reinterpret_cast<uint4*>(&ksh[r][c8 * 8]) = make_uint4(h0, h1, h2, h3);
        }
        if (tile + (int) gridDim.y < n_tiles) stage(tile + (int) gridDim.y, b ^ 1);
        __syncthreads();

        float acc[2][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t bf[4];
            m5_ldsm_x4(bf, &ksh[key0 + (lane & 7) + 8 * (lane >> 4)][kk * 16 + 8 * ((lane >> 3) & 1)]);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) m5_mma16816(acc[mt][nt], af[mt][kk], &bf[2 * nt]);
        }

        const int64_t m0 = (int64_t) tile * kM5MmaKeys;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = 16 * mt + gid + (q >> 1) * 8;
                    const int rr = key0 + 8 * nt + 2 * tig + (q & 1);
                    const float ks = ksc[b][rr];
                    const float d = acc[mt][nt][q] > 0.0f ? ((acc[mt][nt][q] * qsc[row]) * ks) : 0.0f;
                    const float t0v = d > 0.0f ? __fmul_rn(wsh[row], d) : 0.0f;
                    const float t1v = __shfl_xor_sync(0xFFFFFFFFu, t0v, 4);
                    const float t2v = __shfl_xor_sync(0xFFFFFFFFu, t0v, 8);
                    const float t3v = __shfl_xor_sync(0xFFFFFFFFu, t1v, 8);
                    if ((gid & 3) == 0) {
                        const int t = t0 + (row >> 2);
                        const int64_t mk = m0 + rr;
                        const int64_t vis = pos0 + t + 1;
                        if (t < T && vis > topk && mk < vis) scores[(size_t) t * max_ctx + mk] = ((t0v + t1v) + t2v) + t3v;
                    }
                }
            }
        __syncthreads();
    }
    m5_cp_wait<0>();
#else
    (void) iq; (void) iw; (void) cache_q; (void) cache_s; (void) scores; (void) T; (void) topk; (void) max_ctx; (void) pos0;
    __trap();
#endif
}

namespace {
int m5_sm_count() {
    static std::atomic<int> counts[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 68;
    int c = counts[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        if (cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || c <= 0) c = 68;
        counts[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

bool m5_mma_ready() {
#if defined(__HIPCC__)
    return false;
#else
    static std::atomic<int> ok[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int st_v = ok[dev].load(std::memory_order_relaxed);
    if (st_v == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 8 &&
                          cudaFuncGetAttributes(&fa, m5_idx_scores_mma_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 80 && fa.binaryVersion >= 80;
        if (!good) (void) cudaGetLastError();
        st_v = good ? 1 : 2;
        ok[dev].store(st_v, std::memory_order_relaxed);
    }
    return st_v == 1;
#endif
}

bool m5_mma_launch(const float* iq, const float* iw, const void* ik_cache_q, const float* ik_cache_s, float* scores_buf,
                   int T, int topk, int64_t max_ctx, int64_t span, int64_t pos0, cudaStream_t s) {
    if (!m5_mma_ready()) return false;
    const int n_tb = (T + kM5MmaToks - 1) / kM5MmaToks;
    const int n_tiles = (int) std::max<int64_t>(1, (span + kM5MmaKeys - 1) / kM5MmaKeys);
    const int target_ctas = 2 * m5_sm_count();
    const int gy = std::min(n_tiles, std::max(1, (target_ctas + n_tb - 1) / n_tb));
    const dim3 grid((unsigned) n_tb, (unsigned) gy);
    m5_idx_scores_mma_kernel<<<grid, 128, 0, s>>>(iq, iw, static_cast<const uint8_t*>(ik_cache_q), ik_cache_s,
                                                  scores_buf, T, topk, max_ctx, pos0);
    return true;
}

// the kg kernel at T rows: dynamic shared memory T x 2,064 bytes (past 48 KB the attribute, once a device)
bool m5_kg_launch(const float* iq, const float* iw, const void* ik_cache_q, const float* ik_cache_s, float* scores_buf,
                  int T, int topk, int64_t max_ctx, int64_t span, int64_t pos0, const int64_t* gpos, cudaStream_t s) {
    const size_t smem = (size_t) T * (128 * sizeof(float4) + 4 * sizeof(float));
    const bool wide = T > 8;   // prompt blocks: the queries fill a block's shared memory, so more threads share them
    if (smem > 48 * 1024) {
        static std::atomic<uint32_t> done{0};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return false;
        if (!(done.load() & (1u << dev))) {
            if (cudaFuncSetAttribute(m5_idx_scores_kg_kernel<512>, cudaFuncAttributeMaxDynamicSharedMemorySize, kM5KgRows * 2064) !=
                cudaSuccess) {
                (void) cudaGetLastError();   // (not sticky: the caller falls back to the 32-lane kernel)
                return false;
            }
            done.fetch_or(1u << dev);
        }
    }
    const int nt = wide ? 512 : 256;
    const int per_sm = (int) std::max<size_t>(1, std::min<size_t>(wide ? 1 : 2, (96 * 1024) / std::max<size_t>(smem, 1)));
    const int64_t per_block = (int64_t) (nt / 4) * kM5KgKeys;
    const int64_t want = std::max<int64_t>(1, (span + per_block - 1) / per_block);
    const unsigned grid = (unsigned) std::min<int64_t>((int64_t) per_sm * m5_sm_count(), want);
    if (wide)
        m5_idx_scores_kg_kernel<512><<<grid, 512, smem, s>>>(iq, iw, static_cast<const uint8_t*>(ik_cache_q), ik_cache_s,
                                                            scores_buf, T, topk, max_ctx, pos0, gpos);
    else
        m5_idx_scores_kg_kernel<256><<<grid, 256, smem, s>>>(iq, iw, static_cast<const uint8_t*>(ik_cache_q), ik_cache_s,
                                                            scores_buf, T, topk, max_ctx, pos0, gpos);
    return true;
}
}  // namespace

// Fast radix-threshold top-k selection per token t (1 block of 256 threads per token).
// When vis <= topk, directly emits 0..vis-1. Otherwise finds the exact k-th score via 32-bit float order-preserving
// radix histogram (4 passes of 8-bit radix in shared memory) and gathers top-k positions cleanly.
__device__ __forceinline__ uint32_t float_to_sortable_desc(float f) {
    if (f == 0.0f) f = 0.0f;   // normalize -0.0f to +0.0f for symmetric lowest-index tie-breaking
    uint32_t u = __float_as_uint(isnan(f) ? -INFINITY : f);
    // Ascending order-preserving: flip sign bit if positive, flip all bits if negative
    uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ~asc;   // descending: smallest key = largest float
}

/// moex: m5_idx_select_kernel's selection - the keys strictly below the topk-th key, then its ties lowest position first: the
/// same set - emitted in ascending position order. The old kernel's first emission pass placed positions by shared atomics,
/// an order that varied run to run, and the sparse attention sums its keys in that order (long contexts were not
/// reproducible); its histograms took one shared atomic per thread, which serialise when the scores share their top bits.
/// Here: 1,024 threads, 16-byte loads, three radix passes of 11 / 11 / 10 bits whose increments are warp-aggregated (one
/// atomic per distinct digit in a warp), then per-warp contiguous ranges: a count pass, one block scan, an emission pass.
/// The scores row must be 16-byte aligned with max_ctx % 128 == 0 (the launcher checks; else the old kernel runs).
__device__ __forceinline__ void m5_sel_bin_find(const uint32_t* hist, int nb, int rem, int shift, uint32_t* s_prefix,
                                                int* s_rem, uint32_t* wsum) {
    // the first bin at which the cumulative count reaches rem: bins in ascending key order (= descending score)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int per = nb / 1024;   // 2 or 1
    const int b0 = tid * per;
    const uint32_t c0 = hist[b0], c1 = per == 2 ? hist[b0 + 1] : 0u;
    uint32_t inc = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += v;
        }
        wsum[lane] = w;   // inclusive over warps
    }
    __syncthreads();
    const uint32_t ex = (warp ? wsum[warp - 1] : 0u) + inc - (c0 + c1);   // the count before bin b0
    const uint32_t r = (uint32_t) rem;
    if (ex < r && r <= ex + c0) {
        *s_prefix |= (uint32_t) b0 << shift;
        *s_rem = (int) (r - ex);
    } else if (per == 2 && ex + c0 < r && r <= ex + c0 + c1) {
        *s_prefix |= (uint32_t) (b0 + 1) << shift;
        *s_rem = (int) (r - ex - c0);
    }
}

__device__ __forceinline__ void m5_sel_det_row(const float* __restrict__ sc, int32_t* __restrict__ out,
                                               int32_t* __restrict__ cnt, int64_t vis, int topk) {
    constexpr int NT = 1024, NW = NT / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (vis <= topk) {
        for (int i = tid; i < (int) vis; i += NT) out[i] = i;
        if (tid == 0) *cnt = (int32_t) vis;
        return;
    }
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t wsum[NW];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = topk;
    }
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int bits = pass == 2 ? 10 : 11, shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0), nb = 1 << bits;
        const uint32_t hi_mask = pass == 0 ? 0u : (~0u << (shift + bits));
        for (int b = tid; b < 2048; b += NT) hist[b] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        // every thread runs the same number of steps (full-warp ballots): 2 x float4 a step
        for (int64_t m0 = 0; m0 < vis; m0 += (int64_t) NT * 8) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int64_t mb = m0 + (int64_t) h * NT * 4 + (int64_t) tid * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (mb < vis) v = *reinterpret_cast<const float4*>(sc + mb);
                const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bool in = false;
                    uint32_t d = 0u;
                    if (mb + j < vis) {
                        const uint32_t k = float_to_sortable_desc(vv[j]);
                        in = (k & hi_mask) == pref;
                        d = (k >> shift) & (uint32_t) (nb - 1);
                    }
                    const unsigned act = __ballot_sync(0xffffffffu, in);
                    if (in) {
                        const unsigned peers = __match_any_sync(act, d);
                        if (lane == __ffs(peers) - 1) atomicAdd(&hist[d], (uint32_t) __popc(peers));
                    }
                }
            }
        }
        __syncthreads();
        m5_sel_bin_find(hist, nb, s_rem, shift, &s_prefix, &s_rem, wsum);
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const int need_ties = s_rem;   // the ties of the topk-th key to take (>= 1)
    // per-warp contiguous ranges (ascending by warp), 128 positions a warp step (a float4 a lane, lane-major order)
    const int64_t span = (vis + NW - 1) / NW;
    const int64_t r0 = (int64_t) warp * ((span + 127) / 128 * 128);
    const int64_t r1 = r0 + (span + 127) / 128 * 128 < vis ? r0 + (span + 127) / 128 * 128 : vis;
    uint32_t n_less = 0u, n_tie = 0u;
    for (int64_t c = r0; c < r1; c += 128) {
        const int64_t mb = c + lane * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (mb < r1) v = *reinterpret_cast<const float4*>(sc + mb);
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (mb + j < r1) {
                const uint32_t k = float_to_sortable_desc(vv[j]);
                n_less += k < thresh;
                n_tie += k == thresh;
            }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        n_less += __shfl_xor_sync(0xffffffffu, n_less, o);
        n_tie += __shfl_xor_sync(0xffffffffu, n_tie, o);
    }
    __shared__ uint32_t w_less[NW], w_tie[NW], w_tie_base[NW], w_out_base[NW];
    if (lane == 0) {
        w_less[warp] = n_less;
        w_tie[warp] = n_tie;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tb = 0u, ob = 0u;
        for (int w = 0; w < NW; ++w) {
            w_tie_base[w] = tb;
            w_out_base[w] = ob;
            const uint32_t take_t = tb >= (uint32_t) need_ties ? 0u : min(w_tie[w], (uint32_t) need_ties - tb);
            tb += w_tie[w];
            ob += w_less[w] + take_t;
        }
    }
    __syncthreads();
    uint32_t tie_seen = w_tie_base[warp], out_at = w_out_base[warp];
    for (int64_t c = r0; c < r1; c += 128) {
        const int64_t mb = c + lane * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (mb < r1) v = *reinterpret_cast<const float4*>(sc + mb);
        const float vv[4] = {v.x, v.y, v.z, v.w};
        uint32_t kl[4];
        int nt_l = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            kl[j] = mb + j < r1 ? float_to_sortable_desc(vv[j]) : 0xFFFFFFFFu;
            nt_l += kl[j] == thresh && mb + j < r1;
        }
        // this lane's ties before it in the step (lane-major: lanes below, then j below)
        int tie_ex = nt_l;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, tie_ex, o);
            if (lane >= o) tie_ex += u;
        }
        tie_ex -= nt_l;
        int take_l = 0;
        bool take[4];
        int ti = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool valid = mb + j < r1;
            const bool is_tie = valid && kl[j] == thresh;
            take[j] = valid && (kl[j] < thresh || (is_tie && tie_seen + (uint32_t) (tie_ex + ti) < (uint32_t) need_ties));
            ti += is_tie;
            take_l += take[j];
        }
        int out_ex = take_l;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, out_ex, o);
            if (lane >= o) out_ex += u;
        }
        const int step_take = __shfl_sync(0xffffffffu, out_ex, 31), step_tie = __shfl_sync(0xffffffffu, tie_ex + nt_l, 31);
        out_ex -= take_l;
        int w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (take[j]) out[out_at + (uint32_t) (out_ex + w++)] = (int32_t) (mb + j);
        out_at += (uint32_t) step_take;
        tie_seen += (uint32_t) step_tie;
    }
    if (tid == 0) *cnt = topk;
}

__global__ void __launch_bounds__(1024) m5_idx_select_det_kernel(const float* __restrict__ scores, int32_t* __restrict__ sel,
                                                                 int32_t* __restrict__ sel_cnt, int T, int topk,
                                                                 int64_t max_ctx, int64_t pos0, const int64_t* gpos) {
    const int t = blockIdx.x;
    m5_sel_det_row(scores + (size_t) t * max_ctx, sel + (size_t) t * topk, sel_cnt + t, (gpos ? *gpos : pos0) + t + 1, topk);
}

/// moex: m5_idx_select_det_kernel's selection with a row spread over C blocks (positions past kSelMcMin; shorter rows: the
/// single-block function in the first pass's block 0). Three radix passes as there - each block counts its slice into
/// shared memory with the same warp-aggregated atomics and adds the counts into the row's histogram, the last block to
/// finish picks the bin with m5_sel_bin_find (integer sums: the same histogram, the same prefix) - then a count pass whose
/// last block lays the slices' bases out in ascending order (the single-block kernel's per-warp rule over slices), and an
/// emission pass in which each block emits its slice as that kernel emits its warps' ranges: the same positions in the same
/// order. Workspace a row: three histograms, the passes' results and counters, the slices' counts and bases - every call
/// leaves the histograms and counters zeroed (zeroed once at allocation). STRATA_M5_SELECT_MC=0: the single-block kernel.
constexpr int64_t kSelMcMin = 32768;
constexpr int kSelMcMaxC = 128;
constexpr int kSelMcRows = 32;
constexpr int kSelWsWords = 3 * 2048 + 16 + 4 * kSelMcMaxC;   // histograms, state (results 0..5, counters 6..9), slices

__device__ __forceinline__ void m5_sel_slice(int64_t vis, int C, int x, int64_t* lo, int64_t* hi) {
    const int64_t per = ((vis + C - 1) / C + 1023) / 1024 * 1024;   // a multiple of 1,024 positions: aligned float4 loads
    *lo = min(vis, (int64_t) x * per);
    *hi = min(vis, *lo + per);
}

__global__ void __launch_bounds__(1024) m5_sel_mc_hist_kernel(const float* __restrict__ scores, int32_t* __restrict__ sel,
                                                              int32_t* __restrict__ sel_cnt, uint32_t* __restrict__ ws,
                                                              int topk, int64_t max_ctx, int64_t pos0, const int64_t* gpos,
                                                              int pass) {
    const int t = blockIdx.y, x = blockIdx.x, C = gridDim.x, tid = threadIdx.x, lane = tid & 31;
    const int64_t vis = (gpos ? *gpos : pos0) + t + 1;
    if (vis <= kSelMcMin) {
        if (pass == 0 && x == 0) m5_sel_det_row(scores + (size_t) t * max_ctx, sel + (size_t) t * topk, sel_cnt + t, vis, topk);
        return;
    }
    uint32_t* gh = ws + (size_t) t * kSelWsWords + (size_t) pass * 2048;
    uint32_t* st = ws + (size_t) t * kSelWsWords + 3 * 2048;
    const int bits = pass == 2 ? 10 : 11, shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0), nb = 1 << bits;
    const uint32_t hi_mask = pass == 0 ? 0u : (~0u << (shift + bits));
    const uint32_t pref = pass == 0 ? 0u : __ldcg(st + 2 * (pass - 1));
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ bool s_last;
    for (int b = tid; b < 2048; b += 1024) hist[b] = 0u;
    __syncthreads();
    int64_t lo, hi;
    m5_sel_slice(vis, C, x, &lo, &hi);
    const float* sc = scores + (size_t) t * max_ctx;
    for (int64_t m0 = lo; m0 < hi; m0 += (int64_t) 1024 * 8) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int64_t mb = m0 + (int64_t) h * 1024 * 4 + (int64_t) tid * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (mb < hi) v = *reinterpret_cast<const float4*>(sc + mb);
            const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                bool in = false;
                uint32_t d = 0u;
                if (mb + j < hi) {
                    const uint32_t k = float_to_sortable_desc(vv[j]);
                    in = (k & hi_mask) == pref;
                    d = (k >> shift) & (uint32_t) (nb - 1);
                }
                const unsigned act = __ballot_sync(0xffffffffu, in);
                if (in) {
                    const unsigned peers = __match_any_sync(act, d);
                    if (lane == __ffs(peers) - 1) atomicAdd(&hist[d], (uint32_t) __popc(peers));
                }
            }
        }
    }
    __syncthreads();
    for (int b = tid; b < nb; b += 1024)
        if (hist[b]) atomicAdd(gh + b, hist[b]);
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(st + 6 + pass, 1u) == (uint32_t) (C - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int b = tid; b < 2048; b += 1024) {
        hist[b] = b < nb ? __ldcg(gh + b) : 0u;
        if (b < nb) gh[b] = 0u;   // zeroed for the next call
    }
    if (tid == 0) {
        s_prefix = pref;
        s_rem = pass == 0 ? topk : (int) __ldcg(st + 2 * (pass - 1) + 1);
        st[6 + pass] = 0u;
    }
    __syncthreads();
    m5_sel_bin_find(hist, nb, s_rem, shift, &s_prefix, &s_rem, wsum);
    __syncthreads();
    if (tid == 0) {
        st[2 * pass] = s_prefix;
        st[2 * pass + 1] = (uint32_t) s_rem;
    }
}

__global__ void __launch_bounds__(1024) m5_sel_mc_count_kernel(const float* __restrict__ scores, uint32_t* __restrict__ ws,
                                                               int64_t max_ctx, int64_t pos0, const int64_t* gpos) {
    const int t = blockIdx.y, x = blockIdx.x, C = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t vis = (gpos ? *gpos : pos0) + t + 1;
    if (vis <= kSelMcMin) return;
    uint32_t* st = ws + (size_t) t * kSelWsWords + 3 * 2048;
    uint32_t *less = st + 16, *tie = less + kSelMcMaxC, *out_base = tie + kSelMcMaxC, *tie_base = out_base + kSelMcMaxC;
    const uint32_t thresh = __ldcg(st + 4);
    int64_t lo, hi;
    m5_sel_slice(vis, C, x, &lo, &hi);
    const float* sc = scores + (size_t) t * max_ctx;
    uint32_t n_less = 0u, n_tie = 0u;
    for (int64_t mb = lo + (int64_t) tid * 4; mb < hi; mb += (int64_t) 1024 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(sc + mb);
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (mb + j < hi) {
                const uint32_t k = float_to_sortable_desc(vv[j]);
                n_less += k < thresh;
                n_tie += k == thresh;
            }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        n_less += __shfl_xor_sync(0xffffffffu, n_less, o);
        n_tie += __shfl_xor_sync(0xffffffffu, n_tie, o);
    }
    __shared__ uint32_t w_less[32], w_tie[32];
    __shared__ bool s_last;
    if (lane == 0) {
        w_less[warp] = n_less;
        w_tie[warp] = n_tie;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t a = 0u, b = 0u;
        for (int w = 0; w < 32; ++w) {
            a += w_less[w];
            b += w_tie[w];
        }
        less[x] = a;
        tie[x] = b;
        __threadfence();
        s_last = atomicAdd(st + 9, 1u) == (uint32_t) (C - 1);
    }
    __syncthreads();
    if (!s_last || tid != 0) return;
    __threadfence();
    const uint32_t need = __ldcg(st + 5);
    uint32_t tb = 0u, ob = 0u;
    for (int xi = 0; xi < C; ++xi) {
        const uint32_t lx = __ldcg(less + xi), tx = __ldcg(tie + xi);
        tie_base[xi] = tb;
        out_base[xi] = ob;
        const uint32_t take_t = tb >= need ? 0u : min(tx, need - tb);
        tb += tx;
        ob += lx + take_t;
    }
    st[9] = 0u;
}

__global__ void __launch_bounds__(1024) m5_sel_mc_emit_kernel(const float* __restrict__ scores, int32_t* __restrict__ sel,
                                                              int32_t* __restrict__ sel_cnt, const uint32_t* __restrict__ ws,
                                                              int topk, int64_t max_ctx, int64_t pos0, const int64_t* gpos) {
    constexpr int NW = 32;
    const int t = blockIdx.y, x = blockIdx.x, C = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t vis = (gpos ? *gpos : pos0) + t + 1;
    if (vis <= kSelMcMin) return;
    const uint32_t* st = ws + (size_t) t * kSelWsWords + 3 * 2048;
    const uint32_t *out_base = st + 16 + 2 * kSelMcMaxC, *tie_base = out_base + kSelMcMaxC;
    const uint32_t thresh = __ldcg(st + 4);
    const int need_ties = (int) __ldcg(st + 5);
    int32_t* out = sel + (size_t) t * topk;
    const float* sc = scores + (size_t) t * max_ctx;
    int64_t lo, hi;
    m5_sel_slice(vis, C, x, &lo, &hi);
    // the block's slice as the single-block kernel takes the row: per-warp contiguous ranges, ascending by warp
    const int64_t len = hi - lo;
    const int64_t span = (len + NW - 1) / NW;
    const int64_t wlen = (span + 127) / 128 * 128;
    const int64_t r0 = lo + min(len, (int64_t) warp * wlen);
    const int64_t r1 = min(hi, r0 + wlen);
    uint32_t n_less = 0u, n_tie = 0u;
    for (int64_t c = r0; c < r1; c += 128) {
        const int64_t mb = c + lane * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (mb < r1) v = *reinterpret_cast<const float4*>(sc + mb);
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (mb + j < r1) {
                const uint32_t k = float_to_sortable_desc(vv[j]);
                n_less += k < thresh;
                n_tie += k == thresh;
            }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        n_less += __shfl_xor_sync(0xffffffffu, n_less, o);
        n_tie += __shfl_xor_sync(0xffffffffu, n_tie, o);
    }
    __shared__ uint32_t w_less[NW], w_tie[NW], w_tie_base[NW], w_out_base[NW];
    if (lane == 0) {
        w_less[warp] = n_less;
        w_tie[warp] = n_tie;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tb = __ldcg(tie_base + x), ob = __ldcg(out_base + x);
        for (int w = 0; w < NW; ++w) {
            w_tie_base[w] = tb;
            w_out_base[w] = ob;
            const uint32_t take_t = tb >= (uint32_t) need_ties ? 0u : min(w_tie[w], (uint32_t) need_ties - tb);
            tb += w_tie[w];
            ob += w_less[w] + take_t;
        }
    }
    __syncthreads();
    uint32_t tie_seen = w_tie_base[warp], out_at = w_out_base[warp];
    for (int64_t c = r0; c < r1; c += 128) {
        const int64_t mb = c + lane * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (mb < r1) v = *reinterpret_cast<const float4*>(sc + mb);
        const float vv[4] = {v.x, v.y, v.z, v.w};
        uint32_t kl[4];
        int nt_l = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            kl[j] = mb + j < r1 ? float_to_sortable_desc(vv[j]) : 0xFFFFFFFFu;
            nt_l += kl[j] == thresh && mb + j < r1;
        }
        int tie_ex = nt_l;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, tie_ex, o);
            if (lane >= o) tie_ex += u;
        }
        tie_ex -= nt_l;
        int take_l = 0;
        bool take[4];
        int ti = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool valid = mb + j < r1;
            const bool is_tie = valid && kl[j] == thresh;
            take[j] = valid && (kl[j] < thresh || (is_tie && tie_seen + (uint32_t) (tie_ex + ti) < (uint32_t) need_ties));
            ti += is_tie;
            take_l += take[j];
        }
        int out_ex = take_l;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, out_ex, o);
            if (lane >= o) out_ex += u;
        }
        const int step_take = __shfl_sync(0xffffffffu, out_ex, 31), step_tie = __shfl_sync(0xffffffffu, tie_ex + nt_l, 31);
        out_ex -= take_l;
        int w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (take[j]) out[out_at + (uint32_t) (out_ex + w++)] = (int32_t) (mb + j);
        out_at += (uint32_t) step_take;
        tie_seen += (uint32_t) step_tie;
    }
    if (x == 0 && tid == 0) sel_cnt[t] = topk;
}

__global__ void m5_idx_select_kernel(const float* __restrict__ scores, int32_t* __restrict__ sel,
                                     int32_t* __restrict__ sel_cnt, int T, int topk, int64_t max_ctx,
                                     int64_t pos0, const int64_t* gpos) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t vis = (gpos ? *gpos : pos0) + t + 1;
    int32_t* out = sel + (size_t) t * topk;
    if (vis <= topk) {
        for (int i = tid; i < (int) vis; i += blockDim.x) out[i] = i;
        if (tid == 0) sel_cnt[t] = (int32_t) vis;
        return;
    }

    const float* sc = scores + (size_t) t * max_ctx;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix;
    __shared__ int rem_k;
    __shared__ uint32_t out_cnt;
    if (tid == 0) {
        prefix = 0u;
        rem_k = topk;
        out_cnt = 0u;
    }
    __syncthreads();

    // 4 passes of 8-bit MSB radix to find exact 32-bit descending key of the topk-th element
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (32 - pass * 8));
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = prefix;
        for (int64_t m = tid; m < vis; m += blockDim.x) {
            const uint32_t k = float_to_sortable_desc(sc[m]);
            if ((k & mask) == pref) atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int b = 0; b < 256; ++b) {
                const int c = (int) hist[b];
                if (acc + c >= rem_k) {
                    rem_k -= acc;
                    prefix = pref | ((uint32_t) b << shift);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = prefix;
    // Pass 1: emit all positions strictly better than thresh (k < thresh)
    for (int64_t m = tid; m < vis; m += blockDim.x) {
        if (float_to_sortable_desc(sc[m]) < thresh) {
            const uint32_t idx = atomicAdd(&out_cnt, 1u);
            if ((int) idx < topk) out[idx] = (int32_t) m;
        }
    }
    __syncthreads();
    // Pass 2: fill remaining ties (k == thresh) in deterministic order (small chunks)
    for (int64_t base = 0; base < vis && (int) out_cnt < topk; base += blockDim.x) {
        const int64_t m = base + tid;
        const bool eq = (m < vis) && (float_to_sortable_desc(sc[m]) == thresh);
        // Ballot within block via shared flags for deterministic lowest-index tie-breaking
        __shared__ uint8_t flags[256];
        flags[tid] = eq ? 1u : 0u;
        __syncthreads();
        if (tid == 0) {
            for (int i = 0; i < blockDim.x && (int) out_cnt < topk; ++i) {
                if (flags[i]) out[out_cnt++] = (int32_t) (base + i);
            }
        }
        __syncthreads();
    }
    if (tid == 0) sel_cnt[t] = topk;
}

// ------------------------------------------------------------------------------------------------ Sparse MQA KV + Attention

__global__ void m5_mqa_kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                       void* __restrict__ k_cache, void* __restrict__ v_cache,
                                       float* __restrict__ k_scale, float* __restrict__ v_scale,
                                       int T, int hd, int64_t pos0, const int64_t* gpos, bool fp8_kv) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int grp = threadIdx.x >> 5;   // 0..3: groups 0,1 = K halves (128 each), groups 2,3 = V halves
    const int n_grp = hd >> 7;          // 2 for hd=256
    if (grp >= 2 * n_grp) return;
    const bool is_v = grp >= n_grp;
    const int g = is_v ? (grp - n_grp) : grp;
    const int64_t p = (gpos ? *gpos : pos0) + t;
    const float* src = (is_v ? v : k) + (size_t) t * hd + g * 128;

    if (!fp8_kv) {
        uint16_t* dst = static_cast<uint16_t*>(is_v ? v_cache : k_cache) + (size_t) p * hd + g * 128;
        for (int i = lane; i < 128; i += 32) dst[i] = __half_as_ushort(__float2half(src[i]));
        return;
    }
    float amax = 0.0f;
    for (int i = lane; i < 128; i += 32) amax = fmaxf(amax, fabsf(src[i]));
    amax = warp_max(amax);
    const float sc = ue8m0_scale_dev(amax, 0.0f);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint8_t* dst = static_cast<uint8_t*>(is_v ? v_cache : k_cache) + (size_t) p * hd + g * 128;
    for (int i = lane; i < 128; i += 32) dst[i] = f32_to_e4m3fn(src[i] * inv);
    if (lane == 0) (is_v ? v_scale : k_scale)[(size_t) p * n_grp + g] = sc;
}

// Sparse MQA attention (H query heads, 1 KV head, hd=256, NoPE).
// Grid: (splits, H_blocks, T); blockDim = 256 (8 warps = 8 query heads per block sharing 1 KV load in smem!).
// For H=16 (Nano), H_blocks = 2 -> loads each selected KV row twice total across the whole layer!
// moex: KT keys staged a tile (one block-wide sync per tile instead of two per key, KT loads in flight a thread); each warp
// then takes the tile's keys in the same order with the same dot, butterfly and online-softmax steps: KT = 1 is the
// original loop, any KT the same bits.
template <int HD, bool FP8_KV, int KT = 1, int W = 8>
__global__ void __launch_bounds__(32 * W) m5_sparse_mqa_part_kernel(const float* __restrict__ q, const void* __restrict__ k_cache,
                                          const void* __restrict__ v_cache, const float* __restrict__ k_scale,
                                          const float* __restrict__ v_scale, const int32_t* __restrict__ sel,
                                          const int32_t* __restrict__ sel_cnt, float* __restrict__ out,
                                          float* __restrict__ part, int splits, int H, int topk, float scale) {
    constexpr int E = HD / 32;   // 8 floats per lane for HD=256
    constexpr int NT = 32 * W;   // W warps: W query heads a block (moex: 16 = all of Nano's heads - each key loaded once)
    const int sp = blockIdx.x;
    const int h0 = blockIdx.y * W;
    const int t = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = h0 + warp;
    const bool valid_h = (h < H);

    const int cnt = sel_cnt[t];
    const int chunk = (cnt + splits - 1) / splits;
    const int i0 = sp * chunk;
    const int i1 = min(cnt, i0 + chunk);

    float qreg[E];
    if (valid_h) {
        const float* qp = q + ((size_t) t * H + h) * HD;
#pragma unroll
        for (int e = 0; e < E; ++e) qreg[e] = qp[e * 32 + lane] * scale;
    } else {
#pragma unroll
        for (int e = 0; e < E; ++e) qreg[e] = 0.0f;
    }

    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) acc[e] = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    __shared__ float sk[KT][HD];
    __shared__ float sv[KT][HD];
    const int32_t* sel_t = sel + (size_t) t * topk;
    const int n_grp = HD >> 7;

    for (int idx0 = i0; idx0 < i1; idx0 += KT) {
        const int nk = min(KT, i1 - idx0);
        // cooperatively load & dequantize the tile's K and V rows into shared memory (element c of the 2 HD a key: K then V;
        // which thread dequantizes an element does not change its value)
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            if (k < nk) {
                const int64_t p = sel_t[idx0 + k];
#pragma unroll
                for (int c = threadIdx.x; c < 2 * HD; c += NT) {
                    const bool is_v = c >= HD;
                    const int d = is_v ? c - HD : c;
                    if constexpr (FP8_KV) {
                        const uint8_t* rp = static_cast<const uint8_t*>(is_v ? v_cache : k_cache) + (size_t) p * HD;
                        const float rs = (is_v ? v_scale : k_scale)[(size_t) p * n_grp + (d >> 7)];
                        (is_v ? sv[k] : sk[k])[d] = e4m3fn_to_f32(rp[d]) * rs;
                    } else {
                        const uint16_t* rp = static_cast<const uint16_t*>(is_v ? v_cache : k_cache) + (size_t) p * HD;
                        (is_v ? sv[k] : sk[k])[d] = __half2float(__ushort_as_half(rp[d]));
                    }
                }
            }
        }
        __syncthreads();
        for (int k = 0; k < nk; ++k) {
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) dot = fmaf(qreg[e], sk[k][e * 32 + lane], dot);
            const float score = warp_sum(dot);

            const float new_m = fmaxf(m_max, score);
            const float alpha = isfinite(m_max) ? expf(m_max - new_m) : 0.0f;
            const float p_w = expf(score - new_m);
            l_sum = fmaf(l_sum, alpha, p_w);
#pragma unroll
            for (int e = 0; e < E; ++e) acc[e] = fmaf(acc[e], alpha, p_w * sv[k][e * 32 + lane]);
            m_max = new_m;
        }
        __syncthreads();
    }

    if (!valid_h) return;
    if (splits == 1) {
        const float inv = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
        float* op = out + ((size_t) t * H + h) * HD;
#pragma unroll
        for (int e = 0; e < E; ++e) op[e * 32 + lane] = acc[e] * inv;
    } else {
        float* pp = part + (((size_t) t * H + h) * splits + sp) * (HD + 2);
#pragma unroll
        for (int e = 0; e < E; ++e) pp[e * 32 + lane] = acc[e];
        if (lane == 0) {
            pp[HD] = m_max;
            pp[HD + 1] = l_sum;
        }
    }
}

template <int HD>
__global__ void m5_sparse_mqa_merge_kernel(const float* __restrict__ part, float* __restrict__ out,
                                           int splits, int T, int H) {
    const int th = blockIdx.x;
    const int d = threadIdx.x;   // 0..HD-1
    const float* base = part + (size_t) th * splits * (HD + 2);
    float m_max = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float l = base[(size_t) s * (HD + 2) + HD + 1];
        if (l > 0.0f) m_max = fmaxf(m_max, base[(size_t) s * (HD + 2) + HD]);
    }
    float acc = 0.0f, l_tot = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float l = base[(size_t) s * (HD + 2) + HD + 1];
        if (l > 0.0f) {
            const float w = expf(base[(size_t) s * (HD + 2) + HD] - m_max);
            acc = fmaf(w, base[(size_t) s * (HD + 2) + d], acc);
            l_tot = fmaf(w, l, l_tot);
        }
    }
    out[(size_t) th * HD + d] = l_tot > 0.0f ? (acc / l_tot) : 0.0f;
}

// ------------------------------------------------------------------------------------------------ Sigmoid Top-K Router

// 1 block of 256 threads per token; supports E <= 1024, k <= 32, deterministic lowest-index tie-breaking.
__global__ void m5_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                const float* __restrict__ pen, int32_t* __restrict__ ids, float* __restrict__ wts,
                                int E, int k, float routed_scale, bool bias_on_logits) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lt = logits + (size_t) t * E;
    __shared__ float keys[1024];
    __shared__ float scores[1024];
    for (int e = tid; e < E; e += blockDim.x) {
        const float lg = lt[e];
        const float sc = sigmoid_f(lg);
        const float b = bias ? bias[e] : 0.0f;
        const float p = pen ? pen[e] : 0.0f;
        scores[e] = sc;
        keys[e] = (bias_on_logits ? lg : sc) + b - p;
    }
    __syncthreads();

    __shared__ int32_t best_id[32];
    __shared__ float best_sc[32];
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float wm[8];
    __shared__ int wi[8];

    for (int j = 0; j < k; ++j) {
        float lv = -INFINITY;
        int li = E;
        for (int e = tid; e < E; e += blockDim.x) {
            const float v = keys[e];
            if (v > lv || (v == lv && e < li)) { lv = v; li = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0) { wm[warp] = lv; wi[warp] = li; }
        __syncthreads();
        if (warp == 0) {
            float fv = lane < (blockDim.x >> 5) ? wm[lane] : -INFINITY;
            int fi = lane < (blockDim.x >> 5) ? wi[lane] : E;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                best_id[j] = fi < E ? fi : 0;
                best_sc[j] = fi < E ? scores[fi] : 0.0f;
                if (fi < E) keys[fi] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) sum += best_sc[j];
        const float inv = sum > 0.0f ? (routed_scale / sum) : 0.0f;
        for (int j = 0; j < k; ++j) {
            ids[(size_t) t * k + j] = best_id[j];
            wts[(size_t) t * k + j] = best_sc[j] * inv;
        }
    }
}

__global__ void m5_publish_kernel(const int32_t* __restrict__ ids, int n_ids, const float* __restrict__ x, int n_x,
                                  int32_t* __restrict__ dd_ids, float* __restrict__ dd_x,
                                  volatile uint32_t* __restrict__ dd_seq, uint32_t* __restrict__ d_pub_cnt) {
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) dd_ids[i] = ids[i];
    if (x && dd_x) {
        for (int i = threadIdx.x; i < n_x; i += blockDim.x) dd_x[i] = x[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t next = *d_pub_cnt + 1u;
        *d_pub_cnt = next;
        *dd_seq = next;
        __threadfence_system();
    }
}

__global__ void m5_copy_slices_kernel(const float* __restrict__ a, int da, const float* __restrict__ b, int db,
                                      const float* __restrict__ c, int dc, float* __restrict__ dst, int T) {
    const int tot = da + db + dc;
    const int64_t n = (int64_t) T * tot;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / tot);
        const int col = (int) (i % tot);
        if (col < da) dst[i] = a[(size_t) t * da + col];
        else if (col < da + db) dst[i] = b[(size_t) t * db + (col - da)];
        else dst[i] = c[(size_t) t * dc + (col - da - db)];
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ Public API

void m5_wide_init(const float* x, float* streams, int T, int n, int S, void* stream) {
    if (T <= 0 || n <= 0 || S <= 0) return;
    m5_wide_init_kernel<<<grid_of((int64_t) T * S * n, 256), 256, 0, st(stream)>>>(x, streams, T, n, S);
    check_launch("m5_wide_init");
}

void m5_wide_read_rms(const float* streams, const float* read_logit, const float* norm_w, float* out,
                      int T, int n, int S, float eps, void* stream) {
    if (T <= 0 || n <= 0 || S <= 0) return;
    // the register-held variant (the same bits; STRATA_M5_WIDE_READ_REG=0: the loop kernel) where it fits
    static const bool reg_off = [] { const char* e = std::getenv("STRATA_M5_WIDE_READ_REG"); return e && e[0] == '0'; }();
    if (!reg_off && S <= 4 && n <= 256 * 16)
        m5_wide_read_rms_reg_kernel<16, 4><<<(unsigned) T, 256, 0, st(stream)>>>(streams, read_logit, norm_w, out, n, S, eps);
    else
        m5_wide_read_rms_kernel<<<(unsigned) T, 256, 0, st(stream)>>>(streams, read_logit, norm_w, out, n, S, eps);
    check_launch("m5_wide_read_rms");
}

void m5_wide_write(float* streams, const float* update, const float* extra_update,
                   const float* write_logit, const float* ret_logit, float max_forget,
                   int T, int n, int S, void* stream) {
    if (T <= 0 || n <= 0 || S <= 0) return;
    m5_wide_write_kernel<<<grid_of((int64_t) T * n, 256), 256, 0, st(stream)>>>(
        streams, update, extra_update, write_logit, ret_logit, max_forget, T, n, S);
    check_launch("m5_wide_write");
}

void m5_clamped_relu2(const float* in, float* out, int64_t n, float clamp_scale, void* stream) {
    if (n <= 0) return;
    const float inv = clamp_scale > 0.0f ? (1.0f / clamp_scale) : 0.0f;
    m5_clamped_relu2_kernel<<<grid_of(n, 256), 256, 0, st(stream)>>>(in, out, n, clamp_scale, inv);
    check_launch("m5_clamped_relu2");
}

void m5_clamped_relu2_quant_masked(const float* in, void* out_q8_1, const int32_t* hslot, int n_pairs, int nf,
                                   float clamp_scale, void* stream) {
    if (n_pairs <= 0 || nf <= 0) return;
    const int nb = nf >> 5;
    const dim3 g((unsigned) ((nb + 7) / 8), (unsigned) n_pairs);
    const float inv = clamp_scale > 0.0f ? (1.0f / clamp_scale) : 0.0f;
    m5_clamped_relu2_quant_masked_kernel<<<g, 256, 0, st(stream)>>>(
        in, static_cast<Q81BlockDev*>(out_q8_1), hslot, n_pairs, nf, clamp_scale, inv);
    check_launch("m5_clamped_relu2_quant_masked");
}

void m5_gdp_conv_silu(const float* mixed_qkv, const float* conv_w, float* conv_state, float* conv_snap,
                      float* out, int C, int K_conv, int T, bool keep, void* stream) {
    if (T <= 0 || C <= 0) return;
    m5_gdp_conv_silu_kernel<<<grid_of(C, 256), 256, 0, st(stream)>>>(
        mixed_qkv, conv_w, conv_state, conv_snap, out, C, K_conv, T, keep);
    check_launch("m5_gdp_conv_silu");
}

void m5_gdp_recur(const float* qkv_conv, const float* decay, const float* beta_logits,
                  const float* a_log, const float* dt_bias, float* ssm_state, float* ssm_snap,
                  float* out, int H, int Dk, int Dv, int n_hh, float decay_lb, int T, bool keep, void* stream) {
    if (T <= 0 || H <= 0) return;
    if (Dk != 128 || n_hh < 1 || n_hh > 4)
        throw std::runtime_error("m5_gdp_recur: expected Dk=128 and 1 <= n_hh <= 4");
    constexpr int W = 8;
    const dim3 g((unsigned) ((Dv + W - 1) / W), (unsigned) H);
    m5_gdp_recur_kernel<128, W><<<g, W * 32, 0, st(stream)>>>(
        qkv_conv, decay, beta_logits, a_log, dt_bias, ssm_state, ssm_snap, out, H, Dv, n_hh, decay_lb, T, keep);
    check_launch("m5_gdp_recur");
}

void m5_gdp_gated_rmsnorm(const float* o, const float* gate, const float* o_norm_w, float* out,
                          int T, int H, int Dv, float eps, void* stream) {
    if (T <= 0 || H <= 0) return;
    const int n_warps = T * H;
    m5_gdp_gated_rmsnorm_kernel<<<(unsigned) ((n_warps + 7) / 8), 256, 0, st(stream)>>>(
        o, gate, o_norm_w, out, T, H, Dv, eps);
    check_launch("m5_gdp_gated_rmsnorm");
}

void m5_layernorm(const float* x, const float* w, const float* b, float* out, int T, int D, float eps, void* stream) {
    if (T <= 0 || D <= 0) return;
    m5_layernorm_kernel<<<(unsigned) T, 256, 0, st(stream)>>>(x, w, b, out, D, eps);
    check_launch("m5_layernorm");
}

void m5_idx_q_prep(const float* iq, const float* iw, float* iq_out, float* iw_out,
                   int T, int IH, int ID, bool fp8, void* stream) {
    if (T <= 0 || IH <= 0) return;
    const float w_scale = 1.0f / std::sqrt((float) ID * (float) IH);
    const int n_warps = T * IH;
    m5_idx_q_prep_kernel<<<(unsigned) ((n_warps + 7) / 8), 256, 0, st(stream)>>>(
        iq, iw, iq_out, iw_out, T, IH, ID, w_scale, fp8);
    check_launch("m5_idx_q_prep");
}

void m5_idx_k_store(const float* ik, void* ik_cache_q, float* ik_cache_s,
                    int T, int ID, int64_t pos0, const int64_t* gpos, bool fp8, void* stream) {
    if (T <= 0 || ID <= 0) return;
    m5_idx_k_store_kernel<<<(unsigned) ((T + 7) / 8), 256, 0, st(stream)>>>(
        ik, ik_cache_q, ik_cache_s, T, ID, pos0, gpos, fp8);
    check_launch("m5_idx_k_store");
}

size_t m5_idx_select_ws_bytes() { return (size_t) kSelMcRows * kSelWsWords * sizeof(uint32_t); }

void m5_idx_select(const float* scores_buf, int32_t* sel, int32_t* sel_cnt, int T, int topk, int64_t max_ctx,
                   int64_t pos0, const int64_t* gpos, void* stream, void* ws) {
    if (T <= 0) return;
    // the deterministic selection (ascending positions; STRATA_M5_SELECT_DET=0: the old kernel) where its loads fit; rows past
    // kSelMcMin positions over several blocks with a workspace (STRATA_M5_SELECT_MC=0: one block a row)
    static const bool det_off = [] { const char* e = std::getenv("STRATA_M5_SELECT_DET"); return e && e[0] == '0'; }();
    static const bool mc_off = [] { const char* e = std::getenv("STRATA_M5_SELECT_MC"); return e && e[0] == '0'; }();
    const bool aligned = (max_ctx % 128) == 0 && (reinterpret_cast<uintptr_t>(scores_buf) & 15u) == 0;
    const int64_t vis_max = gpos ? max_ctx : std::min<int64_t>(max_ctx, pos0 + T);   // in a graph: any length up to max_ctx
    // (prompt blocks of more than 8 rows already fill the GPU a row a block: past 262,144 positions only)
    if (!det_off && aligned && !mc_off && ws && T <= kSelMcRows && vis_max > (T > 8 ? (int64_t) 262144 : kSelMcMin)) {
        int C = std::max(1, std::min(kSelMcMaxC, (2 * m5_sm_count() + T - 1) / T));   // ~2 blocks an SM over the rows
        if (!gpos) C = (int) std::max<int64_t>(1, std::min<int64_t>(C, vis_max / 8192));   // >= 8,192 positions a block
        const dim3 grid((unsigned) C, (unsigned) T);
        uint32_t* w = static_cast<uint32_t*>(ws);
        for (int pass = 0; pass < 3; ++pass)
            m5_sel_mc_hist_kernel<<<grid, 1024, 0, st(stream)>>>(scores_buf, sel, sel_cnt, w, topk, max_ctx, pos0, gpos, pass);
        m5_sel_mc_count_kernel<<<grid, 1024, 0, st(stream)>>>(scores_buf, w, max_ctx, pos0, gpos);
        m5_sel_mc_emit_kernel<<<grid, 1024, 0, st(stream)>>>(scores_buf, sel, sel_cnt, w, topk, max_ctx, pos0, gpos);
    } else if (!det_off && aligned)
        m5_idx_select_det_kernel<<<(unsigned) T, 1024, 0, st(stream)>>>(scores_buf, sel, sel_cnt, T, topk, max_ctx, pos0, gpos);
    else
        m5_idx_select_kernel<<<(unsigned) T, 256, 0, st(stream)>>>(scores_buf, sel, sel_cnt, T, topk, max_ctx, pos0, gpos);
    check_launch("m5_idx_select");
}

void m5_idx_scores_topk(const float* iq, const float* iw, const void* ik_cache_q, const float* ik_cache_s,
                        float* scores_buf, int32_t* sel, int32_t* sel_cnt,
                        int T, int IH, int ID, int topk, int64_t max_ctx,
                        int64_t pos0, const int64_t* gpos, bool fp8, void* stream, void* sel_ws) {
    if (T <= 0) return;
    // Upper bound on visible rows when pos0 is known on host (gpos == nullptr); for CUDA graph (gpos != nullptr),
    // launch over max_ctx so the captured grid covers any runtime context length (kernel returns early if m >= vis).
    const int64_t span = gpos ? max_ctx : std::min<int64_t>(max_ctx, pos0 + T);
    if (gpos || span > topk) {
        const unsigned gx = (unsigned) std::min<int64_t>(1024, std::max<int64_t>(1, (span + 7) / 8));
        const dim3 gs(gx, (unsigned) T);
        // Opt-in STRATA_M5_IDX_MMA=1: FP16 tensor-core indexer on prompt blocks (FP8 inputs held exactly, FP32 accumulation,
        // sm_80+; not the default's bits: the selected blocks can change).
        // Default: the 4-lane kernel for 4 heads x 128 FP8 dims (the same bits; STRATA_M5_IDX_SCORES_KG=0: the 32-lane kernels),
        // else the unrolled kernel for 4 heads (the same bits; STRATA_M5_IDX_SCORES_U=0: the loop kernel).
        static const bool mma_on = [] { const char* e = std::getenv("STRATA_M5_IDX_MMA"); return e && e[0] == '1'; }();
        static const bool kg_off = [] { const char* e = std::getenv("STRATA_M5_IDX_SCORES_KG"); return e && e[0] == '0'; }();
        static const bool u_off = [] { const char* e = std::getenv("STRATA_M5_IDX_SCORES_U"); return e && e[0] == '0'; }();
        if (mma_on && gpos == nullptr && fp8 && IH == 4 && ID == 128 && T >= 4 &&
            (reinterpret_cast<uintptr_t>(iq) & 7u) == 0 && (reinterpret_cast<uintptr_t>(ik_cache_q) & 15u) == 0 &&
            m5_mma_launch(iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, topk, max_ctx, span, pos0, st(stream)))
            ;
        else if (!kg_off && fp8 && IH == 4 && ID == 128 && T <= kM5KgRows && (reinterpret_cast<uintptr_t>(ik_cache_q) & 15u) == 0 &&
            m5_kg_launch(iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, topk, max_ctx, span, pos0, gpos, st(stream)))
            ;
        else if (!u_off && IH == 4 && ID <= 128)
            m5_idx_scores_u_kernel<4><<<gs, 256, 0, st(stream)>>>(
                iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, ID, topk, max_ctx, pos0, gpos, fp8);
        else
            m5_idx_scores_kernel<<<gs, 256, 0, st(stream)>>>(
                iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, IH, ID, topk, max_ctx, pos0, gpos, fp8);
        check_launch("m5_idx_scores");
    }
    m5_idx_select(scores_buf, sel, sel_cnt, T, topk, max_ctx, pos0, gpos, stream, sel_ws);
}

void m5_mqa_kv_store(const float* k, const float* v, void* k_cache, void* v_cache,
                     float* k_scale, float* v_scale, int T, int hd,
                     int64_t pos0, const int64_t* gpos, bool fp8_kv, void* stream) {
    if (T <= 0 || hd <= 0) return;
    const int n_warps = 2 * (hd >> 7);   // 4 warps = 128 threads for hd=256
    m5_mqa_kv_store_kernel<<<(unsigned) T, n_warps * 32, 0, st(stream)>>>(
        k, v, k_cache, v_cache, k_scale, v_scale, T, hd, pos0, gpos, fp8_kv);
    check_launch("m5_mqa_kv_store");
}

void m5_sparse_mqa_attn(const float* q, const void* k_cache, const void* v_cache,
                        const float* k_scale, const float* v_scale,
                        const int32_t* sel, const int32_t* sel_cnt,
                        float* out, float* part_buf, int splits,
                        int T, int H, int hd, int topk, float scale, bool fp8_kv, void* stream) {
    if (T <= 0 || H <= 0) return;
    if (hd != 256) throw std::runtime_error("m5_sparse_mqa_attn: expected hd=256");
    const int sp = (part_buf != nullptr && splits > 1) ? splits : 1;
    // 8 keys a tile (the same bits; STRATA_M5_MQA_TILE=0: one key at a time). Prompt rows (no split-K): 16 query heads a
    // block where H > 8 - each selected key gathered and dequantized once for all heads, each head's dot, softmax and sums as
    // before: the same bits (STRATA_M5_MQA_HEADS16=0: 8 heads a block)
    static const bool tile_off = [] { const char* e = std::getenv("STRATA_M5_MQA_TILE"); return e && e[0] == '0'; }();
    static const bool h16_off = [] { const char* e = std::getenv("STRATA_M5_MQA_HEADS16"); return e && e[0] == '0'; }();
    const int hb = (!h16_off && !tile_off && sp == 1 && H > 8) ? 16 : 8;
    const dim3 g((unsigned) sp, (unsigned) ((H + hb - 1) / hb), (unsigned) T);
#define M5_MQA_LAUNCH(FP8, KTV, WV)                                                                                   \
    m5_sparse_mqa_part_kernel<256, FP8, KTV, WV><<<g, 32 * WV, 0, st(stream)>>>(q, k_cache, v_cache, k_scale, v_scale, \
                                                                              sel, sel_cnt, out, part_buf, sp, H, topk, scale)
    if (fp8_kv) {
        if (tile_off) M5_MQA_LAUNCH(true, 1, 8);
        else if (hb == 16) M5_MQA_LAUNCH(true, 8, 16);
        else M5_MQA_LAUNCH(true, 8, 8);
    } else {
        if (tile_off) M5_MQA_LAUNCH(false, 1, 8);
        else if (hb == 16) M5_MQA_LAUNCH(false, 8, 16);
        else M5_MQA_LAUNCH(false, 8, 8);
    }
#undef M5_MQA_LAUNCH
    check_launch("m5_sparse_mqa_part");
    if (sp > 1) {
        m5_sparse_mqa_merge_kernel<256><<<(unsigned) (T * H), 256, 0, st(stream)>>>(part_buf, out, sp, T, H);
        check_launch("m5_sparse_mqa_merge");
    }
}

void m5_route(const float* logits, const float* bias, const float* pen,
              int32_t* ids, float* wts, int E, int k, int T,
              float routed_scale, bool bias_on_logits, void* stream) {
    if (T <= 0 || E <= 0 || k <= 0) return;
    if (E > 1024 || k > 32) throw std::runtime_error("m5_route: E > 1024 or k > 32");
    m5_route_kernel<<<(unsigned) T, 256, 0, st(stream)>>>(
        logits, bias, pen, ids, wts, E, k, routed_scale, bias_on_logits);
    check_launch("m5_route");
}

void m5_route_publish(const float* logits, const float* bias, const float* pen,
                      int32_t* ids, float* wts, int E, int k, int T,
                      float routed_scale, bool bias_on_logits,
                      const float* x_lat, int x_n,
                      int32_t* dd_ids, float* dd_x, volatile uint32_t* dd_seq, uint32_t* d_pub_cnt, void* stream) {
    m5_route(logits, bias, pen, ids, wts, E, k, T, routed_scale, bias_on_logits, stream);
    m5_publish_kernel<<<1, 256, 0, st(stream)>>>(ids, T * k, x_lat, x_n, dd_ids, dd_x, dd_seq, d_pub_cnt);
    check_launch("m5_route_publish");
}

void m5_copy_slices(const float* a, int da, const float* b, int db, const float* c, int dc,
                    float* dst, int T, void* stream) {
    const int64_t n = (int64_t) T * (da + db + dc);
    if (n <= 0) return;
    m5_copy_slices_kernel<<<grid_of(n, 256), 256, 0, st(stream)>>>(a, da, b, db, c, dc, dst, T);
    check_launch("m5_copy_slices");
}

}  // namespace strata::x
