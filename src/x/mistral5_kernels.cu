// src/x/mistral5_kernels.cu - CUDA kernels for Mistral 5 (NemoChonk Nano & Flash, Arch::mistral5).
// Algorithms follow mistral/Mistral5-NemoChonk-Preview (Apache-2.0; see THIRD_PARTY_NOTICES.md).
#include "strata/x/mistral5_kernels.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/x/quant_ftz.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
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

/// Vectorized float4 wide-residual read + RMSNorm specialized for S=3 and wide hidden dims (e.g. Flash n=5632):
/// eliminates local-memory spills (<= 24 floats/thread vs 144 in <24,4>) and uses 128-bit coalesced loads/stores.
template <int MAXF4>
__global__ void __launch_bounds__(512) m5_wide_read_rms_s3_f4_kernel(const float* __restrict__ streams,
                                                                     const float* __restrict__ read_logit,
                                                                     const float* __restrict__ norm_w,
                                                                     float* __restrict__ out, int n, float eps) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int n4 = n >> 2;
    __shared__ float sf[4];
    if (tid < 3) sf[tid] = sigmoid_f(read_logit[tid]);
    __syncthreads();
    const float s0 = sf[0], s1 = sf[1], s2 = sf[2];
    const float4* st0 = reinterpret_cast<const float4*>(streams + (size_t) t * 3 * n);
    const float4* st1 = st0 + n4;
    const float4* st2 = st1 + n4;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4* out4 = reinterpret_cast<float4*>(out + (size_t) t * n);

    float4 v[MAXF4], wv[MAXF4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXF4; ++j) {
        const int i4 = tid + 512 * j;
        if (i4 < n4) {
            const float4 a = st0[i4], b = st1[i4], c = st2[i4];
            wv[j] = nw4[i4];
            const float m0 = fmaf(s2, c.x, fmaf(s1, b.x, s0 * a.x));
            const float m1 = fmaf(s2, c.y, fmaf(s1, b.y, s0 * a.y));
            const float m2 = fmaf(s2, c.z, fmaf(s1, b.z, s0 * a.z));
            const float m3 = fmaf(s2, c.w, fmaf(s1, b.w, s0 * a.w));
            v[j] = make_float4(m0, m1, m2, m3);
            sum_sq = fmaf(m0, m0, sum_sq);
            sum_sq = fmaf(m1, m1, sum_sq);
            sum_sq = fmaf(m2, m2, sum_sq);
            sum_sq = fmaf(m3, m3, sum_sq);
        }
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float wsum[16];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) wsum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float r = lane < 16 ? wsum[lane] : 0.0f;
        r = warp_sum(r);
        if (lane == 0) wsum[0] = rsqrtf(r / (float) n + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
#pragma unroll
    for (int j = 0; j < MAXF4; ++j) {
        const int i4 = tid + 512 * j;
        if (i4 < n4) {
            const float4 m = v[j], w = wv[j];
            out4[i4] = make_float4(m.x * inv * w.x, m.y * inv * w.y, m.z * inv * w.z, m.w * inv * w.w);
        }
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

/// Bit-exact float4 S==3 specialization of m5_wide_write (eliminates 64-bit div/mod and 4x coalesces loads/stores).
__global__ void __launch_bounds__(256)
m5_wide_write_s3_f4_kernel(float* __restrict__ streams, const float* __restrict__ update,
                           const float* __restrict__ extra, const float* __restrict__ write_logit,
                           const float* __restrict__ ret_logit, float max_forget, int n4) {
    __shared__ float sw[3], sr[3];
    if (threadIdx.x < 3) {
        sw[threadIdx.x] = 2.0f * sigmoid_f(write_logit[threadIdx.x]);
        sr[threadIdx.x] = fmaf(-max_forget, sigmoid_f(-ret_logit[threadIdx.x]), 1.0f);
    }
    __syncthreads();
    const int c4 = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (c4 >= n4) return;
    const int t = (int) blockIdx.y;
    const size_t uidx = (size_t) t * n4 + c4;
    const float4 up = reinterpret_cast<const float4*>(update)[uidx];
    float4 u = up;
    if (extra) {
        const float4 ex = reinterpret_cast<const float4*>(extra)[uidx];
        u = make_float4(up.x + ex.x, up.y + ex.y, up.z + ex.z, up.w + ex.w);
    }
    float4* __restrict__ st4 = reinterpret_cast<float4*>(streams) + (size_t) t * 3 * n4;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float4 cur = st4[(size_t) s * n4 + c4];
        const float w = sw[s], r = sr[s];
        st4[(size_t) s * n4 + c4] = make_float4(
            fmaf(w, u.x, r * cur.x), fmaf(w, u.y, r * cur.y),
            fmaf(w, u.z, r * cur.z), fmaf(w, u.w, r * cur.w));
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

__global__ void m5_clamped_relu2_strided_kernel(const float* in, int64_t in_ld, float* out, int64_t out_ld,
                                                int rows, int cols, float clamp_scale, float inv_clamp) {
    const int64_t total = (int64_t) rows * cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / cols, c = i % cols;
        const float x = in[r * in_ld + c];
        const float v = x > 0.0f ? (clamp_scale > 0.0f ? (clamp_scale * tanhf(x * inv_clamp)) : x) : 0.0f;
        out[r * out_ld + c] = v * v;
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
    // native_quantize_q8_1_kernel's own arithmetic (native_mmvq.cu, built with -use_fast_math): the same block, bit for bit
    float amax = qftz::abs_(v), sum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = qftz::max_(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = qftz::add_(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    const float d = strata::kernels::q8_1_finite(qftz::div127_(amax));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(qftz::div_(v, d));
        q = (int8_t) (qf > 127.0f ? 127.0f : qf < -127.0f ? -127.0f : qf);
    }
    Q81BlockDev& dst = out[(size_t) pair * nb + blk];
    dst.qs[lane] = q;
    if (lane == 0) dst.ds = strata::kernels::q8_1_ds(d, sum);
}

// Layout-identical to ggml-cuda's block_q8_1_mmq (MMQ_Q8_1_DS_LAYOUT_D4, used by GGML_TYPE_MXFP4):
// 128 int8 quants + four 32-element float scales d4[0..3] = 144 bytes per block.
struct BlockQ81MmqD4 {
    float d4[4];
    int8_t qs[128];
};
static_assert(sizeof(BlockQ81MmqD4) == 144, "block_q8_1_mmq D4 size mismatch");

/// m5_clamped_relu2 and ggml-cuda's quantize_mmq_q8_1 (D4) in one launch.  The quantiser's half is adapted from ggml-cuda's
/// quantize.cu (MIT, THIRD_PARTY_NOTICES.md) with the instructions it compiles to (quant_ftz.hpp), so the bytes are the two
/// launches'.
template <bool F4>
__global__ void __launch_bounds__(128)
m5_clamped_relu2_quant_mmq_d4_kernel(const float* __restrict__ in, int64_t in_ld, BlockQ81MmqD4* __restrict__ out,
                                     int rows, int cols, int ne0, float clamp_scale, float inv_clamp) {
    const int64_t i0 = ((int64_t) blockIdx.y * 128 + threadIdx.x) * 4;
    if (i0 >= ne0) return;
    const int row = (int) blockIdx.x;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (i0 < cols) {
        float x0, x1, x2, x3;
        if constexpr (F4) {
            const float4 xv = reinterpret_cast<const float4*>(in + (size_t) row * in_ld + i0)[0];
            x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        } else {
            const float* rp = in + (size_t) row * in_ld + i0;
            x0 = rp[0]; x1 = rp[1]; x2 = rp[2]; x3 = rp[3];
        }
        auto act = [&](float x) -> float {
            const float r = x > 0.0f ? (clamp_scale > 0.0f ? (clamp_scale * tanhf(x * inv_clamp)) : x) : 0.0f;
            return r * r;
        };
        v0 = act(x0); v1 = act(x1); v2 = act(x2); v3 = act(x3);
    }
    float amax = qftz::abs_(v0);
    amax = qftz::max_(amax, qftz::abs_(v1));
    amax = qftz::max_(amax, qftz::abs_(v2));
    amax = qftz::max_(amax, qftz::abs_(v3));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) amax = qftz::max_(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d_inv = qftz::div_(127.0f, amax);   // (an all-zero block: inf, its values 0 and its scale 0, as there)
    const float d = qftz::rcp_(d_inv);
    char4 q;
    q.x = qftz::mmq_q(v0, d_inv);
    q.y = qftz::mmq_q(v1, d_inv);
    q.z = qftz::mmq_q(v2, d_inv);
    q.w = qftz::mmq_q(v3, d_inv);
    const int64_t k_block = i0 >> 7;
    const int iqs = (int) (i0 & 127);
    const int64_t ib = k_block * (int64_t) rows + row;
    reinterpret_cast<char4*>(out[ib].qs)[iqs >> 2] = q;
    if ((iqs & 31) == 0) out[ib].d4[iqs >> 5] = d;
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

/// Fused GDP decode kernel (Dk=128, Dv=64, K_conv=4, n_hh<=4): 1 CTA per head (512 threads = 16 warps, 4 V-rows/warp).
/// Runs conv1d+SiLU -> L2 norm -> Householder recurrence -> gated RMSNorm in shared memory / registers, eliminating
/// m5_qkv_c and intermediate m5_o GDDR6X round-trips and 2 launches per GDP layer (bit-exact with the 3-kernel path).
__global__ void __launch_bounds__(512)
m5_gdp_fused_decode_kernel(const float* __restrict__ mixed_qkv, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ conv_snap,
                           const float* __restrict__ decay, const float* __restrict__ beta_logits,
                           const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                           float* __restrict__ ssm_state, float* __restrict__ ssm_snap,
                           const float* __restrict__ gate, const float* __restrict__ o_norm_w,
                           float* __restrict__ out, int H, int n_hh, float decay_lb, float eps,
                           int T, bool keep) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int K_CONV = 4;
    constexpr int HIST = 3;
    constexpr int VPW = 4;   // 16 warps * 4 = 64 V-rows
    constexpr int E = DK / 32;

    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_dim = H * DK;
    const int k_dim = H * n_hh * DK;
    const int v_dim = H * n_hh * DV;
    const int C = q_dim + k_dim + v_dim;

    const int c_q0 = h * DK;
    const int c_k0 = q_dim + h * n_hh * DK;
    const int c_v0 = q_dim + k_dim + h * n_hh * DV;
    const int k_cnt = n_hh * DK;
    const int n_ch = DK + k_cnt + n_hh * DV;   // 704 for n_hh=3, 896 for n_hh=4 (<= 1024)

    auto map_ch = [&](int idx) -> int {
        if (idx < DK) return c_q0 + idx;
        if (idx < DK + k_cnt) return c_k0 + (idx - DK);
        return c_v0 + (idx - DK - k_cnt);
    };

    // Load conv weights & history for up to 2 channels per thread into registers
    float cw0[K_CONV], st0[HIST], cw1[K_CONV], st1[HIST];
    const int idx0 = tid;
    const int idx1 = tid + 512;
    const int gc0 = idx0 < n_ch ? map_ch(idx0) : -1;
    const int gc1 = idx1 < n_ch ? map_ch(idx1) : -1;
    if (gc0 >= 0) {
        const float* wc = conv_w + (size_t) gc0 * K_CONV;
        const float* sc = conv_state + (size_t) gc0 * HIST;
#pragma unroll
        for (int j = 0; j < K_CONV; ++j) cw0[j] = wc[j];
#pragma unroll
        for (int j = 0; j < HIST; ++j) st0[j] = sc[j];
    }
    if (gc1 >= 0) {
        const float* wc = conv_w + (size_t) gc1 * K_CONV;
        const float* sc = conv_state + (size_t) gc1 * HIST;
#pragma unroll
        for (int j = 0; j < K_CONV; ++j) cw1[j] = wc[j];
#pragma unroll
        for (int j = 0; j < HIST; ++j) st1[j] = sc[j];
    }

    // Load 4 V-rows of S[h, warp*4 + vi, :] into registers
    float sreg[VPW][E];
    const size_t state_head_off = (size_t) h * DV * DK;
#pragma unroll
    for (int vi = 0; vi < VPW; ++vi) {
        const int v_idx = warp * VPW + vi;
        const float* sp = ssm_state + state_head_off + (size_t) v_idx * DK;
#pragma unroll
        for (int e = 0; e < E; ++e) sreg[vi][e] = sp[e * 32 + lane];
    }

    const float q_scale = rsqrtf((float) DK);
    const float neg_exp_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    __shared__ float sq[DK];
    __shared__ float sk[4 * DK];
    __shared__ float sv[4 * DV];
    __shared__ float so[DV];
    __shared__ float s_exp_g;
    __shared__ float s_beta[4];

    auto write_smem = [&](int idx, float val) {
        if (idx < DK) sq[idx] = val;
        else if (idx < DK + k_cnt) sk[idx - DK] = val;
        else sv[idx - DK - k_cnt] = val;
    };

    for (int t = 0; t < T; ++t) {
        const float* row = mixed_qkv + (size_t) t * C;
        if (gc0 >= 0) {
            const float x = row[gc0];
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < HIST; ++j) acc = fmaf(cw0[j], st0[j], acc);
            acc = fmaf(cw0[HIST], x, acc);
            write_smem(idx0, silu_f(acc));
            st0[0] = st0[1];
            st0[1] = st0[2];
            st0[2] = x;
            if (keep && conv_snap) {
                float* sn = conv_snap + ((size_t) t * C + gc0) * HIST;
                sn[0] = st0[0]; sn[1] = st0[1]; sn[2] = st0[2];
            }
        }
        if (gc1 >= 0) {
            const float x = row[gc1];
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < HIST; ++j) acc = fmaf(cw1[j], st1[j], acc);
            acc = fmaf(cw1[HIST], x, acc);
            write_smem(idx1, silu_f(acc));
            st1[0] = st1[1];
            st1[1] = st1[2];
            st1[2] = x;
            if (keep && conv_snap) {
                float* sn = conv_snap + ((size_t) t * C + gc1) * HIST;
                sn[0] = st1[0]; sn[1] = st1[1]; sn[2] = st1[2];
            }
        }
        __syncthreads();

        // Warp 0 normalizes q; warps 1..n_hh normalize k[0..n_hh-1]
        if (warp == 0) {
            float qv[E];
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                qv[e] = sq[e * 32 + lane];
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
            if (lane < n_hh) s_beta[lane] = sigmoid_f(beta_logits[((size_t) t * H + h) * n_hh + lane]);
        } else if (warp <= n_hh) {
            const int hh = warp - 1;
            float kv[E];
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                kv[e] = sk[hh * DK + e * 32 + lane];
                ss = fmaf(kv[e], kv[e], ss);
            }
            const float inv = rsqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
            for (int e = 0; e < E; ++e) sk[hh * DK + e * 32 + lane] = kv[e] * inv;
        }
        __syncthreads();

        // Decay S once before Householder update 0
        const float eg = s_exp_g;
#pragma unroll
        for (int vi = 0; vi < VPW; ++vi)
#pragma unroll
            for (int e = 0; e < E; ++e) sreg[vi][e] *= eg;

        // Householder updates hh = 0..n_hh-1 (reusing kv across all 4 V-rows per warp)
        for (int hh = 0; hh < n_hh; ++hh) {
            float kv[E];
#pragma unroll
            for (int e = 0; e < E; ++e) kv[e] = sk[hh * DK + e * 32 + lane];
            const float b_hh = s_beta[hh];
#pragma unroll
            for (int vi = 0; vi < VPW; ++vi) {
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < E; ++e) dot = fmaf(sreg[vi][e], kv[e], dot);
                const float v_pred = warp_sum(dot);
                const float vt = sv[hh * DV + warp * VPW + vi];
                const float delta = b_hh * (vt - v_pred);
#pragma unroll
                for (int e = 0; e < E; ++e) sreg[vi][e] = fmaf(delta, kv[e], sreg[vi][e]);
            }
        }

        // Output o = S @ q (reusing qv across all 4 V-rows)
        float qv[E];
#pragma unroll
        for (int e = 0; e < E; ++e) qv[e] = sq[e * 32 + lane];
#pragma unroll
        for (int vi = 0; vi < VPW; ++vi) {
            float odot = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) odot = fmaf(sreg[vi][e], qv[e], odot);
            const float o_val = warp_sum(odot);
            if (lane == 0) so[warp * VPW + vi] = o_val;
            if (keep && ssm_snap) {
                const int v_idx = warp * VPW + vi;
                float* sn = ssm_snap + ((size_t) t * H * DV + (size_t) h * DV + v_idx) * DK;
#pragma unroll
                for (int e = 0; e < E; ++e) sn[e * 32 + lane] = sreg[vi][e];
            }
        }
        __syncthreads();

        // Warp 0 runs bit-exact gated RMSNorm over so[0..63] and writes out
        if (warp == 0) {
            const size_t base = ((size_t) t * H + h) * DV;
            const float* w = o_norm_w + (size_t) h * DV;
            const float u0 = so[lane] * silu_f(gate[base + lane]);
            const float u1 = so[lane + 32] * silu_f(gate[base + lane + 32]);
            float ss = fmaf(u0, u0, 0.0f);
            ss = fmaf(u1, u1, ss);
            const float inv = rsqrtf(warp_sum(ss) / (float) DV + eps);
            out[base + lane] = u0 * inv * w[lane];
            out[base + lane + 32] = u1 * inv * w[lane + 32];
        }
        if (t + 1 < T) __syncthreads();
    }

    // Write back conv_state and ssm_state
    if (gc0 >= 0) {
        float* sc = conv_state + (size_t) gc0 * HIST;
        sc[0] = st0[0]; sc[1] = st0[1]; sc[2] = st0[2];
    }
    if (gc1 >= 0) {
        float* sc = conv_state + (size_t) gc1 * HIST;
        sc[0] = st1[0]; sc[1] = st1[1]; sc[2] = st1[2];
    }
#pragma unroll
    for (int vi = 0; vi < VPW; ++vi) {
        const int v_idx = warp * VPW + vi;
        float* sp = ssm_state + state_head_off + (size_t) v_idx * DK;
#pragma unroll
        for (int e = 0; e < E; ++e) sp[e * 32 + lane] = sreg[vi][e];
    }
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

__device__ __forceinline__ uint32_t float_to_sortable_desc(float f) {
    if (f == 0.0f) f = 0.0f;   // normalize -0.0f to +0.0f for symmetric lowest-index tie-breaking
    uint32_t u = __float_as_uint(isnan(f) ? -INFINITY : f);
    // Ascending order-preserving: flip sign bit if positive, flip all bits if negative
    uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ~asc;   // descending: smallest key = largest float
}

constexpr int64_t kSelMcMin = 32768;
constexpr int kSelMcMaxC = 128;
constexpr int kSelMcRows = 32;
constexpr int kSelMaxTiles = 4096;   // 4096 * 256 = 1,048,576 positions (1M context)
// histograms (3*2048), state (16), slice totals & bases (4*C), per-warp counts (64*C), 256-key tile max (~min_key)
constexpr int kSelTileOff = 3 * 2048 + 16 + 4 * kSelMcMaxC + 64 * kSelMcMaxC;
constexpr int kSelWsWords = kSelTileOff + kSelMaxTiles;

template <int NT, int IHT = 4>
__global__ void __launch_bounds__(NT) m5_idx_scores_kg_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                                              const uint8_t* __restrict__ cache_q,
                                                              const float* __restrict__ cache_s,
                                                              float* __restrict__ scores, int T, int topk,
                                                              int64_t max_ctx, int64_t pos0, const int64_t* gpos,
                                                              uint32_t* __restrict__ sel_ws) {
    extern __shared__ float4 m5_kg_smem[];   // [T][IHT heads][8 i][4 j]: slices 0..3 at dim l = j + 4 i (a group's 4 lanes read 64
                                             // consecutive bytes: no bank conflict); then the weights [T][IHT]
    __shared__ uint32_t s_zero[kM5KgRows];
    if (sel_ws && (int) threadIdx.x < T) s_zero[threadIdx.x] = 0u;
    float* ws = reinterpret_cast<float*>(m5_kg_smem + (size_t) T * (IHT * 32));
    for (int idx = threadIdx.x; idx < T * IHT * 128; idx += NT) {
        const int th = idx >> 7, d = idx & 127, e = d >> 5, l = d & 31;
        reinterpret_cast<float*>(m5_kg_smem)[((size_t) th * 32 + (l >> 2) * 4 + (l & 3)) * 4 + e] = iq[(size_t) th * 128 + d];
    }
    for (int idx = threadIdx.x; idx < T * IHT; idx += NT) ws[idx] = iw[idx];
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
            const int64_t vis = min(max_ctx, base + t + 1);
            if (vis <= topk || m0 >= vis) continue;   // the 32-lane kernels write no scores for a row with vis <= topk
            float dot[kM5KgKeys][IHT];
#pragma unroll
            for (int h = 0; h < IHT; ++h) {
                const float4* qp = m5_kg_smem + (size_t) (t * IHT + h) * 32 + j;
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
                const bool fuse_p0 = sel_ws != nullptr && vis > kSelMcMin;
                uint32_t t_inv = 0u;
                uint32_t* row_ws = fuse_p0 ? (sel_ws + (size_t) t * kSelWsWords) : nullptr;
#pragma unroll
                for (int kp = 0; kp < kM5KgKeys; ++kp) {
                    if (m0 + kp >= vis) break;
                    float total = 0.0f;
#pragma unroll
                    for (int h = 0; h < IHT; ++h)
                        if (dot[kp][h] > 0.0f) total = fmaf(ws[t * IHT + h], dot[kp][h], total);
                    scores[(size_t) t * max_ctx + m0 + kp] = total;
                    if (fuse_p0) {
                        const uint32_t sk = float_to_sortable_desc(total);
                        const uint32_t inv = ~sk;
                        if (inv > t_inv) t_inv = inv;
                        if (sk == 0x7FFFFFFFu) atomicAdd(&s_zero[t], 1u);
                        else atomicAdd(row_ws + (sk >> 21), 1u);
                    }
                }
                if (fuse_p0 && t_inv > 0u) atomicMax(row_ws + kSelTileOff + (size_t) (m0 >> 8), t_inv);
            }
        }
    }
    if (sel_ws) {
        __syncthreads();
        if ((int) threadIdx.x < T && s_zero[threadIdx.x] > 0u)
            atomicAdd(sel_ws + (size_t) threadIdx.x * kSelWsWords + 0x3FFu, s_zero[threadIdx.x]);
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

__device__ __forceinline__ void m5_ldsm_x4_t(uint32_t* r, const void* p) {
#if STRATA_M5_MMA
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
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

constexpr int kM5MmaRows = 32;       ///< M-rows per CTA (8 x 4 heads or 4 x 8 heads = 2 m-tiles)
constexpr int kM5MmaKeys = 64;       ///< K-rows per tile (4 warps x 16 keys = 2 n-tiles/warp)
constexpr int kM5MmaStride = 136;    ///< halves per staged key row (128 + 8 pad for bank-conflict-free ldmatrix.x4)

/// Opt-in (STRATA_M5_IDX_MMA=1): FP16 tensor-core DSA indexer for IHT in {4, 8} heads x 128 FP8 dims on prompt blocks
/// (sm_80+), the scheme of dsv4_kernels.cu's lid_scores_mma_kernel.  NOT the default kernel's bits: the tensor cores sum in
/// another order and the epilogue differs, so the selected blocks - and the output - can change.
/// Both iq (per-row power-of-2 normalized into FP16 normal range) and ik_cache_q (unscaled E4M3FN in [-448, 448]) are
/// represented in FP16 with zero input rounding; mma.m16n8k16 accumulates in FP32 and scales post-ReLU by q_sc * k_sc > 0.
/// The IHT heads of each (token, key) sit across gid lanes in the same warp, so the head sum runs in registers.
template <int IHT = 4>
__global__ void __launch_bounds__(128)
m5_idx_scores_mma_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                         const uint8_t* __restrict__ cache_q, const float* __restrict__ cache_s,
                         float* __restrict__ scores, int T, int topk, int64_t max_ctx, int64_t pos0,
                         const int64_t* gpos, uint32_t* __restrict__ sel_ws) {
#if STRATA_M5_MMA
    static_assert(IHT == 4 || IHT == 8, "m5_idx_scores_mma_kernel supports IHT in {4, 8}");
    constexpr int kToks = kM5MmaRows / IHT;   // 8 tokens (IHT=4) or 4 tokens (IHT=8) per CTA -> 32 M-rows
    constexpr int kHShift = (IHT == 8) ? 3 : 2;
    const int t0 = (int) blockIdx.x * kToks;
    if (t0 >= T) return;
    const int t_last = (t0 + kToks < T ? t0 + kToks : T) - 1;
    const int64_t base_pos = gpos ? *gpos : pos0;
    const int64_t max_vis = min(max_ctx, base_pos + t_last + 1);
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
        const int t = t0 + (row >> kHShift);
        const int h = row & (IHT - 1);
        float amax = 0.0f;
        if (t < T) {
            const float* qp = iq + ((size_t) t * IHT + h) * 128;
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
                wsh[row] = iw[(size_t) t * IHT + h];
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
                const int t = t0 + (row >> kHShift);
                const float inv = qinv[row];
                if (t < T && inv > 0.0f) {
                    const float2 x = *reinterpret_cast<const float2*>(iq + ((size_t) t * IHT + (row & (IHT - 1))) * 128 + col);
                    af[mt][kk][r] = m5_pack_h2(x.x * inv, x.y * inv);
                } else {
                    af[mt][kk][r] = 0u;
                }
            }

    const int key0 = 16 * warp;
    uint32_t zc[kToks];
#pragma unroll
    for (int lt = 0; lt < kToks; ++lt) zc[lt] = 0u;
    const unsigned tig_mask = (lane < 16) ? 0x000Fu : 0x000F0000u;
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
        const size_t tile_idx = (size_t) (m0 >> 8);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int qhi = 0; qhi < 2; ++qhi) {
                uint32_t t_inv = 0u;
                const int row = 16 * mt + gid + qhi * 8;
                const int lt = row >> kHShift;
                const int t = t0 + lt;
                const int64_t vis = min(max_ctx, base_pos + t + 1);
                const bool row_fuse = sel_ws != nullptr && t < T && vis > kSelMcMin;
                uint32_t* row_ws = row_fuse ? (sel_ws + (size_t) t * kSelWsWords) : nullptr;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int qlo = 0; qlo < 2; ++qlo) {
                        const int q = (qhi << 1) | qlo;
                        const int rr = key0 + 8 * nt + 2 * tig + qlo;
                        const float ks = ksc[b][rr];
                        const float d = acc[mt][nt][q] > 0.0f ? ((acc[mt][nt][q] * qsc[row]) * ks) : 0.0f;
                        const float t0v = d > 0.0f ? __fmul_rn(wsh[row], d) : 0.0f;
                        const float t1v = __shfl_xor_sync(0xFFFFFFFFu, t0v, 4);
                        const float t2v = __shfl_xor_sync(0xFFFFFFFFu, t0v, 8);
                        const float t3v = __shfl_xor_sync(0xFFFFFFFFu, t1v, 8);
                        float s_h = ((t0v + t1v) + t2v) + t3v;
                        if constexpr (IHT == 8) s_h += __shfl_xor_sync(0xFFFFFFFFu, s_h, 16);
                        if ((gid & (IHT - 1)) == 0) {
                            const int64_t mk = m0 + rr;
                            if (t < T && vis > topk && mk < vis) {
                                scores[(size_t) t * max_ctx + mk] = s_h;
                                if (row_fuse) {
                                    const uint32_t sk = float_to_sortable_desc(s_h);
                                    const uint32_t inv = ~sk;
                                    if (inv > t_inv) t_inv = inv;
                                    if (sk == 0x7FFFFFFFu) ++zc[lt];
                                    else atomicAdd(row_ws + (sk >> 21), 1u);
                                }
                            }
                        }
                    }
                }
                if (row_fuse && (gid & (IHT - 1)) == 0) {
                    const uint32_t v2 = __shfl_xor_sync(tig_mask, t_inv, 2);
                    if (v2 > t_inv) t_inv = v2;
                    const uint32_t v1 = __shfl_xor_sync(tig_mask, t_inv, 1);
                    if (v1 > t_inv) t_inv = v1;
                    if (tig == 0 && t_inv > 0u) atomicMax(row_ws + kSelTileOff + tile_idx, t_inv);
                }
            }
        }
        __syncthreads();
    }
    if (sel_ws && (gid & (IHT - 1)) == 0) {
#pragma unroll
        for (int lt = 0; lt < kToks; ++lt)
            if (zc[lt] > 0u) atomicAdd(sel_ws + (size_t) (t0 + lt) * kSelWsWords + 0x3FFu, zc[lt]);
    }
    m5_cp_wait<0>();
#else
    (void) iq; (void) iw; (void) cache_q; (void) cache_s; (void) scores; (void) T; (void) topk; (void) max_ctx; (void) pos0; (void) gpos; (void) sel_ws;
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

template <int IHT>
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
                          cudaFuncGetAttributes(&fa, m5_idx_scores_mma_kernel<IHT>) == cudaSuccess &&
                          fa.ptxVersion >= 80 && fa.binaryVersion >= 80;
        if (!good) (void) cudaGetLastError();
        st_v = good ? 1 : 2;
        ok[dev].store(st_v, std::memory_order_relaxed);
    }
    return st_v == 1;
#endif
}

template <int IHT>
bool m5_mma_launch(const float* iq, const float* iw, const void* ik_cache_q, const float* ik_cache_s, float* scores_buf,
                   int T, int topk, int64_t max_ctx, int64_t span, int64_t pos0, const int64_t* gpos, cudaStream_t s,
                   uint32_t* sel_ws = nullptr) {
    if (!m5_mma_ready<IHT>()) return false;
    constexpr int kToks = kM5MmaRows / IHT;
    const int n_tb = (T + kToks - 1) / kToks;
    const int n_tiles = (int) std::max<int64_t>(1, (span + kM5MmaKeys - 1) / kM5MmaKeys);
    const int target_ctas = 2 * m5_sm_count();
    const int gy = std::min(n_tiles, std::max(1, (target_ctas + n_tb - 1) / n_tb));
    const dim3 grid((unsigned) n_tb, (unsigned) gy);
    m5_idx_scores_mma_kernel<IHT><<<grid, 128, 0, s>>>(iq, iw, static_cast<const uint8_t*>(ik_cache_q), ik_cache_s,
                                                       scores_buf, T, topk, max_ctx, pos0, gpos, sel_ws);
    return true;
}

// the kg kernel at T rows for IHT heads (4 or 8): dynamic shared memory T x (IHT * 516) bytes (past 48 KB the attribute)
template <int IHT>
bool m5_kg_launch(const float* iq, const float* iw, const void* ik_cache_q, const float* ik_cache_s, float* scores_buf,
                  int T, int topk, int64_t max_ctx, int64_t span, int64_t pos0, const int64_t* gpos, cudaStream_t s,
                  uint32_t* sel_ws = nullptr) {
    constexpr int kMaxT = (IHT == 8) ? 16 : kM5KgRows;   // <= 66,048 B smem
    if (T > kMaxT) {
        if (gpos != nullptr) return false;
        for (int t0 = 0; t0 < T; t0 += kMaxT) {
            const int tn = std::min(kMaxT, T - t0);
            const int64_t sp = std::min<int64_t>(max_ctx, pos0 + t0 + tn);
            uint32_t* ws_sub = sel_ws ? (sel_ws + (size_t) t0 * kSelWsWords) : nullptr;
            if (!m5_kg_launch<IHT>(iq + (size_t) t0 * IHT * 128, iw + (size_t) t0 * IHT, ik_cache_q, ik_cache_s,
                                   scores_buf + (size_t) t0 * max_ctx, tn, topk, max_ctx, sp, pos0 + t0, nullptr, s, ws_sub)) {
                if (sel_ws && t0 > 0) cudaMemsetAsync(sel_ws, 0, (size_t) t0 * kSelWsWords * sizeof(uint32_t), s);
                return false;
            }
        }
        return true;
    }
    const size_t smem = (size_t) T * ((size_t) IHT * 32 * sizeof(float4) + (size_t) IHT * sizeof(float));
    const bool wide = T > 8;   // prompt blocks: the queries fill a block's shared memory, so more threads share them
    if (smem > 48 * 1024) {
        static std::atomic<uint32_t> done{0};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return false;
        if (!(done.load() & (1u << dev))) {
            constexpr int kMaxSmem = kMaxT * (IHT * 516);
            if (cudaFuncSetAttribute(m5_idx_scores_kg_kernel<512, IHT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem) !=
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
        m5_idx_scores_kg_kernel<512, IHT><<<grid, 512, smem, s>>>(iq, iw, static_cast<const uint8_t*>(ik_cache_q), ik_cache_s,
                                                                  scores_buf, T, topk, max_ctx, pos0, gpos, sel_ws);
    else
        m5_idx_scores_kg_kernel<256, IHT><<<grid, 256, smem, s>>>(iq, iw, static_cast<const uint8_t*>(ik_cache_q), ik_cache_s,
                                                                  scores_buf, T, topk, max_ctx, pos0, gpos, sel_ws);
    return true;
}
}  // namespace

// Fast radix-threshold top-k selection per token t (1 block of 256 threads per token).
// When vis <= topk, directly emits 0..vis-1. Otherwise finds the exact k-th score via 32-bit float order-preserving
// radix histogram (4 passes of 8-bit radix in shared memory) and gathers top-k positions cleanly.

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
// Workspace constants (kSelMcMin, kSelMcMaxC, kSelMcRows, kSelMaxTiles, kSelTileOff, kSelWsWords) defined above.

__device__ __forceinline__ void m5_sel_slice(int64_t vis, int C, int x, int64_t* lo, int64_t* hi) {
    const int64_t per = ((vis + C - 1) / C + 1023) / 1024 * 1024;   // a multiple of 1,024 positions: aligned float4 loads
    *lo = min(vis, (int64_t) x * per);
    *hi = min(vis, *lo + per);
}

/// Finalize fused pass-0 histogram populated during m5_idx_scores_{mma,kg} (zero score DRAM reads for pass 0).
/// For vis <= kSelMcMin, falls back directly to single-block m5_sel_det_row (leaving workspace completely zeroed).
__global__ void __launch_bounds__(1024)
m5_sel_mc_pass0_fin_kernel(const float* __restrict__ scores, int32_t* __restrict__ sel,
                           int32_t* __restrict__ sel_cnt, uint32_t* __restrict__ ws,
                           int topk, int64_t max_ctx, int64_t pos0, const int64_t* gpos) {
    const int t = blockIdx.y, tid = threadIdx.x;
    const int64_t vis = min(max_ctx, (gpos ? *gpos : pos0) + t + 1);
    if (vis <= kSelMcMin) {
        m5_sel_det_row(scores + (size_t) t * max_ctx, sel + (size_t) t * topk, sel_cnt + t, vis, topk);
        return;
    }
    uint32_t* gh = ws + (size_t) t * kSelWsWords;
    uint32_t* st = gh + 3 * 2048;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    for (int b = tid; b < 2048; b += 1024) {
        hist[b] = __ldcg(gh + b);
        gh[b] = 0u;   // zeroed for the next call
    }
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = topk;
    }
    __syncthreads();
    m5_sel_bin_find(hist, 2048, s_rem, 21, &s_prefix, &s_rem, wsum);
    __syncthreads();
    if (tid == 0) {
        st[0] = s_prefix;
        st[1] = (uint32_t) s_rem;
    }
}

__global__ void __launch_bounds__(1024) m5_sel_mc_hist_kernel(const float* __restrict__ scores, int32_t* __restrict__ sel,
                                                              int32_t* __restrict__ sel_cnt, uint32_t* __restrict__ ws,
                                                              int topk, int64_t max_ctx, int64_t pos0, const int64_t* gpos,
                                                              int pass, bool use_prune) {
    const int t = blockIdx.y, x = blockIdx.x, C = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t vis = min(max_ctx, (gpos ? *gpos : pos0) + t + 1);
    if (vis <= kSelMcMin) {
        if (pass == 0 && x == 0) m5_sel_det_row(scores + (size_t) t * max_ctx, sel + (size_t) t * topk, sel_cnt + t, vis, topk);
        return;
    }
    uint32_t* row_ws = ws + (size_t) t * kSelWsWords;
    uint32_t* gh = row_ws + (size_t) pass * 2048;
    uint32_t* st = row_ws + 3 * 2048;
    const uint32_t* tile_inv = row_ws + kSelTileOff;
    const int bits = pass == 2 ? 10 : 11, shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0), nb = 1 << bits;
    const uint32_t hi_mask = pass == 0 ? 0u : (~0u << (shift + bits));
    const uint32_t pref = pass == 0 ? 0u : __ldcg(st + 2 * (pass - 1));
    const uint32_t hi_bound = pass == 0 ? 0xFFFFFFFFu : (pref | ~hi_mask);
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
            const int64_t w_base = m0 + (int64_t) h * 1024 * 4 + (int64_t) warp * 128;
            if (w_base >= hi) continue;
            if (use_prune && pass > 0 && (~__ldcg(tile_inv + (w_base >> 8)) > hi_bound)) continue;
            const int64_t mb = w_base + (int64_t) lane * 4;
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
                                                               int64_t max_ctx, int64_t pos0, const int64_t* gpos,
                                                               bool use_prune) {
    constexpr int NW = 32;
    const int t = blockIdx.y, x = blockIdx.x, C = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t vis = min(max_ctx, (gpos ? *gpos : pos0) + t + 1);
    if (vis <= kSelMcMin) return;
    uint32_t* row_ws = ws + (size_t) t * kSelWsWords;
    uint32_t* st = row_ws + 3 * 2048;
    const uint32_t* tile_inv = row_ws + kSelTileOff;
    uint32_t *less = st + 16, *tie = less + kSelMcMaxC, *out_base = tie + kSelMcMaxC, *tie_base = out_base + kSelMcMaxC;
    uint32_t *warp_less = tie_base + kSelMcMaxC, *warp_tie = warp_less + NW * kSelMcMaxC;
    const uint32_t thresh = __ldcg(st + 4);
    int64_t lo, hi;
    m5_sel_slice(vis, C, x, &lo, &hi);
    const float* sc = scores + (size_t) t * max_ctx;
    // Partition [lo, hi) into the exact per-warp contiguous ranges that m5_sel_mc_emit_kernel emits,
    // saving each warp's (n_less, n_tie) so emit does a single DRAM pass instead of two (bit-identical).
    const int64_t len = hi - lo;
    const int64_t span = (len + NW - 1) / NW;
    const int64_t wlen = (span + 127) / 128 * 128;
    const int64_t r0 = lo + min(len, (int64_t) warp * wlen);
    const int64_t r1 = min(hi, r0 + wlen);
    uint32_t n_less = 0u, n_tie = 0u;
    for (int64_t c = r0; c < r1; c += 128) {
        if (use_prune && (~__ldcg(tile_inv + (c >> 8)) > thresh)) continue;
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
    __shared__ uint32_t w_less[NW], w_tie[NW];
    __shared__ bool s_last;
    if (lane == 0) {
        w_less[warp] = n_less;
        w_tie[warp] = n_tie;
        warp_less[(size_t) x * NW + warp] = n_less;
        warp_tie[(size_t) x * NW + warp] = n_tie;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t a = 0u, b = 0u;
        for (int w = 0; w < NW; ++w) {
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
                                                              int32_t* __restrict__ sel_cnt, uint32_t* __restrict__ ws,
                                                              int topk, int64_t max_ctx, int64_t pos0, const int64_t* gpos,
                                                              bool use_prune) {
    constexpr int NW = 32;
    const int t = blockIdx.y, x = blockIdx.x, C = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t vis = min(max_ctx, (gpos ? *gpos : pos0) + t + 1);
    if (vis <= kSelMcMin) return;
    uint32_t* row_ws = ws + (size_t) t * kSelWsWords;
    const uint32_t* st = row_ws + 3 * 2048;
    uint32_t* tile_inv = row_ws + kSelTileOff;
    const uint32_t *out_base = st + 16 + 2 * kSelMcMaxC, *tie_base = out_base + kSelMcMaxC;
    const uint32_t *warp_less = tie_base + kSelMcMaxC, *warp_tie = warp_less + NW * kSelMcMaxC;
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
    __shared__ uint32_t w_less[NW], w_tie[NW], w_tie_base[NW], w_out_base[NW];
    if (tid < NW) {
        w_less[tid] = __ldcg(warp_less + (size_t) x * NW + tid);
        w_tie[tid] = __ldcg(warp_tie + (size_t) x * NW + tid);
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
        if (use_prune && (~__ldcg(tile_inv + (c >> 8)) > thresh)) continue;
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
    if (use_prune && lo < hi) {
        __syncthreads();   // every warp in this CTA finished reading tile_inv; disjoint [lo>>8, (hi+255)>>8) across CTAs
        const int64_t t_lo = lo >> 8, t_hi = (hi + 255) >> 8;
        for (int64_t ti = t_lo + tid; ti < t_hi; ti += 1024) tile_inv[ti] = 0u;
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

    __shared__ __align__(16) float sk[KT][HD];
    __shared__ __align__(16) float sv[KT][HD];
    const int32_t* sel_t = sel + (size_t) t * topk;
    const int n_grp = HD >> 7;

    for (int idx0 = i0; idx0 < i1; idx0 += KT) {
        const int nk = min(KT, i1 - idx0);
        // cooperatively load & dequantize the tile's K and V rows into shared memory (element c of the 2 HD a key: K then V;
        // which thread dequantizes an element does not change its value)
        if constexpr (FP8_KV && HD == 256 && KT == 8 && W == 8) {
            // 256 threads = 8 keys x 32 chunks of 16 bytes (uint4): 1 coalesced 16B load + 1 scale load per thread, branchless unpack
            const int k = threadIdx.x >> 5;
            if (k < nk) {
                const int c16 = threadIdx.x & 31;
                const bool is_v = c16 >= 16;
                const int d = (is_v ? c16 - 16 : c16) * 16;
                const int64_t p = sel_t[idx0 + k];
                const uint4 u = *reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(is_v ? v_cache : k_cache) + (size_t) p * HD + d);
                const float rs = (is_v ? v_scale : k_scale)[(size_t) p * n_grp + (d >> 7)];
                float4* dst4 = reinterpret_cast<float4*>((is_v ? sv[k] : sk[k]) + d);
                const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const uint32_t w = uw[q4];
                    dst4[q4] = make_float4(e4m3fn_to_f32_mm(w & 0xFFu) * rs,
                                           e4m3fn_to_f32_mm((w >> 8) & 0xFFu) * rs,
                                           e4m3fn_to_f32_mm((w >> 16) & 0xFFu) * rs,
                                           e4m3fn_to_f32_mm(w >> 24) * rs);
                }
            }
        } else if constexpr (FP8_KV && HD == 256 && KT == 8 && W == 16) {
            // 512 threads = 8 keys x 64 chunks of 8 bytes (uint2): warp 2k loads K[p], warp 2k+1 loads V[p] coalesced
            const int k = threadIdx.x >> 6;
            if (k < nk) {
                const int c8 = threadIdx.x & 63;
                const bool is_v = c8 >= 32;
                const int d = (is_v ? c8 - 32 : c8) * 8;
                const int64_t p = sel_t[idx0 + k];
                const uint2 u = *reinterpret_cast<const uint2*>(
                    static_cast<const uint8_t*>(is_v ? v_cache : k_cache) + (size_t) p * HD + d);
                const float rs = (is_v ? v_scale : k_scale)[(size_t) p * n_grp + (d >> 7)];
                float4* dst4 = reinterpret_cast<float4*>((is_v ? sv[k] : sk[k]) + d);
                dst4[0] = make_float4(e4m3fn_to_f32_mm(u.x & 0xFFu) * rs,
                                      e4m3fn_to_f32_mm((u.x >> 8) & 0xFFu) * rs,
                                      e4m3fn_to_f32_mm((u.x >> 16) & 0xFFu) * rs,
                                      e4m3fn_to_f32_mm(u.x >> 24) * rs);
                dst4[1] = make_float4(e4m3fn_to_f32_mm(u.y & 0xFFu) * rs,
                                      e4m3fn_to_f32_mm((u.y >> 8) & 0xFFu) * rs,
                                      e4m3fn_to_f32_mm((u.y >> 16) & 0xFFu) * rs,
                                      e4m3fn_to_f32_mm(u.y >> 24) * rs);
            }
        } else {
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

/// Opt-in (STRATA_M5_MQA_MMA=1): FP16 Tensor-Core Sparse MQA prefill (sm_80+, FP8 KV, HD=256, 16 <= H <= 48, sp=1).
/// 1 CTA of 128 threads (4 warps x 64 dims) per query token t covers ALL H query heads (HM = ceil(H/16) <= 3 M-tiles),
/// staging each 32-key FP8 K/V tile into shared memory once for all H heads (hb=16 reads it once per 16 heads).
/// Total static smem <= 31.5 KB -> up to 3 CTAs/SM on Ampere without dynamic smem opt-in.
template <int HM>
__global__ void __launch_bounds__(128)
m5_sparse_mqa_mma_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
                         const uint8_t* __restrict__ v_cache, const float* __restrict__ k_scale,
                         const float* __restrict__ v_scale, const int32_t* __restrict__ sel,
                         const int32_t* __restrict__ sel_cnt, float* __restrict__ out,
                         int H, int topk, float scale_log2) {
#if STRATA_M5_MMA
    static_assert(HM >= 1 && HM <= 3, "m5_sparse_mqa_mma_kernel supports H <= 48 (HM <= 3)");
    constexpr int HD = 256;
    constexpr int kTile = 32;
    constexpr int kStride = 264;   // 256 + 8 half pad -> bank-conflict-free ldmatrix.x4
    constexpr int kHMax = HM * 16;

    __shared__ __align__(16) __half kv_sh[kTile][kStride];   // 16,896 B (reused for K then V per chunk)
    __shared__ float part[4][16][kTile];                     // 8,192 B (1 M-tile at a time)
    __shared__ float p_sh[kHMax][kTile];                     // 2..6 KB
    __shared__ float sc_sh[kTile][2];                        // per-key FP8 scales for the 2 dim-groups (0..127, 128..255)
    __shared__ float mrow[kHMax], lsum[kHMax], alpha_s[kHMax];
    __shared__ float qup_s[kHMax], qdown_s[kHMax], vmax_s[2];
    __shared__ int32_t sel_sh[kTile];

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    const int grp = warp >> 1;   // 0 for dims 0..127, 1 for dims 128..255
    const int cnt = sel_cnt[t];
    const float* qt = q + (size_t) t * H * HD;
    float* ot = out + (size_t) t * H * HD;
    const int32_t* sel_t = sel + (size_t) t * topk;

    if (tid < kHMax) {
        mrow[tid] = -INFINITY;
        lsum[tid] = 0.0f;
        if (tid >= H) {
            qup_s[tid] = 0.0f;
            qdown_s[tid] = 0.0f;
        }
    }

    // 1. Per-head power-of-two prescale into FP16 normal range (1 warp per head, 1 barrier total) and pack Q fragments.
    for (int h = warp; h < H; h += 4) {
        const float* qh_row = qt + (size_t) h * HD;
        float qm = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) qm = fmaxf(qm, fabsf(qh_row[lane + i * 32]));
        qm = warp_max(qm);
        if (lane == 0) {
            if (qm > 0.0f) {
                int qe = 0;
                frexpf(qm, &qe);
                qup_s[h] = ldexpf(1.0f, 14 - qe);
                qdown_s[h] = ldexpf(scale_log2, qe - 14);
            } else {
                qup_s[h] = 0.0f;
                qdown_s[h] = 0.0f;
            }
        }
    }
    __syncthreads();

    uint32_t qh[HM][4][4];
#pragma unroll
    for (int hm = 0; hm < HM; ++hm) {
        const int h_base = hm * 16;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int h = h_base + gid + (r & 1) * 8;
                const int col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
                const float qup = h < H ? qup_s[h] : 0.0f;
                if (qup > 0.0f) {
                    const float2 x = *reinterpret_cast<const float2*>(qt + (size_t) h * HD + col);
                    qh[hm][kk][r] = m5_pack_h2(x.x * qup, x.y * qup);
                } else {
                    qh[hm][kk][r] = 0u;
                }
            }
        }
    }

    float acc[HM][8][4];   // HM M-tiles x 8 N-tiles (64 dims/warp) x 4 floats
#pragma unroll
    for (int hm = 0; hm < HM; ++hm)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[hm][j][0] = acc[hm][j][1] = acc[hm][j][2] = acc[hm][j][3] = 0.0f;

    for (int c0 = 0; c0 < cnt; c0 += kTile) {
        const int nk = min(kTile, cnt - c0);
        if (tid < kTile) {
            const int32_t p = tid < nk ? sel_t[c0 + tid] : -1;
            sel_sh[tid] = p;
            if (p >= 0) {
                sc_sh[tid][0] = k_scale[(size_t) p * 2];
                sc_sh[tid][1] = k_scale[(size_t) p * 2 + 1];
            } else {
                sc_sh[tid][0] = 0.0f;
                sc_sh[tid][1] = 0.0f;
            }
        }
        __syncthreads();

        // 2. Stage 32 FP8 K rows -> lossless FP16 kv_sh[32][264] (coalesced 16B loads, 1x across all H heads).
        for (int idx = tid; idx < kTile * 16; idx += 128) {
            const int k = idx >> 4, c16 = idx & 15;
            const int32_t p = sel_sh[k];
            uint4* dst4 = reinterpret_cast<uint4*>(&kv_sh[k][c16 * 16]);
            if (p >= 0) {
                const uint4 u = *reinterpret_cast<const uint4*>(k_cache + (size_t) p * HD + c16 * 16);
                const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const uint32_t w = uw[q4];
                    const uint32_t h0 = m5_pack_h2(e4m3fn_to_f32_mm(w & 0xFFu), e4m3fn_to_f32_mm((w >> 8) & 0xFFu));
                    const uint32_t h1 = m5_pack_h2(e4m3fn_to_f32_mm((w >> 16) & 0xFFu), e4m3fn_to_f32_mm(w >> 24));
                    reinterpret_cast<uint2*>(dst4)[q4] = make_uint2(h0, h1);
                }
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3 & 4. Per M-tile: Q . K^T into 8 KB part[4][16][32], then online softmax into p_sh[hm*16 + r][c].
#pragma unroll
        for (int hm = 0; hm < HM; ++hm) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t bf0[4], bf1[4];
                m5_ldsm_x4(bf0, &kv_sh[nt * 8 + (lane & 7)][dim0 + (lane >> 3) * 8]);
                m5_ldsm_x4(bf1, &kv_sh[nt * 8 + (lane & 7)][dim0 + 32 + (lane >> 3) * 8]);
                const int cA = nt * 8 + 2 * tig;
                const float ks0 = sc_sh[cA][grp], ks1 = sc_sh[cA + 1][grp];
                float tg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                m5_mma16816(tg, qh[hm][0], bf0);
                m5_mma16816(tg, qh[hm][1], bf0 + 2);
                m5_mma16816(tg, qh[hm][2], bf1);
                m5_mma16816(tg, qh[hm][3], bf1 + 2);
                part[warp][gid][cA] = tg[0] * ks0;
                part[warp][gid][cA + 1] = tg[1] * ks1;
                part[warp][gid + 8][cA] = tg[2] * ks0;
                part[warp][gid + 8][cA + 1] = tg[3] * ks1;
            }
            __syncthreads();
            const int r_loc = tid >> 3, sub = tid & 7;
            const int r = hm * 16 + r_loc;
            const float qd = qdown_s[r];
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = (c < nk) ? (((part[0][r_loc][c] + part[1][r_loc][c]) + part[2][r_loc][c]) + part[3][r_loc][c]) * qd
                                : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            const float m_old = mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                p_sh[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                alpha_s[r] = a;
                lsum[r] = fmaf(lsum[r], a, sum);
                mrow[r] = m_new;
            }
            __syncthreads();
        }

        // Load V scales and compute per-group max V scale so P * (vsc / vmax) * 16384 stays in [0, 16384].
        if (tid < kTile) {
            const int32_t p = sel_sh[tid];
            sc_sh[tid][0] = p >= 0 ? v_scale[(size_t) p * 2] : 0.0f;
            sc_sh[tid][1] = p >= 0 ? v_scale[(size_t) p * 2 + 1] : 0.0f;
        }
        __syncthreads();
        if (warp == 0) {
            const float vm0 = warp_max(sc_sh[lane][0]);
            const float vm1 = warp_max(sc_sh[lane][1]);
            if (lane == 0) {
                vmax_s[0] = vm0;
                vmax_s[1] = vm1;
            }
        }

        // 5. Stage 32 FP8 V rows -> lossless FP16 kv_sh[32][264].
        for (int idx = tid; idx < kTile * 16; idx += 128) {
            const int k = idx >> 4, c16 = idx & 15;
            const int32_t p = sel_sh[k];
            uint4* dst4 = reinterpret_cast<uint4*>(&kv_sh[k][c16 * 16]);
            if (p >= 0) {
                const uint4 u = *reinterpret_cast<const uint4*>(v_cache + (size_t) p * HD + c16 * 16);
                const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const uint32_t w = uw[q4];
                    const uint32_t h0 = m5_pack_h2(e4m3fn_to_f32_mm(w & 0xFFu), e4m3fn_to_f32_mm((w >> 8) & 0xFFu));
                    const uint32_t h1 = m5_pack_h2(e4m3fn_to_f32_mm((w >> 16) & 0xFFu), e4m3fn_to_f32_mm(w >> 24));
                    reinterpret_cast<uint2*>(dst4)[q4] = make_uint2(h0, h1);
                }
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 6. P . V over this warp's 64 output dims (4 j2 pairs x 2 ks tiles; 8-reg ch0/ch1 avoids >255-reg spill on HM=3).
        const float vmax = vmax_s[grp];
        const float inv_vm = vmax > 0.0f ? (32768.0f / vmax) : 0.0f;
        const float out_sc = vmax * (1.0f / 32768.0f);
#pragma unroll
        for (int hm = 0; hm < HM; ++hm) {
            const int h_base = hm * 16;
            const float a0 = alpha_s[h_base + gid], a1 = alpha_s[h_base + gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[hm][j][0] *= a0;
                acc[hm][j][1] *= a0;
                acc[hm][j][2] *= a1;
                acc[hm][j][3] *= a1;
            }
        }
        if (vmax > 0.0f) {
            const int m = lane >> 3;
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                uint32_t bv0[4], bv1[4];
                m5_ldsm_x4_t(bv0, &kv_sh[(lane & 7) + (m & 1) * 8][dim0 + (j2 * 2 + (m >> 1)) * 8]);
                m5_ldsm_x4_t(bv1, &kv_sh[16 + (lane & 7) + (m & 1) * 8][dim0 + (j2 * 2 + (m >> 1)) * 8]);
#pragma unroll
                for (int hm = 0; hm < HM; ++hm) {
                    const int h0 = hm * 16 + gid, h1 = h0 + 8;
                    float ch0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float ch1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                        const float sA0 = sc_sh[cA][grp] * inv_vm, sA1 = sc_sh[cA + 1][grp] * inv_vm;
                        const float sB0 = sc_sh[cB][grp] * inv_vm, sB1 = sc_sh[cB + 1][grp] * inv_vm;
                        const uint32_t ah[4] = {
                            m5_pack_h2(p_sh[h0][cA] * sA0, p_sh[h0][cA + 1] * sA1),
                            m5_pack_h2(p_sh[h1][cA] * sA0, p_sh[h1][cA + 1] * sA1),
                            m5_pack_h2(p_sh[h0][cB] * sB0, p_sh[h0][cB + 1] * sB1),
                            m5_pack_h2(p_sh[h1][cB] * sB0, p_sh[h1][cB + 1] * sB1),
                        };
                        const uint32_t* bv = ks == 0 ? bv0 : bv1;
                        m5_mma16816(ch0, ah, bv);
                        m5_mma16816(ch1, ah, bv + 2);
                    }
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        acc[hm][2 * j2][q4] = fmaf(ch0[q4], out_sc, acc[hm][2 * j2][q4]);
                        acc[hm][2 * j2 + 1][q4] = fmaf(ch1[q4], out_sc, acc[hm][2 * j2 + 1][q4]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hm = 0; hm < HM; ++hm) {
        const int h0 = hm * 16 + gid, h1 = h0 + 8;
        const float i0 = (h0 < H && lsum[h0] > 0.0f) ? (1.0f / lsum[h0]) : 0.0f;
        const float i1 = (h1 < H && lsum[h1] > 0.0f) ? (1.0f / lsum[h1]) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = dim0 + j * 8 + 2 * tig;
            if (h0 < H) *reinterpret_cast<float2*>(ot + (size_t) h0 * HD + d) = make_float2(acc[hm][j][0] * i0, acc[hm][j][1] * i0);
            if (h1 < H) *reinterpret_cast<float2*>(ot + (size_t) h1 * HD + d) = make_float2(acc[hm][j][2] * i1, acc[hm][j][3] * i1);
        }
    }
#else
    (void) q; (void) k_cache; (void) v_cache; (void) k_scale; (void) v_scale; (void) sel; (void) sel_cnt; (void) out; (void) H; (void) topk; (void) scale_log2;
    __trap();
#endif
}

template <int HM>
bool m5_mqa_mma_ready() {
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
                          cudaFuncGetAttributes(&fa, m5_sparse_mqa_mma_kernel<HM>) == cudaSuccess &&
                          fa.ptxVersion >= 80 && fa.binaryVersion >= 80;
        if (!good) (void) cudaGetLastError();
        st_v = good ? 1 : 2;
        ok[dev].store(st_v, std::memory_order_relaxed);
    }
    return st_v == 1;
#endif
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

// m5_route_kernel and m5_publish_kernel in one launch, plus the optional dd_strong (STRATA_M5_ROUTE_FUSED=0: the two launches).
// Warps 0..T-1 route tokens 0..T-1 in registers (E <= 32 * EPL, k <= 32, T <= 16); warps T..31 copy x -> dd_x meanwhile.
// The two kernels' picks and weights bit for bit: the lowest index at a tie, a NaN key never picked (none left: id 0 at weight
// 0), the weights summed in the picks' order.
template <int EPL, bool STRONG>
__global__ void __launch_bounds__(1024)
m5_route_publish_fused_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                              const float* __restrict__ pen, int32_t* __restrict__ ids, float* __restrict__ wts,
                              int E, int k, int T, float routed_scale, bool bias_on_logits,
                              const float* __restrict__ x, int x_n,
                              int32_t* __restrict__ dd_ids, float* __restrict__ dd_x,
                              volatile uint32_t* __restrict__ dd_seq, uint32_t* __restrict__ d_pub_cnt,
                              uint8_t* __restrict__ dd_strong, float strong_margin) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (wid < T) {
        const int t = wid;
        const float* lt = logits + (size_t) t * E;
        float sc[EPL], ky[EPL];
        uint32_t pen_mask = 0u;
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            const int e = lane + 32 * i;
            if (e < E) {
                const float lg = lt[e];
                const float s = sigmoid_f(lg);
                const float b = bias ? bias[e] : 0.0f;
                const float p = pen ? pen[e] : 0.0f;
                if constexpr (STRONG)
                    if (p > 0.0f) pen_mask |= (1u << i);
                sc[i] = s;
                ky[i] = (bias_on_logits ? lg : s) + b - p;
            } else {
                sc[i] = 0.0f;
                ky[i] = -INFINITY;
            }
        }
        int32_t* id_out = ids + (size_t) t * k;
        float* wt_out = wts + (size_t) t * k;
        int32_t* mid_out = dd_ids + (size_t) t * k;
        float my_sc = 0.0f, my_ky = -INFINITY;
        int my_id = 0;
        for (int j = 0; j < k; ++j) {
            float bv = -INFINITY, bs = 0.0f;
            int be = E;
#pragma unroll
            for (int i = 0; i < EPL; ++i) {
                const int e = lane + 32 * i;
                if (e < E && (ky[i] > bv || (ky[i] == bv && e < be))) {
                    bv = ky[i];
                    bs = sc[i];
                    be = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov;
                    bs = os;
                    be = oe;
                }
            }
            if (be < E && (be & 31) == lane) {
#pragma unroll
                for (int i = 0; i < EPL; ++i)
                    if (i == (be >> 5)) ky[i] = -INFINITY;
            }
            if (lane == j) {
                my_id = be < E ? be : 0;
                my_sc = be < E ? bs : 0.0f;
                if constexpr (STRONG) my_ky = bv;
                id_out[j] = my_id;
                mid_out[j] = my_id;
            }
        }
        // Exact ascending j = 0..k-1 FP32 summation matching m5_route_kernel
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) sum += __shfl_sync(0xFFFFFFFFu, my_sc, j);
        const float inv = sum > 0.0f ? (routed_scale / sum) : 0.0f;
        if (lane < k) wt_out[lane] = my_sc * inv;

        if constexpr (STRONG) {
            uint8_t is_strong = 1u;
            if (pen != nullptr) {
                float r_res = -INFINITY;
#pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    const int e = lane + 32 * i;
                    if (e < E && ((pen_mask >> i) & 1u) == 0u && ky[i] > r_res) r_res = ky[i];
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) r_res = fmaxf(r_res, __shfl_xor_sync(0xFFFFFFFFu, r_res, off));
                if (lane < k) {
                    const float op = pen[my_id];
                    is_strong = (op > 0.0f || (my_ky - r_res > strong_margin)) ? 1u : 0u;
                }
            }
            if (lane < k) dd_strong[(size_t) t * k + lane] = is_strong;
        }
    } else if (x && dd_x && x_n > 0) {
        const int c_tid = tid - T * 32;
        const int c_nt = (32 - T) * 32;
        if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(dd_x)) & 15u) == 0 && (x_n & 3) == 0) {
            const float4* __restrict__ xs = reinterpret_cast<const float4*>(x);
            float4* __restrict__ xd = reinterpret_cast<float4*>(dd_x);
            const int n4 = x_n >> 2;
            for (int i = c_tid; i < n4; i += c_nt) xd[i] = xs[i];
        } else {
            for (int i = c_tid; i < x_n; i += c_nt) dd_x[i] = x[i];
        }
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t next = *d_pub_cnt + 1u;
        *d_pub_cnt = next;
        *dd_seq = next;
        __threadfence_system();
    }
}

/// Warp-per-token unpenalized strong-need marker for Mistral 5 (STRATA_SSD_STRONG_LEARN=1):
/// exact same selection score as m5_route_kernel without route-bias penalty (pen = 0).
template <int EPL>
__global__ void __launch_bounds__(128)
m5_strong_mark_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                      int E, int k, int T, float margin, bool bias_on_logits, uint8_t* __restrict__ mark) {
    const int t = (int) blockIdx.x * 4 + ((int) threadIdx.x >> 5);
    if (t >= T) return;   // warp-uniform
    const int lane = (int) threadIdx.x & 31;
    const float* lg = logits + (size_t) t * E;
    float sw[EPL];
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const int e = lane + 32 * i;
        if (e < E) {
            const float x = lg[e];
            const float base = bias_on_logits ? x : sigmoid_f(x);
            sw[i] = bias ? (base + bias[e]) : base;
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

__global__ void m5_wave_accum_rows_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ inv,
                                          const float* __restrict__ w, float* __restrict__ acc,
                                          int n, int k, bool add_to_acc) {
    const int col = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (col >= n) return;
    const int t = (int) blockIdx.y;
    const int32_t* it = inv + (size_t) t * k;
    const float* wt = w + (size_t) t * k;
    float sum = add_to_acc ? acc[(size_t) t * n + col] : 0.0f;
    for (int j = 0; j < k; ++j) {
        const int32_t sl = it[j];
        if (sl >= 0) sum += wt[j] * Dm[(size_t) sl * n + col];
    }
    acc[(size_t) t * n + col] = sum;
}

__global__ void m5_wave_group_accum_kernel(const float* __restrict__ dm,
                                           const int32_t* __restrict__ active_gt,
                                           const int32_t* __restrict__ g_off,
                                           const int32_t* __restrict__ g_row,
                                           const float* __restrict__ g_wt,
                                           float* __restrict__ hml_win,
                                           int nx) {
    const int u = (int) blockIdx.x;
    const int d = (int) blockIdx.y * 256 + (int) threadIdx.x;
    if (d >= nx) return;
    const int r0 = g_off[u];
    const int r1 = g_off[u + 1];
    const int gt = active_gt[u];
    float* dst = hml_win + (size_t) gt * nx;
    float acc = dst[d];
    for (int r = r0; r < r1; ++r) acc += g_wt[r] * dm[(size_t) g_row[r] * nx + d];
    dst[d] = acc;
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
    // the register-held variant (the same bits; STRATA_M5_WIDE_READ_REG=0: the loop kernel) where it fits.  Three streams wider
    // than 4,096 (Mistral 5 Flash) take the float4 kernel, which adds the squares in another order: its last bits can differ
    // from the loop kernel's
    static const bool reg_off = [] { const char* e = std::getenv("STRATA_M5_WIDE_READ_REG"); return e && e[0] == '0'; }();
    const bool f4_aligned = ((n & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);
    if (!reg_off && S <= 4 && n <= 256 * 16)
        m5_wide_read_rms_reg_kernel<16, 4><<<(unsigned) T, 256, 0, st(stream)>>>(streams, read_logit, norm_w, out, n, S, eps);
    else if (!reg_off && S == 3 && f4_aligned && n <= 512 * 4 * 3)
        m5_wide_read_rms_s3_f4_kernel<3><<<(unsigned) T, 512, 0, st(stream)>>>(streams, read_logit, norm_w, out, n, eps);
    else if (!reg_off && S <= 4 && n <= 256 * 24)
        m5_wide_read_rms_reg_kernel<24, 4><<<(unsigned) T, 256, 0, st(stream)>>>(streams, read_logit, norm_w, out, n, S, eps);
    else
        m5_wide_read_rms_kernel<<<(unsigned) T, 256, 0, st(stream)>>>(streams, read_logit, norm_w, out, n, S, eps);
    check_launch("m5_wide_read_rms");
}

void m5_wide_write(float* streams, const float* update, const float* extra_update,
                   const float* write_logit, const float* ret_logit, float max_forget,
                   int T, int n, int S, void* stream) {
    if (T <= 0 || n <= 0 || S <= 0) return;
    const bool f4_ok = S == 3 && (n & 3) == 0 && T <= 65535 &&   // (T is the grid's y)
                       (reinterpret_cast<uintptr_t>(streams) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(update) & 15u) == 0 &&
                       (!extra_update || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0);
    if (f4_ok) {
        const int n4 = n >> 2;
        const dim3 g(grid_of(n4, 256), (unsigned) T);
        m5_wide_write_s3_f4_kernel<<<g, 256, 0, st(stream)>>>(
            streams, update, extra_update, write_logit, ret_logit, max_forget, n4);
    } else {
        m5_wide_write_kernel<<<grid_of((int64_t) T * n, 256), 256, 0, st(stream)>>>(
            streams, update, extra_update, write_logit, ret_logit, max_forget, T, n, S);
    }
    check_launch("m5_wide_write");
}

void m5_clamped_relu2(const float* in, float* out, int64_t n, float clamp_scale, void* stream) {
    if (n <= 0) return;
    const float inv = clamp_scale > 0.0f ? (1.0f / clamp_scale) : 0.0f;
    m5_clamped_relu2_kernel<<<grid_of(n, 256), 256, 0, st(stream)>>>(in, out, n, clamp_scale, inv);
    check_launch("m5_clamped_relu2");
}

void m5_clamped_relu2_strided(const float* in, int64_t in_ld, float* out, int64_t out_ld,
                              int rows, int cols, float clamp_scale, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const float inv = clamp_scale > 0.0f ? (1.0f / clamp_scale) : 0.0f;
    m5_clamped_relu2_strided_kernel<<<grid_of((int64_t) rows * cols, 256), 256, 0, st(stream)>>>(
        in, in_ld, out, out_ld, rows, cols, clamp_scale, inv);
    check_launch("m5_clamped_relu2_strided");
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

void m5_clamped_relu2_quant_mmq_d4(const float* in, int64_t in_ld, void* out_mmq_q8_1,
                                   int rows, int cols, float clamp_scale, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols & 3) throw std::runtime_error("m5_clamped_relu2_quant_mmq_d4: cols must be a multiple of 4");   // (a thread takes 4)
    const int ne0 = ((cols + 511) / 512) * 512;
    const dim3 g((unsigned) rows, (unsigned) (ne0 / 512));
    const float inv = clamp_scale > 0.0f ? (1.0f / clamp_scale) : 0.0f;
    const bool f4 = (in_ld & 3) == 0 && (reinterpret_cast<uintptr_t>(in) & 15u) == 0;
    if (f4)
        m5_clamped_relu2_quant_mmq_d4_kernel<true><<<g, 128, 0, st(stream)>>>(
            in, in_ld, static_cast<BlockQ81MmqD4*>(out_mmq_q8_1), rows, cols, ne0, clamp_scale, inv);
    else
        m5_clamped_relu2_quant_mmq_d4_kernel<false><<<g, 128, 0, st(stream)>>>(
            in, in_ld, static_cast<BlockQ81MmqD4*>(out_mmq_q8_1), rows, cols, ne0, clamp_scale, inv);
    check_launch("m5_clamped_relu2_quant_mmq_d4");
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

bool m5_gdp_fused_decode(const float* mixed_qkv, const float* conv_w, float* conv_state, float* conv_snap,
                         const float* decay, const float* beta_logits, const float* a_log, const float* dt_bias,
                         float* ssm_state, float* ssm_snap, const float* gate, const float* o_norm_w, float* out,
                         int H, int Dk, int Dv, int n_hh, int K_conv, float decay_lb, float eps,
                         int T, bool keep, void* stream) {
    static const bool fused_off = [] { const char* e = std::getenv("STRATA_M5_GDP_FUSED"); return e && e[0] == '0'; }();
    if (fused_off || T <= 0 || T > 8 || H <= 0 || Dk != 128 || Dv != 64 || K_conv != 4 || n_hh < 1 || n_hh > 4)
        return false;
    m5_gdp_fused_decode_kernel<<<(unsigned) H, 512, 0, st(stream)>>>(
        mixed_qkv, conv_w, conv_state, conv_snap, decay, beta_logits, a_log, dt_bias,
        ssm_state, ssm_snap, gate, o_norm_w, out, H, n_hh, decay_lb, eps, T, keep);
    check_launch("m5_gdp_fused_decode");
    return true;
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

namespace {
/// A call that ends with an exception (a launch refused) may leave counts in the selection's workspace, which the next call
/// would add to: cleared on the way out.
struct SelWsGuard {
    void* ws;
    int T;
    void* stream;
    int live = std::uncaught_exceptions();
    ~SelWsGuard() {
        if (!ws || std::uncaught_exceptions() <= live) return;
        cudaMemsetAsync(ws, 0, (size_t) std::min(T, (int) kSelMcRows) * kSelWsWords * sizeof(uint32_t), st(stream));
        (void) cudaGetLastError();
    }
};
void m5_idx_select_impl(const float* scores_buf, int32_t* sel, int32_t* sel_cnt, int T, int topk, int64_t max_ctx,
                        int64_t pos0, const int64_t* gpos, void* stream, void* ws, bool pass0_fused) {
    if (T <= 0) return;
    // the deterministic selection (ascending positions; STRATA_M5_SELECT_DET=0: the old kernel) where its loads fit; rows past
    // kSelMcMin positions over several blocks with a workspace (STRATA_M5_SELECT_MC=0: one block a row)
    static const bool det_off = [] { const char* e = std::getenv("STRATA_M5_SELECT_DET"); return e && e[0] == '0'; }();
    static const bool mc_off = [] { const char* e = std::getenv("STRATA_M5_SELECT_MC"); return e && e[0] == '0'; }();
    const bool aligned = (max_ctx % 128) == 0 && (reinterpret_cast<uintptr_t>(scores_buf) & 15u) == 0;
    const int64_t vis_max = gpos ? max_ctx : std::min<int64_t>(max_ctx, pos0 + T);   // in a graph: any length up to max_ctx
    const int64_t mc_thr = pass0_fused ? kSelMcMin : (T > 8 ? (int64_t) 262144 : kSelMcMin);
    if (!det_off && aligned && !mc_off && ws && T <= kSelMcRows && vis_max > mc_thr) {
        int C = std::max(1, std::min(kSelMcMaxC, (2 * m5_sm_count() + T - 1) / T));   // ~2 blocks an SM over the rows
        if (!gpos) C = (int) std::max<int64_t>(1, std::min<int64_t>(C, vis_max / 8192));   // >= 8,192 positions a block
        const dim3 grid((unsigned) C, (unsigned) T);
        uint32_t* w = static_cast<uint32_t*>(ws);
        if (pass0_fused) {
            m5_sel_mc_pass0_fin_kernel<<<dim3(1u, (unsigned) T), 1024, 0, st(stream)>>>(
                scores_buf, sel, sel_cnt, w, topk, max_ctx, pos0, gpos);
            for (int pass = 1; pass < 3; ++pass)
                m5_sel_mc_hist_kernel<<<grid, 1024, 0, st(stream)>>>(
                    scores_buf, sel, sel_cnt, w, topk, max_ctx, pos0, gpos, pass, true);
        } else {
            for (int pass = 0; pass < 3; ++pass)
                m5_sel_mc_hist_kernel<<<grid, 1024, 0, st(stream)>>>(
                    scores_buf, sel, sel_cnt, w, topk, max_ctx, pos0, gpos, pass, false);
        }
        m5_sel_mc_count_kernel<<<grid, 1024, 0, st(stream)>>>(scores_buf, w, max_ctx, pos0, gpos, pass0_fused);
        m5_sel_mc_emit_kernel<<<grid, 1024, 0, st(stream)>>>(scores_buf, sel, sel_cnt, w, topk, max_ctx, pos0, gpos, pass0_fused);
    } else if (!det_off && aligned)
        m5_idx_select_det_kernel<<<(unsigned) T, 1024, 0, st(stream)>>>(scores_buf, sel, sel_cnt, T, topk, max_ctx, pos0, gpos);
    else
        m5_idx_select_kernel<<<(unsigned) T, 256, 0, st(stream)>>>(scores_buf, sel, sel_cnt, T, topk, max_ctx, pos0, gpos);
    check_launch("m5_idx_select");
}
}  // namespace

void m5_idx_select(const float* scores_buf, int32_t* sel, int32_t* sel_cnt, int T, int topk, int64_t max_ctx,
                   int64_t pos0, const int64_t* gpos, void* stream, void* ws) {
    SelWsGuard guard{ws, T, stream};
    m5_idx_select_impl(scores_buf, sel, sel_cnt, T, topk, max_ctx, pos0, gpos, stream, ws, false);
}

void m5_idx_scores_topk(const float* iq, const float* iw, const void* ik_cache_q, const float* ik_cache_s,
                        float* scores_buf, int32_t* sel, int32_t* sel_cnt,
                        int T, int IH, int ID, int topk, int64_t max_ctx,
                        int64_t pos0, const int64_t* gpos, bool fp8, void* stream, void* sel_ws) {
    if (T <= 0) return;
    SelWsGuard guard{sel_ws, T, stream};
    // Upper bound on visible rows when pos0 is known on host (gpos == nullptr); for CUDA graph (gpos != nullptr),
    // launch over max_ctx so the captured grid covers any runtime context length (kernel returns early if m >= vis).
    const int64_t span = gpos ? max_ctx : std::min<int64_t>(max_ctx, pos0 + T);
    static const bool det_off = [] { const char* e = std::getenv("STRATA_M5_SELECT_DET"); return e && e[0] == '0'; }();
    static const bool mc_off = [] { const char* e = std::getenv("STRATA_M5_SELECT_MC"); return e && e[0] == '0'; }();
    static const bool prune_off = [] { const char* e = std::getenv("STRATA_M5_SEL_PRUNE"); return e && e[0] == '0'; }();
    const bool aligned = (max_ctx % 128) == 0 && (reinterpret_cast<uintptr_t>(scores_buf) & 15u) == 0;
    uint32_t* fuse_ws = (!prune_off && !det_off && !mc_off && sel_ws && aligned &&
                         T <= kSelMcRows && span > kSelMcMin && max_ctx <= (int64_t) kSelMaxTiles * 256)
                            ? static_cast<uint32_t*>(sel_ws)
                            : nullptr;
    bool pass0_fused = false;
    if (gpos || span > topk) {
        const unsigned gx = (unsigned) std::min<int64_t>(1024, std::max<int64_t>(1, (span + 7) / 8));
        const dim3 gs(gx, (unsigned) T);
        // Opt-in STRATA_M5_IDX_MMA=1: FP16 tensor-core indexer on prompt blocks, with 8 heads (Flash) on decode windows of two rows
        // and more too (FP8 inputs held exactly, FP32 accumulation, sm_80+; not the default's bits: the selected blocks can change).
        // Default: the 4-lane kernel for 4 heads x 128 FP8 dims (the same bits; STRATA_M5_IDX_SCORES_KG=0: the 32-lane kernels),
        // else the unrolled kernel for 4 heads (the same bits; STRATA_M5_IDX_SCORES_U=0: the loop kernel).
        static const bool mma_on = [] { const char* e = std::getenv("STRATA_M5_IDX_MMA"); return e && e[0] == '1'; }();
        static const bool kg_off = [] { const char* e = std::getenv("STRATA_M5_IDX_SCORES_KG"); return e && e[0] == '0'; }();
        static const bool u_off = [] { const char* e = std::getenv("STRATA_M5_IDX_SCORES_U"); return e && e[0] == '0'; }();
        if (mma_on && fp8 && (IH == 8 || (IH == 4 && gpos == nullptr)) && ID == 128 && T >= (IH == 8 ? 2 : 4) &&
            (reinterpret_cast<uintptr_t>(iq) & 7u) == 0 && (reinterpret_cast<uintptr_t>(ik_cache_q) & 15u) == 0 &&
            (IH == 4 ? m5_mma_launch<4>(iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, topk, max_ctx, span, pos0, gpos, st(stream), fuse_ws)
                     : m5_mma_launch<8>(iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, topk, max_ctx, span, pos0, gpos, st(stream), fuse_ws))) {
            pass0_fused = fuse_ws != nullptr;
        } else if (!kg_off && fp8 && (IH == 4 || IH == 8) && ID == 128 && T <= kM5KgRows && (reinterpret_cast<uintptr_t>(ik_cache_q) & 15u) == 0 &&
            (IH == 4 ? m5_kg_launch<4>(iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, topk, max_ctx, span, pos0, gpos, st(stream), fuse_ws)
                     : m5_kg_launch<8>(iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, topk, max_ctx, span, pos0, gpos, st(stream), fuse_ws))) {
            pass0_fused = fuse_ws != nullptr;
        } else if (!u_off && IH == 4 && ID <= 128)
            m5_idx_scores_u_kernel<4><<<gs, 256, 0, st(stream)>>>(
                iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, ID, topk, max_ctx, pos0, gpos, fp8);
        else if (!u_off && IH == 8 && ID <= 128)
            m5_idx_scores_u_kernel<8><<<gs, 256, 0, st(stream)>>>(
                iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, ID, topk, max_ctx, pos0, gpos, fp8);
        else
            m5_idx_scores_kernel<<<gs, 256, 0, st(stream)>>>(
                iq, iw, ik_cache_q, ik_cache_s, scores_buf, T, IH, ID, topk, max_ctx, pos0, gpos, fp8);
        check_launch("m5_idx_scores");
    }
    m5_idx_select_impl(scores_buf, sel, sel_cnt, T, topk, max_ctx, pos0, gpos, stream, sel_ws, pass0_fused);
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
    // Opt-in STRATA_M5_MQA_MMA=1: FP16 Tensor-Core Sparse MQA prefill (sm_80+, FP8 KV, HD=256, 16 <= H <= 48, sp=1).
    static const bool mqa_mma_on = [] { const char* e = std::getenv("STRATA_M5_MQA_MMA"); return e && e[0] == '1'; }();
    if (mqa_mma_on && sp == 1 && fp8_kv && H >= 16 && H <= 48 &&
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(out)) & 7u) == 0 &&
        ((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 15u) == 0) {
        const int hm = (H + 15) / 16;
        const float scale_log2 = scale * 1.4426950408889634f;
        const bool ok = hm == 1 ? m5_mqa_mma_ready<1>() : (hm == 2 ? m5_mqa_mma_ready<2>() : m5_mqa_mma_ready<3>());
        if (ok) {
            if (hm == 1)
                m5_sparse_mqa_mma_kernel<1><<<(unsigned) T, 128, 0, st(stream)>>>(
                    q, static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
                    k_scale, v_scale, sel, sel_cnt, out, H, topk, scale_log2);
            else if (hm == 2)
                m5_sparse_mqa_mma_kernel<2><<<(unsigned) T, 128, 0, st(stream)>>>(
                    q, static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
                    k_scale, v_scale, sel, sel_cnt, out, H, topk, scale_log2);
            else
                m5_sparse_mqa_mma_kernel<3><<<(unsigned) T, 128, 0, st(stream)>>>(
                    q, static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
                    k_scale, v_scale, sel, sel_cnt, out, H, topk, scale_log2);
            check_launch("m5_sparse_mqa_mma");
            return;
        }
    }
    // 8 keys a tile (the same bits; STRATA_M5_MQA_TILE=0: one key at a time). Prompt rows (no split-K): 16 query heads a
    // block where H > 8 - each selected key gathered and dequantized once for all heads, each head's dot, softmax and sums as
    // before: the same bits (STRATA_M5_MQA_HEADS16=0: 8 heads a block)
    static const bool tile_off = [] { const char* e = std::getenv("STRATA_M5_MQA_TILE"); return e && e[0] == '0'; }();
    static const bool h16_off = [] { const char* e = std::getenv("STRATA_M5_MQA_HEADS16"); return e && e[0] == '0'; }();
    // 16 query heads/block shares each selected KV row across 16 heads (3x vs 5x KV reads on Flash's 40 heads) whenever
    // the grid has enough blocks to keep the GPU busy (always for prompt sp==1; for split-K decode when >= 48 CTAs).
    const int hb = (!h16_off && !tile_off && H > 8 &&
                    (sp == 1 || (int64_t) sp * ((H + 15) / 16) * T >= 48))
                       ? 16
                       : 8;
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

void m5_strong_mark(const float* logits, const float* bias, int E, int k, int T, float margin,
                    bool bias_on_logits, uint8_t* mark, void* stream) {
    if (E < 2 || E > 1024 || k < 1 || k >= 32 || k >= E)
        throw std::runtime_error("m5_strong_mark: 1 <= k < 32, k < E <= 1024");
    if (T <= 0) return;
    const unsigned nb = (unsigned) ((T + 3) / 4);
    if (E <= 512)
        m5_strong_mark_kernel<16><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, T, margin, bias_on_logits, mark);
    else
        m5_strong_mark_kernel<32><<<nb, 128, 0, st(stream)>>>(logits, bias, E, k, T, margin, bias_on_logits, mark);
    check_launch("m5_strong_mark");
}

void m5_route_publish(const float* logits, const float* bias, const float* pen,
                      int32_t* ids, float* wts, int E, int k, int T,
                      float routed_scale, bool bias_on_logits,
                      const float* x_lat, int x_n,
                      int32_t* dd_ids, float* dd_x, volatile uint32_t* dd_seq, uint32_t* d_pub_cnt, void* stream,
                      uint8_t* dd_strong, float strong_margin) {
    // one launch for a window (STRATA_M5_ROUTE_FUSED=0: the two, the same bits - but for dd_strong, which only this kernel writes)
    static const bool fused_off = [] { const char* e = std::getenv("STRATA_M5_ROUTE_FUSED"); return e && e[0] == '0'; }();
    if ((!fused_off || dd_strong) && T >= 1 && T <= 16 && E >= 1 && E <= 1024 && k >= 1 && k <= 32) {
        const bool st_on = dd_strong != nullptr;
        if (E <= 512) {
            if (st_on)
                m5_route_publish_fused_kernel<16, true><<<1, 1024, 0, st(stream)>>>(
                    logits, bias, pen, ids, wts, E, k, T, routed_scale, bias_on_logits,
                    x_lat, x_n, dd_ids, dd_x, dd_seq, d_pub_cnt, dd_strong, strong_margin);
            else
                m5_route_publish_fused_kernel<16, false><<<1, 1024, 0, st(stream)>>>(
                    logits, bias, pen, ids, wts, E, k, T, routed_scale, bias_on_logits,
                    x_lat, x_n, dd_ids, dd_x, dd_seq, d_pub_cnt, nullptr, 0.0f);
        } else {
            if (st_on)
                m5_route_publish_fused_kernel<32, true><<<1, 1024, 0, st(stream)>>>(
                    logits, bias, pen, ids, wts, E, k, T, routed_scale, bias_on_logits,
                    x_lat, x_n, dd_ids, dd_x, dd_seq, d_pub_cnt, dd_strong, strong_margin);
            else
                m5_route_publish_fused_kernel<32, false><<<1, 1024, 0, st(stream)>>>(
                    logits, bias, pen, ids, wts, E, k, T, routed_scale, bias_on_logits,
                    x_lat, x_n, dd_ids, dd_x, dd_seq, d_pub_cnt, nullptr, 0.0f);
        }
        check_launch("m5_route_publish (fused)");
        return;
    }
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

void m5_wave_accum_rows(const float* Dm, const int32_t* inv, const float* weights, float* acc,
                        int n, int k, int T, bool add_to_acc, void* stream) {
    if (T <= 0 || n <= 0 || k <= 0) return;
    constexpr int kMaxY = 65535;   // (a launch's largest grid in y)
    for (int t0 = 0; t0 < T; t0 += kMaxY) {
        const dim3 g(grid_of(n, 256), (unsigned) std::min(T - t0, kMaxY));
        m5_wave_accum_rows_kernel<<<g, 256, 0, st(stream)>>>(Dm, inv + (size_t) t0 * k, weights + (size_t) t0 * k,
                                                             acc + (size_t) t0 * n, n, k, add_to_acc);
        check_launch("m5_wave_accum_rows");
    }
}

void m5_wave_group_accum(const float* dm, const int32_t* active_gt, const int32_t* g_off,
                         const int32_t* g_row, const float* g_wt, float* hml_win,
                         int n_active, int nx, void* stream) {
    if (n_active <= 0 || nx <= 0) return;
    const dim3 g((unsigned) n_active, grid_of(nx, 256));
    m5_wave_group_accum_kernel<<<g, 256, 0, st(stream)>>>(dm, active_gt, g_off, g_row, g_wt, hml_win, nx);
    check_launch("m5_wave_group_accum");
}

}  // namespace strata::x
