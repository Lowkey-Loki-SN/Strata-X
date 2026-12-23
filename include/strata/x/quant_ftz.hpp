// include/strata/x/quant_ftz.hpp - the arithmetic of the activation quantisers built with -use_fast_math, for kernels that
// are not.
//
// ggml-cuda's MMQ library (quantize_mmq_q8_1) and native_mmvq.cu (native_quantize_q8_1) are compiled with -use_fast_math:
// approximate division, denormals flushed to zero.  A kernel that does an expert's activation and that quantiser in one
// launch lives in a file compiled without it (the activation's tanhf / expf are the exact ones), where `/` is the correctly
// rounded division: a scale one unit in the last place off, now and then another quantized value.  These are the
// quantisers' own PTX instructions, so the fused kernels write the bytes the two launches do.  The adds and multiplies name
// their rounding (.rn), which keeps ptxas from contracting the activation's last product into the sum's first add.
//
// The AMD build (STRATA_HIP_GFX906) compiles the quantisers without fast math: there each of these is the plain operation,
// contraction off for the same reason.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace strata::x::qftz {

__device__ __forceinline__ float abs_(const float a) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return fabsf(a);
#else
    float r;
    asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
#endif
}
__device__ __forceinline__ float max_(const float a, const float b) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return fmaxf(a, b);
#else
    float r;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}
__device__ __forceinline__ float add_(const float a, const float b) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return a + b;
#else
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}
__device__ __forceinline__ float mul_(const float a, const float b) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return a * b;
#else
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}
/// a / b as -use_fast_math compiles it (a times the approximate reciprocal of b)
__device__ __forceinline__ float div_(const float a, const float b) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return a / b;
#else
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}
/// 1 / b as -use_fast_math compiles it
__device__ __forceinline__ float rcp_(const float b) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return 1.0f / b;
#else
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
    return r;
#endif
}
/// amax / 127, the q8_1 block's scale: a division by a constant (ptxas multiplies by the rounded 1 / 127, as there)
__device__ __forceinline__ float div127_(const float a) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return a / 127.0f;
#else
    float r;
    asm("div.approx.ftz.f32 %0, %1, 0f42FE0000;" : "=f"(r) : "f"(a));
    return r;
#endif
}
/// (int8_t) roundf(v * d_inv), as quantize_mmq_q8_1 writes it: no clamp, and a NaN gives 0 (an all-zero block: 0 * inf)
__device__ __forceinline__ int8_t mmq_q(const float v, const float d_inv) {
    return (int8_t) (int) roundf(mul_(v, d_inv));
}

}  // namespace strata::x::qftz
