// include/strata/kernels/cpu/kq_avx2.hpp - AVX-2 multi-token dot products for Unsloth UD-Q4_K_XL's expert formats
// (Q4_K gate/up against Q8_K activations; Q5_1 down against Q8_1, Q8_0 down against Q8_0), bit-exact against
// ggml-cpu's AVX2 vec_dot for every token.  See src/kernels/cpu/kq_avx2.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Q4_K (12), Q5_1 (7), Q8_0 (8).
bool kq256_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void kq256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// AVX-512BW multi-token Q2_K (type 10) against Q8_K activations, bit-exact against ggml_vec_dot_q2_K_q8_K for every
/// token (mx_avx512.cpp; opt-in STRATA_Q2K_MT=1).  Callers gate on cpu_avx512bw_ok().
void q2k512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1);
void q2k512_gu_rows(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float swiglu_limit);

/// AVX-512BW multi-token Q3_K (type 11) against Q8_K activations, bit-exact against ggml_vec_dot_q3_K_q8_K for every
/// token (mx_avx512.cpp; opt-in STRATA_Q3K_MT=1).  Callers gate on cpu_avx512bw_ok().
void q3k512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1);
void q3k512_gu_rows(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float swiglu_limit);
// Opt-in STRATA_Q3K_MT=2: each block's integer sum exact, through BlockQ8K::bsums; the blocks' floats add up in another order
// than ggml's, so the last bits can differ (STRATA_Q3K_MT=1 has ggml's).
void q3k512_rows_bsums(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                       int r0, int r1);
void q3k512_gu_rows_bsums(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const void* const* act, int nt,
                          float* const* ff, int r0, int r1, float swiglu_limit);

/// out[r] = w_r . x for BF16 rows (bits), fp32 x: the routing-aware prefetch's router (an estimate only).
void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out);
/// The same for `nt` <= 8 tokens (x: nt rows of cols, cols % 8 == 0), out[t * rows + r].
void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

}  // namespace strata::kernels::cpu
