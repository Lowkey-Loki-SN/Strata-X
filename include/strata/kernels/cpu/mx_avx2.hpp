// include/strata/kernels/cpu/mx_avx2.hpp - moex: AVX-2 multi-token dot products for MXFP4 rows (the routed experts of
// the MXFP4 releases: DeepSeek-V4-Flash, MiMo-V2.6, gpt-oss) against Q8_0 activations, bit-exact against ggml-cpu's
// AVX2 ggml_vec_dot_mxfp4_q8_0 for every token.  See src/kernels/cpu/mx_avx2.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// out[t][r] = w_r . a[t] for rows [r0, r1): MXFP4 rows of `n` values (n % 32 == 0), `row_bytes` apart; a[t] are Q8_0
/// rows of n values; 1 <= nt <= 8.  Each block's nibbles are looked up once for all nt tokens.
void mx256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                int r1);

/// The same with AVX-512BW (mx_avx512.cpp): two blocks per zmm, the weights offset to unsigned with an exact per-lane
/// correction; bitwise equal per token to ggml-cpu's AVX2 dot.  Callers gate on cpu_avx512bw_ok().
void mx512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                int r1);

/// Fused AVX-512BW gate+up + activation for MXFP4 rows (packs activations once across [r0, r1) for both gate and up;
/// opt-in STRATA_MX512_V=2, bit-exact with ggml-cpu).  Callers gate on cpu_avx512bw_ok().
void mx512_gu_rows(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1, float swiglu_limit);

/// Fused AVX-512BW non-gated w1 + Clamped-ReLU^2 activation for MXFP4 rows (Mistral 5; STRATA_MX512_V=2).
/// Default: the scalar path's std::tanh, the same bits; opt-in STRATA_M5_AVX512_TANH=1: a 16-wide tanh whose last bits differ.
void mx512_nongated_rows(const uint8_t* w1, size_t row_bytes, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float relu2_clamp);

/// Fused AVX-512BW non-gated w1 + Clamped-ReLU^2 -> Q8_0 down activation blocks for 32-row-aligned [r0, r1).
/// Writes Q8_0 blocks [r0/32, r1/32) directly into hq[t], skipping the float intermediate buffer and quantize pass.
void mx512_nongated_rows_q8(const uint8_t* w1, size_t row_bytes, int n, const void* const* act, int nt,
                            void* const* hq, int r0, int r1, float relu2_clamp);

/// Shared env-var probes for MXFP4 AVX-512 dispatch (parsed once in native_expert.cpp, outside AVX-512 TUs).
bool mx512_enabled() noexcept;
int mx512_min_tokens() noexcept;
int mx512_version() noexcept;
bool m5_avx512_tanh_enabled() noexcept;
bool mx512_fast_glu_enabled() noexcept;

/// AVX-512F Q8_K activation quantizer (bit-exact with q8k_quant_avx2 / ggml-cpu). Callers gate on cpu_avx512bw_ok().
void q8k_quant_avx512(const float* x, void* vy, int64_t k);

/// Pre-pack a layer's shared quantized activations (Q8_K or Q8_0) once on the host so all workers and WAIT_ANY waves
/// reuse the exact same packed blocks without 20x per-thread repacking. Callers gate on cpu_avx512bw_ok().
void mx512_shared_pack_set(int act_type, const void* const* act, int nt, int n);
void mx512_shared_pack_clear();

}  // namespace strata::kernels::cpu
