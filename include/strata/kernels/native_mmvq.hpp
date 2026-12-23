#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, sm_120 generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
// (plan v0.3 P3). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

// moex: Q2_K (ggml type 10), the pinned vec_dot_q2_K_q8_1 arithmetic; same contract as the Q3_K pair.
void native_q2_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);
void native_q2_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);
void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

/// STRATA_Q8_PACKED=1 (opt-in): a lossless load-time repack of a Q8_0 matrix into a qs plane (n_out x n_in int8)
/// followed by a d plane (n_out x n_in / 32 fp16), the same bytes (34 per 32 values). A registered matrix's
/// native_q8_0_mmvq calls (keyed by its GGUF-layout device pointer, which stays valid for the prompt path) read the
/// packed copy instead; every output is bitwise equal to the GGUF-layout kernels.
bool native_q8_0_packed_enabled();
bool native_q8_0_packed_eligible(int n_in, int n_out);
void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out);
void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out);
void native_q8_0_packed_unregister(const void* gguf_weights);

/// STRATA_Q6_PACKED=1 (opt-in): a packed copy of a Q6_K matrix (the output heads) - the same bytes as ql / qh /
/// scales / d planes - that native_q6_k_mmvq calls on `weights` read instead (bitwise equal outputs). The copy is
/// owned here: native_q6_k_pack builds it from the device matrix (false: not eligible or failed; nothing changes),
/// native_q6_k_unpack frees it. STRATA_Q6P_SELFTEST=1 checks it bitwise and times it at load.
bool native_q6_k_packed_enabled();
bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what);
void native_q6_k_unpack(const void* weights);

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

/// moex - GROUPED launch for the VRAM expert tier's hits (see native_mmvq.cu): one launch over all (token, expert) pairs.
/// Pair p reads the slot `slot[p]` of the tier's array (slot_base + slot * slot_bytes; < 0: the pair does nothing), the
/// matrix at byte offset `w_off` inside it, against activation column p / pairs_per_col of `x_q8_1`, and writes n_out
/// floats at y + p * y_pair.  y2 != nullptr: the matrix at `w2_off` (same shape) too, into y2 + p * y2_pair (gate + up).
/// Bitwise equal to a single-column native_mmvq call per pair.  `slot` is DEVICE memory: capturable.
/// moex: an engine's default for short rows (blocks_per_row * threads a block <= 64) at STRATA_MMVQ_GROUPED_ROWS=8: two rows
/// side by side in a block - the same bits (Mistral 5's latent experts: 768-input rows). STRATA_MMVQ_GROUPED_PACK=0/1 overrides.
void native_mmvq_grouped_pack_default(bool on) noexcept;
/// moex: an engine's default for MXFP4 rows below one full iteration of blocks in the grouped kernels (Mistral 5: on;
/// the other families keep the rule as it was); STRATA_MMVQ_GROUPED_SHORT=0/1 overrides
void native_mmvq_grouped_short_default(bool on) noexcept;
bool native_mmvq_grouped_supported(int ggml_type, int n_in) noexcept;
void native_mmvq_grouped(int ggml_type, const uint8_t* slot_base, std::size_t slot_bytes, std::size_t w_off,
                         std::size_t w2_off, const int32_t* slot, const void* x_q8_1, int pairs_per_col, float* y,
                         std::size_t y_pair, float* y2, std::size_t y2_pair, int n_in, int n_out, int n_pairs, void* stream);
/// Opt-in (STRATA_MMVQ_GROUPED_FAST=1): group duplicate resident slots across a multi-token window on the device
/// (capturable in CUDA graphs; batching an expert's tokens up to 8 at a time follows llama.cpp's MoE MMVQ design)
/// and run one-warp-per-row slot-coalesced grouped MMVQ so each shared VRAM expert is loaded and dequantized once
/// per group with zero shared-memory barriers.
/// Buffer contract: grp_slot >= n_pairs, grp_cnt >= n_pairs, grp_pairs >= 8 * n_pairs, max_groups = n_pairs (callers
/// should fall back to native_mmvq_grouped when n_pairs > 128).
/// Rounding: bitwise equal to native_mmvq_grouped on the IQ1 to IQ3 formats (routed to iq_mmvq_grouped_coalesced;
/// mmvq_grouped_parity compares all of them but IQ1_M); on the others (K, Q and FP4 formats, IQ4_XS, IQ4_NL) one warp per row accumulates in a different order than the 4-warp
/// grouped kernel, and the last bits can differ at any width.
bool native_mmvq_grouped_coalesced_built() noexcept;
void native_mmvq_coalesce_slots(const int32_t* slot, int n_pairs, int32_t* grp_slot, int32_t* grp_cnt,
                                int32_t* grp_pairs, void* stream);
void native_mmvq_grouped_coalesced(int ggml_type, const uint8_t* slot_base, std::size_t slot_bytes, std::size_t w_off,
                                   std::size_t w2_off, const int32_t* grp_slot, const int32_t* grp_cnt,
                                   const int32_t* grp_pairs, const void* x_q8_1, int pairs_per_col, float* y,
                                   std::size_t y_pair, float* y2, std::size_t y2_pair, int n_in, int n_out,
                                   int max_groups, void* stream);
void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);
/// moex: MXFP4 (ggml's block_mxfp4) - the same contract as native_iq4_nl_mmvq.
void native_mxfp4_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);
/// moex: NVFP4 (ggml's block_nvfp4: 64 E2M1 codes, a UE4M3 scale per 16) - the same contract; one layout at every width,
/// so native_mmvq_grouped gives its bits (Hy4-flash's SPARK-4Bit experts).
void native_nvfp4_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q2_K=10 (moex), Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, Q2_0=42. Unsupported IDs throw in the byte-count
// and launch helpers; only the
// capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);
/// S26 STRATA_LFUSE: native_mmvq(w1 -> y1) and native_mmvq(w2 -> y2), same type / shape / input, in ONE launch,
/// bitwise the two calls. Returns false (nothing launched) where that is not the case (Q8_0, 2-8 columns only).
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream);
/// moex (DSV41_PLAN §33): `batches` Q8_0 matrices of one shape at one column in ONE launch - batch b's weights at
/// weights + b * w_stride_bytes, its q8_1 input at x_q8_1 + b * x_stride_bytes, its output at y + b * y_stride floats -
/// bitwise the `batches` single-column native_mmvq calls.  False (nothing launched) where that does not hold (a small
/// n_in, unaligned strides, STRATA_Q8_PACKED's tensors registered).
bool native_q8_0_mmvq_batched(const void* weights, std::size_t w_stride_bytes, const void* x_q8_1, std::size_t x_stride_bytes,
                              float* y, std::size_t y_stride, int n_in, int n_out, int batches, void* stream);

// Fork F4 (Eddoursul): 2..4 columns also INTERLEAVED, so one 16-byte load reads a position of every column: CP = 2 (2
// columns) or 4 (3-4), zero-padded; nb = n_in / 32 blocks; int32 bm[nb][8][CP] (block-major), int32 pm[8][nb][CP]
// (position-major), float d[nb][CP] (each block's scale as the dots read it, __low2float of ds).
constexpr int native_q8_1_il_cp(int ncols) { return ncols <= 2 ? 2 : ncols <= 4 ? 4 : 8; }
std::size_t native_q8_1_il_bytes(int n_in, int ncols);
// Writes the interleaved copy of 2..4 columns of plain q8_1 blocks (native_quantize_q8_1's, or a fused producer's)
// to x_il (native_q8_1_il_bytes): the same values in the same bytes.
void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
// True when native_mmvq_il runs its own kernel for this call (IQ4_XS, Q4_K, Q5_K, Q6_K, 2-4 columns, the exact layout).
bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out);
// native_mmvq for 2..4 columns whose copy native_q8_1_interleave wrote, bitwise native_mmvq's output: kernels in which a
// warp takes 1, 2 or 4 rows and reads the columns from the interleaved copy; native_mmvq (x_q8_1) when not supported.
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream);
// The table's rows a warp (0, 1, 2, 4; 0 = native_mmvq's kernels) for a card of compute capability `cc` (major * 10 + minor).
// Per-architecture tables plus STRATA_MMVQ_IL_ROWS; see native_mmvq.cu and docs/MMVQ_IL_TABLE.md.
int native_mmvq_il_rows_for(int cc, int ggml_type, int ncols, int n_out);
// Tests and benchmarks: every native_mmvq_il call takes `rows` a warp (0: the table).
void native_mmvq_il_tune(int rows);

} // namespace strata::kernels
