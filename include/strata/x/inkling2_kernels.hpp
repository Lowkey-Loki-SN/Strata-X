// include/strata/x/inkling2_kernels.hpp - CUDA kernels for Inkling 2 (Arch::inkling2).
//
// Reference model: thinkingmachines/Inkling-2-Small and llama.cpp/src/models/inkling2.cpp (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::x {

/// Block Attention Residual mix: stacks `n_blk` earlier block vectors from `blocks` (token-major
/// `[T, blk_stride, n]`) and `cur` (`[T, n]`), applies unit RMSNorm (`eps = 1e-6f`) to every state,
/// scores each query in `query` (`[n_q, n]`) against the normalized states with scale `1 / sqrt(n)`,
/// takes softmax across the `n_blk + 1` states, and outputs the weighted sum of normalized states into
/// `out` (`[n_q, T, n]`, query-major so `out + q * T * n` is contiguous `[T, n]`).
void inkling2_attn_res_mix(const float* blocks, const float* cur, const float* query, float* out,
                           int T, int n, int n_blk, int blk_stride, int n_q, float eps, void* stream);

/// Fused Block Attention Residual mix + trailing per-query RMSNorm (or mix-only when `norm0 == nullptr`).
/// For `n_q == 1`: writes `out0` (`[T, n]`) with optional `norm0`.
/// For `n_q == 3`: writes `out0`, `out1`, `out2` (each `[T, n]`) with optional `norm0`, `norm1`, `norm2`.
void inkling2_attn_res_mix_norm(const float* blocks, const float* cur, const float* query,
                                const float* norm0, const float* norm1, const float* norm2,
                                float* out0, float* out1, float* out2,
                                int T, int n, int n_blk, int blk_stride, int n_q,
                                float res_eps, float rms_eps, void* stream);

/// Copy `cur` (`[T, n]`) into block slot `blk_idx` of token-major `blocks` (`[T, blk_stride, n]`).
void inkling2_push_block(const float* cur, float* blocks, int T, int n, int blk_idx, int blk_stride, void* stream);

/// Causal short convolution (kernel width `n_conv`, default 4) with residual add and normalization:
///   x = [state[0..n_conv-2], cur[0..T-1]]
///   out[t, c] = (cur[t, c] + sum_{k=0..n_conv-1} x[t + k, c] * w[c, k]
///                + (dynamic ? sum_{lag=0..n_conv-1} x[t + (n_conv-1-lag), c] * dyn[t, head(c), lag] : 0))
///               / sqrt((dynamic ? 2 : 1) * n_conv + 1)
/// Updates `state` (`[C, n_conv - 1]`) in place to the last `n_conv - 1` inputs.
/// If `save_prev` is non-null (`[C, n_conv - 1]`) and `save_in` is non-null (`[T, C]`), saves the
/// pre-step `state` and raw `cur` before updating `state`, enabling speculative rollback via
/// `inkling2_short_conv_rollback`. Supports `cur == out` (in-place).
void inkling2_short_conv(const float* cur, const float* w, const float* dynamic, float* state,
                         float* out, int T, int C, int n_conv, int n_head_dyn,
                         float* save_prev, float* save_in, void* stream);

/// Fused static short convolution pair (`n_conv == 4`, `dynamic == nullptr`) on two same-width buffers
/// (used for SWA K and V convolutions in a single launch).
void inkling2_short_conv_pair(float* cur0, const float* w0, float* state0, float* save_prev0, float* save_in0,
                              float* cur1, const float* w1, float* state1, float* save_prev1, float* save_in1,
                              int T, int C, int n_conv, void* stream);

/// Fused static short convolution (`n_conv == 4`) + residual update:
///   - When `blk_dst != nullptr`: copies pre-update `Rr` to block slot `blk_idx` of `blk_dst` and overwrites `Rr = conv(cur)`.
///   - When `blk_dst == nullptr`: accumulates `Rr += conv(cur)` in place.
void inkling2_short_conv_mix_out(const float* cur, const float* w, float* state,
                                 float* Rr, float* blk_dst, int T, int C, int n_conv,
                                 int blk_idx, int blk_stride, float* save_prev, float* save_in, void* stream);

/// Reconstructs `state` (`[C, n_conv - 1]`) after accepting `accepted` tokens from a window whose
/// pre-window state was saved in `save_prev` and raw inputs in `save_in` (`[>= accepted, C]`).
void inkling2_short_conv_rollback(const float* save_prev, const float* save_in, float* state,
                                  int accepted, int C, int n_conv, void* stream);

/// Optional per-channel scale (`scale` `[H, D]`, may be null) followed by per-head L2 norm clipping to
/// `threshold` (`factor = min(1, threshold / (L2 + 1e-6f))`), and optional global-layer logarithmic
/// position scaling `tau(pos) = 1 + log_alpha * log(max(1, (pos + 1) / log_floor))` (when `log_alpha > 0`).
/// Operates in place on `x` (`[T, H, D]`). If `gpos != nullptr`, reads `pos0` from `*gpos` (CUDA graph).
void inkling2_clip_and_tau(float* x, const float* scale, int T, int H, int D, float threshold,
                           int64_t pos0, const int64_t* gpos, int64_t log_floor, float log_alpha, void* stream);

/// Unit RMSNorm per head (no gamma) in place on `v` (`[T, H_kv, D]`).
void inkling2_v_rms_norm(float* v, int T, int H_kv, int D, float eps, void* stream);

/// Store F32 K and V (`[T, H_kv, D]`) into FP16 `k_cache` and `v_cache` (`[kv_rows, H_kv, D]`).
/// When `is_swa` is true, writes position `p` at row `p % kv_rows`; otherwise at row `p`.
void inkling2_kv_store(const float* K, const float* V, uint16_t* k_cache, uint16_t* v_cache,
                       int T, int H_kv, int D, int64_t kv_rows, bool is_swa,
                       int64_t pos0, const int64_t* gpos, void* stream);

/// Fused Q/R scale + L2-clip + log-tau (in place on `Q`, `R`), K L2-clip + FP16 store to `k_cache`,
/// and V unit RMSNorm + FP16 store to `v_cache` in a single kernel launch (no intermediate K/V write-back).
void inkling2_clip_tau_vnorm_kvstore(float* Q, const float* q_scale, float* R, const float* rel_scale,
                                     const float* K, const float* V, uint16_t* k_cache, uint16_t* v_cache,
                                     int T, int H, int H_kv, int D, int n_rel,
                                     float qk_thresh, float rel_thresh, float rms_eps,
                                     int64_t kv_rows, bool is_swa, int64_t pos0, const int64_t* gpos,
                                     int64_t log_floor, float log_alpha, void* stream);

/// Scratch bytes for split-KV decode attention (`chunks > 1`).
inline size_t inkling2_attend_scratch_bytes(int H, int D, int chunks, int T) {
    return (size_t) T * (size_t) H * (size_t) chunks * (size_t) (D + 2) * sizeof(float);
}

/// Causal (or non-causal draft-block) GQA attention with optional inline learned relative-position bias
/// (`R` `[T, H, n_rel]` dotted with `rel_bias` `[n_extent, n_rel]` for `0 <= dist < n_extent`, `0` beyond;
/// pass `R = nullptr` / `rel_bias = nullptr` / `n_rel = 0` to disable) and optional per-query per-head
/// attention sink logits (`sinks` `[T, H]`, may be nullptr).
/// `window > 0`: sliding window (`dist < window`, circular KV indexing `j % kv_rows`).
/// `window == 0`: full global attention.
/// `non_causal == true`: every query `t in [0, T)` attends to `[j_lo, pos0 + T)` with `j_lo` anchored at `pos0`.
/// `chunks > 1`: split-KV decode using scratch buffer `partials` (`[T * H * chunks * (D + 2)]` floats).
void inkling2_attend_w(const float* Q, const float* R, const float* sinks, const float* rel_bias,
                       const uint16_t* k_cache, const uint16_t* v_cache, int64_t kv_rows,
                       int H, int H_kv, int D, int n_rel, int n_extent, int window, float scale,
                       float* out, float* partials, int chunks, int64_t pos0, int T,
                       void* stream, const int64_t* gpos = nullptr, bool non_causal = false);

/// Output gate multiply in place: `out[i] *= sigmoid(gate[i])`.
void inkling2_attn_gate_mul(float* out, const float* gate, int n, void* stream);

/// Fused output gate multiply + Q8_1 quantization (`xq` holds `n / 32` Q8_1 blocks of `att * sigmoid(gate)`).
/// Requires `n % 32 == 0`. Does not write the intermediate F32 result back to `att`.
void inkling2_attn_gate_mul_quant(const float* att, const float* gate, void* xq, int n, void* stream);

/// Coalesced warp-staged Q6_K x Q8_1 INT8 tensor-core projection (`sm_80+`, `1 <= ncols <= 8`, `n_in % 256 == 0`).
/// Returns false when the device or shape is unsupported (caller falls back to `native_mmvq`).
bool inkling2_q6k_mma(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// Sigmoid top-k MoE routing with optional selection bias (`bias`), optional SSD-miss penalty (`pen`,
/// applied only to selection score, never to normalized weights), `norm_eps = 1e-20f`, and `scale`.
void inkling2_route(const float* logits, const float* bias, int E, int k, float scale,
                    int32_t* ids, float* weights, int T, void* stream, const float* pen = nullptr);

/// Fused sigmoid routing + doorbell publish + optional strong-need flag writing (single block, T <= 16).
bool inkling2_route_publish(const float* logits, const float* bias, int E, int k, float scale,
                            int32_t* ids, float* weights, int T, void* stream, const float* pen,
                            const float* x, int n_x, int32_t* m_ids, float* m_x,
                            volatile uint32_t* m_seq, uint32_t* d_cnt,
                            uint8_t* m_strong = nullptr, float strong_margin = 0.0f);

/// Prompt-path strong-need marking (STRATA_SSD_STRONG_LEARN): marks experts whose unbiased sigmoid
/// selection score leads the (k+1)-th expert by more than `margin`.
void inkling2_strong_mark(const float* logits, const float* bias, int E, int k, int T, float margin,
                          uint8_t* mark, void* stream);

/// Final logit softcapping in place: `x[i] = cap * tanh(x[i] / cap)`.
void inkling2_logit_softcap(float* x, int64_t n, float cap, void* stream);

/// DFlare target-layer fusion + RMSNorm: for each row `r in [0, rows)` of `targets` (`[rows, n_taps, n]`),
/// computes `mixed = sum_t alpha[t] * targets[r, t]` and writes `mixed * rsqrt(mean(mixed^2) + eps) * w`.
void inkling2_dflare_mix_norm(const float* targets, const float* alpha, const float* w, float* out,
                              int rows, int n_taps, int n, float eps, void* stream);

/// Markov RNN head input pack (single token, device-side `prev_tok` read):
/// writes `[state(rank) | bf16_to_f32(w1[*prev_tok])(rank) | hidden_i(n) | f_rnn(n)]` into `out`.
void inkling2_markov_rnn_inputs(const float* state, const int32_t* prev_tok, const uint16_t* w1_bf16,
                                const float* hidden_i, const float* f_rnn, float* out,
                                int rank, int n, void* stream);

/// Markov RNN head gate update (single token):
/// splits `proj + bias` (`[3 * rank]`) into `(g_raw, c_raw, o_raw)`, updates
/// `state = sigmoid(g_raw) * state + (1 - sigmoid(g_raw)) * tanh(c_raw)` and `latent = tanh(o_raw)`.
void inkling2_markov_rnn_gates(const float* proj, const float* bias, float* state, float* latent,
                               int rank, void* stream);

/// Elementwise 3-way add: `out[i] = a[i] + b[i] + c[i]` (c may be nullptr).
void inkling2_vec_add2(const float* a, const float* b, const float* c, float* out, int n, void* stream);

}  // namespace strata::x
