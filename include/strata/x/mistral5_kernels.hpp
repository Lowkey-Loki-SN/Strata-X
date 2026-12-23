// include/strata/x/mistral5_kernels.hpp - CUDA kernels for Mistral 5 (NemoChonk Nano & Flash, Arch::mistral5).
//
// Algorithms follow mistral/Mistral5-NemoChonk-Preview (Apache-2.0):
//   - 3-stream Wide Residual connections (wide_residual.py)
//   - Gated DeltaProduct linear attention (gdp.py, fused_recurrent.py, layernorm_guard.py)
//   - NoPE Sparse MQA + FP8 DSA Lightning Indexer (sparse_mqa.py, sparse_mqa_fp8_cache.py, indexer.py)
//   - Clamped squared-ReLU non-gated activation and score/logit-space sigmoid top-k routing (mlp.py, moe.py)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::x {

/// Broadcast [T, n] embeddings across S wide-residual streams -> [T, S, n].
void m5_wide_init(const float* x, float* streams, int T, int n, int S, void* stream);

/// Fused wide-residual read + RMSNorm: out[t] = RMSNorm(sum_s sigmoid(read_logit[s]) * streams[t, s], norm_w, eps).
void m5_wide_read_rms(const float* streams, const float* read_logit, const float* norm_w, float* out,
                      int T, int n, int S, float eps, void* stream);

/// Wide-residual write (in place on streams [T, S, n]):
///   u = update + (extra_update ? extra_update : 0)
///   streams[t, s] = streams[t, s] * (1 - max_forget * sigmoid(-ret_logit[s])) + 2 * sigmoid(write_logit[s]) * u
void m5_wide_write(float* streams, const float* update, const float* extra_update,
                   const float* write_logit, const float* ret_logit, float max_forget,
                   int T, int n, int S, void* stream);

/// Clamped squared ReLU: out[i] = max(0, clamp * tanh(in[i] / clamp))^2 (plain ReLU^2 when clamp <= 0).
void m5_clamped_relu2(const float* in, float* out, int64_t n, float clamp_scale, void* stream);

/// 2D strided clamped squared ReLU: rows x cols, in[r * in_ld + c] -> out[r * out_ld + c] (pruned prompt layers).
void m5_clamped_relu2_strided(const float* in, int64_t in_ld, float* out, int64_t out_ld,
                              int rows, int cols, float clamp_scale, void* stream);

/// Fused clamped squared ReLU + Q8_1 activation quantization for VRAM-resident non-gated experts, skipping hslot[p] < 0.
void m5_clamped_relu2_quant_masked(const float* in, void* out_q8_1, const int32_t* hslot, int n_pairs, int nf,
                                   float clamp_scale, void* stream);

/// Fused clamped squared ReLU (exact tanhf, no -use_fast_math) + MMQ D4 block_q8_1_mmq quantization for prefill MXFP4 down.
void m5_clamped_relu2_quant_mmq_d4(const float* in, int64_t in_ld, void* out_mmq_q8_1,
                                   int rows, int cols, float clamp_scale, void* stream);

/// GDP causal depthwise conv1d (width K_conv=4, no bias) + SiLU over C channels, updating conv_state [C, K_conv-1].
/// When keep && conv_snap != nullptr (T <= 8 verify window), stores per-token post-step conv states in conv_snap[t].
void m5_gdp_conv_silu(const float* mixed_qkv, const float* conv_w, float* conv_state, float* conv_snap,
                      float* out, int C, int K_conv, int T, bool keep, void* stream);

/// GDP recurrent state update (num_householder updates per token, decay applied before update 0, L2-normed Q/K,
/// scale = 1/sqrt(Dk), FP32 state [H, Dv, Dk], optional decay_lb < 0 clamp).
/// When keep && ssm_snap != nullptr, stores per-token post-step states in ssm_snap[t].
void m5_gdp_recur(const float* qkv_conv, const float* decay, const float* beta_logits,
                  const float* a_log, const float* dt_bias, float* ssm_state, float* ssm_snap,
                  float* out, int H, int Dk, int Dv, int n_hh, float decay_lb, int T, bool keep, void* stream);

/// GDP Mamba-2 gated RMSNorm (norm_before_gate=false, group_size=Dv, activation=silu):
///   u = o * silu(gate), out = RMSNorm_per_head(u, eps) * o_norm_w
void m5_gdp_gated_rmsnorm(const float* o, const float* gate, const float* o_norm_w, float* out,
                          int T, int H, int Dv, float eps, void* stream);

/// Fused GDP decode (T <= 8, Dk=128, Dv=64, K_conv=4): conv1d+SiLU -> Householder recurrence -> gated RMSNorm
/// in one launch per GDP layer (bit-exact with separate calls; skips m5_qkv_c and intermediate m5_o DRAM trips).
/// Returns false when geometry/env opts out so caller falls back to the 3-kernel path.
bool m5_gdp_fused_decode(const float* mixed_qkv, const float* conv_w, float* conv_state, float* conv_snap,
                         const float* decay, const float* beta_logits, const float* a_log, const float* dt_bias,
                         float* ssm_state, float* ssm_snap, const float* gate, const float* o_norm_w, float* out,
                         int H, int Dk, int Dv, int n_hh, int K_conv, float decay_lb, float eps,
                         int T, bool keep, void* stream);

/// LayerNorm with weight and bias (eps = 1e-6) for DSA indexer q_input_norm and k_norm.
void m5_layernorm(const float* x, const float* w, const float* b, float* out, int T, int D, float eps, void* stream);

/// DSA indexer Q quantization (UE8M0 E4M3FN when fp8=true, else passthrough) + weights scaling by (ID * IH)^-0.5.
void m5_idx_q_prep(const float* iq, const float* iw, float* iq_out, float* iw_out,
                   int T, int IH, int ID, bool fp8, void* stream);

/// DSA indexer K store into cache at positions pos0..pos0+T-1 (or *gpos..*gpos+T-1).
/// fp8=true: ik_cache_q [max_ctx, ID] uint8 E4M3FN + ik_cache_s [max_ctx] float32 UE8M0 scale.
/// fp8=false: ik_cache_q stores uint16_t FP16 [max_ctx, ID], ik_cache_s unused.
void m5_idx_k_store(const float* ik, void* ik_cache_q, float* ik_cache_s,
                    int T, int ID, int64_t pos0, const int64_t* gpos, bool fp8, void* stream);

/// DSA indexer causal score + top-k selection (writes sel [T, topk] int32 and sel_cnt [T] int32).
/// scores_buf must hold at least T * max_ctx floats (only touched when pos_t + 1 > topk).
/// The DSA top-k over a scores buffer [T x max_ctx]: the exact topk (ties lowest position first) in ascending position
/// order (STRATA_M5_SELECT_DET=0: the older kernel, whose order varies run to run); vis = pos0 (or *gpos) + t + 1. With `ws`
/// (m5_idx_select_ws_bytes(), zeroed once; every call leaves it zeroed) rows past 32,768 positions run over several blocks:
/// the same positions in the same order (STRATA_M5_SELECT_MC=0: one block a row). One call at a time on a workspace.
size_t m5_idx_select_ws_bytes();
void m5_idx_select(const float* scores_buf, int32_t* sel, int32_t* sel_cnt, int T, int topk, int64_t max_ctx,
                   int64_t pos0, const int64_t* gpos, void* stream, void* ws = nullptr);
void m5_idx_scores_topk(const float* iq, const float* iw, const void* ik_cache_q, const float* ik_cache_s,
                        float* scores_buf, int32_t* sel, int32_t* sel_cnt,
                        int T, int IH, int ID, int topk, int64_t max_ctx,
                        int64_t pos0, const int64_t* gpos, bool fp8, void* stream, void* sel_ws = nullptr);

/// Sparse MQA KV cache store (n_kv_heads = 1, hd = 256).
/// fp8_kv=true: k_cache / v_cache are uint8_t E4M3FN [max_ctx, hd], k_scale / v_scale are float [max_ctx, hd/128].
/// fp8_kv=false: k_cache / v_cache are uint16_t FP16 [max_ctx, hd], scales unused.
void m5_mqa_kv_store(const float* k, const float* v, void* k_cache, void* v_cache,
                     float* k_scale, float* v_scale, int T, int hd,
                     int64_t pos0, const int64_t* gpos, bool fp8_kv, void* stream);

/// Sparse MQA attention over sel[t, 0..sel_cnt[t]-1] (H query heads, 1 KV head, hd = 256, NoPE).
/// part_buf holds split-K partials: [T, H, splits, hd + 2] floats (when splits > 1; nullptr forces splits = 1).
void m5_sparse_mqa_attn(const float* q, const void* k_cache, const void* v_cache,
                        const float* k_scale, const float* v_scale,
                        const int32_t* sel, const int32_t* sel_cnt,
                        float* out, float* part_buf, int splits,
                        int T, int H, int hd, int topk, float scale, bool fp8_kv, void* stream);

/// Mistral 5 sigmoid + bias top-k router (score space for Nano, logit space for Flash; renorm * routed_scale).
void m5_route(const float* logits, const float* bias, const float* pen,
              int32_t* ids, float* wts, int E, int k, int T,
              float routed_scale, bool bias_on_logits, void* stream);

/// Unpenalized strong-need marker (STRATA_SSD_STRONG_LEARN=1): sets mark[e] = 1 for any top-k pick whose
/// unpenalized selection score ((bias_on_logits ? logit : sigmoid(logit)) + bias) beats the (k+1)-th by > margin.
void m5_strong_mark(const float* logits, const float* bias, int E, int k, int T, float margin,
                    bool bias_on_logits, uint8_t* mark, void* stream);

/// The router and the publish (ids and latent x into mapped host buffers, then the sequence counter): one launch for up to 16
/// tokens, m5_route's ids and weights bit for bit (STRATA_M5_ROUTE_FUSED=0: two launches).
void m5_route_publish(const float* logits, const float* bias, const float* pen,
                      int32_t* ids, float* wts, int E, int k, int T,
                      float routed_scale, bool bias_on_logits,
                      const float* x_lat, int x_n,
                      int32_t* dd_ids, float* dd_x, volatile uint32_t* dd_seq, uint32_t* d_pub_cnt, void* stream,
                      uint8_t* dd_strong = nullptr, float strong_margin = 0.0f);

/// Extract [q | k | v] contiguous into mixed_qkv from separate GDP projections, or copy accepted GDP snapshot.
void m5_copy_slices(const float* a, int da, const float* b, int db, const float* c, int dc,
                    float* dst, int T, void* stream);

/// Accumulate weighted expert rows of one multi-wave slice (inv[t*k+j] >= 0) into acc [T, n] (opt-in STRATA_M5_WAVE_GPU_ACCUM=1).
void m5_wave_accum_rows(const float* Dm, const int32_t* inv, const float* weights, float* acc,
                        int n, int k, int T, bool add_to_acc, void* stream);

/// The group sums of the window-batched MoE (opt-in STRATA_M5_WAVE_BATCH_MOE=1): every output is one thread's sum, in the groups'
/// order, without atomics.  That order is the waves': which experts the CPU takes follows measured times, so with a CPU share a
/// prompt's last bits can differ from run to run.
/// For each active flat token u in [0, n_active), accumulates into hml_win[active_gt[u] * nx + d]:
///   sum_{r = g_off[u]}^{g_off[u+1] - 1} g_wt[r] * dm[g_row[r] * nx + d]
void m5_wave_group_accum(const float* dm, const int32_t* active_gt, const int32_t* g_off,
                         const int32_t* g_row, const float* g_wt, float* hml_win,
                         int n_active, int nx, void* stream);

}  // namespace strata::x
