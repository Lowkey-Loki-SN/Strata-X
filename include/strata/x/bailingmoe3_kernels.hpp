// include/strata/x/bailingmoe3_kernels.hpp - CUDA kernels for Ling-3 / BailingMoE3 (Arch::bailingmoe3).
// Kept in its own static library (strata_bailingmoe3_kernels) so existing model SASS stays unchanged.
// Reference: inclusionAI/Ling-3.1-flash modeling_bailing_moe_v3.py and llama.cpp/src/models/bailingmoe3.cpp (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::x {

/// BailingMoE3 KDA gates over T tokens (llama.cpp bailingmoe3.cpp):
///   beta[t, h] = sigmoid(beta[t, h])
///   g[t, h, s] = lower_bound * sigmoid((g[t, h, s] + dt_bias[h, s]) * A[h])   (safe_gate: lower_bound < 0)
/// Unlike GLM-5.3's kda_gates_w (which negates (g + dt) * A because its A is negative), BailingMoE3 stores positive
/// A = exp(A_log) and applies sigmoid directly without negation.
void bailingmoe3_kda_gates_w(float* g, const float* dt_bias, const float* A, float lower_bound,
                             float* beta, int H, int S, int T, void* stream);

/// Split Q [T, H, Dn + Dr] into head-major q_nope [H, T, Dn] and copy q_pe [T, H, Dr] into qf [T, H, 576] at [512, 576).
/// For Ling-3.1-flash: Dn = 128, Dr = 64, kRow = 576, kLat = 512.
void bailingmoe3_q_split(const float* q, float* q_nope_hm, float* qf, int H, int Dn, int Dr, int T, void* stream);

/// Split-K chunk count for full-context causal MLA decode attention over up to `max_rows` positions.
int bailingmoe3_attend_chunks(int64_t max_rows);

/// Scratch bytes needed by bailingmoe3_attend_w for split-K decode (0 when chunks <= 1).
inline size_t bailingmoe3_attend_scratch_bytes(int H, int chunks, int T) {
    if (chunks <= 1 || T <= 0) return 0;
    return (size_t) T * (size_t) H * (size_t) chunks * 514 * sizeof(float);   // 512 latent + (m, l)
}

/// Full-context causal absorbed MLA attention over cache [rows, 576] FP16 ([512 latent | 64 k_pe]):
///   q:       [T, H, 576] F32 (q_absorbed | q_pe)
///   cache:   [rows, 576] F16
///   ctx:     [T, H, 512] F32
///   partial: split-K buffer when n_chunks > 1 (decode windows), null when n_chunks == 1 (prefill).
///   pos_dev: optional device pointer to pos0 (CUDA graph capture).
void bailingmoe3_attend_w(const float* q, const uint16_t* cache, int64_t rows, float scale,
                          float* ctx, float* partial, int n_chunks, int H, int64_t pos0, int T,
                          void* stream, const int64_t* pos_dev = nullptr);

/// Head-wise sigmoid attention output gate (llama.cpp bailingmoe3.cpp):
///   o[t, h, d] *= sigmoid(gate[t, h])   for 0 <= t < T, 0 <= h < H, 0 <= d < Dv.
void bailingmoe3_head_gate_mul(float* o, const float* gate, int T, int H, int Dv, void* stream);

/// Post-SiLU clamped SwiGLU (llama.cpp llama-graph.cpp, modeling_bailing_moe_v3.py):
///   out = min(silu(g), L) * clamp(u, -L, L)   (L == 0: unclamped silu(g) * u).
void bailingmoe3_swiglu_clamp(const float* g, const float* u, float* out, int64_t n, float limit, void* stream);
void bailingmoe3_swiglu_clamp_split(const float* gu, float* h, int64_t rows, int nf, float limit, void* stream);
void bailingmoe3_swiglu_clamp_inplace(float* gu, int64_t rows, int nf, float limit, void* stream, int64_t ld = 0);

/// Grouped sigmoid MoE router (DeepSeek-V3 / BailingMoE3, llama.cpp llama-graph.cpp):
///   probs = sigmoid(logits); sel = probs + bias (- pen)
///   group_score[g] = sum of top-2 sel values in group g (n_group groups of E / n_group experts)
///   keep top topk_group groups, mask rest to -inf; pick top-k experts by sel
///   weights = probs[ids] (normalized with sum floor 6.103515625e-5 if ew_norm) * scale.
void bailingmoe3_route_w(const float* logits, const float* bias, int E, int k, int n_group, int topk_group,
                         bool ew_norm, float scale, int32_t* ids, float* weights, int T, void* stream,
                         const float* pen = nullptr);

/// Fused grouped sigmoid router + doorbell publish for decode windows (T <= 16).
bool bailingmoe3_route_publish(const float* logits, const float* bias, int E, int k, int n_group, int topk_group,
                               bool ew_norm, float scale, int32_t* ids, float* weights, int T, void* stream,
                               const float* pen, const float* x, int n_x, int32_t* m_ids, float* m_x,
                               volatile uint32_t* m_seq, uint32_t* d_cnt,
                               uint8_t* m_strong = nullptr, float strong_margin = 0.0f);

/// Strong-need expert marker for grouped sigmoid routing (prompt learner for SSD tier).
void bailingmoe3_strong_mark(const float* logits, const float* bias, int E, int k, int n_group, int topk_group,
                             int T, float margin, uint8_t* mark, void* stream);

/// Fused Q+K+V causal conv1d + SiLU over T tokens for BailingMoE3 KDA (replaces 3 launches per KDA layer with 1).
/// When conv_prev and conv_in are non-null, also snapshots the pre-window conv_state into conv_prev and saves
/// [pq | pk | pv] per token into conv_in (eliminating 1 + 3*T D2D cudaMemcpyAsync nodes per KDA layer).
void bailingmoe3_kda_conv_qkv_w(float* conv_state, const float* pq, const float* pk, const float* pv,
                                const float* wq, const float* wk, const float* wv,
                                float* cq, float* ck, float* cv, int channels, int d_conv, int T, void* stream,
                                float* conv_prev = nullptr, float* conv_in = nullptr);

/// Fused Q+K+V conv1d rollback from conv_prev + first n_keep saved rows of conv_in into conv_state (1 launch/layer).
void bailingmoe3_kda_conv_rollback_qkv(const float* conv_prev, const float* conv_in, float* conv_state,
                                       int channels, int d_conv, int n_keep, void* stream);

/// Pack KDA scan inputs (ck, cv, g, beta) for T tokens into a compact rollback buffer of stride (3*din + H).
void bailingmoe3_kda_rb_pack(const float* k, const float* v, const float* g, const float* beta,
                             float* dst, int din, int H, int T, void* stream);

/// BailingMoE3 KDA scan over T tokens, optionally snapshotting ONLY the pre-window state into state_prev (4 MiB once
/// instead of T * 4 MiB per-token snapshots: saves 1.66 GiB VRAM and 3x decode state writes across 63 KDA layers).
void bailingmoe3_kda_scan_save(float* state, const float* q, const float* k, const float* v,
                               const float* g, const float* beta, float* o, int H, int S, int T,
                               float* state_prev, void* stream);

/// Bit-exact KDA state rollback: replays the first n_keep tokens from state_prev using rb_qkvg into state.
void bailingmoe3_kda_scan_replay(const float* state_prev, float* state, const float* rb_qkvg,
                                 int H, int S, int n_keep, void* stream);

/// Fused Q + K head-wise L2-norm for BailingMoE3 KDA (replaces 2 launches per KDA layer with 1).
void bailingmoe3_kda_l2norm_qk(float* q, float* k, int rows, int cols, float eps, float scale_q, float scale_k,
                               void* stream);

/// Batched per-head IQ4_NL (type 20) or Q4_0 (type 2) x Q8_1 matrix-vector product over all H heads and T tokens
/// in one launch (replaces H * ceil(T/8) sequential native_mmvq launches for attn_k_b / attn_v_b).
void bailingmoe3_heads_small(int ggml_type, const void* w, const void* x_q8_1, float* y,
                             int H, int n_in, int n_out, int T, void* stream);

/// Gather a group of experts with distinct gate and up quant sizes into separate contiguous arrays:
///   blob[q] + 0        (g_bytes) -> g_dst + q * g_bytes
///   blob[q] + up_off   (u_bytes) -> u_dst + q * u_bytes
///   blob[q] + down_off (d_bytes) -> d_dst + q * d_bytes
/// for q in [first, n). Handles both 16-byte aligned and arbitrary byte sizes.
void bailingmoe3_gather_mixed_group(const uint8_t* const* blobs, int first, int n,
                                    size_t up_off, size_t g_bytes, size_t u_bytes,
                                    size_t down_off, size_t d_bytes,
                                    void* g_dst, void* u_dst, void* d_dst, void* stream);

/// Ling-3.2 MLA KV row RMSNorm + video_rope 3D M-RoPE (mrope_section = [8, 12, 12]: pairs 0..23 interleave H/W,
/// pairs 24..31 use T) + optional YaRN inv_freq[32] / attn_scale + FP16 cache write.
/// `mpos` uses Hy4MPos layout ({b, e, shift, mode} + int32 (t, h, w) triples); null -> scalar token positions.
void bailingmoe3_kv_row_mrope_w(float* kv, const float* norm_w, float eps, float rope_base,
                                void* cache, int64_t rows, int64_t pos0, int T,
                                void* stream, const int64_t* pos_dev, const int64_t* mpos,
                                const float* inv_freq = nullptr, float attn_scale = 1.0f);

/// Ling-3.2 video_rope 3D M-RoPE + optional YaRN inv_freq / attn_scale on Q consecutive pairs (mrope_section = [8, 12, 12]).
void bailingmoe3_rope_mrope_w(float* x, int row_stride, int head_off, int n_heads, int head_dim,
                              int rot_off, int n_rot, float rope_base, int64_t pos0, int T,
                              void* stream, const int64_t* pos_dev, const int64_t* mpos,
                              const float* inv_freq = nullptr, float attn_scale = 1.0f);

}  // namespace strata::x
