// src/x/engine_impl.hpp - strata-x's internals, shared by engine.cpp (the model: load, the VRAM tier,
// the decode windows, the public API), stage.cpp (a GPU's layers: the mixers, mHC, the MoE of a decode window,
// the head, the NextN block) and prompt.cpp (Strata's prompt path: the slot loan, the streamed ring, the MoE as
// MMQ groups, the stages pipelined over the chunks).
//
// THE SHAPE (Strata's, moex/docs/STRATA_QWEN_DESIGN.md): the model is split into contiguous layer ranges, one per
// GPU ("stage").  A Stage owns everything its GPU runs with - its streams, its expert slots, its buffers - and the
// compute for its layers, so the prompt path can run two stages at once on two host threads (GPU 0 reads chunk c + 1
// while GPU 1 reads chunk c), exactly as Strata's Prefill hands each chunk to the next stage's run on its own thread.
// A Stage touches only its own buffers and its own layers' state; the model (weights, hparams, the arena) is shared
// read-only and the tier tables are per (layer, expert), so each stage writes only its own layers' entries.
#pragma once

#include "strata/core/pinned.hpp"
#include "strata/x/dsv4_kernels.hpp"
#include "strata/x/dsv41_vision.hpp"
#include "strata/x/ernie_kernels.hpp"
#include "strata/x/hy4_vision.hpp"
#include "strata/x/inkling2_vision.hpp"
#include "strata/x/ling32_vision.hpp"
#include "strata/x/mistral5_vision.hpp"
#include "strata/x/inkling2_kernels.hpp"
#include "strata/x/bailingmoe3_kernels.hpp"
#include "strata/x/mistral5_kernels.hpp"
#include "strata/x/engine.hpp"
#include "strata/x/kernels.hpp"
#include "strata/x/hy4_kernels.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include "ssd_policy.hpp"
#include "recorder.hpp"
#include "expert_io.hpp"   // moex/tools/dsv41: priority O_DIRECT reads (DeepSeek-V4.1's SSD tier)

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata {
class GgufModel;
class GgufFile;
}

namespace strata::x {

namespace kc = strata::kernels::cpu;
namespace kn = strata::kernels;
namespace mmq = strata::prefill::mmq;

/// moex (DSV41_BACKLOG #102), opt-in STRATA_DSV41_HUGE_PIN=1: the SSD cache, the bounce slots and the RAM copy on 2 MiB pages
/// (dsv41.cpp)
bool huge_pin();
/// moex (DSV41_BACKLOG #104), opt-in STRATA_DSV41_KV_PACK=1: DeepSeek-V4.1's compressed rows and index keys packed (dsv41.cpp)
bool kv_pack();
/// pinned host memory for copies to the GPUs: on 2 MiB pages with STRATA_SSD_HUGE_PIN=1, else cudaHostAlloc'ed; freed by free_pinned
uint8_t* alloc_pinned(uint64_t bytes);
void free_pinned(uint8_t* p);
/// /proc/meminfo's MemAvailable in bytes (0 when unreadable)
uint64_t mem_available_bytes();

using clk = std::chrono::steady_clock;
inline double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

/// The prompt path's host buffers (its tables, the CPU read's rows, the stages' hand-off, the embedding rows): memory only
/// copies and the CPU pool touch.  Pinned when the driver can pin it, else plain heap memory - cudaMemcpyAsync stages a
/// pageable buffer itself (slower, the same bytes) - so a pin refused under memory pressure slows that read instead of
/// failing the request, which ends the engine (a reload of over a minute here; upstream's 04dbe561 for its CPU share).
/// host_free frees either kind (nullptr: nothing).
void* host_buf(size_t bytes);
void host_free(void* p);

constexpr int kTmax = 8;
/// STRATA_X_TC3's planes (0: off) - stage.cpp
int tc_planes_env();
constexpr int kCdCap = kTmax;          ///< the coupled sampler's ring: history slots (penalties off: unread) ...
constexpr int kCdRing = kCdCap + kTmax;   ///< ... plus one slot per draft     ///< MMVQ's column limit: the longest decode / MTP verify window
constexpr int kAttnQ = 16;   ///< DSA queries per attention launch (bounds the split-K partials)
/// moex (DSV41_PLAN §19, DSV41_BACKLOG #84): DeepSeek-V4.1's indexer scores a prompt sub-batch in blocks of this many rows,
/// into a score buffer of that many rows of every position (n_ctx + 1 floats each: 2 MiB a row at 512K context, 1 GiB for
/// a sub-batch of 512 in GPU 0's loan).  The score, candidate and top-k kernels compute each row on its own, so the blocks
/// give the same bits as one launch
constexpr int kDsv41ScoreRows = 64;
constexpr int kGroup = 16;   ///< experts per MMQ group (Strata's MMQ_GROUP)

/// moex (DSV41_PLAN §56 C), opt-in STRATA_DSV41_CAND_ONLY=1: the index sources after layer cand_src score only its candidate
/// blocks' rows (dsv41_cand_list, then dsv4_lid_scores_mma over the list) - each the same bits as the full scan, the rest set
/// to -inf by the candidates' mask as before, so the same top-k
inline bool dsv41_cand_only() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DSV41_CAND_ONLY");
        return e && e[0] == '1';
    }();
    return on;
}

/// moex: DeepSeek-V4.1's candidate blocks from the blocks' keys computed once (dsv41_candidates' `keys`): the same bits, a
/// selection whose time no longer grows with the context's rows times its steps.  On; STRATA_DSV41_CAND_KEYS=0: the one kernel.
inline bool dsv41_cand_keys() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DSV41_CAND_KEYS");
        return !(e && e[0] == '0');
    }();
    return on;
}

/// moex, opt-in STRATA_SSD_FREE_HINT=1 (STRATA_DSV41_ alias): the SSD cache takes a free slot from RecordIo's per-pool
/// stacks before scanning its pools (ssd_victim), and its plain scan gives an empty slot at once.  Off: the scans alone, as
/// released.  A record's bytes are the same in whichever slot it lands; which slot can differ, and with it later evictions
/// (parked and lent blocks, bounce slots) and drive reads - with a route bias the cache's contents steer the routing
inline bool ssd_free_hint_on() {
    static const bool on = ssd_policy::ssd_env_flag("FREE_HINT", false);
    return on;
}

/// 32 BF16 values as kDtFP8's E4M3 codes and scale byte (engine.cpp's FP8-dense packing): true when those give the values
/// exactly (dspark.cpp: the ERNIE-5.5 drafter's FP8-origin BF16 matrices back to FP8)
bool bf16_pack_fp8_block(const uint16_t* x, uint8_t* q, uint8_t& sc);

/// DSpark's (V4.1 / ERNIE-5.5) captured draft graphs: STRATA_DSV41_DSPARK_GRAPH=1 (read once; dspark.cpp and the drafter's load ask it)
inline bool dsv41_dspark_graph_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DSV41_DSPARK_GRAPH");
        return e && e[0] == '1';
    }();
    return on;
}

/// moex: DeepSeek-V4.1's top-k at an index source that scored only its candidates' rows (STRATA_DSV41_CAND_ONLY) read from
/// those rows alone (dsv4_lid_select_list): the rows the mask and the select over every visible row give, in the same order.
/// On; STRATA_DSV41_SEL_LIST=0: the mask and the select over every row.
inline bool dsv41_sel_list() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DSV41_SEL_LIST");
        return !(e && e[0] == '0');
    }();
    return on;
}

/// moex (DSV41_PLAN §62), opt-in STRATA_DSV41_BF16_W=1: DeepSeek-V4.1's F32 weights that hold BF16 values - the routers (BF16
/// in the GGUF, an F32 copy beside them otherwise), the compressors' kv and gate, the index keys', the indexer's q_b and its
/// weights' projection (F32 in the GGUF, every lower half zero) - kept as BF16 on the GPUs and read by Stage::gemv_dt: the
/// same values, the same arithmetic, half the bytes; ~440 MiB of VRAM to expert slots
inline bool dsv41_bf16_w() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DSV41_BF16_W");
        return e && e[0] == '1';
    }();
    return on;
}
/// ... the dense GGUF's F32 tensors it takes (their names' ends; the trunk's layers only)
inline bool dsv41_bf16_w_name(const std::string& n) {
    if (n.rfind("blk.", 0) != 0) return false;
    // (moex: and the router - BF16 in ours, F32 of BF16 values in llama.cpp's set: kept as BF16 either way, one arithmetic)
    for (const char* sfx : {".attn_compressor_kv.weight", ".attn_compressor_gate.weight", ".indexer.attn_k.weight",
                            ".indexer.attn_q_b.weight", ".indexer.proj.weight", ".ffn_gate_inp.weight"}) {
        const size_t k = std::strlen(sfx);
        if (n.size() > k && n.compare(n.size() - k, k, sfx) == 0) return true;
    }
    return false;
}

/// The widest input any dense projection quantizes per token: mHC's flat streams, the MTP's [e | h], the mixers' outputs,
/// the dense FFN's hidden.
inline int64_t max_proj_in(const Hparams& hp) {
    const int64_t n = hp.n_embd, H = hp.n_head;
    return std::max<int64_t>({hp.hc * n, 2 * n, H * hp.v_mla, H * hp.hd_kda, hp.n_ff, hp.n_ff_exp, hp.n_ff_shexp,
                              H * hp.kv_lora, H * hp.k_mla, H * hp.hd_v, H * hp.hd_k, hp.gdp_o_dim()});
}

/// A dense tensor in a device arena.
/// moex (DSV41_PLAN §70): an internal type code (no ggml type): an FP8 matrix - its e4m3 values row-major at d (n_out x n_in
/// bytes), then one power-of-two scale (an e8m0 exponent byte) for every 32 values of a row at s (STRATA_DSV41_DENSE_FP8)
constexpr int kDtFP8 = 1000;

struct DT {
    const void* d = nullptr;
    const void* s = nullptr;   ///< moex (§70): kDtFP8's scales
    int type = -1;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t bytes = 0;
    int64_t n_in() const { return ne[0]; }
    int64_t n_out() const { return ne[1] * ne[2] * ne[3]; }
    explicit operator bool() const { return d != nullptr; }
    const float* f() const { return static_cast<const float*>(d); }
};

struct Layer {
    DT attn_norm, ffn_norm;
    DT hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    DT wq, wk, wv, conv_q, conv_k, conv_v, f_a, f_b, beta, a, dt_b, g_a, g_b, o_norm, wo;            // KDA
    DT q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b;                                               // DSA
    DT idx_k_norm, idx_k_norm_b, idx_proj, idx_k, idx_q_b, idx_gate, idx_ape;                       // indexer
    DT ffn_gate, ffn_up, ffn_down;                                                                   // dense FFN
    DT gate_inp, probs_b, sh_gate, sh_up, sh_down;                                                   // MoE
    DT wqkv, sinks;                                                                                  // MiMo GQA
    DT eh_proj, enorm, hnorm, out_norm;                                                              // MiMo's MTP blocks
    DT wkv, wo_a, wo_b, c_kv, c_gate, c_ape, c_norm, l_kv, l_gate, l_ape, l_norm, probs_b_vl, tid2eid;   // DeepSeek-V4
    DT eg_wkv, eg_qw, eg_kw;   // DeepSeek-V4.1's engram (idx_k / idx_k_norm hold its index keys' projection and norm)
    // Hy4-flash (hy4.cpp): the output gate and the sandwich post-norms; the latent MoE's down / up projections; the
    // indexer's pooled value projection and the pooled keys' norm (idx_gate / idx_ape: the pool's gate projection and its
    // position bias; idx_k / idx_k_norm: the per-token key and its norm); the Engram's fused key / value projection, its bias,
    // the folded gate norms, the rows' per-head norms, the value's gamma and the per-stream offsets
    DT attn_gate, attn_post_norm, ffn_post_norm, r_down, r_up, kp_value, kp_norm;
    // ERNIE-5.5-Flash (ernie.cpp): VHA's I + V U^T (64 x 64 F32, built at load), the latent's RMS norm before routed_up,
    // the per-expert factor after the weights' normalization
    DT vha, latent_norm, exp_scale;
    DT hy_eg_kv, hy_eg_kvb, hy_eg_gate, hy_eg_lnorm, hy_eg_pg, hy_eg_hcs;
    // Inkling 2 (inkling2.cpp): per-component global input norms, Q/R clip scales, relative-position projection & bias table,
    // per-token sinks, static & dynamic short-convolution weights, and Block Attention Residuals query vectors
    DT ik_q_norm, ik_k_norm, ik_v_norm, ik_q_clip, ik_rel, ik_rel_bias, ik_rel_clip, ik_sink_proj;
    DT ik_k_conv, ik_v_conv, ik_k_conv_proj, ik_v_conv_proj, ik_attn_post_conv, ik_ffn_post_conv;
    DT ik_attn_res_q, ik_ffn_res_q;
    // Mistral 5 (mistral5.cpp): wide-residual logits, shortcut MoE pre-norm/reader, stacked GDP conv1d, DSA q_input_norm
    DT m5_attn_wr_read, m5_attn_wr_write, m5_attn_wr_ret;
    DT m5_ffn_wr_read, m5_ffn_wr_write, m5_ffn_wr_ret;
    DT m5_sc_norm, m5_sc_wr_read;
    DT m5_gdp_conv;
    DT m5_idx_q_norm, m5_idx_q_norm_b;
    kc::NativeFmt fmt;           ///< the routed experts' native blob (MoE layers)
    uint64_t arena_off = 0;      ///< this layer's first blob in the host arena
    /// Expert e's gate / up / down rows for the CPU and the copies: base + e * stride (the arena: strides = the blob;
    /// in place in the GGUF mapping: one expert's slice of each tensor).
    const uint8_t *eg = nullptr, *eu = nullptr, *ed = nullptr;
    size_t sg = 0, su = 0, sd = 0;
    bool blob_contiguous = false;   ///< eg/eu/ed are one blob per expert (the arena): one copy per expert
    /// > 0: the experts are records of this many bytes in a pack file (DeepSeek-V4.1): eg / eu / ed are expert 0's parts and
    /// expert e's at + e * rec_stride, while sg / su / sd stay the parts' lengths
    uint64_t rec_stride = 0;
    /// moex (the GGUF set, --experts-gguf; dsv41.cpp load_experts_gguf): the records are virtual - expert e's gate / up
    /// / down slices at f_off[r] + e * sg / su / sd of the expert set's file f_shard[r] (Impl::xg), read by rec_io into a
    /// slot's places 0 / up_off / down_off (fmt), rec_stride bytes a slot; eg / eu / ed: the slices in the files' mappings
    bool rec_gguf = false;
    bool rec_fused = false;         ///< 2-tensor fused ffn_gate_up_exps [gate | up] + ffn_down_exps (2 slices per expert)
    size_t f_shard[3] = {0, 0, 0};  ///< the gate / up / down tensors' shard and their data's file offset (the load's reads)
    uint64_t f_off[3] = {0, 0, 0};
    // decode state (on the layer's GPU)
    float* conv = nullptr;          ///< 3 x d_inner x (d_conv - 1)
    float* S = nullptr;             ///< (S, H, S)
    uint16_t* kv_cache = nullptr;   ///< n_ctx x kv_lora, FP16
    float* ik_ring = nullptr;       ///< ring_rows x idx_dim: the open pool's keys
    float* ig_ring = nullptr;       ///< ring_rows x idx_dim: the open pool's gates
    float* pooled = nullptr;        ///< (n_ctx / kpool + 1) x idx_dim
    float* snaps = nullptr;         ///< MTP rollback: the KDA state after every window token (snap_T, S, H, S), or pre-window state (1, S, H, S) for bailingmoe3
    float* kda_rb_qkvg = nullptr;   ///< BailingMoE3 MTP rollback: packed (k, v, g, beta) per window token (rb_T, 3*d_inner + H)
    float* conv_prev = nullptr;     ///< MTP rollback: the conv state before the last window
    float* conv_in = nullptr;       ///< MTP rollback: the last window's conv inputs (T, 3 * d_inner)
    // MiMo: the layer's K and V caches, FP16, row r = (n_kv, hd_k) / (n_kv, hd_v) of position p at r = p % kv_rows - the full
    // context on a full-attention layer, a ring of Impl::swa_rows on a sliding-window one (the window, plus the longest batch
    // written before it is read: rows it overwrites are out of every remaining query's window)
    uint16_t* k_cache = nullptr;
    uint16_t* v_cache = nullptr;
    int64_t kv_rows = 0;
    // DeepSeek-V4's state: the raw K = V ring (F16, row p % raw_rows: the 128-position window plus the longest batch written
    // before it is read), the compressed rows (F16, row b = the block of positions [b r, b r + r): CSA's or HCA's), the lightning
    // indexer's rows (F16, CSA layers), and the compressors' F32 state rings (kv; score + ape; row p % the ring)
    uint16_t *raw = nullptr, *ccache = nullptr, *lcache = nullptr;
    int64_t raw_rows = 0, c_rows = 0;
    float *c_ring_kv = nullptr, *c_ring_sc = nullptr, *l_ring_kv = nullptr, *l_ring_sc = nullptr;
    // Inkling 2 short-convolution states (C * (d_conv - 1) floats each) and speculative-decoding rollback snapshots
    float *ik_conv_k = nullptr, *ik_conv_v = nullptr, *ik_conv_ao = nullptr, *ik_conv_fo = nullptr;
    float *ik_conv_k_prev = nullptr, *ik_conv_v_prev = nullptr, *ik_conv_ao_prev = nullptr, *ik_conv_fo_prev = nullptr;
    float *ik_conv_k_in = nullptr, *ik_conv_v_in = nullptr, *ik_conv_ao_in = nullptr, *ik_conv_fo_in = nullptr;
    // Mistral 5 FP8 Sparse MQA KV + DSA indexer caches (FP16 fallback reuses k_cache / v_cache / lcache)
    uint8_t *m5_k_u8 = nullptr, *m5_v_u8 = nullptr, *m5_ik_u8 = nullptr;
    float *m5_k_sc = nullptr, *m5_v_sc = nullptr, *m5_ik_sc = nullptr;
};

/// A stage's working buffers for windows of up to `rows` tokens whose mixers run in sub-batches of up to `sub`.
/// Laid out by Stage::carve in one region: the decode scratch (rows = sub = kTmax, its own cudaMalloc) or the prompt
/// path's (rows = the chunk, sub = the mixer sub-batch, in the slots the stage lends).
struct Scratch {
    int rows = 0, sub = 0;
    // per window token
    float *R = nullptr, *cur = nullptr, *out = nullptr, *coef = nullptr, *router = nullptr, *wts = nullptr;
    float *shared = nullptr, *h = nullptr;
    int32_t* ids = nullptr;
    // per sub-batch token (mHC's read, the mixers, the dense FFN, the shared expert)
    float *flat = nullptr, *mixes = nullptr;
    float* hc_part = nullptr;   ///< DeepSeek-V4.1: the mixers' split-row partial sums of a decode window (gemv_f32_split)
    void *xq = nullptr, *xq2 = nullptr;
    float *pq = nullptr, *pk = nullptr, *pv = nullptr, *cq = nullptr, *ck = nullptr, *cv = nullptr, *fa = nullptr;
    float *g = nullptr, *beta = nullptr, *o = nullptr, *ga = nullptr, *g2 = nullptr, *y = nullptr;
    float *qr = nullptr, *q = nullptr, *q_hm = nullptr, *kv = nullptr, *qabs = nullptr, *qabs_hm = nullptr;
    float *iq = nullptr, *ikw = nullptr, *igw = nullptr, *w32 = nullptr, *score = nullptr, *ctx = nullptr;
    float *ctx_hm = nullptr, *o2 = nullptr, *o2_hm = nullptr, *partial = nullptr;
    int32_t* cells = nullptr;
    float *fg = nullptr, *fu = nullptr, *sg = nullptr, *su = nullptr;
    float *qkv = nullptr, *att = nullptr, *gpart = nullptr;   // MiMo: the fused QKV rows, the attention output, split-K partials
    // DeepSeek-V4: q (64 x 512 per token), the K = V row, the compressors' and the indexer's projections, the indexer's q,
    // weights, scores and top-k, the attention output, the grouped output (token- and group-major), the split-K partials, and
    // the hash layers' ids (per row of the window / chunk)
    float *dq = nullptr, *dkv = nullptr, *dakv = nullptr, *dgs = nullptr, *dlakv = nullptr, *dlgs = nullptr, *diq = nullptr;
    float *dw = nullptr, *dscore = nullptr, *datt = nullptr, *doa = nullptr, *doa_hm = nullptr, *dapart = nullptr;
    int32_t *dsel = nullptr, *dhash = nullptr;
    // DeepSeek-V4.1 (dsv41.cpp): the carried pre-mix (per window row, the coef layout: pre in the first 4 of 24), the
    // compressor's latents (post-norm, pre-RoPE), the index keys, layer cand_src's candidate blocks (per row, one byte per
    // block)
    float *cpre = nullptr, *dlat = nullptr, *dik = nullptr;
    float* cpre_b = nullptr;   ///< moex (#105): the carried pre's second buffer (a decode window's halves alternate)
    uint8_t* dcand = nullptr;
    int32_t *dclist = nullptr, *dccount = nullptr;   ///< moex (§56 C, CAND_ONLY): a score block's rows' candidate lists, counts
    uint32_t* dckeys = nullptr;                      ///< moex (CAND_KEYS): a score block's rows' block keys (dsv41_candidates)
    uint32_t* dsel_ws = nullptr;                     ///< dsv4_lid_select's workspace for its multi-block kernels (kDsv4LidSelWsWords a row)
    // Hy4-flash (hy4.cpp), per sub-batch token: the attention's query rows [q_abs | q_pe] (H x 576), its gate (H x 256), the
    // kv_a row (576), the indexer's pooled-value projection (128), the latent MoE's input and combined output (per row of the
    // window / chunk: n_ex), the Engram's normed rows (cols x dim) and its fused projection (5 x n_embd); per decode window the
    // attention's split-K partials
    float *hqf = nullptr, *hgate = nullptr, *hkv = nullptr, *hiv = nullptr, *hxl = nullptr, *hml = nullptr;
    float *hegr = nullptr, *hegkv = nullptr, *hpart = nullptr;
    int32_t* ecnt = nullptr;   ///< ERNIE-5.5 (ernie.cpp): a DSA layer's cell count per sub-batch token
    // Inkling 2 (inkling2.cpp): AttnRes blocks [rows, ik_blk_stride, n], 3-query mixed inputs [3, sub, n],
    // Q/K/V/R/sinks/dynamic-taps/gate/att and decode split-KV partials
    float *ik_blk = nullptr, *ik_mix = nullptr, *ik_q = nullptr, *ik_k = nullptr, *ik_v = nullptr;
    float *ik_r = nullptr, *ik_sinks = nullptr, *ik_dyn = nullptr, *ik_gate = nullptr, *ik_att = nullptr, *ik_part = nullptr;
    int ik_blk_stride = 0;
    // Mistral 5 (mistral5.cpp): pre-mixer shortcut input, GDP conv/recur buffers, Sparse MQA + DSA indexer buffers
    float *m5_sc_x = nullptr, *m5_qkv = nullptr, *m5_qkv_c = nullptr, *m5_gate = nullptr, *m5_decay = nullptr, *m5_beta = nullptr;
    float *m5_o = nullptr, *m5_k = nullptr, *m5_v = nullptr, *m5_iq = nullptr, *m5_ik = nullptr, *m5_iw = nullptr;
    float *m5_scores = nullptr, *m5_part = nullptr;
    int32_t *m5_sel = nullptr, *m5_sel_cnt = nullptr;
    void* xq_hit = nullptr;   ///< moex: dedicated Q8_1 buffer for s2-overlapped Mistral 5 VRAM hits (decode only)
    int64_t m5_scores_ctx = 0;   ///< moex: allocated row stride of m5_scores (opt.n_ctx for win, right-sized for pr)
};

/// The prompt path's MoE buffers for one chunk (Strata's prefill: GU / H / Hq / Dm / Xq, the group buffers, the
/// grouping tables, the identity row map).
struct MoeBufs {
    int64_t rows = 0;                 ///< T * k
    int64_t cap_grp = 0;              ///< moex: max rows per MMQ group (gu/hq/xq sized for cap_grp when < rows)
    uint8_t *xq = nullptr, *hq = nullptr;
    float *gu = nullptr, *hb = nullptr, *dm = nullptr;
    int64_t ld_gu = 0;                ///< gu's row stride in floats: 2 nf, or n with STRATA_DSV41_DM_ALIAS (moex, §33)
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    int32_t *ident = nullptr, *grp = nullptr;   ///< grp: [src (rows) | slot (rows) | bounds ...] on the device
    size_t grp_cap = 0;               ///< capacity of grp in int32_t elements
};

struct Stream;   ///< a chunk's streamed experts (prompt.cpp)

class Stage {
public:
    Stage(Engine::Impl& m, int di, int dev);
    ~Stage();
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    Engine::Impl& m;
    const Hparams& hp;
    const EngineOptions& opt;
    std::vector<Layer>& L;
    int di = 0, dev = 0;
    int64_t lb = 0, le = 0;          ///< the trunk layers [lb, le)
    bool last = false;               ///< also the head and the NextN block
    cudaStream_t s = nullptr;        ///< compute
    cudaStream_t cs = nullptr;       ///< copies (the prompt path's streamed experts)
    /// moex (DSV41_PLAN §39), opt-in STRATA_DSV41_GRAPH_FORK=1: a captured decode graph's KV row and compressor on a second
    /// stream beside the query's projections (forked after the input's quantization, joined before the indexer)
    cudaStream_t s2 = nullptr;
    cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
    /// moex (DSV41_BACKLOG #105), opt-in STRATA_DSV41_MIX_SIDE=1: a decode window's mixer coefficients - the streams' norm, the
    /// split gemv, the Sinkhorn chain - on a third stream beside the half's attention or MoE (V4.1 reads a half with the PREVIOUS
    /// half's carried pre, so this half's coefficients are first read at its post-mix), joined before mix_out's mhc_post_w
    cudaStream_t s3 = nullptr;
    cudaEvent_t mix_fork = nullptr, mix_join = nullptr;
    bool mix_wait = false;   ///< a half's coefficients are on s3: mix_out waits for mix_join first
    cudaEvent_t ev = nullptr, hand = nullptr, swap_ev = nullptr, dsp_prom_ev = nullptr;
    bool dsp_prom_pending = false;
    EngineStats st;                  ///< this stage's counters (Engine::stats sums them)
    std::atomic<int64_t> us_gate_own{0};   ///< moex (§41): its issuer's share of RecordIo::us_gate (the routing waits, no read in flight)

    // ---- buffers
    Scratch win;                     ///< decode windows (kTmax rows), its own allocation
    Scratch pr;                      ///< the prompt path's (a chunk), carved in the loan
    MoeBufs mb;
    // decode-only buffers (kTmax rows): the routed experts' rows, a GPU expert's scratch, the head
    float *parts = nullptr, *eg = nullptr, *eu = nullptr, *logits = nullptr;
    void* xq3 = nullptr;
    int32_t* amax = nullptr;
    float *mtp_e = nullptr, *mtp_h = nullptr, *mtp_cat = nullptr, *mtp_z = nullptr, *mtp_logits = nullptr;
    int32_t* mtp_amax = nullptr;
    // THE DRAFTER AS A GRAPH (mtp.cpp, Strata's MtpDrafter): the NextN block over Tm rows with its experts resident on
    // this GPU - one captured graph per row count, its inputs in device buffers the host fills before each launch
    float *mtp_hin = nullptr;        ///< (kTmax, n): the hidden rows the block reads (the trunk's post-norm, or its own residual)
    float *mtp_zlast = nullptr;      ///< (n): the block's residual at its last row - the chain's next hidden
    float *mtp_hnlast = nullptr;     ///< (n): ... and its shared_head_norm'd form (the head's input; the alternative chain hidden)
    float* mtp_prob = nullptr;       ///< the draft's probability under softmax (the last row)
    int64_t* mtp_pos = nullptr;      ///< device: the first row's position
    int64_t* h_mtp_pos = nullptr;    ///< pinned source of mtp_pos
    uint8_t* d_zero_mask = nullptr;  ///< (kTmax * k) zeros: moe_combine_pairs with no CPU rows
    int32_t* h_mtp_tok = nullptr;    ///< pinned: the last row's draft token
    float* h_mtp_prob = nullptr;     ///< pinned: ... and its probability
    float* mtp_chain = nullptr;      ///< MiMo (kTmax, n): row i = MTP head i's residual at its last row - head i + 1's hidden
    std::map<int, cudaGraphExec_t> gx_mtp;                  ///< key: head * 64 + rows * 2 + draft
    std::map<int, int> gx_mtp_uses;
    bool mtp_resident = false;       ///< every NextN expert is in this GPU's pinned slots: the block runs without the host
    // the grouped hits' decode buffers are in alloc_decode
    int32_t* dbnd = nullptr;         ///< a dense MMQ product's bounds {0, rows}
    int32_t* hbnd = nullptr;         ///< the heads MMQ's bounds {0, T, 2T, ...} (H + 1)
    int hbnd_T = -1;                 ///< the T hbnd holds
    int hbnd_H = -1;                 ///< ... and the heads (H + 1 bounds)
    void* blas = nullptr;            ///< cuBLAS on this GPU (the prompt path's F32 GEMMs)
    float* bf16_f32 = nullptr;       ///< moex (§62): the largest BF16 weight of this stage's layers widened for a GEMM
    size_t bf16_f32_n = 0;           ///< ... its floats (moex: a larger BF16 matrix is widened and multiplied in row blocks)
    /// moex (DSV41_PLAN §62), STRATA_DSV41_PROMPT_GUESS_LOG=1 (a measurement, nothing else changes): in a gated chunk's MoE the
    /// next layer's routing guessed from this layer's FFN rows (its FFN norm, its router and its top-k: the decode read-ahead's
    /// guess, ahead_compute) and scored when that layer routes against the reads it then needs from the drive
    /// ... and STRATA_DSV41_PROMPT_GUESS=N: the issuer reads the N most guessed of the layer's drive records into SSD cache
    /// slots while its routing comes (Stream::guess_l)
    float* gs_x = nullptr;
    int32_t* gs_ids = nullptr;
    float* gs_wts = nullptr;
    int32_t* gs_hb[2] = {nullptr, nullptr};   ///< pinned: the guessed ids, by the layer's parity
    cudaEvent_t gs_ev[2] = {nullptr, nullptr};
    int gs_for[2] = {-1, -1};        ///< the layer each holds the guess for (-1: none), under gs_mu
    const void* gs_str[2] = {nullptr, nullptr};   ///< ... and the chunk's stream it was made in
    int gs_rows[2] = {0, 0};
    std::mutex gs_mu;
    int64_t gs_cap = 0;              ///< the rows they hold
    int64_t gs_n[10] = {};           ///< layers scored, their drive reads, then (taken, useful) of the top 8 / 16 / 24 / 32
    float* h_embd = nullptr;         ///< pinned: embedding rows on their way up (per stage: stages run concurrently)
    int h_embd_rows = 0;
    std::vector<void*> allocs;
    template <typename T>
    T* dalloc(size_t n, std::string& err);
    void dfree(void* p);   ///< moex: frees a dalloc'd buffer before the stage ends (a grown buffer's old one)

    // ---- the expert slots (this GPU's share of the VRAM tier)
    uint8_t* slots = nullptr;
    bool slots_is_vmm = false;   ///< true when slots points to slot_vmm[di].va (freed via vmm_free, not cudaFree)
    int64_t n_slots = 0, slot_base = 0;
    /// moex (DSV41_PLAN §24, STRATA_DSV41_SLOT_SIZES=1): each slot the size of the expert the plan put in it (its layer's blob:
    /// a swap stays within a layer, a lent slot gets its own expert back) - slot k at slot_off[k], n_slots + 1 offsets; empty
    /// with uniform slots (slot k at k * slot_bytes)
    std::vector<size_t> slot_off;
    size_t lend_bytes(int64_t k) const;   ///< the top k slots' bytes
    int64_t lent = 0;                ///< top slots lent to the prompt path (their experts are not resident meanwhile)
    /// moex (STRATA_DSV41_WCACHE, on by default; STRATA_DSV41_WCACHE_MIB, 384): during a layer-major prompt read, a region of
    /// the loan for the FP8 projections' BF16 copies - a layer's first chunk widens each one into it, its other chunks use
    /// them (Stage::pj's TC3 path; the planes and tiles where they were, so every GEMM is the same call); dropped with the loan
    uint8_t* wcache = nullptr;
    size_t wcache_cap = 0, wcache_used = 0;
    struct WcacheEnt {   ///< a copy's weight: its codes, scales and shape (a view of another shape: another copy)
        const void* d;
        const void* s;
        int n_in, n_out;
        uint16_t* dst;
    };
    std::vector<WcacheEnt> wcache_ent;
    unsigned long long* d_wc_bad = nullptr;   ///< STRATA_X_WCACHE_CHECK=1: [0] words differing, [1] words compared, at hits
    /// Scoped TC3 activation-plane cache in the tail of bf16_f32: avoids re-running split_bf16_planes across consecutive
    /// projections of the same read-only input `x` (GDP 6-way, MQA, V4.1 KV compressor, SwiGLU up/gate).
    const float* tc_x_src = nullptr;
    int tc_x_n = 0, tc_x_T = 0, tc_x_planes = 0;
    bool tc_x_ready = false;
    struct TcXScope {
        Stage& g;
        bool active = false;
        TcXScope(Stage& s_, const float* x, int n_in, int T, bool on = true) : g(s_), active(on) {
            if (active) {
                g.tc_x_src = x;
                g.tc_x_n = n_in;
                g.tc_x_T = T;
                g.tc_x_ready = false;
            }
        }
        void reset() {
            if (active) {
                g.tc_x_src = nullptr;
                g.tc_x_ready = false;
                active = false;
            }
        }
        ~TcXScope() { reset(); }
    };
    /// how many of the top slots the prompt path may borrow: 90% of them, 128 stay, and the drafter's pinned ones (the last
    /// stage's first) are never lent
    int64_t lendable() const;
    /// moex (DSV41_PLAN §28): ... for a layer-major read - STRATA_DSV41_LM_KEEP=N: all but N (opt-in; unset: lendable()'s)
    int64_t lendable_lm() const;
    std::vector<int32_t> lent_keys;  ///< the experts the lent slots held (refilled afterwards)

    // ---- the decode graphs (decode.cpp): Strata's Verifier structure - one captured graph per stage per window variant
    // (T tokens, keep), the host's half of each MoE layer served from mapped memory (the doorbell), the VRAM tier's hits
    // chosen on the DEVICE from a residency table and computed by grouped launches
    volatile uint32_t *db_seq = nullptr, *db_flag = nullptr, *db_abort = nullptr;   // host views of the mapped words
    volatile uint32_t *dd_seq = nullptr, *dd_flag = nullptr, *dd_abort = nullptr;   // device views
    int32_t *db_ids = nullptr, *dd_ids = nullptr;       // the router's ids (published by the GPU)
    float *db_x = nullptr, *dd_x = nullptr;             // the layer's activations (published by the GPU)
    float *db_rows = nullptr, *dd_rows = nullptr;       // the CPU's expert rows (written by the host)
    uint8_t *db_mask = nullptr, *dd_mask = nullptr;     // which (token, expert) pairs the rows hold
    uint8_t *db_strong = nullptr, *dd_strong = nullptr; // STRATA_DSV41_STRONG_CACHE=1: strong-need flags per (token, k)
    void* db_block = nullptr;
    uint32_t *d_pub_cnt = nullptr, *d_wait_cnt = nullptr;   // device counters the doorbell kernels increment
    uint32_t host_seq = 0, host_flag = 0;                   // publishes the host has consumed / flags it has released
    volatile uint32_t *db_egf = nullptr, *dd_egf = nullptr;   // moex (§42, STRATA_DSV41_EG_LATE): the engram rows' word (mapped),
    uint32_t* d_eg_cnt = nullptr;                             // the wait's device count and the words the host has written
    uint32_t host_egf = 0;
    int64_t* d_pos = nullptr;                               // the window's first position (device)
    int64_t* h_pos = nullptr;                               // ... and its pinned source (the eager path)
    // THE STEP'S INPUTS IN MAPPED HOST MEMORY: the host writes them, the graph's first node (window_load) reads them - no copy
    // engine on the window's critical path, where a queued swap DMA would hold the window's start back by milliseconds
    int64_t *in_pos_h = nullptr, *in_pos_d = nullptr;       // the window's first position
    float *in_rows_h = nullptr, *in_rows_d = nullptr;       // (kTmax, n): the first stage's embedding rows
    int32_t *in_res_h = nullptr, *in_res_d = nullptr;       // [n_load * E]: the residency table (stage-local slots), host master copy
    float *out_rows_h = nullptr, *out_rows_d = nullptr;     // (kTmax, 4, n): this stage's residuals for the next GPU
    int64_t res_lo = 0, res_n = 0;                          // this stage's trunk slice of the table, in keys
    int64_t *mtp_in_pos_h = nullptr, *mtp_in_pos_d = nullptr;   // the drafter's: its first position,
    float *mtp_in_rows_h = nullptr, *mtp_in_rows_d = nullptr;   // its embedding rows (kTmax, n),
    int32_t *mtp_out_tok_h = nullptr, *mtp_out_tok_d = nullptr; // its draft and the draft's probability
    float *mtp_out_prob_h = nullptr, *mtp_out_prob_d = nullptr;
    // COUPLED DRAFT SAMPLING (EngineOptions::coupled_draft; mtp.cpp draft_pick): the request's chain on the device, the
    // sampler's ring (only written: no penalties), its scratch, and the MTP cell of the draft being made (mapped: the
    // captured graphs read each round's own), whose verify row draws Philox(seed, cell + 1)
    bool cd_on = false;                                         ///< this request's drafts are coupled samples
    strata::kernels::SamplerParams* cd_params = nullptr;
    int32_t* cd_ring = nullptr;
    void* cd_scratch = nullptr;
    int32_t *cd_cell_h = nullptr, *cd_cell_d = nullptr;
    // PROBABILISTIC DRAFT ACCEPTANCE (opt-in STRATA_SPEC_PROB=1, core/spec_prob.hpp): drafter samples from q and writes
    // q's sparse list (kSpecQStride int32 per draft row) to mapped spec_q_h/spec_q_d; verifier runs exact rejection sampling.
    bool spec_prob_on = false;
    uint32_t spec_round = 0;   ///< SPEC_PROB: the drafting round (spec_decode counts them), in draft_cell's top bits
    /// The drafter's cell for position p - its draw's Philox counter (coupled_draft_counter).  Under SPEC_PROB the drafting
    /// round sits in bits 24-30, so a position drafted again in a later round (after a reject) draws afresh rather than with
    /// the uniform of the draft the reject discarded; coupled drafting keys the cell to the position alone (unchanged)
    int32_t draft_cell(int64_t p) const {
        return spec_prob_on && p >= 0 && p < ((int64_t) 1 << 24) ? (int32_t) (p | ((int64_t) (spec_round & 127u) << 24)) : (int32_t) p;
    }
    int32_t *spec_q_h = nullptr, *spec_q_d = nullptr;             ///< mapped (kTmax, kSpecQStride): drafter's q rows
    int32_t *spec_dtok_d = nullptr, *spec_q_verify_d = nullptr;   ///< device verify inputs: (kTmax) drafts, (kTmax, kSpecQStride) q rows
    /// Embedding rows of `toks` dequantized on the host into `dst` (host memory: pinned, mapped, or the staging buffer).
    /// `pos0` >= 0: toks[t] sits at position pos0 + t, and a position inside one of the request's images (Impl::img) takes
    /// that image's encoder row instead (moex vision; mainline's embedding batch).
    bool embd_rows(const int32_t* toks, int T, float* dst, int64_t pos0 = -1) const;
    int32_t* d_res = nullptr;                               // [n_load * n_expert] stage-local slot of (layer, expert), or -1
    int32_t* d_hslot = nullptr;                             // [kTmax * k] this layer's pairs' slots
    int32_t *d_cslot = nullptr, *d_ccnt = nullptr, *d_cpairs = nullptr;   // slot-coalesced grouped MMVQ tables
    float *hit_g = nullptr, *hit_u = nullptr, *hit_parts = nullptr;
    void* hit_xq = nullptr;
    const int64_t* gpos = nullptr;                          // set while a graph is captured: dsa() reads positions from d_pos
    std::map<int, cudaGraphExec_t> gx;                      // window variants, key T * 2 + keep
    std::map<int, int> gx_uses;
    std::map<int, std::vector<char>> gx_hit_ok;             // captured hit_ok per graph variant (restored on replay)
    std::map<int, std::vector<char>> gx_strong_pub_ok;      // captured strong_pub_ok per graph variant (restored on replay)
    std::vector<char> hit_ok;                               // per layer: the graph computes its VRAM hits (grouped launches)
    std::vector<char> strong_pub_ok;                        // per layer: route_publish wrote db_strong for this layer
    bool graph_ok = true;
    bool alloc_decode(std::string& err);
    bool graph_ready(int T, bool keep, std::string& err);   // captured on the second use of a variant
    bool capture_window(int T, bool keep, std::string& err);
    void layer_graph_body(int il, int T, bool keep, bool& flat_ok);
    bool service_moe(int il, int T, std::string& err, std::atomic<bool>* notify_after_doorbell = nullptr,
                     const std::atomic<bool>* wait_before_release = nullptr,
                     const std::atomic<bool>* abort_wait = nullptr);   // the host's half of a MoE layer: doorbell, misses, release
    // Pipelined 2-GPU speculative verification scratch (STRATA_SSD_SPEC_PIPE=1; lazily allocated only when used)
    std::vector<uint8_t> stage_act_q;                       // per-stage quantized activations for concurrent service_moe
    // Reusable per-stage service_moe host scratch (eliminates 40x/window heap alloc/free; safe across g0/g1 pipeline threads)
    std::vector<kc::ExpertJobMulti> sm_jobs;
    std::vector<int64_t> sm_keys;
    std::vector<uint8_t> sm_strong;
    std::vector<int32_t> sm_pred;
    int pipe_row_off = 0;                                   // window row offset for micro-batch B spec_picks
    float* pipe_dsp_feat = nullptr;                         // GPU 1 saved DSpark features [kTmax, nt * n]
    float* pipe_df_feat = nullptr;                          // GPU 1 saved DFlash / Inkling 2 DSpark features [kTmax, nt * n]
    std::vector<float> pipe_df_map_h;                       // GPU 0 saved mapped host features [kTmax, df_ncol * n]
    float* pipe_ik_conv = nullptr;                          // saved Inkling 2 short-conv rollback buffers for micro-batch A
    size_t pipe_ik_conv_floats = 0;
    void release_gpu_waits();                               // the abort word: no spin kernel outlives a failed request
    /// the buffers a checkpoint copies: the recurrent state and the indexer rings of this stage's layers (and the NextN's)
    void state_regions(std::vector<std::pair<void*, size_t>>& out) const;
    void state_regions_layer(int64_t il, std::vector<std::pair<void*, size_t>>& out) const;   ///< layer il's part of them
    size_t state_layer_offset(int64_t il) const;   ///< where layer il's part starts, in state_regions' order
    /// moex (DSV41_PLAN §57): the POSITIONAL rows a conversation of `len` positions holds on this stage's layers - DeepSeek-V4's
    /// compressed rows and indexer rows, V4.1's KV sources' (packed or F16), rows [0, len / ratio] of each (dsv41.cpp)
    void positional_regions(int64_t len, std::vector<std::pair<void*, size_t>>& out) const;

    // ---- the prompt path
    std::unique_ptr<mmq::Context> mq;
    uint8_t* ring = nullptr;
    int ring_n = 0;
    size_t ring_stride = 0;
    std::vector<cudaEvent_t> copied, used;
    std::vector<int> used_of;
    std::vector<char> live;
    int32_t* h_ids = nullptr;        ///< pinned: a chunk's routed ids
    /// moex (STRATA_DSV41_STRONG_LEARN): layer smark_il's marks of the running chunk (Impl::strong_on) - h_smark, mapped
    /// pinned host memory (no VRAM: the VRAM plan and the loans see the same free memory as without the learner), which the
    /// kernel writes on `s` before the routing's readback; strong_take() counts them once that readback has landed
    uint8_t* h_smark = nullptr;
    int smark_il = -1;
    void strong_mark(int il, int T, bool accumulate = false);
    void strong_take();
    int32_t* h_grp = nullptr;        ///< pinned: the grouping tables (mirrors mb.grp)
    float* h_hand[2] = {nullptr, nullptr};   ///< pinned: the residual rows handed to the next stage (double buffer)
    uint8_t* own_prompt = nullptr;   ///< the prompt buffers' own allocation when nothing is lent
    /// moex (DSV41_BACKLOG #76), STRATA_DSV41_LAYER_MAJOR=1: the first stage reads a WINDOW of chunks layer by layer - every
    /// chunk through layer il before layer il + 1, each layer's streamed experts read once and held in the ring for all of
    /// them.  Each chunk keeps its own rows that cross layers (replay_shift's list: the streams, the carried pre-mix, the
    /// top-k lists, the candidate masks; chunk 0's are the scratch's) and its own engram rows; every (layer, chunk) runs
    /// exactly as the chunk loop runs it, so the output is the same bit for bit
    struct LmRows {
        float* R = nullptr;
        float* cpre = nullptr;
        int32_t* dsel = nullptr;
        uint8_t* dcand = nullptr;
        float* ik_blk = nullptr;
    };
    struct LmChunk {
        const int32_t* toks = nullptr;
        int T = 0;
        int64_t pos0 = 0;
        const float* hand_in = nullptr;
        const int32_t* next_toks = nullptr;
        int n_next = 0;
    };
    int lm_k = 0;                    ///< the window's chunks the next lend makes room for (Impl::prompt sets it; 0: off)
    int lm_ring = 0;                 ///< per-stage layer-major ring capacity (0: default hp.n_expert; Mistral 5 wave mode: adaptive)
    std::vector<LmRows> lmw;         ///< [chunk of the window], carved by lend
    // Mistral 5 wave-partitioned layer-major staging (allocated lazily only when a layer's routed experts exceed ring_n;
    // freed on exit from prompt() so decode holds zero extra host RAM)
    float* lm_hxl_h = nullptr;
    float* lm_dm_h = nullptr;
    size_t lm_hxl_cap = 0;
    size_t lm_dm_cap = 0;
    uint8_t* lm_snap_h = nullptr;
    size_t lm_snap_h_bytes = 0;
    bool lm_wave_ensure(size_t hxl_floats, size_t dm_floats, std::string& err);
    void lm_wave_free();
    /// moex, opt-in STRATA_DSV41_WINDOW_GATE=1: a window's stream gated - each MoE layer's routing, every
    /// chunk's, before the layer's FFN halves (prompt_window), and the issuer reads the experts some chunk routes (the others'
    /// slots go back unread) in place of every non-resident one.  lw_ids / lw_wts: chunk c's ids and weights at c x lw_cap x k
    /// (Stream::pre_ids hands the running chunk's to moe_prompt); lw_cpre: a chunk's carried pre-mix kept across its routing
    /// (V4.1's FFN mixer writes it).  Device memory of its own, grown as windows need (lw_grow), kept for the stage's life
    int32_t* lw_ids = nullptr;
    float* lw_wts = nullptr;
    float* lw_cpre = nullptr;
    int32_t* lw_h_ids = nullptr;     ///< pinned host copy of lw_ids (eliminates per-chunk D2H syncs & Pass-1 re-reads)
    cudaEvent_t lw_ev[2] = {nullptr, nullptr};   ///< async D2H completion events for incremental WINDOW_GATE routing
    int64_t lw_cap = 0;              ///< the rows of a chunk's slice
    int lw_k = 0;                    ///< ... and the slices
    bool lw_off = false;             ///< ... could not be allocated once: this stage's windows stream ungated from then on
    bool lw_grow(int K, int64_t rows, std::string& err);   ///< the buffers for K chunks of up to `rows` rows
    /// ... and, where the GPU has the free memory, the routing pass's FFN mixer rows for the FFN pass (prompt_window), at most
    /// 256 MiB; a prompt call's, freed at its end
    float* lm_mix = nullptr;
    size_t lm_mix_bytes = 0;
    size_t lm_mix_no = 0;            ///< the smallest size this call had no room for (0: none yet)
    bool lm_mix_ensure(size_t bytes);
    void lm_mix_free();
    /// moex (DSV41_PLAN §63), opt-in STRATA_DSV41_LM_HOST=1: a window of more chunks than the loan holds rows for - lm_win of
    /// them, their rows in pinned host memory (lmh: per chunk [R | the carried pre-mix | the top-k lists | the candidate masks],
    /// each part T rows long, so the first two are the hand-off's layout), the loan's lm_k sets their staging ring: (layer,
    /// chunk) p runs in set p mod lm_k, its rows copied up on lm_cs[0] before and back on lm_cs[1] after
    int lm_win = 0;
    std::vector<uint8_t*> lmh;
    size_t lmh_bytes = 0;            ///< each lmh buffer's bytes
    /// moex (§63 step 2): lmh lent from the SSD cache's blocks for this call (Impl::cache_lend; given back at its end, never
    /// freed), and each block's chunk's engram rows after its rows - egc (host) / egc_d (device), egc_cap rows a layer
    bool lmh_lent = false;
    std::vector<uint8_t*> egc, egc_d;
    int egc_cap = 0;
    /// ... with two host windows in flight (STRATA_DSV41_LM_HOST=2): the running window's first buffer (lmh, egc) and the
    /// window's chunks - a window's set is (window mod 2) x lmh_wk; 0, 0: one set
    int lmh_off = 0, lmh_wk = 0;
    cudaStream_t lm_cs[2] = {nullptr, nullptr};
    std::vector<cudaEvent_t> lm_up_ev, lm_done_ev, lm_dn_ev;   ///< [set]: its rows up, its layer run, its rows back
    /// ... the windows' engram rows: two buffers (mapped; eg_pr_grow's layout), each a window's chunks' rows one after the
    /// other - the next window's fetched while this one runs (lm_next names it); eg_rbase: the running chunk's first row
    uint8_t *eg_lm_h[2] = {nullptr, nullptr}, *eg_lm_d[2] = {nullptr, nullptr};
    int eg_lm_cap = 0;
    std::vector<std::promise<std::string>> eg_lm_p[2];      ///< each chunk's rows in buffer b: "" or the error
    std::vector<std::shared_future<std::string>> eg_lm_cf[2];
    /// moex (#147, §76): ... of its engram layers after the first (eg_lm_p / eg_lm_cf: the first's) - the fetch reads every
    /// chunk's first-layer rows, then the others', so layer 1 does not wait for layer 14's rows
    std::vector<std::promise<std::string>> eg_lm_p2[2];
    std::vector<std::shared_future<std::string>> eg_lm_cf2[2];
    std::future<void> eg_lm_job[2];                         ///< the fetch filling buffer b, chunk by chunk
    int64_t eg_lm_pos[2] = {-1, -1};
    int eg_lm_T[2] = {0, 0};
    std::vector<LmChunk> lm_next;
    void eg_lm_fetch(int b, const std::vector<LmChunk>& w);   ///< the rows of window w into buffer b, on a worker
    void eg_lm_drop();                                        ///< every fetch waited out, the buffers named nothing
    std::vector<float*> h_lm;        ///< pinned: each chunk's rows handed on to the next stage
    int h_lm_rows = 0;
    bool eg_lm_grow(int k, int rows, std::string& err);
    size_t lm_extra_bytes(int rows, int k, int kw = 0) const;   ///< ... a window of k chunks (kw: its chunks when more, §63)
    bool prompt_window(const std::vector<LmChunk>& w, std::string& err);
    void lm_rows(int c);             ///< chunk c's rows active (R, cpre, dsel, dcand)

    // ---- compute: the active scratch's pointers (use())
    void use(const Scratch& x);
    float *R = nullptr, *cur = nullptr, *out = nullptr, *coef = nullptr, *router = nullptr, *wts = nullptr;
    float *shared = nullptr, *h = nullptr;
    int32_t* ids = nullptr;
    float *flat = nullptr, *mixes = nullptr, *hc_part = nullptr;
    void *xq = nullptr, *xq2 = nullptr;
    float *pq = nullptr, *pk = nullptr, *pv = nullptr, *cq = nullptr, *ck = nullptr, *cv = nullptr, *fa = nullptr;
    float *g = nullptr, *beta = nullptr, *o = nullptr, *ga = nullptr, *g2 = nullptr, *y = nullptr;
    float *qr = nullptr, *q = nullptr, *q_hm = nullptr, *kv = nullptr, *qabs = nullptr, *qabs_hm = nullptr;
    float *iq = nullptr, *ikw = nullptr, *igw = nullptr, *w32 = nullptr, *score = nullptr, *ctx = nullptr;
    float *ctx_hm = nullptr, *o2 = nullptr, *o2_hm = nullptr, *partial = nullptr;
    int32_t* cells = nullptr;
    float *fg = nullptr, *fu = nullptr, *sg = nullptr, *su = nullptr;
    float *qkv = nullptr, *att = nullptr, *gpart = nullptr;
    float *dq = nullptr, *dkv = nullptr, *dakv = nullptr, *dgs = nullptr, *dlakv = nullptr, *dlgs = nullptr, *diq = nullptr;
    float *dw = nullptr, *dscore = nullptr, *datt = nullptr, *doa = nullptr, *doa_hm = nullptr, *dapart = nullptr;
    int32_t *dsel = nullptr, *dhash = nullptr;
    float *cpre = nullptr, *dlat = nullptr, *dik = nullptr;   ///< DeepSeek-V4.1 (Scratch)
    float* cpre_b = nullptr;   ///< moex (#105): the carried pre's second buffer
    uint8_t* dcand = nullptr;
    int32_t *dclist = nullptr, *dccount = nullptr;   ///< moex (§56 C): CAND_ONLY's lists (Scratch)
    uint32_t* dckeys = nullptr;                      ///< moex: the candidates' block keys (Scratch)
    uint32_t* dsel_ws = nullptr;                     ///< ... this scratch's
    float *hqf = nullptr, *hgate = nullptr, *hkv = nullptr, *hiv = nullptr, *hxl = nullptr, *hml = nullptr;   ///< Hy4 (Scratch)
    float *hegr = nullptr, *hegkv = nullptr, *hpart = nullptr;
    int32_t* ecnt = nullptr;         ///< ERNIE-5.5 (Scratch)
    float *ik_blk = nullptr, *ik_mix = nullptr, *ik_q = nullptr, *ik_k = nullptr, *ik_v = nullptr;
    float *ik_r = nullptr, *ik_sinks = nullptr, *ik_dyn = nullptr, *ik_gate = nullptr, *ik_att = nullptr, *ik_part = nullptr;
    int ik_blk_stride = 0;
    float *m5_sc_x = nullptr, *m5_qkv = nullptr, *m5_qkv_c = nullptr, *m5_gate = nullptr, *m5_decay = nullptr, *m5_beta = nullptr;
    float *m5_o = nullptr, *m5_k = nullptr, *m5_v = nullptr, *m5_iq = nullptr, *m5_ik = nullptr, *m5_iw = nullptr;
    float *m5_scores = nullptr, *m5_part = nullptr;
    int32_t *m5_sel = nullptr, *m5_sel_cnt = nullptr;
    void* xq_hit = nullptr;          ///< moex: dedicated Q8_1 buffer for s2-overlapped Mistral 5 VRAM hits
    int64_t m5_scores_ctx = 0;       ///< moex: active row stride of m5_scores
    void* m5_sel_ws = nullptr;       ///< moex: the multi-block DSA selection's workspace (long contexts; alloc_state_mistral5)
    int SB = kTmax;                  ///< the active scratch's sub-batch
    // Hy4-flash (hy4.cpp): its attention, the latent MoE's ends, and the Engram's write into the streams of rows [r0, r0
    // + T) before layer il (its rows and validity on this stage's device: hy_eg_rows (cap rows of layer slot j at j * cap * cols
    // * dim), hy_eg_valid (cap x cols))
    void hy4_attn(int il, int64_t pos0, int T, const float* in, float* out_r);
    void hy4_engram(int il, int j, int r0, int T, const uint8_t* rows_base, const float* valid_base, int cap);
    void hy4_moe_in(int il, int T, const float* in_r = nullptr);   ///< the experts' latent input xl = routed_down(in_r ? in_r : cur)
    void hy4_moe_out(int il, int T, float* out_r, bool skip_shared_add = false);   ///< out = routed_up(hml) + shared, then the MLP's post-norm
    // ERNIE-5.5-Flash (ernie.cpp): the attention of an HCA layer (DeepSeek-V4's ratio 128) or a DSA layer (Hy4's MLA over
    // the lightning indexer's positions and the window), each with the output gate and VHA
    void ernie_attn(int il, int64_t pos0, int T, const float* in, float* out_r);
    void ernie_hca(int il, int64_t pos0, int T, const float* in, float* out_r);
    void ernie_dsa(int il, int64_t pos0, int T, const float* in, float* out_r);
    // Inkling 2 (inkling2.cpp): embedding norm, block AttnRes mix_in/mix_out, GQA + short-conv + rel-bias attention,
    // post-FFN short-conv, and head pre-mix + norm
    void inkling2_tok_norm(int T, int64_t pos0);
    void inkling2_mix_in(int il, int T, const float* Rr, float* cur_r, bool attn);
    void inkling2_attn(int il, int64_t pos0, int T, const float* in, float* out_r, bool keep, float* fuse_R = nullptr);
    void inkling2_mix_out(int il, int T, const float* x, float* Rr, bool attn);
    void inkling2_post_ffn(int il, int T, float* out_r, bool keep);
    void inkling2_post_ffn_mix_out(int il, int T, const float* out_r, float* Rr, bool keep);
    void inkling2_head_pre(int T);
    int ik_blk_cap() const { return hp.arch == Arch::inkling2 ? (int) hp.ik_blocks_before(le) : 0; }
    // BailingMoE3 / Ling-3 (bailingmoe3.cpp): no-LoRA KDA + full-context Gated MLA
    void bailingmoe3_kda(int il, int T, const float* in, float* out_r, bool keep);
    void bailingmoe3_mla(int il, int64_t pos0, int T, const float* in, float* out_r);
    // Mistral 5 (mistral5.cpp): Gated DeltaProduct + NoPE Sparse MQA with FP8 DSA indexer + clamped ReLU^2 FFN
    void mistral5_gdp(int il, int T, const float* in, float* out_r, bool keep);
    void mistral5_mqa(int il, int64_t pos0, int T, const float* in, float* out_r);
    void mistral5_mqa_kv_only(int il, int64_t pos0, int T, const float* in);   ///< MTP prompt cache fill without full attn/MoE
    void m5_relu2_ffn(int il, int T, const DT& w1, const DT& w2, float clamp_scale, const float* in, float* out_r);
    uint8_t* hy_eg_rows = nullptr;      ///< a decode window's (kTmax a slot, allocated once: the graphs read it there)
    float* hy_eg_valid = nullptr;
    int hy_eg_cap = 0;
    bool hy_eg_grow(int rows, std::string& err);
    uint8_t* hy_egp_rows = nullptr;     ///< a prompt chunk's (this stage's slots; grown to the chunk) and its pinned staging
    float* hy_egp_valid = nullptr;
    uint8_t* h_egp_rows = nullptr;
    float* h_egp_valid = nullptr;
    int hy_egp_cap = 0;
    int hy_egp_j0 = 0, hy_egp_nj = 0;   ///< this stage's Engram slots j0 .. j0 + nj - 1: the chunk buffers' slot j - j0
    bool hy_egp_grow(int rows, std::string& err);
    /// moex vision (opt.images): the request's M-RoPE table on this stage's GPU (hy4_kernels.hpp Hy4MPos; Impl::hy4_mpos_set
    /// writes it as a request starts), passed to every rotation; null: the token indices
    int64_t* hy_mpos = nullptr;
    /// moex bailingmoe3 opt-in YaRN inv_freq[n_rot/2] on this stage's GPU; null when unscaled
    float* b3_inv_freq = nullptr;
    /// DeepSeek-V4's hash layers route by token: the rows' token ids on the device for the MoE that runs next - the decode
    /// graph's mapped in_tok_d, or tok_buf (the eager windows, the prompt path's chunk), set by the caller of the layers
    const int32_t* d_toks = nullptr;
    int32_t* tok_buf = nullptr;
    int tok_cap = 0;
    /// Uploads T token ids into tok_buf (grown as needed) on this stage's stream and points d_toks at it.
    bool upload_toks(const int32_t* toks, int T, std::string& err);
    // DeepSeek-V4's DSpark drafter (dspark.cpp; the last stage): the trunk's features of the rows a window or a prompt chunk
    // read - the streams' mean at the input of each of the drafter's target layers (n_layer: the trunk's output) - then
    // fused into its blocks' K = V rings (inject), and a block of drafts from an anchor token (draft)
    bool attn_noncausal = false;     ///< dsv4(): the batch's rows see each other (DSpark's noise block, an image span)
    bool attn_block = false;         ///< dsv41(): DeepSeek-V4.1 DSpark's block - every row sees the 128 positions before it and the block
    bool image_batch = false;        ///< route(): the batch is a DeepSeek-V4 image span (exp_probs_b_vl, no tid2eid)
    /// moex (DSV41_BACKLOG #113), STRATA_DSV41_PIC_MERGE=1: a DeepSeek-V4.1 call reading text and pictures together - route()
    /// and the engram take each row's kind from its position (img_pos0: the position of prompt_layer's row 0)
    bool img_mix = false;
    int64_t img_pos0 = -1;
    float* dsp_feat = nullptr;       ///< (dsp_rows, n_target * n): the captured features
    float* dsp_tmp = nullptr;        ///< (dsp_rows, n): one target layer's streams' mean
    float* dsp_g = nullptr;          ///< (dsp_rows, n): the fused features (fc, enc norm)
    float* dsp_logits = nullptr;     ///< (kTmax, n_vocab): the drafter's logits
    float* dsp_bias = nullptr;       ///< (n_vocab): the Markov head's bias for one block position
    float* dsp_cin = nullptr;        ///< V4.1: (kTmax, n_embd + rank) the confidence head's inputs
    float* dsp_cout = nullptr;       ///< V4.1: (kTmax) its outputs
    float dsp_conf[kTmax] = {0};     ///< V4.1: the last draft block's confidences (the head's logits, one per draft)
    int dsp_rows = 0;
    int32_t* dsp_dprev = nullptr;    ///< the Markov head on the device: [0] the anchor, [i + 1] draft i (kTmax + 1)
    float* dsp_dprob = nullptr;      ///< ... draft i's probability (kTmax)
    void* dsp_ap_scratch = nullptr;  ///< 64-CTA argmax_prob scratch for DSpark Markov head
    float *dsp_emb_h = nullptr, *dsp_emb_d = nullptr;     ///< mapped (kTmax, n): DSpark block embeddings (ARENA_MAPPED)
    int32_t *dsp_tok_h = nullptr, *dsp_tok_d = nullptr;   ///< mapped (kTmax + 1): anchor + drafted tokens
    float *dsp_prob_h = nullptr, *dsp_prob_d = nullptr;   ///< mapped (kTmax): draft probabilities
    float *dsp_conf_h = nullptr, *dsp_conf_d = nullptr;   ///< mapped (kTmax): confidence head logits
    int32_t *dsp_cell_h = nullptr, *dsp_cell_d = nullptr; ///< mapped (kTmax): coupled-draft cells
    int64_t *dsp_pos_h = nullptr, *dsp_pos_d = nullptr;   ///< mapped (2): [0] inject pos0, [1] draft pos (DSPARK_GRAPH)
    int dsp_mask_cached = 0;                              ///< rows [1, dsp_mask_cached) of dsp_emb_h hold d.mask
    bool dsp_graphs_off = false;                          ///< DSpark CUDA graphs disabled after a capture failure
    std::unordered_map<int, cudaGraphExec_t> dsp_inj_gx;  ///< DSpark inject graphs, keyed by rows
    std::unordered_map<int, cudaGraphExec_t> dsp_gx1;     ///< DSpark blocks+head-norm graphs, keyed by T
    std::unordered_map<int, cudaGraphExec_t> dsp_gx2;     ///< DSpark Markov+sample+conf graphs, keyed by T*4+cd_on+2*spec_prob_on
    std::unordered_map<int, int> dsp_inj_uses, dsp_gx1_uses, dsp_gx2_uses;
    double dsp_last_ms = 0;                               ///< last DSpark draft step wall time (DflashGate)
    int32_t dsp_tok[kTmax] = {0};    ///< the last draft block's tokens and their probabilities (catch-up -> chain steps)
    float dsp_prob[kTmax] = {0};
    int dsp_n = 0;
    /// The features of rows [r0, r0 + rows) of the active scratch's streams at target layer il's input (il == n_layer: the
    /// trunk's output) into dsp_feat rows [0, rows); nothing when il is not a target layer.
    void dspark_capture(int il, int r0, int rows);
    /// The captured features' first `rows` rows (positions pos0..) into every drafter block's ring.
    bool dspark_inject(int rows, int64_t pos0, std::string& err, bool use_graph = false);
    /// A block of n drafts after `anchor` at position pos (dsp_tok / dsp_prob).
    bool dspark_draft(int32_t anchor, int64_t pos, int n, std::string& err, float early_conf = 0.0f, float early_cum = 0.0f,
                      bool async_tail = false);
    /// `async_tail`: it may return with the head and the Markov chain still queued (dsp_pend_async; the captured graphs only) -
    /// dspark_draft_finish then waits for them and reads the drafts.
    bool dspark_draft_finish(std::string& err);
    bool dsp_pend_async = false;
    int dsp_pend_T = 0;
    int32_t dsp_pend_anchor = 0;
    int64_t dsp_pend_pos = 0;
    bool dsp_pend_dv = false;
    double dsp_pend_ms = 0.0, dsp_pend_pool = 0.0, dsp_pend_mk = 0.0;   ///< the launch's own time, its experts', its Markov part's
    /// STRATA_DSV41_DSPARK_VRAM_MIB: between draft steps, the drafter's most routed experts into its VRAM slots (dspark.cpp)
    bool dspark_vram_promote(std::string& err);
    bool dspark_moe(int il, int T, std::string& err);
    int32_t *in_tok_h = nullptr, *in_tok_d = nullptr;       ///< the decode window's token ids in mapped memory (the first stage)
    // MiMo's DFlash drafter (dflash.cpp): the trunk's residual at the input of each target layer (n_layer: its output) for
    // the rows a window or a prompt chunk read.  A target layer on an earlier stage writes its window rows into that stage's
    // mapped block (df_map) and its chunk tails into a pinned double buffer (h_dfl, by chunk parity); the last stage gathers
    // them beside its own (df_feat: windows; df_feat_pr: chunk tails, carved in the loan) and injects them into the drafter's
    // K / V rings (fc, the encoder norm, every block's k / v projections, k norm, RoPE).
    float* df_feat = nullptr;        ///< last: (kTmax, nt * n) a window's features, target k at column k
    float* df_g = nullptr;           ///< last: (kTmax, n) the fused features
    float* df_k = nullptr;           ///< last: (kTmax, nkv * hd) then V right after, kTmax rows of each
    void* df_xq = nullptr;           ///< last: Q8_1 of kTmax rows of the widest projection input (fc's nt * n)
    float *df_feat_pr = nullptr, *df_g_pr = nullptr, *df_k_pr = nullptr;   ///< last: the same for a chunk's tail (the loan)
    float *df_map_h = nullptr, *df_map_d = nullptr;   ///< earlier stage: (kTmax, df_ncol * n) mapped, its targets' window rows
    float* h_dfl[2] = {nullptr, nullptr};             ///< earlier stage: pinned (dfl_cap, df_ncol * n) chunk tails
    int df_ncol = 0;                 ///< target layers this stage captures for the last one (an earlier stage)
    int dfl_par = 0;                 ///< earlier stage: the h_dfl this chunk writes (the hand-off buffer's parity)
    const float* dfl_in = nullptr;   ///< last: the earlier stage's h_dfl of this chunk (set before its prompt_chunk)
    // the noise block (last stage): its residual, norm, Q, K / V, attention, output, FFN, Q8_1 rows, split-K partials, and the
    // block's tokens / probabilities / coupled-sampling cells in mapped memory
    float *df_x = nullptr, *df_nn = nullptr, *df_q = nullptr, *df_kvn = nullptr, *df_att = nullptr, *df_o = nullptr;
    float *df_fg = nullptr, *df_fu = nullptr, *df_part = nullptr;
    void* df_bxq = nullptr;
    float *df_in_h = nullptr, *df_in_d = nullptr;     ///< mapped (kTmax, n): the block's embeddings (anchor, then the masks)
    int32_t *df_tok_h = nullptr, *df_tok_d = nullptr;
    float *df_prob_h = nullptr, *df_prob_d = nullptr;
    int32_t *df_cell_h = nullptr, *df_cell_d = nullptr;   ///< mapped: draft j's MTP cell (its verify row's position - 1)
    int32_t df_tok[kTmax] = {0};     ///< the last block's drafts and their probabilities (catch-up -> chain steps)
    float df_prob[kTmax] = {0};
    int df_n = 0;
    /// The rows [r0, r0 + rows) of the active scratch's residual at target layer il's input into the drafter's buffers (a
    /// window: rows from 0; `tail`: a prompt chunk's last rows); nothing when il is not a target layer.
    void dflash_capture(int il, int r0, int rows, bool tail);
    /// The captured features' first `rows` rows (positions pos0..) into the drafter's rings (`tail`: the chunk's buffers).
    bool dflash_inject(int rows, int64_t pos0, bool tail, std::string& err);
    /// The catch-up after a window: its kept rows [pos0, pos0 + rows) into the rings, then the noise block [anchor, mask x
    /// (block - 1)] at pos0 + rows: df_tok / df_prob for block positions 1 .. block - 1 (the argmax and its probability, or coupled
    /// samples against the next window's rows).  One captured graph per (rows, coupled) after a variant's first use.
    bool dflash_step(int rows, int32_t anchor, int64_t pos0, std::string& err);
    void dflash_inject_ops(int rows, int64_t pos0, const int64_t* pos_dev);   ///< a window's inject, kernels only
    void dflash_block_ops(int64_t pos, const int64_t* pos_dev);               ///< the noise block + head + picks, kernels only
    /// y (rows, w.n_out) = x (rows, w.n_in) W^T: MMQ past a window (the prompt path's loan), else quantize + dflash_mm
    void dflash_proj(const DT& w, const float* x, int rows, float* y);
    /// y (T <= 8 columns) = W x for the drafter: Q8_0 on int8 tensor cores (q8_mma_w), else MMVQ
    void dflash_mm(const DT& w, const void* xq_, float* y, int T);
    int64_t *df_pos_h = nullptr, *df_pos_d = nullptr;   ///< mapped: the inject's first position, the block's
    std::map<int, cudaGraphExec_t> df_gx;               ///< key: rows * 2 + coupled
    std::map<int, int> df_gx_uses;
    bool df_graphs_off = false;
    double df_last_ms = 0;                              ///< the last draft step's wall time (the window policy's cost)
    // Hy4-flash's DFly2 drafter (hy4_dfly.cpp), on the last stage: the capture rings (kTmax rows by position: the trunk's
    // cells at the drafter's target layers - each target layer's stage holds its own -, the head's normed rows), the query
    // block's buffers, and the drafts
    struct Dfy {
        int32_t* cells = nullptr;     ///< (target slots, kTmax, max_cells): the trunk's cells at its target layers
        float* h = nullptr;           ///< (kTmax, n): the head's normed rows (vLLM's target hidden: norm(hc_head(x)))
        float *x = nullptr, *xn = nullptr, *qr = nullptr, *q = nullptr, *kv = nullptr, *qf = nullptr, *qhm = nullptr, *qahm = nullptr;
        float *ctx = nullptr, *ctxhm = nullptr, *o2hm = nullptr, *o2 = nullptr, *gate = nullptr, *o = nullptr, *fg = nullptr, *fu = nullptr;
        float *part = nullptr, *cat = nullptr, *cg = nullptr, *cu = nullptr, *cd = nullptr, *hc = nullptr, *logits = nullptr;
        float* emb0 = nullptr;        ///< (n): the bonus token's own embedding (the correction's first previous token)
        void *xq = nullptr, *xq2 = nullptr;
        int32_t *dcells = nullptr, *counts = nullptr;
        float *emb_h = nullptr, *emb_d = nullptr;     ///< mapped (kTmax + 1, n): the block's embeddings, then a draft's
        int32_t *tok_h = nullptr, *tok_d = nullptr;   ///< mapped: a step's draft (argmax or coupled sample) and its probability
        float *prob_h = nullptr, *prob_d = nullptr;
        int32_t *cell_h = nullptr, *cell_d = nullptr; ///< mapped: draft j's cell (its verify row's position - 1, coupled drafts)
        int stride = 0;               ///< a draft row's cells
    } dfy;
    int32_t dfy_tok[kTmax] = {0};     ///< the last block's drafts and their probabilities (catch-up -> chain steps)
    float dfy_prob[kTmax] = {0};
    int dfy_n = 0;
    double dfy_last_ms = 0;
    /// trunk layer il's cells (T rows from pos0; a graph: gpos) into its target slot's ring - nothing when il is not one
    void dfly_capture_cells(int il, const int32_t* cells, int64_t pos0, int T);
    /// the head's normed rows (T from pos0) into the ring (after head())
    void dfly_capture_h(int64_t pos0, int T);
    /// The catch-up after a window: the query block [bonus, mask x (block - 1)] at pos0 + rows, from the kept row before it -
    /// dfy_tok / dfy_prob for block positions 1 .. block - 1 (each the argmax of the head over the corrected row)
    bool dfly_step(int rows, int32_t bonus, int64_t pos0, std::string& err);
    /// Trunk LM head for speculative drafters (hx [T, n] -> out_logits [T, V]), supporting Split Q4_0 draft head
    /// (STRATA_DSV41_DRAFT_Q4_HEAD=1), BF16 HEAD_SPLIT (m.head_lo > 0), and single-GPU output.weight
    void lm_head_draft(const float* hx, float* out_logits, int T);
    /// The last stage's chunk-tail buffers (df_feat_pr, df_g_pr, df_k_pr) for a chunk of `rows`, carved in its loan
    static size_t dflash_tail_bytes(const Engine::Impl& m, int rows);
    /// Inkling 2 DSpark drafter (inkling2_dspark.cpp): Markov RNN head buffers and per-stage pinned prompt tap staging
    struct IkDsp {
        float* f_rnn = nullptr;                                   ///< last: (n) Markov DFlare context of last committed row
        float *mk_state = nullptr, *mk_inp = nullptr, *mk_proj = nullptr, *mk_lat = nullptr;
        float *mk_dh = nullptr, *mk_h = nullptr;
        int32_t *anchor_h = nullptr, *anchor_d = nullptr;         ///< mapped anchor token id for GPU-side RNN chaining
        float *feat_pr = nullptr, *g_pr = nullptr, *k_pr = nullptr;   ///< last: prompt inject buffers carved in loan
        std::vector<int> my_taps;                                 ///< indices into ik_dsp->tl (< n_layer) owned by this stage
        std::vector<float*> tap_h;                                ///< pinned prompt tap slots: [my_taps.size(), tap_cap_rows, n]
        int tap_cap_rows = 0;
        int tap_slot = 0;                                         ///< active slot written by ik_dspark_capture(..., true)
        int tap_out_base = 0;                                     ///< non-last: base slot written in current layer-major window
        int tap_in_base = 0;                                      ///< last: base slot of earlier stage's tap_h for current chunk/window
    } ikd;
    static size_t ik_dspark_prompt_bytes(const Engine::Impl& m, int rows);
    bool ik_dspark_ensure_tap_host(int n_slots, int rows, std::string& err);
    void ik_dspark_capture(int il, int r0, int rows, bool prompt);
    void ik_dspark_mat(const DT& w, const float* x, const void* xq_, float* y, int T);
    bool ik_dspark_inject_win(int rows, int64_t pos0, std::string& err);
    bool ik_dspark_inject_prompt(int rows, int64_t pos0, int g0_slot, int g1_slot, std::string& err);
    bool ik_dspark_step(int rows, int32_t anchor, int64_t pos0, std::string& err);

    bool alloc(std::string& err);    ///< streams, events, the decode scratch and buffers
    static size_t scratch_bytes(const Engine::Impl& m, int rows, int sub, int cand_rows = 1, int ik_blks = -1);
    void carve(Scratch& x, uint8_t* base, int rows, int sub) const;
    /// moex (DSV41_PLAN §59 P3), STRATA_DSV41_CAND_STAGE=1: DeepSeek-V4.1's candidate masks (16,385 bytes a row at 1M) only on a
    /// stage that has the candidates' source layer or a later one - GPU 0's layers 0-19 never write or read them.  A flag set,
    /// read as a bool by its callers: 1 = the masks' rows; 2 (moex, CAND_KEYS) = also the block keys dsv41_candidates takes,
    /// only on the stage that holds the candidates' source layer
    int cand_rows() const {
        static const bool on = [] {
            const char* e = std::getenv("STRATA_DSV41_CAND_STAGE");
            return e && e[0] == '1';
        }();
        if (on && hp.v41 && hp.cand_src >= 0 && le <= hp.cand_src) return 0;
        return hp.v41 && hp.cand_src >= lb && hp.cand_src < le ? 3 : 1;
    }

    // probes (synchronous; only with a recorder)
    void probe(const char* name, int il, float* d, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1);
    void probe_i32(const char* name, int il, int32_t* d, int64_t n);
    /// moex (#36b): an index owner's selection inputs for one decode row - its source's index keys (every visible row), its
    /// scores and its candidate bits - for a recorder that asks for idx_kc / idx_score / idx_cand by name (dsv41.cpp)
    void dump_selection(int il, int ratio, const uint16_t* lcache, int srows, const uint8_t* cand, int cbytes, int64_t pos0);

    // projections
    size_t q8(int n) const { return kn::native_q8_1_bytes(n); }
    void mm_t(const DT& w, const void* xq_, float* y_, int T);
    void quant(const float* x, void* xq_, int n, int ncols = 1);
    bool mmq_ok(const DT& w) const;
    void mmq_dense(const DT& w, const float* x, float* y, int T);
    void mmq_dense_q(const DT& w, float* y, int T);   ///< mmq_dense reusing activations already quantized in mb.xq
    void pj(const DT& w, const float* x, const void* xqn, float* y, int T, int ldy = 0);
    /// moex (the Mistral 5 hill-climb): pj of each (matrix, output) on the same x in one launch (gemv_bf16_multi /
    /// gemv_fp8_multi / gemv_mixed_multi: each row by the kernel its own pj would run - the same bits; under
    /// STRATA_X_FP8_MMA=4 rounding only, kernels.hpp); false where a pj would take another path (a quantized matrix, a prompt
    /// sub-batch, STRATA_X_MULTI=0): the caller runs the pj calls
    struct PjOut {
        const DT* w;
        float* y;
        int ldy = 0;   ///< floats between two tokens' outputs (0: the matrix's rows)
    };
    bool pj_multi(int T, const float* x, std::initializer_list<PjOut> ps);
    /// y (T, n_out) = x (T, n_in) W^T for an F32 weight: gemv_f32_w on a window, cuBLAS SGEMM on a prompt sub-batch
    void gemv_t(const float* W, const float* x, float* y, int n_in, int n_out, int T, int ldy = 0);
    /// moex (DSV41_PLAN §62): gemv_t over an F32 weight or a BF16 one (STRATA_DSV41_BF16_W): on a window gemv_bf16_w, on a
    /// prompt sub-batch the F32 values widened into bf16_f32 and gemv_t's GEMM on them - the same bits either way
    void gemv_dt(const DT& w, const float* x, float* y, int n_in, int n_out, int T, int ldy = 0);
    /// per-head products (H heads of [n_out x n_in], head-major rows x_hm (H, T, n_in) -> y_hm (H, T, n_out)): one MMQ
    /// launch with the heads as experts on a prompt sub-batch; heads_q8_0 / per-head MMVQ on a window
    bool heads_mm(const DT& w, const float* x_hm, float* y_hm, int H, int n_in, int n_out, int T, const float* gate = nullptr,
                  bool row_major_out = false);

    // a layer's parts, T tokens (T <= SB for the mixers): rows passed explicitly
    void mhc_half(int il, int T, const float* Rr, float* cur_r, float* coef_r, bool attn, bool flat_valid = false);
    void kda(int il, int T, const float* in, float* out_r, bool keep);
    void dsa(int il, int64_t pos0, int T, const float* in, float* out_r);
    void gqa(int il, int64_t pos0, int T, const float* in, float* out_r);   ///< MiMo
    void dsv4(int il, int64_t pos0, int T, const float* in, float* out_r);  ///< DeepSeek-V4 (dsv4.cpp)
    void dsv41(int il, int64_t pos0, int T, const float* in, float* out_r); ///< DeepSeek-V4.1 (dsv41.cpp)
    /// Opt-in STRATA_DSV41_L20_SKIP=1: populate KV/compressor/index caches on a KV-owner layer without attention/MoE.
    void dsv41_kv_only(int il, int64_t pos0, int T, const float* in);
    /// DeepSeek-V4.1: the carried pre-mix at the start of a window - one-hot (stream 0) on every row
    void v41_pre_reset(int T);
    /// DeepSeek-V4.1's engram rows (the stage of the engram layers: the first): a window's (mapped, kTmax rows - the graphs
    /// read it) and a prompt chunk's (mapped, grown to the chunk; never captured)
    uint8_t *eg_win_h = nullptr, *eg_win_d = nullptr, *eg_pr_h = nullptr, *eg_pr_d = nullptr;
    int eg_pr_cap = 0;
    /// moex (DSV41_BACKLOG #51), STRATA_DSV41_EG_AHEAD=1: the NEXT chunk's engram rows, fetched into a second buffer from the
    /// moment this chunk's own have arrived (prompt_layer); the next chunk takes buffer and fetch over (prompt_chunk).  The
    /// chunk loop (Impl::prompt) names the next chunk: its tokens, first position and the plan's length for it
    uint8_t *eg_nx_h = nullptr, *eg_nx_d = nullptr;
    int eg_nx_cap = 0;
    std::future<std::string> eg_nx;
    int64_t eg_nx_pos = -1;                  ///< the first position whose rows the second buffer holds (-1: none)
    int eg_nx_T = 0;
    const int32_t* eg_next_toks = nullptr;   ///< the chunk loop's hint (eg_next_T 0: no next chunk in this call)
    int64_t eg_next_pos = 0;
    int eg_next_T = 0;
    bool eg_nx_grow(int rows, std::string& err);
    int32_t* imx_order = nullptr;    ///< the imatrix collection: a layer's routed experts in id order (device, n_expert)
    /// DeepSeek-V4.1's read-ahead: the next layer's router on this layer's FFN rows (its norm, logits, top-k) and the predicted
    /// ids handed to the host beside the routing (mapped: the graphs publish them before the doorbell)
    float *apred_x = nullptr, *apred_logits = nullptr, *apred_wts = nullptr;
    int32_t* apred_ids = nullptr;
    int32_t *db_pred = nullptr, *dd_pred = nullptr;
    void ahead_predict(int il, int T);   ///< enqueue layer il + 1's prediction from `cur` and its copy into db_pred
    /// moex (DSV41_PLAN §32): the decode graphs compute the guess after the routing's doorbell (off its path) and publish it
    /// with a word of its own, as the doorbell does (the ids, then the count); the host waits for it only where it reads ahead
    void ahead_compute(int il, int T);   ///< ahead_predict without the copy (the ids stay in apred_ids)
    volatile uint32_t *db_pred_seq = nullptr, *dd_pred_seq = nullptr;
    uint32_t* d_pred_cnt = nullptr;
    uint32_t pred_expect = 0;            ///< the guesses' publishes the host expects so far
    /// DeepSeek-V4.1's SSD tier in the prompt stream: pinned bounce slots the issuer reads records into before each copy to
    /// the ring, and the events that free them
    /// the prompt stream's bounce slots (prompt.cpp, Prefetch: one fewer records read ahead): kRecBounce, or
    /// STRATA_DSV41_BOUNCE=N (every stage) or N0,N1,... (stage by stage) - the drive reads on while a layer's attention runs
    /// and the ring is full
    static constexpr int kRecBounce = 32;
    std::vector<uint8_t*> rbounce;
    std::vector<cudaEvent_t> rbounce_ev;
    std::vector<uint8_t> rbounce_used;   ///< opt-in STRATA_SSD_BOUNCE_CACHE=1: set when prompt writes rbounce[b]
    uint64_t rbounce_stride = 0;         ///< per-stage record byte stride allocated for rbounce[]
    int rbounce_next = 0;
    /// Dedicated 8-slot pinned staging ring for unpinned Tier-2b and lend-buffer H2D/D2H transfers (opt-in elastic / lend_buf;
    /// never shared with rbounce/Prefetch so zero aliasing)
    static constexpr int kUBounce = 8;
    std::vector<uint8_t*> ubounce;
    std::vector<cudaEvent_t> ubounce_ev;
    int ubounce_next = 0;
    /// moex (DSV41_BACKLOG #47): 1 + the key of a record whose read failed twice in this chunk (issue_entry, the issuer's
    /// thread); prompt_layer ends the chunk with an error instead of computing that expert as zeros.  0: none
    std::atomic<int64_t> read_failed{0};
    bool eg_pr_grow(int rows, std::string& err);
    /// The engram's write into rows [r0, r0 + T) of the active streams before layer il, from a buffer of `cap` rows (its rows
    /// from eg_rbase + r0 on: moex #76, a layer-major window's buffer holds all its chunks; 0 otherwise)
    /// moex (§76, the head over two GPUs): the first stage's copy of a window's normed rows and its rows of logits; the last
    /// stage's rows of logits before they are joined (windows of more than one row); each stage's event for the other
    float *hs_h = nullptr, *hs_lo = nullptr, *hs_hi = nullptr;
    void* hs_xq = nullptr;   ///< GPU 0 Q8_1 activations for split Q4_0 draft LM head (STRATA_DSV41_DRAFT_Q4_HEAD=1)
    cudaEvent_t hs_ev = nullptr;
    void engram(int il, int r0, int T, const uint8_t* buf_d, int cap, const float* kv_pre = nullptr);
    /// ... its half that reads the rows alone (the dequant into `att`, the wkv projection into `kv`): engram() runs it into
    /// datt / dq, or takes `kv_pre` where a decode graph ran it earlier (moex, DSV41_BACKLOG #140: eg_pre_kv)
    void engram_rows(int il, int r0, int T, const uint8_t* buf_d, int cap, float* att, float* kv);
    /// moex (DSV41_BACKLOG #140, DSV41_PLAN §75): engram layer j's wkv output computed in the decode graph of the layer before
    /// it, between that layer's VRAM experts and its wait for the CPU's rows ([j]: its buffer of kTmax rows, or null: in place)
    std::vector<float*> eg_pre_kv;
    float* eg_pre_att = nullptr;   ///< ... its dequantized rows (kTmax x cols x dim)
    int eg_rbase = 0;
    /// The routed experts' ids and weights of layer il over T rows (the router's logits in `router`): GLM's and MiMo's sigmoid
    /// top-k with the selection bias; DeepSeek-V4's sqrt-softplus top-k with its bias - in its first n_hash layers the ids
    /// by token from tok_d (the rows' token ids on this GPU)
    void route(int il, int T, const int32_t* tok_d, const float* pen = nullptr);   ///< pen: the opt-in route bias (decode)
    bool route_publish(int il, int T, const int32_t* tok_d, const float* pen, bool skip_x = false);   ///< moex (#112): route() + the doorbell's publish
    /// the family's layer-half front (mHC's read + norm, or the pre-norm) and back (mHC's write, or the residual add), and
    /// the attention half's mixer
    void mix_in(int il, int T, const float* Rr, float* cur_r, float* coef_r, bool attn, bool flat_valid = false);
    void mix_out(int il, int T, const float* x, float* Rr, const float* coef_r, bool attn,
                 const float* add_in = nullptr, bool make_flat = false);
    void attention(int il, int64_t pos0, int T, const float* in, float* out_r, bool keep);
    void swiglu_ffn(int il, int T, const DT& gate, const DT& up, const DT& down, float limit, const float* in,
                    float* out_r, bool keep_xq = true);
    bool moe_window(int il, int T, std::string& err);   ///< a decode window's MoE (T <= kTmax): VRAM hits + CPU pool
    void gpu_expert(int il, int t, const uint8_t* slot, float* row_out);
    /// one trunk layer over a window (T <= kTmax: the decode path; the probes)
    bool layer_window(int il, int T, int64_t pos0, bool keep, std::string& err);
    void head(int T, bool last_only);
    bool upload_embd(const int32_t* toks, int T, float* dst, int64_t pos0 = -1);   ///< embd_rows' rule, uploaded
    bool mtp_forward(const float* h_rows, const int32_t* toks, int T, int64_t pos0, std::string& err);
    /// The block's ops over Tm rows (inputs in mtp_e / mtp_hin; the first position pos0, or gpos in a capture); the head on
    /// the last row only with `last_head` (outputs mtp_amax[0], mtp_prob[0]).  `res`: the MoE runs from the pinned slots on
    /// the device (capturable); else through moe_window (the host).
    bool mtp_body(int head, int Tm, int64_t pos0, bool last_head, bool res, std::string& err, bool run_head = true);
    void mtp_moe_resident(int il, int T);
    /// One drafter step: embeddings of `toks`, hidden rows `h_src` (device), first position pos0; the last row's draft in
    /// tok / prob.  Through the captured graph for Tm rows (captured on its second use) when the experts are resident.
    bool mtp_run(int head, int Tm, const int32_t* toks, const float* h_src, int64_t pos0, bool draft, int32_t& tok, float& prob,
                 std::string& err);
    bool mtp_run_launch(int head, int Tm, const int32_t* toks, const float* h_src, int64_t pos0, bool draft, std::string& err);
    bool mtp_run_finish(int32_t& tok, float& prob, std::string& err);
    bool mtp_capture(int head, int Tm, bool draft, std::string& err);
    void draft_pick();                                                ///< the draft of the last row: argmax, coupled, or spec-prob sample
    int mtp_key(int head, int Tm, bool draft) const {
        return head * 64 + Tm * 2 + (draft ? 1 : 0) + (draft && cd_on ? 4096 : 0) + (draft && spec_prob_on ? 8192 : 0);
    }
    /// The trunk's hidden rows the drafter reads after a window: GLM's and BailingMoE3's post-norm hidden, MiMo's pre-norm
    /// residual, DeepSeek-V4's four residual streams (h_nextn)
    const float* mtp_hsrc() const { return (hp.arch == Arch::glm5 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5) ? win.h : win.R; }
    /// The width of a drafter hidden row: the trunk's streams (DeepSeek-V4's four) times n_embd
    int64_t mtp_hw() const { return (hp.arch == Arch::dsv4 ? hp.hc : 1) * hp.n_embd; }
    /// DeepSeek-V4's NextN block over Tm rows (dsv4_mtp.cpp; deepseek4.cpp graph_mtp): inputs in mtp_e / mtp_hin
    bool dsv4_mtp_body(int Tm, int64_t pos0, bool last_head, std::string& err);
    /// ... over the rows of a prompt chunk the first decode window's drafter reads (its 128-position window)
    bool prompt_mtp_dsv4(int T, int n_next, int64_t pos0, const int32_t* next_toks, std::string& err);
    /// Where a drafter block's routed experts are on the host: expert e's [gate | up | down] blob at g + e * gs (u, d null: a
    /// pinned arena of its own), or its gate / up / down rows at g + e * gs, u + e * us, d + e * ds (in place in its GGUF's mapping)
    struct ExpertSrc {
        const uint8_t *g = nullptr, *u = nullptr, *d = nullptr;
        uint64_t gs = 0, us = 0, ds = 0;
    };
    /// A drafter block's MoE over T rows, its routed experts computed by the CPU pool from `src`, the shared expert on the GPU
    /// meanwhile (DSpark's blocks, DeepSeek-V4's NextN head)
    bool arena_moe(int il, int T, const ExpertSrc& src, std::string& err);
    /// embd_rows from DeepSeek-V4's MTP head's own embedding table (Impl::dmtp)
    bool mtp_embd_rows(const int32_t* toks, int T, float* dst, int64_t pos0) const;
    /// The RMS norms' eps of the block being run (mhc_half, dsv4): the trunk's, or - while DeepSeek-V4's MTP head runs on this
    /// stage - its own file's (llama.cpp builds the draft model's graph with the draft's f_norm_rms_eps: Vision-Exp's trunk
    /// says 1e-20, the original head 1e-6).  Per stage: another stage may be reading a prompt meanwhile.
    float eps_ovr = 0.0f;
    float rms_eps() const { return eps_ovr > 0.0f ? eps_ovr : hp.rms_eps; }
    /// The catch-up over T kept rows (toks: the token after each, h_src: the trunk's rows): every MTP block's caches; the last
    /// row's draft from the first.  GLM: the NextN block (its residual is the chain's hidden); MiMo: its three blocks.
    bool mtp_catchup(int T, const int32_t* toks, const float* h_src, int64_t pos0, int32_t& tok, float& prob, std::string& err);
    bool mtp_catchup_launch(int T, const int32_t* toks, const float* h_src, int64_t pos0, std::string& err);
    bool mtp_catchup_finish(int32_t& tok, float& prob, std::string& err);
    bool mtp_m5_cpu_launch(int Tm, const int32_t* toks, const float* h_src, int64_t pos0, std::string& err);
    bool mtp_m5_cpu_finish(int32_t& tok, float& prob, std::string& err);
    bool mtp_ov_cpu = false;
    int mtp_ov_Tm = 0;
    /// Draft j >= 1 of a window at pos (d: the drafts so far): GLM chains its one block on its own hidden; MiMo runs block j
    /// over rows pos .. pos + j - 1 (mainline's chained heads: block j's caches hold the catch-up's rows, not the drafts').
    bool mtp_chain_step(int j, const int32_t* d, int64_t pos, int32_t& tok, float& prob, std::string& err);
    int mtp_heads() const;

    // ---- the prompt path (prompt.cpp)
    static size_t prompt_bytes(const Engine::Impl& m, int rows, int sub, int ring, bool last = false, int di = -1,
                               size_t stride = 0, int cand_rows = 1);   ///< last: + DFlash's tails; di: the stage (its
                                                                            ///< ring's stride); stride: that stride; cand_rows()
    bool lend(int rows, int sub, int ring_slots, std::string& err);   ///< carve pr / mb / the ring in lent slots
    /// The fewest top slots whose bytes hold `need`, at most `cap` of them, lent (their experts not resident meanwhile; with
    /// STRATA_DSV41_PROMPT_KEEP the SSD experts' records copied into SSD cache slots first, for the refill) -> the first lent
    /// slot's address; null when `cap` slots hold too little (nothing lent), or with `failed` when a copy out failed (the slots
    /// lent: give_back_slots).  lend()'s, and moex (DSV41_PLAN §54) the image encoder's workspace between requests.
    uint8_t* lend_top(size_t need, int64_t cap, bool& failed, std::string& err);
    void give_back_slots();                                           ///< queue the lent slots' refill (one sync)
    void refill_issue();                                              ///< give_back_slots' copies, queued
    void refill_finish(bool verify = true);                           ///< give_back_slots' wait, check and release
    std::vector<std::pair<int32_t, int32_t>> refilled;                ///< (slot, key) queued by refill_issue
    std::vector<int> refill_held;   ///< moex (DSV41_PLAN §45, STRATA_DSV41_REFILL_ASYNC): the SSD cache slots its copies read
    /// One chunk of the prompt through this stage's layers.  `toks` (the first stage) or `hand_in` (pinned rows from
    /// the previous stage); the last stage leaves the chunk's final hidden rows (post-norm) in pr.h for the NextN.
    bool prompt_chunk(const int32_t* toks, const float* hand_in, int T, int64_t pos0, const int32_t* next_toks,
                      int n_next, std::string& err);
    /// Bounded replay: rows [0, T - Tr) of the chunk shift out - the R rows and the carried pre-mix of rows [T - Tr, T) to
    /// the front - before replay_layer runs over the Tr rows the reads after the chunk need
    void replay_shift(int T, int Tr);
    bool replay_cone() const;   ///< moex (#108): STRATA_DSV41_REPLAY_CONE
    int cone_rows(int64_t il, int64_t pos, int T, int64_t cut) const;   ///< ... how many of [pos, pos + T) layer il needs for `cut`
    bool moe_prompt(int il, int T, Stream& stream, std::string& err);
    /// The chunk's MoE without the stream (EngineOptions::cpu_read): the resident experts as MMQ groups, the rest on the CPU
    /// pool concurrently, their rows after the GPU's in the row map
    bool moe_prompt_cpu(int il, int T, std::string& err);
    bool cpu_moe = false;            ///< this prompt run streams nothing (Engine::Impl::prompt sets it)
    /// moex: this call is one piece (its chunk not cut by a checkpoint): the stages run it one after the other,
    /// so a layer's read issued after its routing finds every layer below finished (Engine::Impl::prompt sets it; KEEP_DONE)
    bool one_piece = false;
    float* h_cx = nullptr;           ///< pinned (rows, n): the chunk's FFN inputs for the CPU pool
    float* h_cdm = nullptr;          ///< pinned (rows * k, n): the CPU's expert rows
    int64_t h_cx_rows = 0, h_cdm_rows = 0;
    std::vector<uint8_t> cact;       ///< the chunk's activations in the experts' vec_dot type
    /// moex (Strata 0.1.41's CPU share): the chunk's MoE with the CPU pool and this stage's stream sharing the routed
    /// non-resident experts, split per layer where both sides end together (EngineOptions::prefill_share)
    bool moe_prompt_share(int il, int T, std::string& err);
    /// a prompt-path MoE layer by this run's mode: moe_prompt_cpu, moe_prompt_share or moe_prompt (the stream)
    bool moe_chunk(int il, int T, Stream& stream, std::string& err);
    bool share = false;              ///< this prompt run shares the experts with the CPU (Engine::Impl::prompt sets it)
    /// what this GPU's streamed experts cost: bytes per ms over the copy stream (an EMA over the shared layers; its link)
    double share_link = 0.0;
    /// a shared layer's events: [0] before its first copy, [1] after its last (this GPU's link), [2] its FFN inputs on the host
    cudaEvent_t sh_ev[3] = {nullptr, nullptr, nullptr};
    double sh_pend_bytes = 0.0;      ///< the last shared layer's streamed bytes, its events not read yet (0: none)
    bool sh_cdm_pend = false;        ///< h_cdm upload on sh_ev[1] in flight (PROMPT_CPU_SHARE)
    cudaEvent_t ssd_sh_ev[2] = {nullptr, nullptr};   ///< CUDA timing events on cs for PROMPT_CPU_SHARE copy throughput
    double ssd_share_link = 0.0;     ///< EMA of GPU H2D bytes/ms on SSD-tier prompt path (separate from share_link)
    double ssd_sh_pend_bytes = 0.0;  ///< pending streamed bytes between ssd_sh_ev[0] and ssd_sh_ev[1]
    int ssd_sh_pend_n_ssd = 0;       ///< SSD-read experts in the pending layer (0 => RAM/PCIe link sample)
    int ssd_sh_pend_n_gpu = 0;       ///< GPU-streamed experts in the pending layer
    double m5_wave_gpu_ms = 0.0;     ///< EMA of per-chunk GPU MoE time (ms) in m5_wave for PROMPT_CPU_SHARE budget
    bool m5_wave_ev_pend = false;    ///< ssd_sh_ev[0..1] timing a non-first m5_wave chunk's GPU MoE on stream s
    int m5_wave_ev_k = 1;            ///< ... or a whole window's in one pass: the chunks that time is of
    /// STRATA_X_SYNC_CHECK=1: sync this stage's stream and fail with `what` and the layer on a CUDA error (debugging)
    bool sync_check(const char* what, int il, std::string& err);
    /// ... and with STRATA_X_SYNC_CHECK=2 also scan `n` floats at d for NaN / Inf
    bool nan_check(const char* what, int il, const float* d, size_t n, std::string& err);
    bool prompt_layer(int il, int T, int64_t pos0, Stream& stream, std::string& err, int half = 0);   ///< half: §59 P7
    bool prompt_nextn(int T, int n_next, int64_t pos0, const int32_t* next_toks, Stream& stream, std::string& err);
    bool prompt_mtp_mimo(int T, int n_next, int64_t pos0, const int32_t* next_toks, std::string& err);
    size_t own_prompt_bytes = 0;
    size_t h_grp_cap = 0, h_ids_cap = 0;   ///< (ints each)
    int h_hand_rows = 0;
    /// moex (DSV41_BACKLOG #78, Impl::stop_layers): this stage's running state (state_regions) at the start of its last
    /// chunks, device copies in the loan (lend) - stage si keeps n_stages - si of them (it runs at most that many chunks ahead
    /// of the last stage's unfinished one); run_pos is where its running state is (-1: inside a chunk a stop ended)
    struct RunSnap {
        int64_t pos = -1;
        uint8_t* d = nullptr;
        bool host = false;
    };
    std::vector<RunSnap> run_snaps;
    int run_snap_next = 0;
    int64_t run_pos = -1;
    const uint8_t* lm_snap_src = nullptr;   ///< per-stage layer-major snapshot source (race-free across stages)
    bool lm_snap_host = false;              ///< true when lm_snap_src points to pinned host memory (Mistral 5 LM)
    /// moex (DSV41_PLAN §30), opt-in STRATA_DSV41_TAIL_BATCH=1: the bounded replay's tails of a call - the rows of the last
    /// replay_tail before each read start (a checkpoint cut, the call's end) through the layers from replay_layer on - run
    /// together once the call's chunks are done (prompt_tails), each of those layers streamed once for all of them instead
    /// of once a tail.  A tail's rows (replay_shift's list) wait in the loan after its chunk's layer replay_layer - 1, and the
    /// chunk ending at a cut leaves a copy of the running state there that the tails' layers complete; the cuts' checkpoints
    /// are taken after.  A piece: a tail's rows in one chunk (a tail across a chunk end is two, run in order)
    struct TailRows {
        float* R = nullptr;
        float* cpre = nullptr;
        int32_t* dsel = nullptr;
        uint8_t* dcand = nullptr;
        float* dsp_feat = nullptr;   ///< DSpark: per-piece target features when tail_batch runs with --draft-dspark
        RunSnap* snap = nullptr;     ///< the chunk ends at its cut: the running state there, completed layer by layer
        int T = 0;
        int64_t pos = 0, cut = 0;
    };
    bool tail_batch = false;         ///< this call defers its tails (Impl::prompt sets it before the lend)
    int tail_cap = 0;                ///< ... the pieces the loan holds rows for
    int tail_rows_cap = 0;           ///< ... their rows, all together (a tail across a chunk end: two pieces, one tail's rows)
    int tail_snap_cap = 0;           ///< ... and the cuts' state copies (one for each piece that ends at its cut)
    size_t tail_rows_used = 0;       ///< (the rows' bytes the pieces so far took)
    int call_sub = 0;                ///< the call's mixers' sub-batch (the tails run with the chunks' own)
    uint8_t* loan_base = nullptr;    ///< the loan's start: the tails' scratch is carved there again
    size_t tail_chunk_bytes = 0;     ///< the loan's chunk part; the pieces' rows and state copies follow it
    std::vector<TailRows> tails;     ///< the pieces deferred so far, in position order
    std::vector<RunSnap> tail_snaps; ///< their cuts' state copies (in the loan)
    static size_t tail_rows_bytes(const Engine::Impl& m, int rows);
    size_t tail_dsp_bytes() const;
    bool tail_keep(int T, int64_t pos, int64_t cut, bool at_cut, std::string& err);
    bool prompt_tails(std::string& err, bool past_stop = false);   ///< past_stop: a stopped call's, run to the end
    /// moex (DSV41_PLAN §33), opt-in STRATA_DSV41_RING_KEEP=1: with the tails deferred, every chunk of a call streams only
    /// this stage's one layer before replay_layer (GPU 1's layer 20); its records stay in the ring (Stream::hold) and each
    /// chunk reads only the routed ones the ring lacks - the layer streamed about once a call, not once a chunk.  [entry]:
    /// the ring's slot of that stream entry holds its record; the layer (lend() forgets them)
    std::vector<uint8_t> ring_have;
    int ring_kept_l = -1;
    /// moex (DSV41_PLAN §37): this layer-major window is the call's last and the tails are read ahead meanwhile - each layer's
    /// kept cache slots are released once its chunks' MoE has run (an event on the compute stream after the layer)
    bool lm_release = false;
    bool lm_release_dpin_only = false;   ///< opt-in STRATA_SSD_DEEP_RING=1: release only deep pins (dpin) on non-last windows
    std::vector<cudaEvent_t> rel_ev;
    size_t keep_stride = 0;   ///< the call's ring keeps those layers' records: a whole layer at their blob (lend); 0: no keep
    bool chunk_stopped = false;   ///< the last prompt_chunk ended at a stop before its layers were done
    /// moex (#81): the prompt heartbeat's view of this stage (Impl::prompt, diagnostics on): the layer and chunk it runs, its
    /// stream's records issued of all, and the reads its issuer has ahead
    std::atomic<int> hb_il{-1}, hb_c{-1}, hb_ahead{0};
    std::atomic<size_t> hb_issued{0}, hb_total{0};
    size_t run_state_bytes() const;    ///< state_regions' bytes
    int run_snap_count() const;        ///< n_stages - this stage's index
    void run_snap_take(int64_t pos);   ///< the running state now, as at position pos (queued on s)
    bool run_snap_put(int64_t pos);    ///< the copy taken at pos back (queued on s); false: none
    /// moex (#76): a layer-major window's copies are put together layer by layer - the next copy of the ring labelled pos
    /// (filled by run_snap_layer as each layer finishes the chunk ending at pos), and layer il's part of one
    RunSnap* run_snap_new(int64_t pos);
    void run_snap_layer(int64_t il, RunSnap& r);
    const RunSnap* run_snap_at(int64_t pos) const;
};

/// A checkpoint of the RUNNING state (Strata 1.5): the recurrent KDA state and conv history of every KDA layer and the open
/// pool's indexer rings of every DSA layer, per stage, in pinned host memory.  The positional state (the latent caches and
/// the pooled keys) is not copied: rewinding to a position just means writing from there again.
/// moex vision: a picture inside a token list - where its rows start, how many, and the hash of their content.
struct ImageKey {
    int64_t start = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImageKey& o) const { return start == o.start && n == o.n && hash == o.hash; }
};

struct Checkpoint {
    std::vector<int32_t> ids;           ///< the tokens whose state this is
    std::vector<ImageKey> imgs;         ///< moex: the images inside ids (a prefix is reused only when they match too)
    bool root = false;                  ///< the system-prompt root: never evicted by the LRU
    bool deep = false;                  ///< moex: at a multiple of ck_every - kept apart from the turns' LRU (ck_deep of them)
    uint64_t used = 0;
    std::vector<uint8_t*> blob;         ///< per stage, pinned
    std::vector<size_t> bytes;
    ~Checkpoint();
};

/// moex (DSV41_PLAN §57): a PARKED conversation - what a request that left it would have overwritten: its tokens and pictures'
/// keys, its positional rows per stage (pageable RAM, in positional_regions' order), the running state at its live end (a
/// checkpoint of it), its own checkpoints (the ones the request that left did not share), and where its last prompt's final
/// turn began (the leave rule's turn_pos).
struct Parked {
    std::vector<int32_t> ids;
    std::vector<ImageKey> imgs;
    int64_t turn_pos = 0;
    std::vector<std::unique_ptr<uint8_t[]>> rows;
    std::vector<size_t> row_bytes;
    std::unique_ptr<Checkpoint> snap;
    std::vector<std::unique_ptr<Checkpoint>> checks;
    uint64_t used = 0;
    size_t bytes() const;
};

/// Control of one prompt-path run from the serving layer (prompt.cpp reads it): chunk boundaries forced at checkpoint
/// positions, each stage's snapshot at them, per-chunk progress, a stop flag.
struct PromptCtl {
    std::vector<int64_t> cuts;                              ///< absolute positions where a chunk must end (sorted)
    std::function<void(int stage, int64_t pos)> on_cut;     ///< called by a stage's thread when it has finished the chunk ending at pos
    std::function<bool(int64_t reached)> progress;          ///< the LAST stage finished a chunk ending at `reached`; false: stop
    std::function<bool()> stop;
    /// moex (DSV41_PLAN §18): the call's (chunk, layer) units done of all (Impl::pl_add; a read of 4096 tokens or more), from
    /// the stages' threads and every 30 s while the engine reads from storage
    std::function<void(int64_t done, int64_t total)> work;
    std::atomic<bool> stopped{false};
    int64_t done = 0;                                       ///< the position every stage has reached (set by prompt())
    /// moex (DSV41_BACKLOG #78): a stop inside a chunk left a stage's running state where no copy could put it back to `done`
    /// (not expected: the stages keep the copies they need) - the state is exact nowhere, the live tokens go
    bool torn = false;
};

struct Engine::Impl {
    EngineOptions opt;
    Hparams hp;
    std::unique_ptr<strata::GgufModel> gm;
    std::map<std::string, DT> t;
    std::vector<Layer> L;
    DT output_norm, output;
    DT tok_norm, output_res_query;      ///< Inkling 2: text embedding norm (GPU 0), output AttnRes query (last GPU)
    /// moex (DSV41_BACKLOG #140, DSV41_PLAN §76): the BF16 head as two runs of rows - [0, head_lo) on the first GPU, the rest on
    /// the last (load_dense; `output` then names no GPU copy) - and the mapped blocks that carry a window's normed rows to the
    /// first GPU and its logits back (Stage::head).  head_lo 0: the whole head on the last GPU
    int64_t head_lo = 0;
    DT output_lo, output_hi;
    float *hs_x_h = nullptr, *hs_x_d = nullptr, *hs_lo_h = nullptr, *hs_lo_d = nullptr;
    /// moex, opt-in STRATA_SSD_HEAD_SPLIT_FAST=1 / STRATA_DSV41_HEAD_SPLIT_FAST=1: with the head split, a window whose sampling
    /// allows it (kn::shard_best_ok) has each GPU draw the winner of its own rows (kn::sample_shard_best) and 16 bytes a row
    /// cross instead of a part's logits; sample_rows takes the better of the two - the token the joined logits would give.
    /// head_split_fast: the coming window's head may do so (head_split_p: its sampling); head_split_done: it did
    bool head_split_fast = false;
    bool head_split_done = false;
    kn::SamplerParams head_split_p{};
    bool logits_stale = false;            ///< ... and then nothing joined the logits: Stage::logits holds an older window's
    /// STRATA_DSV41_DRAFT_Q4_HEAD=1 (or STRATA_SSD_DRAFT_Q4_HEAD=1): the one reader of the switch - the head's split, the auto
    /// layer split's room for it and the head itself follow the same value
    static bool draft_q4_head_on() { return ssd_policy::ssd_env_flag("DRAFT_Q4_HEAD", false); }
    /// Opt-in Split/Single Q4_0 draft LM head (STRATA_DSV41_DRAFT_Q4_HEAD=1): quantized from output.weight at load
    /// for V4.1 DSpark drafting; trunk verification always keeps exact BF16 output.weight
    bool draft_q4_on = false;
    DT draft_q4_lo, draft_q4_hi;
    void *draft_q4_lo_buf = nullptr, *draft_q4_hi_buf = nullptr;
    /// moex (STRATA_DSV41_DRAFT_HEAD_SPLIT=P): the split Q4_0 draft head's own split - rows [0, draft_q4_lo.ne[1]) on the first
    /// GPU, P% of the vocabulary (unset: the verify head's head_lo). Its logits cross PCIe twice (first GPU -> mapped -> last
    /// GPU), so its best split sits lower than the BF16 head's. Rows past the verify head's buffers get their own: the first
    /// GPU's and the mapped ones when P is above it, the last GPU's when below
    float *draft_lo_dev = nullptr, *draft_hi_dev = nullptr, *draft_lo_h = nullptr, *draft_lo_d = nullptr;
    bool init_draft_q4_head(std::string& err);
    /// Opt-in copy-engine-free mapped host buffers for arena_moe (STRATA_DSV41_ARENA_MAPPED=1): avoids PCIe DMA
    /// copy-engine stalls behind background VRAM swap transfers during drafter MoE steps
    bool am_mapped = false;
    float *am_x_h = nullptr, *am_x_d = nullptr, *am_parts_h = nullptr, *am_parts_d = nullptr;
    int32_t *am_ids_h = nullptr, *am_ids_d = nullptr;
    bool init_arena_mapped(std::string& err);
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
    std::vector<void*> arenas;          ///< per GPU, the dense weights
    std::vector<void*> dense_extra;     ///< moex (§70): the BF16 copies of FP8 candidates that were no FP8 values
    int64_t n_load = 0;                 ///< layers loaded: the trunk, plus the NextN / MTP blocks from index n_layer
    int64_t n_xl = 0;                   ///< the layers with routed experts end here (GLM's NextN has them, MiMo's MTP blocks not)
    bool mtp_on = false;
    bool mtp_graphs_off = false;        ///< a drafter capture failed: eager from here on
    int spec_cap = 0;                   ///< Engine::set_spec: the longest window (0: snap_T)
    int req_cap = 0;                    ///< moex: the running request's window cap (spec_decode; 0 outside): DSpark's drafts
    bool cost_gate_active = false;      ///< moex: true while spec_decode runs with cost-aware DflashGate active
    int stand_in = 0;                   ///< Engine::set_stand_in: windows of this many rows with stand-in drafts (a measurement)
    bool mtp_chain_res = true;          ///< STRATA_X_MTP_CHAIN_H=res (default): the chain feeds the block's residual, not its normed output
    int snap_T = 0;
    DT eh_proj, enorm, hnorm, shead_norm;
    int max_pool = 0, max_cells = 0, ring_rows = 0;
    int64_t swa_rows = 0;               ///< MiMo / Inkling 2: the sliding-window layers' cache ring
    int gqa_chunks = 0;                 ///< MiMo: the attention's key splits (the split-K partials' count)
    int ik_chunks = 0;                  ///< Inkling 2: global attention decode key splits (split-KV partials)
    size_t gub_max = 0, db_max = 0, blob_max = 0;   ///< the largest MoE layer's gate+up / down matrices and blob
    bool mmq_all = true;                ///< every MoE layer's expert types have MMQ tiles (the prompt path's condition)

    // THE EXPERTS' HOST TIERS (tiers.cpp; Strata's resident RAM mode, expert_source.cpp pin_cache_complement): every
    // expert can be read in place from the GGUF mapping (the file tier, eg/eu/ed); the pinned arena holds the CACHE
    // COMPLEMENT - the experts the VRAM tier does not - plus, as far as the RAM budget allows, the prompt path's lend
    // region; an expert entering VRAM hands its RAM blob to the one leaving (the exchange)
    std::unique_ptr<strata::core::PinnedArena> arena;
    bool arena_pinned = false;          ///< registered with CUDA: the copies DMA straight from it
    std::vector<int64_t> ram_off;       ///< [key]: its blob's offset in the arena, or -1 (read from the file)
    /// free exchange blobs: (arena offset, capacity) - the reserved ones hold the largest blob, a returned RAM blob only its
    /// own expert's (a mixed GGUF: MiMo's four blob sizes) - a victim takes the smallest that holds it
    std::vector<std::pair<int64_t, uint64_t>> xpool;
    std::vector<uint64_t> ram_cap;      ///< [key]: the capacity of the RAM blob it holds (ram_off), what it returns to the pool
    uint64_t ram_bytes = 0;             ///< the arena (the experts' blobs and the exchange blobs)
    /// moex (PORT_AUDIT_ALL §6, STRATA_X_RECYCLE=1): [slot] 1 where the plan gave the expert a RAM copy for the prompt path's
    /// lend region - an expert there keeps its RAM blob while the slot is live; anywhere else a double's blob goes back to the
    /// pool (recycle_doubles); the plan's blob count, for the check
    std::vector<char> lend_slot;
    int64_t ram_blobs_plan = 0;
    bool ram_experts = false;           ///< (§6b) a whole RAM plan, or one of "what fits" that holds experts - not exchanges only
    int sync_fills_gap = 0;              ///< (§6) synchronous fills from the file finalize_swaps did in this gap between windows
    void ram_counts(int64_t& doubled, int64_t& file_only) const;   ///< (§6) experts in VRAM and RAM; in neither (not on the SSD)
    bool in_lend_cover(int32_t slot) const;
    void recycle_doubles(const std::vector<char>& spare);
    void tier_check() const;
    struct Src {
        const uint8_t *g, *u, *d;
        bool pinned;                    ///< one blob [g | u | d] in the pinned arena: a single asynchronous copy
    };
    Src src(int64_t key) const;
    // THE SLOTS' INTEGRITY (Strata's verify_slot): each expert slice's hash as read from the file at load; every VRAM slot is
    // hashed on its GPU after the load and after every fill or swap that lands, and compared - a mismatch is an error, and
    // the slot leaves the tier (the CPU computes that expert from its own copy)
    std::vector<uint64_t> khash;        ///< [key * 3 + part]: gate / up / down
    std::vector<char> khash_ok;         ///< [key]: hashed at load
    std::vector<std::pair<int32_t, int32_t>> verify_queue;   ///< (slot, key) filled since the last check
    SliceJob *vjobs_h = nullptr, *vjobs_d = nullptr;         ///< mapped job list
    uint64_t *vout_h = nullptr, *vout_d = nullptr;           ///< mapped results
    uint64_t *vpart_h = nullptr, *vpart_d = nullptr;         ///< ... their parts (moex, §35: STRATA_DSV41_HASH_WIDE)
    size_t vcap = 0;
    int64_t verify_bad = 0, verify_checked = 0;
    // moex (DSV41_BACKLOG #143, DSV41_PLAN §75): a swap's check queued on the copy stream behind its copy, read when the copy's
    // event has completed (finalize_swaps) - the slot is resident only after it, as before, and the host waits for nothing.
    // kVq areas of 3 jobs and 3 x kVqParts sums, mapped; none free: that swap's check the old way (verify_queue)
    static constexpr int kVq = 256, kVqParts = 32;
    SliceJob *vq_jobs_h = nullptr, *vq_jobs_d = nullptr;
    uint64_t *vq_out_h = nullptr, *vq_out_d = nullptr;
    std::vector<int> vq_free;
    bool vq_tried = false;
    int64_t vq_fault = 0;               ///< (test) STRATA_X_SLOT_CHECK_FAULT=N: the N-th such check reads as a mismatch
    bool verify_slots(const std::vector<std::pair<int32_t, int32_t>>& sk, bool fatal, std::string& err);
    std::unique_ptr<kc::ExpertPool> pool;
    std::mutex pool_mu;                 ///< the prompt path's CPU reads (moe_prompt_cpu) from the stages' threads
    std::vector<uint8_t> act_q;
    float *h_x = nullptr, *h_parts = nullptr, *h_embd = nullptr;
    int32_t *h_ids = nullptr, *h_amax = nullptr;
    // upstream's #879 guard: every verify window's head logits checked for a NaN or an infinity beside its sampling
    // (kn::logits_nonfinite_rows, one flag word per slice of a row, written into mapped memory and read after the sync the
    // sampling already does).  A flagged window emits none of its tokens; the request ends `nonfinite` and the engine
    // forgets every state that may carry the poison (Engine::forget), so the next request reads its prompt from token 0 -
    // the server sends a request that has produced nothing yet once more.  STRATA_NAN_GUARD=0: off (no kernel launched).
    uint32_t* nf_h = nullptr;
    uint32_t* nf_d = nullptr;
    int nf_on = 0;                      ///< 0 not set up yet, 1 on, -1 off
    int64_t nf_windows = 0;             ///< windows checked (STRATA_NAN_INJECT=n[,n...] flags row 0 of the n-th, from 1)
    int nf_row = -1;                    ///< the last sample_rows' first non-finite row (-1: none)
    bool nan_guard_ready(Stage& g);

    // moex: the lent experts' file pages read in while the prompt runs (warm_lend, prompt.cpp) - one thread, the newest job
    std::thread warm_thr;
    std::mutex warm_mu;
    std::condition_variable warm_cv;
    std::vector<std::pair<const uint8_t*, size_t>> warm_job;   ///< ranges of the GGUF mapping
    std::atomic<bool> warm_new{false}, warm_stop{false};
    void warm_start();                  ///< the thread, before the host thread pins itself (it inherits the load's CPUs)
    void warm_lend();                   ///< a new job: the experts the stages just lent that have no RAM copy

    // the stages (GPUs): layer il runs on stages[ldev[il]]; the head and the NextN block on the last
    std::vector<std::unique_ptr<Stage>> stages;
    std::vector<int> ldev;
    Stage& stage_of(int64_t il) { return *stages[(size_t) ldev[(size_t) il]]; }
    Stage& last_stage() { return *stages.back(); }
    /// moex (2026-11-26): the device the CALLING THREAD made current. CUDA's current device is per thread, and one cached int
    /// for the engine let a thread skip its cudaSetDevice because another thread had set that device (the prompt stages'
    /// threads and the head over both GPUs call set_dev too). reset_dev_cache() forgets it, on the calling thread.
    static int& dev_cache() {
        static thread_local int d = -1;
        return d;
    }
    void set_dev(int dev) const {
        int& c = dev_cache();
        if (dev != c) {
            cudaSetDevice(dev);
            c = dev;
        }
    }
    void reset_dev_cache() const { dev_cache() = -1; }
    /// ... and for a caller that may find another GPU current than the record says (a plain cudaSetDevice ran before): switched
    /// whatever the record says, and recorded
    void set_dev_now(int dev) const {
        cudaSetDevice(dev);
        dev_cache() = dev;
    }

    // the VRAM expert tier: uniform slots of the largest blob; a residency table; decayed routing counts
    int64_t n_slots = 0;
    size_t slot_bytes = 0;
    /// moex (DSV41_PLAN §24): STRATA_DSV41_SLOT_SIZES=1 - every slot its expert's size (Stage::slot_off; slot_bytes stays the
    /// uniform size, every expert's bound); the decode's residency tables then hold slot offsets in kSlotUnit units
    bool slot_sized = false;
    static constexpr size_t kSlotUnit = 256;
    /// a prompt ring entry's bytes on stage di: the largest blob of every layer (256-rounded) - moex (DSV41_PLAN §25), opt-in
    /// STRATA_DSV41_STAGE_RING=1: of the stage's own layers (the ring holds only their experts); di < 0: every layer's
    size_t ring_blob(int di) const;
    size_t slot_cap(int32_t slot) const;   ///< a slot's bytes
    std::vector<int> slot_dev;
    std::vector<int32_t> resident;      ///< [layer * n_expert + e] -> slot, or -1
    std::vector<int32_t> owner;         ///< [slot] -> layer * n_expert + e, or -1
    std::vector<float> heat;
    std::vector<uint64_t> routed;       ///< [key]: the run's decode-window routings, undecayed (the expert profile --profile-save
                                        ///< writes; as Strata's #477, a prompt read's routing is not counted)
    std::vector<int32_t> prior_rank;    ///< [key]: its line in the --expert-profile this run started from (-1: not in it)
    std::vector<double> prior_count;    ///< [key]: that line's count
    /// moex, opt-in STRATA_DSV41_STRONG_LEARN=1 (DeepSeek-V4.1 on its SSD tier; H = STRATA_DSV41_STRONG_HALF, default 200
    /// calls): the profile learns which experts
    /// the prompt reads NEED.  Per prompt call (Impl::prompt: a request reads its text in one, or one between pictures when
    /// they are not merged; a call that stops or fails counts what it routed) and layer, the experts some text row's routing
    /// chose by a lead over strong_margin (the prompt routing's margin - STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN's where it
    /// applies, else the route bias's - 0.3 without one; the lead measured with the bias left out;
    /// picture rows not counted) - Stage::strong_mark marks them per chunk, strong_call holds the call's (one mark a call,
    /// however many chunks), strong_fold adds them to strong_run at the call's end, its earlier counts fading by 0.5^(1 / H)
    /// a call.  The save (save_profile) orders the experts outside VRAM by strong_prior x 0.5^(strong_calls / H) + strong_run
    /// - one recency-weighted count across runs - and writes it as each line's 4th column, which the next start reads back as
    /// strong_prior (a line without one: 0).  Not counted: the reads through decode windows (short reads up to --short-read,
    /// a read's tail behind its last cut: their routings are the decode's, the 3rd column), the CPU read and the share (they
    /// never run with the SSD tier) and the layers the prompt path never routes (STRATA_DSV41_LAST_RING's last layer: score 0,
    /// so its experts outside VRAM rank after every scored one - a seed from lead traces has the same tail).  With the learner
    /// off, a loaded profile's scores are written back unchanged by its saves (an older build drops them); without
    /// --expert-profile-save the counts are not kept
    bool strong_on = false;
    float strong_margin = 0.3f;
    int64_t strong_half = 200;
    std::vector<float> strong_run, strong_prior;   ///< [key] (strong_prior also with the learner off: a save carries it)
    std::string strong_loaded_margin;              ///< the margin the loaded profile's header names ("" none)
    std::vector<uint8_t> strong_call;              ///< [key]: marked in the running call (each layer's by its own stage)
    int64_t strong_calls = 0;                      ///< prompt calls with a mark this run (the prior's decay)
    void strong_fold();
    /// moex (STRATA_DSV41_CACHE_TRACE): what the engine is doing - 0 the start (the load, the warm fill), 1 a prompt read (a
    /// request's work up to its decode - its pictures, its windows - or Engine::generate's / prefill's PromptRead), 2 the rest
    /// of a request (its decode), 3 between requests (run_request's; the CLI's runs mark 1 and 2 only, and no R events)
    std::atomic<int> read_phase{0};
    /// moex (STRATA_DSV41_CACHE_TRACE=FILE, a diagnosis): the SSD cache's events, 8 bytes each (int32 key, its kind, read_phase,
    /// two zero bytes) - h / m: a decode's demand hit / miss, a: a decode read-ahead (or the start's STRATA_DSV41_CACHE_REFILL
    /// read), q / Q / b: a prompt's hit / read kept / read
    /// into a bounce slot (not kept; once a read), g: a prompt read-ahead or guess, L: a prompt's hit served from the lend
    /// buffer, t / T: a lent VRAM record cached already / copied in, W: the warm fill, V: a swap's victim, X: a record gone
    /// to VRAM or its slot lent (or freed after its refill), E: an elastic Tier-2b eviction (watchdog or pre-alloc), x: a failed read dropped, R: a
    /// request (key = its number); FILE.pools the pools ("v2" on its first line). Not traced: VRAM fills and refills
    /// (fill_slot, ssd_hold) - from the cache, or for a record it lacks the drive's read into staging - and a prompt's copy from
    /// a cached record while the engram holds the drive (EG_FIRST / EG_URGENT), and a decode read's second try after a failed
    /// one. A prompt stream's read issued before its layer's routing (STRATA_DSV41_FIRST_AHEAD / GATE_AHEAD) is a q / Q as a
    /// routed one is. A diagnosis: each event is written where it happens, under the cache's lock at most sites, into a 1 MiB
    /// stdio buffer. moex/tools/dsv41/cache_trace_sim.py replays them
    FILE* ctrace = nullptr;
    std::unique_ptr<char[]> ctrace_buf;   ///< its stdio buffer (1 MiB; ~Impl closes ctrace before the members go)
    void ctr(char kind, int64_t key) {
        if (!ctrace) return;
        const int32_t k = (int32_t) key;
        uint8_t b[8] = {0, 0, 0, 0, (uint8_t) kind, (uint8_t) std::clamp(read_phase.load(std::memory_order_relaxed), 0, 3), 0, 0};
        std::memcpy(b, &k, 4);
        std::fwrite(b, 1, 8, ctrace);
    }
    bool save_profile(const std::string& path, std::string& err) const;
    bool sync_check = false;            ///< STRATA_X_SYNC_CHECK=1: the prompt path syncs and checks after every step (debugging)
    std::map<std::string, uint64_t> dense_hash;   ///< STRATA_X_SYNC_CHECK=2: each dense tensor's hash as read from the file
    /// ... and every dense tensor of layer il (-1: all) read back from its GPU and compared with it
    bool verify_dense(int il, const char* when, std::string& err);
    std::vector<char> slot_pinned;      ///< [slot]: held by the NextN drafter for good (never a swap's victim)
    /// THE DRAFTER'S REGION: the NextN layer's experts, all of them, in their own VRAM allocation on the last GPU (their blob
    /// may be larger than a trunk slot): virtual slots [n_slots, n_slots + nx_count) - slot_ptr() maps them, the residency
    /// table holds them, nothing lends or swaps them
    uint8_t* nx_base = nullptr;
    size_t nx_bytes = 0;
    int64_t nx_count = 0;
    /// the drafter's experts have a place of their own - that region, or an SSD cache pool (RecordIo::nx_pool): no plan, fill or
    /// swap gives them one of the trunk's slots
    bool nx_own_place() const { return nx_count > 0 || (rio && rio->nx_pool >= 0); }
    bool nx_requanted = false;          ///< true when nx_base was loaded/requantized via the DRAFT_EXPS_QTYPE (Ling: STRATA_DSV41_'s, Mistral 5: STRATA_SSD_'s)
    std::vector<int32_t> token_misses;
    using SpecPick = ssd_policy::SpecPick;
    using SpecSsdMark = ssd_policy::SpecSsdMark;
    bool spec_filter_tier = false;      ///< STRATA_DSV41_SPEC_FILTER=1: apply heat/routed/token_misses/upkeep only for accepted rows
    bool spec_filter_ssd = false;       ///< STRATA_DSV41_SPEC_FILTER=1 + STRATA_DSV41_STRONG_CACHE: demote rejected-only draft SSD admissions to probation
    std::vector<SpecPick> spec_picks;
    std::vector<SpecSsdMark> spec_ssd_new;
    uint8_t* staging = nullptr;         ///< pinned, one blob (slot fills when the experts are not in the arena)
    std::vector<int> miss_rows;
    uint8_t* slot_ptr(int32_t slot) const;

    // decode bookkeeping
    int last_T = 0;
    int logit_rows = 0;
    int64_t prompt_short = 64;          ///< Strata's --short-read: a prompt segment this short goes through windows
    /// moex: what the two ways of reading a short segment have cost lately (EMAs, session.cpp): decode windows per token
    /// (they slow down with depth: MiMo ~20 ms a token shallow, ~40 at 100K) and the prompt path per chunk (its streamed
    /// experts, ~12-15 s whatever the chunk's length); short_read_limit() lowers prompt_short to where a chunk is cheaper
    double rw_ms_tok = 0.0, chunk_ms = 0.0;
    int last_prompt_chunks = 0;         ///< the chunks the last prompt() call ran
    int64_t cpu_read_req = -1;          ///< the running request's read_cpu (< 0: EngineOptions::cpu_read)
    /// EngineOptions::cpu_read auto: what a token costs through the CPU-assisted read and a chunk through the stream (EMAs of
    /// this process's reads, priors measured on MiMo); a segment reads without the stream up to where the two meet
    double cpu_ms_tok = 0.0, stream_chunk_ms = 0.0;
    int64_t cpu_read_limit() const;
    /// EngineOptions::prefill_share: the pool's speed on the prompt's expert jobs (blob bytes per ms, a job of nt tokens
    /// weighing 1 + 0.2 (nt - 1)), a shared read's cost per token, the running request's read_share; share_limit() is where a
    /// shared read of n tokens costs a streamed chunk (both measured, MiMo's priors on this box until then)
    std::atomic<double> share_cpu_rate{0.0};   ///< written under pool_mu (both stages' threads may share)
    std::atomic<double> share_ssd_rate{0.0};   ///< EMA of SSD streaming throughput (bytes/ms) for PROMPT_CPU_SHARE cost model
    int64_t share_req = -1;
    int64_t ring_req = -1;              ///< the running request's read_ring (< 0: ring_slots_for's own rule)
    /// the shared reads' cost as a + b n (ms): exponentially weighted sums (w, w n, w n^2, w ms, w n ms) of this process's
    /// shared prompt() calls, seeded with two priors measured on MiMo here; share_limit() solves a + b n = a streamed chunk
    double sh_fit[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    void share_observe(double n, double ms, double w = 1.0);
    int64_t share_limit() const;
    int64_t short_read_limit() const;
    moex::Recorder* rec = nullptr;
    mutable EngineStats st_sum;

    ~Impl();
    bool fail(std::string& err, const std::string& msg) {
        err = msg;
        return false;
    }
    bool load_hparams(std::string& err);
    bool load_hparams_mimo(std::string& err);
    // DeepSeek-V4 (dsv4.cpp)
    bool load_hparams_dsv4(std::string& err);
    bool bind_layers_dsv4(std::string& err);
    bool alloc_state_dsv4(std::string& err);
    // DeepSeek-V4.1 (dsv41.cpp): the deepseek41 GGUF's hparams and tensors, its shared decode state
    bool load_hparams_dsv41(std::string& err);
    bool bind_layers_dsv41(std::string& err);
    bool bind_head_split(std::string& err);   ///< the head over both GPUs (head_lo > 0: DeepSeek-V4.1, ERNIE-5.5)
    bool alloc_state_dsv41(std::string& err);
    // Hy4-flash (hy4.cpp): the hy_v4_flash GGUF's hparams and tensors, its decode state, its Engram
    bool load_hparams_hy4(std::string& err);
    bool bind_layers_hy4(std::string& err);
    bool alloc_state_hy4(std::string& err);
    // ERNIE-5.5-Flash (ernie.cpp)
    bool load_hparams_ernie(std::string& err);
    bool bind_layers_ernie(std::string& err);
    bool alloc_state_ernie(std::string& err);
    uint64_t ernie_state_bytes(int64_t il) const;   ///< a layer's decode state (HCA: dsv4_state_bytes; DSA: rows of 576 + the keys)
    ErnieMultiMax mmax;                             ///< the head's MultiMax (output.multimax_ranges / _ts)
    // Inkling 2 (inkling2.cpp)
    bool load_hparams_inkling2(std::string& err);
    bool bind_layers_inkling2(std::string& err);
    bool alloc_state_inkling2(std::string& err);
    bool inkling2_kv_grow_want() const;
    uint64_t inkling2_state_bytes(int64_t il) const;
    void inkling2_rollback(int n_keep);
    bool inkling2_conv_save_stage(Stage& g, int T0, std::string& err);
    void inkling2_rollback_stage(Stage& g, int n_keep, bool from_pipe_save = false);

    // BailingMoE3 / Ling-3 (bailingmoe3.cpp)
    bool load_hparams_bailingmoe3(std::string& err);
    bool bind_layers_bailingmoe3(std::string& err);
    bool alloc_state_bailingmoe3(std::string& err);
    bool bailingmoe3_kv_grow_want() const;
    uint64_t bailingmoe3_state_bytes(int64_t il) const;
    int b3_chunks = 1;
    bool b3_yarn_on = false;
    float b3_yarn_attn_scale = 1.0f;
    float b3_yarn_qk_scale = 1.0f;
    std::vector<float> b3_yarn_inv_freq;

    // Mistral 5 (mistral5.cpp)
    bool load_hparams_mistral5(std::string& err);
    bool bind_layers_mistral5(std::string& err);
    bool alloc_state_mistral5(std::string& err);
    bool mistral5_kv_grow_want() const;
    uint64_t mistral5_state_bytes(int64_t il) const;
    void mistral5_rollback(int n_keep);
    DT m5_wide_readout;   ///< wide_readout.read_logit [hc] F32 on last GPU
    int m5_chunks = 16;   ///< split-K chunks for Sparse MQA decode
    size_t m5_vmm_bytes(int kind, int64_t rows, int64_t il) const;
    /// moex vision: the request's M-RoPE table from `img` into every stage's hy_mpos (a no-op while both this request and the
    /// last have no picture); false when a picture's grid does not fit its span
    bool hy4_mpos_set(std::string& err);
    bool hy_mpos_live = false;          ///< the device tables hold a picture's positions (a header other than {0, 0, 0})
    std::vector<int32_t> h_mpos;        ///< the host copy (header as int32 pairs, then the triples)
    bool load_engram_hy4(std::string& err);   ///< after bind_layers: the table mapped (no-op without an Engram, or not Hy4)
    /// moex (2026-11-19): an Engram's rows read lately, row by row - a 4-way set-associative cache, a lock a set (Hy4-flash's,
    /// and DeepSeek-V4.1's).  The page cache keeps a 4 KB page for each 96-byte row the table's hashed order
    /// scatters: ~1 useful row a page, so ~24 GB of it held ~6M of a long session's rows and the rest came off the
    /// drive again.  Rows are copied out of the table on a miss: the same bytes.  Hy4-flash: STRATA_HY4_EG_CACHE_MIB sizes it (default 2048; 0: none), its memory touched only as rows arrive;
    /// DeepSeek-V4.1: STRATA_DSV41_EG_ROW_CACHE_MIB (256), touched at its load.
    struct EgRowCache {
        int rb = 0;
        uint64_t n_sets = 0;
        std::unique_ptr<uint64_t[]> key;              ///< n_sets x 4: row + 1 (0: empty)
        std::unique_ptr<uint8_t[]> data;              ///< n_sets x 4 x rb
        /// a set's lock: one of 4,096 striped mutexes (a spin lock a set stalled the prompt's 2 x 32 gathering threads whenever
        /// a holder was preempted: a 16K read 28 -> 109 s)
        struct alignas(64) Stripe {
            std::mutex mu;
        };
        static constexpr int kStripes = 4096;
        std::unique_ptr<Stripe[]> lk;
        std::unique_ptr<uint8_t[]> victim;            ///< a set's next way to replace
        std::atomic<uint64_t> hits{0}, misses{0};
        bool on() const { return n_sets > 0; }
        void init(int row_bytes, uint64_t bytes);
        bool get(uint64_t row, uint8_t* out);
        void put(uint64_t row, const uint8_t* in);
        bool has(uint64_t row);   ///< (moex) held now, nothing copied or counted
        /// the rows held, in a file (STRATA_DSV41_EG_CACHE_PATH) under the table's identity `sig`; load takes back only the rows of
        /// batches whose checksum holds and whose numbers are `valid`, and none from another table's file
        bool save(const char* path, uint64_t sig) const;
        size_t load(const char* path, uint64_t sig, const std::function<bool(uint64_t)>& valid);
    };
    /// The Engram's table (per_layer_token_embd, FP8 E4M3 rows of `dim` bytes in the GGUF), the compressed id of every
    /// position read so far, and the staging of a window's rows ([slot j][cap][cols][dim]) and validity ([cap][cols])
    struct Hy4Eg {
        static constexpr int32_t kDead = -1;   ///< an image position: in no n-gram, and adds nothing
        int L = 0, cols = 0, dim = 0;
        int fmt = 0;   ///< the table's rows: 0 F8_E4M3 (a byte a value: Q4_K_M, Q3_K, IQ2_AH), 1 Q8_0 (the SPARK-4Bit sets)
        int rb = 0;    ///< bytes a row (dim, or dim / 32 blocks of 34)
        const uint8_t* table = nullptr;
        uint64_t rows = 0;
        std::vector<int32_t> ids;
        uint8_t* h_rows = nullptr;
        float* h_valid = nullptr;
        int cap = 0;
        EgRowCache cache;   ///< (the row cache: Impl::EgRowCache, shared with DeepSeek-V4.1's Engram)
    };
    std::unique_ptr<Hy4Eg> heg;
    /// moex (2026-11-19), opt-in STRATA_HY4_KV_GROW=1: Hy4-flash's sparse layers' caches and pooled keys on CUDA VMM - the
    /// whole context's addresses reserved at the start, memory mapped as the positions arrive (hy4_kv_ensure); the rows past
    /// the mapped ones are never read (attention and selection read positions before the token's own)
    struct VmmArr {
        unsigned long long va = 0;           ///< a CUdeviceptr
        size_t reserved = 0, mapped = 0;
        int dev = -1;
        std::vector<unsigned long long> h;   ///< a CUmemGenericAllocationHandle a mapped granule
    };
    bool kv_grow = false;
    size_t vmm_gran = 0;
    int64_t kv_rows_mapped = 0;             ///< every sparse layer's mapped rows (their pooled keys' with them)
    std::vector<VmmArr> kv_vmm, pool_vmm;   ///< [layer] (empty for a sliding-window layer)
    /// Extra VMM arrays for Mistral 5 Sparse MQA caches (kv_vmm=K, pool_vmm=V): 0=ik, 1=k_sc, 2=v_sc, 3=ik_sc
    std::vector<VmmArr> m5_vmm[4];
    bool vmm_reserve(VmmArr& a, int dev, size_t bytes, std::string& err);
    bool vmm_map_to(VmmArr& a, size_t bytes, std::string& err);
    bool hy4_kv_ensure(int64_t pos_end, std::string& err);
    size_t kvg_kv_bytes(int64_t rows, int64_t il = 0) const;     ///< a growable layer's cache bytes for `rows` positions (hy4.cpp)
    size_t kvg_pool_bytes(int64_t rows, int64_t il = 0) const;   ///< ... its second array's: Hy4's pooled keys, ERNIE's index keys, Inkling 2's V cache
    /// ... a request that starts well short of the mapped rows (a new conversation, a compacted one): the rows past its need
    /// unmapped and each stage's retired slots back in the tier, empty, as far as its free memory goes beside its reserve
    bool hy4_kv_release(int64_t pos_end, std::string& err);
    std::vector<VmmArr> slot_vmm;           ///< [stage] the expert slots on VMM (STRATA_HY4_KV_GROW), so their top can be retired
    std::vector<int64_t> slot_floor;        ///< [stage] the slots that fit beside the whole context's caches (the plan)
    std::vector<int64_t> slot_n0;           ///< [stage] the slots the plan gave it (its index range: never more)
    int64_t kv_retired = 0;                 ///< slots given to the caches so far (less the ones given back)
    int64_t kv_rows_init = 0;               ///< the rows mapped at the start (STRATA_HY4_KV_GROW_INIT): never released below
    int64_t kv_step = 65536;                ///< the growth's step (STRATA_HY4_KV_GROW_STEP); a release frees a step at least
    size_t vram_keep(const Stage& g) const;  ///< what a stage keeps free beside the caches' growth: its plan's reserve
    void vmm_unmap_from(VmmArr& a, size_t bytes);
    void vmm_free(VmmArr& a);
    bool hy4_retire_slots(Stage& g, int64_t new_n, std::string& err);
    /// opt-in STRATA_SSD_RETIRE_RESCUE=1: the most used experts of slots about to go move to others (kept, to_file: hy4_retire_slots's
    /// counts of the experts that go, for the ones that lose their slot here)
    void retire_rescue(Stage& g, int64_t new_n, int64_t& kept, int64_t& to_file);
    /// moex (2026-11-19): the later stages' Engram rows of a prompt chunk, gathered into the row cache while the first stage runs
    /// the chunk (by its first position; a later stage waits for its chunk's before its own gather)
    std::mutex eg_pf_mu;
    std::map<int64_t, std::future<void>> eg_pf;
    std::map<int64_t, std::future<void>> eg_pf0;   ///< ... and the first stage's own rows of its next chunk (by its first position)
    int64_t eg_pad_token = -1;            ///< the Engram's pad TOKEN id (a position holding it adds nothing; vLLM's no_hash)
    int hy4_eg_index(int64_t il) const;   ///< il's Engram slot, or -1
    /// Positions pos0 .. pos0 + T - 1 read these tokens: their ids noted, their rows hashed, read from the table and uploaded
    /// to every stage that runs an Engram layer (the rows of `cap` >= T a slot)
    bool hy4_eg_window(const int32_t* toks, int64_t pos0, int T, std::string& err);
    /// ... a prompt chunk's for stage g's layers alone (the chunk's tokens: each stage runs its chunk on its own thread)
    bool hy4_eg_chunk(Stage& g, const int32_t* toks, int64_t pos0, int T, std::string& err);
    void hy4_eg_note(const int32_t* toks, int64_t pos0, int T);
    bool hy4_eg_rows(const int32_t* toks, int64_t pos0, int T, int j0, int j1, uint8_t* rows_out, float* valid_out, int cap,
                     std::string& err, int max_threads = 32);
    /// The sparse layers' scored groups: the indexer's budget less the token's own group (511 of 2,048 / 4)
    int hy4_n_top() const { return (int) (hp.idx_topk / hp.kpool - (hp.select_tail ? 1 : 0)); }
    bool load_experts_records(std::string& err);   ///< the routed experts from the pack's record files (in place)
    /// DeepSeek-V4.1's SSD TIER (DSV41_PLAN.md section 5 B-C): an expert in neither VRAM nor RAM is read from its record file
    /// with O_DIRECT into pinned memory - never through the page cache.  Faulting the record mappings in instead churned the
    /// page cache with ~2-3 GB a token next to 87 GB of pinned RAM, until the session's memory pressure passed systemd-oomd's
    /// limit and it ended the terminal (2026-10-18).
    struct RecordIo {
        /// moex (DSV41_PLAN §73): the cache's blocks faulted in and registered by this thread after rec_io_init returns (beside
        /// the VRAM experts' load); joined before the engine says READY.  pin_pending: their bytes not faulted in yet (the RAM
        /// plan counts them as used); blocks_faulted: how many blocks, in order, are faulted in (a read may land in one only
        /// then: the fault-in writes a byte of every page); slot_block: each slot's block
        std::thread pin_thr;
        std::atomic<uint64_t> pin_pending{0};
        std::atomic<size_t> blocks_faulted{SIZE_MAX};
        std::vector<int> slot_block;
        std::vector<int> fd;                         ///< per layer: its record file opened O_DIRECT (-1: no records)
        std::vector<int> xfd;                        ///< moex: per file of the expert GGUF set, opened O_DIRECT (-1: absent)
        std::unique_ptr<dsv41::ExpertIo> io;         ///< the readers (4 MiB pieces in flight together)
        int n_readers = 12;                          ///< STRATA_DSV41_IO_READERS (default 12)
        uint64_t slot = 0;                           ///< a cache slot: the largest record stride (a 4 KiB multiple)
        /// THE SSD CACHE (the decode's): pinned record slots, least recently used first - a demand read lands in one and stays
        /// for the next windows; a read-ahead (DSV41_PLAN 5 C.3: the next layer's experts predicted on the GPU from this
        /// layer's FFN rows) lands in one and is promoted when its layer asks for it.  A slot a layer computes from is pinned
        /// for that call (pin == epoch); a slot with a read in flight is never evicted.
        struct Slot {
            int64_t key = -1;
            uint8_t* p = nullptr;
            dsv41::ExpertIo::Handle h;
            uint64_t tick = 0;
            uint64_t strong_tick = 0;  ///< STRATA_DSV41_STRONG_CACHE: updated on strong hits, misses, warm/swap/lend inserts, hot/promoted prompt hits
            bool spec = false;         ///< read ahead, not asked for yet
            bool unpinned = false;     ///< Tier-2b elastic pageable mmap slot (never cudaHostRegister'd)
            uint8_t kept_share = 0;    ///< 1: counted in r.kept[pool], 2: also counted in r.kept_layer[il] (for elastic park accounting)
            int eblock = -1;           ///< index into elastic_blocks (-1 for Tier-2a pinned slots)
            uint64_t pin = 0;
            int pool = 0;              ///< the size class it belongs to (pool_stride)
            bool bounce = false;       ///< opt-in STRATA_SSD_BOUNCE_CACHE=1: aliased prompt rbounce buffer
        };
        std::vector<Slot> cs;
        /// --ssd-cache-gib: one pool of slots per record size (a mixed pack's Q3_K and Q2_K layers), each its share of the
        /// bytes by its layers' record bytes - a slot of the largest record left 24% of a Q2_K record's slot empty.  The
        /// 64-slot default: one pool of the largest record for every layer.
        std::vector<uint64_t> pool_stride;
        std::vector<std::vector<int>> pool_slots;   ///< [pool]: its slots, in cs
        // moex (opt-in STRATA_SSD_FREE_HINT=1): each pool's slots known to be free, for ssd_victim to take without a scan -
        // regular pinned Tier-2a slots, then the bounce slots, then unpinned Tier-2b ones (the scans' order).  A slot goes on
        // a stack where it becomes free; a taken entry is checked again (still empty, not parked, pinned, held, lent or being
        // read), and one only blocked for now goes back.  in_free: on a stack (one entry a slot).  All under mu
        std::vector<std::vector<int>> pool_free_pin, pool_free_bounce, pool_free_el;
        std::vector<uint8_t> in_free;
        std::atomic<uint64_t> freed_seq{0};   ///< moex: note_free's calls - a slot freed (TAKE_BATCH: a new pass, its empties)
        void note_free(int i) {
            freed_seq.fetch_add(1, std::memory_order_relaxed);
            if (!ssd_free_hint_on() || i < 0 || (size_t) i >= cs.size()) return;
            if (in_free.size() < cs.size()) in_free.resize(cs.size(), 0);
            if (in_free[(size_t) i]) return;
            const Slot& c = cs[(size_t) i];
            if (c.key >= 0 || c.pool < 0 || (size_t) c.pool >= pool_stride.size()) return;
            if (pool_free_pin.size() < pool_stride.size()) pool_free_pin.resize(pool_stride.size());
            if (pool_free_bounce.size() < pool_stride.size()) pool_free_bounce.resize(pool_stride.size());
            if (pool_free_el.size() < pool_stride.size()) pool_free_el.resize(pool_stride.size());
            in_free[(size_t) i] = 1;
            (c.eblock >= 0 ? pool_free_el : c.bounce ? pool_free_bounce : pool_free_pin)[(size_t) c.pool].push_back(i);
        }
        void seed_free_slots() {   // every free slot, highest index first so the lowest is taken first
            if (!ssd_free_hint_on()) return;
            for (size_t i = cs.size(); i-- > 0;) {
                const Slot& c = cs[i];
                if (c.key >= 0) continue;
                if (c.eblock >= 0 && (size_t) c.eblock < elastic_parked.size() && elastic_parked[(size_t) c.eblock]) continue;
                if ((size_t) i < lent.size() && lent[i]) continue;
                note_free((int) i);
            }
        }
        std::vector<int> layer_pool;                ///< [layer]: the pool its records go to
        std::vector<int> kept_cold;                 ///< [pool]: PROMPT_ADMIT_COLD evictions this request
        std::vector<uint8_t> cached;                ///< [key]: a slot holds its record (or its read is in flight)
        std::vector<uint8_t*> blocks;                ///< the slots' pinned memory, kGroup slots an allocation
        std::vector<uint64_t> block_reg;             ///< [block]: its bytes when registered (STRATA_DSV41_FAST_PIN), 0: cudaHostAlloc'ed
        static constexpr int kGroup = 64;
        /// moex (DSV41_PLAN §63 step 2): [block] its first slot in cs and its slots; [slot] lent with its block to a long read's
        /// host rows (holds no record, never a victim); the blocks lent now
        std::vector<int> block_first, block_n;
        std::vector<uint8_t> lent;
        std::vector<int> lent_blocks;
        struct BounceSlot {
            int slot = -1;
            int stage = -1;
            int b = -1;
            int64_t saved_key = -1;
            uint64_t saved_tick = 0;
            uint64_t saved_strong_tick = 0;
        };
        std::vector<BounceSlot> bounce_cache_slots;   ///< opt-in STRATA_SSD_BOUNCE_CACHE=1: prompt rbounce buffers borrowed by decode cache
        /// Elastic Tier-2b (opt-in STRATA_DSV41_ELASTIC_FLOOR_GIB): pageable unpinned mmap blocks (never cudaHostRegister'd);
        /// watchdog polls every 250 ms and releases cold free blocks via MADV_DONTNEED when MemAvailable drops below floor or memory PSI spikes
        bool elastic_on = false;
        double elastic_floor_gib = 0.0;
        std::vector<uint8_t*> elastic_blocks;
        std::vector<uint64_t> elastic_bytes;
        std::vector<uint64_t> elastic_stride;      ///< per elastic block: its slots' stride (the widest pool's under ELASTIC_REBAL)
        std::vector<int> elastic_first, elastic_n;
        std::vector<uint8_t> elastic_parked;       ///< under mu: 1 when unmapped/parked (skipped by ssd_victim)
        std::vector<uint8_t> elastic_reclaiming;   ///< under mu: 1 while madvise(MADV_DONTNEED) runs outside mu
        std::vector<uint8_t> elastic_touched;      ///< under mu: 1 once any slot in the block has been written since last park
        std::thread elastic_thr;
        std::atomic<bool> elastic_stop{false};
        std::vector<size_t> pool_non_vram;         ///< [pool]: non-VRAM/non-RAM experts in this pool (set by elastic_cache_init)
        std::unique_ptr<std::atomic<uint64_t>[]> pool_rec_reads;   ///< [pool]: cumulative SSD record reads (ELASTIC_REBAL)
        size_t pool_rec_reads_n = 0;
        std::unordered_map<int64_t, int> where;
        uint64_t clock = 0, strong_clock = 0, prompt_start_clock = 0, epoch = 1;
        int64_t reads = 0, hits = 0, ahead_issued = 0, ahead_used = 0, ahead_wasted = 0;
        std::atomic<int64_t> fill_cached{0}, fill_reads{0};     ///< the VRAM tier's fills of SSD experts: from a cache slot / read again
        std::atomic<int64_t> rec_reads{0};           ///< records read by rec_read (the prompt stream's, the fills'): the stages' threads
        std::atomic<int64_t> rec_cached{0};          ///< ... and the prompt stream's records taken from the cache instead
        bool ahead_on = false;                       ///< STRATA_DSV41_AHEAD=1: read-ahead on (it lost both A/Bs)
        /// STRATA_DSV41_PROMPT_KEEP (on by default; =0 off) with STRATA_DSV41_PROMPT_KEEP_SHARE=F (0 by default): the prompt
        /// stream reads its SSD records into cache slots - up to F of each pool a prompt, and the experts it lent from VRAM
        /// whatever the share - instead of into bounce slots, so the lent slots'
        /// refill, the decode after the prompt and the next prompts find them in RAM (they were read and thrown away).  The
        /// stages' issuers insert together: `mu` guards the cache's tables then, and a slot the running prompt reads into or
        /// copies from stays put until the prompt ends (ppin) - a copy from it may still be queued.
        std::mutex mu;
        std::vector<uint8_t> ppin;                   ///< [slot]: used by the running prompt
        std::vector<int> keep_cap, kept;             ///< [pool]: the slots a prompt may fill, and how many it has
        std::vector<int> kept_done;                  ///< moex: [pool] KEEP_DONE's evictions this request
        /// A prompt of two or more chunks streams layers 0 .. replay_layer - 1 once a chunk: with STRATA_DSV41_PROMPT_KEEP_LONG=F
        /// (opt-in, on in strata-dsv41.json: the cold 44K read's drive bytes -27%, DSV41_BACKLOG #29) its reads of them are
        /// kept, up to F of each pool, so its later chunks find them in RAM,
        /// and the victims are taken from the layers the chunks do not stream (prefer_ge and up: the replayed layers) first
        std::vector<int> keep_cap_long;
        std::vector<int> kept_layer;                 ///< moex (§59 P6): [layer] a long prompt's kept records (KEEP_SPREAD)
        bool long_now = false;                       ///< the running prompt is such a prompt
        int prefer_ge = -1;                          ///< ... the first layer its victims are taken from first (-1: plain LRU)
        int nx_pool = -1;                            ///< dedicated pinned pool for CPU-resident MTP experts (never evicted by trunk)
        bool keep_on = false;
        std::atomic<int64_t> kept_total{0};          ///< records the prompts read into the cache (stats)
        std::atomic<int64_t> adm_free{0}, adm_hot{0};   ///< moex (§41): of them past the share, into free slots / routed by 1 / D
        std::atomic<int64_t> adm_done{0};   ///< moex: ... by KEEP_DONE (an empty slot or a finished layer's)
        /// moex (DSV41_PLAN §63): a call read in one host window - its read-ahead takes the least recently used slot past the share,
        /// up to deep_cap held at once (dpin: such a slot, deep_n of them; a layer's go back once its chunks have run it,
        /// prompt_keep_release), so the drive reads layers ahead while GPU 0 runs a long one; adm_deep counts them
        int deep_cap = 0, deep_n = 0, deep_le = -1;
        std::vector<uint8_t> dpin;
        std::atomic<int64_t> adm_deep{0};
        std::atomic<int64_t> prompt_sync{0};         ///< the prompt stream's records read on the spot, not ahead (none expected)
        std::atomic<int64_t> prompt_orphan{0};       ///< ... records read ahead and then not taken (dropped from the queue)
        /// the prompt path's time with none of a stage's reads in flight, by what it waited for (microseconds, stats): the lend
        /// (the lent slots' copies out), each layer's routing, the ring (the GPU consuming), a bounce slot's copy, the refill
        std::atomic<int64_t> us_lend{0}, us_gate{0}, us_ring{0}, us_bounce{0}, us_refill{0};
        std::vector<int> hold;                       ///< [slot]: the VRAM tier's copies in flight from it (not evicted meanwhile)
    };
    std::unique_ptr<RecordIo> rio;
    bool rec_io_init(std::string& err);
    /// experts es[0 .. n) of layer il, their whole records, into dst[0 .. n) (pinned, 4 KiB aligned, rio->slot bytes each),
    /// read together; returns once all have landed
    bool rec_read(int64_t il, const int64_t* es, int n, uint8_t* const* dst, std::string& err);
    /// moex (the GGUF set): expert e of layer il into the slot dst - a pack's record, or a GGUF set's virtual record in its
    /// three slices (rec_gguf); every read of a record goes through here
    dsv41::ExpertIo::Handle rec_io(int64_t il, int64_t e, uint8_t* dst, dsv41::IoClass cls);
    /// moex (the GGUF set): the files of --experts-gguf's set (null: not written yet - those layers keep the pack's records)
    std::vector<std::unique_ptr<strata::GgufFile>> xg;
    std::vector<uint8_t> xg_has;   ///< moex: [layer] its experts are in the GGUF set (the pack's records only for the others)
    bool load_experts_gguf(std::string& err);
    bool load_record_layers(std::string& err);   ///< the pack's records of every MoE layer (no readers yet)
    bool load_experts_tail(std::string& err);    ///< the record readers and the CPU pool, after the layers
    /// ... one record submitted at demand priority, not waited for: its handle (the prompt stream's reads ahead)
    dsv41::ExpertIo::Handle rec_submit(int64_t il, int64_t e, uint8_t* dst);
    /// A layer's CPU expert jobs (blobs from src(); keys[i] = jobs[i]'s expert) with the SSD tier: the SSD experts' records
    /// are read into the staging slots while the pool computes the RAM-resident ones, then the pool computes those
    bool run_cpu_jobs(int64_t il, std::vector<kc::ExpertJobMulti>& jobs, const std::vector<int64_t>& keys, std::string& err,
                      const std::vector<int32_t>* ahead = nullptr, int64_t ahead_layer = -1,
                      const std::vector<uint8_t>* strong = nullptr,
                      const std::function<void()>& prep_act = nullptr,
                      const std::function<const std::vector<int32_t>*(bool)>& fetch_ahead = nullptr);
    /// The SSD cache's slot for `key`, its read submitted when absent (demand or read-ahead); -1: every slot pinned or in flight
    int ssd_slot(int64_t key, bool demand, bool strong = true, bool hold_slot = false);
    /// The cache's victim for key's record: the least recently used slot of its pool (that pool full: a larger one) not pinned
    /// by this layer's call, not used by the running prompt, with no read in flight; -1 if none.  Under rio->mu.  below >= 0
    /// (moex, KEEP_DONE): only an empty slot (taken first) or one holding an expert of a layer below it.  pinned_only: Tier-2a
    /// pinned slots only (D2H swap/lend copies).  own_pool_only: restrict search to key's own pool.  With STRATA_SSD_FREE_HINT
    /// a free slot of key's own pool from RecordIo's stacks is taken before the scans.
    int ssd_victim(int64_t key, int64_t below = -1, bool pinned_only = false, bool own_pool_only = false, int64_t long_below = -1);
    /// Opt-in Elastic Tier-2b cache (STRATA_DSV41_ELASTIC_FLOOR_GIB): pageable unpinned mmap slots + 250 ms RAM/PSI watchdog
    bool elastic_cache_init(const std::vector<int32_t>& plan_slot, std::string& err);
    void elastic_watchdog_start();
    void elastic_watchdog_stop();
    void elastic_ensure_room(uint64_t need_bytes, bool allow_lend_reclaim = true);
    bool init_ubounce(std::string& err);
    /// Opt-in Dedicated Lend Buffer (STRATA_DSV41_LEND_BUF=1): pageable buffer holding lent VRAM experts during a prompt
    /// (kept faulted between turns for fast lending; MADV_DONTNEED'd by watchdog first if OS needs RAM)
    static bool lend_buf_on();
    static bool lend_persist_on();
    /// Opt-in STRATA_SSD_LEND_KEEP=1 / STRATA_DSV41_LEND_KEEP=1: a prompt's loan takes less of what RAM holds already
    /// (lend_buf_begin_prompt, elastic_ensure_room).  What stays carries no route penalty: with a route bias the output can change.
    static bool lend_keep_on() {
        static const bool v = [] { return ssd_policy::ssd_env_flag("LEND_KEEP", false); }();
        return v;
    }
    static bool strong_cache_on();
    static int strong_prob_pct();   ///< STRATA_DSV41_STRONG_CACHE=2..50: Strong-SLRU probation % (2->10%; 0/1: off)
    mutable std::mutex lend_mu;
    std::condition_variable lend_cv;
    std::mutex fill_slot_mu;
    uint8_t* lend_buf = nullptr;
    size_t lend_buf_cap = 0, lend_buf_used = 0, lend_buf_peak = 0;
    uint64_t lend_avail_cached = 0;
    size_t lend_avail_bytes = 0;
    std::chrono::steady_clock::time_point lend_avail_ts{};
    bool lend_active = false;
    bool lend_reclaiming = false;
    int lend_readers = 0;   ///< active decode run_cpu_jobs readers of persistent lend_buf (drained before idle reclaim)
    std::atomic<bool> lend_nonempty{false};   ///< fast-path skip of lend_mu when lend_where is empty
    std::unordered_map<int64_t, uint8_t*> lend_where;
    std::vector<uint8_t> lend_in_buf;
    std::atomic<uint64_t> lend_active_bytes{0};
    uint64_t lend_buf_max_bytes() const;
    void lend_buf_begin_prompt();
    uint8_t* lend_buf_acquire(int64_t key, size_t bytes, bool& need_copy);
    void lend_buf_erase(const std::vector<int64_t>& keys);
    const uint8_t* lend_buf_ptr(int64_t key) const;
    bool lend_buf_copy(int64_t key, void* dst, size_t bytes);
    void bounce_copy_par(void* dst, const void* src, size_t bytes);
    void lend_buf_release();
    uint64_t lend_buf_reclaim_idle(bool* waited = nullptr);
    bool prompt_keep_has_pinned(int64_t key);
    /// moex: STRATA_DSV41_PROMPT_KEEP_DONE's victim for key's read at layer il - ssd_victim(key, il) while the
    /// victim's pool has had under a quarter of its slots evicted that way this request; -1: none.  Under rio->mu
    int keep_done_victim(int64_t key, int64_t il);
    /// moex (DSV41_PLAN §63 step 2): the SSD cache's blocks of `bytes` or more that could be lent now (no slot pinned, held,
    /// used by the running prompt or reading), and up to n of them lent - their records dropped, the least recently used
    /// blocks first - into out (how many); cache_unlend gives every lent block back empty (the caller has synchronized the
    /// GPUs' work on them)
    int cache_lendable(size_t bytes);
    int cache_lend(int n, size_t bytes, std::vector<uint8_t*>& out);
    void cache_unlend();
    /// STRATA_DSV41_PROMPT_KEEP: the prompt stream's read of key into a cache slot - the slot, its read submitted; -2 when the
    /// cache holds the record already (issue_entry copies it from there); -1 when the prompt has filled its share or no slot
    /// is free (a bounce slot then).  The stages' issuers call it together.
    /// cnt: the chunk's rows routed to it (gated), rows: the chunk's; below_done (moex, KEEP_DONE): every layer below the
    /// read's is finished for this call - a call of one piece, the read issued after its layer's routing (the gate's own look) -
    /// STRATA_DSV41_PROMPT_KEEP_DONE keeps only such reads; ahead (moex): a guess read ahead of its routing (the cache trace's
    /// g, and no q event when the cache holds it)
    int prompt_keep_slot(int64_t key, int cnt = 0, int rows = 0, int hot = -1, bool below_done = false, bool ahead = false,
                         bool no_evict = false, bool no_long = false);
    /// moex: a request starts - KEEP_DONE's evictions (a quarter of each pool) are counted from here
    void prompt_keep_request();
    void prompt_keep_drop(int slot);   ///< a failed read leaves the cache
    /// ... a cache slot for key's record without a read (the caller fills it - a lent VRAM slot's copy), kept for the prompt;
    /// -1 when the cache holds it already (kept for the prompt too) or no slot is free
    int prompt_keep_take(int64_t key);
    void prompt_keep_reset();          ///< the prompt is over: its slots are ordinary LRU slots again (and free_refilled's free)
    /// moex (DSV41_PLAN §37), opt-in STRATA_DSV41_TAIL_AHEAD=1: during GPU 0's last layer-major window the deferred tails'
    /// records (the last stage's layers from replay_layer on, neither in VRAM nor in the RAM copy) go into SSD cache slots at
    /// the read-ahead's class - the ones the cache holds pinned first, then the others read as slots come free (the window
    /// releases each layer it has passed: no later window reads them) - so the tails' run copies them from RAM
    int prompt_keep_pin(int64_t key);       ///< key's record pinned for the prompt if the cache holds it (its slot), else -1
    int prompt_keep_ahead(int64_t key, int64_t below = -1, bool protect_unpinned = false);     ///< ... else read into a free slot at the read-ahead's class: -2 held, -1 no slot
    void prompt_keep_release(int64_t il, bool dpin_only = false);   ///< layer il's slots kept for the prompt unpinned (the lent experts' stay: the refill)
    void prompt_keep_release_dpin(int64_t l0, int64_t l1);          ///< opt-in STRATA_SSD_DEEP_RING=1: release any remaining dpin in [l0, l1)
    void tail_ahead_start(int64_t l0, int64_t l1, bool pin_only = false, bool tail_opt = false);
    void tail_ahead_stop();
    std::thread tail_pf;
    std::atomic<bool> tail_pf_stop{false};
    std::atomic<int64_t> tail_pf_read{0}, tail_pf_held{0};
    int64_t tail_pf_l0 = -1;
    std::vector<int> tail_pf_slots;         ///< (the prefetcher's reads: promoted to demand when the tails start)
    /// The VRAM tier's swap of an SSD-tier expert: its record's cache slot, held against eviction until the copy from it lands
    /// (ssd_release); -1 when the cache does not hold it (or its read is still in flight)
    int ssd_hold(int64_t key);
    int ssd_take_for(int64_t key);                 ///< moex (§44): a held, unpublished cache slot for key's record copied in
    /// moex (opt-in STRATA_DSV41_TAKE_BATCH=1): a swap round's victims for its copy-outs from one ordered pass over the
    /// pool (ssd_victim's filters and order: the first eligible empty slot, else the probation or protected segment's coldest,
    /// ties by scan order), each pick checked again against the slots' state then - the round's own takes and holds only
    /// remove candidates; a read landing meanwhile counts as landing after the round (a new record is never colder than the
    /// lists), and each pick recounts the probation share as ssd_victim does. One sorting pass a pool a round instead of a
    /// full scan a swap. STRATA_X_TAKE_CHECK=1 also runs ssd_victim and counts any difference.
    struct TakeBatch {
        uint64_t round = 0;
        uint64_t freed = 0;   ///< RecordIo::freed_seq at the pass: a slot freed since -> a new pass (ssd_victim would see it)
        std::vector<int> empties, probs, prots;
        std::vector<uint64_t> p_tick, q_tick, q_stick;   ///< the candidates' ticks at the pass (a change -> a new pass)
        size_t ie = 0, ip = 0, iq = 0;
        bool probs_full = false, prots_full = false, empties_full = false;   ///< kept the coldest K of more
    };
    std::vector<TakeBatch> take_batch;   ///< [pool]
    uint64_t take_round = 0, take_round_ctr = 0;   ///< take_round: nonzero inside a swap round's swaps
    int take_victim_batched(int64_t key);   ///< under rio->mu; -2: not batchable here (the caller scans)
    void ssd_warm(const std::vector<int64_t>& rank, size_t n_prof, const std::vector<int32_t>* planned = nullptr);   ///< moex (§69): the cache filled from the profile at the start (its reads; §73: before the load pass)
    void ssd_warm_finish();                        ///< moex (§73): ... its reads waited for and the slots published
    std::vector<std::pair<int64_t, int>> warm_picks;   ///< moex (§73): the warm fill's (expert, slot) in flight
    std::vector<dsv41::ExpertIo::Handle> warm_hs;
    std::vector<int32_t> warm_slot;                    ///< opt-in STRATA_DSV41_CACHE_WARM=2: [key] -> cache slot filled by init_cache's pass
    std::vector<uint8_t> warm_done;                    ///< ... and [key] = 1 once that pass has copied the record's last part there
    std::thread warm_submit;                       ///< moex (§73): submits the warm fill's reads as their blocks are faulted in
    std::chrono::steady_clock::time_point warm_t0;
    void ssd_publish(int slot, int64_t key);       ///< ... its copy landed: the cache holds key there
    void ssd_free_dup(int slot, int64_t key);      ///< ... key's record in VRAM now: its cache slot free
    void ssd_release(int slot);
    void rio_bounce_lend();                        ///< opt-in STRATA_SSD_BOUNCE_CACHE=1: reclaim borrowed rbounce slots before prompt
    void rio_bounce_unlend();                      ///< opt-in STRATA_SSD_BOUNCE_CACHE=1: return rbounce slots to decode cache after prompt
    std::vector<uint8_t> lent_key;     ///< [key]: an expert the running prompt lent from VRAM (its refill reads it again)
    /// The prompt stream's look into the SSD cache: key's record when a slot holds it (a read still in flight is waited for),
    /// else nullptr.  Read-only - the stages' issuers call it together, and no decode runs meanwhile to evict a slot.
    const uint8_t* ssd_cached(int64_t key, bool use = true, bool* unpinned_out = nullptr, int* hold_slot_out = nullptr);   ///< use: false - no trace event (the lookup's other effects stay)
    bool ssd_has_nonblocking(int64_t key, bool require_ready = false) const;   ///< non-blocking, non-pinning cache lookup (LM_ROUTE_AHEAD)
    /// The prompt stream's gate on the SSD tier: a chunk of at most this many tokens streams only its routed experts, each
    /// layer's after its routing (STRATA_DSV41_STREAM_GATE=N; 0: every chunk streams every non-resident expert ahead).  Every
    /// chunk by default since 2026-10-18: a 2,000-token chunk routes ~11,200 of the ~13,800 experts it streamed ahead, and
    /// gated it read in 38.5 s instead of 47.1 (7,820 tokens: 52.2 instead of 55.8 s; the cache warmed) - it was 1,024
    static int64_t stream_gate() {
        static const int64_t v = [] {
            const char* e = ssd_policy::ssd_env("STREAM_GATE");
            return e ? std::atoll(e) : INT64_MAX;
        }();
        return v;
    }
    /// moex (DSV41_PLAN §59 P1), STRATA_DSV41_LAST_RING=1: the prompt path's last layer runs only its attention half - its
    /// ring rows, which the decode after the read start reads - and no FFN half: no logits come from the prompt path (its
    /// last token goes through the first decode window, and --kld scores the decode windows' rows), so the last layer's
    /// output is never read.  Its experts leave the streams and the tails' read-ahead.  Off with a drafter (DSpark, DFlash,
    /// NextN read the trunk's last layers' rows).  Exact: every value read later is the one the full layer computes.
    bool last_ring_only(int64_t il) const {
        static const int on = [] {
            const char* e = std::getenv("STRATA_DSV41_LAST_RING");
            return e ? std::atoi(e) : 0;
        }();
        if (on <= 0 || !hp.v41 || il != hp.n_layer - 1 || dfl) return false;
        if (on >= 2 && dsp && !dmtp && dsp_k(hp.n_layer) < 0) return true;
        return !dsp && !mtp_on;
    }
    /// The VRAM tier's swaps copy an SSD-tier expert from its SSD cache slot asynchronously (like a RAM copy's) instead of
    /// filling the slot synchronously between windows; one the cache does not hold waits for a later round.  On by default;
    /// STRATA_SSD_ASYNC_FILL=0 / STRATA_DSV41_ASYNC_FILL=0 restores synchronous fills.
    static bool ssd_async_fill() {
        static const bool v = [] { return ssd_policy::ssd_env_flag("ASYNC_FILL", true); }();
        return v;
    }
    /// Opt-in STRATA_SSD_SWAP_CACHE=1 / STRATA_DSV41_SWAP_CACHE=1: keep the SSD cache exclusive of VRAM on swaps.
    static bool swap_cache() {
        static const bool v = [] { return ssd_policy::ssd_env_flag("SWAP_CACHE", false); }();
        return v;
    }
    /// Opt-in STRATA_SSD_SWAP_CACHE_CAP=1 / STRATA_DSV41_SWAP_CACHE_CAP=1 (with swap_cache): those swaps count towards the
    /// round's 8 fills from the SSD cache like every other one.  Which experts VRAM holds changes, so with a route bias the
    /// output can too.
    static bool swap_cache_cap() {
        static const bool v = [] { return ssd_policy::ssd_env_flag("SWAP_CACHE_CAP", false); }();
        return v;
    }
    /// Opt-in STRATA_SSD_FREE_REFILLED=1 / STRATA_DSV41_FREE_REFILLED=1 (with swap_cache and async_fill): free cache copies
    /// of lent VRAM experts after refill.
    static bool free_refilled() {
        static const bool v = [] { return ssd_policy::ssd_env_flag("FREE_REFILLED", false) && swap_cache() && ssd_async_fill(); }();
        return v;
    }
    /// The read-ahead: layer il's predicted experts (T * k ids, the GPU's guess from layer il - 1's FFN rows) not in VRAM or RAM
    void ssd_ahead(int64_t il, const int32_t* ids, int n);
    /// moex (DSV41_BACKLOG #52): the SSD cache's records as "layer expert" lines, least recently used first, and such a list
    /// read back into the cache (at the reads' lowest priority, in the background): the records it asked for
    bool save_cache_keys(const std::string& path, std::string& err);
    int64_t refill_cache(const std::string& path);
    /// moex (DSV41_PLAN §54): DeepSeek-V4.1's image encoder on GPU 0 (vision.cpp, Engine::encode_pictures; none without
    /// EngineOptions::vision_manifest), its weights read on the first picture
    std::unique_ptr<Dsv41Vision> vision;
    /// moex: Hy4-flash's (its mmproj GGUF as --vision-weights; vision.cpp), the same borrowed workspace
    std::unique_ptr<Hy4Vision> hvision;
    std::unique_ptr<Inkling2Vision> ivision;
    std::unique_ptr<Ling32Vision> l32vision;
    std::unique_ptr<Mistral5Vision> m5vision;
    bool encode_pictures(const std::vector<std::pair<std::string, std::string>>& files, std::vector<int64_t>& rows, double& ms,
                         std::string& how, std::string& err);
    /// layer il predicts its target MoE layer's experts on its GPU (Mistral 5 hops GDP + no-FFN blocks to reach Sparse MQA MoE)
    int64_t ahead_target(int64_t il) const;
    bool ahead_from(int64_t il) const;
    size_t wcache_bytes_want() const;
    int64_t prompt_m5_ctx = 0;   ///< right-sized m5_scores row stride during prompt loans (0 = opt.n_ctx)
    /// moex (DSV41_PLAN §27): STRATA_DSV41_AHEAD=d - the read-ahead guesses layer il + d from layer il's rows (1: the next)
    int ahead_d = 1;
    EngineStats ssd_st;   ///< run_cpu_jobs' counters (cpu_ram, cpu_ssd, ms_ssd_wait), added into Engine::stats
    std::atomic<uint64_t> eg_rows_asked{0}, eg_rows_read{0};   ///< moex (#103): the deduplicated direct path's rows, asked / read
    std::atomic<uint64_t> eg_rows_cached{0};                    ///< moex: ... and of the distinct ones, from the row cache
    /// moex: a prompt chunk starting at or after this position puts its rows into the row cache (Impl::prompt sets it): all
    /// of a call whose rows would take at most half of the cache, else the chunks inside the call's last half-cache's worth of
    /// positions (one prompt() call: a read split across calls - text between pictures - fills by each part's rule) - a long read's millions
    /// of rows, put in with the cache's round-robin replacement, would take the conversation's own rows out, and its tail is
    /// what a re-read soon after asks for again.  It still takes its rows from the cache.  A decode window's always go in
    std::atomic<int64_t> eg_fill_from{INT64_MIN};
    std::atomic<int64_t> eg_fill_end{INT64_MAX};   ///< ... and the call's end: its last chunk fills whatever its start (a chunk longer
                                                   ///< than half the cache would leave the tail rule nothing to fill)
    std::atomic<int64_t> us_eg_rows{0};   ///< DeepSeek-V4.1: the engram rows' fetch (row numbers, page reads, copies), microseconds
    /// moex (DSV41_BACKLOG #76): the engram rows' fetches in flight (eg_rows).  With eg_first (a layer-major call, opt-in
    /// STRATA_DSV41_EG_FIRST=1) the prompt streams' issuers start no record read from the drive meanwhile - behind a whole
    /// layer's stream the engram's 4 KB page reads waited ~55 ms each (2026-10-21) - and us_eg_first is their time held back
    std::atomic<int> eg_busy{0};
    bool eg_first = false;
    std::atomic<int64_t> us_eg_first{0};
    /// moex (DSV41_PLAN §64), opt-in STRATA_DSV41_EG_URGENT=1: while a prompt stage is blocked on its chunk's engram rows
    /// (eg_need: the stages waiting), the streams' issuers start no record read from the drive - their reads then only fill
    /// the bounce slots ahead, and behind the record readers' ~384 requests the rows' 4 KB pages came at ~13K a second against
    /// ~140K alone (eg_fetch_rate, 2026-10-30) - and the drive guard's floor lets the fetch keep 32 pages in flight, not 1
    /// (one slow-mode episode served 5.4K a second at 32 against ~1K at 1; a deeper one ~1K at 30).  Unlike eg_first, the
    /// records wait only while a GPU does
    bool eg_urgent = false;
    std::atomic<int> eg_need{0};
    std::atomic<int64_t> us_eg_urgent{0};
    bool eg_hold() const {
        return (eg_first && eg_busy.load(std::memory_order_acquire) > 0) || (eg_urgent && eg_need.load(std::memory_order_acquire) > 0);
    }
    /// a prompt stage's wait for its chunk's engram rows (the fetch's future): counted in eg_need while it blocks
    template <class F> std::string eg_await(F& f) {
        if (eg_urgent && f.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            eg_need.fetch_add(1, std::memory_order_acq_rel);
            f.wait();
            eg_need.fetch_sub(1, std::memory_order_acq_rel);
        }
        return f.get();
    }
    /// moex (#81): the prompt heartbeat's view of the call: its chunk (the chunk loop) or window (layer-major), of all, and the
    /// layer-major engram fetches done of those queued
    std::atomic<int> hb_win{-1}, hb_nwin{0}, hb_eg_done{0}, hb_eg_queued{0};
    /// moex (DSV41_PLAN §18): the prompt call's progress lines - on for this call, its (chunk, layer) units done and in all
    bool pl_on = false;
    std::atomic<int64_t> pl_done{0};
    int64_t pl_total = 0;
    void pl_add(int64_t k);
    std::atomic<int64_t> us_eg_wait{0};   ///< moex (#51): ... and how long the first engram layer waited for them, microseconds
    /// STRATA_ROUTE_TRACE=FILE: every decode routing appended to FILE as int32 - layer, T, k, then the T x k expert ids - for an
    /// offline study of the tiers (moex/tools/dsv41/tier_sim.py); unset, one check per layer call
    void trace_route(int64_t il, int T, int k, const int32_t* ids);
    /// moex (a diagnosis): STRATA_DSV41_LEAD_TRACE=FILE - for each expert a prompt chunk's routing chose, its
    /// lead over the best expert not chosen (sqrt-softplus + bias, as route_kernel selects, the route bias left out), summed per
    /// (layer, expert): how many times chosen, with a lead over 0.3 and over 1, the weight it took, and the chunks with each -
    /// written to FILE when the process ends (moex/tools/dsv41/strong_profile.py reads it); with STRATA_DSV41_LEAD_SEQ=FILE too,
    /// the chunks in order (each layer's chosen experts and those flags), for replaying cache rules.  Text batches only (an image
    /// span's rows route with exp_probs_b_vl).  The prompt bias must be off (with it on the trace refuses, with a line): the lead
    /// is measured against the routing's own choice, which the bias moves.  The router's logits are copied to the host after the routing's readback (synchronous:
    /// a diagnosis only); the file is rewritten every 512 calls and at exit
    void lead_trace(int64_t il, int T, int k, const int32_t* ids, const float* router_d, const DT& bias, cudaStream_t s, int stage);
    /// key on the SSD tier: a record expert with no RAM copy (the decode, the stream and the fills read it with rec_read)
    bool on_ssd(int64_t key) const {
        return rio && L[(size_t) (key / hp.n_expert)].rec_stride > 0 && (ram_off.empty() || ram_off[(size_t) key] < 0);
    }
    struct EgFastState;
    struct EgFastStateDeleter {
        void operator()(EgFastState*) const;
    };
    /// DeepSeek-V4.1's engram (dsv41.cpp): its tables' mappings (rows of `dim` FP8 bytes, their E8M0 scales), the hash
    /// inputs (Hparams::eg_*), the compressed id of every position read so far, and q_weight * k_weight on the layer's GPU
    struct Engram {
        static constexpr int32_t kDead = -1;            ///< ids' mark of an image position (engram.py NgramHashState.DEAD)
        int L = 0, cols = 0, dim = 0;                  ///< engram layers, rows per position per layer, row width
        std::vector<int32_t> ids;                       ///< [n_ctx]: the compressed token id at each position read (kDead: an image)
        std::vector<const uint8_t*> w, s;               ///< per engram layer: the rows' and the scales' mappings
        std::vector<size_t> wlen, slen;
        /// moex (the GGUF set, gguf_convert.py): STRATA_DSV41_ENGRAM_GGUF=FILE - the tables are a GGUF file's MXFP8
        /// per_layer_token_embd: w[j] points at layer j's first row there, rows of rb bytes (dim / 32 blocks of [e8m0,
        /// 32 x e4m3]: a row's codes and scales together), s unused; eg_rows splits each row back into the same bytes
        bool mx8 = false;
        /// moex: the GGUF's table is IQ4_NL (unsloth's UD-IQ1_M / UD-IQ1_S): rows of rb = dim / 32 x 18 bytes, copied as they are
        /// into a row's codes place (the scales' place unused) and dequantized on the GPU (dsv41_engram_dequant_iq4nl)
        bool iq4nl = false;
        size_t rb = 0;
        std::vector<int> wfd, sfd;                      ///< per engram layer: the tables opened O_DIRECT (-1: mapped reads only)
        int gfd = -1;                                   ///< moex (§73): the GGUF's MXFP8 table opened O_DIRECT (-1: none)
        std::vector<uint64_t> goff;                     ///< ... and each engram layer's first row's offset in that file
        /// moex: the GGUF table's rows read lately - Hy4-flash's 4-way set-associative row cache, keyed by (engram
        /// layer, row).  A prompt chunk's O_DIRECT reads and the decode windows' mapped copies take a row from it before the drive
        /// and put what they read there: the same bytes.  A prompt token asks for dozens of distinct random rows, each a 4 KB
        /// read (slow in the drive's slow mode).  STRATA_DSV41_EG_ROW_CACHE_MIB sizes it (256; 0: none); its memory is touched at the load, before the SSD tier
        /// and the RAM copy are sized
        mutable EgRowCache cache;
        uint64_t cache_sig = 0;   ///< the table's identity (its file and layout) for STRATA_DSV41_EG_CACHE_PATH's saved rows
        static uint64_t ckey(int j, int64_t row) { return ((uint64_t) j << 40) | (uint64_t) row; }
        /// moex (DSV41_BACKLOG #59), opt-in STRATA_DSV41_EG_READER=1: per engram layer, Strata's n-gram reader on the rows'
        /// and on the scales' table (Qwen's ngram/ple_reader: a chunk's pages deduplicated and sorted, a bounded number in
        /// flight, a row cache); empty: off
        std::vector<std::unique_ptr<strata::ngram::PleReader>> rd_w, rd_s;
        std::vector<float*> qk;                         ///< per engram layer: (hc, n) on its GPU
        size_t row_bytes() const { return (size_t) cols * (dim + dim / 32); }   ///< one position's rows of one layer
        /// moex (DSV41_PLAN §18), opt-in STRATA_DSV41_EG_SCALES_PRELOAD=1: the thread reading the scale tables into the page
        /// cache after the load (eg_preload_start), and its stop
        std::thread pre;
        std::atomic<bool> pre_stop{false};
        std::once_flag fast_once;
        std::unique_ptr<EgFastState, EgFastStateDeleter> fast;   ///< opt-in STRATA_DSV41_EG_FAST=1 persistent ring + workers
    };
    std::unique_ptr<Engram> eg;
    /// The imatrix collection (Engine::imatrix_begin): per MoE layer the sums of squared FFN inputs (E x n) and SwiGLU hidden
    /// values (E x n_ff) on the layer's GPU, added by the prompt path's MoE (moe_prompt, the stream mode), and the tokens
    /// routed to each expert
    struct Imx {
        std::vector<float*> gu, dn;
        std::vector<uint64_t> cnt;   ///< [layer * n_expert + e]
    };
    std::unique_ptr<Imx> imx;
    bool load_engram(std::string& err);               ///< after bind_layers: the tables mapped, qk uploaded (no-op without, or not V4.1)
    void eg_preload_start();                          ///< moex (§18): the scale tables' pre-read, after the load (opt-in)
    int eg_index(int64_t il) const;                    ///< il's engram slot, or -1
    void eg_note(const int32_t* toks, int64_t pos0, int64_t n);   ///< positions pos0 .. pos0 + n - 1 read these tokens
    /// The rows of positions pos0 .. pos0 + T - 1 into an engram buffer of `cap` rows at row r0 (per engram layer j: the
    /// weights of cap x cols rows, then their scales); the positions' ids (eg_note) and the three before them must be set.
    /// (moex, DSV41_BACKLOG #147, DSV41_PLAN §76: [j0, j1) names a run of the engram layers - a prompt chunk's first engram
    /// layer waits for its own rows only, eg_split_ok; -1: to the last.  Only the GGUF table's O_DIRECT path reads a run; the
    /// other paths fetch every layer's rows whatever the run - the same bytes, written again)
    struct EgChunkReq {
        int64_t pos0 = 0;
        int T = 0;
        uint8_t* buf = nullptr;
        int cap = 0;
        int r0 = 0;
    };
    bool eg_rows(int64_t pos0, int T, uint8_t* buf, int cap, int r0, std::string& err, int j0 = 0, int j1 = -1);
    bool eg_rows_window(const std::vector<EgChunkReq>& reqs, int j0, int j1, std::string& err);   ///< opt-in STRATA_DSV41_EG_FAST=1 bounded-slice (<= 16,384-token) deduplicated fetch
    bool eg_fast_on() const;   ///< opt-in STRATA_DSV41_EG_FAST=1: cross-window dedup + page-coalesced io_uring O_DIRECT Engram reader
    bool eg_split_ok(int T) const;   ///< a chunk of T rows is fetched layer by layer (STRATA_DSV41_EG_SPLIT=0: never)
    /// moex (DSV41_PLAN §42), opt-in STRATA_DSV41_EG_LATE=1: a decode graph window's engram rows (eg_rows: the row numbers,
    /// the pages asked for, the copies - ~0.45 ms of system calls and faults a token) on a thread of their own while the GPUs
    /// run the layers before the first engram layer; the host waits for them just before that layer's MoE is served, and its
    /// graph waits for the host's word (Stage::db_egf) before it reads them
    bool eg_late = false;
    int64_t eg_late_layer = -1;      ///< the first engram layer (eg_late's Phase-1 wait)
    int64_t eg_late_layer2 = -1;     ///< last MoE layer before the second engram layer (Phase-2 wait; -1 if single-phase)
    struct EgHelper {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::condition_variable done_cv;
        bool stop = false;
        uint64_t seq = 0;                       ///< jobs posted (the host's; under mu)
        std::atomic<uint64_t> phase1_seq{0};    ///< last job whose Phase-1 (layer 0) rows finished
        std::atomic<uint64_t> done_seq{0};      ///< the last job completely done (all engram layers)
        int64_t pos0 = 0;
        int T = 0, cap = 0, r0 = 0;
        bool phase1_only = false;
        uint8_t* buf = nullptr;
        bool phase1_ok = true;
        std::string phase1_err;
        bool ok = true;                         ///< the last job's result (read after done_seq)
        std::string err;
        // moex (DSV41_BACKLOG #140, DSV41_PLAN §76; eg_ring): the graph's wait for job arm_seq's rows is released by whoever
        // comes second - the helper when Phase 1 finishes (arm set), or the host when it arms and finds Phase 1 done.  Under mu
        bool arm = false;
        uint64_t arm_seq = 0;
        volatile uint32_t* ring_ptr = nullptr;
        uint32_t ring_val = 0;
    };
    std::unique_ptr<EgHelper> eg_help;
    void eg_help_post(int64_t pos0, int T, uint8_t* buf, int cap, int r0, bool phase1_only = false);   ///< eg_rows on the helper
    /// moex (DSV41_BACKLOG #140, DSV41_PLAN §76; STRATA_DSV41_EG_RING=0: off): the first engram layer's rows' half too runs in
    /// the layer before (eg_pre_kv), behind the graph's wait for the rows - which the helper then releases itself as Phase 1
    /// ends, while the host is still in that layer's CPU experts.
    bool eg_ring = false;
    void eg_help_arm(Stage& g);
    bool eg_help_wait_phase1(std::string& err);   ///< wait for Phase 1 (first engram layer's rows)
    bool eg_help_wait(std::string& err);          ///< ... done (all engram layers); also before the window buffer is written another way
    void eg_help_stop();
    std::vector<std::pair<void*, size_t>> rec_maps;   ///< the record files' read-only mappings
    bool dsv41_split_ok(int64_t K) const;          ///< a two-GPU split at K shares no compressed rows, list or candidates
    uint64_t dsv41_state_bytes(int64_t il) const;
    int64_t dsv41_score_rows() const { return opt.n_ctx + 1; }   ///< the indexer's score stride: ratio 1 sees every position
    uint64_t dsv4_state_bytes(int64_t il) const;    ///< a layer's decode state (the split's estimate, alloc_state_dsv4's sizes)
    int64_t dsv4_raw_rows() const;                  ///< the raw ring: the 128-position window plus the longest batch
    int dsv4_ring(int r) const { return (r == 128 ? 128 : 8) + kTmax; }   ///< a compressor's state ring (see alloc_state_dsv4)
    Dsv4Compressor dsv4_comp(int ratio, bool lid) const;
    Dsv4Rope rope_pc{};                             ///< the compressed layers' RoPE (YaRN)
    /// DeepSeek-V4's DSpark drafter (dspark.cpp): its blocks are L[base, base + n) (ratio-0 DeepSeek-V4 blocks on the last
    /// GPU), its experts in their own pinned RAM arena computed by the CPU pool
    struct Dspark {
        std::unique_ptr<strata::GgufModel> gm;
        int64_t base = 0, n = 0;
        int block = 0;                              ///< dflash.block_size: drafts per step at most
        std::vector<int64_t> tl;                    ///< target layers (n_layer: the trunk's output)
        DT fc, enc_norm, out_norm, hc_fn, hc_base, hc_scale;
        float *w1 = nullptr, *w2 = nullptr;         ///< the Markov head (F32 copies: [n_vocab][rank])
        int64_t rank = 0;
        kc::NativeFmt fmt;
        std::unique_ptr<strata::core::PinnedArena> arena;
        uint64_t blob = 0;                          ///< one expert's blob (rounded) in the arena
        int32_t mask = -1;
        void* dense = nullptr;                      ///< its dense weights on the last GPU
        std::map<std::string, DT> t;
        bool v41 = false;                           ///< DeepSeek-V4.1's drafter (dsv41.cpp): from the trunk's GGUF and pack
        bool ernie = false;                         ///< ERNIE-5.5's drafter (dspark.cpp): standalone ernie55_dspark GGUF
        bool has_conf = false;                      ///< confidence head present (v41 or ernie)
        DT conf;                                    ///< V4.1 / ERNIE: the confidence head, F32 [n_embd + rank] on the last GPU
        uint16_t *w1_bf16 = nullptr, *w2_bf16 = nullptr;   ///< opt-in BF16 copies of Markov embed/head (STRATA_DSV41_DSPARK_BF16_MARKOV=1)
        void* w1_host = nullptr;                           ///< opt-in STRATA_DSV41_DSPARK_W1_HOST=1: w1 in mapped RAM (w1 / w1_bf16 point there)
        uint8_t* w2_q4 = nullptr;                          ///< opt-in STRATA_DSV41_DSPARK_Q4_MARKOV=1: w2 as Q4_0
        Dspark();
        Dspark(const Dspark&) = delete;
        Dspark& operator=(const Dspark&) = delete;
        ~Dspark();   ///< frees w1_host (~Impl clears the stages first: no kernel still reads it); dspark.cpp
        /// opt-in STRATA_DSV41_DSPARK_VRAM_MIB=N (V4.1, the captured blocks graph): the most routed experts' blobs on the last
        /// GPU.  A block's routed pairs whose expert is resident run in the grouped GPU kernels, as the trunk's VRAM tier's
        /// hits do; the others in the CPU pool.  The host counts the routings (halved every 256 draft steps) and, between
        /// draft steps, gives up to two of the hottest experts not yet resident a free slot or a colder resident's.  Drafts
        /// only: the trunk verifies every draft.
        struct Vram {
            uint8_t* base = nullptr;            ///< slots x blob bytes
            int slots = 0;
            int32_t* d_res = nullptr;           ///< the device's table for hit_slots: [block * E + expert] -> slot, or -1
            std::vector<int32_t> res;           ///< the host's copy of it (as of the last upload queued)
            std::vector<int32_t> owner;         ///< slot -> block * E + expert, or -1
            std::vector<float> heat;            ///< routed pairs per expert
            int64_t steps = 0, hit_pairs = 0, miss_pairs = 0, uploads = 0, blocks = 0, blocks_gpu = 0;
        } vram;
    };
    std::unique_ptr<Dspark> dsp;
    bool load_dspark_v41(std::string& err);   ///< dsv41.cpp: the deepseek41 GGUF's dspark.* tensors, the pack's M<j>.bin
    bool load_dspark_ernie(std::string& err); ///< dspark.cpp: standalone ernie55_dspark GGUF (3 SWA-only HCA + latent MoE blocks)
    bool load_dspark(std::string& err);   ///< after bind_layers, before load_experts (its RAM comes first)
    void dspark_vram_profile_load(Dspark& d);   ///< STRATA_DSV41_DSPARK_VRAM_PROFILE=<path>: preload hottest DSpark experts
    void dspark_vram_profile_save();            ///< ... persist DSpark VRAM heat on shutdown
    /// DeepSeek-V4's NextN head from its own GGUF (dsv4_mtp.cpp; EngineOptions::draft_mtp): L[n_layer], a ratio-0 block on
    /// the last GPU; its routed experts in their own pinned RAM arena (the CPU pool); its embedding (the file mapping, host),
    /// head reduce, norm and head its own - mainline's draft model
    struct Dsv4Mtp {
        std::unique_ptr<strata::GgufModel> gm;
        DT eh_proj, enorm, hnorm, shead_norm, hc_base, hc_scale, output;
        float eps = 0.0f;                           ///< its RMS norms' eps (its file's attention.layer_norm_rms_epsilon)
        float* hc_fn = nullptr;                     ///< output_hc_fn as F32 [hc * n -> hc] (the head reduce's GEMV)
        const uint8_t* embd = nullptr;              ///< token_embd.weight in the file mapping
        int embd_type = -1;
        size_t embd_row = 0;
        std::unique_ptr<strata::core::PinnedArena> arena;   ///< STRATA_X_MTP_ARENA=1: its experts copied into pinned RAM
        uint64_t blob = 0;                          ///< one expert's blob (rounded) in the arena
        Stage::ExpertSrc src;                       ///< where the pool reads its experts (the arena, or the file mapping)
        uint8_t* vram = nullptr;                    ///< STRATA_X_MTP_VRAM=1: all of them on the last GPU (blob stride), the MoE there
        void* dense = nullptr;                      ///< its dense weights on the last GPU
        std::map<std::string, DT> t;
    };
    std::unique_ptr<Dsv4Mtp> dmtp;
    bool load_draft_mtp(std::string& err);   ///< after load_dspark, before load_experts
    /// MiMo's DFlash drafter (dflash.cpp; EngineOptions::dflash): five dense Qwen3-style blocks on the last GPU, each with
    /// K / V rings (FP16, row p % ring) of its sliding window plus the noise block; the trunk's head (byte-identical to the
    /// drafter's own: checked at load, else its own is uploaded) and the trunk's embedding table (ditto, but for the mask row)
    struct Dflash {
        std::unique_ptr<strata::GgufModel> gm;
        int64_t n = 0;                              ///< blocks
        int block = 0;                              ///< dflash.block_size: the noise block's positions (anchor + masks)
        int64_t H = 0, nkv = 0, hd = 0, n_rot = 0, n_ff = 0, window = 0;
        float rope_base = 10000.0f, eps = 1e-6f, v_scale = 0.0f;
        std::vector<int64_t> tl;                    ///< target layers (n_layer: the trunk's output)
        std::vector<int> tl_stage, tl_col;          ///< per target: the stage that captures it, its column in that stage's buffers
        DT fc, enc_norm, out_norm, output;          ///< output: its own head (only when the trunk's differs)
        struct Blk {
            DT attn_norm, wq, wk, wv, wo, q_norm, k_norm, sinks, ffn_norm, gate, up, down;
            uint16_t *kc = nullptr, *vc = nullptr;
        };
        std::vector<Blk> b;
        int64_t ring = 0;                           ///< K / V ring rows: the window, the noise block, a margin
        int cap = 0;                                ///< a prompt chunk's tail rows injected (>= the ring)
        int chunks = 8;                             ///< the noise block's attention key splits
        int32_t mask = -1;
        std::vector<float> mask_emb;                ///< the mask token's row (its token_embd, dequantized)
        const uint8_t* embd = nullptr;              ///< its own token_embd (the anchor's row when the trunk's table differs)
        int embd_type = -1;
        size_t embd_row = 0;
        bool own_embd = false;
        void* dense = nullptr;
        std::map<std::string, DT> t;
    };
    std::unique_ptr<Dflash> dfl;
    /// Hy4-flash's DFly2 drafter (hy4_dfly.cpp; EngineOptions::dfly - moex/tools/hy4/dfly_to_gguf.py's GGUF of the release's
    /// model.dfly_layers): five dense MLA layers on the last GPU, each over a trunk sparse layer's own KV cache and indexer cells
    /// (dfly_target_kv_layers / dfly_target_index_layer: 25, 29, 33, 37, 41), the trunk's head and embedding table
    struct Hy4Dfly {
        std::unique_ptr<strata::GgufModel> gm;
        int n = 0;                         ///< layers
        int block = 6;                     ///< the query block: the bonus token and block - 1 masks (vLLM: num_speculative_tokens + 1)
        int64_t H = 0, n_ff = 0;
        float eps = 1e-5f;
        int32_t mask = -1;
        int topk = 0;
        std::vector<int64_t> tkv, tidx;    ///< per draft layer: the trunk layer whose KV cache / whose cells it reads
        std::vector<int> slot;             ///< per trunk layer: its capture slot (-1: none)
        int n_slots = 0;
        DT f_enorm, f_hnorm, f_gate, f_eh, c_hnorm, c_enorm, c_gate, c_up, c_down, out_norm;
        struct Blk {
            DT attn_norm, q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b, sinks, gate, wo, post_norm, ffn_norm, ffn_gate, ffn_up, ffn_down;
        };
        std::vector<Blk> b;
        std::vector<float> mask_emb;       ///< the mask token's row of the trunk's table
        void* dense = nullptr;
        std::map<std::string, DT> t;
    };
    std::unique_ptr<Hy4Dfly> dfy;
    bool open_dfly(std::string& err);         ///< the GGUF's settings (before the split: its VRAM rides on the last GPU)
    bool load_dfly(std::string& err);         ///< Hy4 DFly2 weights & buffers (after alloc_state)
    /// Inkling 2 DSpark/DFlare drafter (inkling2_dspark.cpp; --draft-dspark FILE): 5 dense GQA layers (4 SWA + 1 global),
    /// per-layer softmax-weighted target fusion, and a sequential RNN Markov head over trunk's shared LM head
    struct Inkling2Dspark {
        std::unique_ptr<strata::GgufModel> gm;
        int64_t n = 0, H = 0, nkv = 0, hd = 0, n_ff = 0, window = 0, ring = 0, markov_rank = 0;
        int block = 8, chunks = 16;
        float rope_base = 1000000.0f, eps = 1e-6f;
        std::vector<int64_t> tl;
        std::vector<int> tl_stage, tl_col;
        std::vector<bool> is_swa;
        std::vector<float> mask_emb, tok_norm_h;
        void* dense = nullptr;
        std::map<std::string, DT> t;
        float* alpha_d = nullptr;
        DT out_norm, mk_dflare_norm, mk_w1, mk_rnn_proj, mk_rnn_bias, mk_hid_out, mk_hid_bias;
        struct Blk {
            bool is_swa = true;
            int64_t kv_rows = 0;
            DT dflare_norm, attn_norm, ffn_norm, wq, wk, wv, wo, q_norm, k_norm, wk_ctx, wv_ctx, k_norm_ctx, gate, up, down;
            uint16_t *kc = nullptr, *vc = nullptr;
        };
        std::vector<Blk> b;
        std::vector<VmmArr> gl_k_vmm, gl_v_vmm;
    };
    std::unique_ptr<Inkling2Dspark> ik_dsp;
    bool open_inkling2_dspark(std::string& err);
    bool load_inkling2_dspark(std::string& err);
    /// DFlash's cost-aware window (spec.cpp; EngineOptions::spec_policy): how many of the block's drafts a window verifies.
    /// The block's drafts arrive together with their probabilities; a window of n drafts commits E(n) = 1 + q_0 + q_0 q_1 + ...
    /// tokens in expectation (q_j: the measured acceptance of a draft at that depth and probability, its earlier ones accepted -
    /// decayed counts per (depth, probability) cell with the probability as the prior) and costs the measured verify round of
    /// n + 1 rows plus the draft step that follows (EMAs: this machine's, this context's) - n* = argmax E(n) / cost(n).  On this
    /// box a MiMo verify row past the first costs ~0.6 of a token (its experts mostly on the CPU): a draft must be likely to
    /// pay for its row, which a fixed probability gate cannot know.
    struct DflashGate {
        static constexpr int kP = 16, kD = 4;
        double ok[kD][kP] = {}, all[kD][kP] = {};
        double cost[kTmax + 1] = {}, cost_n[kTmax + 1] = {};
        double draft_ms = 0, draft_n = 0;
        double chain_step_ms = 0, chain_step_n = 0;   ///< a sequential drafter's chain step (MTP_COST_GATE / SPEC_PROB): its EMA
        double lam = 0.0, tok_ema = 0.0, ms_ema = 0.0;         ///< the long-run rate (tokens per ms): their EMAs' ratio
        int64_t windows = 0, explored = 0, hist[kTmax] = {};   ///< windows chosen, exploration windows, n* histogram
        bool robust = false;   ///< STRATA_DSV41_SPEC_OPT=1: online affine c(T) = a + b*(T-1) cost model
        bool concave = false;  ///< STRATA_SSD_GATE_CONCAVE=1: sub-linear (T-1)^0.8 verify cost model (the robust one's)
        bool miss_budget = false;   ///< STRATA_SSD_MISS_BUDGET=1: add rolling per-draft-row SSD miss wait to c_eff(T)
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;   ///< decayed sufficient stats for affine verify cost
        double aff_a = 0, aff_b = 0;                       ///< current affine cost estimate (ms)
        double ssd_base_ema = 0.0, ssd_base_obs = 0.0;     ///< rolling row-0 base SSD wait (ms)
        double ssd_per_row_ema = 0.0, ssd_obs = 0.0;       ///< rolling marginal SSD wait (ms) per extra draft row (T > 1)
        static int pbin(float p);
        void print() const;   ///< STRATA_X_DFLASH_GATE=1: what it has learned (after each request)
        double q(int depth, float p) const;
        double c(int T) const;
        double c_eff(int T) const;
        int choose(const float* p, int nmax, bool allow_explore = true);
        void observe(const float* p, int nd, int accepted);
        void observe_cost(int T, double verify_ms, double step_ms);
        void observe_ssd(int T, double ssd_wait_ms, int total_ssd_reads, int draft_only_ssd_reads);
        void observe_rate(int tokens, double round_ms);   ///< a drafting round: its committed tokens and its time
        void observe_chain_step(double ms) {
            chain_step_ms = chain_step_n > 0 ? chain_step_ms + 0.1 * (ms - chain_step_ms) : ms;
            chain_step_n += 1.0;
        }
    };
    /// Shared drafter expert requantization helpers (STRATA_DSV41_DRAFT_EXPS_QTYPE=q2_K|iq2_xxs|..., optional binary cache
    /// STRATA_DSV41_DRAFT_EXPS_CACHE=FILE so subsequent loads skip requantization; Mistral 5's: the STRATA_SSD_ names)
    static bool parse_draft_exps_qtype(int& gu_type, int& d_type, std::string& err,
                                       const char* env = "STRATA_DSV41_DRAFT_EXPS_QTYPE");   ///< (Mistral 5: STRATA_SSD_'s)
    static bool requant_expert_part(int src_type, const uint8_t* src, int dst_type, uint8_t* dst, int64_t rows, int64_t cols);
    static bool load_draft_exps_cache(const char* path, uint64_t src_hash, int64_t nb, int64_t E, int64_t n_embd, int64_t n_ff,
                                      int gu_type, int d_type, uint64_t blob, uint8_t* dst, uint64_t bytes);
    static void save_draft_exps_cache(const char* path, uint64_t src_hash, int64_t nb, int64_t E, int64_t n_embd, int64_t n_ff,
                                      int gu_type, int d_type, uint64_t blob, const uint8_t* src, uint64_t bytes);
    DflashGate dgate;
    bool open_dflash(std::string& err);      ///< before the split: its file, geometry and VRAM (choose_split counts it)
    bool load_dflash(std::string& err);      ///< after bind_layers, before load_experts: its weights, rings and buffers
    uint64_t dflash_vram = 0;                ///< its weights and buffers on the last GPU (choose_split)
    uint64_t dfly_vram = 0;                  ///< moex: Hy4-flash's DFly2 drafter's, ditto
    uint64_t ik_dsp_vram = 0;                ///< Inkling 2 DSpark drafter VRAM on the last GPU (choose_split)
    int64_t prompt_end = 0;                  ///< the running prompt() call's read end (DeepSeek-V4's NextN reads its last rows)
    /// The drafter over T rows the trunk just READ at pos0 (a prompt's windows): MTP's catch-up with its draft discarded, or
    /// DSpark's inject (no draft: only the last read is drafted from)
    bool drafter_read(int T, const int32_t* next_toks, int64_t pos0, std::string& err);
    int dsp_k(int64_t il) const;          ///< the feature slot of target layer il, or -1
    int lid_rows = 0;                               ///< the indexer's score stride: the most CSA rows a position sees, + 1
    DT out_hc_fn, out_hc_base, out_hc_scale;        ///< DeepSeek-V4's head: the hyper-connections' reduce
    int64_t choose_split(const std::vector<int>& devs);   ///< Strata's --layer-split auto for two GPUs
    bool load_dense(std::string& err);
    bool bind_layers(std::string& err);
    bool load_experts(std::string& err);
    bool alloc_state(std::string& err);
    bool alloc_state_mimo(std::string& err);
    bool init_cache(std::string& err);
    bool fill_slot(int32_t slot, int64_t il, int64_t e, std::string& err);
    void maintain_cache(int n_tokens = -1);
    /// DeepSeek-V4.1's OPT-IN ROUTE BIAS (STRATA_DSV41_ROUTE_BIAS=M, off by default: it changes the output): the decode's
    /// top-k selection score of an expert the SSD would have to read (in no VRAM slot, no RAM copy, no SSD cache slot) is
    /// lowered by M, so such an expert is chosen only when it leads the best resident alternative by more than M.  The
    /// weights stay the release's (the unbiased probs of the chosen experts).  The table is mapped memory the routing kernel
    /// reads; route_pen_update rewrites it between windows.
    float route_margin = 0.0f;
    float* route_pen = nullptr;   ///< [layer][expert], mapped
    std::vector<float> route_pen_shadow;   ///< host-RAM shadow so route_pen_update only writes changed mapped entries
    /// moex (DSV41_PLAN §33), opt-in STRATA_DSV41_PEN_DEVICE=1: each stage's copy of the table in VRAM, which its decode
    /// graph's first node pulls from the mapped table (the stage's rows; the host writes the table only between windows):
    /// the routing kernel read the mapped table over PCIe, 384 floats in 12 dependent loads - 18 us of a decode layer, 13 from
    /// VRAM - and reads the same values here.  (A copy-engine refresh queued behind the tier's swap copies and held the next
    /// window up.)  [stage] (null: the mapped table)
    std::vector<float*> route_pen_dev;
    bool route_bias_init(std::string& err);
    void route_pen_update();
    void route_pen_update_range(int64_t l0, int64_t l1);
    /// Layer il's penalties; none for a draft head's block (il >= n_layer): the tables hold the trunk's layers
    const float* route_pen_for(int64_t il) const { return route_pen && il < hp.n_layer ? route_pen + il * hp.n_expert : nullptr; }
    /// ... a decode graph's: the stage's VRAM copy where there is one
    const float* route_pen_win(int64_t il) const {
        if (!route_pen || il >= hp.n_layer) return nullptr;
        if (!route_pen_dev.empty() && il < (int64_t) ldev.size() && route_pen_dev[(size_t) ldev[(size_t) il]])
            return route_pen_dev[(size_t) ldev[(size_t) il]] + il * hp.n_expert;
        return route_pen + il * hp.n_expert;
    }
    /// ... and in the prompt path too (STRATA_DSV41_ROUTE_BIAS_PROMPT=1, with STRATA_DSV41_ROUTE_BIAS=M set; off by default):
    /// the prompt's routing is biased away from the SSD the same way, so a chunk reads fewer records (it changes how the
    /// prompt is read, not only the decode)
    bool route_bias_prompt = false;
    /// moex (opt-in STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN=M): the prompt's own margin while a prompt is read
    /// (pen_prompt), the decode's route_margin otherwise; 0: the decode's for both, as before
    float prompt_margin = 0.0f;
    const float* prompt_pen_for(int64_t il) const { return route_bias_prompt ? route_pen_for(il) : nullptr; }
    /// A prompt is being read (PromptRead: run_request up to its decode, Engine::generate, Engine::prefill): without
    /// STRATA_DSV41_ROUTE_BIAS_PROMPT the table holds zeros, so the prompt tokens a short read or a tail sends through decode
    /// windows route as the release does - the bias is the decode's alone (the audit of 2026-10-19 found those tokens' K/V
    /// written from biased routing, 54% of a 174K-token context); with it, the prompt's margin (prompt_margin) or the decode's
    bool pen_prompt = false;
    /// moex: a prompt being read (run_request, Engine::generate, Engine::prefill) - pen_prompt set (the route-bias table the
    /// prompt's) and the cache trace's phase 1 - until done() or the scope's end.  Then the decode's: table_now (Engine::prefill,
    /// whose caller's next window is a decode's) puts the decode's table back at once; otherwise the table keeps the prompt's
    /// through the first decode window (it carries the last prompt token) and that window's update puts the decode's back
    struct PromptRead {
        Impl& m;
        const bool table_now;
        bool on = true;
        PromptRead(Impl& mm, bool now) : m(mm), table_now(now) {
            m.pen_prompt = true;
            m.route_pen_update();
            m.read_phase.store(1, std::memory_order_relaxed);
        }
        void done() {
            if (!on) return;
            on = false;
            m.pen_prompt = false;
            if (table_now) m.route_pen_update();
            m.read_phase.store(2, std::memory_order_relaxed);
        }
        ~PromptRead() { done(); }
        PromptRead(const PromptRead&) = delete;
        PromptRead& operator=(const PromptRead&) = delete;
    };
    /// moex: STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN's margin where it applies (STRATA_DSV41_ROUTE_BIAS above 0 and
    /// STRATA_DSV41_ROUTE_BIAS_PROMPT=1), else 0 - route_bias_init's prompt_margin and the strong-need learner's margin
    static float prompt_margin_env() {
        const char* rb = ssd_policy::ssd_env("ROUTE_BIAS");
        const char* bp = ssd_policy::ssd_env("ROUTE_BIAS_PROMPT");
        const char* pm = ssd_policy::ssd_env("ROUTE_BIAS_PROMPT_MARGIN");
        return rb && std::atof(rb) > 0.0 && bp && bp[0] == '1' && pm && std::atof(pm) > 0.0 ? (float) std::atof(pm) : 0.0f;
    }
    // the adaptive tier's copies in flight (engine.cpp swap_round / finalize_swaps)
    struct PendingSwap {
        int32_t slot, key;              ///< the slot and the expert coming in
        int di;
        cudaEvent_t ev;
        int32_t key_out = -1;           ///< phase 0: the victim being copied out to its exchange blob first
        int64_t xb = -1;                ///< that exchange blob
        uint64_t xb_cap = 0;
        int phase = 1;                  ///< 0: the victim's copy out is in flight; 1: the incoming copy is
        int64_t ret = -1;               ///< the incoming expert's RAM blob, returned to the pool once it is in VRAM
        uint64_t ret_cap = 0;
        int cslot = -1;                 ///< DeepSeek-V4.1: the SSD cache slot the incoming copy reads (held until it lands)
        int vq = -1;                    ///< moex (#143): its check queued behind the incoming copy (a vq_* area), or -1
        int vslot = -1;                 ///< moex (§44, STRATA_DSV41_SWAP_CACHE): phase 0's victim copied into this cache slot
        uint64_t khash_seq = 0;         ///< opt-in STRATA_SSD_ASYNC_KHASH=1: async record_hashes job sequence, or 0
    };
    struct KhashJob {
        uint64_t seq = 0;
        int32_t key = -1;
        const uint8_t* rec = nullptr;
        const Layer* lay = nullptr;
    };
    std::mutex khash_mu;
    std::condition_variable khash_cv, khash_done_cv;
    std::deque<KhashJob> khash_q;
    std::thread khash_thr;
    uint64_t khash_next_seq = 0, khash_done_seq = 0;
    bool khash_stopping = false;
    uint64_t khash_submit(int32_t key, const uint8_t* rec, const Layer* lay);
    void khash_wait(uint64_t seq);
    void khash_stop();
    /// moex (STRATA_DSV41_KHASH_CACHE: a folder, 0 = off; unset: $STRATA_X_DATA/khash): earlier runs' record hashes (khash's)
    /// in a file named by the record files' identity (each file's device, inode, size and time, and the layout) - a record's
    /// first fill takes its hashes from there instead of hashing its ~14 MB, and khash_ok turns 1 where it did without the
    /// file, so every choice keyed on it stays. The load pass's own hashes check the file (a difference drops it); a slot
    /// check that fails on hashes from it drops it too, and that record is hashed again at its next fill
    static constexpr uint64_t kKhashFromFile = ~uint64_t(0);   ///< a PendingSwap's khash_seq: its hashes from the file
    std::vector<uint64_t> khash_cached;
    std::vector<char> khash_cached_ok, khash_from_file;
    std::string khash_cache_path;
    uint64_t khash_cache_id = 0;
    size_t khash_cache_unsaved = 0, khash_cache_hits = 0, khash_cache_loaded = 0;
    bool khash_cache_dropped = false;
    std::thread khash_save_thr;
    void khash_cache_open();               ///< init_cache, once the hashes' arrays are sized
    void khash_cache_check_load_pass();    ///< init_cache's end: the load pass's hashes against the file's
    void khash_cache_save(bool wait);      ///< every hash known now (khash_ok's, else the file's) to the file
    bool khash_from_cache(int64_t key);    ///< key's hashes into khash from the file's, when it has them
    void khash_cache_drop(const char* why);
    std::vector<PendingSwap> pending;
    std::vector<char> slot_pending;     ///< [slot]: a swap's copy is in flight into it
    std::vector<char> key_pending;      ///< [layer * n_expert + e]: that expert is being copied in
    int64_t windows_seen = 0;
    void finalize_swaps(bool wait);
    void swap_round();
    bool upkeep_pool_free = false;   ///< moex: inside maintain_cache (the CPU pool idle, this thread's) - BOUNCE_PAR's gate
    std::vector<char> upkeep_ordered;   ///< moex: a stage's copy stream already ordered after its compute stream this upkeep
    void copy_order_stale(const Stage& g) {   ///< moex: work queued on g's compute stream: order its copy stream again
        if ((size_t) g.di < upkeep_ordered.size()) upkeep_ordered[(size_t) g.di] = 0;
    }
    void order_copy_stream(Stage& g);
    /// moex: every stage's order taken before the DSpark draft that overlaps the upkeep is queued: the slot copies wait for the
    /// window's kernels, not for the drafter's head and Markov chain behind them (neither reads a slot).  order_copy_stream then
    /// takes no other until work that does touch the slots is queued there (copy_order_stale)
    void order_before_draft();
    bool upkeep_pre_ordered = false;
    // serving: the live sequence, the checkpoints, the sampler's buffers
    std::vector<int32_t> live;                       ///< the tokens whose state the engine holds
    std::vector<ImageKey> live_imgs;                 ///< moex: the images inside `live`
    bool live_valid = true;                          ///< false after an error: the next request starts from zero
    /// moex vision: the running request's images (GENI), sorted by start; empty outside run_request.  The rows are the
    /// caller's (serve.cpp keeps them until the request ends).
    std::vector<ImageSpan> img;
    bool first_top_pending = false;                  ///< STRATA_X_FIRST_TOP: the request's first sample is still to come
    void first_top_probe(const float* row, int64_t counter_pos);   ///< session.cpp
    bool first_top_wants() const;                    ///< ... whether the probe will read the next sampled row's logits
    /// The encoder row for position `pos`, or nullptr (no image there).
    const float* image_row(int64_t pos) const {
        if (img.empty() || pos < 0) return nullptr;
        auto it = std::upper_bound(img.begin(), img.end(), pos, [](int64_t p, const ImageSpan& s) { return p < s.start; });
        if (it == img.begin()) return nullptr;
        --it;
        return pos < it->start + it->n ? it->rows + (size_t) (pos - it->start) * (size_t) hp.n_embd : nullptr;
    }
    std::vector<std::unique_ptr<Checkpoint>> checks;
    std::vector<int32_t> turn_tokens;
    int ck_keep = 6;
    int64_t ck_every = 16384, ck_root = 2048;
    int ck_deep = 4;                    ///< moex: deep checkpoints kept (0: every ck_every fresh tokens, in the LRU, as before)
    uint64_t ck_clock = 0;
    PromptCtl* pctl = nullptr;
    /// moex (DSV41_BACKLOG #78), STRATA_DSV41_STOP_LAYERS=1 (prompt.cpp names the families; two or more stages), and any
    /// layer-major call of theirs: a stop is looked for between
    /// a chunk's layers too, not only between chunks - each stage keeps its running state as it was at the start of the
    /// chunks the last stage has not finished, and after a stop every stage is put back to where the last stage got
    bool stop_layers = false;
    /// moex (DSV41_BACKLOG #76): Impl::snapshot reads stage snap_src_si's state from this device copy (a layer-major window's
    /// state at a chunk end, put together layer by layer) instead of its live buffers
    const uint8_t* snap_src = nullptr;
    int snap_src_si = -1;
    /// a stop asked (the serving layer's hook, or the progress hook's earlier answer): any stage's thread may ask
    bool stop_asked() const { return pctl && (pctl->stopped.load(std::memory_order_acquire) || (pctl->stop && pctl->stop())); }
    /// DeepSeek-V4.1's BOUNDED REPLAY (DSV41_PLAN §1, §5 E; Xolotl's ds41_generate.cpp): the layers after the last KV source
    /// keep no state but their 128-row raw rings and read that source's compressed rows and index keys, so a prompt runs
    /// them over the 128 x (layers from the source on) rows before each place a later read starts from - the prompt's end
    /// and each checkpoint cut - and their rings there are what the full pass leaves.  replay_layer: the first such layer
    /// (-1: off - V4, STRATA_DSV41_REPLAY=0, or a split that puts it on any stage but the last); replay_tail its rows.
    int64_t replay_layer = -1, replay_tail = 0;
    std::vector<int64_t> replay_ends;   ///< this prompt call's read-start positions (its end, its cuts), ascending
    void replay_init();
    int32_t* samp_hist = nullptr;                    ///< device: the penalty history (last stage)
    int32_t* samp_out = nullptr;                     ///< device: the sampled ids
    int32_t* h_hist = nullptr;                       ///< pinned
    int samp_hist_cap = 4096;
    // moex (DSV41_PLAN §57): the parked conversations (park.cpp; opt.conv_cache_mib > 0, DeepSeek-V4 / V4.1, Inkling 2)
    std::vector<std::unique_ptr<Parked>> parked;
    uint64_t park_clock = 0;
    int64_t park_evictions = 0;
    int64_t live_turn_pos = 0;                       ///< where the live conversation's last prompt's final turn began
    bool park_on() const {
        return opt.conv_cache_mib > 0 && (hp.arch == Arch::dsv4 || hp.arch == Arch::inkling2 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5);
    }
    void park_note_turn(const std::vector<int32_t>& prompt);   ///< live_turn_pos from a request's prompt
    /// A parked conversation this prompt continues 1,024+ tokens further than `cur` (what the live state and the checkpoints
    /// give): the live one parked by the leave rule, that one put back.  true: restored (the caller finds its reuse again).
    bool park_try(const std::vector<int32_t>& prompt, const std::vector<ImageKey>& keys, int64_t n, int64_t cur);
    /// The live conversation parked when this prompt leaves it (park::worth_parking); `keep`: a record not to evict.
    void park_leaving(const std::vector<int32_t>& prompt, const std::vector<ImageKey>& keys, const Parked* keep = nullptr);
    bool park_live(const std::vector<int32_t>& prompt, const std::vector<ImageKey>& keys, const Parked* keep);
    void unpark(size_t i);
    uint64_t parked_bytes() const;
    // moex (DSV41_BACKLOG #53, the restart half; park_disk.cpp, opt.conv_dir): conversations saved by an earlier engine
    struct DiskCk {
        int64_t len = 0;
        uint64_t h[2] = {0, 0};             ///< the hashes of its tokens (tok_hashes)
        std::vector<ImageKey> imgs;
        bool root = false, deep = false;
        std::vector<uint64_t> bytes;        ///< per stage
    };
    struct DiskRec {
        std::string path;
        int64_t len = 0, turn_pos = 0;
        uint64_t h[2] = {0, 0};
        std::vector<ImageKey> imgs;
        std::vector<uint64_t> row_bytes, snap_bytes;   ///< per stage
        std::vector<DiskCk> checks;         ///< its checkpoints, all prefixes of its tokens, ascending
        uint64_t data_off = 0, data_bytes = 0, file_bytes = 0;
        int64_t mtime = 0;
        bool used = false;                  ///< put back in this run: its file is superseded at the next save
    };
    std::vector<DiskRec> disk;
    bool disk_indexed = false;
    void disk_index();
    /// A saved conversation this prompt continues 1,024+ tokens further than `cur` and than the parked ones: read into
    /// `parked`, for park_try to put back.
    void disk_offer(const std::vector<int32_t>& prompt, const std::vector<ImageKey>& keys, int64_t n, int64_t cur);
    bool disk_save(std::string& err);
    void snapshot(Checkpoint& c, int stage);         ///< one stage's running state into c.blob[stage]
    void restore(const Checkpoint& c);
    void reset_state();                              ///< zero the recurrent state and the rings (the positional caches are rewritten)
    int32_t sample_last(const SamplingParams& sp, int64_t counter_pos, const int32_t* hist, int hist_n, std::string& err);
    /// Every row of the last window (T rows): the token after each, by arg-max (greedy, no penalties) or Strata's sampler -
    /// Philox keyed by the position of the row's fed token (counter_pos + t), the penalty history row t = the tail, then
    /// win[0..t] (kn::penalty_rows).  `hist` ends with win[0].
    bool sample_rows(const SamplingParams& sp, int64_t counter_pos, const int32_t* win, int T, const int32_t* hist, int hist_n,
                     int32_t* out, std::string& err, const int32_t* spec_q = nullptr, int spec_nq = -1);
    /// THE DECODE LOOP (spec.cpp): Strata's serial window loop.  The drafter's chain (a token and its probability per step),
    /// gated by spec-min-p, makes the window [x, drafts...]; the trunk verifies it in one pass; the longest prefix of drafts
    /// the trunk's own samples agree with is accepted, plus the trunk's token after it; the KDA state rolls back to the last
    /// kept row and the drafter catches up over the kept rows (its last row is the next window's first draft).
    struct SpecRun {
        const SamplingParams* sp = nullptr;
        const std::vector<int32_t>* eos = nullptr;
        int max_new = 0;
        int64_t pos = 0;                       ///< the position of x
        int32_t x = 0;                         ///< the token fed first (the last prompt token)
        std::vector<int32_t>* hist = nullptr;  ///< the penalty history's tail, ending with x; extended with every emitted token
        std::function<bool(int32_t)> token;    ///< an emitted token; false: stop (the request is cancelled)
        std::function<bool()> stop;            ///< polled between windows
        bool plain = false;                    ///< no drafting (a request or a test asks for the plain loop)
        const int32_t* ctx = nullptr;          ///< the whole prompt (the suffix drafter's history), ctx_n tokens
        int64_t ctx_n = 0;
        // out
        int64_t produced = 0, offered = 0, accepted = 0, windows = 0;
        int64_t offered_at[kTmax] = {0}, accepted_at[kTmax] = {0};   ///< per draft depth (MiMo: per MTP block)
        bool eos_hit = false, cancelled = false;
        bool nonfinite = false;                ///< #879: a window's logits held a NaN or an infinity (its tokens dropped)
        double draft_ms = 0;
        int64_t lookup_windows = 0, lookup_accepted = 0;   ///< prompt lookup: windows it supplied, their drafts kept
    };
    bool spec_decode(SpecRun& r, std::string& err);
    // Strata's prompt lookup (EngineOptions::suffix_draft): the drafter over the request's context and the policy that
    // learns, over the whole process, which window pays (strata/spec/suffix_drafter.hpp, draft_policy.hpp)
    std::unique_ptr<strata::spec::SuffixDrafter> sfx;
    std::unique_ptr<strata::spec::DraftPolicy> policy;
    int lookup_S = 0;                   ///< the longest lookup window (0: no lookup)
    bool run_window(const int32_t* tokens, int T, int64_t pos0, bool keep, std::string& err, bool defer_upkeep = false);   ///< forward + the tier's upkeep
    bool finish_spec_window(int accepted_rows, bool run_upkeep, std::string& err);
    void rollback_to(int n_keep);
    // Pipelined two-GPU speculative verification (opt-in STRATA_SSD_SPEC_PIPE=1 / STRATA_X_SPEC_PIPE=1)
    std::mutex pipe_spec_mu;
    std::mutex pipe_cpu_mu;
    std::thread pipe_worker;
    std::mutex pipe_w_mu;
    std::condition_variable pipe_w_cv;
    std::function<void()> pipe_w_fn;
    bool pipe_w_busy = false;
    bool pipe_w_stop = false;
    bool pipe_active = false;
    bool pipe_alloc_failed = false;
    void pipe_worker_start();
    void pipe_worker_stop();
    void pipe_worker_run(std::function<void()> fn);
    void pipe_worker_wait();
    struct PipeResult {
        int accepted = 0;
        int T0 = 0;
        bool ran_b = false;
        bool nonfinite = false;
    };
    bool spec_pipe_eligible(int T, int64_t pos0, bool keep) const;
    bool spec_pipe_prepare(Stage& g0, Stage& g1, bool keep, std::string& err);
    bool spec_pipe_verify(const SamplingParams& sp, const int32_t* win, int T, int64_t pos0, bool keep,
                          const std::vector<int32_t>& hist, const std::vector<int32_t>& eos, int64_t produced,
                          int64_t max_new, int32_t* y_out, PipeResult& out, std::string& err);
    void warm_decode();                                                                          ///< capture the graphs at load
    std::atomic<bool> res_dirty{true};  ///< the residency table changed since the stages' device copies were made
    bool graphs_on = true;              ///< decode windows through captured graphs (STRATA_X_NO_GRAPHS=1 / --no-graphs: eager)
    /// moex (CAND_KEYS, SEL_LIST): a self-check found a replacement kernel's rows differ - the trunk's captured decode graphs
    /// hold it, so its windows run eagerly from then on, with the kernels it replaced (forward, spec_pipe_eligible)
    std::atomic<bool> dsv41_fast_off{false};
    void sync_residency();
    void push_static_res();             ///< the NextN layer's slice of the device table, once (its experts are pinned)
    bool forward_graph(const int32_t* toks, int T, int64_t pos0, bool keep, std::string& err);
    bool handoff(Stage& from, Stage& to, int T);
    bool forward(const int32_t* toks, int T, int64_t pos0, bool keep, std::string& err);
    /// Strata's prompt path over toks[0, n) at positions pos0..; `n_avail` (>= n) tokens are readable at `toks`, so
    /// with MTP the NextN block's caches are filled for every position whose next token is among them.
    bool prompt(const int32_t* toks, int n, int64_t pos0, int n_avail, std::string& err);   ///< prompt.cpp
    int choose_chunk(int n, int cap = 0) const;   ///< prompt.cpp; cap: the largest chunk to consider (0: the auto / opt cap)
};

/// Opt-in (STRATA_ERNIE_FUSE=1): ERNIE-5.5 kernel fusions (VHA + RoPE / gate, the HCA compressor's one-token step, the
/// attention gate in wo_a's FP8 kernel or its permute, mhc_post + the next half's RMS, gemv_pair_w pairs).  Not FUSE=0's bits:
/// the RMS's sum runs in another order (and, under STRATA_X_FP8_MMA=4, the pairs' kernel too).
inline bool ernie_fuse_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_ERNIE_FUSE");
        return e && e[0] == '1';
    }();
    return on;
}

/// True when a dense tensor's projection reads Q8_1 activations (quantized) rather than F32 rows (F32 / BF16=30 / FP8).
inline bool dt_needs_q(const DT& w) { return w.d && !(w.type == 30 || w.type == kDtFP8 || w.type == 0); }

}  // namespace strata::x
