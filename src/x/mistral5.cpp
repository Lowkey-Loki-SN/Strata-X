// src/x/mistral5.cpp - Mistral 5 (NemoChonk Nano & Flash, GGUF arch "mistral5") in strata-x.
//
// Architecture (mistral/Mistral5-NemoChonk-Preview, Apache-2.0):
//   * 3-stream Wide Residual connections (hc = 3, max_forget = 0.1) + WideResidualReadout -> output_norm -> output.weight.
//   * Hybrid blocks (Nano: 40 trunk + 1 NextN MTP; parameterized for Flash too):
//     - Gated DeltaProduct (GDP, head_kv[il] == 0): 24 heads, Dk = 128, Dv = 64, conv_kernel = 4, num_householder = 3,
//       stacked causal depthwise conv1d + SiLU on [q|k|v], L2-normed Q (1/sqrt(128)) and K, softplus decay before
//       Householder step 0, Mamba-2 gated RMSNorm (norm_before_gate=False, silu) -> wo.
//     - NoPE Sparse MQA + FP8 DSA Lightning Indexer (head_kv[il] != 0): 16 Q heads, 1 KV head, hd = 256, scale 1/16,
//       4x128 FP8 E4M3 UE8M0 indexer (top-2048 causal selection), FP8 or FP16 KV cache.
//     - FFN per block (m5_ffn_type[il]): 0 = none, 1 = dense clamped ReLU^2 FFN (2 matrices w1/w2), 2 = Shortcut Latent
//       MXFP4 MoE (pre-mixer wide-residual shortcut input -> router & routed_down -> 512 non-gated MXFP4 experts top-10
//       -> routed_expert_norm -> routed_up + post-mixer clamped ReLU^2 shared expert).
//   * Built-in 3-token MTP (blk.n_layer): single-stream residual, Sparse MQA + Shortcut Latent MoE -> shared output.weight.
#include "strata/kernels/native_mmvq.hpp"
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/x/mistral5_kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::x {

namespace {

constexpr int kM5ScoreBlock = 32;   ///< rows scored per DSA indexer launch on prompt path (bounds score buffer at 1M ctx)

bool m5_kv_grow_env(int64_t n_ctx) {
    if (n_ctx <= 16384) return false;
    if (const char* e = ssd_policy::ssd_env("KV_GROW"); e && e[0] == '0') return false;
    if (const char* e = std::getenv("STRATA_M5_KV_GROW"); e && e[0] == '0') return false;
    return true;
}

int m5_default_chunks(int64_t topk) {
    if (const char* e = std::getenv("STRATA_M5_ATTN_CHUNKS"); e && *e)
        return std::clamp(std::atoi(e), 1, 64);
    if (topk >= 1024) return 16;
    if (topk >= 256) return 8;
    return 1;
}

}  // namespace

// ------------------------------------------------------------------ hparams

bool Engine::Impl::load_hparams_mistral5(std::string& err) {
    const strata::GgufFile& m = gm->meta();
    const std::string pre = "mistral5.";
    auto get = [&](const std::string& k) { return m.get(pre + k); };
    auto u = [&](const char* k, int64_t& dst, bool required = true) -> bool {
        const strata::MetaValue* v = get(k);
        if (!v || !v->is_num()) {
            if (required) return fail(err, "missing " + pre + k);
            return true;
        }
        dst = (int64_t) v->num();
        return true;
    };
    auto f = [&](const char* k, float& dst, float def, bool required = false) -> bool {
        const strata::MetaValue* v = get(k);
        if (!v) {
            if (required) return fail(err, "missing " + pre + k);
            dst = def;
            return true;
        }
        dst = (float) v->num();
        return true;
    };
    auto b = [&](const char* k, bool& dst, bool def) {
        if (const strata::MetaValue* v = get(k)) dst = v->u != 0;
        else dst = def;
    };
    auto per_layer_i = [&](const char* k, std::vector<int64_t>& dst, bool required) -> bool {
        const strata::MetaValue* v = get(k);
        if (!v) return !required || fail(err, "missing " + pre + k);
        if (v->type != strata::MetaType::ARRAY) {
            dst.assign((size_t) hp.n_layer_all, (int64_t) v->num());
            return true;
        }
        if ((int64_t) v->count < hp.n_layer_all) return fail(err, pre + k + " shorter than block_count");
        const std::vector<int64_t> all = m.ints(*v);
        if ((int64_t) all.size() < hp.n_layer_all) return fail(err, pre + k + ": failed reading integer array");
        dst.assign(all.begin(), all.begin() + hp.n_layer_all);
        return true;
    };

    Hparams& h = hp;
    h.arch = Arch::mistral5;
    int64_t nextn = 0, n_shared = 1;
    if (!u("embedding_length", h.n_embd) || !u("block_count", h.n_layer_all) ||
        !u("feed_forward_length", h.n_ff) || !u("attention.head_count", h.n_head) ||
        !u("attention.key_length", h.hd_k) || !u("attention.value_length", h.hd_v) ||
        !u("attention.indexer.head_count", h.idx_heads) || !u("attention.indexer.key_length", h.idx_dim) ||
        !u("attention.indexer.top_k", h.idx_topk) ||
        !u("gdp.head_count", h.gdp_heads) || !u("gdp.key_length", h.gdp_dk) ||
        !u("gdp.value_length", h.gdp_dv) || !u("gdp.conv_kernel", h.d_conv) ||
        !u("gdp.num_householder", h.gdp_hh) || !u("wide_residual.count", h.hc) ||
        !u("expert_count", h.n_expert) || !u("expert_used_count", h.n_used) ||
        !u("expert_feed_forward_length", h.n_ff_exp) || !u("expert_latent_length", h.n_ex))
        return false;

    u("nextn_predict_layers", nextn, false);
    u("nextn_depth", h.m5_mtp_depth, false);
    u("expert_shared_count", n_shared, false);
    h.n_ff_shexp = h.n_ff_exp * std::max<int64_t>(1, n_shared);
    if (!u("vocab_size", h.n_vocab, false) || h.n_vocab <= 0) {
        size_t sh = 0;
        const strata::TensorInfo* te = gm->find("token_embd.weight", &sh);
        if (!te || te->shape.size() < 2) return fail(err, "mistral5: missing vocab_size and token_embd.weight");
        h.n_vocab = (int64_t) te->shape[1];
    }

    h.n_layer = h.n_layer_all - nextn;
    h.shexp = n_shared > 0;
    if (h.n_layer <= 0 || nextn < 0 || nextn > 1)
        return fail(err, "mistral5: unsupported block_count / nextn_predict_layers");
    if (nextn == 0 && mtp_on)   // (the drafter is the file's MTP block: the layer past the trunk, its tensors and flags)
        return fail(err, "mistral5: --spec needs the file's MTP block, and this file has none (nextn_predict_layers 0): "
                         "run it without --spec");

    if (!f("attention.layer_norm_rms_epsilon", h.rms_eps, 1e-5f, true) ||
        !f("attention.indexer.norm_eps", h.ln_eps, 1e-6f, false) ||
        !f("wide_residual.max_forget", h.m5_max_forget, 0.1f, false) ||
        !f("expert_weights_scale", h.ew_scale, 3.16f, false) ||
        !f("relu2_clamp_scale", h.m5_relu2_clamp, 16.0f, false) ||
        !f("gdp.decay_lower_bound", h.m5_gdp_decay_lb, 0.0f, false))
        return false;

    b("router_bias_on_logits", h.m5_bias_on_logits, false);
    b("attention.indexer.fp8", h.m5_fp8_indexer, true);
    b("attention.fp8_kv_cache", h.m5_fp8_kv, true);
    b("mtp.shortcut_moe", h.m5_mtp_shortcut, false);
    b("mtp.fp8_indexer", h.m5_mtp_fp8_indexer, h.m5_fp8_indexer);
    b("mtp.fp8_kv_cache", h.m5_mtp_fp8_kv, false);
    b("dense_mxfp8", h.m5_dense_mxfp8, false);
    b("idx_q_fp8", h.m5_idx_q_fp8, true);

    // Optional runtime override for FP16 KV / indexer A/B verification
    if (const char* e = std::getenv("STRATA_M5_FP8_KV"); e && *e) {
        h.m5_fp8_kv = (e[0] != '0');
        h.m5_mtp_fp8_kv = (e[0] != '0');
    }
    if (const char* e = std::getenv("STRATA_M5_FP8_IDX"); e && *e) {
        h.m5_fp8_indexer = (e[0] != '0');
        h.m5_mtp_fp8_indexer = (e[0] != '0');
    }

    h.ew_norm = true;
    if (const strata::MetaValue* v = m.get("tokenizer.ggml.eos_token_id")) h.eos_id = (int64_t) v->num();
    if (!per_layer_i("attention.head_count_kv", h.head_kv, true)) return false;

    std::vector<int64_t> ffn_i64;
    if (!per_layer_i("ffn_layer_types", ffn_i64, true)) return false;
    h.m5_ffn_type.resize((size_t) h.n_layer_all);
    h.moe_l.assign((size_t) h.n_layer_all, 0);
    h.n_dense = h.n_layer;
    for (int64_t il = 0; il < h.n_layer_all; ++il) {
        const int ft = (int) ffn_i64[(size_t) il];
        if (ft < 0 || ft > 2) return fail(err, "mistral5: invalid ffn_layer_types entry");
        h.m5_ffn_type[(size_t) il] = ft;
        h.moe_l[(size_t) il] = (ft == 2) ? 1 : 0;
        if (il < h.n_layer && ft == 2 && h.n_dense == h.n_layer) h.n_dense = il;
    }
    h.clamp_exp.assign((size_t) h.n_layer_all, 0.0f);
    h.clamp_sh.assign((size_t) h.n_layer_all, 0.0f);

    if (!per_layer_i("expert_feed_forward_lengths", h.m5_ff_exp_l, false)) return false;
    if (!h.m5_ff_exp_l.empty()) {
        for (int64_t il = 0; il < h.n_layer_all; ++il) {
            if (!h.is_moe(il)) continue;
            const int64_t ff = h.ff_exp(il);
            if (ff <= 0 || ff % 32 != 0)
                return fail(err, "mistral5: expert_feed_forward_lengths[" + std::to_string(il) + "] must be a positive multiple of 32");
            h.n_ff_exp = std::max(h.n_ff_exp, ff);
        }
    }

    // Kernel geometry checks
    if (h.gdp_dk != 128 || h.gdp_hh < 1 || h.gdp_hh > 4 || h.d_conv < 1 || h.d_conv > 8)
        return fail(err, "mistral5: unsupported GDP geometry (expected dk=128, 1<=hh<=4, 1<=conv<=8)");
    if (h.hd_k != 256 || h.hd_v != 256)
        return fail(err, "mistral5: expected Sparse MQA head_dim == 256");
    if (h.idx_dim != 128 || h.idx_heads < 1 || h.idx_heads > 16)
        return fail(err, "mistral5: expected DSA indexer key_length == 128 and 1 <= heads <= 16");
    if (h.hc < 1 || h.hc > 8)
        return fail(err, "mistral5: expected 1 <= wide_residual.count <= 8");
    if (h.n_expert > 1024 || h.n_used > 32)
        return fail(err, "mistral5: expected expert_count <= 1024 and expert_used_count <= 32");
    return true;
}

// ------------------------------------------------------------------ tensor binding

bool Engine::Impl::bind_layers_mistral5(std::string& err) {
    // the one-column / multi-column BF16 and F32 GEMVs with their rows preloaded, as Hy4-flash, Inkling 2 and ERNIE-5.5 run them
    // (the same bits; STRATA_DSV41_PRELOAD=0 turns them off): the GDP projections, latents, routers and the BF16 head, most of
    // a token's bytes, which the one-value-a-thread loop reads far below the cards' bandwidth
    gemv_bf16_w_preload_default(true);
    gemv_bf16_w_wide_default(true);
    gemv_f32_w_preload_default(true);
    gemv_bf16_warp_short_default(true);   // (moex: its latent up-projection and GDP output rows, 768 / 1,536 values: one warp a row)
#if !defined(STRATA_HIP_GFX906)
    // its FP8 matrices' blocks mostly hold an exact zero (an exponent-0 code).  (Not in a HIP build: the inline decode
    // keeps an exponent-0 code as an FP32 denormal until it is scaled, which a build that flushes denormals would lose -
    // the out-of-line decode there; STRATA_X_FP8_INLINE=1 still asks for it)
    gemv_fp8_marked_inline_default(true);
#endif
    strata::kernels::native_mmvq_grouped_pack_default(true);   // its latent experts' 768-input rows: two rows a block
    strata::kernels::native_mmvq_grouped_short_default(true);   // ... which are below one full iteration of MXFP4 blocks
    auto get = [&](const std::string& name, DT& d, bool required) -> bool {
        auto it = t.find(name);
        if (it == t.end()) {
            if (required) return fail(err, "mistral5: missing tensor " + name);
            return true;
        }
        d = it->second;
        return true;
    };
    auto proj_ok = [&](const DT& d, const std::string& name) -> bool {
        if (d.type == 0 || d.type == GGML_TYPE_BF16 || d.type == kDtFP8) return true;
        if (!kn::native_mmvq_supported(d.type))
            return fail(err, name + ": type " + std::to_string(d.type) + " has no GPU kernel");
        return true;
    };
    auto f32 = [&](const DT& d, const std::string& name, int64_t ne_tot) -> bool {
        const int64_t tot = d.ne[0] * d.ne[1] * d.ne[2] * d.ne[3];
        if (d.type != 0 || tot != ne_tot)
            return fail(err, name + ": expected F32 of " + std::to_string(ne_tot) + " elements");
        return true;
    };
    auto shape = [&](const DT& d, const std::string& name, int64_t n_in, int64_t n_out) -> bool {
        if (d.n_in() != n_in || d.n_out() != n_out)
            return fail(err, name + ": shape [" + std::to_string(d.n_in()) + ", " + std::to_string(d.n_out()) +
                             "], expected [" + std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        return true;
    };

    const int64_t n = hp.n_embd, S = hp.hc, H = hp.n_head, hd = hp.hd_k;
    const int64_t gh = hp.gdp_heads, gdk = hp.gdp_dk, gdv = hp.gdp_dv, ghh = hp.gdp_hh;
    const int64_t qd_gdp = gh * gdk, kd_gdp = gh * ghh * gdk, vd_gdp = gh * ghh * gdv;
    const int64_t od_gdp = gh * gdv, cd_gdp = qd_gdp + kd_gdp + vd_gdp;
    const int64_t IH = hp.idx_heads, ID = hp.idx_dim, E = hp.n_expert, nx = hp.ex();

    if (!get("wide_readout.read_logit", m5_wide_readout, true) || !f32(m5_wide_readout, "wide_readout.read_logit", S) ||
        !get("output_norm.weight", output_norm, true) || !f32(output_norm, "output_norm.weight", n))
        return false;
    if (head_lo > 0) {
        if (!bind_head_split(err)) return false;
    } else {
        if (!get("output.weight", output, true) || !proj_ok(output, "output.weight") ||
            !shape(output, "output.weight", n, hp.n_vocab))
            return false;
    }

    L.resize((size_t) n_load);
    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        const bool is_mtp = il >= hp.n_layer;
        auto nm = [&](const char* sfx) { return "blk." + std::to_string(il) + "." + sfx; };

        if (!get(nm("attn_norm.weight"), l.attn_norm, true) || !f32(l.attn_norm, nm("attn_norm.weight"), n))
            return false;
        if (!is_mtp) {
            if (!get(nm("attn_wr_read"), l.m5_attn_wr_read, true) || !f32(l.m5_attn_wr_read, nm("attn_wr_read"), S) ||
                !get(nm("attn_wr_write"), l.m5_attn_wr_write, true) || !f32(l.m5_attn_wr_write, nm("attn_wr_write"), S) ||
                !get(nm("attn_wr_ret"), l.m5_attn_wr_ret, true) || !f32(l.m5_attn_wr_ret, nm("attn_wr_ret"), S))
                return false;
        }

        if (hp.is_m5_gdp(il)) {
            if (!get(nm("gdp_wq.weight"), l.wq, true) || !get(nm("gdp_wk.weight"), l.wk, true) ||
                !get(nm("gdp_wv.weight"), l.wv, true) || !get(nm("gdp_wgate.weight"), l.g_a, true) ||
                !get(nm("gdp_wdecay.weight"), l.f_a, true) || !get(nm("gdp_wbeta.weight"), l.beta, true) ||
                !get(nm("gdp_wo.weight"), l.wo, true) || !get(nm("gdp_a_log"), l.a, true) ||
                !get(nm("gdp_dt_bias"), l.dt_b, true) || !get(nm("gdp_o_norm.weight"), l.o_norm, true) ||
                !get(nm("gdp_conv.weight"), l.m5_gdp_conv, true))
                return false;
            if (!proj_ok(l.wq, nm("gdp_wq")) || !shape(l.wq, nm("gdp_wq"), n, qd_gdp) ||
                !proj_ok(l.wk, nm("gdp_wk")) || !shape(l.wk, nm("gdp_wk"), n, kd_gdp) ||
                !proj_ok(l.wv, nm("gdp_wv")) || !shape(l.wv, nm("gdp_wv"), n, vd_gdp) ||
                !proj_ok(l.g_a, nm("gdp_wgate")) || !shape(l.g_a, nm("gdp_wgate"), n, od_gdp) ||
                !proj_ok(l.f_a, nm("gdp_wdecay")) || !shape(l.f_a, nm("gdp_wdecay"), n, gh) ||
                !proj_ok(l.beta, nm("gdp_wbeta")) || !shape(l.beta, nm("gdp_wbeta"), n, gh * ghh) ||
                !proj_ok(l.wo, nm("gdp_wo")) || !shape(l.wo, nm("gdp_wo"), od_gdp, n) ||
                !f32(l.a, nm("gdp_a_log"), gh) || !f32(l.dt_b, nm("gdp_dt_bias"), gh) ||
                !f32(l.o_norm, nm("gdp_o_norm"), od_gdp) || !f32(l.m5_gdp_conv, nm("gdp_conv"), cd_gdp * hp.d_conv))
                return false;
        } else {
            // NoPE Sparse MQA + DSA Indexer
            if (!get(nm("attn_q.weight"), l.wq, true) || !get(nm("attn_k.weight"), l.wk, true) ||
                !get(nm("attn_v.weight"), l.wv, true) || !get(nm("attn_output.weight"), l.wo, true) ||
                !get(nm("idx_q_norm.weight"), l.m5_idx_q_norm, true) || !get(nm("idx_q_norm.bias"), l.m5_idx_q_norm_b, true) ||
                !get(nm("idx_wq_b.weight"), l.idx_q_b, true) || !get(nm("idx_wk.weight"), l.idx_k, true) ||
                !get(nm("idx_k_norm.weight"), l.idx_k_norm, true) || !get(nm("idx_k_norm.bias"), l.idx_k_norm_b, true) ||
                !get(nm("idx_wproj.weight"), l.idx_proj, true))
                return false;
            if (!proj_ok(l.wq, nm("attn_q")) || !shape(l.wq, nm("attn_q"), n, H * hd) ||
                !proj_ok(l.wk, nm("attn_k")) || !shape(l.wk, nm("attn_k"), n, hd) ||
                !proj_ok(l.wv, nm("attn_v")) || !shape(l.wv, nm("attn_v"), n, hd) ||
                !proj_ok(l.wo, nm("attn_output")) || !shape(l.wo, nm("attn_output"), H * hd, n) ||
                !f32(l.m5_idx_q_norm, nm("idx_q_norm.weight"), n) || !f32(l.m5_idx_q_norm_b, nm("idx_q_norm.bias"), n) ||
                !proj_ok(l.idx_q_b, nm("idx_wq_b")) || !shape(l.idx_q_b, nm("idx_wq_b"), n, IH * ID) ||
                !proj_ok(l.idx_k, nm("idx_wk")) || !shape(l.idx_k, nm("idx_wk"), n, ID) ||
                !f32(l.idx_k_norm, nm("idx_k_norm.weight"), ID) || !f32(l.idx_k_norm_b, nm("idx_k_norm.bias"), ID) ||
                !proj_ok(l.idx_proj, nm("idx_wproj")) || !shape(l.idx_proj, nm("idx_wproj"), n, IH))
                return false;
        }

        const int ft = hp.m5_ffn(il);
        if (ft > 0) {
            if (!get(nm("ffn_norm.weight"), l.ffn_norm, true) || !f32(l.ffn_norm, nm("ffn_norm.weight"), n))
                return false;
            if (!is_mtp) {
                if (!get(nm("ffn_wr_read"), l.m5_ffn_wr_read, true) || !f32(l.m5_ffn_wr_read, nm("ffn_wr_read"), S) ||
                    !get(nm("ffn_wr_write"), l.m5_ffn_wr_write, true) || !f32(l.m5_ffn_wr_write, nm("ffn_wr_write"), S) ||
                    !get(nm("ffn_wr_ret"), l.m5_ffn_wr_ret, true) || !f32(l.m5_ffn_wr_ret, nm("ffn_wr_ret"), S))
                    return false;
            }
        }
        if (ft == 1) {
            if (!get(nm("ffn_up.weight"), l.ffn_up, true) || !get(nm("ffn_down.weight"), l.ffn_down, true) ||
                !proj_ok(l.ffn_up, nm("ffn_up")) || !shape(l.ffn_up, nm("ffn_up"), n, hp.n_ff) ||
                !proj_ok(l.ffn_down, nm("ffn_down")) || !shape(l.ffn_down, nm("ffn_down"), hp.n_ff, n))
                return false;
        } else if (ft == 2) {
            const bool need_sc = !is_mtp || hp.m5_mtp_shortcut;
            if (need_sc) {
                if (!get(nm("sc_norm.weight"), l.m5_sc_norm, true) || !f32(l.m5_sc_norm, nm("sc_norm.weight"), n))
                    return false;
                if (!is_mtp) {
                    if (!get(nm("sc_wr_read"), l.m5_sc_wr_read, true) || !f32(l.m5_sc_wr_read, nm("sc_wr_read"), S))
                        return false;
                }
            }
            if (!get(nm("ffn_gate_inp.weight"), l.gate_inp, true) || !get(nm("exp_probs_b.bias"), l.probs_b, true) ||
                !get(nm("ffn_down_lat.weight"), l.r_down, true) || !get(nm("ffn_lat_norm.weight"), l.latent_norm, true) ||
                !get(nm("ffn_up_lat.weight"), l.r_up, true))
                return false;
            if (!proj_ok(l.gate_inp, nm("ffn_gate_inp")) || !shape(l.gate_inp, nm("ffn_gate_inp"), n, E) ||
                !f32(l.probs_b, nm("exp_probs_b.bias"), E) ||
                !proj_ok(l.r_down, nm("ffn_down_lat")) || !shape(l.r_down, nm("ffn_down_lat"), n, nx) ||
                !f32(l.latent_norm, nm("ffn_lat_norm"), nx) ||
                !proj_ok(l.r_up, nm("ffn_up_lat")) || !shape(l.r_up, nm("ffn_up_lat"), nx, n))
                return false;
            if (hp.shexp) {
                if (!get(nm("ffn_up_shexp.weight"), l.sh_up, true) || !get(nm("ffn_down_shexp.weight"), l.sh_down, true) ||
                    !proj_ok(l.sh_up, nm("ffn_up_shexp")) || !shape(l.sh_up, nm("ffn_up_shexp"), n, hp.n_ff_shexp) ||
                    !proj_ok(l.sh_down, nm("ffn_down_shexp")) || !shape(l.sh_down, nm("ffn_down_shexp"), hp.n_ff_shexp, n))
                    return false;
            }
        }

        if (is_mtp) {
            if (!get("nextn.eh_proj.weight", eh_proj, true) || !get("nextn.enorm.weight", enorm, true) ||
                !get("nextn.hnorm.weight", hnorm, true) || !get("nextn.shared_head_norm.weight", shead_norm, true) ||
                !proj_ok(eh_proj, "nextn.eh_proj.weight") || !shape(eh_proj, "nextn.eh_proj.weight", 2 * n, n) ||
                !f32(enorm, "nextn.enorm.weight", n) || !f32(hnorm, "nextn.hnorm.weight", n) ||
                !f32(shead_norm, "nextn.shared_head_norm.weight", n))
                return false;
            l.eh_proj = eh_proj;
            l.enorm = enorm;
            l.hnorm = hnorm;
            l.out_norm = shead_norm;
        }
    }

    // Allocate BF16 / FP8 widening scratch per stage for prompt cuBLAS GEMMs (gemv_dt)
    {
        constexpr size_t kWidenMax = (size_t) 48 << 20;
        std::vector<size_t> need(stages.size(), 0);
        for (int64_t il = 0; il < n_load; ++il) {
            const Layer& l = L[(size_t) il];
            const size_t si = (size_t) ldev[(size_t) il];
            for (const DT* d : {&l.wq, &l.wk, &l.wv, &l.wo, &l.g_a, &l.f_a, &l.beta, &l.idx_q_b, &l.idx_k, &l.idx_proj,
                                &l.ffn_up, &l.ffn_down, &l.gate_inp, &l.r_down, &l.r_up, &l.sh_up, &l.sh_down, &l.eh_proj}) {
                if (d->d && (d->type == GGML_TYPE_BF16 || d->type == kDtFP8))
                    need[si] = std::max(need[si], std::min(kWidenMax, (size_t) (d->n_in() * d->n_out())));
            }
        }
        if (output.d && output.type == GGML_TYPE_BF16)
            need.back() = std::max(need.back(), std::min(kWidenMax, (size_t) (output.n_in() * output.n_out())));
        if (output_lo.d && output_lo.type == GGML_TYPE_BF16)
            need[0] = std::max(need[0], std::min(kWidenMax, (size_t) (output_lo.n_in() * output_lo.n_out())));
        if (output_hi.d && output_hi.type == GGML_TYPE_BF16)
            need.back() = std::max(need.back(), std::min(kWidenMax, (size_t) (output_hi.n_in() * output_hi.n_out())));
        for (size_t si = 0; si < stages.size(); ++si) {
            if (need[si]) {
                set_dev(stages[si]->dev);
                if (!(stages[si]->bf16_f32 = stages[si]->dalloc<float>(need[si], err)))
                    return fail(err, "mistral5: BF16/FP8 widening scratch: " + err);
                stages[si]->bf16_f32_n = need[si];
            }
        }
        reset_dev_cache();
    }
    return true;
}

// ------------------------------------------------------------------ decode state & VMM

bool Engine::Impl::mistral5_kv_grow_want() const { return m5_kv_grow_env(opt.n_ctx); }

size_t Engine::Impl::m5_vmm_bytes(int kind, int64_t rows, int64_t il) const {
    if (!hp.is_m5_mqa(il) || rows <= 0) return 0;
    const bool fp8_kv = hp.m5_layer_fp8_kv(il);
    const bool fp8_idx = hp.m5_layer_fp8_idx(il);
    switch (kind) {
        case 0: return (size_t) rows * (size_t) hp.idx_dim * (fp8_idx ? 1u : 2u);            // ik_cache
        case 1: return fp8_kv ? (size_t) rows * (size_t) (hp.hd_k / 128) * sizeof(float) : 0;  // k_sc
        case 2: return fp8_kv ? (size_t) rows * (size_t) (hp.hd_v / 128) * sizeof(float) : 0;  // v_sc
        case 3: return fp8_idx ? (size_t) rows * sizeof(float) : 0;                            // ik_sc
        default: return 0;
    }
}

uint64_t Engine::Impl::mistral5_state_bytes(int64_t il) const {
    if (hp.is_m5_gdp(il)) {
        const uint64_t s_b = (uint64_t) hp.gdp_heads * (uint64_t) hp.gdp_dv * (uint64_t) hp.gdp_dk * sizeof(float);
        const uint64_t c_b = (uint64_t) hp.gdp_conv_dim() * (uint64_t) (hp.d_conv - 1) * sizeof(float);
        const int rb_T = std::max(snap_T, lookup_S);
        const uint64_t rb_b = rb_T > 1 ? (uint64_t) rb_T * (s_b + c_b) : 0;
        return s_b + c_b + rb_b;
    }
    int64_t rows = opt.n_ctx;
    if (mistral5_kv_grow_want()) {
        const char* i_env = ssd_policy::ssd_env("KV_GROW_INIT");
        if (!i_env || !*i_env) i_env = std::getenv("STRATA_M5_KV_GROW_INIT");
        rows = std::min<int64_t>(opt.n_ctx, i_env && *i_env ? std::max<int64_t>(1024, std::atoll(i_env)) : 16384);
    }
    const bool fp8_kv = hp.m5_layer_fp8_kv(il);
    const bool fp8_idx = hp.m5_layer_fp8_idx(il);
    const uint64_t per_tok = (uint64_t) (hp.hd_k + hp.hd_v) * (fp8_kv ? 1u : 2u) +
                             (fp8_kv ? (uint64_t) ((hp.hd_k + hp.hd_v) / 128) * 4u : 0u) +
                             (uint64_t) hp.idx_dim * (fp8_idx ? 1u : 2u) + (fp8_idx ? 4u : 0u);
    return (uint64_t) rows * per_tok;
}

bool Engine::Impl::alloc_state_mistral5(std::string& err) {
    const int64_t n = hp.n_embd;
    m5_chunks = m5_default_chunks(hp.idx_topk);

    for (auto& gp : stages)
        if (!gp->alloc(err) || !gp->alloc_decode(err)) return false;

    if (cudaMallocHost(&h_x, (size_t) kTmax * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_parts, (size_t) kTmax * hp.n_used * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_ids, (size_t) kTmax * 64 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_amax, (size_t) kTmax * sizeof(int32_t)) != cudaSuccess)
        return fail(err, "mistral5: pinned host buffers");
    // the multi-block DSA selection's workspace a stage, zeroed once (each call leaves it zeroed): only past 32,768 positions
    if (opt.n_ctx > 32768)
        for (auto& gp : stages) {
            cudaSetDevice(gp->dev);
            const size_t wb = m5_idx_select_ws_bytes();
            uint8_t* w = gp->dalloc<uint8_t>(wb, err);
            if (!w) return false;
            if (cudaMemset(w, 0, wb) != cudaSuccess) return fail(err, "mistral5: the DSA selection workspace");
            gp->m5_sel_ws = w;
        }

    kv_grow = mistral5_kv_grow_want();
    const int rb_T = std::max(snap_T, lookup_S);
    const bool need_rb = rb_T > 1;
    const size_t s_elems = (size_t) hp.gdp_heads * (size_t) hp.gdp_dv * (size_t) hp.gdp_dk;
    const size_t c_elems = (size_t) hp.gdp_conv_dim() * (size_t) (hp.d_conv - 1);
    uint64_t state_bytes = 0;

    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        Stage& g = stage_of(il);
        cudaSetDevice(g.dev);
        if (hp.is_m5_gdp(il)) {
            if (!(l.S = g.dalloc<float>(s_elems, err)) || !(l.conv = g.dalloc<float>(c_elems, err)))
                return false;
            state_bytes += (uint64_t) (s_elems + c_elems) * sizeof(float);
            if (need_rb) {
                if (!(l.snaps = g.dalloc<float>((size_t) rb_T * s_elems, err)) ||
                    !(l.conv_prev = g.dalloc<float>((size_t) rb_T * c_elems, err)))
                    return false;
                state_bytes += (uint64_t) rb_T * (uint64_t) (s_elems + c_elems) * sizeof(float);
            }
        } else {
            l.kv_rows = opt.n_ctx;
            const bool fp8_kv = hp.m5_layer_fp8_kv(il);
            const bool fp8_idx = hp.m5_layer_fp8_idx(il);
            if (kv_grow) {
                if (kv_vmm.empty()) {
                    kv_vmm.resize((size_t) n_load);
                    pool_vmm.resize((size_t) n_load);
                    for (int k = 0; k < 4; ++k) m5_vmm[k].resize((size_t) n_load);
                }
                const size_t kb = kvg_kv_bytes(opt.n_ctx, il);
                const size_t vb = kvg_pool_bytes(opt.n_ctx, il);
                if (!vmm_reserve(kv_vmm[(size_t) il], g.dev, kb, err) ||
                    !vmm_reserve(pool_vmm[(size_t) il], g.dev, vb, err))
                    return false;
                if (fp8_kv) {
                    l.m5_k_u8 = reinterpret_cast<uint8_t*>(kv_vmm[(size_t) il].va);
                    l.m5_v_u8 = reinterpret_cast<uint8_t*>(pool_vmm[(size_t) il].va);
                } else {
                    l.k_cache = reinterpret_cast<uint16_t*>(kv_vmm[(size_t) il].va);
                    l.v_cache = reinterpret_cast<uint16_t*>(pool_vmm[(size_t) il].va);
                }
                for (int k = 0; k < 4; ++k) {
                    const size_t mb = m5_vmm_bytes(k, opt.n_ctx, il);
                    if (mb > 0 && !vmm_reserve(m5_vmm[k][(size_t) il], g.dev, mb, err)) return false;
                }
                if (fp8_idx) {
                    l.m5_ik_u8 = reinterpret_cast<uint8_t*>(m5_vmm[0][(size_t) il].va);
                    l.m5_ik_sc = reinterpret_cast<float*>(m5_vmm[3][(size_t) il].va);
                } else {
                    l.lcache = reinterpret_cast<uint16_t*>(m5_vmm[0][(size_t) il].va);
                }
                if (fp8_kv) {
                    l.m5_k_sc = reinterpret_cast<float*>(m5_vmm[1][(size_t) il].va);
                    l.m5_v_sc = reinterpret_cast<float*>(m5_vmm[2][(size_t) il].va);
                }
            } else {
                if (fp8_kv) {
                    if (!(l.m5_k_u8 = g.dalloc<uint8_t>((size_t) opt.n_ctx * (size_t) hp.hd_k, err)) ||
                        !(l.m5_v_u8 = g.dalloc<uint8_t>((size_t) opt.n_ctx * (size_t) hp.hd_v, err)) ||
                        !(l.m5_k_sc = g.dalloc<float>((size_t) opt.n_ctx * (size_t) (hp.hd_k / 128), err)) ||
                        !(l.m5_v_sc = g.dalloc<float>((size_t) opt.n_ctx * (size_t) (hp.hd_v / 128), err)))
                        return false;
                } else {
                    if (!(l.k_cache = g.dalloc<uint16_t>((size_t) opt.n_ctx * (size_t) hp.hd_k, err)) ||
                        !(l.v_cache = g.dalloc<uint16_t>((size_t) opt.n_ctx * (size_t) hp.hd_v, err)))
                        return false;
                }
                if (fp8_idx) {
                    if (!(l.m5_ik_u8 = g.dalloc<uint8_t>((size_t) opt.n_ctx * (size_t) hp.idx_dim, err)) ||
                        !(l.m5_ik_sc = g.dalloc<float>((size_t) opt.n_ctx, err)))
                        return false;
                } else {
                    if (!(l.lcache = g.dalloc<uint16_t>((size_t) opt.n_ctx * (size_t) hp.idx_dim, err)))
                        return false;
                }
                state_bytes += mistral5_state_bytes(il);
            }
        }
    }

    if (kv_grow) {
        const char* s_env = ssd_policy::ssd_env("KV_GROW_STEP");
        if (!s_env || !*s_env) s_env = std::getenv("STRATA_M5_KV_GROW_STEP");
        kv_step = s_env && *s_env ? std::max<int64_t>(256, std::atoll(s_env)) : 16384;
        const char* i_env = ssd_policy::ssd_env("KV_GROW_INIT");
        if (!i_env || !*i_env) i_env = std::getenv("STRATA_M5_KV_GROW_INIT");
        const int64_t init = std::min<int64_t>(opt.n_ctx, i_env && *i_env ? std::max<int64_t>(1024, std::atoll(i_env)) : 16384);
        if (!hy4_kv_ensure(init - 64, err)) return false;
        kv_rows_init = kv_rows_mapped;
        for (int64_t il = 0; il < n_load; ++il) {
            if (!kv_vmm.empty() && kv_vmm[(size_t) il].va)
                state_bytes += kv_vmm[(size_t) il].mapped + pool_vmm[(size_t) il].mapped;
            for (int k = 0; k < 4; ++k)
                if (!m5_vmm[k].empty() && m5_vmm[k][(size_t) il].va)
                    state_bytes += m5_vmm[k][(size_t) il].mapped;
        }
    }

    reset_dev_cache();
    if (opt.verbose) {
        int64_t n_gdp = 0, n_mqa = 0;
        for (int64_t il = 0; il < n_load; ++il) (hp.is_m5_gdp(il) ? ++n_gdp : ++n_mqa);
        fprintf(stderr, "strata-x: mistral5 state %.2f GiB (n_ctx %lld, %lld GDP + %lld Sparse MQA, fp8_kv=%d fp8_idx=%d%s, split-K %d)\n",
                (double) state_bytes / 1073741824.0, (long long) opt.n_ctx, (long long) n_gdp, (long long) n_mqa,
                hp.m5_fp8_kv ? 1 : 0, hp.m5_fp8_indexer ? 1 : 0, kv_grow ? ", KV on demand" : "", m5_chunks);
    }
    return true;
}

// ------------------------------------------------------------------ rollback

void Engine::Impl::mistral5_rollback(int n_keep) {
    if (n_keep < 1 || n_keep >= last_T || std::max(snap_T, lookup_S) <= 1) return;
    const size_t s_elems = (size_t) hp.gdp_heads * (size_t) hp.gdp_dv * (size_t) hp.gdp_dk;
    const size_t c_elems = (size_t) hp.gdp_conv_dim() * (size_t) (hp.d_conv - 1);
    for (int64_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_m5_gdp(il)) continue;
        Layer& l = L[(size_t) il];
        if (!l.snaps || !l.conv_prev) continue;
        Stage& g = stage_of(il);
        set_dev(g.dev);
        cudaMemcpyAsync(l.S, l.snaps + (size_t) (n_keep - 1) * s_elems, s_elems * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
        cudaMemcpyAsync(l.conv, l.conv_prev + (size_t) (n_keep - 1) * c_elems, c_elems * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
    }
}

// ------------------------------------------------------------------ layer ops

inline bool m5_needs_q(const DT& w) { return w.type != 0 && w.type != GGML_TYPE_BF16 && w.type != kDtFP8; }

void Stage::m5_relu2_ffn(int il, int T, const DT& w1, const DT& w2, float clamp_scale, const float* in, float* out_r) {
    (void) il;
    const int ni = (int) w1.n_in(), nf = (int) w1.n_out();
    if (m5_needs_q(w1)) quant(in, xq, ni, T);
    pj(w1, in, xq, fg, T);
    m5_clamped_relu2(fg, fg, (int64_t) T * nf, clamp_scale, s);
    if (m5_needs_q(w2)) quant(fg, xq2, nf, T);
    pj(w2, fg, xq2, out_r, T);
}

void Stage::mistral5_gdp(int il, int T, const float* in, float* out_r, bool keep) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, H = (int) hp.gdp_heads, Dk = (int) hp.gdp_dk, Dv = (int) hp.gdp_dv;
    const int n_hh = (int) hp.gdp_hh, Kc = (int) hp.d_conv;
    const int q_dim = H * Dk, k_dim = H * n_hh * Dk, v_dim = H * n_hh * Dv, o_dim = H * Dv;
    const int C = q_dim + k_dim + v_dim;

    if (m5_needs_q(l.wq) || m5_needs_q(l.wk) || m5_needs_q(l.wv) || m5_needs_q(l.g_a) || m5_needs_q(l.f_a) || m5_needs_q(l.beta))
        quant(in, xq, n, T);

    // Project q, k, v into temporary contiguous buffers (m5_qkv_c holds split [q(T) | k(T) | v(T)] before interleave)
    float* q_tmp = m5_qkv_c;
    float* k_tmp = q_tmp + (size_t) T * q_dim;
    float* v_tmp = k_tmp + (size_t) T * k_dim;
    // moex (the hill-climb): a decode window's six projections of `in` in one launch (pj_multi: each row by its own pj's
    // kernel - the same bits; five launches fewer a layer, the 24- and 72-row ones no longer alone), q, k and v straight into
    // m5_qkv's rows of C (m5_copy_slices' layout: the same values, without its launch); else one pj each and the copy
    if (!pj_multi(T, in, {{&l.wq, m5_qkv, C}, {&l.wk, m5_qkv + q_dim, C}, {&l.wv, m5_qkv + q_dim + k_dim, C},
                          {&l.g_a, m5_gate}, {&l.f_a, m5_decay}, {&l.beta, m5_beta}})) {
        // Mixed-type GDP (e.g. Flash MXFP8 {wq, wk, wv, g_a} + BF16 {f_a, beta}): fuse each type separately so q/k/v still
        // land straight in m5_qkv (no m5_copy_slices) and decay/beta share one launch — bit-exact with individual pj calls.
        TcXScope tcx(*this, in, n, T);
        if (!pj_multi(T, in, {{&l.wq, m5_qkv, C}, {&l.wk, m5_qkv + q_dim, C}, {&l.wv, m5_qkv + q_dim + k_dim, C},
                              {&l.g_a, m5_gate}})) {
            // A prompt's sub-batch: cuBLAS writes q, k and v straight into m5_qkv's rows of C, without m5_copy_slices.  The same
            // products, but no test compares cuBLAS's bits for the two layouts yet: Flash's path (STRATA_M5_GDP_STRIDED=0: the copy),
            // opt-in for the others (=1), which keep theirs
            static const int strided_env = [] {
                const char* e = std::getenv("STRATA_M5_GDP_STRIDED");
                return e && e[0] ? (e[0] == '1' ? 1 : 0) : -1;
            }();
            const bool strided = strided_env >= 0 ? strided_env == 1 : hp.m5_dense_mxfp8;
            if (strided && T > kTmax && blas && !m5_needs_q(l.wq) && !m5_needs_q(l.wk) && !m5_needs_q(l.wv)) {
                pj(l.wq, in, xq, m5_qkv, T, C);
                pj(l.wk, in, xq, m5_qkv + q_dim, T, C);
                pj(l.wv, in, xq, m5_qkv + q_dim + k_dim, T, C);
            } else {
                pj(l.wq, in, xq, q_tmp, T);
                pj(l.wk, in, xq, k_tmp, T);
                pj(l.wv, in, xq, v_tmp, T);
                m5_copy_slices(q_tmp, q_dim, k_tmp, k_dim, v_tmp, v_dim, m5_qkv, T, s);
            }
            pj(l.g_a, in, xq, m5_gate, T);
        }
        if (!pj_multi(T, in, {{&l.f_a, m5_decay}, {&l.beta, m5_beta}})) {
            pj(l.f_a, in, xq, m5_decay, T);
            pj(l.beta, in, xq, m5_beta, T);
        }
    }

    const bool save = keep && l.snaps != nullptr && l.conv_prev != nullptr;
    if (!m5_gdp_fused_decode(m5_qkv, l.m5_gdp_conv.f(), l.conv, save ? l.conv_prev : nullptr,
                             m5_decay, m5_beta, l.a.f(), l.dt_b.f(), l.S, save ? l.snaps : nullptr,
                             m5_gate, l.o_norm.f(), m5_o,
                             H, Dk, Dv, n_hh, Kc, hp.m5_gdp_decay_lb, hp.rms_eps, T, save, s)) {
        m5_gdp_conv_silu(m5_qkv, l.m5_gdp_conv.f(), l.conv, save ? l.conv_prev : nullptr, m5_qkv_c, C, Kc, T, save, s);
        m5_gdp_recur(m5_qkv_c, m5_decay, m5_beta, l.a.f(), l.dt_b.f(), l.S, save ? l.snaps : nullptr, m5_o,
                     H, Dk, Dv, n_hh, hp.m5_gdp_decay_lb, T, save, s);
        m5_gdp_gated_rmsnorm(m5_o, m5_gate, l.o_norm.f(), m5_o, T, H, Dv, hp.rms_eps, s);
    }
    if (m5_needs_q(l.wo)) quant(m5_o, xq2, o_dim, T);
    pj(l.wo, m5_o, xq2, out_r, T);
    probe("attn_out", il, out_r, n);
}

void Stage::mistral5_mqa(int il, int64_t pos0, int T, const float* in, float* out_r) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, H = (int) hp.n_head, hd = (int) hp.hd_k;
    const int IH = (int) hp.idx_heads, ID = (int) hp.idx_dim, topk = (int) hp.idx_topk;
    const bool fp8_kv = hp.m5_layer_fp8_kv(il);
    const bool fp8_idx = hp.m5_layer_fp8_idx(il);
    void* kc = fp8_kv ? static_cast<void*>(l.m5_k_u8) : static_cast<void*>(l.k_cache);
    void* vc = fp8_kv ? static_cast<void*>(l.m5_v_u8) : static_cast<void*>(l.v_cache);
    void* ikc = fp8_idx ? static_cast<void*>(l.m5_ik_u8) : static_cast<void*>(l.lcache);

    if (m5_needs_q(l.wq) || m5_needs_q(l.wk) || m5_needs_q(l.wv) || m5_needs_q(l.idx_k) || m5_needs_q(l.idx_proj))
        quant(in, xq, n, T);

    // Sparse MQA Q, K, V projections + KV store (NoPE) - moex (the hill-climb): a decode window's three in one launch
    // (pj_multi: the same bits; k's and v's 256 rows no longer 16 blocks on their own)
    if (!pj_multi(T, in, {{&l.wq, m5_gate}, {&l.wk, m5_k}, {&l.wv, m5_v}})) {
        TcXScope tcx(*this, in, n, T);
        pj(l.wq, in, xq, m5_gate, T);
        if (!pj_multi(T, in, {{&l.wk, m5_k}, {&l.wv, m5_v}})) {
            pj(l.wk, in, xq, m5_k, T);
            pj(l.wv, in, xq, m5_v, T);
        }
    }
    m5_mqa_kv_store(m5_k, m5_v, kc, vc, l.m5_k_sc, l.m5_v_sc, T, hd, pos0, gpos, fp8_kv, s);

    // DSA Lightning Indexer: q_input_norm -> wq_b, wk -> k_norm -> store, weights_proj
    m5_layernorm(in, l.m5_idx_q_norm.f(), l.m5_idx_q_norm_b.f(), m5_qkv, T, n, hp.ln_eps, s);
    if (m5_needs_q(l.idx_q_b)) quant(m5_qkv, xq2, n, T);
    pj(l.idx_q_b, m5_qkv, xq2, m5_iq, T);
    // (moex, the hill-climb: the indexer's k and weights projections of `in` in one launch, pj_multi - the same bits)
    const bool ik_multi = pj_multi(T, in, {{&l.idx_k, m5_ik}, {&l.idx_proj, m5_iw}});
    if (!ik_multi) {
        TcXScope tcx(*this, in, n, T);
        pj(l.idx_k, in, xq, m5_ik, T);
        m5_layernorm(m5_ik, l.idx_k_norm.f(), l.idx_k_norm_b.f(), m5_ik, T, ID, hp.ln_eps, s);
        pj(l.idx_proj, in, xq, m5_iw, T);
    } else {
        m5_layernorm(m5_ik, l.idx_k_norm.f(), l.idx_k_norm_b.f(), m5_ik, T, ID, hp.ln_eps, s);
    }
    m5_idx_q_prep(m5_iq, m5_iw, m5_iq, m5_iw, T, IH, ID, fp8_idx, s);
    m5_idx_k_store(m5_ik, ikc, l.m5_ik_sc, T, ID, pos0, gpos, fp8_idx, s);

    // Causal top-k selection (in blocks of kM5ScoreBlock rows on prompt sub-batches to bound m5_scores VRAM)
    const int64_t sc_ctx = m5_scores_ctx > 0 ? m5_scores_ctx : m.opt.n_ctx;
    const int blk = (T <= kTmax || gpos != nullptr) ? T : kM5ScoreBlock;
    for (int t0 = 0; t0 < T; t0 += blk) {
        const int tn = std::min(blk, T - t0);
        m5_idx_scores_topk(m5_iq + (size_t) t0 * IH * ID, m5_iw + (size_t) t0 * IH, ikc, l.m5_ik_sc,
                           m5_scores, m5_sel + (size_t) t0 * topk, m5_sel_cnt + t0,
                           tn, IH, ID, topk, sc_ctx, pos0 + t0, gpos, fp8_idx, s, m5_sel_ws);
    }

    // Sparse MQA attention over selected positions (split-K on decode windows, 1 block per (H_blk, t) on prompt)
    const int splits = (T <= kTmax && m5_part != nullptr) ? m.m5_chunks : 1;
    m5_sparse_mqa_attn(m5_gate, kc, vc, l.m5_k_sc, l.m5_v_sc, m5_sel, m5_sel_cnt,
                       m5_o, splits > 1 ? m5_part : nullptr, splits,
                       T, H, hd, topk, 1.0f / std::sqrt((float) hd), fp8_kv, s);
    if (m5_needs_q(l.wo)) quant(m5_o, xq2, H * hd, T);
    pj(l.wo, m5_o, xq2, out_r, T);
    probe("attn_out", il, out_r, n);
}

void Stage::mistral5_mqa_kv_only(int il, int64_t pos0, int T, const float* in) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, hd = (int) hp.hd_k, ID = (int) hp.idx_dim;
    const bool fp8_kv = hp.m5_layer_fp8_kv(il);
    const bool fp8_idx = hp.m5_layer_fp8_idx(il);
    void* kc = fp8_kv ? static_cast<void*>(l.m5_k_u8) : static_cast<void*>(l.k_cache);
    void* vc = fp8_kv ? static_cast<void*>(l.m5_v_u8) : static_cast<void*>(l.v_cache);
    void* ikc = fp8_idx ? static_cast<void*>(l.m5_ik_u8) : static_cast<void*>(l.lcache);

    if (m5_needs_q(l.wk) || m5_needs_q(l.wv) || m5_needs_q(l.idx_k)) quant(in, xq, n, T);
    if (!pj_multi(T, in, {{&l.wk, m5_k}, {&l.wv, m5_v}, {&l.idx_k, m5_ik}})) {
        if (!pj_multi(T, in, {{&l.wk, m5_k}, {&l.wv, m5_v}})) {
            pj(l.wk, in, xq, m5_k, T);
            pj(l.wv, in, xq, m5_v, T);
        }
        pj(l.idx_k, in, xq, m5_ik, T);
    }
    m5_mqa_kv_store(m5_k, m5_v, kc, vc, l.m5_k_sc, l.m5_v_sc, T, hd, pos0, gpos, fp8_kv, s);
    m5_layernorm(m5_ik, l.idx_k_norm.f(), l.idx_k_norm_b.f(), m5_ik, T, ID, hp.ln_eps, s);
    m5_idx_k_store(m5_ik, ikc, l.m5_ik_sc, T, ID, pos0, gpos, fp8_idx, s);
}

}  // namespace strata::x
