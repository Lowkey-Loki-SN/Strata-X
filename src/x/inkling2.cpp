// src/x/inkling2.cpp - Inkling 2 (GGUF arch inkling2) support in strata-x.
//
// Algorithm follows thinkingmachines/Inkling-2-Small (Apache-2.0) and llama.cpp/src/models/inkling2.cpp (MIT).
// Reuses strata-x's generalized SSD streaming tier (ssd_tier.cpp), VMM KV-on-demand (hy4.cpp),
// split LM head (dsv41.cpp/stage.cpp), and SiTU-GLU GPU/CPU expert paths.
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/glu_act.hpp"
#include "strata/x/inkling2_kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::x {

namespace {

inline bool ik_needs_q(const DT& w) {
    return w.d && !(w.type == 0 || w.type == GGML_TYPE_BF16 || w.type == kDtFP8);
}

inline bool ik_kv_grow_env(int64_t n_ctx) {
    if (const char* v = std::getenv("STRATA_INKLING2_KV_GROW"); v && *v) return v[0] != '0';
    if (const char* v = ssd_policy::ssd_env("KV_GROW"); v && *v) return v[0] != '0';
    return n_ctx > 32768;
}

inline bool ik_fuse_ops_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_INKLING2_FUSE_OPS");
        return !(e && e[0] == '0');
    }();
    return on;
}

inline bool ik_mma_gemv_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_INKLING2_MMA_GEMV");
        return !(e && e[0] == '0');
    }();
    return on;
}

}  // namespace

// ------------------------------------------------------------------ hparams

bool Engine::Impl::load_hparams_inkling2(std::string& err) {
    const strata::GgufFile& m = gm->meta();
    const std::string pre = "inkling2.";
    auto get2 = [&](const char* k, const char* alias = nullptr) -> const strata::MetaValue* {
        if (const strata::MetaValue* v = m.get(pre + k)) return v;
        return alias ? m.get(pre + alias) : nullptr;
    };
    auto u = [&](const char* k, int64_t& dst, const char* alias = nullptr) -> bool {
        const strata::MetaValue* v = get2(k, alias);
        if (!v || !v->is_num()) return fail(err, "missing " + pre + k);
        dst = (int64_t) v->num();
        return true;
    };
    auto f = [&](const char* k, float& dst, float def, bool required, const char* alias = nullptr) -> bool {
        const strata::MetaValue* v = get2(k, alias);
        if (!v) {
            if (required) return fail(err, "missing " + pre + k);
            dst = def;
            return true;
        }
        if (!v->is_num()) return fail(err, pre + k + " is not numeric");
        dst = (float) v->num();
        return true;
    };
    auto num_or_arr = [&](const char* k, int64_t n_layers, std::vector<int64_t>& out, const char* alias = nullptr) -> bool {
        const strata::MetaValue* v = get2(k, alias);
        if (!v) return fail(err, "missing " + pre + k);
        out.resize((size_t) n_layers);
        if (v->is_num()) {
            std::fill(out.begin(), out.end(), (int64_t) v->num());
            return true;
        }
        if (v->type == strata::MetaType::ARRAY && (int64_t) v->items.size() >= n_layers) {
            for (int64_t i = 0; i < n_layers; ++i) out[(size_t) i] = (int64_t) v->items[(size_t) i].num();
            return true;
        }
        return fail(err, pre + k + " has unexpected type or length");
    };

    Hparams& h = hp;
    h.arch = Arch::inkling2;
    h.hc = 1;
    h.shexp = false;
    h.n_dense = 0;

    int64_t n_vocab_unpadded = 0;
    if (!u("embedding_length", h.n_embd) || !u("block_count", h.n_layer_all) ||
        !u("vocab_size", h.n_vocab_padded) ||
        !u("vocab_size_unpadded", n_vocab_unpadded, "unpadded_vocab_size") ||
        !u("attention.key_length", h.hd_k) ||
        !u("attention.relative_length", h.n_rel, "d_rel") ||
        !u("attention.relative_extent", h.n_rel_extent, "rel_extent") ||
        !u("attention.sliding_window", h.n_swa) ||
        !u("attn_res.block_size", h.attn_res_block_size, "attn_res_block_size") ||
        !u("shortconv.l_cache", h.d_conv, "shortconv_kernel") ||
        !u("attention.log_scale_floor", h.n_log_scale_floor, "log_scaling_n_floor") ||
        !u("expert_count", h.n_expert) || !u("expert_used_count", h.n_used))
        return false;

    h.n_layer = h.n_layer_all;
    h.n_vocab = n_vocab_unpadded;
    if (!u("attention.value_length", h.hd_v)) h.hd_v = h.hd_k;

    std::vector<int64_t> heads, heads_kv, ff_exp;
    if (!num_or_arr("attention.head_count", h.n_layer, heads) ||
        !num_or_arr("attention.head_count_kv", h.n_layer, heads_kv) ||
        !num_or_arr("expert_feed_forward_length", h.n_layer, ff_exp))
        return false;

    h.n_head = 0;
    h.head_l = heads;
    h.head_kv = heads_kv;
    for (int64_t il = 0; il < h.n_layer; ++il) {
        if (heads[(size_t) il] <= 0 || heads_kv[(size_t) il] <= 0 || heads[(size_t) il] % heads_kv[(size_t) il] != 0)
            return fail(err, "inkling2: invalid head counts at layer " + std::to_string(il));
        h.n_head = std::max(h.n_head, heads[(size_t) il]);
        if (ff_exp[(size_t) il] != ff_exp[0])
            return fail(err, "inkling2: per-layer varying expert_feed_forward_length is not supported");
    }
    h.n_ff_exp = ff_exp[0];
    h.n_ff = h.n_ff_exp;

    float situ_beta = 0.0f, situ_lin_beta = 0.0f;
    if (!f("attention.layer_norm_rms_epsilon", h.rms_eps, 1e-6f, true) ||
        !f("attention.qk_clip", h.f_qk_clip, 0.0f, true, "qk_clip_threshold") ||
        !f("attention.relative_clip", h.f_rel_clip, 0.0f, true, "rel_clip_threshold") ||
        !f("attention.log_scale_alpha", h.f_log_scale_alpha, 0.0f, true, "log_scaling_alpha") ||
        !f("activation.situ_beta", situ_beta, 0.0f, true, "mlp_gate_softcap") ||
        !f("activation.situ_linear_beta", situ_lin_beta, 0.0f, true, "mlp_up_softcap") ||
        !f("expert_weights_scale", h.ew_scale, 1.0f, true) ||
        !f("final_logit_softcapping", h.final_logit_softcap, 0.0f, false))
        return false;

    if (!std::isfinite(h.rms_eps) || h.rms_eps <= 0.0f ||
        !std::isfinite(h.f_qk_clip) || h.f_qk_clip <= 0.0f ||
        !std::isfinite(h.f_rel_clip) || h.f_rel_clip <= 0.0f ||
        !std::isfinite(h.f_log_scale_alpha) || h.f_log_scale_alpha < 0.0f ||
        !std::isfinite(h.ew_scale) || h.ew_scale <= 0.0f ||
        !std::isfinite(h.final_logit_softcap) || h.final_logit_softcap < 0.0f)
        return fail(err, "inkling2: invalid floating-point hyperparameters");
    if (const strata::MetaValue* v = get2("attn_res.normalize_values", "attn_res_normalize_values"); v && v->num() == 0.0)
        return fail(err, "inkling2: attn_res_normalize_values=false is not supported");
    if (const strata::MetaValue* v = get2("attention.value_norm", "value_norm"); v && v->num() == 0.0)
        return fail(err, "inkling2: value_norm=false is not supported");

    if (situ_beta != kernels::kSituBeta || situ_lin_beta != kernels::kSituLinBeta)
        return fail(err, "inkling2: SiTU-GLU betas other than 4 / 25 are not supported");

    h.ew_norm = true;
    if (const strata::MetaValue* v = m.get("tokenizer.ggml.eos_token_id")) h.eos_id = (int64_t) v->num();

    {
        const strata::MetaValue* v = get2("attention.sliding_window_pattern");
        if (!v || v->type != strata::MetaType::ARRAY || (int64_t) v->items.size() != h.n_layer)
            return fail(err, "inkling2: attention.sliding_window_pattern missing or wrong length");
        h.swa_l.resize((size_t) h.n_layer);
        for (int64_t il = 0; il < h.n_layer; ++il)
            h.swa_l[(size_t) il] = v->items[(size_t) il].num() != 0 ? 1 : 0;
    }

    if (h.n_vocab <= 0 || h.n_vocab > h.n_vocab_padded || h.n_embd <= 0 || h.n_embd % 256 != 0 ||
        h.n_ff_exp <= 0 || h.n_ff_exp % 256 != 0 || h.hd_k != h.hd_v || h.hd_k <= 0 || h.hd_k > 256 ||
        h.n_rel <= 0 || h.n_rel > 32 || h.n_rel_extent <= 0 || h.n_swa <= 0 ||
        h.attn_res_block_size <= 0 || h.d_conv < 2 || h.d_conv > 16 || h.n_log_scale_floor <= 0 ||
        h.n_expert <= 0 || h.n_used <= 0 || h.n_used > h.n_expert)
        return fail(err, "inkling2: invalid model dimensions or parameters");

    if (h.ik_max_blocks() + 1 > 32)
        return fail(err, "inkling2: too many AttnRes blocks (" + std::to_string(h.ik_max_blocks()) + ")");

    h.clamp_exp.assign((size_t) h.n_layer_all, kernels::kSituGlu);
    h.clamp_sh = h.clamp_exp;
    return true;
}

// ------------------------------------------------------------------ tensor binding

bool Engine::Impl::bind_layers_inkling2(std::string& err) {
    gemv_bf16_w_preload_default(true);
    gemv_f32_w_preload_default(true);

    auto get = [&](const std::string& nm, DT& d, bool required) -> bool {
        auto it = t.find(nm);
        if (it == t.end()) return !required || fail(err, "missing tensor " + nm);
        d = it->second;
        return true;
    };
    auto proj = [&](const DT& d, const std::string& nm, int64_t n_in, int64_t n_out) -> bool {
        if (d.type != 0 && d.type != GGML_TYPE_BF16 && d.type != kDtFP8 && !kn::native_mmvq_supported(d.type))
            return fail(err, nm + ": type " + std::to_string(d.type) + " has no GPU kernel");
        if (d.n_in() != n_in || d.n_out() != n_out)
            return fail(err, nm + ": [" + std::to_string(d.n_in()) + ", " + std::to_string(d.n_out()) + "], expected [" +
                             std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        return true;
    };
    auto f32 = [&](const DT& d, const std::string& nm, int64_t count) -> bool {
        if (d.type != 0 || d.n_in() * d.n_out() != count)
            return fail(err, nm + ": not F32 of " + std::to_string(count) + " values");
        return true;
    };
    auto router_w = [&](const DT& d, const std::string& nm, int64_t n_in, int64_t n_out) -> bool {
        if (d.type != 0 && d.type != GGML_TYPE_BF16 && d.type != kDtFP8)
            return fail(err, nm + ": router weight must be F32, BF16, or FP8");
        if (d.n_in() != n_in || d.n_out() != n_out)
            return fail(err, nm + ": [" + std::to_string(d.n_in()) + ", " + std::to_string(d.n_out()) + "], expected [" +
                             std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        return true;
    };

    const int64_t n = hp.n_embd, E = hp.n_expert, nr = hp.n_rel, nc = hp.d_conv;
    if (!get("token_embd_norm.weight", tok_norm, true) ||
        !get("output_norm.weight", output_norm, true) ||
        !get("output_res_query.weight", output_res_query, true) ||
        (head_lo > 0 ? !bind_head_split(err) : !get("output.weight", output, true)))
        return false;

    if (!f32(tok_norm, "token_embd_norm.weight", n) ||
        !f32(output_norm, "output_norm.weight", n) ||
        !f32(output_res_query, "output_res_query.weight", n) ||
        (head_lo == 0 && !proj(output, "output.weight", n, hp.n_vocab)))
        return false;

    L.resize((size_t) n_load);
    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        auto nm = [&](const char* sfx) { return "blk." + std::to_string(il) + "." + sfx; };
        const bool swa = hp.is_swa(il);
        const int64_t H = hp.H_of(il), Hkv = hp.n_kv(il), D = hp.hd_k;
        const int64_t k_gqa = Hkv * D, q_dim = H * D;
        const int64_t ext = hp.ik_rel_extent(il);

        bool ok = get(nm("attn_q.weight"), l.wq, true) &&
                  get(nm("attn_k.weight"), l.wk, true) &&
                  get(nm("attn_v.weight"), l.wv, true) &&
                  get(nm("attn_output.weight"), l.wo, true) &&
                  get(nm("attn_gate.weight"), l.attn_gate, true) &&
                  get(nm("attn_q_clip.weight"), l.ik_q_clip, true) &&
                  get(nm("attn_sink_proj.weight"), l.ik_sink_proj, true) &&
                  get(nm("attn_rel.weight"), l.ik_rel, true) &&
                  get(nm("attn_rel_bias.weight"), l.ik_rel_bias, true) &&
                  get(nm("attn_rel_clip.weight"), l.ik_rel_clip, true) &&
                  get(nm("attn_k_conv.weight"), l.ik_k_conv, true) &&
                  get(nm("attn_v_conv.weight"), l.ik_v_conv, true) &&
                  get(nm("attn_post_conv.weight"), l.ik_attn_post_conv, true) &&
                  get(nm("ffn_post_conv.weight"), l.ik_ffn_post_conv, true) &&
                  get(nm("ffn_res_query.weight"), l.ik_ffn_res_q, true) &&
                  get(nm("ffn_norm.weight"), l.ffn_norm, true) &&
                  get(nm("ffn_gate_inp.weight"), l.gate_inp, true) &&
                  get(nm("exp_probs_b.bias"), l.probs_b, false);
        if (!ok) return false;

        if (swa) {
            if (!get(nm("attn_norm.weight"), l.attn_norm, true) || !f32(l.attn_norm, nm("attn_norm"), n)) return false;
        } else {
            ok = get(nm("attn_q_inp_norm.weight"), l.ik_q_norm, true) &&
                 get(nm("attn_k_inp_norm.weight"), l.ik_k_norm, true) &&
                 get(nm("attn_v_inp_norm.weight"), l.ik_v_norm, true) &&
                 get(nm("attn_k_conv_proj.weight"), l.ik_k_conv_proj, true) &&
                 get(nm("attn_v_conv_proj.weight"), l.ik_v_conv_proj, true) &&
                 f32(l.ik_q_norm, nm("attn_q_inp_norm"), n) &&
                 f32(l.ik_k_norm, nm("attn_k_inp_norm"), n) &&
                 f32(l.ik_v_norm, nm("attn_v_inp_norm"), n) &&
                 proj(l.ik_k_conv_proj, nm("attn_k_conv_proj"), n, nc * Hkv) &&
                 proj(l.ik_v_conv_proj, nm("attn_v_conv_proj"), n, nc * Hkv);
            if (!ok) return false;
        }
        if (il > 0) {
            if (!get(nm("attn_res_query.weight"), l.ik_attn_res_q, true) ||
                !f32(l.ik_attn_res_q, nm("attn_res_query"), n * (swa ? 1 : 3)))
                return false;
        }

        ok = proj(l.wq, nm("attn_q"), n, q_dim) &&
             proj(l.wk, nm("attn_k"), n, k_gqa) &&
             proj(l.wv, nm("attn_v"), n, k_gqa) &&
             proj(l.wo, nm("attn_output"), q_dim, n) &&
             proj(l.attn_gate, nm("attn_gate"), n, q_dim) &&
             proj(l.ik_rel, nm("attn_rel"), n, nr * H) &&
             proj(l.ik_sink_proj, nm("attn_sink_proj"), n, H) &&
             f32(l.ik_q_clip, nm("attn_q_clip"), D * H) &&
             f32(l.ik_rel_clip, nm("attn_rel_clip"), nr * H) &&
             f32(l.ik_rel_bias, nm("attn_rel_bias"), nr * ext) &&
             f32(l.ik_k_conv, nm("attn_k_conv"), nc * k_gqa) &&
             f32(l.ik_v_conv, nm("attn_v_conv"), nc * k_gqa) &&
             f32(l.ik_attn_post_conv, nm("attn_post_conv"), nc * n) &&
             f32(l.ik_ffn_post_conv, nm("ffn_post_conv"), nc * n) &&
             f32(l.ik_ffn_res_q, nm("ffn_res_query"), n) &&
             f32(l.ffn_norm, nm("ffn_norm"), n) &&
             router_w(l.gate_inp, nm("ffn_gate_inp"), n, E) &&
             (!l.probs_b || f32(l.probs_b, nm("exp_probs_b"), E));
        if (!ok) return false;
    }
    return true;
}

// ------------------------------------------------------------------ decode state & rollback

bool Engine::Impl::inkling2_kv_grow_want() const { return ik_kv_grow_env(opt.n_ctx); }

uint64_t Engine::Impl::inkling2_state_bytes(int64_t il) const {
    const int64_t tw = std::max<int64_t>(kTmax, opt.prefill_sub);
    const int64_t swa_r = std::min<int64_t>(opt.n_ctx, (hp.n_swa + tw + 63) / 64 * 64);
    const int64_t k_gqa = hp.n_kv(il) * hp.hd_k;
    const int64_t rows = hp.is_swa(il) ? swa_r : opt.n_ctx;
    uint64_t bytes = (uint64_t) rows * (uint64_t) k_gqa * 4;   // K + V (FP16)
    const uint64_t conv_ch = (uint64_t) (2 * k_gqa + 2 * hp.n_embd);
    bytes += conv_ch * (uint64_t) (hp.d_conv - 1) * sizeof(float);
    const int rb_T = std::max(snap_T, lookup_S);
    if (rb_T > 1) bytes += conv_ch * (uint64_t) (hp.d_conv - 1 + rb_T) * sizeof(float);
    return bytes;
}

bool Engine::Impl::alloc_state_inkling2(std::string& err) {
    const int64_t n = hp.n_embd;
    const int64_t tw = std::max<int64_t>(kTmax, opt.prefill_sub);
    swa_rows = std::min<int64_t>(opt.n_ctx, (hp.n_swa + tw + 63) / 64 * 64);
    ik_chunks = opt.n_ctx > 65536
                    ? std::clamp<int>((int) ((opt.n_ctx + 4095) / 4096), 16, 64)
                    : std::clamp<int>((int) ((opt.n_ctx + 2047) / 2048), 1, 16);

    for (auto& gp : stages)
        if (!gp->alloc(err) || !gp->alloc_decode(err)) return false;

    if (cudaMallocHost(&h_x, (size_t) kTmax * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_parts, (size_t) kTmax * hp.n_used * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_ids, (size_t) kTmax * 64 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_amax, (size_t) kTmax * sizeof(int32_t)) != cudaSuccess)
        return fail(err, "pinned host buffers");

    kv_grow = inkling2_kv_grow_want();
    const int rb_T = std::max(snap_T, lookup_S);
    const bool need_rb = rb_T > 1;
    const int64_t P = hp.d_conv - 1;
    uint64_t state_bytes = 0;

    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        Stage& g = stage_of(il);
        cudaSetDevice(g.dev);
        const bool swa = hp.is_swa(il);
        const int64_t k_gqa = hp.n_kv(il) * hp.hd_k;
        l.kv_rows = swa ? swa_rows : opt.n_ctx;

        if (kv_grow && !swa) {
            if (kv_vmm.empty()) {
                kv_vmm.resize((size_t) n_load);
                pool_vmm.resize((size_t) n_load);
            }
            const size_t kvb = (size_t) l.kv_rows * (size_t) k_gqa * 2;
            if (!vmm_reserve(kv_vmm[(size_t) il], g.dev, kvb, err) ||
                !vmm_reserve(pool_vmm[(size_t) il], g.dev, kvb, err))
                return false;
            l.k_cache = reinterpret_cast<uint16_t*>(kv_vmm[(size_t) il].va);
            l.v_cache = reinterpret_cast<uint16_t*>(pool_vmm[(size_t) il].va);
        } else {
            if (!(l.k_cache = g.dalloc<uint16_t>((size_t) (l.kv_rows * k_gqa), err)) ||
                !(l.v_cache = g.dalloc<uint16_t>((size_t) (l.kv_rows * k_gqa), err)))
                return false;
            state_bytes += (uint64_t) l.kv_rows * (uint64_t) k_gqa * 4;
        }

        if (!(l.ik_conv_k = g.dalloc<float>((size_t) (k_gqa * P), err)) ||
            !(l.ik_conv_v = g.dalloc<float>((size_t) (k_gqa * P), err)) ||
            !(l.ik_conv_ao = g.dalloc<float>((size_t) (n * P), err)) ||
            !(l.ik_conv_fo = g.dalloc<float>((size_t) (n * P), err)))
            return false;
        state_bytes += (uint64_t) (2 * k_gqa + 2 * n) * (uint64_t) P * sizeof(float);

        if (need_rb) {
            if (!(l.ik_conv_k_prev = g.dalloc<float>((size_t) (k_gqa * P), err)) ||
                !(l.ik_conv_v_prev = g.dalloc<float>((size_t) (k_gqa * P), err)) ||
                !(l.ik_conv_ao_prev = g.dalloc<float>((size_t) (n * P), err)) ||
                !(l.ik_conv_fo_prev = g.dalloc<float>((size_t) (n * P), err)) ||
                !(l.ik_conv_k_in = g.dalloc<float>((size_t) (rb_T * k_gqa), err)) ||
                !(l.ik_conv_v_in = g.dalloc<float>((size_t) (rb_T * k_gqa), err)) ||
                !(l.ik_conv_ao_in = g.dalloc<float>((size_t) (rb_T * n), err)) ||
                !(l.ik_conv_fo_in = g.dalloc<float>((size_t) (rb_T * n), err)))
                return false;
            state_bytes += (uint64_t) (2 * k_gqa + 2 * n) * (uint64_t) (P + rb_T) * sizeof(float);
        }
    }

    if (kv_grow) {
        const char* s_env = ssd_policy::ssd_env("KV_GROW_STEP");
        if (!s_env) s_env = std::getenv("STRATA_HY4_KV_GROW_STEP");
        kv_step = s_env && *s_env ? std::max<int64_t>(256, std::atoll(s_env)) : 16384;
        const char* i_env = ssd_policy::ssd_env("KV_GROW_INIT");
        if (!i_env) i_env = std::getenv("STRATA_HY4_KV_GROW_INIT");
        const int64_t init = std::min<int64_t>(opt.n_ctx, i_env && *i_env ? std::max<int64_t>(1024, std::atoll(i_env)) : 16384);
        if (!hy4_kv_ensure(init - 64, err)) return false;
        kv_rows_init = kv_rows_mapped;
        for (int64_t il = 0; il < n_load; ++il)
            if (!kv_vmm.empty() && kv_vmm[(size_t) il].va)
                state_bytes += kv_vmm[(size_t) il].mapped + pool_vmm[(size_t) il].mapped;
    }

    // BF16 widening scratch per stage for prompt GEMMs (attn_sink_proj, or BF16 projections)
    constexpr size_t kWidenMax = (size_t) 48 << 20;
    std::vector<size_t> need(stages.size(), 0);
    for (int64_t il = 0; il < n_load; ++il) {
        const Layer& l = L[(size_t) il];
        for (const DT* d : {&l.wq, &l.wk, &l.wv, &l.wo, &l.attn_gate, &l.ik_rel, &l.ik_sink_proj,
                            &l.ik_k_conv_proj, &l.ik_v_conv_proj, &l.gate_inp})
            if (d->d && (d->type == GGML_TYPE_BF16 || d->type == kDtFP8))
                need[(size_t) ldev[(size_t) il]] =
                    std::max(need[(size_t) ldev[(size_t) il]], std::min(kWidenMax, (size_t) d->n_in() * (size_t) d->n_out()));
    }
    for (size_t si = 0; si < stages.size(); ++si)
        if (need[si] > 0) {
            Stage& g = *stages[si];
            cudaSetDevice(g.dev);
            if (!(g.bf16_f32 = g.dalloc<float>(need[si], err))) return false;
            g.bf16_f32_n = need[si];
        }

    reset_dev_cache();
    if (opt.verbose)
        fprintf(stderr, "strata-x: decode state %.1f MiB for %lld positions (SWA ring %lld, %s%s)\n",
                state_bytes / 1048576.0, (long long) opt.n_ctx, (long long) swa_rows,
                kv_grow ? "global KV on demand" : "global KV static",
                need_rb ? ", conv rollback snapshots" : "");
    return true;
}

void Engine::Impl::inkling2_rollback(int n_keep) {
    for (auto& gp : stages) inkling2_rollback_stage(*gp, n_keep, false);
}

bool Engine::Impl::inkling2_conv_save_stage(Stage& g, int T0, std::string& err) {
    const int nc = (int) hp.d_conv;
    const int P = nc - 1;
    const int n = (int) hp.n_embd;
    size_t need = 0;
    for (int64_t il = g.lb; il < g.le; ++il) {
        if (!L[(size_t) il].ik_conv_k_prev) continue;
        const size_t k_gqa = (size_t) (hp.n_kv(il) * hp.hd_k);
        need += (2 * k_gqa + 2 * (size_t) n) * ((size_t) P + (size_t) kTmax);
    }
    if (need == 0) return true;
    set_dev(g.dev);
    if (!g.pipe_ik_conv) {
        g.pipe_ik_conv = g.dalloc<float>(need, err);
        if (!g.pipe_ik_conv) return false;
        g.pipe_ik_conv_floats = need;
    }
    float* dst = g.pipe_ik_conv;
    const size_t t_copy = (size_t) std::clamp(T0, 0, kTmax);
    for (int64_t il = g.lb; il < g.le; ++il) {
        Layer& l = L[(size_t) il];
        if (!l.ik_conv_k_prev) continue;
        const size_t k_gqa = (size_t) (hp.n_kv(il) * hp.hd_k);
        auto save_one = [&](const float* prev, const float* in, size_t w) {
            cudaMemcpyAsync(dst, prev, w * (size_t) P * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
            if (t_copy > 0)
                cudaMemcpyAsync(dst + w * (size_t) P, in, w * t_copy * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
            dst += w * ((size_t) P + (size_t) kTmax);
        };
        save_one(l.ik_conv_k_prev, l.ik_conv_k_in, k_gqa);
        save_one(l.ik_conv_v_prev, l.ik_conv_v_in, k_gqa);
        save_one(l.ik_conv_ao_prev, l.ik_conv_ao_in, (size_t) n);
        save_one(l.ik_conv_fo_prev, l.ik_conv_fo_in, (size_t) n);
    }
    return true;
}

void Engine::Impl::inkling2_rollback_stage(Stage& g, int n_keep, bool from_pipe_save) {
    const int nc = (int) hp.d_conv;
    const int P = nc - 1;
    const int n = (int) hp.n_embd;
    set_dev(g.dev);
    const float* src = from_pipe_save ? g.pipe_ik_conv : nullptr;
    for (int64_t il = g.lb; il < g.le; ++il) {
        Layer& l = L[(size_t) il];
        if (!l.ik_conv_k_prev) continue;
        const int k_gqa = (int) (hp.n_kv(il) * hp.hd_k);
        if (from_pipe_save && src) {
            auto rb_one = [&](float* st_dst, int w) {
                const float* sp = src;
                const float* si = src + (size_t) w * (size_t) P;
                inkling2_short_conv_rollback(sp, si, st_dst, n_keep, w, nc, g.s);
                src += (size_t) w * ((size_t) P + (size_t) kTmax);
            };
            rb_one(l.ik_conv_k, k_gqa);
            rb_one(l.ik_conv_v, k_gqa);
            rb_one(l.ik_conv_ao, n);
            rb_one(l.ik_conv_fo, n);
        } else {
            inkling2_short_conv_rollback(l.ik_conv_k_prev, l.ik_conv_k_in, l.ik_conv_k, n_keep, k_gqa, nc, g.s);
            inkling2_short_conv_rollback(l.ik_conv_v_prev, l.ik_conv_v_in, l.ik_conv_v, n_keep, k_gqa, nc, g.s);
            inkling2_short_conv_rollback(l.ik_conv_ao_prev, l.ik_conv_ao_in, l.ik_conv_ao, n_keep, n, nc, g.s);
            inkling2_short_conv_rollback(l.ik_conv_fo_prev, l.ik_conv_fo_in, l.ik_conv_fo, n_keep, n, nc, g.s);
        }
    }
}

// ------------------------------------------------------------------ compute ops

void Stage::inkling2_tok_norm(int T, int64_t pos0) {
    const int n = (int) hp.n_embd;
    if (m.img.empty() || pos0 < 0) {
        rms_norm(R, m.tok_norm.f(), R, T, n, hp.rms_eps, s);
    } else {
        // Apply token_embd_norm only to text tokens; leave encoded image embeddings raw.
        for (int r0 = 0; r0 < T;) {
            const bool pic = m.image_row(pos0 + r0) != nullptr;
            int r1 = r0 + 1;
            while (r1 < T && (m.image_row(pos0 + r1) != nullptr) == pic) ++r1;
            if (!pic) rms_norm(R + (size_t) r0 * n, m.tok_norm.f(), R + (size_t) r0 * n, r1 - r0, n, hp.rms_eps, s);
            r0 = r1;
        }
    }
    probe("tok_norm", -1, R, n);
}

void Stage::inkling2_mix_in(int il, int T, const float* Rr, float* cur_r, bool attn) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd;
    const size_t row_off = (size_t) (Rr - R) / (size_t) n;
    const float* blk_r = ik_blk ? ik_blk + row_off * (size_t) ik_blk_stride * (size_t) n : nullptr;
    const bool fuse = ik_fuse_ops_on();
    if (attn) {
        const int n_blk = (int) hp.ik_blocks_before(il);
        if (hp.is_swa(il)) {
            if (l.ik_attn_res_q) {
                if (fuse) {
                    inkling2_attn_res_mix_norm(blk_r, Rr, l.ik_attn_res_q.f(), l.attn_norm.f(), nullptr, nullptr,
                                               cur_r, nullptr, nullptr, T, n, n_blk, ik_blk_stride, 1, 1e-6f, hp.rms_eps, s);
                } else {
                    inkling2_attn_res_mix(blk_r, Rr, l.ik_attn_res_q.f(), cur_r, T, n, n_blk, ik_blk_stride, 1, 1e-6f, s);
                    rms_norm(cur_r, l.attn_norm.f(), cur_r, T, n, hp.rms_eps, s);
                }
            } else {
                rms_norm(Rr, l.attn_norm.f(), cur_r, T, n, hp.rms_eps, s);
            }
        } else {
            float* mq = ik_mix;
            float* mk = ik_mix + (size_t) T * n;
            float* mv = ik_mix + (size_t) 2 * T * n;
            if (l.ik_attn_res_q) {
                if (fuse) {
                    inkling2_attn_res_mix_norm(blk_r, Rr, l.ik_attn_res_q.f(), l.ik_q_norm.f(), l.ik_k_norm.f(), l.ik_v_norm.f(),
                                               cur_r, mk, mv, T, n, n_blk, ik_blk_stride, 3, 1e-6f, hp.rms_eps, s);
                } else {
                    inkling2_attn_res_mix(blk_r, Rr, l.ik_attn_res_q.f(), ik_mix, T, n, n_blk, ik_blk_stride, 3, 1e-6f, s);
                    rms_norm(mq, l.ik_q_norm.f(), cur_r, T, n, hp.rms_eps, s);
                    rms_norm(mk, l.ik_k_norm.f(), mk, T, n, hp.rms_eps, s);
                    rms_norm(mv, l.ik_v_norm.f(), mv, T, n, hp.rms_eps, s);
                }
            } else {
                rms_norm(Rr, l.ik_q_norm.f(), cur_r, T, n, hp.rms_eps, s);
                rms_norm(Rr, l.ik_k_norm.f(), mk, T, n, hp.rms_eps, s);
                rms_norm(Rr, l.ik_v_norm.f(), mv, T, n, hp.rms_eps, s);
            }
        }
    } else {
        const int n_blk = (int) (il / hp.attn_res_block_size + 1);
        if (fuse) {
            inkling2_attn_res_mix_norm(blk_r, Rr, l.ik_ffn_res_q.f(), l.ffn_norm.f(), nullptr, nullptr,
                                       cur_r, nullptr, nullptr, T, n, n_blk, ik_blk_stride, 1, 1e-6f, hp.rms_eps, s);
        } else {
            inkling2_attn_res_mix(blk_r, Rr, l.ik_ffn_res_q.f(), cur_r, T, n, n_blk, ik_blk_stride, 1, 1e-6f, s);
            rms_norm(cur_r, l.ffn_norm.f(), cur_r, T, n, hp.rms_eps, s);
        }
    }
}

void Stage::inkling2_attn(int il, int64_t pos0, int T, const float* in, float* out_r, bool keep, float* fuse_R) {
    const Layer& l = L[(size_t) il];
    const bool swa = hp.is_swa(il);
    const int n = (int) hp.n_embd;
    const int H = (int) hp.H_of(il), Hkv = (int) hp.n_kv(il), D = (int) hp.hd_k;
    const int nr = (int) hp.n_rel, nc = (int) hp.d_conv;
    const int k_gqa = Hkv * D, q_dim = H * D;
    const bool rb = keep && l.ik_conv_k_prev != nullptr;
    const bool fuse = ik_fuse_ops_on() && !m.rec;
    const bool mma_on = ik_mma_gemv_on();

    auto ik_proj = [&](const DT& w, const float* x, const void* xq_, float* y) {
        if (w.type == 0 || w.type == GGML_TYPE_BF16 || w.type == kDtFP8) {
            gemv_dt(w, x, y, (int) w.n_in(), (int) w.n_out(), T);
        } else if (mma_on && T >= 2 && T <= kTmax && w.type == GGML_TYPE_Q6_K &&
                   inkling2_q6k_mma(w.d, xq_, y, (int) w.n_in(), (int) w.n_out(), T, s)) {
            return;
        } else if (mma_on && T >= 3 && T <= kTmax && w.type == GGML_TYPE_Q8_0 &&
                   q8_mma_w(w.d, xq_, y, (int) w.n_in(), (int) w.n_out(), T, s)) {
            return;
        } else {
            pj(w, x, xq_, y, T);
        }
    };
    auto needs_xq = [&](const DT& w) -> bool {
        return ik_needs_q(w) && (T <= kTmax || !mmq_ok(w));
    };

    // Q, R, gate, sinks (and K/V on SWA) all read `in` (inputs[0]).
    if (needs_xq(l.wq) || needs_xq(l.ik_rel) || needs_xq(l.attn_gate) || needs_xq(l.ik_sink_proj) ||
        (swa && (needs_xq(l.wk) || needs_xq(l.wv))))
        quant(in, xq, n, T);

    ik_proj(l.wq, in, xq, ik_q);
    ik_proj(l.ik_rel, in, xq, ik_r);
    ik_proj(l.attn_gate, in, xq, ik_gate);
    ik_proj(l.ik_sink_proj, in, xq, ik_sinks);

    if (swa) {
        ik_proj(l.wk, in, xq, ik_k);
        ik_proj(l.wv, in, xq, ik_v);
        if (fuse && nc == 4) {
            inkling2_short_conv_pair(ik_k, l.ik_k_conv.f(), l.ik_conv_k, rb ? l.ik_conv_k_prev : nullptr, rb ? l.ik_conv_k_in : nullptr,
                                     ik_v, l.ik_v_conv.f(), l.ik_conv_v, rb ? l.ik_conv_v_prev : nullptr, rb ? l.ik_conv_v_in : nullptr,
                                     T, k_gqa, nc, s);
        } else {
            inkling2_short_conv(ik_k, l.ik_k_conv.f(), nullptr, l.ik_conv_k, ik_k, T, k_gqa, nc, 0,
                                rb ? l.ik_conv_k_prev : nullptr, rb ? l.ik_conv_k_in : nullptr, s);
            inkling2_short_conv(ik_v, l.ik_v_conv.f(), nullptr, l.ik_conv_v, ik_v, T, k_gqa, nc, 0,
                                rb ? l.ik_conv_v_prev : nullptr, rb ? l.ik_conv_v_in : nullptr, s);
        }
    } else {
        const float* in_k = ik_mix + (size_t) T * n;
        const float* in_v = ik_mix + (size_t) 2 * T * n;
        if (needs_xq(l.wk) || needs_xq(l.ik_k_conv_proj)) quant(in_k, xq, n, T);
        ik_proj(l.wk, in_k, xq, ik_k);
        ik_proj(l.ik_k_conv_proj, in_k, xq, ik_dyn);
        inkling2_short_conv(ik_k, l.ik_k_conv.f(), ik_dyn, l.ik_conv_k, ik_k, T, k_gqa, nc, Hkv,
                            rb ? l.ik_conv_k_prev : nullptr, rb ? l.ik_conv_k_in : nullptr, s);

        if (needs_xq(l.wv) || needs_xq(l.ik_v_conv_proj)) quant(in_v, xq, n, T);
        ik_proj(l.wv, in_v, xq, ik_v);
        ik_proj(l.ik_v_conv_proj, in_v, xq, ik_dyn);
        inkling2_short_conv(ik_v, l.ik_v_conv.f(), ik_dyn, l.ik_conv_v, ik_v, T, k_gqa, nc, Hkv,
                            rb ? l.ik_conv_v_prev : nullptr, rb ? l.ik_conv_v_in : nullptr, s);
    }

    // L2-clip Q, K, R (with learned scales on Q and R), unit RMSNorm V, log-scale Q/R on global layers, and store KV.
    const float alpha = swa ? 0.0f : hp.f_log_scale_alpha;
    if (fuse && D <= 256 && nr <= 32) {
        inkling2_clip_tau_vnorm_kvstore(ik_q, l.ik_q_clip.f(), ik_r, l.ik_rel_clip.f(), ik_k, ik_v,
                                        l.k_cache, l.v_cache, T, H, Hkv, D, nr, hp.f_qk_clip, hp.f_rel_clip,
                                        hp.rms_eps, l.kv_rows, swa, pos0, gpos, hp.n_log_scale_floor, alpha, s);
    } else {
        inkling2_clip_and_tau(ik_q, l.ik_q_clip.f(), T, H, D, hp.f_qk_clip, pos0, gpos, hp.n_log_scale_floor, alpha, s);
        inkling2_clip_and_tau(ik_k, nullptr, T, Hkv, D, hp.f_qk_clip, pos0, gpos, 1, 0.0f, s);
        inkling2_v_rms_norm(ik_v, T, Hkv, D, hp.rms_eps, s);
        inkling2_clip_and_tau(ik_r, l.ik_rel_clip.f(), T, H, nr, hp.f_rel_clip, pos0, gpos, hp.n_log_scale_floor, alpha, s);

        probe("Qcur", il, ik_q, D, H);
        probe("Kcur", il, ik_k, D, Hkv);
        probe("Vcur", il, ik_v, D, Hkv);
        probe("Rcur", il, ik_r, nr, H);

        inkling2_kv_store(ik_k, ik_v, l.k_cache, l.v_cache, T, Hkv, D, l.kv_rows, swa, pos0, gpos, s);
    }

    const int chunks = (T <= kTmax && ik_part) ? (swa ? std::min(m.ik_chunks, 16) : m.ik_chunks) : 1;
    inkling2_attend_w(ik_q, ik_r, ik_sinks, l.ik_rel_bias.f(), l.k_cache, l.v_cache, l.kv_rows, H, Hkv, D, nr,
                      (int) hp.ik_rel_extent(il), swa ? (int) hp.n_swa : 0, 1.0f / std::sqrt((float) D),
                      ik_att, chunks > 1 ? ik_part : nullptr, chunks, pos0, T, s, gpos);

    const bool wo_needs_xq = (T <= kTmax || !mmq_ok(l.wo)) && ik_needs_q(l.wo);
    if (fuse && wo_needs_xq && (T * q_dim) % 32 == 0) {
        inkling2_attn_gate_mul_quant(ik_att, ik_gate, xq, T * q_dim, s);
    } else {
        inkling2_attn_gate_mul(ik_att, ik_gate, T * q_dim, s);
        if (wo_needs_xq) quant(ik_att, xq, q_dim, T);
    }
    ik_proj(l.wo, ik_att, xq, out_r);

    if (fuse_R != nullptr) {
        if (fuse && nc == 4) {
            float* blk_dst = nullptr;
            int blk_idx = 0;
            if (il % hp.attn_res_block_size == 0) {
                const size_t row_off = (size_t) (fuse_R - R) / (size_t) n;
                blk_dst = ik_blk + row_off * (size_t) ik_blk_stride * (size_t) n;
                blk_idx = (int) (il / hp.attn_res_block_size);
            }
            inkling2_short_conv_mix_out(out_r, l.ik_attn_post_conv.f(), l.ik_conv_ao, fuse_R, blk_dst, T, n, nc,
                                        blk_idx, ik_blk_stride, rb ? l.ik_conv_ao_prev : nullptr,
                                        rb ? l.ik_conv_ao_in : nullptr, s);
        } else {
            inkling2_short_conv(out_r, l.ik_attn_post_conv.f(), nullptr, l.ik_conv_ao, out_r, T, n, nc, 0,
                                rb ? l.ik_conv_ao_prev : nullptr, rb ? l.ik_conv_ao_in : nullptr, s);
            if (il % hp.attn_res_block_size != 0) probe("attn_out", il, out_r, n);
            inkling2_mix_out(il, T, out_r, fuse_R, true);
            probe("ffn_inp", il, fuse_R, n);
        }
        return;
    }

    inkling2_short_conv(out_r, l.ik_attn_post_conv.f(), nullptr, l.ik_conv_ao, out_r, T, n, nc, 0,
                        rb ? l.ik_conv_ao_prev : nullptr, rb ? l.ik_conv_ao_in : nullptr, s);
    if (il % hp.attn_res_block_size != 0) probe("attn_out", il, out_r, n);
}

void Stage::inkling2_mix_out(int il, int T, const float* x, float* Rr, bool attn) {
    const int n = (int) hp.n_embd;
    if (attn) {
        if (il % hp.attn_res_block_size == 0) {
            const size_t row_off = (size_t) (Rr - R) / (size_t) n;
            float* blk_r = ik_blk + row_off * (size_t) ik_blk_stride * (size_t) n;
            inkling2_push_block(Rr, blk_r, T, n, (int) (il / hp.attn_res_block_size), ik_blk_stride, s);
            store_mapped(x, Rr, (size_t) T * n, s);
        } else {
            add_f32(Rr, x, Rr, T * n, s);
        }
    } else {
        add_f32(Rr, x, Rr, T * n, s);
    }
}

void Stage::inkling2_post_ffn(int il, int T, float* out_r, bool keep) {
    const Layer& l = L[(size_t) il];
    const bool rb = keep && l.ik_conv_fo_prev != nullptr;
    inkling2_short_conv(out_r, l.ik_ffn_post_conv.f(), nullptr, l.ik_conv_fo, out_r, T, (int) hp.n_embd,
                        (int) hp.d_conv, 0, rb ? l.ik_conv_fo_prev : nullptr, rb ? l.ik_conv_fo_in : nullptr, s);
    probe("ffn_out", il, out_r, hp.n_embd);
}

void Stage::inkling2_post_ffn_mix_out(int il, int T, const float* out_r, float* Rr, bool keep) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, nc = (int) hp.d_conv;
    const bool rb = keep && l.ik_conv_fo_prev != nullptr;
    if (ik_fuse_ops_on() && !m.rec && nc == 4) {
        inkling2_short_conv_mix_out(out_r, l.ik_ffn_post_conv.f(), l.ik_conv_fo, Rr, nullptr, T, n, nc, 0, 0,
                                    rb ? l.ik_conv_fo_prev : nullptr, rb ? l.ik_conv_fo_in : nullptr, s);
    } else {
        inkling2_post_ffn(il, T, const_cast<float*>(out_r), keep);
        inkling2_mix_out(il, T, out_r, Rr, false);
    }
}

void Stage::inkling2_head_pre(int T) {
    const int n = (int) hp.n_embd;
    const int n_blk = (int) hp.ik_max_blocks();
    if (ik_fuse_ops_on()) {
        inkling2_attn_res_mix_norm(ik_blk, R, m.output_res_query.f(), m.output_norm.f(), nullptr, nullptr,
                                   h, nullptr, nullptr, T, n, n_blk, ik_blk_stride, 1, 1e-6f, hp.rms_eps, s);
    } else {
        inkling2_attn_res_mix(ik_blk, R, m.output_res_query.f(), h, T, n, n_blk, ik_blk_stride, 1, 1e-6f, s);
        rms_norm(h, m.output_norm.f(), h, T, n, hp.rms_eps, s);
    }
}

}  // namespace strata::x
