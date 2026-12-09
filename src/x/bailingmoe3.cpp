// src/x/bailingmoe3.cpp - Ling-3 / BailingMoE3 (GGUF arch bailingmoe3) in strata-x.
//
// Architecture (inclusionAI/Ling-3.1-flash text backbone, llama.cpp/src/models/bailingmoe3.cpp):
//   * 72 trunk layers (+ optional 1-layer NextN MTP at blk.72):
//     - 63 KDA linear-attention layers (head_count_kv[il] == 0): direct f_a / g_a (no LoRA bottleneck unless f_b/g_b
//       are present), positive ssm_a with safe_gate = lb * sigmoid((g + dt_bias) * A), causal depthwise conv1d + SiLU
//       on Q/K/V, L2-normed Q (1/sqrt(D)) & K, diagonal KDA recurrence, RMSNorm + sigmoid output gate.
//     - 9 full-context Gated MLA layers (head_count_kv[il] != 0, plus blk.72 MTP): q_a/norm/q_b (or direct wq if
//       q_lora == 0), kv_a_mqa -> [512 normed latent | 64 NORM-RoPE k_pe] stored in FP16 [rows, 576] cache,
//       absorbed wk_b [128, 512, 64] & wv_b [512, 128, 64], causal full-context attention (scale = 1/sqrt(192)),
//       head-wise scalar sigmoid output gate attn_gate [n_embd, 64] broadcast across Dv=128.
//   * Plain pre-norm residual stream (hc = 1).
//   * 4 leading dense SwiGLU FFN layers (blk.0..3), 68 MoE layers (blk.4..71) + MTP MoE (blk.72):
//     - 512 routed experts, top-8 with grouped top-k sigmoid routing (8 groups, top-4 groups by sum of top-2 scores),
//       bias-assisted selection, unbiased normalized weights * 2.5, 1 shared expert, post-SiLU SwiGLU clamp on layers
//       where swiglu_clamp_{exp,shexp}[il] > 0.
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/x/bailingmoe3_kernels.hpp"
#include "strata/x/hy4_kernels.hpp"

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
constexpr int64_t kRow = 576;   ///< absorbed MLA cache row: 512 latent + 64 RoPE

bool b3_kv_grow_env(int64_t n_ctx) {
    if (n_ctx <= 16384) return false;
    if (const char* e = ssd_policy::ssd_env("KV_GROW"); e && e[0] == '0') return false;
    if (const char* e = std::getenv("STRATA_B3_KV_GROW"); e && e[0] == '0') return false;
    return true;
}
}  // namespace

// ------------------------------------------------------------------ hparams

bool Engine::Impl::load_hparams_bailingmoe3(std::string& err) {
    const strata::GgufFile& m = gm->meta();
    const std::string pre = "bailingmoe3.";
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
    auto per_layer_f = [&](const char* k, std::vector<float>& dst) -> bool {
        const strata::MetaValue* v = get(k);
        if (!v) {
            dst.assign((size_t) hp.n_layer_all, 0.0f);
            return true;
        }
        if (v->type != strata::MetaType::ARRAY) {
            dst.assign((size_t) hp.n_layer_all, (float) v->num());
            return true;
        }
        if ((int64_t) v->count < hp.n_layer_all) return fail(err, pre + k + " shorter than block_count");
        if (v->items.size() == v->count) {
            dst.clear();
            for (int64_t il = 0; il < hp.n_layer_all; ++il) dst.push_back((float) v->items[(size_t) il].num());
            return true;
        }
        // GGUF reader caps inline samples at 64 items; read full F32 array directly from metadata stream if longer.
        const std::vector<float> all = m.floats(*v);
        if ((int64_t) all.size() < hp.n_layer_all) return fail(err, pre + k + ": failed reading float array");
        dst.assign(all.begin(), all.begin() + hp.n_layer_all);
        return true;
    };

    Hparams& h = hp;
    h.arch = Arch::bailingmoe3;
    h.hc = 1;
    h.n_dense = 0;
    int64_t nextn = 0;
    int64_t n_shared = 1;
    int64_t gating_fn = 2;
    if (!u("embedding_length", h.n_embd) || !u("block_count", h.n_layer_all) ||
        !u("feed_forward_length", h.n_ff) || !u("attention.head_count", h.n_head) ||
        !u("expert_count", h.n_expert) || !u("expert_used_count", h.n_used) ||
        !u("expert_feed_forward_length", h.n_ff_exp) ||
        !u("attention.kv_lora_rank", h.kv_lora) || !u("attention.key_length_mla", h.k_mla) ||
        !u("attention.value_length_mla", h.v_mla) || !u("rope.dimension_count", h.n_rot) ||
        !u("ssm.conv_kernel", h.d_conv) || !u("kda.head_dim", h.hd_kda))
        return false;
    u("nextn_predict_layers", nextn, false);
    u("leading_dense_block_count", h.n_dense, false);
    u("attention.q_lora_rank", h.q_lora, false);
    u("expert_group_count", h.n_exp_group, false);
    u("expert_group_used_count", h.n_exp_group_used, false);
    u("expert_shared_count", n_shared, false);
    u("expert_gating_func", gating_fn, false);
    h.n_ff_shexp = h.n_ff_exp;
    u("expert_shared_feed_forward_length", h.n_ff_shexp, false);
    if (!u("vocab_size", h.n_vocab, false) || h.n_vocab <= 0) {
        size_t sh = 0;
        const strata::TensorInfo* te = gm->find("token_embd.weight", &sh);
        if (!te || te->shape.size() < 2) return fail(err, "bailingmoe3: missing vocab_size and token_embd.weight");
        h.n_vocab = (int64_t) te->shape[1];
    }
    if (gating_fn != 2) return fail(err, "bailingmoe3: expert_gating_func is not sigmoid (2)");
    h.n_layer = h.n_layer_all - nextn;
    h.shexp = n_shared > 0;
    if (h.n_layer <= 0 || nextn < 0 || nextn > 1)
        return fail(err, "bailingmoe3: unsupported block_count / nextn_predict_layers");

    if (!f("attention.layer_norm_rms_epsilon", h.rms_eps, 1e-6f, true) ||
        !f("rope.freq_base", h.rope_base, 6000000.0f, true) ||
        !f("expert_weights_scale", h.ew_scale, 1.0f, false))
        return false;
    if (!std::isfinite(h.rms_eps) || h.rms_eps <= 0.0f || !std::isfinite(h.rope_base) || h.rope_base <= 0.0f ||
        !std::isfinite(h.ew_scale) || h.ew_scale <= 0.0f)
        return fail(err, "bailingmoe3: invalid rms_eps / rope_base / expert_weights_scale");
    if (const strata::MetaValue* v = get("rope.dimension_sections")) {
        const std::vector<int64_t> sec = v->type == strata::MetaType::ARRAY ? m.ints(*v) : std::vector<int64_t>{};
        const bool ok_8_12_12 = (sec.size() == 3 && sec[0] == 8 && sec[1] == 12 && sec[2] == 12) ||
                                (sec.size() == 4 && sec[0] == 8 && sec[1] == 12 && sec[2] == 12 && sec[3] == 0);
        if (!ok_8_12_12)
            return fail(err, "bailingmoe3: only M-RoPE dimension_sections [8, 12, 12] is supported");
    }
    std::string rope_type = "none";
    if (const strata::MetaValue* v = get("rope.scaling.type"); v && v->type == strata::MetaType::STRING && !v->s.empty())
        rope_type = v->s;
    float yarn_factor = 1.0f;
    f("rope.scaling.factor", yarn_factor, 1.0f, false);
    if (rope_type != "none" && rope_type != "yarn")
        return fail(err, "bailingmoe3: rope.scaling.type '" + rope_type + "' is not supported (none or yarn)");
    if (rope_type == "none" && yarn_factor != 1.0f)
        return fail(err, "bailingmoe3: rope.scaling.factor != 1.0 requires rope.scaling.type == yarn");

    // Opt-in runtime YaRN override (matching inclusionAI/Ling-3.2-flash 1M SGLang config:
    // STRATA_B3_YARN_FACTOR=4, orig=262144, beta_fast=32, beta_slow=1, mscale=1, mscale_all_dim=0).
    // Off by default so native 256K stays byte-identical.
    double orig_ctx = 262144.0;
    if (const strata::MetaValue* v = get("context_length"); v && v->is_num() && v->num() > 0)
        orig_ctx = v->num();
    if (const strata::MetaValue* v = get("rope.scaling.original_context_length"); v && v->is_num() && v->num() > 0)
        orig_ctx = v->num();
    double beta_fast = 32.0, beta_slow = 1.0, mscale = 1.0, mscale_all = 0.0;
    {
        float bf = 32.0f, bs = 1.0f, ms = 1.0f, msa = 0.0f;
        f("rope.scaling.yarn_beta_fast", bf, 32.0f, false);
        f("rope.scaling.yarn_beta_slow", bs, 1.0f, false);
        f("rope.scaling.mscale", ms, 1.0f, false);
        f("rope.scaling.mscale_all_dim", msa, 0.0f, false);
        beta_fast = bf;
        beta_slow = bs;
        mscale = ms;
        mscale_all = msa;
    }
    auto env_double = [](const char* k, double& dst) -> bool {
        const char* e = std::getenv(k);
        if (!e || !*e) return true;
        char* end = nullptr;
        const double v = std::strtod(e, &end);
        if (!end || *end != '\0' || !std::isfinite(v)) return false;
        dst = v;
        return true;
    };
    double yf = (double) yarn_factor;
    if (!env_double("STRATA_B3_YARN_FACTOR", yf) || !env_double("STRATA_B3_YARN_ORIG_CTX", orig_ctx) ||
        !env_double("STRATA_B3_YARN_BETA_FAST", beta_fast) || !env_double("STRATA_B3_YARN_BETA_SLOW", beta_slow) ||
        !env_double("STRATA_B3_YARN_MSCALE", mscale) || !env_double("STRATA_B3_YARN_MSCALE_ALL", mscale_all))
        return fail(err, "bailingmoe3: invalid STRATA_B3_YARN_* value");
    if (yf < 1.0 || orig_ctx < 1.0 || beta_fast <= 0.0 || beta_slow <= 0.0)
        return fail(err, "bailingmoe3: invalid YaRN parameters (factor >= 1, orig_ctx >= 1, betas > 0)");
    b3_yarn_on = false;
    b3_yarn_attn_scale = 1.0f;
    b3_yarn_qk_scale = 1.0f;
    b3_yarn_inv_freq.clear();
    if (yf > 1.0) {
        // Exact match to transformers ROPE_INIT_FUNCTIONS["yarn"] (_compute_yarn_parameters, truncate=True)
        // and BailingMoeV3MultiLatentAttention mscale_all_dim handling.
        constexpr double kTwoPi = 6.28318530717958647692;
        const int dim = (int) h.n_rot;
        const int half = dim / 2;
        const double base = (double) h.rope_base;
        auto corr_dim = [&](double n_rot) {
            return (dim * std::log(orig_ctx / (n_rot * kTwoPi))) / (2.0 * std::log(base));
        };
        double low = std::max(0.0, std::floor(corr_dim(beta_fast)));
        double high = std::min((double) (dim - 1), std::ceil(corr_dim(beta_slow)));
        if (low == high) high += 0.001;
        b3_yarn_inv_freq.resize((size_t) half);
        for (int k = 0; k < half; ++k) {
            const double pos_freq = std::pow(base, (2.0 * k) / (double) dim);
            const double inv_extrap = 1.0 / pos_freq;
            const double inv_interp = 1.0 / (yf * pos_freq);
            const double ramp = std::clamp(((double) k - low) / (high - low), 0.0, 1.0);
            const double extrap_f = 1.0 - ramp;
            b3_yarn_inv_freq[(size_t) k] = (float) (inv_interp * (1.0 - extrap_f) + inv_extrap * extrap_f);
        }
        auto get_mscale = [](double sc, double ms) { return sc <= 1.0 ? 1.0 : 0.1 * ms * std::log(sc) + 1.0; };
        if (mscale != 0.0 && mscale_all != 0.0) {
            b3_yarn_attn_scale = (float) (get_mscale(yf, mscale) / get_mscale(yf, mscale_all));
        } else {
            b3_yarn_attn_scale = (float) get_mscale(yf, 1.0);
        }
        if (mscale_all != 0.0) {
            const double ma = get_mscale(yf, mscale_all);
            b3_yarn_qk_scale = (float) (ma * ma);
        }
        b3_yarn_on = true;
        h.rope_scale = (float) (1.0 / yf);
        h.n_ctx_orig = (int64_t) std::llround(orig_ctx);
        if (opt.verbose)
            fprintf(stderr, "strata-x: bailingmoe3 YaRN %.2fx (orig %lld -> %lld, low %.0f, high %.0f, attn_scale %.6f, qk_scale %.6f)\n",
                    yf, (long long) h.n_ctx_orig, (long long) std::llround(orig_ctx * yf), low, high,
                    b3_yarn_attn_scale, b3_yarn_qk_scale);
    }
    h.ew_norm = true;
    if (const strata::MetaValue* v = get("expert_weights_norm")) h.ew_norm = v->u != 0;
    bool safe_gate = true;
    if (const strata::MetaValue* v = get("kda.safe_gate")) safe_gate = v->u != 0;
    float gate_lb = -5.0f;
    f("kda.gate_lower_bound", gate_lb, -5.0f, false);
    if (!safe_gate || !std::isfinite(gate_lb) || gate_lb >= 0.0f)
        return fail(err, "bailingmoe3: requires kda.safe_gate=true and kda.gate_lower_bound < 0");
    h.kda_lb = gate_lb;
    if (const strata::MetaValue* v = m.get("tokenizer.ggml.eos_token_id")) h.eos_id = (int64_t) v->num();

    if (!per_layer_i("attention.head_count_kv", h.head_kv, true)) return false;
    if (!per_layer_f("swiglu_clamp_exp", h.clamp_exp)) return false;
    if (!per_layer_f("swiglu_clamp_shexp", h.clamp_sh)) return false;

    // Validate kernel geometry
    if (h.hd_kda != 128) return fail(err, "bailingmoe3: expected kda.head_dim == 128");
    if (h.kv_lora != 512 || h.n_rot != 64 || h.k_mla <= h.n_rot)
        return fail(err, "bailingmoe3: expected kv_lora=512, n_rot=64, k_mla > 64");
    if (h.n_head % 16 != 0) return fail(err, "bailingmoe3: attention.head_count must be a multiple of 16");
    if (h.n_exp_group > 1 && (h.n_expert % h.n_exp_group != 0 || h.n_exp_group > 32 ||
                              h.n_exp_group_used < 1 || h.n_exp_group_used > h.n_exp_group))
        return fail(err, "bailingmoe3: invalid expert_group_count / expert_group_used_count");
    return true;
}

// ------------------------------------------------------------------ tensor binding

bool Engine::Impl::bind_layers_bailingmoe3(std::string& err) {
    auto get = [&](const std::string& name, DT& d, bool required) -> bool {
        auto it = t.find(name);
        if (it == t.end()) {
            if (required) return fail(err, "bailingmoe3: missing tensor " + name);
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

    const int64_t n = hp.n_embd, H = hp.n_head, D = hp.hd_kda, din = H * D;
    const int64_t Lq = hp.q_lora, Lkv = hp.kv_lora, Dk = hp.k_mla, Dv = hp.v_mla, Dn = Dk - hp.n_rot;
    const int64_t E = hp.n_expert;

    if (!get("output_norm.weight", output_norm, true) || !f32(output_norm, "output_norm.weight", n)) return false;
    if (head_lo > 0) {
        if (!bind_head_split(err)) return false;
    } else {
        if (!get("output.weight", output, false)) return false;
        if (!output && !get("token_embd.weight", output, true)) return false;
        if (!proj_ok(output, "output.weight") || !shape(output, "output.weight", n, hp.n_vocab)) return false;
    }

    L.resize((size_t) n_load);
    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        auto nm = [&](const char* sfx) { return "blk." + std::to_string(il) + "." + sfx; };
        if (!get(nm("attn_norm.weight"), l.attn_norm, true) || !f32(l.attn_norm, nm("attn_norm.weight"), n) ||
            !get(nm("ffn_norm.weight"), l.ffn_norm, true) || !f32(l.ffn_norm, nm("ffn_norm.weight"), n))
            return false;

        if (hp.is_bailing_kda(il)) {
            bool ok = get(nm("attn_q.weight"), l.wq, true) && get(nm("attn_k.weight"), l.wk, true) &&
                      get(nm("attn_v.weight"), l.wv, true) && get(nm("attn_output.weight"), l.wo, true) &&
                      get(nm("ssm_conv1d_q.weight"), l.conv_q, true) &&
                      get(nm("ssm_conv1d_k.weight"), l.conv_k, true) &&
                      get(nm("ssm_conv1d_v.weight"), l.conv_v, true) &&
                      get(nm("ssm_f_a.weight"), l.f_a, true) && get(nm("ssm_f_b.weight"), l.f_b, false) &&
                      get(nm("ssm_g_a.weight"), l.g_a, true) && get(nm("ssm_g_b.weight"), l.g_b, false) &&
                      get(nm("ssm_beta.weight"), l.beta, true) && get(nm("ssm_a"), l.a, true) &&
                      get(nm("ssm_dt.bias"), l.dt_b, true) && get(nm("ssm_norm.weight"), l.o_norm, true);
            if (!ok) return false;
            for (const auto& [d, what] : {std::pair<const DT*, const char*>{&l.wq, "attn_q"},
                                          {&l.wk, "attn_k"}, {&l.wv, "attn_v"}, {&l.wo, "attn_output"},
                                          {&l.f_a, "ssm_f_a"}, {&l.g_a, "ssm_g_a"}, {&l.beta, "ssm_beta"}})
                if (!proj_ok(*d, nm(what))) return false;
            if ((l.f_b && !proj_ok(l.f_b, nm("ssm_f_b"))) || (l.g_b && !proj_ok(l.g_b, nm("ssm_g_b")))) return false;
            if (!shape(l.wq, nm("attn_q"), n, din) || !shape(l.wk, nm("attn_k"), n, din) ||
                !shape(l.wv, nm("attn_v"), n, din) || !shape(l.wo, nm("attn_output"), din, n) ||
                !shape(l.beta, nm("ssm_beta"), n, H))
                return false;
            if (l.f_b) {
                if (!shape(l.f_a, nm("ssm_f_a"), n, D) || !shape(l.f_b, nm("ssm_f_b"), D, din)) return false;
            } else if (!shape(l.f_a, nm("ssm_f_a"), n, din)) {
                return false;
            }
            if (l.g_b) {
                if (!shape(l.g_a, nm("ssm_g_a"), n, D) || !shape(l.g_b, nm("ssm_g_b"), D, din)) return false;
            } else if (!shape(l.g_a, nm("ssm_g_a"), n, din)) {
                return false;
            }
            if (!f32(l.conv_q, nm("ssm_conv1d_q"), hp.d_conv * din) ||
                !f32(l.conv_k, nm("ssm_conv1d_k"), hp.d_conv * din) ||
                !f32(l.conv_v, nm("ssm_conv1d_v"), hp.d_conv * din) ||
                !f32(l.a, nm("ssm_a"), H) || !f32(l.dt_b, nm("ssm_dt.bias"), din) ||
                !f32(l.o_norm, nm("ssm_norm"), D))
                return false;
        } else {
            // Gated full-context MLA (trunk il % 8 == 7 or blk.72 MTP)
            bool ok = true;
            if (Lq > 0) {
                ok = ok && get(nm("attn_q_a.weight"), l.q_a, true) &&
                     get(nm("attn_q_a_norm.weight"), l.q_a_norm, true) &&
                     get(nm("attn_q_b.weight"), l.q_b, true);
            } else {
                ok = ok && get(nm("attn_q.weight"), l.wq, true);
            }
            ok = ok && get(nm("attn_kv_a_mqa.weight"), l.kv_a, true) &&
                 get(nm("attn_kv_a_norm.weight"), l.kv_a_norm, true) &&
                 get(nm("attn_k_b.weight"), l.k_b, true) &&
                 get(nm("attn_v_b.weight"), l.v_b, true) &&
                 get(nm("attn_gate.weight"), l.attn_gate, true) &&
                 get(nm("attn_output.weight"), l.wo, true);
            if (!ok) return false;
            if (Lq > 0) {
                if (!proj_ok(l.q_a, nm("attn_q_a")) || !proj_ok(l.q_b, nm("attn_q_b")) ||
                    !shape(l.q_a, nm("attn_q_a"), n, Lq) || !f32(l.q_a_norm, nm("attn_q_a_norm"), Lq) ||
                    !shape(l.q_b, nm("attn_q_b"), Lq, H * Dk))
                    return false;
            } else {
                if (!proj_ok(l.wq, nm("attn_q")) || !shape(l.wq, nm("attn_q"), n, H * Dk)) return false;
            }
            if (!proj_ok(l.kv_a, nm("attn_kv_a_mqa")) || !shape(l.kv_a, nm("attn_kv_a_mqa"), n, Lkv + hp.n_rot) ||
                !f32(l.kv_a_norm, nm("attn_kv_a_norm"), Lkv) ||
                !proj_ok(l.k_b, nm("attn_k_b")) || !proj_ok(l.v_b, nm("attn_v_b")) ||
                l.k_b.ne[0] != Dn || l.k_b.ne[1] != Lkv || l.k_b.ne[2] != H ||
                l.v_b.ne[0] != Lkv || l.v_b.ne[1] != Dv || l.v_b.ne[2] != H ||
                !proj_ok(l.attn_gate, nm("attn_gate")) || !shape(l.attn_gate, nm("attn_gate"), n, H) ||
                !proj_ok(l.wo, nm("attn_output")) || !shape(l.wo, nm("attn_output"), H * Dv, n))
                return false;
        }

        if (il < hp.n_dense) {
            if (!get(nm("ffn_gate.weight"), l.ffn_gate, true) ||
                !get(nm("ffn_up.weight"), l.ffn_up, true) ||
                !get(nm("ffn_down.weight"), l.ffn_down, true))
                return false;
            if (!proj_ok(l.ffn_gate, nm("ffn_gate")) || !proj_ok(l.ffn_up, nm("ffn_up")) ||
                !proj_ok(l.ffn_down, nm("ffn_down")) ||
                !shape(l.ffn_gate, nm("ffn_gate"), n, hp.n_ff) || !shape(l.ffn_up, nm("ffn_up"), n, hp.n_ff) ||
                !shape(l.ffn_down, nm("ffn_down"), hp.n_ff, n))
                return false;
        } else {
            if (!get(nm("ffn_gate_inp.weight"), l.gate_inp, true) ||
                !get(nm("exp_probs_b.bias"), l.probs_b, true))
                return false;
            if ((l.gate_inp.type != 0 && l.gate_inp.type != GGML_TYPE_BF16) ||
                !shape(l.gate_inp, nm("ffn_gate_inp"), n, E) || !f32(l.probs_b, nm("exp_probs_b.bias"), E))
                return false;
            if (hp.shexp) {
                if (!get(nm("ffn_gate_shexp.weight"), l.sh_gate, true) ||
                    !get(nm("ffn_up_shexp.weight"), l.sh_up, true) ||
                    !get(nm("ffn_down_shexp.weight"), l.sh_down, true))
                    return false;
                if (!proj_ok(l.sh_gate, nm("ffn_gate_shexp")) || !proj_ok(l.sh_up, nm("ffn_up_shexp")) ||
                    !proj_ok(l.sh_down, nm("ffn_down_shexp")) ||
                    !shape(l.sh_gate, nm("ffn_gate_shexp"), n, hp.n_ff_shexp) ||
                    !shape(l.sh_up, nm("ffn_up_shexp"), n, hp.n_ff_shexp) ||
                    !shape(l.sh_down, nm("ffn_down_shexp"), hp.n_ff_shexp, n))
                    return false;
            }
        }

        if (il >= hp.n_layer) {
            if (!get(nm("nextn.eh_proj.weight"), eh_proj, true) ||
                !get(nm("nextn.enorm.weight"), enorm, true) ||
                !get(nm("nextn.hnorm.weight"), hnorm, true))
                return false;
            if (!get(nm("layer_output_norm.weight"), shead_norm, false)) return false;
            if (!shead_norm && !get(nm("nextn.shared_head_norm.weight"), shead_norm, true)) return false;
            if (!proj_ok(eh_proj, nm("nextn.eh_proj")) || !shape(eh_proj, nm("nextn.eh_proj"), 2 * n, n) ||
                !f32(enorm, nm("nextn.enorm"), n) || !f32(hnorm, nm("nextn.hnorm"), n) ||
                !f32(shead_norm, nm("layer_output_norm"), n))
                return false;
            l.eh_proj = eh_proj;
            l.enorm = enorm;
            l.hnorm = hnorm;
            l.out_norm = shead_norm;
        }
    }

    // Allocate BF16 widening scratch on any stage holding BF16 weights (e.g. BF16 routers or dense weights)
    {
        constexpr size_t kWidenMax = (size_t) 48 << 20;
        std::vector<size_t> need(stages.size(), 0);
        for (int64_t il = 0; il < n_load; ++il) {
            const Layer& l = L[(size_t) il];
            const size_t si = (size_t) ldev[(size_t) il];
            for (const DT* d : {&l.gate_inp, &l.wq, &l.wk, &l.wv, &l.wo, &l.f_a, &l.f_b, &l.g_a, &l.g_b, &l.beta,
                                &l.q_a, &l.q_b, &l.kv_a, &l.k_b, &l.v_b, &l.attn_gate,
                                &l.ffn_gate, &l.ffn_up, &l.ffn_down, &l.sh_gate, &l.sh_up, &l.sh_down, &l.eh_proj}) {
                if (d->d && (d->type == GGML_TYPE_BF16 || d->type == kDtFP8)) {
                    need[si] = std::max(need[si], std::min(kWidenMax, (size_t) (d->n_in() * d->n_out())));
                }
            }
        }
        if (output.d && output.type == GGML_TYPE_BF16)
            need.back() = std::max(need.back(), std::min(kWidenMax, (size_t) (output.n_in() * output.n_out())));
        for (size_t si = 0; si < stages.size(); ++si) {
            if (need[si]) {
                set_dev(stages[si]->dev);
                if (!(stages[si]->bf16_f32 = stages[si]->dalloc<float>(need[si], err)))
                    return fail(err, "bailingmoe3: BF16 widening scratch: " + err);
                stages[si]->bf16_f32_n = need[si];
            }
        }
        reset_dev_cache();
    }
    return true;
}

// ------------------------------------------------------------------ decode state & KV VMM

bool Engine::Impl::bailingmoe3_kv_grow_want() const { return b3_kv_grow_env(opt.n_ctx); }

uint64_t Engine::Impl::bailingmoe3_state_bytes(int64_t il) const {
    const int64_t din = hp.n_head * hp.hd_kda;
    if (hp.is_bailing_kda(il)) {
        const uint64_t s_b = (uint64_t) hp.hd_kda * (uint64_t) din * sizeof(float);
        const uint64_t c_b = (uint64_t) 3 * (uint64_t) din * (uint64_t) (hp.d_conv - 1) * sizeof(float);
        const int rb_T = std::max(snap_T, lookup_S);
        uint64_t rb_b = 0;
        if (rb_T > 1) {
            // Compact KDA rollback: 1 pre-window state snapshot (4 MiB) + conv_prev + conv_in + packed (k,v,g,beta)
            rb_b = s_b + c_b + (uint64_t) rb_T * (3 * (uint64_t) din + 3 * (uint64_t) din + (uint64_t) hp.n_head) * sizeof(float);
        }
        return s_b + c_b + rb_b;
    }
    // Full-context MLA cache: initial mapped rows when kv_grow is active, else n_ctx rows of 576 FP16
    int64_t rows = opt.n_ctx;
    if (bailingmoe3_kv_grow_want()) {
        const char* i_env = ssd_policy::ssd_env("KV_GROW_INIT");
        if (!i_env || !*i_env) i_env = std::getenv("STRATA_B3_KV_GROW_INIT");
        rows = std::min<int64_t>(opt.n_ctx, i_env && *i_env ? std::max<int64_t>(1024, std::atoll(i_env)) : 16384);
    }
    return (uint64_t) rows * (uint64_t) kRow * sizeof(uint16_t);
}

bool Engine::Impl::alloc_state_bailingmoe3(std::string& err) {
    const int64_t n = hp.n_embd, H = hp.n_head, D = hp.hd_kda, din = H * D;
    b3_chunks = bailingmoe3_attend_chunks(opt.n_ctx);

    for (auto& gp : stages)
        if (!gp->alloc(err) || !gp->alloc_decode(err)) return false;

    if (cudaMallocHost(&h_x, (size_t) kTmax * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_parts, (size_t) kTmax * hp.n_used * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_ids, (size_t) kTmax * 64 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_amax, (size_t) kTmax * sizeof(int32_t)) != cudaSuccess)
        return fail(err, "bailingmoe3: pinned host buffers");

    kv_grow = bailingmoe3_kv_grow_want();
    const int rb_T = std::max(snap_T, lookup_S);
    const bool need_rb = rb_T > 1;
    uint64_t state_bytes = 0;

    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        Stage& g = stage_of(il);
        cudaSetDevice(g.dev);
        if (hp.is_bailing_kda(il)) {
            if (!(l.S = g.dalloc<float>((size_t) (D * din), err)) ||
                !(l.conv = g.dalloc<float>((size_t) (3 * din * (hp.d_conv - 1)), err)))
                return false;
            state_bytes += (uint64_t) (D * din + 3 * din * (hp.d_conv - 1)) * sizeof(float);
            if (need_rb) {
                // Compact rollback: 1 pre-window state snapshot (4 MiB) + packed (k,v,g,beta) replay buffer (0.75 MiB)
                // instead of rb_T * 4 MiB full snapshots (saves ~1.66 GiB VRAM across 63 KDA layers).
                if (!(l.snaps = g.dalloc<float>((size_t) (D * din), err)) ||
                    !(l.kda_rb_qkvg = g.dalloc<float>((size_t) rb_T * (size_t) (3 * din + H), err)) ||
                    !(l.conv_prev = g.dalloc<float>((size_t) (3 * din * (hp.d_conv - 1)), err)) ||
                    !(l.conv_in = g.dalloc<float>((size_t) rb_T * (size_t) (3 * din), err)))
                    return false;
                state_bytes += (uint64_t) ((size_t) (D * din) +
                                           (size_t) rb_T * (size_t) (3 * din + H) +
                                           (size_t) (3 * din * (hp.d_conv - 1)) +
                                           (size_t) rb_T * (size_t) (3 * din)) * sizeof(float);
            }
        } else {
            l.kv_rows = opt.n_ctx;
            if (kv_grow) {
                if (kv_vmm.empty()) {
                    kv_vmm.resize((size_t) n_load);
                    pool_vmm.resize((size_t) n_load);
                }
                const size_t kvb = (size_t) l.kv_rows * (size_t) kRow * sizeof(uint16_t);
                if (!vmm_reserve(kv_vmm[(size_t) il], g.dev, kvb, err)) return false;
                l.kv_cache = reinterpret_cast<uint16_t*>(kv_vmm[(size_t) il].va);
            } else {
                if (!(l.kv_cache = g.dalloc<uint16_t>((size_t) (l.kv_rows * kRow), err))) return false;
                state_bytes += (uint64_t) l.kv_rows * (uint64_t) kRow * sizeof(uint16_t);
            }
        }
    }

    if (kv_grow) {
        const char* s_env = ssd_policy::ssd_env("KV_GROW_STEP");
        if (!s_env || !*s_env) s_env = std::getenv("STRATA_B3_KV_GROW_STEP");
        kv_step = s_env && *s_env ? std::max<int64_t>(256, std::atoll(s_env)) : 16384;
        const char* i_env = ssd_policy::ssd_env("KV_GROW_INIT");
        if (!i_env || !*i_env) i_env = std::getenv("STRATA_B3_KV_GROW_INIT");
        const int64_t init = std::min<int64_t>(opt.n_ctx, i_env && *i_env ? std::max<int64_t>(1024, std::atoll(i_env)) : 16384);
        if (!hy4_kv_ensure(init - 64, err)) return false;
        kv_rows_init = kv_rows_mapped;
        for (int64_t il = 0; il < n_load; ++il)
            if (!kv_vmm.empty() && kv_vmm[(size_t) il].va)
                state_bytes += kv_vmm[(size_t) il].mapped;
    }

    if (opt.images) {
        for (auto& gp : stages) {
            set_dev(gp->dev);
            const size_t bytes = Hy4MPos::bytes(opt.n_ctx);
            if (!(gp->hy_mpos = gp->dalloc<int64_t>((bytes + 7) / 8, err))) return fail(err, "the M-RoPE table: " + err);
            if (cudaMemset(gp->hy_mpos, 0, Hy4MPos::kHeader * sizeof(int64_t)) != cudaSuccess)
                return fail(err, "the M-RoPE table's header");
        }
        reset_dev_cache();
    }
    if (b3_yarn_on) {
        for (auto& gp : stages) {
            set_dev(gp->dev);
            if (!(gp->b3_inv_freq = gp->dalloc<float>(b3_yarn_inv_freq.size(), err)))
                return fail(err, "bailingmoe3: YaRN inv_freq: " + err);
            if (cudaMemcpy(gp->b3_inv_freq, b3_yarn_inv_freq.data(), b3_yarn_inv_freq.size() * sizeof(float),
                           cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "bailingmoe3: YaRN inv_freq copy");
        }
        reset_dev_cache();
    }

    if (opt.verbose) {
        int64_t n_kda = 0, n_mla = 0;
        for (int64_t il = 0; il < n_load; ++il) (hp.is_bailing_kda(il) ? ++n_kda : ++n_mla);
        fprintf(stderr, "strata-x: bailingmoe3 state %.2f GiB (n_ctx %lld, %lld KDA + %lld MLA%s, split-K %d)\n",
                (double) state_bytes / 1073741824.0, (long long) opt.n_ctx,
                (long long) n_kda, (long long) n_mla, kv_grow ? ", KV on demand" : "", b3_chunks);
    }
    return true;
}

// ------------------------------------------------------------------ attention mixers

void Stage::bailingmoe3_kda(int il, int T, const float* in, float* out_r, bool keep) {
    Layer& l = L[(size_t) il];
    const int H = (int) hp.n_head, D = (int) hp.hd_kda, din = H * D, n = (int) hp.n_embd, dc = (int) hp.d_conv;
    const bool prefill_q8_shared =
        T > kTmax && !l.f_b && !l.g_b &&
        mmq_ok(l.wq) && mmq_ok(l.wk) && mmq_ok(l.wv) && mmq_ok(l.f_a) && mmq_ok(l.g_a) &&
        l.wq.type == l.wk.type && l.wq.type == l.wv.type && l.wq.type == l.f_a.type && l.wq.type == l.g_a.type;
    if (prefill_q8_shared) {
        // Quantize `in` once into mb.xq and reuse across all 5 projections (saves 5 redundant quantize launches/layer).
        mmq::quantize(in, nullptr, mb.xq, l.wq.type, n, n, T, s);
        mmq_dense_q(l.wq, pq, T);
        mmq_dense_q(l.wk, pk, T);
        mmq_dense_q(l.wv, pv, T);
        mmq_dense_q(l.f_a, g, T);
        mmq_dense_q(l.g_a, g2, T);
        const bool beta_q = l.beta.type != 0 && l.beta.type != GGML_TYPE_BF16 && l.beta.type != kDtFP8 && !mmq_ok(l.beta);
        if (beta_q) quant(in, xq, n, T);
        pj(l.beta, in, beta_q ? xq : nullptr, beta, T);
    } else {
        quant(in, xq, n, T);
        if (!(T >= 2 && T <= kTmax && l.wq.type == 8 && l.wk.type == 8 &&
              kn::native_mmvq_pair(8, l.wq.d, l.wk.d, xq, pq, pk, n, din, T, s))) {
            pj(l.wq, in, xq, pq, T);
            pj(l.wk, in, xq, pk, T);
        }
        if (!l.f_b && T >= 2 && T <= kTmax && l.wv.type == 8 && l.f_a.type == 8 &&
            kn::native_mmvq_pair(8, l.wv.d, l.f_a.d, xq, pv, g, n, din, T, s)) {
            // wv and f_a fused into one launch reading xq once
        } else {
            pj(l.wv, in, xq, pv, T);
            if (l.f_b) pj(l.f_a, in, xq, fa, T);
            else pj(l.f_a, in, xq, g, T);
        }
        pj(l.beta, in, xq, beta, T);
        if (l.g_b) pj(l.g_a, in, xq, ga, T);
        else pj(l.g_a, in, xq, g2, T);
    }

    const bool save_conv = keep && l.conv_prev && l.conv_in;
    bailingmoe3_kda_conv_qkv_w(l.conv, pq, pk, pv, l.conv_q.f(), l.conv_k.f(), l.conv_v.f(), cq, ck, cv, din, dc, T, s,
                               save_conv ? l.conv_prev : nullptr, save_conv ? l.conv_in : nullptr);
    probe("kda_q_conv", il, cq, D, H);
    probe("kda_k_conv", il, ck, D, H);
    probe("kda_v_conv", il, cv, D, H);

    if (l.f_b) {
        if (T <= kTmax || !mmq_ok(l.f_b)) quant(fa, xq2, D, T);
        pj(l.f_b, fa, xq2, g, T);
    }
    bailingmoe3_kda_gates_w(g, l.dt_b.f(), l.a.f(), hp.kda_lb, beta, H, D, T, s);
    probe("kda_gate", il, g, D, H);
    probe("kda_beta", il, beta, 1, H);

    bailingmoe3_kda_l2norm_qk(cq, ck, T * H, D, hp.rms_eps, 1.0f / std::sqrt((float) D), 1.0f, s);
    if (keep && l.snaps && l.kda_rb_qkvg) {
        bailingmoe3_kda_rb_pack(ck, cv, g, beta, l.kda_rb_qkvg, din, H, T, s);
        bailingmoe3_kda_scan_save(l.S, cq, ck, cv, g, beta, o, H, D, T, l.snaps, s);
    } else {
        bailingmoe3_kda_scan_save(l.S, cq, ck, cv, g, beta, o, H, D, T, nullptr, s);
    }
    probe("kda_scan_out", il, o, D, H);

    if (l.g_b) {
        if (T <= kTmax || !mmq_ok(l.g_b)) quant(ga, xq2, D, T);
        pj(l.g_b, ga, xq2, g2, T);
    }
    probe("kda_g2", il, g2, D, H);
    kda_out_gate(o, g2, l.o_norm.f(), y, T * H, D, hp.rms_eps, s);
    if (T <= kTmax || !mmq_ok(l.wo)) quant(y, xq2, din, T);
    pj(l.wo, y, xq2, out_r, T);
    probe("kda_out", il, out_r, n);
}

void Stage::bailingmoe3_mla(int il, int64_t pos0, int T, const float* in, float* out_r) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, H = (int) hp.n_head, Lq = (int) hp.q_lora, Lkv = (int) hp.kv_lora;
    const int Dk = (int) hp.k_mla, Dv = (int) hp.v_mla, Dr = (int) hp.n_rot, Dn = Dk - Dr;

    if (T > kTmax && l.q_a && mmq_ok(l.q_a) && mmq_ok(l.kv_a) && l.q_a.type == l.kv_a.type) {
        mmq::quantize(in, nullptr, mb.xq, l.q_a.type, n, n, T, s);
        mmq_dense_q(l.q_a, qr, T);
        mmq_dense_q(l.kv_a, hkv, T);
        probe("q_a", il, qr, Lq);
        rms_norm(qr, l.q_a_norm.f(), qr, T, Lq, hp.rms_eps, s);
        probe("q_a_norm", il, qr, Lq);
        if (!mmq_ok(l.q_b)) quant(qr, xq2, Lq, T);
        pj(l.q_b, qr, xq2, q, T);
        probe("q_b", il, q, H * Dk);
        const bool gate_q = l.attn_gate.type != 0 && l.attn_gate.type != GGML_TYPE_BF16 && l.attn_gate.type != kDtFP8 &&
                            !mmq_ok(l.attn_gate);
        if (gate_q) quant(in, xq, n, T);
        pj(l.attn_gate, in, gate_q ? xq : nullptr, hgate, T);
    } else {
        quant(in, xq, n, T);
        if (l.q_a) {
            pj(l.q_a, in, xq, qr, T);
            probe("q_a", il, qr, Lq);
            rms_norm(qr, l.q_a_norm.f(), qr, T, Lq, hp.rms_eps, s);
            probe("q_a_norm", il, qr, Lq);
            if (T <= kTmax || !mmq_ok(l.q_b)) quant(qr, xq2, Lq, T);
            pj(l.q_b, qr, xq2, q, T);
            probe("q_b", il, q, H * Dk);
        } else {
            pj(l.wq, in, xq, q, T);
        }
        pj(l.kv_a, in, xq, hkv, T);
        pj(l.attn_gate, in, xq, hgate, T);
    }

    // Norm latent [0..512), apply NORM RoPE (or Ling-3.2 [8, 12, 12] video_rope M-RoPE / YaRN when enabled)
    // to k_pe [512..576) and q_pe [Dn..Dk), then split into head-major q_nope [H, T, Dn] + q_pe in hqf [T, H, 576].
    if (hy_mpos || b3_inv_freq) {
        bailingmoe3_kv_row_mrope_w(hkv, l.kv_a_norm.f(), hp.rms_eps, hp.rope_base, l.kv_cache, l.kv_rows, pos0, T, s, gpos, hy_mpos,
                                   b3_inv_freq, m.b3_yarn_attn_scale);
        bailingmoe3_rope_mrope_w(q, H * Dk, 0, H, Dk, Dn, Dr, hp.rope_base, pos0, T, s, gpos, hy_mpos,
                                 b3_inv_freq, m.b3_yarn_attn_scale);
    } else {
        hy4_kv_row_w(hkv, l.kv_a_norm.f(), hp.rms_eps, hp.rope_base, l.kv_cache, l.kv_rows, pos0, T, s, gpos);
        hy4_rope_w(q, H * Dk, 0, H, Dk, Dn, Dr, hp.rope_base, pos0, T, s, gpos);
    }
    bailingmoe3_q_split(q, q_hm, hqf, H, Dn, Dr, T, s);

    // Absorb wk_b: [H, T, Dn=128] x [H, 512, 128]^T -> [H, T, 512], then join into hqf [T, H, 0..512)
    heads_mm(l.k_b, q_hm, qabs_hm, H, Dn, Lkv, T);
    hy4_q_join(qabs_hm, hqf, H, T, s);

    // Full-context causal MLA attention over cache [rows, 576] FP16 -> ctx [T, H, 512]
    const int n_chunks = (T <= kTmax && hpart) ? m.b3_chunks : 1;
    bailingmoe3_attend_w(hqf, l.kv_cache, l.kv_rows, (1.0f / std::sqrt((float) Dk)) * m.b3_yarn_qk_scale,
                         ctx, n_chunks > 1 ? hpart : nullptr, n_chunks, H, pos0, T, s, gpos);

    // Project values through wv_b: [H, T, 512] x [H, 128, 512]^T -> [H, T, 128] -> [T, H, 128]
    permute_abc(ctx, ctx_hm, T, H, Lkv, s);
    heads_mm(l.v_b, ctx_hm, o2_hm, H, Lkv, Dv, T);
    permute_abc(o2_hm, o2, H, T, Dv, s);

    // Head-wise sigmoid gate: o2[t, h, d] *= sigmoid(hgate[t, h])
    bailingmoe3_head_gate_mul(o2, hgate, T, H, Dv, s);
    if (T <= kTmax || !mmq_ok(l.wo)) quant(o2, xq2, H * Dv, T);
    pj(l.wo, o2, xq2, out_r, T);
    probe("mla_out", il, out_r, n);
}

}  // namespace strata::x
