// src/x/inkling2_dspark.cpp - Inkling 2's DSpark/DFlare block speculator (--draft-dspark FILE):
//   * Architecture reference: Thinking Machines Inkling 2 MTP (`mtp.safetensors` converted by
//     moex/tools/inkling2/dspark_to_gguf.py; Markov RNN gate follows SGLang python/sglang/srt/models/dspark.py,
//     commit f4284f2, RNNHead._rnn_step, Apache-2.0 — see THIRD_PARTY_NOTICES.md).
//   * Target features: 8 trunk taps (default [5, 11, 17, 23, 29, 35, 41, 48] — intra-block partial
//     residual before layers 5..41, plus post-final-norm hidden state `h` at 48), captured across
//     stages into mapped memory (decode windows) or pinned host staging (prompt chunks / layer-major
//     windows).
//   * Context injection: per draft layer, softmax-weighted target fusion + dflare_norm -> k_proj_ctx /
//     v_proj_ctx -> k_norm_ctx -> NeoX RoPE -> KV cache (4 SWA rings of 1088 rows + 1 Global cache on layer 2,
//     participating in CUDA VMM KV_GROW when enabled). The last committed row's fused feature (row 5 of
//     fuse_weight + markov.dflare_norm) updates `f_rnn`.
//   * Block decode & Markov RNN head: [embed_norm(embed[anchor]), mask_embed x (block - 1)] non-causally
//     through 5 dense GQA layers (48H / 8KV x 128) + final norm; drops slot 0 (sample_from_anchor=false),
//     then runs (block - 1) sequential RNN Markov steps on GPU (zero host syncs between steps unless
//     STRATA_SSD_DSPARK_EARLY=1 early-exit syncs per step) using Stage::lm_head_draft (supporting quantized /
//     2-GPU split output.weight) + logit softcapping.
#include "engine_impl.hpp"
#include "ssd_policy.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/x/inkling2_kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::x {

namespace {
const std::string kIkD = "Inkling 2 DSpark drafter: ";

void rms_norm_host(const float* x, const float* w, float* out, int n, float eps) {
    double s2 = 0.0;
    for (int i = 0; i < n; ++i) s2 += (double) x[i] * (double) x[i];
    const float ir = 1.0f / std::sqrt((float) (s2 / (double) n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * ir * w[i];
}
}  // namespace

// ------------------------------------------------------------------ open & validate GGUF

bool Engine::Impl::open_inkling2_dspark(std::string& err) {
    if (opt.dspark.empty() || hp.arch != Arch::inkling2) return true;
    auto d = std::make_unique<Inkling2Dspark>();
    try {
        d->gm = std::make_unique<strata::GgufModel>(strata::GgufModel::open(opt.dspark));
    } catch (const std::exception& e) {
        return fail(err, kIkD + e.what());
    }
    const strata::GgufFile& mt = d->gm->meta();
    const strata::MetaValue* a = mt.get("general.architecture");
    if (!a || a->s != "inkling2_dspark")
        return fail(err, kIkD + "not an inkling2_dspark GGUF (run moex/tools/inkling2/dspark_to_gguf.py)");

    auto num = [&](const char* k, double& v) -> bool {
        const strata::MetaValue* x = mt.get(std::string("inkling2_dspark.") + k);
        if (!x || !x->is_num()) return fail(err, kIkD + "missing inkling2_dspark." + k);
        v = x->num();
        return true;
    };
    auto arr = [&](const char* k, std::vector<int64_t>& v) -> bool {
        const strata::MetaValue* x = mt.get(std::string("inkling2_dspark.") + k);
        if (!x || x->type != strata::MetaType::ARRAY) return fail(err, kIkD + "missing array inkling2_dspark." + k);
        v.clear();
        for (const auto& it : x->items) v.push_back((int64_t) it.num());
        return true;
    };

    double nl = 0, bs = 0, emb = 0, nff = 0, heads = 0, hkv = 0, kl = 0, eps = 0, swa = 0, fb = 0, mrank = 0;
    std::vector<int64_t> local_ids;
    if (!num("block_count", nl) || !num("block_size", bs) || !num("embedding_length", emb) ||
        !num("feed_forward_length", nff) || !num("attention.head_count", heads) ||
        !num("attention.head_count_kv", hkv) || !num("attention.key_length", kl) ||
        !num("attention.layer_norm_rms_epsilon", eps) || !num("attention.sliding_window", swa) ||
        !num("rope.freq_base", fb) || !num("markov_rank", mrank) ||
        !arr("attention.local_layers", local_ids) || !arr("target_layers", d->tl))
        return false;

    d->n = (int64_t) nl;
    d->block = (int) bs;
    d->H = (int64_t) heads;
    d->nkv = (int64_t) hkv;
    d->hd = (int64_t) kl;
    d->n_ff = (int64_t) nff;
    d->window = (int64_t) swa;
    d->rope_base = (float) fb;
    d->eps = (float) eps;
    d->markov_rank = (int64_t) mrank;

    const int64_t n = hp.n_embd;
    if ((int64_t) emb != n) return fail(err, kIkD + "embedding width differs from trunk");
    if (d->n < 1 || d->block < 2 || d->block > kTmax)
        return fail(err, kIkD + "unsupported block_size " + std::to_string(d->block));
    if (d->hd != 128 || d->nkv < 1 || d->H % d->nkv != 0)
        return fail(err, kIkD + "unsupported attention head geometry");
    if (d->tl.empty() || d->tl.size() > 32) return fail(err, kIkD + "invalid target_layers");
    for (size_t i = 0; i < d->tl.size(); ++i) {
        const int64_t il = d->tl[i];
        if (il < 0 || il > hp.n_layer)
            return fail(err, kIkD + "target layer " + std::to_string(il) + " out of trunk range [0, " +
                                 std::to_string(hp.n_layer) + "]");
        for (size_t j = 0; j < i; ++j)
            if (d->tl[j] == il) return fail(err, kIkD + "duplicate target layer " + std::to_string(il));
    }

    d->is_swa.assign((size_t) d->n, false);
    for (int64_t id : local_ids)
        if (id >= 0 && id < d->n) d->is_swa[(size_t) id] = true;

    // Validate required tensors and types
    auto check_t = [&](const std::string& nm, int64_t ne0, int64_t ne1, int req_type) -> bool {
        const strata::TensorInfo* ti = d->gm->find(nm);
        if (!ti) return fail(err, kIkD + "missing tensor " + nm);
        const int64_t a0 = ti->shape.size() > 0 ? (int64_t) ti->shape[0] : 1;
        const int64_t a1 = ti->shape.size() > 1 ? (int64_t) ti->shape[1] : 1;
        if (a0 != ne0 || (ne1 > 0 && a1 != ne1))
            return fail(err, kIkD + nm + " shape mismatch: got [" + std::to_string(a0) + ", " + std::to_string(a1) + "]");
        if (req_type == 0 && ti->type != GGML_TYPE_F32) return fail(err, kIkD + nm + " must be F32");
        if (req_type == 30 && ti->type != GGML_TYPE_BF16) return fail(err, kIkD + nm + " must be BF16");
        if (req_type == -1 && ti->type != GGML_TYPE_BF16 && !kn::native_mmvq_supported((int) ti->type))
            return fail(err, kIkD + nm + " has unsupported matrix type " + std::to_string(ti->type));
        return true;
    };

    const int64_t nt = (int64_t) d->tl.size(), qw = d->H * d->hd, kvw = d->nkv * d->hd, R = d->markov_rank;
    if (!check_t("fuse_weight", nt, d->n + 1, 0) || !check_t("mask_embed", n, 1, 0) ||
        !check_t("output_norm.weight", n, 1, 0) || !check_t("markov.dflare_norm.weight", n, 1, 0) ||
        !check_t("markov.w1.weight", R, 0, 30) || !check_t("markov.rnn_proj.weight", 2 * R + 2 * n, 3 * R, -1) ||
        !check_t("markov.rnn_proj.bias", 3 * R, 1, 0) || !check_t("markov.hidden_out.weight", R, n, -1) ||
        !check_t("markov.hidden_out.bias", n, 1, 0))
        return false;
    {
        const strata::TensorInfo* w1 = d->gm->find("markov.w1.weight");
        if (!w1 || w1->shape.size() < 2 || (int64_t) w1->shape[1] < hp.n_vocab)
            return fail(err, kIkD + "markov.w1.weight vocab smaller than trunk");
    }
    for (int64_t j = 0; j < d->n; ++j) {
        auto bn = [&](const char* sfx) { return "blk." + std::to_string(j) + "." + sfx; };
        if (!check_t(bn("dflare_norm.weight"), n, 1, 0) || !check_t(bn("attn_norm.weight"), n, 1, 0) ||
            !check_t(bn("ffn_norm.weight"), n, 1, 0) || !check_t(bn("attn_q.weight"), n, qw, -1) ||
            !check_t(bn("attn_k.weight"), n, kvw, -1) || !check_t(bn("attn_v.weight"), n, kvw, -1) ||
            !check_t(bn("attn_output.weight"), qw, n, -1) || !check_t(bn("attn_q_norm.weight"), d->hd, 1, 0) ||
            !check_t(bn("attn_k_norm.weight"), d->hd, 1, 0) || !check_t(bn("attn_k_ctx.weight"), n, kvw, -1) ||
            !check_t(bn("attn_v_ctx.weight"), n, kvw, -1) || !check_t(bn("attn_k_norm_ctx.weight"), d->hd, 1, 0) ||
            !check_t(bn("ffn_gate.weight"), n, d->n_ff, -1) || !check_t(bn("ffn_up.weight"), n, d->n_ff, -1) ||
            !check_t(bn("ffn_down.weight"), d->n_ff, n, -1))
            return false;
    }

    d->ring = (d->window + 2 * kTmax + 63) / 64 * 64;
    d->chunks = std::clamp<int>((int) ((opt.n_ctx + 4095) / 4096), 16, 64);

    // VRAM estimate on the last GPU (weights + SWA rings + initial/static global KV + work buffers)
    uint64_t w = 0;
    for (size_t sh = 0; sh < d->gm->size(); ++sh)
        for (const auto& ti : d->gm->shard(sh).tensors())
            w += (strata::tensor_payload_bytes(ti) + 255) & ~uint64_t(255);
    int n_swa_l = 0, n_gl_l = 0;
    for (bool sw : d->is_swa) (sw ? ++n_swa_l : ++n_gl_l);
    const int64_t gl_rows_est = inkling2_kv_grow_want() ? std::min<int64_t>(opt.n_ctx, 16384) : opt.n_ctx;
    const uint64_t kv_bytes = (uint64_t) n_swa_l * (uint64_t) d->ring * (uint64_t) kvw * 4 +
                              (uint64_t) n_gl_l * (uint64_t) gl_rows_est * (uint64_t) kvw * 4;
    const int64_t wide = std::max<int64_t>({2 * R + 2 * n, qw, d->n_ff, n});
    const uint64_t bufs = (uint64_t) kTmax * (uint64_t) (nt * n + 3 * n + 2 * qw + 2 * kvw + 2 * d->n_ff) * 4 * 2 +
                          (uint64_t) kn::native_q8_1_bytes((int) (kTmax * wide)) * 2 +
                          inkling2_attend_scratch_bytes((int) d->H, (int) d->hd, d->chunks, d->block) + (16ull << 20);
    ik_dsp_vram = w + kv_bytes + bufs;

    if (opt.verbose) {
        fprintf(stderr, "strata-x: Inkling 2 DSpark drafter: %lld layers (%d SWA win %lld, %d global), block %d, "
                        "%lldH/%lldKVx%lld, FFN %lld, Markov rank %lld, taps",
                (long long) d->n, n_swa_l, (long long) d->window, n_gl_l, d->block,
                (long long) d->H, (long long) d->nkv, (long long) d->hd, (long long) d->n_ff, (long long) R);
        for (int64_t il : d->tl) fprintf(stderr, " %lld", (long long) il);
        fprintf(stderr, "; %.2f GiB on the last GPU\n", ik_dsp_vram / 1073741824.0);
    }
    ik_dsp = std::move(d);
    return true;
}

// ------------------------------------------------------------------ load weights, KV caches, buffers

bool Engine::Impl::load_inkling2_dspark(std::string& err) {
    if (!ik_dsp) return true;
    Inkling2Dspark& d = *ik_dsp;
    Stage& lg = last_stage();
    const int di_last = (int) stages.size() - 1;
    const int64_t n = hp.n_embd, nt = (int64_t) d.tl.size(), qw = d.H * d.hd, kvw = d.nkv * d.hd, R = d.markov_rank;

    // Assign each target tap to the stage that executes it (n_layer -> last stage post-output_norm)
    d.tl_stage.assign((size_t) nt, di_last);
    d.tl_col.assign((size_t) nt, 0);
    for (size_t k = 0; k < d.tl.size(); ++k) {
        const int64_t il = d.tl[k];
        const int st = il < hp.n_layer ? ldev[(size_t) il] : di_last;
        d.tl_stage[k] = st;
        if (st == di_last) {
            d.tl_col[k] = (int) k;
            if (il < hp.n_layer) lg.ikd.my_taps.push_back((int) k);
        } else {
            d.tl_col[k] = stages[(size_t) st]->df_ncol++;
            stages[(size_t) st]->ikd.my_taps.push_back((int) k);
        }
    }

    // Host copy of mask_embed and trunk's token_embd_norm.weight (for fast anchor embedding norm on host)
    {
        size_t shd = 0;
        const strata::TensorInfo* me = d.gm->find("mask_embed", &shd);
        d.mask_emb.resize((size_t) n);
        std::memcpy(d.mask_emb.data(), d.gm->shard(shd).tensor_data(*me), (size_t) n * sizeof(float));

        size_t tsh = 0;
        const strata::TensorInfo* tn = gm->find("token_embd_norm.weight", &tsh);
        if (!tn) return fail(err, kIkD + "trunk missing token_embd_norm.weight");
        d.tok_norm_h.resize((size_t) n);
        const uint8_t* raw = gm->shard(tsh).tensor_data(*tn);
        if (tn->type == GGML_TYPE_F32) {
            std::memcpy(d.tok_norm_h.data(), raw, (size_t) n * sizeof(float));
        } else {
            const auto* tr = ggml_get_type_traits((ggml_type) tn->type);
            if (!tr || !tr->to_float) return fail(err, kIkD + "cannot dequantize token_embd_norm.weight");
            tr->to_float(raw, d.tok_norm_h.data(), n);
        }
    }

    // Precompute softmax(fuse_weight, dim=-1) in F32: [n + 1, nt]
    std::vector<float> alpha_h((size_t) ((d.n + 1) * nt));
    {
        size_t shd = 0;
        const strata::TensorInfo* fw = d.gm->find("fuse_weight", &shd);
        const float* fp = reinterpret_cast<const float*>(d.gm->shard(shd).tensor_data(*fw));
        for (int64_t r = 0; r < d.n + 1; ++r) {
            const float* src = fp + r * nt;
            float mx = src[0];
            for (int64_t t = 1; t < nt; ++t) mx = std::max(mx, src[t]);
            double s = 0.0;
            for (int64_t t = 0; t < nt; ++t) {
                alpha_h[(size_t) (r * nt + t)] = std::exp(src[t] - mx);
                s += alpha_h[(size_t) (r * nt + t)];
            }
            for (int64_t t = 0; t < nt; ++t) alpha_h[(size_t) (r * nt + t)] = (float) (alpha_h[(size_t) (r * nt + t)] / s);
        }
    }

    // Upload all drafter weights into one contiguous allocation on the last GPU
    struct Item {
        const strata::TensorInfo* ti;
        size_t shard;
        uint64_t bytes, off;
    };
    std::vector<Item> items;
    uint64_t total = 0;
    for (size_t sh = 0; sh < d.gm->size(); ++sh)
        for (const auto& ti : d.gm->shard(sh).tensors()) {
            if (ti.name == "fuse_weight" || ti.name == "mask_embed") continue;
            const uint64_t b = strata::tensor_payload_bytes(ti);
            if (!b || !d.gm->in_bounds(ti, sh)) return fail(err, kIkD + "tensor " + ti.name + " of unknown size");
            items.push_back({&ti, sh, b, total});
            total += (b + 255) & ~uint64_t(255);
        }
    set_dev(lg.dev);
    if (cudaMalloc(&d.dense, total) != cudaSuccess) {
        cudaGetLastError();
        return fail(err, kIkD + std::to_string(total >> 20) + " MiB of weights on GPU " + std::to_string(lg.dev));
    }
    for (const auto& it : items) {
        uint8_t* dst = static_cast<uint8_t*>(d.dense) + it.off;
        if (cudaMemcpy(dst, d.gm->shard(it.shard).tensor_data(*it.ti), it.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail(err, kIkD + "upload of " + it.ti->name);
        DT x;
        x.d = dst;
        x.type = (int) it.ti->type;
        for (size_t k = 0; k < it.ti->shape.size() && k < 4; ++k) x.ne[k] = (int64_t) it.ti->shape[k];
        x.bytes = it.bytes;
        d.t[it.ti->name] = x;
    }
    if (!(d.alpha_d = lg.dalloc<float>(alpha_h.size(), err)) ||
        cudaMemcpy(d.alpha_d, alpha_h.data(), alpha_h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return fail(err, kIkD + "upload of softmax(fuse_weight)");

    auto get = [&](const std::string& nm) { return d.t.at(nm); };
    d.out_norm = get("output_norm.weight");
    d.mk_dflare_norm = get("markov.dflare_norm.weight");
    d.mk_w1 = get("markov.w1.weight");
    d.mk_rnn_proj = get("markov.rnn_proj.weight");
    d.mk_rnn_bias = get("markov.rnn_proj.bias");
    d.mk_hid_out = get("markov.hidden_out.weight");
    d.mk_hid_bias = get("markov.hidden_out.bias");

    d.b.resize((size_t) d.n);
    d.gl_k_vmm.resize((size_t) d.n);
    d.gl_v_vmm.resize((size_t) d.n);
    const int64_t gl_cap = opt.n_ctx + 2 * kTmax;
    for (int64_t j = 0; j < d.n; ++j) {
        auto bn = [&](const char* sfx) { return "blk." + std::to_string(j) + "." + sfx; };
        Inkling2Dspark::Blk& b = d.b[(size_t) j];
        b.is_swa = d.is_swa[(size_t) j];
        b.dflare_norm = get(bn("dflare_norm.weight"));
        b.attn_norm = get(bn("attn_norm.weight"));
        b.ffn_norm = get(bn("ffn_norm.weight"));
        b.wq = get(bn("attn_q.weight"));
        b.wk = get(bn("attn_k.weight"));
        b.wv = get(bn("attn_v.weight"));
        b.wo = get(bn("attn_output.weight"));
        b.q_norm = get(bn("attn_q_norm.weight"));
        b.k_norm = get(bn("attn_k_norm.weight"));
        b.wk_ctx = get(bn("attn_k_ctx.weight"));
        b.wv_ctx = get(bn("attn_v_ctx.weight"));
        b.k_norm_ctx = get(bn("attn_k_norm_ctx.weight"));
        b.gate = get(bn("ffn_gate.weight"));
        b.up = get(bn("ffn_up.weight"));
        b.down = get(bn("ffn_down.weight"));
        if (b.is_swa) {
            b.kv_rows = d.ring;
            if (!(b.kc = lg.dalloc<uint16_t>((size_t) (d.ring * kvw), err)) ||
                !(b.vc = lg.dalloc<uint16_t>((size_t) (d.ring * kvw), err)))
                return false;
        } else {
            b.kv_rows = gl_cap;
            if (kv_grow) {
                const size_t reserve = (size_t) gl_cap * (size_t) kvw * sizeof(uint16_t);
                if (!vmm_reserve(d.gl_k_vmm[(size_t) j], lg.dev, reserve, err) ||
                    !vmm_reserve(d.gl_v_vmm[(size_t) j], lg.dev, reserve, err))
                    return false;
                const size_t init_b = (size_t) std::min<int64_t>(gl_cap, std::max<int64_t>(kv_rows_mapped, 1024) + 2 * kTmax) *
                                      (size_t) kvw * sizeof(uint16_t);
                if (!vmm_map_to(d.gl_k_vmm[(size_t) j], init_b, err) ||
                    !vmm_map_to(d.gl_v_vmm[(size_t) j], init_b, err))
                    return false;
                b.kc = reinterpret_cast<uint16_t*>(d.gl_k_vmm[(size_t) j].va);
                b.vc = reinterpret_cast<uint16_t*>(d.gl_v_vmm[(size_t) j].va);
            } else {
                if (!(b.kc = lg.dalloc<uint16_t>((size_t) (gl_cap * kvw), err)) ||
                    !(b.vc = lg.dalloc<uint16_t>((size_t) (gl_cap * kvw), err)))
                    return false;
            }
        }
    }

    // Last stage decode & Markov work buffers
    const int64_t wide = std::max<int64_t>({2 * R + 2 * n, qw, d.n_ff, n});
    if (!(lg.df_feat = lg.dalloc<float>((size_t) (kTmax * nt * n), err)) ||
        !(lg.df_g = lg.dalloc<float>((size_t) (kTmax * n), err)) ||
        !(lg.df_k = lg.dalloc<float>((size_t) (2 * kTmax * kvw), err)) ||
        !(lg.df_xq = lg.dalloc<uint8_t>(kn::native_q8_1_bytes((int) (kTmax * wide)), err)) ||
        !(lg.df_x = lg.dalloc<float>((size_t) (kTmax * n), err)) ||
        !(lg.df_nn = lg.dalloc<float>((size_t) (kTmax * n), err)) ||
        !(lg.df_q = lg.dalloc<float>((size_t) (kTmax * qw), err)) ||
        !(lg.df_kvn = lg.dalloc<float>((size_t) (2 * kTmax * kvw), err)) ||
        !(lg.df_att = lg.dalloc<float>((size_t) (kTmax * qw), err)) ||
        !(lg.df_o = lg.dalloc<float>((size_t) (kTmax * n), err)) ||
        !(lg.df_fg = lg.dalloc<float>((size_t) (kTmax * d.n_ff), err)) ||
        !(lg.df_fu = lg.dalloc<float>((size_t) (kTmax * d.n_ff), err)) ||
        !(lg.df_bxq = lg.dalloc<uint8_t>(kn::native_q8_1_bytes((int) (kTmax * wide)), err)) ||
        !(lg.df_part = lg.dalloc<float>(inkling2_attend_scratch_bytes((int) d.H, (int) d.hd, d.chunks, d.block) / sizeof(float) + 1, err)) ||
        !(lg.ikd.f_rnn = lg.dalloc<float>((size_t) n, err)) ||
        !(lg.ikd.mk_state = lg.dalloc<float>((size_t) R, err)) ||
        !(lg.ikd.mk_inp = lg.dalloc<float>((size_t) (2 * R + 2 * n), err)) ||
        !(lg.ikd.mk_proj = lg.dalloc<float>((size_t) (3 * R), err)) ||
        !(lg.ikd.mk_lat = lg.dalloc<float>((size_t) R, err)) ||
        !(lg.ikd.mk_dh = lg.dalloc<float>((size_t) n, err)) ||
        !(lg.ikd.mk_h = lg.dalloc<float>((size_t) n, err)))
        return false;

    auto mapped = [&](size_t bytes, void** hp_, void** dp_) {
        if (cudaHostAlloc(hp_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
        std::memset(*hp_, 0, bytes);
        return cudaHostGetDevicePointer(dp_, *hp_, 0) == cudaSuccess;
    };
    if (!mapped((size_t) kTmax * (size_t) n * sizeof(float), (void**) &lg.df_in_h, (void**) &lg.df_in_d) ||
        !mapped(kTmax * sizeof(int32_t), (void**) &lg.df_tok_h, (void**) &lg.df_tok_d) ||
        !mapped(kTmax * sizeof(float), (void**) &lg.df_prob_h, (void**) &lg.df_prob_d) ||
        !mapped(kTmax * sizeof(int32_t), (void**) &lg.df_cell_h, (void**) &lg.df_cell_d) ||
        !mapped(sizeof(int32_t), (void**) &lg.ikd.anchor_h, (void**) &lg.ikd.anchor_d))
        return fail(err, kIkD + "mapped buffers");

    // Pre-fill mask_embed into slots 1 .. block - 1 (slot 0 is rewritten per step with normed anchor embedding)
    for (int i = 1; i < d.block; ++i)
        std::memcpy(lg.df_in_h + (size_t) i * (size_t) n, d.mask_emb.data(), (size_t) n * sizeof(float));

    // Earlier stages: mapped window feature blocks
    for (auto& gp : stages) {
        Stage& g = *gp;
        if (g.last || g.df_ncol == 0) continue;
        const size_t w_row = (size_t) g.df_ncol * (size_t) n * sizeof(float);
        if (!mapped((size_t) kTmax * w_row, (void**) &g.df_map_h, (void**) &g.df_map_d))
            return fail(err, kIkD + "earlier stage mapped window block");
    }

    reset_dev_cache();
    if (opt.verbose)
        fprintf(stderr, "strata-x: Inkling 2 DSpark loaded: %.2f GiB weights on GPU %d (SWA ring %lld, global KV %s)\n",
                total / 1073741824.0, lg.dev, (long long) d.ring, kv_grow ? "on demand" : "static");
    return true;
}

// ------------------------------------------------------------------ prompt tap staging & loan sizing

size_t Stage::ik_dspark_prompt_bytes(const Engine::Impl& m, int rows) {
    if (!m.ik_dsp) return 0;
    const Engine::Impl::Inkling2Dspark& d = *m.ik_dsp;
    const int64_t r = rows, n = m.hp.n_embd, nt = (int64_t) d.tl.size(), kvw = d.nkv * d.hd;
    return (size_t) (r * (nt * n + n + 2 * kvw)) * sizeof(float) + 3 * 256;
}

bool Stage::ik_dspark_ensure_tap_host(int n_slots, int rows, std::string& err) {
    if (!m.ik_dsp) return true;
    const int ncol = (int) ikd.my_taps.size();
    if (ncol == 0) return true;
    if (n_slots <= (int) ikd.tap_h.size() && rows <= ikd.tap_cap_rows) return true;
    const int want_slots = std::max(n_slots, (int) ikd.tap_h.size());
    const int want_rows = std::max(rows, ikd.tap_cap_rows);
    for (float* p : ikd.tap_h)
        if (p) cudaFreeHost(p);
    ikd.tap_h.assign((size_t) want_slots, nullptr);
    ikd.tap_cap_rows = want_rows;
    const size_t bytes = (size_t) ncol * (size_t) want_rows * (size_t) hp.n_embd * sizeof(float);
    for (int i = 0; i < want_slots; ++i) {
        if (cudaMallocHost(&ikd.tap_h[(size_t) i], bytes) != cudaSuccess) {
            cudaGetLastError();
            return m.fail(err, kIkD + "pinned prompt tap staging (" + std::to_string(bytes >> 20) + " MiB)");
        }
    }
    return true;
}

// ------------------------------------------------------------------ target feature capture

void Stage::ik_dspark_capture(int il, int r0, int rows, bool prompt) {
    if (!m.ik_dsp || rows <= 0) return;
    const Engine::Impl::Inkling2Dspark& d = *m.ik_dsp;
    int k = -1;
    for (size_t i = 0; i < d.tl.size(); ++i)
        if (d.tl[i] == il && d.tl_stage[i] == di) k = (int) i;
    if (k < 0) return;
    const int n = (int) hp.n_embd, nt = (int) d.tl.size();
    // Target tap n_layer is post-output_norm `h`; earlier taps are intra-block partial `R` before layer `il`.
    const float* src = (il == hp.n_layer ? h : R) + (size_t) r0 * (size_t) n;
    if (!prompt) {
        const int nr = std::min(rows, kTmax);
        if (last) {
            copy_rows_w(src, n, df_feat + (size_t) k * (size_t) n, (int64_t) nt * n, n, nr, s);
        } else {
            const int col = d.tl_col[(size_t) k];
            copy_rows_w(src, n, df_map_d + (size_t) col * (size_t) n, (int64_t) df_ncol * n, n, nr, s);
        }
        return;
    }
    // Prompt mode: tap n_layer is consumed directly on GPU 1 inside ik_dspark_inject_prompt;
    // intermediate taps (il < n_layer) copy contiguously into tap_h[slot] (layout: [local_col, rows, n]).
    if (il == hp.n_layer) return;
    int local_col = -1;
    for (size_t j = 0; j < ikd.my_taps.size(); ++j)
        if (ikd.my_taps[j] == k) local_col = (int) j;
    if (local_col < 0 || ikd.tap_slot < 0 || ikd.tap_slot >= (int) ikd.tap_h.size()) return;
    float* dst = ikd.tap_h[(size_t) ikd.tap_slot] + (size_t) local_col * (size_t) ikd.tap_cap_rows * (size_t) n;
    cudaMemcpyAsync(dst, src, (size_t) rows * (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, s);
}

// ------------------------------------------------------------------ KV injection (decode window + prompt chunk)

void Stage::ik_dspark_mat(const DT& w, const float* x, const void* xq_, float* y, int T) {
    if (w.type == GGML_TYPE_BF16) {
        gemv_dt(w, x, y, (int) w.n_in(), (int) w.n_out(), T);
        return;
    }
    static const bool mma_off = [] {
        const char* e = std::getenv("STRATA_X_DFLASH_MMA");
        return e && e[0] == '0';
    }();
    if (w.type == GGML_TYPE_Q8_0 && !mma_off && T >= 2 && T <= kTmax && w.n_in() >= 16384 && w.n_out() <= 8192 &&
        q8_mma_w(w.d, xq_, y, (int) w.n_in(), (int) w.n_out(), T, s, 2))
        return;
    dflash_mm(w, xq_, y, T);
}

bool Stage::ik_dspark_inject_win(int rows, int64_t pos0, std::string& err) {
    Engine::Impl::Inkling2Dspark& d = *m.ik_dsp;
    const int n = (int) hp.n_embd, nt = (int) d.tl.size(), nf = nt * n;
    const int nkv = (int) d.nkv, hd = (int) d.hd, kvw = nkv * hd;
    rows = std::min(rows, kTmax);
    if (rows <= 0) return true;
    try {
        m.set_dev(dev);
        for (size_t k = 0; k < d.tl.size(); ++k) {
            if (d.tl_stage[k] == di) continue;
            const Stage& o = *m.stages[(size_t) d.tl_stage[k]];
            copy_rows_w(o.df_map_d + (size_t) d.tl_col[k] * (size_t) n, (int64_t) o.df_ncol * n,
                        df_feat + k * (size_t) n, nf, n, rows, s);
        }
        for (int64_t j = 0; j < d.n; ++j) {
            const Engine::Impl::Inkling2Dspark::Blk& b = d.b[(size_t) j];
            inkling2_dflare_mix_norm(df_feat, d.alpha_d + j * nt, b.dflare_norm.f(), df_g, rows, nt, n, d.eps, s);
            if (b.wk_ctx.type != GGML_TYPE_BF16 || b.wv_ctx.type != GGML_TYPE_BF16) quant(df_g, df_xq, n, rows);
            ik_dspark_mat(b.wk_ctx, df_g, df_xq, df_k, rows);
            ik_dspark_mat(b.wv_ctx, df_g, df_xq, df_k + (size_t) rows * kvw, rows);
            rms_norm(df_k, b.k_norm_ctx.f(), df_k, rows * nkv, hd, d.eps, s);
            rope_neox_w(df_k, kvw, 0, nkv, hd, hd, d.rope_base, pos0, rows, s);
            inkling2_kv_store(df_k, df_k + (size_t) rows * kvw, b.kc, b.vc, rows, nkv, hd, b.kv_rows, b.is_swa, pos0, nullptr, s);
        }
        // Update f_rnn from the last committed row (rows - 1)
        inkling2_dflare_mix_norm(df_feat + (size_t) (rows - 1) * (size_t) nf, d.alpha_d + d.n * nt,
                                 d.mk_dflare_norm.f(), ikd.f_rnn, 1, nt, n, d.eps, s);
    } catch (const std::exception& e) {
        return m.fail(err, kIkD + "inject: " + e.what());
    }
    return true;
}

bool Stage::ik_dspark_inject_prompt(int rows, int64_t pos0, int g0_slot, int g1_slot, std::string& err) {
    Engine::Impl::Inkling2Dspark& d = *m.ik_dsp;
    const int n = (int) hp.n_embd, nt = (int) d.tl.size(), nf = nt * n;
    const int nkv = (int) d.nkv, hd = (int) d.hd, kvw = nkv * hd;
    if (rows <= 0) return true;
    if (!ikd.feat_pr || !ikd.g_pr || !ikd.k_pr) return m.fail(err, kIkD + "prompt loan buffers not carved");
    try {
        cudaSetDevice(dev);
        // Gather every target tap into ikd.feat_pr ([rows, nt, n], row-major):
        //   - earlier stages from their pinned tap_h[g0_slot]
        //   - this stage's intermediate taps from ikd.tap_h[g1_slot]
        //   - tap n_layer directly from GPU `h` (computed by inkling2_head_pre right before this call)
        for (size_t k = 0; k < d.tl.size(); ++k) {
            const int64_t il = d.tl[k];
            const int st = d.tl_stage[k];
            if (il == hp.n_layer) {
                cudaMemcpy2DAsync(ikd.feat_pr + k * (size_t) n, (size_t) nf * sizeof(float),
                                  h, (size_t) n * sizeof(float),
                                  (size_t) n * sizeof(float), (size_t) rows, cudaMemcpyDeviceToDevice, s);
                continue;
            }
            const Stage& o = *m.stages[(size_t) st];
            const int slot = (st == di) ? g1_slot : g0_slot;
            int local_col = -1;
            for (size_t j = 0; j < o.ikd.my_taps.size(); ++j)
                if (o.ikd.my_taps[j] == (int) k) local_col = (int) j;
            if (local_col < 0 || slot < 0 || slot >= (int) o.ikd.tap_h.size())
                return m.fail(err, kIkD + "missing prompt tap buffer for layer " + std::to_string(il));
            const float* src = o.ikd.tap_h[(size_t) slot] + (size_t) local_col * (size_t) o.ikd.tap_cap_rows * (size_t) n;
            cudaMemcpy2DAsync(ikd.feat_pr + k * (size_t) n, (size_t) nf * sizeof(float),
                              src, (size_t) n * sizeof(float),
                              (size_t) n * sizeof(float), (size_t) rows, cudaMemcpyHostToDevice, s);
        }
        auto proj_pr = [&](const DT& w, const float* x, float* y) {
            if (w.type == GGML_TYPE_BF16) {
                const int ni = (int) w.n_in(), no = (int) w.n_out();
                for (int r0 = 0; r0 < rows; r0 += kTmax)
                    gemv_dt(w, x + (size_t) r0 * ni, y + (size_t) r0 * no, ni, no, std::min(kTmax, rows - r0));
            } else {
                dflash_proj(w, x, rows, y);
            }
        };
        for (int64_t j = 0; j < d.n; ++j) {
            const Engine::Impl::Inkling2Dspark::Blk& b = d.b[(size_t) j];
            inkling2_dflare_mix_norm(ikd.feat_pr, d.alpha_d + j * nt, b.dflare_norm.f(), ikd.g_pr, rows, nt, n, d.eps, s);
            proj_pr(b.wk_ctx, ikd.g_pr, ikd.k_pr);
            proj_pr(b.wv_ctx, ikd.g_pr, ikd.k_pr + (size_t) rows * kvw);
            rms_norm(ikd.k_pr, b.k_norm_ctx.f(), ikd.k_pr, rows * nkv, hd, d.eps, s);
            rope_neox_w(ikd.k_pr, kvw, 0, nkv, hd, hd, d.rope_base, pos0, rows, s);
            inkling2_kv_store(ikd.k_pr, ikd.k_pr + (size_t) rows * kvw, b.kc, b.vc, rows, nkv, hd, b.kv_rows, b.is_swa, pos0, nullptr, s);
        }
        inkling2_dflare_mix_norm(ikd.feat_pr + (size_t) (rows - 1) * (size_t) nf, d.alpha_d + d.n * nt,
                                 d.mk_dflare_norm.f(), ikd.f_rnn, 1, nt, n, d.eps, s);
    } catch (const std::exception& e) {
        return m.fail(err, kIkD + "prompt inject: " + e.what());
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, kIkD + "prompt inject sync failed");
    return true;
}

// ------------------------------------------------------------------ decode draft step

bool Stage::ik_dspark_step(int rows, int32_t anchor, int64_t pos0, std::string& err) {
    Engine::Impl::Inkling2Dspark& d = *m.ik_dsp;
    const auto t0 = clk::now();
    const int n = (int) hp.n_embd, V = (int) hp.n_vocab, H = (int) d.H, nkv = (int) d.nkv, hd = (int) d.hd;
    const int qw = H * hd, kvw = nkv * hd, nff = (int) d.n_ff, R = (int) d.markov_rank;
    df_n = 0;
    if (rows < 1 || rows > kTmax) return m.fail(err, kIkD + "window of " + std::to_string(rows) + " rows");
    if (anchor < 0 || anchor >= V) return m.fail(err, kIkD + "anchor token out of vocabulary");
    const int64_t pos = pos0 + rows;
    const int W = (int) std::min<int64_t>(d.block, m.opt.n_ctx - pos);
    if (W < 2) return true;
    const int ND = W - 1;

    if (m.kv_grow && !m.hy4_kv_ensure(pos + W, err)) return false;

    // 1. Inject the committed verify rows [pos0 .. pos0 + rows - 1] and update f_rnn
    if (!ik_dspark_inject_win(rows, pos0, err)) return false;

    // 2. Build input embeddings: slot 0 = embed_norm(embed[anchor]), slots 1..W-1 = mask_embed (pre-filled)
    std::vector<float> raw_emb((size_t) n);
    if (!embd_rows(&anchor, 1, raw_emb.data(), -1)) return m.fail(err, kIkD + "anchor embedding lookup");
    rms_norm_host(raw_emb.data(), d.tok_norm_h.data(), df_in_h, n, hp.rms_eps);
    *(volatile int32_t*) ikd.anchor_h = anchor;
    if (cd_on)
        for (int i = 0; i < ND; ++i) *(volatile int32_t*) (df_cell_h + i) = (int32_t) (pos + i - 1);
    std::atomic_thread_fence(std::memory_order_release);

    static const bool early_stop = ssd_policy::ssd_env_flag("DSPARK_EARLY", false);
    const int max_nd = (m.req_cap >= 2) ? std::min(ND, m.req_cap - 1) : ND;
    const bool use_early = early_stop && m.cost_gate_active && m.dgate.cost_n[1] > 0;
    const double eg_d = (m.dgate.draft_n > 0 && m.dgate.cost_n[1] > 0) ? m.dgate.draft_ms : 0.0;
    const double eg_l = m.dgate.lam > 0.0 ? m.dgate.lam : (use_early ? 1.0 / (m.dgate.c(1) + eg_d) : 0.0);
    double eg_E = 1.0, eg_P = 1.0, eg_best = use_early ? (1.0 - eg_l * (m.dgate.c(1) + eg_d)) : 0.0;
    int eg_bn = 0;
    const bool eg_explore = ((m.dgate.windows + 1) % 8 == 0);
    int n_done = max_nd;

    try {
        m.set_dev(dev);
        // 3. Five dense GQA draft layers (4 SWA + 1 Global), non-causal across the W-token block
        copy_f32(df_in_d, df_x, (size_t) W * (size_t) n, s);
        const float attn_scale = 1.0f / std::sqrt((float) hd);
        const int gl_chunks = (pos + W >= 512) ? std::min(d.chunks, std::max(1, (int) ((pos + W + 255) / 256))) : 1;
        const int swa_chunks = (pos + W >= 128) ? std::min(d.chunks, 8) : 1;
        for (int64_t j = 0; j < d.n; ++j) {
            const Engine::Impl::Inkling2Dspark::Blk& b = d.b[(size_t) j];
            rms_norm(df_x, b.attn_norm.f(), df_nn, W, n, d.eps, s);
            if (b.wq.type != GGML_TYPE_BF16 || b.wk.type != GGML_TYPE_BF16 || b.wv.type != GGML_TYPE_BF16)
                quant(df_nn, df_bxq, n, W);
            ik_dspark_mat(b.wq, df_nn, df_bxq, df_q, W);
            ik_dspark_mat(b.wk, df_nn, df_bxq, df_kvn, W);
            ik_dspark_mat(b.wv, df_nn, df_bxq, df_kvn + (size_t) W * kvw, W);
            rms_norm(df_q, b.q_norm.f(), df_q, W * H, hd, d.eps, s);
            rms_norm(df_kvn, b.k_norm.f(), df_kvn, W * nkv, hd, d.eps, s);
            rope_neox_w(df_q, qw, 0, H, hd, hd, d.rope_base, pos, W, s);
            rope_neox_w(df_kvn, kvw, 0, nkv, hd, hd, d.rope_base, pos, W, s);
            inkling2_kv_store(df_kvn, df_kvn + (size_t) W * kvw, b.kc, b.vc, W, nkv, hd, b.kv_rows, b.is_swa, pos, nullptr, s);
            const int ch = b.is_swa ? swa_chunks : gl_chunks;
            inkling2_attend_w(df_q, nullptr, nullptr, nullptr, b.kc, b.vc, b.kv_rows, H, nkv, hd, 0, 0,
                              b.is_swa ? (int) d.window : 0, attn_scale, df_att, ch > 1 ? df_part : nullptr, ch,
                              pos, W, s, nullptr, true);
            if (b.wo.type != GGML_TYPE_BF16) quant(df_att, df_bxq, qw, W);
            ik_dspark_mat(b.wo, df_att, df_bxq, df_o, W);
            add_f32(df_x, df_o, df_x, W * n, s);

            rms_norm(df_x, b.ffn_norm.f(), df_nn, W, n, d.eps, s);
            if (b.gate.type != GGML_TYPE_BF16 || b.up.type != GGML_TYPE_BF16) quant(df_nn, df_bxq, n, W);
            ik_dspark_mat(b.gate, df_nn, df_bxq, df_fg, W);
            ik_dspark_mat(b.up, df_nn, df_bxq, df_fu, W);
            if (b.down.type != GGML_TYPE_BF16 && nff % 32 == 0) {
                kn::native_swiglu_quantize_q8_1(df_fg, df_fu, df_bxq, nff, W, s);
            } else {
                swiglu_clamp(df_fg, df_fu, df_fg, W * nff, 0.0f, s);
                if (b.down.type != GGML_TYPE_BF16) quant(df_fg, df_bxq, nff, W);
            }
            ik_dspark_mat(b.down, df_fg, df_bxq, df_o, W);
            add_f32(df_x, df_o, df_x, W * n, s);
        }

        // 4. Final norm over predicted slots 1 .. max_nd (slot 0 is the anchor, not sampled)
        rms_norm(df_x + n, d.out_norm.f(), df_nn, max_nd, n, d.eps, s);
        cudaMemsetAsync(ikd.mk_state, 0, (size_t) R * sizeof(float), s);

        // 5. Sequential RNN Markov head over steps 0 .. max_nd - 1 (with optional lossless renewal-reward early-stop)
        const int rnn_in = 2 * R + 2 * n;
        for (int i = 0; i < max_nd; ++i) {
            const float* hi = df_nn + (size_t) i * (size_t) n;
            const int32_t* prev_ptr = (i == 0) ? ikd.anchor_d : (mtp_amax + i - 1);
            inkling2_markov_rnn_inputs(ikd.mk_state, prev_ptr, static_cast<const uint16_t*>(d.mk_w1.d),
                                       hi, ikd.f_rnn, ikd.mk_inp, R, n, s);
            if (d.mk_rnn_proj.type != GGML_TYPE_BF16) quant(ikd.mk_inp, df_bxq, rnn_in, 1);
            ik_dspark_mat(d.mk_rnn_proj, ikd.mk_inp, df_bxq, ikd.mk_proj, 1);
            inkling2_markov_rnn_gates(ikd.mk_proj, d.mk_rnn_bias.f(), ikd.mk_state, ikd.mk_lat, R, s);
            if (d.mk_hid_out.type != GGML_TYPE_BF16) quant(ikd.mk_lat, df_bxq, R, 1);
            ik_dspark_mat(d.mk_hid_out, ikd.mk_lat, df_bxq, ikd.mk_dh, 1);
            inkling2_vec_add2(hi, ikd.mk_dh, d.mk_hid_bias.f(), ikd.mk_h, n, s);

            // Project corrected hidden state through trunk's LM head (supports quantized & 2-GPU HEAD_SPLIT)
            lm_head_draft(ikd.mk_h, mtp_logits, 1);
            if (hp.final_logit_softcap > 0.0f) inkling2_logit_softcap(mtp_logits, V, hp.final_logit_softcap, s);
            if (cd_on) {
                strata::kernels::coupled_draft_sample(mtp_logits, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                      df_cell_d + i, cd_scratch, mtp_amax + i, mtp_prob + i, s);
            } else {
                argmax_prob_w(mtp_logits, V, mtp_amax + i, mtp_prob + i, 1, s);
            }
            if (use_early) {
                store_drafts(mtp_amax + i, mtp_prob + i, 1, df_tok_d + i, df_prob_d + i, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, kIkD + "draft sync failed");
                df_tok[i] = *(volatile int32_t*) (df_tok_h + i);
                df_prob[i] = *(volatile float*) (df_prob_h + i);
                eg_P *= m.dgate.q(i, df_prob[i]);
                eg_E += eg_P;
                const double v = eg_E - eg_l * (m.dgate.c(i + 2) + eg_d);
                if (v > eg_best) {
                    eg_best = v;
                    eg_bn = i + 1;
                }
                if (ssd_policy::dspark_markov_can_stop(i, max_nd, eg_P, eg_E, eg_best, eg_bn, eg_l, eg_explore,
                                                       [&](int T) { return m.dgate.c(T) + eg_d; })) {
                    n_done = i + 1;
                    break;
                }
            }
        }
        if (!use_early) store_drafts(mtp_amax, mtp_prob, max_nd, df_tok_d, df_prob_d, s);
    } catch (const std::exception& e) {
        return m.fail(err, kIkD + "draft: " + e.what());
    }

    if (!use_early) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, kIkD + "draft sync failed");
        for (int i = 0; i < max_nd; ++i) {
            df_tok[i] = *(volatile int32_t*) (df_tok_h + i);
            df_prob[i] = *(volatile float*) (df_prob_h + i);
        }
    }
    df_n = n_done;
    df_last_ms = ms_since(t0);
    return true;
}

}  // namespace strata::x
