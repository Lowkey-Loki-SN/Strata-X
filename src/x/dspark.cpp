// src/x/dspark.cpp - moex: DeepSeek-V4's DSpark drafter, as llama.cpp runs it (--spec-type draft-dspark -md FILE):
//   * the model: src/models/dflash.cpp - load_arch_hparams / load_arch_tensors (the dsv4_hc_mult branch), graph_dsv4 (the
//     DeepSeek-V4 decoder, "dual-mode by batch type") and build_dspark_markov_head;
//   * the loop: common/speculative.cpp common_speculative_impl_draft_dflash (is_dspark) - process() after every target batch,
//     draft() before every verify window; tools/server/server-context.cpp drops the drafter's cells past the committed
//     position after every draft.
// What it is: three DeepSeek-V4 blocks (ratio 0: the raw 128-position window only, sinks, the grouped output, mHC x 4, their
// own 256 routed experts and a shared one) over the TRUNK's features.  After the trunk reads rows (a prompt chunk, a decode
// window), each row's features - the mean of the trunk's four residual streams at the input of each of the drafter's
// target layers, n_layer being the trunk's output (deepseek4.cpp build_hc_mean as layer_inp) - are fused (fc, enc norm) and
// projected through every block's own wkv (kv_norm, plain RoPE) into that block's K = V ring at the row's position
// ("inject").  A draft step decodes the noise block [anchor, mask x (n - 1)] at the positions after the committed ones -
// non-causal inside the block - through the three blocks, the drafter's head reduce and norm, the TRUNK's output head, then
// the Markov head: position i's logits plus w2 . w1[prev], prev the argmax of position i - 1 (the anchor first); the drafts
// are those argmaxes (llama.cpp's draft sampler takes its top candidate).  The block's own ring rows sit past the committed
// position and are overwritten by the next inject before any read - llama.cpp removes those cells instead.
//
// Here: its dense weights on the last GPU (the trunk's output head is there too), its blocks appended to the engine's layer
// table at L[n_load ..] (so the DeepSeek-V4 attention and mHC code runs them unchanged), its experts in a pinned RAM arena
// of their own, computed by the CPU pool.  Eager (no graphs) for now.
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/x/dsv41_kernels.hpp"

#include "ggml.h"

#include <fcntl.h>
#include <unistd.h>

#include <emmintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace strata::x {

namespace {
bool dspark_graph_on() { return dsv41_dspark_graph_env(); }

void bf16_rows_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t b = (uint32_t) src[i] << 16;
        std::memcpy(dst + i, &b, sizeof(float));
    }
}
}  // namespace

int Engine::Impl::dsp_k(int64_t il) const {
    if (!dsp) return -1;
    for (size_t k = 0; k < dsp->tl.size(); ++k)
        if (dsp->tl[k] == il) return (int) k;
    return -1;
}

bool Engine::Impl::load_dspark(std::string& err) {
    if (opt.dspark.empty() || hp.arch == Arch::inkling2) return true;
    if (hp.v41) return load_dspark_v41(err);   // DeepSeek-V4.1's drafter rides in its own GGUF and pack (dsv41.cpp)
    if (hp.arch != Arch::dsv4) return fail(err, "--draft-dspark drafts for DeepSeek-V4 (a deepseek4 GGUF)");
    auto d = std::make_unique<Dspark>();
    try {
        d->gm = std::make_unique<strata::GgufModel>(strata::GgufModel::open(opt.dspark));
    } catch (const std::exception& e) {
        return fail(err, std::string("the DSpark drafter: ") + e.what());
    }
    const strata::GgufFile& mt = d->gm->meta();
    const strata::MetaValue* a = mt.get("general.architecture");
    if (!a || a->s != "dflash") return fail(err, "the DSpark drafter: not a dflash GGUF");
    auto num = [&](const char* k, double def, bool req, double& v) -> bool {
        const strata::MetaValue* x = mt.get(std::string("dflash.") + k);
        if (!x) {
            if (req) return fail(err, std::string("the DSpark drafter: missing dflash.") + k);
            v = def;
            return true;
        }
        v = x->num();
        return true;
    };
    double nl = 0, bs = 0, emb = 0, heads = 0, kl = 0, rot = 0, ql = 0, swa = 0, ne = 0, nu = 0, nff = 0, gate = 0, nsh = 0;
    double ews = 1, hcm = 0, sk = 0, hce = 0, eps = 0, fb = 10000, og = 0, ol = 0, nhash = 0;
    if (!num("block_count", 0, true, nl) || !num("block_size", 0, true, bs) || !num("embedding_length", 0, true, emb) ||
        !num("attention.head_count", 0, true, heads) || !num("attention.key_length", 0, true, kl) ||
        !num("rope.dimension_count", 0, true, rot) || !num("attention.q_lora_rank", 0, true, ql) ||
        !num("attention.sliding_window", 0, true, swa) || !num("expert_count", 0, true, ne) || !num("expert_used_count", 0, true, nu) ||
        !num("expert_feed_forward_length", 0, true, nff) || !num("expert_gating_func", 0, true, gate) ||
        !num("expert_shared_count", 0, true, nsh) || !num("expert_weights_scale", 1, false, ews) ||
        !num("hyper_connection.count", 0, true, hcm) || !num("hyper_connection.sinkhorn_iterations", 0, true, sk) ||
        !num("hyper_connection.epsilon", 0, true, hce) || !num("attention.layer_norm_rms_epsilon", 0, true, eps) ||
        !num("rope.freq_base", 10000, false, fb) || !num("attention.output_group_count", 0, true, og) ||
        !num("attention.output_lora_rank", 0, true, ol) || !num("hash_layer_count", 0, false, nhash))
        return false;
    // the drafter's blocks run through the trunk's DeepSeek-V4 code: the same geometry, eps, mHC and routing
    if ((int64_t) emb != hp.n_embd || (int64_t) heads != hp.n_head || (int64_t) kl != hp.hd_k || (int64_t) rot != hp.n_rot ||
        (int64_t) ql != hp.q_lora || (int64_t) swa != hp.n_swa || (int64_t) ne != hp.n_expert || (int64_t) nu != hp.n_used ||
        (int64_t) nff != hp.n_ff_exp || gate != 4 || nsh != 1 || (float) ews != hp.ew_scale || (int64_t) hcm != hp.hc ||
        (int64_t) sk != hp.sinkhorn_iters || (float) hce != hp.hc_eps || (float) eps != hp.rms_eps || (float) fb != hp.rope_base ||
        (int64_t) og != hp.o_groups || (int64_t) ol != hp.o_lora || nhash != 0)
        return fail(err, "the DSpark drafter's geometry differs from the trunk's (it must be this DeepSeek-V4's drafter)");
    if (const strata::MetaValue* x = mt.get("dflash.attention.compress_ratios"))
        for (const auto& it : x->items)
            if (it.num() != 0) return fail(err, "the DSpark drafter: compressed attention (llama.cpp requires ratio 0 on every block)");
    if (const strata::MetaValue* x = mt.get("dflash.sample_from_anchor"); x && x->s != "true")
        return fail(err, "the DSpark drafter: sample_from_anchor false (a bonus-anchor export) is not supported");
    const strata::MetaValue* tl = mt.get("dflash.target_layers");
    if (!tl || tl->type != strata::MetaType::ARRAY || tl->items.empty()) return fail(err, "the DSpark drafter: no dflash.target_layers");
    for (const auto& it : tl->items) {
        const int64_t il = (int64_t) it.num();
        if (il < 0 || il > hp.n_layer) return fail(err, "the DSpark drafter: target layer " + std::to_string(il) + " out of range");
        d->tl.push_back(il);
    }
    d->n = (int64_t) nl;
    d->block = (int) bs;
    d->base = n_load;
    Stage& lg = last_stage();
    const int di_last = (int) stages.size() - 1;
    for (int64_t il : d->tl)   // the features are captured on the last GPU
        if (il < hp.n_layer && ldev[(size_t) il] != di_last)
            return fail(err, "the DSpark drafter's target layer " + std::to_string(il) + " is not on the last GPU (--split)");

    // the dense tensors (everything but the routed experts) into one allocation on the last GPU
    struct Item {
        const strata::TensorInfo* ti;
        size_t shard;
        uint64_t bytes, off;
    };
    std::vector<Item> items;
    uint64_t total = 0;
    for (size_t sh = 0; sh < d->gm->size(); ++sh)
        for (const auto& ti : d->gm->shard(sh).tensors()) {
            const std::string& nm = ti.name;
            if (nm.size() > 12 && nm.compare(nm.size() - 12, 12, "_exps.weight") == 0) continue;
            const uint64_t b = strata::tensor_payload_bytes(ti);
            if (!b || !d->gm->in_bounds(ti, sh)) return fail(err, "the DSpark drafter: tensor " + nm + " of unknown size");
            items.push_back({&ti, sh, b, total});
            total += (b + 255) & ~uint64_t(255);
        }
    set_dev(lg.dev);
    if (cudaMalloc(&d->dense, total) != cudaSuccess)
        return fail(err, "the DSpark drafter: " + std::to_string(total >> 20) + " MiB of dense weights on GPU " + std::to_string(lg.dev));
    for (const auto& it : items) {
        uint8_t* dst = static_cast<uint8_t*>(d->dense) + it.off;
        if (cudaMemcpy(dst, d->gm->shard(it.shard).tensor_data(*it.ti), it.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail(err, "the DSpark drafter: upload of " + it.ti->name);
        DT x;
        x.d = dst;
        x.type = (int) it.ti->type;
        for (size_t k = 0; k < it.ti->shape.size() && k < 4; ++k) x.ne[k] = (int64_t) it.ti->shape[k];
        x.bytes = it.bytes;
        d->t[it.ti->name] = x;
    }
    auto get = [&](const std::string& nm, DT& x, bool req) -> bool {
        auto f = d->t.find(nm);
        if (f == d->t.end()) {
            if (req) return fail(err, "the DSpark drafter: missing tensor " + nm);
            return true;
        }
        x = f->second;
        return true;
    };
    const int64_t n = hp.n_embd, V = hp.n_vocab, E = hp.n_expert;
    if (!get("fc.weight", d->fc, true) || !get("enc.output_norm.weight", d->enc_norm, true) ||
        !get("output_norm.weight", d->out_norm, true) || !get("output_hc_fn.weight", d->hc_fn, true) ||
        !get("output_hc_base.weight", d->hc_base, true) || !get("output_hc_scale.weight", d->hc_scale, true))
        return false;
    if (d->fc.n_in() != (int64_t) d->tl.size() * n || d->fc.n_out() != n || !kn::native_mmvq_supported(d->fc.type))
        return fail(err, "the DSpark drafter: fc.weight is not [n_target * n_embd, n_embd] of a GPU type");
    if (d->hc_fn.type != 0 || d->hc_base.type != 0 || d->hc_scale.type != 0 || d->enc_norm.type != 0 || d->out_norm.type != 0)
        return fail(err, "the DSpark drafter: its norms and head reduce must be F32");
    // the Markov head [rank, n_vocab] BF16 each: F32 copies on the last GPU, row t = token t's rank vector
    {
        DT w1, w2;
        if (!get("markov_w1.weight", w1, true) || !get("markov_w2.weight", w2, true)) return false;
        if (w1.type != GGML_TYPE_BF16 || w2.type != GGML_TYPE_BF16 || w1.ne[1] != V || w2.ne[1] != V || w1.ne[0] != w2.ne[0])
            return fail(err, "the DSpark drafter: markov_w1 / markov_w2 are not BF16 [rank, n_vocab]");
        d->rank = w1.ne[0];
        std::vector<float> h((size_t) (d->rank * V));
        for (int which = 0; which < 2; ++which) {
            size_t shd = 0;
            const strata::TensorInfo* ti = d->gm->find(which == 0 ? "markov_w1.weight" : "markov_w2.weight", &shd);
            bf16_rows_to_f32(reinterpret_cast<const uint16_t*>(d->gm->shard(shd).tensor_data(*ti)), h.data(), h.size());
            float* dv = lg.dalloc<float>(h.size(), err);
            if (!dv || cudaMemcpy(dv, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the DSpark drafter: the Markov head's F32 copy");
            (which == 0 ? d->w1 : d->w2) = dv;
        }
    }
    // its blocks, appended to the layer table (ratio 0, on the last GPU)
    const int64_t base = d->base, NB = d->n;
    L.resize((size_t) (base + NB));
    ldev.resize((size_t) (base + NB), di_last);
    hp.cratio.resize((size_t) (base + NB), 0);
    hp.head_kv.resize((size_t) (base + NB), 1);
    std::vector<double> cl_exp((size_t) NB, hp.clamp_exp.empty() ? 0.0 : hp.clamp_exp.back()), cl_sh = cl_exp;
    if (const strata::MetaValue* x = mt.get("dflash.swiglu_clamp_exp"))
        for (size_t j = 0; j < (size_t) NB && j < x->items.size(); ++j) cl_exp[j] = x->items[j].num();
    if (const strata::MetaValue* x = mt.get("dflash.swiglu_clamp_shexp"))
        for (size_t j = 0; j < (size_t) NB && j < x->items.size(); ++j) cl_sh[j] = x->items[j].num();
    else
        cl_sh = cl_exp;
    hp.clamp_exp.resize((size_t) (base + NB));
    hp.clamp_sh.resize((size_t) (base + NB));
    uint64_t blob = 0;
    for (int64_t j = 0; j < NB; ++j) {
        hp.clamp_exp[(size_t) (base + j)] = (float) cl_exp[(size_t) j];
        hp.clamp_sh[(size_t) (base + j)] = (float) cl_sh[(size_t) j];
        Layer& l = L[(size_t) (base + j)];
        auto nm = [&](const char* sfx) { return "blk." + std::to_string(j) + "." + sfx; };
        bool ok = get(nm("attn_norm.weight"), l.attn_norm, true) && get(nm("ffn_norm.weight"), l.ffn_norm, true) &&
                  get(nm("hc_attn_fn.weight"), l.hc_attn_fn, true) && get(nm("hc_attn_base.weight"), l.hc_attn_base, true) &&
                  get(nm("hc_attn_scale.weight"), l.hc_attn_scale, true) && get(nm("hc_ffn_fn.weight"), l.hc_ffn_fn, true) &&
                  get(nm("hc_ffn_base.weight"), l.hc_ffn_base, true) && get(nm("hc_ffn_scale.weight"), l.hc_ffn_scale, true) &&
                  get(nm("attn_q_a.weight"), l.q_a, true) && get(nm("attn_q_a_norm.weight"), l.q_a_norm, true) &&
                  get(nm("attn_q_b.weight"), l.q_b, true) && get(nm("attn_kv.weight"), l.wkv, true) &&
                  get(nm("attn_kv_a_norm.weight"), l.kv_a_norm, true) && get(nm("attn_sinks.weight"), l.sinks, true) &&
                  get(nm("attn_output_a.weight"), l.wo_a, true) && get(nm("attn_output_b.weight"), l.wo_b, true) &&
                  get(nm("ffn_gate_inp.weight"), l.gate_inp, true) && get(nm("exp_probs_b.bias"), l.probs_b, true) &&
                  get(nm("ffn_gate_shexp.weight"), l.sh_gate, true) && get(nm("ffn_up_shexp.weight"), l.sh_up, true) &&
                  get(nm("ffn_down_shexp.weight"), l.sh_down, true);
        if (!ok) return false;
        for (const DT* x : {&l.q_a, &l.q_b, &l.wkv, &l.wo_a, &l.wo_b, &l.sh_gate, &l.sh_up, &l.sh_down})
            if (!kn::native_mmvq_supported(x->type)) return fail(err, "the DSpark drafter: a block projection of a type with no GPU kernel");
        if (l.hc_attn_fn.type != 0 || l.hc_ffn_fn.type != 0 || l.sinks.type != 0 || l.probs_b.type != 0)
            return fail(err, "the DSpark drafter: its mixers, sinks and bias must be F32");
        // the router: BF16 -> an F32 copy (exact), as the trunk's (dsv4.cpp)
        if (l.gate_inp.type == GGML_TYPE_BF16) {
            size_t shd = 0;
            const strata::TensorInfo* ti = d->gm->find(nm("ffn_gate_inp.weight"), &shd);
            std::vector<float> w((size_t) (n * E));
            bf16_rows_to_f32(reinterpret_cast<const uint16_t*>(d->gm->shard(shd).tensor_data(*ti)), w.data(), w.size());
            float* dw = lg.dalloc<float>(w.size(), err);
            if (!dw || cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the DSpark drafter: the router's F32 copy");
            l.gate_inp.d = dw;
            l.gate_inp.type = 0;
        } else if (l.gate_inp.type != 0) {
            return fail(err, "the DSpark drafter: " + nm("ffn_gate_inp.weight") + " is neither BF16 nor F32");
        }
        // the routed experts' native format (one per block: its SwiGLU limit)
        size_t sg = 0, sd = 0;
        const strata::TensorInfo* g = d->gm->find(nm("ffn_gate_exps.weight"), &sg);
        const strata::TensorInfo* dn = d->gm->find(nm("ffn_down_exps.weight"), &sd);
        std::string ferr;
        if (!g || !dn || !kc::native_fmt((int) g->type, (int) dn->type, n, hp.n_ff_exp, l.fmt, ferr))
            return fail(err, "the DSpark drafter's experts: " + ferr);
        l.fmt.swiglu_limit = hp.clamp_exp[(size_t) (base + j)];
        blob = std::max<uint64_t>(blob, (l.fmt.bytes + 4095) & ~(uint64_t) 4095);
        // its K = V ring (the trunk's raw-ring geometry: the window plus the longest batch)
        l.raw_rows = dsv4_raw_rows();
        if (!(l.raw = lg.dalloc<uint16_t>((size_t) (l.raw_rows * hp.hd_k), err))) return false;
    }
    // the routed experts: [gate | up | down] blobs in a pinned arena, read from the file by a few threads
    d->blob = blob;
    const uint64_t arena_bytes = (uint64_t) NB * E * blob;
    d->arena = std::make_unique<strata::core::PinnedArena>(arena_bytes);
    if (!d->arena->valid()) return fail(err, "the DSpark drafter: " + std::to_string(arena_bytes >> 20) + " MiB of RAM for its experts");
    {
        const auto t0 = clk::now();
        std::vector<std::thread> th;
        std::atomic<int64_t> next{0};
        std::atomic<bool> bad{false};
        const int nthr = 8;
        for (int w = 0; w < nthr; ++w)
            th.emplace_back([&] {
                for (int64_t key; !bad && (key = next.fetch_add(1)) < NB * E;) {
                    const int64_t j = key / E, e = key % E;
                    const Layer& l = L[(size_t) (base + j)];
                    uint8_t* dst = d->arena->data() + (uint64_t) key * blob;
                    const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
                    const size_t offs[3] = {0, l.fmt.up_off, l.fmt.down_off};
                    for (int part = 0; part < 3; ++part) {
                        size_t shd = 0;
                        const strata::TensorInfo* ti = d->gm->find("blk." + std::to_string(j) + "." + names[part], &shd);
                        if (!ti) {
                            bad = true;
                            return;
                        }
                        const uint64_t pay = strata::tensor_payload_bytes(*ti);
                        const uint64_t want = part < 2 ? (uint64_t) hp.n_ff_exp * l.fmt.gu_row : (uint64_t) hp.n_embd * l.fmt.d_row;
                        if (pay == 0 || pay % (uint64_t) E || pay / (uint64_t) E != want) {   // a type the reader cannot size: 0 bytes
                            bad = true;
                            return;
                        }
                        const uint64_t slice = pay / (uint64_t) E;
                        std::memcpy(dst + offs[part], d->gm->shard(shd).tensor_data(*ti) + (uint64_t) e * slice, slice);
                    }
                }
            });
        for (auto& t : th) t.join();
        if (bad) return fail(err, "the DSpark drafter: an expert tensor is missing or not n_expert slices of its blob part");
        if (opt.verbose)
            fprintf(stderr, "strata-x: DSpark drafter: %lld blocks, %lld experts (%.2f GiB pinned) read in %.1f s, block size %d, "
                            "target layers",
                    (long long) NB, (long long) (NB * E), arena_bytes / 1073741824.0, ms_since(t0) / 1000.0, d->block);
        for (int64_t il : d->tl) fprintf(stderr, opt.verbose ? " %lld" : "", (long long) il);
        if (opt.verbose) fprintf(stderr, "; dense %.2f GiB on GPU %d\n", total / 1073741824.0, lg.dev);
        // the file's pages leave the page cache (the experts are pinned copies now)
        for (size_t sh = 0; sh < d->gm->size(); ++sh)
            if (const int fd = open(d->gm->shard(sh).path().c_str(), O_RDONLY); fd >= 0) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                close(fd);
            }
    }
    // the mask token: the drafter's block positions after the anchor
    // llama.cpp: llama_vocab_mask of the drafter's vocabulary - its tokenizer.ggml.mask_token_id (128799 in this drafter)
    if (opt.dspark_mask >= 0) d->mask = opt.dspark_mask;
    else if (const strata::MetaValue* x = mt.get("tokenizer.ggml.mask_token_id")) d->mask = (int32_t) x->num();
    else return fail(err, "the DSpark drafter declares no tokenizer.ggml.mask_token_id (--dspark-mask ID)");
    if (d->mask < 0 || d->mask >= V) return fail(err, "the DSpark drafter: mask token out of the vocabulary");
    // the last stage's buffers: the features of up to max(kTmax, the window) rows
    lg.dsp_rows = (int) std::max<int64_t>(kTmax, hp.n_swa);
    const int64_t nt = (int64_t) d->tl.size();
    if (!(lg.dsp_feat = lg.dalloc<float>((size_t) (lg.dsp_rows * nt * n), err)) ||
        !(lg.dsp_tmp = lg.dalloc<float>((size_t) (lg.dsp_rows * n), err)) || !(lg.dsp_g = lg.dalloc<float>((size_t) (lg.dsp_rows * n), err)) ||
        !(lg.dsp_logits = lg.dalloc<float>((size_t) kTmax * V, err)) || !(lg.dsp_bias = lg.dalloc<float>((size_t) V, err)) ||
        !(lg.dsp_dprev = lg.dalloc<int32_t>((size_t) kTmax + 1, err)) || !(lg.dsp_dprob = lg.dalloc<float>((size_t) kTmax, err)))
        return false;
    reset_dev_cache();
    dsp = std::move(d);
    return true;
}

// ------------------------------------------------------------------ the trunk's features and the injection

void Stage::dspark_capture(int il, int r0, int rows) {
    if (!m.dsp || !last || rows <= 0) return;
    const int k = m.dsp_k(il);
    if (k < 0) return;
    const int n = (int) hp.n_embd, nt = (int) m.dsp->tl.size();
    rows = std::min(rows, dsp_rows);
    mhc_mean_w(R + (size_t) r0 * hp.hc * n, dsp_tmp, n, rows, s);   // deepseek4.cpp build_hc_mean (layer_inp)
    cudaMemcpy2DAsync(dsp_feat + (size_t) k * n, (size_t) nt * n * sizeof(float), dsp_tmp, (size_t) n * sizeof(float),
                      (size_t) n * sizeof(float), (size_t) rows, cudaMemcpyDeviceToDevice, s);
}

/// dflash.cpp graph_dsv4, the embd batch: g = RMS(fc . features, enc norm); per block kv = RMS(wkv . g, kv_norm) with plain RoPE
/// on its last 64 dims (rope base, no YaRN: ggml_rope_ext(.., freq_base, 1, 0, 1, 0, 0)) into the block's ring at the row's position.
bool Stage::dspark_inject(int rows, int64_t pos0, std::string& err, bool use_graph) {
    Engine::Impl::Dspark& d = *m.dsp;
    const int n = (int) hp.n_embd, D = (int) hp.hd_k, nf = (int) (d.tl.size() * n);
    const Dsv4Rope rp = dsv4_rope_p0(hp.rope_base);
    rows = std::min(rows, dsp_rows);
    if (dspark_graph_on() && use_graph && m.graphs_on && !dsp_graphs_off && !m.rec && dsp_pos_h &&
        rows >= 1 && rows <= std::min(SB, kTmax)) {
        use(win);
        m.set_dev(dev);
        *(volatile int64_t*) (dsp_pos_h + 0) = pos0;
        if (!dsp_inj_gx.count(rows) && ++dsp_inj_uses[rows] >= 2) {
            cudaStreamSynchronize(s);
            cudaGraph_t g = nullptr;
            std::string why;
            gpos = d_pos;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    window_load(dsp_pos_d + 0, nullptr, nullptr, d_pos, nullptr, 0, nullptr, 0, 0, 0, s);
                    quant(dsp_feat, xq, nf, rows);
                    pj(d.fc, dsp_feat, xq, dsp_g, rows);
                    rms_norm(dsp_g, d.enc_norm.f(), dsp_g, rows, n, hp.rms_eps, s);
                    quant(dsp_g, xq, n, rows);
                    for (int64_t j = 0; j < d.n; ++j) {
                        const Layer& l = L[(size_t) (d.base + j)];
                        pj(l.wkv, dsp_g, xq, dkv, rows);
                        rms_norm(dkv, l.kv_a_norm.f(), dkv, rows, D, hp.rms_eps, s);
                        dsv4_rope(dkv, dkv, rows, 1, D, D - (int) hp.n_rot, rp, false, 0, s, gpos);
                        if (hp.v41) dsv41_fq_fp8(dkv, rows, D, s);
                        dsv4_raw_store(dkv, l.raw, (int) l.raw_rows, 0, rows, s, gpos);
                    }
                } catch (const std::exception& e) {
                    why = e.what();
                }
                const cudaError_t ce = cudaStreamEndCapture(s, &g);
                cudaGraphExec_t ex = nullptr;
                if (why.empty() && ce == cudaSuccess && g && cudaGraphInstantiate(&ex, g, 0) == cudaSuccess) {
                    dsp_inj_gx[rows] = ex;
                    if (m.opt.verbose)
                        fprintf(stderr, "strata-x: GPU %d: captured the DSpark inject graph for %d row%s\n", dev, rows,
                                rows == 1 ? "" : "s");
                } else {
                    fprintf(stderr, "strata-x: DSpark inject graphs off: %s\n", why.empty() ? cudaGetErrorString(ce) : why.c_str());
                    dsp_graphs_off = true;
                }
                if (g) cudaGraphDestroy(g);
            } else {
                dsp_graphs_off = true;
            }
            gpos = nullptr;
            cudaGetLastError();
        }
        if (dsp_inj_gx.count(rows)) {
            if (cudaGraphLaunch(dsp_inj_gx[rows], s) != cudaSuccess)
                return m.fail(err, "DSpark inject: the graph launch failed");
            return true;
        }
    }
    try {
        for (int r0 = 0; r0 < rows; r0 += SB) {   // in the active scratch's sub-batches
            const int tn = std::min(SB, rows - r0);
            const float* f = dsp_feat + (size_t) r0 * nf;
            float* g = dsp_g + (size_t) r0 * n;
            quant(f, xq, nf, tn);
            pj(d.fc, f, xq, g, tn);
            rms_norm(g, d.enc_norm.f(), g, tn, n, hp.rms_eps, s);
            quant(g, xq, n, tn);
            for (int64_t j = 0; j < d.n; ++j) {
                const Layer& l = L[(size_t) (d.base + j)];
                pj(l.wkv, g, xq, dkv, tn);
                rms_norm(dkv, l.kv_a_norm.f(), dkv, tn, D, hp.rms_eps, s);
                dsv4_rope(dkv, dkv, tn, 1, D, D - (int) hp.n_rot, rp, false, pos0 + r0, s);
                if (hp.v41) dsv41_fq_fp8(dkv, tn, D, s);   // DeepSeek-V4.1: main_kv rounded to FP8 (model.py act_quant)
                dsv4_raw_store(dkv, l.raw, (int) l.raw_rows, pos0 + r0, tn, s);
            }
        }
    } catch (const std::exception& e) {
        return m.fail(err, std::string("DSpark inject: ") + e.what());
    }
    return true;
}

// ------------------------------------------------------------------ a draft step

/// One drafter block's MoE over T rows (DSV4_SPEC 3.11 as build_moe_ffn: sqrt-softplus top-k with its bias, normalized weights
/// times expert_weights_scale; the routed experts on the CPU pool from the drafter's arena, the shared expert on the GPU meanwhile).
bool Stage::dspark_moe(int il, int T, std::string& err) {
    const Engine::Impl::Dspark& d = *m.dsp;
    ExpertSrc src;
    src.g = d.arena->data() + (uint64_t) ((il - d.base) * hp.E_of(il)) * d.blob;
    src.gs = d.blob;
    return arena_moe(il, T, src, err);   // dsv4_mtp.cpp
}

/// STRATA_DSV41_DSPARK_VRAM_MIB, between two draft steps (the stream idle: the last step's results are read): at most two
/// experts not yet resident - the most routed first - take a free slot, or a resident's whose count theirs leads by half and
/// two.  The blob and then the table are copied on the stage's stream, so the next step's graph finds both.
bool Stage::dspark_vram_promote(std::string& err) {
    Engine::Impl::Dspark& d = *m.dsp;
    Engine::Impl::Dspark::Vram& v = d.vram;
    if ((++v.steps & 255) == 0)
        for (float& h : v.heat) h *= 0.5f;
    const int64_t E = hp.E_of((int) d.base);
    bool changed = false, upload_failed = false;
    for (int pass = 0; pass < 2; ++pass) {
        int best = -1;
        float hb = 2.5f;
        for (size_t key = 0; key < v.heat.size(); ++key)
            if (v.res[key] < 0 && v.heat[key] > hb) {
                hb = v.heat[key];
                best = (int) key;
            }
        if (best < 0) break;
        int slot = -1;
        for (int si = 0; si < v.slots && slot < 0; ++si)
            if (v.owner[(size_t) si] < 0) slot = si;
        if (slot < 0) {
            float hmin = 0.0f;
            for (int si = 0; si < v.slots; ++si) {
                const float h = v.heat[(size_t) v.owner[(size_t) si]];
                if (slot < 0 || h < hmin) {
                    hmin = h;
                    slot = si;
                }
            }
            if (slot < 0 || hb <= 1.5f * hmin + 2.0f) break;
            v.res[(size_t) v.owner[(size_t) slot]] = -1;   // (the victim out, its slot free until the upload below is queued)
            v.owner[(size_t) slot] = -1;
            changed = true;
        }
        const size_t bytes = L[(size_t) (d.base + best / E)].fmt.bytes;
        if (cudaMemcpyAsync(v.base + (size_t) slot * d.blob, d.arena->data() + (uint64_t) best * d.blob, bytes, cudaMemcpyHostToDevice,
                            s) != cudaSuccess) {
            upload_failed = true;   // (the table below still goes up: the host's and the device's agree on what is resident)
            break;
        }
        v.owner[(size_t) slot] = best;
        v.res[(size_t) best] = slot;
        ++v.uploads;
        changed = true;
    }
    // (a pageable source of a few KB: cudaMemcpyAsync stages it before it returns, so the host's table may change again)
    if (changed && cudaMemcpyAsync(v.d_res, v.res.data(), v.res.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
        return m.fail(err, "DSpark: the residency table's upload failed");
    if (upload_failed) return m.fail(err, "DSpark: an expert's upload to the GPU failed");
    return true;
}

/// llama.cpp's draft(): the noise block [anchor, mask x (n - 1)] at positions pos.. through the drafter (graph_dsv4, the token
/// batch: hc_init, three blocks with non-causal attention, the head reduce, its output norm, the trunk's output head), then the
/// Markov head along the block (build_dspark_markov_head: prev = the anchor; logits_i + w2 . w1[prev]; prev = their argmax) -
/// the drafts are the argmaxes (llama.cpp's draft sampler, top-k 10, reads its top candidate) with their probabilities.
bool Stage::dspark_draft(int32_t anchor, int64_t pos, int n_draft, std::string& err) {
    Engine::Impl::Dspark& d = *m.dsp;
    static const bool timing = std::getenv("STRATA_X_DSPARK_TIMING") != nullptr;   // where a draft step's time goes
    static double t_all = 0, t_pool = 0, t_markov = 0;
    static int t_cnt = 0;
    const auto t_start = clk::now();
    const double pool0 = st.ms_pool;
    const int n = (int) hp.n_embd, V = (int) hp.n_vocab, T = std::min(n_draft, std::min(d.block, kTmax));
    // (STRATA_DSV41_DSPARK_VRAM_MIB) the same for the engine's life, so a captured graph and the host agree on the path
    Engine::Impl::Dspark::Vram& dv = d.vram;
    const bool dv_on = dv.base && dv.slots > 0 && hit_g && hit_u && hit_xq && hit_parts && d_hslot && dd_mask && db_mask;
    dsp_n = 0;
    if (T < 1) return true;
    use(win);
    int32_t toks[kTmax];
    toks[0] = anchor;
    for (int i = 1; i < T; ++i) toks[i] = d.mask;
    const bool use_dsp_graph = dspark_graph_on() && d.v41 && m.graphs_on && !dsp_graphs_off && !m.rec &&
                               dsp_emb_h && dsp_tok_h && dsp_pos_h && db_seq && db_flag && d_pub_cnt && d_wait_cnt;
    if (dv.base && dv.slots > 0 && (!dv_on || !use_dsp_graph)) {   // (the reserved experts idle: said once a run)
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            fprintf(stderr, "strata-x: STRATA_DSV41_DSPARK_VRAM_MIB: the drafter's VRAM experts are not used for %s - its experts run on "
                            "the CPU\n", !dv_on ? "this run (the drafter's GPU has no grouped expert buffers)"
                                                : "drafts outside its captured graphs (graphs off, or a recorder's run)");
    }
    if (use_dsp_graph) {
        m.set_dev(dev);
        if (dsp_mask_cached < T) {
            if (!embd_rows(toks, T, dsp_emb_h, -1)) return m.fail(err, "DSpark: a token out of the vocabulary");
            dsp_mask_cached = T;
        } else {
            if (!embd_rows(&anchor, 1, dsp_emb_h, -1)) return m.fail(err, "DSpark: a token out of the vocabulary");
        }
        *(volatile int64_t*) (dsp_pos_h + 1) = pos;
        *(volatile int32_t*) dsp_tok_h = anchor;
        if (cd_on)
            for (int i = 0; i < T; ++i) *(volatile int32_t*) (dsp_cell_h + i) = (int32_t) (pos + i - 1);
        const int key2 = T * 2 + (cd_on ? 1 : 0);
        auto emit_markov_ops = [&] {
            copy_f32(reinterpret_cast<const float*>(dsp_tok_d), reinterpret_cast<float*>(dsp_dprev), 1, s);
            for (int i = 0; i < T; ++i) {
                float* li = dsp_logits + (size_t) i * V;
                if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                if (cd_on)
                    strata::kernels::coupled_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                          dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i, s);
                else
                    argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s);
            }
            if (d.w1_bf16) dspark_conf_gather_bf16(out, d.w1_bf16, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
            else dspark_conf_gather(out, d.w1, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
            gemv_t(d.conf.f(), dsp_cin, dsp_cout, (int) (n + d.rank), 1, T);
            store_mapped(dsp_cout, dsp_conf_d, (size_t) T, s);
            store_mapped(reinterpret_cast<const float*>(dsp_dprev + 1), reinterpret_cast<float*>(dsp_tok_d + 1), (size_t) T, s);
            store_mapped(dsp_dprob, dsp_prob_d, (size_t) T, s);
        };
        if (!dsp_gx1.count(T) && ++dsp_gx1_uses[T] >= 2) {
            cudaStreamSynchronize(s);
            cudaGraph_t g = nullptr;
            std::string why;
            gpos = d_pos;
            attn_block = true;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    const int hcn = (int) hp.hc * n;
                    window_load(dsp_pos_d + 1, dsp_emb_d, nullptr, d_pos, nullptr, 0, R, T, hcn, n, s);
                    v41_pre_reset(T);
                    for (int64_t j = 0; j < d.n; ++j) {
                        const int il = (int) (d.base + j);
                        const Layer& l = L[(size_t) il];
                        const int E = (int) hp.E_of(il), k = (int) hp.k_of(il);
                        mix_in(il, T, R, cur, coef, true);
                        attention(il, 0, T, cur, out, false);
                        mix_out(il, T, out, R, coef, true);
                        mix_in(il, T, R, cur, coef, false);
                        gemv_f32_w(l.gate_inp.f(), cur, router, n, E, T, s);
                        if (!route_publish(il, T, nullptr, nullptr)) {
                            route(il, T, nullptr);
                            doorbell_publish(ids, T * k, cur, T * n, dd_ids, dd_x, dd_seq, d_pub_cnt, s);
                        }
                        swiglu_ffn(il, T, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il], cur, shared);   // leaves cur's Q8_1 in xq
                        if (dv_on) {   // (STRATA_DSV41_DSPARK_VRAM_MIB) the resident pairs here, beside the CPU's: a decode layer's hits
                            const kc::NativeFmt& f = l.fmt;
                            const int nf = (int) hp.n_ff_exp;
                            hit_slots(ids, dv.d_res + (size_t) j * E, d_hslot, T * k, s);
                            kn::native_mmvq_grouped(f.gu_type, dv.base, (size_t) d.blob, 0, f.up_off, d_hslot, xq, k, hit_g, (size_t) nf,
                                                    hit_u, (size_t) nf, n, nf, T * k, s);
                            swiglu_clamp(hit_g, hit_u, hit_g, T * k * nf, f.swiglu_limit, s);
                            quant(hit_g, hit_xq, T * k * nf, 1);
                            kn::native_mmvq_grouped(f.d_type, dv.base, (size_t) d.blob, f.down_off, 0, d_hslot, hit_xq, 1, hit_parts,
                                                    (size_t) n, nullptr, 0, nf, n, T * k, s);
                            doorbell_wait(dd_flag, dd_abort, d_wait_cnt, s);
                            moe_combine_pairs(hit_parts, dd_rows, dd_mask, wts, shared, out, n, k, T, s);
                        } else {
                            doorbell_wait(dd_flag, dd_abort, d_wait_cnt, s);
                            moe_combine_w(dd_rows, wts, shared, out, n, k, T, s);
                        }
                        mix_out(il, T, out, R, coef, false);
                    }
                    mhc_pre_w(R, cpre, h, n, T, s);
                    copy_f32(h, out, (size_t) T * n, s);
                    rms_norm(h, d.out_norm.f(), h, T, n, hp.rms_eps, s);
                } catch (const std::exception& e) {
                    why = e.what();
                }
                const cudaError_t ce = cudaStreamEndCapture(s, &g);
                cudaGraphExec_t ex = nullptr;
                if (why.empty() && ce == cudaSuccess && g && cudaGraphInstantiate(&ex, g, 0) == cudaSuccess) {
                    dsp_gx1[T] = ex;
                    if (m.opt.verbose)
                        fprintf(stderr, "strata-x: GPU %d: captured the DSpark blocks graph for %d positions\n", dev, T);
                } else {
                    fprintf(stderr, "strata-x: DSpark blocks graphs off: %s\n", why.empty() ? cudaGetErrorString(ce) : why.c_str());
                    dsp_graphs_off = true;
                }
                if (g) cudaGraphDestroy(g);
            } else {
                dsp_graphs_off = true;
            }
            attn_block = false;
            gpos = nullptr;
            cudaGetLastError();
        }
        if (!dsp_graphs_off && !dsp_gx2.count(key2) && ++dsp_gx2_uses[key2] >= 2) {
            cudaStreamSynchronize(s);
            cudaGraph_t g = nullptr;
            std::string why;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    emit_markov_ops();
                } catch (const std::exception& e) {
                    why = e.what();
                }
                const cudaError_t ce = cudaStreamEndCapture(s, &g);
                cudaGraphExec_t ex = nullptr;
                if (why.empty() && ce == cudaSuccess && g && cudaGraphInstantiate(&ex, g, 0) == cudaSuccess) {
                    dsp_gx2[key2] = ex;
                    if (m.opt.verbose)
                        fprintf(stderr, "strata-x: GPU %d: captured the DSpark Markov graph for %d positions%s\n", dev, T,
                                cd_on ? " (coupled drafts)" : "");
                } else {
                    fprintf(stderr, "strata-x: DSpark Markov graphs off: %s\n", why.empty() ? cudaGetErrorString(ce) : why.c_str());
                    dsp_graphs_off = true;
                }
                if (g) cudaGraphDestroy(g);
            } else {
                dsp_graphs_off = true;
            }
            cudaGetLastError();
        }
        if (!dsp_graphs_off && dsp_gx1.count(T)) {
            try {
                if (cudaGraphLaunch(dsp_gx1[T], s) != cudaSuccess) return m.fail(err, "DSpark: blocks graph launch failed");
                for (int64_t j = 0; j < d.n; ++j) {
                    const int il = (int) (d.base + j);
                    const Layer& l = L[(size_t) il];
                    const int E = (int) hp.E_of(il), k = (int) hp.k_of(il);
                    const uint32_t want = ++host_seq;
                    const auto tw = clk::now();
                    uint32_t spins = 0;
                    while ((int32_t) (*db_seq - want) < 0) {
                        _mm_pause();
                        if ((++spins & 1023u) == 0 && ms_since(tw) > 30000.0) {
                            release_gpu_waits();
                            return m.fail(err, "DSpark: GPU never published block " + std::to_string(j) + "'s routing (30 s)");
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    struct Job {
                        int e, nt;
                        int t[kc::MAXT], j[kc::MAXT];
                    };
                    std::vector<Job> jobs_e;
                    for (int t = 0; t < T; ++t)
                        for (int q = 0; q < k; ++q) {
                            const int e = db_ids[t * k + q];
                            if (e < 0 || e >= E) {
                                release_gpu_waits();
                                return m.fail(err, "DSpark: block router produced expert " + std::to_string(e));
                            }
                            if (dv_on) {   // a resident expert's pair is the GPU's (the mask tells the combine whose row to take)
                                const size_t key = (size_t) j * (size_t) E + (size_t) e;
                                dv.heat[key] += 1.0f;
                                if (dv.res[key] >= 0) {
                                    db_mask[t * k + q] = 0;
                                    ++dv.hit_pairs;
                                    continue;
                                }
                                db_mask[t * k + q] = 1;
                                ++dv.miss_pairs;
                            }
                            auto it = std::find_if(jobs_e.begin(), jobs_e.end(), [&](const Job& x) { return x.e == e && x.nt < kc::MAXT; });
                            if (it == jobs_e.end()) {
                                jobs_e.push_back(Job{e, 0, {}, {}});
                                it = jobs_e.end() - 1;
                            }
                            it->t[it->nt] = t;
                            it->j[it->nt] = q;
                            it->nt++;
                        }
                    if (dv_on) {
                        ++dv.blocks;
                        if (jobs_e.empty()) ++dv.blocks_gpu;
                    }
                    if (!jobs_e.empty())
                        for (int t = 0; t < T; ++t)
                            kc::native_quant_act(l.fmt, db_x + (size_t) t * n, m.act_q.data() + (size_t) t * kc::kNativeActBytes);
                    const uint8_t* gbase = d.arena->data() + (uint64_t) (j * E) * d.blob;
                    std::vector<kc::ExpertJobMulti> jobs(jobs_e.size());
                    for (size_t i = 0; i < jobs_e.size(); ++i) {
                        kc::ExpertJobMulti& jb = jobs[i];
                        jb.blob = gbase + (uint64_t) jobs_e[i].e * d.blob;
                        jb.up = nullptr;
                        jb.down = nullptr;
                        jb.nt = jobs_e[i].nt;
                        for (int q = 0; q < jb.nt; ++q) {
                            jb.nact[q] = m.act_q.data() + (size_t) jobs_e[i].t[q] * kc::kNativeActBytes;
                            jb.out[q] = db_rows + ((size_t) jobs_e[i].t[q] * k + jobs_e[i].j[q]) * n;
                        }
                    }
                    const auto t1 = clk::now();
                    if (!jobs.empty()) {   // (a block whose pairs are all the GPU's has none)
                        std::lock_guard<std::mutex> lk(m.pool_mu);
                        m.pool->run_split_multi_native(l.fmt, jobs.data(), (int) jobs.size());
                    }
                    st.ms_pool += ms_since(t1);
                    std::atomic_thread_fence(std::memory_order_release);
                    *db_flag = ++host_flag;
                }
                if (m.draft_q4_on || m.head_lo > 0) {
                    lm_head_draft(h, dsp_logits, T);
                } else if (m.output.type == GGML_TYPE_BF16) {
                    gemv_dt(m.output, h, dsp_logits, (int) n, (int) hp.n_vocab, T);
                } else {
                    quant(h, xq, n, T);
                    mm_t(m.output, xq, dsp_logits, T);
                }
                const auto t_mk = clk::now();
                if (dsp_gx2.count(key2)) {
                    if (cudaGraphLaunch(dsp_gx2[key2], s) != cudaSuccess)
                        return m.fail(err, "DSpark: Markov graph launch failed");
                } else {
                    emit_markov_ops();
                }
                if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
                for (int i = 0; i < T; ++i) {
                    dsp_tok[i] = *(volatile int32_t*) (dsp_tok_h + 1 + i);
                    dsp_prob[i] = *(volatile float*) (dsp_prob_h + i);
                    dsp_conf[i] = *(volatile float*) (dsp_conf_h + i);
                }
                dsp_last_ms = ms_since(t_start);
                if (dv_on && !dspark_vram_promote(err)) return false;
                static const bool print = std::getenv("STRATA_X_DSPARK_PRINT") != nullptr;
                if (print) {
                    fprintf(stderr, "strata-x: DSpark round at %lld (anchor %d):", (long long) pos, anchor);
                    for (int i = 0; i < T; ++i) fprintf(stderr, " %d:%.3f", dsp_tok[i], dsp_prob[i]);
                    fprintf(stderr, "\n");
                }
                if (timing) {
                    t_markov += ms_since(t_mk);
                    t_pool += st.ms_pool - pool0;
                    t_all += dsp_last_ms;
                    if (++t_cnt % 20 == 0)
                        fprintf(stderr, "strata-x: DSpark draft step (%d positions, graph): %.1f ms, of which its experts on the CPU %.1f ms, "
                                        "the Markov head %.1f ms (mean of %d)\n",
                                T, t_all / t_cnt, t_pool / t_cnt, t_markov / t_cnt, t_cnt);
                    if (dv_on && t_cnt % 100 == 0)
                        fprintf(stderr, "strata-x: DSpark experts in VRAM: %lld of %lld routed pairs on the GPU, %lld of %lld blocks with no "
                                        "CPU expert, %lld uploads\n",
                                (long long) dv.hit_pairs, (long long) (dv.hit_pairs + dv.miss_pairs), (long long) dv.blocks_gpu,
                                (long long) dv.blocks, (long long) dv.uploads);
                }
            } catch (const std::exception& e) {
                return m.fail(err, std::string("DSpark draft (graph): ") + e.what());
            }
            dsp_n = T;
            return true;
        }
    }
    if (dsp_emb_h) {
        if (!embd_rows(toks, T, dsp_emb_h, -1)) return m.fail(err, "DSpark: a token out of the vocabulary");
        copy_f32(dsp_emb_d, cur, (size_t) T * n, s);
    } else {
        if (!upload_embd(toks, T, cur)) return m.fail(err, "DSpark: a token out of the vocabulary");
    }
    for (int hh = 0; hh < (int) hp.hc; ++hh)   // hc_init: the embedding in every stream
        cudaMemcpy2DAsync(R + (size_t) hh * n, (size_t) hp.hc * n * sizeof(float), cur, (size_t) n * sizeof(float),
                          (size_t) n * sizeof(float), (size_t) T, cudaMemcpyDeviceToDevice, s);
    if (d.v41) v41_pre_reset(T);   // DeepSeek-V4.1 (forward_spec): the blocks' carried pre-mix starts at stream 0
    try {
        // V4: llama.cpp's non-causal batch; V4.1: DSpark's block (every row sees the 128 positions before it and the block)
        (d.v41 ? attn_block : attn_noncausal) = true;
        for (int64_t j = 0; j < d.n; ++j) {
            const int il = (int) (d.base + j);
            mix_in(il, T, R, cur, coef, true);
            attention(il, pos, T, cur, out, false);
            mix_out(il, T, out, R, coef, true);
            mix_in(il, T, R, cur, coef, false);
            if (!dspark_moe(il, T, err)) {
                attn_noncausal = attn_block = false;
                return false;
            }
            mix_out(il, T, out, R, coef, false);
        }
        attn_noncausal = attn_block = false;
        if (d.v41) {   // V4.1 (forward_head): the streams collapsed with the last block's FFN pre-mix, its norm, the trunk's head
            mhc_pre_w(R, cpre, h, n, T, s);
            cudaMemcpyAsync(out, h, (size_t) T * n * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the confidence head reads x
            rms_norm(h, d.out_norm.f(), h, T, n, hp.rms_eps, s);
        } else {   // the drafter's head reduce (its output_hc_*), its output norm, the trunk's output head
            const int hcn = (int) hp.hc * n;
            rms_norm(R, nullptr, flat, T, hcn, hp.rms_eps, s);
            gemv_t(d.hc_fn.f(), flat, mixes, hcn, (int) hp.hc, T);
            dsv4_hc_head(R, mixes, d.hc_scale.f(), d.hc_base.f(), hp.hc_eps, h, n, T, s);
            rms_norm(h, d.out_norm.f(), h, T, n, hp.rms_eps, s);
        }
        if (m.draft_q4_on || m.head_lo > 0) {
            lm_head_draft(h, dsp_logits, T);
        } else if (m.output.type == GGML_TYPE_BF16) {   // moex: a GGUF set's BF16 head (the release's), as the trunk's (stage.cpp)
            gemv_dt(m.output, h, dsp_logits, (int) n, (int) hp.n_vocab, T);
        } else {
            quant(h, xq, n, T);
            mm_t(m.output, xq, dsp_logits, T);
        }
        const auto t_mk = clk::now();
        if (dsp_tok_h) {
            // Mapped copy-engine-free Markov + sampling + confidence path (one GPU sync per round)
            *(volatile int32_t*) dsp_tok_h = anchor;
            copy_f32(reinterpret_cast<const float*>(dsp_tok_d), reinterpret_cast<float*>(dsp_dprev), 1, s);
            if (cd_on)
                for (int i = 0; i < T; ++i) *(volatile int32_t*) (dsp_cell_h + i) = (int32_t) (pos + i - 1);
            for (int i = 0; i < T; ++i) {
                float* li = dsp_logits + (size_t) i * V;
                if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                if (cd_on)
                    strata::kernels::coupled_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                          dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i, s);
                else
                    argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s);
            }
            if (d.v41) {
                if (d.w1_bf16) dspark_conf_gather_bf16(out, d.w1_bf16, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
                else dspark_conf_gather(out, d.w1, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
                gemv_t(d.conf.f(), dsp_cin, dsp_cout, (int) (n + d.rank), 1, T);
                store_mapped(dsp_cout, dsp_conf_d, (size_t) T, s);
            }
            store_mapped(reinterpret_cast<const float*>(dsp_dprev + 1), reinterpret_cast<float*>(dsp_tok_d + 1), (size_t) T, s);
            store_mapped(dsp_dprob, dsp_prob_d, (size_t) T, s);
            if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
            for (int i = 0; i < T; ++i) {
                dsp_tok[i] = *(volatile int32_t*) (dsp_tok_h + 1 + i);
                dsp_prob[i] = *(volatile float*) (dsp_prob_h + i);
                if (d.v41) dsp_conf[i] = *(volatile float*) (dsp_conf_h + i);
            }
        } else {
            // Default untouched path
            cudaMemcpyAsync(dsp_dprev, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s);
            for (int i = 0; i < T; ++i) {
                float* li = dsp_logits + (size_t) i * V;
                if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s);
            }
            cudaMemcpyAsync(dsp_tok, dsp_dprev + 1, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(dsp_prob, dsp_dprob, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, s);
            if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
            if (d.v41) {   // the confidence head: proj . [x_i | markov_embed(token before draft i)] (model.py DSparkConfidenceHead)
                const int R2 = (int) (n + d.rank);
                if (d.w1_bf16) {
                    dspark_conf_gather_bf16(out, d.w1_bf16, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
                } else {
                    cudaMemcpy2DAsync(dsp_cin, (size_t) R2 * sizeof(float), out, (size_t) n * sizeof(float), (size_t) n * sizeof(float),
                                      (size_t) T, cudaMemcpyDeviceToDevice, s);
                    for (int i = 0; i < T; ++i) {
                        const int32_t pv = i == 0 ? anchor : dsp_tok[i - 1];
                        cudaMemcpyAsync(dsp_cin + (size_t) i * R2 + n, d.w1 + (size_t) pv * d.rank, (size_t) d.rank * sizeof(float),
                                        cudaMemcpyDeviceToDevice, s);
                    }
                }
                gemv_t(d.conf.f(), dsp_cin, dsp_cout, R2, 1, T);
                cudaMemcpyAsync(dsp_conf, dsp_cout, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the confidence head failed");
            }
        }
        dsp_last_ms = ms_since(t_start);
        static const bool print = std::getenv("STRATA_X_DSPARK_PRINT") != nullptr;   // draft by draft, against mainline's -lv 4 log
        if (print) {
            fprintf(stderr, "strata-x: DSpark round at %lld (anchor %d):", (long long) pos, anchor);
            for (int i = 0; i < T; ++i) fprintf(stderr, " %d:%.3f", dsp_tok[i], dsp_prob[i]);
            fprintf(stderr, "\n");
        }
        if (timing) {
            t_markov += ms_since(t_mk);
            t_pool += st.ms_pool - pool0;
            t_all += dsp_last_ms;
            if (++t_cnt % 20 == 0)
                fprintf(stderr, "strata-x: DSpark draft step (%d positions): %.1f ms, of which its experts on the CPU %.1f ms, the "
                                "Markov head %.1f ms (mean of %d)\n", T, t_all / t_cnt, t_pool / t_cnt, t_markov / t_cnt, t_cnt);
        }
    } catch (const std::exception& e) {
        attn_noncausal = attn_block = false;
        return m.fail(err, std::string("DSpark draft: ") + e.what());
    }
    dsp_n = T;
    return true;
}

}  // namespace strata::x
