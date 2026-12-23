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
//
// ERNIE-5.5-Flash's drafter (load_dspark_ernie and the `ernie` branches): the release's model.mtp.* blocks as
// moex/tools/ernie55/convert_gguf.cpp --dspark-only writes them (an ernie55_dspark GGUF), drafting through the same inject /
// draft / verify steps as V4.1's: blocks of the trunk's own geometry (checked at load), their latent routed experts in the
// arena (dsv4_mtp.cpp), the features the trunk's rows at ernie55_dspark.target_layers (the release's dspark_target_layer_ids
// + 1; n_layer the trunk's output).  The draft step follows vLLM-ERNIE's DSpark (nvidia/dspark.py) and vLLM's DSpark
// speculator, as moex/tools/ernie55/ref/dspark_accept.py runs them (Apache-2.0: THIRD_PARTY_NOTICES.md).
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/glu_act.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/x/dsv41_kernels.hpp"
#include "strata/x/ernie_kernels.hpp"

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

Engine::Impl::Dspark::Dspark() = default;
Engine::Impl::Dspark::~Dspark() {
    if (w1_host) cudaFreeHost(w1_host);
}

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
    if (hp.arch == Arch::ernie) return load_dspark_ernie(err);
    if (hp.arch != Arch::dsv4) return fail(err, "--draft-dspark drafts for DeepSeek-V4 or ERNIE-5.5");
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
        !(lg.dsp_dprev = lg.dalloc<int32_t>((size_t) kTmax + 1, err)) || !(lg.dsp_dprob = lg.dalloc<float>((size_t) kTmax, err)) ||
        !(lg.dsp_ap_scratch = lg.dalloc<uint8_t>(argmax_prob_scratch_bytes(1), err)))
        return false;
    reset_dev_cache();
    dsp = std::move(d);
    return true;
}

bool Engine::Impl::load_dspark_ernie(std::string& err) {
    auto d = std::make_unique<Dspark>();
    d->ernie = true;
    d->has_conf = true;
    try {
        d->gm = std::make_unique<strata::GgufModel>(strata::GgufModel::open(opt.dspark));
    } catch (const std::exception& e) {
        return fail(err, std::string("the ERNIE DSpark drafter: ") + e.what());
    }
    const strata::GgufFile& mt = d->gm->meta();
    const strata::MetaValue* arch = mt.get("general.architecture");
    if (!arch || arch->s != "ernie55_dspark")
        return fail(err, "the ERNIE DSpark drafter: " + opt.dspark + " is not an ernie55_dspark GGUF");
    const std::string q = "ernie55_dspark.";
    auto num = [&](const char* k, int64_t& v) -> bool {
        const strata::MetaValue* x = mt.get(q + k);
        if (!x) return fail(err, "the ERNIE DSpark drafter: missing " + q + k);
        v = (int64_t) x->num();
        return true;
    };
    int64_t nb = 0, bs = 0, rank = 0, emb = 0, heads = 0, kl = 0, rot = 0, ql = 0, swa = 0, og = 0, ol = 0;
    int64_t E = 0, k = 0, nf = 0, lat = 0;
    if (!num("block_count", nb) || !num("block_size", bs) || !num("markov_rank", rank) || !num("embedding_length", emb) ||
        !num("attention.head_count", heads) || !num("attention.key_length", kl) || !num("rope.dimension_count", rot) ||
        !num("attention.q_lora_rank", ql) || !num("attention.sliding_window", swa) || !num("attention.output_group_count", og) ||
        !num("attention.output_lora_rank", ol) || !num("expert_count", E) || !num("expert_used_count", k) ||
        !num("expert_feed_forward_length", nf) || !num("expert_latent_length", lat))
        return false;
    if (nb < 1 || bs < 2 || bs > kTmax || emb != hp.n_embd || heads != hp.n_head || kl != hp.hd_k || rot != hp.n_rot ||
        ql != hp.q_lora || swa != hp.n_swa || og != hp.o_groups || ol != hp.o_lora || E != hp.n_expert || k != hp.n_used ||
        nf != hp.n_ff_exp || lat != hp.ex())
        return fail(err, "the ERNIE DSpark drafter's geometry differs from the trunk's");
    const strata::MetaValue* tl = mt.get(q + "target_layers");
    if (!tl || tl->type != strata::MetaType::ARRAY || tl->items.empty())
        return fail(err, "the ERNIE DSpark drafter: missing ernie55_dspark.target_layers");
    Stage& lg = last_stage();
    const int di_last = (int) stages.size() - 1;
    for (const auto& it : tl->items) {
        const int64_t il = (int64_t) it.num();
        if (il < 0 || il > hp.n_layer)
            return fail(err, "the ERNIE DSpark drafter: target layer " + std::to_string(il) + " out of range");
        if (il < hp.n_layer && ldev[(size_t) il] != di_last)
            return fail(err, "the ERNIE DSpark drafter's target layer " + std::to_string(il) + " is not on the last GPU (--split)");
        d->tl.push_back(il);
    }
    if (opt.dspark_mask >= 0) d->mask = opt.dspark_mask;
    else if (const strata::MetaValue* x = mt.get("tokenizer.ggml.mask_token_id")) d->mask = (int32_t) x->num();
    else d->mask = 1024;
    if (d->mask < 0 || d->mask >= hp.n_vocab) return fail(err, "the ERNIE DSpark drafter: mask token out of vocabulary");
    d->n = nb;
    d->block = (int) bs;
    d->base = n_load;
    d->rank = rank;

    // Upload dense tensors to GPU 1; pack BF16 FP8-origin linear matrices back into exact kDtFP8 (except dual routers).
    const bool dense_fp8 = !(std::getenv("STRATA_DSV41_DENSE_FP8") && std::getenv("STRATA_DSV41_DENSE_FP8")[0] == '0');
    struct Item {
        const strata::TensorInfo* ti;
        size_t shard;
        uint64_t file_bytes, bytes, off;
        bool f8 = false;
    };
    std::vector<Item> items;
    uint64_t total = 0;
    for (size_t sh = 0; sh < d->gm->size(); ++sh)
        for (const auto& ti : d->gm->shard(sh).tensors()) {
            const std::string& nm = ti.name;
            if (nm.size() > 12 && nm.compare(nm.size() - 12, 12, "_exps.weight") == 0) continue;
            if (nm == "markov_w1.weight" || nm == "markov_w2.weight") continue;
            if (nm.size() > 18 && (nm.compare(nm.size() - 18, 18, ".attn_vha_u.weight") == 0 ||
                                   nm.compare(nm.size() - 18, 18, ".attn_vha_v.weight") == 0))
                continue;
            const uint64_t fb = strata::tensor_payload_bytes(ti);
            if (!fb || !d->gm->in_bounds(ti, sh)) return fail(err, "the ERNIE DSpark drafter: tensor " + nm + " of unknown size");
            const bool is_router = nm.size() > 19 && nm.compare(nm.size() - 19, 19, "ffn_gate_inp.weight") == 0;
            const bool try_f8 = dense_fp8 && !is_router && (int) ti.type == GGML_TYPE_BF16 && ti.shape.size() >= 2 &&
                                (ti.shape[0] % 32) == 0;
            const uint64_t b = try_f8 ? (fb / 2 + fb / 64) : fb;
            items.push_back({&ti, sh, fb, b, total, try_f8});
            total += (b + 255) & ~uint64_t(255);
        }
    set_dev(lg.dev);
    if (!(d->dense = lg.dalloc<uint8_t>((size_t) total, err)))
        return fail(err, "the ERNIE DSpark drafter: " + std::to_string(total >> 20) + " MiB of dense weights on GPU " +
                             std::to_string(lg.dev));
    int n_f8 = 0, n_f8_kept = 0;
    uint64_t f8_saved = 0;
    for (const auto& it : items) {
        uint8_t* dst = static_cast<uint8_t*>(d->dense) + it.off;
        const uint8_t* raw = d->gm->shard(it.shard).tensor_data(*it.ti);
        if (it.f8) {
            const int64_t nv = (int64_t) (it.file_bytes / 2);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw);
            std::vector<uint8_t> q((size_t) it.bytes);
            uint8_t* qs = q.data() + nv;
            bool ok_f8 = true;
            for (int64_t b = 0; b < nv / 32; ++b)
                if (!bf16_pack_fp8_block(src + b * 32, q.data() + b * 32, qs[b])) {
                    ok_f8 = false;
                    break;
                }
            if (ok_f8) {
                if (cudaMemcpy(dst, q.data(), (size_t) it.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                    return fail(err, "the ERNIE DSpark drafter: upload of " + it.ti->name);
                DT x;
                x.d = dst;
                x.s = dst + nv;
                x.type = kDtFP8;
                for (size_t di = 0; di < it.ti->shape.size() && di < 4; ++di) x.ne[di] = (int64_t) it.ti->shape[di];
                x.bytes = it.bytes;
                d->t[it.ti->name] = x;
                ++n_f8;
                f8_saved += it.file_bytes - it.bytes;
                continue;
            }
            void* b16 = lg.dalloc<uint8_t>((size_t) it.file_bytes, err);
            if (!b16 || cudaMemcpy(b16, raw, (size_t) it.file_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the ERNIE DSpark drafter: fallback BF16 upload of " + it.ti->name);
            DT x;
            x.d = b16;
            x.type = (int) GGML_TYPE_BF16;
            for (size_t di = 0; di < it.ti->shape.size() && di < 4; ++di) x.ne[di] = (int64_t) it.ti->shape[di];
            x.bytes = it.file_bytes;
            d->t[it.ti->name] = x;
            ++n_f8_kept;
            continue;
        }
        if (cudaMemcpy(dst, raw, (size_t) it.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail(err, "the ERNIE DSpark drafter: upload of " + it.ti->name);
        DT x;
        x.d = dst;
        x.type = (int) it.ti->type;
        for (size_t di = 0; di < it.ti->shape.size() && di < 4; ++di) x.ne[di] = (int64_t) it.ti->shape[di];
        x.bytes = it.bytes;
        d->t[it.ti->name] = x;
    }

    auto get = [&](const std::string& nm, DT& x) -> bool {
        auto f = d->t.find(nm);
        if (f == d->t.end()) return fail(err, "the ERNIE DSpark drafter: missing tensor " + nm);
        x = f->second;
        return true;
    };
    auto host_f32 = [&](const std::string& nm, std::vector<float>& out_v, size_t count) -> bool {
        size_t shd = 0;
        const strata::TensorInfo* ti = d->gm->find(nm, &shd);
        if (!ti || (int) ti->type != GGML_TYPE_F32) return fail(err, "the ERNIE DSpark drafter: missing F32 " + nm);
        uint64_t nv = 1;
        for (auto s_ : ti->shape) nv *= s_;
        if (nv != count) return fail(err, "the ERNIE DSpark drafter: " + nm + " count mismatch");
        out_v.resize(count);
        std::memcpy(out_v.data(), d->gm->shard(shd).tensor_data(*ti), count * sizeof(float));
        return true;
    };
    const int64_t n = hp.n_embd, V = hp.n_vocab;
    if (!get("fc.weight", d->fc) || !get("enc.output_norm.weight", d->enc_norm) || !get("output_norm.weight", d->out_norm) ||
        !get("output_hc_fn.weight", d->hc_fn) || !get("output_hc_base.weight", d->hc_base) ||
        !get("output_hc_scale.weight", d->hc_scale) || !get("confidence.weight", d->conf))
        return false;
    if (d->fc.n_in() != (int64_t) d->tl.size() * n || d->fc.n_out() != n)
        return fail(err, "the ERNIE DSpark drafter: fc.weight shape mismatch");
    if (d->conf.type != 0 || d->conf.n_in() != n + rank)
        return fail(err, "the ERNIE DSpark drafter: confidence.weight is not F32 [n_embd + rank]");

    // Markov head [rank, V] BF16: kept BF16 by default on ERNIE (half the F32 copies' VRAM and bytes read); =0: F32 copies.
    const bool bf16_markov = !(std::getenv("STRATA_DSV41_DSPARK_BF16_MARKOV") && std::getenv("STRATA_DSV41_DSPARK_BF16_MARKOV")[0] == '0');
    for (int which = 0; which < 2; ++which) {
        const char* nm = which == 0 ? "markov_w1.weight" : "markov_w2.weight";
        size_t shd = 0;
        const strata::TensorInfo* ti = d->gm->find(nm, &shd);
        if (!ti || ti->type != GGML_TYPE_BF16 || ti->shape.size() < 2 || (int64_t) ti->shape[0] != rank || (int64_t) ti->shape[1] != V)
            return fail(err, std::string("the ERNIE DSpark drafter: ") + nm + " is not BF16 [rank, n_vocab]");
        set_dev(lg.dev);
        const size_t cnt = (size_t) (rank * V);
        if (bf16_markov) {
            uint16_t* dv = lg.dalloc<uint16_t>(cnt, err);
            if (!dv || cudaMemcpy(dv, d->gm->shard(shd).tensor_data(*ti), cnt * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the ERNIE DSpark drafter: BF16 Markov upload failed");
            (which == 0 ? d->w1_bf16 : d->w2_bf16) = dv;
        } else {
            std::vector<float> h(cnt);
            bf16_rows_to_f32(reinterpret_cast<const uint16_t*>(d->gm->shard(shd).tensor_data(*ti)), h.data(), cnt);
            float* dv = lg.dalloc<float>(cnt, err);
            if (!dv || cudaMemcpy(dv, h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the ERNIE DSpark drafter: F32 Markov upload failed");
            (which == 0 ? d->w1 : d->w2) = dv;
        }
    }

    // Append nb SWA-only ERNIE HCA + latent MoE blocks at L[n_load .. n_load + nb - 1].
    const int64_t base = d->base;
    L.resize((size_t) (base + nb));
    ldev.resize((size_t) (base + nb), di_last);
    hp.cratio.resize((size_t) (base + nb), 0);
    hp.head_kv.resize((size_t) (base + nb), 1);
    if (!hp.head_l.empty()) hp.head_l.resize((size_t) (base + nb), hp.n_head);
    if (!hp.moe_l.empty()) hp.moe_l.resize((size_t) (base + nb), 1);
    hp.clamp_exp.resize((size_t) (base + nb), strata::kernels::kSituGlu);
    hp.clamp_sh.resize((size_t) (base + nb), strata::kernels::kSituGlu);
    hp.l_expert.resize((size_t) (base + nb), 0);
    hp.l_used.resize((size_t) (base + nb), 0);
    uint64_t blob = 0;
    for (int64_t j = 0; j < nb; ++j) {
        const int64_t il = base + j;
        hp.l_expert[(size_t) il] = (int) E;
        hp.l_used[(size_t) il] = (int) k;
        Layer& l = L[(size_t) il];
        auto nm = [&](const char* sfx) { return "blk." + std::to_string(j) + "." + sfx; };
        bool ok = get(nm("attn_norm.weight"), l.attn_norm) && get(nm("ffn_norm.weight"), l.ffn_norm) &&
                  get(nm("hc_attn_fn.weight"), l.hc_attn_fn) && get(nm("hc_attn_base.weight"), l.hc_attn_base) &&
                  get(nm("hc_attn_scale.weight"), l.hc_attn_scale) && get(nm("hc_ffn_fn.weight"), l.hc_ffn_fn) &&
                  get(nm("hc_ffn_base.weight"), l.hc_ffn_base) && get(nm("hc_ffn_scale.weight"), l.hc_ffn_scale) &&
                  get(nm("attn_q_a.weight"), l.q_a) && get(nm("attn_q_a_norm.weight"), l.q_a_norm) &&
                  get(nm("attn_q_b.weight"), l.q_b) && get(nm("attn_kv.weight"), l.wkv) &&
                  get(nm("attn_kv_a_norm.weight"), l.kv_a_norm) && get(nm("attn_sinks.weight"), l.sinks) &&
                  get(nm("attn_gate.weight"), l.attn_gate) && get(nm("attn_output_a.weight"), l.wo_a) &&
                  get(nm("attn_output_b.weight"), l.wo_b) && get(nm("ffn_gate_inp.weight"), l.gate_inp) &&
                  get(nm("exp_probs_b.bias"), l.probs_b) && get(nm("ffn_exp_scale.weight"), l.exp_scale) &&
                  get(nm("ffn_routed_down.weight"), l.r_down) && get(nm("ffn_routed_up.weight"), l.r_up) &&
                  get(nm("ffn_latent_norm.weight"), l.latent_norm) && get(nm("ffn_gate_shexp.weight"), l.sh_gate) &&
                  get(nm("ffn_up_shexp.weight"), l.sh_up) && get(nm("ffn_down_shexp.weight"), l.sh_down);
        if (!ok) return false;
        // Fold VHA M = I + V U^T (64 x 64 F32) onto GPU 1 (identical to ernie.cpp)
        std::vector<float> U, Vm;
        if (!host_f32(nm("attn_vha_u.weight"), U, (size_t) hp.n_head * 16) ||
            !host_f32(nm("attn_vha_v.weight"), Vm, (size_t) hp.n_head * 16))
            return false;
        std::vector<float> M((size_t) (hp.n_head * hp.n_head));
        for (int64_t a = 0; a < hp.n_head; ++a)
            for (int64_t b = 0; b < hp.n_head; ++b) {
                double s_ = a == b ? 1.0 : 0.0;
                for (int64_t r = 0; r < 16; ++r) s_ += (double) Vm[(size_t) (a * 16 + r)] * (double) U[(size_t) (b * 16 + r)];
                M[(size_t) (a * hp.n_head + b)] = (float) s_;
            }
        set_dev(lg.dev);
        float* dm = lg.dalloc<float>(M.size(), err);
        if (!dm || cudaMemcpy(dm, M.data(), M.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail(err, "the ERNIE DSpark drafter: VHA upload failed");
        l.vha.d = dm;
        l.vha.type = 0;
        l.vha.ne[0] = hp.n_head;
        l.vha.ne[1] = hp.n_head;
        l.vha.bytes = M.size() * sizeof(float);

        // Routed experts native format in latent space (nx = lat = 2048, nf = 2048) with SiTU-GLU
        size_t sg = 0, sd = 0;
        const strata::TensorInfo* g = d->gm->find(nm("ffn_gate_exps.weight"), &sg);
        const strata::TensorInfo* dn = d->gm->find(nm("ffn_down_exps.weight"), &sd);
        std::string ferr;
        if (!g || !dn || !kc::native_fmt((int) g->type, (int) dn->type, lat, nf, l.fmt, ferr))
            return fail(err, "the ERNIE DSpark drafter's experts: " + ferr);
        l.fmt.swiglu_limit = strata::kernels::kSituGlu;
        blob = std::max<uint64_t>(blob, (l.fmt.bytes + 4095) & ~(uint64_t) 4095);
        l.raw_rows = dsv4_raw_rows();
        if (!(l.raw = lg.dalloc<uint16_t>((size_t) (l.raw_rows * hp.hd_k), err))) return false;
    }

    // Load routed experts into a pinned RAM arena (O_DIRECT when available, zero page-cache footprint).
    d->blob = blob;
    const uint64_t arena_bytes = (uint64_t) nb * E * blob;
    if (!opt.arena_thp && !huge_pin()) setenv("STRATA_NO_ARENA_THP", "1", 1);
    if (const char* e = ssd_policy::ssd_env("FAST_PIN"); e && e[0] == '1') setenv("STRATA_ARENA_PREFAULT", "1", 1);
    d->arena = std::make_unique<strata::core::PinnedArena>(arena_bytes);
    if (!d->arena->valid())
        return fail(err, "the ERNIE DSpark drafter: " + std::to_string(arena_bytes >> 20) + " MiB of RAM for its experts");
    {
        struct ExpPart {
            int64_t j;
            int part;
            size_t shd;
            size_t dst_off;
            uint64_t foff;
            uint64_t slice;
            const uint8_t* mmap_base;
            std::string path;
        };
        std::vector<ExpPart> jobs;
        jobs.reserve((size_t) (nb * 3));
        uint64_t max_slice = 0;
        const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int64_t j = 0; j < nb; ++j) {
            const Layer& l = L[(size_t) (base + j)];
            const size_t offs[3] = {0, l.fmt.up_off, l.fmt.down_off};
            for (int part = 0; part < 3; ++part) {
                size_t shd = 0;
                const strata::TensorInfo* ti = d->gm->find("blk." + std::to_string(j) + "." + names[part], &shd);
                if (!ti) return fail(err, "the ERNIE DSpark drafter: missing blk." + std::to_string(j) + "." + names[part]);
                const uint64_t pay = strata::tensor_payload_bytes(*ti);
                const uint64_t want = part < 2 ? (uint64_t) nf * l.fmt.gu_row : (uint64_t) lat * l.fmt.d_row;
                if (pay == 0 || pay % (uint64_t) E || pay / (uint64_t) E != want)
                    return fail(err, "the ERNIE DSpark drafter: expert tensor shape mismatch");
                const uint64_t slice = pay / (uint64_t) E;
                const strata::GgufFile& sf = d->gm->shard(shd);
                max_slice = std::max(max_slice, slice);
                jobs.push_back({j, part, shd, offs[part], sf.data_start() + ti->offset, slice, sf.tensor_data(*ti), sf.path()});
            }
        }
        const auto t0 = clk::now();
        std::vector<std::thread> th;
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        const int nthr = std::min<int>(8, (int) jobs.size());
        constexpr int64_t kBatch = 16;
        constexpr size_t kReadCall = 4u << 20;
        const size_t bounce_cap = (size_t) kBatch * (size_t) max_slice + 8192;
        for (int w = 0; w < nthr; ++w)
            th.emplace_back([&] {
                void* raw_b = nullptr;
                uint8_t* bounce = (posix_memalign(&raw_b, 4096, bounce_cap) == 0) ? static_cast<uint8_t*>(raw_b) : nullptr;
                for (size_t ji; !bad && (ji = next.fetch_add(1)) < jobs.size();) {
                    const ExpPart& jp = jobs[ji];
                    int fd = bounce ? open(jp.path.c_str(), O_RDONLY | O_DIRECT) : -1;
                    if (fd >= 0) {
                        for (int64_t e0 = 0; e0 < E && !bad; e0 += kBatch) {
                            const int64_t ne = std::min<int64_t>(kBatch, E - e0);
                            const uint64_t foff_e = jp.foff + (uint64_t) e0 * jp.slice;
                            const size_t len = (size_t) ne * (size_t) jp.slice;
                            const uint64_t a0 = foff_e & ~(uint64_t) 4095;
                            const size_t needb = (size_t) (foff_e - a0) + len;
                            const size_t want = (needb + 4095) & ~(size_t) 4095;
                            size_t got = 0;
                            while (got < needb) {
                                const ssize_t rd = pread(fd, bounce + got, std::min(kReadCall, want - got), (off_t) (a0 + got));
                                if (rd < 0 && errno == EINTR) continue;
                                if (rd <= 0) break;
                                got += (size_t) rd;
                            }
                            if (got < needb) {
                                bad = true;
                                break;
                            }
                            const uint8_t* src = bounce + (foff_e - a0);
                            for (int64_t i = 0; i < ne; ++i) {
                                uint8_t* dst = d->arena->data() + (uint64_t) (jp.j * E + e0 + i) * blob;
                                std::memcpy(dst + jp.dst_off, src + (size_t) i * (size_t) jp.slice, (size_t) jp.slice);
                            }
                        }
                        close(fd);
                    } else {
                        for (int64_t e = 0; e < E; ++e) {
                            uint8_t* dst = d->arena->data() + (uint64_t) (jp.j * E + e) * blob;
                            std::memcpy(dst + jp.dst_off, jp.mmap_base + (uint64_t) e * (size_t) jp.slice, (size_t) jp.slice);
                        }
                    }
                }
                free(raw_b);
            });
        for (auto& t_ : th) t_.join();
        if (bad) return fail(err, "the ERNIE DSpark drafter: short O_DIRECT read of expert tensors");
        if (opt.verbose) {
            fprintf(stderr, "strata-x: DSpark drafter (ERNIE-5.5): %lld blocks of %lld experts top-%lld (%.2f GiB pinned, read in %.1f s), "
                            "block size %d, mask %d, dense %.2f GiB (%d FP8, saved %.2f GiB)%s, targets",
                    (long long) nb, (long long) E, (long long) k, arena_bytes / 1073741824.0, ms_since(t0) / 1000.0,
                    d->block, d->mask, total / 1073741824.0, n_f8, f8_saved / 1073741824.0,
                    bf16_markov ? " (BF16 Markov)" : "");
            for (int64_t il : d->tl) fprintf(stderr, " %lld", (long long) il);
            fprintf(stderr, "\n");
        }
        // All dense weights are on GPU 1 and all experts are in d->arena: unmap the GGUF BEFORE posix_fadvise so Linux
        // actually evicts every dense + expert page from both process PTEs and kernel page cache.
        std::vector<std::string> shard_paths;
        shard_paths.reserve(d->gm->size());
        for (size_t sh = 0; sh < d->gm->size(); ++sh) shard_paths.push_back(d->gm->shard(sh).path());
        d->gm.reset();
        for (const std::string& sp : shard_paths)
            if (const int fd = open(sp.c_str(), O_RDONLY); fd >= 0) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                close(fd);
            }
    }

    // Opt-in STRATA_DSV41_DSPARK_VRAM_MIB=N: cache hottest drafter experts on GPU 1 (requires DSPARK_GRAPH=1).
    const bool dsp_graphs = dsv41_dspark_graph_env() && graphs_on;
    if (const char* ev = std::getenv("STRATA_DSV41_DSPARK_VRAM_MIB"); ev && std::atoi(ev) > 0 && dsp_graphs) {
        const kc::NativeFmt& f0 = L[(size_t) base].fmt;
        bool same = true;
        for (int64_t j = 1; j < nb; ++j)
            same = same && L[(size_t) (base + j)].fmt.gu_type == f0.gu_type && L[(size_t) (base + j)].fmt.d_type == f0.d_type;
        const int64_t want = std::min<int64_t>(nb * E, ((int64_t) std::atoi(ev) << 20) / (int64_t) blob);
        if (want > 0 && same && !f0.mixed_gu() && kn::native_mmvq_grouped_supported(f0.gu_type, (int) lat) &&
            kn::native_mmvq_grouped_supported(f0.d_type, (int) nf)) {
            Dspark::Vram& v = d->vram;
            set_dev(lg.dev);
            if (!(v.base = lg.dalloc<uint8_t>((size_t) want * blob, err)) ||
                !(v.d_res = lg.dalloc<int32_t>((size_t) (nb * E), err))) {
                if (v.base) lg.dfree(v.base);
                v = Dspark::Vram{};
                cudaGetLastError();
                err.clear();
            } else {
                v.slots = (int) want;
                v.res.assign((size_t) (nb * E), -1);
                v.owner.assign((size_t) want, -1);
                v.heat.assign((size_t) (nb * E), 0.0f);
                if (cudaMemcpy(v.d_res, v.res.data(), v.res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
                    return fail(err, "the ERNIE DSpark drafter: residency table upload failed");
                dspark_vram_profile_load(*d);
                if (opt.verbose)
                    fprintf(stderr, "strata-x: DSpark drafter (ERNIE-5.5): %lld slots (%.0f MiB) on GPU %d for hot experts\n",
                            (long long) want, (double) (want * (int64_t) blob) / 1048576.0, lg.dev);
            }
        }
    }

    // Last stage DSpark buffers + mapped graph/sampling I/O buffers.
    lg.dsp_rows = (int) std::max<int64_t>(kTmax, hp.n_swa);
    const int64_t ntg = (int64_t) d->tl.size();
    set_dev(lg.dev);
    if (!(lg.dsp_feat = lg.dalloc<float>((size_t) (lg.dsp_rows * ntg * n), err)) ||
        !(lg.dsp_tmp = lg.dalloc<float>((size_t) (lg.dsp_rows * n), err)) ||
        !(lg.dsp_g = lg.dalloc<float>((size_t) (lg.dsp_rows * n), err)) ||
        !(lg.dsp_logits = lg.dalloc<float>((size_t) kTmax * V, err)) ||
        !(lg.dsp_bias = lg.dalloc<float>((size_t) V, err)) ||
        !(lg.dsp_cin = lg.dalloc<float>((size_t) kTmax * (n + rank), err)) ||
        !(lg.dsp_cout = lg.dalloc<float>((size_t) kTmax, err)) ||
        !(lg.dsp_dprev = lg.dalloc<int32_t>((size_t) kTmax + 1, err)) ||
        !(lg.dsp_dprob = lg.dalloc<float>((size_t) kTmax, err)) ||
        !(lg.dsp_ap_scratch = lg.dalloc<uint8_t>(argmax_prob_scratch_bytes(1), err)))
        return false;
    {
        auto mk = [&](size_t bytes, void** hp_, void** dp_) {
            if (cudaHostAlloc(hp_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(dp_, *hp_, 0) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            std::memset(*hp_, 0, bytes);
            return true;
        };
        if (!mk((size_t) kTmax * n * sizeof(float), (void**) &lg.dsp_emb_h, (void**) &lg.dsp_emb_d) ||
            !mk((size_t) (kTmax + 1) * sizeof(int32_t), (void**) &lg.dsp_tok_h, (void**) &lg.dsp_tok_d) ||
            !mk((size_t) kTmax * sizeof(float), (void**) &lg.dsp_prob_h, (void**) &lg.dsp_prob_d) ||
            !mk((size_t) kTmax * sizeof(float), (void**) &lg.dsp_conf_h, (void**) &lg.dsp_conf_d) ||
            !mk((size_t) kTmax * sizeof(int32_t), (void**) &lg.dsp_cell_h, (void**) &lg.dsp_cell_d) ||
            !mk(2 * sizeof(int64_t), (void**) &lg.dsp_pos_h, (void**) &lg.dsp_pos_d))
            return fail(err, "the ERNIE DSpark drafter: mapped I/O buffers failed");
    }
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
                    if (dt_needs_q(d.fc)) quant(dsp_feat, xq, nf, rows);
                    pj(d.fc, dsp_feat, xq, dsp_g, rows);
                    rms_norm(dsp_g, d.enc_norm.f(), dsp_g, rows, n, hp.rms_eps, s);
                    bool need_g_q = false;
                    for (int64_t j = 0; j < d.n; ++j) need_g_q |= dt_needs_q(L[(size_t) (d.base + j)].wkv);
                    if (need_g_q) quant(dsp_g, xq, n, rows);
                    for (int64_t j = 0; j < d.n; ++j) {
                        const Layer& l = L[(size_t) (d.base + j)];
                        pj(l.wkv, dsp_g, xq, dkv, rows);
                        if (!dsv4_norm_rope(dkv, l.kv_a_norm.f(), rows, 1, D, hp.rms_eps, D - (int) hp.n_rot, rp, 0, s, gpos,
                                            l.raw, (int) l.raw_rows, hp.v41)) {
                            rms_norm(dkv, l.kv_a_norm.f(), dkv, rows, D, hp.rms_eps, s);
                            dsv4_rope(dkv, dkv, rows, 1, D, D - (int) hp.n_rot, rp, false, 0, s, gpos);
                            if (hp.v41) dsv41_fq_fp8(dkv, rows, D, s);
                            dsv4_raw_store(dkv, l.raw, (int) l.raw_rows, 0, rows, s, gpos);
                        }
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
            if (dt_needs_q(d.fc)) quant(f, xq, nf, tn);
            pj(d.fc, f, xq, g, tn);
            rms_norm(g, d.enc_norm.f(), g, tn, n, hp.rms_eps, s);
            bool need_g_q = false;
            for (int64_t j = 0; j < d.n; ++j) need_g_q |= dt_needs_q(L[(size_t) (d.base + j)].wkv);
            if (need_g_q) quant(g, xq, n, tn);
            for (int64_t j = 0; j < d.n; ++j) {
                const Layer& l = L[(size_t) (d.base + j)];
                pj(l.wkv, g, xq, dkv, tn);
                if (!dsv4_norm_rope(dkv, l.kv_a_norm.f(), tn, 1, D, hp.rms_eps, D - (int) hp.n_rot, rp, pos0 + r0, s, nullptr,
                                    l.raw, (int) l.raw_rows, hp.v41)) {
                    rms_norm(dkv, l.kv_a_norm.f(), dkv, tn, D, hp.rms_eps, s);
                    dsv4_rope(dkv, dkv, tn, 1, D, D - (int) hp.n_rot, rp, false, pos0 + r0, s);
                    if (hp.v41) dsv41_fq_fp8(dkv, tn, D, s);   // DeepSeek-V4.1: main_kv rounded to FP8 (model.py act_quant)
                    dsv4_raw_store(dkv, l.raw, (int) l.raw_rows, pos0 + r0, tn, s);
                }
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

void Engine::Impl::dspark_vram_profile_load(Dspark& d) {
    const char* path = std::getenv("STRATA_DSV41_DSPARK_VRAM_PROFILE");
    if (!path || !*path) return;
    Dspark::Vram& v = d.vram;
    if (!v.base || v.slots <= 0 || !v.d_res || !d.arena) return;
    const int64_t nb = d.n;
    const int64_t E = hp.E_of((int) d.base);
    if (nb <= 0 || E <= 0 || v.heat.size() != (size_t) (nb * E)) return;
    FILE* fp = fopen(path, "r");
    if (!fp) return;
    char line[256];
    int read_n = 0;
    long long h_nb = -1, h_e = -1;   // (the header save writes: this drafter's block and expert counts, else not ours)
    if (!fgets(line, sizeof line, fp) || sscanf(line, "# dspark_vram %lld %lld", &h_nb, &h_e) != 2 || h_nb != nb || h_e != E) {
        fclose(fp);
        const char* base = std::strrchr(path, '/');   // (the file's name only: no folder in the log)
        fprintf(stderr, "strata-x: DSpark VRAM profile %s: not this drafter's (%lld blocks of %lld experts) - not loaded\n",
                base ? base + 1 : path, (long long) nb, (long long) E);
        return;
    }
    while (fgets(line, sizeof line, fp)) {
        if (line[0] == '#') continue;
        long long bi = -1, ei = -1;
        double h = 0.0;
        if (sscanf(line, "%lld %lld %lf", &bi, &ei, &h) != 3) continue;
        if (bi < 0 || bi >= nb || ei < 0 || ei >= E || !(h > 0.0)) continue;
        v.heat[(size_t) (bi * E + ei)] = (float) h;
        ++read_n;
    }
    fclose(fp);
    if (read_n == 0) return;
    std::vector<int> order;
    order.reserve(v.heat.size());
    for (size_t key = 0; key < v.heat.size(); ++key)
        if (v.heat[key] > 0.0f) order.push_back((int) key);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return v.heat[(size_t) a] > v.heat[(size_t) b]; });
    const int n_fill = std::min<int>((int) order.size(), v.slots);
    Stage& lg = last_stage();
    set_dev(lg.dev);
    int loaded = 0;
    for (int si = 0; si < n_fill; ++si) {
        const int key = order[(size_t) si];
        const size_t bytes = L[(size_t) (d.base + key / E)].fmt.bytes;
        if (cudaMemcpy(v.base + (size_t) si * d.blob, d.arena->data() + (uint64_t) key * d.blob, bytes,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        v.owner[(size_t) si] = key;
        v.res[(size_t) key] = si;
        ++loaded;
    }
    if (loaded > 0) {
        if (cudaMemcpy(v.d_res, v.res.data(), v.res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            cudaGetLastError();
        if (opt.verbose)
            fprintf(stderr, "strata-x: DSpark VRAM profile: preloaded %d of %d hot experts onto GPU %d\n",
                    loaded, v.slots, lg.dev);
    }
}

void Engine::Impl::dspark_vram_profile_save() {
    const char* path = std::getenv("STRATA_DSV41_DSPARK_VRAM_PROFILE");
    if (!path || !*path || !dsp) return;
    const Dspark& d = *dsp;
    const Dspark::Vram& v = d.vram;
    if (v.slots <= 0 || v.heat.empty()) return;
    const int64_t nb = d.n;
    const int64_t E = hp.E_of((int) d.base);
    if (nb <= 0 || E <= 0 || v.heat.size() != (size_t) (nb * E)) return;
    bool any = false;
    for (float h : v.heat)
        if (h > 0.0f) { any = true; break; }
    if (!any) return;
    const std::string tmp = std::string(path) + ".tmp";
    FILE* fp = fopen(tmp.c_str(), "w");
    if (!fp) return;
    fprintf(fp, "# dspark_vram %lld %lld\n", (long long) nb, (long long) E);
    for (int64_t bi = 0; bi < nb; ++bi)
        for (int64_t ei = 0; ei < E; ++ei) {
            const float h = v.heat[(size_t) (bi * E + ei)];
            if (h > 0.0f) fprintf(fp, "%lld %lld %.6g\n", (long long) bi, (long long) ei, (double) h);
        }
    const bool ok = ferror(fp) == 0 && fclose(fp) == 0;
    if (ok) rename(tmp.c_str(), path);
    else unlink(tmp.c_str());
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
    int evictions = 0;
    static const bool vram_fast = [] {
        const char* e = std::getenv("STRATA_DSV41_DSPARK_VRAM_FAST");
        return e && e[0] == '1';
    }();
    const int max_passes = (d.ernie || vram_fast) ? 8 : 2;
    for (int pass = 0; pass < max_passes; ++pass) {
        int slot = -1;
        for (int si = 0; si < v.slots && slot < 0; ++si)
            if (v.owner[(size_t) si] < 0) slot = si;
        if (slot < 0 && evictions >= 2) break;
        int best = -1;
        float hb = ((d.ernie || vram_fast) && slot >= 0) ? 0.5f : 2.5f;
        for (size_t key = 0; key < v.heat.size(); ++key)
            if (v.res[key] < 0 && v.heat[key] > hb) {
                hb = v.heat[key];
                best = (int) key;
            }
        if (best < 0) break;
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
            ++evictions;
            changed = true;
        }
        const size_t bytes = L[(size_t) (d.base + best / E)].fmt.bytes;
        const cudaStream_t cp_s = (cs && dsp_prom_ev) ? cs : s;
        if (cudaMemcpyAsync(v.base + (size_t) slot * d.blob, d.arena->data() + (uint64_t) best * d.blob, bytes, cudaMemcpyHostToDevice,
                            cp_s) != cudaSuccess) {
            upload_failed = true;   // (the table below still goes up: the host's and the device's agree on what is resident)
            break;
        }
        v.owner[(size_t) slot] = best;
        v.res[(size_t) best] = slot;
        ++v.uploads;
        changed = true;
    }
    // (a pageable source of a few KB: cudaMemcpyAsync stages it before it returns, so the host's table may change again)
    const cudaStream_t cp_s = (cs && dsp_prom_ev) ? cs : s;
    if (changed) {
        if (cudaMemcpyAsync(v.d_res, v.res.data(), v.res.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cp_s) != cudaSuccess)
            return m.fail(err, "DSpark: the residency table's upload failed");
        if (cp_s == cs) {
            cudaEventRecord(dsp_prom_ev, cs);
            dsp_prom_pending = true;
        }
    }
    if (upload_failed) return m.fail(err, "DSpark: an expert's upload to the GPU failed");
    return true;
}

namespace {
/// STRATA_X_DSPARK_TIMING=1: where a draft step's time goes, a line every 20 steps.  An overlapped step (async_tail) counts what
/// the host spent on it: its launch and the wait at its finish, not the upkeep between the two
bool draft_timing_on() {
    static const bool on = std::getenv("STRATA_X_DSPARK_TIMING") != nullptr;
    return on;
}
void draft_timing_note(int T, const char* how, double all, double pool, double markov, const Engine::Impl::Dspark::Vram* dv) {
    static double t_all = 0, t_pool = 0, t_markov = 0;
    static int cnt = 0;
    t_all += all;
    t_pool += pool;
    t_markov += markov;
    if (++cnt % 20 == 0)
        fprintf(stderr, "strata-x: DSpark draft step (%d positions%s): %.1f ms, of which its experts on the CPU %.1f ms, the Markov "
                        "head %.1f ms (mean of %d)\n", T, how, t_all / cnt, t_pool / cnt, t_markov / cnt, cnt);
    if (dv && cnt % 100 == 0)
        fprintf(stderr, "strata-x: DSpark experts in VRAM: %lld of %lld routed pairs on the GPU, %lld of %lld blocks with no "
                        "CPU expert, %lld uploads\n",
                (long long) dv->hit_pairs, (long long) (dv->hit_pairs + dv->miss_pairs), (long long) dv->blocks_gpu,
                (long long) dv->blocks, (long long) dv->uploads);
}
}  // namespace

/// llama.cpp's draft(): the noise block [anchor, mask x (n - 1)] at positions pos.. through the drafter (graph_dsv4, the token
/// batch: hc_init, three blocks with non-causal attention, the head reduce, its output norm, the trunk's output head), then the
/// Markov head along the block (build_dspark_markov_head: prev = the anchor; logits_i + w2 . w1[prev]; prev = their argmax) -
/// the drafts are the argmaxes (llama.cpp's draft sampler, top-k 10, reads its top candidate) with their probabilities.
bool Stage::dspark_draft(int32_t anchor, int64_t pos, int n_draft, std::string& err, float early_conf, float early_cum,
                         bool async_tail) {
    dsp_pend_async = false;
    Engine::Impl::Dspark& d = *m.dsp;
    const bool timing = draft_timing_on();
    // (opt-in STRATA_SSD_DSPARK_EARLY=1 / STRATA_DSV41_DSPARK_EARLY=1, the SSD switches' rule; Inkling 2's drafter reads the
    // same name: there its cost gate's stop, here the confidence cut's)
    static const bool early_env = ssd_policy::ssd_env_flag("DSPARK_EARLY", false);
    const auto t_start = clk::now();
    const double pool0 = st.ms_pool;
    const int n = (int) hp.n_embd, V = (int) hp.n_vocab, T = std::min(n_draft, std::min(d.block, kTmax));
    const bool do_early = early_env && d.has_conf && (early_conf > 0.0f || early_cum > 0.0f) && T > 1 && dsp_tok_h != nullptr;
    // (STRATA_DSV41_DSPARK_VRAM_MIB) the same for the engine's life, so a captured graph and the host agree on the path
    Engine::Impl::Dspark::Vram& dv = d.vram;
    const bool dv_on = dv.base && dv.slots > 0 && hit_g && hit_u && hit_xq && hit_parts && d_hslot && dd_mask && db_mask;
    dsp_n = 0;
    if (T < 1) return true;
    use(win);
    int32_t toks[kTmax];
    toks[0] = anchor;
    for (int i = 1; i < T; ++i) toks[i] = d.mask;
    const bool use_dsp_graph = dspark_graph_on() && (d.v41 || d.ernie) && m.graphs_on && !dsp_graphs_off && !m.rec &&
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
        if (dsp_prom_pending && dsp_prom_ev) {
            cudaStreamWaitEvent(s, dsp_prom_ev, 0);
            dsp_prom_pending = false;
        }
        if (dsp_mask_cached < T) {
            if (!embd_rows(toks, T, dsp_emb_h, -1)) return m.fail(err, "DSpark: a token out of the vocabulary");
            dsp_mask_cached = T;
        } else {
            if (!embd_rows(&anchor, 1, dsp_emb_h, -1)) return m.fail(err, "DSpark: a token out of the vocabulary");
        }
        *(volatile int64_t*) (dsp_pos_h + 1) = pos;
        *(volatile int32_t*) dsp_tok_h = anchor;
        if (cd_on || spec_prob_on)
            for (int i = 0; i < T; ++i) *(volatile int32_t*) (dsp_cell_h + i) = draft_cell(pos + i - 1);
        const bool unsplit_head_in_gx2 = m.draft_q4_on && !m.draft_q4_lo.d;
        const int key2 = T * 4 + (cd_on ? 1 : 0) + (spec_prob_on ? 2 : 0);
        auto emit_markov_ops = [&] {
            if (unsplit_head_in_gx2) lm_head_draft(h, dsp_logits, T);
            copy_f32(reinterpret_cast<const float*>(dsp_tok_d), reinterpret_cast<float*>(dsp_dprev), 1, s);
            for (int i = 0; i < T; ++i) {
                float* li = dsp_logits + (size_t) i * V;
                if (d.w2_q4 && d.w1_bf16) markov_step_q4_0(d.w2_q4, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                else if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                if (d.ernie) ernie_multimax_w(li, V, 1, V, m.mmax, s);   // ERNIE-5.5: MultiMax after Markov bias, before sampling
                if (spec_prob_on && spec_q_d)
                    strata::kernels::spec_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                       dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i,
                                                       spec_q_d, strata::core::spec_gate_pick() ? 1 : 0,
                                                       strata::core::spec_draft_temp_scale(), s);
                else if (cd_on)
                    strata::kernels::coupled_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                          dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i, s);
                else
                    argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s, dsp_ap_scratch);
            }
            if (d.has_conf) {
                if (d.w1_bf16) dspark_conf_gather_bf16(out, d.w1_bf16, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
                else dspark_conf_gather(out, d.w1, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
                gemv_t(d.conf.f(), dsp_cin, dsp_cout, (int) (n + d.rank), 1, T);
                store_mapped(dsp_cout, dsp_conf_d, (size_t) T, s);
            }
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
                    if (d.v41) v41_pre_reset(T);
                    const int nx = d.ernie ? (int) hp.ex() : n;
                    const bool f_ernie = d.ernie && ernie_fuse_on() && n <= 4096;   // (mhc_post_rms_eo_w's limit)
                    bool flat_ok = false;
                    for (int64_t j = 0; j < d.n; ++j) {
                        const int il = (int) (d.base + j);
                        const Layer& l = L[(size_t) il];
                        const int E = (int) hp.E_of(il), k = (int) hp.k_of(il);
                        mix_in(il, T, R, cur, coef, true, flat_ok);
                        attention(il, 0, T, cur, out, false);
                        mix_out(il, T, out, R, coef, true, nullptr, f_ernie);
                        mix_in(il, T, R, cur, coef, false, f_ernie);
                        if (d.ernie) {
                            const bool rd_pair = l.gate_inp.type == GGML_TYPE_BF16 && l.r_down.type == kDtFP8 &&
                                                 gemv_pair_w(l.gate_inp.d, nullptr, false, router, (int) l.gate_inp.n_out(),
                                                             l.r_down.d, static_cast<const uint8_t*>(l.r_down.s), true, hxl, nx, cur, n, T, s);
                            if (!rd_pair) {
                                gemv_dt(l.gate_inp, cur, router, n, (int) l.gate_inp.n_out(), T);
                                hy4_moe_in(il, T);
                            }
                            if (!route_publish(il, T, nullptr, nullptr)) {
                                route(il, T, nullptr);
                                doorbell_publish(ids, T * k, hxl, T * nx, dd_ids, dd_x, dd_seq, d_pub_cnt, s);
                            }
                            swiglu_ffn(il, T, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il], cur, shared, /*keep_xq=*/false);
                            if (dv_on) {
                                const kc::NativeFmt& f = l.fmt;
                                const int nf = (int) hp.n_ff_exp;
                                quant(hxl, xq, nx, T);
                                hit_slots(ids, dv.d_res + (size_t) j * E, d_hslot, T * k, s);
                                if (T >= 4 && T * k <= 128 && d_cslot && d_ccnt && d_cpairs) {
                                    kn::native_mmvq_coalesce_slots(d_hslot, T * k, d_cslot, d_ccnt, d_cpairs, s);
                                    kn::native_mmvq_grouped_coalesced(f.gu_type, dv.base, (size_t) d.blob, 0, f.up_off, d_cslot, d_ccnt,
                                                                      d_cpairs, xq, k, hit_g, (size_t) nf, hit_u, (size_t) nf, nx, nf,
                                                                      T * k, s);
                                    swiglu_clamp(hit_g, hit_u, hit_g, T * k * nf, f.swiglu_limit, s);
                                    quant(hit_g, hit_xq, T * k * nf, 1);
                                    kn::native_mmvq_grouped_coalesced(f.d_type, dv.base, (size_t) d.blob, f.down_off, 0, d_cslot, d_ccnt,
                                                                      d_cpairs, hit_xq, 1, hit_parts, (size_t) nx, nullptr, 0, nf, nx,
                                                                      T * k, s);
                                } else {
                                    kn::native_mmvq_grouped(f.gu_type, dv.base, (size_t) d.blob, 0, f.up_off, d_hslot, xq, k, hit_g,
                                                            (size_t) nf, hit_u, (size_t) nf, nx, nf, T * k, s);
                                    swiglu_clamp(hit_g, hit_u, hit_g, T * k * nf, f.swiglu_limit, s);
                                    quant(hit_g, hit_xq, T * k * nf, 1);
                                    kn::native_mmvq_grouped(f.d_type, dv.base, (size_t) d.blob, f.down_off, 0, d_hslot, hit_xq, 1,
                                                            hit_parts, (size_t) nx, nullptr, 0, nf, nx, T * k, s);
                                }
                                doorbell_wait(dd_flag, dd_abort, d_wait_cnt, s);
                                moe_combine_pairs(hit_parts, dd_rows, dd_mask, wts, nullptr, hml, nx, k, T, s);
                            } else {
                                doorbell_wait(dd_flag, dd_abort, d_wait_cnt, s);
                                moe_combine_w(dd_rows, wts, nullptr, hml, nx, k, T, s);
                            }
                            hy4_moe_out(il, T, out, /*skip_shared_add=*/f_ernie);
                            const bool f_next = f_ernie && (j + 1 < d.n);
                            mix_out(il, T, out, R, coef, false, f_ernie ? shared : nullptr, f_next);
                            flat_ok = f_next;
                        } else {
                            gemv_dt(l.gate_inp, cur, router, n, E, T);
                            if (!route_publish(il, T, nullptr, nullptr)) {
                                route(il, T, nullptr);
                                doorbell_publish(ids, T * k, cur, T * n, dd_ids, dd_x, dd_seq, d_pub_cnt, s);
                            }
                            swiglu_ffn(il, T, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il], cur, shared);   // leaves cur's Q8_1 in xq
                            static const bool dsp_pre = [] {
                                const char* e = std::getenv("STRATA_DSV41_PRELOAD");
                                return e && e[0] == '1';
                            }();
                            bool did_dsp_post = false;
                            if (dv_on) {   // (STRATA_DSV41_DSPARK_VRAM_MIB) the resident pairs here, beside the CPU's: a decode layer's hits
                                const kc::NativeFmt& f = l.fmt;
                                const int nf = (int) hp.n_ff_exp;
                                hit_slots(ids, dv.d_res + (size_t) j * E, d_hslot, T * k, s);
                                const bool use_coal = T >= 2 && T * k <= 128 && d_cslot && d_ccnt && d_cpairs;
                                const bool fuse_aq = use_coal && (nf & 31) == 0;
                                if (use_coal) {
                                    kn::native_mmvq_coalesce_slots(d_hslot, T * k, d_cslot, d_ccnt, d_cpairs, s);
                                    kn::native_mmvq_grouped_coalesced(f.gu_type, dv.base, (size_t) d.blob, 0, f.up_off, d_cslot, d_ccnt,
                                                                      d_cpairs, xq, k, hit_g, (size_t) nf, hit_u, (size_t) nf, n, nf,
                                                                      T * k, s);
                                    if (fuse_aq) {
                                        swiglu_clamp_quant_masked(hit_g, hit_u, hit_xq, d_hslot, T * k, nf, f.swiglu_limit, f.post_silu_clamp, s);
                                    } else {
                                        swiglu_clamp(hit_g, hit_u, hit_g, T * k * nf, f.swiglu_limit, s);
                                        quant(hit_g, hit_xq, T * k * nf, 1);
                                    }
                                    kn::native_mmvq_grouped_coalesced(f.d_type, dv.base, (size_t) d.blob, f.down_off, 0, d_cslot, d_ccnt,
                                                                      d_cpairs, hit_xq, 1, hit_parts, (size_t) n, nullptr, 0, nf, n,
                                                                      T * k, s);
                                } else {
                                    kn::native_mmvq_grouped(f.gu_type, dv.base, (size_t) d.blob, 0, f.up_off, d_hslot, xq, k, hit_g, (size_t) nf,
                                                            hit_u, (size_t) nf, n, nf, T * k, s);
                                    swiglu_clamp(hit_g, hit_u, hit_g, T * k * nf, f.swiglu_limit, s);
                                    quant(hit_g, hit_xq, T * k * nf, 1);
                                    kn::native_mmvq_grouped(f.d_type, dv.base, (size_t) d.blob, f.down_off, 0, d_hslot, hit_xq, 1, hit_parts,
                                                            (size_t) n, nullptr, 0, nf, n, T * k, s);
                                }
                                doorbell_wait(dd_flag, dd_abort, d_wait_cnt, s);
                                if (dsp_pre && hp.hc == 4 && k <= 16) {
                                    if (mix_wait) {
                                        cudaStreamWaitEvent(s, mix_join, 0);
                                        mix_wait = false;
                                    }
                                    combine_pairs_mhc_post(hit_parts, dd_rows, dd_mask, wts, shared, R, coef, n, k, T, s);
                                    did_dsp_post = true;
                                } else {
                                    moe_combine_pairs(hit_parts, dd_rows, dd_mask, wts, shared, out, n, k, T, s);
                                }
                            } else {
                                doorbell_wait(dd_flag, dd_abort, d_wait_cnt, s);
                                moe_combine_w(dd_rows, wts, shared, out, n, k, T, s);
                            }
                            if (!did_dsp_post) mix_out(il, T, out, R, coef, false);
                        }
                    }
                    if (d.ernie) {
                        rms_norm(R, nullptr, flat, T, hcn, hp.rms_eps, s);
                        gemv_t(d.hc_fn.f(), flat, mixes, hcn, (int) hp.hc, T);
                        dsv4_hc_head(R, mixes, d.hc_scale.f(), d.hc_base.f(), hp.hc_eps, h, n, T, s);
                    } else {
                        mhc_pre_w(R, cpre, h, n, T, s);
                    }
                    copy_f32(h, out, (size_t) T * n, s);   // pre-norm hidden state for confidence head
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
        if (!do_early && !dsp_graphs_off && !dsp_gx2.count(key2) && ++dsp_gx2_uses[key2] >= 2) {   // (DSPARK_EARLY: steps one by one)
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
                const int nx = d.ernie ? (int) hp.ex() : n;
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
                    Job jobs_e[128];
                    int n_jobs = 0;
                    uint8_t tok_need[kTmax] = {};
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
                            tok_need[t] = 1u;
                            int found = -1;
                            for (int ji = 0; ji < n_jobs; ++ji)
                                if (jobs_e[ji].e == e && jobs_e[ji].nt < kc::MAXT) { found = ji; break; }
                            if (found < 0) {
                                found = n_jobs++;
                                jobs_e[found] = Job{e, 0, {}, {}};
                            }
                            jobs_e[found].t[jobs_e[found].nt] = t;
                            jobs_e[found].j[jobs_e[found].nt] = q;
                            jobs_e[found].nt++;
                        }
                    if (dv_on) {
                        ++dv.blocks;
                        if (n_jobs == 0) ++dv.blocks_gpu;
                    }
                    if (n_jobs > 0)
                        for (int t = 0; t < T; ++t)
                            if (tok_need[t])
                                kc::native_quant_act(l.fmt, db_x + (size_t) t * nx, m.act_q.data() + (size_t) t * kc::kNativeActBytes);
                    const uint8_t* gbase = d.arena->data() + (uint64_t) (j * E) * d.blob;
                    kc::ExpertJobMulti jobs[128];
                    for (int i = 0; i < n_jobs; ++i) {
                        kc::ExpertJobMulti& jb = jobs[i];
                        jb.blob = gbase + (uint64_t) jobs_e[i].e * d.blob;
                        jb.up = nullptr;
                        jb.down = nullptr;
                        jb.nt = jobs_e[i].nt;
                        for (int q = 0; q < jb.nt; ++q) {
                            jb.nact[q] = m.act_q.data() + (size_t) jobs_e[i].t[q] * kc::kNativeActBytes;
                            jb.out[q] = db_rows + ((size_t) jobs_e[i].t[q] * k + jobs_e[i].j[q]) * nx;
                        }
                    }
                    const auto t1 = clk::now();
                    if (n_jobs > 0) {   // (a block whose pairs are all the GPU's has none)
                        std::lock_guard<std::mutex> lk(m.pool_mu);
                        m.pool->run_split_multi_native(l.fmt, jobs, n_jobs);
                    }
                    st.ms_pool += ms_since(t1);
                    std::atomic_thread_fence(std::memory_order_release);
                    *db_flag = ++host_flag;
                }
                const auto t_mk = clk::now();
                int produced = T;
                if (do_early) {
                    // moex (opt-in DSPARK_EARLY): the chain step by step, ended where the confidence cut will end the window.  A
                    // draft's confidence comes from its own row and the draft before it, so it is known a step ahead: a draft
                    // that falls to the cut is not made.  The first draft always is, as without the switch: the prompt lookup
                    // asks whether it agrees (spec_decode).  The windows are those of the whole block, whose loop ends at the
                    // same draft
                    produced = 0;
                    float cum = 1.0f;
                    copy_f32(reinterpret_cast<const float*>(dsp_tok_d), reinterpret_cast<float*>(dsp_dprev), 1, s);
                    if (m.draft_q4_on || m.head_lo > 0) {
                        lm_head_draft(h, dsp_logits, T);
                    } else if (m.output.type == GGML_TYPE_BF16) {
                        gemv_dt(m.output, h, dsp_logits, (int) n, (int) hp.n_vocab, T);
                    } else {
                        quant(h, xq, n, T);
                        mm_t(m.output, xq, dsp_logits, T);
                    }
                    auto conf_of = [&](int i) {   // draft i's confidence, from the draft before it (dsp_dprev[i])
                        if (d.w1_bf16) dspark_conf_gather_bf16(out + (size_t) i * n, d.w1_bf16, dsp_dprev + i, dsp_cin, n, (int) d.rank, 1, s);
                        else dspark_conf_gather(out + (size_t) i * n, d.w1, dsp_dprev + i, dsp_cin, n, (int) d.rank, 1, s);
                        gemv_t(d.conf.f(), dsp_cin, dsp_cout + i, (int) (n + d.rank), 1, 1);
                        store_mapped(dsp_cout + i, dsp_conf_d + i, 1, s);
                    };
                    auto cut_at = [&](int i) {   // ... read once the stream has synced, against the cut of the window's loop
                        dsp_conf[i] = *(volatile float*) (dsp_conf_h + i);
                        const float c = 1.0f / (1.0f + std::exp(-dsp_conf[i]));
                        return c < early_conf || (cum *= c) < early_cum;
                    };
                    conf_of(0);
                    for (int i = 0; i < T; ++i) {
                        float* li = dsp_logits + (size_t) i * V;
                        if (d.w2_q4 && d.w1_bf16) markov_step_q4_0(d.w2_q4, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                        else if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                        else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                        if (d.ernie) ernie_multimax_w(li, V, 1, V, m.mmax, s);
                        if (spec_prob_on && spec_q_d)
                            strata::kernels::spec_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                               dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i,
                                                               spec_q_d, strata::core::spec_gate_pick() ? 1 : 0,
                                                               strata::core::spec_draft_temp_scale(), s);
                        else if (cd_on)
                            strata::kernels::coupled_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                                  dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i, s);
                        else
                            argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s, dsp_ap_scratch);
                        store_mapped(reinterpret_cast<const float*>(dsp_dprev + 1 + i), reinterpret_cast<float*>(dsp_tok_d + 1 + i), 1, s);
                        store_mapped(dsp_dprob + i, dsp_prob_d + i, 1, s);
                        if (i + 1 < T) conf_of(i + 1);   // (in the same wait)
                        if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
                        dsp_tok[i] = *(volatile int32_t*) (dsp_tok_h + 1 + i);
                        dsp_prob[i] = *(volatile float*) (dsp_prob_h + i);
                        produced = i + 1;
                        if (i == 0 && cut_at(0)) break;
                        if (i + 1 < T && cut_at(i + 1)) break;
                    }
                } else {
                    if (!unsplit_head_in_gx2) {
                        if (m.draft_q4_on || m.head_lo > 0) {
                            lm_head_draft(h, dsp_logits, T);
                        } else if (m.output.type == GGML_TYPE_BF16) {
                            gemv_dt(m.output, h, dsp_logits, (int) n, (int) hp.n_vocab, T);
                        } else {
                            quant(h, xq, n, T);
                            mm_t(m.output, xq, dsp_logits, T);
                        }
                    }
                    if (dsp_gx2.count(key2)) {
                        if (cudaGraphLaunch(dsp_gx2[key2], s) != cudaSuccess)
                            return m.fail(err, "DSpark: Markov graph launch failed");
                    } else {
                        emit_markov_ops();
                    }
                    if (async_tail) {
                        dsp_pend_async = true;
                        dsp_pend_T = T;
                        dsp_pend_anchor = anchor;
                        dsp_pend_pos = pos;
                        dsp_pend_dv = dv_on;
                        dsp_pend_ms = ms_since(t_start);
                        dsp_pend_pool = st.ms_pool - pool0;
                        dsp_pend_mk = ms_since(t_mk);
                        return true;
                    }
                    if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
                    for (int i = 0; i < T; ++i) {
                        dsp_tok[i] = *(volatile int32_t*) (dsp_tok_h + 1 + i);
                        dsp_prob[i] = *(volatile float*) (dsp_prob_h + i);
                        dsp_conf[i] = *(volatile float*) (dsp_conf_h + i);
                    }
                }
                dsp_last_ms = ms_since(t_start);
                if (dv_on && !dspark_vram_promote(err)) return false;
                static const bool print = std::getenv("STRATA_X_DSPARK_PRINT") != nullptr;
                if (print) {
                    fprintf(stderr, "strata-x: DSpark round at %lld (anchor %d):", (long long) pos, anchor);
                    for (int i = 0; i < produced; ++i) fprintf(stderr, " %d:%.3f", dsp_tok[i], dsp_prob[i]);
                    fprintf(stderr, "\n");
                }
                if (timing) draft_timing_note(T, ", graph", dsp_last_ms, st.ms_pool - pool0, ms_since(t_mk), dv_on ? &dv : nullptr);
                dsp_n = produced;
            } catch (const std::exception& e) {
                return m.fail(err, std::string("DSpark draft (graph): ") + e.what());
            }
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
        // V4: llama.cpp's non-causal batch; V4.1 / ERNIE-5.5: DSpark's block (every row sees the 128 positions before it and the block)
        ((d.v41 || d.ernie) ? attn_block : attn_noncausal) = true;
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
            if (d.has_conf)
                cudaMemcpyAsync(out, h, (size_t) T * n * sizeof(float), cudaMemcpyDeviceToDevice, s);   // pre-norm hidden state for confidence head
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
            // Mapped copy-engine-free Markov + sampling + confidence path (one GPU sync per round, or per-step with DSPARK_EARLY=1)
            *(volatile int32_t*) dsp_tok_h = anchor;
            copy_f32(reinterpret_cast<const float*>(dsp_tok_d), reinterpret_cast<float*>(dsp_dprev), 1, s);
            if (cd_on || spec_prob_on)
                for (int i = 0; i < T; ++i) *(volatile int32_t*) (dsp_cell_h + i) = draft_cell(pos + i - 1);
            if (do_early) {
                int produced = 0;
                float cum = 1.0f;
                for (int i = 0; i < T; ++i) {
                    float* li = dsp_logits + (size_t) i * V;
                    if (d.w2_q4 && d.w1_bf16) markov_step_q4_0(d.w2_q4, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                    else if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                    else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                    if (d.ernie) ernie_multimax_w(li, V, 1, V, m.mmax, s);
                    if (spec_prob_on && spec_q_d)
                        strata::kernels::spec_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                           dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i,
                                                           spec_q_d, strata::core::spec_gate_pick() ? 1 : 0,
                                                           strata::core::spec_draft_temp_scale(), s);
                    else if (cd_on)
                        strata::kernels::coupled_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                              dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i, s);
                    else
                        argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s, dsp_ap_scratch);
                    if (d.w1_bf16) dspark_conf_gather_bf16(out + (size_t) i * n, d.w1_bf16, dsp_dprev + i, dsp_cin, n, (int) d.rank, 1, s);
                    else dspark_conf_gather(out + (size_t) i * n, d.w1, dsp_dprev + i, dsp_cin, n, (int) d.rank, 1, s);
                    gemv_t(d.conf.f(), dsp_cin, dsp_cout + i, (int) (n + d.rank), 1, 1);
                    store_mapped(dsp_cout + i, dsp_conf_d + i, 1, s);
                    store_mapped(reinterpret_cast<const float*>(dsp_dprev + 1 + i), reinterpret_cast<float*>(dsp_tok_d + 1 + i), 1, s);
                    store_mapped(dsp_dprob + i, dsp_prob_d + i, 1, s);
                    if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
                    dsp_tok[i] = *(volatile int32_t*) (dsp_tok_h + 1 + i);
                    dsp_prob[i] = *(volatile float*) (dsp_prob_h + i);
                    dsp_conf[i] = *(volatile float*) (dsp_conf_h + i);
                    produced = i + 1;
                    const float c = 1.0f / (1.0f + std::exp(-dsp_conf[i]));
                    if (c < early_conf || (cum *= c) < early_cum) break;
                }
                dsp_n = produced;
            } else {
                for (int i = 0; i < T; ++i) {
                    float* li = dsp_logits + (size_t) i * V;
                    if (d.w2_q4 && d.w1_bf16) markov_step_q4_0(d.w2_q4, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                    else if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                    else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                    if (d.ernie) ernie_multimax_w(li, V, 1, V, m.mmax, s);
                    if (spec_prob_on && spec_q_d)
                        strata::kernels::spec_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                           dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i,
                                                           spec_q_d, strata::core::spec_gate_pick() ? 1 : 0,
                                                           strata::core::spec_draft_temp_scale(), s);
                    else if (cd_on)
                        strata::kernels::coupled_draft_sample(li, V, nullptr, nullptr, V, cd_params, cd_ring, kCdCap, i,
                                                              dsp_cell_d + i, cd_scratch, dsp_dprev + i + 1, dsp_dprob + i, s);
                    else
                        argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s, dsp_ap_scratch);
                }
                if (d.has_conf) {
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
                    if (d.has_conf) dsp_conf[i] = *(volatile float*) (dsp_conf_h + i);
                }
                dsp_n = T;
            }
        } else {
            // Default untouched path
            cudaMemcpyAsync(dsp_dprev, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s);
            for (int i = 0; i < T; ++i) {
                float* li = dsp_logits + (size_t) i * V;
                if (d.w2_q4 && d.w1_bf16) markov_step_q4_0(d.w2_q4, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                else if (d.w2_bf16 && d.w1_bf16) markov_step_bf16(d.w2_bf16, d.w1_bf16, dsp_dprev + i, (int) d.rank, V, li, s);
                else markov_step(d.w2, d.w1, dsp_dprev + i, (int) d.rank, V, li, s);
                if (d.ernie) ernie_multimax_w(li, V, 1, V, m.mmax, s);
                argmax_prob_w(li, V, dsp_dprev + i + 1, dsp_dprob + i, 1, s, dsp_ap_scratch);
            }
            cudaMemcpyAsync(dsp_tok, dsp_dprev + 1, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(dsp_prob, dsp_dprob, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, s);
            if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
            if (d.has_conf) {   // the confidence head: proj . [x_i | markov_embed(token before draft i)] (model.py DSparkConfidenceHead)
                const int R2 = (int) (n + d.rank);
                if (d.w1_bf16) {
                    dspark_conf_gather_bf16(out, d.w1_bf16, dsp_dprev, dsp_cin, n, (int) d.rank, T, s);
                } else {
                    cudaMemcpy2DAsync(dsp_cin, (size_t) R2 * sizeof(float), out, (size_t) n * sizeof(float), (size_t) n * sizeof(float),
                                      (size_t) T, cudaMemcpyDeviceToDevice, s);
                    for (int i = 0; i < T; ++i) {
                        const int32_t pv = i == 0 ? anchor : dsp_tok[i - 1];
                        cudaMemcpyAsync(dsp_cin + (size_t) i * R2 + n, d.w1 + (size_t) pv * d.rank, (size_t) d.rank * sizeof(float),
                                        d.w1_host ? cudaMemcpyDefault : cudaMemcpyDeviceToDevice, s);   // (W1_HOST: w1 is mapped RAM)
                    }
                }
                gemv_t(d.conf.f(), dsp_cin, dsp_cout, R2, 1, T);
                cudaMemcpyAsync(dsp_conf, dsp_cout, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the confidence head failed");
            }
            dsp_n = T;
        }
        dsp_last_ms = ms_since(t_start);
        static const bool print = std::getenv("STRATA_X_DSPARK_PRINT") != nullptr;   // draft by draft, against mainline's -lv 4 log
        if (print) {
            fprintf(stderr, "strata-x: DSpark round at %lld (anchor %d):", (long long) pos, anchor);
            for (int i = 0; i < dsp_n; ++i) fprintf(stderr, " %d:%.3f", dsp_tok[i], dsp_prob[i]);
            fprintf(stderr, "\n");
        }
        if (timing) draft_timing_note(T, "", dsp_last_ms, st.ms_pool - pool0, ms_since(t_mk), nullptr);
    } catch (const std::exception& e) {
        attn_noncausal = attn_block = false;
        return m.fail(err, std::string("DSpark draft: ") + e.what());
    }
    return true;
}

bool Stage::dspark_draft_finish(std::string& err) {
    if (!dsp_pend_async) return true;
    dsp_pend_async = false;
    const auto t_fin = clk::now();
    m.set_dev(dev);
    if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "DSpark: the Markov head failed");
    const int T = dsp_pend_T;
    for (int i = 0; i < T; ++i) {
        dsp_tok[i] = *(volatile int32_t*) (dsp_tok_h + 1 + i);
        dsp_prob[i] = *(volatile float*) (dsp_prob_h + i);
        dsp_conf[i] = *(volatile float*) (dsp_conf_h + i);
    }
    const double ms_fin = ms_since(t_fin);
    dsp_last_ms = dsp_pend_ms + ms_fin;   // (the host's part - its launch and this wait: the rest ran behind the upkeep; the gate's cost)
    if (dsp_pend_dv && !dspark_vram_promote(err)) return false;
    if (draft_timing_on())
        draft_timing_note(T, ", graph, overlapped", dsp_last_ms, dsp_pend_pool, dsp_pend_mk + ms_fin, dsp_pend_dv ? &m.dsp->vram : nullptr);
    static const bool print = std::getenv("STRATA_X_DSPARK_PRINT") != nullptr;
    if (print) {
        fprintf(stderr, "strata-x: DSpark round at %lld (anchor %d):", (long long) dsp_pend_pos, dsp_pend_anchor);
        for (int i = 0; i < T; ++i) fprintf(stderr, " %d:%.3f", dsp_tok[i], dsp_prob[i]);
        fprintf(stderr, "\n");
    }
    dsp_n = T;
    return true;
}

}  // namespace strata::x
