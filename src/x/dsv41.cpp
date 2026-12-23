// src/x/dsv41.cpp - moex: DeepSeek-V4.1-Flash (deepseek41, moex/docs/DSV41_PORT.md) on the DeepSeek-V4 path.  The file
// is a deepseek41 GGUF of the dense weights (moex/tools/dsv41/write_dense_gguf.py) and a pack directory of per-layer expert
// record files (EngineOptions::pack); the model runs as Arch::dsv4 with Hparams::v41 set, sharing V4's mHC, router, MoE,
// decode graphs and prompt path.  What V4.1 changes is here and in a few dispatches:
//   * the attention (Stage::dsv41): no per-head q norm; the window's K = V row rounded to FP8 before its ring; compression
//     ratios 2 and 1 instead of 4 and 128, computed only by the KV sources (layers 2, 8, 14, 20) and read by the layers after
//     each; the indexer's 32 heads on FP4-rounded q and keys, run only by the index sources and its top-512 reused by the
//     layers after each; layer 20's candidate blocks narrowing the later indexers' scores; o rounded to FP8 before wo_a;
//   * the hyper-connections' order (stage.cpp mhc_half): each half reads the streams with the PREVIOUS half's pre-mix,
//     carried per row in Scratch::cpre across the halves, the stages and the head (no output_hc_* reduce);
//   * the routed experts: records [gate | up | down] read in place from the pack's files (load_experts_records).
// The specification is the release's inference/model.py and kernel.py; moex/tools/dsv41/ref/ is the CPU reference the
// engine is compared against, op by op through the probes named here.
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/x/dsv41_kernels.hpp"

#include "ggml.h"

#include <cuda_fp16.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <cstdio>
#include <map>
#include <sys/sysmacros.h>
#include <condition_variable>
#include <functional>
#include <mutex>
#if defined(__linux__)
#include <cerrno>
#include <sys/syscall.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#if defined(IORING_FEAT_SINGLE_MMAP) && defined(IORING_FEAT_RW_CUR_POS) && \
    defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define STRATA_HAS_IO_URING 1
#endif
#endif
#endif
#endif

namespace strata::x {

namespace {
constexpr size_t kEgRowMax = 512;   // moex: the largest GGUF engram row the row cache takes (MXFP8 264 B, IQ4_NL 144)
}  // namespace

/// moex (DSV41_BACKLOG #138, DSV41_PLAN §75): Stage::pj and heads_mm run a BF16 or FP8 matrix on the F32 input (gemv_dt) and
/// never read the quantized copy, so the quantize that feeds only such matrices is a launch for nothing - about 1.5 us each,
/// four a decode layer since the dense part went back to FP8 (§70).  Whether anything else reads the copy is the caller's.
static inline bool pj_needs_q(const strata::x::DT& w) { return !(w.type == GGML_TYPE_BF16 || w.type == kDtFP8); }


// ------------------------------------------------------------------ loading

/// deepseek41's keys: deepseek4's names (the geometry the kernels take is checked as there), V4.1's ratios 0 / 2 / 1, the KV and
/// index source lists, the candidate settings, the engram tables' settings and the expert records' layout.
bool Engine::Impl::load_hparams_dsv41(std::string& err) {
    const strata::GgufFile& m = gm->meta();
    const std::string pre = "deepseek41.";
    auto get = [&](const std::string& k) { return m.get(pre + k); };
    auto u = [&](const char* k, int64_t& dst) -> bool {
        const strata::MetaValue* v = get(k);
        if (!v) return fail(err, "missing " + pre + k);
        dst = (int64_t) v->num();
        return true;
    };
    auto f = [&](const char* k, float& dst, float def, bool required) -> bool {
        const strata::MetaValue* v = get(k);
        if (!v) {
            if (required) return fail(err, "missing " + pre + k);
            dst = def;
            return true;
        }
        dst = (float) v->num();
        return true;
    };
    auto arr = [&](const char* k, const strata::MetaValue*& v) -> bool {
        v = get(k);
        if (!v || v->type != strata::MetaType::ARRAY) return fail(err, pre + k + " is missing or not an array");
        // the reader keeps a sample of a long array (64 items): a key read here must be whole
        if (v->items.size() != v->count) return fail(err, pre + k + ": " + std::to_string(v->count) + " items, only a sample read");
        return true;
    };
    auto ival = [](const strata::MetaValue& v) { return (int64_t) v.u; };   // signed payloads are two's complement in u
    Hparams& h = hp;
    h.arch = Arch::dsv4;
    h.v41 = true;
    gemv_fp8_pipe_default(true);   // moex: its FP8 projections' per-shape kernel choice (the same bits; STRATA_X_FP8_PIPE=0: off)
    int64_t idx_heads = 0, n_shared = 0, cand_src = -1, cand_blocks = 0, cand_bsize = 0;
    if (!u("embedding_length", h.n_embd) || !u("block_count", h.n_layer_all) || !u("attention.head_count", h.n_head) ||
        !u("attention.key_length", h.hd_k) || !u("attention.value_length", h.hd_v) || !u("rope.dimension_count", h.n_rot) ||
        !u("attention.q_lora_rank", h.q_lora) || !u("attention.sliding_window", h.n_swa) || !u("expert_count", h.n_expert) ||
        !u("expert_used_count", h.n_used) || !u("expert_feed_forward_length", h.n_ff_exp) ||
        !u("attention.indexer.head_count", idx_heads) || !u("attention.indexer.key_length", h.idx_dim) ||
        !u("attention.indexer.top_k", h.idx_topk) || !u("attention.output_group_count", h.o_groups) ||
        !u("attention.output_lora_rank", h.o_lora) || !u("hyper_connection.count", h.hc) ||
        !u("hyper_connection.sinkhorn_iterations", h.sinkhorn_iters) || !u("hash_layer_count", h.n_hash) ||
        !u("expert_shared_count", n_shared) ||
        // (moex: llama.cpp's converter - gguf_convert.py's set, unsloth's - keeps the candidate keys under attention.indexer)
        !u(get("attention.candidate_source_layer") ? "attention.candidate_source_layer" : "attention.indexer.candidate_source_layer", cand_src) ||
        !u(get("attention.candidate_top_blocks") ? "attention.candidate_top_blocks" : "attention.indexer.candidate_top_k_blocks", cand_blocks) ||
        !u(get("attention.candidate_block_size") ? "attention.candidate_block_size" : "attention.indexer.candidate_block_size", cand_bsize))
        return false;
    h.idx_heads = idx_heads;
    h.n_layer = h.n_layer_all;   // the trunk only: DSpark's blocks come in their own file (stage S7)
    h.n_ctx_orig = 0;
    if (get("rope.scaling.original_context_length")) u("rope.scaling.original_context_length", h.n_ctx_orig);
    float factor = 1.0f;
    if (!f("attention.layer_norm_rms_epsilon", h.rms_eps, 0, true) || !f("hyper_connection.epsilon", h.hc_eps, 0, true) ||
        !f("attention.compress_rope_freq_base", h.crope_base, 0, true) || !f("rope.freq_base", h.rope_base, 10000.0f, false) ||
        !f("rope.scaling.factor", factor, 1.0f, false) || !f("rope.scaling.yarn_beta_fast", h.beta_fast, 32.0f, false) ||
        !f("rope.scaling.yarn_beta_slow", h.beta_slow, 1.0f, false) || !f("expert_weights_scale", h.ew_scale, 1.0f, false))
        return false;
    h.rope_scale = factor > 0.0f ? 1.0f / factor : 1.0f;
    if (h.n_ctx_orig <= 0) {
        if (const strata::MetaValue* v = get("context_length")) h.n_ctx_orig = (int64_t) v->num();
    }
    if (const strata::MetaValue* v = get("rope.scaling.type"); !v || v->s != "yarn")
        return fail(err, "deepseek41: the compressed layers' RoPE is YaRN (rope.scaling.type yarn)");
    h.ew_norm = true;
    if (const strata::MetaValue* v = get("expert_weights_norm")) h.ew_norm = v->u != 0;
    if (!h.ew_norm) return fail(err, "deepseek41: unnormalized expert weights (the router kernel always normalizes)");
    if (const strata::MetaValue* v = get("expert_gating_func"); !v || v->u != 4)
        return fail(err, "deepseek41: expert gating is not sqrt(softplus) (4)");
    if (n_shared != 1) return fail(err, "deepseek41: one shared expert expected");
    if (h.n_hash != 0) return fail(err, "deepseek41: no hash-routed layers expected");
    if (const strata::MetaValue* v = m.get("tokenizer.ggml.eos_token_id")) h.eos_id = (int64_t) v->num();
    const strata::MetaValue* v = nullptr;
    if (!arr("attention.compress_ratios", v)) return false;
    if ((int64_t) v->items.size() < h.n_layer_all) return fail(err, "deepseek41.attention.compress_ratios is shorter than block_count");
    for (int64_t il = 0; il < h.n_layer_all; ++il) {
        const int r = (int) ival(v->items[(size_t) il]);
        if (r != 0 && r != 1 && r != 2) return fail(err, "deepseek41: compress ratio " + std::to_string(r) + " (0, 1 or 2)");
        h.cratio.push_back(r);
    }
    // the sources: layer il attends the compressed rows of the last KV source at or before it, and the top-k list of the last
    // index source at or before it (model.py's shared_attn); both must exist for a compressed layer and share its ratio
    auto sources = [&](const char* k, std::vector<int>& per_layer) -> bool {
        const strata::MetaValue* a = nullptr;
        if (!arr(k, a)) return false;
        std::vector<int> list;
        for (const auto& it : a->items) list.push_back((int) ival(it));
        if (!std::is_sorted(list.begin(), list.end())) return fail(err, pre + k + " is not ascending");
        per_layer.assign((size_t) h.n_layer_all, -1);
        for (int64_t il = 0; il < h.n_layer_all; ++il) {
            if (h.cratio[(size_t) il] == 0) continue;
            for (int s : list)
                if (s <= il) per_layer[(size_t) il] = s;
            const int s = per_layer[(size_t) il];
            if (s < 0) return fail(err, "deepseek41: compressed layer " + std::to_string(il) + " has no " + k + " entry at or before it");
            if (h.cratio[(size_t) s] != h.cratio[(size_t) il])
                return fail(err, "deepseek41: layer " + std::to_string(il) + " and its source " + std::to_string(s) + " compress differently");
        }
        return true;
    };
    if (!sources("attention.kv_source_layers", h.kv_src) ||
        !sources(get("attention.index_source_layers") ? "attention.index_source_layers" : "attention.indexer.source_layers", h.idx_src))
        return false;
    for (int64_t il = 0; il < h.n_layer_all; ++il) {   // a top-k list indexes the rows of the cache the layer attends
        const int s = h.idx_src[(size_t) il];
        if (s >= 0 && h.kv_src[(size_t) s] != h.kv_src[(size_t) il])
            return fail(err, "deepseek41: layer " + std::to_string(il) + " reads a top-k list over another layer's compressed rows");
    }
    h.cand_src = (int) cand_src;
    h.cand_blocks = (int) cand_blocks;
    h.cand_bsize = (int) cand_bsize;
    if (h.cand_src >= 0) {
        if (h.cand_src >= h.n_layer_all || !h.idx_owner(h.cand_src) || h.cand_blocks <= 0 || h.cand_bsize <= 0)
            return fail(err, "deepseek41: the candidate source must be an index source, with positive top blocks and block size");
        for (int64_t il = h.cand_src + 1; il < h.n_layer_all; ++il)
            if (h.idx_owner(il) && h.kv_src[(size_t) il] != h.kv_src[(size_t) h.cand_src])
                return fail(err, "deepseek41: index source " + std::to_string(il) + " narrows by candidates over another cache");
    }
    if (!get("expert_record.type")) {   // moex: a GGUF set's own experts (load_experts_gguf) - no records named
        h.rec_type.assign((size_t) h.n_layer, -1);
        h.rec_dtype.assign((size_t) h.n_layer, -1);
        h.rec_stride.assign((size_t) h.n_layer, 0);
        h.rec_file.assign((size_t) h.n_layer, std::string());
    } else {   // the expert records (one ggml type and stride per layer; the files relative to the pack)
        const strata::MetaValue *ty = nullptr, *sd = nullptr, *fl = nullptr;
        if (!arr("expert_record.type", ty) || !arr("expert_record.stride", sd) || !arr("expert_record.file", fl)) return false;
        if ((int64_t) ty->items.size() < h.n_layer || (int64_t) sd->items.size() < h.n_layer || (int64_t) fl->items.size() < h.n_layer)
            return fail(err, "deepseek41.expert_record.* are shorter than block_count");
        for (int64_t il = 0; il < h.n_layer; ++il) {
            h.rec_type.push_back((int) ival(ty->items[(size_t) il]));
            h.rec_dtype.push_back(h.rec_type.back());
            h.rec_stride.push_back((uint64_t) ival(sd->items[(size_t) il]));
            h.rec_file.push_back(fl->items[(size_t) il].s);
        }
    }
    {   // the engram tables' settings (the projections ride in the GGUF; the tables in the pack)
        const strata::MetaValue* pr = get("engram.present");
        h.engram = pr && pr->u != 0;
        if (!pr && get("ple.layers")) {
            // moex (the GGUF set): llama.cpp's PLE keys (conversion/deepseek41.py) - the layers, n-gram size, heads per n-gram,
            // the multipliers ([layer][n-gram]), every hash head's bucket count and ABSOLUTE first row in the one concatenated
            // table (per_layer_token_embd: the layers' tables one after another), the pad id and the token map (a metadata
            // array).  Here: each layer's rows (its heads' counts summed) and its heads' offsets in its own table, as ours
            const strata::MetaValue *ids = nullptr, *mul = nullptr, *offs = nullptr, *sizes = nullptr;
            if (!arr("ple.layers", ids) || !arr("ple.layer_multipliers", mul) || !u("ple.ngram_size", h.eg_ngram) ||
                !u("ple.heads_per_ngram", h.eg_heads) || !u("embedding_length_per_layer_input", h.eg_dim))
                return false;
            sizes = get("ple.head_vocab_sizes");
            offs = get("ple.head_offsets");
            const strata::MetaValue* tmv = get("engram.token_map");
            if (!sizes || !offs || !tmv) return fail(err, "deepseek41.ple.*: head_vocab_sizes, head_offsets or engram.token_map missing");
            const std::vector<int64_t> sz = m.ints(*sizes), of = m.ints(*offs), tm = m.ints(*tmv);
            for (const auto& it : ids->items) h.eg_layers.push_back((int) ival(it));
            for (const auto& it : mul->items) h.eg_mul.push_back(ival(it));
            const size_t Lg = h.eg_layers.size(), C = (size_t) ((h.eg_ngram - 1) * h.eg_heads);
            if (Lg == 0 || sz.size() != Lg * C || of.size() != Lg * C || h.eg_mul.size() != Lg * (size_t) h.eg_ngram || tm.empty())
                return fail(err, "deepseek41.ple.*: the head lists do not match " + std::to_string(Lg) + " layers of " + std::to_string(C) + " heads");
            int64_t base = 0;
            for (size_t j = 0; j < Lg; ++j) {
                int64_t rows = 0;
                for (size_t c = 0; c < C; ++c) rows += sz[j * C + c];
                for (size_t c = 0; c < C; ++c) {
                    const int64_t rel = of[j * C + c] - base;
                    if (rel < 0 || rel + sz[j * C + c] > rows) return fail(err, "deepseek41.ple.head_offsets: a head leaves its layer's table");
                    h.eg_primes.push_back(sz[j * C + c]);
                    h.eg_offsets.push_back(rel);
                }
                h.eg_rows.push_back(rows);
                base += rows;
            }
            h.eg_token_map.reserve(tm.size());
            int64_t top = 0;
            for (int64_t x : tm) {
                h.eg_token_map.push_back((int32_t) x);
                top = std::max(top, x);
            }
            h.eg_ncomp = top + 1;
            h.eg_pad = 0;
            if (const strata::MetaValue* p = get("engram.pad_token_id")) h.eg_pad = (int32_t) p->u;
            h.eg_wfile.assign(Lg, std::string());   // (the table is the set's per_layer_token_embd: load_engram)
            h.eg_sfile.assign(Lg, std::string());
            h.engram = true;
            if (const char* ne = std::getenv("STRATA_DSV41_NO_ENGRAM"); ne && ne[0] == '1') {
                h.engram = false;
                fprintf(stderr, "strata-x: STRATA_DSV41_NO_ENGRAM=1: the engram is OFF (not the real model)\n");
            }
        } else if (h.engram) {
            const strata::MetaValue *ids = nullptr, *rows = nullptr, *mul = nullptr, *primes = nullptr, *offs = nullptr,
                                    *wf = nullptr, *sf = nullptr;
            int64_t pad = 0;
            if (!arr("engram.layer_ids", ids) || !arr("engram.num_embeddings", rows) || !arr("engram.multipliers", mul) ||
                !arr("engram.primes", primes) || !arr("engram.offsets", offs) ||
                !arr("engram.weight_file", wf) || !arr("engram.scale_file", sf) || !u("engram.max_ngram_size", h.eg_ngram) ||
                !u("engram.head_count", h.eg_heads) || !u("engram.head_dim", h.eg_dim) ||
                !u("engram.compressed_vocab_size", h.eg_ncomp))
                return false;
            if (const strata::MetaValue* p = get("engram.pad_id")) pad = (int64_t) (int32_t) p->u;
            h.eg_pad = (int32_t) pad;
            for (const auto& it : ids->items) h.eg_layers.push_back((int) ival(it));
            for (const auto& it : rows->items) h.eg_rows.push_back(ival(it));
            for (const auto& it : mul->items) h.eg_mul.push_back(ival(it));
            for (const auto& it : primes->items) h.eg_primes.push_back(ival(it));
            for (const auto& it : offs->items) h.eg_offsets.push_back(ival(it));
            {   // the token map: the GGUF tensor engram.token_map (I32 [n_vocab]; too long for a metadata array)
                size_t sh2 = 0;
                const strata::TensorInfo* ti = gm->find("engram.token_map", &sh2);
                if (!ti || ti->type != GGML_TYPE_I32 || ti->shape.empty())
                    return fail(err, "deepseek41: no I32 tensor engram.token_map (the GGUF predates it: rewrite it with write_dense_gguf.py)");
                const int32_t* tm = reinterpret_cast<const int32_t*>(gm->shard(sh2).tensor_data(*ti));
                h.eg_token_map.assign(tm, tm + ti->shape[0]);
            }
            for (const auto& it : wf->items) h.eg_wfile.push_back(it.s);
            for (const auto& it : sf->items) h.eg_sfile.push_back(it.s);
            if (h.eg_rows.size() != h.eg_layers.size() || h.eg_wfile.size() != h.eg_layers.size() || h.eg_sfile.size() != h.eg_layers.size())
                return fail(err, "deepseek41.engram.*: one table per engram layer expected");
            // STRATA_DSV41_NO_ENGRAM=1: the engram-less model (the --no-engram reference's twin, for like-for-like checks)
            const char* ne = std::getenv("STRATA_DSV41_NO_ENGRAM");
            if (ne && ne[0] == '1') {
                h.engram = false;
                fprintf(stderr, "strata-x: STRATA_DSV41_NO_ENGRAM=1: the engram is OFF (not the real model)\n");
            }
        }
    }
    {
        const strata::MetaValue* clamp = get("swiglu_clamp_exp");
        if (!clamp) return fail(err, "missing " + pre + "swiglu_clamp_exp");
        const strata::MetaValue* cs = get("swiglu_clamp_shexp");
        // (moex: a scalar in ours, one per layer in llama.cpp's)
        auto per_layer = [&](const strata::MetaValue* v, std::vector<float>& dst) -> bool {
            if (v->type != strata::MetaType::ARRAY) {
                dst.assign((size_t) h.n_layer_all, (float) v->num());
                return true;
            }
            if ((int64_t) v->items.size() < h.n_layer_all || v->items.size() != v->count) return fail(err, pre + "swiglu_clamp_*: shorter than block_count");
            dst.clear();
            for (int64_t il = 0; il < h.n_layer_all; ++il) dst.push_back((float) v->items[(size_t) il].num());
            return true;
        };
        if (!per_layer(clamp, h.clamp_exp) || !per_layer(cs ? cs : clamp, h.clamp_sh)) return false;
    }
    size_t sh = 0;
    const strata::TensorInfo* te = gm->find("token_embd.weight", &sh);
    if (!te || te->shape.size() < 2) return fail(err, "no token_embd.weight");
    h.n_vocab = (int64_t) te->shape[1];
    h.head_kv.assign((size_t) h.n_layer_all, 1);   // one shared K = V head
    h.n_dense = 0;
    h.shexp = true;
    // the kernels' geometry: V4's (64 heads of 512 with RoPE on the last 64 dims, a 128-position window, top-512 of 128-wide
    // index rows, 8 output groups of 1024 rows, four streams); the indexer's heads run padded to V4's 64
    if (h.hc != 4) return fail(err, "deepseek41: mHC with hc != 4");
    if (h.n_head != 64 || h.hd_k != 512 || h.hd_v != 512 || h.n_rot != 64 || h.n_swa != 128 || h.idx_heads > 64 || h.idx_heads < 1 ||
        h.idx_dim != 128 || h.idx_topk != 512 || h.o_groups != 8 || h.o_lora != 1024 || h.n_head * h.hd_k % h.o_groups != 0)
        return fail(err, "deepseek41: kernel geometry - 64 heads of 512 (RoPE 64), window 128, indexer <= 64 x 128 top-512, 8 x 1024 output");
    return true;
}

namespace {
void bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t b = (uint32_t) src[i] << 16;
        std::memcpy(dst + i, &b, sizeof(float));
    }
}
}  // namespace

/// deepseek41's tensors (write_dense_gguf.py's names): V4's per layer minus the hash table, the compressor and the index keys'
/// projections on the KV sources (F32), the indexer's q and weights on the index sources (F32), the engram projections on
/// the engram layers; the head has no hyper-connection reduce.
/// moex (DSV41_BACKLOG #140, DSV41_PLAN §76; the ERNIE-5.5 hill-climb: shared): the BF16 head's two runs of rows (load_dense)
/// and their buffers - rows [0, head_lo) on the first GPU, the rest on the last, both computing at once (Stage::head)
bool Engine::Impl::bind_head_split(std::string& err) {
    auto lo = t.find("output.weight.lo"), hi = t.find("output.weight.hi");
    if (lo == t.end() || hi == t.end()) return fail(err, "missing tensor output.weight.lo / .hi");
    output_lo = lo->second;
    output_hi = hi->second;
    const int64_t n = hp.n_embd, V = hp.n_vocab, V0 = head_lo, V1 = V - V0;
    const bool type_ok = output_lo.type == output_hi.type &&
                         (output_lo.type == GGML_TYPE_BF16 || kn::native_mmvq_supported(output_lo.type));
    if (stages.size() != 2 || !type_ok || output_lo.ne[0] != n ||
        output_hi.ne[0] != n || output_lo.ne[1] != V0 || output_hi.ne[1] != V1 || V1 < 1)
        return fail(err, "output.weight: its two runs of rows do not make the head");
    output = DT{};   // (no GPU holds the whole head: Stage::head runs the two)
    output.type = output_lo.type;
    output.ne[0] = n;
    output.ne[1] = V;
    Stage &g0 = *stages[0], &g1 = *stages[1];
    set_dev(g0.dev);
    if (!(g0.hs_h = g0.dalloc<float>((size_t) kTmax * n, err)) || !(g0.hs_lo = g0.dalloc<float>((size_t) kTmax * V0, err)) ||
        (output_lo.type != GGML_TYPE_BF16 && !g0.hs_xq &&
         !(g0.hs_xq = g0.dalloc<uint8_t>(kn::native_q8_1_bytes((int) (kTmax * n)), err))) ||
        cudaEventCreateWithFlags(&g0.hs_ev, cudaEventDisableTiming) != cudaSuccess)
        return fail(err, "the head's buffers on the first GPU: " + err);
    set_dev(g1.dev);
    if (!(g1.hs_hi = g1.dalloc<float>((size_t) kTmax * V1, err)) || cudaEventCreateWithFlags(&g1.hs_ev, cudaEventDisableTiming) != cudaSuccess)
        return fail(err, "the head's buffers on the last GPU: " + err);
    if (cudaHostAlloc((void**) &hs_x_h, (size_t) kTmax * n * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &hs_lo_h, (size_t) kTmax * V0 * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &hs_x_d, hs_x_h, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &hs_lo_d, hs_lo_h, 0) != cudaSuccess)
        return fail(err, "the head's mapped blocks");
    reset_dev_cache();
    if (opt.verbose)
        fprintf(stderr, "strata-x: the head over both GPUs (STRATA_DSV41_HEAD_SPLIT=0: whole on the last): rows 0-%lld on GPU %d, "
                        "%lld-%lld on GPU %d, each computing its own - the same logits\n",
                (long long) V0 - 1, g0.dev, (long long) V0, (long long) V - 1, g1.dev);
    return true;
}

bool Engine::Impl::bind_layers_dsv41(std::string& err) {
    auto get = [&](const std::string& n, DT& d, bool required) -> bool {
        auto it = t.find(n);
        if (it == t.end()) {
            if (required) return fail(err, "missing tensor " + n);
            return true;
        }
        d = it->second;
        return true;
    };
    auto proj_ok = [&](const DT& d, const std::string& n) -> bool {
        if (d.type == 0) return true;
        if (d.type == GGML_TYPE_BF16 || d.type == kDtFP8) return true;   // moex (the GGUF set; §70): by Stage::gemv_dt (pj, heads_mm)
        if (!kn::native_mmvq_supported(d.type)) return fail(err, n + ": type " + std::to_string(d.type) + " has no GPU kernel");
        return true;
    };
    auto f32 = [&](const DT& d, const std::string& n, int64_t ne0, int64_t ne1) -> bool {
        if (d.type != 0 || d.ne[0] != ne0 || d.ne[1] * d.ne[2] * d.ne[3] != ne1)
            return fail(err, n + ": not F32 [" + std::to_string(ne0) + ", " + std::to_string(ne1) + "]");
        return true;
    };
    // moex (§62): the F32 weights STRATA_DSV41_BF16_W keeps as BF16 (load_dense) - either form, the same values
    auto f32w = [&](const DT& d, const std::string& n, int64_t ne0, int64_t ne1) -> bool {
        if (d.type == GGML_TYPE_BF16 && dsv41_bf16_w() && d.ne[0] == ne0 && d.ne[1] * d.ne[2] * d.ne[3] == ne1) return true;
        return f32(d, n, ne0, ne1);
    };
    auto shape = [&](const DT& d, const std::string& n, int64_t n_in, int64_t n_out) -> bool {
        if (d.n_in() != n_in || d.n_out() != n_out)
            return fail(err, n + ": shape [" + std::to_string(d.n_in()) + ", " + std::to_string(d.n_out()) + "], expected [" +
                                 std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        return true;
    };
    const int64_t n = hp.n_embd, H = hp.n_head, D = hp.hd_k, ID = hp.idx_dim, IH = hp.idx_heads, E = hp.n_expert;
    if (!get("output_norm.weight", output_norm, true)) return false;
    if (head_lo > 0) {   // moex (DSV41_BACKLOG #140, DSV41_PLAN §76): the head's two runs of rows (load_dense) and their buffers
        if (!bind_head_split(err)) return false;
    } else {
        if (!get("output.weight", output, true)) return false;
        if (!proj_ok(output, "output.weight")) return false;
    }
    if (!f32(output_norm, "output_norm.weight", n, 1)) return false;
    L.resize((size_t) n_load);
    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        auto nm = [&](const char* sfx) { return "blk." + std::to_string(il) + "." + sfx; };
        const int r = hp.cratio[(size_t) il];
        bool ok = get(nm("attn_norm.weight"), l.attn_norm, true) && get(nm("ffn_norm.weight"), l.ffn_norm, true) &&
                  get(nm("hc_attn_fn.weight"), l.hc_attn_fn, true) && get(nm("hc_attn_base.weight"), l.hc_attn_base, true) &&
                  get(nm("hc_attn_scale.weight"), l.hc_attn_scale, true) && get(nm("hc_ffn_fn.weight"), l.hc_ffn_fn, true) &&
                  get(nm("hc_ffn_base.weight"), l.hc_ffn_base, true) && get(nm("hc_ffn_scale.weight"), l.hc_ffn_scale, true) &&
                  get(nm("attn_q_a.weight"), l.q_a, true) && get(nm("attn_q_a_norm.weight"), l.q_a_norm, true) &&
                  get(nm("attn_q_b.weight"), l.q_b, true) && get(nm("attn_kv.weight"), l.wkv, true) &&
                  get(nm("attn_kv_a_norm.weight"), l.kv_a_norm, true) && get(nm("attn_sinks.weight"), l.sinks, true) &&
                  get(nm("attn_output_a.weight"), l.wo_a, true) && get(nm("attn_output_b.weight"), l.wo_b, true) &&
                  get(nm("ffn_gate_inp.weight"), l.gate_inp, true) && get(nm("exp_probs_b.bias"), l.probs_b, true) &&
                  get(nm("exp_probs_b_vl.bias"), l.probs_b_vl, false) && get(nm("ffn_gate_shexp.weight"), l.sh_gate, true) &&
                  get(nm("ffn_up_shexp.weight"), l.sh_up, true) && get(nm("ffn_down_shexp.weight"), l.sh_down, true);
        if (!ok) return false;
        if (!proj_ok(l.hc_attn_fn, nm("hc_attn_fn")) || !proj_ok(l.hc_ffn_fn, nm("hc_ffn_fn")) ||
            !shape(l.hc_attn_fn, nm("hc_attn_fn"), hp.hc * n, 24) || !shape(l.hc_ffn_fn, nm("hc_ffn_fn"), hp.hc * n, 24) ||
            !f32(l.hc_attn_base, nm("hc_attn_base"), 24, 1) || !f32(l.hc_ffn_base, nm("hc_ffn_base"), 24, 1) ||
            !f32(l.hc_attn_scale, nm("hc_attn_scale"), 3, 1) || !f32(l.hc_ffn_scale, nm("hc_ffn_scale"), 3, 1) ||
            !f32(l.attn_norm, nm("attn_norm"), n, 1) || !f32(l.ffn_norm, nm("ffn_norm"), n, 1))
            return false;
        for (const auto& [d, what] : {std::pair<const DT*, const char*>{&l.q_a, "attn_q_a"}, {&l.q_b, "attn_q_b"}, {&l.wkv, "attn_kv"},
                                      {&l.wo_a, "attn_output_a"}, {&l.wo_b, "attn_output_b"}, {&l.sh_gate, "ffn_gate_shexp"},
                                      {&l.sh_up, "ffn_up_shexp"}, {&l.sh_down, "ffn_down_shexp"}})
            if (!proj_ok(*d, nm(what))) return false;
        if (!shape(l.q_a, nm("attn_q_a"), n, hp.q_lora) || !shape(l.q_b, nm("attn_q_b"), hp.q_lora, H * D) ||
            !shape(l.wkv, nm("attn_kv"), n, D) || !shape(l.wo_a, nm("attn_output_a"), H * D / hp.o_groups, hp.o_groups * hp.o_lora) ||
            !shape(l.wo_b, nm("attn_output_b"), hp.o_groups * hp.o_lora, n) || !f32(l.q_a_norm, nm("attn_q_a_norm"), hp.q_lora, 1) ||
            !f32(l.kv_a_norm, nm("attn_kv_a_norm"), D, 1) || !f32(l.sinks, nm("attn_sinks"), H, 1) ||
            !shape(l.sh_gate, nm("ffn_gate_shexp"), n, hp.n_ff_exp) || !shape(l.sh_up, nm("ffn_up_shexp"), n, hp.n_ff_exp) ||
            !shape(l.sh_down, nm("ffn_down_shexp"), hp.n_ff_exp, n) || !f32(l.probs_b, nm("exp_probs_b.bias"), E, 1))
            return false;
        if (l.probs_b_vl && !f32(l.probs_b_vl, nm("exp_probs_b_vl.bias"), E, 1)) return false;
        if (r > 0 && hp.kv_owner(il)) {   // the compressor (ratio 2 pools with a gate, ratio 1 only projects) and the index keys
            ok = get(nm("attn_compressor_kv.weight"), l.c_kv, true) && get(nm("attn_compressor_norm.weight"), l.c_norm, true) &&
                 get(nm("indexer.attn_k.weight"), l.idx_k, true) && get(nm("indexer.k_norm.weight"), l.idx_k_norm, true) &&
                 (r == 1 || get(nm("attn_compressor_gate.weight"), l.c_gate, true));
            if (!ok || !f32w(l.c_kv, nm("attn_compressor_kv"), n, D) || !f32(l.c_norm, nm("attn_compressor_norm"), D, 1) ||
                !f32w(l.idx_k, nm("indexer.attn_k"), D, ID) || !f32(l.idx_k_norm, nm("indexer.k_norm"), ID, 1) ||
                (r == 2 && !f32w(l.c_gate, nm("attn_compressor_gate"), n, D)))
                return false;
        }
        if (r > 0 && hp.idx_owner(il)) {   // the indexer's q (from qr) and per-head weights (from x)
            ok = get(nm("indexer.attn_q_b.weight"), l.idx_q_b, true) && get(nm("indexer.proj.weight"), l.idx_proj, true);
            if (!ok || !f32w(l.idx_q_b, nm("indexer.attn_q_b"), hp.q_lora, IH * ID) || !f32w(l.idx_proj, nm("indexer.proj"), n, IH))
                return false;
        }
        if (hp.engram && std::find(hp.eg_layers.begin(), hp.eg_layers.end(), (int) il) != hp.eg_layers.end()) {
            // moex (the GGUF set): llama.cpp's names - engram_kv the projection, engram_gate the converter's q_weight * k_weight
            // (F32, exact: BF16 * BF16) - where ours keeps q and k apart (load_engram multiplies them, the same product)
            const bool folded = gm->find(nm("engram_gate.weight")) != nullptr;
            ok = folded ? get(nm("engram_kv.weight"), l.eg_wkv, true) && get(nm("engram_gate.weight"), l.eg_qw, true)
                        : get(nm("engram.wkv.weight"), l.eg_wkv, true) && get(nm("engram.q_weight"), l.eg_qw, true) &&
                              get(nm("engram.k_weight"), l.eg_kw, true);
            if (!ok || !proj_ok(l.eg_wkv, nm("engram.wkv")) || l.eg_qw.type != 0 || (!folded && l.eg_kw.type != 0))
                return fail(err, nm("engram.*") + ": missing, or of an unexpected type");
        }
        // the router: BF16 [n_embd, n_expert] -> an F32 copy on the layer's GPU (as V4's); moex (§62): with STRATA_DSV41_BF16_W the
        // GGUF's BF16 itself (Stage::gemv_dt reads it as that copy's values)
        if (l.gate_inp.ne[0] != n || l.gate_inp.n_out() != E) return fail(err, nm("ffn_gate_inp.weight") + ": shape");
        if (l.gate_inp.type == GGML_TYPE_BF16 && !dsv41_bf16_w()) {
            size_t shd = 0;
            const strata::TensorInfo* ti = gm->find(nm("ffn_gate_inp.weight"), &shd);
            if (!ti) return fail(err, "missing tensor " + nm("ffn_gate_inp.weight"));
            std::vector<float> w((size_t) (n * E));
            bf16_to_f32(reinterpret_cast<const uint16_t*>(gm->shard(shd).tensor_data(*ti)), w.data(), w.size());
            Stage& g = stage_of(il);
            set_dev(g.dev);
            float* dw = g.dalloc<float>(w.size(), err);
            if (!dw || cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the router's F32 copy: " + err);
            l.gate_inp.d = dw;
            l.gate_inp.type = 0;
            l.gate_inp.bytes = w.size() * sizeof(float);
        } else if (l.gate_inp.type != 0 && l.gate_inp.type != GGML_TYPE_BF16) {
            return fail(err, nm("ffn_gate_inp.weight") + ": neither BF16 nor F32");
        }
    }
    {   // (§62) each stage's widening scratch: its largest BF16 weight's floats (the prompt path's GEMMs) - the F32 weights
        // STRATA_DSV41_BF16_W keeps as BF16 and (moex, the GGUF set) BF16 projections and head, at most kWidenMax floats: a
        // larger matrix is widened and multiplied in row blocks (Stage::gemv_dt)
        constexpr size_t kWidenMax = (size_t) 48 << 20;   // 192 MB: q_b and wo_b whole (41.9M), the engram's wkv and the head in blocks
        std::vector<size_t> need(stages.size(), 0);
        for (int64_t il = 0; il < n_load; ++il) {
            const Layer& l = L[(size_t) il];
            for (const DT* d : {&l.gate_inp, &l.c_kv, &l.c_gate, &l.idx_k, &l.idx_q_b, &l.idx_proj, &l.q_a, &l.q_b, &l.wkv, &l.wo_a,
                                &l.wo_b, &l.sh_gate, &l.sh_up, &l.sh_down, &l.eg_wkv})
                if (d->d && (d->type == GGML_TYPE_BF16 || d->type == kDtFP8)) {
                    size_t& nd = need[(size_t) ldev[(size_t) il]];
                    nd = std::max(nd, std::min(kWidenMax, (size_t) (d->n_in() * d->n_out())));
                }
        }
        if (output.d && output.type == GGML_TYPE_BF16)
            need.back() = std::max(need.back(), std::min(kWidenMax, (size_t) (output.n_in() * output.n_out())));
        for (size_t si = 0; si < stages.size(); ++si)
            if (need[si]) {
                set_dev(stages[si]->dev);
                if (!(stages[si]->bf16_f32 = stages[si]->dalloc<float>(need[si], err)))
                    return fail(err, "the BF16 weights' widening scratch: " + err);
                stages[si]->bf16_f32_n = need[si];
            }
    }
    reset_dev_cache();
    rope_pc = dsv4_rope_pc(hp.crope_base, hp.rope_scale, 1.0f, (int) hp.n_ctx_orig, hp.beta_fast, hp.beta_slow);
    return true;
}


/// moex (DSV41_BACKLOG #104), opt-in STRATA_DSV41_KV_PACK=1: the KV sources' compressed rows and index keys kept packed as
/// the model rounds them - E2M1 codes and their scales (dsv41_pack_row_bytes: 288 and 80 bytes a row against 1,024 and 256
/// as F16) - and read back as the same halves, so the attention and the selection give the same bits: 3,200 -> 920 bytes a
/// position, ~1.2 GB of VRAM at 524,288 positions for the expert slots
bool kv_pack() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DSV41_KV_PACK");
        return e && e[0] == '1';
    }();
    return on;
}


void Engine::Impl::replay_init() {
    replay_layer = -1;
    replay_tail = 0;
    if (!hp.v41) return;
    // on: S5 passed 2026-10-18 - 7,820 and 12,000-token prompts give the same 64 greedy tokens with it and without it (the
    // 12K read 22% faster: its first chunk streams no expert of layers 21-39); STRATA_DSV41_REPLAY=0: the full pass
    if (const char* e = std::getenv("STRATA_DSV41_REPLAY"); e && e[0] == '0') return;
    int64_t last_src = -1;
    for (int64_t il = 0; il < hp.n_layer; ++il)
        if (hp.kv_owner(il)) last_src = il;
    if (last_src < 0 || last_src + 1 >= hp.n_layer) return;
    for (int64_t il = last_src + 1; il < hp.n_layer; ++il)   // every later layer reads the last source's rows, or none
        if (hp.kv_owner(il) || hp.idx_src[(size_t) il] > il || (hp.kv_src[(size_t) il] >= 0 && hp.kv_src[(size_t) il] != last_src))
            return;
    if (ldev[(size_t) last_src + 1] != (int) stages.size() - 1) return;   // the replayed layers all on the last stage
    replay_layer = last_src + 1;
    replay_tail = 128 * (hp.n_layer - last_src);   // each later layer's window reads 128 rows of the one below: 128 x 20 for V4.1
    if (opt.verbose)
        fprintf(stderr, "strata-x: bounded replay: layers %lld-%lld run over the last %lld rows before each read start (the prompt's end, "
                        "its checkpoints)\n", (long long) replay_layer, (long long) hp.n_layer - 1, (long long) replay_tail);
}

void Stage::replay_shift(int T, int Tr) {
    const int r0 = T - Tr;
    if (r0 <= 0 || Tr <= 0) return;
    // every per-row buffer a later layer reads from an earlier one: the streams, the carried pre-mix, and the last KV source's
    // top-k lists (the layers up to the next index source reuse them) and candidate masks (the later index sources' filter)
    const size_t cb = (size_t) dsv41_cand_bytes(m.dsv41_score_rows(), std::max(1, (int) hp.cand_bsize));
    const struct { void* p; size_t row; } bufs[] = {
        {R, (size_t) hp.hc * hp.n_embd * sizeof(float)},
        {cpre, 24 * sizeof(float)},
        {dsel, (size_t) hp.idx_topk * sizeof(int32_t)},
        {dcand, cb},
    };
    for (const auto& b : bufs) {
        if (!b.p || !b.row) continue;
        uint8_t* base = static_cast<uint8_t*>(b.p);
        for (int i = 0; i < Tr; i += r0) {   // forward, in pieces of at most r0 rows: no piece overlaps its source
            const int nr = std::min(r0, Tr - i);
            cudaMemcpyAsync(base + (size_t) i * b.row, base + (size_t) (r0 + i) * b.row, (size_t) nr * b.row, cudaMemcpyDeviceToDevice, s);
        }
    }
}


/// A two-GPU split at K keeps every layer on the second GPU off the first's state: its KV source, its index source and the
/// candidate source it narrows by all at K or later.
bool Engine::Impl::dsv41_split_ok(int64_t K) const {
    if (hp.engram)   // the engram layers on the first GPU: its thread has the tokens
        for (int il : hp.eg_layers)
            if (il >= K) return false;
    for (int64_t il = K; il < hp.n_layer; ++il) {
        const int ks = hp.kv_src[(size_t) il], is = hp.idx_src[(size_t) il];
        if ((ks >= 0 && ks < K) || (is >= 0 && is < K)) return false;
        if (hp.cand_src >= 0 && hp.cand_src < K && il > hp.cand_src && hp.idx_owner(il)) return false;
    }
    return true;
}

uint64_t Engine::Impl::dsv41_state_bytes(int64_t il) const {
    const int64_t D = hp.hd_k, ID = hp.idx_dim;
    uint64_t b = (uint64_t) dsv4_raw_rows() * D * 2;
    if (hp.kv_owner(il)) {
        const int r = hp.cratio[(size_t) il];
        b += (uint64_t) (opt.n_ctx / r + 2) * (kv_pack() ? dsv41_pack_row_bytes((int) D, 16) + dsv41_pack_row_bytes((int) ID, 32)
                                                         : (uint64_t) (D + ID) * 2);
        if (r == 2) b += (uint64_t) dsv4_ring(2) * D * 4 * 2;
    }
    return b;
}

/// V4.1's decode state: every layer's raw K = V ring; on the KV sources the compressed rows and the index keys of the whole
/// context (n_ctx / ratio + 2 rows of 512 and of 128 halves) and, at ratio 2, the compressor's state ring - the layers after a
/// source read its rows (Stage::dsv41).  Zeroed, on the layer's GPU.
bool Engine::Impl::alloc_state_dsv41(std::string& err) {
    const int64_t n = hp.n_embd, D = hp.hd_k, ID = hp.idx_dim;
    for (auto& gp : stages)
        if (!gp->alloc(err) || !gp->alloc_decode(err)) return false;
    if (cudaMallocHost(&h_x, (size_t) kTmax * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_parts, (size_t) kTmax * hp.n_used * n * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_ids, (size_t) kTmax * 64 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_amax, (size_t) kTmax * sizeof(int32_t)) != cudaSuccess)
        return fail(err, "pinned host buffers");
    uint64_t bytes = 0;
    for (int64_t il = 0; il < n_load; ++il) {
        Layer& l = L[(size_t) il];
        Stage& g = stage_of(il);
        cudaSetDevice(g.dev);
        const int r = hp.cratio[(size_t) il];
        l.raw_rows = dsv4_raw_rows();
        if (!(l.raw = g.dalloc<uint16_t>((size_t) (l.raw_rows * D), err))) return false;
        if (r > 0 && hp.kv_owner(il)) {
            l.c_rows = opt.n_ctx / r + 2;
            // (moex, #104: packed, a row's bytes in uint16_t units)
            const int64_t cw = kv_pack() ? (int64_t) dsv41_pack_row_bytes((int) D, 16) / 2 : D;
            const int64_t lw = kv_pack() ? (int64_t) dsv41_pack_row_bytes((int) ID, 32) / 2 : ID;
            if (!(l.ccache = g.dalloc<uint16_t>((size_t) (l.c_rows * cw), err)) ||
                !(l.lcache = g.dalloc<uint16_t>((size_t) (l.c_rows * lw), err)))
                return false;
            if (r == 2) {
                const int64_t S = dsv4_ring(2);
                if (!(l.c_ring_kv = g.dalloc<float>((size_t) (S * D), err)) || !(l.c_ring_sc = g.dalloc<float>((size_t) (S * D), err)))
                    return false;
            }
        }
        bytes += dsv41_state_bytes(il);
    }
    reset_dev_cache();
    if (opt.verbose)
        fprintf(stderr, "strata-x: DeepSeek-V4.1 attention state %.1f MiB for %lld positions (raw rings of %lld rows)\n",
                bytes / 1048576.0, (long long) opt.n_ctx, (long long) dsv4_raw_rows());
    return true;
}

// ------------------------------------------------------------------ DSpark (the release's mtp.0-2)

namespace {
int ggml_type_by_name_ci(const std::string& s) {
    auto low = [](std::string x) {
        for (char& c : x) c = (char) std::tolower((unsigned char) c);
        return x;
    };
    const std::string want = low(s);
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const auto* tr = ggml_get_type_traits((ggml_type) i);
        if (tr && tr->type_name && low(tr->type_name) == want) return i;
    }
    return -1;
}

uint64_t fnv1a_bytes(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

struct DraftExpsCacheHdr {
    uint64_t magic;
    uint64_t src_hash;
    uint64_t data_hash;
    int64_t nb, E, n_embd, n_ff;
    int32_t gu_type, d_type;
    uint64_t blob, bytes;
};
constexpr uint64_t kDraftExpsCacheMagic = 0x5354584452414632ull;   // "STXDRAF2" (with src_hash + data_hash)
}  // namespace

bool Engine::Impl::parse_draft_exps_qtype(int& gu_type, int& d_type, std::string& err, const char* env) {
    gu_type = d_type = -1;
    const char* e = std::getenv(env);
    if (!e || !*e) return false;
    const std::string spec(e);
    const size_t colon = spec.find(':');
    const std::string s_gu = spec.substr(0, colon);
    const std::string s_d = colon == std::string::npos ? spec : spec.substr(colon + 1);
    gu_type = ggml_type_by_name_ci(s_gu);
    d_type = ggml_type_by_name_ci(s_d);
    if (gu_type < 0 || d_type < 0) {
        err = std::string(env) + ": unknown ggml type in '" + spec + "'";
        return false;
    }
    ggml_quantize_init((ggml_type) gu_type);
    if (d_type != gu_type) ggml_quantize_init((ggml_type) d_type);
    return true;
}

bool Engine::Impl::requant_expert_part(int src_type, const uint8_t* src, int dst_type, uint8_t* dst, int64_t rows, int64_t cols) {
    const auto* tr = ggml_get_type_traits((ggml_type) src_type);
    if (src_type != GGML_TYPE_F32 && (!tr || !tr->to_float)) return false;
    const size_t src_row = ggml_row_size((ggml_type) src_type, cols);
    const size_t dst_row = ggml_row_size((ggml_type) dst_type, cols);
    constexpr int64_t kChunk = 64;
    std::vector<float> fbuf((size_t) (std::min(rows, kChunk) * cols));
    std::vector<float> ones((size_t) cols, 1.0f);
    for (int64_t r0 = 0; r0 < rows; r0 += kChunk) {
        const int64_t nr = std::min(kChunk, rows - r0);
        if (src_type == GGML_TYPE_F32) std::memcpy(fbuf.data(), src + (size_t) r0 * src_row, (size_t) (nr * cols) * sizeof(float));
        else tr->to_float(src + (size_t) r0 * src_row, fbuf.data(), nr * cols);
        ggml_quantize_chunk((ggml_type) dst_type, fbuf.data(), dst + (size_t) r0 * dst_row, 0, nr, cols, ones.data());
    }
    return true;
}

bool Engine::Impl::load_draft_exps_cache(const char* path, uint64_t src_hash, int64_t nb, int64_t E, int64_t n_embd, int64_t n_ff,
                                         int gu_type, int d_type, uint64_t blob, uint8_t* dst, uint64_t bytes) {
    if (!path || !*path) return false;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    DraftExpsCacheHdr h{};
    bool ok = pread(fd, &h, sizeof(h), 0) == (ssize_t) sizeof(h) &&
              h.magic == kDraftExpsCacheMagic && h.src_hash == src_hash && h.nb == nb && h.E == E && h.n_embd == n_embd &&
              h.n_ff == n_ff && h.gu_type == gu_type && h.d_type == d_type && h.blob == blob && h.bytes == bytes;
    if (ok) {
        uint64_t off = 0, dh = 14695981039346656037ull;
        while (off < bytes) {
            const size_t chunk = (size_t) std::min<uint64_t>(bytes - off, 64ull << 20);
            const ssize_t got = pread(fd, dst + off, chunk, (off_t) (sizeof(h) + off));
            if (got <= 0) { ok = false; break; }
            dh = fnv1a_bytes(dh, dst + off, (size_t) got);
            off += (uint64_t) got;
        }
        if (ok && dh != h.data_hash) ok = false;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    return ok;
}

void Engine::Impl::save_draft_exps_cache(const char* path, uint64_t src_hash, int64_t nb, int64_t E, int64_t n_embd, int64_t n_ff,
                                         int gu_type, int d_type, uint64_t blob, const uint8_t* src, uint64_t bytes) {
    if (!path || !*path) return;
    const std::string tmp = std::string(path) + ".tmp";
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    const uint64_t data_hash = fnv1a_bytes(14695981039346656037ull, src, (size_t) bytes);
    DraftExpsCacheHdr h{kDraftExpsCacheMagic, src_hash, data_hash, nb, E, n_embd, n_ff, gu_type, d_type, blob, bytes};
    bool ok = write(fd, &h, sizeof(h)) == (ssize_t) sizeof(h);
    uint64_t off = 0;
    while (ok && off < bytes) {
        const size_t chunk = (size_t) std::min<uint64_t>(bytes - off, 64ull << 20);
        const ssize_t put = write(fd, src + off, chunk);
        if (put <= 0) { ok = false; break; }
        off += (uint64_t) put;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    if (ok) rename(tmp.c_str(), path);
    else unlink(tmp.c_str());
}

bool Engine::Impl::init_draft_q4_head(std::string& err) {
    if (!draft_q4_head_on()) return true;
    // (moex: Mistral 5's built-in MTP drafts through lm_head_draft as Ling-3's does - the verify keeps the BF16 head: the
    // outputs are the same, only the drafts' cost changes)
    if (!((hp.v41 && dsp) || (hp.arch == Arch::ernie && dsp) || ((hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5) && mtp_on)))
        return true;
    size_t shd = 0;
    const strata::TensorInfo* ti = gm->find("output.weight", &shd);
    if (!ti || ti->shape.size() < 2 || (int64_t) ti->shape[0] != hp.n_embd || (int64_t) ti->shape[1] != hp.n_vocab)
        return fail(err, "STRATA_DSV41_DRAFT_Q4_HEAD: output.weight not found or unexpected shape");
    const auto* tr = ggml_get_type_traits((ggml_type) ti->type);
    if (ti->type != GGML_TYPE_F32 && (!tr || !tr->to_float))
        return fail(err, "STRATA_DSV41_DRAFT_Q4_HEAD: cannot dequantize output.weight");
    const int64_t n = hp.n_embd, V = hp.n_vocab;
    const size_t src_row = ggml_row_size((ggml_type) ti->type, n);
    const size_t q4_row = ggml_row_size(GGML_TYPE_Q4_0, n);
    const uint8_t* src_base = gm->shard(shd).tensor_data(*ti);

    const auto t0 = clk::now();
    ggml_quantize_init(GGML_TYPE_Q4_0);
    std::vector<uint8_t> q4((size_t) V * q4_row);
    {
        constexpr int64_t kChunk = 256;
        const int64_t nchunks = (V + kChunk - 1) / kChunk;
        std::atomic<int64_t> next{0};
        const int nthr = std::min<int>(16, std::max<int>(1, (int) std::thread::hardware_concurrency() / 2));
        std::vector<std::thread> th;
        for (int w = 0; w < nthr; ++w)
            th.emplace_back([&] {
                std::vector<float> fbuf((size_t) (kChunk * n));
                for (int64_t ci; (ci = next.fetch_add(1)) < nchunks;) {
                    const int64_t r0 = ci * kChunk;
                    const int64_t nr = std::min(kChunk, V - r0);
                    if (ti->type == GGML_TYPE_F32)
                        std::memcpy(fbuf.data(), src_base + (size_t) r0 * src_row, (size_t) (nr * n) * sizeof(float));
                    else
                        tr->to_float(src_base + (size_t) r0 * src_row, fbuf.data(), nr * n);
                    ggml_quantize_chunk(GGML_TYPE_Q4_0, fbuf.data(), q4.data() + (size_t) r0 * q4_row, 0, nr, n, nullptr);
                }
            });
        for (auto& t : th) t.join();
    }
    // Drop this process's page-table mappings for the BF16 output.weight slice now that Q4_0 weights are built
    {
        const uintptr_t p0 = (reinterpret_cast<uintptr_t>(src_base) + 4095u) & ~(uintptr_t) 4095u;
        const uintptr_t p1 = (reinterpret_cast<uintptr_t>(src_base) + (size_t) V * src_row) & ~(uintptr_t) 4095u;
        if (p1 > p0) madvise(reinterpret_cast<void*>(p0), (size_t) (p1 - p0), MADV_DONTNEED);
    }
    // ERNIE-5.5: the slice's page cache too (the trunk's RAM); V4.1 and Ling-3 keep it cached, as before - their next start
    // reads it from memory
    if (hp.arch == Arch::ernie || (hp.arch == Arch::mistral5 && rio)) {
        const strata::GgufFile& sf = gm->shard(shd);
        if (const int fd = open(sf.path().c_str(), O_RDONLY); fd >= 0) {
            posix_fadvise(fd, (off_t) (sf.data_start() + ti->offset), (off_t) ((size_t) V * src_row), POSIX_FADV_DONTNEED);
            close(fd);
        }
    }

    static const bool draft_unsplit = [] {
        const char* e = ssd_policy::ssd_env("DRAFT_HEAD_UNSPLIT");
        return e && e[0] == '1';
    }();
    if (!draft_unsplit && head_lo > 0 && stages.size() == 2) {
        // moex (STRATA_DSV41_DRAFT_HEAD_SPLIT=P, P% of the rows on the first GPU; unset: the verify head's split): each row's
        // logit is its own dot product, so any split gives the same logits
        int64_t V0 = head_lo;
        if (const char* ds = ssd_policy::ssd_env("DRAFT_HEAD_SPLIT"); ds && *ds) {
            const int64_t pct = std::clamp<int64_t>(std::atoll(ds), 1, 99);
            V0 = std::clamp<int64_t>((V * pct / 100) & ~int64_t(63), 64, V - 64);
        }
        const int64_t V1 = V - V0;
        const size_t b0 = (size_t) V0 * q4_row, b1 = (size_t) V1 * q4_row;
        Stage& g0 = *stages[0];
        Stage& g1 = *stages[1];
        set_dev(g0.dev);
        if (cudaMalloc(&draft_q4_lo_buf, b0) != cudaSuccess ||
            cudaMemcpy(draft_q4_lo_buf, q4.data(), b0, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return fail(err, "STRATA_DSV41_DRAFT_Q4_HEAD: upload lo split on GPU " + std::to_string(g0.dev));
        }
        if (!g0.hs_xq && !(g0.hs_xq = g0.dalloc<uint8_t>(kn::native_q8_1_bytes((int) (kTmax * n)), err))) return false;
        draft_q4_lo.d = draft_q4_lo_buf;
        draft_q4_lo.type = GGML_TYPE_Q4_0;
        draft_q4_lo.ne[0] = n;
        draft_q4_lo.ne[1] = V0;
        draft_q4_lo.bytes = b0;
        set_dev(g1.dev);
        if (cudaMalloc(&draft_q4_hi_buf, b1) != cudaSuccess ||
            cudaMemcpy(draft_q4_hi_buf, q4.data() + b0, b1, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return fail(err, "STRATA_DSV41_DRAFT_Q4_HEAD: upload hi split on GPU " + std::to_string(g1.dev));
        }
        draft_q4_hi.d = draft_q4_hi_buf;
        draft_q4_hi.type = GGML_TYPE_Q4_0;
        draft_q4_hi.ne[0] = n;
        draft_q4_hi.ne[1] = V1;
        draft_q4_hi.bytes = b1;
        // (its logits' buffers where the verify head's are too small: Stage::lm_head_draft)
        if (V0 > head_lo) {
            set_dev(g0.dev);
            if (!(draft_lo_dev = g0.dalloc<float>((size_t) kTmax * V0, err))) return false;
            if (cudaHostAlloc((void**) &draft_lo_h, (size_t) kTmax * V0 * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) !=
                    cudaSuccess ||
                cudaHostGetDevicePointer((void**) &draft_lo_d, draft_lo_h, 0) != cudaSuccess) {
                cudaGetLastError();
                return fail(err, "STRATA_DSV41_DRAFT_HEAD_SPLIT: the draft head's mapped block");
            }
        }
        if (V1 > V - head_lo) {
            set_dev(g1.dev);
            if (!(draft_hi_dev = g1.dalloc<float>((size_t) kTmax * V1, err))) return false;
        }
        reset_dev_cache();
        if (opt.verbose)
            fprintf(stderr, "strata-x: Q4_0 draft LM head (STRATA_DSV41_DRAFT_Q4_HEAD=1): %.0f MiB GPU %d + %.0f MiB GPU %d in %.2f s "
                            "(rows 0-%lld on GPU %d%s)\n",
                    b0 / 1048576.0, g0.dev, b1 / 1048576.0, g1.dev, ms_since(t0) / 1000.0, (long long) V0 - 1, g0.dev,
                    V0 != head_lo ? ", STRATA_DSV41_DRAFT_HEAD_SPLIT" : ": the verify head's split");
    } else {
        Stage& lg = last_stage();
        const size_t b = (size_t) V * q4_row;
        set_dev(lg.dev);
        if (cudaMalloc(&draft_q4_hi_buf, b) != cudaSuccess ||
            cudaMemcpy(draft_q4_hi_buf, q4.data(), b, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return fail(err, "STRATA_DSV41_DRAFT_Q4_HEAD: upload on GPU " + std::to_string(lg.dev));
        }
        draft_q4_hi.d = draft_q4_hi_buf;
        draft_q4_hi.type = GGML_TYPE_Q4_0;
        draft_q4_hi.ne[0] = n;
        draft_q4_hi.ne[1] = V;
        draft_q4_hi.bytes = b;
        if (opt.verbose)
            fprintf(stderr, "strata-x: Q4_0 draft LM head (STRATA_DSV41_DRAFT_Q4_HEAD=1): %.0f MiB on GPU %d in %.2f s\n",
                    b / 1048576.0, lg.dev, ms_since(t0) / 1000.0);
    }
    reset_dev_cache();
    draft_q4_on = true;
    return true;
}

bool Engine::Impl::init_arena_mapped(std::string& err) {
    const char* e = std::getenv("STRATA_DSV41_ARENA_MAPPED");
    if (!e || e[0] != '1') return true;
    if (!dsp && !dmtp) return true;
    const size_t bx = (size_t) kTmax * (size_t) hp.n_embd * sizeof(float);
    const size_t bi = (size_t) kTmax * (size_t) hp.n_used * sizeof(int32_t);
    const size_t bp = (size_t) kTmax * (size_t) hp.n_used * (size_t) hp.n_embd * sizeof(float);
    auto mk = [&](size_t bytes, void** hp_, void** dp_) {
        if (cudaHostAlloc(hp_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(dp_, *hp_, 0) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        std::memset(*hp_, 0, bytes);
        return true;
    };
    if (!mk(bx, (void**) &am_x_h, (void**) &am_x_d) ||
        !mk(bi, (void**) &am_ids_h, (void**) &am_ids_d) ||
        !mk(bp, (void**) &am_parts_h, (void**) &am_parts_d))
        return fail(err, "STRATA_DSV41_ARENA_MAPPED: mapped host allocation failed");
    am_mapped = true;
    if (opt.verbose) fprintf(stderr, "strata-x: copy-engine-free mapped drafter arena MoE (STRATA_DSV41_ARENA_MAPPED=1)\n");
    return true;
}

/// DeepSeek-V4.1's DSpark drafter (model.py DSparkBlock, forward_embed / forward_head): three ratio-0 blocks with the trunk's
/// geometry but 128 routed experts top-3 each, written into the deepseek41 GGUF as dspark.blk.J.* (their dense weights, on the
/// last GPU with the head) and the pack's experts/M<J>.bin records (into a pinned RAM arena, run by the CPU pool); the block
/// projection of the trunk's features (main_proj, main_norm), the last block's norm, the Markov head (its embed and head as
/// F32 copies) and the confidence head.  The blocks join the layer table at L[n_load ..] as V4's drafter's do (dspark.cpp:
/// the capture, the inject and the draft step are shared; their V4.1 turns are in there).
bool Engine::Impl::load_dspark_v41(std::string& err) {
    // moex: from the model's own GGUF (--draft-dspark builtin) or from another deepseek41 GGUF that holds the drafter
    // (--draft-dspark FILE, e.g. our dense file dsv41-1017-dense-q8_0-dsp-eg.gguf): a GGUF set as the model (gguf_convert.py's,
    // unsloth's) has no dspark.* tensors - llama.cpp's converter leaves the drafter out - while it keeps the release's FP8
    // dense weights (STRATA_DSV41_DENSE_FP8), which our dense file has as Q8_0.  The experts stay the pack's M<j>.bin either way
    const bool builtin = opt.dspark == "builtin";
    std::unique_ptr<strata::GgufModel> own;
    if (!builtin) {
        try {
            own = std::make_unique<strata::GgufModel>(strata::GgufModel::open(opt.dspark));
        } catch (const std::exception& e) {
            return fail(err, std::string("the DSpark drafter: ") + e.what());
        }
        const strata::MetaValue* a = own->meta().get("general.architecture");
        if (!a || a->s != "deepseek41") return fail(err, "the DSpark drafter: " + opt.dspark + " is not a deepseek41 GGUF");
    }
    const strata::GgufModel& dg = builtin ? *gm : *own;
    const strata::GgufFile& mt = dg.meta();
    const std::string q = "deepseek41.dspark.";
    auto num = [&](const char* k, int64_t& v) -> bool {
        const strata::MetaValue* x = mt.get(q + k);
        if (!x) return fail(err, "missing " + q + k + " (a GGUF written without the drafter)");
        v = (int64_t) x->num();
        return true;
    };
    auto arr = [&](const char* k, const strata::MetaValue*& v) -> bool {
        v = mt.get(q + k);
        if (!v || v->type != strata::MetaType::ARRAY || v->items.size() != v->count) return fail(err, q + k + ": not a whole array");
        return true;
    };
    int64_t nb = 0, bs = 0, noise = 0, rank = 0, E = 0, k = 0;
    const strata::MetaValue *tl = nullptr, *rty = nullptr, *rst = nullptr, *rfl = nullptr;
    if (!num("block_count", nb) || !num("block_size", bs) || !num("noise_token_id", noise) || !num("markov_rank", rank) ||
        !num("expert_count", E) || !num("expert_used_count", k) || !arr("target_layers", tl) || !arr("expert_record.type", rty) ||
        !arr("expert_record.stride", rst) || !arr("expert_record.file", rfl))
        return false;
    if (nb < 1 || bs < 2 || bs > kTmax || E < 1 || E > hp.n_expert || k < 1 || k > hp.n_used || (int64_t) rty->items.size() < nb ||
        (int64_t) rst->items.size() < nb || (int64_t) rfl->items.size() < nb || noise < 0 || noise >= hp.n_vocab)
        return fail(err, "deepseek41.dspark.*: implausible settings");
    if (opt.pack.empty()) return fail(err, "deepseek41: the DSpark experts are in the pack directory (--pack DIR)");
    auto d = std::make_unique<Dspark>();
    d->v41 = true;
    d->has_conf = true;
    d->n = nb;
    d->block = (int) bs;
    d->base = n_load;
    d->mask = (int32_t) noise;
    d->rank = rank;
    Stage& lg = last_stage();
    const int di_last = (int) stages.size() - 1;
    for (const auto& it : tl->items) {
        const int64_t il = (int64_t) it.u;
        if (il < 0 || il > hp.n_layer) return fail(err, "the DSpark drafter: target layer " + std::to_string(il) + " out of range");
        if (il < hp.n_layer && ldev[(size_t) il] != di_last)
            return fail(err, "the DSpark drafter's target layer " + std::to_string(il) + " is not on the last GPU (--split)");
        if (eg_index(il) >= 0)   // the engine captures before a layer's engram write, the reference after it
            return fail(err, "the DSpark drafter: target layer " + std::to_string(il) + " is an engram layer");
        d->tl.push_back(il);
    }
    if (!builtin) {   // its dense tensors into one allocation on the last GPU as they are in the file - as load_dense puts the
                      // builtin ones there (Q8_0 projections, F32 norms and mixers; the BF16 router gets its F32 copy below)
        struct Item {
            const strata::TensorInfo* ti;
            size_t shard;
            uint64_t bytes, off;
        };
        std::vector<Item> items;
        uint64_t total = 0;
        for (size_t sh = 0; sh < dg.size(); ++sh)
            for (const auto& ti : dg.shard(sh).tensors()) {
                // (the Markov head goes from the file into its F32 copies below, not onto the GPU twice)
                if (ti.name.rfind("dspark.", 0) != 0 || ti.name.rfind("dspark.markov_", 0) == 0) continue;
                const uint64_t b = strata::tensor_payload_bytes(ti);
                if (!b || !dg.in_bounds(ti, sh)) return fail(err, "the DSpark drafter: tensor " + ti.name + " of unknown size");
                items.push_back({&ti, sh, b, total});
                total += (b + 255) & ~uint64_t(255);
            }
        if (items.empty()) return fail(err, "the DSpark drafter: no dspark.* tensors in " + opt.dspark);
        set_dev(lg.dev);
        if (cudaMalloc(&d->dense, total) != cudaSuccess)
            return fail(err, "the DSpark drafter: " + std::to_string(total >> 20) + " MiB of dense weights on GPU " + std::to_string(lg.dev));
        for (const auto& it : items) {
            uint8_t* dst = static_cast<uint8_t*>(d->dense) + it.off;
            if (cudaMemcpy(dst, dg.shard(it.shard).tensor_data(*it.ti), it.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the DSpark drafter: upload of " + it.ti->name);
            DT x;
            x.d = dst;
            x.type = (int) it.ti->type;
            for (size_t k = 0; k < it.ti->shape.size() && k < 4; ++k) x.ne[k] = (int64_t) it.ti->shape[k];
            x.bytes = it.bytes;
            d->t[it.ti->name] = x;
        }
        if (opt.verbose)
            fprintf(stderr, "strata-x: DSpark drafter (V4.1) from %s: %zu dense tensors, %.2f GiB on GPU %d\n", opt.dspark.c_str(),
                    items.size(), total / 1073741824.0, lg.dev);
    }
    const std::map<std::string, DT>& tm = builtin ? t : d->t;
    auto get = [&](const std::string& nm, DT& x) -> bool {
        auto f = tm.find(nm);
        if (f == tm.end()) return fail(err, "missing tensor " + nm);
        x = f->second;
        return true;
    };
    const int64_t n = hp.n_embd, V = hp.n_vocab;
    if (!get("dspark.main_proj.weight", d->fc) || !get("dspark.main_norm.weight", d->enc_norm) ||
        !get("dspark.output_norm.weight", d->out_norm) || !get("dspark.confidence.weight", d->conf))
        return false;
    if (d->fc.n_in() != (int64_t) d->tl.size() * n || d->fc.n_out() != n || !kn::native_mmvq_supported(d->fc.type))
        return fail(err, "dspark.main_proj: not [n_target * n_embd, n_embd] of a GPU type");
    if (d->enc_norm.type != 0 || d->out_norm.type != 0 || d->conf.type != 0 || d->conf.n_in() != n + rank)
        return fail(err, "dspark.main_norm / output_norm / confidence: F32 of the expected sizes");
    // the Markov head (BF16 [rank, n_vocab] each), F32 copies on the last GPU; opt-in:
    // - STRATA_DSV41_DSPARK_BF16_MARKOV=1: both as the BF16 they are.
    // - STRATA_DSV41_DSPARK_W1_HOST=1: markov_embed (w1) in mapped pinned RAM - a draft step reads one row of it a draft. The
    //   same drafts; the VRAM it leaves goes to the slot planner, so with a route bias the target's routing can differ too.
    // - STRATA_DSV41_DSPARK_Q4_MARKOV=1: markov_head (w2) as Q4_0, w1 in BF16: other drafts (the target verifies each).
    const bool bf16_markov = std::getenv("STRATA_DSV41_DSPARK_BF16_MARKOV") && std::getenv("STRATA_DSV41_DSPARK_BF16_MARKOV")[0] == '1';
    const bool q4_markov = std::getenv("STRATA_DSV41_DSPARK_Q4_MARKOV") && std::getenv("STRATA_DSV41_DSPARK_Q4_MARKOV")[0] == '1' &&
                           (rank & 31) == 0 && rank <= 512;
    const bool w1_host_on = std::getenv("STRATA_DSV41_DSPARK_W1_HOST") && std::getenv("STRATA_DSV41_DSPARK_W1_HOST")[0] == '1';
    const bool w1_is_bf16 = bf16_markov || q4_markov;
    for (int which = 0; which < 2; ++which) {
        const char* nm = which == 0 ? "dspark.markov_embed.weight" : "dspark.markov_head.weight";
        size_t shd = 0;
        const strata::TensorInfo* ti = dg.find(nm, &shd);
        if (!ti || ti->type != GGML_TYPE_BF16 || ti->shape.size() < 2 || (int64_t) ti->shape[0] != rank || (int64_t) ti->shape[1] != V)
            return fail(err, std::string(nm) + ": not BF16 [rank, n_vocab]");
        set_dev(lg.dev);
        const size_t cnt = (size_t) (rank * V);
        if (which == 0) {
            if (w1_host_on) {
                const size_t bytes = w1_is_bf16 ? cnt * sizeof(uint16_t) : cnt * sizeof(float);
                void* hp_ = nullptr;
                void* dp_ = nullptr;
                if (cudaHostAlloc(&hp_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    cudaHostGetDevicePointer(&dp_, hp_, 0) == cudaSuccess) {
                    d->w1_host = hp_;
                    if (w1_is_bf16) {
                        std::memcpy(hp_, dg.shard(shd).tensor_data(*ti), bytes);
                        d->w1_bf16 = static_cast<uint16_t*>(dp_);
                    } else {
                        bf16_to_f32(reinterpret_cast<const uint16_t*>(dg.shard(shd).tensor_data(*ti)), static_cast<float*>(hp_), cnt);
                        d->w1 = static_cast<float*>(dp_);
                    }
                    continue;
                }
                cudaGetLastError();
                if (hp_) cudaFreeHost(hp_);
            }
            if (w1_is_bf16) {
                uint16_t* dv = lg.dalloc<uint16_t>(cnt, err);
                if (!dv || cudaMemcpy(dv, dg.shard(shd).tensor_data(*ti), cnt * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess)
                    return fail(err, "the DSpark drafter: the Markov embed's BF16 copy");
                d->w1_bf16 = dv;
            } else {
                std::vector<float> h(cnt);
                bf16_to_f32(reinterpret_cast<const uint16_t*>(dg.shard(shd).tensor_data(*ti)), h.data(), h.size());
                float* dv = lg.dalloc<float>(h.size(), err);
                if (!dv || cudaMemcpy(dv, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                    return fail(err, "the DSpark drafter: the Markov embed's F32 copy");
                d->w1 = dv;
            }
        } else if (q4_markov) {
            const int nb_r = (int) (rank / 32);
            const size_t qbytes = (size_t) V * (size_t) nb_r * 18;
            // (ggml's quantize_row_q4_0_ref, llama.cpp's ggml-quants.c, MIT: THIRD_PARTY_NOTICES.md - the scale from the value
            // of the largest magnitude, x / scale + 8.5 cut to 0 .. 15)
            std::vector<uint8_t> qh(qbytes);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(dg.shard(shd).tensor_data(*ti));
            for (int64_t v = 0; v < V; ++v) {
                const uint16_t* row = src + v * rank;
                for (int bi = 0; bi < nb_r; ++bi) {
                    float vals[32];
                    float amax = 0.0f, maxv = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        uint32_t u = (uint32_t) row[bi * 32 + j] << 16;
                        float f;
                        std::memcpy(&f, &u, 4);
                        vals[j] = f;
                        const float af = std::fabs(f);
                        if (af > amax) { amax = af; maxv = f; }
                    }
                    const float sc = maxv / -8.0f;
                    const float id = sc != 0.0f ? 1.0f / sc : 0.0f;
                    const uint16_t d16 = __half_as_ushort(__float2half_rn(sc));
                    uint8_t* blk = qh.data() + ((size_t) v * (size_t) nb_r + (size_t) bi) * 18;
                    blk[0] = (uint8_t) (d16 & 0xFFu);
                    blk[1] = (uint8_t) (d16 >> 8);
                    for (int j = 0; j < 16; ++j) {
                        const int q0 = std::clamp((int) std::trunc(vals[j] * id + 8.5f), 0, 15);
                        const int q1 = std::clamp((int) std::trunc(vals[16 + j] * id + 8.5f), 0, 15);
                        blk[2 + j] = (uint8_t) (q0 | (q1 << 4));
                    }
                }
            }
            uint8_t* dv = lg.dalloc<uint8_t>(qbytes, err);
            if (!dv || cudaMemcpy(dv, qh.data(), qbytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the DSpark drafter: the Markov head's Q4_0 copy");
            d->w2_q4 = dv;
        } else if (bf16_markov) {
            uint16_t* dv = lg.dalloc<uint16_t>(cnt, err);
            if (!dv || cudaMemcpy(dv, dg.shard(shd).tensor_data(*ti), cnt * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the DSpark drafter: the Markov head's BF16 copy");
            d->w2_bf16 = dv;
        } else {
            std::vector<float> h(cnt);
            bf16_to_f32(reinterpret_cast<const uint16_t*>(dg.shard(shd).tensor_data(*ti)), h.data(), h.size());
            float* dv = lg.dalloc<float>(h.size(), err);
            if (!dv || cudaMemcpy(dv, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the DSpark drafter: the Markov head's F32 copy");
            d->w2 = dv;
        }
    }
    // its blocks, appended to the layer table (ratio 0, on the last GPU): the trunk's names under dspark.blk.J
    const int64_t base = d->base;
    L.resize((size_t) (base + nb));
    ldev.resize((size_t) (base + nb), di_last);
    hp.cratio.resize((size_t) (base + nb), 0);
    hp.head_kv.resize((size_t) (base + nb), 1);
    hp.kv_src.resize((size_t) (base + nb), -1);
    hp.idx_src.resize((size_t) (base + nb), -1);
    const float clamp = hp.clamp_exp.empty() ? 0.0f : hp.clamp_exp.back();
    hp.clamp_exp.resize((size_t) (base + nb), clamp);
    hp.clamp_sh.resize((size_t) (base + nb), hp.clamp_sh.empty() ? clamp : hp.clamp_sh.back());
    hp.l_expert.resize((size_t) (base + nb), 0);
    hp.l_used.resize((size_t) (base + nb), 0);
    int rq_gu = -1, rq_d = -1;
    std::string rq_err;
    const bool requant = parse_draft_exps_qtype(rq_gu, rq_d, rq_err);
    if (!rq_err.empty()) return fail(err, "the DSpark drafter: " + rq_err);
    std::vector<kc::NativeFmt> src_fmts((size_t) nb);
    uint64_t blob = 0;
    for (int64_t j = 0; j < nb; ++j) {
        const int64_t il = base + j;
        hp.l_expert[(size_t) il] = (int) E;
        hp.l_used[(size_t) il] = (int) k;
        Layer& l = L[(size_t) il];
        auto nm = [&](const char* sfx) { return "dspark.blk." + std::to_string(j) + "." + sfx; };
        bool ok = get(nm("attn_norm.weight"), l.attn_norm) && get(nm("ffn_norm.weight"), l.ffn_norm) &&
                  get(nm("hc_attn_fn.weight"), l.hc_attn_fn) && get(nm("hc_attn_base.weight"), l.hc_attn_base) &&
                  get(nm("hc_attn_scale.weight"), l.hc_attn_scale) && get(nm("hc_ffn_fn.weight"), l.hc_ffn_fn) &&
                  get(nm("hc_ffn_base.weight"), l.hc_ffn_base) && get(nm("hc_ffn_scale.weight"), l.hc_ffn_scale) &&
                  get(nm("attn_q_a.weight"), l.q_a) && get(nm("attn_q_a_norm.weight"), l.q_a_norm) && get(nm("attn_q_b.weight"), l.q_b) &&
                  get(nm("attn_kv.weight"), l.wkv) && get(nm("attn_kv_a_norm.weight"), l.kv_a_norm) &&
                  get(nm("attn_sinks.weight"), l.sinks) && get(nm("attn_output_a.weight"), l.wo_a) &&
                  get(nm("attn_output_b.weight"), l.wo_b) && get(nm("ffn_gate_inp.weight"), l.gate_inp) &&
                  get(nm("exp_probs_b.bias"), l.probs_b) && get(nm("ffn_gate_shexp.weight"), l.sh_gate) &&
                  get(nm("ffn_up_shexp.weight"), l.sh_up) && get(nm("ffn_down_shexp.weight"), l.sh_down);
        if (!ok) return false;
        for (const DT* x : {&l.q_a, &l.q_b, &l.wkv, &l.wo_a, &l.wo_b, &l.sh_gate, &l.sh_up, &l.sh_down})
            if (!kn::native_mmvq_supported(x->type)) return fail(err, "the DSpark drafter: a block projection of a type with no GPU kernel");
        if (l.hc_attn_fn.type != 0 || l.hc_ffn_fn.type != 0 || l.sinks.type != 0 || l.probs_b.type != 0 || l.probs_b.n_in() != E)
            return fail(err, "the DSpark drafter: its mixers, sinks and bias must be F32 (the bias of its " + std::to_string(E) + " experts)");
        if (l.gate_inp.ne[0] != n || l.gate_inp.n_out() != E) return fail(err, nm("ffn_gate_inp.weight") + ": shape");
        if (l.gate_inp.type == GGML_TYPE_BF16) {   // the router as an exact F32 copy, as the trunk's
            size_t shd = 0;
            const strata::TensorInfo* ti = dg.find(nm("ffn_gate_inp.weight"), &shd);
            std::vector<float> w((size_t) (n * E));
            bf16_to_f32(reinterpret_cast<const uint16_t*>(dg.shard(shd).tensor_data(*ti)), w.data(), w.size());
            set_dev(lg.dev);
            float* dw = lg.dalloc<float>(w.size(), err);
            if (!dw || cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(err, "the DSpark drafter: the router's F32 copy");
            l.gate_inp.d = dw;
            l.gate_inp.type = 0;
        } else if (l.gate_inp.type != 0) {
            return fail(err, nm("ffn_gate_inp.weight") + ": neither BF16 nor F32");
        }
        const int rt = (int) rty->items[(size_t) j].u;
        if (!kc::native_fmt(rt, rt, n, hp.n_ff_exp, src_fmts[(size_t) j], err))
            return fail(err, "the DSpark drafter's experts: " + err);
        if (rst->items[(size_t) j].u < src_fmts[(size_t) j].bytes)
            return fail(err, "the DSpark drafter: a record stride below its blob");
        const int gt = requant ? rq_gu : rt, dt = requant ? rq_d : rt;
        if (!kc::native_fmt(gt, dt, n, hp.n_ff_exp, l.fmt, err))
            return fail(err, "the DSpark drafter's experts (requant): " + err);
        l.fmt.swiglu_limit = hp.clamp_exp[(size_t) il];
        blob = std::max<uint64_t>(blob, (l.fmt.bytes + 4095) & ~(uint64_t) 4095);
        l.raw_rows = dsv4_raw_rows();   // its K = V ring: the trunk's raw-ring geometry
        set_dev(lg.dev);
        if (!(l.raw = lg.dalloc<uint16_t>((size_t) (l.raw_rows * hp.hd_k), err))) return false;
    }
    // the routed experts: [gate | up | down] records from the pack into a pinned arena, read (and optionally requantized) by threads
    d->blob = blob;
    const uint64_t arena_bytes = (uint64_t) nb * E * blob;
    d->arena = std::make_unique<strata::core::PinnedArena>(arena_bytes);
    if (!d->arena->valid()) return fail(err, "the DSpark drafter: " + std::to_string(arena_bytes >> 20) + " MiB of RAM for its experts");
    {
        const auto t0 = clk::now();
        // Source identity hash over source record files (name, stride, file size, first/middle/last 4 KiB) to detect a changed pack
        uint64_t src_hash = 14695981039346656037ull;
        src_hash = fnv1a_bytes(src_hash, "dspark_v41_v2", 13);
        if (requant) {
            uint8_t buf[4096];
            for (int64_t j = 0; j < nb; ++j) {
                const std::string& rel = rfl->items[(size_t) j].s;
                const std::string path = opt.pack + "/" + rel;
                src_hash = fnv1a_bytes(src_hash, rel.data(), rel.size());
                const uint64_t st_u = rst->items[(size_t) j].u;
                src_hash = fnv1a_bytes(src_hash, &st_u, sizeof(st_u));
                const int fd = open(path.c_str(), O_RDONLY);
                if (fd >= 0) {
                    struct stat sb {};
                    if (fstat(fd, &sb) == 0) {
                        const uint64_t fsz = (uint64_t) sb.st_size;
                        src_hash = fnv1a_bytes(src_hash, &fsz, sizeof(fsz));
                        const ssize_t g0 = pread(fd, buf, sizeof(buf), 0);
                        if (g0 > 0) src_hash = fnv1a_bytes(src_hash, buf, (size_t) g0);
                        if (fsz > 2 * sizeof(buf)) {
                            const ssize_t gm = pread(fd, buf, sizeof(buf), (off_t) (fsz / 2));
                            if (gm > 0) src_hash = fnv1a_bytes(src_hash, buf, (size_t) gm);
                        }
                        if (fsz > sizeof(buf)) {
                            const ssize_t g1 = pread(fd, buf, sizeof(buf), (off_t) (fsz - sizeof(buf)));
                            if (g1 > 0) src_hash = fnv1a_bytes(src_hash, buf, (size_t) g1);
                        }
                    }
                    close(fd);
                }
            }
        }
        const char* cache_path = requant ? std::getenv("STRATA_DSV41_DRAFT_EXPS_CACHE") : nullptr;
        const bool from_cache = requant && load_draft_exps_cache(cache_path, src_hash, nb, E, n, hp.n_ff_exp, rq_gu, rq_d, blob,
                                                                 d->arena->data(), arena_bytes);
        if (!from_cache) {
            std::vector<int> fds((size_t) nb, -1);
            for (int64_t j = 0; j < nb; ++j) {
                const std::string path = opt.pack + "/" + rfl->items[(size_t) j].s;
                fds[(size_t) j] = open(path.c_str(), O_RDONLY);
                if (fds[(size_t) j] < 0) return fail(err, "cannot open " + path);
                struct stat sb {};   // exactly E records of the GGUF's stride, as the trunk's (load_experts_records)
                if (fstat(fds[(size_t) j], &sb) != 0 || (uint64_t) sb.st_size != (uint64_t) E * rst->items[(size_t) j].u) {
                    for (int64_t i = 0; i <= j; ++i) close(fds[(size_t) i]);
                    return fail(err, "the DSpark drafter: " + path + " is not " + std::to_string(E) + " records of " +
                                         std::to_string((unsigned long long) rst->items[(size_t) j].u) + " bytes");
                }
            }
            std::vector<std::thread> th;
            std::atomic<int64_t> next{0};
            std::atomic<bool> bad{false};
            const int nthr = requant ? std::min<int>(16, std::max<int>(1, (int) std::thread::hardware_concurrency() / 2)) : 8;
            for (int w = 0; w < nthr; ++w)
                th.emplace_back([&] {
                    std::vector<uint8_t> raw_buf;
                    for (int64_t key; !bad && (key = next.fetch_add(1)) < nb * E;) {
                        const int64_t j = key / E, e = key % E;
                        const Layer& l = L[(size_t) (base + j)];
                        const kc::NativeFmt& sf = src_fmts[(size_t) j];
                        const uint64_t stride = rst->items[(size_t) j].u;
                        uint8_t* dst = d->arena->data() + (uint64_t) key * blob;
                        if (requant) {
                            if (raw_buf.size() < sf.bytes) raw_buf.resize(sf.bytes);
                            if (pread(fds[(size_t) j], raw_buf.data(), sf.bytes, (off_t) ((uint64_t) e * stride)) != (ssize_t) sf.bytes) {
                                bad = true;
                                return;
                            }
                            if (!requant_expert_part(sf.gu_type, raw_buf.data(), rq_gu, dst, hp.n_ff_exp, n) ||
                                !requant_expert_part(sf.gu_type, raw_buf.data() + sf.up_off, rq_gu, dst + l.fmt.up_off, hp.n_ff_exp, n) ||
                                !requant_expert_part(sf.d_type, raw_buf.data() + sf.down_off, rq_d, dst + l.fmt.down_off, n, hp.n_ff_exp)) {
                                bad = true;
                                return;
                            }
                        } else {
                            if (pread(fds[(size_t) j], dst, l.fmt.bytes, (off_t) ((uint64_t) e * stride)) != (ssize_t) l.fmt.bytes)
                                bad = true;
                        }
                    }
                });
            for (auto& x : th) x.join();
            for (int fd : fds) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   // the pinned copies serve now
                close(fd);
            }
            if (bad) return fail(err, "the DSpark drafter: a short read or requant failure on its expert records");
            if (requant && cache_path && *cache_path)
                save_draft_exps_cache(cache_path, src_hash, nb, E, n, hp.n_ff_exp, rq_gu, rq_d, blob, d->arena->data(), arena_bytes);
        }
        if (opt.verbose) {
            const char* qenv = std::getenv("STRATA_DSV41_DRAFT_EXPS_QTYPE");
            fprintf(stderr, "strata-x: DSpark drafter (V4.1): %lld blocks of %lld experts top-%lld (%.2f GiB pinned%s%s, read in %.1f s), "
                            "block size %d, noise token %d, targets",
                    (long long) nb, (long long) E, (long long) k, arena_bytes / 1073741824.0,
                    (requant && qenv) ? (std::string(" ") + qenv).c_str() : "",
                    from_cache ? " from cache" : "",
                    ms_since(t0) / 1000.0, d->block, d->mask);
        }
        if (opt.verbose) {
            for (int64_t il : d->tl) fprintf(stderr, " %lld", (long long) il);
            fprintf(stderr, "%s\n", bf16_markov ? " (BF16 Markov head)" : "");
        }
    }
    // opt-in STRATA_DSV41_DSPARK_VRAM_MIB=N: N MiB of the last GPU for the drafter's most routed experts (Dspark::Vram), taken
    // here, before the trunk's expert slots are sized from what is left
    // (only the drafter's captured graphs run them - STRATA_DSV41_DSPARK_GRAPH=1: without it nothing is taken)
    const bool dsp_graphs = dsv41_dspark_graph_env() && graphs_on;   // (dspark_draft's own test, as far as the load can tell)
    if (const char* ev = std::getenv("STRATA_DSV41_DSPARK_VRAM_MIB"); ev && std::atoi(ev) > 0 && !dsp_graphs) {
        fprintf(stderr, "strata-x: STRATA_DSV41_DSPARK_VRAM_MIB: not used (it needs the drafter's graphs: STRATA_DSV41_DSPARK_GRAPH=1, "
                        "and the decode graphs on)\n");
    } else if (ev && std::atoi(ev) > 0) {
        const kc::NativeFmt& f0 = L[(size_t) base].fmt;
        bool same = true;
        for (int64_t j = 1; j < nb; ++j)
            same = same && L[(size_t) (base + j)].fmt.gu_type == f0.gu_type && L[(size_t) (base + j)].fmt.d_type == f0.d_type;
        const int64_t want = std::min<int64_t>(nb * E, ((int64_t) std::atoi(ev) << 20) / (int64_t) blob);
        if (want > 0 && same && !f0.mixed_gu() && kn::native_mmvq_grouped_supported(f0.gu_type, (int) n) &&
            kn::native_mmvq_grouped_supported(f0.d_type, (int) hp.n_ff_exp)) {
            Dspark::Vram& v = d->vram;
            set_dev(lg.dev);
            if (!(v.base = lg.dalloc<uint8_t>((size_t) want * blob, err)) || !(v.d_res = lg.dalloc<int32_t>((size_t) (nb * E), err))) {
                // (an opt-in that does not fit: said, and the drafter runs as without it - dspark_draft's dv_on needs v.base)
                if (v.base) lg.dfree(v.base);
                v = Dspark::Vram{};
                cudaGetLastError();
                fprintf(stderr, "strata-x: STRATA_DSV41_DSPARK_VRAM_MIB: not used (%lld MiB do not fit on GPU %d: %s)\n",
                        (long long) ((want * (int64_t) blob) >> 20), lg.dev, err.c_str());
                err.clear();
            } else {
                v.slots = (int) want;
                v.res.assign((size_t) (nb * E), -1);
                v.owner.assign((size_t) want, -1);
                v.heat.assign((size_t) (nb * E), 0.0f);
                if (cudaMemcpy(v.d_res, v.res.data(), v.res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
                    return fail(err, "the DSpark drafter: its residency table's upload");
                dspark_vram_profile_load(*d);
                if (opt.verbose)
                    fprintf(stderr, "strata-x: DSpark drafter (V4.1): %lld slots (%.0f MiB) on GPU %d for its most routed experts "
                                    "(STRATA_DSV41_DSPARK_VRAM_MIB)\n",
                            (long long) want, (double) (want * (int64_t) blob) / 1048576.0, lg.dev);
            }
        } else {
            fprintf(stderr, "strata-x: STRATA_DSV41_DSPARK_VRAM_MIB: not used (under one expert's size, mixed expert types, or no "
                            "grouped GPU kernel for the drafter's expert type)\n");
        }
    }
    // the last stage's buffers: the features of up to max(kTmax, the window) rows; the confidence head's rows
    lg.dsp_rows = (int) std::max<int64_t>(kTmax, hp.n_swa);
    const int64_t ntg = (int64_t) d->tl.size();
    set_dev(lg.dev);
    if (!(lg.dsp_feat = lg.dalloc<float>((size_t) (lg.dsp_rows * ntg * n), err)) ||
        !(lg.dsp_tmp = lg.dalloc<float>((size_t) (lg.dsp_rows * n), err)) || !(lg.dsp_g = lg.dalloc<float>((size_t) (lg.dsp_rows * n), err)) ||
        !(lg.dsp_logits = lg.dalloc<float>((size_t) kTmax * V, err)) || !(lg.dsp_bias = lg.dalloc<float>((size_t) V, err)) ||
        !(lg.dsp_cin = lg.dalloc<float>((size_t) kTmax * (n + rank), err)) || !(lg.dsp_cout = lg.dalloc<float>((size_t) kTmax, err)) ||
        !(lg.dsp_dprev = lg.dalloc<int32_t>((size_t) kTmax + 1, err)) || !(lg.dsp_dprob = lg.dalloc<float>((size_t) kTmax, err)) ||
        !(lg.dsp_ap_scratch = lg.dalloc<uint8_t>(argmax_prob_scratch_bytes(1), err)))
        return false;
    const bool dsp_map = (std::getenv("STRATA_DSV41_ARENA_MAPPED") && std::getenv("STRATA_DSV41_ARENA_MAPPED")[0] == '1') ||
                         ssd_policy::ssd_env_flag("SPEC_OPT", false) ||
                         (std::getenv("STRATA_DSV41_DSPARK_GRAPH") && std::getenv("STRATA_DSV41_DSPARK_GRAPH")[0] == '1') ||
                         strata::core::spec_prob_env();
    if (dsp_map) {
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
            return fail(err, "the DSpark drafter: mapped I/O buffers failed");
    }
    reset_dev_cache();
    dsp = std::move(d);
    return true;
}

// ------------------------------------------------------------------ the engram

/// The engram's inputs: the hash tables from the GGUF's metadata (Hparams::eg_*, engram_tables.py's), the pack's table files
/// mapped read-only (rows of eg_dim FP8 bytes in L<il>.weight.bin, eg_dim / 32 E8M0 bytes in L<il>.scale.bin), q_weight *
/// k_weight on the layer's GPU, and the window buffer on the engram layers' stage.  Nothing without hp.engram, or for any family
/// but DeepSeek-V4.1 (the load stops when no loader took an Engram: engine.cpp).
bool Engine::Impl::load_engram(std::string& err) {
    if (!hp.engram || !hp.v41) return true;   // DeepSeek-V4.1's only (Hy4-flash's: load_engram_hy4, hy4.cpp)
    auto e = std::make_unique<Engram>();
    e->L = (int) hp.eg_layers.size();
    e->cols = (int) ((hp.eg_ngram - 1) * hp.eg_heads);
    e->dim = (int) hp.eg_dim;
    if (e->L < 1 || e->cols < 1 || e->dim % 32 || hp.eg_ngram > 16)
        return fail(err, "deepseek41.engram: implausible geometry");
    if ((int64_t) hp.eg_mul.size() != e->L * hp.eg_ngram || (int64_t) hp.eg_primes.size() != (int64_t) e->L * e->cols ||
        (int64_t) hp.eg_offsets.size() != (int64_t) e->L * e->cols || (int64_t) hp.eg_token_map.size() < hp.n_vocab)
        return fail(err, "deepseek41.engram: the hash tables' sizes do not match the geometry");
    for (int j = 0; j < e->L; ++j)   // every row a hash can produce lies inside its table (engram_hash.hpp's check)
        for (int c = 0; c < e->cols; ++c) {
            const int64_t pr = hp.eg_primes[(size_t) j * e->cols + c], of = hp.eg_offsets[(size_t) j * e->cols + c];
            if (pr <= 0 || of < 0 || of + pr > hp.eg_rows[(size_t) j]) return fail(err, "deepseek41.engram: a bucket range leaves its table");
        }
    // moex (the GGUF set, moex/tools/dsv41/gguf_convert.py): STRATA_DSV41_ENGRAM_GGUF=FILE - the tables from a GGUF file's
    // per_layer_token_embd.weight in place of the pack's weight and scale files: MXFP8 (ggml type 67, or 43 at 33 bytes a
    // block - unsloth's two ids; mainline ggml's 43 is F8_E4M3, one byte a value, which the size check below refuses), rows
    // of dim / 32 blocks of [e8m0, 32 x e4m3], the engram layers' tables one after another in their order.  The release's
    // codes and scales, so eg_rows writes the same bytes into the buffers.  Read through the mapping only: the O_DIRECT,
    // dedup and n-gram reader paths and the scales' pre-read are for the pack's files (off with this)
    std::string egs;
    if (const char* ev = std::getenv("STRATA_DSV41_ENGRAM_GGUF"); ev && *ev) {
        egs = ev;
    } else {   // (the model's own GGUF set holds the table: gguf_convert.py's, unsloth's)
        size_t sh = 0;
        if (gm->find("per_layer_token_embd.weight", &sh)) egs = gm->shard(sh).path();
    }
    const char* egg = egs.c_str();
    const bool from_gguf = !egs.empty();
    if (opt.pack.empty() && !from_gguf) return fail(err, "deepseek41: the engram tables are in the pack directory (--pack DIR)");
    auto map = [&](const std::string& rel, uint64_t want, const uint8_t*& base, size_t& len) -> bool {
        const std::string path = opt.pack + "/" + rel;
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return fail(err, "cannot open " + path + " (the engram tables must be in the pack)");
        struct stat sb {};
        if (fstat(fd, &sb) != 0 || (uint64_t) sb.st_size != want) {
            close(fd);
            return fail(err, path + ": " + std::to_string((uint64_t) sb.st_size) + " bytes, expected " + std::to_string(want));
        }
        void* p = mmap(nullptr, (size_t) sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return fail(err, "cannot map " + path);
        madvise(p, (size_t) sb.st_size, MADV_RANDOM);   // single rows: no read-ahead around them
        rec_maps.push_back({p, (size_t) sb.st_size});
        base = static_cast<const uint8_t*>(p);
        len = (size_t) sb.st_size;
        return true;
    };
    e->w.resize((size_t) e->L);
    e->s.resize((size_t) e->L);
    e->wlen.resize((size_t) e->L);
    e->slen.resize((size_t) e->L);
    e->wfd.assign((size_t) e->L, -1);
    e->sfd.assign((size_t) e->L, -1);
    // moex (the engram wait, DSV41_BACKLOG), opt-in: STRATA_DSV41_EG_DIRECT=1 reads a prompt chunk's rows with O_DIRECT by a
    // pool of threads (eg_rows); the mappings stay for the decode windows' few rows.  Off by default: on the cold 44K read
    // (2026-10-19) it took 594.9 s against the mapped reads' 430.9 s - the engram waits 253.0 s against 111.3 s, its 4 KB
    // requests queued behind the experts' - with the same first token
    static const bool eg_mmap = !(std::getenv("STRATA_DSV41_EG_DIRECT") && std::getenv("STRATA_DSV41_EG_DIRECT")[0] == '1');
    // a row read whole from one 4 KB page: only when a row and its scales divide the page (V4.1: 256 and 8 bytes)
    const bool pages_fit = 4096 % e->dim == 0 && 4096 % (e->dim / 32) == 0;
    auto direct = [&](const std::string& rel) {
        return eg_mmap || !pages_fit ? -1 : open((opt.pack + "/" + rel).c_str(), O_RDONLY | O_DIRECT);
    };
    // moex (DSV41_BACKLOG #59), opt-in: STRATA_DSV41_EG_READER=1 reads a prompt chunk's rows through Strata's n-gram reader
    // (Qwen's ngram/ple_reader) - each table's pages deduplicated and sorted, at most STRATA_DSV41_EG_INFLIGHT (64) of them in
    // flight a table (its O_DIRECT threads: STRATA_IO_THREADS, 16), and a row cache of STRATA_DSV41_EG_CACHE_MIB (1024, the
    // layers' rows and scales together).  The mapped tables stay for the decode windows' few rows, and take over when a
    // read fails.  Measured against the mapped reads before it is anyone's default (the O_DIRECT reads above, 32 in flight
    // and no cache, were slower)
    const char* rdv = std::getenv("STRATA_DSV41_EG_READER");
    const bool eg_reader = rdv && rdv[0] == '1';
    const char* ifv = std::getenv("STRATA_DSV41_EG_INFLIGHT");
    const char* cmv = std::getenv("STRATA_DSV41_EG_CACHE_MIB");
    const uint32_t rd_inflight = (uint32_t) std::clamp(ifv ? std::atoi(ifv) : 64, 1, 1024);
    const double rd_mib = cmv ? std::max(0.0, std::atof(cmv)) : 1024.0;
    const uint64_t rd_cache_rows = (uint64_t) (rd_mib * 1048576.0 / ((double) e->L * (e->dim + e->dim / 32)));
    e->qk.resize((size_t) e->L, nullptr);
    const int64_t n = hp.n_embd, hc = hp.hc;
    if (from_gguf) {
        uint64_t total = 0;
        for (int j = 0; j < e->L; ++j) total += (uint64_t) hp.eg_rows[(size_t) j];
        // moex: or IQ4_NL (ggml type 20; unsloth's UD-IQ1_M / UD-IQ1_S ship their tables so): dim / 32 blocks of [fp16 d,
        // 16 bytes of 4-bit indices into kvalues_iq4nl] - the rows copied as they are, dequantized on the GPU as ggml does
        uint64_t rb = (uint64_t) e->dim / 32 * 33;
        bool iq4 = false;
        uint64_t data = 0, end = 0;
        try {   // (the header only; the file is mapped again below for the rows)
            strata::GgufFile g(egg);
            const strata::TensorInfo* ti = g.find("per_layer_token_embd.weight");
            if (!ti) return fail(err, std::string(egg) + ": no per_layer_token_embd.weight (STRATA_DSV41_ENGRAM_GGUF)");
            if (ti->type != 67 && ti->type != 43 && ti->type != 20)
                return fail(err, std::string(egg) + ": per_layer_token_embd is ggml type " + std::to_string(ti->type) +
                                 ", not MXFP8 (67 or 43) or IQ4_NL (20)");
            iq4 = ti->type == 20;
            if (iq4) rb = (uint64_t) e->dim / 32 * 18;
            if (ti->shape.size() != 2 || ti->shape[0] != (uint64_t) e->dim || ti->shape[1] != total)
                return fail(err, std::string(egg) + ": per_layer_token_embd is not [" + std::to_string(e->dim) + ", " + std::to_string(total) +
                                 "] (the engram layers' rows)");
            data = g.data_start() + ti->offset;
            end = g.file_size();   // the table ends where the next tensor starts, or at the end of the file
            for (const auto& t : g.tensors())
                if (t.offset > ti->offset) end = std::min<uint64_t>(end, g.data_start() + t.offset);
            if (end < data || end - data < total * rb || end - data >= total * rb + g.alignment())
                return fail(err, std::string(egg) + ": per_layer_token_embd holds " + std::to_string(end - data) + " bytes, not " +
                                 std::to_string(total * rb) + (iq4 ? " (IQ4_NL: 18 bytes a 32 values)" : " (MXFP8: 33 bytes a 32 values)"));
        } catch (const std::exception& ex) {
            return fail(err, std::string("STRATA_DSV41_ENGRAM_GGUF: ") + ex.what());
        }
        const int fd = open(egg, O_RDONLY);
        if (fd < 0) return fail(err, std::string("cannot open ") + egg);
        struct stat sb {};
        if (fstat(fd, &sb) != 0 || (uint64_t) sb.st_size < end) {
            close(fd);
            return fail(err, std::string(egg) + ": changed while it was read");
        }
        void* p = mmap(nullptr, (size_t) sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return fail(err, std::string("cannot map ") + egg);
        madvise(p, (size_t) sb.st_size, MADV_RANDOM);   // single rows: no read-ahead around them
        rec_maps.push_back({p, (size_t) sb.st_size});
        e->mx8 = true;
        e->iq4nl = iq4;
        e->rb = (size_t) rb;
        e->gfd = open(egg, O_RDONLY | O_DIRECT | O_CLOEXEC);   // (moex §73: a prompt chunk's rows read O_DIRECT; -1: mapped only)
        e->goff.assign((size_t) e->L, 0);
        uint64_t row0 = 0;
        for (int j = 0; j < e->L; ++j) {
            e->goff[(size_t) j] = data + row0 * rb;
            e->w[(size_t) j] = static_cast<const uint8_t*>(p) + data + row0 * rb;
            e->wlen[(size_t) j] = (size_t) ((uint64_t) hp.eg_rows[(size_t) j] * rb);
            e->s[(size_t) j] = nullptr;
            e->slen[(size_t) j] = 0;
            row0 += (uint64_t) hp.eg_rows[(size_t) j];
        }
        if (eg_reader || !eg_mmap)
            fprintf(stderr, "strata-x: engram: STRATA_DSV41_EG_READER / EG_DIRECT read the pack's tables: off with STRATA_DSV41_ENGRAM_GGUF\n");
        // moex: the row cache in front of the table's reads (Engram::cache) - STRATA_DSV41_EG_ROW_CACHE_MIB MiB
        // (256; 0: none; at most 64 GiB).  Its memory is touched here, before the SSD tier and the RAM copy are sized from
        // MemAvailable (load_experts, init_cache), so their budgets leave it room (a row cache filling later took it from
        // their headroom)
        double rc_mib = 256.0;
        if (const char* rcv = std::getenv("STRATA_DSV41_EG_ROW_CACHE_MIB"); rcv && *rcv) {   // (empty: unset)
            char* endp = nullptr;
            const double v = std::strtod(rcv, &endp);
            if (endp == rcv || *endp != '\0' || !std::isfinite(v) || v < 0.0)
                fprintf(stderr, "strata-x: engram: STRATA_DSV41_EG_ROW_CACHE_MIB=%s is no size in MiB - the row cache keeps 256\n", rcv);
            else
                rc_mib = std::min(v, 65536.0);
        }
        if (rc_mib > 0 && rb > kEgRowMax) {
            fprintf(stderr, "strata-x: engram: rows of %llu bytes - no row cache (it takes rows of at most %zu)\n",
                    (unsigned long long) rb, kEgRowMax);
        } else if (rc_mib > 0) {
            // at most an eighth of MemAvailable: the memory is committed here (Linux's overcommit lets a too-large new[] through,
            // and touching it would then press the desktop into swap)
            const uint64_t avail = mem_available_bytes();
            const double cap = avail > 0 ? (double) avail / 8.0 / 1048576.0 : 256.0;   // (MemAvailable unread: 256 MiB at most)
            if (rc_mib > cap) {
                fprintf(stderr, "strata-x: engram: a row cache of %.0f MiB cut to %.0f MiB (%s)\n", rc_mib, cap,
                        avail > 0 ? "an eighth of MemAvailable" : "MemAvailable unread");
                rc_mib = cap;
            }
            try {
                e->cache.init((int) rb, (uint64_t) (rc_mib * 1048576.0));
                if (e->cache.on()) std::memset(e->cache.data.get(), 0, (size_t) (e->cache.n_sets * 4 * rb));
                else fprintf(stderr, "strata-x: engram: a row cache of %g MiB holds no set of 4 rows - none\n", rc_mib);
            } catch (const std::bad_alloc&) {   // (init sets the cache on last: off, nothing held - the reads go to the drive)
                fprintf(stderr, "strata-x: engram: no memory for a row cache of %.0f MiB - none\n", rc_mib);
            }
            if (e->cache.on()) {
                // the saved rows' identity: the table's file (inode, size, times: STRATA_DSV41_KHASH_CACHE's rule) and layout
                uint64_t sig = 14695981039346656037ull;
                auto mix = [&](uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
                mix((uint64_t) sb.st_ino);
                mix((uint64_t) sb.st_size);
                mix((uint64_t) sb.st_mtim.tv_sec);
                mix((uint64_t) sb.st_mtim.tv_nsec);
                mix((uint64_t) sb.st_ctim.tv_sec);
                mix((uint64_t) sb.st_ctim.tv_nsec);
                mix((uint64_t) e->L);
                mix((uint64_t) e->rb);
                mix(e->iq4nl ? 1ull : 0ull);
                for (int j = 0; j < e->L; ++j) {
                    mix((uint64_t) hp.eg_rows[(size_t) j]);
                    mix(e->goff[(size_t) j]);
                }
                e->cache_sig = sig;
                fprintf(stderr, "strata-x: engram: a row cache of %.0f MiB (%llu rows) in front of the table's reads "
                                "(STRATA_DSV41_EG_ROW_CACHE_MIB; 0: none)\n",
                        (double) (e->cache.n_sets * 4 * (8 + rb)) / 1048576.0, (unsigned long long) (e->cache.n_sets * 4));
                if (const char* cp = std::getenv("STRATA_DSV41_EG_CACHE_PATH"); cp && *cp)
                    e->cache.load(cp, sig, [&](uint64_t k) {   // (ckey's layer and row, each inside the table)
                        const uint64_t j = k >> 40, row = k & ((1ull << 40) - 1);
                        return j < (uint64_t) e->L && row < (uint64_t) hp.eg_rows[(size_t) j];
                    });
            }
        }
    }
    for (int j = 0; j < e->L; ++j) {
        const uint64_t rows = (uint64_t) hp.eg_rows[(size_t) j];
        if (!from_gguf && (!map(hp.eg_wfile[(size_t) j], rows * (uint64_t) e->dim, e->w[(size_t) j], e->wlen[(size_t) j]) ||
                           !map(hp.eg_sfile[(size_t) j], rows * (uint64_t) (e->dim / 32), e->s[(size_t) j], e->slen[(size_t) j])))
            return false;
        if (!from_gguf) {
            e->wfd[(size_t) j] = direct(hp.eg_wfile[(size_t) j]);
            e->sfd[(size_t) j] = direct(hp.eg_sfile[(size_t) j]);
        }
        if (eg_reader && !from_gguf) {   // the reader's row ids are 32-bit (V4.1: 384M rows a table)
            if (rows > 0xFFFFFFFFull) return fail(err, "deepseek41.engram: a table of more than 2^32 rows for the n-gram reader");
            auto rw = std::make_unique<strata::ngram::PleReader>();
            auto rs = std::make_unique<strata::ngram::PleReader>();
            std::string re;
            if (!rw->open(opt.pack + "/" + hp.eg_wfile[(size_t) j], 0, rows, rd_inflight, rd_cache_rows, re, true, (uint32_t) e->dim) ||
                !rs->open(opt.pack + "/" + hp.eg_sfile[(size_t) j], 0, rows, rd_inflight, rd_cache_rows, re, true,
                          (uint32_t) (e->dim / 32)))
                return fail(err, "the engram tables' n-gram reader (STRATA_DSV41_EG_READER): " + re);
            e->rd_w.push_back(std::move(rw));
            e->rd_s.push_back(std::move(rs));
        }
        const int il = hp.eg_layers[(size_t) j];
        if (il < 0 || il >= n_load) return fail(err, "deepseek41.engram: layer " + std::to_string(il) + " out of range");
        const Layer& l = L[(size_t) il];
        const bool folded = !l.eg_kw;   // (the GGUF set: the product as engram_gate)
        if (!l.eg_wkv || l.eg_wkv.n_in() != (int64_t) e->cols * e->dim || l.eg_wkv.n_out() != (hc + 1) * n ||
            l.eg_qw.ne[0] != n || l.eg_qw.n_out() != hc || (!folded && (l.eg_kw.ne[0] != n || l.eg_kw.n_out() != hc)))
            return fail(err, "blk." + std::to_string(il) + ".engram.*: shapes");
        // q_weight * k_weight (model.py uses them only as a product), F32 on the layer's GPU
        std::vector<float> q((size_t) (hc * n)), k((size_t) (hc * n));
        Stage& g = stage_of(il);
        set_dev(g.dev);
        if (cudaMemcpy(q.data(), l.eg_qw.d, q.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            (!folded && cudaMemcpy(k.data(), l.eg_kw.d, k.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess))
            return fail(err, "the engram's q / k weights");
        if (!folded)
            for (size_t i = 0; i < q.size(); ++i) q[i] *= k[i];
        float* d = g.dalloc<float>(q.size(), err);
        if (!d || cudaMemcpy(d, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail(err, "the engram's q * k: " + err);
        e->qk[(size_t) j] = d;
        if (ldev[(size_t) il] != 0) return fail(err, "deepseek41: the engram layers run on the first GPU (the tokens' stage)");
    }
    e->ids.assign((size_t) opt.n_ctx, 0);
    {   // the window buffer on the first stage (mapped: the decode graphs read it)
        Stage& g = *stages[0];
        set_dev(g.dev);
        const size_t bytes = (size_t) e->L * kTmax * e->row_bytes();
        if (cudaHostAlloc((void**) &g.eg_win_h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &g.eg_win_d, g.eg_win_h, 0) != cudaSuccess)
            return fail(err, "the engram's window buffer");
        std::memset(g.eg_win_h, 0, bytes);
    }
    reset_dev_cache();
    eg = std::move(e);
    if (opt.verbose) {
        fprintf(stderr, "strata-x: engram at %d layers (%d rows of %d bytes per token each), tables mapped from %s\n", eg->L,
                eg->cols, eg->mx8 ? (int) eg->rb : eg->dim + eg->dim / 32,   // (MXFP8's rb is the same 264)
                eg->mx8 ? (std::string(egg) + (eg->iq4nl ? " (IQ4_NL, STRATA_DSV41_ENGRAM_GGUF)" : " (MXFP8, STRATA_DSV41_ENGRAM_GGUF)")).c_str()
                        : opt.pack.c_str());
        if (!eg->rd_w.empty())
            fprintf(stderr, "strata-x: engram: a prompt chunk's rows through the n-gram reader (STRATA_DSV41_EG_READER: %u in "
                            "flight a table, a row cache of %.0f MiB, %llu rows a layer)\n",
                    rd_inflight, rd_mib, (unsigned long long) rd_cache_rows);
    }
    // moex (DSV41_PLAN §42), opt-in STRATA_DSV41_EG_LATE=1: a decode graph window's rows fetched on a helper thread, waited
    // for before the first engram layer is served (eg_late) - that layer on the first stage, whose window buffer they go to
    if (const char* v = std::getenv("STRATA_DSV41_EG_LATE"); v && v[0] == '1' && !hp.eg_layers.empty()) {
        eg_late_layer = *std::min_element(hp.eg_layers.begin(), hp.eg_layers.end());
        eg_late = eg_late_layer < (int64_t) ldev.size() && ldev[(size_t) eg_late_layer] == stages[0]->di;
        if (eg_late) {
            eg_help = std::make_unique<EgHelper>();
            EgHelper* h = eg_help.get();
            h->th = std::thread([this, h] {
                uint64_t ran = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(h->mu);
                    h->cv.wait(lk, [h, ran] { return h->seq != ran || h->stop; });
                    if (h->stop) return;
                    ran = h->seq;   // (posted again meanwhile: the latest job only - the window buffer's rows are its)
                    const int64_t pos0 = h->pos0;
                    const int T = h->T, cap = h->cap, r0 = h->r0;
                    const bool p1_only = h->phase1_only;
                    uint8_t* buf = h->buf;
                    lk.unlock();
                    const bool split_p = !p1_only && eg_late_layer2 >= 0 && eg && eg->L >= 2;
                    std::string e1, e2;
                    bool ok1 = true, ok2 = true;
                    if (p1_only || split_p) {
                        ok1 = eg_rows(pos0, T, buf, cap, r0, e1, 0, 1);
                    } else {
                        ok1 = eg_rows(pos0, T, buf, cap, r0, e1);
                    }
                    if (!p1_only) {   // (a test: STRATA_X_EG_FAIL=N - the N-th fetch reports a failure; speed_ab.py F)
                        static const int64_t fail_at = std::getenv("STRATA_X_EG_FAIL") ? std::atoll(std::getenv("STRATA_X_EG_FAIL")) : 0;
                        static int64_t n_job = 0;
                        if (fail_at > 0 && ++n_job == fail_at) {
                            ok1 = false;
                            e1 = "the engram rows' fetch failed (STRATA_X_EG_FAIL)";
                        }
                    }
                    {   // Phase 1 complete: unblock GPU 0 for layer 1 immediately while Phase 2 (layer 14) runs in background
                        std::lock_guard<std::mutex> lk2(h->mu);
                        h->phase1_ok = ok1;
                        h->phase1_err = e1;
                        h->phase1_seq.store(ran, std::memory_order_release);
                        if (h->arm && h->arm_seq == ran) {
                            if (ok1) {
                                std::atomic_thread_fence(std::memory_order_release);
                                *h->ring_ptr = h->ring_val;
                            }
                            h->arm = false;
                        }
                        if (!split_p) {
                            h->ok = ok1;
                            h->err = e1;
                            h->done_seq.store(ran, std::memory_order_release);
                        }
                    }
                    h->done_cv.notify_all();
                    if (split_p) {
                        if (ok1) ok2 = eg_rows(pos0, T, buf, cap, r0, e2, 1, eg->L);
                        {
                            std::lock_guard<std::mutex> lk2(h->mu);
                            h->ok = ok1 && ok2;
                            h->err = ok1 ? e2 : e1;
                            h->done_seq.store(ran, std::memory_order_release);
                        }
                        h->done_cv.notify_all();
                    }
                }
            });
        }
        if (opt.verbose)
            fprintf(stderr, "strata-x: engram: a decode window's rows %s (STRATA_DSV41_EG_LATE)\n",
                    eg_late ? ("fetched on a thread of their own as it starts, waited for before layer " + std::to_string(eg_late_layer) +
                               "'s MoE").c_str()
                            : "as before: the first engram layer is not on the first GPU");
    }
    // moex (DSV41_BACKLOG #140, DSV41_PLAN §75; STRATA_DSV41_EG_PRE=0: off): an engram layer's rows' half - the dequant and the
    // wkv projection (a 6,144 -> 25,600 gemv, ~0.45 ms a token on GPU 0's chain) - in the decode graph of the layer before it,
    // between that layer's VRAM experts and its wait for the CPU's rows (layer_graph_body). Only where the window's rows are
    // in by then: with eg_late from the first engram layer on, whose graph waits for them - so not that layer's own; and only
    // an FP8 / BF16 wkv (a quantized one writes xq, which the layer before still reads)
    if (opt.graphs && !stages.empty()) {
        const char* v = std::getenv("STRATA_DSV41_EG_PRE");
        Stage& g = *stages[0];
        if (!(v && v[0] == '0')) {
            const int n = (int) hp.n_embd, hc = (int) hp.hc;
            for (int j = 0; j < eg->L; ++j) {
                const int il = hp.eg_layers[(size_t) j], host = il - 1;
                if (host < g.lb || il >= g.le || !hp.is_moe(host) || pj_needs_q(L[(size_t) il].eg_wkv)) continue;
                if (eg_late && host < eg_late_layer) {   // the first engram layer: only with the helper's own word (eg_ring)
                    const char* r = std::getenv("STRATA_DSV41_EG_RING");
                    if (il != eg_late_layer || (r && r[0] == '0')) continue;
                    eg_ring = true;
                }
                if (g.eg_pre_kv.empty()) g.eg_pre_kv.assign((size_t) eg->L, nullptr);
                set_dev(g.dev);
                if (!g.eg_pre_att && !(g.eg_pre_att = g.dalloc<float>((size_t) kTmax * eg->cols * eg->dim, err)))
                    return fail(err, "the engram's early rows: " + err);
                if (!(g.eg_pre_kv[(size_t) j] = g.dalloc<float>((size_t) kTmax * (hc + 1) * n, err)))
                    return fail(err, "the engram's early rows: " + err);
                if (opt.verbose)
                    fprintf(stderr, "strata-x: engram: layer %d's rows are dequantized and projected in layer %d's decode graph, "
                                    "while it waits for the CPU's experts (STRATA_DSV41_EG_PRE=0: in its own)%s\n", il, host,
                            eg_ring && il == eg_late_layer ? " - behind the fetch's own word (STRATA_DSV41_EG_RING=0: not this layer's)" : "");
            }
            reset_dev_cache();
        }
    }
    // Split eg_late into Phase 1 (first engram layer, unblocks GPU 0 immediately) + Phase 2 (remaining engram layers in background
    // across intermediate MoE layers, waited before the MoE layer preceding the second engram layer / its eg_pre_kv host).
    if (eg_late && eg && eg->L >= 2 && !stages.empty()) {
        Stage& g0 = *stages[0];
        int64_t l2 = INT64_MAX;
        int j2 = -1;
        for (int j = 0; j < eg->L; ++j) {
            if (hp.eg_layers[(size_t) j] > eg_late_layer && hp.eg_layers[(size_t) j] < l2) {
                l2 = hp.eg_layers[(size_t) j];
                j2 = j;
            }
        }
        if (j2 >= 0) {
            const int64_t need_by = ((size_t) j2 < g0.eg_pre_kv.size() && g0.eg_pre_kv[(size_t) j2]) ? (l2 - 1) : l2;
            for (int64_t il = std::min(need_by - 1, g0.le - 1); il > eg_late_layer; --il) {
                if (hp.is_moe(il)) {
                    eg_late_layer2 = il;
                    break;
                }
            }
        }
    }
    return true;
}

/// moex (DSV41_PLAN §18), opt-in STRATA_DSV41_EG_SCALES_PRELOAD=1: the scale tables (2 x 3.07 GB on V4.1) read once into the
/// page cache behind the load, in order, by one thread: half of a token's 96 page reads are scale pages (a page holds 512
/// rows' scales against 16 rows' weights), and a cold 8K-token chunk's fetch took 13.71 s with them against 9.61 s with them
/// cached (eg_fetch_bench.py, 2026-10-21).  Page cache, not pinned: an evicted page is read again on demand, as without.
/// The thread waits only while the drive guard is below full depth: waiting for the fetches too, it never finished under a
/// long read right after the start (serve_guard.py's arm C, 2026-10-22: layer-major fetches a window ahead), the case the
/// pre-read is for; one reader in order queues a few requests at a time beside them.
void Engine::Impl::eg_preload_start() {
    const char* v = std::getenv("STRATA_DSV41_EG_SCALES_PRELOAD");
    if (!eg || !(v && v[0] == '1')) return;
    if (eg->mx8) {   // (STRATA_DSV41_ENGRAM_GGUF: each row carries its scales - there is no scale table to pre-read)
        if (opt.verbose) fprintf(stderr, "strata-x: engram: the scales are inside the GGUF's rows: nothing to pre-read\n");
        return;
    }
    Engram& e = *eg;
    e.pre = std::thread([this, &e] {
        const auto t0 = clk::now();
        const dsv41::DriveGuard* gd = dsv41::DriveGuard::get();
        std::vector<uint8_t> buf((size_t) 4 << 20);
        uint64_t got = 0;
        double waited = 0;
        for (int j = 0; j < e.L && !e.pre_stop.load(); ++j) {
            const std::string path = opt.pack + "/" + hp.eg_sfile[(size_t) j];
            const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) continue;
            posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            for (off_t off = 0; !e.pre_stop.load();) {
                const auto tw = clk::now();
                while (!e.pre_stop.load() && gd && gd->engaged()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                waited += ms_since(tw) / 1000.0;
                const ssize_t n = pread(fd, buf.data(), buf.size(), off);
                if (n <= 0) break;
                off += n;
                got += (uint64_t) n;
            }
            close(fd);
        }
        if (opt.verbose && !e.pre_stop.load())
            fprintf(stderr, "strata-x: engram: the scale tables read into the page cache (%.2f GB in %.1f s, %.1f s of it waiting for "
                            "the drive guard)\n", (double) got / 1e9, ms_since(t0) / 1000.0, waited);
    });
}

int Engine::Impl::eg_index(int64_t il) const {
    if (!eg) return -1;
    for (size_t j = 0; j < hp.eg_layers.size(); ++j)
        if (hp.eg_layers[j] == (int) il) return (int) j;
    return -1;
}

void Engine::Impl::eg_note(const int32_t* toks, int64_t pos0, int64_t n) {
    if (!eg) return;
    // (the helper reads the ids noted here: its job - a window's rows, or the next anchor's asked for ahead (spec_decode) -
    // ends first.  Its result is for whoever asked)
    std::string ignore;
    eg_help_wait(ignore);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t p = pos0 + i;
        if (p < 0 || p >= (int64_t) eg->ids.size()) continue;
        const int32_t t = toks[i];
        // engram.py NgramHashState: a position inside an image span is DEAD - it takes part in no n-gram (model.py forward's
        // engram_mask); the request's spans (img) cover a restored checkpoint's images too (images_match)
        bool in_image = false;
        for (const ImageSpan& im : img) in_image |= p >= im.start && p < im.start + im.n;
        eg->ids[(size_t) p] = in_image ? Engram::kDead
                              : t >= 0 && t < (int32_t) hp.eg_token_map.size() ? hp.eg_token_map[(size_t) t] : hp.eg_pad;
    }
}

/// engram.py NgramHashState for positions pos0..: the compressed ids of the max_ngram positions ending at p (the look-back
/// stops at position 0 and at a DEAD position, an image's: that slot and older ones take the pad id), xor-folded with the
/// layer's multipliers one look-back at a time - the
/// (g + 1)-gram's value - each n-gram size's value mod its heads' primes, plus their offsets (moex/tools/dsv41/engram_hash.hpp,
/// checked against the release by test_engram_hash.py).  The rows then copied from the mapped tables.
namespace {
constexpr int kEgDirectMin = 64;   // a prompt chunk's rows by O_DIRECT from this many positions on (eg_rows)
/// moex (DSV41_PLAN §75, DSV41_BACKLOG #147): the rows a decode window (up to 8 tokens) has in flight at least, whatever the
/// drive guard's level: the GPUs wait for them.  STRATA_DSV41_EG_DECODE_ROWS=N, 32 by default
int eg_decode_rows() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_DECODE_ROWS");
        return v ? std::max(0, std::atoi(v)) : 32;
    }();
    return n;
}
bool eg_gguf_direct_on() {         // STRATA_DSV41_EG_GGUF_DIRECT=0: the GGUF table's mapped reads
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_GGUF_DIRECT");
        return !(v && v[0] == '0');
    }();
    return on;
}
}  // namespace

bool Engine::Impl::eg_split_ok(int T) const {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_SPLIT");
        return !(v && v[0] == '0');
    }();
    return on && eg && eg->L >= 2 && eg->mx8 && eg->gfd >= 0 && eg_gguf_direct_on() && T >= kEgDirectMin;
}

bool Engine::Impl::eg_fast_on() const {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_FAST");
        return v && v[0] == '1';
    }();
    return on && eg && eg->mx8 && eg->gfd >= 0 && eg_gguf_direct_on();
}

namespace {
struct EgMiss {
    uint64_t at;
    int64_t k;
    int64_t row;
    int j;
};

struct EgSpan {
    uint64_t pg_off;
    uint32_t pg_len;
    uint32_t need;
    uint32_t first_m;
    uint32_t count_m;
};

constexpr size_t kEgSpanMax = 32768;       // max contiguous page coalesce window (32 KiB, 0 gap bytes read)
constexpr int64_t kEgWindowMaxToks = 16384; // cap temporary window buffers per eg_rows_window batch

#if defined(STRATA_HAS_IO_URING)
struct EgUring {
    int fd = -1;
    void* sq_ptr = MAP_FAILED;
    void* cq_ptr = MAP_FAILED;
    void* sqes_ptr = MAP_FAILED;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    bool single_mmap = false;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    struct io_uring_sqe* sqes = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    bool init(uint32_t entries) {
        struct io_uring_params p {};
        fd = (int) syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) return false;
        // Runtime kernel check: IORING_OP_READ and IORING_FEAT_RW_CUR_POS were added together in Linux 5.6.
        if ((p.features & IORING_FEAT_RW_CUR_POS) == 0) return false;
        sq_sz = (size_t) p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
        cq_sz = (size_t) p.cq_off.cqes + (size_t) p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap) {
            sq_sz = std::max(sq_sz, cq_sz);
            cq_sz = sq_sz;
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) return false;
        if (single_mmap) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) return false;
        }
        sqes_sz = (size_t) p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ptr = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqes_ptr == MAP_FAILED) return false;
        auto* sb = static_cast<uint8_t*>(sq_ptr);
        auto* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        sqes = static_cast<struct io_uring_sqe*>(sqes_ptr);
        cqes = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);
        return true;
    }

    ~EgUring() {
        if (sqes_ptr != MAP_FAILED) munmap(sqes_ptr, sqes_sz);
        if (!single_mmap && cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_sz);
        if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (fd >= 0) close(fd);
    }
};
#endif
}  // namespace

struct Engine::Impl::EgFastState {
    std::mutex call_mu;   // serializes access to the persistent ring and worker pool

    // Declare pool before ring so ~EgFastState() destroys ring (closing fd/unmapping) before freeing pool.
#if defined(STRATA_HAS_IO_URING)
    int uring_state = 0;   // 0: untried, 1: active, -1: disabled/fallback
    int ring_slots = 0;
    std::unique_ptr<uint8_t, decltype(&std::free)> pool{nullptr, &std::free};
    std::unique_ptr<EgUring> ring;
#endif

    // Persistent worker pool reused for both parallel scatter and pread fallback.
    std::mutex work_mu;
    std::condition_variable work_cv, done_cv;
    std::vector<std::thread> workers;
    std::vector<uint8_t*> pread_bufs;
    const std::function<void(int, int)>* cur_fn = nullptr;
    uint64_t gen = 0;
    int active_workers = 0;
    int pending_workers = 0;
    bool stopping = false;

    void ensure_workers(int want) {
        if (!workers.empty()) return;
        const int n = std::clamp(want, 1, 16);
        workers.reserve((size_t) n);
        for (int w = 0; w < n; ++w) {
            workers.emplace_back([this, w] {
                uint64_t my_gen = 0;
                for (;;) {
                    const std::function<void(int, int)>* fn = nullptr;
                    int nw = 0;
                    {
                        std::unique_lock<std::mutex> lk(work_mu);
                        work_cv.wait(lk, [&] { return stopping || gen != my_gen; });
                        if (stopping) return;
                        my_gen = gen;
                        if (w >= active_workers) continue;
                        fn = cur_fn;
                        nw = active_workers;
                    }
                    (*fn)(w, nw);
                    {
                        std::lock_guard<std::mutex> lk(work_mu);
                        if (--pending_workers == 0) done_cv.notify_one();
                    }
                }
            });
        }
    }

    bool ensure_pread_bufs() {
        ensure_workers(16);
        if (pread_bufs.size() == workers.size()) return true;
        pread_bufs.assign(workers.size(), nullptr);
        for (size_t i = 0; i < pread_bufs.size(); ++i) {
            pread_bufs[i] = static_cast<uint8_t*>(std::aligned_alloc(4096, kEgSpanMax));
            if (!pread_bufs[i]) {
                for (uint8_t* p : pread_bufs) std::free(p);
                pread_bufs.clear();
                return false;
            }
        }
        return true;
    }

    void parallel_for(int want, const std::function<void(int, int)>& fn) {
        if (want <= 1) {
            fn(0, 1);
            return;
        }
        ensure_workers(16);
        const int nw = std::min(want, (int) workers.size());
        if (nw <= 1) {
            fn(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(work_mu);
            cur_fn = &fn;
            active_workers = nw;
            pending_workers = nw;
            ++gen;
        }
        work_cv.notify_all();
        std::unique_lock<std::mutex> lk(work_mu);
        done_cv.wait(lk, [&] { return pending_workers == 0; });
        cur_fn = nullptr;
    }

    ~EgFastState() {
        {
            std::lock_guard<std::mutex> lk(work_mu);
            stopping = true;
        }
        work_cv.notify_all();
        for (auto& t : workers)
            if (t.joinable()) t.join();
        for (uint8_t* p : pread_bufs) std::free(p);
    }
};

void Engine::Impl::EgFastStateDeleter::operator()(EgFastState* p) const { delete p; }

namespace {
static bool eg_read_spans_fast(Engine::Impl::EgFastState& st, int gfd, const std::vector<EgSpan>& spans,
                               const std::vector<EgMiss>& misses, uint8_t* ub, size_t rb,
                               const std::vector<uint8_t>& fill_flags, Engine::Impl::Engram& e,
                               const dsv41::DriveGuard* gd, const std::atomic<int>& eg_need, int min_qd) {
    if (spans.empty()) return true;
    static const int cfg_qd = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_QD");
        return v ? std::clamp(std::atoi(v), 1, 128) : 48;
    }();
    // (min_qd: the reads a decode window keeps in flight while the drive guard holds the rest down - eg_decode_rows)
    auto target_qd = [&]() -> int {
        const bool urgent = eg_need.load(std::memory_order_relaxed) > 0;
        if (gd && gd->engaged()) return std::min(cfg_qd, std::max(min_qd, urgent ? 8 : 1));
        return cfg_qd;
    };
#if defined(STRATA_HAS_IO_URING)
    if (st.uring_state == 0) {
        auto r = std::make_unique<EgUring>();
        std::unique_ptr<uint8_t, decltype(&std::free)> p(
            static_cast<uint8_t*>(std::aligned_alloc(4096, (size_t) cfg_qd * kEgSpanMax)), &std::free);
        if (p && r->init(256u)) {
            st.pool = std::move(p);
            st.ring = std::move(r);
            st.ring_slots = cfg_qd;
            st.uring_state = 1;
            static std::atomic<bool> said_uring{false};
            if (!said_uring.exchange(true))
                fprintf(stderr, "strata-x: engram: fast page-coalesced io_uring O_DIRECT reader active (STRATA_DSV41_EG_FAST=1, QD=%d)\n",
                        cfg_qd);
        } else {
            st.uring_state = -1;
        }
    }
    if (st.uring_state == 1 && st.ring && st.pool) {
        EgUring& ring = *st.ring;
        const int kSlots = st.ring_slots;
        uint8_t* pool = st.pool.get();
        std::vector<int> free_slots((size_t) kSlots);
        for (int i = 0; i < kSlots; ++i) free_slots[(size_t) i] = kSlots - 1 - i;
        const uint32_t smask = *ring.sq_mask, cmask = *ring.cq_mask;
        uint32_t stail = *ring.sq_tail;
        uint32_t chead = *ring.cq_head;
        size_t next_sp = 0;
        int inflight = 0;
        bool bad = false;
        bool enter_failed = false;
        bool op_unsupported = false;
        while ((next_sp < spans.size() && !bad) || inflight > 0) {
            const int qd = target_qd();
            uint32_t to_sub = 0;
            while (!bad && next_sp < spans.size() && inflight + (int) to_sub < qd && !free_slots.empty()) {
                const int sl = free_slots.back();
                free_slots.pop_back();
                const EgSpan& sp = spans[next_sp];
                const uint32_t sqi = stail & smask;
                struct io_uring_sqe& sqe = ring.sqes[sqi];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = gfd;
                sqe.off = sp.pg_off;
                sqe.addr = (uint64_t) (uintptr_t) (pool + (size_t) sl * kEgSpanMax);
                sqe.len = sp.pg_len;
                sqe.user_data = ((uint64_t) (uint32_t) sl << 32) | (uint64_t) (uint32_t) next_sp;
                ring.sq_array[sqi] = sqi;
                ++stail;
                ++to_sub;
                ++next_sp;
            }
            if (to_sub > 0) __atomic_store_n(ring.sq_tail, stail, __ATOMIC_RELEASE);
            const int total_out = inflight + (int) to_sub;
            uint32_t min_c = 0;
            if (bad || next_sp >= spans.size()) {
                min_c = (uint32_t) total_out;
            } else if (total_out >= qd || free_slots.empty()) {
                // Keep NVMe queue continuously saturated (min_c = 1 refills SQ immediately on first completion).
                min_c = 1u;
            }
            uint32_t rem_sub = to_sub;
            for (;;) {
                const long r = syscall(__NR_io_uring_enter, ring.fd, rem_sub, min_c,
                                       min_c > 0 ? IORING_ENTER_GETEVENTS : 0u, nullptr, (size_t) 0);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (errno == ENOSYS || errno == EPERM || errno == EINVAL) op_unsupported = true;
                    bad = true;
                    enter_failed = true;
                    break;
                }
                if (rem_sub > 0) {
                    if (r == 0) {
                        bad = true;
                        enter_failed = true;
                        break;
                    }
                    const uint32_t accepted = (uint32_t) std::min<long>(r, (long) rem_sub);
                    inflight += (int) accepted;
                    rem_sub -= accepted;
                    if (rem_sub > 0) continue;
                }
                break;
            }
            const uint32_t ctail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
            while (chead != ctail) {
                const struct io_uring_cqe& cqe = ring.cqes[chead & cmask];
                ++chead;
                const int sl = (int) (cqe.user_data >> 32);
                const size_t si = (size_t) (cqe.user_data & 0xFFFFFFFFu);
                const EgSpan& sp = spans[si];
                if (cqe.res < (int32_t) sp.need) {
                    if (cqe.res == -EINVAL || cqe.res == -ENOSYS || cqe.res == -EOPNOTSUPP) op_unsupported = true;
                    bad = true;
                } else if (!bad) {
                    const uint8_t* src_base = pool + (size_t) sl * kEgSpanMax;
                    for (uint32_t mi = 0; mi < sp.count_m; ++mi) {
                        const EgMiss& ms = misses[(size_t) sp.first_m + mi];
                        std::memcpy(ub + (size_t) ms.k * rb, src_base + (ms.at - sp.pg_off), rb);
                    }
                }
                free_slots.push_back(sl);
                --inflight;
            }
            __atomic_store_n(ring.cq_head, chead, __ATOMIC_RELEASE);
            if (enter_failed && (to_sub == 0 || inflight == 0)) break;
        }
        if (inflight > 0) {
            // Fatal io_uring_enter error left submitted reads undrained: retain pool rather than freeing
            // memory while in-flight kernel O_DIRECT reads may still write into it, and disable ring reuse.
            (void) st.pool.release();
            st.ring.reset();
            st.uring_state = -1;
        } else if (enter_failed || op_unsupported) {
            st.ring.reset();
            st.pool.reset();
            st.uring_state = -1;
        }
        if (!bad) {
            if (e.cache.on()) {
                if (misses.size() >= 1024) {
                    const int nt = (int) std::min<size_t>(16, misses.size() / 256);
                    st.parallel_for(nt, [&](int w, int nw) {
                        for (size_t i = (size_t) w; i < misses.size(); i += (size_t) nw) {
                            const EgMiss& ms = misses[i];
                            if (fill_flags[(size_t) ms.k])
                                e.cache.put(Engine::Impl::Engram::ckey(ms.j, ms.row), ub + (size_t) ms.k * rb);
                        }
                    });
                } else {
                    for (const EgMiss& ms : misses)
                        if (fill_flags[(size_t) ms.k]) e.cache.put(Engine::Impl::Engram::ckey(ms.j, ms.row), ub + (size_t) ms.k * rb);
                }
            }
            return true;
        }
        if (!op_unsupported) return false;
        // Older kernel or seccomp rejected IORING_OP_READ / io_uring_enter: fall through to persistent pread pool.
    }
#endif
    // Fallback if io_uring is unavailable or unsupported: persistent worker pool running pread over coalesced spans
    if (!st.ensure_pread_bufs()) return false;
    std::atomic<bool> bad{false};
    std::atomic<size_t> next_sp{0};
    const int nt = (int) std::min<size_t>(st.pread_bufs.size(), spans.size());
    st.parallel_for(nt, [&](int w, int) {
        uint8_t* buf = st.pread_bufs[(size_t) w];
        for (;;) {
            if (bad.load(std::memory_order_relaxed)) break;
            if (w >= target_qd()) {
                if (next_sp.load(std::memory_order_relaxed) >= spans.size()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            const size_t si = next_sp.fetch_add(1, std::memory_order_relaxed);
            if (si >= spans.size()) break;
            const EgSpan& sp = spans[si];
            const ssize_t got = pread(gfd, buf, sp.pg_len, (off_t) sp.pg_off);
            if (got < (ssize_t) sp.need) {
                bad = true;
                break;
            }
            for (uint32_t mi = 0; mi < sp.count_m; ++mi) {
                const EgMiss& ms = misses[(size_t) sp.first_m + mi];
                uint8_t* dst = ub + (size_t) ms.k * rb;
                std::memcpy(dst, buf + (ms.at - sp.pg_off), rb);
                if (e.cache.on() && fill_flags[(size_t) ms.k]) e.cache.put(Engine::Impl::Engram::ckey(ms.j, ms.row), dst);
            }
        }
    });
    return !bad;
}
}  // namespace

bool Engine::Impl::eg_rows_window(const std::vector<EgChunkReq>& reqs, int j0, int j1, std::string& err) {
    if (reqs.empty()) return true;
    // Cap temporary buffers by splitting large multi-chunk requests into <= kEgWindowMaxToks slices (dedup runs per slice).
    if (reqs.size() > 1) {
        int64_t tot = 0;
        for (const auto& q : reqs) tot += q.T;
        if (tot > kEgWindowMaxToks) {
            for (size_t c0 = 0; c0 < reqs.size();) {
                int64_t batch_t = 0;
                size_t c1 = c0;
                while (c1 < reqs.size() && (c1 == c0 || batch_t + reqs[c1].T <= kEgWindowMaxToks)) {
                    batch_t += reqs[c1].T;
                    ++c1;
                }
                std::vector<EgChunkReq> sub(reqs.begin() + (ptrdiff_t) c0, reqs.begin() + (ptrdiff_t) c1);
                if (!eg_rows_window(sub, j0, j1, err)) return false;
                c0 = c1;
            }
            return true;
        }
    }
    const auto t_eg = clk::now();
    struct Acc {
        std::atomic<int64_t>& us;
        clk::time_point t0;
        ~Acc() { us += (int64_t) (ms_since(t0) * 1000.0); }
    } acc{us_eg_rows, t_eg};
    struct Busy {
        std::atomic<int>& n;
        explicit Busy(std::atomic<int>& b) : n(b) { n.fetch_add(1, std::memory_order_acq_rel); }
        ~Busy() { n.fetch_sub(1, std::memory_order_acq_rel); }
    } busy{eg_busy};
    Engram& e = *eg;
    std::call_once(e.fast_once, [&] { e.fast.reset(new EgFastState()); });
    std::lock_guard<std::mutex> fast_lk(e.fast->call_mu);
    const int M = (int) hp.eg_ngram, H = (int) hp.eg_heads, C = e.cols, D = e.dim, SB = e.dim / 32;
    if (j1 < 0 || j1 > e.L) j1 = e.L;
    j0 = std::clamp(j0, 0, j1);
    const int nj = j1 - j0;
    if (nj <= 0) return true;
    const size_t rb = e.rb;

    // 1. Validate positions and hash every (chunk, t, j in [j0, j1), c) across the whole window
    std::vector<int64_t> c_off(reqs.size() + 1, 0);
    std::vector<uint8_t> c_fill(reqs.size(), 0);
    const int64_t f_from = eg_fill_from.load(std::memory_order_relaxed);
    const int64_t f_end = eg_fill_end.load(std::memory_order_relaxed);
    for (size_t ci = 0; ci < reqs.size(); ++ci) {
        const EgChunkReq& q = reqs[ci];
        if (q.pos0 < 0 || q.pos0 + q.T > (int64_t) e.ids.size())
            return fail(err, "engram rows for positions " + std::to_string(q.pos0) + ".." + std::to_string(q.pos0 + q.T - 1) +
                                 " past the context");
        c_off[ci + 1] = c_off[ci] + q.T;
        c_fill[ci] = (q.T <= kTmax || q.pos0 >= f_from || q.pos0 + q.T >= f_end) ? 1 : 0;
    }
    const int64_t T_tot = c_off.back();
    std::vector<int64_t> rows((size_t) T_tot * (size_t) nj * (size_t) C);
    std::atomic<bool> hash_oor{false};
    auto hash_range = [&](int64_t t0, int64_t t1) {
        size_t ci = 0;
        while (ci + 1 < reqs.size() && c_off[ci + 1] <= t0) ++ci;
        for (int64_t t_abs = t0; t_abs < t1; ++t_abs) {
            while (ci + 1 < reqs.size() && c_off[ci + 1] <= t_abs) ++ci;
            const int64_t p = reqs[ci].pos0 + (t_abs - c_off[ci]);
            int64_t slot[16];
            bool blocked = false;
            for (int sh = 0; sh < M; ++sh) {
                const int32_t src = p >= sh ? e.ids[(size_t) (p - sh)] : e.ids[0];
                blocked = blocked || p < sh || src == Engram::kDead;
                slot[sh] = blocked ? hp.eg_pad : src;
            }
            for (int jj = 0; jj < nj; ++jj) {
                const int j = j0 + jj;
                const int64_t* mul = &hp.eg_mul[(size_t) j * M];
                int64_t rolling = slot[0] * mul[0];
                for (int g = 1; g < M; ++g) {
                    rolling ^= slot[g] * mul[g];
                    for (int h = 0; h < H; ++h) {
                        const int c = (g - 1) * H + h;
                        const int64_t pr = hp.eg_primes[(size_t) j * C + c];
                        int64_t r = rolling % pr;
                        if (r < 0) r += pr;
                        const int64_t row = hp.eg_offsets[(size_t) j * C + c] + r;
                        if (row < 0 || row >= hp.eg_rows[(size_t) j]) {
                            hash_oor.store(true, std::memory_order_relaxed);
                            return;
                        }
                        rows[((size_t) t_abs * (size_t) nj + (size_t) jj) * (size_t) C + (size_t) c] = row;
                    }
                }
            }
        }
    };
    if (T_tot < 256) {
        hash_range(0, T_tot);
    } else {
        const int nt = (int) std::min<int64_t>(16, T_tot / 64);
        e.fast->parallel_for(nt, [&](int w, int nw) {
            const int64_t a = T_tot * w / nw, b = T_tot * (w + 1) / nw;
            hash_range(a, b);
        });
    }
    if (hash_oor.load(std::memory_order_relaxed)) return fail(err, "engram row out of range");

    // 2. Deduplicate distinct rows across ALL chunks of the window per layer j in [j0, j1), recording direct unique index row_u
    std::vector<std::vector<int64_t>> uq((size_t) nj);
    std::vector<std::vector<uint8_t>> ufill((size_t) nj);
    std::vector<int64_t> ustart((size_t) nj + 1, 0);
    std::vector<uint32_t> row_u((size_t) T_tot * (size_t) nj * (size_t) C);
    struct RowEntry {
        int64_t row;
        uint32_t orig;
        uint8_t fl;
    };
    std::vector<RowEntry> tmp((size_t) T_tot * (size_t) C);
    for (int jj = 0; jj < nj; ++jj) {
        size_t p = 0;
        for (size_t ci = 0; ci < reqs.size(); ++ci) {
            const uint8_t fl = c_fill[ci];
            for (int64_t t = c_off[ci]; t < c_off[ci + 1]; ++t)
                for (int c = 0; c < C; ++c) {
                    const size_t ridx = ((size_t) t * (size_t) nj + (size_t) jj) * (size_t) C + (size_t) c;
                    tmp[p++] = {rows[ridx], (uint32_t) ridx, fl};
                }
        }
        std::sort(tmp.begin(), tmp.end(), [](const RowEntry& a, const RowEntry& b) {
            return a.row != b.row ? a.row < b.row : a.fl > b.fl;   // fill=1 first for same row
        });
        auto& u = uq[(size_t) jj];
        auto& uf = ufill[(size_t) jj];
        u.reserve(tmp.size());
        uf.reserve(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) {
            if (u.empty() || u.back() != tmp[i].row) {
                u.push_back(tmp[i].row);
                uf.push_back(tmp[i].fl);
            }
            row_u[tmp[i].orig] = (uint32_t) (u.size() - 1);
        }
        ustart[(size_t) jj + 1] = ustart[(size_t) jj] + (int64_t) u.size();
    }
    const int64_t nu = ustart[(size_t) nj];
    std::vector<uint8_t> ub((size_t) nu * rb);
    std::vector<uint8_t> fill_flags((size_t) nu, 0);
    for (int jj = 0; jj < nj; ++jj)
        std::memcpy(fill_flags.data() + ustart[(size_t) jj], ufill[(size_t) jj].data(), ufill[(size_t) jj].size());

    // 3. Check row cache first (parallelized across striped locks for prompt windows), collect sorted misses
    std::vector<EgMiss> misses;
    misses.reserve((size_t) nu);
    uint64_t cached_cnt = 0;
    if (e.cache.on() && nu >= 1024) {
        const int nt = (int) std::min<int64_t>(16, nu / 256);
        std::vector<std::vector<EgMiss>> loc_m((size_t) nt);
        std::vector<uint64_t> loc_c((size_t) nt, 0);
        e.fast->parallel_for(nt, [&](int w, int nw) {
            auto& lm = loc_m[(size_t) w];
            uint64_t lc = 0;
            for (int jj = 0; jj < nj; ++jj) {
                const int j = j0 + jj;
                const auto& u = uq[(size_t) jj];
                const int64_t k0 = ustart[(size_t) jj];
                const uint64_t goff = e.goff[(size_t) j];
                const size_t n_u = u.size();
                const size_t i0 = n_u * (size_t) w / (size_t) nw, i1 = n_u * (size_t) (w + 1) / (size_t) nw;
                for (size_t i = i0; i < i1; ++i) {
                    const int64_t k = k0 + (int64_t) i;
                    const int64_t row = u[i];
                    if (e.cache.get(Engram::ckey(j, row), ub.data() + (size_t) k * rb)) {
                        ++lc;
                        continue;
                    }
                    lm.push_back({goff + (uint64_t) row * rb, k, row, j});
                }
            }
            loc_c[(size_t) w] = lc;
        });
        for (int w = 0; w < nt; ++w) {
            cached_cnt += loc_c[(size_t) w];
            misses.insert(misses.end(), loc_m[(size_t) w].begin(), loc_m[(size_t) w].end());
        }
        if (nj > 1 || nt > 1)
            std::sort(misses.begin(), misses.end(), [](const EgMiss& a, const EgMiss& b) { return a.at < b.at; });
    } else {
        for (int jj = 0; jj < nj; ++jj) {
            const int j = j0 + jj;
            const auto& u = uq[(size_t) jj];
            const int64_t k0 = ustart[(size_t) jj];
            const uint64_t goff = e.goff[(size_t) j];
            for (size_t i = 0; i < u.size(); ++i) {
                const int64_t k = k0 + (int64_t) i;
                const int64_t row = u[i];
                if (e.cache.on() && e.cache.get(Engram::ckey(j, row), ub.data() + (size_t) k * rb)) {
                    ++cached_cnt;
                    continue;
                }
                misses.push_back({goff + (uint64_t) row * rb, k, row, j});
            }
        }
        if (nj > 1)
            std::sort(misses.begin(), misses.end(), [](const EgMiss& a, const EgMiss& b) { return a.at < b.at; });
    }
    std::vector<EgSpan> spans;
    spans.reserve(misses.size());
    for (size_t mi = 0; mi < misses.size();) {
        const uint64_t at0 = misses[mi].at;
        const uint64_t pg0 = at0 & ~(uint64_t) 4095;
        uint64_t pg1 = (at0 + rb + 4095ull) & ~(uint64_t) 4095;
        uint32_t need = (uint32_t) (at0 + rb - pg0);
        size_t mj = mi + 1;
        while (mj < misses.size()) {
            const uint64_t at = misses[mj].at;
            const uint64_t r0 = at & ~(uint64_t) 4095;
            const uint64_t r1 = (at + rb + 4095ull) & ~(uint64_t) 4095;
            if (r0 > pg1 || r1 - pg0 > kEgSpanMax) break;   // strictly same or contiguous 4 KiB page only (0 gap bytes)
            if (r1 > pg1) pg1 = r1;
            const uint32_t nd = (uint32_t) (at + rb - pg0);
            if (nd > need) need = nd;
            ++mj;
        }
        spans.push_back({pg0, (uint32_t) (pg1 - pg0), need, (uint32_t) mi, (uint32_t) (mj - mi)});
        mi = mj;
    }

    static const bool eg_guard = [] {
        const char* ge = std::getenv("STRATA_DSV41_EG_GUARD");
        return ge && ge[0] == '1';
    }();
    // (short reads ask the guard, where one runs, without EG_GUARD too: the mapped path they had before this one did)
    const dsv41::DriveGuard* gd = eg_guard || T_tot < kEgDirectMin ? dsv41::DriveGuard::get() : nullptr;
    const int min_qd = T_tot <= 8 ? eg_decode_rows() : 0;
    if (!spans.empty() && !eg_read_spans_fast(*e.fast, e.gfd, spans, misses, ub.data(), rb, fill_flags, e, gd, eg_need, min_qd)) return false;

    // 4. Scatter codes + scales into each chunk's destination buffer via direct O(1) index (inline for small decode windows)
    constexpr int kEgScatterThreads = 16;
    const int64_t nrow = T_tot * (int64_t) nj;
    auto scatter_one = [&](int64_t q) {
        const int64_t t_abs = q / nj;
        const int jj = (int) (q % nj);
        const int j = j0 + jj;
        const size_t ci = reqs.size() == 1 ? 0u : (size_t) (std::upper_bound(c_off.begin(), c_off.end(), t_abs) - c_off.begin() - 1);
        const EgChunkReq& rq = reqs[ci];
        const int t_loc = (int) (t_abs - c_off[ci]);
        const size_t u0 = (size_t) ustart[(size_t) jj];
        uint8_t* base = rq.buf + (size_t) j * rq.cap * e.row_bytes();
        const size_t rbase = ((size_t) t_abs * (size_t) nj + (size_t) jj) * (size_t) C;
        for (int c = 0; c < C; ++c) {
            const uint8_t* src = ub.data() + (u0 + (size_t) row_u[rbase + (size_t) c]) * rb;
            uint8_t* wd = base + ((size_t) (rq.r0 + t_loc) * C + c) * D;
            uint8_t* sd = base + (size_t) rq.cap * C * D + ((size_t) (rq.r0 + t_loc) * C + c) * SB;
            if (e.iq4nl) {
                std::memcpy(wd, src, rb);
                continue;
            }
            for (int b = 0; b < SB; ++b) {
                sd[b] = src[(size_t) b * 33];
                std::memcpy(wd + (size_t) b * 32, src + (size_t) b * 33 + 1, 32);
            }
        }
    };
    if (nrow < 32) {
        for (int64_t q = 0; q < nrow; ++q) scatter_one(q);
    } else {
        const int nt = (int) std::min<int64_t>(kEgScatterThreads, nrow);
        e.fast->parallel_for(nt, [&](int w, int nw) {
            for (int64_t q = w; q < nrow; q += nw) scatter_one(q);
        });
    }
    static const bool verify = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_VERIFY");
        return v && v[0] == '1';
    }();
    if (verify) {
        size_t bad = 0;
        for (int jj = 0; jj < nj; ++jj) {
            const int j = j0 + jj;
            const auto& u = uq[(size_t) jj];
            const int64_t k0 = ustart[(size_t) jj];
            for (size_t i = 0; i < u.size(); ++i)
                bad += std::memcmp(ub.data() + (size_t) (k0 + (int64_t) i) * rb, e.w[(size_t) j] + (size_t) u[i] * rb, rb) != 0;
        }
        fprintf(stderr, "strata-x: engram fast reader check (STRATA_DSV41_EG_VERIFY): engram tables %d..%d, %zu of %lld distinct rows unlike mapped table\n",
                j0, j1 - 1, bad, (long long) nu);
    }
    eg_rows_asked += (uint64_t) T_tot * (uint64_t) nj * (uint64_t) C;
    eg_rows_read += (uint64_t) nu;
    eg_rows_cached += cached_cnt;
    return true;
}

bool Engine::Impl::eg_rows(int64_t pos0, int T, uint8_t* buf, int cap, int r0, std::string& err, int j0, int j1) {
    static const bool eg_decode_direct = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_DECODE_DIRECT");
        return !(v && v[0] == '0');
    }();
    if (eg_fast_on() && (T >= kEgDirectMin || eg_decode_direct)) {
        std::vector<EgChunkReq> one = {{pos0, T, buf, cap, r0}};
        std::string ferr;
        if (eg_rows_window(one, j0, j1, ferr)) return true;
        if (!ferr.empty()) return fail(err, ferr);   // out-of-range / validation error (not O_DIRECT fallback)
        static std::atomic<bool> said_gf{false};
        if (!said_gf.exchange(true))
            fprintf(stderr, "strata-x: fast O_DIRECT read of the GGUF engram table failed: falling back to default path\n");
    }
    const auto t_eg = clk::now();
    struct Acc {
        std::atomic<int64_t>& us;
        clk::time_point t0;
        ~Acc() { us += (int64_t) (ms_since(t0) * 1000.0); }
    } acc{us_eg_rows, t_eg};
    struct Busy {   // moex (#76): the prompt streams' issuers hold their drive reads meanwhile (Impl::eg_first)
        std::atomic<int>& n;
        explicit Busy(std::atomic<int>& b) : n(b) { n.fetch_add(1, std::memory_order_acq_rel); }
        ~Busy() { n.fetch_sub(1, std::memory_order_acq_rel); }
    } busy{eg_busy};
    const Engram& e = *eg;
    if (j1 < 0 || j1 > e.L) j1 = e.L;
    j0 = std::clamp(j0, 0, j1);
    const int nj = j1 - j0;
    if (nj <= 0) return true;
    const int M = (int) hp.eg_ngram, H = (int) hp.eg_heads, C = e.cols, D = e.dim, SB = e.dim / 32;
    // 1. the row numbers of every (position, layer in [j0, j1), column)
    std::vector<int64_t> rows((size_t) T * e.L * C);
    if (pos0 < 0 || pos0 + T > (int64_t) e.ids.size())   // the positions eg_note recorded (n_ctx of them)
        return fail(err, "engram rows for positions " + std::to_string(pos0) + ".." + std::to_string(pos0 + T - 1) + " past the context");
    for (int t = 0; t < T; ++t) {
        const int64_t p = pos0 + t;
        int64_t slot[16];
        bool blocked = false;
        for (int sh = 0; sh < M; ++sh) {
            const int32_t src = p >= sh ? e.ids[(size_t) (p - sh)] : e.ids[0];
            blocked = blocked || p < sh || src == Engram::kDead;
            slot[sh] = blocked ? hp.eg_pad : src;
        }
        for (int j = j0; j < j1; ++j) {
            const int64_t* mul = &hp.eg_mul[(size_t) j * M];
            int64_t rolling = slot[0] * mul[0];
            for (int g = 1; g < M; ++g) {
                rolling ^= slot[g] * mul[g];
                for (int h = 0; h < H; ++h) {
                    const int c = (g - 1) * H + h;
                    const int64_t pr = hp.eg_primes[(size_t) j * C + c];
                    int64_t r = rolling % pr;
                    if (r < 0) r += pr;
                    const int64_t row = hp.eg_offsets[(size_t) j * C + c] + r;
                    if (row < 0 || row >= hp.eg_rows[(size_t) j]) return fail(err, "engram row out of range");
                    rows[((size_t) t * e.L + j) * C + c] = row;
                }
            }
        }
    }
    // 2'. a prompt chunk (T >= kEgDirectMin) with the tables open O_DIRECT: every row read from its 4 KB page by kEgThreads
    //    threads at once - the same bytes as the mapped copy below, so the same rows.  The mapped reads' page faults ran at
    //    ~18K a second (a 44K-token prompt waited 118 s for its rows, 2026-10-19); a row never crosses a page (D and SB divide
    //    4096), a table's last page may be short (a short read at its end is fine: the row ends before it)
    constexpr int kEgThreads = 32;
    // 2'mx8. moex (DSV41_PLAN §73): the GGUF's MXFP8 table (STRATA_DSV41_ENGRAM_GGUF, or the set's own) in a prompt chunk - each
    //    layer's distinct rows (an n-gram that repeats in the chunk asks for the same row) read once by kEgThreads threads,
    //    O_DIRECT, a row's rb bytes from its one or two 4 KB pages; then each position's rows split into codes and scales as put()
    //    splits them - the same bytes in the same places.  The mapped reads (MADV_RANDOM: one page a fault, a window of rows asked
    //    ahead) made a cold 16K read wait 5.5-7.4 s for its rows.  STRATA_DSV41_EG_GGUF_DIRECT=0: the mapped reads
    const bool eg_gguf_direct = eg_gguf_direct_on();
    if (j1 < 0 || j1 > e.L) j1 = e.L;
    j0 = std::clamp(j0, 0, j1);
    if (e.mx8 && e.gfd >= 0 && eg_gguf_direct && T >= kEgDirectMin) {
        const size_t rb = e.rb;
        std::vector<std::vector<int64_t>> uq((size_t) e.L);
        std::vector<int64_t> ustart((size_t) e.L + 1, 0);
        for (int j = 0; j < e.L; ++j) {
            auto& u = uq[(size_t) j];
            if (j < j0 || j >= j1) {   // (moex #147: not this call's layers - none of their rows)
                ustart[(size_t) j + 1] = ustart[(size_t) j];
                continue;
            }
            u.resize((size_t) T * C);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < C; ++c) u[(size_t) t * C + c] = rows[((size_t) t * e.L + j) * C + c];
            std::sort(u.begin(), u.end());
            u.erase(std::unique(u.begin(), u.end()), u.end());
            ustart[(size_t) j + 1] = ustart[(size_t) j] + (int64_t) u.size();
        }
        const int64_t nu = ustart[(size_t) e.L];
        std::vector<uint8_t> ub((size_t) nu * rb);   // the distinct rows, layer after layer
        std::atomic<bool> bad{false};
        std::atomic<uint64_t> cached{0};   // moex: of them, the row cache's (Engram::cache)
        // (... and whether this chunk fills it: one inside the call's tail, or its last - Impl::eg_fill_from, eg_fill_end)
        const bool fill_dir = pos0 >= eg_fill_from.load(std::memory_order_relaxed) || pos0 + T >= eg_fill_end.load(std::memory_order_relaxed);
        {
            static const bool eg_guard = [] {
                const char* ge = std::getenv("STRATA_DSV41_EG_GUARD");
                return ge && ge[0] == '1';
            }();
            const dsv41::DriveGuard* gd = eg_guard ? dsv41::DriveGuard::get() : nullptr;
            std::vector<std::thread> th;
            const int nt = (int) std::min<int64_t>(kEgThreads, std::max<int64_t>(1, nu));
            std::atomic<int64_t> next_k{0};
            for (int w = 0; w < nt; ++w)
                th.emplace_back([&, w] {
                    uint8_t* page = static_cast<uint8_t*>(std::aligned_alloc(4096, 8192));   // O_DIRECT's aligned buffer
                    if (!page) {
                        bad = true;
                        return;
                    }
                    int j = 0;
                    uint64_t hit = 0;
                    auto fetch_row = [&](int64_t k) -> bool {
                        while (k >= ustart[(size_t) j + 1]) ++j;
                        const int64_t row = uq[(size_t) j][(size_t) (k - ustart[(size_t) j])];
                        uint8_t* dst = ub.data() + (size_t) k * rb;
                        if (e.cache.on() && e.cache.get(Engram::ckey(j, row), dst)) {
                            ++hit;
                            return true;
                        }
                        const uint64_t at = e.goff[(size_t) j] + (uint64_t) row * rb, pg = at & ~(uint64_t) 4095;
                        const size_t need = (size_t) (at - pg) + rb, len = need <= 4096 ? 4096 : 8192;
                        const ssize_t got = pread(e.gfd, page, len, (off_t) pg);
                        if (got < (ssize_t) need) {   // (a short read past the end of the file is fine: the row ends before it)
                            bad = true;
                            return false;
                        }
                        std::memcpy(dst, page + (at - pg), rb);
                        if (e.cache.on() && fill_dir) e.cache.put(Engram::ckey(j, row), dst);
                        return true;
                    };
                    if (!gd) {
                        for (int64_t k = w; k < nu && !bad.load(std::memory_order_relaxed); k += nt)
                            if (!fetch_row(k)) break;
                    } else {
                        for (;;) {
                            if (bad.load(std::memory_order_relaxed)) break;
                            // During DriveGuard slow mode, worker 0 keeps draining the shared queue at depth 1 while other workers
                            // pause and exit once next_k >= nu (preventing static-stride stalls when slow mode activates).
                            if (w > 0 && gd->readers() <= 1) {
                                if (next_k.load(std::memory_order_relaxed) >= nu) break;
                                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                                continue;
                            }
                            const int64_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                            if (k >= nu) break;
                            if (!fetch_row(k)) break;
                        }
                    }
                    cached.fetch_add(hit, std::memory_order_relaxed);
                    std::free(page);
                });
            for (auto& x : th) x.join();
        }
        if (!bad) {
            std::vector<std::thread> th;
            const int64_t nrow = (int64_t) T * e.L;
            const int nt = (int) std::min<int64_t>(kEgThreads, nrow);
            for (int w = 0; w < nt; ++w)
                th.emplace_back([&, w] {
                    for (int64_t q = w; q < nrow; q += nt) {
                        const int t = (int) (q / e.L), j = (int) (q % e.L);
                        if (j < j0 || j >= j1) continue;   // (moex #147)
                        const auto& u = uq[(size_t) j];
                        uint8_t* base = buf + (size_t) j * cap * e.row_bytes();
                        for (int c = 0; c < C; ++c) {
                            const int64_t row = rows[((size_t) t * e.L + j) * C + c];
                            const size_t i = (size_t) (std::lower_bound(u.begin(), u.end(), row) - u.begin());
                            const uint8_t* src = ub.data() + ((size_t) ustart[(size_t) j] + i) * rb;
                            uint8_t* wd = base + ((size_t) (r0 + t) * C + c) * D;
                            uint8_t* sd = base + (size_t) cap * C * D + ((size_t) (r0 + t) * C + c) * SB;
                            if (e.iq4nl) {   // (put()'s copy: the IQ4_NL row as it is)
                                std::memcpy(wd, src, rb);
                                continue;
                            }
                            for (int b = 0; b < SB; ++b) {   // (put()'s split)
                                sd[b] = src[(size_t) b * 33];
                                std::memcpy(wd + (size_t) b * 32, src + (size_t) b * 33 + 1, 32);
                            }
                        }
                    }
                });
            for (auto& x : th) x.join();
            eg_rows_asked += (uint64_t) T * (j1 - j0) * C;
            eg_rows_read += (uint64_t) nu;
            eg_rows_cached += cached.load(std::memory_order_relaxed);
            return true;
        }
        static std::atomic<bool> said_g{false};
        if (!said_g.exchange(true)) fprintf(stderr, "strata-x: an O_DIRECT read of the GGUF engram table failed: the mapped reads take over\n");
    }
    // 2''. moex (DSV41_BACKLOG #59, opt-in STRATA_DSV41_EG_READER=1): a prompt chunk through the n-gram reader - per layer one
    //     ticket for its rows and one for their scales, each row landing where the mapped copy puts it (a layer's T x C rows,
    //     then their scales, are consecutive in the buffer).  STRATA_DSV41_EG_VERIFY=1 compares every row with the mapped
    //     tables.  A failed read: the mapped copy below writes every row again
    // (this and the two paths after it: the layers [j0, j1) alone, as above - step 1 computed no other layer's rows)
    if (T >= kEgDirectMin && !e.rd_w.empty()) {
        std::vector<std::vector<uint32_t>> rr((size_t) e.L, std::vector<uint32_t>((size_t) T * C));
        for (int t = 0; t < T; ++t)
            for (int j = j0; j < j1; ++j)
                for (int c = 0; c < C; ++c) rr[(size_t) j][(size_t) t * C + c] = (uint32_t) rows[((size_t) t * e.L + j) * C + c];
        std::vector<strata::ngram::PleReader::Ticket> tw((size_t) e.L), ts((size_t) e.L);
        for (int j = j0; j < j1; ++j) {
            uint8_t* base = buf + (size_t) j * cap * e.row_bytes();
            tw[(size_t) j] = e.rd_w[(size_t) j]->issue(rr[(size_t) j].data(), rr[(size_t) j].size(), base + (size_t) r0 * C * D);
            ts[(size_t) j] = e.rd_s[(size_t) j]->issue(rr[(size_t) j].data(), rr[(size_t) j].size(),
                                                       base + (size_t) cap * C * D + (size_t) r0 * C * SB);
        }
        bool ok = true;
        std::string re;
        for (int j = j0; j < j1; ++j) {   // every ticket collected, whatever failed: the buffer is the caller's after this
            ok = e.rd_w[(size_t) j]->collect(tw[(size_t) j], re) && ok;
            ok = e.rd_s[(size_t) j]->collect(ts[(size_t) j], re) && ok;
        }
        if (ok) {
            static const bool verify = [] {
                const char* v = std::getenv("STRATA_DSV41_EG_VERIFY");
                return v && v[0] == '1';
            }();
            if (verify) {
                size_t bad = 0;
                for (int t = 0; t < T; ++t)
                    for (int j = j0; j < j1; ++j) {
                        const uint8_t* base = buf + (size_t) j * cap * e.row_bytes();
                        for (int c = 0; c < C; ++c) {
                            const int64_t row = rows[((size_t) t * e.L + j) * C + c];
                            bad += std::memcmp(base + ((size_t) (r0 + t) * C + c) * D, e.w[(size_t) j] + (size_t) row * D, (size_t) D) != 0 ||
                                   std::memcmp(base + (size_t) cap * C * D + ((size_t) (r0 + t) * C + c) * SB,
                                               e.s[(size_t) j] + (size_t) row * SB, (size_t) SB) != 0;
                        }
                    }
                fprintf(stderr, "strata-x: engram reader check (STRATA_DSV41_EG_VERIFY): positions %lld..%lld, %zu of %lld rows "
                                "unlike the mapped tables\n",
                        (long long) pos0, (long long) (pos0 + T - 1), bad, (long long) T * nj * C);
            }
            return true;
        }
        static std::atomic<bool> said_rd{false};
        if (!said_rd.exchange(true))
            fprintf(stderr, "strata-x: the engram tables' n-gram reader failed (%s): the mapped reads take over\n", re.c_str());
    }
    bool direct = T >= kEgDirectMin;
    for (int j = 0; j < e.L && direct; ++j) direct = e.wfd[(size_t) j] >= 0 && e.sfd[(size_t) j] >= 0;
    // moex (DSV41_BACKLOG #103), opt-in STRATA_DSV41_EG_DEDUP=1: the direct path with each layer's rows of the chunk read once
    // (sorted and deduplicated - an n-gram that repeats in the chunk asks for the same row; dsx's prefill.rs:723) and the
    // scales copied from the mapped tables instead of read O_DIRECT: those pages stay in the page cache (EG_SCALES_PRELOAD
    // fills it), where every O_DIRECT read took the drive again - half of the 96 requests a position was the scales, each
    // 4 KB page re-read for every chunk.  The same bytes in the same places: the same rows
    static const bool eg_dedup = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_DEDUP");
        return v && v[0] == '1';
    }();
    if (direct && eg_dedup) {
        std::vector<std::vector<int64_t>> uq((size_t) e.L);
        std::vector<std::vector<uint8_t>> ub((size_t) e.L);
        std::vector<int64_t> ustart((size_t) e.L + 1, 0);
        for (int j = 0; j < e.L; ++j) {
            auto& u = uq[(size_t) j];
            if (j < j0 || j >= j1) {
                ustart[(size_t) j + 1] = ustart[(size_t) j];
                continue;
            }
            u.resize((size_t) T * C);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < C; ++c) u[(size_t) t * C + c] = rows[((size_t) t * e.L + j) * C + c];
            std::sort(u.begin(), u.end());
            u.erase(std::unique(u.begin(), u.end()), u.end());
            ub[(size_t) j].resize(u.size() * (size_t) D);
            ustart[(size_t) j + 1] = ustart[(size_t) j] + (int64_t) u.size();
        }
        const int64_t nu = ustart[(size_t) e.L];
        std::atomic<bool> bad{false};
        {   // the distinct rows, each from its 4 KB page
            std::vector<std::thread> th;
            const int nt = (int) std::min<int64_t>(kEgThreads, nu);
            for (int w = 0; w < nt; ++w)
                th.emplace_back([&, w] {
                    uint8_t* page = static_cast<uint8_t*>(std::aligned_alloc(4096, 4096));
                    if (!page) {
                        bad = true;
                        return;
                    }
                    for (int64_t k = w; k < nu && !bad.load(std::memory_order_relaxed); k += nt) {
                        int j = 0;
                        while (k >= ustart[(size_t) j + 1]) ++j;
                        const int64_t i = k - ustart[(size_t) j], row = uq[(size_t) j][(size_t) i];
                        const uint64_t at = (uint64_t) row * D, pg = at & ~(uint64_t) 4095;
                        const ssize_t got = pread(e.wfd[(size_t) j], page, 4096, (off_t) pg);
                        if (got < (ssize_t) (at - pg + D)) {
                            bad = true;
                            break;
                        }
                        std::memcpy(ub[(size_t) j].data() + (size_t) i * D, page + (at - pg), (size_t) D);
                    }
                    std::free(page);
                });
            for (auto& x : th) x.join();
        }
        if (!bad) {   // each position's rows from the distinct ones, its scales from the mapped tables (in parallel: a scale page
                      // not in the page cache faults in once)
            std::vector<std::thread> th;
            const int64_t nrow = (int64_t) T * e.L;
            const int nt = (int) std::min<int64_t>(kEgThreads, nrow);
            for (int w = 0; w < nt; ++w)
                th.emplace_back([&, w] {
                    for (int64_t q = w; q < nrow; q += nt) {
                        const int t = (int) (q / e.L), j = (int) (q % e.L);
                        if (j < j0 || j >= j1) continue;
                        const auto& u = uq[(size_t) j];
                        uint8_t* base = buf + (size_t) j * cap * e.row_bytes();
                        for (int c = 0; c < C; ++c) {
                            const int64_t row = rows[((size_t) t * e.L + j) * C + c];
                            const size_t i = (size_t) (std::lower_bound(u.begin(), u.end(), row) - u.begin());
                            std::memcpy(base + ((size_t) (r0 + t) * C + c) * D, ub[(size_t) j].data() + i * D, (size_t) D);
                            std::memcpy(base + (size_t) cap * C * D + ((size_t) (r0 + t) * C + c) * SB, e.s[(size_t) j] + (size_t) row * SB,
                                        (size_t) SB);
                        }
                    }
                });
            for (auto& x : th) x.join();
            eg_rows_asked += (uint64_t) T * nj * C;
            eg_rows_read += (uint64_t) nu;
            return true;
        }
        static std::atomic<bool> said_dd{false};
        if (!said_dd.exchange(true)) fprintf(stderr, "strata-x: an O_DIRECT read of the engram tables failed: the mapped reads take over\n");
        direct = false;   // (the mapped copy below writes every row again)
    }
    if (direct) {
        const int64_t per = (int64_t) nj * C * 2;   // reads a position takes: each layer's C rows and their C scales
        const int64_t total = (int64_t) T * per;
        std::atomic<bool> bad{false};
        std::vector<std::thread> th;
        const int nt = (int) std::min<int64_t>(kEgThreads, total);
        for (int w = 0; w < nt; ++w)
            th.emplace_back([&, w] {
                uint8_t* page = static_cast<uint8_t*>(std::aligned_alloc(4096, 4096));   // O_DIRECT's aligned buffer
                if (!page) {
                    bad = true;
                    return;
                }
                for (int64_t k = w; k < total && !bad.load(std::memory_order_relaxed); k += nt) {
                    const int t = (int) (k / per);
                    const int64_t rem = k % per;
                    const int j = j0 + (int) (rem / (C * 2)), c = (int) ((rem / 2) % C);
                    const bool scale = (rem & 1) != 0;
                    const int64_t row = rows[((size_t) t * e.L + j) * C + c];
                    const size_t len = scale ? (size_t) SB : (size_t) D;
                    const uint64_t at = (uint64_t) row * len, pg = at & ~(uint64_t) 4095;
                    const ssize_t got = pread(scale ? e.sfd[(size_t) j] : e.wfd[(size_t) j], page, 4096, (off_t) pg);
                    if (got < (ssize_t) (at - pg + len)) {
                        bad = true;
                        break;
                    }
                    uint8_t* base = buf + (size_t) j * cap * e.row_bytes();
                    uint8_t* dst = scale ? base + (size_t) cap * C * D + ((size_t) (r0 + t) * C + c) * SB
                                         : base + ((size_t) (r0 + t) * C + c) * D;
                    std::memcpy(dst, page + (at - pg), len);
                }
                std::free(page);
            });
        for (auto& x : th) x.join();
        if (!bad) return true;
        // a failed O_DIRECT read: the mapped copy below writes every row again
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) fprintf(stderr, "strata-x: an O_DIRECT read of the engram tables failed: the mapped reads take over\n");
    }
    // 2. every row's pages asked for at once (the mappings are MADV_RANDOM: a fault reads only its page, one at a time), so
    //    the NVMe serves them in parallel; rows already in the page cache cost nothing here
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    auto want = [&](const uint8_t* a, size_t len) {
        const uintptr_t b = (uintptr_t) a & ~(pg - 1), end = ((uintptr_t) a + len + pg - 1) & ~(pg - 1);
        madvise((void*) b, end - b, MADV_WILLNEED);
    };
    // a row's pages asked for, and the row copied to wd (its D code bytes) and sd (its SB scales): the pack's tables hold
    // the two apart; a GGUF's MXFP8 table (STRATA_DSV41_ENGRAM_GGUF) holds them together, SB blocks of [e8m0, 32 codes] -
    // split here, so the same bytes land in the same places
    auto ask = [&](int j, int64_t row) {
        if (e.mx8) {
            // (moex: a decode window asks for no page of a row the cache holds - a prompt chunk's own puts, hundreds of
            // thousands before its copies, could evict such a row, which would then fault in one page at a time)
            if (T <= kTmax && e.cache.on() && e.cache.has(Engram::ckey(j, row))) return;
            want(e.w[(size_t) j] + (size_t) row * e.rb, e.rb);
        } else {
            want(e.w[(size_t) j] + (size_t) row * D, (size_t) D);
            want(e.s[(size_t) j] + (size_t) row * SB, (size_t) SB);
        }
    };
    // moex: a GGUF row through the row cache - the cache's copy, else the mapping's (its page faulted in), kept there by a
    // decode window (T <= kTmax) or a prompt chunk that may fill it (Impl::eg_fill_from: the mapped reads are a prompt chunk's too
    // when its O_DIRECT path is off or failed)
    const bool fill = T <= kTmax || pos0 >= eg_fill_from.load(std::memory_order_relaxed) ||
                      pos0 + T >= eg_fill_end.load(std::memory_order_relaxed);
    auto gguf_row = [&](int j, int64_t row, uint8_t* tmp) -> const uint8_t* {
        const uint8_t* src = e.w[(size_t) j] + (size_t) row * e.rb;
        if (!e.cache.on()) return src;
        if (e.cache.get(Engram::ckey(j, row), tmp)) return tmp;
        if (!fill) return src;
        std::memcpy(tmp, src, e.rb);   // (its page faulted in here, outside the cache's lock - a fault under a set's lock would
        e.cache.put(Engram::ckey(j, row), tmp);   // hold every thread that wants that set)
        return tmp;
    };
    auto put = [&](int j, int64_t row, uint8_t* wd, uint8_t* sd) {
        uint8_t tmp[kEgRowMax];
        if (e.iq4nl) {   // moex: the IQ4_NL row as it is, into the codes' place (Stage::engram dequantizes it)
            std::memcpy(wd, gguf_row(j, row, tmp), e.rb);
        } else if (e.mx8) {
            const uint8_t* src = gguf_row(j, row, tmp);
            for (int b = 0; b < SB; ++b) {
                sd[b] = src[(size_t) b * 33];
                std::memcpy(wd + (size_t) b * 32, src + (size_t) b * 33 + 1, 32);
            }
        } else {
            std::memcpy(wd, e.w[(size_t) j] + (size_t) row * D, (size_t) D);
            std::memcpy(sd, e.s[(size_t) j] + (size_t) row * SB, (size_t) SB);
        }
    };
    // 2'''. moex (DSV41_PLAN §18), opt-in STRATA_DSV41_EG_WINDOW=W: the rows asked for at most W ahead of the copies, so the
    //    drive's queue holds at most W rows' pages (all of a chunk's at once - 8K tokens, 786K pages - filled it to ~1,000
    //    requests, and the drive's slow mode served them at ~1,000 a second, 2026-10-21); the drive guard's level lowers W (its
    //    floor: 1, the copies' faults one page at a time).  The same rows copied in the same order: the same bytes.  A cold
    //    8K-token chunk with the scales cached: 7.41 s at 1,024 rows against 9.61 s all at once (eg_fetch_bench.py)
    static const int eg_window = [] {
        const char* v = std::getenv("STRATA_DSV41_EG_WINDOW");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    if (const dsv41::DriveGuard* gd = dsv41::DriveGuard::get(); eg_window > 0 || gd) {
        // Honor [j0, j1) strictly so Phase 1 (layer 1) and Phase 2 (layer 14) touch disjoint slices without racing GPU 0.
        const int64_t nrow = (int64_t) T * nj * C;
        int64_t asked = 0;   // rows asked for so far
        for (int64_t q = 0; q < nrow; ++q) {
            int64_t W = eg_window > 0 ? eg_window : INT64_MAX;
            if (gd) W = std::min<int64_t>(W, gd->eg_rows());
            // moex (DSV41_PLAN §75, DSV41_BACKLOG #147): a decode window's rows (T <= 8: 48 rows a token) below the guard's
            // level 3 - 32 pages in flight, not its 1 / 4 / 16.
            if (T <= 8 && W < eg_decode_rows()) W = eg_decode_rows();
            if (W < 32 && eg_urgent && eg_need.load(std::memory_order_relaxed) > 0) W = std::min<int64_t>(eg_window > 0 ? eg_window : INT64_MAX, 32);
            if (W > 1) {
                for (const int64_t lim = std::min<int64_t>(nrow, q + W); asked < lim; ++asked) {
                    const int aj = j0 + (int) ((asked / C) % nj), ac = (int) (asked % C);
                    const int64_t at = asked / ((int64_t) nj * C);
                    ask(aj, rows[((size_t) at * e.L + aj) * C + ac]);
                }
            } else {
                asked = std::max(asked, q + 1);   // the copy below faults its two pages, one at a time
            }
            const int j = j0 + (int) ((q / C) % nj), c = (int) (q % C);
            const int64_t t = q / ((int64_t) nj * C), row = rows[((size_t) t * e.L + j) * C + c];
            uint8_t* base = buf + (size_t) j * cap * e.row_bytes();
            put(j, row, base + ((size_t) (r0 + t) * C + c) * D, base + (size_t) cap * C * D + ((size_t) (r0 + t) * C + c) * SB);
        }
        return true;
    }
    for (int t = 0; t < T; ++t)
        for (int j = j0; j < j1; ++j)
            for (int c = 0; c < C; ++c) ask(j, rows[((size_t) t * e.L + j) * C + c]);
    // 3. the copies (per engram layer j in [j0, j1): the weights of cap x cols rows, then their scales)
    for (int t = 0; t < T; ++t)
        for (int j = j0; j < j1; ++j) {
            uint8_t* wdst = buf + (size_t) j * cap * e.row_bytes() + (size_t) (r0 + t) * C * D;
            uint8_t* sdst = buf + (size_t) j * cap * e.row_bytes() + (size_t) cap * C * D + (size_t) (r0 + t) * C * SB;
            for (int c = 0; c < C; ++c) put(j, rows[((size_t) t * e.L + j) * C + c], wdst + (size_t) c * D, sdst + (size_t) c * SB);
        }
    return true;
}

void Engine::Impl::eg_help_arm(Stage& g) {
    EgHelper& h = *eg_help;
    std::lock_guard<std::mutex> lk(h.mu);
    const uint32_t v = ++g.host_egf;   // this window's wait passes at v (release_gpu_waits takes the device's count after a failure)
    if (h.phase1_seq.load(std::memory_order_acquire) >= h.seq) {   // Phase 1 ended: layer 1 rows are in, or it failed (no word)
        if (h.phase1_ok) {
            std::atomic_thread_fence(std::memory_order_release);
            *g.db_egf = v;
        }
        h.arm = false;
    } else {
        h.ring_ptr = g.db_egf;
        h.ring_val = v;
        h.arm_seq = h.seq;
        h.arm = true;
    }
}

void Engine::Impl::eg_help_post(int64_t pos0, int T, uint8_t* buf, int cap, int r0, bool phase1_only) {
    EgHelper& h = *eg_help;
    {
        std::lock_guard<std::mutex> lk(h.mu);
        h.pos0 = pos0;
        h.T = T;
        h.buf = buf;
        h.cap = cap;
        h.r0 = r0;
        h.phase1_only = phase1_only;
        ++h.seq;
    }
    h.cv.notify_one();
}

bool Engine::Impl::eg_help_wait_phase1(std::string& err) {
    if (!eg_help) return true;
    EgHelper& h = *eg_help;
    std::unique_lock<std::mutex> lk(h.mu);
    const uint64_t want = h.seq;
    if (h.phase1_seq.load(std::memory_order_acquire) < want)
        h.done_cv.wait(lk, [&] { return h.phase1_seq.load(std::memory_order_acquire) >= want; });
    if (!h.phase1_ok) return fail(err, h.phase1_err);
    return true;
}

bool Engine::Impl::eg_help_wait(std::string& err) {
    if (!eg_help) return true;
    EgHelper& h = *eg_help;
    std::unique_lock<std::mutex> lk(h.mu);
    const uint64_t want = h.seq;
    if (h.done_seq.load(std::memory_order_acquire) < want)
        h.done_cv.wait(lk, [&] { return h.done_seq.load(std::memory_order_acquire) >= want; });
    if (!h.ok) return fail(err, h.err);
    return true;
}

void Engine::Impl::eg_help_stop() {
    if (!eg_help) return;
    {
        std::lock_guard<std::mutex> lk(eg_help->mu);
        eg_help->stop = true;
    }
    eg_help->cv.notify_one();
    if (eg_help->th.joinable()) eg_help->th.join();
    eg_help.reset();
}

bool Stage::eg_pr_grow(int rows, std::string& err) {
    if (rows <= eg_pr_cap) return true;
    cudaSetDevice(dev);
    cudaStreamSynchronize(s);   // the old buffer may still be read
    if (eg_pr_h) cudaFreeHost(eg_pr_h);
    eg_pr_h = eg_pr_d = nullptr;
    eg_pr_cap = 0;
    const size_t bytes = (size_t) m.eg->L * rows * m.eg->row_bytes();
    if (cudaHostAlloc((void**) &eg_pr_h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &eg_pr_d, eg_pr_h, 0) != cudaSuccess)
        return m.fail(err, "the engram's prompt buffer");
    eg_pr_cap = rows;
    return true;
}

bool Stage::eg_nx_grow(int rows, std::string& err) {   // moex (DSV41_BACKLOG #51): the second buffer, as eg_pr_grow
    if (rows <= eg_nx_cap) return true;
    if (eg_nx.valid()) eg_nx.get();   // a fetch into the old buffer is waited out first
    cudaSetDevice(dev);
    cudaStreamSynchronize(s);
    if (eg_nx_h) cudaFreeHost(eg_nx_h);
    eg_nx_h = eg_nx_d = nullptr;
    eg_nx_cap = 0;
    const size_t bytes = (size_t) m.eg->L * rows * m.eg->row_bytes();
    if (cudaHostAlloc((void**) &eg_nx_h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &eg_nx_d, eg_nx_h, 0) != cudaSuccess)
        return m.fail(err, "the engram's second prompt buffer");
    eg_nx_cap = rows;
    return true;
}

/// model.py Engram.forward before layer il's mixes, rows [r0, r0 + T) of the streams: the rows dequantized (into datt, free
/// before the attention), wkv (into dq) as [key (hc, n) | value (n)], then the gate and the write (dsv41_engram_gate).
void Stage::engram_rows(int il, int r0, int T, const uint8_t* buf_d, int cap, float* att, float* kv) {
    const int j = m.eg_index(il);
    const Engine::Impl::Engram& e = *m.eg;
    const int n = (int) hp.n_embd, hc = (int) hp.hc, C = e.cols, D = e.dim, CD = C * D;
    const uint8_t* w = buf_d + (size_t) j * cap * e.row_bytes() + (size_t) (eg_rbase + r0) * CD;
    const uint8_t* sc = buf_d + (size_t) j * cap * e.row_bytes() + (size_t) cap * CD + (size_t) (eg_rbase + r0) * C * (D / 32);
    const Layer& l = L[(size_t) il];
    if (e.iq4nl) dsv41_engram_dequant_iq4nl(w, (size_t) D, att, (int64_t) T * C, D, s);   // (moex: each row in its D-byte place)
    else dsv41_engram_dequant(w, sc, att, (int64_t) T * C, D, s);
    probe("eg_emb", il, att, CD);
    if (pj_needs_q(l.eg_wkv)) quant(att, xq, CD, T);   // (moex §75: pj's only reader here)
    pj(l.eg_wkv, att, xq, kv, T);
    probe("eg_kv", il, kv, (int64_t) (hc + 1) * n);
}

void Stage::engram(int il, int r0, int T, const uint8_t* buf_d, int cap, const float* kv_pre) {
    const int j = m.eg_index(il);
    const Engine::Impl::Engram& e = *m.eg;
    const int n = (int) hp.n_embd, hc = (int) hp.hc;
    float* Rr = R + (size_t) r0 * hc * n;
    if (!kv_pre) engram_rows(il, r0, T, buf_d, cap, datt, dq);
    dsv41_engram_gate(Rr, kv_pre ? kv_pre : dq, e.qk[(size_t) j], rms_eps(), n, hc, T, s);
    probe("eg_out", il, Rr, n, hc);
}

// ------------------------------------------------------------------ the attention half

void Stage::v41_pre_reset(int T) { dsv41_pre_onehot(cpre, T, s); }

namespace {
float half_bits(uint16_t h) {   // IEEE half -> float (the index-key cache's storage, __float2half_rn)
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t f;
    if (ex == 0) {
        if (man == 0) f = sign;
        else {   // subnormal: normalize
            int e = -1;
            uint32_t mm = man;
            do { ++e; mm <<= 1; } while (!(mm & 0x400u));
            f = sign | ((uint32_t) (127 - 15 - e) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (ex == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((ex + 127 - 15) << 23) | (man << 13);
    float out;
    std::memcpy(&out, &f, sizeof out);
    return out;
}
}  // namespace

/// The deep check of the selection (the audit of 2026-10-19, #36b: the candidate filter and the top-k past 16K positions had
/// never been compared with model.py): for one decode row at pos0, what the index owner `il` selected from - its source's index
/// keys, rows [0, n_vis) of the FP16 cache; its scores (after the candidate mask on a narrowed layer); its candidate bits as
/// int32 words - so moex/tools/dsv41/check_selection.py can redo select_candidate_blocks and the top-k in numpy on the engine's
/// own inputs.  Only with a recorder, and only the records its --match names (the cache is ~n_vis x 128 values).
void Stage::dump_selection(int il, int ratio, const uint16_t* lcache, int srows, const uint8_t* cand, int cbytes, int64_t pos0) {
    const int ID = (int) hp.idx_dim;
    const int64_t n_vis = std::min<int64_t>((pos0 + 1) / std::max(1, ratio), srows);
    if (n_vis <= 0) return;
    cudaStreamSynchronize(s);
    if (m.rec->wants("idx_kc", il) && kv_pack()) {   // (moex, #104) the packed keys as the kernels read them
        const size_t rb = dsv41_pack_row_bytes(ID, 32);
        std::vector<uint8_t> pk((size_t) n_vis * rb);
        cudaMemcpy(pk.data(), lcache, pk.size(), cudaMemcpyDeviceToHost);
        std::vector<float> f((size_t) (n_vis * ID));
        for (int64_t j = 0; j < n_vis; ++j)
            for (int d = 0; d < ID; ++d) {
                const uint8_t* row = pk.data() + (size_t) j * rb;
                const uint32_t c = (row[d / 2] >> (4 * (d & 1))) & 15u, mg = c & 7u;
                const float a = mg < 4u ? 0.5f * (float) mg : mg == 7u ? 6.0f : (float) (mg - 2u);
                uint32_t sb = (uint32_t) row[ID / 2 + d / 32] << 23;
                float sc;
                std::memcpy(&sc, &sb, sizeof sc);
                f[(size_t) j * ID + d] = __half2float(__float2half_rn(((c & 8u) ? -a : a) * sc));
            }
        m.rec->f32("idx_kc", il, f.data(), ID, n_vis);
    } else if (m.rec->wants("idx_kc", il)) {
        std::vector<uint16_t> hv((size_t) (n_vis * ID));
        cudaMemcpy(hv.data(), lcache, hv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> f(hv.size());
        for (size_t i = 0; i < hv.size(); ++i) f[i] = half_bits(hv[i]);
        m.rec->f32("idx_kc", il, f.data(), ID, n_vis);
    }
    if (m.rec->wants("idx_score", il)) {
        std::vector<float> sc((size_t) n_vis);
        cudaMemcpy(sc.data(), dscore, sc.size() * sizeof(float), cudaMemcpyDeviceToHost);   // row 0 (T == 1)
        m.rec->f32("idx_score", il, sc.data(), n_vis);
    }
    if (m.rec->wants("idx_cand", il) && cand) {
        std::vector<int32_t> w((size_t) (cbytes + 3) / 4, 0);
        cudaMemcpy(w.data(), cand, (size_t) cbytes, cudaMemcpyDeviceToHost);
        m.rec->i32("idx_cand", il, w.data(), (int64_t) w.size());
    }
}

/// The read-ahead's guess (DSV41_PLAN 5 C.3, measured on the oracle: 65% of the next layer's experts at 65% precision): this
/// layer's FFN rows normed with the next layer's FFN norm, the next layer's router and its top-k with its bias - the same rule
/// as its real routing - and the ids copied into mapped memory before the doorbell, so the host reads them with the routing.
/// moex (DSV41_PLAN §23): with the route bias (STRATA_DSV41_ROUTE_BIAS) its penalty too, as the decode's routing has it -
/// without it the guess was the release's routing, whose SSD experts the biased routing mostly passes over
void Stage::ahead_compute(int il, int T) {
    const int t = (int) m.ahead_target(il);   // (§27: the target MoE layer ahead; Mistral 5 hops GDP + no-FFN blocks)
    const Layer& nl = L[(size_t) t];
    const int n = (int) hp.n_embd, E = (int) hp.E_of(t), k = (int) hp.k_of(t);
    if (hp.arch == Arch::mistral5 && nl.m5_sc_norm && nl.m5_sc_wr_read)
        m5_wide_read_rms(R, nl.m5_sc_wr_read.f(), nl.m5_sc_norm.f(), apred_x, T, n, (int) hp.hc, hp.rms_eps, s);
    else
        rms_norm(cur, nl.ffn_norm.f(), apred_x, T, n, rms_eps(), s);
    gemv_dt(nl.gate_inp, apred_x, apred_logits, n, E, T);
    if (hp.arch == Arch::bailingmoe3) {
        bailingmoe3_route_w(apred_logits, nl.probs_b ? nl.probs_b.f() : nullptr, E, k,
                            (int) hp.n_exp_group, (int) hp.n_exp_group_used, hp.ew_norm, hp.ew_scale,
                            apred_ids, apred_wts, T, s, m.route_pen_for(t));
    } else if (hp.arch == Arch::mistral5) {
        m5_route(apred_logits, nl.probs_b ? nl.probs_b.f() : nullptr, m.route_pen_for(t),
                 apred_ids, apred_wts, E, k, T, hp.ew_scale, hp.m5_bias_on_logits, s);
    } else if (hp.arch == Arch::inkling2) {
        inkling2_route(apred_logits, nl.probs_b ? nl.probs_b.f() : nullptr, E, k, hp.ew_scale,
                       apred_ids, apred_wts, T, s, m.route_pen_for(t));
    } else {
        dsv4_route(apred_logits, nl.probs_b ? nl.probs_b.f() : nullptr, nullptr, E, k, hp.ew_scale, apred_ids, apred_wts, T, s,
                   m.route_pen_for(t), true);
    }
}

void Stage::ahead_predict(int il, int T) {
    ahead_compute(il, T);
    store_mapped(reinterpret_cast<const float*>(apred_ids), reinterpret_cast<float*>(dd_pred), (size_t) T * hp.k_of(m.ahead_target(il)), s);
}

namespace {
/// moex (CAND_KEYS, SEL_LIST): the replacement kernels turned off for the rest of the run once a self-check found them differ
std::atomic<bool> g_cand_keys_off{false}, g_sel_list_off{false};

/// moex (CAND_KEYS, SEL_LIST): a run's self-checks of an exact replacement kernel (as STRATA_DSV41_SWAP_CACHE checks its first
/// swaps) - up to four of its calls outside captured graphs: the first, then the first past 64K, 256K and 768K visible rows.
/// `ref` queues the kernel it replaces on stream s into a buffer of `bytes`, compared with the replacement's output `got` byte
/// for byte.  Rows that differ are replaced by the kernel's own (the request goes on right), `off` is set so the run keeps the
/// old kernel from then on, and `what` is logged.  The check's number (1-4) when one ran and matched; 0 when none ran; -1 on
/// a difference.
template <typename Ref>
int dsv41_self_check(std::atomic<int>& done, std::atomic<bool>& off, int64_t n_vis, void* got, size_t bytes, cudaStream_t s, Ref&& ref,
                     const char* what) {
    static const int64_t kAt[4] = {0, 65536, 262144, 786432};
    const int due = done.load(std::memory_order_relaxed);
    if (due >= 4 || n_vis < kAt[due]) return 0;
    if (cudaPeekAtLastError() != cudaSuccess) return 0;   // (an error of the layer's own calls is pending: theirs to report)
    const int idx = done.fetch_add(1, std::memory_order_relaxed);   // (two stages may pass the test together: the count decides)
    if (idx >= 4) return 0;
    struct Buf {   // (freed on every way out, a launch's throw included)
        void* p = nullptr;
        ~Buf() {
            if (p) cudaFree(p);
        }
    } buf;
    if (cudaMalloc(&buf.p, bytes) != cudaSuccess) {   // (no room for the check: skipped, and its error not left for the next launch)
        buf.p = nullptr;
        cudaGetLastError();
        return 0;
    }
    ref(buf.p);
    std::vector<uint8_t> a(bytes), b(bytes);
    const bool copied = cudaStreamSynchronize(s) == cudaSuccess && cudaMemcpy(a.data(), got, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                        cudaMemcpy(b.data(), buf.p, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!copied) return 0;   // (the error stays for the next launch's check to report)
    if (a == b) return idx + 1;
    off.store(true, std::memory_order_relaxed);
    // (this call's rows: the old kernel's, on the stage's stream, before its next kernels)
    if (cudaMemcpyAsync(got, buf.p, bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess)
        throw std::runtime_error(std::string(what) + " (and its rows could not be replaced)");
    fprintf(stderr, "strata-x: ERROR: %s - the old kernel's rows were used, and it runs from now on\n", what);
    return -1;
}
}  // namespace

/// DeepSeek-V4.1's attention over T tokens at positions pos0.. (model.py Attention.forward):
///   qr = RMS(q_a . x);  q = RoPE(q_b . qr)                         64 heads of 512, RoPE on dims [448, 512), no head norm
///   kv = FP8(RoPE(RMS(attn_kv . x)))  -> the raw ring              the one shared K = V row (act_quant of the whole row)
///   a KV source (ratio 2 / 1): the compressor's latent - per block of `ratio` positions the gated softmax pool of
///     compressor_kv . x (ratio 2) or the projection itself (ratio 1), RMS-normed - then
///       the index key  FP4_32(RoPE(RMS(attn_k . latent)))    into the source's index rows   (RoPE on dims [64, 128))
///       the row        FP4_16(RoPE(latent))                   into the source's compressed rows
///     both at the block's first position (row b stands for positions [b r, b r + r))
///   an index source: q_i = FP4_32(RoPE(attn_q_b . qr)) (32 heads), w = proj . x / sqrt(128 * 32); score[j] = sum_h relu(q_i,h .
///     k_j) w_h over the KV source's visible index rows; layer cand_src keeps its best blocks, the later sources score only
///     inside them; the top 512 rows (the list the layers up to the next index source reuse)
///   attention of each head over the raw window + the listed compressed rows of the KV source, with the head's sink
///   out = wo_b . concat_g(wo_a[g] . FP8(de-RoPE(attention))[heads 8g .. 8g + 7])
/// The top-k list and the candidates are kept per row of the active scratch (r0: this batch's first row), so the prompt path's
/// sub-batches of a later layer read their own rows' lists.
void Stage::dsv41_kv_only(int il, int64_t pos0, int T, const float* in) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, D = (int) hp.hd_k, nr = (int) hp.n_rot, ID = (int) hp.idx_dim;
    const int ratio = hp.cratio[(size_t) il];
    const float eps = rms_eps();
    const Dsv4Rope rp = ratio == 0 ? dsv4_rope_p0(hp.rope_base) : m.rope_pc;
    const int roff = D - nr;
    if (pj_needs_q(l.wkv)) quant(in, xq, n, T);
    bool kv_fused = false;
    if (ratio > 0 && hp.kv_owner(il) && T <= kTmax && !m.rec) {
        if (ratio == 2)
            kv_fused = pj_multi(T, in, {{&l.wkv, dkv}, {&l.c_kv, dakv}, {&l.c_gate, dgs}});
        else
            kv_fused = pj_multi(T, in, {{&l.wkv, dkv}, {&l.c_kv, dakv}});
    }
    const bool tcx_kv = ratio > 0 && hp.kv_owner(il) && T > kTmax;
    TcXScope tcx_guard(*this, in, n, T, tcx_kv);
    if (!kv_fused) pj(l.wkv, in, xq, dkv, T);
    if (m.rec || !dsv4_norm_rope(dkv, l.kv_a_norm.f(), T, 1, D, eps, roff, rp, pos0, s, gpos, l.raw, (int) l.raw_rows, true)) {
        rms_norm(dkv, l.kv_a_norm.f(), dkv, T, D, eps, s);
        dsv4_rope(dkv, dkv, T, 1, D, roff, rp, false, pos0, s, gpos);
        dsv41_fq_fp8(dkv, T, D, s);
        dsv4_raw_store(dkv, l.raw, (int) l.raw_rows, pos0, T, s, gpos);
    }
    if (ratio > 0 && hp.kv_owner(il)) {
        const int S = ratio == 2 ? m.dsv4_ring(2) : 0;
        if (!kv_fused) {
            gemv_dt(l.c_kv, in, dakv, n, D, T);
            if (ratio == 2) gemv_dt(l.c_gate, in, dgs, n, D, T);
        }
        tcx_guard.reset();
        dsv41_compress(ratio, dakv, ratio == 2 ? dgs : nullptr, l.c_ring_kv, l.c_ring_sc, S, l.c_norm.f(), eps, dlat, pos0, T, s, gpos);
        if (ratio == 2) dsv41_compress_persist(dakv, dgs, l.c_ring_kv, l.c_ring_sc, S, pos0, T, s, gpos);
        gemv_dt(l.idx_k, dlat, dik, D, ID, T);
        rms_norm(dik, l.idx_k_norm.f(), dik, T, ID, eps, s);
        dsv4_rope_shift(dik, dik, T, 1, ID, ID - nr, m.rope_pc, false, pos0, 1 - ratio, s, gpos);
        if (kv_pack())
            dsv41_fq_fp4_pack(dik, T, ID, 32, false, reinterpret_cast<uint8_t*>(l.lcache), (int) l.c_rows, ratio, pos0, s, gpos);
        else {
            dsv41_fq_fp4(dik, T, ID, 32, false, s);
            dsv41_store_rows(ratio, dik, l.lcache, ID, (int) l.c_rows, pos0, T, s, gpos);
        }
        dsv4_rope_shift(dlat, dlat, T, 1, D, roff, m.rope_pc, false, pos0, 1 - ratio, s, gpos);
        if (kv_pack())
            dsv41_fq_fp4_pack(dlat, T, D, 16, true, reinterpret_cast<uint8_t*>(l.ccache), (int) l.c_rows, ratio, pos0, s, gpos);
        else {
            dsv41_fq_fp4(dlat, T, D, 16, true, s);
            dsv41_store_rows(ratio, dlat, l.ccache, D, (int) l.c_rows, pos0, T, s, gpos);
        }
    }
}

void Stage::dsv41(int il, int64_t pos0, int T, const float* in, float* out_r) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, H = (int) hp.n_head, D = (int) hp.hd_k, Lq = (int) hp.q_lora, nr = (int) hp.n_rot;
    const int IH = (int) hp.idx_heads, ID = (int) hp.idx_dim, G = (int) hp.o_groups, OL = (int) hp.o_lora;
    const int ratio = hp.cratio[(size_t) il];
    const float eps = rms_eps();
    const Dsv4Rope rp = ratio == 0 ? dsv4_rope_p0(hp.rope_base) : m.rope_pc;   // the ratio-0 layers: plain RoPE, no YaRN
    const int roff = D - nr;
    if (in < cur || (in - cur) % n != 0) throw std::runtime_error("dsv41: the attention's input is not a row of the scratch's cur");
    const int64_t r0 = (in - cur) / n;
    const int srows = m.dsv41_score_rows(), cbytes = dsv41_cand_bytes(srows, std::max(1, hp.cand_bsize));
    int32_t* sel = dsel + r0 * hp.idx_topk;
    uint8_t* cand = dcand ? dcand + r0 * cbytes : nullptr;   // (§59 P3: none on a stage before the candidates' source)
    if (pj_needs_q(l.q_a) || pj_needs_q(l.wkv)) quant(in, xq, n, T);   // (moex §75: its only readers)
    // moex (DSV41_PLAN §39), opt-in STRATA_DSV41_GRAPH_FORK=1: in a captured decode graph the KV row and the compressor (they
    // read the input and its quantized copy, and write only their own rows and caches) run on a second stream beside the
    // query's projections; the indexer and the attention, which read all three, after the join.  The same kernels on the
    // same inputs: the same bits
    static const bool fork_env = [] {
        const char* e = std::getenv("STRATA_DSV41_GRAPH_FORK");
        return e && e[0] == '1';
    }();
    const bool fork = fork_env && gpos != nullptr && s2 != nullptr && !m.rec;
    const cudaStream_t s_main = s;
    if (fork) {
        cudaEventRecord(fork_ev, s);
        cudaStreamWaitEvent(s2, fork_ev, 0);
        s = s2;
    } else {
        // the query (the default order: query, KV row, compressor)
        pj(l.q_a, in, xq, qr, T);
        probe("qr", il, qr, Lq);
        rms_norm(qr, l.q_a_norm.f(), qr, T, Lq, eps, s);
        probe("qr_norm", il, qr, Lq);
        if (pj_needs_q(l.q_b)) quant(qr, xq2, Lq, T);
        pj(l.q_b, qr, xq2, dq, T);
        dsv4_rope(dq, dq, T, H, D, roff, rp, false, pos0, s, gpos);
        probe("q", il, dq, D, H);
    }
    // the shared K = V row into the raw ring (fused 4->1 bit-exact norm + rope + fq_fp8 + raw_store when !m.rec)
    // On KV-owner layers during decode windows, fuse {wkv, c_kv, (c_gate)} into one multi-projection launch (same input `in`).
    bool kv_fused = false;
    if (ratio > 0 && hp.kv_owner(il) && T <= kTmax && !m.rec) {
        if (ratio == 2)
            kv_fused = pj_multi(T, in, {{&l.wkv, dkv}, {&l.c_kv, dakv}, {&l.c_gate, dgs}});
        else
            kv_fused = pj_multi(T, in, {{&l.wkv, dkv}, {&l.c_kv, dakv}});
    }
    const bool tcx_kv = ratio > 0 && hp.kv_owner(il) && T > kTmax;
    TcXScope tcx_guard(*this, in, n, T, tcx_kv);
    if (!kv_fused) pj(l.wkv, in, xq, dkv, T);
    if (m.rec || !dsv4_norm_rope(dkv, l.kv_a_norm.f(), T, 1, D, eps, roff, rp, pos0, s, gpos, l.raw, (int) l.raw_rows, true)) {
        rms_norm(dkv, l.kv_a_norm.f(), dkv, T, D, eps, s);
        dsv4_rope(dkv, dkv, T, 1, D, roff, rp, false, pos0, s, gpos);
        dsv41_fq_fp8(dkv, T, D, s);
        probe("kv", il, dkv, D);
        dsv4_raw_store(dkv, l.raw, (int) l.raw_rows, pos0, T, s, gpos);
    }
    const Layer* src = ratio > 0 ? &L[(size_t) hp.kv_src[(size_t) il]] : nullptr;
    struct ForkJoin {   // (moex, §39) the query on the main stream, then the join, once the second stream's part is queued
        Stage& g;
        bool on;
        const cudaStream_t main;
        std::function<void()> query;
        void done() {
            if (!on) return;
            on = false;
            cudaEventRecord(g.join_ev, g.s);
            g.s = main;
            query();
            cudaStreamWaitEvent(g.s, g.join_ev, 0);
        }
        ~ForkJoin() {
            if (on) g.s = main;   // (an exception: the capture fails anyway)
        }
    } fj{*this, fork, s_main, [&] {
        pj(l.q_a, in, xq, qr, T);
        rms_norm(qr, l.q_a_norm.f(), qr, T, Lq, eps, s);
        if (pj_needs_q(l.q_b)) quant(qr, xq2, Lq, T);
        pj(l.q_b, qr, xq2, dq, T);
        dsv4_rope(dq, dq, T, H, D, roff, rp, false, pos0, s, gpos);
    }};
    if (ratio > 0 && hp.kv_owner(il)) {
        const int S = ratio == 2 ? m.dsv4_ring(2) : 0;
        if (!kv_fused) {
            gemv_dt(l.c_kv, in, dakv, n, D, T);
            if (ratio == 2) gemv_dt(l.c_gate, in, dgs, n, D, T);
        }
        tcx_guard.reset();
        probe("cmp_kv", il, dakv, D);
        dsv41_compress(ratio, dakv, ratio == 2 ? dgs : nullptr, l.c_ring_kv, l.c_ring_sc, S, l.c_norm.f(), eps, dlat, pos0, T, s, gpos);
        if (ratio == 2) dsv41_compress_persist(dakv, dgs, l.c_ring_kv, l.c_ring_sc, S, pos0, T, s, gpos);
        probe("cmp_latent", il, dlat, D);
        // the index key from the latent before its RoPE (model.py: the indexer runs before the cache is written)
        gemv_dt(l.idx_k, dlat, dik, D, ID, T);
        rms_norm(dik, l.idx_k_norm.f(), dik, T, ID, eps, s);
        dsv4_rope_shift(dik, dik, T, 1, ID, ID - nr, m.rope_pc, false, pos0, 1 - ratio, s, gpos);
        if (kv_pack())   // (moex, #104) the rounding, and the completed rows packed into the cache
            dsv41_fq_fp4_pack(dik, T, ID, 32, false, reinterpret_cast<uint8_t*>(l.lcache), (int) l.c_rows, ratio, pos0, s, gpos);
        else
            dsv41_fq_fp4(dik, T, ID, 32, false, s);
        probe("idx_k", il, dik, ID);
        if (!kv_pack()) dsv41_store_rows(ratio, dik, l.lcache, ID, (int) l.c_rows, pos0, T, s, gpos);
        dsv4_rope_shift(dlat, dlat, T, 1, D, roff, m.rope_pc, false, pos0, 1 - ratio, s, gpos);
        if (kv_pack())
            dsv41_fq_fp4_pack(dlat, T, D, 16, true, reinterpret_cast<uint8_t*>(l.ccache), (int) l.c_rows, ratio, pos0, s, gpos);
        else
            dsv41_fq_fp4(dlat, T, D, 16, true, s);
        probe("cmp_row", il, dlat, D);
        if (!kv_pack()) dsv41_store_rows(ratio, dlat, l.ccache, D, (int) l.c_rows, pos0, T, s, gpos);
    }
    fj.done();   // (moex, §39: the query, then the join)
    if (ratio > 0 && hp.idx_owner(il)) {
        // q's IH heads in datt (free until the attention), then padded with zero heads (and zero weights) to the kernels' 64
        constexpr int kIH = 64;
        const bool cand_only = dclist && hp.cand_src >= 0 && il > hp.cand_src && hp.cand_bsize > 0 && 64 % hp.cand_bsize == 0;
        const bool pre_clist = fork && cand_only && T <= kDsv41ScoreRows;
        if (fork) {
            // Overlap idx_proj + scale_f32 (+ cand_list) on s2 with idx_q_b + rope + fq_fp4 on s (disjoint buffers, bit-exact).
            cudaEventRecord(fork_ev, s);
            cudaStreamWaitEvent(s2, fork_ev, 0);
            struct StreamRestore {
                cudaStream_t& cur;
                cudaStream_t prev;
                ~StreamRestore() { cur = prev; }
            } sr{s, s_main};
            s = s2;
            gemv_dt(l.idx_proj, in, dlakv, n, IH, T);
            scale_f32(dlakv, T * IH, 1.0f / std::sqrt((float) (ID * IH)), s);
            if (pre_clist)
                dsv41_cand_list(cand, cbytes, srows, ratio, hp.cand_bsize, dclist, dccount, hp.cand_blocks, pos0, T, s, gpos);
            cudaEventRecord(join_ev, s2);
        }
        gemv_dt(l.idx_q_b, qr, datt, Lq, IH * ID, T);
        dsv4_rope(datt, datt, T, IH, ID, ID - nr, m.rope_pc, false, pos0, s, gpos);
        dsv41_fq_fp4(datt, (int64_t) T * IH, ID, 32, false, s);
        probe("idx_q", il, datt, ID, IH);
        if (fork) {
            cudaStreamWaitEvent(s, join_ev, 0);
        } else {
            gemv_dt(l.idx_proj, in, dlakv, n, IH, T);
            scale_f32(dlakv, T * IH, 1.0f / std::sqrt((float) (ID * IH)), s);
            probe("idx_w", il, dlakv, IH);
        }
        // moex (DSV41_PLAN §59 P2), STRATA_DSV41_IDX32=1: the tensor-core scores over V4.1's 32 heads, not the padded 64 (the
        // zero heads' half of each tile left out; the same bits) — when dsv4_lid_mma_on() holds, read datt and dlakv directly
        // at stride 32 without zero-filling or 2D-copying into diq / dw
        static const bool idx32 = std::getenv("STRATA_DSV41_IDX32") && std::getenv("STRATA_DSV41_IDX32")[0] == '1';
        const int lid_heads = idx32 && IH == 32 ? 32 : kIH;
        const bool direct32 = lid_heads == 32 && dsv4_lid_mma_on() && !(m.rec && T == 1);
        const int q_stride = direct32 ? 32 : kIH;
        if (!direct32) {
            if (IH < kIH) {
                cudaMemsetAsync(diq, 0, (size_t) T * kIH * ID * sizeof(float), s);
                cudaMemsetAsync(dw, 0, (size_t) T * kIH * sizeof(float), s);
            }
            cudaMemcpy2DAsync(diq, (size_t) kIH * ID * sizeof(float), datt, (size_t) IH * ID * sizeof(float),
                              (size_t) IH * ID * sizeof(float), (size_t) T, cudaMemcpyDeviceToDevice, s);
            cudaMemcpy2DAsync(dw, (size_t) kIH * sizeof(float), dlakv, (size_t) IH * sizeof(float), (size_t) IH * sizeof(float),
                              (size_t) T, cudaMemcpyDeviceToDevice, s);
        }
        // the scores, the candidates and the top-k list in blocks of kDsv41ScoreRows rows (the score buffer's rows; a decode
        // window is one block): every kernel computes a row on its own, so the blocks give the bits one launch would
        if (gpos && T > kDsv41ScoreRows)   // a graph's positions come from the device: its window must be one block
            throw std::runtime_error("dsv41: a graphed window of more than kDsv41ScoreRows rows");
        for (int b0 = 0; b0 < T; b0 += kDsv41ScoreRows) {
            const int bt = std::min(kDsv41ScoreRows, T - b0);
            const float* biq = (direct32 ? datt : diq) + (size_t) b0 * q_stride * ID;
            const float* bw = (direct32 ? dlakv : dw) + (size_t) b0 * q_stride;
            uint8_t* bcand = cand ? cand + (size_t) b0 * cbytes : nullptr;
            const int64_t bp = pos0 + b0;
            bool scored = false;
            if (cand_only) {
                if (!pre_clist)
                    dsv41_cand_list(bcand, cbytes, srows, ratio, hp.cand_bsize, dclist, dccount, hp.cand_blocks, bp, bt, s, gpos);
                scored = dsv4_lid_scores_mma(biq, src->lcache, bw, dscore, srows, bp, bt, s, gpos, ratio, kv_pack(), dclist, dccount,
                                             hp.cand_blocks, hp.cand_bsize, lid_heads, q_stride);
            }
            // moex (SEL_LIST): the candidates' rows scored alone - their top-k from those rows alone (no mask, no pass over
            // every visible row): the same rows in the same order.  A recorder's run keeps the mask: dump_selection records the
            // scores, and the other rows of the buffer hold earlier layers' values
            const bool listed = scored && dsv41_sel_list() && !m.rec && !g_sel_list_off.load(std::memory_order_relaxed);
            uint32_t* fuse_ckeys = (il == hp.cand_src && !cand_only && !g_cand_keys_off.load(std::memory_order_relaxed) &&
                                    dckeys != nullptr && hp.cand_bsize == 8)
                                       ? dckeys
                                       : nullptr;
            const int fuse_cstride = fuse_ckeys ? dsv41_cand_key_stride(srows, hp.cand_bsize) : 0;
            bool fused_ckeys_done = false;
            if (!scored) {
                if (dsv4_lid_scores_mma(biq, src->lcache, bw, dscore, srows, bp, bt, s, gpos, ratio, kv_pack(), nullptr,
                                        nullptr, 0, 0, lid_heads, q_stride, fuse_ckeys, fuse_cstride, hp.cand_bsize)) {
                    fused_ckeys_done = (fuse_ckeys != nullptr);
                } else {
                    if (direct32)   // (the SIMT scorer reads the padded 64-head rows, which direct32 did not fill)
                        throw std::runtime_error("dsv41: the indexer's rows at stride 32 need the tensor-core scorer (STRATA_DSV41_IDX32)");
                    dsv4_lid_scores(biq, src->lcache, bw, dscore, srows, bp, bt, s, gpos, ratio, kv_pack());
                }
            }
            if (il == hp.cand_src) {   // (dckeys: the blocks' keys once, then the selection - the same bits; none: the one kernel)
                uint32_t* keys = g_cand_keys_off.load(std::memory_order_relaxed) ? nullptr : dckeys;
                dsv41_candidates(dscore, srows, ratio, hp.cand_blocks, hp.cand_bsize, bcand, cbytes, bp, bt, s, gpos, keys,
                                 fused_ckeys_done);
                // (the selections past the fast path, outside a captured graph, against the one kernel's rows: dsv41_self_check)
                static std::atomic<int> cand_checks{0};
                const int64_t n_vis = std::min<int64_t>((bp + bt) / ratio, srows);
                const int ck = keys && !gpos && (n_vis + hp.cand_bsize - 1) / hp.cand_bsize > hp.cand_blocks
                                   ? dsv41_self_check(
                                         cand_checks, g_cand_keys_off, n_vis, bcand, (size_t) bt * cbytes, s,
                                         [&](void* ref) {
                                             dsv41_candidates(dscore, srows, ratio, hp.cand_blocks, hp.cand_bsize, static_cast<uint8_t*>(ref),
                                                              cbytes, bp, bt, s, nullptr);
                                         },
                                         "dsv41: the candidates from the blocks' keys differ from the one kernel's (STRATA_DSV41_CAND_KEYS=0 "
                                         "runs the one kernel from the start)")
                                   : 0;
                if (ck < 0) m.dsv41_fast_off.store(true, std::memory_order_relaxed);   // (the decode graphs hold the keys' path)
                else if (ck > 0 && m.opt.verbose)
                    fprintf(stderr, "strata-x: the candidates from the blocks' keys (%d rows, %lld visible): the one kernel's rows, "
                                    "bit for bit (STRATA_DSV41_CAND_KEYS, check %d of 4)\n", bt, (long long) n_vis, ck);
            }
            else if (hp.cand_src >= 0 && il > hp.cand_src && !listed)
                dsv41_cand_mask(dscore, srows, ratio, bcand, cbytes, hp.cand_bsize, bp, bt, s, gpos);
            if (listed) {
                int32_t* bsel = sel + (size_t) b0 * hp.idx_topk;
                dsv4_lid_select_list(dscore, srows, (int) hp.idx_topk, bsel, dclist, dccount, hp.cand_blocks, hp.cand_bsize, bcand, cbytes,
                                     bp, bt, s, gpos, ratio);
                // (the list selections outside a captured graph against the mask and the select over every row: dsv41_self_check)
                static std::atomic<int> sel_checks{0};
                const int64_t n_vis = std::min<int64_t>((bp + bt) / ratio, srows);
                const int ck = !gpos && n_vis > hp.idx_topk
                                   ? dsv41_self_check(
                                         sel_checks, g_sel_list_off, n_vis, bsel, (size_t) bt * hp.idx_topk * sizeof(int32_t), s,
                                         [&](void* ref) {
                                             dsv41_cand_mask(dscore, srows, ratio, bcand, cbytes, hp.cand_bsize, bp, bt, s, nullptr);
                                             dsv4_lid_select(dscore, srows, (int) hp.idx_topk, static_cast<int32_t*>(ref), nullptr, bp, bt, s,
                                                             nullptr, ratio);
                                         },
                                         "dsv41: the top-k from the candidates' rows differs from the select over every row "
                                         "(STRATA_DSV41_SEL_LIST=0 runs that one from the start)")
                                   : 0;
                if (ck < 0) m.dsv41_fast_off.store(true, std::memory_order_relaxed);   // (the decode graphs hold the list's path)
                else if (ck > 0 && m.opt.verbose)
                    fprintf(stderr, "strata-x: the top-k from the candidates' rows (layer %lld, %d rows, %lld visible): the select over "
                                    "every row's, row for row (STRATA_DSV41_SEL_LIST, check %d of 4)\n",
                            (long long) il, bt, (long long) n_vis, ck);
            } else {
                dsv4_lid_select(dscore, srows, (int) hp.idx_topk, sel + (size_t) b0 * hp.idx_topk, nullptr, bp, bt, s, gpos,
                                ratio, 0, dsel_ws);
            }
        }
        probe_i32("idx_sel", il, sel, hp.idx_topk);
        if (m.rec && T == 1) dump_selection(il, ratio, src->lcache, srows, cand, cbytes, pos0);
    }
    // the attention with sinks over the raw window and the listed compressed rows, then the de-RoPE and o's FP8 rounding
    const float scale = 1.0f / std::sqrt((float) D);
    const uint16_t* comp = src ? src->ccache : nullptr;
    const int32_t* lsel = ratio > 0 ? sel : nullptr;
    const int nc = attn_block ? 2 : attn_noncausal ? 1 : 0;   // DSpark's block (V4.1), a non-causal batch, or causal
    const bool cpk = kv_pack() && comp != nullptr;   // (moex, #104: the source's rows packed)
    if (!dsv4_attn_mma(dq, l.raw, (int) l.raw_rows, comp, ratio, lsel, (int) hp.idx_topk, l.sinks.f(), scale, datt, dapart, pos0, T, s,
                       gpos, nc, cpk))
        dsv4_attn(dq, l.raw, (int) l.raw_rows, comp, ratio, lsel, (int) hp.idx_topk, l.sinks.f(), scale, datt, dapart, pos0, T, s, gpos,
                  nc, cpk);
    probe("attn", il, datt, H * D);
    // the grouped low-rank output: fused de-RoPE + FP8 fake-quant + (T, G, gw) -> (G, T, gw) permute (bit-exact, 3->1 launches)
    const int gw = H * D / G;
    float* wo_a_in = dq;
    if (!m.rec && D == 512 && (H % G) == 0) {
        wo_a_in = (T == 1) ? datt : dq;
        dsv4_derope_fq_fp8_permute(datt, wo_a_in, T, H, G, roff, rp, pos0, s, gpos);
    } else {
        dsv4_rope(datt, datt, T, H, D, roff, rp, true, pos0, s, gpos);
        dsv41_fq_fp8(datt, T, H * D, s);
        probe("attn_derope", il, datt, D, H);
        if (T == 1) wo_a_in = datt;
        else permute_abc(datt, dq, T, G, gw, s);   // (T, G, gw) -> (G, T, gw); q is spent
    }
    // STRATA_DSV41_HEADS_MMVQ=1 (A/B): a decode window's groups as one native MMVQ each.
    static const bool heads_mmvq = [] {
        const char* e = std::getenv("STRATA_DSV41_HEADS_MMVQ");
        return e && e[0] == '1';
    }();
    static const bool woa_batch = [] {
        const char* e = std::getenv("STRATA_DSV41_WOA_BATCH");
        return e && e[0] == '1';
    }();
    static const bool woa_q8_mma = [] {
        const char* e = std::getenv("STRATA_X_Q8_MMA");
        return e && e[0] == '1';
    }();
    const float* wo_b_in = nullptr;
    if (l.wo_a.type == 8 && T <= kTmax && (heads_mmvq || (woa_batch && T == 1) || (woa_q8_mma && T >= 4 && (gw & 255) == 0))) {
        quant(wo_a_in, xq, G * T * gw, 1);
        const size_t head_w = (size_t) OL * kn::native_mmvq_weight_bytes(l.wo_a.type, gw, 1);
        const bool try_mma = woa_q8_mma && T >= 4 && (gw & 255) == 0;
        if (!(woa_batch && T == 1 && !try_mma &&
              kn::native_q8_0_mmvq_batched(l.wo_a.d, head_w, xq, (size_t) q8(gw), doa_hm, (size_t) OL, gw, OL, G, s)))
            for (int g = 0; g < G; ++g) {
                const uint8_t* wg = static_cast<const uint8_t*>(l.wo_a.d) + g * head_w;
                const uint8_t* xg = static_cast<const uint8_t*>(xq) + (size_t) g * T * q8(gw);
                float* yg = doa_hm + (size_t) g * T * OL;
                if (try_mma && q8_mma_w(wg, xg, yg, gw, OL, T, s)) continue;
                kn::native_mmvq(l.wo_a.type, wg, xg, yg, gw, OL, T, s);
            }
    } else {
        const bool try_rm = !m.rec && T >= 2 && T <= kTmax && l.wo_a.type == kDtFP8 && G > 1;
        if (try_rm) {
            if (heads_mm(l.wo_a, wo_a_in, doa, G, gw, OL, T, nullptr, true)) {
                wo_b_in = doa;
            } else {
                permute_abc(doa, doa_hm, G, T, OL, s);
                wo_b_in = doa_hm;
            }
        } else {
            heads_mm(l.wo_a, wo_a_in, doa_hm, G, gw, OL, T);   // (G, T, OL)
        }
    }
    if (!wo_b_in) {
        probe("attn_wo_a", il, doa_hm, OL, T, G);
        wo_b_in = (T == 1 && !m.rec) ? doa_hm : doa;
        if (wo_b_in == doa) permute_abc(doa_hm, doa, G, T, OL, s);   // (T, G * OL)
    }
    if (pj_needs_q(l.wo_b)) quant(wo_b_in, xq, G * OL, T);
    pj(l.wo_b, wo_b_in, xq, out_r, T);
    probe("attn_out", il, out_r, n);
}

/// moex (DSV41_PLAN §57): rows [0, min(c_rows, len / ratio + 1)) of each compressed cache on this stage's layers, at their row
/// strides (V4: every compressed layer, the indexer's rows at ratio 4; V4.1: the KV sources, packed or F16) - the positional
/// state a conversation of `len` positions holds; a block still pooling is in the compressor's ring (the running state)
void Stage::positional_regions(int64_t len, std::vector<std::pair<void*, size_t>>& out) const {
    if (hp.arch == Arch::mistral5) {
        const int64_t n_pos = std::max<int64_t>(0, len);
        if (n_pos == 0) return;
        auto add_mqa = [&](int64_t il) {
            const Layer& l = L[(size_t) il];
            if (!hp.is_m5_mqa(il)) return;
            const int64_t rows = std::min<int64_t>(l.kv_rows, n_pos);
            if (rows <= 0) return;
            if (hp.m5_layer_fp8_kv(il)) {
                if (l.m5_k_u8) out.push_back({l.m5_k_u8, (size_t) rows * (size_t) hp.hd_k});
                if (l.m5_v_u8) out.push_back({l.m5_v_u8, (size_t) rows * (size_t) hp.hd_v});
                if (l.m5_k_sc) out.push_back({l.m5_k_sc, (size_t) rows * (size_t) (hp.hd_k / 128) * sizeof(float)});
                if (l.m5_v_sc) out.push_back({l.m5_v_sc, (size_t) rows * (size_t) (hp.hd_v / 128) * sizeof(float)});
            } else {
                if (l.k_cache) out.push_back({l.k_cache, (size_t) rows * (size_t) hp.hd_k * sizeof(uint16_t)});
                if (l.v_cache) out.push_back({l.v_cache, (size_t) rows * (size_t) hp.hd_v * sizeof(uint16_t)});
            }
            if (hp.m5_layer_fp8_idx(il)) {
                if (l.m5_ik_u8) out.push_back({l.m5_ik_u8, (size_t) rows * (size_t) hp.idx_dim});
                if (l.m5_ik_sc) out.push_back({l.m5_ik_sc, (size_t) rows * sizeof(float)});
            } else {
                if (l.lcache) out.push_back({l.lcache, (size_t) rows * (size_t) hp.idx_dim * sizeof(uint16_t)});
            }
        };
        for (int64_t il = lb; il < le; ++il) add_mqa(il);
        if (last && m.mtp_on)
            for (int64_t il = hp.n_layer; il < m.n_load; ++il) add_mqa(il);
        return;
    }
    if (hp.arch == Arch::bailingmoe3) {
        const int64_t n_pos = std::max<int64_t>(0, len);
        if (n_pos == 0) return;
        constexpr size_t kRowBytes = 576 * sizeof(uint16_t);
        auto add_mla = [&](int64_t il) {
            const Layer& l = L[(size_t) il];
            if (!hp.is_bailing_mla(il) || !l.kv_cache) return;
            const int64_t rows = std::min<int64_t>(l.kv_rows, n_pos);
            if (rows > 0) out.push_back({l.kv_cache, (size_t) rows * kRowBytes});
        };
        for (int64_t il = lb; il < le; ++il) add_mla(il);
        if (last && m.mtp_on)
            for (int64_t il = hp.n_layer; il < m.n_load; ++il) add_mla(il);
        return;
    }
    if (hp.arch == Arch::inkling2) {
        const int64_t n_pos = std::max<int64_t>(0, len);
        if (n_pos == 0) return;
        for (int64_t il = lb; il < le; ++il) {
            const Layer& l = L[(size_t) il];
            if (hp.is_swa(il) || !l.k_cache || !l.v_cache) continue;
            const int64_t rows = std::min<int64_t>(l.kv_rows, n_pos);
            const size_t row_bytes = (size_t) hp.n_kv(il) * (size_t) hp.hd_k * sizeof(uint16_t);
            if (rows > 0 && row_bytes > 0) {
                out.push_back({l.k_cache, (size_t) rows * row_bytes});
                out.push_back({l.v_cache, (size_t) rows * row_bytes});
            }
        }
        if (last && m.ik_dsp) {
            const size_t row_bytes = (size_t) m.ik_dsp->nkv * (size_t) m.ik_dsp->hd * sizeof(uint16_t);
            for (const auto& b : m.ik_dsp->b) {
                if (b.is_swa || !b.kc || !b.vc) continue;
                const int64_t rows = std::min<int64_t>(b.kv_rows, n_pos);
                if (rows > 0 && row_bytes > 0) {
                    out.push_back({b.kc, (size_t) rows * row_bytes});
                    out.push_back({b.vc, (size_t) rows * row_bytes});
                }
            }
        }
        return;
    }
    const int64_t D = hp.hd_k, ID = hp.idx_dim;
    const bool pk = hp.v41 && kv_pack();
    const size_t crow = pk ? (size_t) dsv41_pack_row_bytes((int) D, 16) : (size_t) D * 2;
    const size_t lrow = pk ? (size_t) dsv41_pack_row_bytes((int) ID, 32) : (size_t) ID * 2;
    for (int64_t il = lb; il < le; ++il) {
        const Layer& l = L[(size_t) il];
        const int r = hp.cratio[(size_t) il];
        if (r <= 0 || !l.ccache) continue;
        const int64_t rows = std::min<int64_t>(l.c_rows, std::max<int64_t>(0, len) / r + 1);
        out.push_back({l.ccache, (size_t) rows * crow});
        if (l.lcache) out.push_back({l.lcache, (size_t) rows * lrow});
    }
}

}  // namespace strata::x
