// src/x/tiers.cpp - THE EXPERTS' TIERS: the VRAM slots, the pinned RAM copy, the GGUF in place.
//
// Strata's resident RAM mode (src/core/expert_source.cpp pin_cache_complement, #403 / #467 / #577), for GLM:
//   * the VRAM tier is planned first - the drafter's experts pinned in the last GPU's first slots, then the expert profile,
//     hottest first, into each GPU's slots;
//   * the RAM copy (Strata's pinned arena) holds the CACHE COMPLEMENT - every expert the VRAM tier does not - and then, as
//     far as the budget allows, the prompt path's LEND REGION (the experts in the slots a prompt borrows, from the top slot
//     down, so a prompt need not read them from the file and their refill afterwards is a pinned copy);
//   * the budget is the available RAM minus a headroom (EngineOptions::resident_headroom_gib); when the complement itself
//     does not fit, the hottest of it by the profile is kept (Strata's "what fits") and the rest is read from the GGUF;
//   * one O_DIRECT pass over the files at load routes every expert to its slot (through pinned bounce buffers) and/or its
//     RAM blob - nothing goes through the page cache;
//   * the adaptive tier EXCHANGES: an expert entering VRAM hands its RAM blob to the one leaving (the leaving one is copied
//     out to a free exchange blob first, while it is still resident; Strata's reserve_exchanges), so the RAM copy keeps its
//     size.  An expert with a RAM copy (the lend region's) simply leaves.
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <map>
#include <thread>

namespace strata::x {

namespace {
uint64_t meminfo_kb(const char* key) {
    uint64_t v = 0;
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        char line[256];
        const size_t kl = strlen(key);
        while (fgets(line, sizeof line, f))
            if (strncmp(line, key, kl) == 0 && line[kl] == ':') {
                v = strtoull(line + kl + 1, nullptr, 10);
                break;
            }
        fclose(f);
    }
    return v;
}

/// moex (PORT_AUDIT_ALL §6, STRATA_X_RECYCLE=1, opt-in): the RAM copy keeps its blobs through a session - an expert in VRAM
/// that still holds a RAM blob gives it back to the pool (the lend region's planned slots and the round's victims excepted),
/// a swap with no free blob may wait for one a swap in flight owes it, and a victim of an expert read from the file takes a
/// blob only from the pool's surplus.  Unset or 0: the bookkeeping as before.  The same bytes and kernels for every expert;
/// which experts the GPU computes, and which the CPU reads from the file rather than RAM, move with it.  An engine with
/// DeepSeek-V4.1's SSD tier (rio) takes none of these paths: its records have their own (§44).
bool recycle_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_X_RECYCLE");
        return e && e[0] == '1';
    }();
    return on;
}
}  // namespace

/// ... and where it applies: a pinned RAM copy with exchange blobs to recycle into, no SSD tier (DeepSeek-V4.1's records keep
/// DSV41_PLAN §44's rules), and a plan that holds experts - the whole complement or, when that does not fit, the hottest of it
/// by the profile (Strata's "what fits").  moex (PORT_AUDIT_ALL §6b): the rules hold in "what fits" too (a swap waits only for a
/// blob a swap in flight owes it; a victim of an expert read from the file takes a blob only from the pool's surplus, else
/// that expert's place in the file), so the experts only in the file stay about the plan's in number (the caches' growths
/// add what the free blobs cannot hold) and the doubles give their blobs back - where the old bookkeeping drained the pool
/// as on a whole plan.  Not an arena of exchange blobs only (a budget at most the exchange blobs' bytes, or one too small for
/// any expert beside them: no expert there starts with a RAM copy, so the surplus rule would leave every blob idle, where the
/// old bookkeeping lends them to victims);
/// a whole plan keeps the rules as before, every expert in VRAM included
static bool recycling(const Engine::Impl& m) {
    return recycle_on() && m.arena && m.arena_pinned && !m.rio && m.ram_experts && m.opt.exchange_blobs > 0;
}

/// The routed experts' formats and their place in the GGUF mapping - the file tier every expert has.  The RAM copy and the
/// VRAM slots are built by init_cache, once the slots are sized.
bool Engine::Impl::load_experts(std::string& err) {
    // SSD-streamed or packed MoE models: pack record files (DSV4.1) or GGUF virtual records (ssd_tier.cpp)
    if (!opt.experts_gguf.empty() && !hp.v41 && hp.arch != Arch::inkling2 && hp.arch != Arch::bailingmoe3 &&
        hp.arch != Arch::ernie && hp.arch != Arch::mistral5)
        return fail(err, "--experts-gguf is supported for DeepSeek-V4.1, Inkling 2, Ling-3, ERNIE-5.5, and Mistral 5 only");
    if (hp.v41 || !opt.experts_gguf.empty())
        return opt.experts_gguf.empty() ? load_experts_records(err) : load_experts_gguf(err);
    for (int64_t il = hp.n_dense; il < n_xl; ++il) {
        if (!hp.is_moe(il)) continue;
        Layer& l = L[(size_t) il];
        const int64_t nf = hp.ff_exp(il);
        auto n = [&](const char* sfx) { return "blk." + std::to_string(il) + "." + sfx; };
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* gu = hp.arch == Arch::mistral5 ? nullptr : gm->find(n("ffn_gate_up_exps.weight"), &sg);
        const strata::TensorInfo* g = (gu || hp.arch == Arch::mistral5) ? nullptr : gm->find(n("ffn_gate_exps.weight"), &sg);
        const strata::TensorInfo* u = gu ? nullptr : gm->find(n("ffn_up_exps.weight"), &su);
        const strata::TensorInfo* d = gm->find(n("ffn_down_exps.weight"), &sd);
        if (hp.arch == Arch::mistral5) {
            if (!u || !d) return fail(err, n("ffn_{up,down}_exps.weight missing"));
            if ((int64_t) u->shape[0] != hp.ex() || (int64_t) u->shape[1] != nf ||
                (int64_t) u->shape[2] != hp.n_expert || (int64_t) d->shape[0] != nf ||
                (int64_t) d->shape[1] != hp.ex() || (int64_t) d->shape[2] != hp.n_expert)
                return fail(err, n("mistral5 non-gated expert shapes"));
            if (!kc::native_fmt_nongated((int) u->type, (int) d->type, hp.ex(), nf, hp.m5_relu2_clamp, l.fmt, err))
                return false;
            l.eg = gm->shard(su).tensor_data(*u);
            l.eu = l.eg;
            l.ed = gm->shard(sd).tensor_data(*d);
            l.sg = l.fmt.gu_row * (size_t) nf;
            l.su = 0;
            l.sd = l.fmt.d_row * (size_t) hp.ex();
            l.rec_fused = false;
            l.blob_contiguous = false;
            l.f_shard[0] = l.f_shard[1] = su;
            l.f_shard[2] = sd;
            l.f_off[0] = l.f_off[1] = gm->shard(su).data_start() + u->offset;
            l.f_off[2] = gm->shard(sd).data_start() + d->offset;
        } else if (gu) {
            if (!d) return fail(err, n("ffn_down_exps.weight missing"));
            if ((int64_t) gu->shape[0] != hp.ex() || (int64_t) gu->shape[1] != 2 * hp.n_ff_exp ||
                (int64_t) gu->shape[2] != hp.n_expert || (int64_t) d->shape[0] != hp.n_ff_exp ||
                (int64_t) d->shape[1] != hp.ex())
                return fail(err, n("fused expert shapes"));
            if (!kc::native_fmt((int) gu->type, (int) d->type, hp.ex(), hp.n_ff_exp, l.fmt, err)) return false;
            l.fmt.swiglu_limit = hp.clamp_exp[(size_t) il];
            l.fmt.post_silu_clamp = (hp.arch == Arch::bailingmoe3);
            l.sg = l.su = l.fmt.gu_row * (size_t) hp.n_ff_exp;
            l.sd = l.fmt.d_row * (size_t) hp.ex();
            l.eg = gm->shard(sg).tensor_data(*gu);
            l.eu = l.eg + l.sg;
            l.ed = gm->shard(sd).tensor_data(*d);
            l.rec_fused = true;
            l.blob_contiguous = false;
            l.f_shard[0] = l.f_shard[1] = sg;
            l.f_shard[2] = sd;
            l.f_off[0] = gm->shard(sg).data_start() + gu->offset;
            l.f_off[1] = l.f_off[0] + l.sg;
            l.f_off[2] = gm->shard(sd).data_start() + d->offset;
        } else {
            if (!g || !u || !d) return fail(err, n("ffn_*_exps.weight missing"));
            // (Hy4-flash: the experts' width is the latent's, hp.ex(); n_embd everywhere else)
            if ((int64_t) g->shape[0] != hp.ex() || (int64_t) g->shape[1] != hp.n_ff_exp ||
                (int64_t) g->shape[2] != hp.n_expert || u->shape != g->shape ||
                (int64_t) d->shape[0] != hp.n_ff_exp || (int64_t) d->shape[1] != hp.ex())
                return fail(err, n("expert shapes"));
            if (!kc::native_fmt((int) g->type, (int) u->type, (int) d->type, hp.ex(), hp.n_ff_exp, l.fmt, err)) return false;
            l.fmt.swiglu_limit = hp.clamp_exp[(size_t) il];
            l.fmt.post_silu_clamp = (hp.arch == Arch::bailingmoe3);
            l.eg = gm->shard(sg).tensor_data(*g);
            l.eu = gm->shard(su).tensor_data(*u);
            l.ed = gm->shard(sd).tensor_data(*d);
            l.sg = l.fmt.gu_row * (size_t) hp.n_ff_exp;
            l.su = l.fmt.up_row() * (size_t) hp.n_ff_exp;
            l.sd = l.fmt.d_row * (size_t) hp.ex();
            l.rec_fused = false;
            l.blob_contiguous = false;
            l.f_shard[0] = sg;
            l.f_shard[1] = su;
            l.f_shard[2] = sd;
            l.f_off[0] = gm->shard(sg).data_start() + g->offset;
            l.f_off[1] = gm->shard(su).data_start() + u->offset;
            l.f_off[2] = gm->shard(sd).data_start() + d->offset;
        }
        blob_max = std::max(blob_max, l.fmt.bytes);
        if (il < hp.n_layer || hp.arch == Arch::glm5 || hp.arch == Arch::mistral5) {
            if (mmq::built() && mmq::supported(l.fmt.gu_type) && mmq::supported(l.fmt.up_type()) && mmq::supported(l.fmt.d_type)) {
                const size_t gu_need = l.fmt.non_gated
                                           ? mmq::matrix_bytes(l.fmt.gu_type, nf, hp.ex())
                                           : l.fmt.mixed_gu()
                                                 ? mmq::matrix_bytes(l.fmt.gu_type, nf, hp.ex()) +
                                                       mmq::matrix_bytes(l.fmt.up_type(), nf, hp.ex()) + 4096 + 256
                                                 : mmq::matrix_bytes(l.fmt.gu_type, 2 * nf, hp.ex());
                gub_max = std::max(gub_max, gu_need);
                db_max = std::max(db_max, mmq::matrix_bytes(l.fmt.d_type, hp.ex(), nf));
            } else {
                mmq_all = false;   // a layer without MMQ tiles: no prompt path (its MoE would have no product)
            }
        }
    }
    // moex (2026-11-19): STRATA_POOL_TASKS=N for these experts too (DeepSeek-V4.1's record loader reads it, dsv41.cpp
    // load_experts_tail): each row phase in N tasks, not 3 a thread - every row stays one thread's dot product, no result changes
    const char* pt = std::getenv("STRATA_POOL_TASKS");
    const int pool_tasks = pt ? std::clamp(std::atoi(pt), 0, kc::ExpertPool::kMaxTasks) : 0;
    pool = std::make_unique<kc::ExpertPool>(opt.threads, opt.pin, true, kc::PoolAffinity::All, pool_tasks);
    if (opt.verbose)
        fprintf(stderr, "strata-x: CPU expert pool, %d workers + the host%s\n", pool->workers(),
                pool_tasks > 0 ? (", " + std::to_string(pool_tasks) + " tasks a phase (STRATA_POOL_TASKS)").c_str() : "");
    act_q.resize((size_t) kTmax * kc::kNativeActBytes);
    return true;
}

/// The run's expert profile (Strata's expert_profile_save, #477, in rank_learned_profile's order): every expert of the trunk's
/// MoE layers - the ones in VRAM now first (a swap in flight counts as landed: where this run's tier ended), then the rest;
/// within each by this run's decode routing (descending), then by the profile the run started from (an expert this run
/// never routed keeps its old place), then by index - so a start from it begins where this one ended, as Strata's does.
/// "<layer> <expert> <count>" a line, in that order, which --expert-profile reads to plan the VRAM tier and the RAM copy.
/// The count (choose_split's routed mass, and the next run's prior) is this run's decode routings plus half the count the
/// loaded profile gave: a short run moves it little, an old one fades out.
/// moex, STRATA_DSV41_STRONG_LEARN on (Impl::strong_on): the experts outside VRAM by the strong-need learner's score instead
/// (then as above), and each line that score as a 4th column.
bool Engine::Impl::save_profile(const std::string& path, std::string& err) const {
    const int64_t NE = hp.n_expert, k0 = hp.n_dense * NE, k1 = std::min<int64_t>(hp.n_layer * NE, (int64_t) routed.size());
    if (k1 <= k0) {
        err = "no routed layers to save";
        return false;
    }
    std::vector<uint8_t> res((size_t) (k1 - k0), 0);
    for (int64_t key = k0; key < k1; ++key) res[(size_t) (key - k0)] = key < (int64_t) resident.size() && resident[(size_t) key] >= 0;
    for (const PendingSwap& ps : pending) {
        if (ps.key >= k0 && ps.key < k1) res[(size_t) (ps.key - k0)] = 1;
        if (ps.key_out >= k0 && ps.key_out < k1) res[(size_t) (ps.key_out - k0)] = 0;
    }
    auto prk = [&](int64_t key) -> int64_t {
        return key < (int64_t) prior_rank.size() && prior_rank[(size_t) key] >= 0 ? (int64_t) prior_rank[(size_t) key] : INT64_MAX;
    };
    std::vector<int64_t> keys;
    keys.reserve((size_t) (k1 - k0));
    for (int64_t key = k0; key < k1; ++key)
        if (hp.is_moe(key / NE)) keys.push_back(key);
    // moex (STRATA_DSV41_STRONG_LEARN): outside VRAM, the experts the prompts needed most first (Impl::strong_on); with the
    // learner off, a loaded profile's scores are written back unchanged (the frequency order as before), so a run without it
    // does not erase them
    std::vector<float> score;
    const bool by_score = strong_on && strong_run.size() == routed.size() && strong_prior.size() == routed.size();
    if (by_score) {
        const double fade = std::pow(0.5, (double) strong_calls / (double) std::max<int64_t>(1, strong_half));
        score.assign((size_t) (k1 - k0), 0.0f);
        for (int64_t key = k0; key < k1; ++key)
            score[(size_t) (key - k0)] = (float) (strong_prior[(size_t) key] * fade + strong_run[(size_t) key]);
    } else if (!strong_on && strong_prior.size() == routed.size()) {
        score.assign(strong_prior.begin() + k0, strong_prior.begin() + k1);
    }
    std::stable_sort(keys.begin(), keys.end(), [&](int64_t a, int64_t b) {
        const bool ra = res[(size_t) (a - k0)] != 0, rb = res[(size_t) (b - k0)] != 0;
        if (ra != rb) return ra;
        if (!ra && by_score && score[(size_t) (a - k0)] != score[(size_t) (b - k0)])
            return score[(size_t) (a - k0)] > score[(size_t) (b - k0)];
        if (routed[(size_t) a] != routed[(size_t) b]) return routed[(size_t) a] > routed[(size_t) b];
        const int64_t pa = prk(a), pb = prk(b);
        if (pa != pb) return pa < pb;
        return a < b;
    });
    FILE* f = fopen((path + ".tmp").c_str(), "w");
    if (!f) {
        err = "cannot write " + path;
        return false;
    }
    uint64_t total = 0, in_vram = 0;
    for (int64_t k = k0; k < k1; ++k) {
        total += routed[(size_t) k];
        in_vram += res[(size_t) (k - k0)];
    }
    // moex (DSV41_BACKLOG #57): a pack's profile names it - FNV-1a 64 of its experts.tsv - so the server starts from it only
    // on the same pack (every V4.1 pack has the same shape).  The builds before 2026-10-20's fix took 1469598103934665603 for
    // the offset basis (its last digit lost); the server accepts their digest too
    std::string pack_id;
    if (!opt.pack.empty())
        if (FILE* tf = fopen((opt.pack + "/experts.tsv").c_str(), "rb")) {
            uint64_t h = 14695981039346656037ull;
            for (int c; (c = fgetc(tf)) != EOF;) h = (h ^ (uint64_t) (unsigned char) c) * 1099511628211ull;
            fclose(tf);
            char hex[40];
            snprintf(hex, sizeof hex, "; pack fnv64:%016llx", (unsigned long long) h);
            pack_id = hex;
        }
    // (one header: its first fields are what serve/server.py's profile_shape reads; moex: the part in parentheses by mode)
    std::string what = "layer expert count; the VRAM tier first, then the hottest - Strata's #477 order";
    if (by_score) {
        char b[320];
        snprintf(b, sizeof b, "layer expert count strong; the VRAM tier first, then by the prompts' strong need, a lead over %g - "
                              "STRATA_DSV41_STRONG_LEARN, %lld calls this run, earlier ones halved every %lld",
                 (double) strong_margin, (long long) strong_calls, (long long) strong_half);
        what = b;
    } else if (!score.empty()) {
        what = "layer expert count strong; the VRAM tier first, then the hottest - Strata's #477 order; the strong-need scores as "
               "loaded, " + (strong_loaded_margin.empty() ? std::string("their margin not named") : "a lead over " + strong_loaded_margin) +
               ", the learner off";
    }
    fprintf(f, "# strata-x expert profile: n_layer %lld n_expert %lld, %zu experts, %llu decode routings this run, %llu in VRAM (%s)%s\n",
            (long long) hp.n_layer, (long long) hp.n_expert, keys.size(), (unsigned long long) total, (unsigned long long) in_vram,
            what.c_str(), pack_id.c_str());
    for (int64_t k : keys) {
        const double prior = k < (int64_t) prior_count.size() ? prior_count[(size_t) k] : 0.0;
        if (score.empty())
            fprintf(f, "%lld %lld %.1f\n", (long long) (k / NE), (long long) (k % NE), (double) routed[(size_t) k] + 0.5 * prior);
        else
            fprintf(f, "%lld %lld %.1f %.4f\n", (long long) (k / NE), (long long) (k % NE), (double) routed[(size_t) k] + 0.5 * prior,
                    (double) score[(size_t) (k - k0)]);
    }
    if (fclose(f) != 0 || rename((path + ".tmp").c_str(), path.c_str()) != 0) {
        err = "cannot write " + path;
        return false;
    }
    return true;
}

Engine::Impl::Src Engine::Impl::src(int64_t key) const {
    const int64_t NE = hp.n_expert, il = key / NE, e = key % NE;
    const Layer& l = L[(size_t) il];
    if (!ram_off.empty() && ram_off[(size_t) key] >= 0) {
        const uint8_t* p = arena->data() + ram_off[(size_t) key];
        return {p, p + l.fmt.up_off, p + l.fmt.down_off, arena_pinned};
    }
    if (l.rec_stride && !l.rec_gguf) {   // a pack's record: [gate | up | down] at e * stride (a GGUF set's: the slices below)
        const uint8_t* p = l.eg + (size_t) e * l.rec_stride;
        return {p, p + l.fmt.up_off, p + l.fmt.down_off, false};
    }
    if (l.rec_fused) {   // fused ffn_gate_up_exps: [gate | up] back to back per expert
        const uint8_t* gu = l.eg + (size_t) e * (2 * l.sg);
        return {gu, gu + l.sg, l.ed + (size_t) e * l.sd, false};
    }
    return {l.eg + (size_t) e * l.sg, l.eu + (size_t) e * l.su, l.ed + (size_t) e * l.sd, false};
}

uint8_t* Engine::Impl::slot_ptr(int32_t slot) const {
    if (slot >= n_slots) return nx_base + (size_t) (slot - n_slots) * nx_bytes;   // the drafter's region
    const Stage& g = *stages[(size_t) slot_dev[(size_t) slot]];
    if (!g.slot_off.empty()) return g.slots + g.slot_off[(size_t) (slot - g.slot_base)];   // moex (§24): sized slots
    return g.slots + (size_t) (slot - g.slot_base) * slot_bytes;
}

size_t Engine::Impl::slot_cap(int32_t slot) const {
    if (slot >= n_slots) return nx_bytes;
    const Stage& g = *stages[(size_t) slot_dev[(size_t) slot]];
    if (g.slot_off.empty()) return slot_bytes;
    const size_t k = (size_t) (slot - g.slot_base);
    return g.slot_off[k + 1] - g.slot_off[k];
}

bool Engine::Impl::init_cache(std::string& err) {
    const int64_t NE = hp.n_expert, NK = n_load * NE, NKX = n_xl * NE;   // NKX: the keys of the layers with experts
    resident.assign((size_t) NK, -1);
    heat.assign((size_t) NK, 0.0f);
    routed.assign((size_t) NK, 0);
    prior_rank.assign((size_t) NK, -1);
    prior_count.assign((size_t) NK, 0.0);
    // moex, opt-in STRATA_DSV41_STRONG_LEARN=1 (Impl::strong_on): DeepSeek-V4.1 on its SSD tier only; its half-life
    // STRATA_DSV41_STRONG_HALF=N calls (a whole number, default 200)
    const char* sl = ssd_policy::ssd_env("STRONG_LEARN");
    const bool sl_on = sl && sl[0] == '1' && sl[1] == '\0';
    if (sl && *sl && !sl_on && std::strcmp(sl, "0") != 0)
        fprintf(stderr, "strata-x: STRATA_SSD_STRONG_LEARN=%s: 1 turns it on (its half-life: STRATA_SSD_STRONG_HALF) - off\n", sl);
    else if (sl_on) {
        strong_on = rio && hp.n_expert <= 1024 && hp.n_used < 32;
        if (!strong_on) {
            fprintf(stderr, "strata-x: STRATA_SSD_STRONG_LEARN requires a supported SSD-tier router (E <= 1024, k < 32) - off\n");
        } else {
            strong_half = 200;
            if (const char* hh = ssd_policy::ssd_env("STRONG_HALF"); hh && *hh) {
                char* end = nullptr;
                const long long h = std::strtoll(hh, &end, 10);
                if (h >= 1 && end && *end == '\0') strong_half = h;
                else fprintf(stderr, "strata-x: STRATA_SSD_STRONG_HALF=%s is not a whole number of calls, 1 or more - 200\n", hh);
            }
            const char* rb = ssd_policy::ssd_env("ROUTE_BIAS");   // (route_bias_init's parse of it, which runs later)
            strong_margin = rb && std::atof(rb) > 0.0 ? (float) std::atof(rb) : 0.3f;
            // (moex: the prompt's own margin when STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN gives one - the margin its routing uses)
            if (const float pm = prompt_margin_env(); pm > 0.0f) strong_margin = pm;
            strong_run.assign((size_t) NK, 0.0f);
            strong_prior.assign((size_t) NK, 0.0f);
            strong_call.assign((size_t) NK, 0);
            // each stage's marks: mapped pinned host memory, zeroed (the kernel sets marks through the mapping; no VRAM taken),
            // its address checked on that stage's GPU
            int cur_dev = 0;
            cudaGetDevice(&cur_dev);
            for (auto& gp : stages) {
                void* hb = nullptr;
                void* dp = nullptr;
                cudaSetDevice(gp->dev);
                if (cudaHostAlloc(&hb, (size_t) NE, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(&dp, hb, 0) != cudaSuccess || dp != hb) {
                    cudaGetLastError();
                    if (hb) cudaFreeHost(hb);
                    for (auto& g2 : stages)
                        if (g2->h_smark) {
                            cudaFreeHost(g2->h_smark);
                            g2->h_smark = nullptr;
                        }
                    strong_on = false;
                    fprintf(stderr, "strata-x: STRATA_DSV41_STRONG_LEARN: its pinned marks could not be had (or not at one "
                                    "address on the GPUs) - off\n");
                    break;
                }
                std::memset(hb, 0, (size_t) NE);
                gp->h_smark = static_cast<uint8_t*>(hb);
            }
            cudaSetDevice(cur_dev);
            if (strong_on) {
                fprintf(stderr, "strata-x: the strong-need learner (STRATA_DSV41_STRONG_LEARN): the prompts' experts chosen by a "
                                "lead over %g, counted once a call; the profile's earlier counts halve every %lld calls\n",
                        (double) strong_margin, (long long) strong_half);
            } else {
                strong_run.clear();
                strong_prior.clear();
                strong_call.clear();
            }
        }
    }
    ram_off.assign((size_t) NK, -1);
    ram_cap.assign((size_t) NK, 0);
    khash.assign((size_t) NK * 3, 0);
    khash_ok.assign((size_t) NK, 0);
    khash_cache_open();   // (moex: STRATA_DSV41_KHASH_CACHE - earlier runs' hashes, used at first fills only)
    xpool.clear();
    // THE SLOT SIZE: uniform slots (Strata's), sized to hold the most experts per byte of VRAM.  Strata's packs have one blob
    // size; a GGUF mixes them (unsloth's UD-IQ2_XXS: 7.2 MiB in 39 layers, 8.4-9.4 MiB in three): slots of the largest blob
    // would waste ~23% of the tier, so the size maximising (experts it can hold) / (bytes per slot) wins and a layer whose
    // blob is larger stays on the CPU (the checks below).  One blob size: that size, as before.
    {
        std::map<size_t, int64_t> by_size;   // blob size -> trunk experts of that size (GPU-supported formats)
        int64_t all = 0;
        for (int64_t il = hp.n_dense; il < hp.n_layer; ++il) {
            if (!hp.is_moe(il)) continue;
            const kc::NativeFmt& f = L[(size_t) il].fmt;
            if (!kn::native_mmvq_supported(f.gu_type) || !kn::native_mmvq_supported(f.up_type()) ||
                !kn::native_mmvq_supported(f.d_type)) continue;   // CPU only
            by_size[(f.bytes + 255) & ~(size_t) 255] += NE;
            all += NE;
        }
        double best = -1.0;
        int64_t covered = 0;
        for (const auto& [sz, cnt] : by_size) {   // ascending sizes: a slot of `sz` holds every expert up to it
            covered += cnt;
            const double score = (double) covered / (double) sz;
            if (score > best) {
                best = score;
                slot_bytes = sz;
            }
        }
        if (opt.verbose && by_size.size() > 1)
            fprintf(stderr, "strata-x: expert blobs of %zu sizes: slots of %.2f MiB hold %.0f%% of the trunk's experts; the larger layers' "
                            "experts stay on the CPU\n",
                    by_size.size(), slot_bytes / 1048576.0, 100.0 * [&] {
                        int64_t c = 0;
                        for (const auto& [sz, cnt] : by_size) c += sz <= slot_bytes ? cnt : 0;
                        return (double) c / (double) std::max<int64_t>(1, all);
                    }());
    }
    if (slot_bytes > 0 && cudaMallocHost(&staging, std::max({slot_bytes, (size_t) blob_max, (size_t) (rio ? rio->slot : 0)})) != cudaSuccess)
        return fail(err, "cannot allocate the slot staging buffer");
    // THE DRAFTER'S REGION (Strata: "all 512 experts resident", allocated before the cache): the NextN layer's experts, all
    // of them, on the last GPU in an allocation of their own (their blob may not fit a trunk slot)
    nx_count = 0;
    nx_requanted = false;
    if (mtp_on && hp.arch == Arch::mimo2) last_stage().mtp_resident = true;   // its MTP blocks have dense FFNs: nothing to place
    const bool b3_mtp_cpu = std::getenv("STRATA_B3_MTP_CPU") && std::getenv("STRATA_B3_MTP_CPU")[0] == '1';
    const bool m5_mtp_cpu = std::getenv("STRATA_M5_MTP_CPU") && std::getenv("STRATA_M5_MTP_CPU")[0] == '1';
    if (mtp_on && hp.arch == Arch::mistral5 && !hp.is_moe(hp.n_layer)) last_stage().mtp_resident = true;
    if (mtp_on && (hp.arch == Arch::glm5 || (hp.arch == Arch::bailingmoe3 && !b3_mtp_cpu) ||
                   (hp.arch == Arch::mistral5 && hp.is_moe(hp.n_layer) && !m5_mtp_cpu)) && opt.expert_slots != 0) {
        Stage& lg = last_stage();
        Layer& nl = L[(size_t) hp.n_layer];
        const int64_t nf_nx = hp.ff_exp(hp.n_layer);
        kc::NativeFmt f = nl.fmt;
        int dq_gu = -1, dq_d = -1;
        std::string dq_err;
        bool do_requant = false;
        // (each family its own names: Ling STRATA_DSV41_DRAFT_EXPS_QTYPE as before, Mistral 5 STRATA_SSD_DRAFT_EXPS_QTYPE - a
        // DeepSeek-V4.1 setting exported in the same shell is not Mistral 5's, nor the reverse)
        if ((hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5) &&
            parse_draft_exps_qtype(dq_gu, dq_d, dq_err,
                                   hp.arch == Arch::mistral5 ? "STRATA_SSD_DRAFT_EXPS_QTYPE" : "STRATA_DSV41_DRAFT_EXPS_QTYPE")) {
            kc::NativeFmt rf{};
            if (hp.arch == Arch::mistral5) {
                if (!kc::native_fmt_nongated(dq_gu, dq_d, hp.ex(), nf_nx, f.relu2_clamp, rf, dq_err))
                    return fail(err, "mistral5 draft requant: " + dq_err);
            } else {
                if (!kc::native_fmt(dq_gu, dq_gu, dq_d, hp.n_embd, nf_nx, rf, dq_err))
                    return fail(err, "bailingmoe3 draft requant: " + dq_err);
                rf.swiglu_limit = f.swiglu_limit;
                rf.post_silu_clamp = f.post_silu_clamp;
            }
            f = rf;
            do_requant = true;
        } else if (!dq_err.empty()) {
            return fail(err, dq_err);
        }
        const int nx_in = (int) hp.ex();
        const bool grouped = kn::native_mmvq_grouped_supported(f.gu_type, nx_in) &&
                             kn::native_mmvq_grouped_supported(f.up_type(), nx_in) &&
                             kn::native_mmvq_grouped_supported(f.d_type, (int) nf_nx);
        cudaSetDevice(lg.dev);
        nx_bytes = (f.bytes + 255) & ~(size_t) 255;
        if (grouped && cudaMalloc(&nx_base, (size_t) NE * nx_bytes) == cudaSuccess) {
            if (do_requant) {
                const auto trq = clk::now();
                const bool ng = f.non_gated;
                const char* aname = hp.arch == Arch::mistral5 ? "mistral5" : "bailingmoe3";
                const size_t tot = (size_t) NE * nx_bytes;
                std::vector<uint8_t> hbuf(tot, 0);
                // Hash the source GGUF metadata (path, size and time + byte offsets + types) for cache invalidation: a file
                // converted again in place is another model
                uint64_t sh = 14695981039346656037ull;
                auto hmix = [&](const void* p, size_t n) {
                    const uint8_t* b = static_cast<const uint8_t*>(p);
                    for (size_t i = 0; i < n; ++i) { sh ^= b[i]; sh *= 1099511628211ull; }
                };
                for (int r = 0; r < 3; ++r) {
                    if (ng && r == 1) continue;
                    const std::string& sp = nl.rec_gguf ? xg[nl.f_shard[r]]->path() : gm->shard(nl.f_shard[r]).path();
                    hmix(sp.data(), sp.size());
                    struct stat sst{};
                    if (::stat(sp.c_str(), &sst) == 0) {
                        const int64_t fv[3] = {(int64_t) sst.st_size, (int64_t) sst.st_mtim.tv_sec, (int64_t) sst.st_mtim.tv_nsec};
                        hmix(fv, sizeof fv);
                    }
                    hmix(&nl.f_off[r], sizeof(nl.f_off[r]));
                }
                hmix(&nl.fmt.gu_type, sizeof(int));
                hmix(&nl.fmt.d_type, sizeof(int));
                hmix(&nl.rec_fused, sizeof(nl.rec_fused));
                if (ng) hmix(&ng, sizeof(ng));
                const char* cpath = hp.arch == Arch::mistral5 ? std::getenv("STRATA_SSD_DRAFT_EXPS_CACHE") : ssd_policy::ssd_env("DRAFT_EXPS_CACHE");
                bool hit = load_draft_exps_cache(cpath, sh, 1, NE, hp.ex(), nf_nx, dq_gu, dq_d,
                                                 (uint64_t) nx_bytes, hbuf.data(), (uint64_t) tot);
                if (!hit) {
                    // Read the NextN layer's expert tensors (3 gated, or 2 non-gated for Mistral 5) and requantize in parallel
                    const int src_t[3] = {nl.fmt.gu_type, nl.fmt.up_type(), nl.fmt.d_type};
                    const int dst_t[3] = {dq_gu, dq_gu, dq_d};
                    const size_t src_sz[3] = {nl.sg, nl.su, nl.sd};
                    const uint64_t src_stride[3] = {nl.rec_fused ? (uint64_t) 2 * nl.sg : (uint64_t) nl.sg,
                                                    nl.rec_fused ? (uint64_t) 2 * nl.sg : (uint64_t) nl.su,
                                                    (uint64_t) nl.sd};
                    const size_t dst_off[3] = {0, f.up_off, f.down_off};
                    const int64_t rows3[3] = {nf_nx, nf_nx, hp.ex()};
                    const int64_t cols3[3] = {hp.ex(), hp.ex(), nf_nx};
                    int fds[3] = {-1, -1, -1};
                    for (int r = 0; r < 3; ++r) {
                        if (ng && r == 1) continue;
                        const std::string& sp = nl.rec_gguf ? xg[nl.f_shard[r]]->path() : gm->shard(nl.f_shard[r]).path();
                        fds[r] = open(sp.c_str(), O_RDONLY);
                        if (fds[r] < 0) {
                            for (int j = 0; j < r; ++j)
                                if (fds[j] >= 0) close(fds[j]);
                            cudaFree(nx_base);
                            nx_base = nullptr;
                            return fail(err, std::string(aname) + " draft requant: cannot open " +
                                                 sp.substr(sp.find_last_of('/') == std::string::npos ? 0 : sp.find_last_of('/') + 1));
                        }
                    }
                    std::atomic<int64_t> next_e{0};
                    std::atomic<bool> rq_bad{false};
                    const int nthr = std::min<int>(16, std::max<int>(1, (int) std::thread::hardware_concurrency() / 2));
                    std::vector<std::thread> rth;
                    for (int ti = 0; ti < nthr; ++ti)
                        rth.emplace_back([&] {
                            std::vector<uint8_t> sbuf(std::max({src_sz[0], src_sz[1], src_sz[2]}));
                            for (int64_t e; !rq_bad && (e = next_e.fetch_add(1)) < NE;) {
                                uint8_t* dst_e = hbuf.data() + (size_t) e * nx_bytes;
                                for (int r = 0; r < 3; ++r) {
                                    if (ng && r == 1) continue;
                                    const off_t off = (off_t) (nl.f_off[r] + (uint64_t) e * src_stride[r]);
                                    size_t got = 0;
                                    while (got < src_sz[r]) {
                                        const ssize_t n = pread(fds[r], sbuf.data() + got, src_sz[r] - got, off + (off_t) got);
                                        if (n <= 0) { rq_bad = true; break; }
                                        got += (size_t) n;
                                    }
                                    if (rq_bad || !requant_expert_part(src_t[r], sbuf.data(), dst_t[r],
                                                                       dst_e + dst_off[r], rows3[r], cols3[r])) {
                                        rq_bad = true;
                                        break;
                                    }
                                }
                            }
                        });
                    for (auto& t : rth) t.join();
                    for (int r = 0; r < 3; ++r) {
                        if (fds[r] < 0) continue;
                        if (!(nl.rec_fused && r == 1))
                            posix_fadvise(fds[r], (off_t) nl.f_off[r], (off_t) ((uint64_t) NE * src_stride[r]), POSIX_FADV_DONTNEED);
                        close(fds[r]);
                    }
                    if (rq_bad) {
                        cudaFree(nx_base);
                        nx_base = nullptr;
                        return fail(err, std::string(aname) + " draft requant failed");
                    }
                    save_draft_exps_cache(cpath, sh, 1, NE, hp.ex(), nf_nx, dq_gu, dq_d,
                                          (uint64_t) nx_bytes, hbuf.data(), (uint64_t) tot);
                }
                if (cudaMemcpy(nx_base, hbuf.data(), tot, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFree(nx_base);
                    nx_base = nullptr;
                    return fail(err, std::string(aname) + " draft requant H2D copy failed");
                }
                nl.fmt = f;
                nx_requanted = true;
                if (opt.verbose) {
                    const std::string qlabel = dq_gu == dq_d
                        ? std::string(strata::ggml_type_name((uint32_t) dq_gu))
                        : std::string(strata::ggml_type_name((uint32_t) dq_gu)) + ":" + strata::ggml_type_name((uint32_t) dq_d);
                    fprintf(stderr, "strata-x: %s NextN drafter experts %s: %.2f GiB (%s) in %.1f s%s\n",
                            aname, hit ? "loaded from cache" : "requantized", (double) tot / 1073741824.0,
                            qlabel.c_str(), ms_since(trq) / 1000.0,
                            hit ? "" : (cpath && *cpath ? " (saved to cache)" : ""));
                }
            }
            nx_count = NE;
            lg.mtp_resident = true;
        } else {
            cudaGetLastError();
            nx_base = nullptr;
            if (opt.verbose)
                fprintf(stderr, "strata-x: the drafter's experts are not resident in VRAM (%s): draft steps run eagerly on the CPU pool\n",
                        !grouped ? "no grouped kernels for their type" : "no room");
        }
        reset_dev_cache();
    }

    // ---- 1. the VRAM slots, allocated LAST (Strata): what each GPU has left once its reserve stays free
    int64_t total = 0;
    std::vector<int32_t> plan_slot((size_t) NK, -1);   // [key]: its planned slot (2. below; 1' places them itself)
    // moex (DSV41_PLAN §24, for checks): STRATA_X_STAGE_SLOTS=N0,N1,... - at most Ni slots on stage i, so two layouts can
    // hold the same experts (an absent or empty entry: no cap)
    auto stage_cap = [](size_t di) -> int64_t {
        const char* e = std::getenv("STRATA_X_STAGE_SLOTS");
        for (size_t i = 0; e && *e; ++i) {
            if (i == di) return *e != ',' ? std::atoll(e) : INT64_MAX;
            e = std::strchr(e, ',');
            if (e) ++e;
        }
        return INT64_MAX;
    };
    // moex (DSV41_PLAN §24), opt-in STRATA_DSV41_SLOT_SIZES=1: 1' - each slot the size of its expert's blob.  The plan's order
    // (the profile's lines, then expert e of every layer for e = 0, 1, ...) placed GPU by GPU while the next expert fits what
    // the GPU has left (its reserve kept) and --expert-slots: a uniform slot of the largest blob left GPU 0, whose layers
    // hold none that large, 8-24% of each slot empty (q3q2u: 11.1-13.4 MiB experts in 14.5 MiB slots)
    if (const char* e = ssd_policy::ssd_env("SLOT_SIZES"); e && e[0] == '1' &&
        (hp.v41 || rio || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5) &&
        (nx_count == 0 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5) &&
        opt.expert_slots != 0 && slot_bytes > 0)
        slot_sized = true;
    if (slot_sized) {
        // Non-DSV4.1 exact-sized families (Inkling 2, BailingMoE3): let every GPU-supported layer use its own exact
        // slot size even when wider than the uniform-slot density optimum. Keep DSV4.1's measured slot_bytes cap intact.
        if (!hp.v41) {
            for (int64_t il = hp.n_dense; il < hp.n_layer; ++il) {
                if (!hp.is_moe(il)) continue;
                const kc::NativeFmt& f = L[(size_t) il].fmt;
                if (kn::native_mmvq_supported(f.gu_type) && kn::native_mmvq_supported(f.up_type()) &&
                    kn::native_mmvq_supported(f.d_type))
                    slot_bytes = std::max<size_t>(slot_bytes, (f.bytes + 255) & ~(size_t) 255);
            }
        }
        const int64_t slot_xl = nx_own_place() ? hp.n_layer : n_xl;
        std::vector<int64_t> order;
        std::vector<char> seen((size_t) NK, 0);
        if (!opt.expert_profile.empty())
            if (FILE* fp = fopen(opt.expert_profile.c_str(), "r")) {
                char line[1024];   // (moex: a long header read whole)
                while (fgets(line, sizeof line, fp)) {
                    long long il, e2;
                    double c;
                    if (line[0] == '#' || sscanf(line, "%lld %lld %lf", &il, &e2, &c) != 3) continue;
                    if (il < hp.n_dense || il >= slot_xl || !hp.is_moe(il) || e2 < 0 || e2 >= NE) continue;
                    const int64_t key = il * NE + e2;
                    if (!seen[(size_t) key]) {
                        seen[(size_t) key] = 1;
                        order.push_back(key);
                    }
                }
                fclose(fp);
            }
        for (int64_t e2 = 0; e2 < NE; ++e2)
            for (int64_t il = hp.n_dense; il < slot_xl; ++il)
                if (hp.is_moe(il) && !seen[(size_t) (il * NE + e2)]) order.push_back(il * NE + e2);
        for (auto& gp : stages) {
            Stage& g = *gp;
            cudaSetDevice(g.dev);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const size_t reserve = (size_t) (g.di == 0 ? opt.vram_reserve_mib : opt.vram_reserve_later_mib) << 20;
            const size_t room = free_b > reserve ? free_b - reserve : 0;
            const int64_t cap = std::min(opt.expert_slots > 0 ? std::max<int64_t>(0, opt.expert_slots - total) : NK, stage_cap((size_t) g.di));
            g.slot_base = total;
            g.slot_off.assign(1, 0);
            for (int64_t key : order) {
                const int64_t il = key / NE;
                if (ldev[(size_t) il] != g.di) continue;
                const kc::NativeFmt& f = L[(size_t) il].fmt;
                if (!kn::native_mmvq_supported(f.gu_type) || !kn::native_mmvq_supported(f.up_type()) ||
                    !kn::native_mmvq_supported(f.d_type) || f.bytes > slot_bytes) continue;
                const size_t sz = (f.bytes + kSlotUnit - 1) / kSlotUnit * kSlotUnit;
                if (g.slot_off.back() + sz > room || (int64_t) g.slot_off.size() - 1 >= cap) break;   // the order's next does not fit
                plan_slot[(size_t) key] = (int32_t) (g.slot_base + (int64_t) g.slot_off.size() - 1);
                g.slot_off.push_back(g.slot_off.back() + sz);
            }
            g.n_slots = (int64_t) g.slot_off.size() - 1;
            if (g.n_slots == 0) {
                g.slot_off.clear();
            } else if (kv_grow) {
                // Back exact-sized slots on VMM so top slots can retire cleanly as growable KV caches expand.
                if (slot_vmm.size() < stages.size()) slot_vmm.resize(stages.size());
                if (slot_floor.size() < stages.size()) slot_floor.assign(stages.size(), 0);
                if (slot_n0.size() < stages.size()) slot_n0.assign(stages.size(), 0);
                slot_n0[(size_t) g.di] = g.n_slots;
                const size_t tot_slot_b = g.slot_off.back();
                if (!vmm_reserve(slot_vmm[(size_t) g.di], g.dev, tot_slot_b, err) ||
                    !vmm_map_to(slot_vmm[(size_t) g.di], tot_slot_b, err))
                    return fail(err, "the expert slots on GPU " + std::to_string(g.dev) + ": " + err);
                g.slots = reinterpret_cast<uint8_t*>(slot_vmm[(size_t) g.di].va);
                g.slots_is_vmm = true;
                uint64_t later = 0;
                for (int64_t il = 0; il < n_load && il < (int64_t) kv_vmm.size(); ++il) {
                    if (kv_vmm[(size_t) il].va && kv_vmm[(size_t) il].dev == g.dev)
                        later += (kv_vmm[(size_t) il].reserved - kv_vmm[(size_t) il].mapped) +
                                 (pool_vmm[(size_t) il].va ? (pool_vmm[(size_t) il].reserved - pool_vmm[(size_t) il].mapped) : 0);
                    if (hp.arch == Arch::mistral5)
                        for (int k = 0; k < 4; ++k)
                            if (il < (int64_t) m5_vmm[k].size() && m5_vmm[k][(size_t) il].va && m5_vmm[k][(size_t) il].dev == g.dev)
                                later += m5_vmm[k][(size_t) il].reserved - m5_vmm[k][(size_t) il].mapped;
                }
                if (g.last && ik_dsp)
                    for (size_t j = 0; j < ik_dsp->gl_k_vmm.size(); ++j)
                        if (ik_dsp->gl_k_vmm[j].va && ik_dsp->gl_k_vmm[j].dev == g.dev)
                            later += (ik_dsp->gl_k_vmm[j].reserved - ik_dsp->gl_k_vmm[j].mapped) +
                                     (ik_dsp->gl_v_vmm[j].reserved - ik_dsp->gl_v_vmm[j].mapped);
                int64_t fl = g.n_slots;
                while (fl > 0 && tot_slot_b - g.slot_off[(size_t) fl] < later + (64ull << 20)) --fl;
                slot_floor[(size_t) g.di] = fl;
                cudaMemset(g.slots, 0, tot_slot_b);
            } else if (cudaMalloc(&g.slots, g.slot_off.back()) != cudaSuccess) {
                return fail(err, "cannot allocate the expert slots on GPU " + std::to_string(g.dev));
            } else {
                cudaMemset(g.slots, 0, g.slot_off.back());   // a slot read before it is filled: zeros
            }
            total += g.n_slots;
            if (opt.verbose)
                fprintf(stderr, "strata-x: GPU %d: %lld expert slots of their experts' sizes (%.2f GiB, %.2f MiB on average; "
                                "STRATA_DSV41_SLOT_SIZES), %zu MiB left free\n", g.dev, (long long) g.n_slots,
                        (g.n_slots ? g.slot_off.back() : 0) / 1073741824.0,
                        g.n_slots ? (double) g.slot_off.back() / (double) g.n_slots / 1048576.0 : 0.0,
                        (size_t) ((free_b - (g.n_slots ? g.slot_off.back() : 0)) >> 20));
        }
    }
    if (opt.expert_slots != 0 && slot_bytes > 0 && !slot_sized)
        for (auto& gp : stages) {
            Stage& g = *gp;
            cudaSetDevice(g.dev);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const int64_t reserve = (g.di == 0 ? opt.vram_reserve_mib : opt.vram_reserve_later_mib) << 20;
            int64_t fit = free_b > (size_t) reserve ? (int64_t) ((free_b - (size_t) reserve) / slot_bytes) : 0;
            int64_t mine = 0;
            for (int64_t il = hp.n_dense; il < hp.n_layer; ++il)
                if (hp.is_moe(il) && ldev[(size_t) il] == g.di && L[(size_t) il].fmt.bytes <= slot_bytes) mine += NE;
            int64_t want = std::min(fit, mine);
            if (opt.expert_slots > 0) want = std::min(want, std::max<int64_t>(0, opt.expert_slots - total));
            want = std::min(want, stage_cap((size_t) g.di));
            if (want > 0 && kv_grow) {
                // moex (2026-11-19, STRATA_HY4_KV_GROW): the slots on VMM, so the top ones can give their memory to the sparse
                // layers' caches as the context grows (hy4_retire_slots); the floor: what fits beside the whole context's caches
                if (slot_vmm.size() < stages.size()) slot_vmm.resize(stages.size());
                if (slot_floor.size() < stages.size()) slot_floor.assign(stages.size(), 0);
                if (slot_n0.size() < stages.size()) slot_n0.assign(stages.size(), 0);
                slot_n0[g.di] = want;
                if (!vmm_reserve(slot_vmm[g.di], g.dev, (size_t) want * slot_bytes, err) ||
                    !vmm_map_to(slot_vmm[g.di], (size_t) want * slot_bytes, err))
                    return fail(err, "the expert slots on GPU " + std::to_string(g.dev) + ": " + err);
                g.slots = reinterpret_cast<uint8_t*>(slot_vmm[g.di].va);
                g.slots_is_vmm = true;
                uint64_t later = 0;   // this stage's caches still to be mapped, at the whole context
                for (int64_t il = 0; il < n_load && il < (int64_t) kv_vmm.size(); ++il) {
                    if (kv_vmm[(size_t) il].va && kv_vmm[(size_t) il].dev == g.dev)
                        later += (kv_vmm[(size_t) il].reserved - kv_vmm[(size_t) il].mapped) +
                                 (pool_vmm[(size_t) il].va ? (pool_vmm[(size_t) il].reserved - pool_vmm[(size_t) il].mapped) : 0);
                    if (hp.arch == Arch::mistral5)
                        for (int k = 0; k < 4; ++k)
                            if (il < (int64_t) m5_vmm[k].size() && m5_vmm[k][(size_t) il].va && m5_vmm[k][(size_t) il].dev == g.dev)
                                later += m5_vmm[k][(size_t) il].reserved - m5_vmm[k][(size_t) il].mapped;
                }
                if (g.last && ik_dsp)
                    for (size_t j = 0; j < ik_dsp->gl_k_vmm.size(); ++j)
                        if (ik_dsp->gl_k_vmm[j].va && ik_dsp->gl_k_vmm[j].dev == g.dev)
                            later += (ik_dsp->gl_k_vmm[j].reserved - ik_dsp->gl_k_vmm[j].mapped) +
                                     (ik_dsp->gl_v_vmm[j].reserved - ik_dsp->gl_v_vmm[j].mapped);
                slot_floor[g.di] = std::max<int64_t>(0, want - (int64_t) ((later + (64ull << 20) + slot_bytes - 1) / slot_bytes));
                if (opt.verbose)
                    fprintf(stderr, "strata-x: GPU %d: %lld of its expert slots give their memory to the caches as the context grows "
                                    "(STRATA_HY4_KV_GROW; %lld stay at the whole context)\n", g.dev, (long long) (want - slot_floor[g.di]),
                            (long long) slot_floor[g.di]);
            } else if (want > 0 && cudaMalloc(&g.slots, (size_t) want * slot_bytes) != cudaSuccess) {
                return fail(err, "cannot allocate the expert slots on GPU " + std::to_string(g.dev));
            }
            if (want > 0) cudaMemset(g.slots, 0, (size_t) want * slot_bytes);   // a slot read before it is filled: zeros
            g.n_slots = want > 0 ? want : 0;
            g.slot_base = total;
            total += g.n_slots;
            if (opt.verbose)
                fprintf(stderr, "strata-x: GPU %d: %lld expert slots (%.2f GiB), %zu MiB left free\n", g.dev, (long long) g.n_slots,
                        (double) g.n_slots * slot_bytes / 1073741824.0, (size_t) ((free_b - (size_t) g.n_slots * slot_bytes) >> 20));
        }
    reset_dev_cache();
    n_slots = total;
    const int64_t n_all = n_slots + nx_count;   // the trunk's slots, then the drafter's region
    owner.assign((size_t) n_all, -1);
    slot_pending.assign((size_t) n_all, 0);
    key_pending.assign((size_t) NK, 0);
    slot_dev.assign((size_t) n_all, (int) stages.size() - 1);
    slot_pinned.assign((size_t) n_all, 0);
    for (auto& gp : stages)
        for (int64_t k = 0; k < gp->n_slots; ++k) slot_dev[(size_t) (gp->slot_base + k)] = gp->di;
    for (int64_t k = 0; k < nx_count; ++k) slot_pinned[(size_t) (n_slots + k)] = 1;

    // ---- 2. the VRAM plan: the drafter's experts pinned in the last GPU's first slots (Strata: "all 512 experts resident"),
    //         then the expert profile, hottest first, each pair on its layer's GPU while that GPU has slots
    std::vector<int64_t> rank;   // every key, the profile's order first (the RAM budget's order)
    std::vector<char> ranked((size_t) NK, 0);
    for (int64_t e = 0; e < nx_count; ++e) plan_slot[(size_t) (hp.n_layer * NE + e)] = (int32_t) (n_slots + e);
    int64_t filled = slot_sized ? n_slots : 0;
    {
        std::vector<int64_t> next(stages.size(), 0);
        if (slot_sized)   // 1' placed them: every slot is planned, this pass only ranks the profile
            for (size_t di = 0; di < stages.size(); ++di) next[di] = stages[di]->n_slots;
        if (!opt.expert_profile.empty()) {
            FILE* fp = fopen(opt.expert_profile.c_str(), "r");
            if (!fp) return fail(err, "cannot read " + opt.expert_profile);
            char line[1024];   // (moex: a header whole - the learner's saves name their margin late in it; the lines are short)
            int64_t n_scored = 0;   // (moex: lines with the strong-need learner's score)
            bool first_line = true;
            while (fgets(line, sizeof line, fp)) {
                long long il, e;
                double c, sc = 0.0;
                if (first_line && line[0] == '#') {   // (moex: the margin a learner's save names - "a lead over M")
                    if (const char* lo = std::strstr(line, "a lead over "); lo) {
                        char* end = nullptr;
                        const double mv = std::strtod(lo + 12, &end);
                        if (end != lo + 12 && mv > 0.0) strong_loaded_margin.assign(lo + 12, (size_t) (end - (lo + 12)));
                    }
                }
                first_line = false;
                if (line[0] == '#') continue;
                const int nf = sscanf(line, "%lld %lld %lf %lf", &il, &e, &c, &sc);
                if (nf < 3) continue;
                if (il < hp.n_dense || il >= n_xl || !hp.is_moe(il) || e < 0 || e >= NE) continue;
                const int64_t key = il * NE + e;
                if (!ranked[(size_t) key]) {
                    ranked[(size_t) key] = 1;
                    prior_rank[(size_t) key] = (int32_t) rank.size();   // the saved profile's tie-break (save_profile)
                    prior_count[(size_t) key] = c;
                    if (nf == 4 && std::isfinite(sc)) {   // (moex: the strong-need learner's score; kept with it off too)
                        ++n_scored;
                        if (strong_prior.empty()) strong_prior.assign((size_t) NK, 0.0f);
                        if (sc > 0.0 && key < (int64_t) strong_prior.size()) strong_prior[(size_t) key] = (float) sc;
                    }
                    rank.push_back(key);
                }
                if (plan_slot[(size_t) key] >= 0 || L[(size_t) il].fmt.bytes > slot_bytes || n_slots == 0) continue;
                if (il >= hp.n_layer && nx_own_place()) continue;
                const int di = ldev[(size_t) il];
                Stage& g = *stages[(size_t) di];
                if (next[(size_t) di] >= g.n_slots) continue;
                plan_slot[(size_t) key] = (int32_t) (g.slot_base + next[(size_t) di]++);
                ++filled;   // usage starts at 0: the profile places the experts, this run's own traffic ranks them (Strata)
            }
            fclose(fp);
            const std::string prof_name = opt.expert_profile.substr(opt.expert_profile.find_last_of('/') + 1);
            if (strong_on && n_scored == 0)
                fprintf(stderr, "strata-x: the strong-need learner: %s has no scores (no 4th column) - it starts from this run's "
                                "own counts (a seed: moex/tools/dsv41/strong_profile.py --strong-column)\n", prof_name.c_str());
            if (!strong_on && n_scored > 0)
                fprintf(stderr, "strata-x: %s has the strong-need learner's scores (a 4th column); with the learner off this run "
                                "adds none, and its saves carry them unchanged\n", prof_name.c_str());
            if (strong_on && n_scored > 0 && !strong_loaded_margin.empty() &&
                std::fabs(std::atof(strong_loaded_margin.c_str()) - strong_margin) > 1e-6)
                fprintf(stderr, "strata-x: the strong-need learner: %s's scores count leads over %s, this run over %g - the units "
                                "differ\n", prof_name.c_str(), strong_loaded_margin.c_str(), (double) strong_margin);
        } else if (strong_on) {
            fprintf(stderr, "strata-x: the strong-need learner: no expert profile - it starts from this run's own counts\n");
        }
        for (int64_t key = hp.n_dense * NE; key < NKX; ++key)
            if (hp.is_moe(key / NE) && !ranked[(size_t) key]) rank.push_back(key);   // the rest in layer order
        // NO PROFILE (or a short one): the slots left are spread over the layers, expert 0 of every layer, then expert 1, ... -
        // nothing is known about the routing, but every slot holds an expert, so the RAM copy (the complement) is no bigger
        // than with a profile and fits as well; the adaptive tier then trades them for this run's hot ones (exchanges)
        bool any = true;
        for (int64_t e = 0; any && n_slots > 0; ++e) {
            any = false;
            for (int64_t il = hp.n_dense; il < n_xl && e < NE; ++il) {
                if (!hp.is_moe(il) || (il >= hp.n_layer && nx_own_place())) continue;
                const int64_t key = il * NE + e;
                const int di = ldev[(size_t) il];
                Stage& g = *stages[(size_t) di];
                if (next[(size_t) di] >= g.n_slots) continue;
                any = true;
                if (plan_slot[(size_t) key] >= 0 || L[(size_t) il].fmt.bytes > slot_bytes) continue;
                plan_slot[(size_t) key] = (int32_t) (g.slot_base + next[(size_t) di]++);
                ++filled;
            }
            if (e >= NE) break;
        }
    }

    // ---- 3. the RAM plan (pin_cache_complement): the complement, then the lend region, within the budget
    if (rio)
        if (const char* xe = ssd_policy::ssd_env("XBLOBS"); xe && xe[0])
            opt.exchange_blobs = std::max(0, std::atoi(xe));
    const uint64_t xblob = ((uint64_t) blob_max + 4095) & ~(uint64_t) 4095;
    const uint64_t xbytes = opt.experts_in_ram == 0 ? 0 : (uint64_t) std::max(0, opt.exchange_blobs) * xblob;
    uint64_t comp = 0;
    for (int64_t key = hp.n_dense * NE; key < NKX; ++key)
        if (hp.is_moe(key / NE) && plan_slot[(size_t) key] < 0) comp += L[(size_t) (key / NE)].fmt.bytes;
    const uint64_t avail_now = meminfo_kb("MemAvailable") * 1024ull,   // (moex §73: less the cache's bytes still being faulted in)
                   pend = rio ? rio->pin_pending.load(std::memory_order_acquire) : 0, avail = avail_now > pend ? avail_now - pend : 0;
    const double head_gib = opt.experts_in_ram == 1 ? std::min(opt.resident_headroom_gib, 4.0) : opt.resident_headroom_gib;
    const uint64_t headroom = (uint64_t) (head_gib * 1073741824.0);
    const uint64_t budget = opt.experts_in_ram == 0 ? 0 : avail > headroom ? avail - headroom : 0;
    std::vector<char> in_ram((size_t) NK, 0);
    uint64_t want_ram = 0;
    bool what_fits = false, lend_kept_all = true, whole = false, arena_failed = false;
    int64_t lend_kept = 0;
    lend_slot.assign((size_t) n_slots, 0);   // (moex, PORT_AUDIT_ALL §6: the lend region's slots, below)
    if (budget > 0 && comp + xbytes <= budget) {
        whole = true;   // (moex, PORT_AUDIT_ALL §6: the plan holds every expert outside VRAM)
        for (int64_t key = hp.n_dense * NE; key < NKX; ++key)
            if (hp.is_moe(key / NE) && plan_slot[(size_t) key] < 0) in_ram[(size_t) key] = 1;
        want_ram = comp;
        // the lend region: from each stage's top slot down, alternating the stages, while it fits
        std::vector<int64_t> at(stages.size());
        for (size_t di = 0; di < stages.size(); ++di) at[di] = stages[di]->n_slots - 1;
        std::vector<int32_t> slot_key((size_t) n_slots, -1);   // the trunk's slots (the drafter's region is never lent)
        for (int64_t key = 0; key < NK; ++key)
            if (plan_slot[(size_t) key] >= 0 && plan_slot[(size_t) key] < n_slots) slot_key[(size_t) plan_slot[(size_t) key]] = (int32_t) key;
        for (bool more = true; more;) {
            more = false;
            for (size_t di = 0; di < stages.size(); ++di) {
                Stage& g = *stages[di];
                const int64_t floor_ = g.n_slots - g.lendable();
                if (at[di] < floor_) continue;
                const int64_t slot = g.slot_base + at[di]--;
                more = more || at[di] >= floor_;
                const int32_t key = slot_key[(size_t) slot];
                if (key < 0 || slot_pinned[(size_t) slot]) continue;
                const uint64_t b = L[(size_t) (key / NE)].fmt.bytes;
                if (want_ram + b + xbytes > budget) {
                    lend_kept_all = false;
                    continue;
                }
                in_ram[(size_t) key] = 1;
                want_ram += b;
                ++lend_kept;
                lend_slot[(size_t) slot] = 1;
            }
        }
    } else if (budget > xbytes) {   // Strata's "what fits": the hottest of the complement by the profile, the rest from the files
        what_fits = true;
        lend_kept_all = false;
        for (int64_t key : rank) {
            if (plan_slot[(size_t) key] >= 0) continue;
            const uint64_t b = L[(size_t) (key / NE)].fmt.bytes;
            if (want_ram + b + xbytes > budget) continue;
            in_ram[(size_t) key] = 1;
            want_ram += b;
        }
    }
    // (moex, PORT_AUDIT_ALL §6b) whether the plan holds experts (recycling's gate, ram_experts); one that holds none - a budget
    // at most the exchange blobs' bytes, or one too small for any expert beside them - is an arena of exchange blobs only
    // (the start line says so, where there are exchange blobs and a complement to miss)
    const bool holds_experts = whole || want_ram > 0;
    const bool xonly = budget > 0 && !holds_experts && xbytes > 0 && comp > 0;

    // ---- 4. the arena: layer by layer (per-layer registration bounds), the planned blobs in expert order, then the exchanges
    std::vector<uint64_t> bounds;
    uint64_t off = 0;
    for (int64_t il = hp.n_dense; il < n_xl; ++il) {
        bounds.push_back(off);
        if (!hp.is_moe(il)) continue;
        for (int64_t e = 0; e < NE; ++e)
            if (in_ram[(size_t) (il * NE + e)]) {
                ram_off[(size_t) (il * NE + e)] = (int64_t) off;
                ram_cap[(size_t) (il * NE + e)] = L[(size_t) il].fmt.bytes;
                off += L[(size_t) il].fmt.bytes;
            }
    }
    off = (off + 4095) & ~(uint64_t) 4095;
    const uint64_t x0 = off;
    if (want_ram > 0 || xbytes > 0) off += xbytes;
    bounds.push_back(off);
    ram_bytes = off;
    if (ram_bytes > 0) {
        const auto tr = clk::now();
        // PinnedArena's switch (see EngineOptions::arena_thp); moex (DSV41_BACKLOG #102): STRATA_DSV41_HUGE_PIN=1 asks for them,
        // faulted in paced (with FAST_PIN's prefault: strata::core::fault_in_paced stops the request once compaction shows)
        if (!opt.arena_thp && !huge_pin()) setenv("STRATA_NO_ARENA_THP", "1", 1);
        // moex (DSV41_PLAN §21): STRATA_DSV41_FAST_PIN=1 faults the RAM copy in before its registration too (PinnedArena's
        // STRATA_ARENA_PREFAULT), as it does the SSD cache's blocks (dsv41.cpp pin_blocks)
        if (const char* e = ssd_policy::ssd_env("FAST_PIN"); e && e[0] == '1') setenv("STRATA_ARENA_PREFAULT", "1", 1);
        arena = std::make_unique<strata::core::PinnedArena>(ram_bytes, bounds);
        if (!arena->valid()) {
            if (opt.verbose) fprintf(stderr, "strata-x: the RAM copy could not be reserved (%s): every expert from the file\n", arena->note.c_str());
            arena_failed = true;   // (moex, §6b: the start lines say so - no RAM copy, so no lend region and nothing in RAM)
            lend_slot.assign((size_t) n_slots, 0);
            lend_kept = 0;
            lend_kept_all = true;
            want_ram = 0;
            arena.reset();
            ram_off.assign((size_t) NK, -1);
            ram_bytes = 0;
        } else {
            arena_pinned = arena->registered_bytes >= ram_bytes;
            for (int64_t i = 0; i < opt.exchange_blobs && xbytes > 0; ++i) xpool.push_back({(int64_t) (x0 + (uint64_t) i * xblob), xblob});
            ram_blobs_plan = (int64_t) std::count_if(ram_off.begin(), ram_off.end(), [](int64_t o) { return o >= 0; }) +
                             (int64_t) xpool.size();   // (moex, PORT_AUDIT_ALL §6: the check's count)
            ram_experts = holds_experts;   // (moex, §6b: not an arena of exchanges only)
            if (opt.verbose)
                fprintf(stderr, "strata-x: RAM copy %.2f GiB reserved in %.1f s (%s): MemAvailable %.1f GiB, headroom %.0f GiB\n",
                        ram_bytes / 1073741824.0, ms_since(tr) / 1000.0, arena->note.c_str(), avail / 1073741824.0, head_gib);
        }
    }

    // Opt-in Elastic Tier-2b (STRATA_DSV41_ELASTIC_FLOOR_GIB): pageable unpinned cache blocks sized after PinnedArena and before
    // ssd_warm so the warm fill populates both Tier-2a (hottest) and Tier-2b (warm) right at startup
    if (rio && !elastic_cache_init(plan_slot, err)) return false;
    if (rio) ssd_warm(rank, (size_t) std::count(ranked.begin(), ranked.end(), (char) 1), &plan_slot);
    // ---- 5. one pass over the files: 16 experts per read per role, O_DIRECT, the slices to their RAM blobs and (through
    //         pinned bounce buffers) their VRAM slots
    const auto t0 = clk::now();
    std::atomic<int64_t> next_l{hp.n_dense};
    std::atomic<bool> bad{false};
    std::atomic<int> buffered{0};
    std::atomic<uint64_t> read_bytes{0};
    std::atomic<int64_t> t_read{0}, t_copy{0}, t_issue{0}, t_wait{0};   // ns, summed over the readers
    std::string bad_msg;
    size_t max_slice = 0;
    for (int64_t il = hp.n_dense; il < n_xl; ++il)
        max_slice = std::max({max_slice, L[(size_t) il].rec_fused ? 2 * L[(size_t) il].sg : L[(size_t) il].sg,
                              L[(size_t) il].su, L[(size_t) il].sd, (size_t) L[(size_t) il].rec_stride});
    const size_t bounce_bytes = 16 * max_slice + 8192;
    const int nth = std::max(1, std::min(8, (int) std::thread::hardware_concurrency() / 4));
    const dsv41::DriveGuard* gd = dsv41::DriveGuard::get();   // moex (DSV41_PLAN §18): DeepSeek-V4.1's drive guard, or null
    std::vector<std::thread> th;
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&, w]() {
            uint8_t* bounce[2] = {nullptr, nullptr};
            cudaStream_t cst[2] = {nullptr, nullptr};          // per stage index
            cudaEvent_t cev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
            int busy[2] = {-1, -1};                             // the stage whose copies still read bounce[k]
            for (int k = 0; k < 2; ++k)
                if (!(bounce[k] = alloc_pinned(bounce_bytes))) {   // moex (#102): on 2 MiB pages with STRATA_DSV41_HUGE_PIN=1
                    bad = true;
                    bad_msg = "the load's pinned bounce buffers";
                }
            int k = 0;
            // moex (DSV41_PLAN §18): in the drive's slow mode one reader takes the next layer - the others wait here, holding
            // no layer (the one each was reading it finishes at the guard's 128 KB a call), and leave once every layer is taken
            auto my_turn = [&] {
                while (gd && w >= gd->readers() && !bad && next_l.load() < n_xl) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                return true;
            };
            for (int64_t il; !bad && my_turn() && (il = next_l.fetch_add(1)) < n_xl;) {
                if (!hp.is_moe(il)) continue;
                if (nx_requanted && il == hp.n_layer) continue;   // already loaded/requantized directly into nx_base
                const Layer& l = L[(size_t) il];
                const int di = ldev[(size_t) il];
                bool any_vram = false, any = false;
                for (int64_t e = 0; e < NE; ++e) {
                    const size_t k2 = (size_t) (il * NE + e);
                    any_vram |= plan_slot[k2] >= 0;
                    any |= plan_slot[k2] >= 0 || ram_off[k2] >= 0 || (!warm_slot.empty() && warm_slot[k2] >= 0);
                }
                if (!any) continue;
                if (any_vram && !cst[di]) {
                    cudaSetDevice(stages[(size_t) di]->dev);
                    cudaStreamCreateWithFlags(&cst[di], cudaStreamNonBlocking);
                    for (auto& ev : cev[di]) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
                }
                // Pack record file: 1 role; fused GGUF gate_up/down or non-gated w1/w2: 2 roles; separate gate/up/down: 3 roles.
                const bool rec = l.rec_stride > 0 && !l.rec_gguf;
                const bool fused = !rec && l.rec_fused;
                const bool nongated = !rec && !fused && l.fmt.non_gated;
                const int n_roles = rec ? 1 : (fused || nongated) ? 2 : 3;
                const int sh_idx[3] = {0, (fused || nongated) ? 2 : 1, 2};
                const size_t slice[3] = {rec ? (size_t) l.rec_stride : fused ? 2 * l.sg : l.sg,
                                         (fused || nongated) ? l.sd : l.su, l.sd};
                const size_t clen[3] = {rec ? l.fmt.bytes : fused ? 2 * l.sg : l.sg,
                                        (fused || nongated) ? l.sd : l.su, l.sd};
                const size_t part[3] = {0, (fused || nongated) ? l.fmt.down_off : l.fmt.up_off, l.fmt.down_off};
                for (int r = 0; r < n_roles && !bad; ++r) {
                    const int si = sh_idx[r];
                    const std::string path = rec ? opt.pack + "/" + hp.rec_file[(size_t) il]
                                                 : l.rec_gguf ? xg[l.f_shard[si]]->path() : gm->shard(l.f_shard[si]).path();
                    bool direct = true;
                    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
                    if (fd < 0) {
                        direct = false;
                        buffered++;
                        fd = open(path.c_str(), O_RDONLY);
                    }
                    if (fd < 0) {
                        bad = true;
                        bad_msg = "cannot open " + path;
                        break;
                    }
                    for (int64_t e0 = 0, ne = 0; e0 < NE && !bad; e0 += ne) {
                        auto planned = [&](int64_t e) {
                            const size_t k2 = (size_t) (il * NE + e);
                            return plan_slot[k2] >= 0 || ram_off[k2] >= 0 || (!warm_slot.empty() && warm_slot[k2] >= 0);
                        };
                        if (rec || l.rec_gguf) {
                            // moex: a GGUF set's virtual records the same way, each role's slices of the planned runs only - the
                            // 16-slice runs of any planned one read 249 GiB at a start to load ~42 (serve_smoke, 2026-11-08)
                            // moex (DSV41_BACKLOG #52): a pack's records are read whole one by one, so only the planned ones are:
                            // a run of up to 16 consecutive ones.  A 16-record run whenever one of them was planned read 195-199
                            // GiB in 80-86 s to keep 41-45 GiB (~77 planned records a layer touch ~97% of the runs)
                            ne = 1;
                            if (!planned(e0)) continue;
                            while (ne < 16 && e0 + ne < NE && planned(e0 + ne)) ++ne;
                        } else {
                            ne = std::min<int64_t>(16, NE - e0);
                            bool need = false;
                            for (int64_t i = 0; i < ne; ++i) need |= planned(e0 + i);
                            if (!need) continue;
                        }
                        auto tq = clk::now();
                        if (busy[k] >= 0) {   // the bounce buffer's previous copies must be done before it is read into again
                            cudaEventSynchronize(cev[busy[k]][k]);
                            busy[k] = -1;
                        }
                        t_wait += (int64_t) (ms_since(tq) * 1e6);
                        tq = clk::now();
                        const size_t len = (size_t) (ne - 1) * slice[r] + clen[r];
                        const uint64_t foff = (rec ? 0 : l.f_off[si]) + (uint64_t) e0 * slice[r];
                        const uint64_t a0 = direct ? foff & ~(uint64_t) 4095 : foff;
                        const size_t want = direct ? (size_t) (((foff + len + 4095) & ~(uint64_t) 4095) - a0) : len;
                        const size_t needb = (size_t) (foff - a0) + len;
                        size_t got = 0;
                        // at most 4 MiB per call: one call of a 16-expert run (~70 MB) queues ~560 requests of the NVMe's 128 KB on
                        // the device, eight readers thousands, and every other process's read waits behind them - the desktop
                        // stalled for a moment on a MiMo load (2026-10-07, the NVMe's scheduler is "none": no I/O priorities); 32
                        // requests per call keep the device's queue deep enough for its full rate
                        constexpr size_t kReadCall = 4u << 20;
                        while (got < needb) {
                            // moex (§18): in the drive's slow mode 128 KB a call (one NVMe request)
                            const size_t call = gd ? (size_t) std::min<uint64_t>(kReadCall, gd->call_bytes()) : kReadCall;
                            const ssize_t rd = pread(fd, bounce[k] + got, std::min(call, want - got), (off_t) (a0 + got));
                            if (rd < 0 && errno == EINTR) continue;
                            if (rd <= 0) break;   // an O_DIRECT read past the file's end comes back short: fine once `needb` is in
                            got += (size_t) rd;
                        }
                        if (got < needb) {   // a short read is a wrong load, not a slow one (Strata's rule)
                            bad = true;
                            bad_msg = "short read in " + path;
                            break;
                        }
                        read_bytes += got;
                        t_read += (int64_t) (ms_since(tq) * 1e6);
                        const uint8_t* sb = bounce[k] + (foff - a0);
                        for (int64_t i = 0; i < ne; ++i) {   // what the file holds for each expert: the slots are checked against it
                            const uint8_t* xb = sb + (size_t) i * slice[r];
                            if (rec) {   // the record's three parts, as a GGUF's three slices are hashed
                                khash[(size_t) (il * NE + e0 + i) * 3 + 0] = slices_hash_host(xb, l.sg);
                                khash[(size_t) (il * NE + e0 + i) * 3 + 1] = slices_hash_host(xb + l.fmt.up_off, l.su);
                                khash[(size_t) (il * NE + e0 + i) * 3 + 2] = slices_hash_host(xb + l.fmt.down_off, l.sd);
                            } else if (fused) {
                                if (r == 0) {
                                    khash[(size_t) (il * NE + e0 + i) * 3 + 0] = slices_hash_host(xb, l.sg);
                                    khash[(size_t) (il * NE + e0 + i) * 3 + 1] = slices_hash_host(xb + l.fmt.up_off, l.su);
                                } else {
                                    khash[(size_t) (il * NE + e0 + i) * 3 + 2] = slices_hash_host(xb, l.sd);
                                }
                            } else if (nongated) {
                                if (r == 0) {
                                    khash[(size_t) (il * NE + e0 + i) * 3 + 0] = slices_hash_host(xb, l.sg);
                                    khash[(size_t) (il * NE + e0 + i) * 3 + 1] = 0;
                                } else {
                                    khash[(size_t) (il * NE + e0 + i) * 3 + 2] = slices_hash_host(xb, l.sd);
                                }
                            } else {
                                khash[(size_t) (il * NE + e0 + i) * 3 + r] = slices_hash_host(xb, slice[r]);
                            }
                            if (rec || r == n_roles - 1) khash_ok[(size_t) (il * NE + e0 + i)] = 1;
                        }
                        bool issued = false;
                        for (int64_t i = 0; i < ne; ++i) {
                            const int64_t key = il * NE + e0 + i;
                            tq = clk::now();
                            if (ram_off[(size_t) key] >= 0)
                                memcpy(arena->data() + ram_off[(size_t) key] + part[r], sb + (size_t) i * slice[r], clen[r]);
                            if (!warm_slot.empty() && warm_slot[(size_t) key] >= 0) {
                                const int ws = warm_slot[(size_t) key];
                                const int blk = rio->slot_block[(size_t) ws];
                                if (blk >= 0) {
                                    while (rio->blocks_faulted.load(std::memory_order_acquire) <= (size_t) blk)
                                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                                }
                                memcpy(rio->cs[(size_t) ws].p + part[r], sb + (size_t) i * slice[r], clen[r]);
                                // the record whole once its last part is in (khash_ok's rule: one reader takes a layer, its parts in
                                // order; a read that fails ends the load)
                                if (rec || r == n_roles - 1) warm_done[(size_t) key] = 1;
                            }
                            t_copy += (int64_t) (ms_since(tq) * 1e6);
                            const int32_t slot = plan_slot[(size_t) key];
                            if (slot >= 0) {
                                tq = clk::now();
                                if (!issued) cudaSetDevice(stages[(size_t) di]->dev);
                                cudaMemcpyAsync(slot_ptr(slot) + part[r], sb + (size_t) i * slice[r], clen[r], cudaMemcpyHostToDevice, cst[di]);
                                issued = true;
                                t_issue += (int64_t) (ms_since(tq) * 1e6);
                            }
                        }
                        if (issued) {
                            cudaEventRecord(cev[di][k], cst[di]);
                            busy[k] = di;
                        }
                        k ^= 1;
                    }
                    close(fd);
                }
                // (only the runs read are hashed: an expert left on the SSD tier stays unhashed until its first read)
            }
            for (int s2 = 0; s2 < 2; ++s2)
                if (cst[s2]) {   // each stream on its own GPU: a sync from the other GPU's context fails, and the bounce buffers
                                 // below would be freed under copies still reading them
                    cudaSetDevice(stages[(size_t) s2]->dev);
                    cudaStreamSynchronize(cst[s2]);
                    for (auto& ev : cev[s2]) cudaEventDestroy(ev);
                    cudaStreamDestroy(cst[s2]);
                }
            for (auto* b : bounce) free_pinned(b);
        });
    for (auto& x : th) x.join();
    reset_dev_cache();
    if (bad) return fail(err, "loading the experts: " + bad_msg);

    // ---- 6. the tables
    for (int64_t key = 0; key < NK; ++key) {
        const int32_t slot = plan_slot[(size_t) key];
        if (slot < 0) continue;
        owner[(size_t) slot] = (int32_t) key;
        resident[(size_t) key] = slot;
        stages[(size_t) slot_dev[(size_t) slot]]->st.fills++;
    }
    for (auto& gp : stages) gp->st.slots = gp->n_slots;
    res_dirty = true;
    {   // every slot read back on its GPU and compared with the file (Strata's verify_slot, at startup: a mismatch refuses the run)
        std::vector<std::pair<int32_t, int32_t>> sk;
        for (int64_t key = 0; key < NK; ++key)
            if (plan_slot[(size_t) key] >= 0 && !(nx_requanted && key / NE == hp.n_layer))
                sk.push_back({plan_slot[(size_t) key], (int32_t) key});
        const auto tv = clk::now();
        if (!verify_slots(sk, true, err)) return false;
        if (opt.verbose)
            fprintf(stderr, "strata-x: %zu expert slots verified against the file (%.0f ms)\n", sk.size(), ms_since(tv));
    }
    if (opt.verbose) {
        const double secs = std::max(1e-3, ms_since(t0) / 1000.0);
        fprintf(stderr, "strata-x: load pass, summed over the %d readers: reads %.1f s, RAM copies %.1f s, slot copies issued %.1f s, "
                        "waits for the bounce buffers %.1f s\n", nth, t_read / 1e9, t_copy / 1e9, t_issue / 1e9, t_wait / 1e9);
        fprintf(stderr, "strata-x: experts loaded in %.1f s (%.2f GiB read, %.2f GiB/s, %d readers%s): %lld in VRAM (%lld from the "
                        "profile%s), %.2f GiB in RAM%s\n",
                secs, read_bytes.load() / 1073741824.0, read_bytes.load() / 1073741824.0 / secs, nth,
                buffered > 0 ? ", some buffered" : "", (long long) (filled + nx_count), (long long) filled,
                nx_count ? " + the drafter's, in their own region" : "", want_ram / 1073741824.0, arena_pinned ? " (pinned)" : " (pageable)");
        uint64_t file_only = 0;
        for (int64_t key = hp.n_dense * NE; key < NKX; ++key)
            if (hp.is_moe(key / NE) && plan_slot[(size_t) key] < 0 && ram_off[(size_t) key] < 0) file_only += L[(size_t) (key / NE)].fmt.bytes;
        // moex (DSV41_BACKLOG #48): say so when there is no RAM copy at all, and where the rest comes from on a pack
        fprintf(stderr, "strata-x: resident RAM mode: the complement %.2f GiB %s, the lend region %lld experts%s, %zu exchange blobs; "
                        "%.2f GiB read from %s when needed\n",
                comp / 1073741824.0,
                arena_failed        ? "NOT in RAM: the RAM copy could not be reserved"   // (moex, §6b)
                : budget == 0       ? "NOT in RAM: no RAM copy (MemAvailable is within the headroom)"
                : xonly             ? "does NOT fit: the exchange blobs only"   // (moex, §6b)
                : what_fits         ? "does NOT fit: the hottest of it by the profile"
                                    : "in RAM",
                (long long) lend_kept, lend_kept_all ? "" : " (not all of it)", xpool.size(), file_only / 1073741824.0,
                rio ? (opt.experts_gguf.empty() ? "the pack's records" : "the records (the GGUF set's slices)") : "the GGUF");
    }
    // moex (DSV41_PLAN §69, §73): the warm fill's reads, started before the load pass, waited for and published here; the cache's
    // fault-in and registration joined (before READY: a GPU copies from these slots from now on)
    if (rio) ssd_warm_finish();
    if (rio && rio->pin_thr.joinable()) rio->pin_thr.join();
    khash_cache_check_load_pass();
    if (rio) elastic_watchdog_start();
    return true;
}

/// Hashes slots on their GPUs (after everything queued on the stage's streams) and compares with the file's hashes.  `fatal`:
/// a mismatch fails (the load); otherwise the slot leaves the tier - the expert is computed by the CPU from its own copy -
/// and the mismatch is reported.
bool Engine::Impl::verify_slots(const std::vector<std::pair<int32_t, int32_t>>& sk, bool fatal, std::string& err) {
    if (sk.empty()) return true;
    const int64_t NE = hp.n_expert;
    const size_t need = sk.size() * 3;
    static const bool wide = [] { return ssd_policy::ssd_env_flag("HASH_WIDE", false); }();
    constexpr int kWideParts = 32;
    const bool wide_now = wide && sk.size() <= 64;   // (the load's check, ~2,000 slots, fills the GPUs as it is)
    if (need > vcap) {
        if (vjobs_h) cudaFreeHost(vjobs_h);
        if (vout_h) cudaFreeHost(vout_h);
        if (vpart_h) cudaFreeHost(vpart_h);
        vjobs_h = nullptr;
        vout_h = nullptr;
        vpart_h = nullptr;
        const size_t cap = std::max<size_t>(need, 4096);
        if (cudaHostAlloc((void**) &vjobs_h, cap * sizeof(SliceJob), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &vout_h, cap * sizeof(uint64_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &vjobs_d, vjobs_h, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &vout_d, vout_h, 0) != cudaSuccess)
            return fail(err, "the slot check's mapped buffers");
        vcap = cap;
    }
    if (wide_now && !vpart_h) {   // 64 slots' 192 slices, kWideParts each
        if (cudaHostAlloc((void**) &vpart_h, (size_t) 192 * kWideParts * sizeof(uint64_t), cudaHostAllocMapped | cudaHostAllocPortable) !=
                cudaSuccess ||
            cudaHostGetDevicePointer((void**) &vpart_d, vpart_h, 0) != cudaSuccess)
            return fail(err, "the slot check's mapped buffers");
    }
    // the jobs, grouped by stage (one launch each)
    size_t at = 0;
    std::vector<size_t> first(stages.size() + 1, 0);
    std::vector<std::pair<int32_t, int32_t>> order;
    for (size_t di = 0; di < stages.size(); ++di) {
        first[di] = at;
        for (const auto& [slot, key] : sk) {
            if (slot_dev[(size_t) slot] != (int) di) continue;
            const Layer& l = L[(size_t) (key / NE)];
            uint8_t* p = slot_ptr(slot);
            vjobs_h[at++] = {p, (uint64_t) l.sg};
            vjobs_h[at++] = {p + l.fmt.up_off, (uint64_t) l.su};
            vjobs_h[at++] = {p + l.fmt.down_off, (uint64_t) l.sd};
            order.push_back({slot, key});
        }
    }
    first[stages.size()] = at;
    for (size_t di = 0; di < stages.size(); ++di) {
        const int n = (int) (first[di + 1] - first[di]);
        if (n == 0) continue;
        Stage& g = *stages[di];
        set_dev(g.dev);
        // on the compute stream, idle between windows: after the fills queued there (fill_slot), and the swaps' copies on the
        // copy stream have landed already (their events completed) - the copies still in flight there are not waited for
        copy_order_stale(g);
        if (wide_now) slices_hash_parts(vjobs_d + first[di], n, kWideParts, vpart_d + first[di] * kWideParts, g.s);
        else slices_hash(vjobs_d + first[di], n, vout_d + first[di], g.s);
    }
    for (size_t di = 0; di < stages.size(); ++di) {
        if (first[di + 1] == first[di]) continue;
        set_dev(stages[di]->dev);
        if (cudaStreamSynchronize(stages[di]->s) != cudaSuccess) return fail(err, "the slot check failed on the GPU");
    }
    if (wide_now)   // each slice's parts summed (modulo 2^64): slices_hash's value
        for (size_t i = 0; i < at; ++i) {
            uint64_t h = 0;
            for (int p = 0; p < kWideParts; ++p) h += ((volatile uint64_t*) vpart_h)[i * kWideParts + p];
            vout_h[i] = h;
        }
    for (size_t i = 0; i < order.size(); ++i) {
        const auto [slot, key] = order[i];
        ++verify_checked;
        if (!khash_ok[(size_t) key]) continue;   // never read at load (its layer had nothing planned): nothing to compare with
        std::string parts;   // every part that differs (gate / up / down)
        for (int r = 0; r < 3; ++r)
            if (((volatile uint64_t*) vout_h)[i * 3 + r] != khash[(size_t) key * 3 + r])
                parts += (parts.empty() ? "" : "+") + std::string(r == 0 ? "gate" : r == 1 ? "up" : "down");
        if (parts.empty()) continue;
        ++verify_bad;
        char msg[200];
        snprintf(msg, sizeof msg, "expert slot %d (layer %lld, expert %lld) differs from the file in its %s rows", (int) slot,
                 (long long) (key / NE), (long long) (key % NE), parts.c_str());
        if ((size_t) key < khash_from_file.size() && khash_from_file[(size_t) key]) {
            // (moex: its hashes came from STRATA_DSV41_KHASH_CACHE's file - the file goes, and the record is hashed at its next
            // fill, as on the swap path's check)
            khash_from_file[(size_t) key] = 0;
            khash_ok[(size_t) key] = 0;
            khash_cache_drop("a slot check failed on hashes from it");
        }
        if (fatal) return fail(err, msg);
        fprintf(stderr, "strata-x: ERROR: %s - the slot leaves the tier, the CPU computes the expert\n", msg);
        if (resident[(size_t) key] == slot) resident[(size_t) key] = -1;
        if (owner[(size_t) slot] == key) owner[(size_t) slot] = -1;
        res_dirty = true;
    }
    reset_dev_cache();
    return true;
}

/// Copies (il, e)'s blob into `slot` on that slot's GPU (on its compute stream, after the work queued before: the slot's
/// previous expert may be in use by it) and updates the tables.  From the pinned RAM copy: a queued DMA; otherwise the three
/// slices from the file through the pinned staging blob, synchronously.
namespace {
void record_hashes(Engine::Impl& m, const uint8_t* rec, const Layer& l, uint64_t* out);   // (below: moex, §35)
}  // namespace

bool Engine::Impl::fill_slot(int32_t slot, int64_t il, int64_t e, std::string& err) {
    const int64_t NE = hp.n_expert;
    const Layer& l = L[(size_t) il];
    Stage& g = *stages[(size_t) slot_dev[(size_t) slot]];
    set_dev(g.dev);
    const Src sr = src(il * NE + e);
    if (sr.pinned) {
        copy_order_stale(g);   // (moex: a copy on the compute stream, after the copy stream's order of this upkeep)
        if (cudaMemcpyAsync(slot_ptr(slot), sr.g, l.fmt.bytes, cudaMemcpyHostToDevice, g.s) != cudaSuccess)
            return fail(err, "slot fill failed");
    } else if (on_ssd(il * NE + e)) {   // DeepSeek-V4.1's SSD tier: the record from the SSD cache when a window read it (a swap's
                                        // incoming expert usually missed just now), else with O_DIRECT - then one copy
        if (cudaStreamSynchronize(g.s) != cudaSuccess) return fail(err, "stream failed before a slot fill");
        const uint8_t* rec = nullptr;
        int held_slot = -1;
        if (lend_buf_copy(il * NE + e, staging, l.fmt.bytes)) {
            rec = staging;
        } else {
            dsv41::ExpertIo::Handle wait_h;
            const uint8_t* slot_p = nullptr;
            bool slot_unpinned = false;
            {
                std::lock_guard<std::mutex> lk(rio->mu);
                if (auto it = rio->where.find(il * NE + e); it != rio->where.end()) {
                    held_slot = it->second;
                    RecordIo::Slot& c = rio->cs[(size_t) held_slot];
                    ++rio->hold[(size_t) held_slot];
                    wait_h = c.h;
                    slot_p = c.p;
                    slot_unpinned = c.unpinned;
                }
            }
            if (held_slot >= 0) {
                if (wait_h) rio->io->wait(wait_h);
                if (!wait_h || !wait_h->error.load()) {
                    if (slot_unpinned) {
                        std::memcpy(staging, slot_p, l.fmt.bytes);
                        rec = staging;
                        ssd_release(held_slot);
                        held_slot = -1;
                    } else {
                        rec = slot_p;
                    }
                } else {
                    ssd_release(held_slot);
                    held_slot = -1;
                }
            }
        }
        if (rec) {
            ++rio->fill_cached;
        } else {
            if (!rec_read(il, &e, 1, &staging, err)) return false;
            rec = staging;
            ++rio->fill_reads;
        }
        if (!khash_ok[(size_t) (il * NE + e)]) {   // its first read: the hashes the slot checks compare with from now on
            if (!khash_from_cache(il * NE + e)) {   // (moex: STRATA_DSV41_KHASH_CACHE's, when the file has them)
                record_hashes(*this, rec, l, &khash[(size_t) (il * NE + e) * 3]);
                ++khash_cache_unsaved;
            }
            khash_ok[(size_t) (il * NE + e)] = 1;
        }
        const bool copy_ok = cudaMemcpyAsync(slot_ptr(slot), rec, l.fmt.bytes, cudaMemcpyHostToDevice, g.s) == cudaSuccess &&
                             cudaStreamSynchronize(g.s) == cudaSuccess;
        if (held_slot >= 0) ssd_release(held_slot);
        if (!copy_ok) return fail(err, "slot fill failed");
    } else {
        if (cudaStreamSynchronize(g.s) != cudaSuccess) return fail(err, "stream failed before a slot fill");
        memcpy(staging, sr.g, l.sg);
        memcpy(staging + l.fmt.up_off, sr.u, l.su);
        memcpy(staging + l.fmt.down_off, sr.d, l.sd);
        if (cudaMemcpyAsync(slot_ptr(slot), staging, l.fmt.bytes, cudaMemcpyHostToDevice, g.s) != cudaSuccess ||
            cudaStreamSynchronize(g.s) != cudaSuccess)
            return fail(err, "slot fill failed");
    }
    const int32_t prev = owner[(size_t) slot];
    if (prev >= 0) resident[(size_t) prev] = -1;
    owner[(size_t) slot] = (int32_t) (il * NE + e);
    resident[(size_t) (il * NE + e)] = slot;
    g.st.fills++;
    res_dirty = true;
    return true;
}

/// THE ADAPTIVE TIER (Strata's rule, see EngineOptions): between windows, finished copies become resident, empty slots
/// take this window's misses (a first-use fill, when no profile seeded them), and every `adapt_every` tokens a swap round.
void Engine::Impl::maintain_cache(int n_tokens) {
    // (order_copy_stream: once a stage between windows - or taken already, before a draft was queued behind the window)
    upkeep_ordered.assign(stages.size(), upkeep_pre_ordered ? 1 : 0);
    upkeep_pre_ordered = false;
    // (moex, STRATA_DSV41_KHASH_CACHE: the hashes learned so far, on a thread of its own, every 256 records hashed)
    if (khash_cache_unsaved >= 256 && !khash_cache_path.empty() && !khash_cache_dropped) khash_cache_save(false);
    struct PoolFree {   // moex: between windows the CPU pool is idle - issue_incoming may borrow it (BOUNCE_PAR)
        bool& f;
        explicit PoolFree(bool& x) : f(x) { f = true; }
        ~PoolFree() { f = false; }
    } pool_free{upkeep_pool_free};
    struct PenUpdate {   // the opt-in route bias's table, once this window's fills and swaps are in the tables
        Engine::Impl& m;
        ~PenUpdate() {
            const auto t = clk::now();
            m.route_pen_update();
            m.stages[0]->st.ms_up_pen += ms_since(t);
        }
    } pen_update{*this};
    if (n_slots == 0 || !opt.adaptive) {
        token_misses.clear();
        if (!verify_queue.empty()) {
            std::string verr;
            std::vector<std::pair<int32_t, int32_t>> q;
            q.swap(verify_queue);
            verify_slots(q, false, verr);
        }
        return;
    }
    std::string err;
    const int64_t NE = hp.n_expert;
    EngineStats& ust = stages[0]->st;   // (moex, §35: where the upkeep's time goes)
    auto tp = clk::now();
    sync_fills_gap = 0;   // (moex, PORT_AUDIT_ALL §6: the synchronous fills this gap between windows has done)
    finalize_swaps(false);
    ust.ms_up_final += ms_since(tp);
    tp = clk::now();
    std::vector<int64_t> next_empty(stages.size());
    for (size_t di = 0; di < stages.size(); ++di) next_empty[di] = stages[di]->slot_base;
    auto slot_end = [&](size_t di) { return stages[di]->slot_base + stages[di]->n_slots; };
    for (int32_t key : token_misses) {
        if (resident[(size_t) key] >= 0 || key_pending[(size_t) key]) continue;
        const int64_t il = key / NE, e = key % NE;
        if (il >= hp.n_layer && nx_own_place()) continue;
        const size_t di = (size_t) ldev[(size_t) il];
        while (next_empty[di] < slot_end(di) && (owner[(size_t) next_empty[di]] >= 0 || slot_pending[(size_t) next_empty[di]]))
            ++next_empty[di];
        if (next_empty[di] >= slot_end(di) || L[(size_t) il].fmt.bytes > slot_bytes ||
            L[(size_t) il].fmt.bytes > slot_cap((int32_t) next_empty[di]))   // moex (§24): a sized slot holds its own size
            continue;
        if (fill_slot((int32_t) next_empty[di], il, e, err)) verify_queue.push_back({(int32_t) next_empty[di], key});
    }
    token_misses.clear();
    ust.ms_up_fill += ms_since(tp);
    tp = clk::now();
    if (!verify_queue.empty()) {   // every fill read back before a window uses it ... after it lands: the tier's own check
        std::string verr;
        std::vector<std::pair<int32_t, int32_t>> q;
        q.swap(verify_queue);
        verify_slots(q, false, verr);
    }
    ust.ms_up_verify += ms_since(tp);
    tp = clk::now();
    struct RoundTime {
        EngineStats& st;
        clk::time_point t;
        ~RoundTime() { st.ms_up_round += ms_since(t); }
    } round_time{ust, tp};
    // a round every `adapt_every` TOKENS fed (a plain decode's windows; a verify window of T rows counts T), so speculation's
    // fewer, wider windows keep the tier adapting at the same pace per token
    if (opt.adapt_every > 0) {
        const int tok_step = n_tokens >= 0 ? n_tokens : std::max(1, last_T);
        windows_seen += tok_step;
        if (tok_step > 0 && windows_seen >= opt.adapt_every) {
            windows_seen = 0;
            swap_round();
        }
    }
}

namespace {
/// moex (DSV41_PLAN §35): slices_hash_host's value of a record's gate / up / down slices (`out[3]`), with
/// STRATA_DSV41_HASH_POOL=1 summed over kHashParts word ranges a slice on the CPU pool's threads (idle between windows) - the
/// hash is a sum of products modulo 2^64, so the parts' sum is the one-thread value: a first-time swapped-in record's 14.5
/// MiB took the host ~2.2 ms between windows, up to 3.4 ms a token
constexpr int kHashParts = 16;
struct RecHashJob {
    const uint8_t* p[3];
    uint64_t len[3];
    uint64_t part[3][kHashParts];
};
void rec_hash_task(void* a, int t) {
    RecHashJob& j = *static_cast<RecHashJob*>(a);
    const int s = t / kHashParts, q = t % kHashParts;
    const uint8_t* p = j.p[s];
    const uint64_t nw = j.len[s] / 8, tail = j.len[s] % 8;
    const uint64_t i0 = nw * (uint64_t) q / kHashParts, i1 = nw * (uint64_t) (q + 1) / kHashParts;
    uint64_t h = 0;
    for (uint64_t i = i0; i < i1; ++i) {
        uint64_t w;
        memcpy(&w, p + i * 8, 8);
        h += w * (2 * i + 1);
    }
    if (tail && q == kHashParts - 1) {
        uint64_t w = 0;
        for (uint64_t b = 0; b < tail; ++b) w |= (uint64_t) p[nw * 8 + b] << (8 * b);
        h += w * (2 * nw + 1);
    }
    j.part[s][q] = h;
}
void record_hashes(Engine::Impl& m, const uint8_t* rec, const Layer& l, uint64_t* out) {
    static const bool par = [] {
        const char* e = ssd_policy::ssd_env("HASH_POOL");
        return e && e[0] == '1';
    }();
    if (!par || !m.pool) {
        out[0] = slices_hash_host(rec, l.sg);
        out[1] = slices_hash_host(rec + l.fmt.up_off, l.su);
        out[2] = slices_hash_host(rec + l.fmt.down_off, l.sd);
        return;
    }
    RecHashJob j{};
    j.p[0] = rec;
    j.p[1] = rec + l.fmt.up_off;
    j.p[2] = rec + l.fmt.down_off;
    j.len[0] = l.sg;
    j.len[1] = l.su;
    j.len[2] = l.sd;
    {
        std::lock_guard<std::mutex> lk(m.pool_mu);
        m.pool->run_tasks(rec_hash_task, &j, 3 * kHashParts);
    }
    for (int s = 0; s < 3; ++s) {
        uint64_t h = 0;
        for (int q = 0; q < kHashParts; ++q) h += j.part[s][q];
        out[s] = h;
    }
    static std::atomic<bool> checked{false};   // the first record also the one-thread way: the same three values
    if (!checked.exchange(true)) {
        const bool same = out[0] == slices_hash_host(rec, l.sg) && out[1] == slices_hash_host(rec + l.fmt.up_off, l.su) &&
                          out[2] == slices_hash_host(rec + l.fmt.down_off, l.sd);
        fprintf(stderr, "strata-x: the records' hashes on the CPU pool (STRATA_DSV41_HASH_POOL): %s the one-thread values\n",
                same ? "equal to" : "UNLIKE");
    }
}
}  // namespace

/// moex (DSV41_BACKLOG #143, DSV41_PLAN §75; STRATA_DSV41_SLOT_CHECK_ASYNC=0: the check after the copy lands, as before): a
/// swap's slot check queued on the copy stream right behind its copy - verify_slots' parts kernel over the slot's three
/// slices, the sums into mapped memory - so the copy's event completes with the sums written and finalize_swaps compares them
/// before the slot becomes resident. The host launched the same kernel on the compute stream between windows and waited for
/// it: 0.45-0.56 ms a token on UD-Q2_K_XL and native (the decode line's "the slot check"). ps.vq: its area, -1: none (the
/// buffers failed, or all kVq in flight) - then the old way.
static void queue_slot_check(Engine::Impl& m, Engine::Impl::PendingSwap& ps, Stage& g, const Layer& l) {
    static const bool on = [] {
        const char* e = ssd_policy::ssd_env("SLOT_CHECK_ASYNC");
        return !(e && e[0] == '0');
    }();
    ps.vq = -1;
    if (!on) return;
    constexpr int kVq = Engine::Impl::kVq, P = Engine::Impl::kVqParts;
    if (!m.vq_tried) {
        m.vq_tried = true;
        if (cudaHostAlloc((void**) &m.vq_jobs_h, (size_t) kVq * 3 * sizeof(SliceJob), cudaHostAllocMapped | cudaHostAllocPortable) !=
                cudaSuccess ||
            cudaHostAlloc((void**) &m.vq_out_h, (size_t) kVq * 3 * P * sizeof(uint64_t), cudaHostAllocMapped | cudaHostAllocPortable) !=
                cudaSuccess ||
            cudaHostGetDevicePointer((void**) &m.vq_jobs_d, m.vq_jobs_h, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &m.vq_out_d, m.vq_out_h, 0) != cudaSuccess) {
            cudaGetLastError();
            if (m.vq_jobs_h) cudaFreeHost(m.vq_jobs_h);
            if (m.vq_out_h) cudaFreeHost(m.vq_out_h);
            m.vq_jobs_h = nullptr;
            m.vq_out_h = nullptr;
        } else {
            for (int i = kVq - 1; i >= 0; --i) m.vq_free.push_back(i);
            if (const char* e = std::getenv("STRATA_X_SLOT_CHECK_FAULT")) m.vq_fault = std::atoll(e);
        }
    }
    if (!m.vq_jobs_h || m.vq_free.empty()) return;
    ps.vq = m.vq_free.back();
    m.vq_free.pop_back();
    SliceJob* j = m.vq_jobs_h + (size_t) ps.vq * 3;
    uint8_t* p = m.slot_ptr(ps.slot);
    j[0] = {p, (uint64_t) l.sg};
    j[1] = {p + l.fmt.up_off, (uint64_t) l.su};
    j[2] = {p + l.fmt.down_off, (uint64_t) l.sd};
    std::atomic_thread_fence(std::memory_order_release);
    slices_hash_parts(m.vq_jobs_d + (size_t) ps.vq * 3, 3, P, m.vq_out_d + (size_t) ps.vq * 3 * P, g.cs);
}

/// ... read once the copy's event has completed: true = the slot holds the file's bytes (or the expert has no hashes to
/// compare with, verify_slots' rule). A mismatch is reported and counted as there, and the caller leaves the slot empty.
static bool slot_check_read(Engine::Impl& m, const Engine::Impl::PendingSwap& ps) {
    constexpr int P = Engine::Impl::kVqParts;
    ++m.verify_checked;
    if (!m.khash_ok[(size_t) ps.key]) return true;
    std::atomic_thread_fence(std::memory_order_acquire);
    const volatile uint64_t* out = m.vq_out_h + (size_t) ps.vq * 3 * P;
    std::string parts;
    for (int r = 0; r < 3; ++r) {
        uint64_t h = 0;
        for (int q = 0; q < P; ++q) h += out[r * P + q];   // each slice's parts summed (modulo 2^64): slices_hash's value
        if (r == 0 && m.vq_fault > 0 && --m.vq_fault == 0) h ^= 1u;   // (test: STRATA_X_SLOT_CHECK_FAULT)
        if (h != m.khash[(size_t) ps.key * 3 + r]) parts += (parts.empty() ? "" : "+") + std::string(r == 0 ? "gate" : r == 1 ? "up" : "down");
    }
    if (parts.empty()) return true;
    ++m.verify_bad;
    const int64_t NE = m.hp.n_expert;
    fprintf(stderr, "strata-x: ERROR: expert slot %d (layer %lld, expert %lld) differs from the file in its %s rows - the slot "
                    "stays out of the tier, the CPU computes the expert\n", (int) ps.slot, (long long) (ps.key / NE),
            (long long) (ps.key % NE), parts.c_str());
    if ((size_t) ps.key < m.khash_from_file.size() && m.khash_from_file[(size_t) ps.key]) {
        // (moex: its hashes came from STRATA_DSV41_KHASH_CACHE's file - the file goes, and the record is hashed at its next fill)
        m.khash_from_file[(size_t) ps.key] = 0;
        m.khash_ok[(size_t) ps.key] = 0;
        m.khash_cache_drop("a slot check failed on hashes from it");
    }
    return false;
}

/// The incoming copy of a swap, queued after the compute stream's work (a captured graph may still read the slot).
/// -> 0: in flight (ps.ev recorded), 1: done (a synchronous fill from the file), -1: that synchronous fill failed - nothing
/// recorded; the caller ends the swap with the slot empty.  (moex, Maya #646: a failed fill used to read as "in flight", and
/// its never-recorded event as landed, so the slot was made resident over bytes that were not the expert's - and a swap
/// past its victim's copy-out went through that step again, looping in finalize_swaps(true).)
static bool async_khash_on() {
    static const bool on = [] { return ssd_policy::ssd_env_flag("ASYNC_KHASH", false); }();
    return on;
}

uint64_t Engine::Impl::khash_submit(int32_t key, const uint8_t* rec, const Layer* lay) {
    std::lock_guard<std::mutex> lk(khash_mu);
    if (!khash_thr.joinable()) {
        khash_stopping = false;
        khash_thr = std::thread([this] {
            for (;;) {
                KhashJob job;
                {
                    std::unique_lock<std::mutex> ul(khash_mu);
                    khash_cv.wait(ul, [&] { return khash_stopping || !khash_q.empty(); });
                    if (khash_stopping && khash_q.empty()) return;
                    job = khash_q.front();
                    khash_q.pop_front();
                }
                uint64_t* out = &khash[(size_t) job.key * 3];
                out[0] = slices_hash_host(job.rec, job.lay->sg);
                out[1] = slices_hash_host(job.rec + job.lay->fmt.up_off, job.lay->su);
                out[2] = slices_hash_host(job.rec + job.lay->fmt.down_off, job.lay->sd);
                {
                    std::lock_guard<std::mutex> ul(khash_mu);
                    khash_done_seq = job.seq;
                }
                khash_done_cv.notify_all();
            }
        });
    }
    const uint64_t seq = ++khash_next_seq;
    khash_q.push_back({seq, key, rec, lay});
    khash_cv.notify_one();
    return seq;
}

void Engine::Impl::khash_wait(uint64_t seq) {
    if (seq == 0) return;
    std::unique_lock<std::mutex> ul(khash_mu);
    khash_done_cv.wait(ul, [&] { return khash_done_seq >= seq; });
}

void Engine::Impl::khash_stop() {
    {
        std::lock_guard<std::mutex> lk(khash_mu);
        khash_stopping = true;
    }
    khash_cv.notify_all();
    if (khash_thr.joinable()) khash_thr.join();
    std::lock_guard<std::mutex> lk(khash_mu);
    khash_q.clear();
}

// ---- moex (STRATA_DSV41_KHASH_CACHE): earlier runs' record hashes
namespace {
struct KhashFileHead {
    char magic[8];
    uint64_t id, nk, count, sum;   ///< sum: FNV-1a over the entries
};
struct KhashFileEnt {
    uint32_t key, pad;
    uint64_t h[3];
};
constexpr char kKhashMagic[8] = {'S', 'X', 'K', 'H', 'A', 'S', 'H', '2'};
uint64_t khash_entries_sum(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}
}  // namespace

namespace {
std::string khash_file_name(const std::string& path) {   // (the log lines: the file's name, not the folder it lives in)
    return path.substr(path.find_last_of('/') + 1);
}
}  // namespace

void Engine::Impl::khash_cache_open() {
    khash_cache_path.clear();
    khash_cached.clear();
    khash_cached_ok.clear();
    khash_from_file.clear();
    khash_cache_unsaved = khash_cache_hits = khash_cache_loaded = 0;
    khash_cache_dropped = false;
    if (!rio || khash_ok.empty()) return;
    const bool gguf_rec = !rio->xfd.empty();
    if (!gguf_rec && (!hp.v41 || !opt.experts_gguf.empty())) return;   // (a record pack's or GGUF virtual records' files: their identity)
    std::string dir;
    if (const char* e = ssd_policy::ssd_env("KHASH_CACHE"); e && *e) {
        if (std::strcmp(e, "0") == 0) return;
        dir = e;
    } else if (const char* d = std::getenv("STRATA_X_DATA"); d && *d) {
        dir = std::string(d) + "/khash";
    } else {
        return;
    }
    // the identity: FNV-1a over the hash's name, the layout and every record file's inode, size and times (not its device
    // number: a reboot may number the drives anew)
    uint64_t id = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            id ^= b[i];
            id *= 1099511628211ull;
        }
    };
    static const char tag[] = "strata-x record hashes v1: slices_hash_host of gate, up, down";
    mix(tag, sizeof tag);
    const int64_t head[3] = {hp.n_expert, n_xl, (int64_t) khash_ok.size()};
    mix(head, sizeof head);
    if (gguf_rec) {
        static const char gtag[] = "gguf-virtual-records-v1";
        mix(gtag, sizeof gtag);
        for (int64_t il = 0; il < n_xl && il < (int64_t) L.size(); ++il) {
            const Layer& l = L[(size_t) il];
            int64_t v[11] = {il, (int64_t) l.rec_stride, (int64_t) l.sg, (int64_t) l.su, (int64_t) l.sd,
                             (int64_t) l.fmt.up_off, (int64_t) l.fmt.down_off, (int64_t) l.rec_fused,
                             (int64_t) l.fmt.non_gated, (int64_t) l.f_off[0], (int64_t) l.f_off[2]};
            mix(v, sizeof v);
            for (int r = 0; r < 3; ++r) {
                int64_t fv[7] = {r, (int64_t) l.f_off[r], -1, -1, -1, -1, -1};
                if (l.rec_gguf && l.f_shard[r] < rio->xfd.size()) {
                    struct stat st;
                    const int fd = rio->xfd[l.f_shard[r]];
                    if (fd >= 0 && fstat(fd, &st) == 0) {
                        fv[2] = (int64_t) st.st_ino;
                        fv[3] = (int64_t) st.st_size;
                        fv[4] = (int64_t) st.st_mtim.tv_sec;
                        fv[5] = (int64_t) st.st_mtim.tv_nsec;
                        fv[6] = (int64_t) st.st_ctim.tv_sec;
                    }
                }
                mix(fv, sizeof fv);
            }
            // a GGUF set with a --pack beside it: a layer the pack backs is known by its pack file
            if (!l.rec_gguf && il < (int64_t) rio->fd.size() && rio->fd[(size_t) il] >= 0) {
                struct stat st;
                int64_t pv[6] = {-1, -1, -1, -1, -1, -1};
                if (fstat(rio->fd[(size_t) il], &st) == 0) {
                    pv[0] = 1;
                    pv[1] = (int64_t) st.st_ino;
                    pv[2] = (int64_t) st.st_size;
                    pv[3] = (int64_t) st.st_mtim.tv_sec;
                    pv[4] = (int64_t) st.st_mtim.tv_nsec;
                    pv[5] = (int64_t) st.st_ctim.tv_sec;
                }
                mix(pv, sizeof pv);
            }
        }
    } else {
        for (int64_t il = 0; il < (int64_t) rio->fd.size() && il < (int64_t) L.size(); ++il) {
            const Layer& l = L[(size_t) il];
            int64_t v[13] = {il, (int64_t) l.rec_stride, (int64_t) l.sg, (int64_t) l.su, (int64_t) l.sd, (int64_t) l.fmt.up_off,
                             (int64_t) l.fmt.down_off, -1, -1, -1, -1, -1, -1};
            struct stat st;
            const int fd = rio->fd[(size_t) il];
            if (fd >= 0 && fstat(fd, &st) == 0) {
                v[7] = 0;
                v[8] = (int64_t) st.st_ino;
                v[9] = (int64_t) st.st_size;
                v[10] = (int64_t) st.st_mtim.tv_sec;
                v[11] = (int64_t) st.st_mtim.tv_nsec;
                v[12] = (int64_t) st.st_ctim.tv_sec;
            }
            mix(v, sizeof v);
        }
    }
    khash_cache_id = id;
    ::mkdir(dir.c_str(), 0755);   // (one level: the folder's parent is the data folder)
    char name[40];
    std::snprintf(name, sizeof name, "/khash-%016llx.bin", (unsigned long long) id);
    khash_cache_path = dir + name;
    const size_t NK = khash_ok.size();
    khash_cached.assign(NK * 3, 0);
    khash_cached_ok.assign(NK, 0);
    khash_from_file.assign(NK, 0);
    if (FILE* f = std::fopen(khash_cache_path.c_str(), "rb")) {
        KhashFileHead hd{};
        bool ok = std::fread(&hd, sizeof hd, 1, f) == 1 && std::memcmp(hd.magic, kKhashMagic, 8) == 0 && hd.id == id && hd.nk == NK &&
                  hd.count <= NK;
        std::vector<KhashFileEnt> ents(ok ? (size_t) hd.count : 0);
        if (ok && !ents.empty()) ok = std::fread(ents.data(), sizeof(KhashFileEnt), ents.size(), f) == ents.size();
        if (ok) ok = khash_entries_sum(ents.data(), ents.size() * sizeof(KhashFileEnt)) == hd.sum;
        std::fclose(f);
        if (ok) {
            for (const KhashFileEnt& en : ents) {
                if (en.key >= NK) continue;
                khash_cached[(size_t) en.key * 3 + 0] = en.h[0];
                khash_cached[(size_t) en.key * 3 + 1] = en.h[1];
                khash_cached[(size_t) en.key * 3 + 2] = en.h[2];
                if (!khash_cached_ok[en.key]) ++khash_cache_loaded;
                khash_cached_ok[en.key] = 1;
            }
        } else {
            fprintf(stderr, "strata-x: the record-hash cache %s does not match this pack - it is rewritten\n",
                    khash_file_name(khash_cache_path).c_str());
        }
    }
    if (opt.verbose)
        fprintf(stderr, "strata-x: the record-hash cache (STRATA_DSV41_KHASH_CACHE): %zu records' hashes from %s\n", khash_cache_loaded,
                khash_file_name(khash_cache_path).c_str());
}

void Engine::Impl::khash_cache_check_load_pass() {
    if (khash_cache_path.empty() || khash_cache_dropped) return;
    size_t checked = 0, differ = 0;
    for (size_t k = 0; k < khash_ok.size() && k < khash_cached_ok.size(); ++k) {
        if (!khash_ok[k] || !khash_cached_ok[k]) continue;
        ++checked;
        if (khash[k * 3] != khash_cached[k * 3] || khash[k * 3 + 1] != khash_cached[k * 3 + 1] || khash[k * 3 + 2] != khash_cached[k * 3 + 2])
            ++differ;
    }
    if (differ > 0) {
        char why[96];
        std::snprintf(why, sizeof why, "%zu of the %zu records the load pass read hash differently", differ, checked);
        khash_cache_drop(why);
        return;
    }
    if (opt.verbose && khash_cache_loaded > 0)
        fprintf(stderr, "strata-x: the record-hash cache: %zu of its records read by the load pass, all with its hashes\n", checked);
}

bool Engine::Impl::khash_from_cache(int64_t key) {
    if (khash_cache_dropped || key < 0 || (size_t) key >= khash_cached_ok.size() || !khash_cached_ok[(size_t) key]) return false;
    khash[(size_t) key * 3 + 0] = khash_cached[(size_t) key * 3 + 0];
    khash[(size_t) key * 3 + 1] = khash_cached[(size_t) key * 3 + 1];
    khash[(size_t) key * 3 + 2] = khash_cached[(size_t) key * 3 + 2];
    khash_from_file[(size_t) key] = 1;
    ++khash_cache_hits;
    return true;
}

void Engine::Impl::khash_cache_drop(const char* why) {
    if (khash_cache_path.empty() || khash_cache_dropped) return;
    khash_cache_dropped = true;
    std::fill(khash_cached_ok.begin(), khash_cached_ok.end(), 0);
    fprintf(stderr, "strata-x: the record-hash cache %s is dropped: %s; records are hashed as they first fill\n",
            khash_file_name(khash_cache_path).c_str(), why);
    if (khash_save_thr.joinable()) khash_save_thr.join();
    std::remove(khash_cache_path.c_str());
}

void Engine::Impl::khash_cache_save(bool wait) {
    if (khash_save_thr.joinable()) khash_save_thr.join();   // (one save at a time)
    if (khash_cache_path.empty()) return;
    // every hash known now: khash_ok's (the async hasher's in-flight ones are not set yet), else the file's - minus records
    // whose hashes from the file a slot check refused (khash_ok reset, khash_from_file cleared, the file dropped)
    std::vector<KhashFileEnt> ents;
    const size_t NK = khash_ok.size();
    for (size_t k = 0; k < NK; ++k) {
        if (khash_ok[k] == 1 && !(khash_cache_dropped && k < khash_from_file.size() && khash_from_file[k]))
            ents.push_back({(uint32_t) k, 0u, {khash[k * 3], khash[k * 3 + 1], khash[k * 3 + 2]}});
        else if (!khash_cache_dropped && k < khash_cached_ok.size() && khash_cached_ok[k])
            ents.push_back({(uint32_t) k, 0u, {khash_cached[k * 3], khash_cached[k * 3 + 1], khash_cached[k * 3 + 2]}});
    }
    khash_cache_unsaved = 0;
    auto job = [path = khash_cache_path, id = khash_cache_id, nk = (uint64_t) NK, ents = std::move(ents)] {
        const std::string tmp = path + ".tmp." + std::to_string((long long) ::getpid());   // (another engine's save: its own)
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        KhashFileHead hd{};
        std::memcpy(hd.magic, kKhashMagic, 8);
        hd.id = id;
        hd.nk = nk;
        hd.count = ents.size();
        hd.sum = khash_entries_sum(ents.data(), ents.size() * sizeof(KhashFileEnt));
        bool ok = std::fwrite(&hd, sizeof hd, 1, f) == 1 &&
                  (ents.empty() || std::fwrite(ents.data(), sizeof(KhashFileEnt), ents.size(), f) == ents.size());
        ok = std::fclose(f) == 0 && ok;
        if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) std::remove(tmp.c_str());
    };
    if (wait) job();
    else khash_save_thr = std::thread(std::move(job));
}

/// The copy stream after the compute stream's work so far (a captured window may still read a victim's slot). moex: for
/// DeepSeek-V4.1 and Mistral 5, between windows (maintain_cache) once a stage - two API calls a swap fewer; whatever the
/// upkeep queues on the compute stream after it (a first-use fill, a slot check: copy_order_stale) takes the order again,
/// so a copy is ordered after the same work as with a record of its own.  The other families: a record each call
void Engine::Impl::order_copy_stream(Stage& g) {
    if (upkeep_pool_free && (size_t) g.di < upkeep_ordered.size()) {
        if (upkeep_ordered[(size_t) g.di]) return;   // (another family's: only from order_before_draft)
        if (hp.v41 || hp.arch == Arch::mistral5) upkeep_ordered[(size_t) g.di] = 1;
    }
    cudaEventRecord(g.swap_ev, g.s);
    cudaStreamWaitEvent(g.cs, g.swap_ev, 0);
}

void Engine::Impl::order_before_draft() {
    bool ok = true;
    for (auto& gp : stages) {   // (the draft's head can be split: rows of it run on the first GPU's stream too)
        set_dev(gp->dev);
        ok = ok && gp->cs && gp->swap_ev && cudaEventRecord(gp->swap_ev, gp->s) == cudaSuccess &&
             cudaStreamWaitEvent(gp->cs, gp->swap_ev, 0) == cudaSuccess;
    }
    set_dev(last_stage().dev);
    upkeep_pre_ordered = ok;
}

namespace {
/// moex: an unpinned cache slot's record into its pinned bounce buffer by the CPU pool's threads (idle between windows), a
/// slice a task - the same bytes as one memcpy, which the host thread alone was slow at (STRATA_DSV41_BOUNCE_PAR=0: one memcpy)
struct BounceCopy {
    uint8_t* dst;
    const uint8_t* src;
    size_t bytes, per;
};
void bounce_copy_task(void* a, int i) {
    const BounceCopy& c = *static_cast<const BounceCopy*>(a);
    const size_t o = (size_t) i * c.per;
    if (o < c.bytes) std::memcpy(c.dst + o, c.src + o, std::min(c.per, c.bytes - o));
}
bool bounce_par_on(bool def_on) {   // STRATA_DSV41_BOUNCE_PAR / STRATA_SSD_BOUNCE_PAR: 0 off, else on; unset: DeepSeek-V4.1 & Mistral 5
    static const int env = [] {
        const char* v = ssd_policy::ssd_env("BOUNCE_PAR");
        return v ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return env >= 0 ? env == 1 : def_on;
}
}  // namespace

void Engine::Impl::bounce_copy_par(void* dst, const void* src, size_t bytes) {
    if (bytes >= (1ull << 20) && pool && bounce_par_on(hp.v41 || hp.arch == Arch::mistral5)) {
        std::unique_lock<std::mutex> plk(pool_mu, std::try_to_lock);
        if (plk.owns_lock()) {
            constexpr int kParts = 16;
            BounceCopy bc{static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes,
                          ((bytes + kParts - 1) / kParts + 4095) & ~(size_t) 4095};
            pool->run_tasks(bounce_copy_task, &bc, kParts);
            return;
        }
    }
    std::memcpy(dst, src, bytes);
}

static int issue_incoming(Engine::Impl& m, Engine::Impl::PendingSwap& ps) {
    Stage& g = *m.stages[(size_t) ps.di];
    const int64_t NE = m.hp.n_expert, il = ps.key / NE, e = ps.key % NE;
    const Layer& l = m.L[(size_t) il];
    m.set_dev(g.dev);
    const Engine::Impl::Src sr = m.src(ps.key);
    if (!sr.pinned && ps.cslot >= 0) {   // DeepSeek-V4.1: from its SSD cache slot (held), queued like a RAM copy's
        const auto& slc = m.rio->cs[(size_t) ps.cslot];
        const uint8_t* rec = slc.p;
        if (!m.khash_ok[(size_t) ps.key]) {   // its first fill: the hashes the slot check compares with from now on
            if (m.khash_from_cache(ps.key)) {   // (moex, STRATA_DSV41_KHASH_CACHE: an earlier run's hashes of this record)
                if (async_khash_on()) ps.khash_seq = Engine::Impl::kKhashFromFile;   // (khash_ok at its landing, as before)
                else m.khash_ok[(size_t) ps.key] = 1;
            } else if (async_khash_on()) {
                ps.khash_seq = m.khash_submit(ps.key, rec, &l);
                m.stages[0]->st.up_khash++;
                ++m.khash_cache_unsaved;
            } else {
                const auto tk = clk::now();
                record_hashes(m, rec, l, &m.khash[(size_t) ps.key * 3]);
                m.khash_ok[(size_t) ps.key] = 1;
                m.stages[0]->st.ms_up_khash += ms_since(tk);
                m.stages[0]->st.up_khash++;
                ++m.khash_cache_unsaved;
            }
        }
        m.order_copy_stream(g);
        if (slc.unpinned && !g.ubounce.empty()) {
            const int b = g.ubounce_next;
            g.ubounce_next = (b + 1) % (int) g.ubounce.size();
            cudaEventSynchronize(g.ubounce_ev[b]);
            // (between windows; the pool only while no other user holds it - the record hashes' thread may: one memcpy then,
            // the same bytes)
            if (m.upkeep_pool_free) m.bounce_copy_par(g.ubounce[b], rec, l.fmt.bytes);
            else std::memcpy(g.ubounce[b], rec, l.fmt.bytes);
            cudaMemcpyAsync(m.slot_ptr(ps.slot), g.ubounce[b], l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
            cudaEventRecord(g.ubounce_ev[b], g.cs);
        } else {
            cudaMemcpyAsync(m.slot_ptr(ps.slot), rec, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
        }
        queue_slot_check(m, ps, g, l);   // (moex, #143: behind the copy, before its event)
        cudaEventRecord(ps.ev, g.cs);
        ++m.rio->fill_cached;
        ps.phase = 1;
        return 0;   // in flight
    }
    if (!sr.pinned) {   // from the file: a synchronous fill through the staging blob
        std::string err;
        if (!m.fill_slot(ps.slot, il, e, err)) {
            cudaGetLastError();
            fprintf(stderr, "strata-x: a swap's fill of layer %lld expert %lld failed (%s); the slot stays empty\n", (long long) il,
                    (long long) e, err.c_str());
            return -1;
        }
        m.slot_pending[(size_t) ps.slot] = 0;
        m.key_pending[(size_t) ps.key] = 0;
        g.st.swaps++;
        return 1;   // done: no event to wait for
    }
    m.order_copy_stream(g);
    cudaMemcpyAsync(m.slot_ptr(ps.slot), sr.g, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
    queue_slot_check(m, ps, g, l);   // (moex, #143)
    cudaEventRecord(ps.ev, g.cs);
    ps.phase = 1;
    return 0;   // in flight
}

/// Copies that have landed (or, `wait`, all of them) move on: a victim's copy out (phase 0) lets the victim leave - its RAM
/// copy is now the exchange blob - and starts the incoming copy; an incoming copy (phase 1) makes the expert resident and
/// returns its RAM blob to the exchange pool (the exchange: the RAM copy keeps its size).
void Engine::Impl::finalize_swaps(bool wait) {
    for (bool again = true; again;) {
        again = false;
        for (size_t i = 0; i < pending.size();) {
            PendingSwap& ps = pending[i];
            set_dev(stages[(size_t) ps.di]->dev);
            if (wait) cudaEventSynchronize(ps.ev);
            else if (cudaEventQuery(ps.ev) != cudaSuccess) {
                cudaGetLastError();
                ++i;
                continue;
            }
            if (ps.phase == 0) {   // the victim is out: it leaves VRAM with the exchange blob as its RAM copy
                resident[(size_t) ps.key_out] = -1;
                if (ps.vslot >= 0) {   // (moex, §44: ... or with its record in a cache slot)
                    ssd_publish(ps.vslot, ps.key_out);
                } else {
                    ram_off[(size_t) ps.key_out] = ps.xb;
                    ram_cap[(size_t) ps.key_out] = ps.xb_cap;
                }
                owner[(size_t) ps.slot] = -1;
                res_dirty = true;
                const int r = issue_incoming(*this, ps);
                if (r != 0) ++sync_fills_gap;   // (moex, §6: a synchronous fill from the file in this gap, done or failed)
                if (r == 0) {   // the incoming copy is in flight now
                    again = again || wait;
                    ++i;
                    continue;
                }
                if (r < 0) {   // its synchronous fill failed: the swap ends, the slot empty (the victim has left)
                    slot_pending[(size_t) ps.slot] = 0;
                    key_pending[(size_t) ps.key] = 0;
                }
            } else {
                // moex (#143): the check that ran behind the copy - a slot that differs from the file never becomes resident
                // (it stays empty, the expert keeps its RAM blob or cache record, and the CPU computes it)
                bool good = true;
                if (ps.khash_seq == kKhashFromFile) {   // (moex: its hashes from STRATA_DSV41_KHASH_CACHE's file - nothing to wait for)
                    khash_ok[(size_t) ps.key] = 1;
                    ps.khash_seq = 0;
                } else if (ps.khash_seq > 0) {
                    const auto tk = clk::now();
                    khash_wait(ps.khash_seq);
                    khash_ok[(size_t) ps.key] = 1;
                    stages[0]->st.ms_up_khash += ms_since(tk);
                    ps.khash_seq = 0;
                }
                if (ps.vq >= 0) {
                    good = slot_check_read(*this, ps);
                    vq_free.push_back(ps.vq);
                }
                slot_pending[(size_t) ps.slot] = 0;
                key_pending[(size_t) ps.key] = 0;
                if (ps.cslot >= 0) ssd_release(ps.cslot);   // the copy from the SSD cache slot has landed
                if (good) {
                    owner[(size_t) ps.slot] = ps.key;
                    resident[(size_t) ps.key] = ps.slot;
                    if (ps.cslot >= 0 && swap_cache()) ssd_free_dup(ps.cslot, ps.key);   // (moex, §44: VRAM holds it now)
                    if (ps.vq < 0) verify_queue.push_back({ps.slot, ps.key});   // checked before the next window (maintain_cache)
                    if (ps.ret >= 0) {   // the exchange: the incoming expert's RAM blob is free now
                        ram_off[(size_t) ps.key] = -1;
                        ram_cap[(size_t) ps.key] = 0;
                        xpool.push_back({ps.ret, ps.ret_cap});
                        stages[(size_t) ps.di]->st.ram_give++;
                    }
                }
                res_dirty = true;
            }
            cudaEventDestroy(ps.ev);
            pending[i] = pending.back();
            pending.pop_back();
        }
    }
}

/// moex (PORT_AUDIT_ALL §6): a slot where the plan gave its expert a RAM copy for the prompt path's lend region, and still a
/// slot of the tier (the caches' growth, STRATA_HY4_KV_GROW, takes the top ones; their release gives them back)
bool Engine::Impl::in_lend_cover(int32_t slot) const {
    if (slot < 0 || (size_t) slot >= lend_slot.size() || !lend_slot[(size_t) slot]) return false;
    const Stage& g = *stages[(size_t) slot_dev[(size_t) slot]];
    return slot - g.slot_base < g.n_slots;
}

/// moex (PORT_AUDIT_ALL §6, STRATA_X_RECYCLE=1): between windows, every expert VRAM holds outside the lend region's slots gives
/// back the RAM blob it still holds - a first-use fill's or a refill's copy from it has landed (the slot check after them
/// synced the compute stream), and a swap in flight is left alone (its slot or its expert pending).  `spare` [slot]: the
/// round's planned victims - a victim that keeps its RAM copy leaves VRAM at once, with no copy out
void Engine::Impl::recycle_doubles(const std::vector<char>& spare) {
    if (!recycling(*this) || ram_off.empty()) return;
    std::vector<int32_t> doubles;   // (slot) - an expert VRAM holds that also holds a RAM blob, no copy of it in flight
    std::vector<char> on_gpu(stages.size(), 0);
    for (auto& gp : stages) {
        const Stage& g = *gp;
        for (int64_t k = 0; k < g.n_slots; ++k) {
            const int32_t slot = (int32_t) (g.slot_base + k);
            const int32_t key = owner[(size_t) slot];
            if (key < 0 || resident[(size_t) key] != slot || ram_off[(size_t) key] < 0) continue;
            if (slot_pending[(size_t) slot] || key_pending[(size_t) key] || in_lend_cover(slot)) continue;
            if ((size_t) slot < spare.size() && spare[(size_t) slot]) continue;
            doubles.push_back(slot);
            on_gpu[(size_t) g.di] = 1;
        }
    }
    if (doubles.empty()) return;
    // a first-use fill or a refill copies from the RAM blob on its GPU's compute stream: every such copy lands before a blob
    // goes back (the slot check after them synced it on the normal path; an error path may not have).  A GPU whose stream
    // failed keeps the error for the window's own check, and nothing is released
    for (auto& gp : stages) {
        if (!on_gpu[(size_t) gp->di]) continue;
        set_dev(gp->dev);
        if (const cudaError_t e = cudaStreamSynchronize(gp->s); e != cudaSuccess) {
            fprintf(stderr, "strata-x: the RAM copy's sweep: GPU %d's stream failed (%s); no blob released\n", gp->dev,
                    cudaGetErrorString(e));
            return;
        }
    }
    for (const int32_t slot : doubles) {
        const int32_t key = owner[(size_t) slot];
        xpool.push_back({ram_off[(size_t) key], ram_cap[(size_t) key]});
        ram_off[(size_t) key] = -1;
        ram_cap[(size_t) key] = 0;
        stages[(size_t) slot_dev[(size_t) slot]]->st.ram_recycled++;
    }
    res_dirty = true;
}

/// moex (PORT_AUDIT_ALL §6): experts in VRAM that also hold a RAM blob; experts in neither (the SSD tier's served there)
void Engine::Impl::ram_counts(int64_t& doubled, int64_t& file_only) const {
    doubled = file_only = 0;
    const int64_t NE = hp.n_expert;
    if (ram_off.size() < (size_t) (n_xl * NE) || resident.size() < (size_t) (n_xl * NE)) return;
    for (int64_t key = hp.n_dense * NE; key < n_xl * NE; ++key) {
        if (!hp.is_moe(key / NE)) continue;
        const bool vram = resident[(size_t) key] >= 0, ram = ram_off[(size_t) key] >= 0;
        file_only += !vram && !ram && !on_ssd(key);
        doubled += vram && ram;
    }
}

/// moex (PORT_AUDIT_ALL §6, STRATA_X_TIER_CHECK=1): between requests - every arena blob one expert's or the pool's, none twice,
/// none outside the arena, none lost (the plan's count); every live slot's expert resident there and every resident expert's
/// slot its own (a slot with a copy in flight left out); a rotating sample of 32 RAM blobs hashed against their experts'
/// load-time hashes (khash, the slot check's values) - one line
void Engine::Impl::tier_check() const {
    if (!arena || ram_off.empty()) return;
    const auto t0 = clk::now();
    const int64_t NE = hp.n_expert;
    std::vector<std::pair<int64_t, uint64_t>> blobs;   // (offset, capacity): every blob held, free or in flight
    int64_t owned = 0, small = 0;
    for (size_t key = 0; key < ram_off.size(); ++key) {
        if (ram_off[key] < 0) continue;
        blobs.push_back({ram_off[key], ram_cap[key]});
        ++owned;
        if (ram_cap[key] < L[key / (size_t) NE].fmt.bytes) ++small;   // (a blob too small for its expert)
    }
    for (const auto& b : xpool) blobs.push_back({b.first, b.second});
    int64_t inflight = 0;   // a swap's victim still being copied out holds its exchange blob (phase 0)
    for (const auto& ps : pending)
        if (ps.phase == 0 && ps.xb >= 0) {
            blobs.push_back({ps.xb, ps.xb_cap});
            ++inflight;
        }
    std::sort(blobs.begin(), blobs.end());
    int64_t twice = 0, outside = 0;   // overlapping ranges (a blob held twice among them); past the arena's end
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (blobs[i].first < 0 || (uint64_t) blobs[i].first + blobs[i].second > ram_bytes) ++outside;
        if (i > 0 && (uint64_t) blobs[i - 1].first + blobs[i - 1].second > (uint64_t) blobs[i].first) ++twice;
    }
    int64_t bad_slot = 0, bad_key = 0, doubled = 0, file_only = 0;   // slots, experts out of step with the other table
    for (const auto& gp : stages) {
        const Stage& g = *gp;
        for (int64_t k = 0; k < g.n_slots; ++k) {
            const int32_t slot = (int32_t) (g.slot_base + k), key = owner[(size_t) slot];
            if (key >= 0 && !slot_pending[(size_t) slot] && resident[(size_t) key] != slot) ++bad_slot;
        }
    }
    for (int64_t key = hp.n_dense * NE; key < n_xl * NE; ++key) {
        const int32_t s = resident[(size_t) key];
        if (s >= 0 && (owner[(size_t) s] != (int32_t) key)) ++bad_key;
    }
    ram_counts(doubled, file_only);
    // the sample: from a rotating start, the next 32 experts holding a RAM blob and their load-time hashes
    static int64_t next = 0;
    int hashed = 0, bad_hash = 0;
    std::string first_bad;
    const int64_t K0 = hp.n_dense * NE, K1 = n_xl * NE, start = next;
    for (int64_t i = 0; i < K1 - K0 && hashed < 32; ++i) {
        const int64_t key = K0 + (start + i) % (K1 - K0);
        if (ram_off[(size_t) key] < 0 || !khash_ok[(size_t) key]) continue;
        const Layer& l = L[(size_t) (key / NE)];
        const uint8_t* p = arena->data() + ram_off[(size_t) key];
        const uint64_t h[3] = {slices_hash_host(p, l.sg), slices_hash_host(p + l.fmt.up_off, l.su),
                               slices_hash_host(p + l.fmt.down_off, l.sd)};
        ++hashed;
        if (h[0] != khash[(size_t) key * 3] || h[1] != khash[(size_t) key * 3 + 1] || h[2] != khash[(size_t) key * 3 + 2]) {
            ++bad_hash;
            if (first_bad.empty())
                first_bad = " (layer " + std::to_string(key / NE) + " expert " + std::to_string(key % NE) + ")";
        }
        next = (key - K0 + 1) % (K1 - K0);
    }
    const int64_t total = owned + (int64_t) xpool.size() + inflight;
    const bool ok = twice == 0 && outside == 0 && small == 0 && total == ram_blobs_plan && bad_slot == 0 && bad_key == 0 &&
                    bad_hash == 0;
    fprintf(stderr, "strata-x: the tier check: %s in %.0f ms - %lld blobs = %lld held + %zu free + %lld in flight (the plan's %lld), "
                    "%lld overlapping, %lld outside the arena, %lld too small for their expert; %lld slots and %lld experts out of step "
                    "with the other residency table; %lld doubled, %lld only in the file; %d RAM blobs hashed, %d unlike their "
                    "experts'%s\n", ok ? "OK" : "FAILED", ms_since(t0), (long long) total, (long long) owned, xpool.size(),
            (long long) inflight, (long long) ram_blobs_plan, (long long) twice, (long long) outside, (long long) small,
            (long long) bad_slot, (long long) bad_key, (long long) doubled, (long long) file_only, hashed, bad_hash, first_bad.c_str());
}

void Engine::Impl::swap_round() {
    // moex (PORT_AUDIT_ALL §6, STRATA_X_RECYCLE=1): `owed` - the capacities of the blobs the swaps in flight give back when
    // they land; a swap that finds no free blob may wait for one of them, one swap a blob (claimed), the rest fall back
    const bool rec = recycling(*this);
    std::vector<uint64_t> owed;
    if (rec)
        for (const PendingSwap& p : pending)
            if (p.ret >= 0) owed.push_back(p.ret_cap);
    int started = 0;
    const int64_t E = hp.n_expert;
    struct Cand {
        float gain;
        int il, e;
        int32_t slot;
    };
    std::vector<Cand> plan;
    const bool nx_fixed = nx_own_place();   // the drafter's experts stay where the plan has them
    // opt-in STRATA_DSV41_CROSS_LAYER_SWAP / STRATA_SSD_CROSS_LAYER_SWAP: 1 = any layer's victim of the same GPU and record
    // size; 2 = with sized slots, any victim whose slot holds the candidate and is at most 1.25x its size
    static const int cross_layer = [] {
        const char* e = ssd_policy::ssd_env("CROSS_LAYER_SWAP");
        return !e ? 0 : e[0] == '2' ? 2 : e[0] == '1' ? 1 : 0;
    }();
    if (cross_layer == 0) {
        for (int64_t il = hp.n_dense; il < n_xl; ++il) {
            if (!hp.is_moe(il) || stage_of(il).n_slots == 0 || L[(size_t) il].fmt.bytes > slot_bytes) continue;
            if (il >= hp.n_layer && nx_fixed) continue;
            std::vector<std::pair<float, int>> cands, victims;   // (usage, expert)
            for (int e = 0; e < (int) E; ++e) {
                const size_t key = (size_t) (il * E + e);
                if (resident[key] >= 0) {
                    if (!slot_pinned[(size_t) resident[key]] && !slot_pending[(size_t) resident[key]]) victims.push_back({heat[key], e});
                } else if (heat[key] >= 2.0f && !key_pending[key]) {
                    cands.push_back({heat[key], e});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::sort(victims.begin(), victims.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < cands.size() && i < victims.size(); ++i) {
                if (cands[i].first < victims[i].first + 1.5f) break;   // the i-th hottest against the i-th coldest
                plan.push_back({cands[i].first - victims[i].first, (int) il, cands[i].second,
                                resident[(size_t) (il * E + victims[i].second)]});
            }
        }
    } else if (cross_layer == 2 && slot_sized) {
        // Sized slots of layers with experts of different sizes (pruned Mistral 5 Flash's narrow early layers): candidates and
        // victims pooled per GPU, each candidate to the smallest slot within 1.25x its size, the coldest victim among equals -
        // so narrow layers share VRAM without taking full-size slots
        struct Entry {
            float h;
            int il, e;
            int32_t slot;
            uint64_t bytes;
        };
        std::map<int, std::vector<Entry>> scands, svictims;
        for (int64_t il = hp.n_dense; il < n_xl; ++il) {
            if (!hp.is_moe(il)) continue;
            const Stage& g = stage_of(il);
            const uint64_t fbytes = L[(size_t) il].fmt.bytes;
            if (g.n_slots == 0 || fbytes > slot_bytes) continue;
            if (il >= hp.n_layer && nx_fixed) continue;
            auto& cands = scands[g.di];
            auto& victims = svictims[g.di];
            for (int e = 0; e < (int) E; ++e) {
                const size_t key = (size_t) (il * E + e);
                const int32_t sl = resident[key];
                if (sl >= 0) {
                    if (!slot_pinned[(size_t) sl] && !slot_pending[(size_t) sl] && slot_dev[(size_t) sl] == g.di)
                        victims.push_back({heat[key], (int) il, e, sl, slot_cap(sl)});
                } else if (heat[key] >= 2.0f && !key_pending[key]) {
                    cands.push_back({heat[key], (int) il, e, -1, fbytes});
                }
            }
        }
        for (auto& [di, cands] : scands) {
            auto& victims = svictims[di];
            if (cands.empty() || victims.empty()) continue;
            std::sort(cands.begin(), cands.end(), [](const Entry& a, const Entry& b) { return a.h > b.h; });
            std::vector<uint8_t> vused(victims.size(), 0);
            for (const Entry& c : cands) {
                size_t best = victims.size();
                for (size_t vi = 0; vi < victims.size(); ++vi) {
                    if (vused[vi]) continue;
                    const Entry& v = victims[vi];
                    if (v.bytes < c.bytes || v.bytes * 100 > c.bytes * 125) continue;
                    if (c.h < v.h + 1.5f) continue;
                    if (best == victims.size() || v.bytes < victims[best].bytes ||
                        (v.bytes == victims[best].bytes && v.h < victims[best].h))
                        best = vi;
                }
                if (best < victims.size()) {
                    vused[best] = 1;
                    plan.push_back({c.h - victims[best].h, c.il, c.e, victims[best].slot});
                }
            }
        }
    } else {
        // Opt-in STRATA_DSV41_CROSS_LAYER_SWAP=1: pair hottest non-resident experts against coldest resident victims
        // across all layers sharing the same GPU stage and record byte size (zero quality impact; dynamic per-layer VRAM share).
        struct GroupKey {
            int di;
            uint64_t bytes;
            bool operator<(const GroupKey& o) const { return di != o.di ? di < o.di : bytes < o.bytes; }
        };
        struct Entry {
            float h;
            int il, e;
            int32_t slot;
        };
        std::map<GroupKey, std::vector<Entry>> gcands, gvictims;
        for (int64_t il = hp.n_dense; il < n_xl; ++il) {
            if (!hp.is_moe(il)) continue;
            const Stage& g = stage_of(il);
            const uint64_t fbytes = L[(size_t) il].fmt.bytes;
            if (g.n_slots == 0 || fbytes > slot_bytes) continue;
            if (il >= hp.n_layer && nx_fixed) continue;
            const GroupKey gk{g.di, fbytes};
            auto& cands = gcands[gk];
            auto& victims = gvictims[gk];
            for (int e = 0; e < (int) E; ++e) {
                const size_t key = (size_t) (il * E + e);
                const int32_t sl = resident[key];
                if (sl >= 0) {
                    if (!slot_pinned[(size_t) sl] && !slot_pending[(size_t) sl] && slot_dev[(size_t) sl] == g.di &&
                        slot_cap(sl) >= fbytes)
                        victims.push_back({heat[key], (int) il, e, sl});
                } else if (heat[key] >= 2.0f && !key_pending[key]) {
                    cands.push_back({heat[key], (int) il, e, -1});
                }
            }
        }
        for (auto& [gk, cands] : gcands) {
            auto& victims = gvictims[gk];
            if (cands.empty() || victims.empty()) continue;
            std::sort(cands.begin(), cands.end(), [](const Entry& a, const Entry& b) { return a.h > b.h; });
            std::sort(victims.begin(), victims.end(), [](const Entry& a, const Entry& b) { return a.h < b.h; });
            for (size_t i = 0; i < cands.size() && i < victims.size(); ++i) {
                if (cands[i].h < victims[i].h + 1.5f) break;
                plan.push_back({cands[i].h - victims[i].h, cands[i].il, cands[i].e, victims[i].slot});
            }
        }
    }
    const int budget = opt.adapt_swaps > 0 ? opt.adapt_swaps
                                           : std::clamp((int) (256.0 / ((double) slot_bytes / 1048576.0)), 8, 96);
    const int keep = rec ? 2 * budget : budget;   // (moex, §6: a swap that waits does not take a place of the budget)
    if ((int) plan.size() > keep) {
        std::partial_sort(plan.begin(), plan.begin() + keep, plan.end(),
                          [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
        plan.resize((size_t) keep);
    } else if (rec) {
        std::sort(plan.begin(), plan.end(), [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
    }
    // moex (§6): the doubles' blobs back to the pool, the planned victims' spared; and the pool's surplus - what it holds
    // beyond a round's swaps and the plan's exchange blobs - the most a victim of an expert read from the file may take
    const size_t reserve = std::max<size_t>((size_t) budget, (size_t) std::max(0, opt.exchange_blobs));
    if (rec) {
        std::vector<char> spare(owner.size(), 0);
        for (const Cand& c : plan) spare[(size_t) c.slot] = 1;
        recycle_doubles(spare);
    }
    std::vector<char> ordered(stages.size(), 0);
    struct TakeRound {   // moex (TAKE_BATCH): the round's copy-out victims from one pass a pool
        uint64_t& r;
        TakeRound(uint64_t& x, uint64_t& ctr) : r(x) { r = ++ctr; }
        ~TakeRound() { r = 0; }
    } take_round_guard(take_round, take_round_ctr);
    // an incoming expert read from the file is a synchronous fill: 8 a gap between windows - under STRATA_X_RECYCLE=1 (moex,
    // §6) less those finalize_swaps just did for earlier rounds' file-read swaps whose victims took a blob
    int sync_left = rec ? std::max(0, 8 - sync_fills_gap) : 8;
    for (const Cand& c : plan) {
        if (rec && started >= budget) break;
        Stage& g = *stages[(size_t) slot_dev[(size_t) c.slot]];
        const int32_t key_in = (int32_t) (c.il * E + c.e), vkey = owner[(size_t) c.slot];
        const Src s_in = src(key_in);
        // DeepSeek-V4.1's SSD tier: the incoming record from its SSD cache slot, copied asynchronously like a RAM copy (it was a
        // synchronous fill - a stream sync, the 14.5 MB copy and another sync on the host between windows, ~1.3 ms each, ~2.3 a
        // token warmed); one the cache does not hold waits for a later round (its read would stall the window ~5 ms)
        // (They keep the synchronous fills' cap of 8 a round: without it the tier swapped ~4 a token instead of ~2.4, and the
        // victims it dropped were read again - 2.2 SSD reads a token instead of 0.9, 2026-10-18.)
        int cslot = -1;
        if (!s_in.pinned && sync_left <= 0) continue;
        if (!s_in.pinned && rio && on_ssd(key_in) && ssd_async_fill()) {
            cslot = ssd_hold(key_in);
            if (cslot < 0) continue;
        }
        PendingSwap ps;
        ps.slot = c.slot;
        ps.key = key_in;
        ps.di = g.di;
        ps.cslot = cslot;
        ps.ret = s_in.pinned && arena && ram_off[(size_t) key_in] >= 0 ? ram_off[(size_t) key_in] : -1;
        ps.ret_cap = ps.ret >= 0 ? ram_cap[(size_t) key_in] : 0;
        set_dev(g.dev);
        const uint64_t vbytes = vkey >= 0 ? L[(size_t) (vkey / E)].fmt.bytes : L[(size_t) c.il].fmt.bytes;
        if (vkey >= 0 && ram_off[(size_t) vkey] < 0 && cslot >= 0 && swap_cache() && on_ssd(vkey)) {
            // moex (DSV41_PLAN §44): the incoming record from its cache slot - the victim into a cache slot of its own (phase 0,
            // while it stays resident; published when its copy lands), not an exchange blob nothing would hand back
            const int vs = ssd_take_for(vkey);
            if (vs >= 0) {
                ps.vslot = vs;
                ps.key_out = vkey;
                ps.phase = 0;
                if (!ordered[(size_t) g.di]) {
                    order_copy_stream(g);   // (moex: once a stage between windows, shared with issue_incoming)
                    ordered[(size_t) g.di] = 1;
                }
                cudaMemcpyAsync(rio->cs[(size_t) vs].p, slot_ptr(c.slot), vbytes, cudaMemcpyDeviceToHost, g.cs);
                cudaEventCreateWithFlags(&ps.ev, cudaEventDisableTiming);
                cudaEventRecord(ps.ev, g.cs);
                slot_pending[(size_t) c.slot] = 1;
                key_pending[(size_t) key_in] = 1;
                pending.push_back(ps);
                g.st.swaps++;
                g.st.fills++;
                if (swap_cache_cap()) {
                    --sync_left;
                    ++started;
                }
                continue;
            }
        }
        if (vkey >= 0 && ram_off[(size_t) vkey] < 0) {
            // the victim exists only in VRAM: copy it out to an exchange blob first, while it stays resident (phase 0). With
            // no exchange blob free, the victim falls back to the file (it is still in the GGUF) and the incoming one keeps its
            // RAM copy.  Under STRATA_X_RECYCLE=1 (moex, PORT_AUDIT_ALL §6): such a swap first claims a blob a swap in flight
            // owes (it waits for a later round), the fallback's double gives its blob back at the next round's sweep, and a
            // victim of an expert read from the file takes a blob only from the pool's surplus - else its place in the file
            const uint64_t need = vbytes;
            size_t best = xpool.size(), fit = 0;   // the smallest free blob that holds the victim; how many hold it
            for (size_t i = 0; i < xpool.size(); ++i)
                if (xpool[i].second >= need) {
                    ++fit;
                    if (best == xpool.size() || xpool[i].second < xpool[best].second) best = i;
                }
            const bool take = best < xpool.size() && arena_pinned && (!rec || s_in.pinned || fit > reserve);
            if (!take) {
                if (rec && s_in.pinned) {
                    size_t pick = owed.size();   // the smallest owed blob that holds the victim
                    for (size_t i = 0; i < owed.size(); ++i)
                        if (owed[i] >= need && (pick == owed.size() || owed[i] < owed[pick])) pick = i;
                    if (pick < owed.size()) {
                        owed[pick] = owed.back();
                        owed.pop_back();
                        g.st.ram_wait++;
                        continue;
                    }
                }
                ps.ret = -1;
                if (s_in.pinned) g.st.ram_fallback++;
                else g.st.ram_file_swap++;
            } else {
                if (rec && !s_in.pinned) --sync_left;   // (moex, §6: its synchronous fill comes when the copy out lands)
                ps.xb = xpool[best].first;
                ps.xb_cap = xpool[best].second;
                xpool[best] = xpool.back();
                xpool.pop_back();
                g.st.ram_take_swap++;
                ps.key_out = vkey;
                ps.phase = 0;
                if (!ordered[(size_t) g.di]) {
                    order_copy_stream(g);   // (moex: once a stage between windows, shared with issue_incoming)
                    ordered[(size_t) g.di] = 1;
                }
                cudaMemcpyAsync(arena->data() + ps.xb, slot_ptr(c.slot), vbytes, cudaMemcpyDeviceToHost, g.cs);
                cudaEventCreateWithFlags(&ps.ev, cudaEventDisableTiming);
                cudaEventRecord(ps.ev, g.cs);
                slot_pending[(size_t) c.slot] = 1;
                key_pending[(size_t) key_in] = 1;
                pending.push_back(ps);
                g.st.swaps++;
                g.st.fills++;
                ++started;
                if (ps.ret >= 0) owed.push_back(ps.ret_cap);
                continue;
            }
        }
        // the victim has a RAM copy (or falls back to the file): it leaves at once - the CPU computes it meanwhile - and the
        // incoming expert keeps its RAM copy (no exchange: the lend region's slots keep theirs)
        if (vkey >= 0 && ram_off[(size_t) vkey] >= 0) ps.ret = -1;
        if (vkey >= 0) resident[(size_t) vkey] = -1;
        owner[(size_t) c.slot] = -1;
        res_dirty = true;
        slot_pending[(size_t) c.slot] = 1;
        key_pending[(size_t) key_in] = 1;
        cudaEventCreateWithFlags(&ps.ev, cudaEventDisableTiming);
        if (!s_in.pinned) --sync_left;
        if (const int r = issue_incoming(*this, ps); r != 0) {   // a synchronous fill from the file: done, or failed
            if (r < 0) {   // the slot stays empty (its victim has left already)
                slot_pending[(size_t) c.slot] = 0;
                key_pending[(size_t) key_in] = 0;
            }
            cudaEventDestroy(ps.ev);
            started += r > 0;
            continue;
        }
        pending.push_back(ps);
        g.st.swaps++;
        g.st.fills++;
        ++started;
        if (ps.ret >= 0) owed.push_back(ps.ret_cap);
    }
    for (auto& hv : heat) hv *= opt.adapt_decay;
}

}  // namespace strata::x
