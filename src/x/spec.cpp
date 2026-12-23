// src/x/spec.cpp - THE DECODE LOOP: Strata's serial speculative window loop (src/program/generate.cpp's serve loop, STRATA_QWEN_DESIGN.md 3.6)
// for GLM.
//
//   window = [x, d_0 .. d_(nd-1)]: the fed-back token and the drafts that passed spec-min-p (draft j enters while drafts
//            0..j each have probability >= p; the chain stops launching steps once one falls below)
//   verify = one trunk pass over the window (a captured graph per row count, the KDA state snapshotted after every row)
//   accept = the longest prefix of drafts the trunk's OWN token at that row equals - the arg-max, or the sampler's draw
//            keyed by (seed, position) - so a draft changes the speed, never the output; the window emits a + 1 tokens
//   commit = the KDA state rolls back to the last kept row; the drafter catches up over the kept rows (its last row is the
//            next window's first draft) - the positional caches of both just get overwritten when a position returns
#include "engine_impl.hpp"

#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::x {

namespace {
/// The request's sampler chain as the kernels take it (sample_rows' and the coupled drafter's: the same one).
kn::SamplerParams chain_of(const SamplingParams& sp, int hist_cap, bool pen) {
    kn::SamplerParams p;
    p.top_k = sp.top_k;
    p.full_vocab = sp.top_k <= 0;   // no top_k cut: the whole vocabulary when top_p and min_p cut nothing either
    p.temp_first = sp.temp_first;
    p.top_p = sp.top_p;
    p.min_p = sp.min_p;
    p.temperature = sp.temperature;
    p.penalty_last_n = pen ? std::min(sp.penalty_last_n, hist_cap) : 0;
    p.penalty_repeat = sp.penalty_repeat;
    p.penalty_freq = sp.penalty_freq;
    p.penalty_present = sp.penalty_present;
    p.seed = sp.seed;
    p.greedy = sp.temperature <= 0.0f;
    return p;
}
bool penalized(const SamplingParams& sp) {
    return sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
}
}  // namespace

// ------------------------------------------------------------------ DFlash's cost-aware window

int Engine::Impl::DflashGate::pbin(float p) {
    static const float edges[kP - 1] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.85f, 0.9f, 0.93f, 0.96f, 0.98f, 0.99f, 0.995f};
    int b = 0;
    while (b < kP - 1 && p >= edges[b]) ++b;
    return b;
}

double Engine::Impl::DflashGate::q(int depth, float p) const {
    const int dc = std::min(depth, kD - 1), pb = pbin(p);
    // the prior of a cell: the draft's own probability, worth three drafts (measured on MiMo at temperature 1 with coupled
    // drafts: acceptance tracks p bucket by bucket - 0.96-0.98 at p >= 0.995, ~0.63 at 0.6-0.7)
    constexpr double w0 = 3.0;
    return (ok[dc][pb] + w0 * (double) p) / (all[dc][pb] + w0);
}

inline double gate_x(int T, bool concave) {
    return T > 1 ? (concave ? std::pow((double) (T - 1), 0.8) : (double) (T - 1)) : 0.0;
}

double Engine::Impl::DflashGate::c(int T) const {
    T = std::clamp(T, 1, kTmax);
    if (robust && sw > 0.0 && aff_a > 0.0) return aff_a + aff_b * gate_x(T, concave);
    if (cost_n[T] > 0) return cost[T];
    // an unseen row count: the first row's cost times the extra rows' measured slope (the prior: 0.6 of a row each)
    double c1 = cost_n[1] > 0 ? cost[1] : 0.0, slope = 0.6;
    for (int t = kTmax; t >= 2; --t)
        if (cost_n[t] > 0) {
            if (c1 <= 0.0) c1 = cost[t] / (1.0 + slope * (t - 1));
            slope = std::max(0.05, (cost[t] / c1 - 1.0) / (t - 1));
            break;
        }
    if (c1 <= 0.0) c1 = 1.0;   // nothing measured yet: relative units
    return c1 * (1.0 + slope * (T - 1));
}

double Engine::Impl::DflashGate::c_eff(int T) const {
    T = std::clamp(T, 1, kTmax);
    double total = c(T);
    if (miss_budget) {
        if (ssd_base_obs >= 2.0) total += ssd_base_ema;
        if (ssd_obs >= 2.0 && T > 1) total += ssd_per_row_ema * (double) (T - 1);
    }
    return total;
}

void Engine::Impl::DflashGate::observe_ssd(int T, double ssd_wait_ms, int total_ssd_reads, int draft_only_ssd_reads) {
    if (!miss_budget) return;
    ssd_wait_ms = std::max(0.0, ssd_wait_ms);
    if (T <= 1) {
        const double base_ms = std::clamp(ssd_wait_ms, 0.0, 40.0);
        ssd_base_ema = ssd_base_obs > 0.0 ? ssd_base_ema + 0.15 * (base_ms - ssd_base_ema) : base_ms;
        ssd_base_obs += 1.0;
        // Gentle cooldown on T=1 windows so a brief cold burst cannot permanently lock drafting at T=1.
        if (ssd_obs > 0.0) ssd_per_row_ema *= 0.92;
        return;
    }
    double base_ms = 0.0;
    double marginal_ms = 0.0;
    if (ssd_wait_ms > 0.0) {
        if (total_ssd_reads > 0 && draft_only_ssd_reads >= 0) {
            const double frac = std::clamp((double) draft_only_ssd_reads / (double) total_ssd_reads, 0.0, 1.0);
            base_ms = ssd_wait_ms * (1.0 - frac);
            marginal_ms = (ssd_wait_ms * frac) / (double) (T - 1);
        } else {
            base_ms = std::min(ssd_wait_ms, ssd_base_obs > 0.0 ? ssd_base_ema : (ssd_wait_ms / (double) T));
            marginal_ms = std::max(0.0, ssd_wait_ms - base_ms) / (double) (T - 1);
        }
    }
    base_ms = std::clamp(base_ms, 0.0, 40.0);
    marginal_ms = std::clamp(marginal_ms, 0.0, 25.0);
    ssd_base_ema = ssd_base_obs > 0.0 ? ssd_base_ema + 0.15 * (base_ms - ssd_base_ema) : base_ms;
    ssd_base_obs += 1.0;
    ssd_per_row_ema = ssd_obs > 0.0 ? ssd_per_row_ema + 0.15 * (marginal_ms - ssd_per_row_ema) : marginal_ms;
    ssd_obs += 1.0;
}

int Engine::Impl::DflashGate::choose(const float* p, int nmax, bool allow_explore) {
    // the long run's tokens per ms are what counts, not each window's: a window takes n* = argmax E(n) - lam cost(n), lam the
    // rate the rounds achieve (the renewal-reward optimum; maximising each window's own ratio cuts the confident windows short,
    // which measured 23.1 against a fixed gate's 25.5 T/s on prose)
    const double d = draft_n > 0 && cost_n[1] > 0 ? draft_ms : 0.0;   // the draft step after the window: paid whatever n is
    const double l = lam > 0.0 ? lam : 1.0 / (c_eff(1) + d);
    double E = 1.0, P = 1.0, best = E - l * (c_eff(1) + d);
    int bn = 0;
    for (int j = 0; j < nmax; ++j) {
        P *= q(j, p[j]);
        E += P;
        const double v = E - l * (c_eff(j + 2) + d);
        if (v > best) {
            best = v;
            bn = j + 1;
        }
    }
    // exploration: one window in eight verifies one draft more than the choice, so the cells the choice avoids (low
    // probabilities, deeper drafts) keep being measured - otherwise a cell's estimate could only ever be its prior
    if (allow_explore && ++windows % 8 == 0 && bn < nmax) {
        ++bn;
        ++explored;
    }
    hist[std::min(bn, kTmax - 1)]++;
    return bn;
}

void Engine::Impl::DflashGate::print() const {
    fprintf(stderr, "strata-x: DFlash window policy: verify ms by rows");
    for (int T = 1; T <= kTmax; ++T) fprintf(stderr, " %d:%.1f%s", T, c(T), cost_n[T] > 0 ? "" : "*");
    if (robust && sw > 0.0)
        fprintf(stderr, concave ? " (concave %.1f+%.1f*(T-1)^0.8)" : " (affine %.1f+%.1f*(T-1))", aff_a, aff_b);
    if (miss_budget && ssd_obs > 0.0) fprintf(stderr, " (+%.2f ms/draft SSD)", ssd_per_row_ema);
    fprintf(stderr, ", draft step %.2f ms, rate %.2f T/s; drafts chosen (n: windows)", draft_ms, lam * 1000.0);
    for (int n = 0; n < kTmax; ++n)
        if (hist[n]) fprintf(stderr, " %d:%lld", n, (long long) hist[n]);
    fprintf(stderr, " (%lld explored)\n", (long long) explored);
    for (int dc = 0; dc < kD; ++dc) {
        fprintf(stderr, "strata-x:   depth %d%s acceptance by draft probability:", dc + 1, dc == kD - 1 ? "+" : "");
        for (int b = 0; b < kP; ++b)
            if (all[dc][b] >= 0.5) fprintf(stderr, " [%d] %.2f (%.0f)", b, ok[dc][b] / all[dc][b], all[dc][b]);
        fprintf(stderr, "\n");
    }
}

void Engine::Impl::DflashGate::observe(const float* p, int nd, int accepted) {
    for (auto& row : ok)
        for (double& v : row) v *= 0.995;
    for (auto& row : all)
        for (double& v : row) v *= 0.995;
    for (int j = 0; j < nd && j <= accepted; ++j) {   // draft j was reached when the ones before it held
        const int dc = std::min(j, kD - 1), pb = pbin(p[j]);
        all[dc][pb] += 1.0;
        if (j < accepted) ok[dc][pb] += 1.0;
    }
}

void Engine::Impl::DflashGate::observe_rate(int tokens, double round_ms) {
    if (round_ms <= 0.0) return;
    if (ms_ema <= 0.0) {
        tok_ema = (double) tokens;
        ms_ema = round_ms;
    } else {
        tok_ema += 0.02 * ((double) tokens - tok_ema);
        ms_ema += 0.02 * (round_ms - ms_ema);
    }
    lam = tok_ema / ms_ema;   // a ratio of means (the long run's), not a mean of the rounds' ratios
}

void Engine::Impl::DflashGate::observe_cost(int T, double verify_ms, double step_ms) {
    T = std::clamp(T, 1, kTmax);
    if (robust) {
        verify_ms = std::max(5.0, verify_ms);
        const double x = gate_x(T, concave);
        const double pred = (sw >= 3.0 && aff_a > 0.0) ? (aff_a + aff_b * x) : 0.0;
        if (pred > 0.0) verify_ms = std::min(verify_ms, pred * 1.8);
        if (step_ms > 0.0 && draft_n >= 3.0) step_ms = std::min(step_ms, draft_ms * 2.0);
        // Online decayed affine / concave fit c(T) = a + b*x across all observed T: smooth, monotonic, immune to starved buckets
        constexpr double dec = 0.97;
        sw = sw * dec + 1.0;
        sx = sx * dec + x;
        sy = sy * dec + verify_ms;
        sxx = sxx * dec + x * x;
        sxy = sxy * dec + x * verify_ms;
        const double det = sw * sxx - sx * sx;
        if (sw >= 4.0 && det > 0.25) {
            double b = (sw * sxy - sx * sy) / det;
            double a = (sy - b * sx) / sw;
            a = std::max(10.0, a);
            const double b_lo = 0.15 * a, b_hi = 0.85 * a;
            if (b < b_lo || b > b_hi) {
                b = std::clamp(b, b_lo, b_hi);
                a = std::max(10.0, (sy - b * sx) / sw);
            }
            aff_a = a;
            aff_b = b;
        } else {
            aff_a = std::max(10.0, sy / (sw + 0.50 * sx));
            aff_b = 0.50 * aff_a;
        }
    }
    cost[T] = cost_n[T] > 0 ? cost[T] + 0.1 * (verify_ms - cost[T]) : verify_ms;
    cost_n[T] += 1.0;
    if (step_ms > 0.0) {
        draft_ms = draft_n > 0 ? draft_ms + 0.1 * (step_ms - draft_ms) : step_ms;
        draft_n += 1.0;
    }
}

/// The #879 guard's flag words (mapped, on the last stage's GPU), set up at the first window; false: the guard is off
/// (STRATA_NAN_GUARD=0, or no mapped memory - said once, the windows then run unchecked as before).
bool Engine::Impl::nan_guard_ready(Stage& g) {
    if (nf_on == 0) {
        const char* e = std::getenv("STRATA_NAN_GUARD");
        nf_on = e && e[0] == '0' ? -1 : 1;
        if (nf_on > 0) {
            const size_t bytes = (size_t) kTmax * kn::kNonfiniteBlocks * sizeof(uint32_t);
            void* hp_ = nullptr;
            void* dp_ = nullptr;
            if (cudaHostAlloc(&hp_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&dp_, hp_, 0) != cudaSuccess) {
                cudaGetLastError();
                if (hp_) cudaFreeHost(hp_);
                fprintf(stderr, "strata-x: the non-finite logits guard is off: no mapped memory for its flags\n");
                nf_on = -1;
            } else {
                nf_h = static_cast<uint32_t*>(hp_);
                nf_d = static_cast<uint32_t*>(dp_);
                std::memset(nf_h, 0, bytes);
            }
        }
    }
    (void) g;
    return nf_on > 0;
}

namespace {
/// STRATA_NAN_INJECT=n[,n...] (a test hook, as upstream's): the n-th window the guard checks (from 1) reports row 0.
bool nan_inject(int64_t window) {
    static const std::vector<int64_t> at = [] {
        std::vector<int64_t> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q;) {
                char* end = nullptr;
                const long long x = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (x > 0) v.push_back(x);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return std::find(at.begin(), at.end(), window) != at.end();
}
}  // namespace

bool Engine::Impl::sample_rows(const SamplingParams& sp, int64_t counter_pos, const int32_t* win, int T, const int32_t* hist,
                               int hist_n, int32_t* out, std::string& err, const int32_t* spec_q, int spec_nq) {
    Stage& g = last_stage();
    set_dev(g.dev);
    nf_row = -1;
    if (head_split_done) {
        head_split_done = false;
        if (cudaStreamSynchronize(g.s) != cudaSuccess) return fail(err, "sampling failed");
        const bool guard = nan_guard_ready(g);
        const int32_t* b0 = reinterpret_cast<const int32_t*>(hs_lo_h);
        const int32_t* b1 = b0 + 4 * kTmax;
        const int V = (int) hp.n_vocab;
        for (int t = 0; t < T; ++t) {
            const uint64_t u0 = ((uint64_t) (uint32_t) b0[4 * t + 1] << 32) | (uint32_t) b0[4 * t + 0];
            const uint64_t u1 = ((uint64_t) (uint32_t) b1[4 * t + 1] << 32) | (uint32_t) b1[4 * t + 0];
            double v0 = 0.0, v1 = 0.0;
            std::memcpy(&v0, &u0, sizeof(double));
            std::memcpy(&v1, &u1, sizeof(double));
            const int i0 = b0[4 * t + 2], i1 = b1[4 * t + 2];
            int pick = i0;
            if (v1 > v0 || (v1 == v0 && i1 < i0)) pick = i1;
            out[t] = (pick >= 0 && pick < V) ? pick : 0;
            if (guard && nf_row < 0 && (b0[4 * t + 3] != 0 || b1[4 * t + 3] != 0)) nf_row = t;
        }
        if (guard) {
            ++nf_windows;
            if (nf_row < 0 && nan_inject(nf_windows)) nf_row = 0;
        }
        return true;
    }
    const bool guard = nan_guard_ready(g);
    if (guard) kn::logits_nonfinite_rows(g.logits, T, (int) hp.n_vocab, nf_d, g.s);   // before the sampler reads the logits
    first_top_probe(g.logits, counter_pos);   // STRATA_X_FIRST_TOP (a parity probe; off by default)
    const bool greedy = sp.temperature <= 0.0f;
    const bool pen = penalized(sp);
    if (greedy && !pen) {
        argmax_w(g.logits, (int) hp.n_vocab, g.amax, T, g.s);
        cudaMemcpyAsync(h_amax, g.amax, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, g.s);
    } else {
        kn::SamplerParams p = chain_of(sp, samp_hist_cap, pen);
        p.counter = (uint64_t) counter_pos;
        const int* dh = nullptr;
        int hl = 0;
        if (p.penalty_last_n > 0) {
            hl = p.penalty_last_n;
            // row t follows the window's drafts 1..t: the tail (hist without its last token, win[0]) then win[0..t]
            kn::penalty_rows(hist, std::max(0, hist_n - 1), win, T, hl, h_hist);
            cudaMemcpyAsync(samp_hist, h_hist, (size_t) T * hl * sizeof(int32_t), cudaMemcpyHostToDevice, g.s);
            dh = samp_hist;
        }
        bool spec_judged = false;
        if (!greedy && spec_q != nullptr && spec_nq > 0 && T > 1 && g.spec_dtok_d && g.spec_q_verify_d) {
            const int nq = std::min(spec_nq, T - 1);
            if (cudaMemcpyAsync(g.spec_dtok_d, win + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, g.s) == cudaSuccess &&
                cudaMemcpyAsync(g.spec_q_verify_d, spec_q, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.s) == cudaSuccess)
                spec_judged = kn::sample_tokens_spec(g.logits, T, (int) hp.n_vocab, dh, hl, p, g.spec_dtok_d, g.spec_q_verify_d, nq,
                                                     samp_out, g.s);
        }
        if (!spec_judged) kn::sample_tokens(g.logits, T, (int) hp.n_vocab, dh, hl, p, samp_out, g.s);
        cudaMemcpyAsync(h_amax, samp_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, g.s);
    }
    if (cudaStreamSynchronize(g.s) != cudaSuccess) return fail(err, "sampling failed");
    for (int t = 0; t < T; ++t) out[t] = h_amax[t];
    if (guard) {
        ++nf_windows;
        for (int t = 0; t < T && nf_row < 0; ++t)
            for (int b = 0; b < kn::kNonfiniteBlocks; ++b)
                if (nf_h[(size_t) t * kn::kNonfiniteBlocks + b] != 0) {
                    nf_row = t;
                    break;
                }
        if (nf_row < 0 && nan_inject(nf_windows)) nf_row = 0;
    }
    return true;
}

bool Engine::Impl::spec_decode(SpecRun& r, std::string& err) {
    Stage& lg = last_stage();
    const SamplingParams& sp = *r.sp;
    int cap_w = spec_cap > 0 ? std::min(spec_cap, snap_T) : snap_T;
    if (sp.spec_window > 0) cap_w = std::min(cap_w, sp.spec_window);   // a request's own cap (1: no drafting)
    const bool use_mtp = mtp_on && cap_w >= 2 && !r.plain;
    const int spec = use_mtp ? cap_w : 1;                                  // the longest window
    const float min_p = sp.spec_min_p >= 0.0f ? sp.spec_min_p : opt.spec_min_p;
    // moex: DeepSeek-V4.1's DSpark verifies a draft only while the drafter's own confidence head holds (model.py
    // DSparkConfidenceHead; its logit through a sigmoid, as upstream's and Maya's --dspark-conf): each draft's at least
    // STRATA_DSV41_DSPARK_CONF, and the product of the confidences so far at least STRATA_DSV41_DSPARK_CUM (the cumulative
    // cut).  Unset: 0, off.  The trunk verifies every draft it is given, so the tokens are the same - only how many rows a
    // window verifies changes.  Beside the draft-probability floor (--spec-min-p), which still applies
    static const float dsp_conf_min = [] { const char* e = std::getenv("STRATA_DSV41_DSPARK_CONF"); return e && *e ? (float) std::atof(e) : 0.0f; }();
    static const float dsp_cum_min = [] { const char* e = std::getenv("STRATA_DSV41_DSPARK_CUM"); return e && *e ? (float) std::atof(e) : 0.0f; }();
    const float conf_min = sp.dspark_conf >= 0.0f ? sp.dspark_conf : dsp_conf_min;   // (a request's dspark_conf / dspark_cum keys)
    const float cum_min = sp.dspark_cum >= 0.0f ? sp.dspark_cum : dsp_cum_min;
    // (STRATA_DSV41_DSPARK_ROWS=-1 drafts what the window can verify: this request's cap, not only the engine's)
    req_cap = use_mtp ? cap_w : 0;
    struct ReqCapOff {
        int& c;
        ~ReqCapOff() { c = 0; }
    } req_cap_off{req_cap};
    // coupled draft sampling for this request (sampled, no penalties, the MTP drafter's own heads): the chain on the device
    // once, before any draft of the request; argmax drafts again after it
    static const bool cd_env = [] { const char* e = std::getenv("STRATA_SPEC_COUPLED"); return e && *e && std::strcmp(e, "0") != 0; }();
    static const bool cd_env_off = [] { const char* e = std::getenv("STRATA_SPEC_COUPLED"); return e && std::strcmp(e, "0") == 0; }();
    lg.cd_on = false;
    static const bool spec_opt_env = [] {
        const char* e = ssd_policy::ssd_env("SPEC_OPT");
        return e && e[0] == '1';
    }();
    static const bool spec_filter_env = [] {
        const char* e = ssd_policy::ssd_env("SPEC_FILTER");
        return e && e[0] == '1';
    }();
    static const bool suffix_pool_on = [] {
        const char* e = std::getenv("STRATA_X_SUFFIX_POOL");
        return (e && e[0] == '1') || ssd_policy::ssd_env_flag("SUFFIX_POOL", false);
    }();
    static const bool lookup_chain_on = [] {
        const char* e = std::getenv("STRATA_X_LOOKUP_CHAIN");
        return (e && e[0] == '1') || ssd_policy::ssd_env_flag("LOOKUP_CHAIN", false);
    }();
    static const bool miss_budget_env = ssd_policy::ssd_env_flag("MISS_BUDGET", false);
    static const bool spec_pipe_env = [] {
        const char* e = std::getenv("STRATA_X_SPEC_PIPE");
        return (e && e[0] == '1') || ssd_policy::ssd_env_flag("SPEC_PIPE", false);
    }();
    const bool spec_opt = (hp.v41 || hp.arch == Arch::ernie || rio != nullptr) && spec_opt_env;
    const bool spec_filter = (hp.v41 || rio != nullptr) && spec_filter_env;
    const bool miss_budget = rio != nullptr && miss_budget_env;
    static const bool dsp_gate_conf = [] {
        const char* e = std::getenv("STRATA_DSV41_DSPARK_GATE_CONF");
        return e && e[0] == '1';
    }();
    static const bool gate_concave_env = ssd_policy::ssd_env_flag("GATE_CONCAVE", false);
    static const bool mtp_cost_gate_env = [] {
        const char* e = std::getenv("STRATA_X_MTP_COST_GATE");
        return e && e[0] == '1';
    }();
    static const bool mtp_overlap_env = [] {
        const char* e = std::getenv("STRATA_X_MTP_OVERLAP");
        return e && e[0] == '1';
    }();
    static const bool dsp_rows_dyn = [] {
        const char* e = std::getenv("STRATA_DSV41_DSPARK_ROWS_DYN");
        return e && e[0] == '1';
    }();
    static const bool sfx_override_env = [] {
        const char* e = std::getenv("STRATA_X_SFX_OVERRIDE");
        return e && e[0] == '1';
    }();
    if (spec_opt) dgate.robust = true;
    if (gate_concave_env) {
        dgate.concave = true;
        static bool told = false;
        if (!spec_opt && !told) {
            told = true;
            fprintf(stderr, "strata-x: STRATA_SSD_GATE_CONCAVE=1 shapes the spec gate's robust cost model only "
                            "(STRATA_DSV41_SPEC_OPT=1): no effect here\n");
        }
    }
    if (miss_budget) dgate.miss_budget = true;
    // PROBABILISTIC DRAFT ACCEPTANCE (opt-in STRATA_SPEC_PROB=1, core/spec_prob.hpp - mainline Strata's switch, the same name
    // here as STRATA_SPEC_COUPLED's): drafter samples from q and exports q's sparse list; verifier runs exact rejection
    // sampling (including exact full-vocab when top_k==0, min_p==0, top_p>=1).  Each drafting round has a number of its own
    // in the drafter's cells (Stage::draft_cell), so a position drafted again after a reject draws afresh: the discarded
    // draft's value, which can have reached the gate's running costs, says nothing of the new one's
    lg.spec_prob_on = false;
    lg.spec_round = 0;   // (SPEC_PROB: the rounds counted per request - a seed's text repeats as before)
    const bool sp_env = strata::core::spec_prob_env();
    const float sp_min_t = strata::core::spec_min_temp();
    const bool full_nuc = sp.top_k <= 0 && sp.min_p <= 0.0f && sp.top_p < 1.0f;
    if (sp_env && use_mtp && (!dfl && !dfy && !ik_dsp) && lg.cd_params && lg.spec_q_h && lg.spec_q_d &&
        sp.temperature > 0.0f && sp.temperature >= sp_min_t && !full_nuc && (!dsp || lg.dsp_cell_d != nullptr)) {
        // Proposal q never needs target penalties; the verifier applies exact target penalties to p.
        const kn::SamplerParams cp = chain_of(sp, samp_hist_cap, false);
        set_dev(lg.dev);
        lg.spec_prob_on = cudaMemcpyAsync(lg.cd_params, &cp, sizeof cp, cudaMemcpyHostToDevice, lg.s) == cudaSuccess &&
                          cudaStreamSynchronize(lg.s) == cudaSuccess;
    }
    struct SpecProbOff {
        Stage& g;
        ~SpecProbOff() { g.spec_prob_on = false; }
    } sp_off{lg};
    // moex: DFly2's (and opt-in V4.1 / ERNIE-5.5 DSpark's) drafts are coupled by default (STRATA_SPEC_COUPLED=0 keeps argmax;
    // preserves target sampling distribution when route bias is off; with route bias a multi-row window shares one penalty table)
    const bool dsp_v41_opt = dsp && (dsp->v41 || dsp->ernie) && spec_opt;
    const bool cd_want = sp.spec_coupled >= 0 ? sp.spec_coupled != 0 : (opt.coupled_draft || cd_env || ((dfy || ik_dsp || dsp_v41_opt) && !cd_env_off));
    if (!lg.spec_prob_on && use_mtp && (!dsp || dsp_v41_opt || dsp->ernie) && lg.cd_params && cd_want && sp.temperature > 0.0f && !penalized(sp)) {
        const kn::SamplerParams cp = chain_of(sp, samp_hist_cap, false);
        set_dev(lg.dev);
        lg.cd_on = cudaMemcpyAsync(lg.cd_params, &cp, sizeof cp, cudaMemcpyHostToDevice, lg.s) == cudaSuccess &&
                   cudaStreamSynchronize(lg.s) == cudaSuccess;
    }
    struct CdOff {
        Stage& g;
        ~CdOff() { g.cd_on = false; }
    } cd_off{lg};
    // Strata's prompt lookup (EngineOptions::suffix_draft): the request's context into the suffix drafter, then every token
    // emitted; per window the policy may take the lookup's continuation instead of the MTP's drafts (generate.cpp's serial
    // loop: only where the MTP's own first draft agrees, never the request's first window)
    const bool dsp_v41_lk = dsp && (dsp->v41 || dsp->ernie) && std::getenv("STRATA_DSV41_DSPARK_LOOKUP") && std::getenv("STRATA_DSV41_DSPARK_LOOKUP")[0] == '1';
    const bool lk_on = lookup_S >= 2 && sfx && policy && !r.plain && (!dsp || dsp_v41_lk);
    // DFlash/DFly2/Inkling 2 DSpark/opt-in V4.1 & ERNIE DSpark/opt-in MTP window: the cost-aware choice or spec-min-p
    const bool mtp_cg = mtp_cost_gate_env && !dsp && !dfl && !dfy && !ik_dsp && use_mtp;
    const int req_pol = sp.spec_policy >= 0 ? sp.spec_policy : (mtp_cg ? 1 : opt.spec_policy);
    const bool cost_gate = (dfl || dfy || ik_dsp || dsp_v41_opt || (dsp && dsp->ernie) || mtp_cg) && use_mtp && req_pol == 1;
    cost_gate_active = cost_gate;
    struct CostGateOff {
        bool& f;
        ~CostGateOff() { f = false; }
    } cost_gate_off{cost_gate_active};
    int32_t lk_buf[kTmax] = {0}, chain_buf[kTmax] = {0};
    if (lk_on) {
        if (suffix_pool_on) {
            if (r.ctx && r.ctx_n > 0) sfx->sync_context(r.ctx, (size_t) r.ctx_n);
            else sfx->sync_context(&r.x, 1);
        } else {
            sfx->reset();
            if (r.ctx && r.ctx_n > 0) sfx->append(r.ctx, (size_t) r.ctx_n);
            else sfx->append(r.x);
        }
    }
    int64_t pos = r.pos;
    int32_t x = r.x;
    bool have_draft = false;                                               // d_tok[0] is the draft for the token after x
    int32_t d_tok[kTmax] = {0}, win[kTmax] = {0}, y[kTmax] = {0};
    float d_prob[kTmax] = {0}, gate_p[kTmax] = {0};
    int32_t spec_q_buf[kTmax * strata::core::kSpecQStride];
    int spec_nq_have = 0;
    double last_mtp_ms = 0.0;
    double acc_ema = 2.0;
    while (r.produced < r.max_new) {
        if (r.stop && r.stop()) {
            r.cancelled = true;
            break;
        }
        // 1. the window: x, then the drafts that pass the gate (the chain steps run only as far as the gate lets them)
        const auto t_round = clk::now();                                   // the policy's round: verify + commit + draft
        const int room = r.max_new - (int) r.produced;                     // a window of T rows emits at most T tokens
        int nd = 0;
        static const float slow_conf = [] {
            const char* e = std::getenv("STRATA_DSV41_SPEC_SLOW_CONF");
            return e && *e ? std::max(0.0f, (float) std::atof(e)) : 0.0f;
        }();
        static const float slow_cum = [] {
            const char* e = std::getenv("STRATA_DSV41_SPEC_SLOW_CUM");
            return e && *e ? std::max(0.0f, (float) std::atof(e)) : 0.0f;
        }();
        const bool drive_slow = (dsp_v41_opt || (ik_dsp && spec_opt)) && dsv41::DriveGuard::get() && dsv41::DriveGuard::get()->engaged();
        const float eff_conf = (drive_slow && slow_conf > 0.0f) ? std::max(conf_min, slow_conf) : conf_min;
        const float eff_cum = (drive_slow && slow_cum > 0.0f) ? std::max(cum_min, slow_cum) : cum_min;
        const bool eff_cut = dsp && dsp->has_conf && (eff_conf > 0.0f || eff_cum > 0.0f);
        if (use_mtp && have_draft) {
            int cap = std::max(0, std::min({spec - 1, room - 1,
                                            hp.arch == Arch::glm5 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5 || dmtp
                                                ? kTmax : lg.mtp_heads()}));
            if (dfy) cap = std::min(cap, lg.dfy_n);
            if (dsp) cap = std::min(cap, lg.dsp_n);
            if (dfl || ik_dsp) cap = std::min(cap, lg.df_n);
            const auto td = clk::now();
            if (cost_gate) {   // DFlash / DFly2 / opt-in V4.1 DSpark / opt-in MTP: expected tokens per ms decide (request spec_min_p / conf_min: floors)
                int avail = 0;
                float cum = 1.0f;
                double P_cum = 1.0;
                const bool next_explore = ((dgate.windows + 1) % 8 == 0);
                // SPEC_PROB (exact rejection sampling): whether a draft is verified may depend on the drafts before it, never
                // on its own value.  So under it the probability floor ends the window after a draft below it (the draft
                // kept), and how many to verify is decided draft by draft from the earlier ones - the renewal-reward rule
                // with the next draft taken as sure - instead of over the whole block (choose).  The confidence cut stays:
                // a draft's confidence is computed before it is drawn (dspark_conf_gather: from the token before it)
                const bool sp_exact = lg.spec_prob_on;
                const bool sp_explore = next_explore && !(spec_filter && drive_slow);
                while (avail < cap) {
                    if (sp_exact) {
                        if (avail > 0 && sp.spec_min_p >= 0.0f && d_prob[avail - 1] < sp.spec_min_p) break;
                        if (dgate.lam > 0.0 && !sp_explore) {
                            double mc = std::max(0.0, dgate.c_eff(avail + 2) - dgate.c_eff(avail + 1));
                            if (avail > 0 && !dsp && dgate.chain_step_n > 0) mc += dgate.chain_step_ms;   // (an MTP draft: a chain step too)
                            if (P_cum < dgate.lam * mc) break;
                        }
                    }
                    if (avail > 0) {
                        // Sequential MTP drafter (e.g. Mistral 5): skip launching an extra GPU chain step when even q=1
                        // cannot beat stopping at `avail` under the current renewal-reward threshold (the cost: the step's
                        // own and the extra verify row's)
                        if (!sp_exact && mtp_cg && dgate.lam > 0.0 && !next_explore) {
                            const double mc = std::max(0.0, dgate.c_eff(avail + 2) - dgate.c_eff(avail + 1)) +
                                              (dgate.chain_step_n > 0 ? dgate.chain_step_ms : 0.0);
                            if (P_cum < dgate.lam * mc) break;
                        }
                        const bool time_step = (mtp_cg || sp_exact) && !dsp;
                        const auto ts = time_step ? clk::now() : clk::time_point{};
                        if (!lg.mtp_chain_step(avail, d_tok, pos, d_tok[avail], d_prob[avail], err)) return false;
                        if (time_step) dgate.observe_chain_step(ms_since(ts));
                        if (lg.spec_prob_on && !dsp) {
                            std::memcpy(spec_q_buf + (size_t) avail * strata::core::kSpecQStride, lg.spec_q_h,
                                        strata::core::kSpecQStride * sizeof(int32_t));
                            spec_nq_have = std::max(spec_nq_have, avail + 1);
                        }
                    }
                    if (!sp_exact && sp.spec_min_p >= 0.0f && d_prob[avail] < sp.spec_min_p) break;
                    if (eff_cut && avail < lg.dsp_n) {
                        const float c = 1.0f / (1.0f + std::exp(-lg.dsp_conf[avail]));
                        if (c < eff_conf || (cum *= c) < eff_cum) break;
                    }
                    gate_p[avail] = (dsp_v41_opt && dsp_gate_conf && avail < lg.dsp_n)
                                        ? 1.0f / (1.0f + std::exp(-lg.dsp_conf[avail]))
                                        : d_prob[avail];
                    P_cum *= dgate.q(avail, gate_p[avail]);
                    ++avail;
                }
                if (sp_exact) {   // (choose's bookkeeping: its count of windows paces the exploration)
                    nd = avail;
                    if (!(spec_filter && drive_slow)) {
                        ++dgate.windows;
                        if (sp_explore) ++dgate.explored;
                    }
                    dgate.hist[std::min(nd, kTmax - 1)]++;
                } else {
                    nd = dgate.choose(gate_p, avail, !(spec_filter && drive_slow));
                }
            } else {
                float cum = 1.0f;
                double P_cum = 1.0;
                const bool sp_exact = lg.spec_prob_on;   // (SPEC_PROB: as in the cost gate's loop - the floor stops after a draft)
                while (nd < cap) {
                    if (!sp_exact && d_prob[nd] < min_p) break;
                    float gp = d_prob[nd];
                    if (eff_cut && nd < lg.dsp_n) {   // (the block's confidences came with its drafts: dspark_draft)
                        const float c = 1.0f / (1.0f + std::exp(-lg.dsp_conf[nd]));
                        if (c < eff_conf || (cum *= c) < eff_cum) break;
                        gp = c;
                    }
                    gate_p[nd] = gp;
                    if (miss_budget && (dsp || ik_dsp) && dgate.ssd_obs >= 4.0 && dgate.lam > 0.0 && dgate.ssd_per_row_ema > 0.25) {
                        if (sp_exact) {   // (the drafts before this one decide)
                            if (P_cum < dgate.lam * (dgate.c_eff(nd + 2) - dgate.c_eff(nd + 1))) break;
                            P_cum *= dgate.q(nd, gp);
                        } else {
                            P_cum *= dgate.q(nd, gp);
                            const double mc = dgate.c_eff(nd + 2) - dgate.c_eff(nd + 1);
                            if (P_cum < dgate.lam * mc) break;
                        }
                    }
                    ++nd;
                    if (sp_exact && d_prob[nd - 1] < min_p) break;
                    if (nd < cap) {
                        if (!lg.mtp_chain_step(nd, d_tok, pos, d_tok[nd], d_prob[nd], err)) return false;
                        if (lg.spec_prob_on && !dsp) {
                            std::memcpy(spec_q_buf + (size_t) nd * strata::core::kSpecQStride, lg.spec_q_h,
                                        strata::core::kSpecQStride * sizeof(int32_t));
                            spec_nq_have = std::max(spec_nq_have, nd + 1);
                        }
                    }
                }
            }
            const double chain_ms = ms_since(td);
            r.draft_ms += chain_ms;
            if (mtp_cg) last_mtp_ms += chain_ms;
        }
        int T = nd + 1;
        // prompt lookup: a repeat of earlier context whose continuation starts with the MTP's first draft (any, without MTP)
        bool from_sfx = false;
        int sfx_match = 0;
        // (SPEC_PROB: none - the override is chosen by looking at the MTP's first draft, a choice its value would steer;
        // the lookup's chain after the drafts below stays: its rows follow the drafts they extend)
        if (lk_on && !lg.spec_prob_on && r.windows > 0 && room >= 2) {
            const int k = sfx->propose(std::min(lookup_S, room) - 1, lk_buf);
            sfx_match = sfx->last_match();
            const bool allow_override = use_mtp && have_draft &&
                                        ((suffix_pool_on && k >= 2 && sfx_match >= 10 && d_prob[0] < 0.45f) ||
                                         (sfx_override_env && k >= 3 && sfx_match >= 16 && d_prob[0] < 0.70f));
            if (k > 0 && (!use_mtp || !have_draft || lk_buf[0] == d_tok[0] || allow_override)) {
                const strata::spec::DraftPolicy::Pick pk = policy->choose(T, k, sfx_match);
                if (pk.lookup && pk.t >= 2) {
                    T = std::min(pk.t, k + 1);
                    from_sfx = true;
                }
            }
        }
        // Opt-in STRATA_SSD_LOOKUP_CHAIN=1 / STRATA_X_LOOKUP_CHAIN=1: append suffix continuation after confident MTP/DSpark drafts
        const int T_mtp = T;
        const int nd_mtp = T - 1;
        int chain_k = 0, chain_match = 0;
        if (lookup_chain_on && lk_on && use_mtp && have_draft && !from_sfx && r.windows > 0 && nd_mtp > 0) {
            int max_t_chain = std::min({hp.arch == Arch::glm5 ? snap_T : std::max(snap_T, lookup_S), lookup_S, room, kTmax});
            if (sp.spec_window > 0) max_t_chain = std::min(max_t_chain, sp.spec_window);
            const int max_extra = max_t_chain - T;
            if (max_extra > 0) {
                double p_all = 1.0;
                for (int j = 0; j < nd_mtp; ++j)
                    p_all *= cost_gate ? dgate.q(j, gate_p[j]) : (double) std::clamp(d_prob[j], 0.0f, 1.0f);
                const int k_avail = sfx->propose_after(d_tok, nd_mtp, max_extra, chain_buf);
                chain_match = sfx->last_match();
                if (k_avail > 0) chain_k = policy->chain(T, p_all, k_avail, chain_match);
                // Under MISS_BUDGET, gate each appended suffix row against renewal-reward SSD cost so LOOKUP_CHAIN
                // does not push verify length past the NVMe-miss budget during cold-expert stretches.
                if (chain_k > 0 && miss_budget && dgate.lam > 0.0 && dgate.ssd_obs >= 4.0) {
                    const double cr = policy->chain_rate(chain_match);
                    double pc = p_all;
                    int kept = 0;
                    for (int j = 0; j < chain_k; ++j) {
                        pc *= cr;
                        const double mc = std::max(0.0, dgate.c_eff(T + j + 1) - dgate.c_eff(T + j));
                        if (pc < dgate.lam * mc) break;
                        ++kept;
                    }
                    chain_k = kept;
                }
                if (chain_k > 0) T += chain_k;
            }
        }
        // a measurement (Engine::set_stand_in, --decode-runs fN): the window filled to N rows with the context's last tokens
        // as drafts - rejected as a rule, so each window emits one token and the run's speed is the verify cost of N rows
        if (stand_in >= 2 && !use_mtp && !from_sfx && room >= 2) {
            T = std::min({stand_in, room, kTmax});
            const std::vector<int32_t>& hs = *r.hist;
            for (int j = 0; j < T - 1; ++j) {
                const int64_t at = (int64_t) hs.size() - (T - 1) + j;
                lk_buf[j] = at >= 0 ? hs[(size_t) at] : x;
            }
            from_sfx = true;
        }
        nd = T - 1;
        win[0] = x;
        for (int j = 0; j < nd; ++j) win[1 + j] = from_sfx ? lk_buf[j] : (j < nd_mtp ? d_tok[j] : chain_buf[j - nd_mtp]);
        // keep: the KDA snapshots a rollback needs (GLM-5.3 only; MiMo / DeepSeek-V4 rewrite rejected rows in place)
        const double ssd0 = (spec_opt || miss_budget) ? ssd_st.ms_ssd_wait : 0.0;
        const int64_t ssd_reads0 = miss_budget ? ssd_st.cpu_ssd : 0;
        const auto tv = clk::now();
        const bool keep_win = T > 1 && (hp.arch == Arch::glm5 || hp.arch == Arch::inkling2 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5);
        const bool try_pipe = spec_pipe_env && !lg.spec_prob_on && spec_pipe_eligible(T, pos, keep_win) &&
                              spec_pipe_prepare(*stages[0], *stages[1], keep_win, err);
        const bool want_filter_tier = spec_filter && T > 1;
        const bool want_filter_ssd = spec_filter && T > 1 && rio && strong_prob_pct() > 0;
        spec_picks.clear();
        spec_ssd_new.clear();
        spec_filter_tier = want_filter_tier;
        spec_filter_ssd = want_filter_ssd;
        struct SpecFilterGuard {
            Engine::Impl& m;
            bool need_upkeep = false;
            ~SpecFilterGuard() {
                if (m.spec_filter_tier || m.spec_filter_ssd) {
                    std::string ignore;
                    m.finish_spec_window(0, need_upkeep, ignore);
                }
            }
        } sf_guard{*this, false};
        PipeResult pipe_res{};
        bool used_pipe = false;
        int a = 0;
        if (try_pipe) {
            if (!spec_pipe_verify(sp, win, T, pos, keep_win, *r.hist, *r.eos, r.produced, r.max_new, y, pipe_res, err))
                return false;
            used_pipe = true;
            sf_guard.need_upkeep = true;
            ++r.windows;
            r.offered += nd;
            if (pipe_res.nonfinite) {
                fprintf(stderr, "strata-x: non-finite logits at position %lld (window row %d of %d, #879): the window's tokens are "
                                "dropped and the cached state too; the next request reads its prompt from token 0\n",
                        (long long) (pos + nf_row), nf_row, T);
                r.nonfinite = true;
                break;
            }
            a = pipe_res.accepted;
        } else {
            const int32_t* pass_q = (lg.spec_prob_on && !from_sfx && nd_mtp > 0 && spec_nq_have > 0 && T > 1) ? spec_q_buf : nullptr;
            const int pass_nq = pass_q ? std::min(nd_mtp, spec_nq_have) : -1;
            // moex, opt-in (Impl::head_split_fast): with the head over both GPUs, each draws its own rows' winner where the
            // sampling allows it.  Not where something reads or changes the joined logits: a recorder, the first-token probe,
            // SPEC_PROB's acceptance (pass_q), penalties, ERNIE's MultiMax, a softcap
            static const bool hs_fast_env = ssd_policy::ssd_env_flag("HEAD_SPLIT_FAST", false);
            struct HsFastGuard {   // (a window that failed before its rows were sampled leaves neither set)
                Engine::Impl& m;
                ~HsFastGuard() { m.head_split_fast = m.head_split_done = false; }
            } hs_fast_guard{*this};
            head_split_done = false;
            if (hs_fast_env && head_lo > 0 && !rec && !first_top_wants() && hp.arch != Arch::ernie &&
                hp.final_logit_softcap <= 0.0f && hs_lo_h && hs_lo_d && !pass_q && !penalized(sp)) {
                kn::SamplerParams p_hs = chain_of(sp, samp_hist_cap, false);
                p_hs.counter = (uint64_t) pos;
                p_hs.greedy = sp.temperature <= 0.0f;
                if (kn::shard_best_ok(p_hs)) {
                    head_split_p = p_hs;
                    head_split_fast = true;
                }
            }
            if (!run_window(win, T, pos, keep_win, err, want_filter_tier))
                return false;
            head_split_fast = false;
            sf_guard.need_upkeep = want_filter_tier;
            ++r.windows;
            r.offered += nd;
            // 2. the trunk's own token after every row
            if (!sample_rows(sp, pos, win, T, r.hist->data(), (int) r.hist->size(), y, err, pass_q, pass_nq)) return false;
            if (nf_row >= 0) {   // #879: none of this window's tokens; run_request ends the request and forgets every state
                fprintf(stderr, "strata-x: non-finite logits at position %lld (window row %d of %d, #879): the window's tokens are "
                                "dropped and the cached state too; the next request reads its prompt from token 0\n",
                        (long long) (pos + nf_row), nf_row, T);
                r.nonfinite = true;
                break;
            }
            while (a < T - 1 && y[a] == win[a + 1]) ++a;
        }
        // moex (STRATA_DSV41_DSPARK_OVERLAP=0: off): the DSpark drafter's step launched here, so its head and Markov chain run on
        // the GPU while the host does the window's upkeep and hands out its tokens; the finish below waits for them.  The step's
        // blocks, whose experts the CPU pool computes, are done when the launch returns
        const double drafted_ms = dsp ? lg.dsp_last_ms : 0.0;   // (what this window's drafts took: the launch below may overwrite it)
        struct PreOrder {   // (order_before_draft's word is for this round's upkeep alone)
            bool& f;
            ~PreOrder() { f = false; }
        } pre_order{upkeep_pre_ordered};
        bool dsp_injected = false;
        bool dsp_ov_launched = false;
        double inj_ms = 0.0;
        double dsp_ov_launch_ms = 0.0;
        if (use_mtp && dsp) {
            const auto td_inj = clk::now();
            if (!lg.dspark_inject(a + 1, pos, err, true)) return false;
            inj_ms = ms_since(td_inj);
            r.draft_ms += inj_ms;
            dsp_injected = true;
            bool maybe_stop = (r.produced + a + 1 >= r.max_new);
            for (int i = 0; i <= a && !maybe_stop; ++i) {
                const int32_t tok_i = i < a ? win[i + 1] : y[a];
                if (std::find(r.eos->begin(), r.eos->end(), tok_i) != r.eos->end()) maybe_stop = true;
            }
            if (!maybe_stop) {
                // the next window's first token is known: its rows of the first engram layer asked for now, into the row cache,
                // where that window's own fetch finds them
                if (!used_pipe && eg && eg_help && eg->cache.on() && !stages.empty() && stages[0]->eg_win_h &&
                    pos + a + 1 < (int64_t) eg->ids.size()) {
                    const int32_t anc_tok = y[a];
                    eg_note(&anc_tok, pos + a + 1, 1);
                    eg_help_post(pos + a + 1, 1, stages[0]->eg_win_h, kTmax, 0, /*phase1_only=*/true);
                }
                static const bool dsp_ov_env = [] {
                    const char* e = std::getenv("STRATA_DSV41_DSPARK_OVERLAP");
                    return !(e && e[0] == '0');
                }();
                if (dsp_ov_env && !used_pipe) {
                    const auto td_ov = clk::now();
                    static const int rows_env = std::getenv("STRATA_DSV41_DSPARK_ROWS") ? std::atoi(std::getenv("STRATA_DSV41_DSPARK_ROWS")) : 0;
                    int nd_dsp = (int) dsp->block;
                    const double next_acc = (dsp_rows_dyn && !from_sfx && nd > 0) ? (acc_ema + 0.15 * ((double) a - acc_ema)) : acc_ema;
                    if (rows_env > 0) nd_dsp = std::min(nd_dsp, rows_env);
                    else if (rows_env < 0 && spec_cap > 1)
                        nd_dsp = std::min(nd_dsp, (req_cap > 1 ? std::min(req_cap, spec_cap) : spec_cap) - 1);
                    else if (dsp_rows_dyn) {
                        int want = std::clamp((int) std::ceil(next_acc) + 1, 2, (int) dsp->block);
                        if (drive_slow) want = std::min(want, 2);
                        if (spec_cap > 1) want = std::min(want, (req_cap > 1 ? std::min(req_cap, spec_cap) : spec_cap) - 1);
                        const int rows_cap = req_cap > 1 ? std::min((int) dsp->block, req_cap - 1) : (int) dsp->block;
                        nd_dsp = std::min(nd_dsp, std::clamp(want, std::min(2, rows_cap), rows_cap));
                    }
                    if (lg.spec_prob_on) ++lg.spec_round;
                    order_before_draft();
                    if (!lg.dspark_draft(y[a], pos + a + 1, nd_dsp, err, eff_conf, eff_cum, /*async_tail=*/true)) return false;
                    dsp_ov_launch_ms = ms_since(td_ov);
                    r.draft_ms += dsp_ov_launch_ms;
                    dsp_ov_launched = true;
                }
            }
        }
        struct DspAsyncGuard {
            Stage& g;
            bool& active;
            ~DspAsyncGuard() {
                if (active) {
                    std::string ie;
                    g.dspark_draft_finish(ie);
                    active = false;
                }
            }
        } dsp_async_guard{lg, dsp_ov_launched};
        // Opt-in STRATA_X_MTP_OVERLAP=1: overlap resident MTP catch-up (e.g. Mistral 5 on GPU 1) behind CPU upkeep,
        // suffix append, token emission, and recurrent rollback.  (A window whose upkeep checks freshly filled slots -
        // verify_slots, on the compute streams - waits for this GPU's share of it: the same results, no overlap.)
        bool mtp_launched = false;
        double mtp_ov_launch_ms = 0.0;
        clk::time_point t_mtp_ov0{};
        const bool mtp_ov_ok = lg.mtp_resident ||
                               (hp.arch == Arch::mistral5 && n_load - hp.n_layer == 1 && !rec && hp.is_moe(hp.n_layer) &&
                                !lg.L[(size_t) hp.n_layer].m5_sc_norm);
        if (use_mtp && !dsp && !dfl && !dfy && !ik_dsp && mtp_overlap_env && mtp_ov_ok && !used_pipe) {
            bool maybe_stop = (r.produced + a + 1 >= r.max_new);
            int32_t nt_pre[kTmax];
            for (int i = 0; i <= a; ++i) {
                nt_pre[i] = i < a ? win[i + 1] : y[a];
                if (!maybe_stop && std::find(r.eos->begin(), r.eos->end(), nt_pre[i]) != r.eos->end()) maybe_stop = true;
            }
            if (!maybe_stop) {
                t_mtp_ov0 = clk::now();
                if (lg.spec_prob_on) ++lg.spec_round;
                if (!lg.mtp_catchup_launch(a + 1, nt_pre, lg.mtp_hsrc(), pos, err)) return false;
                mtp_ov_launch_ms = ms_since(t_mtp_ov0);
                mtp_launched = true;
            }
        }
        struct MtpOverlapGuard {
            Stage& g;
            bool& active;
            ~MtpOverlapGuard() {
                if (active) {
                    int32_t it = 0;
                    float ip = 0.0f;
                    std::string ie;
                    g.mtp_catchup_finish(it, ip, ie);
                    active = false;
                }
            }
        } mtp_ov_guard{lg, mtp_launched};
        int draft_only_ssd = -1;
        if (miss_budget && want_filter_ssd && !spec_ssd_new.empty()) {
            const ssd_policy::SpecAcceptedKeys row0_keys = ssd_policy::spec_accepted_keys(spec_picks, 1);
            draft_only_ssd = 0;
            for (const SpecSsdMark& sm : spec_ssd_new)
                if (!std::binary_search(row0_keys.any.begin(), row0_keys.any.end(), sm.key)) ++draft_only_ssd;
        }
        sf_guard.need_upkeep = false;
        if ((want_filter_tier || want_filter_ssd || used_pipe) &&
            !finish_spec_window(a + 1, want_filter_tier || used_pipe, err))
            return false;
        r.accepted += a;
        // moex (opt-in STRATA_DSV41_SPEC_SLOW_SKIP=1): a window run while the drive guard holds the drive at its slow mode's
        // level is left out of the gate's cost and rate model and the lookahead policy's (its times are the drive's, not the
        // window's)
        static const bool slow_skip = [] {
            const char* e = std::getenv("STRATA_DSV41_SPEC_SLOW_SKIP");
            return e && e[0] == '1';
        }();
        const bool slow_now = slow_skip && (spec_filter || miss_budget) &&
                              (drive_slow || (dsv41::DriveGuard::get() && dsv41::DriveGuard::get()->engaged()));
        if ((dfl || dfy || ik_dsp || dsp_v41_opt || (dsp && dsp->ernie) || (miss_budget && dsp) || mtp_cg) && use_mtp) {   // DFlash/DFly2/Inkling 2 DSpark/V4.1 & ERNIE DSpark/opt-in MTP window policy
            if (!slow_now) {
                const double raw_vms = std::max(0.0, ms_since(tv) - inj_ms - dsp_ov_launch_ms - mtp_ov_launch_ms);
                const double ssd_wait_ms = std::max(0.0, ssd_st.ms_ssd_wait - ssd0);
                double vms = raw_vms;
                if (spec_opt || miss_budget) vms = std::max(5.0, raw_vms - ssd_wait_ms);
                const double sms = have_draft ? ((dfl || ik_dsp) ? lg.df_last_ms : dfy ? lg.dfy_last_ms : mtp_cg ? last_mtp_ms : drafted_ms) : 0.0;
                dgate.observe_cost(T, vms, sms);
                if (miss_budget) {
                    const int total_ssd = (int) std::max<int64_t>(0, ssd_st.cpu_ssd - ssd_reads0);
                    dgate.observe_ssd(T, ssd_wait_ms, total_ssd, draft_only_ssd);
                }
                if (!spec_opt || !from_sfx) {
                    const double rate_ms = miss_budget ? (vms + std::min(ssd_wait_ms, 25.0 * (double) T) + sms) : (vms + sms);
                    dgate.observe_rate(a + 1, rate_ms);
                }
            }
            if (have_draft && !from_sfx)
                dgate.observe((cost_gate || miss_budget) ? gate_p : d_prob, nd_mtp, std::min(a, nd_mtp));
        }
        if (dsp_rows_dyn && !from_sfx && nd > 0) acc_ema += 0.15 * ((double) a - acc_ema);
        if (from_sfx) {
            ++r.lookup_windows;
            r.lookup_accepted += a;
        } else if (chain_k > 0) {
            ++r.lookup_windows;
            if (a > nd_mtp) r.lookup_accepted += a - nd_mtp;
        }
        for (int j = 0; j < nd; ++j) {
            r.offered_at[j]++;
            r.accepted_at[j] += j < a ? 1 : 0;
        }
        // 3. emit win[1..a] and y[a]; a stop (an EOS id, the limit, a cancel) keeps only the rows before the stopping token
        int kept = a + 1;
        bool stopped = false;
        int32_t emitted[kTmax];
        for (int i = 0; i <= a; ++i) {
            const int32_t e = i < a ? win[i + 1] : y[a];
            emitted[i] = e;
            if (lk_on) sfx->append(e);
            r.hist->push_back(e);
            if ((int) r.hist->size() > samp_hist_cap)
                r.hist->erase(r.hist->begin(), r.hist->begin() + (std::ptrdiff_t) (r.hist->size() - samp_hist_cap));
            ++r.produced;
            const bool is_eos = std::find(r.eos->begin(), r.eos->end(), e) != r.eos->end();
            const bool more = r.token ? r.token(e) : true;
            if (is_eos || !more || r.produced >= r.max_new) {
                r.eos_hit = is_eos;
                r.cancelled = !is_eos && !more;
                kept = i + 1;
                stopped = true;
                break;
            }
        }
        // 4. commit: the recurrent state after the last kept row, the live sequence, the drafter over the kept rows
        if (used_pipe) {
            if (hp.arch == Arch::inkling2 && keep_win) {
                if (!pipe_res.ran_b) {
                    inkling2_rollback_stage(*stages[0], kept, true);
                    if (kept < pipe_res.T0) inkling2_rollback_stage(*stages[1], kept, false);
                } else if (kept <= pipe_res.T0) {
                    inkling2_rollback_stage(*stages[0], kept, true);
                    inkling2_rollback_stage(*stages[1], kept, true);
                } else if (kept < T) {
                    inkling2_rollback(kept - pipe_res.T0);
                }
                last_T = kept;
            }
        } else if (kept < T) {
            rollback_to(kept);
        }
        for (int j = 0; j < kept; ++j) live.push_back(win[j]);
        if (use_mtp) {
            if (dsp_injected) {
                if (dsp_ov_launched) {
                    const auto td_fin = clk::now();
                    dsp_ov_launched = false;
                    if (!lg.dspark_draft_finish(err)) return false;
                    r.draft_ms += ms_since(td_fin);
                    if (!stopped) {
                        d_tok[0] = lg.dsp_n > 0 ? lg.dsp_tok[0] : 0;
                        d_prob[0] = lg.dsp_n > 0 ? lg.dsp_prob[0] : 0.0f;
                        if (lg.spec_prob_on && lg.dsp_n > 0) {
                            std::memcpy(spec_q_buf, lg.spec_q_h, (size_t) lg.dsp_n * strata::core::kSpecQStride * sizeof(int32_t));
                            spec_nq_have = lg.dsp_n;
                        } else {
                            spec_nq_have = 0;
                        }
                        have_draft = lg.dsp_n > 0;
                    }
                } else if (!stopped) {
                    const auto td = clk::now();
                    static const int rows_env = std::getenv("STRATA_DSV41_DSPARK_ROWS") ? std::atoi(std::getenv("STRATA_DSV41_DSPARK_ROWS")) : 0;
                    int nd_dsp = (int) dsp->block;
                    if (rows_env > 0) nd_dsp = std::min(nd_dsp, rows_env);
                    else if (rows_env < 0 && spec_cap > 1)
                        nd_dsp = std::min(nd_dsp, (req_cap > 1 ? std::min(req_cap, spec_cap) : spec_cap) - 1);
                    else if (dsp_rows_dyn) {
                        int want = std::clamp((int) std::ceil(acc_ema) + 1, 2, (int) dsp->block);
                        if (drive_slow) want = std::min(want, 2);
                        if (spec_cap > 1) want = std::min(want, (req_cap > 1 ? std::min(req_cap, spec_cap) : spec_cap) - 1);
                        // (no more drafts than the window verifies: req_cap is its own limit - the request's, --spec's, the snapshots')
                        const int rows_cap = req_cap > 1 ? std::min((int) dsp->block, req_cap - 1) : (int) dsp->block;
                        nd_dsp = std::min(nd_dsp, std::clamp(want, std::min(2, rows_cap), rows_cap));
                    }
                    if (lg.spec_prob_on) ++lg.spec_round;
                    if (!lg.dspark_draft(emitted[kept - 1], pos + kept, nd_dsp, err, eff_conf, eff_cum)) return false;
                    d_tok[0] = lg.dsp_n > 0 ? lg.dsp_tok[0] : 0;
                    d_prob[0] = lg.dsp_n > 0 ? lg.dsp_prob[0] : 0.0f;
                    if (lg.spec_prob_on && lg.dsp_n > 0) {
                        std::memcpy(spec_q_buf, lg.spec_q_h, (size_t) lg.dsp_n * strata::core::kSpecQStride * sizeof(int32_t));
                        spec_nq_have = lg.dsp_n;
                    } else {
                        spec_nq_have = 0;
                    }
                    have_draft = lg.dsp_n > 0;
                    r.draft_ms += ms_since(td);
                }
            } else if (mtp_launched) {
                const auto td_fin = clk::now();
                mtp_launched = false;
                if (!lg.mtp_catchup_finish(d_tok[0], d_prob[0], err)) return false;
                const double fin_ms = ms_since(td_fin);
                if (!stopped) {
                    if (lg.spec_prob_on) {
                        std::memcpy(spec_q_buf, lg.spec_q_h, strata::core::kSpecQStride * sizeof(int32_t));
                        spec_nq_have = 1;
                    } else {
                        spec_nq_have = 0;
                    }
                    have_draft = true;
                    last_mtp_ms = mtp_ov_launch_ms + fin_ms;   // (its launch and the wait at the finish: the rest ran behind)
                    r.draft_ms += mtp_ov_launch_ms + fin_ms;
                }
            } else {
                const auto td = clk::now();
                int32_t nt[kTmax];                                             // the token after each kept row = what was emitted
                for (int j = 0; j < kept; ++j) nt[j] = emitted[j];
                if (lg.spec_prob_on) ++lg.spec_round;
                if (!lg.mtp_catchup(kept, nt, lg.mtp_hsrc(), pos, d_tok[0], d_prob[0], err)) return false;
                if (lg.spec_prob_on) {
                    const int nq_c = dsp ? lg.dsp_n : 1;
                    if (nq_c > 0)
                        std::memcpy(spec_q_buf, lg.spec_q_h, (size_t) nq_c * strata::core::kSpecQStride * sizeof(int32_t));
                    spec_nq_have = nq_c;
                } else {
                    spec_nq_have = 0;
                }
                have_draft = true;
                last_mtp_ms = ms_since(td);
                r.draft_ms += last_mtp_ms;
            }
        }
        if (lk_on && !stopped && r.windows > 1 && !slow_now) {
            if (chain_k > 0) policy->observe_chain(T_mtp, chain_k, a, chain_match, ms_since(t_round));
            else policy->observe(from_sfx, T, a, sfx_match, ms_since(t_round));
        }
        pos += kept;
        if (stopped) break;
        x = y[a];
    }
    static const bool gate_print = std::getenv("STRATA_X_DFLASH_GATE") != nullptr;
    if (gate_print && cost_gate) dgate.print();
    return true;
}

/// Captures every decode graph the loop will use - the trunk's windows of 1 .. spec rows and the drafter's - before the first
/// request: a variant's first use runs eagerly and its second is captured (decode.cpp), which would otherwise cost the
/// first request a few hundred ms.  The state the windows leave (the recurrent states, the tier's counts) is cleared after.
void Engine::Impl::warm_decode() {
    if (!graphs_on) return;
    std::vector<EngineStats> saved;
    for (auto& gp : stages) saved.push_back(gp->st);
    std::string err;
    int32_t tok[kTmax];
    for (int i = 0; i < kTmax; ++i) tok[i] = 1;
    const auto t0 = clk::now();
    auto go = [&](int T, bool keep) {
        for (int rep = 0; rep < 2; ++rep)
            if (!forward(tok, T, 0, keep, err)) {
                fprintf(stderr, "strata-x: warm-up window of %d failed: %s\n", T, err.c_str());
                err.clear();
                return;
            }
    };
    go(1, false);
    // the verify windows the loop runs: with snapshots on GLM-5.3 / Inkling 2 / BailingMoE3 (run_window's keep), without on MiMo and DeepSeek-V4
    const bool keep_w = hp.arch == Arch::glm5 || hp.arch == Arch::inkling2 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5;
    if (mtp_on && (dsp || dfl || dfy || ik_dsp)) {   // DSpark, DFlash, DFly2: the trunk's verify windows (+ T=7,8 for lookup chain)
        const int max_warm_T = (dsp && lookup_S > 0) ? kTmax : snap_T;
        for (int T = 2; T <= max_warm_T; ++T) go(T, keep_w);
        if (dsp && (dsp->v41 || dsp->ernie)) {
            Stage& lg = last_stage();
            const int nd = std::min((int) dsp->block, kTmax);
            for (int rows = 1; rows <= std::min(nd + 1, kTmax); ++rows)
                for (int rep = 0; rep < 2; ++rep) {
                    if (!lg.dspark_inject(rows, 0, err, true)) err.clear();
                }
            static const bool rows_dyn = [] {
                const char* e = std::getenv("STRATA_DSV41_DSPARK_ROWS_DYN");
                return e && e[0] == '1';
            }();
            const int r_lo = rows_dyn ? std::min(2, nd) : nd;
            for (int r_nd = r_lo; r_nd <= nd; ++r_nd)
                for (int rep = 0; rep < 2; ++rep)
                    if (!lg.dspark_draft(1, 1, r_nd, err)) err.clear();
        }
    } else if (mtp_on) {
        for (int T = 2; T <= snap_T; ++T) go(T, keep_w);
        Stage& lg = last_stage();
        int32_t tk = 0;
        float pr = 0;
        // every drafter variant the loop uses: each block's catch-up over 1 .. snap_T rows (block 0's with its draft), and
        // MiMo's chain steps (block j over j rows, with a draft)
        const int nh = lg.mtp_heads();
        for (int hd = 0; hd < nh; ++hd)
            for (int Tm = 1; Tm <= snap_T; ++Tm)
                for (int dr = 0; dr < 2; ++dr) {
                    const bool draft = dr == 1;
                    if (hd > 0 && draft && !(hp.arch == Arch::mimo2 && Tm == hd)) continue;   // a variant the loop never runs
                    if (hd == 0 && !draft) continue;
                    for (int rep = 0; rep < 2; ++rep)
                        if (!lg.mtp_run(hd, Tm, tok, hd == 0 ? lg.mtp_hsrc() : lg.mtp_chain, 0, draft, tk, pr, err)) {
                            fprintf(stderr, "strata-x: warm-up drafter step (block %d, %d rows) failed: %s\n", hd, Tm, err.c_str());
                            err.clear();
                        }
                }
    }
    for (auto& gp : stages) {
        set_dev(gp->dev);
        cudaStreamSynchronize(gp->s);
    }
    reset_state();
    std::fill(heat.begin(), heat.end(), 0.0f);
    std::fill(routed.begin(), routed.end(), 0);   // the warm-up's windows are not this run's routing (the saved profile)
    token_misses.clear();
    for (size_t i = 0; i < stages.size(); ++i) stages[i]->st = saved[i];
    windows_seen = 0;
    last_T = 0;
    if (opt.verbose) fprintf(stderr, "strata-x: decode graphs captured in %.1f s\n", ms_since(t0) / 1000.0);
}

}  // namespace strata::x
