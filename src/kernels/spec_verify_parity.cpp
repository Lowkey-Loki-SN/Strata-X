// src/kernels/spec_verify_parity.cpp - the GPU verifier of probabilistic draft acceptance (sample_tokens_spec) against
// the host reference (include/strata/core/spec_prob.hpp), token for token.
//
// Random logits at three vocabulary sizes (one block, a few blocks, the engine's 248,320), windows of 2..8 rows,
// chains with top_k / top_p / min_p / temperature and repetition penalties over a per-row history, drafts taken from
// the row's own top tokens, outside them, and from q; q lists cut by a DIFFERENT chain than p's; n_q from 0 (every
// row a point mass) to all rows.  The host computes p the sampler's way (penalties on the raw logits, top_k with
// ties to the lowest index, top_p's cut in double, min_p in logit space, temperature), the Philox draws of the kernel
// (u_pick = pos, u_accept = pos | 1<<62, u_resid = pos | 1<<63), and judges every row with spec_verify_row /
// spec_sample.  Every out[t] must match, accepted or not.  Then the whole-vocabulary path (SamplerParams::full_vocab,
// top_k 0 / top_p 1 / min_p 0: DeepSeek-V4.1's sampling) the same way against full_reference, with draws whose residual
// would hold nothing among its cases (taken as accepts), and its rows' frequencies over many draws against p.  Needs a GPU.
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using strata::core::SpecP;
using strata::core::SpecQ;
using strata::kernels::SamplerParams;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = (uint32_t) (((uint64_t) 0x9E3779B9u * c0) >> 32);
        const uint32_t hi1 = (uint32_t) (((uint64_t) 0xBB67AE85u * c2) >> 32);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ (uint32_t) i;
        const uint32_t n2 = hi0 ^ c3 ^ 0u;
        c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

struct PList {
    std::vector<int32_t> id;
    std::vector<double> p;
    std::vector<float> pf;
};

// the sampler's chain over one row (penalties over `hist`), as sampled_reference in sampler_parity.cpp
PList chain_list(const std::vector<float>& l, const std::vector<int>& hist, const SamplerParams& p) {
    auto penal = [&](float logit, int count) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
        logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
        return logit;
    };
    const int nv = (int) l.size();
    std::vector<float> s((size_t) nv);
    for (int v = 0; v < nv; ++v) s[(size_t) v] = l[(size_t) v];
    if (p.penalty_last_n > 0) {
        std::vector<int> cnt((size_t) nv, 0);
        const int h = (int) hist.size();
        for (int i = std::max(0, h - p.penalty_last_n); i < h; ++i)
            if (hist[(size_t) i] >= 0 && hist[(size_t) i] < nv) ++cnt[(size_t) hist[(size_t) i]];
        for (int v = 0; v < nv; ++v) s[(size_t) v] = penal(s[(size_t) v], cnt[(size_t) v]);
    }
    const int k = std::min(nv, (p.top_k > 0 && p.top_k < 64) ? p.top_k : 64);
    std::vector<int> idx((size_t) nv);
    for (int i = 0; i < nv; ++i) idx[(size_t) i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return s[(size_t) a] > s[(size_t) b] || (s[(size_t) a] == s[(size_t) b] && a < b);
    });
    std::vector<float> sl((size_t) k);
    for (int i = 0; i < k; ++i) sl[(size_t) i] = s[(size_t) idx[(size_t) i]];
    int n_keep = k;
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sl[(size_t) i] - (double) sl[0]);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sl[(size_t) i] - (double) sl[0]) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sl[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sl[(size_t) i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = 1.0f / p.temperature;
    float smx = sl[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, sl[(size_t) i] * inv_t);
    PList L;
    double sum = 0.0;
    std::vector<double> e((size_t) n_keep);
    for (int i = 0; i < n_keep; ++i) {
        e[(size_t) i] = std::exp((double) (sl[(size_t) i] * inv_t) - (double) smx);
        sum += e[(size_t) i];
    }
    for (int i = 0; i < n_keep; ++i) {
        L.id.push_back(idx[(size_t) i]);
        L.p.push_back(e[(size_t) i] / sum);
        L.pf.push_back((float) (e[(size_t) i] / sum));
    }
    return L;
}


// The splitmix64 Gumbel noise of the kernels' gumbel_exp, host side (sampler_parity.cpp's host_gumbel_exp).
double host_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = std::fmin(((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0), 0x1.fffffffffffffp-1);
    return -std::log(u);
}

// The whole-vocabulary verifier of one row, host side (sample_tokens_spec's full_vocab kernels in serial form): p =
// softmax(penalised logits / T) over every token in double; the window's last row a plain Gumbel-max pick (counter pos);
// a draft row accepts d with u_accept < p(d) (no q list, or d not in it: a point mass) or u_accept q(d) < p(d), else
// the Gumbel-max pick (counter pos | 1<<63) of max(0, p - q) - p without d for a point mass - and, when that holds
// nothing (p <= q everywhere: p = q up to rounding), d: the accept exact arithmetic makes it (spec_verify_row's rule).
// `q` nullptr: no list.
int32_t full_reference(const std::vector<float>& l, const std::vector<int>& hist, const SamplerParams& p, int t, int T,
                       int32_t d, const PList* q) {
    const int nv = (int) l.size();
    std::vector<int> cnt((size_t) nv, 0);
    if (p.penalty_last_n > 0) {
        const int h = (int) hist.size();
        for (int i = std::max(0, h - p.penalty_last_n); i < h; ++i)
            if (hist[(size_t) i] >= 0 && hist[(size_t) i] < nv) ++cnt[(size_t) hist[(size_t) i]];
    }
    const double inv_t = 1.0 / (double) p.temperature;
    std::vector<double> sv((size_t) nv);
    double gm = -HUGE_VAL;
    for (int v = 0; v < nv; ++v) {
        float x = l[(size_t) v];
        const int c = cnt[(size_t) v];
        if (c > 0) {
            if (x <= 0.0f) x *= p.penalty_repeat; else x /= p.penalty_repeat;
            x -= (float) c * p.penalty_freq + 1.0f * p.penalty_present;
        }
        sv[(size_t) v] = x > -INFINITY ? (double) x * inv_t : -HUGE_VAL;
        gm = std::fmax(gm, sv[(size_t) v]);
    }
    double gsum = 0.0;
    if (std::isfinite(gm))
        for (int v = 0; v < nv; ++v)
            if (sv[(size_t) v] > -HUGE_VAL) gsum += std::exp(sv[(size_t) v] - gm);
    const uint64_t pos = p.counter + (uint64_t) t;
    auto pick = [&](uint64_t ctr, auto&& log_weight) {   // argmax of log weight - log E, ties to the lower id; -1: none
        double bv = -HUGE_VAL;
        int bi = -1;
        for (int v = 0; v < nv; ++v) {
            if (!(sv[(size_t) v] > -HUGE_VAL)) continue;
            double lw;
            if (!log_weight(v, lw)) continue;
            const double g = lw - std::log(host_gumbel_exp(p.seed, ctr, (uint32_t) v));
            if (g > bv) { bv = g; bi = v; }
        }
        return bi;
    };
    if (t == T - 1) {
        const int b = pick(pos, [&](int v, double& lw) { lw = sv[(size_t) v]; return true; });
        return b >= 0 ? b : 0;
    }
    const double logZ = gsum > 0.0 ? std::log(gsum) : 0.0;
    const double pd = (d >= 0 && d < nv && std::isfinite(gm) && sv[(size_t) d] > -HUGE_VAL && gsum > 0.0)
                          ? std::exp(sv[(size_t) d] - gm - logZ) : 0.0;
    auto qof = [&](int v) {
        if (q)
            for (size_t i = 0; i < q->id.size(); ++i)
                if (q->id[i] == v) return (double) q->pf[i];
        return 0.0;
    };
    const double qd = qof(d);
    const bool point = !(qd > 0.0);
    const float u = host_philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept);
    if (pd > 0.0 && (point ? (double) u < pd : (double) u * qd < pd)) return d;
    const uint64_t ctr = pos | strata::core::kSpecCtrResid;
    int b = pick(ctr, [&](int v, double& lw) {
        lw = sv[(size_t) v] - gm - logZ;
        if (point) return v != d;
        const double qv = qof(v);
        if (qv > 0.0) {
            const double w = std::exp(lw) - qv;
            if (!(w > 0.0)) return false;
            lw = std::log(w);
        }
        return true;
    });
    return b >= 0 ? b : d;
}

void put_q(const PList& Q, int32_t* row) {
    float* prow = (float*) (row + strata::core::kSpecQEntries);
    for (size_t i = 0; i < Q.id.size() && i < (size_t) strata::core::kSpecQEntries; ++i) { row[i] = Q.id[i]; prow[i] = Q.pf[i]; }
}

// The whole vocabulary: token-for-token parity with full_reference (random rows, q lists cut by the drafter's own chain,
// point-mass rows, penalties; the last case a reject whose residual is empty), then each draft row's frequencies over
// many draws against p (a chi-square bound: a wrong residual moves them by far more).  Returns the failures.
long long full_vocab_checks(std::mt19937_64& g, float* d_logits, int* d_out, int32_t* d_hist, int32_t* d_dtok, int32_t* d_q) {
    long long rows = 0, bad = 0, rejects = 0, empties = 0;
    const int kMaxT = 8;
    std::normal_distribution<float> nd(0.0f, 2.5f);
    const int vocabs[] = {1000, 50000, 129280};
    for (int nv : vocabs) {
        for (int rep = 0; rep < 40; ++rep) {
            const int T = 2 + (int) (g() % (kMaxT - 1));
            SamplerParams p;
            p.top_k = 0; p.top_p = 1.0f; p.min_p = 0.0f; p.full_vocab = true;
            const float tt[] = {0.3f, 0.7f, 1.0f, 1.5f};
            p.temperature = tt[g() % 4];
            p.seed = g();
            p.counter = g() % 100000;
            const bool pen = rep % 3 == 2;
            if (pen) { p.penalty_last_n = 32; p.penalty_repeat = 1.2f; p.penalty_freq = 0.1f; p.penalty_present = 0.2f; }
            const bool empty_case = rep == 39;   // p on two tokens, q above p on both: no residual - every draw a draft's accept
            std::vector<std::vector<float>> logits((size_t) T, std::vector<float>((size_t) nv));
            std::vector<float> flat((size_t) T * nv);
            for (int t = 0; t < T; ++t) {
                auto& L = logits[(size_t) t];
                if (empty_case) {
                    std::fill(L.begin(), L.end(), -INFINITY);
                    L[7] = 1.0f; L[11] = 1.0f;
                } else {
                    for (int v = 0; v < nv; ++v) L[(size_t) v] = nd(g);
                    for (int j = 0; j < 6; ++j) L[g() % nv] += 4.0f + (float) (g() % 100) / 25.0f;
                }
                std::copy(L.begin(), L.end(), flat.begin() + (size_t) t * nv);
            }
            if (empty_case) p.penalty_last_n = 0;
            std::vector<int32_t> hist((size_t) T * 64, -1);
            std::vector<std::vector<int>> rowhist((size_t) T);
            if (p.penalty_last_n > 0)
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < 32; ++i) {
                        const int v = (int) (g() % 200);
                        hist[(size_t) t * 64 + 32 + (size_t) i] = v;
                        rowhist[(size_t) t].push_back(v);
                    }
            const int n_q = empty_case ? T - 1 : (int) (g() % T);
            std::vector<PList> Q((size_t) T);
            std::vector<int32_t> dtok((size_t) (T - 1), 0), qbuf((size_t) T * strata::core::kSpecQStride, -1);
            for (int t = 0; t < T - 1; ++t) {
                if (empty_case) {
                    Q[(size_t) t].id = {7, 11};
                    Q[(size_t) t].pf = {0.9f, 0.6f};
                    Q[(size_t) t].p = {0.9, 0.6};
                    put_q(Q[(size_t) t], qbuf.data() + (size_t) t * strata::core::kSpecQStride);
                    dtok[(size_t) t] = t % 2 ? 11 : 7;
                } else if (t < n_q) {
                    std::vector<float> lq = logits[(size_t) t];
                    for (float& x : lq) x += 0.7f * nd(g) / 2.5f;
                    SamplerParams q;
                    const int tk[] = {1, 5, 20, 64, 0};
                    const float tp[] = {1.0f, 0.95f, 0.5f};
                    q.top_k = tk[g() % 5]; q.top_p = tp[g() % 3]; q.min_p = 0.0f; q.temperature = tt[g() % 4];
                    Q[(size_t) t] = chain_list(lq, {}, q);
                    put_q(Q[(size_t) t], qbuf.data() + (size_t) t * strata::core::kSpecQStride);
                    const float u = (float) (g() >> 40) * (1.0f / 16777216.0f);
                    double cum = 0.0;
                    int32_t d = Q[(size_t) t].id.back();
                    for (size_t i = 0; i < Q[(size_t) t].id.size(); ++i) { cum += Q[(size_t) t].p[i]; if ((double) u < cum) { d = Q[(size_t) t].id[i]; break; } }
                    dtok[(size_t) t] = d;
                } else {
                    dtok[(size_t) t] = (int32_t) (g() % 10 < 6 ? std::max_element(logits[(size_t) t].begin(), logits[(size_t) t].end()) -
                                                                      logits[(size_t) t].begin()
                                                                : (long) (g() % nv));
                }
            }
            check(cudaMemcpy(d_logits, flat.data(), flat.size() * sizeof(float), cudaMemcpyHostToDevice), "up logits");
            check(cudaMemcpy(d_hist, hist.data(), hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up hist");
            check(cudaMemcpy(d_dtok, dtok.data(), dtok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up dtok");
            check(cudaMemcpy(d_q, qbuf.data(), qbuf.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up q");
            const bool use_h = p.penalty_last_n > 0;
            if (!strata::kernels::sample_tokens_spec(d_logits, T, nv, use_h ? d_hist : nullptr, use_h ? 64 : 0, p, d_dtok, d_q, n_q,
                                                     d_out, nullptr)) {
                std::printf("full vocabulary: sample_tokens_spec did not run (nv %d T %d)\n", nv, T);
                return bad + 1;
            }
            check(cudaDeviceSynchronize(), "sync");
            int out[kMaxT];
            check(cudaMemcpy(out, d_out, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "down");
            for (int t = 0; t < T; ++t) {
                const PList* qp = (t < T - 1 && t < n_q) ? &Q[(size_t) t] : nullptr;
                const int32_t want = full_reference(logits[(size_t) t], rowhist[(size_t) t], p, t, T, t < T - 1 ? dtok[(size_t) t] : -1, qp);
                ++rows;
                if (t < T - 1 && want != dtok[(size_t) t]) ++rejects;
                if (t < T - 1 && empty_case &&   // (u q(d) >= p(d): a reject but for the empty residual)
                    (double) host_philox_uniform(p.seed, (p.counter + (uint64_t) t) | strata::core::kSpecCtrAccept) *
                            (double) Q[(size_t) t].pf[dtok[(size_t) t] == 7 ? 0 : 1] >= 0.5)
                    ++empties;
                if (out[t] != want && ++bad <= 10)
                    std::printf("FULL MISMATCH nv %d T %d row %d: kernel %d host %d (draft %d, n_q %d, temp %.1f%s%s)\n", nv, T, t,
                                out[t], want, t < T - 1 ? dtok[(size_t) t] : -1, n_q, p.temperature, pen ? " penalties" : "",
                                empty_case ? " empty-residual case" : "");
            }
        }
    }
    std::printf("spec_verify_parity (whole vocabulary): %lld rows (%lld drafts rejected; %lld draws past p(d) / q(d) with an empty "
                "residual, kept as accepts): %lld mismatches\n", rows, rejects, empties, bad);
    // frequencies: 48 tokens, each row's p fixed; q a perturbed copy (rows 0..4) or none (rows 5, 6: a point mass at the
    // draft); 6,000 launches of 8 rows: 42,000 draft rows against p
    {
        const int nv = 48, T = 8, kRuns = 6000;
        std::vector<float> L((size_t) nv);
        for (int v = 0; v < nv; ++v) L[(size_t) v] = 1.2f * nd(g) / 2.5f;
        SamplerParams p;
        p.top_k = 0; p.top_p = 1.0f; p.min_p = 0.0f; p.full_vocab = true; p.temperature = 0.8f; p.seed = g();
        std::vector<double> pr((size_t) nv);
        double mx = -HUGE_VAL, sum = 0.0;
        for (int v = 0; v < nv; ++v) mx = std::fmax(mx, (double) L[(size_t) v] * (1.0 / 0.8));
        for (int v = 0; v < nv; ++v) sum += (pr[(size_t) v] = std::exp((double) L[(size_t) v] * (1.0 / 0.8) - mx));
        for (double& x : pr) x /= sum;
        std::vector<float> lq = L;
        for (float& x : lq) x += 0.9f * nd(g) / 2.5f;
        SamplerParams qp;
        qp.top_k = 0; qp.top_p = 1.0f; qp.min_p = 0.0f; qp.temperature = 1.1f;
        const PList Q = chain_list(lq, {}, qp);   // (48 tokens: the whole vocabulary fits a q list)
        std::vector<float> flat((size_t) T * nv);
        for (int t = 0; t < T; ++t) std::copy(L.begin(), L.end(), flat.begin() + (size_t) t * nv);
        std::vector<int32_t> qbuf((size_t) T * strata::core::kSpecQStride, -1);
        for (int t = 0; t < 5; ++t) put_q(Q, qbuf.data() + (size_t) t * strata::core::kSpecQStride);
        check(cudaMemcpy(d_logits, flat.data(), flat.size() * sizeof(float), cudaMemcpyHostToDevice), "up logits");
        check(cudaMemcpy(d_q, qbuf.data(), qbuf.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up q");
        std::vector<long long> freq_q((size_t) nv, 0), freq_pt((size_t) nv, 0);
        std::uniform_real_distribution<double> uu(0.0, 1.0);
        for (int run = 0; run < kRuns; ++run) {
            int32_t dtok[T - 1];
            for (int t = 0; t < T - 1; ++t) {
                if (t < 5) {
                    const double u = uu(g);
                    double cum = 0.0;
                    dtok[t] = Q.id.back();
                    for (size_t i = 0; i < Q.id.size(); ++i) { cum += Q.p[i]; if (u < cum) { dtok[t] = Q.id[i]; break; } }
                } else {
                    dtok[t] = (int32_t) (g() % nv);   // a point-mass draft of any token
                }
            }
            p.counter = (uint64_t) run * 16;
            check(cudaMemcpy(d_dtok, dtok, sizeof dtok, cudaMemcpyHostToDevice), "up dtok");
            if (!strata::kernels::sample_tokens_spec(d_logits, T, nv, nullptr, 0, p, d_dtok, d_q, 5, d_out, nullptr)) return bad + 1;
            int out[T];
            check(cudaMemcpy(out, d_out, sizeof out, cudaMemcpyDeviceToHost), "down");
            for (int t = 0; t < 5; ++t) ++freq_q[(size_t) out[t]];
            for (int t = 5; t < 7; ++t) ++freq_pt[(size_t) out[t]];
        }
        auto chi2 = [&](const std::vector<long long>& f, long long n) {
            double c = 0.0;
            for (int v = 0; v < nv; ++v) {
                const double e = pr[(size_t) v] * (double) n;
                c += ((double) f[(size_t) v] - e) * ((double) f[(size_t) v] - e) / e;
            }
            return c;
        };
        const double c_q = chi2(freq_q, (long long) kRuns * 5), c_pt = chi2(freq_pt, (long long) kRuns * 2);
        // 47 degrees of freedom: mean 47, sd 9.7; the bound is 6 sd above the mean
        const double bound = 47.0 + 6.0 * std::sqrt(2.0 * 47.0);
        std::printf("spec_verify_parity (whole vocabulary, frequencies): chi-square %.1f (q drafts, %d) and %.1f (point-mass "
                    "drafts, %d) against p, bound %.1f\n", c_q, kRuns * 5, c_pt, kRuns * 2, bound);
        if (!(c_q < bound) || !(c_pt < bound)) ++bad;
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc; (void) argv;
    std::mt19937_64 g(777);
    long long rows = 0, accepted = 0, rejected = 0, plain = 0, bad = 0, qrows_total = 0;
    const int vocabs[] = {1000, 50000, 248320};
    const int Ts[] = {2, 3, 5, 8};
    const int kMaxT = 8;
    float* d_logits = nullptr;
    int* d_out = nullptr;
    int32_t* d_hist = nullptr;
    int32_t* d_dtok = nullptr;
    int32_t* d_q = nullptr;
    check(cudaMalloc((void**) &d_logits, (size_t) kMaxT * 248320 * sizeof(float)), "malloc logits");
    check(cudaMalloc((void**) &d_out, kMaxT * sizeof(int)), "malloc out");
    check(cudaMalloc((void**) &d_hist, (size_t) kMaxT * 64 * sizeof(int32_t)), "malloc hist");
    check(cudaMalloc((void**) &d_dtok, kMaxT * sizeof(int32_t)), "malloc dtok");
    check(cudaMalloc((void**) &d_q, (size_t) kMaxT * strata::core::kSpecQStride * sizeof(int32_t)), "malloc q");
    for (int nv : vocabs) {
        for (int T : Ts) {
            for (int rep = 0; rep < 24; ++rep) {
                SamplerParams p;
                const int tk[] = {1, 5, 20, 64, 0};
                const float tp[] = {1.0f, 0.95f, 0.5f};
                const float mp[] = {0.0f, 0.05f, 0.1f};
                const float tt[] = {0.3f, 0.7f, 1.0f, 1.5f};
                p.top_k = tk[g() % 5];
                p.top_p = tp[g() % 3];
                p.min_p = mp[g() % 3];
                p.temperature = tt[g() % 4];
                p.seed = g();
                p.counter = g() % 100000;
                const bool pen = rep % 3 == 2;
                if (pen) { p.penalty_last_n = 32; p.penalty_repeat = 1.2f; p.penalty_freq = 0.1f; p.penalty_present = 0.2f; }
                std::normal_distribution<float> nd(0.0f, 2.5f);
                std::vector<std::vector<float>> logits((size_t) T, std::vector<float>((size_t) nv));
                std::vector<float> flat((size_t) T * nv);
                for (int t = 0; t < T; ++t) {
                    for (int v = 0; v < nv; ++v) logits[(size_t) t][(size_t) v] = nd(g);
                    // a few clustered peaks, so top_p / min_p cut at interesting places
                    for (int j = 0; j < 6; ++j) logits[(size_t) t][g() % nv] += 4.0f + (float) (g() % 100) / 25.0f;
                    std::copy(logits[(size_t) t].begin(), logits[(size_t) t].end(), flat.begin() + (size_t) t * nv);
                }
                std::vector<int32_t> hist((size_t) T * 64, -1);
                std::vector<std::vector<int>> rowhist((size_t) T);
                if (pen)
                    for (int t = 0; t < T; ++t) {
                        for (int i = 0; i < 40; ++i) hist[(size_t) t * 64 + 24 + (size_t) i] = -1;
                        rowhist[(size_t) t].clear();
                        for (int i = 0; i < 32; ++i) {
                            const int v = (int) (g() % 200);
                            hist[(size_t) t * 64 + 32 + (size_t) i] = v;   // the last 32 slots
                            rowhist[(size_t) t].push_back(v);
                        }
                    }
                // host: p lists, q lists, drafts
                std::vector<PList> P((size_t) T), Q((size_t) T);
                const int n_q = (int) (g() % (T));   // 0 .. T-1 rows with a list
                std::vector<int32_t> dtok((size_t) (T - 1), 0);
                std::vector<int32_t> qbuf((size_t) T * strata::core::kSpecQStride, -1);
                for (int t = 0; t < T; ++t) P[(size_t) t] = chain_list(logits[(size_t) t], rowhist[(size_t) t], p);
                for (int t = 0; t < T - 1; ++t) {
                    if (t < n_q) {
                        // the drafter's own chain: a perturbed copy, its own top_k / top_p / temperature, no penalties
                        std::vector<float> lq = logits[(size_t) t];
                        for (float& x : lq) x += 0.7f * nd(g) / 2.5f;
                        SamplerParams q;
                        q.top_k = tk[g() % 5]; q.top_p = tp[g() % 3]; q.min_p = 0.0f; q.temperature = tt[g() % 4];
                        Q[(size_t) t] = chain_list(lq, {}, q);
                        int32_t* row = qbuf.data() + (size_t) t * strata::core::kSpecQStride;
                        float* prow = (float*) (row + strata::core::kSpecQEntries);
                        for (size_t i = 0; i < Q[(size_t) t].id.size(); ++i) { row[i] = Q[(size_t) t].id[i]; prow[i] = Q[(size_t) t].pf[i]; }
                        // the draft: drawn from q
                        const float u = (float) (g() >> 40) * (1.0f / 16777216.0f);
                        double cum = 0.0;
                        int32_t d = Q[(size_t) t].id.back();
                        for (size_t i = 0; i < Q[(size_t) t].id.size(); ++i) { cum += Q[(size_t) t].p[i]; if ((double) u < cum) { d = Q[(size_t) t].id[i]; break; } }
                        dtok[(size_t) t] = d;
                    } else {
                        const int r = (int) (g() % 10);
                        const PList& L = P[(size_t) t];
                        dtok[(size_t) t] = r < 6 ? L.id[g() % std::min<size_t>(L.id.size(), 5)] : (int32_t) (g() % nv);
                    }
                }
                check(cudaMemcpy(d_logits, flat.data(), flat.size() * sizeof(float), cudaMemcpyHostToDevice), "up logits");
                check(cudaMemcpy(d_hist, hist.data(), hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up hist");
                check(cudaMemcpy(d_dtok, dtok.data(), dtok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up dtok");
                check(cudaMemcpy(d_q, qbuf.data(), qbuf.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up q");
                const bool ran = strata::kernels::sample_tokens_spec(d_logits, T, nv, pen ? d_hist : nullptr, pen ? 64 : 0, p,
                                                                     d_dtok, d_q, n_q, d_out, nullptr);
                if (!ran) { std::printf("sample_tokens_spec did not run (nv %d T %d)\n", nv, T); return 1; }
                check(cudaDeviceSynchronize(), "sync");
                int out[kMaxT];
                check(cudaMemcpy(out, d_out, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "down");
                for (int t = 0; t < T; ++t) {
                    const uint64_t pos = p.counter + (uint64_t) t;
                    const SpecP sp{P[(size_t) t].id.data(), P[(size_t) t].p.data(), (int) P[(size_t) t].id.size()};
                    int32_t want;
                    if (t == T - 1) {
                        want = strata::core::spec_sample(sp, host_philox_uniform(p.seed, pos));
                        ++plain;
                    } else {
                        SpecQ sq{nullptr, nullptr, -1};
                        if (t < n_q) sq = SpecQ{Q[(size_t) t].id.data(), Q[(size_t) t].pf.data(), (int) Q[(size_t) t].id.size()};
                        const auto r = strata::core::spec_verify_row(sp, dtok[(size_t) t], sq,
                                                                     host_philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept),
                                                                     host_philox_uniform(p.seed, pos | strata::core::kSpecCtrResid));
                        want = r.token;
                        (r.accepted ? accepted : rejected) += 1;
                        qrows_total += t < n_q;
                    }
                    ++rows;
                    if (out[t] != want) {
                        if (++bad <= 10)
                            std::printf("MISMATCH nv %d T %d row %d: kernel %d host %d (draft %d, n_q %d, top_k %d top_p %.2f min_p %.2f temp %.1f%s)\n",
                                        nv, T, t, out[t], want, t < T - 1 ? dtok[(size_t) t] : -1, n_q, p.top_k, p.top_p, p.min_p,
                                        p.temperature, pen ? " penalties" : "");
                    }
                }
            }
        }
    }
    std::printf("spec_verify_parity: %lld rows (%lld drafts kept, %lld rejected, %lld plain last rows, %lld with a q list): %lld mismatches\n",
                rows, accepted, rejected, plain, qrows_total, bad);
    bad += full_vocab_checks(g, d_logits, d_out, d_hist, d_dtok, d_q);
    cudaFree(d_logits); cudaFree(d_out); cudaFree(d_hist); cudaFree(d_dtok); cudaFree(d_q);
    return bad == 0 ? 0 : 1;
}
