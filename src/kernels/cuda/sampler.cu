// src/kernels/cuda/sampler.cu - P2.S2: the sampler chain, in llama.cpp's order.
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// THE ORDER IS THE WHOLE CONTENT OF THIS FILE.  llama.cpp builds its chain by walking `params.samplers`, whose
// default is { PENALTIES, DRY, TOP_N_SIGMA, TOP_K, TYPICAL_P, TOP_P, MIN_P, XTC, TEMPERATURE } (`common/common.h`
// at 3cf03257) - ONE penalties stage, first, and TEMPERATURE AFTER THE TRUNCATION FILTERS.  (Issue #53: this file
// used to apply the penalties a second time after the temperature, and min_p before top_p - both taken from the
// order of the `case` labels in `common/sampling.cpp`, which is not the order the chain runs.)  Every order
// produces a valid token, so only a comparison at the distribution level can tell them apart; the parity test
// does that against an independently computed distribution.
//
// `sampler_greedy_kernel` is the plain argmax, one block per token over the vocabulary (on sm_90+ without penalties,
// `sampler_greedy_cluster_kernel`: the same token from a cluster of 8 CTAs per row).  The sampled chain has
// three implementations that pick the same token, bit for bit:
//   - the SPLIT top_k (default): `sampler_split_part_kernel` cuts each row into 4,096-logit blocks over the whole
//     GPU, each keeps its own top_k, and `sampler_split_merge_kernel` merges those lists and runs the tail;
//   - `sampler_one_block_kernel` (`STRATA_SAMPLER_ONE_BLOCK=1`, and the fallback when the split cannot run): one
//     block per token, `top_k` block-argmax rounds, each over the logits after the previous pick;
//   - `sampler_kernel` (`STRATA_OLD_SAMPLER=1`), the kernel of engine 0.1.20, kept as the reference.
// The two new ones share `sampled_tail_warp` (top_p / min_p / temperature / draw on one warp).
#include "strata/kernels/sampler.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::kernels {
namespace {

// Philox 4x32-10, the counter-based generator the phase asks for.  Counter-based matters because it makes the
// stream a function of (seed, position) rather than of how many draws came before - so a batch can be sampled
// in any order and a run is reproducible.
__device__ __forceinline__ uint32_t philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                     uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    return 0;
}

__device__ __forceinline__ float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    }
    // 24 bits of mantissa, so the value is uniform in [0,1) with no rounding to 1.0
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

// GUMBEL-MAX COUPLING (STRATA_SPEC_GUMBEL=1, ported from llama.cpp-lab's --spec-coupled, lab PRs #26/#30).  The pick
// is argmax_i p_i / E_i with E_i = -log(u_i) ~ Exp(1) and u_i a hash of (seed, counter, TOKEN ID) - exactly
// equivalent to argmax(log p_i + Gumbel_i), so it is an exact sample of p.  Unlike the inverse-CDF pick over a
// probability-sorted list, the noise a token gets does not depend on which other tokens survived the cut, so a
// drafter whose candidate set differs from the target's still agrees with it on the tokens they share ("support
// invariant").  The MTP drafter keys on the draft's token id (via sub_to_id), the target on its row's token id.
__device__ __forceinline__ uint64_t gumbel_hash(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return z;
}
__device__ __forceinline__ double gumbel_exp_from_z(uint64_t z) {
    // (0, 1): the top value, (2^53 - 1 + 0.5) / 2^53, rounds to 1.0 and its noise would be 0 (its token wins whatever its logit,
    // once in 2^53 draws) - held at the largest double below 1; every other draw is the same bits as before
    const double u = fmin(((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0), 0x1.fffffffffffffp-1);
    return -log(u);
}
__device__ __forceinline__ double gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    return gumbel_exp_from_z(gumbel_hash(seed, counter, token));
}

// `count_in_history` and the penalty application, transcribed from `llama_sampler_penalties_apply`.
// The repeat penalty MULTIPLIES for non-positive logits and DIVIDES for positive ones - dividing
// unconditionally is the natural reading of the source paper and it INVERTS the penalty on half the
// vocabulary.  The presence penalty is `float(count > 0)`, a boolean, not the count.
__device__ __forceinline__ int history_count(const int* __restrict__ h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

/// **THE GREEDY ARGMAX, ONE BLOCK PER TOKEN, COVERING THE VOCABULARY.**
///
/// **WHY THIS IS A SEPARATE KERNEL AND NOT A BRANCH.**  `sampler_kernel` is launched as a grid over TOKENS
/// with 64 threads and a `if (t >= n_tokens) return;` at the top.  The decode path has `n_tokens == 1`, so
/// that launch was `<<<1, 64>>>`, 63 threads exited on the first line, and ONE THREAD walked all 248,320
/// logits in a dependent loop on one SM of 48.  Measured in isolation (`bench/micro/sampler_cost.cu`):
/// **3.11 ms per token**, 5.7% of an ~54 ms token, and the whole of round 309's `sample` phase - the two
/// synchronisations around it are 0.03 ms each.
///
/// The obvious repair is to parallelise the scan inside `sampler_kernel`, and it is WRONG: with one thread
/// per token, a block reduction over the vocabulary has nothing to reduce, and the threads that returned
/// early are not there for `__syncthreads` or `__shfl_down_sync`.  The first attempt did exactly that and
/// produced the token `5120` thirty-two times.  The grid has to be over tokens with the BLOCK over the
/// vocabulary, which is a different launch configuration and therefore a different kernel.
///
/// **THE TIE RULE IS UNCHANGED AND THAT IS THE WHOLE CORRECTNESS ARGUMENT.**  The serial scan walked `v`
/// ascending with `if (s > bv)`, so the LOWEST index wins a tie.  Each thread keeps that rule over its own
/// strided subset and the reduction resolves two candidates by taking the larger value and, on equality, the
/// SMALLER index - the same total order, so `sampler_parity` and C1 see no change.
__global__ void sampler_greedy_kernel(const float* __restrict__ logits, int n_vocab,
                                      const int* __restrict__ history, int history_len, const SamplerParams p,
                                      int pmin, int plen, int* __restrict__ out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    (void) pmin;
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = plen < history_len ? plen : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }

    // PENALTY MEMBERSHIP AS A BITMAP.  The history touches at most `hlen` tokens of a quarter-million
    // vocabulary, but the naive `history_count` per candidate per argmax round costs O(k x n_vocab x hlen)
    // integer compares (~318 M per token at k=20, hlen=64 - measured 45 -> 31 tok/s on a real workload).
    // A shared bitmap gives an O(1) membership test, and only the (at most hlen) hits pay the count scan;
    // the counts - and therefore every sampled value - are exactly what the per-candidate scan produced.
    extern __shared__ unsigned int penal_bits[];
    const int bits_words = (int) ((n_vocab + 31) / 32);
    // The gate needs a NON-EMPTY WINDOW (`hlen > 0`): the launch sizes the shared bitmap only when penalties
    // are on, so a caller handing over a history buffer with `penalty_last_n == 0` must not touch it.
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < bits_words; w += blockDim.x) penal_bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= 0 && hrow[i] < n_vocab)   // an id outside the vocabulary is never a candidate
                atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        __syncthreads();
    }
    auto hit_count = [&](int v) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    // `n_vocab` is the "no candidate" index: it loses every comparison to a real one, so a thread with no
    // elements contributes nothing rather than contributing a bogus zero.
    float bv = __int_as_float(0xff800000);   // -inf
    int best = n_vocab;
    for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
        if (s > bv) { bv = s; best = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) ((blockDim.x + 31) >> 5);
        float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        int wi = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        // A tie between two `-inf` candidates leaves `wi == n_vocab`, and the serial version answered 0.
        if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;
    }
}

#if !defined(__HIPCC__)
/// **THE SAME ARGMAX ON A THREAD-BLOCK CLUSTER (sm_90+, S19), FOR THE CALLS WITHOUT PENALTIES.**  One block per
/// token reads its 1 MB row (248,320 logits) on one SM with one load in flight per thread: latency-bound, 40 us per
/// call on an RTX 5070, for every verify window and every draft step.  Here a cluster of `kAmCtas` CTAs shares the
/// row, each thread keeps four loads in flight, and the CTAs' results meet in CTA 0's shared memory (distributed
/// shared memory): 6 us (decode_cluster_parity --bench).
///
/// The answer is a function of the row alone, so it is the one-block kernel's bit for bit: the LOWEST index whose value
/// is the largest non-NaN value above -inf (each thread walks its elements in ascending order with a strict `>`, and
/// every merge takes the larger value or, on equality, the smaller index - an order-free rule), and 0 when there is
/// none (all -inf / NaN), as there.  NaN never wins a `>`.
///
/// Barriers: a relaxed cluster arrive at entry, waited before the remote store (CTA 0 must be running); each CTA's
/// result goes to slot `rank` of CTA 0, released by the next arrive; CTAs 1.. then exit (a cluster wait counts the
/// threads that have not exited) and CTA 0 waits, reads its own slots, and writes the token.
constexpr int kAmCtas = 8;      // CTAs per token (the portable cluster size)
constexpr int kAmThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_AM_CLUSTER 1
#else
#define STRATA_AM_CLUSTER 0     // older targets: a trap, never launched (sample_greedy_cluster checks)
#endif
#if STRATA_AM_CLUSTER
__device__ __forceinline__ void am_take(float s, int v, float& bv, int& best) {
    if (s > bv) { bv = s; best = v; }
}
__device__ __forceinline__ void am_merge(float ov, int oi, float& bv, int& best) {
    if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
}
#endif
// grid (kAmCtas, n_tokens), cluster (kAmCtas, 1, 1), kAmThreads threads
__global__ void __launch_bounds__(kAmThreads) sampler_greedy_cluster_kernel(const float* __restrict__ logits,
                                                                            int n_vocab, int* __restrict__ out) {
#if STRATA_AM_CLUSTER
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float cv[kAmCtas];    // on CTA 0: each CTA's result
    __shared__ int ci[kAmCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const float* l = logits + (size_t) blockIdx.y * n_vocab;
    float bv = __int_as_float(0xff800000);   // -inf; `n_vocab` is "no candidate", as in sampler_greedy_kernel
    int best = n_vocab;
    constexpr int S = kAmCtas * kAmThreads;
    int v = (int) rank * kAmThreads + (int) threadIdx.x;
    for (; v + 3 * S < n_vocab; v += 4 * S) {   // four independent loads, then taken in ascending order
        const float x0 = l[v], x1 = l[v + S], x2 = l[v + 2 * S], x3 = l[v + 3 * S];
        am_take(x0, v, bv, best);
        am_take(x1, v + S, bv, best);
        am_take(x2, v + 2 * S, bv, best);
        am_take(x3, v + 3 * S, bv, best);
    }
    for (; v < n_vocab; v += S) am_take(l[v], v, bv, best);
    for (int off = 16; off > 0; off >>= 1)
        am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane];
        best = si[lane];
        for (int off = 16; off > 0; off >>= 1)
            am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");   // CTA 0 runs
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = best;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv = lane < kAmCtas ? cv[lane] : __int_as_float(0xff800000);
        best = lane < kAmCtas ? ci[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1)
            am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
        if (lane == 0) out[blockIdx.y] = (best < n_vocab) ? best : 0;
    }
#else
    (void) logits; (void) n_vocab; (void) out;
    __trap();
#endif
}
#endif  // !__HIPCC__

/// **THE SAMPLED PATH, ONE BLOCK PER TOKEN.**  The kernel below replaced a version that ran the whole chain
/// in ONE THREAD per token (`<<<ceil(T/64), 64>>>`, so a 4-token window fielded four threads): `top_k` alone
/// was `k` sequential scans of the vocabulary with an inner sweep over the already-taken list - 20 x 248,320
/// iterations of dependent work on one SM - and a verify window measured **1.6 s in the sampler**, which made
/// every temperature-bearing request ~30x slower than a greedy one.  The selection is `k` argmax rounds, and
/// an argmax over the vocabulary parallelises exactly like `sampler_greedy_kernel` (block over the vocab), so
/// the rounds run back to back inside a block-per-token launch: the per-token cost falls to
/// `k x n_vocab / 1024` plus `k` block reductions.
///
/// THE SEMANTICS ARE THE SERIAL ONES, EXACTLY.  Each round's argmax resolves ties to the LOWEST index (the
/// serial scan's strict `>` keeps the first maximum it meets), so the kept sequence - both its set and its
/// order - is unchanged; `top_p`'s cut reads that order in double arithmetic as before; temperature and the
/// Philox draw apply after the cut.  `sampler_parity` pins all of it against the host reference.
///
/// **KEPT AS THE REFERENCE, BEHIND `STRATA_OLD_SAMPLER=1`.**  Two costs remain in it: the `taken`
/// sweep is O(k) per logit per round, O(k^2 x n_vocab) per row (47 M shared-memory compares at k = 20, 500 M at
/// 64), and the double-precision tail runs on all 1,024 threads where one warp suffices - GeForce issues FP64 at
/// 1/64 of FP32.  The kernels after this one remove both and select the same list in the same order.
__global__ void sampler_kernel(const float* __restrict__ logits, int n_vocab, int n_tokens,
                               const int* __restrict__ history, int history_len, const SamplerParams p,
                               int* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const float* l = logits + (size_t) t * n_vocab;

    // Temperature is needed by BOTH stages below, so it is computed here; the chain still APPLIES it after
    // the truncation filters - the survivors are chosen on the raw logits and only then scaled.
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;

    // The penalty window is the last `penalty_last_n` entries of this row's history (disabled at this
    // launch: `sample_tokens` refuses a non-zero `penalty_last_n` without a history buffer).
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }

    // the membership bitmap, as in `sampler_greedy_kernel` - see the cost note there.  The gate needs an
    // NON-EMPTY WINDOW too: the launch sizes the bitmap only when penalties are on, so a caller that hands over
    // a stale history buffer with `penalty_last_n == 0` must not touch it.
    extern __shared__ unsigned int penal_bits[];
    const int bits_words = (int) ((n_vocab + 31) / 32);
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < bits_words; w += blockDim.x) penal_bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= 0 && hrow[i] < n_vocab)   // an id outside the vocabulary is never a candidate
                atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        __syncthreads();
    }
    auto hit_count = [&](int v) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    // top_k in 1..64 is taken as given; 0 ("off") and anything wider mean the widest shortlist the kernel
    // keeps, 64.  Every row writes out[t]: a verify window reads all of them.
    const int KMAX = 64;
    int k = (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX;
    if (k > n_vocab) k = n_vocab;

    // ---- top_k: k rounds of a block argmax over the not-yet-taken.  `sel_*` holds the kept ids and their
    // raw logits in selection order: descending by value, ties to the lower index, which is the order the
    // top_p cut below is defined over.
    __shared__ int sel_ids[KMAX];
    __shared__ float sel_logit[KMAX];
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int i = 0; i < k; ++i) {
        // `n_vocab` is the "no candidate" index: it loses every comparison to a real one (same convention as
        // the greedy kernel, whose tie rule this reduction shares).
        float bv = __int_as_float(0xff800000);   // -inf
        int best = n_vocab;
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            bool taken = false;
            for (int j = 0; j < i; ++j) if (sel_ids[j] == v) { taken = true; break; }
            if (taken) continue;
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
            if (s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
        if (lane == 0) { sv[warp] = bv; si[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            const int nw = (int) ((blockDim.x + 31) >> 5);
            float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { sel_ids[i] = (wi < n_vocab) ? wi : 0; sel_logit[i] = wv; }
        }
        __syncthreads();
    }

    // ---- top_p over the top_k list (penalised logits, descending as the selection produced them), then min_p,
    // then temperature and one Philox draw - llama.cpp's order (issue #53).  Every thread computes the same chain
    // redundantly over `sel_*` - the arithmetic is the serial kernel's, instruction for instruction - so they
    // agree on `pick` and thread 0 writes it.
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    const float tinv = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;   // moex: temp_first's scale
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i)
            sum += p.temp_first ? exp((double) (sel_logit[i] * tinv) - (double) (mx * tinv)) : exp((double) sel_logit[i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += (p.temp_first ? exp((double) (sel_logit[i] * tinv) - (double) (mx * tinv)) : exp((double) sel_logit[i] - (double) mx)) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    // ---- min_p on top_p's survivors: the descending prefix whose probability is at least `min_p` of the top
    // token's.  In logit space the threshold is `sel_logit[0] + logf(min_p)` - equivalent to `p >= min_p * p_max`
    // without the overflow an exp of raw logits risks.  0 disables, and the head itself always survives
    // (`expf(0) == 1 >= min_p` for min_p in 0..1), so the count never reaches zero.
    if (p.min_p > 0.0f) {
        if (p.temp_first) {   // moex: p_i >= min_p * p_max over softmax(logits / T)
            const float thresh = sel_logit[0] * tinv + logf(p.min_p);
            for (int i = 0; i < n_keep; ++i)
                if (sel_logit[i] * tinv < thresh) { n_keep = i; break; }
        } else {
            const float thresh = sel_logit[0] + logf(p.min_p);
            for (int i = 0; i < n_keep; ++i)
                if (sel_logit[i] < thresh) { n_keep = i; break; }
        }
    }
    // temperature only: the penalties were applied once, before the selection (issue #53: they were applied a
    // second time here, after the temperature scaling - llama.cpp's chain has one penalties stage)
    auto scaled = [&](int i) { return sel_logit[i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += exp((double) scaled(i) - (double) smx);
    int pick = sel_ids[n_keep - 1];
    if (p.gumbel) {
        double best = -1.0;
        for (int i = 0; i < n_keep; ++i) {
            const double r = exp((double) scaled(i) - (double) smx) / sum /
                             gumbel_exp(p.seed, p.counter + (uint64_t) t, (uint32_t) sel_ids[i]);
            if (r > best) { best = r; pick = sel_ids[i]; }
        }
    } else {
        const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
        double cum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            cum += exp((double) scaled(i) - (double) smx) / sum;
            if ((double) u < cum) { pick = sel_ids[i]; break; }
        }
    }
    if (threadIdx.x == 0) out[t] = pick;
}

// ---- the same list, in the same order, without the `taken` sweep ----
//
// THE SELECTION ORDER.  `sampler_kernel`'s rounds rank a candidate (value, id) before (value', id') when value >
// value', or value == value' and id < id' - each thread's ascending scan keeps the first maximum it meets (strict
// `>`), and the reductions resolve a tie to the lower id.  That is a strict total order (-0 and +0 compare equal and
// fall to the id, as there), so round i picks the i-th logit of the order.  NaN and -inf are never picked (`s > bv`
// from -inf fails); a round that finds nothing yields the SENTINEL (-inf, n_vocab), stored as id 0.

constexpr int kSelMax = 64;               // the widest top_k list, `sampler_kernel`'s KMAX
constexpr unsigned kFullMask = 0xFFFFFFFFu;

// top_k 1..64 as given; 0 ("off") and anything wider keep 64; never more than the vocabulary
__host__ __device__ __forceinline__ int sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

// (bv, bi) <- the first of (bv, bi) and (ov, oi) in the selection order
__device__ __forceinline__ void take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// The first of the warp's 32 candidates, left in EVERY lane.  An XOR butterfly is exact here: "the first of two" is
// associative and commutative in a strict total order (two lanes never hold different candidates that compare
// equal - an id is in one lane at most, and two sentinels are the same pair), so every lane ends with the same pair.
__device__ __forceinline__ void warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, bv, off);
        const int oi = __shfl_xor_sync(kFullMask, bi, off);
        take_first(bv, bi, ov, oi);
    }
}

/// **THE TAIL ON ONE WARP, WITH `sampler_kernel`'S ARITHMETIC.**  `sel_ids` / `sel_logit` (shared, `k` entries) are
/// the top_k list in selection order; the 32 lanes of one warp call this and lane 0 writes `out[t]`.  The old tail
/// ran on all 1,024 threads, each computing the same ~4k double `exp`s - FP64 issues at 1/64 of FP32 on GeForce.
/// Here the lanes share the `exp`s (one per entry, into `ex`) and then the quotients, and lane 0 alone runs the two
/// ORDERED sums and the two cumulative scans.  Every double is the one the old chain computed: the same `exp` of
/// the same argument, the sums in the same order, `cum += e / sum` with the same correctly rounded quotient - so
/// the cut, the survivors and the pick are the same.  (`n_keep == 0`, reachable only with min_p > 1, which the
/// callers clamp, read `sel_ids[-1]` in the old tail; it reads `sel_ids[0]` here.)
/// kProb (the coupled draft only): lane 0 also writes the pick's probability under the final distribution to
/// `*prob_out`.  The sampler's own calls take kProb = false, whose code is the tail above, unchanged.
template <bool kProb = false>
__device__ void sampled_tail_warp(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& p, int t,
                                  int* __restrict__ out, double* ex, float* prob_out = nullptr,
                                  const int32_t* __restrict__ sub_to_id = nullptr) {
    const int lane = (int) (threadIdx.x & 31);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        for (int i = lane; i < k; i += 32)   // moex: temp_first - the cut over softmax(logits / T)
            ex[i] = p.temp_first ? exp((double) (sel_logit[i] * inv_t) - (double) (mx * inv_t)) : exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0)
            for (int i = 0; i < k; ++i) sum += ex[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();                            // lane 0 has read every `ex` before it is overwritten
        for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
        __syncwarp();                            // `ex` is written again below
    }
    // min_p on top_p's survivors, as in `sampler_kernel` (every lane, the same float arithmetic)
    if (p.min_p > 0.0f) {
        if (p.temp_first) {   // moex: p_i >= min_p * p_max over softmax(logits / T)
            const float thresh = sel_logit[0] * inv_t + logf(p.min_p);
            for (int i = 0; i < n_keep; ++i)
                if (sel_logit[i] * inv_t < thresh) { n_keep = i; break; }
        } else {
            const float thresh = sel_logit[0] + logf(p.min_p);
            for (int i = 0; i < n_keep; ++i)
                if (sel_logit[i] < thresh) { n_keep = i; break; }
        }
    }
    // temperature, then one Philox draw
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) (sel_logit[i] * inv_t) - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    if (lane == 0) {
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        int pick = sel_ids[pi];
        if (p.gumbel) {
            double best = -1.0;
            for (int i = 0; i < n_keep; ++i) {
                const int id = sub_to_id != nullptr ? sub_to_id[sel_ids[i]] : sel_ids[i];
                const double r = ex[i] / gumbel_exp(p.seed, p.counter + (uint64_t) t, (uint32_t) id);
                if (r > best) { best = r; pick = sel_ids[i]; pi = i; }
            }
        } else {
            const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { pick = sel_ids[i]; pi = i; break; }
            }
        }
        out[t] = pick;
        if constexpr (kProb) *prob_out = n_keep > 0 ? (float) ex[pi] : 1.0f;
    }
}

/// **THE ONE-BLOCK SAMPLED PATH: `sampler_kernel` WITHOUT THE `taken` SWEEP.**  Round i's candidates are the logits
/// strictly AFTER round i-1's pick in the selection order, `s < prev_v || (s == prev_v && v > prev_i)`, which is
/// exactly the set `taken` left: the picks so far are the first i of the order, so what comes after the last one is
/// what has not been picked.  The round is then the same block argmax with the same tie rule, so the list is the
/// same list in the same order.  An empty round leaves (-inf, id 0) as before, and every round after it is empty
/// in both versions (nothing after -inf beats -inf).  O(k x n_vocab) per row instead of O(k^2 x n_vocab), then warp
/// 0 runs the tail.  `STRATA_SAMPLER_ONE_BLOCK=1`, and the fallback when the split path cannot run.
__global__ void __launch_bounds__(1024)
sampler_one_block_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                         int history_len, const SamplerParams p, int* __restrict__ out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;

    // the penalty window and its membership bitmap, exactly as in `sampler_kernel`
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    extern __shared__ unsigned int penal_bits[];
    const int bits_words = (int) ((n_vocab + 31) / 32);
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < bits_words; w += blockDim.x) penal_bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= 0 && hrow[i] < n_vocab)   // an id outside the vocabulary is never a candidate
                atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        __syncthreads();
    }
    auto hit_count = [&](int v) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    const int k = sampled_k(p.top_k, n_vocab);
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ float sv[32];
    __shared__ int si[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    for (int i = 0; i < k; ++i) {
        float bv = __int_as_float(0xff800000);   // -inf
        int best = n_vocab;
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
            if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            const int nw = (int) ((blockDim.x + 31) >> 5);
            float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { sel_ids[i] = (wi < n_vocab) ? wi : 0; sel_logit[i] = wv; }
        }
        __syncthreads();
        // An empty round leaves (-inf, 0): nothing comes after it, as nothing was left untaken.
        prev_v = sel_logit[i];
        prev_i = sel_ids[i];
    }
    if (warp != 0) return;
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

/// **THE WHOLE VOCABULARY (SamplerParams::full_vocab, moex).**  The release samples softmax(logits / T) over every token,
/// with no top_k or top_p cut (DeepSeek-V4.1's recommended temperature 1.0, top_p 1.0); the list path above keeps at
/// most 64.  An exact sample of softmax(s / T) is argmax_i (s_i / T - log E_i) with E_i ~ Exp(1) (Gumbel-max); E_i is
/// `gumbel_exp`'s noise keyed by (seed, counter + t, token id), so row t's pick is a function of its own logits and
/// position alone: a verify window's rows draw what single steps would (a draft changes the speed, never the output).
/// The logit bias and the penalties come first, as in the other paths; -inf and NaN are never picked; a tie goes to the
/// lower id (each thread scans its ids ascending with a strict `>`, the reduction prefers the lower id), and a row with
/// nothing pickable yields id 0, as the list path's sentinel does.  One block per row over the vocabulary.
__global__ void __launch_bounds__(1024)
sampler_full_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                    const SamplerParams p, int* __restrict__ out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    // the penalty window and its membership bitmap, exactly as in `sampler_one_block_kernel`
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    extern __shared__ unsigned int penal_bits[];
    const int bits_words = (int) ((n_vocab + 31) / 32);
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < bits_words; w += blockDim.x) penal_bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= 0 && hrow[i] < n_vocab) atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        __syncthreads();
    }
    const double inv_t = 1.0 / (double) p.temperature;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
        const int c = (use_bits && (penal_bits[v >> 5] & (1u << (v & 31)))) ? history_count(hrow, hlen, v) : 0;
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], c, p);
        if (!(s > -INFINITY)) continue;      // -inf and NaN: never picked
        // __dmul_rn / __dsub_rn: no FMA contraction, so the split kernels below compute the same g bit for bit
        const double g = __dsub_rn(__dmul_rn((double) s, inv_t), log(gumbel_exp(p.seed, p.counter + (uint64_t) t, (uint32_t) v)));
        if (g > bv) { bv = g; bi = v; }
    }
    __shared__ double sv[32];
    __shared__ int si[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int off = 16; off > 0; off >>= 1) {
        const double ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) ((blockDim.x + 31) >> 5);
        double wv = lane < nw ? sv[lane] : -HUGE_VAL;
        int wi = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            const double ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out[t] = wi < n_vocab ? wi : 0;
    }
}

/// moex (DSV41_BACKLOG #56): a logit's order-preserving 32-bit key (larger float, larger key; -0 just below +0)
__device__ __forceinline__ uint32_t nucleus_key(float s) {
    const uint32_t u = __float_as_uint(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// **THE WHOLE VOCABULARY, SPLIT (moex).**  sampler_full_kernel walks a row's 129,280 entries on one SM, two double-precision
/// logs each: ~2.8 ms a call on a 3080 (sampler_parity --bench), 6% of a warmed decode token.  Here block (b, t) takes the
/// Gumbel-max of row t's entries [b * kFullSpan, (b + 1) * kFullSpan) and sampler_full_merge_kernel the max over the blocks -
/// the same g of each entry (the same expressions, unfused), the same strict > over ascending ids in a thread and the same
/// lower-id tie rule everywhere: the same token as sampler_full_kernel, bit for bit, on every SM at once.  A block's penalty
/// bitmap covers its span only.  part: (t * n_blocks + b) * 2 int2s - the value's bits, then its id.
constexpr int kFullSpan = 4096, kFullThreads = 256;

__device__ __forceinline__ void full_pick(double& bv, int& bi, double ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

__global__ void __launch_bounds__(kFullThreads) sampler_full_part_kernel(const float* __restrict__ logits, int n_vocab,
                                                                         const int* __restrict__ history, int history_len,
                                                                         const SamplerParams p, int n_blocks, int2* __restrict__ part,
                                                                         const uint32_t* __restrict__ cut = nullptr) {
    const int b = blockIdx.x, t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int lo = b * kFullSpan, hi = min(n_vocab, lo + kFullSpan);
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    __shared__ unsigned int bits[kFullSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kFullSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= lo && hrow[i] < hi) atomicOr(&bits[(hrow[i] - lo) >> 5], 1u << ((hrow[i] - lo) & 31));
        __syncthreads();
    }
    const double inv_t = 1.0 / (double) p.temperature;
    const float inv_tf = 1.0f / p.temperature;
    const uint64_t ctr_t = p.counter + (uint64_t) t;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    float floor_f = -INFINITY;   // lower bound on warp's best g (updated after iter 0; strict skip keeps exact argmax)
    const uint32_t cut_t = cut ? cut[t] : 0u;   // moex (#56): the row's nucleus, a key (sampler_nuc_kernel<4>); 0: every token
    int iter = 0;
    for (int base = lo; base < hi; base += blockDim.x, ++iter) {
        const int v = base + (int) threadIdx.x;
        if (v < hi) {
            const int c = (use_bits && (bits[(v - lo) >> 5] & (1u << ((v - lo) & 31)))) ? history_count(hrow, hlen, v) : 0;
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], c, p);
            if (s > -INFINITY && nucleus_key(s) >= cut_t) {
                const uint64_t z = gumbel_hash(p.seed, ctr_t, (uint32_t) v);
                // Provably exact hash-bound skip of the two FP64 log() calls:
                // q = top 8 bits of z => u < (q + 1) / 256 => -log(-log(u)) < bound(q).
                // If sf + bound(q) + margin < floor_f <= best_g_in_warp, this token strictly cannot beat the block's maximum.
                bool can_skip = false;
                if (isfinite(floor_f)) {
                    const uint32_t q = (uint32_t) (z >> 56);
                    if (q < 254u) {
                        const float sf = s * inv_tf;
                        if (isfinite(sf) && fabsf(sf) < 1e30f) {
                            const float bound = q < 128u ? 0.38f : q < 230u ? 2.25f : 4.86f;
                            const float margin = fmaxf(fabsf(sf), 1.0f) * 1e-4f + 0.01f;
                            if (sf + bound + margin < floor_f) can_skip = true;
                        }
                    }
                }
                if (!can_skip) {
                    const double g = __dsub_rn(__dmul_rn((double) s, inv_t), log(gumbel_exp_from_z(z)));
                    if (g > bv) { bv = g; bi = v; }
                }
            }
        }
        // After iteration 0 (every lane has evaluated at most 1 token), share a rounded-down warp lower bound in FP32
        // so iterations 1..15 skip ~90-98% of FP64 log(-log(u)) calls (100% bit-exact!).
        // Loop runs over uniform block tiles so all 32 warp lanes converge on __shfl_xor_sync even when n_vocab % 32 != 0.
        if (iter == 0) {
            float lf = (bv > -HUGE_VAL && bv < HUGE_VAL) ? __double2float_rd(bv) : -INFINITY;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lf = fmaxf(lf, __shfl_xor_sync(0xFFFFFFFFu, lf, off));
            floor_f = lf;
        }
    }
    __shared__ double sv[kFullThreads / 32];
    __shared__ int si[kFullThreads / 32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int off = 16; off > 0; off >>= 1) full_pick(bv, bi, __shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, bi, off));
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        double wv = lane < kFullThreads / 32 ? sv[lane] : -HUGE_VAL;
        int wi = lane < kFullThreads / 32 ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) full_pick(wv, wi, __shfl_down_sync(0xFFFFFFFFu, wv, off), __shfl_down_sync(0xFFFFFFFFu, wi, off));
        if (lane == 0) {
            const long long bitsv = __double_as_longlong(wv);
            part[((size_t) t * n_blocks + b) * 2] = make_int2((int) (bitsv & 0xFFFFFFFFll), (int) (bitsv >> 32));
            part[((size_t) t * n_blocks + b) * 2 + 1] = make_int2(wi, 0);
        }
    }
}

__global__ void __launch_bounds__(32) sampler_full_merge_kernel(const int2* __restrict__ part, int n_blocks, int n_vocab,
                                                                int* __restrict__ out) {
    const int t = blockIdx.x, lane = (int) threadIdx.x;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    for (int b = lane; b < n_blocks; b += 32) {
        const int2 vb = part[((size_t) t * n_blocks + b) * 2], ib = part[((size_t) t * n_blocks + b) * 2 + 1];
        full_pick(bv, bi, __hiloint2double(vb.y, vb.x), ib.x);
    }
    for (int off = 16; off > 0; off >>= 1) full_pick(bv, bi, __shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, bi, off));
    if (lane == 0) out[t] = bi < n_vocab ? bi : 0;
}

/// **THE WHOLE VOCABULARY'S NUCLEUS (moex, DSV41_BACKLOG #56: full_vocab with top_p < 1).**  HF's and vLLM's top_p keeps the
/// smallest set of the likeliest tokens whose probabilities reach top_p - over every token, where the list path keeps 64.  The
/// probabilities are softmax(s / T') with T' = T under temp_first (vLLM's order) and 1 otherwise (llama.cpp's: the cut on the
/// raw logits), s the logit after the bias and the penalties, as the draw sees it.  The nucleus is a KEY: every token whose
/// nucleus_key is >= cut[t] (a tie at the edge keeps all of its tokens).  Each token's weight exp((s - max) / T') is a 40-bit
/// fixed-point integer (0 below 2^-41 of the likeliest token's), so every sum is exact and its order does not matter: a row's
/// cut depends on its own logits alone - a verify window's row cuts where a single step would.
///
/// Split over the GPU as the draw is (sampler_full_part_kernel's spans of kFullSpan ids): the spans' maxima, then a radix
/// select of four passes, 8 key bits each from the top - each pass a 256-bin histogram of the weights a span (warp-private
/// bins of 32-bit parts, native shared atomics; integer sums, so their order does not matter) for the ids inside the boundary
/// the passes before found.  Every block of a pass finds that boundary itself from the row's partial histograms (the same
/// integers, the same answer), so the passes need no grid-wide sync, only their launch order; block 0 writes the pass's
/// state for the next.  sampler_nuc_kernel<4> (one block a row) writes the full key.
constexpr int kNucBins = 256;
struct NucState {
    uint32_t prefix, mask;               // the key bits decided so far
    unsigned long long above, target;    // the mass above the boundary bin; the mass the nucleus must reach
};

/// the pass's boundary: thread i (of 256) sums bin i of the row's nb partial histograms; the boundary digit d is the largest
/// with above + mass(digits >= d) >= target, above' = above + mass(digits > d).  target 0: ceil(top_p x the total) (pass 1).
__device__ void nuc_decide(const unsigned long long* __restrict__ plane, int nb, unsigned long long above, unsigned long long target,
                           float top_p, int& digit, unsigned long long& above_out, unsigned long long& target_out) {
    __shared__ unsigned long long bins[kNucBins], suffix[kNucBins + 1];
    __shared__ int sh_digit;
    __shared__ unsigned long long sh_above, sh_target;
    const int i = (int) threadIdx.x, lane = i & 31, w = i >> 5;
    // eight independent sums, so the blocks' loads overlap (integers: any grouping is the same total)
    unsigned long long a16[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) a16[k] = 0ull;
    for (int b = 0; b < nb; b += 16) {
#pragma unroll
        for (int k = 0; k < 16; ++k)
            if (b + k < nb) a16[k] += plane[(size_t) (b + k) * kNucBins + i];
    }
    unsigned long long sb = 0ull;
#pragma unroll
    for (int k = 0; k < 16; ++k) sb += a16[k];
    bins[i] = sb;
    // the suffix sums (bins i .. 255): a warp's from its top lane down by shuffles, then the warps above it
    __shared__ unsigned long long wtot[kNucBins / 32];
    unsigned long long v = sb;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane + off < 32) v += o;
    }
    if (lane == 0) wtot[w] = v;
    __syncthreads();
    unsigned long long hi = 0ull;
    for (int k = w + 1; k < kNucBins / 32; ++k) hi += wtot[k];
    const unsigned long long suf = v + hi;
    suffix[i] = suf;
    if (i == 0) {
        suffix[kNucBins] = 0ull;
        unsigned long long tg = target;
        if (tg == 0ull) {
            const double want = ceil((double) top_p * (double) suf);   // (suf: the total, thread 0's suffix)
            tg = want < 1.0 ? 1ull : (unsigned long long) want;
        }
        sh_target = tg;
        sh_digit = 0;                     // (never left: the boundary bin always exists - the mass passed down reaches target)
        sh_above = above + suf - bins[0];
    }
    __syncthreads();
    const unsigned long long tg = sh_target;
    if (above + suffix[i] >= tg && above + suffix[i + 1] < tg) {
        sh_digit = i;
        sh_above = above + suffix[i + 1];
    }
    __syncthreads();
    digit = sh_digit;
    above_out = sh_above;
    target_out = tg;
}

/// a span's penalty bitmap (the history ids inside [lo, hi)) and its logits as the draw sees them - sampler_full_part_kernel's
struct NucSpan {
    const float* l;
    const int* hrow;
    int hlen, lo, hi;
    bool use_bits;
    __device__ float logit(int v, const unsigned int* bits, const SamplerParams& p) const {
        const int c = (use_bits && (bits[(v - lo) >> 5] & (1u << ((v - lo) & 31)))) ? history_count(hrow, hlen, v) : 0;
        return apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], c, p);
    }
};
__device__ NucSpan nuc_span(const float* logits, int n_vocab, const int* history, int history_len, const SamplerParams& p, int b,
                            int t, unsigned int* bits) {
    NucSpan sp;
    sp.l = logits + (size_t) t * n_vocab;
    sp.lo = b * kFullSpan;
    sp.hi = min(n_vocab, sp.lo + kFullSpan);
    sp.hrow = history ? history + (size_t) t * history_len : nullptr;
    sp.hlen = 0;
    if (sp.hrow) {
        sp.hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (sp.hlen < 0) sp.hlen = 0;
        sp.hrow += history_len - sp.hlen;   // the window is the TAIL
    }
    sp.use_bits = sp.hrow != nullptr && sp.hlen > 0;
    if (sp.use_bits) {
        for (int w = threadIdx.x; w < kFullSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < sp.hlen; i += blockDim.x)
            if (sp.hrow[i] >= sp.lo && sp.hrow[i] < sp.hi) atomicOr(&bits[(sp.hrow[i] - sp.lo) >> 5], 1u << ((sp.hrow[i] - sp.lo) & 31));
        __syncthreads();
    }
    return sp;
}

/// pass 0 of the nucleus: each span's largest pickable logit (exact in any order)
__global__ void __launch_bounds__(kFullThreads) sampler_nuc_max_kernel(const float* __restrict__ logits, int n_vocab,
                                                                       const int* __restrict__ history, int history_len,
                                                                       const SamplerParams p, int nb, float* __restrict__ partmax) {
    const int b = blockIdx.x, t = blockIdx.y;
    __shared__ unsigned int bits[kFullSpan / 32];
    const NucSpan sp = nuc_span(logits, n_vocab, history, history_len, p, b, t, bits);
    float m = -INFINITY;
    for (int v = sp.lo + (int) threadIdx.x; v < sp.hi; v += blockDim.x) m = fmaxf(m, sp.logit(v, bits, p));
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    __shared__ float red[kFullThreads / 32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float r = red[0];
        for (int w = 1; w < kFullThreads / 32; ++w) r = fmaxf(r, red[w]);
        partmax[(size_t) t * nb + b] = r;
    }
}

/// pass PASS (0-3) of the radix select: the boundary of the pass before (PASS >= 1), then this span's histogram of the next 8
/// key bits for the ids inside it; PASS 4 (one block a row): the last boundary, the row's cut.  plane_in / plane_out: the row's
/// nb x 256 partial histograms at (t * nb + b) * 256; st: the states after passes 1-3, [pass - 1][t].
template <int PASS>
__global__ void __launch_bounds__(kFullThreads) sampler_nuc_kernel(const float* __restrict__ logits, int n_vocab,
                                                                   const int* __restrict__ history, int history_len,
                                                                   const SamplerParams p, int nb, const float* __restrict__ partmax,
                                                                   const unsigned long long* __restrict__ plane_in,
                                                                   unsigned long long* __restrict__ plane_out,
                                                                   NucState* __restrict__ st, uint32_t* __restrict__ cut) {
    const int b = blockIdx.x, t = blockIdx.y, R = gridDim.y;
    uint32_t prefix = 0u, mask = 0u;
    if constexpr (PASS >= 1) {   // the boundary the pass before found, from its partial histograms (every block alike)
        const NucState prev = PASS >= 2 ? st[(size_t) (PASS - 2) * R + t] : NucState{0u, 0u, 0ull, 0ull};
        int digit;
        unsigned long long above, target;
        nuc_decide(plane_in + (size_t) t * nb * kNucBins, nb, prev.above, prev.target, p.top_p, digit, above, target);
        const int sh_prev = 24 - 8 * (PASS - 1);
        prefix = prev.prefix | ((uint32_t) digit << sh_prev);
        mask = prev.mask | (255u << sh_prev);
        if constexpr (PASS == 4) {
            if (threadIdx.x == 0) cut[t] = prefix;
            return;
        } else {
            if (b == 0 && threadIdx.x == 0) st[(size_t) (PASS - 1) * R + t] = NucState{prefix, mask, above, target};
        }
    }
    if constexpr (PASS < 4) {
    __shared__ unsigned int bits[kFullSpan / 32];
    const NucSpan sp = nuc_span(logits, n_vocab, history, history_len, p, b, t, bits);
    // the row's largest logit: the spans' maxima reduced by the block at once (max is exact in any order)
    __shared__ float mred[kFullThreads / 32];
    float m = -INFINITY;
    for (int k = (int) threadIdx.x; k < nb; k += blockDim.x) m = fmaxf(m, partmax[(size_t) t * nb + k]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if ((threadIdx.x & 31) == 0) mred[threadIdx.x >> 5] = m;
    __syncthreads();
    m = mred[0];
    for (int k = 1; k < kFullThreads / 32; ++k) m = fmaxf(m, mred[k]);
    const float c = p.temp_first ? 1.0f / p.temperature : 1.0f;
    const int shift = 24 - 8 * PASS;
    // warp-private histograms of the weights in three 14-bit parts (a warp bins <= 512 ids: each part's sum fits 32 bits), so the
    // lanes add with native 32-bit shared atomics; the parts are joined exactly afterwards
    __shared__ unsigned int wh[kFullThreads / 32][3][kNucBins];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int k = lane; k < 3 * kNucBins; k += 32) (&wh[warp][0][0])[k] = 0u;
    __syncwarp();
    // a lane's kSteps logits loaded first (their loads in flight together), then binned a warp-step at a time
    constexpr int kSteps = kFullSpan / kFullThreads;
    float lv[kSteps];
#pragma unroll
    for (int k = 0; k < kSteps; ++k) {
        const int v = sp.lo + warp * 32 + k * kFullThreads + lane;
        lv[k] = v < sp.hi ? sp.logit(v, bits, p) : -INFINITY;
    }
    if (m > -INFINITY)
#pragma unroll
        for (int k = 0; k < kSteps; ++k) {
            unsigned long long wq = 0ull;
            uint32_t bin = (uint32_t) kNucBins;
            {
                const float s = lv[k];
                if (s > -INFINITY) {
                    const uint32_t key = nucleus_key(s);
                    if ((key & mask) == prefix) {
                        // (s - m) c <= 0: a weight in (0, 1] as 40-bit fixed point; +inf logits weigh 1 each (m is +inf then)
                        const float w = isinf(s) ? 1.0f : __expf(__fmul_rn(__fsub_rn(s, m), c));
                        wq = __float2ull_rn(__fmul_rn(w, 1099511627776.0f));
                        if (wq != 0ull) bin = (key >> shift) & 255u;
                    }
                }
            }
            if (bin < (uint32_t) kNucBins) {   // (wq <= 2^40: the parts 14, 14 and 13 bits)
                atomicAdd(&wh[warp][0][bin], (unsigned) (wq & 0x3FFFull));
                atomicAdd(&wh[warp][1][bin], (unsigned) ((wq >> 14) & 0x3FFFull));
                atomicAdd(&wh[warp][2][bin], (unsigned) (wq >> 28));
            }
        }
    __syncthreads();
    unsigned long long sum = 0ull;
    for (int w = 0; w < kFullThreads / 32; ++w)
        sum += (unsigned long long) wh[w][0][threadIdx.x] + ((unsigned long long) wh[w][1][threadIdx.x] << 14) +
               ((unsigned long long) wh[w][2][threadIdx.x] << 28);
    plane_out[((size_t) t * nb + b) * kNucBins + threadIdx.x] = sum;
    }
}

// ---- THE SPLIT top_k.  `sampler_kernel` and the one-block kernel keep a row on ONE SM of 170 (5090) and walk its
// 248,320 logits k times.  Here a warp keeps the top_k of 1,024 logits held in registers, four warps make a block of
// 4,096 logits that merges their lists, and a row is 61 such blocks over the whole GPU; one warp per row then
// merges the 61 lists and runs the tail.  Exact, because the first k of a union are within the first k of each part
// and a merge of ordered lists is ordered - the selection order being a strict total order (above).
constexpr int kSplitPerLane = 32;                               // logits per lane, in registers
constexpr int kSplitWarpSpan = 32 * kSplitPerLane;              // 1,024 logits per warp
constexpr int kSplitWarps = 4;
constexpr int kSplitBlockSpan = kSplitWarps * kSplitWarpSpan;   // 4,096 logits per block
constexpr int kSplitMaxBlocks = 64;                             // lists the merge holds: n_vocab <= 262,144
constexpr int kSplitMaxRows = 64;                               // rows per split launch (the scratch's bound)

/// Merge `nl` (<= 64) lists of `k` candidates - list L at `lists[L * stride]`, each in the selection order and
/// padded with sentinels - into their first `k`: `sink(i, value, id)` runs in every lane for i = 0..k-1 with the
/// same pair.  Lane owns lists `lane` and `lane + 32`; a round takes the first of all heads and advances the list
/// it came from.  An id is in one list at most (the lists cover disjoint logits), so exactly one head matches.
template <typename Sink>
__device__ __forceinline__ void warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                 Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        take_first(bv, bi, hv[1], hi[1]);
        warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000);
                }
            }
        }
    }
}

/// **SPLIT STAGE 1: THE top_k OF EACH 4,096-LOGIT BLOCK.**  Grid (blocks per row, rows), 128 threads.  Each warp
/// loads its 1,024 penalised logits once into registers (lane + 32 j: every load is one coalesced 128-byte line)
/// and runs `k` warp-argmax rounds over them with the threshold of `sampler_one_block_kernel` - no shared memory
/// and no block barrier per round.  Warp 0 then merges the four warp lists into the block's list in `cand`
/// (row-major: row t, block b, entry i at `(t * n_blocks + b) * k + i`, as (id, value bits)).
__global__ void __launch_bounds__(kSplitWarps * 32)
sampler_split_part_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                          int history_len, const SamplerParams p, int k, int n_blocks, int2* __restrict__ cand) {
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kSplitBlockSpan;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    // The membership bitmap of THIS BLOCK'S 4,096 logits (512 bytes, not the vocabulary's 31 KB): the same test,
    // and a hit pays the same exact count over the whole window.
    __shared__ unsigned int bits[kSplitBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kSplitBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kSplitBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }

    // This warp's logits, penalised: `apply_penalties` with a zero count returns the logit unchanged, so only the
    // bitmap's hits go through it.  Past the vocabulary: -inf, which no round picks.
    const int lo = blo + warp * kSplitWarpSpan;
    float s[kSplitPerLane];
#pragma unroll
    for (int j = 0; j < kSplitPerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? (p.logit_bias ? l[v] + p.logit_bias[v] : l[v]) : __int_as_float(0xff800000);
    }
    if (use_bits) {
#pragma unroll
        for (int j = 0; j < kSplitPerLane; ++j) {
            const int v = lo + 32 * j + lane, b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31))))
                s[j] = apply_penalties(s[j], history_count(hrow, hlen, v), p);
        }
    }

    __shared__ int2 wl[kSplitWarps][kSelMax];
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        // two chains (even and odd j), each walked in ascending id with a strict `>`, so each keeps its first in
        // the order; `take_first` then orders the two
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSplitPerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= n_vocab) break;                // the same in every lane: nothing left in these 1,024 logits
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);   // sentinels
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + ((size_t) t * n_blocks + blockIdx.x) * k;
        warp_merge_lists(&wl[0][0], kSplitWarps, kSelMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

/// **SPLIT STAGE 2: ONE WARP PER ROW MERGES THE BLOCK LISTS, THEN RUNS THE TAIL.**  The row's lists (at most 64 x
/// 64 entries, 32 KB) are copied to shared memory, merged into the row's top_k list, and `sampled_tail_warp` picks.
__global__ void __launch_bounds__(32)
sampler_split_merge_kernel(const int2* __restrict__ cand, int n_blocks, int n_vocab, const SamplerParams p, int k,
                           int* __restrict__ out) {
    const int t = blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    const int2* src = cand + (size_t) t * n_blocks * k;
    for (int e = lane; e < n_blocks * k; e += 32) lists[e] = src[e];
    __syncwarp();
    warp_merge_lists(lists, n_blocks, k, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < n_vocab ? id : 0; sel_logit[i] = v; }
    });
    __syncwarp();
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
}

// ---- COUPLED DRAFT SAMPLING (include/strata/core/coupled_draft.hpp): the MTP draft layer samples its draft with the
// target's chain and the target's Philox draw.  Everything that varies per request or per round - the chain's
// parameters, the seed, the counter (from the cell's step record), the penalty history - is read from DEVICE memory:
// these kernels are captured into the drafter's round/step graphs.  One row, `nv` logits: the draft head's
// vocabulary subset (rt/draft_vocab.bin) or the whole vocabulary; `sub_to_id` maps a subset index to its token id.

/// The round's inputs: the request's SamplerParams and the history base (the last h slots before `cap`), from
/// mapped host memory into the device copies the chain's kernels read.
__global__ void coupled_stage_kernel(const SamplerParams* __restrict__ mp, const int* __restrict__ mh,
                                     SamplerParams* __restrict__ dp, int* __restrict__ ring, int cap, int gumbel) {
    const volatile int* s = (const volatile int*) mp;
    int* d = (int*) dp;
    for (int i = threadIdx.x; i < (int) (sizeof(SamplerParams) / sizeof(int)); i += blockDim.x) d[i] = s[i];
    __syncthreads();                                   // the word holding `gumbel` was just copied
    if (threadIdx.x == 0) dp->gumbel = gumbel != 0;
    const int h = strata::core::coupled_hist_len(((const volatile SamplerParams*) mp)->penalty_last_n, cap);
    const volatile int* vh = (const volatile int*) mh;
    for (int i = cap - h + (int) threadIdx.x; i < cap; i += blockDim.x) ring[i] = vh[i];
}

/// The penalties, applied in place to the draft logits before the selection - the target applies the same
/// `apply_penalties` to the same token with the same count over the same window before its own.  Draft j's window
/// is the ring's [cap + j - h, cap + j): the base plus drafts 0 .. j-1.  A history token outside the draft head's
/// subset has no logit here.  Each distinct token is penalised once: the entry whose `atomicOr` sets its bit does it.
__global__ void coupled_penalize_kernel(float* __restrict__ logits, int nv, const int* __restrict__ id_to_sub,
                                        int id_vocab, const SamplerParams* __restrict__ dp, const int* __restrict__ ring,
                                        int cap, int j) {
    const SamplerParams p = *dp;
    const int h = strata::core::coupled_hist_len(p.penalty_last_n, cap);
    if (h <= 0) return;
    const int* hrow = ring + strata::core::coupled_hist_start(cap, j, h);
    if (h <= 256) {
        // Fast path for normal penalty windows (h <= 256): avoid zeroing the 16 KB full-vocab bitmap.
        __shared__ int sh_s[256];
        if ((int) threadIdx.x < h) {
            const int v = hrow[threadIdx.x];
            int s = -1;
            if (v >= 0 && v < id_vocab) {
                s = id_to_sub != nullptr ? id_to_sub[v] : v;
                if (s < 0 || s >= nv) s = -1;
            }
            sh_s[threadIdx.x] = s;
        }
        __syncthreads();
        if ((int) threadIdx.x < h) {
            const int s = sh_s[threadIdx.x];
            if (s >= 0) {
                bool first = true;
                for (int k = 0; k < (int) threadIdx.x; ++k)
                    if (sh_s[k] == s) { first = false; break; }
                if (first) logits[s] = apply_penalties(logits[s], history_count(hrow, h, hrow[threadIdx.x]), p);
            }
        }
        return;
    }
    extern __shared__ unsigned int seen[];
    const int words = (nv + 31) / 32;
    for (int w = threadIdx.x; w < words; w += blockDim.x) seen[w] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const int v = hrow[i];
        if (v < 0 || v >= id_vocab) continue;
        const int s = id_to_sub != nullptr ? id_to_sub[v] : v;
        if (s < 0 || s >= nv) continue;
        const unsigned bit = 1u << (s & 31);
        if (atomicOr(&seen[s >> 5], bit) & bit) continue;
        logits[s] = apply_penalties(logits[s], history_count(hrow, h, v), p);
    }
}

/// Stage 1 of coupled draft sampling: dynamically dispatches per-request inside CUDA graphs.
/// When full_vocab && top_p >= 1 && min_p <= 0 && !greedy && temperature > 0 (e.g. DeepSeek-V4.1 temp=1.0),
/// runs a 1-pass full-vocab Gumbel-max + block softmax normalizer (exact full-vocab coupling with target,
/// skipping the 64-pass selection sort completely). Otherwise - or without `whole` (coupled_full_on) - runs the exact
/// top-kpart block selection.
__global__ void __launch_bounds__(kSplitWarps * 32)
coupled_part_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ sub_to_id,
                    const SamplerParams* __restrict__ dp, const int* __restrict__ step_rec,
                    int k, int n_blocks, int2* __restrict__ cand, bool whole) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kSplitBlockSpan;
    const int lo = blo + warp * kSplitWarpSpan;
    const SamplerParams p = *dp;

    float s[kSplitPerLane];
#pragma unroll
    for (int j = 0; j < kSplitPerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? logits[v] : __int_as_float(0xff800000);
    }

    if (whole && p.full_vocab && p.top_p >= 1.0f && p.min_p <= 0.0f && !p.greedy && p.temperature > 0.0f && k >= 3) {
        const double inv_t = 1.0 / (double) p.temperature;
        const float inv_tf = 1.0f / p.temperature;
        const uint64_t ctr = strata::core::coupled_draft_counter((int64_t) step_rec[0]);
        double bv = -HUGE_VAL;
        int bi = n_vocab;
        float b_logit = __int_as_float(0xff800000);
        float lmax = __int_as_float(0xff800000);
        float floor_f = -INFINITY;
#pragma unroll
        for (int j = 0; j < kSplitPerLane; ++j) {
            const int v = lo + 32 * j + lane;
            const float sv = s[j];
            if (sv > lmax) lmax = sv;
            if (v < n_vocab && sv > -INFINITY) {
                const int tok_id = sub_to_id != nullptr ? sub_to_id[v] : v;
                const uint64_t z = gumbel_hash(p.seed, ctr, (uint32_t) tok_id);
                bool can_skip = false;
                if (isfinite(floor_f)) {
                    const uint32_t q = (uint32_t) (z >> 56);
                    if (q < 254u) {
                        const float sf = sv * inv_tf;
                        if (isfinite(sf) && fabsf(sf) < 1e30f) {
                            const float bound = q < 128u ? 0.38f : q < 230u ? 2.25f : 4.86f;
                            const float margin = fmaxf(fabsf(sf), 1.0f) * 1e-4f + 0.01f;
                            if (sf + bound + margin < floor_f) can_skip = true;
                        }
                    }
                }
                if (!can_skip) {
                    const double g = __dsub_rn(__dmul_rn((double) sv, inv_t), log(gumbel_exp_from_z(z)));
                    if (g > bv) { bv = g; bi = v; b_logit = sv; }
                }
            }
            if (j == 0) {
                float lf = (bv > -HUGE_VAL && bv < HUGE_VAL) ? __double2float_rd(bv) : -INFINITY;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) lf = fmaxf(lf, __shfl_xor_sync(kFullMask, lf, off));
                floor_f = lf;
            }
        }
        // Reduce block max logit for numerically stable block softmax sum (from registers, 0 extra DRAM reads)
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(kFullMask, lmax, off));
        __shared__ float sm_max[kSplitWarps];
        __shared__ float sm_bmax;
        if (lane == 0) sm_max[warp] = lmax;
        __syncthreads();
        if (warp == 0) {
            float m = lane < kSplitWarps ? sm_max[lane] : __int_as_float(0xff800000);
            for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(kFullMask, m, off));
            if (lane == 0) sm_bmax = m;
        }
        __syncthreads();
        const float bmax = sm_bmax;
        float bsum = 0.0f;
        if (bmax > -INFINITY) {
#pragma unroll
            for (int j = 0; j < kSplitPerLane; ++j) {
                const float sv = s[j];
                if (sv > -INFINITY) bsum += __expf((sv - bmax) * inv_tf);
            }
        }
        for (int off = 16; off > 0; off >>= 1) bsum += __shfl_down_sync(kFullMask, bsum, off);
        for (int off = 16; off > 0; off >>= 1) {
            const double ov = __shfl_down_sync(kFullMask, bv, off);
            const int oi = __shfl_down_sync(kFullMask, bi, off);
            const float ol = __shfl_down_sync(kFullMask, b_logit, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; b_logit = ol; }
        }
        __shared__ double sv_w[kSplitWarps];
        __shared__ int si_w[kSplitWarps];
        __shared__ float sl_w[kSplitWarps];
        __shared__ float ss_w[kSplitWarps];
        if (lane == 0) { sv_w[warp] = bv; si_w[warp] = bi; sl_w[warp] = b_logit; ss_w[warp] = bsum; }
        __syncthreads();
        if (warp == 0) {
            double wv = lane < kSplitWarps ? sv_w[lane] : -HUGE_VAL;
            int wi = lane < kSplitWarps ? si_w[lane] : n_vocab;
            float wl = lane < kSplitWarps ? sl_w[lane] : __int_as_float(0xff800000);
            float ws = lane < kSplitWarps ? ss_w[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                const double ov = __shfl_down_sync(kFullMask, wv, off);
                const int oi = __shfl_down_sync(kFullMask, wi, off);
                const float ol = __shfl_down_sync(kFullMask, wl, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wl = ol; }
                ws += __shfl_down_sync(kFullMask, ws, off);
            }
            if (lane == 0) {
                int2* dst = cand + (size_t) blockIdx.x * k;
                const long long bitsv = __double_as_longlong(wv);
                dst[0] = make_int2((int) (bitsv & 0xFFFFFFFFll), (int) (bitsv >> 32));
                dst[1] = make_int2(wi, __float_as_int(wl));
                dst[2] = make_int2(__float_as_int(bmax), __float_as_int(ws));
            }
        }
        return;
    }

    __shared__ int2 wl[kSplitWarps][kSelMax];
    float prev_v = __int_as_float(0x7f800000);
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSplitPerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= n_vocab) break;
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + (size_t) blockIdx.x * k;
        warp_merge_lists(&wl[0][0], kSplitWarps, kSelMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

/// The merge of `sampler_split_merge_kernel` (lists of `kpart` entries, the request's top_k taken from them), then
/// `sampled_tail_warp` with the counter of the row that will verify this draft.  Lane 0 maps the pick to its token
/// id, writes it and its probability, and appends it to the ring for the next draft's penalty window.
__global__ void __launch_bounds__(32)
coupled_merge_kernel(const int2* __restrict__ cand, int n_blocks, int nv, int kpart,
                     const SamplerParams* __restrict__ dp, const int* __restrict__ step_rec,
                     const int* __restrict__ sub_to_id, int* __restrict__ ring, int cap, int j, int* __restrict__ out_id,
                     float* __restrict__ out_prob, bool whole) {
    const int lane = (int) threadIdx.x;
    SamplerParams p = *dp;
    p.counter = strata::core::coupled_draft_counter((int64_t) step_rec[0]);
    if (whole && p.full_vocab && p.top_p >= 1.0f && p.min_p <= 0.0f && !p.greedy && p.temperature > 0.0f && kpart >= 3) {
        // the blocks' winners and sums, a block or two a lane (coupled_draft_sample launches at most kSplitMaxBlocks)
        static_assert(kSplitMaxBlocks <= 64, "coupled_merge_kernel: a lane takes two blocks");
        const float inv_tf = 1.0f / p.temperature;
        double bv = -HUGE_VAL;
        int bi = nv;
        float bl = __int_as_float(0xff800000);
        float bm0 = __int_as_float(0xff800000), bs0 = 0.0f;
        float bm1 = __int_as_float(0xff800000), bs1 = 0.0f;
        if (lane < n_blocks) {
            const int2* c = cand + (size_t) lane * kpart;
            const double ov = __hiloint2double(c[0].y, c[0].x);
            const int oi = c[1].x;
            const float ol = __int_as_float(c[1].y);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            bm0 = __int_as_float(c[2].x);
            bs0 = __int_as_float(c[2].y);
        }
        if (lane + 32 < n_blocks) {
            const int2* c = cand + (size_t) (lane + 32) * kpart;
            const double ov = __hiloint2double(c[0].y, c[0].x);
            const int oi = c[1].x;
            const float ol = __int_as_float(c[1].y);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            bm1 = __int_as_float(c[2].x);
            bs1 = __int_as_float(c[2].y);
        }
        float gmax = fmaxf(bm0, bm1);
        for (int off = 16; off > 0; off >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(kFullMask, gmax, off));
        float gsum = 0.0f;
        if (gmax > -INFINITY) {
            if (bm0 > -INFINITY) gsum += bs0 * __expf((bm0 - gmax) * inv_tf);
            if (bm1 > -INFINITY) gsum += bs1 * __expf((bm1 - gmax) * inv_tf);
        }
        for (int off = 16; off > 0; off >>= 1) {
            const double ov = __shfl_down_sync(kFullMask, bv, off);
            const int oi = __shfl_down_sync(kFullMask, bi, off);
            const float ol = __shfl_down_sync(kFullMask, bl, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            gsum += __shfl_down_sync(kFullMask, gsum, off);
        }
        if (lane == 0) {
            const int s = bi < nv ? bi : 0;
            const int id = sub_to_id != nullptr ? sub_to_id[s] : s;
            const float pr = (gsum > 0.0f && bl > -INFINITY && gmax > -INFINITY)
                                 ? (__expf((bl - gmax) * inv_tf) / gsum)
                                 : 1.0f;
            *out_id = id;
            *out_prob = pr;
            ring[cap + j] = id;
        }
        return;
    }
    // moex: a target that samples the whole vocabulary (sampler_full_kernel) picks by Gumbel-max keyed by (seed, counter, id):
    // the draft takes the same noise over its list, or its pick (inverse-CDF on another uniform) would not be coupled to it
    if (p.full_vocab && p.top_p >= 1.0f && p.min_p <= 0.0f) p.gumbel = true;
    const int k = sampled_k(p.top_k, nv);    // <= kpart: the first k of a union lie in the first k of each list
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ int pick[1];
    __shared__ float prob[1];
    for (int e = lane; e < n_blocks * kpart; e += 32) lists[e] = cand[e];
    __syncwarp();
    warp_merge_lists(lists, n_blocks, kpart, k, nv, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < nv ? id : 0; sel_logit[i] = v; }
    });
    __syncwarp();
    if (p.greedy || p.temperature <= 0.0f) {   // never launched for greedy requests; the argmax, defensively
        if (lane == 0) { pick[0] = sel_ids[0]; prob[0] = 1.0f; }
    } else {
        sampled_tail_warp<true>(sel_ids, sel_logit, k, p, 0, pick, ex, prob, sub_to_id);
    }
    __syncwarp();
    if (lane == 0) {
        const int s = pick[0];
        const int id = sub_to_id != nullptr ? sub_to_id[s] : s;
        *out_id = id;
        *out_prob = prob[0];
        ring[cap + j] = id;
    }
}

// ---- PROBABILISTIC DRAFT ACCEPTANCE (include/strata/core/spec_prob.hpp, STRATA_SPEC_PROB=1) ----
//
// `sampled_probs_warp` is `sampled_tail_warp`'s chain without the pick: the same arithmetic instruction for
// instruction (top_p's cut in double over the top_k list, min_p's threshold in logit space, temperature, the two
// ordered sums), leaving the row's probabilities in `ex[0 .. n_keep)` and returning n_keep in every lane.  It is a
// copy, not a refactor, so the sampler's own kernels keep their SASS.
__device__ int sampled_probs_warp(const float* sel_logit, int k, const SamplerParams& p, double* ex) {
    const int lane = (int) (threadIdx.x & 31);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        for (int i = lane; i < k; i += 32)   // moex: temp_first - the cut over softmax(logits / T)
            ex[i] = p.temp_first ? exp((double) (sel_logit[i] * inv_t) - (double) (mx * inv_t)) : exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0)
            for (int i = 0; i < k; ++i) sum += ex[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
        __syncwarp();
    }
    if (p.min_p > 0.0f) {
        if (p.temp_first) {   // moex: as sampled_tail_warp
            const float thresh = sel_logit[0] * inv_t + logf(p.min_p);
            for (int i = 0; i < n_keep; ++i)
                if (sel_logit[i] * inv_t < thresh) { n_keep = i; break; }
        } else {
            const float thresh = sel_logit[0] + logf(p.min_p);
            for (int i = 0; i < n_keep; ++i)
                if (sel_logit[i] < thresh) { n_keep = i; break; }
        }
    }
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) (sel_logit[i] * inv_t) - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    return n_keep;
}

/// The drafter's last kernel in probabilistic mode (replaces `coupled_merge_kernel`): the merge of the draft head's
/// block lists, the chain's distribution q over them, ONE draw from q with the drafter's own Philox stream
/// (counter = the verifying row's position | kSpecCtrDraft - not the verifier's uniform), and q itself - the
/// (token id, probability) list - into `qrow` (kSpecQStride int32: ids, -1 terminated, then float bits).  The draft's
/// id goes to *out_id and the ring, its probability under q to *out_prob (`--spec-min-p` gates on it).
__global__ void __launch_bounds__(32)
spec_draft_merge_kernel(const int2* __restrict__ cand, int n_blocks, int nv, int kpart,
                        const SamplerParams* __restrict__ dp, const int* __restrict__ step_rec,
                        const int* __restrict__ sub_to_id, int* __restrict__ ring, int cap, int j,
                        int* __restrict__ out_id, float* __restrict__ out_prob, int* __restrict__ qrow, int gate_pick, float tscale) {
    const int lane = (int) threadIdx.x;
    SamplerParams p = *dp;
    p.temperature *= tscale;   // 1 unless STRATA_SPEC_PROB_DT: any q is valid, a sharper one may be kept more often
    const int k = sampled_k(p.top_k, nv);
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ int pick[1];
    __shared__ float prob[1];
    for (int e = lane; e < n_blocks * kpart; e += 32) lists[e] = cand[e];
    __syncwarp();
    warp_merge_lists(lists, n_blocks, kpart, k, nv, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < nv ? id : 0; sel_logit[i] = v; }
    });
    __syncwarp();
    int n_keep = 1;
    if (p.greedy || p.temperature <= 0.0f) {   // never launched for greedy requests; the argmax as a point mass
        if (lane == 0) { pick[0] = 0; prob[0] = 1.0f; ex[0] = 1.0; }
        __syncwarp();
    } else {
        n_keep = sampled_probs_warp(sel_logit, k, p, ex);
        if (lane == 0) {
            const float u = philox_uniform(p.seed, strata::core::coupled_draft_counter((int64_t) step_rec[0]) |
                                                       strata::core::kSpecCtrDraft);
            double cum = 0.0;
            int pi = n_keep > 0 ? n_keep - 1 : 0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { pi = i; break; }
            }
            pick[0] = pi;
            // the gate for --spec-min-p: q's top probability (how sure the draft head is), or the drawn token's own
            prob[0] = n_keep > 0 ? (float) ex[gate_pick ? pi : 0] : 1.0f;
        }
        __syncwarp();
    }
    // q's list in token ids (the subset's index mapped back), -1 after the last entry
    for (int i = lane; i < strata::core::kSpecQEntries; i += 32) {
        if (i < n_keep) {
            const int s = sel_ids[i];
            qrow[i] = sub_to_id != nullptr ? sub_to_id[s] : s;
            ((float*) qrow)[strata::core::kSpecQEntries + i] = (float) ex[i];
        } else {
            qrow[i] = -1;
            ((float*) qrow)[strata::core::kSpecQEntries + i] = 0.0f;
        }
    }
    __syncwarp();
    if (lane == 0) {
        const int s = sel_ids[pick[0]];
        const int id = sub_to_id != nullptr ? sub_to_id[s] : s;
        *out_id = id;
        *out_prob = prob[0];
        ring[cap + j] = id;
    }
}

/// THE VERIFIER (one warp per window row): the row's post-chain distribution p from the split sampler's block lists,
/// then spec_prob.hpp's rule - accept the row's draft d with min(1, p(d)/q(d)) (q from the drafter's list for rows
/// < n_q, a point mass otherwise), and write out[t] = d on an accept, the residual sample on a reject (never d), the
/// plain sample on the window's last row.  The host's `while (window[a+1] == out[a]) ++a` is unchanged.  Rows are
/// independent: each draws its own uniforms from its position (p.counter + t).  `dtok` holds the T-1 drafts.
__global__ void __launch_bounds__(32)
spec_verify_merge_kernel(const int2* __restrict__ cand, int n_blocks, int n_vocab, const SamplerParams p, int k, int T,
                         const int32_t* __restrict__ dtok, const int32_t* __restrict__ qbuf, int n_q,
                         int* __restrict__ out) {
    const int t = blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ double rw[kSelMax];
    const int2* src = cand + (size_t) t * n_blocks * k;
    for (int e = lane; e < n_blocks * k; e += 32) lists[e] = src[e];
    __syncwarp();
    warp_merge_lists(lists, n_blocks, k, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < n_vocab ? id : 0; sel_logit[i] = v; }
    });
    __syncwarp();
    const int n_keep = sampled_probs_warp(sel_logit, k, p, ex);
    const uint64_t pos = p.counter + (uint64_t) t;
    const int d = t < T - 1 ? dtok[t] : -1;
    const int32_t* qid = qbuf + (size_t) t * strata::core::kSpecQStride;
    const float* qpr = (const float*) (qid + strata::core::kSpecQEntries);
    const bool has_q = t < n_q;
    // lane 0: p(d), q(d) and the accept decision.  dec: 0 plain sample, 1 accept, 2 reject; point: no usable q(d)
    int dec = 0, point = 1;
    if (lane == 0 && d >= 0) {
        double pd = 0.0;
        for (int i = 0; i < n_keep; ++i)
            if (sel_ids[i] == d) { pd = ex[i]; break; }
        double qd = -1.0;
        if (has_q)
            for (int i = 0; i < strata::core::kSpecQEntries && qid[i] >= 0; ++i)
                if (qid[i] == d) { qd = (double) qpr[i]; break; }
        point = qd > 0.0 ? 0 : 1;
        const float u = philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept);
        dec = (pd > 0.0 && (point ? (double) u < pd : (double) u * qd < pd)) ? 1 : 2;
    }
    dec = __shfl_sync(kFullMask, dec, 0);
    point = __shfl_sync(kFullMask, point, 0);
    if (dec == 2) {   // the residual weights over p's support: max(0, p - q), or p without d for a point mass
        for (int i = lane; i < n_keep; i += 32) {
            double wi;
            if (point) {
                wi = sel_ids[i] == d ? 0.0 : ex[i];
            } else {
                double qi = 0.0;
                for (int j = 0; j < strata::core::kSpecQEntries && qid[j] >= 0; ++j)
                    if (qid[j] == sel_ids[i]) { qi = (double) qpr[j]; break; }
                wi = ex[i] - qi;
                if (wi < 0.0) wi = 0.0;
            }
            rw[i] = wi;
        }
        __syncwarp();
    }
    if (lane == 0) {
        int tok;
        if (dec == 0) {   // no draft on this row: the plain sample, the exact-match sampler's own draw
            const float u = philox_uniform(p.seed, pos);
            double cum = 0.0;
            tok = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { tok = sel_ids[i]; break; }
            }
        } else if (dec == 1) {
            tok = d;
        } else {
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += rw[i];
            if (!(sum > 0.0)) {
                tok = d;   // p and q agree everywhere (rounding): the draft is as likely as it can be
            } else {
                const float u = philox_uniform(p.seed, pos | strata::core::kSpecCtrResid);
                double cum = 0.0;
                int last = -1;
                tok = sel_ids[0];
                bool done = false;
                for (int i = 0; i < n_keep; ++i) {
                    if (!(rw[i] > 0.0)) continue;
                    last = i;
                    cum += rw[i] / sum;
                    if ((double) u < cum) { tok = sel_ids[i]; done = true; break; }
                }
                if (!done && last >= 0) tok = sel_ids[last];
            }
        }
        out[t] = tok;
    }
}

// Which sampled path runs, read once: `STRATA_OLD_SAMPLER=1` is `sampler_kernel` (engine 0.1.20),
// `STRATA_SAMPLER_ONE_BLOCK=1` the one-block kernel; by default the split top_k wherever it applies.
enum class SampledPath { Split, OneBlock, Old };

bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
}

/// moex, opt-in STRATA_SPEC_COUPLED_FULL=1: a request that samples the whole vocabulary draws its coupled draft from all of it too
/// (coupled_part_kernel), as the target does; default: from its 64 best logits.  A draft only: what is output is the target's own
/// draw either way
bool coupled_full_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_SPEC_COUPLED_FULL");
        return e && e[0] == '1';
    }();
    return on;
}

bool gumbel_env() {
    static const bool on = env_flag("STRATA_SPEC_GUMBEL");
    return on;
}

SampledPath sampled_path() {
    static const SampledPath path = env_flag("STRATA_OLD_SAMPLER")         ? SampledPath::Old
                                    : env_flag("STRATA_SAMPLER_ONE_BLOCK") ? SampledPath::OneBlock
                                                                           : SampledPath::Split;
    return path;
}

// A stream being captured into a graph must not reach `split_scratch` (cudaMalloc): it
// gets the one-block kernel, which needs no memory of its own.  The legacy stream cannot be captured.
bool stream_capturing(void* stream) {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

// The split's block lists, one buffer per (device, stream): launches on one stream run in order, so a stream reuses
// its buffer with no sync, and two streams never share one.  Grown on demand (at least doubling, up to the size of
// `kSplitMaxRows` rows at the widest vocabulary: 2 MB), never shrunk.  A grown-out buffer is retired, not freed: a
// pointer handed out earlier (to another host thread on the same stream, say) may still be waiting for its launch,
// and freeing it would need a sync that proves nothing about that thread.  Doubling keeps a slot's retired buffers
// smaller than its live one, so a slot holds about 4 MB at most (0.5 MB for the engine's <= 16 rows).  nullptr
// when the memory cannot be had, and the caller falls back to the one-block kernel; a failed grow is remembered, so
// later calls of that size do not retry cudaMalloc each time.
int2* split_scratch(void* stream, size_t entries) {
    struct Slot {
        int device;
        void* stream;
        int2* ptr;
        size_t entries;
        size_t failed;                       // the smallest size cudaMalloc refused (0: none)
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    static std::vector<int2*> retired;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots)
        if (s.device == device && s.stream == stream) slot = &s;
    if (slot == nullptr) {
        slots.push_back({device, stream, nullptr, 0, 0});
        slot = &slots.back();
    }
    if (slot->entries >= entries) return slot->ptr;
    if (slot->failed != 0 && entries >= slot->failed) return nullptr;
    constexpr size_t kCap = (size_t) kSplitMaxRows * kSplitMaxBlocks * kSelMax;
    size_t want = 2 * slot->entries < kCap ? 2 * slot->entries : kCap;
    if (want < entries) want = entries;
    int2* ptr = nullptr;
    if (cudaMalloc(&ptr, want * sizeof(int2)) != cudaSuccess) {
        (void) cudaGetLastError();
        want = entries;
        if (cudaMalloc(&ptr, want * sizeof(int2)) != cudaSuccess) {
            (void) cudaGetLastError();
            slot->failed = entries;
            return nullptr;
        }
    }
    if (slot->ptr != nullptr) retired.push_back(slot->ptr);
    slot->ptr = ptr;
    slot->entries = want;
    return ptr;
}

}  // namespace

bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream) {
#if defined(__HIPCC__)
    (void) logits; (void) n_tokens; (void) n_vocab; (void) out; (void) stream;
    return false;
#else
    if (n_tokens <= 0 || n_vocab <= 0) return true;
    if (n_tokens > 65535) return false;
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not - sm_90+ (the card's,
    // or STRATA_EMULATE_CC's), code built for it (an older build's PTX holds a trap: the PTX version says which), and
    // room for one cluster of kAmCtas CTAs.
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kAmCtas, 1, 1);
    cfg.blockDim = dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (ok[dev] == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, sampler_greedy_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, sampler_greedy_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        ok[dev] = runs ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    cfg.gridDim = dim3(kAmCtas, (unsigned) n_tokens, 1);
    const cudaError_t e = cudaLaunchKernelEx(&cfg, sampler_greedy_cluster_kernel, logits, n_vocab, out);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sample_tokens cluster launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p_in, int* out, void* stream) {
    SamplerParams p = p_in;
    p.gumbel = p_in.gumbel || gumbel_env();            // the target's pick; greedy rows never read it
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        std::fprintf(stderr, "sample_tokens: penalty_last_n %d needs a history (got %p, len %d)\n",
                     p.penalty_last_n, (const void*) history, history_len);
        std::exit(1);
    }
    const unsigned shmem = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                               ? (unsigned) ((n_vocab + 31) / 32) * sizeof(unsigned)   // the penalty bitmap
                               : 0;
    // moex (DSV41_BACKLOG #56): top_k 0 (full_vocab) with top_p < 1 - HF's and vLLM's nucleus over the whole vocabulary: each
    // row's cut (sampler_nuc_max_kernel, sampler_nuc_kernel<0..4>), then the whole vocabulary's Gumbel-max inside it.  Where the split
    // scratch cannot be had (a graph capture, more than kSplitMaxRows rows) the list path below cuts at 64 tokens, as before.
    // STRATA_FULL_NUCLEUS=0: always the list path.
    static const bool nucleus_on = [] {
        const char* v = std::getenv("STRATA_FULL_NUCLEUS");
        return !(v && v[0] == '0');
    }();
    if (nucleus_on && !(p.greedy || p.temperature <= 0.0f) && p.full_vocab && p.top_p < 1.0f && p.top_p > 0.0f && p.min_p <= 0.0f &&
        sampled_path() == SampledPath::Split && n_tokens <= kSplitMaxRows && !stream_capturing(stream)) {
        const int nb = (n_vocab + kFullSpan - 1) / kFullSpan;
        const size_t parts = (size_t) (n_tokens > 16 ? n_tokens : 16) * nb * 2;   // the draw's (int2 entries)
        const size_t e_max = ((size_t) n_tokens * nb + 1) / 2, e_plane = (size_t) n_tokens * nb * kNucBins;
        const size_t e_state = (size_t) 3 * n_tokens * (sizeof(NucState) / sizeof(int2)), e_cut = ((size_t) n_tokens + 1) / 2;
        int2* scratch = split_scratch(stream, parts + e_max + 2 * e_plane + e_state + e_cut);
        if (scratch != nullptr) {
            float* partmax = reinterpret_cast<float*>(scratch + parts);
            unsigned long long* pa = reinterpret_cast<unsigned long long*>(scratch + parts + e_max);
            unsigned long long* pb = pa + e_plane;
            NucState* st = reinterpret_cast<NucState*>(pb + e_plane);
            uint32_t* cut = reinterpret_cast<uint32_t*>(st + (size_t) 3 * n_tokens);
            cudaStream_t cs = (cudaStream_t) stream;
            const dim3 g((unsigned) nb, (unsigned) n_tokens), g1(1u, (unsigned) n_tokens);
            sampler_nuc_max_kernel<<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, partmax);
            sampler_nuc_kernel<0><<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, partmax, nullptr, pa, st, cut);
            sampler_nuc_kernel<1><<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, partmax, pa, pb, st, cut);
            sampler_nuc_kernel<2><<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, partmax, pb, pa, st, cut);
            sampler_nuc_kernel<3><<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, partmax, pa, pb, st, cut);
            sampler_nuc_kernel<4><<<g1, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, partmax, pb, nullptr, st, cut);
            sampler_full_part_kernel<<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, scratch, cut);
            sampler_full_merge_kernel<<<(unsigned) n_tokens, 32, 0, cs>>>(scratch, nb, n_vocab, out);
            return;
        }
    }
    if (p.greedy || p.temperature <= 0.0f) {
        // Without penalties (shmem == 0: no window) on sm_90+, a cluster of CTAs per token - the same token; see
        // `sampler_greedy_cluster_kernel`.  STRATA_ARGMAX_MULTI=0: always the one-block kernel.
        static const bool multi = [] {
            const char* v = std::getenv("STRATA_ARGMAX_MULTI");
            return !v || std::atoi(v) != 0;
        }();
        // One block per token, 1,024 threads over the vocabulary.  See `sampler_greedy_kernel`.
        const int gthreads = 1024;
        if (!(multi && shmem == 0 && !p.logit_bias && sample_greedy_cluster(logits, n_tokens, n_vocab, out, stream)))
            sampler_greedy_kernel<<<(unsigned) n_tokens, gthreads, shmem, (cudaStream_t) stream>>>(
                logits, n_vocab, history, history_len, p, p.penalty_last_n, p.penalty_last_n, out);
    } else if (p.full_vocab && p.top_p >= 1.0f && p.min_p <= 0.0f) {
        // (moex, DSV41_BACKLOG #56: a request's top_p < 1 or min_p > 0 takes the list path below, so with top_k 0 its nucleus is
        // cut at the 64 likeliest tokens - at temperature 1.0 they hold nearly all of the mass; HF and vLLM keep the whole nucleus)
        // the whole vocabulary (moex): split over the GPU (sampler_full_part_kernel) when its scratch can be had - not under a
        // graph capture, at most kSplitMaxRows rows - else one block a row (sampler_full_kernel); the same token either way
        const int nb = (n_vocab + kFullSpan - 1) / kFullSpan;
        int2* scratch = nullptr;
        if (sampled_path() == SampledPath::Split && n_tokens <= kSplitMaxRows && !stream_capturing(stream))
            scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * nb * 2);
        if (scratch != nullptr) {
            sampler_full_part_kernel<<<dim3((unsigned) nb, (unsigned) n_tokens), kFullThreads, 0, (cudaStream_t) stream>>>(
                logits, n_vocab, history, history_len, p, nb, scratch);
            sampler_full_merge_kernel<<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(scratch, nb, n_vocab, out);
        } else {
            sampler_full_kernel<<<(unsigned) n_tokens, 1024, shmem, (cudaStream_t) stream>>>(logits, n_vocab, history,
                                                                                             history_len, p, out);
        }
    } else if (sampled_path() == SampledPath::Old) {
        // The same block-per-token shape: the selection's k argmax rounds reduce inside the block.  See
        // `sampler_kernel`'s header for what the old one-thread-per-token launch cost.
        sampler_kernel<<<(unsigned) n_tokens, 1024, shmem, (cudaStream_t) stream>>>(
            logits, n_vocab, n_tokens, history, history_len, p, out);
    } else {
        // The split top_k by default: stage 1 over (61 blocks x rows) for 248,320 logits, stage 2 one warp per
        // row.  The one-block kernel when asked for, or when the split cannot run: a wider vocabulary than the merge
        // holds, more than `kSplitMaxRows` rows (the engine samples at most a verify window), a stream under capture,
        // no scratch.
        const int k = sampled_k(p.top_k, n_vocab);
        const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
        int2* scratch = nullptr;
        if (sampled_path() == SampledPath::Split && n_blocks <= kSplitMaxBlocks && n_tokens <= kSplitMaxRows &&
            !stream_capturing(stream))
            // sized for 16 rows and 64 entries at least, so a verify window or a wider top_k does not regrow it
            scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax);
        if (scratch != nullptr) {
            sampler_split_part_kernel<<<dim3((unsigned) n_blocks, (unsigned) n_tokens), kSplitWarps * 32, 0,
                                        (cudaStream_t) stream>>>(logits, n_vocab, history, history_len, p, k,
                                                                 n_blocks, scratch);
            sampler_split_merge_kernel<<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(
                scratch, n_blocks, n_vocab, p, k, out);
        } else {
            sampler_one_block_kernel<<<(unsigned) n_tokens, 1024, shmem, (cudaStream_t) stream>>>(
                logits, n_vocab, history, history_len, p, out);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sample_tokens launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) cudaDeviceSynchronize();
}

namespace {
int coupled_blocks(int nv) { return (nv + kSplitBlockSpan - 1) / kSplitBlockSpan; }
int coupled_kpart(int nv) { return nv < kSelMax ? nv : kSelMax; }
void coupled_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

size_t coupled_draft_scratch_bytes(int nv) {
    if (nv <= 0 || coupled_blocks(nv) > kSplitMaxBlocks) return 0;
    return (size_t) coupled_blocks(nv) * (size_t) kSelMax * sizeof(int2);
}

void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream) {
    coupled_stage_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(mapped_params, mapped_hist, params, ring, cap,
                                                               gumbel_env() ? 1 : 0);
    coupled_check("coupled_draft_stage");
}

void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_blocks = coupled_blocks(nv), kpart = coupled_kpart(nv);
    if (nv <= 0 || n_blocks > kSplitMaxBlocks || scratch == nullptr) {
        std::fprintf(stderr, "coupled_draft_sample: %d logits need scratch and at most %d blocks\n", nv, kSplitMaxBlocks);
        std::exit(1);
    }
    const unsigned pen_smem = cap <= 256 ? 0u : (unsigned) ((nv + 31) / 32) * sizeof(unsigned);
    coupled_penalize_kernel<<<1, 1024, pen_smem, s>>>(logits, nv, id_to_sub,
                                                      id_vocab, params, ring, cap, j);
    coupled_check("coupled_penalize");
    coupled_part_kernel<<<dim3((unsigned) n_blocks, 1u), kSplitWarps * 32, 0, s>>>(
        logits, nv, sub_to_id, params, step_rec, kpart, n_blocks, (int2*) scratch, coupled_full_on());
    coupled_check("coupled_draft part");
    coupled_merge_kernel<<<1, 32, 0, s>>>((const int2*) scratch, n_blocks, nv, kpart, params, step_rec, sub_to_id, ring,
                                          cap, j, out_id, out_prob, coupled_full_on());
    coupled_check("coupled_draft merge");
}


struct SpecFullRowInfo {
    double gm;
    double logZ;
    int dec;     // 0 = plain sample (last row), 1 = accept d, 2 = reject (sample full-vocab residual)
    int point;   // 1 = point mass at d (no q list or q(d) == 0)
};

__global__ void __launch_bounds__(kFullThreads)
spec_full_stats_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                       const SamplerParams p, int n_blocks, int T, const int32_t* __restrict__ dtok,
                       double2* __restrict__ stats, double* __restrict__ d_logit) {
    const int b = blockIdx.x, t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int lo = b * kFullSpan, hi = min(n_vocab, lo + kFullSpan);
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    __shared__ unsigned int bits[kFullSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kFullSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= lo && hrow[i] < hi) atomicOr(&bits[(hrow[i] - lo) >> 5], 1u << ((hrow[i] - lo) & 31));
        __syncthreads();
    }
    const double inv_t = 1.0 / (double) p.temperature;
    const int d = (t < T - 1) ? dtok[t] : -1;
    double bmax = -HUGE_VAL;
    for (int v = lo + (int) threadIdx.x; v < hi; v += blockDim.x) {
        const int c = (use_bits && (bits[(v - lo) >> 5] & (1u << ((v - lo) & 31)))) ? history_count(hrow, hlen, v) : 0;
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], c, p);
        const double sv = (s > -INFINITY) ? __dmul_rn((double) s, inv_t) : -HUGE_VAL;
        if (sv > bmax) bmax = sv;
        if (v == d) d_logit[t] = sv;
    }
    __shared__ double sv_red[kFullThreads / 32];
    __shared__ double sm_bmax;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int off = 16; off > 0; off >>= 1) bmax = fmax(bmax, __shfl_down_sync(kFullMask, bmax, off));
    if (lane == 0) sv_red[warp] = bmax;
    __syncthreads();
    if (warp == 0) {
        double wm = lane < kFullThreads / 32 ? sv_red[lane] : -HUGE_VAL;
        for (int off = 16; off > 0; off >>= 1) wm = fmax(wm, __shfl_down_sync(kFullMask, wm, off));
        if (lane == 0) sm_bmax = wm;
    }
    __syncthreads();
    const double m = sm_bmax;
    double bsum = 0.0;
    if (isfinite(m)) {
        for (int v = lo + (int) threadIdx.x; v < hi; v += blockDim.x) {
            const int c = (use_bits && (bits[(v - lo) >> 5] & (1u << ((v - lo) & 31)))) ? history_count(hrow, hlen, v) : 0;
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], c, p);
            if (s > -INFINITY) bsum += exp(__dmul_rn((double) s, inv_t) - m);
        }
    }
    for (int off = 16; off > 0; off >>= 1) bsum += __shfl_down_sync(kFullMask, bsum, off);
    if (lane == 0) sv_red[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        double ws = lane < kFullThreads / 32 ? sv_red[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) ws += __shfl_down_sync(kFullMask, ws, off);
        if (lane == 0) stats[(size_t) t * n_blocks + b] = make_double2(m, ws);
    }
}

__global__ void __launch_bounds__(32)
spec_full_decide_kernel(const double2* __restrict__ stats, const double* __restrict__ d_logit, int n_blocks, int n_vocab,
                        const SamplerParams p, int T, const int32_t* __restrict__ dtok, const int32_t* __restrict__ qbuf,
                        int n_q, SpecFullRowInfo* __restrict__ row_info, int* __restrict__ out) {
    const int t = blockIdx.x, lane = (int) threadIdx.x;
    double gm = -HUGE_VAL;
    for (int b = lane; b < n_blocks; b += 32) gm = fmax(gm, stats[(size_t) t * n_blocks + b].x);
    for (int off = 16; off > 0; off >>= 1) gm = fmax(gm, __shfl_down_sync(kFullMask, gm, off));
    gm = __shfl_sync(kFullMask, gm, 0);
    double gsum = 0.0;
    if (isfinite(gm)) {
        for (int b = lane; b < n_blocks; b += 32) {
            const double2 st = stats[(size_t) t * n_blocks + b];
            if (isfinite(st.x)) gsum += st.y * exp(st.x - gm);
        }
    }
    for (int off = 16; off > 0; off >>= 1) gsum += __shfl_down_sync(kFullMask, gsum, off);
    if (lane != 0) return;
    const double logZ = gsum > 0.0 ? log(gsum) : 0.0;
    if (t >= T - 1) {
        row_info[t] = SpecFullRowInfo{gm, logZ, 0, 1};
        return;
    }
    const int d = dtok[t];
    const double pd = (d >= 0 && d < n_vocab && isfinite(gm) && isfinite(d_logit[t]) && gsum > 0.0)
                          ? exp(d_logit[t] - gm - logZ)
                          : 0.0;
    double qd = -1.0;
    if (t < n_q && qbuf != nullptr) {
        const int32_t* qid = qbuf + (size_t) t * strata::core::kSpecQStride;
        const float* qpr = (const float*) (qid + strata::core::kSpecQEntries);
        for (int i = 0; i < strata::core::kSpecQEntries && qid[i] >= 0; ++i)
            if (qid[i] == d) { qd = (double) qpr[i]; break; }
    }
    const int point = qd > 0.0 ? 0 : 1;
    const uint64_t pos = p.counter + (uint64_t) t;
    const float u = philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept);
    const bool accept = pd > 0.0 && (point ? (double) u < pd : (double) u * qd < pd);
    if (accept) {
        row_info[t] = SpecFullRowInfo{gm, logZ, 1, point};
        out[t] = d;
    } else {
        row_info[t] = SpecFullRowInfo{gm, logZ, 2, point};
    }
}

__global__ void __launch_bounds__(kFullThreads)
spec_full_resid_part_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                            const SamplerParams p, int n_blocks, int T, const int32_t* __restrict__ dtok,
                            const int32_t* __restrict__ qbuf, int n_q, const SpecFullRowInfo* __restrict__ row_info,
                            int2* __restrict__ part) {
    const int b = blockIdx.x, t = blockIdx.y;
    const SpecFullRowInfo info = row_info[t];
    if (info.dec == 1) return;   // accepted draft: nothing to resample
    const float* l = logits + (size_t) t * n_vocab;
    const int lo = b * kFullSpan, hi = min(n_vocab, lo + kFullSpan);
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    __shared__ unsigned int bits[kFullSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kFullSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= lo && hrow[i] < hi) atomicOr(&bits[(hrow[i] - lo) >> 5], 1u << ((hrow[i] - lo) & 31));
        __syncthreads();
    }
    __shared__ int sq_id[strata::core::kSpecQEntries];
    __shared__ float sq_pr[strata::core::kSpecQEntries];
    __shared__ int sq_n;
    if (threadIdx.x == 0) {
        int nq = 0;
        if (info.dec == 2 && !info.point && t < n_q && qbuf != nullptr) {
            const int32_t* qid = qbuf + (size_t) t * strata::core::kSpecQStride;
            const float* qpr = (const float*) (qid + strata::core::kSpecQEntries);
            for (int i = 0; i < strata::core::kSpecQEntries && qid[i] >= 0; ++i) {
                sq_id[nq] = qid[i];
                sq_pr[nq] = qpr[i];
                ++nq;
            }
        }
        sq_n = nq;
    }
    __syncthreads();
    const int nq_len = sq_n;
    const double inv_t = 1.0 / (double) p.temperature;
    const uint64_t pos = p.counter + (uint64_t) t;
    const uint64_t ctr_t = info.dec == 0 ? pos : (pos | strata::core::kSpecCtrResid);
    const int d = (t < T - 1) ? dtok[t] : -1;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    for (int v = lo + (int) threadIdx.x; v < hi; v += blockDim.x) {
        const int c = (use_bits && (bits[(v - lo) >> 5] & (1u << ((v - lo) & 31)))) ? history_count(hrow, hlen, v) : 0;
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], c, p);
        if (!(s > -INFINITY)) continue;
        double log_w = __dmul_rn((double) s, inv_t);
        if (info.dec == 2) {
            log_w = log_w - info.gm - info.logZ;
            if (info.point) {
                if (v == d) continue;
            } else if (nq_len > 0) {
                double qv = 0.0;
                for (int j = 0; j < nq_len; ++j)
                    if (sq_id[j] == v) { qv = (double) sq_pr[j]; break; }
                if (qv > 0.0) {
                    const double w = exp(log_w) - qv;
                    if (!(w > 0.0)) continue;
                    log_w = log(w);
                }
            }
        }
        const uint64_t z = gumbel_hash(p.seed, ctr_t, (uint32_t) v);
        const double g = __dsub_rn(log_w, log(gumbel_exp_from_z(z)));
        if (g > bv) { bv = g; bi = v; }
    }
    __shared__ double sv[kFullThreads / 32];
    __shared__ int si[kFullThreads / 32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int off = 16; off > 0; off >>= 1) full_pick(bv, bi, __shfl_down_sync(kFullMask, bv, off), __shfl_down_sync(kFullMask, bi, off));
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        double wv = lane < kFullThreads / 32 ? sv[lane] : -HUGE_VAL;
        int wi = lane < kFullThreads / 32 ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) full_pick(wv, wi, __shfl_down_sync(kFullMask, wv, off), __shfl_down_sync(kFullMask, wi, off));
        if (lane == 0) {
            const long long bitsv = __double_as_longlong(wv);
            part[((size_t) t * n_blocks + b) * 2] = make_int2((int) (bitsv & 0xFFFFFFFFll), (int) (bitsv >> 32));
            part[((size_t) t * n_blocks + b) * 2 + 1] = make_int2(wi, 0);
        }
    }
}

__global__ void __launch_bounds__(32)
spec_full_resid_merge_kernel(const int2* __restrict__ part, int n_blocks, int n_vocab, int T,
                             const int32_t* __restrict__ dtok, const SpecFullRowInfo* __restrict__ row_info,
                             int* __restrict__ out) {
    const int t = blockIdx.x, lane = (int) threadIdx.x;
    if (row_info[t].dec == 1) return;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    for (int b = lane; b < n_blocks; b += 32) {
        const int2 vb = part[((size_t) t * n_blocks + b) * 2], ib = part[((size_t) t * n_blocks + b) * 2 + 1];
        full_pick(bv, bi, __hiloint2double(vb.y, vb.x), ib.x);
    }
    for (int off = 16; off > 0; off >>= 1) full_pick(bv, bi, __shfl_down_sync(kFullMask, bv, off), __shfl_down_sync(kFullMask, bi, off));
    // (no pick: the residual holds nothing - p <= q everywhere, p = q up to rounding, where exact arithmetic accepts every
    // draft - so the reject is taken as the accept it is there, as spec_verify_row's list path takes it: the draft)
    if (lane == 0) out[t] = bi < n_vocab ? bi : (t < T - 1 ? dtok[t] : 0);
}

bool sample_tokens_spec(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                        void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0 || p.greedy || p.temperature <= 0.0f) return false;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) return false;
    if (sampled_path() != SampledPath::Split || n_tokens > kSplitMaxRows || stream_capturing(stream)) return false;
    // Full-vocabulary sampling (top_k == 0, min_p == 0): never truncate full-vocab target p to top-64.
    //   - top_p >= 1.0: exact full-vocabulary rejection sampling (exact softmax p(d) + Gumbel-max residual norm(max(0, p - q))).
    //   - top_p < 1.0 (full-vocab nucleus): return false so caller falls back to sample_tokens.
    if (p.full_vocab && p.min_p <= 0.0f) {
        if (p.top_p < 1.0f) return false;
        const int nb = (n_vocab + kFullSpan - 1) / kFullSpan;
        const size_t p_cnt = (size_t) (n_tokens > 16 ? n_tokens : 16) * nb * 2;
        const size_t s_cnt = (size_t) n_tokens * nb * 2;
        const size_t d_cnt = (size_t) n_tokens;
        const size_t r_cnt = (size_t) n_tokens * ((sizeof(SpecFullRowInfo) + sizeof(int2) - 1) / sizeof(int2));
        int2* scratch = split_scratch(stream, p_cnt + s_cnt + d_cnt + r_cnt);
        if (scratch == nullptr) return false;
        double2* stats = reinterpret_cast<double2*>(scratch + p_cnt);
        double* d_logit = reinterpret_cast<double*>(scratch + p_cnt + s_cnt);
        SpecFullRowInfo* row_info = reinterpret_cast<SpecFullRowInfo*>(scratch + p_cnt + s_cnt + d_cnt);
        cudaStream_t cs = (cudaStream_t) stream;
        const dim3 g((unsigned) nb, (unsigned) n_tokens);
        spec_full_stats_kernel<<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, n_tokens, dtok, stats, d_logit);
        spec_full_decide_kernel<<<(unsigned) n_tokens, 32, 0, cs>>>(stats, d_logit, nb, n_vocab, p, n_tokens, dtok, qbuf, n_q, row_info, out);
        spec_full_resid_part_kernel<<<g, kFullThreads, 0, cs>>>(logits, n_vocab, history, history_len, p, nb, n_tokens, dtok, qbuf, n_q, row_info, scratch);
        spec_full_resid_merge_kernel<<<(unsigned) n_tokens, 32, 0, cs>>>(scratch, nb, n_vocab, n_tokens, dtok, row_info, out);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "sample_tokens_spec (full) launch: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        if (stream == nullptr) cudaDeviceSynchronize();
        return true;
    }
    const int k = sampled_k(p.top_k, n_vocab);
    const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
    if (n_blocks > kSplitMaxBlocks) return false;
    int2* scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax);
    if (scratch == nullptr) return false;
    sampler_split_part_kernel<<<dim3((unsigned) n_blocks, (unsigned) n_tokens), kSplitWarps * 32, 0,
                                (cudaStream_t) stream>>>(logits, n_vocab, history, history_len, p, k, n_blocks, scratch);
    spec_verify_merge_kernel<<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(scratch, n_blocks, n_vocab, p, k,
                                                                                    n_tokens, dtok, qbuf, n_q, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sample_tokens_spec launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) cudaDeviceSynchronize();
    return true;
}

void spec_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                       const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                       void* scratch, int32_t* out_id, float* out_prob, int32_t* qrows, int gate_pick, float tscale, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_blocks = coupled_blocks(nv), kpart = coupled_kpart(nv);
    if (nv <= 0 || n_blocks > kSplitMaxBlocks || scratch == nullptr) {
        std::fprintf(stderr, "spec_draft_sample: %d logits need scratch and at most %d blocks\n", nv, kSplitMaxBlocks);
        std::exit(1);
    }
    const unsigned pen_smem = cap <= 256 ? 0u : (unsigned) ((nv + 31) / 32) * sizeof(unsigned);
    coupled_penalize_kernel<<<1, 1024, pen_smem, s>>>(logits, nv, id_to_sub,
                                                      id_vocab, params, ring, cap, j);
    coupled_check("spec_penalize");
    sampler_split_part_kernel<<<dim3((unsigned) n_blocks, 1u), kSplitWarps * 32, 0, s>>>(
        logits, nv, nullptr, 0, SamplerParams{}, kpart, n_blocks, (int2*) scratch);
    coupled_check("spec_draft split part");
    spec_draft_merge_kernel<<<1, 32, 0, s>>>((const int2*) scratch, n_blocks, nv, kpart, params, step_rec, sub_to_id,
                                             ring, cap, j, out_id, out_prob,
                                             qrows + (size_t) j * strata::core::kSpecQStride, gate_pick, tscale);
    coupled_check("spec_draft merge");
}

namespace {
__global__ void __launch_bounds__(kFullThreads)
sampler_shard_part_kernel(const float* __restrict__ logits, int n_shard, int id_off, int n_vocab,
                          const SamplerParams p, bool greedy, int n_blocks, int2* __restrict__ part) {
    const int b = blockIdx.x, t = blockIdx.y;
    const float* l = logits + (size_t) t * n_shard;
    const int lo = b * kFullSpan, hi = min(n_shard, lo + kFullSpan);
    const double inv_t = greedy ? 1.0 : (1.0 / (double) p.temperature);
    const float inv_tf = greedy ? 1.0f : (1.0f / p.temperature);
    const uint64_t ctr_t = p.counter + (uint64_t) t;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    uint32_t nf = 0u;
    float floor_f = -INFINITY;
    int iter = 0;
    for (int base = lo; base < hi; base += blockDim.x, ++iter) {
        const int v = base + (int) threadIdx.x;
        if (v < hi) {
            const float s = l[v];
            if (!isfinite(s)) nf = 1u;
            if (greedy) {
                const double g = (double) s;
                if (g > bv) { bv = g; bi = id_off + v; }
            } else if (s > -INFINITY) {
                const int gid = id_off + v;
                const uint64_t z = gumbel_hash(p.seed, ctr_t, (uint32_t) gid);
                bool can_skip = false;
                if (isfinite(floor_f)) {
                    const uint32_t q = (uint32_t) (z >> 56);
                    if (q < 254u) {
                        const float sf = s * inv_tf;
                        if (isfinite(sf) && fabsf(sf) < 1e30f) {
                            const float bound = q < 128u ? 0.38f : q < 230u ? 2.25f : 4.86f;
                            const float margin = fmaxf(fabsf(sf), 1.0f) * 1e-4f + 0.01f;
                            if (sf + bound + margin < floor_f) can_skip = true;
                        }
                    }
                }
                if (!can_skip) {
                    const double g = __dsub_rn(__dmul_rn((double) s, inv_t), log(gumbel_exp_from_z(z)));
                    if (g > bv) { bv = g; bi = gid; }
                }
            }
        }
        if (!greedy && iter == 0) {
            float lf = (bv > -HUGE_VAL && bv < HUGE_VAL) ? __double2float_rd(bv) : -INFINITY;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lf = fmaxf(lf, __shfl_xor_sync(0xFFFFFFFFu, lf, off));
            floor_f = lf;
        }
    }
    __shared__ double sv[kFullThreads / 32];
    __shared__ int si[kFullThreads / 32];
    __shared__ uint32_t snf[kFullThreads / 32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int off = 16; off > 0; off >>= 1) {
        full_pick(bv, bi, __shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, bi, off));
        nf |= __shfl_down_sync(0xFFFFFFFFu, nf, off);
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; snf[warp] = nf; }
    __syncthreads();
    if (warp == 0) {
        double wv = lane < kFullThreads / 32 ? sv[lane] : -HUGE_VAL;
        int wi = lane < kFullThreads / 32 ? si[lane] : n_vocab;
        uint32_t wnf = lane < kFullThreads / 32 ? snf[lane] : 0u;
        for (int off = 16; off > 0; off >>= 1) {
            full_pick(wv, wi, __shfl_down_sync(0xFFFFFFFFu, wv, off), __shfl_down_sync(0xFFFFFFFFu, wi, off));
            wnf |= __shfl_down_sync(0xFFFFFFFFu, wnf, off);
        }
        if (lane == 0) {
            const long long bitsv = __double_as_longlong(wv);
            part[((size_t) t * n_blocks + b) * 2] = make_int2((int) (bitsv & 0xFFFFFFFFll), (int) (bitsv >> 32));
            part[((size_t) t * n_blocks + b) * 2 + 1] = make_int2(wi, (int) wnf);
        }
    }
}

__global__ void __launch_bounds__(32)
sampler_shard_merge_kernel(const int2* __restrict__ part, int n_blocks, int n_vocab, int32_t* __restrict__ out_best) {
    const int t = blockIdx.x, lane = (int) threadIdx.x;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    uint32_t nf = 0u;
    for (int b = lane; b < n_blocks; b += 32) {
        const int2 vb = part[((size_t) t * n_blocks + b) * 2], ib = part[((size_t) t * n_blocks + b) * 2 + 1];
        full_pick(bv, bi, __hiloint2double(vb.y, vb.x), ib.x);
        nf |= (uint32_t) ib.y;
    }
    for (int off = 16; off > 0; off >>= 1) {
        full_pick(bv, bi, __shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, bi, off));
        nf |= __shfl_down_sync(0xFFFFFFFFu, nf, off);
    }
    if (lane == 0) {
        const long long bitsv = __double_as_longlong(bv);
        out_best[4 * t + 0] = (int32_t) (bitsv & 0xFFFFFFFFll);
        out_best[4 * t + 1] = (int32_t) (bitsv >> 32);
        out_best[4 * t + 2] = bi;
        out_best[4 * t + 3] = (int32_t) nf;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(1024)
sampler_shard_single_kernel(const float* __restrict__ logits, int n_shard, int id_off, int n_vocab,
                            const SamplerParams p, bool greedy, int32_t* __restrict__ out_best) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_shard;
    const double inv_t = greedy ? 1.0 : (1.0 / (double) p.temperature);
    const uint64_t ctr_t = p.counter + (uint64_t) t;
    double bv = -HUGE_VAL;
    int bi = n_vocab;
    uint32_t nf = 0u;
    for (int v = (int) threadIdx.x; v < n_shard; v += blockDim.x) {
        const float s = l[v];
        if (!isfinite(s)) nf = 1u;
        if (greedy) {
            const double g = (double) s;
            if (g > bv) { bv = g; bi = id_off + v; }
        } else if (s > -INFINITY) {
            const int gid = id_off + v;
            const double g = __dsub_rn(__dmul_rn((double) s, inv_t), log(gumbel_exp(p.seed, ctr_t, (uint32_t) gid)));
            if (g > bv) { bv = g; bi = gid; }
        }
    }
    __shared__ double sv[32];
    __shared__ int si[32];
    __shared__ uint32_t snf[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int off = 16; off > 0; off >>= 1) {
        full_pick(bv, bi, __shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, bi, off));
        nf |= __shfl_down_sync(0xFFFFFFFFu, nf, off);
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; snf[warp] = nf; }
    __syncthreads();
    if (warp == 0) {
        double wv = sv[lane];
        int wi = si[lane];
        uint32_t wnf = snf[lane];
        for (int off = 16; off > 0; off >>= 1) {
            full_pick(wv, wi, __shfl_down_sync(0xFFFFFFFFu, wv, off), __shfl_down_sync(0xFFFFFFFFu, wi, off));
            wnf |= __shfl_down_sync(0xFFFFFFFFu, wnf, off);
        }
        if (lane == 0) {
            const long long bitsv = __double_as_longlong(wv);
            out_best[4 * t + 0] = (int32_t) (bitsv & 0xFFFFFFFFll);
            out_best[4 * t + 1] = (int32_t) (bitsv >> 32);
            out_best[4 * t + 2] = wi;
            out_best[4 * t + 3] = (int32_t) wnf;
            __threadfence_system();
        }
    }
}
}  // namespace

void sample_shard_best(const float* logits, int n_tokens, int n_shard, int id_off, int n_vocab,
                       const SamplerParams& p, int32_t* out_best, void* stream) {
    if (n_tokens <= 0 || n_shard <= 0) return;
    if (!shard_best_ok(p) || logits == nullptr || out_best == nullptr || id_off < 0 || id_off + n_shard > n_vocab) {
        std::fprintf(stderr, "sample_shard_best: ids %d .. %d of %d, greedy or the whole vocabulary without a cut only\n", id_off,
                     id_off + n_shard, n_vocab);
        std::exit(1);
    }
    const bool greedy = p.greedy || p.temperature <= 0.0f;
    const int nb = (n_shard + kFullSpan - 1) / kFullSpan;
    int2* scratch = nullptr;
    if (n_tokens <= kSplitMaxRows && !stream_capturing(stream))
        scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * nb * 2);
    cudaStream_t cs = (cudaStream_t) stream;
    if (scratch != nullptr) {
        sampler_shard_part_kernel<<<dim3((unsigned) nb, (unsigned) n_tokens), kFullThreads, 0, cs>>>(
            logits, n_shard, id_off, n_vocab, p, greedy, nb, scratch);
        sampler_shard_merge_kernel<<<(unsigned) n_tokens, 32, 0, cs>>>(scratch, nb, n_vocab, out_best);
    } else {
        sampler_shard_single_kernel<<<(unsigned) n_tokens, 1024, 0, cs>>>(
            logits, n_shard, id_off, n_vocab, p, greedy, out_best);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sample_shard_best launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
