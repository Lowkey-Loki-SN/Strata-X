// src/kernels/cpu/mx_avx512.cpp - moex: AVX-512BW multi-token dot products for MXFP4 rows against Q8_0 activations, bitwise
// equal per token to ggml-cpu's AVX2 ggml_vec_dot_mxfp4_q8_0 (which the CPU runs for these rows on every x86 build).
//
// Why: at one token the pool is DRAM-bound on MXFP4 experts (ggml-cpu's rows: 68.7 GB/s of the box's 72 on 20 threads),
// but an expert shared by a verify window's tokens is compute-bound (2 tokens: 48.5 GB/s) - ggml-cpu redoes every block's
// lookup, sign trick, scale and FMA per token, and mx_avx2.cpp's shared lookup saves little.
//
// How, block pair by block pair (ggml's loop takes the blocks two at a time into two accumulators):
//   * one zmm holds both blocks: 128-bit lanes = block ib's low nibbles, its high nibbles, block ib+1's low, its high -
//     the values in ggml's order (MM256_SET_M128I(high, low) per block), looked up once for all the tokens;
//   * AVX-512BW has no vpsignb, so the weights are offset to unsigned (w + 12, 0..24) and maddubs/madd give per 32-bit
//     lane sum((w + 12) y) = sum(w y) + 12 sum(y) EXACTLY (int16 pairs <= 24 * 127 * 2: no saturation); the activation-side
//     12 sum(y) per lane is computed once per call and subtracted - the very int32 lanes of ggml's sign trick;
//   * the scales: fp16(y.d) * e8m0_half(x.e) per block, one float product as ggml's, as a [8 x block ib | 8 x block ib+1]
//     vector; the FMA into one zmm accumulator per token whose low half IS ggml's accum1 (even blocks) and whose high half
//     IS its accum2 (odd blocks), lane for lane, in the same order;
//   * the end: low + high (= accum1 + accum2), ggml's hsum_float_8, ggml's scalar tail for an odd block count.
// Compiled with -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma -mf16c; callers gate on cpu_avx512bw_ok().
#include "strata/kernels/cpu/mx_avx2.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/glu_act.hpp"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>

namespace strata::kernels::cpu {

namespace {

struct BlockMx {
    uint8_t e;
    uint8_t qs[16];
};
struct BlockQ8 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockMx) == 17 && sizeof(BlockQ8) == 34, "ggml block layouts");

alignas(16) constexpr int8_t kFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
alignas(16) constexpr uint8_t kFp4Plus12[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

constexpr float e8m0_half(uint8_t x) {
    const uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t) (x - 1) << 23;
    return std::bit_cast<float>(bits);
}

constexpr std::array<float, 256> make_e8m0_half_tab() {
    std::array<float, 256> v{};
    for (int i = 0; i < 256; ++i) v[(size_t) i] = e8m0_half((uint8_t) i);
    return v;
}

alignas(64) constexpr std::array<float, 256> kE8m0HalfTab = make_e8m0_half_tab();

inline const float* e8m0_half_tab() { return kE8m0HalfTab.data(); }

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_MX512_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STRATA_MX512_NOINLINE __declspec(noinline)
#else
#define STRATA_MX512_NOINLINE
#endif

// Out-of-line SwiGLU / SiTU-GLU chunk finish: keeps std::exp (expf@PLT + vzeroupper) out of the SIMD dot loop so GCC
// does not reload hoisted ZMM constants on every scalar element, and writes ff[t][rc..rc+m) contiguously per token.
template <int NT>
STRATA_MX512_NOINLINE void apply_glu_chunk(const float (*gb)[NT], const float (*ub)[NT], float* const* ff, int rc,
                                           int m, float lim) {
    if (lim < 0.0f) {   // moex (ERNIE-5.5): SiTU-GLU
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rc;
            for (int i = 0; i < m; ++i) dst[i] = strata::kernels::situ_glu(gb[i][t], ub[i][t]);
        }
    } else if (lim > 0.0f) {
        const float nlim = -lim;
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rc;
            for (int i = 0; i < m; ++i) {
                float g = gb[i][t], u = ub[i][t];
                if (g > lim) g = lim;
                if (u < nlim) u = nlim;
                else if (u > lim) u = lim;
                dst[i] = (g / (1.f + std::exp(-g))) * u;
            }
        }
    } else {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rc;
            for (int i = 0; i < m; ++i) {
                const float g = gb[i][t];
                dst[i] = (g / (1.f + std::exp(-g))) * ub[i][t];
            }
        }
    }
}

inline float fp16(uint16_t h) { return _cvtsh_ss(h); }

inline float hsum_float_8(const __m256 x) {   // ggml's
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

/// A buffer of zmm values: resize grows it (the contents are not kept - every build() rewrites all of them).  Not a standard
/// vector: its members would be weak template instances compiled here with AVX-512, which the linker may pick for a caller
/// in any other file (tools/check_isa_guard.py); this one lives in the anonymous namespace, so its code stays this file's.
template <class T>
struct ZBuf {
    T* p = nullptr;
    size_t cap = 0;
    ZBuf() = default;
    ZBuf(const ZBuf&) = delete;
    ZBuf& operator=(const ZBuf&) = delete;
    ~ZBuf() {
        if (p) ::operator delete(p, std::align_val_t(alignof(T)));
    }
    void resize(size_t n) {
        if (n <= cap) return;
        if (p) ::operator delete(p, std::align_val_t(alignof(T)));
        p = static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(alignof(T))));
        cap = n;
    }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};

/// One token's activation, repacked for the kernel: per block pair the 64 quant bytes contiguous, the two blocks' fp16
/// scales as floats [8 x d_ib | 8 x d_ib+1], and the exact lane correction 12 * (sum of each 4-byte group).
struct ActPack {
    ZBuf<__m512i> q;             ///< [pair]: block ib's qs (bytes 0..31), block ib+1's (32..63)
    ZBuf<__m512> d;              ///< [pair]
    ZBuf<__m512i> corr;          ///< [pair]: 16 int32 lanes
    void build(const BlockQ8* y, int nb) {
        const int np = nb / 2;
        q.resize((size_t) np);
        d.resize((size_t) np);
        corr.resize((size_t) np);
        const __m512i twelve = _mm512_set1_epi8(12), ones16 = _mm512_set1_epi16(1);
        for (int p = 0; p < np; ++p) {
            const __m256i a = _mm256_loadu_si256((const __m256i*) y[2 * p].qs);
            const __m256i b = _mm256_loadu_si256((const __m256i*) y[2 * p + 1].qs);
            const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
            q[(size_t) p] = v;
            d[(size_t) p] = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(fp16(y[2 * p].d))),
                                               _mm256_set1_ps(fp16(y[2 * p + 1].d)), 1);
            corr[(size_t) p] = _mm512_madd_epi16(_mm512_maddubs_epi16(twelve, v), ones16);   // 12 * sum of 4 activations
        }
    }
};

template <int NT>
void rows_nt512(const uint8_t* w, size_t row_bytes, int n, const BlockQ8* const* y, const ActPack* ap, float* const* out,
                int r0, int r1) {
    const int nb = n / 32, np = nb / 2;
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kFp4));
    const __m512i m4b = _mm512_set1_epi8(0x0f), twelve = _mm512_set1_epi8(12), ones16 = _mm512_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const BlockMx* x = (const BlockMx*) (w + (size_t) r * row_bytes);
        __m512 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
        for (int p = 0; p < np; ++p) {
            const __m128i b0 = _mm_loadu_si128((const __m128i*) x[2 * p].qs);
            const __m128i b1 = _mm_loadu_si128((const __m128i*) x[2 * p + 1].qs);
            // lanes: b0 low nibbles, b0 high, b1 low, b1 high
            __m512i nib = _mm512_castsi128_si512(b0);
            nib = _mm512_inserti32x4(nib, _mm_srli_epi16(b0, 4), 1);
            nib = _mm512_inserti32x4(nib, b1, 2);
            nib = _mm512_inserti32x4(nib, _mm_srli_epi16(b1, 4), 3);
            const __m512i wu = _mm512_add_epi8(_mm512_shuffle_epi8(table, _mm512_and_si512(nib, m4b)), twelve);   // 0..24
            const __m512 ev = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(e8m0_half(x[2 * p].e))),
                                                 _mm256_set1_ps(e8m0_half(x[2 * p + 1].e)), 1);
            for (int t = 0; t < NT; ++t) {
                const __m512i s = _mm512_sub_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(wu, ap[t].q[(size_t) p]), ones16),
                                                   ap[t].corr[(size_t) p]);
                acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(ap[t].d[(size_t) p], ev), _mm512_cvtepi32_ps(s), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 lo = _mm512_castps512_ps256(acc[t]), hi = _mm512_extractf32x8_ps(acc[t], 1);
            float sumf = hsum_float_8(_mm256_add_ps(lo, hi));
            for (int jb = 2 * np; jb < nb; ++jb) {   // ggml's scalar tail
                const float d = fp16(y[t][jb].d) * e8m0_half(x[jb].e);
                int sumi1 = 0, sumi2 = 0;
                for (int j = 0; j < 16; ++j) {
                    sumi1 += y[t][jb].qs[j + 0] * kFp4[x[jb].qs[j] & 0xf];
                    sumi2 += y[t][jb].qs[j + 16] * kFp4[x[jb].qs[j] >> 4];
                }
                sumf += d * (sumi1 + sumi2);
            }
            out[t][r] = sumf;
        }
    }
}

/// The activation repacked to the weights' natural unpack order: per pair [y0 0..15 | y1 0..15 | y0 16..31 | y1 16..31],
/// the scales as [d0 x4 | d1 x4 | d0 x4 | d1 x4], the lane corrections in the same order.
struct ActPackN {
    ZBuf<__m512i> q, corr;
    ZBuf<__m512> d;
    void build(const BlockQ8* y, int nb) {
        const int np = nb / 2;
        q.resize((size_t) np);
        d.resize((size_t) np);
        corr.resize((size_t) np);
        const __m512i twelve = _mm512_set1_epi8(12), ones16 = _mm512_set1_epi16(1);
        for (int p = 0; p < np; ++p) {
            const __m128i a0 = _mm_loadu_si128((const __m128i*) y[2 * p].qs), a1 = _mm_loadu_si128((const __m128i*) (y[2 * p].qs + 16));
            const __m128i b0 = _mm_loadu_si128((const __m128i*) y[2 * p + 1].qs), b1 = _mm_loadu_si128((const __m128i*) (y[2 * p + 1].qs + 16));
            __m512i v = _mm512_castsi128_si512(a0);
            v = _mm512_inserti32x4(v, b0, 1);
            v = _mm512_inserti32x4(v, a1, 2);
            v = _mm512_inserti32x4(v, b1, 3);
            q[(size_t) p] = v;
            const float d0 = fp16(y[2 * p].d), d1 = fp16(y[2 * p + 1].d);
            d[(size_t) p] = _mm512_setr_ps(d0, d0, d0, d0, d1, d1, d1, d1, d0, d0, d0, d0, d1, d1, d1, d1);
            corr[(size_t) p] = _mm512_madd_epi16(_mm512_maddubs_epi16(twelve, v), ones16);
        }
    }
};

/// The default (STRATA_MX512_V=1): ActPackN's order, one shuffle and two inserts a block pair.  Measured one thread, rows from
/// DRAM: +7% at 1 token over the lane-insert layout, +1-3% at 2-3; interleaving 2-4 rows (separate chains, shared activation
/// loads) was SLOWER (2 tokens: 3.70 vs 4.77 GB/s) - removed.
template <int NT>
void rows_nt512n(const uint8_t* w, size_t row_bytes, int n, const BlockQ8* const* y, const ActPackN* ap, float* const* out,
                 int r0, int r1) {
    const int nb = n / 32, np = nb / 2;
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kFp4));
    const __m512i m4b = _mm512_set1_epi8(0x0f), twelve = _mm512_set1_epi8(12), ones16 = _mm512_set1_epi16(1);
    const __m512i pat = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1);
    for (int r = r0; r < r1; ++r) {
        const BlockMx* x = (const BlockMx*) (w + (size_t) r * row_bytes);
        __m512 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
        for (int p = 0; p < np; ++p) {
            // [q0 | q1] -> [q0 lo | q1 lo | q0 hi | q1 hi]: the order ActPackN put the activations in
            const __m256i a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) x[2 * p].qs)),
                                                      _mm_loadu_si128((const __m128i*) x[2 * p + 1].qs), 1);
            const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(a), _mm256_srli_epi16(a, 4), 1);
            const __m512i wu = _mm512_add_epi8(_mm512_shuffle_epi8(table, _mm512_and_si512(nib, m4b)), twelve);
            const __m128 e2 = _mm_setr_ps(e8m0_half(x[2 * p].e), e8m0_half(x[2 * p + 1].e), 0.f, 0.f);
            const __m512 ev = _mm512_permutexvar_ps(pat, _mm512_castps128_ps512(e2));
            for (int t = 0; t < NT; ++t) {
                const __m512i s = _mm512_sub_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(wu, ap[t].q[(size_t) p]), ones16),
                                                   ap[t].corr[(size_t) p]);
                acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(ap[t].d[(size_t) p], ev), _mm512_cvtepi32_ps(s), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            // lanes [b0 lo 0-3 | b1 lo 4-7 | b0 hi 8-11 | b1 hi 12-15]: ggml's accum1 + accum2, lane for lane, is
            // [m0+m4 .. m3+m7 | m8+m12 .. m11+m15]
            const __m256 lo = _mm512_castps512_ps256(acc[t]), hi = _mm512_extractf32x8_ps(acc[t], 1);
            const __m256 c = _mm256_permute2f128_ps(lo, hi, 0x20), d = _mm256_permute2f128_ps(lo, hi, 0x31);
            float sumf = hsum_float_8(_mm256_add_ps(c, d));
            for (int jb = 2 * np; jb < nb; ++jb) {   // ggml's scalar tail
                const float dd = fp16(y[t][jb].d) * e8m0_half(x[jb].e);
                int sumi1 = 0, sumi2 = 0;
                for (int j = 0; j < 16; ++j) {
                    sumi1 += y[t][jb].qs[j + 0] * kFp4[x[jb].qs[j] & 0xf];
                    sumi2 += y[t][jb].qs[j + 16] * kFp4[x[jb].qs[j] >> 4];
                }
                sumf += dd * (sumi1 + sumi2);
            }
            out[t][r] = sumf;
        }
    }
}

/// Opt-in STRATA_MX512_V=2: AoS activation pack, pre-offset kFp4Plus12 table (drops vpaddb per block pair),
/// branchless kE8m0Half table + masked load-broadcast for ev (drops vpermps), bit-exact with ggml-cpu.
struct alignas(64) PairN2 {
    __m512i q;
    __m512i corr;
    __m512 d;
};

struct ActPackN2 {
    ZBuf<PairN2> p;
    void build(const BlockQ8* y, int nb) {
        const int np = nb / 2;
        p.resize((size_t) np);
        const __m512i twelve = _mm512_set1_epi8(12), ones16 = _mm512_set1_epi16(1);
        for (int i = 0; i < np; ++i) {
            const __m128i a0 = _mm_loadu_si128((const __m128i*) y[2 * i].qs);
            const __m128i a1 = _mm_loadu_si128((const __m128i*) (y[2 * i].qs + 16));
            const __m128i b0 = _mm_loadu_si128((const __m128i*) y[2 * i + 1].qs);
            const __m128i b1 = _mm_loadu_si128((const __m128i*) (y[2 * i + 1].qs + 16));
            __m512i v = _mm512_castsi128_si512(a0);
            v = _mm512_inserti32x4(v, b0, 1);
            v = _mm512_inserti32x4(v, a1, 2);
            v = _mm512_inserti32x4(v, b1, 3);
            p[(size_t) i].q = v;
            p[(size_t) i].corr = _mm512_madd_epi16(_mm512_maddubs_epi16(twelve, v), ones16);
            const float d0 = fp16(y[2 * i].d), d1 = fp16(y[2 * i + 1].d);
            p[(size_t) i].d = _mm512_setr_ps(d0, d0, d0, d0, d1, d1, d1, d1, d0, d0, d0, d0, d1, d1, d1, d1);
        }
    }
};

template <class Pack, class Block, int CAP = 32>
struct PackCache {
    struct Entry {
        uint64_t gen = 0;
        const void* ptr = nullptr;
        int nb = 0;
        Pack pack;
    };
    Entry e[CAP];
    int rr = 0;
    void acquire(const void* const* act, int nt, int nb, const Pack** out) {
        const uint64_t gen = native_act_pack_gen();
        if (gen == 0) {
            for (int t = 0; t < nt; ++t) {
                e[t].gen = 0;
                e[t].pack.build((const Block*) act[t], nb);
                out[t] = &e[t].pack;
            }
            return;
        }
        int used[8];
        for (int t = 0; t < nt; ++t) {
            int hit = -1;
            for (int i = 0; i < CAP; ++i)
                if (e[i].gen == gen && e[i].ptr == act[t] && e[i].nb == nb) {
                    hit = i;
                    break;
                }
            if (hit < 0) {
                for (int i = 0; i < CAP; ++i) {
                    const int s = (rr + i) & (CAP - 1);
                    if (e[s].gen != gen) {
                        hit = s;
                        break;
                    }
                }
                if (hit < 0) {
                    for (int i = 0; i < CAP; ++i) {
                        const int s = (rr + i) & (CAP - 1);
                        bool busy = false;
                        for (int prev = 0; prev < t; ++prev)
                            if (used[prev] == s) {
                                busy = true;
                                break;
                            }
                        if (!busy) {
                            hit = s;
                            break;
                        }
                    }
                }
                rr = (hit + 1) & (CAP - 1);
                e[hit].pack.build((const Block*) act[t], nb);
                e[hit].gen = gen;
                e[hit].ptr = act[t];
                e[hit].nb = nb;
            }
            used[t] = hit;
            out[t] = &e[hit].pack;
        }
    }
};

template <int NT>
inline void dot_slice_512n2(const BlockMx* x, int p0, int p1, const ActPackN2* const* ap, const float* etab,
                            const __m512i table, const __m512i m4b, const __m512i ones16, __m512* acc) {
    __m512 a_loc[NT];
    for (int t = 0; t < NT; ++t) a_loc[t] = acc[t];
    for (int p = p0; p < p1; ++p) {
        const __m256i a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) x[2 * p].qs)),
                                                  _mm_loadu_si128((const __m128i*) x[2 * p + 1].qs), 1);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(a), _mm256_srli_epi16(a, 4), 1);
        const __m512i wu = _mm512_shuffle_epi8(table, _mm512_and_si512(nib, m4b));   // already +12 (0..24)
        const __m512 ev = _mm512_mask_broadcastss_ps(_mm512_set1_ps(etab[x[2 * p].e]), (__mmask16) 0xF0F0u,
                                                     _mm_load_ss(etab + x[2 * p + 1].e));
        for (int t = 0; t < NT; ++t) {
            const PairN2& pt = ap[t]->p[(size_t) p];
            const __m512i s = _mm512_sub_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(wu, pt.q), ones16), pt.corr);
            a_loc[t] = _mm512_fmadd_ps(_mm512_mul_ps(pt.d, ev), _mm512_cvtepi32_ps(s), a_loc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) acc[t] = a_loc[t];
}

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_MX512_INLINE __attribute__((always_inline)) inline
#else
#define STRATA_MX512_INLINE inline
#endif

template <int NT>
STRATA_MX512_INLINE void finish_row_512n2(const BlockMx* x, int nb, int np, const BlockQ8* const* y, const float* etab,
                                          const __m512* acc, float* res) {
    for (int t = 0; t < NT; ++t) {
        const __m256 lo = _mm512_castps512_ps256(acc[t]), hi = _mm512_extractf32x8_ps(acc[t], 1);
        const __m256 c = _mm256_permute2f128_ps(lo, hi, 0x20), d = _mm256_permute2f128_ps(lo, hi, 0x31);
        res[t] = hsum_float_8(_mm256_add_ps(c, d));
    }
    if (2 * np < nb) {
        for (int t = 0; t < NT; ++t) {
            float sumf = res[t];
            for (int jb = 2 * np; jb < nb; ++jb) {
                const float dd = fp16(y[t][jb].d) * etab[x[jb].e];
                int sumi1 = 0, sumi2 = 0;
                for (int j = 0; j < 16; ++j) {
                    sumi1 += y[t][jb].qs[j + 0] * kFp4[x[jb].qs[j] & 0xf];
                    sumi2 += y[t][jb].qs[j + 16] * kFp4[x[jb].qs[j] >> 4];
                }
                sumf += dd * (sumi1 + sumi2);
            }
            res[t] = sumf;
        }
    }
}

static int mx512_pf_rows() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_MX512_PF");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}

template <int NT>
STRATA_MX512_INLINE void dot_row_512n2(const BlockMx* x, int nb, int np, const BlockQ8* const* y, const ActPackN2* const* ap,
                                       const float* etab, const __m512i table, const __m512i m4b, const __m512i ones16, float* res) {
    __m512 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
    dot_slice_512n2<NT>(x, 0, np, ap, etab, table, m4b, ones16, acc);
    finish_row_512n2<NT>(x, nb, np, y, etab, acc, res);
}

template <int NT>
STRATA_MX512_INLINE void dot_row2_512n2(const BlockMx* x0, const BlockMx* x1, int nb, int np, const BlockQ8* const* y,
                                        const ActPackN2* const* ap, const float* etab, const __m512i table, const __m512i m4b,
                                        const __m512i ones16, float* res0, float* res1) {
    __m512 a0[NT], a1[NT];
    for (int t = 0; t < NT; ++t) { a0[t] = _mm512_setzero_ps(); a1[t] = _mm512_setzero_ps(); }
    for (int p = 0; p < np; ++p) {
        const __m256i b0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) x0[2 * p].qs)),
                                                   _mm_loadu_si128((const __m128i*) x0[2 * p + 1].qs), 1);
        const __m512i wu0 = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(b0), _mm256_srli_epi16(b0, 4), 1), m4b));
        const __m512 ev0 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(etab[x0[2 * p].e]), (__mmask16) 0xF0F0u, _mm_load_ss(etab + x0[2 * p + 1].e));
        const __m256i b1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) x1[2 * p].qs)),
                                                   _mm_loadu_si128((const __m128i*) x1[2 * p + 1].qs), 1);
        const __m512i wu1 = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(b1), _mm256_srli_epi16(b1, 4), 1), m4b));
        const __m512 ev1 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(etab[x1[2 * p].e]), (__mmask16) 0xF0F0u, _mm_load_ss(etab + x1[2 * p + 1].e));
        for (int t = 0; t < NT; ++t) {
            const PairN2& pt = ap[t]->p[(size_t) p];
            const __m512i s0 = _mm512_sub_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(wu0, pt.q), ones16), pt.corr);
            const __m512i s1 = _mm512_sub_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(wu1, pt.q), ones16), pt.corr);
            a0[t] = _mm512_fmadd_ps(_mm512_mul_ps(pt.d, ev0), _mm512_cvtepi32_ps(s0), a0[t]);
            a1[t] = _mm512_fmadd_ps(_mm512_mul_ps(pt.d, ev1), _mm512_cvtepi32_ps(s1), a1[t]);
        }
    }
    finish_row_512n2<NT>(x0, nb, np, y, etab, a0, res0);
    finish_row_512n2<NT>(x1, nb, np, y, etab, a1, res1);
}

STRATA_MX512_INLINE void pf_mx_rows(const uint8_t* w, size_t row_bytes, int r_pf, int r_end, int count) {
    for (int k = 0; k < count && r_pf + k < r_end; ++k) {
        const char* p = (const char*) (w + (size_t) (r_pf + k) * row_bytes);
        for (size_t o = 0; o < row_bytes; o += 128) _mm_prefetch(p + o, _MM_HINT_T0);
    }
}

template <int NT>
STRATA_MX512_INLINE void mx512n2_block_rows(const uint8_t* w, size_t row_bytes, int nb, int np, const BlockQ8* const* y,
                                            const ActPackN2* const* ap, const float* etab, const __m512i table,
                                            const __m512i m4b, const __m512i ones16, int pf, int r_base, int m, int r_lim,
                                            float (*dst)[NT]) {
    if constexpr (NT == 3) {
        int i = 0;
        for (; i + 1 < m; i += 2) {
            if (pf > 0) pf_mx_rows(w, row_bytes, r_base + i + 2 * pf, r_lim, 2);
            dot_row2_512n2<3>((const BlockMx*) (w + (size_t) (r_base + i) * row_bytes),
                              (const BlockMx*) (w + (size_t) (r_base + i + 1) * row_bytes),
                              nb, np, y, ap, etab, table, m4b, ones16, dst[i], dst[i + 1]);
        }
        for (; i < m; ++i)
            dot_row_512n2<3>((const BlockMx*) (w + (size_t) (r_base + i) * row_bytes), nb, np, y, ap, etab, table, m4b, ones16, dst[i]);
        return;
    }
    if constexpr (NT >= 4) {
        constexpr int RB = 8;
        constexpr int PT = 16;
        // Only K-tile when the packed activations exceed 28 KiB (L1d budget); e.g. NT=4, np=36 is 27 KiB and fits in 1 pass.
        if (np > PT && (size_t) NT * (size_t) np * sizeof(PairN2) > 28672) {
            alignas(64) __m512 acc[RB][NT];
            for (int r = 0; r < m; r += RB) {
                const int mb = (m - r < RB) ? (m - r) : RB;
                for (int i = 0; i < mb; ++i)
                    for (int t = 0; t < NT; ++t) acc[i][t] = _mm512_setzero_ps();
                for (int p0 = 0; p0 < np; p0 += PT) {
                    const int p1 = (p0 + PT < np) ? (p0 + PT) : np;
                    for (int i = 0; i < mb; ++i) {
                        if (pf > 0 && p0 == 0) pf_mx_rows(w, row_bytes, r_base + r + i + pf, r_lim, 1);
                        dot_slice_512n2<NT>((const BlockMx*) (w + (size_t) (r_base + r + i) * row_bytes), p0, p1, ap, etab,
                                            table, m4b, ones16, acc[i]);
                    }
                }
                for (int i = 0; i < mb; ++i)
                    finish_row_512n2<NT>((const BlockMx*) (w + (size_t) (r_base + r + i) * row_bytes), nb, np, y, etab, acc[i], dst[r + i]);
            }
            return;
        }
    }
    for (int i = 0; i < m; ++i) {
        if (pf > 0) pf_mx_rows(w, row_bytes, r_base + i + pf, r_lim, 1);
        dot_row_512n2<NT>((const BlockMx*) (w + (size_t) (r_base + i) * row_bytes), nb, np, y, ap, etab, table, m4b, ones16, dst[i]);
    }
}

template <int NT>
void rows_nt512n2(const uint8_t* w, size_t row_bytes, int n, const BlockQ8* const* y, const ActPackN2* const* ap,
                  float* const* out, int r0, int r1) {
    const int nb = n / 32, np = nb / 2;
    const int pf = mx512_pf_rows();
    const float* etab = e8m0_half_tab();
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kFp4Plus12));
    const __m512i m4b = _mm512_set1_epi8(0x0f), ones16 = _mm512_set1_epi16(1);
    constexpr int kChunk = 32;
    float res[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        mx512n2_block_rows<NT>(w, row_bytes, nb, np, y, ap, etab, table, m4b, ones16, pf, rc, m, r1, res);
        for (int i = 0; i < m; ++i)
            for (int t = 0; t < NT; ++t) out[t][rc + i] = res[i][t];
    }
}

template <int NT>
void gu_nt512n2(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const BlockQ8* const* y,
                const ActPackN2* const* ap, float* const* ff, int r0, int r1, float lim) {
    const int nb = n / 32, np = nb / 2;
    const int pf = mx512_pf_rows();
    const float* etab = e8m0_half_tab();
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kFp4Plus12));
    const __m512i m4b = _mm512_set1_epi8(0x0f), ones16 = _mm512_set1_epi16(1);
    constexpr int kChunk = 32;
    float gb[kChunk][NT], ub[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        mx512n2_block_rows<NT>(gate, gu_row, nb, np, y, ap, etab, table, m4b, ones16, pf, rc, m, r1, gb);
        mx512n2_block_rows<NT>(up, gu_row, nb, np, y, ap, etab, table, m4b, ones16, pf, rc, m, r1, ub);
        apply_glu_chunk<NT>(gb, ub, ff, rc, m, lim);
    }
}

// ---- AVX-512BW multi-token Q2_K x Q8_K (bit-exact against ggml_vec_dot_q2_K_q8_K for every token, nt >= 1)
struct BlockQ2K {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};
struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(BlockQ2K) == 84 && sizeof(BlockQ8K) == 292, "ggml Q2_K / Q8_K block layouts");

struct alignas(64) Q8KBlk {
    __m512i q[4];
    __m256i bsums;
    float d;
};

struct Q8KPack {
    ZBuf<Q8KBlk> b;
    void build(const BlockQ8K* y, int nb) {
        b.resize((size_t) nb);
        for (int i = 0; i < nb; ++i) {
            const int8_t* qs = y[i].qs;
            for (int k = 0; k < 4; ++k) {
                const __m256i lo = _mm256_loadu_si256((const __m256i*) (qs + 32 * k));
                const __m256i hi = _mm256_loadu_si256((const __m256i*) (qs + 128 + 32 * k));
                b[(size_t) i].q[k] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            }
            b[(size_t) i].bsums = _mm256_loadu_si256((const __m256i*) y[i].bsums);
            b[(size_t) i].d = y[i].d;
        }
    }
};

alignas(64) constexpr uint8_t kQ2KShuf[4][64] = {
    { 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
      0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
    { 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
      4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
    { 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
      8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11},
    {12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
     12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15},
};

template <int NT>
STRATA_MX512_INLINE void q2k_dot_slice(const BlockQ2K* x, int i0, int i1, const Q8KPack* const* ap, const __m512i m3,
                                       const __m128i m4, const __m512i sh0, const __m512i sh1, const __m512i sh2,
                                       const __m512i sh3, __m256* acc) {
    __m256 a_loc[NT];
    for (int t = 0; t < NT; ++t) a_loc[t] = acc[t];
    for (int i = i0; i < i1; ++i) {
        uint32_t dd;
        std::memcpy(&dd, &x[i].d, 4);
        const __m128 df = _mm_cvtph_ps(_mm_cvtsi32_si128((int) dd));
        const float xd = _mm_cvtss_f32(df);
        const float neg_xdmin = -_mm_cvtss_f32(_mm_movehdup_ps(df));
        __m128i ms = _mm_loadu_si128((const __m128i*) x[i].scales);
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+x"(ms));
#endif
        const __m128i sc8 = _mm_and_si128(ms, m4);
        const __m128i mn8 = _mm_and_si128(_mm_srli_epi16(ms, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mn8);
        const __m256i all_sc = _mm256_cvtepi8_epi16(sc8);
        const __m512i sc_in = _mm512_castsi256_si512(all_sc);
        const __m512i sc512 = _mm512_shuffle_i64x2(sc_in, sc_in, 0x50);
        const __m512i sc0 = _mm512_shuffle_epi8(sc512, sh0);
        const __m512i sc1 = _mm512_shuffle_epi8(sc512, sh1);
        const __m512i sc2 = _mm512_shuffle_epi8(sc512, sh2);
        const __m512i sc3 = _mm512_shuffle_epi8(sc512, sh3);
        __m512i qb = _mm512_loadu_si512((const void*) x[i].qs);
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+v"(qb));
#endif
        const __m512i q0 = _mm512_and_si512(qb, m3);
        const __m512i q1 = _mm512_and_si512(_mm512_srli_epi16(qb, 2), m3);
        const __m512i q2 = _mm512_and_si512(_mm512_srli_epi16(qb, 4), m3);
        const __m512i q3 = _mm512_and_si512(_mm512_srli_epi16(qb, 6), m3);
        for (int t = 0; t < NT; ++t) {
            const Q8KBlk& yb = ap[t]->b[(size_t) i];
            const float d = yb.d * xd;
            const float dmin = yb.d * neg_xdmin;
            const __m256i prod = _mm256_madd_epi16(mins, yb.bsums);
            a_loc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), a_loc[t]);
            const __m512i p0 = _mm512_madd_epi16(sc0, _mm512_maddubs_epi16(q0, yb.q[0]));
            const __m512i p1 = _mm512_madd_epi16(sc1, _mm512_maddubs_epi16(q1, yb.q[1]));
            const __m512i p2 = _mm512_madd_epi16(sc2, _mm512_maddubs_epi16(q2, yb.q[2]));
            const __m512i p3 = _mm512_madd_epi16(sc3, _mm512_maddubs_epi16(q3, yb.q[3]));
            const __m512i s512 = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(s512), _mm512_extracti64x4_epi64(s512, 1));
            a_loc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), a_loc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) acc[t] = a_loc[t];
}

template <int NT>
STRATA_MX512_INLINE void q2k_dot_row(const BlockQ2K* x, int nb, const Q8KPack* const* ap, const __m512i m3, const __m128i m4,
                                     const __m512i sh0, const __m512i sh1, const __m512i sh2, const __m512i sh3, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    q2k_dot_slice<NT>(x, 0, nb, ap, m3, m4, sh0, sh1, sh2, sh3, acc);
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template <int NT>
STRATA_MX512_INLINE void q2k_block_rows(const uint8_t* w, size_t row_bytes, int nb, const Q8KPack* const* ap,
                                        const __m512i m3, const __m128i m4, const __m512i sh0, const __m512i sh1,
                                        const __m512i sh2, const __m512i sh3, int pf, int r_base, int m, int r_lim,
                                        float (*dst)[NT]) {
    if constexpr (NT >= 5) {
        constexpr int RB = 8;
        constexpr int IT = 5;
        if (nb > 10) {
            alignas(64) __m256 acc[RB][NT];
            for (int r = 0; r < m; r += RB) {
                const int mb = (m - r < RB) ? (m - r) : RB;
                for (int i = 0; i < mb; ++i)
                    for (int t = 0; t < NT; ++t) acc[i][t] = _mm256_setzero_ps();
                for (int i0 = 0; i0 < nb; i0 += IT) {
                    const int i1 = (i0 + IT < nb) ? (i0 + IT) : nb;
                    for (int i = 0; i < mb; ++i) {
                        if (pf > 0 && i0 == 0) pf_mx_rows(w, row_bytes, r_base + r + i + pf, r_lim, 1);
                        q2k_dot_slice<NT>((const BlockQ2K*) (w + (size_t) (r_base + r + i) * row_bytes), i0, i1, ap,
                                          m3, m4, sh0, sh1, sh2, sh3, acc[i]);
                    }
                }
                for (int i = 0; i < mb; ++i)
                    for (int t = 0; t < NT; ++t) dst[r + i][t] = hsum_float_8(acc[i][t]);
            }
            return;
        }
    }
    for (int i = 0; i < m; ++i) {
        if (pf > 0) pf_mx_rows(w, row_bytes, r_base + i + pf, r_lim, 1);
        q2k_dot_row<NT>((const BlockQ2K*) (w + (size_t) (r_base + i) * row_bytes), nb, ap, m3, m4, sh0, sh1, sh2, sh3, dst[i]);
    }
}

template <int NT>
void q2k_rows_nt(const uint8_t* w, size_t row_bytes, int n, const Q8KPack* const* ap, float* const* out, int r0, int r1) {
    const int nb = n / 256;
    const int pf = mx512_pf_rows();
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m512i sh0 = _mm512_load_si512((const void*) kQ2KShuf[0]);
    const __m512i sh1 = _mm512_load_si512((const void*) kQ2KShuf[1]);
    const __m512i sh2 = _mm512_load_si512((const void*) kQ2KShuf[2]);
    const __m512i sh3 = _mm512_load_si512((const void*) kQ2KShuf[3]);
    constexpr int kChunk = 32;
    float res[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        q2k_block_rows<NT>(w, row_bytes, nb, ap, m3, m4, sh0, sh1, sh2, sh3, pf, rc, m, r1, res);
        for (int i = 0; i < m; ++i)
            for (int t = 0; t < NT; ++t) out[t][rc + i] = res[i][t];
    }
}

template <int NT>
void q2k_gu_nt(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const Q8KPack* const* ap, float* const* ff,
               int r0, int r1, float lim) {
    const int nb = n / 256;
    const int pf = mx512_pf_rows();
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m512i sh0 = _mm512_load_si512((const void*) kQ2KShuf[0]);
    const __m512i sh1 = _mm512_load_si512((const void*) kQ2KShuf[1]);
    const __m512i sh2 = _mm512_load_si512((const void*) kQ2KShuf[2]);
    const __m512i sh3 = _mm512_load_si512((const void*) kQ2KShuf[3]);
    constexpr int kChunk = 32;
    float gb[kChunk][NT], ub[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        q2k_block_rows<NT>(blob, gu_row, nb, ap, m3, m4, sh0, sh1, sh2, sh3, pf, rc, m, r1, gb);
        q2k_block_rows<NT>(blob + up_off, gu_row, nb, ap, m3, m4, sh0, sh1, sh2, sh3, pf, rc, m, r1, ub);
        apply_glu_chunk<NT>(gb, ub, ff, rc, m, lim);
    }
}

// ---- AVX-512BW multi-token Q3_K x Q8_K (bit-exact against ggml_vec_dot_q3_K_q8_K for every token, nt >= 1)
struct BlockQ3K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3K) == 110, "ggml Q3_K block layout");

struct alignas(64) Q3KBlk {
    __m512i q[4];
    __m512i q4[4];   // _mm512_maddubs_epi16(4, q[k]): exact per-pair 4*(q8[2p] + q8[2p+1]) bias for unsigned qu = q + 4
    float d;
};

struct Q3KPack {
    ZBuf<Q3KBlk> b;
    void build(const BlockQ8K* y, int nb) {
        b.resize((size_t) nb);
        const __m512i c4 = _mm512_set1_epi8(4);
        for (int i = 0; i < nb; ++i) {
            const int8_t* qs = y[i].qs;
            for (int k = 0; k < 4; ++k) {
                const __m256i lo = _mm256_loadu_si256((const __m256i*) (qs + 32 * k));
                const __m256i hi = _mm256_loadu_si256((const __m256i*) (qs + 128 + 32 * k));
                const __m512i qv = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                b[(size_t) i].q[k] = qv;
                b[(size_t) i].q4[k] = _mm512_maddubs_epi16(c4, qv);
            }
            b[(size_t) i].d = y[i].d;
        }
    }
};

template <int NT>
STRATA_MX512_INLINE void q3k_dot_slice(const BlockQ3K* x, int i0, int i1, const Q3KPack* const* ap, const __m512i m3,
                                       const __m512i m4, const __m128i m15, const __m128i m3_128, const __m128i m32,
                                       const __m128i sh_sc, const __m512i sh0, const __m512i sh1, const __m512i sh2,
                                       const __m512i sh3, __m256* acc) {
    __m256 a_loc[NT];
    for (int t = 0; t < NT; ++t) a_loc[t] = acc[t];
    for (int i = i0; i < i1; ++i) {
        uint16_t dh;
        std::memcpy(&dh, &x[i].d, 2);
        const float xd = fp16(dh);
        // Pure-SIMD unpack of 16 x 6-bit scales (bit-exact with ggml_vec_dot_q3_K_q8_K's aux[3] bit twiddling)
        const __m128i s_lo8 = _mm_loadl_epi64((const __m128i*) x[i].scales);
        uint32_t hi4;
        std::memcpy(&hi4, x[i].scales + 8, 4);
        const __m128i low4 = _mm_and_si128(_mm_unpacklo_epi64(s_lo8, _mm_srli_epi16(s_lo8, 4)), m15);
        const __m128i hi2 = _mm_slli_epi16(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) hi4), sh_sc), m3_128), 4);
        const __m128i scales128 = _mm_sub_epi8(_mm_or_si128(low4, hi2), m32);
        const __m256i all_sc = _mm256_cvtepi8_epi16(scales128);
        const __m512i sc_in = _mm512_castsi256_si512(all_sc);
        const __m512i sc512 = _mm512_shuffle_i64x2(sc_in, sc_in, 0x50);
        const __m512i sc0 = _mm512_shuffle_epi8(sc512, sh0);
        const __m512i sc1 = _mm512_shuffle_epi8(sc512, sh1);
        const __m512i sc2 = _mm512_shuffle_epi8(sc512, sh2);
        const __m512i sc3 = _mm512_shuffle_epi8(sc512, sh3);
        __m256i hlo = _mm256_loadu_si256((const __m256i*) x[i].hmask);
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+x"(hlo));
#endif
        const __m256i hhi = _mm256_srli_epi16(hlo, 4);
        const __m512i hm = _mm512_inserti64x4(_mm512_castsi256_si512(hlo), hhi, 1);
        __m512i qb = _mm512_loadu_si512((const void*) x[i].qs);
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+v"(qb));
#endif
        // Combine low 2 bits (0..3) with high bit at bit 2 (0 or 4) -> unsigned qu = q + 4 in [0, 7]
        // vpternlogd 0xF8 = A | (B & C)
        const __m512i qu0 = _mm512_ternarylogic_epi32(_mm512_and_si512(qb, m3), _mm512_slli_epi16(hm, 2), m4, 0xF8);
        const __m512i qu1 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(qb, 2), m3),
                                                      _mm512_slli_epi16(hm, 1), m4, 0xF8);
        const __m512i qu2 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(qb, 4), m3), hm, m4, 0xF8);
        const __m512i qu3 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(qb, 6), m3),
                                                      _mm512_srli_epi16(hm, 1), m4, 0xF8);
        for (int t = 0; t < NT; ++t) {
            const Q3KBlk& yb = ap[t]->b[(size_t) i];
            const float d = yb.d * xd;
            const __m512i p0 = _mm512_madd_epi16(sc0, _mm512_sub_epi16(_mm512_maddubs_epi16(qu0, yb.q[0]), yb.q4[0]));
            const __m512i p1 = _mm512_madd_epi16(sc1, _mm512_sub_epi16(_mm512_maddubs_epi16(qu1, yb.q[1]), yb.q4[1]));
            const __m512i p2 = _mm512_madd_epi16(sc2, _mm512_sub_epi16(_mm512_maddubs_epi16(qu2, yb.q[2]), yb.q4[2]));
            const __m512i p3 = _mm512_madd_epi16(sc3, _mm512_sub_epi16(_mm512_maddubs_epi16(qu3, yb.q[3]), yb.q4[3]));
            const __m512i s512 = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(s512), _mm512_extracti64x4_epi64(s512, 1));
            a_loc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), a_loc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) acc[t] = a_loc[t];
}

// Opt-in STRATA_Q3K_MT=2: exact integer block dot via BlockQ8K::bsums (320 B/blk unified Q8KPack, -44% L1d traffic).
template <int NT>
STRATA_MX512_INLINE void q3k_dot_slice_bsums(const BlockQ3K* x, int i0, int i1, const Q8KPack* const* ap,
                                             const __m512i m3, const __m512i m4, const __m128i m15,
                                             const __m128i m3_128, const __m128i m32, const __m128i sh_sc,
                                             const __m512i sh0, const __m512i sh1, const __m512i sh2,
                                             const __m512i sh3, float* acc) {
    float a_loc[NT];
    for (int t = 0; t < NT; ++t) a_loc[t] = acc[t];
    for (int i = i0; i < i1; ++i) {
        uint16_t dh;
        std::memcpy(&dh, &x[i].d, 2);
        const float xd = fp16(dh);
        const __m128i s_lo8 = _mm_loadl_epi64((const __m128i*) x[i].scales);
        uint32_t hi4;
        std::memcpy(&hi4, x[i].scales + 8, 4);
        const __m128i low4 = _mm_and_si128(_mm_unpacklo_epi64(s_lo8, _mm_srli_epi16(s_lo8, 4)), m15);
        const __m128i hi2 = _mm_slli_epi16(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) hi4), sh_sc), m3_128), 4);
        const __m128i scales128 = _mm_sub_epi8(_mm_or_si128(low4, hi2), m32);
        const __m256i all_sc = _mm256_cvtepi8_epi16(scales128);
        const __m512i sc_in = _mm512_castsi256_si512(all_sc);
        const __m512i sc512 = _mm512_shuffle_i64x2(sc_in, sc_in, 0x50);
        const __m512i sc0 = _mm512_shuffle_epi8(sc512, sh0);
        const __m512i sc1 = _mm512_shuffle_epi8(sc512, sh1);
        const __m512i sc2 = _mm512_shuffle_epi8(sc512, sh2);
        const __m512i sc3 = _mm512_shuffle_epi8(sc512, sh3);
        __m256i hlo = _mm256_loadu_si256((const __m256i*) x[i].hmask);
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+x"(hlo));
#endif
        const __m256i hhi = _mm256_srli_epi16(hlo, 4);
        const __m512i hm = _mm512_inserti64x4(_mm512_castsi256_si512(hlo), hhi, 1);
        __m512i qb = _mm512_loadu_si512((const void*) x[i].qs);
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+v"(qb));
#endif
        const __m512i qu0 = _mm512_ternarylogic_epi32(_mm512_and_si512(qb, m3), _mm512_slli_epi16(hm, 2), m4, 0xF8);
        const __m512i qu1 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(qb, 2), m3),
                                                      _mm512_slli_epi16(hm, 1), m4, 0xF8);
        const __m512i qu2 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(qb, 4), m3), hm, m4, 0xF8);
        const __m512i qu3 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(qb, 6), m3),
                                                      _mm512_srli_epi16(hm, 1), m4, 0xF8);
        for (int t = 0; t < NT; ++t) {
            const Q8KBlk& yb = ap[t]->b[(size_t) i];
            const float d = yb.d * xd;
            const __m512i p0 = _mm512_madd_epi16(sc0, _mm512_maddubs_epi16(qu0, yb.q[0]));
            const __m512i p1 = _mm512_madd_epi16(sc1, _mm512_maddubs_epi16(qu1, yb.q[1]));
            const __m512i p2 = _mm512_madd_epi16(sc2, _mm512_maddubs_epi16(qu2, yb.q[2]));
            const __m512i p3 = _mm512_madd_epi16(sc3, _mm512_maddubs_epi16(qu3, yb.q[3]));
            const __m512i s512 = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
            const __m256i bias = _mm256_slli_epi32(_mm256_madd_epi16(all_sc, yb.bsums), 2);
            const __m256i sumi = _mm256_sub_epi32(
                _mm256_add_epi32(_mm512_castsi512_si256(s512), _mm512_extracti64x4_epi64(s512, 1)), bias);
            // Reduce exact int32 block sum before FP32 multiply-add so positive u*y and -4*bsums cancel in
            // exact integer arithmetic (|isum| <= 2^22 < 2^24, exact in IEEE-754 float; zero FP32 lane cancellation).
            __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sumi), _mm256_extracti128_si256(sumi, 1));
            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
            a_loc[t] = std::fmaf(d, (float) _mm_cvtsi128_si32(s128), a_loc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) acc[t] = a_loc[t];
}

template <int NT>
STRATA_MX512_INLINE void q3k_dot_row(const BlockQ3K* x, int nb, const Q3KPack* const* ap, const __m512i m3,
                                     const __m512i m4, const __m128i m15, const __m128i m3_128, const __m128i m32,
                                     const __m128i sh_sc, const __m512i sh0, const __m512i sh1, const __m512i sh2,
                                     const __m512i sh3, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    q3k_dot_slice<NT>(x, 0, nb, ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, acc);
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template <int NT>
STRATA_MX512_INLINE void q3k_block_rows(const uint8_t* w, size_t row_bytes, int nb, const Q3KPack* const* ap,
                                        const __m512i m3, const __m512i m4, const __m128i m15, const __m128i m3_128,
                                        const __m128i m32, const __m128i sh_sc, const __m512i sh0, const __m512i sh1,
                                        const __m512i sh2, const __m512i sh3, int pf, int r_base, int m, int r_lim,
                                        float (*dst)[NT]) {
    if constexpr (NT >= 3) {
        constexpr int RB = 8;
        constexpr int IT = 5;
        if (nb > 10) {
            alignas(64) __m256 acc[RB][NT];
            for (int r = 0; r < m; r += RB) {
                const int mb = (m - r < RB) ? (m - r) : RB;
                for (int i = 0; i < mb; ++i)
                    for (int t = 0; t < NT; ++t) acc[i][t] = _mm256_setzero_ps();
                for (int i0 = 0; i0 < nb; i0 += IT) {
                    const int i1 = (i0 + IT < nb) ? (i0 + IT) : nb;
                    for (int i = 0; i < mb; ++i) {
                        if (pf > 0 && i0 == 0) pf_mx_rows(w, row_bytes, r_base + r + i + pf, r_lim, 1);
                        q3k_dot_slice<NT>((const BlockQ3K*) (w + (size_t) (r_base + r + i) * row_bytes), i0, i1, ap,
                                          m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, acc[i]);
                    }
                }
                for (int i = 0; i < mb; ++i)
                    for (int t = 0; t < NT; ++t) dst[r + i][t] = hsum_float_8(acc[i][t]);
            }
            return;
        }
    }
    for (int i = 0; i < m; ++i) {
        if (pf > 0) pf_mx_rows(w, row_bytes, r_base + i + pf, r_lim, 1);
        q3k_dot_row<NT>((const BlockQ3K*) (w + (size_t) (r_base + i) * row_bytes), nb, ap, m3, m4, m15, m3_128, m32,
                        sh_sc, sh0, sh1, sh2, sh3, dst[i]);
    }
}

template <int NT>
STRATA_MX512_INLINE void q3k_block_rows_bsums(const uint8_t* w, size_t row_bytes, int nb, const Q8KPack* const* ap,
                                              const __m512i m3, const __m512i m4, const __m128i m15,
                                              const __m128i m3_128, const __m128i m32, const __m128i sh_sc,
                                              const __m512i sh0, const __m512i sh1, const __m512i sh2,
                                              const __m512i sh3, int pf, int r_base, int m, int r_lim,
                                              float (*dst)[NT]) {
    if constexpr (NT >= 5) {
        constexpr int RB = 8;
        constexpr int IT = 5;
        if (nb > 10) {
            alignas(64) float acc[RB][NT];
            for (int r = 0; r < m; r += RB) {
                const int mb = (m - r < RB) ? (m - r) : RB;
                for (int i = 0; i < mb; ++i)
                    for (int t = 0; t < NT; ++t) acc[i][t] = 0.0f;
                for (int i0 = 0; i0 < nb; i0 += IT) {
                    const int i1 = (i0 + IT < nb) ? (i0 + IT) : nb;
                    for (int i = 0; i < mb; ++i) {
                        if (pf > 0 && i0 == 0) pf_mx_rows(w, row_bytes, r_base + r + i + pf, r_lim, 1);
                        q3k_dot_slice_bsums<NT>((const BlockQ3K*) (w + (size_t) (r_base + r + i) * row_bytes), i0, i1,
                                                ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, acc[i]);
                    }
                }
                for (int i = 0; i < mb; ++i)
                    for (int t = 0; t < NT; ++t) dst[r + i][t] = acc[i][t];
            }
            return;
        }
    }
    for (int i = 0; i < m; ++i) {
        if (pf > 0) pf_mx_rows(w, row_bytes, r_base + i + pf, r_lim, 1);
        float acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        q3k_dot_slice_bsums<NT>((const BlockQ3K*) (w + (size_t) (r_base + i) * row_bytes), 0, nb, ap, m3, m4, m15,
                                m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, acc);
        for (int t = 0; t < NT; ++t) dst[i][t] = acc[t];
    }
}

template <int NT>
void q3k_rows_nt(const uint8_t* w, size_t row_bytes, int n, const Q3KPack* const* ap, float* const* out, int r0,
                 int r1) {
    const int nb = n / 256;
    const int pf = mx512_pf_rows();
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i m4 = _mm512_set1_epi8(4);
    const __m128i m15 = _mm_set1_epi8(0x0f);
    const __m128i m3_128 = _mm_set1_epi8(0x03);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m128i sh_sc = _mm_setr_epi32(0, 2, 4, 6);
    const __m512i sh0 = _mm512_load_si512((const void*) kQ2KShuf[0]);
    const __m512i sh1 = _mm512_load_si512((const void*) kQ2KShuf[1]);
    const __m512i sh2 = _mm512_load_si512((const void*) kQ2KShuf[2]);
    const __m512i sh3 = _mm512_load_si512((const void*) kQ2KShuf[3]);
    constexpr int kChunk = 32;
    float res[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        q3k_block_rows<NT>(w, row_bytes, nb, ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, pf, rc, m, r1, res);
        for (int i = 0; i < m; ++i)
            for (int t = 0; t < NT; ++t) out[t][rc + i] = res[i][t];
    }
}

template <int NT>
void q3k_gu_nt(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const Q3KPack* const* ap,
               float* const* ff, int r0, int r1, float lim) {
    const int nb = n / 256;
    const int pf = mx512_pf_rows();
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i m4 = _mm512_set1_epi8(4);
    const __m128i m15 = _mm_set1_epi8(0x0f);
    const __m128i m3_128 = _mm_set1_epi8(0x03);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m128i sh_sc = _mm_setr_epi32(0, 2, 4, 6);
    const __m512i sh0 = _mm512_load_si512((const void*) kQ2KShuf[0]);
    const __m512i sh1 = _mm512_load_si512((const void*) kQ2KShuf[1]);
    const __m512i sh2 = _mm512_load_si512((const void*) kQ2KShuf[2]);
    const __m512i sh3 = _mm512_load_si512((const void*) kQ2KShuf[3]);
    constexpr int kChunk = 32;
    float gb[kChunk][NT], ub[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        q3k_block_rows<NT>(gate, gu_row, nb, ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, pf, rc, m, r1, gb);
        q3k_block_rows<NT>(up, gu_row, nb, ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, pf, rc, m, r1, ub);
        apply_glu_chunk<NT>(gb, ub, ff, rc, m, lim);
    }
}

template <int NT>
void q3k_rows_bsums_nt(const uint8_t* w, size_t row_bytes, int n, const Q8KPack* const* ap, float* const* out, int r0,
                       int r1) {
    const int nb = n / 256;
    const int pf = mx512_pf_rows();
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i m4 = _mm512_set1_epi8(4);
    const __m128i m15 = _mm_set1_epi8(0x0f);
    const __m128i m3_128 = _mm_set1_epi8(0x03);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m128i sh_sc = _mm_setr_epi32(0, 2, 4, 6);
    const __m512i sh0 = _mm512_load_si512((const void*) kQ2KShuf[0]);
    const __m512i sh1 = _mm512_load_si512((const void*) kQ2KShuf[1]);
    const __m512i sh2 = _mm512_load_si512((const void*) kQ2KShuf[2]);
    const __m512i sh3 = _mm512_load_si512((const void*) kQ2KShuf[3]);
    constexpr int kChunk = 32;
    float res[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        q3k_block_rows_bsums<NT>(w, row_bytes, nb, ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, pf, rc, m,
                                 r1, res);
        for (int i = 0; i < m; ++i)
            for (int t = 0; t < NT; ++t) out[t][rc + i] = res[i][t];
    }
}

template <int NT>
void q3k_gu_bsums_nt(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const Q8KPack* const* ap,
                     float* const* ff, int r0, int r1, float lim) {
    const int nb = n / 256;
    const int pf = mx512_pf_rows();
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i m4 = _mm512_set1_epi8(4);
    const __m128i m15 = _mm_set1_epi8(0x0f);
    const __m128i m3_128 = _mm_set1_epi8(0x03);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m128i sh_sc = _mm_setr_epi32(0, 2, 4, 6);
    const __m512i sh0 = _mm512_load_si512((const void*) kQ2KShuf[0]);
    const __m512i sh1 = _mm512_load_si512((const void*) kQ2KShuf[1]);
    const __m512i sh2 = _mm512_load_si512((const void*) kQ2KShuf[2]);
    const __m512i sh3 = _mm512_load_si512((const void*) kQ2KShuf[3]);
    constexpr int kChunk = 32;
    float gb[kChunk][NT], ub[kChunk][NT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int m = (r1 - rc < kChunk) ? (r1 - rc) : kChunk;
        q3k_block_rows_bsums<NT>(gate, gu_row, nb, ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, pf, rc, m,
                                 r1, gb);
        q3k_block_rows_bsums<NT>(up, gu_row, nb, ap, m3, m4, m15, m3_128, m32, sh_sc, sh0, sh1, sh2, sh3, pf, rc, m,
                                 r1, ub);
        apply_glu_chunk<NT>(gb, ub, ff, rc, m, lim);
    }
}

}  // namespace

void mx512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                int r1) {
    const int ver = mx512_version();
    const BlockQ8* y[8];
    const int nb = n / 32;
    if (ver == 2) {
        thread_local PackCache<ActPackN2, BlockQ8, 64> cache;
        const ActPackN2* pn2[8];
        for (int t = 0; t < nt; ++t) y[t] = (const BlockQ8*) act[t];
        cache.acquire(act, nt, nb, pn2);
        switch (nt) {
            case 1: rows_nt512n2<1>(w, row_bytes, n, y, pn2, out, r0, r1); break;
            case 2: rows_nt512n2<2>(w, row_bytes, n, y, pn2, out, r0, r1); break;
            case 3: rows_nt512n2<3>(w, row_bytes, n, y, pn2, out, r0, r1); break;
            case 4: rows_nt512n2<4>(w, row_bytes, n, y, pn2, out, r0, r1); break;
            case 5: rows_nt512n2<5>(w, row_bytes, n, y, pn2, out, r0, r1); break;
            case 6: rows_nt512n2<6>(w, row_bytes, n, y, pn2, out, r0, r1); break;
            case 7: rows_nt512n2<7>(w, row_bytes, n, y, pn2, out, r0, r1); break;
            default: rows_nt512n2<8>(w, row_bytes, n, y, pn2, out, r0, r1); break;
        }
        return;
    }
    if (ver == 1) {   // the activations in the weights' unpack order (fewer shuffles a block pair)
        thread_local ActPackN pn[8];
        for (int t = 0; t < nt; ++t) {
            y[t] = (const BlockQ8*) act[t];
            pn[t].build(y[t], nb);
        }
        switch (nt) {
            case 1: rows_nt512n<1>(w, row_bytes, n, y, pn, out, r0, r1); break;
            case 2: rows_nt512n<2>(w, row_bytes, n, y, pn, out, r0, r1); break;
            case 3: rows_nt512n<3>(w, row_bytes, n, y, pn, out, r0, r1); break;
            case 4: rows_nt512n<4>(w, row_bytes, n, y, pn, out, r0, r1); break;
            case 5: rows_nt512n<5>(w, row_bytes, n, y, pn, out, r0, r1); break;
            case 6: rows_nt512n<6>(w, row_bytes, n, y, pn, out, r0, r1); break;
            case 7: rows_nt512n<7>(w, row_bytes, n, y, pn, out, r0, r1); break;
            default: rows_nt512n<8>(w, row_bytes, n, y, pn, out, r0, r1); break;
        }
        return;
    }
    thread_local ActPack packs[8];
    for (int t = 0; t < nt; ++t) {
        y[t] = (const BlockQ8*) act[t];
        packs[t].build(y[t], nb);
    }
    switch (nt) {
        case 1: rows_nt512<1>(w, row_bytes, n, y, packs, out, r0, r1); break;
        case 2: rows_nt512<2>(w, row_bytes, n, y, packs, out, r0, r1); break;
        case 3: rows_nt512<3>(w, row_bytes, n, y, packs, out, r0, r1); break;
        case 4: rows_nt512<4>(w, row_bytes, n, y, packs, out, r0, r1); break;
        case 5: rows_nt512<5>(w, row_bytes, n, y, packs, out, r0, r1); break;
        case 6: rows_nt512<6>(w, row_bytes, n, y, packs, out, r0, r1); break;
        case 7: rows_nt512<7>(w, row_bytes, n, y, packs, out, r0, r1); break;
        default: rows_nt512<8>(w, row_bytes, n, y, packs, out, r0, r1); break;
    }
}

namespace {
// Shared Q8KPack cache for q2k512 and q3k512_bsums so mixed Q2_K/Q3_K layers reuse packed activations directly.
PackCache<Q8KPack, BlockQ8K, 64>& tl_q8k_cache() {
    thread_local PackCache<Q8KPack, BlockQ8K, 64> cache;
    return cache;
}
}  // namespace

void mx512_gu_rows(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1, float swiglu_limit) {
    const BlockQ8* y[8];
    const int nb = n / 32;
    thread_local PackCache<ActPackN2, BlockQ8, 64> cache;
    const ActPackN2* pn2[8];
    for (int t = 0; t < nt; ++t) y[t] = (const BlockQ8*) act[t];
    cache.acquire(act, nt, nb, pn2);
    switch (nt) {
        case 1: gu_nt512n2<1>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
        case 2: gu_nt512n2<2>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
        case 3: gu_nt512n2<3>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
        case 4: gu_nt512n2<4>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
        case 5: gu_nt512n2<5>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
        case 6: gu_nt512n2<6>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
        case 7: gu_nt512n2<7>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
        default: gu_nt512n2<8>(gate, up, gu_row, n, y, pn2, ff, r0, r1, swiglu_limit); break;
    }
}

void q2k512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    const int nb = n / 256;
    auto& cache = tl_q8k_cache();
    const Q8KPack* packs[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = nt - t0 < 8 ? nt - t0 : 8;
        cache.acquire(act + t0, m, nb, packs);
        switch (m) {
            case 1: q2k_rows_nt<1>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 2: q2k_rows_nt<2>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 3: q2k_rows_nt<3>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 4: q2k_rows_nt<4>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 5: q2k_rows_nt<5>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 6: q2k_rows_nt<6>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 7: q2k_rows_nt<7>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            default: q2k_rows_nt<8>(w, row_bytes, n, packs, out + t0, r0, r1); break;
        }
    }
}

void q2k512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float swiglu_limit) {
    const int nb = n / 256;
    auto& cache = tl_q8k_cache();
    const Q8KPack* packs[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = nt - t0 < 8 ? nt - t0 : 8;
        cache.acquire(act + t0, m, nb, packs);
        switch (m) {
            case 1: q2k_gu_nt<1>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 2: q2k_gu_nt<2>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 3: q2k_gu_nt<3>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 4: q2k_gu_nt<4>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 5: q2k_gu_nt<5>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 6: q2k_gu_nt<6>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 7: q2k_gu_nt<7>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            default: q2k_gu_nt<8>(blob, gu_row, up_off, n, packs, ff + t0, r0, r1, swiglu_limit); break;
        }
    }
}

void q3k512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    if (r0 >= r1 || nt <= 0 || n <= 0) return;
    const int nb = n / 256;
    thread_local PackCache<Q3KPack, BlockQ8K, 64> cache;
    const Q3KPack* packs[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = nt - t0 < 8 ? nt - t0 : 8;
        cache.acquire(act + t0, m, nb, packs);
        switch (m) {
            case 1: q3k_rows_nt<1>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 2: q3k_rows_nt<2>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 3: q3k_rows_nt<3>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 4: q3k_rows_nt<4>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 5: q3k_rows_nt<5>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 6: q3k_rows_nt<6>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 7: q3k_rows_nt<7>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            default: q3k_rows_nt<8>(w, row_bytes, n, packs, out + t0, r0, r1); break;
        }
    }
}

void q3k512_gu_rows(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float swiglu_limit) {
    if (r0 >= r1 || nt <= 0 || n <= 0) return;
    const int nb = n / 256;
    thread_local PackCache<Q3KPack, BlockQ8K, 64> cache;
    const Q3KPack* packs[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = nt - t0 < 8 ? nt - t0 : 8;
        cache.acquire(act + t0, m, nb, packs);
        switch (m) {
            case 1: q3k_gu_nt<1>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 2: q3k_gu_nt<2>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 3: q3k_gu_nt<3>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 4: q3k_gu_nt<4>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 5: q3k_gu_nt<5>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 6: q3k_gu_nt<6>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 7: q3k_gu_nt<7>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            default: q3k_gu_nt<8>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
        }
    }
}

void q3k512_rows_bsums(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                       int r0, int r1) {
    if (r0 >= r1 || nt <= 0 || n <= 0) return;
    const int nb = n / 256;
    auto& cache = tl_q8k_cache();
    const Q8KPack* packs[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = nt - t0 < 8 ? nt - t0 : 8;
        cache.acquire(act + t0, m, nb, packs);
        switch (m) {
            case 1: q3k_rows_bsums_nt<1>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 2: q3k_rows_bsums_nt<2>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 3: q3k_rows_bsums_nt<3>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 4: q3k_rows_bsums_nt<4>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 5: q3k_rows_bsums_nt<5>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 6: q3k_rows_bsums_nt<6>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            case 7: q3k_rows_bsums_nt<7>(w, row_bytes, n, packs, out + t0, r0, r1); break;
            default: q3k_rows_bsums_nt<8>(w, row_bytes, n, packs, out + t0, r0, r1); break;
        }
    }
}

void q3k512_gu_rows_bsums(const uint8_t* gate, const uint8_t* up, size_t gu_row, int n, const void* const* act, int nt,
                          float* const* ff, int r0, int r1, float swiglu_limit) {
    if (r0 >= r1 || nt <= 0 || n <= 0) return;
    const int nb = n / 256;
    auto& cache = tl_q8k_cache();
    const Q8KPack* packs[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = nt - t0 < 8 ? nt - t0 : 8;
        cache.acquire(act + t0, m, nb, packs);
        switch (m) {
            case 1: q3k_gu_bsums_nt<1>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 2: q3k_gu_bsums_nt<2>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 3: q3k_gu_bsums_nt<3>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 4: q3k_gu_bsums_nt<4>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 5: q3k_gu_bsums_nt<5>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 6: q3k_gu_bsums_nt<6>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            case 7: q3k_gu_bsums_nt<7>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
            default: q3k_gu_bsums_nt<8>(gate, up, gu_row, n, packs, ff + t0, r0, r1, swiglu_limit); break;
        }
    }
}

}  // namespace strata::kernels::cpu
