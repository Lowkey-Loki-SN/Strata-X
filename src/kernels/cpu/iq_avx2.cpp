// src/kernels/cpu/iq_avx2.cpp - the i-quant expert rows in 256-bit lanes, several tokens at once.
//
// The AVX-512 kernels' (iq_avx512.cpp) multi-token scheme on the CPUs without AVX-512 (AMD Zen 2/3, Intel
// Core 12th-14th gen and Core Ultra): each 32-value chunk is decoded once - grid lookups, one sign vector,
// one scale vector - and every token of the verify window applies them with a load, a `sign`, a `maddubs`,
// a `madd` and an `add`.  ggml-cpu's own AVX2 dot products for these formats are single-token: every token
// re-does the codebook lookups and the sign expansion.  The sign vector is ggml's bit_selector pattern
// (ggml-cpu/arch/x86/quants.c): pshufb-broadcast of each sign byte, AND with the bit selector, CMPEQ, OR
// with one, `vpsignb`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references) - only the
// order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).  IQ1_M stays on ggml-cpu.
//
// IQ3_XXS, IQ3_S and IQ2_S also have a gathered decode (Fmt32<118>, <121>, <122>): the grid indices built in a
// register and read with one vpgather, the same words into the same lanes, so the same bits.  Where it is faster
// depends on the core, so STRATA_IQ256_GATHER picks it per thread (expert_layout.hpp, cpu_gather_fast_here).
//
// Where the CPU has AVX-VNNI (cpu_avxvnni_ok: Alder Lake, Sapphire Rapids and later) the row kernels take a second
// copy with vpdpwssd / vpdpbusd (iq_avx2_rows.inl), the same integer sums.
//
// This file is compiled for AVX2 and must not run anything before the engine's cpu_avx2_ok() check: no runtime
// initializer at namespace scope (#391, 016ea2e), the switches are read on first use.
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/mx_avx2.hpp"
#include "strata/kernels/glu_act.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

// STRATA_AVXVNNI (CMake: the compiler has the AVX-VNNI intrinsics): GCC and Clang compile them only inside functions
// with target("avxvnni") - the VNNI copy of iq_avx2_rows.inl.
#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if STRATA_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define STRATA_AVXVNNI_FN __attribute__((target("avxvnni")))
#else
#define STRATA_AVXVNNI_FN
#endif

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// 32 sign bits -> 32 bytes of -1 (bit set) / +1: ggml's bit_selector pattern, shared by all tokens.
inline __m256i sgn_vec(uint32_t m) {
    const __m128i bm = _mm_set1_epi32((int) m);
    const __m128i lo = _mm_shuffle_epi8(bm, _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1));
    const __m128i hi = _mm_shuffle_epi8(bm, _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i bits = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// The same sign vector read in place from the half's four sign bytes (IQ3_S, IQ2_S): the bytes come in as one
// broadcast load (vpbroadcastd from memory, a load uop) and ONE pshufb expands them, instead of sgn_vec's two
// pshufb + inserti128 - three uops on the single shuffle port of Haswell-class cores, one here.
inline __m256i sgn_vec_at(const uint8_t* p) {
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int) u32(p)),
                                             _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                              2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// The two 16-value scales of one 32-value half (IQ2_XS, IQ2_S): int16 lanes 0-7 = a (values 0-15),
// 8-15 = b (values 16-31).  NOT a broadcast dword [a,b] - that would alternate the scales lane by lane.
inline __m256i sc16(int a, int b) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) a)),
                                   _mm_set1_epi16((short) b), 1);
}
// One scale for the whole 32-value half (IQ2_XXS, IQ3_XXS, IQ3_S).
inline __m256i sc32(int s) { return _mm256_set1_epi16(s); }

// keven_signs_q2xs (ggml keeps it static in arch/x86/quants.c): one u64 per 7-bit sign index, byte k
// = 0xFF when bit k of ksigns_iq2xs[i] is set, 0x01 otherwise.  With this a whole 32-value sign vector
// is four scalar loads and a set_epi64x - no ksigns byte packing chain and no bit_selector expansion.
//
// Computed at COMPILE time (constexpr), so this file has no static constructor at all.  This TU is compiled
// for AVX2, and a runtime constructor here runs before main() on every CPU: MSVC turned its variable shift
// into BMI2 `shlx` (#391, demetree: strata.exe exited 0xC000001D before printing anything on a Sandy Bridge
// Xeon) and GCC vectorised the loop into AVX2 (`vpbroadcastb`, found on an AVX-only Xeon E5 by the
// Strata_Dirigo fork).  ksigns_iq2xs[i] is i's 7 bits plus an even-parity bit 7 (ggml-common.h); a const
// array is not usable in a constant expression, so the byte is derived the same way here, and
// native_expert_parity checks these kernels against ggml-cpu's.
struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);          // == ksigns_iq2xs[i]
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
static constexpr EvenSigns even_signs{};
static_assert(even_signs.v[0] == 0x0101010101010101ull && even_signs.v[1] == 0xFF010101010101FFull,
              "keven_signs_q2xs: byte k = 0xFF when bit k of ksigns_iq2xs[i] is set");

// IQ3_S / IQ2_S grid indices: the high index bits of a 32-value half (one qh byte) spread one index per byte,
// so a single punpcklbw puts them next to the low index bytes and every grid lookup is a 16-bit load plus the
// table load - instead of a shift, a mask and an or per index.  IQ3_S: byte k = bit k (the 9th bit of index k).
// IQ2_S: byte k = bits 2k,2k+1 (bits 8-9 of index k), k < 4.  constexpr for the same reason as EvenSigns.
struct HiSpread {
    uint64_t iq3s[256];
    uint64_t iq2s[256];
    constexpr HiSpread() : iq3s{}, iq2s{} {
        for (int h = 0; h < 256; ++h) {
            uint64_t r3 = 0, r2 = 0;
            for (int k = 0; k < 8; ++k) r3 |= (uint64_t) ((h >> k) & 1) << (8 * k);
            for (int k = 0; k < 4; ++k) r2 |= (uint64_t) ((h >> (2 * k)) & 3) << (8 * k);
            iq3s[h] = r3;
            iq2s[h] = r2;
        }
    }
};
static constexpr HiSpread hi_spread{};
static_assert(hi_spread.iq3s[0x81] == 0x0100000000000001ull && hi_spread.iq2s[0xE4] == 0x0000000003020100ull,
              "hi_spread: one high-bit group per index byte");

// The (2s+1) scale vectors as tables (IQ3_S: one 4-bit scale per 32-value half; IQ2_S: one scale byte holding
// the two 16-value scales of the half) - one load instead of the shift/or/broadcast chain of sc32()/sc16().
struct ScaleVecs {
    int16_t s32[16][16];    // all 16 lanes = 2s+1
    int16_t s16[256][16];   // lanes 0-7 = 2*(b&15)+1, lanes 8-15 = 2*(b>>4)+1 (the layout sc16() builds)
    constexpr ScaleVecs() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = (int16_t) (2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t) (2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t) (2 * (b >> 4) + 1);
            }
    }
};
static constexpr ScaleVecs scale_vecs{};
static_assert(scale_vecs.s32[15][0] == 31 && scale_vecs.s16[0x2F][7] == 31 && scale_vecs.s16[0x2F][8] == 5,
              "scale_vecs: 2s+1, low nibble in lanes 0-7");

// 32-bit packed (2s+1, 2s+1) table in one 64 B cache line for direct memory vpbroadcastd without shuffle uops.
struct OddScale32 {
    alignas(64) uint32_t v[16];
    constexpr OddScale32() : v{} {
        for (int s = 0; s < 16; ++s) {
            const uint32_t o = (uint32_t) (2 * s + 1);
            v[s] = o | (o << 16);
        }
    }
};
static constexpr OddScale32 odd_scale32{};
static_assert(odd_scale32.v[0] == 0x00010001u && odd_scale32.v[15] == 0x001F001Fu, "odd_scale32");

inline __m256i scale_vec(const int16_t* lanes) { return _mm256_loadu_si256((const __m256i*) lanes); }

// The low index bytes q[0..7] interleaved with the spread high bits: eight 16-bit grid indices in sp[].
inline void grid_indices(const uint8_t* q, uint64_t hi, uint16_t* sp) {
    _mm_storeu_si128((__m128i*) sp, _mm_unpacklo_epi8(_mm_cvtsi64_si128((long long) u64(q)),
                                                      _mm_cvtsi64_si128((long long) hi)));
}

inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// E-2 (iq_avx512.cpp) on the AVX-2 path: the pool streams the expert rows from DRAM at ~25 GB/s (4 KB pages
// when large pages are refused), so ask for the bytes a few blocks before the decode needs them - 2048 B is
// two gate/up rows ahead, a row is ~1 KB.  Same switch as the AVX-512 kernels: STRATA_IQ_PREFETCH is the
// distance in bytes, 0 = off, default 2048.  Measured on a Zen 3 5700X3D (no AVX-512) on IQ3_S decode: -4% on
// the gate/up phase, +1.0 GB/s over the rows, -1.3% ms/round end to end.  The non-temporal hint measured
// worse than T0 at the same distance, so this keeps T0.
int prefetch_distance() {
    static const int d = [] {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    return d;
}

template <int BYTES = 128>
inline void rows_ahead(const uint8_t* blk, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*) blk + pf, _MM_HINT_T0);
    if constexpr (BYTES > 80) _mm_prefetch((const char*) blk + pf + 64, _MM_HINT_T0);
}

// ---- per format: one 32-value half (values 64*j + 32*half .. +31) -> grid magnitudes, sign vector, scales
template <int TY> struct Fmt32;

template <> struct Fmt32<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32(q), w1 = u32(q + 4);
        g = _mm256_set_epi64x((long long) iq2xxs_grid[w0 >> 24], (long long) iq2xxs_grid[(w0 >> 16) & 255],
                              (long long) iq2xxs_grid[(w0 >> 8) & 255], (long long) iq2xxs_grid[w0 & 255]);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127],
                                (long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
        sc = sc32(2 * (int) (w1 >> 28) + 1);
    }
};

template <> struct Fmt32<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        uint16_t v[8];
        std::memcpy(v, b + 2 + 16 * j, 16);
        const int o = 4 * half;
        g = _mm256_set_epi64x((long long) iq2xs_grid[v[o + 3] & 511], (long long) iq2xs_grid[v[o + 2] & 511],
                              (long long) iq2xs_grid[v[o + 1] & 511], (long long) iq2xs_grid[v[o] & 511]);
        uint32_t s = 0;
        for (int l = 0; l < 4; ++l) s |= (uint32_t) ksigns_iq2xs[v[o + l] >> 9] << (8 * l);
        sgn = sgn_vec(s);
        const uint8_t sb = b[66 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        // grid_indices reads 8 index bytes; only the first 4 are this half's (the rest stay inside the block)
        alignas(16) uint16_t sp[8];
        grid_indices(b + 2 + 8 * j + 4 * half, hi_spread.iq2s[b[66 + 2 * j + half]], sp);
        g = _mm256_set_epi64x((long long) iq2s_grid[sp[3]], (long long) iq2s_grid[sp[2]],
                              (long long) iq2s_grid[sp[1]], (long long) iq2s_grid[sp[0]]);
        sgn = sgn_vec_at(b + 2 + 32 + 8 * j + 4 * half);
        sc = scale_vec(scale_vecs.s16[b[74 + 2 * j + half]]);
    }
};

template <> struct Fmt32<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w >> 21) & 127], (long long) even_signs.v[(w >> 14) & 127],
                                (long long) even_signs.v[(w >> 7) & 127], (long long) even_signs.v[w & 127]);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

template <> struct Fmt32<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        alignas(16) uint16_t sp[8];
        grid_indices(q, hi_spread.iq3s[h], sp);
#define G3(k) (int) iq3s_grid[sp[k]]
        g = _mm256_set_epi32(G3(7), G3(6), G3(5), G3(4), G3(3), G3(2), G3(1), G3(0));
#undef G3
        sgn = sgn_vec_at(b + 74 + 8 * j + 4 * half);
        const uint8_t s = b[106 + j];
        sc = scale_vec(scale_vecs.s32[half ? s >> 4 : s & 15]);
    }
};

// ---- the gathered decodes (STRATA_IQ256_GATHER, see the top of the file): each its format's Fmt32 bit for bit
// The 32 sign bits of a half from the j's 8 sign bytes: one broadcast and one shuffle (sgn_vec: two and an insert).
inline __m256i sgn_half(const uint8_t* m8, int half) {
    const __m256i sb = _mm256_shuffle_epi8(
        _mm256_set1_epi64x((long long) u64(m8)),
        half ? _mm256_setr_epi8(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7)
             : _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, sel), sel), _mm256_set1_epi8(1));
}
// The four 7-bit even-sign indices of a u32 (bits 0-6, 7-13, 14-20, 21-27) -> their four masks, one gather.
inline __m256i even_signs4(uint32_t w) {
    const __m128i idx = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) w), _mm_setr_epi32(0, 7, 14, 21)),
                                      _mm_set1_epi32(127));
    return _mm256_i32gather_epi64((const long long*) even_signs.v, idx, 8);
}

// IQ3_S: the eight 9-bit grid indices built in one register (8 low bits from qs, the 9th from bit k of qh) and read
// with one gather; the scalar form spends ~7 shuffle-port uops per half on vpinsrd and runs the index arithmetic on
// the scalar ports.  On a 14900KF's P-cores, gate/up rows of an IQ3_S expert at three tokens: 0.40 -> 0.27 ms.
template <> struct Fmt32<121> {
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
        const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int) h),
                                                              _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                                            _mm256_set1_epi32(0x100));
        g = _mm256_i32gather_epi32((const int*) iq3s_grid, _mm256_or_si256(lo, hb), 4);
        sgn = sgn_half(b + 74 + 8 * j, half);
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    }
};

// IQ3_XXS: the grid entries and the four even-sign masks each by one gather.  P-core gate/up rows at three tokens:
// 0.26 -> 0.24 ms.
template <> struct Fmt32<118> {
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)), 4);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = even_signs4(w);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

// IQ2_S: the four 10-bit grid indices (qs byte k, bits 2k and 2k+1 of qh at bits 8-9) by one 64-bit gather and the
// explicit sign bits from one broadcast.  P-core gate/up rows at three tokens: 0.31 -> 0.27 ms.  IQ2_XXS measured 4%
// slower gathered (its four 8-byte grid loads are few enough already) and IQ2_XS has its own sign decode, so both
// keep their Fmt32 everywhere.
template <> struct Fmt32<122> {
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m128i idx = _mm_or_si128(
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) u32(qs))),
            _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32((int) h), _mm_setr_epi32(8, 6, 4, 2)), _mm_set1_epi32(0x300)));
        g = _mm256_i32gather_epi64((const long long*) iq2s_grid, idx, 8);
        sgn = sgn_half(b + 2 + 32 + 8 * j, half);
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<23> {   // IQ4_XS: d, scales_h, scales_l[4], qs[128] - 136 B, 8 signed sub-scales
    // ggml's ggml_vec_dot_iq4_xs_q8_K: the same 16-value codebook as IQ4_NL, but each of the eight 32-value
    // sub-blocks carries its own 6-bit scale, read as two nibbles of scales_l[p] plus two bits of scales_h, and
    // used SIGNED as (ls - 32).  The scale therefore folds into the int16 operand of madd_epi16 instead of
    // becoming a float multiply per sub-block, and the codebook sign is carried the way iq4nl_rows does it.
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const int H = 2 * j + half;   // the eight 32-value sub-blocks, in the order the activation bytes come
        const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
        const __m128i bits = _mm_loadu_si128((const __m128i*) (b + 8 + 16 * H));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i q4 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)), 1);
        g   = _mm256_sign_epi8(q4, q4);                       // |w|, the unsigned operand of maddubs
        sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);      // w's sign, applied to the activation
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
        sc = _mm256_set1_epi16((short) (ls - 32));
    }
};

// ---- moex (DSV41_BACKLOG #142, DSV41_PLAN §75): a group's 64 values decoded at once on AVX-512 (F, BW, VL and BMI2 - no VNNI
// or VBMI, so a Skylake-SP runs it), the products as before in 256-bit halves.  Per group j: the two halves' grid entries by ONE
// gather into a 512-bit register (the entries Fmt32 reads, into the same lanes: half 0 in the low 256 bits), and the 64 signs
// as a mask in a general register - no sign table loads and no shuffles; the row kernel negates the activation under the mask
// (vpsubb with a k register), which is vpsignb's result for a sign vector of +-1.  The same int32 lane sums and the same float
// tail as Fmt32: the same bits (iq_avx2_parity runs every variant against the scalar one).  The wide path keeps 256-bit
// multiplies; the opt-in wide512 path below (STRATA_IQ512_ZMM=1) uses 512-bit multiplies too.
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_AVX512BW_FN __attribute__((target("avx512f,avx512bw,avx512vl,bmi2,avx2,fma")))
#define STRATA_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define STRATA_AVX512BW_FN
#define STRATA_ALWAYS_INLINE __forceinline
#endif

// The even-parity sign bytes of two u32 words' four 7-bit indices each (bits 0-27): byte k = ksigns_iq2xs[index k], the 64
// signs of a group as mask bits (bit set: negative).  pdep spreads the 56 bits over 8 bytes (bits 56-63 of its source are
// ignored because the mask has 56 set bits, so w1 needs no mask); left-shift parity folds bits 0-6 of each byte directly
// into bit 7 (bit 7 starts 0, so no cross-byte carry affects bit 7).
STRATA_AVX512BW_FN STRATA_ALWAYS_INLINE uint64_t even_mask64(uint32_t w0, uint32_t w1) {
    const uint64_t x = _pdep_u64((uint64_t) (w0 & 0x0FFFFFFFu) | ((uint64_t) w1 << 28), 0x7F7F7F7F7F7F7F7Full);
    uint64_t p = x ^ (x << 4);
    p ^= p << 2;
    p ^= p << 1;
    return x | (p & 0x8080808080808080ull);
}

// Block-level permute masks for IQ2_XS (16 packed odd-scale dwords -> 4 per 64-val group) and IQ3_XXS (8 -> 2 per group).
struct BlockScalePerms {
    alignas(64) int32_t iq17[4][16];
    alignas(64) int32_t iq18[4][16];
    constexpr BlockScalePerms() : iq17{}, iq18{} {
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 16; ++l) {
                iq17[j][l] = 4 * j + (l >> 2);
                iq18[j][l] = 2 * j + (l >> 3);
            }
        }
    }
};
static constexpr BlockScalePerms blk_scale_perms{};

// One-token rows of IQ2_XXS, IQ3_XXS, IQ3_S and IQ4_XS under STRATA_IQ512_ZMM=1 (Fmt64One): a block's sub-block scales (and
// its sign or high bits, where the format has them) are unpacked once, in vector registers, where Fmt64's decode512 unpacks
// them per 64 values in general-purpose registers. The grid values, signs and scales are the same, so the sums are
// (iq_avx2_parity). Rows of two or more tokens keep decode512 (IQ4_XS's gate/up pairing up to 4 tokens).

// The 32 sign bytes of eight packed dwords (4 x 7 sign bits, then a 4-bit scale): each 7-bit index with its even-parity bit.
STRATA_AVX512BW_FN STRATA_ALWAYS_INLINE __m256i even_signs256(__m256i w) {
    const __m256i b0 = _mm256_and_si256(w, _mm256_set1_epi32(0x0000007f));
    const __m256i b1 = _mm256_and_si256(_mm256_add_epi32(w, w), _mm256_set1_epi32(0x00007f00));
    const __m256i b2 = _mm256_and_si256(_mm256_slli_epi32(w, 2), _mm256_set1_epi32(0x007f0000));
    const __m256i b3 = _mm256_and_si256(_mm256_slli_epi32(w, 3), _mm256_set1_epi32(0x7f000000));
    const __m256i x = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
    const __m256i lut = _mm256_setr_epi8(
        0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80,
        (char) 0x80, 0, 0, (char) 0x80, 0, (char) 0x80, (char) 0x80, 0,
        0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80,
        (char) 0x80, 0, 0, (char) 0x80, 0, (char) 0x80, (char) 0x80, 0);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i plo = _mm256_shuffle_epi8(lut, _mm256_and_si256(x, m4));
    const __m256i phi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), m4));
    return _mm256_xor_si256(x, _mm256_xor_si256(plo, phi));
}


// Group J's 64 sign bits as a mask.
template <int J>
STRATA_AVX512BW_FN STRATA_ALWAYS_INLINE __mmask64 sign_mask64(__m256i sgn) {
    if constexpr (J == 0) return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_castsi256_si128(sgn)));
    else if constexpr (J == 1) return _cvtu64_mask64((uint64_t) _mm_extract_epi64(_mm256_castsi256_si128(sgn), 1));
    else if constexpr (J == 2) return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_extracti128_si256(sgn, 1)));
    else return _cvtu64_mask64((uint64_t) _mm_extract_epi64(_mm256_extracti128_si256(sgn, 1), 1));
}


template <int TY> struct Fmt64One { static constexpr bool ok = false; };

template <> struct Fmt64One<16> {   // IQ2_XXS
    static constexpr bool ok = true;
    struct Prep { __m256i sgn; __m256i grid; };
    // one 64-byte load holds the block's 32 grid bytes and its eight sign-and-scale dwords
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE Prep prep(const uint8_t* b) {
        const __m512i raw = _mm512_loadu_si512((const void*) (b + 2));
        const __m512i deint = _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15), raw);
        const __m256i w = _mm512_extracti64x4_epi64(deint, 1);
        return {
            even_signs256(w),
            _mm512_castsi512_si256(deint),
        };
    }
    template <int J>
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode(const uint8_t* b, const Prep& p, __m512i& g, __mmask64& km, __m512i& sc) {
        __m128i gb;
        if constexpr (J == 0) gb = _mm256_castsi256_si128(p.grid);
        else if constexpr (J == 1) gb = _mm_bsrli_si128(_mm256_castsi256_si128(p.grid), 8);
        else if constexpr (J == 2) gb = _mm256_extracti128_si256(p.grid, 1);
        else gb = _mm_bsrli_si128(_mm256_extracti128_si256(p.grid, 1), 8);
        g = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(gb), (const long long*) iq2xxs_grid, 8);
        km = sign_mask64<J>(p.sgn);
        // Load scales via broadcast from odd_scale32 (load port, 0 Port-5 shuffles; bit-exact with scale_8to16)
        const uint8_t* q = b + 2 + 16 * J;
        sc = _mm512_mask_set1_epi32(_mm512_set1_epi32((int) odd_scale32.v[q[7] >> 4]), 0xFF00u,
                                    (int) odd_scale32.v[q[15] >> 4]);
    }
};

template <> struct Fmt64One<18> {   // IQ3_XXS
    static constexpr bool ok = true;
    struct Prep { __m256i sgn; };
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE Prep prep(const uint8_t* b) {
        const __m256i w = _mm256_loadu_si256((const __m256i*) (b + 66));
        return { even_signs256(w) };
    }
    template <int J>
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode(const uint8_t* b, const Prep& p, __m512i& g, __mmask64& km, __m512i& sc) {
        g = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * J))),
                                   (const int*) iq3xxs_grid, 4);
        km = sign_mask64<J>(p.sgn);
        const uint8_t* q = b + 66 + 8 * J;
        sc = _mm512_mask_set1_epi32(_mm512_set1_epi32((int) odd_scale32.v[q[3] >> 4]), 0xFF00u,
                                    (int) odd_scale32.v[q[7] >> 4]);
    }
};

template <> struct Fmt64One<21> {   // IQ3_S
    static constexpr bool ok = true;
    struct Prep { uint64_t hb; uint32_t sc; };
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE Prep prep(const uint8_t* b) {
        return { u64(b + 66), u32(b + 106) };
    }
    template <int J>
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode(const uint8_t* b, const Prep& p, __m512i& g, __mmask64& km, __m512i& sc) {
        const __m512i lo = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * J)));
        const __mmask16 hb = (__mmask16) ((p.hb >> (16 * J)) & 0xFFFFu);
        g = _mm512_i32gather_epi32(_mm512_mask_or_epi32(lo, hb, lo, _mm512_set1_epi32(0x100)), (const int*) iq3s_grid, 4);
        km = _cvtu64_mask64(u64(b + 74 + 8 * J));
        const uint32_t s = (p.sc >> (8 * J)) & 0xFFu;
        sc = _mm512_mask_set1_epi32(_mm512_set1_epi32((int) odd_scale32.v[s & 15u]), 0xFF00u,
                                    (int) odd_scale32.v[s >> 4]);
    }
};

// |kvalues_iq4nl[i]|; indices 0..7 are negative (bit 3 == 0), indices 8..15 are positive (bit 3 == 1).
alignas(16) static constexpr uint8_t kvalues_iq4nl_abs[16] = {
    127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113
};

template <> struct Fmt64One<23> {   // IQ4_XS
    static constexpr bool ok = true;
    struct Prep { uint16_t sh; uint32_t sl; };
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE Prep prep(const uint8_t* b) {
        return { u16(b + 2), u32(b + 4) };
    }
    template <int J>
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode(const uint8_t* b, const Prep& p, __m512i& g, __mmask64& km, __m512i& sc) {
        const __m512i vals = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl_abs));
        const __m256i raw = _mm256_loadu_si256((const __m256i*) (b + 8 + 32 * J));
        const __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(raw), _mm256_srli_epi16(raw, 4), 1);
        const __m512i nib = _mm512_and_si512(_mm512_shuffle_i64x2(z, z, 0xD8), _mm512_set1_epi8(0x0f));
        g = _mm512_shuffle_epi8(vals, nib);
        km = _mm512_testn_epi8_mask(nib, _mm512_set1_epi8(8));
        const uint32_t sl = (p.sl >> (8 * J)) & 0xFFu;
        const int ls0 = (int) (sl & 0x0fu) | (((p.sh >> (4 * J)) & 3) << 4);
        const int ls1 = (int) (sl >> 4) | (((p.sh >> (4 * J + 2)) & 3) << 4);
        sc = _mm512_mask_set1_epi16(_mm512_set1_epi16((short) (ls0 - 32)), 0xFFFF0000u, (short) (ls1 - 32));
    }
};

template <int TY> struct Fmt64 { static constexpr bool ok = false; static constexpr bool ok512 = false; static constexpr int pair_max_nt = 0; };

template <> struct Fmt64<16> {   // IQ2_XXS (Fmt32<16>)
    static constexpr bool ok = true;
    static constexpr bool ok512 = true;
    static constexpr int pair_max_nt = 2;
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    STRATA_AVX512BW_FN static inline void decode(const uint8_t* b, int j, __m512i& g, uint64_t& neg, __m256i& sc0, __m256i& sc1) {
        const uint8_t* q = b + 2 + 16 * j;   // a half: 4 grid bytes, then a u32 of 4 sign indices and the scale
        const __m128i v = _mm_loadu_si128((const __m128i*) q);
        const __m256i idx = _mm256_cvtepu8_epi32(
            _mm_shuffle_epi8(v, _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1)));
        g = _mm512_i32gather_epi64(idx, (const long long*) iq2xxs_grid, 8);
        const uint32_t w0 = u32(q + 4), w1 = u32(q + 12);
        neg = even_mask64(w0, w1);
        sc0 = sc32(2 * (int) (w0 >> 28) + 1);
        sc1 = sc32(2 * (int) (w1 >> 28) + 1);
    }
    // One 64B load deinterleaves all 32 grid bytes (low 256b) + vectorized even_signs256 for all 256 weights (high 256b).
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE __m512i prep_scales(const uint8_t* b) {
        const __m512i raw = _mm512_loadu_si512((const void*) (b + 2));
        const __m512i deint = _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15), raw);
        const __m256i sgn = even_signs256(_mm512_extracti64x4_epi64(deint, 1));
        return _mm512_inserti64x4(deint, sgn, 1);
    }
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode512(const uint8_t* b, int j, __m512i prep, __m512i& g, uint64_t& neg, __m512i& sc) {
        const __m256i grid = _mm512_castsi512_si256(prep);
        const __m256i sgn = _mm512_extracti64x4_epi64(prep, 1);
        __m128i gb;
        if (j == 0) {
            gb = _mm256_castsi256_si128(grid);
            neg = (uint64_t) _mm_cvtsi128_si64(_mm256_castsi256_si128(sgn));
        } else if (j == 1) {
            gb = _mm_bsrli_si128(_mm256_castsi256_si128(grid), 8);
            neg = (uint64_t) _mm_extract_epi64(_mm256_castsi256_si128(sgn), 1);
        } else if (j == 2) {
            gb = _mm256_extracti128_si256(grid, 1);
            neg = (uint64_t) _mm_cvtsi128_si64(_mm256_extracti128_si256(sgn, 1));
        } else {
            gb = _mm_bsrli_si128(_mm256_extracti128_si256(grid, 1), 8);
            neg = (uint64_t) _mm_extract_epi64(_mm256_extracti128_si256(sgn, 1), 1);
        }
        g = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(gb), (const long long*) iq2xxs_grid, 8);
        const uint8_t* q = b + 2 + 16 * j;
        sc = _mm512_mask_set1_epi32(_mm512_set1_epi32((int) odd_scale32.v[q[7] >> 4]), 0xFF00u,
                                    (int) odd_scale32.v[q[15] >> 4]);
    }
};

template <> struct Fmt64<17> {   // IQ2_XS (Fmt32<17>)
    static constexpr bool ok = false;   // kept off in kIq256Wide (default path byte-identical)
    static constexpr bool ok512 = true;
    static constexpr int pair_max_nt = 3;
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    // Unpack all 16 4-bit sub-block scales (ggml's IQ2_XS 2s+1 nibble unpack) once as packed (2s+1, 2s+1) dwords.
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE __m512i prep_scales(const uint8_t* b) {
        const __m128i m4 = _mm_set1_epi8(0x0f), one8 = _mm_set1_epi8(1);
        const __m128i st = _mm_cvtsi64_si128((long long) u64(b + 66));
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i odd = _mm_add_epi8(_mm_slli_epi16(nib, 1), one8);
        const __m512i w32 = _mm512_cvtepu8_epi32(odd);
        return _mm512_or_si512(w32, _mm512_slli_epi32(w32, 16));
    }
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode512(const uint8_t* b, int j, __m512i sc_blk, __m512i& g, uint64_t& neg, __m512i& sc) {
        const __m128i v = _mm_loadu_si128((const __m128i*) (b + 2 + 16 * j));
        const __m256i idx = _mm256_and_si256(_mm256_cvtepu16_epi32(v), _mm256_set1_epi32(511));
        g = _mm512_i32gather_epi64(idx, (const long long*) iq2xs_grid, 8);
        const __m128i s7 = _mm_srli_epi16(v, 9);
        const uint64_t x = (uint64_t) _mm_cvtsi128_si64(_mm_packus_epi16(s7, s7));
        uint64_t p = x ^ (x << 4);
        p ^= p << 2;
        p ^= p << 1;
        neg = x | (p & 0x8080808080808080ull);
        sc = _mm512_permutexvar_epi32(_mm512_load_si512((const void*) blk_scale_perms.iq17[j]), sc_blk);
    }
};

template <> struct Fmt64<18> {   // IQ3_XXS (Fmt32<18> / <118>)
    static constexpr bool ok = true;
    static constexpr bool ok512 = true;
    static constexpr int pair_max_nt = 2;
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    STRATA_AVX512BW_FN static inline void decode(const uint8_t* b, int j, __m512i& g, uint64_t& neg, __m256i& sc0, __m256i& sc1) {
        g = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * j))),
                                   (const int*) iq3xxs_grid, 4);
        const uint32_t w0 = u32(b + 66 + 8 * j), w1 = u32(b + 66 + 8 * j + 4);
        neg = even_mask64(w0, w1);
        sc0 = sc32(2 * (int) (w0 >> 28) + 1);
        sc1 = sc32(2 * (int) (w1 >> 28) + 1);
    }
    // Unpack all 8 4-bit sub-block scales (ggml's IQ3_XXS 2s+1 scale unpack) once as packed (2s+1, 2s+1) dwords.
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE __m512i prep_scales(const uint8_t* b) {
        const __m256i w = _mm256_loadu_si256((const __m256i*) (b + 66));
        const __m256i odd = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(w, 28), 1), _mm256_set1_epi32(1));
        return _mm512_castsi256_si512(_mm256_or_si256(odd, _mm256_slli_epi32(odd, 16)));
    }
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode512(const uint8_t* b, int j, __m512i sc_blk, __m512i& g, uint64_t& neg, __m512i& sc) {
        g = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * j))),
                                   (const int*) iq3xxs_grid, 4);
        const uint32_t w0 = u32(b + 66 + 8 * j), w1 = u32(b + 66 + 8 * j + 4);
        neg = even_mask64(w0, w1);
        sc = _mm512_permutexvar_epi32(_mm512_load_si512((const void*) blk_scale_perms.iq18[j]), sc_blk);
    }
};

template <> struct Fmt64<21> {   // IQ3_S (Fmt32<21> / <121>)
    static constexpr bool ok = true;
    static constexpr bool ok512 = true;
    static constexpr int pair_max_nt = 4;
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    STRATA_AVX512BW_FN static inline void decode(const uint8_t* b, int j, __m512i& g, uint64_t& neg, __m256i& sc0, __m256i& sc1) {
        const __m512i lo = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * j)));
        const __mmask16 hb = (__mmask16) u16(b + 66 + 2 * j);   // bit k: index k's 9th bit (a qh byte a half)
        g = _mm512_i32gather_epi32(_mm512_mask_or_epi32(lo, hb, lo, _mm512_set1_epi32(0x100)), (const int*) iq3s_grid, 4);
        neg = u64(b + 74 + 8 * j);   // the explicit sign bits: bit i of byte k is value 8 k + i
        const uint8_t s = b[106 + j];
        sc0 = sc32(2 * (s & 15) + 1);
        sc1 = sc32(2 * (s >> 4) + 1);
    }
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE __m512i prep_scales(const uint8_t*) { return _mm512_setzero_si512(); }
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode512(const uint8_t* b, int j, __m512i, __m512i& g, uint64_t& neg, __m512i& sc) {
        const __m512i lo = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * j)));
        const __mmask16 hb = (__mmask16) u16(b + 66 + 2 * j);
        g = _mm512_i32gather_epi32(_mm512_mask_or_epi32(lo, hb, lo, _mm512_set1_epi32(0x100)), (const int*) iq3s_grid, 4);
        neg = u64(b + 74 + 8 * j);
        const uint8_t s = b[106 + j];
        sc = _mm512_mask_set1_epi32(_mm512_set1_epi32((int) odd_scale32.v[s & 15]), 0xFF00u,
                                    (int) odd_scale32.v[s >> 4]);
    }
};

template <> struct Fmt64<22> {   // IQ2_S (Fmt32<22> / <122>)
    static constexpr bool ok = true;
    static constexpr bool ok512 = true;
    static constexpr int pair_max_nt = 2;
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    STRATA_AVX512BW_FN static inline void decode(const uint8_t* b, int j, __m512i& g, uint64_t& neg, __m256i& sc0, __m256i& sc1) {
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * j)));   // 4 grid bytes a half
        // index k of half h: bits 2k, 2k+1 of qh byte h at bits 8-9
        const __m256i hb = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) ((uint32_t) u16(b + 66 + 2 * j) << 8)),
                                                              _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                                            _mm256_set1_epi32(0x300));
        g = _mm512_i32gather_epi64(_mm256_or_si256(lo, hb), (const long long*) iq2s_grid, 8);
        neg = u64(b + 34 + 8 * j);
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc0 = sc16(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1);
        sc1 = sc16(2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
    // Unpack all 16 4-bit sub-block scales (ggml's IQ2_S 2s+1 nibble unpack) once as packed (2s+1, 2s+1) dwords.
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE __m512i prep_scales(const uint8_t* b) {
        const __m128i m4 = _mm_set1_epi8(0x0f), one8 = _mm_set1_epi8(1);
        const __m128i st = _mm_cvtsi64_si128((long long) u64(b + 74));
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i odd = _mm_add_epi8(_mm_slli_epi16(nib, 1), one8);
        const __m512i w32 = _mm512_cvtepu8_epi32(odd);
        return _mm512_or_si512(w32, _mm512_slli_epi32(w32, 16));
    }
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode512(const uint8_t* b, int j, __m512i sc_blk, __m512i& g, uint64_t& neg, __m512i& sc) {
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * j)));
        const __m256i hb = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) ((uint32_t) u16(b + 66 + 2 * j) << 8)),
                                                              _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                                            _mm256_set1_epi32(0x300));
        g = _mm512_i32gather_epi64(_mm256_or_si256(lo, hb), (const long long*) iq2s_grid, 8);
        neg = u64(b + 34 + 8 * j);
        sc = _mm512_permutexvar_epi32(_mm512_load_si512((const void*) blk_scale_perms.iq17[j]), sc_blk);
    }
};

template <> struct Fmt64<23> {   // IQ4_XS (Fmt32<23>): 512-bit nibble shuffle, zero gathers
    static constexpr bool ok = false;   // kept off in kIq256Wide (default path byte-identical)
    static constexpr bool ok512 = true;
    static constexpr int pair_max_nt = 4;
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE __m512i prep_scales(const uint8_t*) { return _mm512_setzero_si512(); }
    STRATA_AVX512BW_FN static STRATA_ALWAYS_INLINE void decode512(const uint8_t* b, int j, __m512i, __m512i& g, uint64_t& neg, __m512i& sc) {
        const __m512i vals = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl_abs));
        const __m256i raw = _mm256_loadu_si256((const __m256i*) (b + 8 + 32 * j));
        const __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(raw), _mm256_srli_epi16(raw, 4), 1);
        const __m512i nib = _mm512_and_si512(_mm512_shuffle_i64x2(z, z, 0xD8), _mm512_set1_epi8(0x0f));
        g = _mm512_shuffle_epi8(vals, nib);
        neg = (uint64_t) _mm512_testn_epi8_mask(nib, _mm512_set1_epi8(8));
        const uint16_t sh = u16(b + 2);
        const uint8_t sl = b[4 + j];
        const int ls0 = (sl & 0x0f) | (((sh >> (4 * j)) & 3) << 4);
        const int ls1 = (sl >> 4) | (((sh >> (4 * j + 2)) & 3) << 4);
        sc = _mm512_mask_set1_epi16(_mm512_set1_epi16((short) (ls0 - 32)), 0xFFFF0000u, (short) (ls1 - 32));
    }
};

// ---- the row kernels, four times: AVX2, AVX-VNNI, 64-value decode (wide), and opt-in full 512-bit ZMM (wide512)
namespace plain {
#define STRATA_ROWS_VNNI 0
#define STRATA_ROWS_WIDE 0
#define STRATA_ROWS_ZMM 0
#define STRATA_ROWS_FN
#include "iq_avx2_rows.inl"
}  // namespace plain
#if STRATA_AVXVNNI
namespace vnni {
#define STRATA_ROWS_VNNI 1
#define STRATA_ROWS_WIDE 0
#define STRATA_ROWS_ZMM 0
#define STRATA_ROWS_FN STRATA_AVXVNNI_FN
#include "iq_avx2_rows.inl"
}  // namespace vnni

namespace wide {   // moex (#142): Fmt64's decode where a format has one, the plain forms for the others
#define STRATA_ROWS_VNNI 0
#define STRATA_ROWS_WIDE 1
#define STRATA_ROWS_ZMM 0
#define STRATA_ROWS_FN STRATA_AVX512BW_FN
#include "iq_avx2_rows.inl"
}  // namespace wide

namespace wide512 {   // opt-in STRATA_IQ512_ZMM=1: full 512-bit AVX-512BW arithmetic + batched gu_rows + single-pass NT=5..8 (bit-exact)
#define STRATA_ROWS_VNNI 0
#define STRATA_ROWS_WIDE 0
#define STRATA_ROWS_ZMM 1
#define STRATA_ROWS_FN STRATA_AVX512BW_FN
#include "iq_avx2_rows.inl"
}  // namespace wide512
#endif

bool vnni_on() { return STRATA_AVXVNNI && cpu_avxvnni_ok(); }

// moex (#142): the 64-value decode where the CPU has AVX-512 F / BW / VL (cpu_avx512bw_ok: the OS state too) and BMI2, and
// no AVX-VNNI path of its own.  STRATA_IQ256_WIDE=0: off.  The same bits either way
bool wide_on() {
    static const bool on = [] {
        if (const char* e = std::getenv("STRATA_IQ256_WIDE"); e != nullptr && e[0] == '0') return false;
        if (!STRATA_AVXVNNI || vnni_on() || !cpu_avx512bw_ok()) return false;
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, 7, 0);
        return ((x[1] >> 8) & 1) != 0;   // BMI2 (pdep)
#else
        return __builtin_cpu_supports("bmi2") != 0;
#endif
    }();
    return on;
}

bool zmm_cap() {
    static const bool ok = [] {
        if (!STRATA_AVXVNNI || vnni_on() || !cpu_avx512bw_ok()) return false;
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, 7, 0);
        return ((x[1] >> 8) & 1) != 0;
#else
        return __builtin_cpu_supports("bmi2") != 0;
#endif
    }();
    return ok;
}

bool zmm_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_IQ512_ZMM");
        return e != nullptr && e[0] == '1' && zmm_cap();
    }();
    return on;
}

}  // namespace

// ggml's quantize_row_q8_K_ref (ggml-quants.c), which is also what ggml-cpu runs on x86 (no SIMD version there),
// in AVX-2: the same per-value arithmetic - one IEEE multiply by the same iscale, the same 1.5*2^23 rounding add,
// the same clamp - so the bytes are identical (q8k_quant_parity checks it).  The block's sign-carrying max is the
// FIRST value of the largest magnitude, as in the scalar loop; NaNs are skipped as there (`ax > amax` is false for
// them, and max_ps returns its second operand for a NaN first one).  A zero block leaves bsums as the reference
// does.  A verify window quantizes up to 6 tokens per layer on the host before the pool can start.
void q8k_quant_avx2(const float* x, void* vy, int64_t k) {
    block_q8_K* y = (block_q8_K*) vy;
    const int64_t nb = k / QK_K;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i ones8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        // 4-way unrolled max-abs: cuts 128-cycle serial vmaxps chain to 32 cycles (bit-exact incl. NaNs)
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps(), m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 32) {
            m0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 0), absm), m0);
            m1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 8), absm), m1);
            m2 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 16), absm), m2);
            m3 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 24), absm), m3);
        }
        const __m256 m = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        float mx = 0.f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 8) {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
            if (msk) {
#if defined(__GNUC__) || defined(__clang__)
                const int b = __builtin_ctz((unsigned) msk);
#else
                int b = 0;
                while (!((msk >> b) & 1)) ++b;
#endif
                mx = x[j + b];
                break;
            }
        }
        const float iscale = -127.f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i v[4];
            for (int q = 0; q < 4; ++q) {
                __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__) && !defined(__clang__)
                // GCC fuses a multiply and an add into an FMA by default (-ffp-contract=fast); the reference rounds
                // the product before the add, so the product must stay a separate value
                __asm__("" : "+x"(p));
#endif
                const __m256 t = _mm256_add_ps(p, magic);
                v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
                // the reference stores MIN(127, v) into an int8 (keeps the low byte), and its bsums add those bytes:
                // the same here, so even a degenerate block (iscale overflowing to inf) gives the same bytes
                v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
            }
            const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
            const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
            _mm256_storeu_si256((__m256i*) (y[i].qs + j), p8);
            // Vectorized 16-value bsums directly from ordered signed bytes p8 (lo 128b = [0..15], hi 128b = [16..31])
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, p8), ones16);
            __m256i s4 = _mm256_add_epi32(s32, _mm256_shuffle_epi32(s32, 0x4E));
            s4 = _mm256_add_epi32(s4, _mm256_shuffle_epi32(s4, 0xB1));
            y[i].bsums[j / 16 + 0] = (int16_t) _mm256_cvtsi256_si32(s4);
            y[i].bsums[j / 16 + 1] = (int16_t) _mm256_extract_epi32(s4, 4);
        }
        y[i].d = 1 / iscale;
    }
}

int iq256_variant() noexcept {
    // STRATA_IQ256_GATHER=0/1 for every core; unset, where the calling thread's core gathers faster (per thread: a
    // hybrid CPU's pool runs on P- and E-cores).  AVX-VNNI where cpu_avxvnni_ok().  The same bits either way.
    const int s = iq256_gather_setting();
    return ((s >= 0 ? s == 1 : cpu_gather_fast_here()) ? kIq256Gather : 0) | (vnni_on() ? kIq256Vnni : 0) |
           (wide_on() ? kIq256Wide : 0) | (zmm_on() ? kIq256Zmm : 0);
}

int iq256_variants() noexcept {
    return kIq256Gather | (vnni_on() ? kIq256Vnni : 0) | (wide_on() ? kIq256Wide : 0) | (zmm_cap() ? kIq256Zmm : 0);
}

void iq256_gu_rows_v_lim(int variant, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                         const void* const* act, int nt, float* const* ff, int r0, int r1, float lim) {
    const bool g = (variant & kIq256Gather) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Zmm) {
        wide512::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim);
        return;
    }
    if (variant & kIq256Wide) {   // moex (#142): the 64-value decode (its grid reads are gathers either way)
        wide::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim);
        return;
    }
    if (variant & kIq256Vnni) {
        if (g) vnni::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim);
        else vnni::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim);
        return;
    }
#endif
    if (g) plain::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim);
    else plain::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim);
}

void iq256_gu_rows_v(int variant, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1) {
    iq256_gu_rows_v_lim(variant, type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, 0.0f);
}

void iq256_rows_v(int variant, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    const bool g = (variant & kIq256Gather) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Zmm) {
        wide512::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        return;
    }
    if (variant & kIq256Wide) {
        wide::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        return;
    }
    if (variant & kIq256Vnni) {
        if (g) vnni::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        else vnni::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
        return;
    }
#endif
    if (g) plain::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
    else plain::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
}

void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    iq256_gu_rows_v_lim(iq256_variant(), type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, 0.0f);
}

void iq256_gu_rows_lim(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                       int nt, float* const* ff, int r0, int r1, float lim) {
    iq256_gu_rows_v_lim(iq256_variant(), type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, lim);
}

void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    iq256_rows_v(iq256_variant(), type, w, row_bytes, n, act, nt, out, r0, r1);
}

void iq4nl256_down_rows_v(int variant, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                          float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        vnni::iq4nl_nt(w, row_bytes, n, y, nt, out, r0, r1);
        return;
    }
#endif
    (void) variant;
    plain::iq4nl_nt(w, row_bytes, n, y, nt, out, r0, r1);
}

void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    iq4nl256_down_rows_v(vnni_on() ? kIq256Vnni : 0, w, row_bytes, n, hq, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
