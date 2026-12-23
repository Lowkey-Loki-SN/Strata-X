// src/kernels/cpu/iq_avx2_rows.inl - the row kernels of iq_avx2.cpp.  Not a header: iq_avx2.cpp includes it twice,
//
//   STRATA_ROWS_VNNI 0   the AVX2 forms (namespace plain);
//   STRATA_ROWS_VNNI 1   the same loops with AVX-VNNI (namespace vnni, built with STRATA_AVXVNNI): vpdpwssd for each
//                        madd + add, vpdpbusd for maddubs + madd(ones).  Integer sums, so the same bits.
//
// Every function here is STRATA_ROWS_FN: nothing in the plain copy, GCC/Clang's target("avxvnni") in the VNNI copy, so
// the AVX-VNNI intrinsics compile in these functions only and the plain copy stays AVX2 (-mavxvnni on the whole file
// would let the compiler use the extension anywhere).  MSVC takes the intrinsics under /arch:AVX2.  The VNNI copy is
// called only where cpu_avxvnni_ok().

// acc + madd(p16, sc).  vpdpwssd is the madd and the add in one uop; both wrap the same way.
STRATA_ROWS_FN inline __m256i madd_add(__m256i acc, __m256i p16, __m256i sc) {
#if STRATA_ROWS_VNNI
    return _mm256_dpwssd_avx_epi32(acc, p16, sc);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc));
#endif
}

// Four u8 x s8 products per int32 lane.  vpdpbusd does not saturate where maddubs would, but maddubs cannot here: the
// u8 side is an IQ4_NL |w| <= 127, so a pair is at most 2 * 127 * 128.
STRATA_ROWS_FN inline __m256i dot4u(__m256i u8, __m256i s8) {
#if STRATA_ROWS_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}

template <int TY, int NT> STRATA_ROWS_FN
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    const int pf = prefetch_distance();
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<TY>::bytes;
        rows_ahead(blk, pf);
        __m256i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m256i g, sgn, sc;
                Fmt32<TY>::decode(blk, j, half, g, sgn, sc);
                const int off = 64 * j + 32 * half;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acci[t] = madd_add(acci[t], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = h2f(u16(blk)) * Fmt32<TY>::K;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

// ---- IQ2_XS (17) with ggml's vectorized sign decode (arch/x86/quants.c, ggml_vec_dot_iq2_xs_q8_K):
// the 7-bit sign indices never touch ksigns_iq2xs - the 8th sign bit is reconstructed by parity (two
// shifts, a xor and ggml's bit_helper pshufb) and the per-half sign vectors come out of shuffles of one
// 32-byte load.  The 8 scale bytes become all 16 half-scales with ggml's unpack trick.  The grid lookups
// stay scalar loads into set_epi64x (ggml does the same).  Every token still only pays a load, a sign,
// a maddubs, a madd and an add per half, into alternating accumulators.
template <int NT> STRATA_ROWS_FN
inline void row_dot_iq2xs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    static const uint8_t bit_sel[32] = {
        1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80, 1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80,
        1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80, 1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80 };
    static const char shuf_even[32] = {   // sign bits of u16 0,1,2,3 (even bytes of the sign register)
        0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
        4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6 };
    static const char shuf_odd[32] = {    // sign bits of u16 4,5,6,7
        8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10,
        12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14, 14, 14 };
    static const uint8_t bit_help[32] = {  // 0x80 when the 4-bit index has odd popcount (parity bit 7)
        0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80,
        (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00,
        0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80,
        (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00 };
    static const uint8_t k_sc_shuffle[128] = {  // half h -> scale bytes 2h (lanes 0-7), 2h+1 (lanes 8-15)
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
        14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 };
    const __m256i bsel = _mm256_loadu_si256((const __m256i*) bit_sel);
    const __m256i shev = _mm256_loadu_si256((const __m256i*) shuf_even);
    const __m256i shod = _mm256_loadu_si256((const __m256i*) shuf_odd);
    const __m256i bhelp = _mm256_loadu_si256((const __m256i*) bit_help);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    const __m256i one8 = _mm256_set1_epi8(1);
    const int pf = prefetch_distance();

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 74;
        rows_ahead(blk, pf);
        // the 8 scale bytes -> 16 half-scales of 2*s+1, interleaved [a0, b0, a1, b1, ...] (ggml's unpack)
        __m128i st = _mm_set1_epi64x((long long) u64(blk + 66));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int jj = 0; jj < 2; ++jj) {   // 128 values (16 u16) per step
            const __m256i q2 = _mm256_loadu_si256((const __m256i*) (blk + 2 + 32 * jj));
            const __m256i p7 = _mm256_srli_epi16(q2, 9);              // 7 sign bits per u16, even bytes
            const __m256i p3 = _mm256_srli_epi16(q2, 13);             // sign index bits 4-6
            const __m256i fsb = _mm256_or_si256(p7,
                _mm256_shuffle_epi8(bhelp, _mm256_xor_si256(p7, p3)));  // + the parity sign bit 7
            const __m256i s01 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fsb)); // u16 0-7
            const __m256i s23 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(fsb, 1)); // u16 8-15
            alignas(32) uint16_t gi[16];
            _mm256_store_si256((__m256i*) gi, _mm256_and_si256(q2, m511));
            for (int h = 0; h < 4; ++h) {   // the four 32-value halves of this group
                const int H = 4 * jj + h;   // global half index -> scales byte pair
                const __m256i g = _mm256_set_epi64x((long long) iq2xs_grid[gi[4 * h + 3]],
                                                   (long long) iq2xs_grid[gi[4 * h + 2]],
                                                   (long long) iq2xs_grid[gi[4 * h + 1]],
                                                   (long long) iq2xs_grid[gi[4 * h]]);
                const __m256i sb = _mm256_shuffle_epi8(h < 2 ? s01 : s23, (h & 1) ? shod : shev);
                const __m256i sgn = _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel), one8);
                const __m256i sc = _mm256_cvtepi8_epi16(
                    _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc_shuffle + H)));
                const int off = 128 * jj + 32 * h;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acc[t][h & 1] = madd_add(acc[t][h & 1], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = h2f(u16(blk)) * 0.125f;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(acc[t][0], acc[t][1])), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

#if STRATA_ROWS_WIDE
// moex (DSV41_BACKLOG #142): row_dot with Fmt64's decode - a group's 64 values at once, the products in its two 256-bit
// halves into the same int32 lanes (integer sums: their order does not matter), the float tail as row_dot's
template <int TY, int NT> STRATA_ROWS_FN
inline void row_dot64(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    const int pf = prefetch_distance();
    const __m256i zero = _mm256_setzero_si256();
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt64<TY>::bytes;
        rows_ahead(blk, pf);
        __m256i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            __m512i g;
            uint64_t neg;
            __m256i sc0, sc1;
            Fmt64<TY>::decode(blk, j, g, neg, sc0, sc1);
            const __m256i g0 = _mm512_castsi512_si256(g), g1 = _mm512_extracti64x4_epi64(g, 1);
            const __mmask32 k0 = _cvtu32_mask32((uint32_t) neg), k1 = _cvtu32_mask32((uint32_t) (neg >> 32));
            for (int t = 0; t < NT; ++t) {
                const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                acci[t] = madd_add(acci[t], _mm256_maddubs_epi16(g0, _mm256_mask_sub_epi8(y0, k0, zero, y0)), sc0);
                acci[t] = madd_add(acci[t], _mm256_maddubs_epi16(g1, _mm256_mask_sub_epi8(y1, k1, zero, y1)), sc1);
            }
        }
        const float dx = h2f(u16(blk)) * Fmt64<TY>::K;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}
#endif

#if STRATA_ROWS_ZMM
// Full 512-bit AVX-512BW dot (bit-exact with row_dot64 / row_dot): keeps gathers and arithmetic in 512-bit ZMM registers
// throughout the inner loop and uses all 32 ZMM registers to avoid spills at NT=3..8.
template <int TY, int NT> STRATA_ROWS_FN
STRATA_ALWAYS_INLINE void row_dot64_zmm(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res, int pf) {
    const __m512i zero = _mm512_setzero_si512();
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt64<TY>::bytes;
        if (pf > 0) rows_ahead<Fmt64<TY>::bytes>(blk, pf);
        const __m512i sc_blk = Fmt64<TY>::prep_scales(blk);
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            uint64_t neg;
            Fmt64<TY>::decode512(blk, j, sc_blk, g, neg, sc);
            const __mmask64 km = _cvtu64_mask64(neg);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i p16 = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, km, zero, yv));
                acci[t] = _mm512_add_epi32(acci[t], _mm512_madd_epi16(p16, sc));
            }
        }
        const float dx = h2f(u16(blk)) * Fmt64<TY>::K;
        for (int t = 0; t < NT; ++t) {
            const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(acci[t]), _mm512_extracti64x4_epi64(acci[t], 1));
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum8), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

// Dual-row 512-bit AVX-512BW dot: computes two independent weight rows side-by-side, sharing each activation load
// across both rows and overlapping two 512-bit gathers per iteration (used up to Fmt64<TY>::pair_max_nt).
template <int TY, int NT> STRATA_ROWS_FN
STRATA_ALWAYS_INLINE void row_dot64_zmm_pair(const uint8_t* rowA, const uint8_t* rowB, int nblocks,
                                             const block_q8_K* const* y, float* resA, float* resB, int pf) {
    const __m512i zero = _mm512_setzero_si512();
    __m256 accfA[NT], accfB[NT];
    for (int t = 0; t < NT; ++t) accfA[t] = accfB[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blkA = rowA + (size_t) i * Fmt64<TY>::bytes;
        const uint8_t* blkB = rowB + (size_t) i * Fmt64<TY>::bytes;
        if (pf > 0) { rows_ahead<Fmt64<TY>::bytes>(blkA, pf); rows_ahead<Fmt64<TY>::bytes>(blkB, pf); }
        const __m512i sc_blkA = Fmt64<TY>::prep_scales(blkA);
        const __m512i sc_blkB = Fmt64<TY>::prep_scales(blkB);
        __m512i accA[NT], accB[NT];
        for (int t = 0; t < NT; ++t) accA[t] = accB[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i gA, scA, gB, scB;
            uint64_t negA, negB;
            Fmt64<TY>::decode512(blkA, j, sc_blkA, gA, negA, scA);
            Fmt64<TY>::decode512(blkB, j, sc_blkB, gB, negB, scB);
            const __mmask64 kmA = _cvtu64_mask64(negA), kmB = _cvtu64_mask64(negB);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i pA = _mm512_maddubs_epi16(gA, _mm512_mask_sub_epi8(yv, kmA, zero, yv));
                const __m512i pB = _mm512_maddubs_epi16(gB, _mm512_mask_sub_epi8(yv, kmB, zero, yv));
                accA[t] = _mm512_add_epi32(accA[t], _mm512_madd_epi16(pA, scA));
                accB[t] = _mm512_add_epi32(accB[t], _mm512_madd_epi16(pB, scB));
            }
        }
        const float dxA = h2f(u16(blkA)) * Fmt64<TY>::K;
        const float dxB = h2f(u16(blkB)) * Fmt64<TY>::K;
        for (int t = 0; t < NT; ++t) {
            const __m256i sA = _mm256_add_epi32(_mm512_castsi512_si256(accA[t]), _mm512_extracti64x4_epi64(accA[t], 1));
            const __m256i sB = _mm256_add_epi32(_mm512_castsi512_si256(accB[t]), _mm512_extracti64x4_epi64(accB[t], 1));
            accfA[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxA * y[t][i].d), _mm256_cvtepi32_ps(sA), accfA[t]);
            accfB[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxB * y[t][i].d), _mm256_cvtepi32_ps(sB), accfB[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        resA[t] = hsum8(accfA[t]);
        resB[t] = hsum8(accfB[t]);
    }
}

// Fmt64One's block decode in row_dot64_zmm's and row_dot64_zmm_pair's loops (IQ2_XXS, IQ3_XXS, IQ3_S and IQ4_XS; called
// for one token):
// the same integer sums and the same float tail, so the same bits.
template <int TY, int NT, int J, typename PrepT> STRATA_ROWS_FN
STRATA_ALWAYS_INLINE void zmm_prep_step(const uint8_t* blk, const PrepT& prep, const block_q8_K* const* y, int i,
                                        __m512i zero, __m512i (&acci)[NT]) {
    __m512i g, sc;
    __mmask64 km;
    Fmt64One<TY>::template decode<J>(blk, prep, g, km, sc);
    for (int t = 0; t < NT; ++t) {
        const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * J));
        const __m512i p16 = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, km, zero, yv));
        acci[t] = _mm512_add_epi32(acci[t], _mm512_madd_epi16(p16, sc));
    }
}

template <int TY, int NT, int J, typename PrepT> STRATA_ROWS_FN
STRATA_ALWAYS_INLINE void zmm_prep_step_pair(const uint8_t* blkA, const PrepT& prepA, const uint8_t* blkB, const PrepT& prepB,
                                             const block_q8_K* const* y, int i, __m512i zero, __m512i (&accA)[NT],
                                             __m512i (&accB)[NT]) {
    __m512i gA, scA, gB, scB;
    __mmask64 kmA, kmB;
    Fmt64One<TY>::template decode<J>(blkA, prepA, gA, kmA, scA);
    Fmt64One<TY>::template decode<J>(blkB, prepB, gB, kmB, scB);
    for (int t = 0; t < NT; ++t) {
        const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * J));
        const __m512i pA = _mm512_maddubs_epi16(gA, _mm512_mask_sub_epi8(yv, kmA, zero, yv));
        const __m512i pB = _mm512_maddubs_epi16(gB, _mm512_mask_sub_epi8(yv, kmB, zero, yv));
        accA[t] = _mm512_add_epi32(accA[t], _mm512_madd_epi16(pA, scA));
        accB[t] = _mm512_add_epi32(accB[t], _mm512_madd_epi16(pB, scB));
    }
}

template <int TY, int NT> STRATA_ROWS_FN
STRATA_ALWAYS_INLINE void row_dot64_zmm_prep(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res, int pf) {
    const __m512i zero = _mm512_setzero_si512();
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt64<TY>::bytes;
        if (pf > 0) rows_ahead<Fmt64<TY>::bytes>(blk, pf);
        const auto prep = Fmt64One<TY>::prep(blk);
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        zmm_prep_step<TY, NT, 0>(blk, prep, y, i, zero, acci);
        zmm_prep_step<TY, NT, 1>(blk, prep, y, i, zero, acci);
        zmm_prep_step<TY, NT, 2>(blk, prep, y, i, zero, acci);
        zmm_prep_step<TY, NT, 3>(blk, prep, y, i, zero, acci);
        const float dx = h2f(u16(blk)) * Fmt64<TY>::K;
        for (int t = 0; t < NT; ++t) {
            const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(acci[t]), _mm512_extracti64x4_epi64(acci[t], 1));
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum8), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int TY, int NT> STRATA_ROWS_FN
STRATA_ALWAYS_INLINE void row_dot64_zmm_pair_prep(const uint8_t* rowA, const uint8_t* rowB, int nblocks,
                                                  const block_q8_K* const* y, float* resA, float* resB, int pf) {
    const __m512i zero = _mm512_setzero_si512();
    __m256 accfA[NT], accfB[NT];
    for (int t = 0; t < NT; ++t) accfA[t] = accfB[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blkA = rowA + (size_t) i * Fmt64<TY>::bytes;
        const uint8_t* blkB = rowB + (size_t) i * Fmt64<TY>::bytes;
        if (pf > 0) { rows_ahead<Fmt64<TY>::bytes>(blkA, pf); rows_ahead<Fmt64<TY>::bytes>(blkB, pf); }
        const auto prepA = Fmt64One<TY>::prep(blkA);
        const auto prepB = Fmt64One<TY>::prep(blkB);
        __m512i accA[NT], accB[NT];
        for (int t = 0; t < NT; ++t) accA[t] = accB[t] = _mm512_setzero_si512();
        zmm_prep_step_pair<TY, NT, 0>(blkA, prepA, blkB, prepB, y, i, zero, accA, accB);
        zmm_prep_step_pair<TY, NT, 1>(blkA, prepA, blkB, prepB, y, i, zero, accA, accB);
        zmm_prep_step_pair<TY, NT, 2>(blkA, prepA, blkB, prepB, y, i, zero, accA, accB);
        zmm_prep_step_pair<TY, NT, 3>(blkA, prepA, blkB, prepB, y, i, zero, accA, accB);
        const float dxA = h2f(u16(blkA)) * Fmt64<TY>::K;
        const float dxB = h2f(u16(blkB)) * Fmt64<TY>::K;
        for (int t = 0; t < NT; ++t) {
            const __m256i sA = _mm256_add_epi32(_mm512_castsi512_si256(accA[t]), _mm512_extracti64x4_epi64(accA[t], 1));
            const __m256i sB = _mm256_add_epi32(_mm512_castsi512_si256(accB[t]), _mm512_extracti64x4_epi64(accB[t], 1));
            accfA[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxA * y[t][i].d), _mm256_cvtepi32_ps(sA), accfA[t]);
            accfB[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxB * y[t][i].d), _mm256_cvtepi32_ps(sB), accfB[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        resA[t] = hsum8(accfA[t]);
        resB[t] = hsum8(accfB[t]);
    }
}
#endif

template <int TY, int NT> STRATA_ROWS_FN
inline void row_dot_any(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
#if STRATA_ROWS_ZMM
    if constexpr (Fmt64<TY % 100>::ok512) {
        if constexpr (NT == 1 && Fmt64One<TY % 100>::ok)
            row_dot64_zmm_prep<TY % 100, 1>(row, nblocks, y, res, prefetch_distance());
        else
            row_dot64_zmm<TY % 100, NT>(row, nblocks, y, res, prefetch_distance());
        return;
    }
#endif
#if STRATA_ROWS_WIDE
    if constexpr (Fmt64<TY % 100>::ok) {   // (118, 121, 122: the gathered Fmt32 of 18, 21, 22)
        row_dot64<TY % 100, NT>(row, nblocks, y, res);
        return;
    }
#endif
    if constexpr (TY == 17) row_dot_iq2xs<NT>(row, nblocks, y, res);
    else                    row_dot<TY, NT>(row, nblocks, y, res);
}

#if STRATA_ROWS_ZMM
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_IQ_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STRATA_IQ_NOINLINE __declspec(noinline)
#else
#define STRATA_IQ_NOINLINE
#endif
STRATA_ROWS_FN inline __m512 iq_silu_avx512(__m512 g) {
    const __m512 z = _mm512_sub_ps(_mm512_setzero_ps(), g);
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    const __m512 zc = _mm512_min_ps(hi, _mm512_max_ps(lo, z));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(zc, _mm512_set1_ps(1.4426950408889634f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), zc);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 pe = _mm512_set1_ps(1.38888889e-3f);
    pe = _mm512_fmadd_ps(pe, r, _mm512_set1_ps(8.33333333e-3f));
    pe = _mm512_fmadd_ps(pe, r, _mm512_set1_ps(4.16666667e-2f));
    pe = _mm512_fmadd_ps(pe, r, _mm512_set1_ps(1.66666667e-1f));
    pe = _mm512_fmadd_ps(pe, r, _mm512_set1_ps(0.5f));
    pe = _mm512_fmadd_ps(pe, r, _mm512_set1_ps(1.0f));
    pe = _mm512_fmadd_ps(pe, r, _mm512_set1_ps(1.0f));
    const __m512 e = _mm512_scalef_ps(pe, kf);
    const __m512 silu = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
    const __mmask16 under = _mm512_cmp_ps_mask(g, lo, _CMP_LT_OQ);
    return _mm512_mask_mov_ps(silu, under, _mm512_setzero_ps());
}

template <int NT>
STRATA_ROWS_FN STRATA_IQ_NOINLINE void iq_apply_glu_chunk(const float (*gbuf)[NT], const float (*ubuf)[NT], float* const* ff,
                                                          int r0c, int nr, float lim) {
    if (lim < 0.0f) {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + r0c;
            for (int k = 0; k < nr; ++k) dst[k] = strata::kernels::situ_glu(gbuf[k][t], ubuf[k][t]);
        }
    } else if (mx512_fast_glu_enabled()) {
        alignas(64) float gt[32], ut[32];
        const __m512 vlim = _mm512_set1_ps(lim), vnlim = _mm512_set1_ps(-lim);
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + r0c;
            for (int k0 = 0; k0 < nr; k0 += 32) {
                const int chunk = (nr - k0 < 32) ? (nr - k0) : 32;
                for (int k = 0; k < chunk; ++k) { gt[k] = gbuf[k0 + k][t]; ut[k] = ubuf[k0 + k][t]; }
                for (int i = 0; i < chunk; i += 16) {
                    const int rem = chunk - i;
                    const __mmask16 km = rem >= 16 ? (__mmask16) 0xFFFFu : (__mmask16) ((1u << rem) - 1u);
                    __m512 gv = _mm512_maskz_loadu_ps(km, gt + i);
                    __m512 uv = _mm512_maskz_loadu_ps(km, ut + i);
                    if (lim > 0.0f) {
                        // (min / max return the second operand on a NaN: the scalar path below keeps a gate's, and its
                        // std::max turns an up value's into -lim)
                        gv = _mm512_min_ps(vlim, gv);
                        uv = _mm512_max_ps(_mm512_min_ps(vlim, uv), vnlim);
                    }
                    _mm512_mask_storeu_ps(dst + k0 + i, km, _mm512_mul_ps(iq_silu_avx512(gv), uv));
                }
            }
        }
    } else if (lim > 0.0f) {
        const float nlim = -lim;
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + r0c;
            for (int k = 0; k < nr; ++k) {
                const float gv = std::min(gbuf[k][t], lim);
                const float uv = std::max(nlim, std::min(ubuf[k][t], lim));
                dst[k] = (gv / (1.f + std::exp(-gv))) * uv;
            }
        }
    } else {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + r0c;
            for (int k = 0; k < nr; ++k) {
                const float gv = gbuf[k][t];
                dst[k] = (gv / (1.f + std::exp(-gv))) * ubuf[k][t];
            }
        }
    }
}
#undef STRATA_IQ_NOINLINE
#endif

template <int TY, int NT> STRATA_ROWS_FN
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1, float lim) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
#if STRATA_ROWS_ZMM
    if constexpr (Fmt64<TY % 100>::ok512) {
        // Compute dot products in 32-row pure-SIMD batches so expf@PLT / vzeroupper never interrupt the inner loop
        // and constants stay hoisted in vector registers across all rows of the batch (100% bit-identical to per-row).
        const int pf = prefetch_distance();
        constexpr int kChunk = 32;
        float gbuf[kChunk][NT], ubuf[kChunk][NT];
        for (int r0c = r0; r0c < r1; r0c += kChunk) {
            const int r1c = r0c + kChunk < r1 ? r0c + kChunk : r1;
            const int nr = r1c - r0c;
            for (int k = 0; k < nr; ++k) {
                const uint8_t* rg = blob + (size_t) (r0c + k) * gu_row;
                const uint8_t* ru = blob + up_off + (size_t) (r0c + k) * gu_row;
                if constexpr (NT == 1 && Fmt64One<TY % 100>::ok)
                    row_dot64_zmm_pair_prep<TY % 100, 1>(rg, ru, nb, y, gbuf[k], ubuf[k], pf);
                else if constexpr (NT <= Fmt64<TY % 100>::pair_max_nt)
                    row_dot64_zmm_pair<TY % 100, NT>(rg, ru, nb, y, gbuf[k], ubuf[k], pf);
                else {
                    row_dot64_zmm<TY % 100, NT>(rg, nb, y, gbuf[k], pf);
                    row_dot64_zmm<TY % 100, NT>(ru, nb, y, ubuf[k], pf);
                }
            }
            iq_apply_glu_chunk<NT>(gbuf, ubuf, ff, r0c, nr, lim);
        }
        return;
    }
#endif
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_any<TY, NT>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot_any<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        if (lim < 0.0f) {   // moex (ERNIE-5.5): SiTU-GLU
            for (int t = 0; t < NT; ++t) ff[t][r] = strata::kernels::situ_glu(g[t], u[t]);
            continue;
        }
        if (lim > 0.0f)   // moex: ggml's swiglu with GLM's limit, silu(min(g, L)) * clamp(u, -L, L) (native_gu_rows' scalar path)
            for (int t = 0; t < NT; ++t) {
                g[t] = std::min(g[t], lim);
                u[t] = std::max(-lim, std::min(u[t], lim));
            }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT> STRATA_ROWS_FN
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float res[NT];
    int r = r0;
#if STRATA_ROWS_ZMM
    if constexpr (Fmt64<TY % 100>::ok512) {
        const int pf = prefetch_distance();
        if constexpr (NT == 1 && Fmt64One<TY % 100>::ok) {
            float res1[1];
            for (; r + 1 < r1; r += 2) {
                row_dot64_zmm_pair_prep<TY % 100, 1>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, nb, y, res, res1, pf);
                out[0][r] = res[0];
                out[0][r + 1] = res1[0];
            }
            for (; r < r1; ++r) {
                row_dot64_zmm_prep<TY % 100, 1>(w + (size_t) r * row_bytes, nb, y, res, pf);
                out[0][r] = res[0];
            }
            return;
        }
        if constexpr (NT <= Fmt64<TY % 100>::pair_max_nt) {
            float res1[NT];
            for (; r + 1 < r1; r += 2) {
                row_dot64_zmm_pair<TY % 100, NT>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, nb, y, res, res1, pf);
                for (int t = 0; t < NT; ++t) {
                    out[t][r] = res[t];
                    out[t][r + 1] = res1[t];
                }
            }
        }
        for (; r < r1; ++r) {
            row_dot64_zmm<TY % 100, NT>(w + (size_t) r * row_bytes, nb, y, res, pf);
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
        return;
    }
#endif
    for (; r < r1; ++r) {
        row_dot_any<TY, NT>(w + (size_t) r * row_bytes, nb, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY> STRATA_ROWS_FN
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1, float lim) {
    switch (nt) {
        case 1: gu_rows<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 2: gu_rows<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 3: gu_rows<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 4: gu_rows<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 5: gu_rows<TY, 5>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 6: gu_rows<TY, 6>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 7: gu_rows<TY, 7>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        default: gu_rows<TY, 8>(blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
    }
}

template <int TY> STRATA_ROWS_FN
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    switch (nt) {
        case 1: dot_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
#if STRATA_ROWS_ZMM
        case 5: dot_rows<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: dot_rows<TY, 7>(w, row_bytes, n, act, out, r0, r1); break;
        case 8: dot_rows<TY, 8>(w, row_bytes, n, act, out, r0, r1); break;
#endif
        default: for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            dot_rows_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
        }
    }
}

// The decode of each format for a variant: the gathered one (kIq256Gather) for IQ3_XXS, IQ3_S and IQ2_S.
template <bool G> STRATA_ROWS_FN
void gu_type(int type, int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
             float* const* ff, int r0, int r1, float lim) {
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 18: gu_rows_nt<G ? 118 : 18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 21: gu_rows_nt<G ? 121 : 21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 22: gu_rows_nt<G ? 122 : 22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        case 23: gu_rows_nt<23>(nt, blob, gu_row, up_off, n, act, ff, r0, r1, lim); break;
        default: break;
    }
}

template <bool G> STRATA_ROWS_FN
void dot_type(int type, int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out,
              int r0, int r1) {
    switch (type) {
        case 16: dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_nt<G ? 118 : 18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<G ? 121 : 21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<G ? 122 : 22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23: dot_rows_nt<23>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

// ---- IQ4_NL (type 20): 32-value blocks of 18 bytes (f16 d + 16 nibble bytes) against Q8_0 activations.
// ggml-cpu's own AVX-2 dot (ggml_vec_dot_iq4_nl_q8_0) is single-token: every token redoes the nibble ->
// kvalues_iq4nl pshufb decode and the |w| half of the signed x signed product.  Here both are computed once
// per block; every token then costs a sign, a maddubs, a madd and an fmadd.  The arithmetic is ggml's - only
// the order of the float additions differs.
template <int NT> STRATA_ROWS_FN
void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out,
                int r0, int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const int nb = n / QK4_NL;
    const int pf = prefetch_distance();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* blk = row + (size_t) ib * sizeof(block_iq4_nl);
            rows_ahead(blk, pf);
            const __m128i bits = _mm_loadu_si128((const __m128i*) (blk + 2));
            const __m128i lo = _mm_and_si128(bits, m4b);                      // values 0..15
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bits, 4), m4b);    // values 16..31
            const __m256i q4 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(values, lo)),
                                                       _mm_shuffle_epi8(values, hi), 1);
            const __m256i aq = _mm256_sign_epi8(q4, q4);   // |w|: the unsigned operand of maddubs
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t) {
                const block_q8_0& b = y[t][ib];
                const __m256i q8 = _mm256_loadu_si256((const __m256i*) b.qs);
                const __m256i p = dot4u(aq, _mm256_sign_epi8(q8, q4));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * h2f(b.d)), _mm256_cvtepi32_ps(p), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(accf[t]);
    }
}

STRATA_ROWS_FN void iq4nl_nt(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, int nt,
                             float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: iq4nl_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: iq4nl_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: iq4nl_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: iq4nl_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            iq4nl_nt(w, row_bytes, n, y + t0, k, out + t0, r0, r1);
        }
    }
}

#undef STRATA_ROWS_VNNI
#undef STRATA_ROWS_WIDE
#undef STRATA_ROWS_ZMM
#undef STRATA_ROWS_FN
