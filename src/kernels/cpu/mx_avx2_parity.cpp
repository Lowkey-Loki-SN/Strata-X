// src/kernels/cpu/mx_avx2_parity.cpp - moex: mx_avx2.cpp's multi-token MXFP4 rows against ggml-cpu's
// ggml_vec_dot_mxfp4_q8_0, bit for bit, for every token of groups of 1..8, on random blocks (E8M0 exponents across the
// whole range incl. the denormal 0 and 1) and Q8_0 activations from ggml's own quantizer; row lengths with an even
// block count (the experts' 4096 and 2048) and odd ones (ggml's scalar tail).  Then the native expert entry points
// (native_gu_rows / native_down_rows and the split forms) against ggml-cpu's rows with the kernel switched off by
// hand, incl. the SwiGLU clamp.  No GPU, no model.  --bench: ns per row and token on one thread, rows from DRAM.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/mx_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/glu_act.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

std::vector<uint8_t> random_mx_rows(std::mt19937& rng, int rows, int n, bool edge_exponents) {
    const int nb = n / 32;
    std::vector<uint8_t> w((size_t) rows * nb * 17);
    std::uniform_int_distribution<int> byte(0, 255), e_mid(110, 135);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + ((size_t) r * nb + b) * 17;
            int e = e_mid(rng);
            if (edge_exponents && (b % 17) == 3) e = (b / 17) % 4 == 0 ? 0 : (b / 17) % 4 == 1 ? 1 : (b / 17) % 4 == 2 ? 2 : 160;
            blk[0] = (uint8_t) e;
            for (int i = 1; i < 17; ++i) blk[i] = (uint8_t) byte(rng);
        }
    return w;
}

std::vector<uint8_t> q8_0_rows(std::mt19937& rng, int nt, int n) {
    const auto* tq = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, n);
    std::vector<uint8_t> a((size_t) nt * rb);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n);
    for (int t = 0; t < nt; ++t) {
        for (auto& v : x) v = nd(rng) * (t % 3 == 2 ? 30.f : 1.f);
        tq->from_float(x.data(), a.data() + (size_t) t * rb, n);
    }
    return a;
}

bool cpu512 = false;   // set in main: the AVX-512BW kernel is checked too where the CPU has it

int check_rows(std::mt19937& rng, int n, int rows, bool edges) {
    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const size_t row = ggml_row_size(GGML_TYPE_MXFP4, n), arb = ggml_row_size(GGML_TYPE_Q8_0, n);
    const auto w = random_mx_rows(rng, rows, n, edges);
    int bad = 0;
    for (int nt = 1; nt <= 8; ++nt) {
        const auto a = q8_0_rows(rng, nt, n);
        std::vector<const void*> ap(nt);
        std::vector<std::vector<float>> out(nt, std::vector<float>((size_t) rows, -1.f));
        std::vector<float*> op(nt);
        for (int t = 0; t < nt; ++t) { ap[t] = a.data() + (size_t) t * arb; op[t] = out[t].data(); }
        for (int kern = 0; kern < (cpu512 ? 2 : 1); ++kern) {
            if (kern == 0) cpu::mx256_rows(w.data(), row, n, ap.data(), nt, op.data(), 0, rows);
            else cpu::mx512_rows(w.data(), row, n, ap.data(), nt, op.data(), 0, rows);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows; ++r) {
                    float ref = 0.f;
                    tm->vec_dot(n, &ref, 0, w.data() + (size_t) r * row, 0, ap[t], 0, 1);
                    if (std::memcmp(&ref, &out[t][r], 4) != 0) {
                        if (bad < 5)
                            std::printf("  %s n %d nt %d token %d row %d: %.9g vs ggml %.9g\n", kern ? "mx512" : "mx256", n, nt, t, r,
                                        out[t][r], ref);
                        ++bad;
                    }
                }
        }
    }
    std::printf("mx256%s_rows n %4d (%3d blocks)%s: %s\n", cpu512 ? " + mx512" : "", n, n / 32, edges ? " incl. E8M0 0/1/2/160" : "",
                bad ? "DIFFERS" : "bitwise equal to ggml-cpu for nt 1..8");
    return bad;
}

// the native entry points with the kernel against the same rows computed through ggml-cpu by hand (what they did before)
int check_native(std::mt19937& rng, int n_embd, int n_ff, float lim) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, n_embd, n_ff, f, err)) { std::printf("%s\n", err.c_str()); return 1; }
    f.swiglu_limit = lim;
    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const auto gate = random_mx_rows(rng, n_ff, n_embd, false), up = random_mx_rows(rng, n_ff, n_embd, false);
    const auto down = random_mx_rows(rng, n_embd, n_ff, false);
    std::vector<uint8_t> blob(f.bytes);
    std::memcpy(blob.data(), gate.data(), f.up_off);
    std::memcpy(blob.data() + f.up_off, up.data(), f.up_off);
    std::memcpy(blob.data() + f.down_off, down.data(), f.bytes - f.down_off);
    int bad = 0;
    for (int nt = 1; nt <= 8; ++nt) {
        std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>(f.act_bytes)), hq(nt, std::vector<uint8_t>(f.h_bytes));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<const void*> ap(nt), hp(nt);
        for (int t = 0; t < nt; ++t) {
            std::vector<float> x((size_t) n_embd), h((size_t) n_ff);
            for (auto& v : x) v = nd(rng);
            for (auto& v : h) v = nd(rng) * 4.f;
            cpu::native_quant_act(f, x.data(), act[t].data());
            cpu::native_quant_h(f, h.data(), hq[t].data());
            ap[t] = act[t].data();
            hp[t] = hq[t].data();
        }
        std::vector<std::vector<float>> ff(nt, std::vector<float>((size_t) n_ff)), ff2 = ff, o(nt, std::vector<float>((size_t) n_embd)), o2 = o;
        std::vector<float*> fp(nt), fp2(nt), op(nt), op2(nt);
        for (int t = 0; t < nt; ++t) { fp[t] = ff[t].data(); fp2[t] = ff2[t].data(); op[t] = o[t].data(); op2[t] = o2[t].data(); }
        cpu::native_gu_rows(f, blob.data(), ap.data(), nt, fp.data(), 0, n_ff);
        cpu::native_gu_rows_split(f, blob.data(), blob.data() + f.up_off, ap.data(), nt, fp2.data(), 0, n_ff);
        cpu::native_down_rows(f, blob.data(), hp.data(), nt, op.data(), 0, n_embd);
        cpu::native_down_rows_at(f, blob.data() + f.down_off, hp.data(), nt, op2.data(), 0, n_embd);
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < n_ff; ++r) {   // the pre-kernel ggml-cpu path, by hand
                float g = 0.f, u = 0.f;
                tm->vec_dot(n_embd, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                tm->vec_dot(n_embd, &u, 0, blob.data() + f.up_off + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                if (f.swiglu_limit > 0.0f) {
                    g = std::min(g, f.swiglu_limit);
                    u = std::clamp(u, -f.swiglu_limit, f.swiglu_limit);
                }
                const float ref = (g / (1.f + std::exp(-g))) * u;
                if (std::memcmp(&ref, &ff[t][r], 4) != 0 || std::memcmp(&ref, &ff2[t][r], 4) != 0) ++bad;
            }
            for (int r = 0; r < n_embd; ++r) {
                float s = 0.f;
                tm->vec_dot(n_ff, &s, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
                if (std::memcmp(&s, &o[t][r], 4) != 0 || std::memcmp(&s, &o2[t][r], 4) != 0) ++bad;
            }
        }
    }
    std::printf("native experts %d x %d MXFP4/MXFP4, clamp %g: %s\n", n_embd, n_ff, (double) lim,
                bad ? "DIFFERS" : "gate/up + SwiGLU and down bitwise equal to ggml-cpu's rows for nt 1..8 (blob and split forms)");
    return bad;
}

float ref_glu(float g, float u, float lim) {
    if (lim < 0.0f) return strata::kernels::situ_glu(g, u);
    if (lim > 0.0f) {
        g = std::min(g, lim);
        u = std::clamp(u, -lim, lim);
    }
    return (g / (1.f + std::exp(-g))) * u;
}

int check_mx512_gu(std::mt19937& rng, int n_embd, int n_ff, float lim) {
    if (!cpu512) return 0;
    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const size_t gu_row = ggml_row_size(GGML_TYPE_MXFP4, n_embd);
    const size_t arb = ggml_row_size(GGML_TYPE_Q8_0, n_embd);
    const auto gate = random_mx_rows(rng, n_ff, n_embd, false);
    const auto up = random_mx_rows(rng, n_ff, n_embd, false);
    int bad = 0;
    static uint64_t gen = 100;
    for (int nt = 1; nt <= 8; ++nt) {
        cpu::native_act_pack_gen_set(++gen);
        const auto a = q8_0_rows(rng, nt, n_embd);
        std::vector<const void*> ap(nt);
        std::vector<std::vector<float>> ff(nt, std::vector<float>((size_t) n_ff, -999.f));
        std::vector<float*> fp(nt);
        for (int t = 0; t < nt; ++t) { ap[t] = a.data() + (size_t) t * arb; fp[t] = ff[t].data(); }
        cpu::mx512_gu_rows(gate.data(), up.data(), gu_row, n_embd, ap.data(), nt, fp.data(), 0, n_ff, lim);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < n_ff; ++r) {
                float g = 0.f, u = 0.f;
                tm->vec_dot(n_embd, &g, 0, gate.data() + (size_t) r * gu_row, 0, ap[t], 0, 1);
                tm->vec_dot(n_embd, &u, 0, up.data() + (size_t) r * gu_row, 0, ap[t], 0, 1);
                const float ref = ref_glu(g, u, lim);
                if (std::memcmp(&ref, &ff[t][r], 4) != 0) {
                    if (bad < 5) std::printf("  mx512_gu lim %g nt %d t %d r %d: %.9g vs %.9g\n", (double) lim, nt, t, r, ff[t][r], ref);
                    ++bad;
                }
            }
    }
    cpu::native_act_pack_gen_set(0);
    std::printf("mx512_gu_rows %d x %d, lim %g: %s\n", n_embd, n_ff, (double) lim,
                bad ? "DIFFERS" : "bitwise equal to ggml-cpu for nt 1..8");
    return bad;
}

int check_q2k512(std::mt19937& rng, int n_embd, int n_ff, float lim) {
    if (!cpu512) return 0;
    const auto* tq2 = ggml_get_type_traits_cpu(GGML_TYPE_Q2_K);
    const auto* tq8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const size_t q2_row = ggml_row_size(GGML_TYPE_Q2_K, n_embd);
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_K, n_embd);
    const size_t up_off = (size_t) n_ff * q2_row;
    std::vector<uint8_t> blob(2 * up_off);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> tmp((size_t) n_embd);
    for (int r = 0; r < 2 * n_ff; ++r) {
        for (auto& v : tmp) v = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q2_K, tmp.data(), blob.data() + (size_t) r * q2_row, 0, 1, n_embd, nullptr);
    }
    int bad = 0;
    static uint64_t gen = 200;
    for (int nt = 1; nt <= 8; ++nt) {
        cpu::native_act_pack_gen_set(++gen);
        std::vector<uint8_t> a((size_t) nt * q8_row);
        std::vector<const void*> ap(nt);
        for (int t = 0; t < nt; ++t) {
            for (auto& v : tmp) v = nd(rng) * (t % 3 == 2 ? 10.f : 1.f);
            tq8->from_float(tmp.data(), a.data() + (size_t) t * q8_row, n_embd);
            ap[t] = a.data() + (size_t) t * q8_row;
        }
        std::vector<std::vector<float>> out(nt, std::vector<float>((size_t) n_ff, -999.f)), ff = out;
        std::vector<float*> op(nt), fp(nt);
        for (int t = 0; t < nt; ++t) { op[t] = out[t].data(); fp[t] = ff[t].data(); }
        cpu::q2k512_rows(blob.data(), q2_row, n_embd, ap.data(), nt, op.data(), 0, n_ff);
        cpu::q2k512_gu_rows(blob.data(), blob.data() + up_off, q2_row, n_embd, ap.data(), nt, fp.data(), 0, n_ff, lim);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < n_ff; ++r) {
                float g = 0.f, u = 0.f;
                tq2->vec_dot(n_embd, &g, 0, blob.data() + (size_t) r * q2_row, 0, ap[t], 0, 1);
                tq2->vec_dot(n_embd, &u, 0, blob.data() + up_off + (size_t) r * q2_row, 0, ap[t], 0, 1);
                const float ref_f = ref_glu(g, u, lim);
                if (std::memcmp(&out[t][r], &g, 4) != 0 || std::memcmp(&ff[t][r], &ref_f, 4) != 0) {
                    if (bad < 5)
                        std::printf("  q2k512 lim %g nt %d t %d r %d: row %.9g vs %.9g, gu %.9g vs %.9g\n",
                                    (double) lim, nt, t, r, out[t][r], g, ff[t][r], ref_f);
                    ++bad;
                }
            }
    }
    cpu::native_act_pack_gen_set(0);
    std::printf("q2k512_rows + q2k512_gu_rows %d x %d, lim %g: %s\n", n_embd, n_ff, (double) lim,
                bad ? "DIFFERS" : "bitwise equal to ggml-cpu for nt 1..8");
    return bad;
}

int check_q3k512(std::mt19937& rng, int n_embd, int n_ff, float lim) {
    if (!cpu512) return 0;
    const auto* tq3 = ggml_get_type_traits_cpu(GGML_TYPE_Q3_K);
    const auto* tq8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const size_t q3_row = ggml_row_size(GGML_TYPE_Q3_K, n_embd);
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_K, n_embd);
    const size_t up_off = (size_t) n_ff * q3_row;
    std::vector<uint8_t> blob(2 * up_off);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> tmp((size_t) n_embd);
    for (int r = 0; r < 2 * n_ff; ++r) {
        for (auto& v : tmp) v = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q3_K, tmp.data(), blob.data() + (size_t) r * q3_row, 0, 1, n_embd, nullptr);
    }
    // Adversarial boundary rows: extreme hmask (0x00 / 0xff), extreme qs (0x00 / 0xff), extreme 6-bit scales (-32 / +31)
    if (n_ff >= 2) {
        const int nb = n_embd / 256;
        for (int b = 0; b < nb; ++b) {
            uint8_t* r0p = blob.data() + (size_t) b * 110;
            uint8_t* r1p = blob.data() + q3_row + (size_t) b * 110;
            std::memset(r0p, 0x00, 32);             // hmask = 0 (all high bits -> q = -4..-1)
            std::memset(r0p + 32, 0x00, 64);        // qs = 0 -> q = -4
            std::memset(r0p + 96, 0x00, 12);        // 6-bit scale = 0 -> -32
            std::memset(r1p, 0xff, 32);             // hmask = 0xff (all high bits -> q = 0..+3)
            std::memset(r1p + 32, 0xff, 64);        // qs = 3 -> q = +3
            std::memset(r1p + 96, 0xff, 12);        // 6-bit scale = 63 -> +31
        }
    }
    int bad = 0;
    static uint64_t gen = 300;
    for (int nt = 1; nt <= 9; ++nt) {   // nt=9 exercises the second batch of 8
        cpu::native_act_pack_gen_set(++gen);
        std::vector<uint8_t> a((size_t) nt * q8_row);
        std::vector<const void*> ap(nt);
        for (int t = 0; t < nt; ++t) {
            for (auto& v : tmp) v = nd(rng) * (t % 3 == 2 ? 10.f : 1.f);
            tq8->from_float(tmp.data(), a.data() + (size_t) t * q8_row, n_embd);
            if (t == 0 && nt == 9) {   // force extreme signed int8 activations (-128 / +127) and matching bsums
                const int nb = n_embd / 256;
                for (int b = 0; b < nb; ++b) {
                    int8_t* qs = reinterpret_cast<int8_t*>(a.data() + (size_t) b * 292 + 4);
                    int16_t* bs = reinterpret_cast<int16_t*>(a.data() + (size_t) b * 292 + 260);
                    const int8_t qv = (b & 1) ? (int8_t) -128 : (int8_t) 127;
                    for (int k = 0; k < 256; ++k) qs[k] = qv;
                    for (int j = 0; j < 16; ++j) bs[j] = (int16_t) (16 * (int) qv);
                }
            }
            ap[t] = a.data() + (size_t) t * q8_row;
        }
        std::vector<std::vector<float>> out(nt, std::vector<float>((size_t) n_ff, -999.f)), ff = out;
        std::vector<std::vector<float>> out_b(nt, std::vector<float>((size_t) n_ff, -999.f)), ff_b = out_b;
        std::vector<float*> op(nt), fp(nt), op_b(nt), fp_b(nt);
        for (int t = 0; t < nt; ++t) {
            op[t] = out[t].data(); fp[t] = ff[t].data();
            op_b[t] = out_b[t].data(); fp_b[t] = ff_b[t].data();
        }
        // Split across non-zero r0 slices (matching how the CPU worker pool dispatches row ranges)
        const int r_mid = n_ff / 3;
        cpu::q3k512_rows(blob.data(), q3_row, n_embd, ap.data(), nt, op.data(), 0, r_mid);
        cpu::q3k512_rows(blob.data(), q3_row, n_embd, ap.data(), nt, op.data(), r_mid, n_ff);
        cpu::q3k512_gu_rows(blob.data(), blob.data() + up_off, q3_row, n_embd, ap.data(), nt, fp.data(), 0, r_mid, lim);
        cpu::q3k512_gu_rows(blob.data(), blob.data() + up_off, q3_row, n_embd, ap.data(), nt, fp.data(), r_mid, n_ff, lim);
        cpu::q3k512_rows_bsums(blob.data(), q3_row, n_embd, ap.data(), nt, op_b.data(), 0, r_mid);
        cpu::q3k512_rows_bsums(blob.data(), q3_row, n_embd, ap.data(), nt, op_b.data(), r_mid, n_ff);
        cpu::q3k512_gu_rows_bsums(blob.data(), blob.data() + up_off, q3_row, n_embd, ap.data(), nt, fp_b.data(), 0, r_mid, lim);
        cpu::q3k512_gu_rows_bsums(blob.data(), blob.data() + up_off, q3_row, n_embd, ap.data(), nt, fp_b.data(), r_mid, n_ff, lim);
        const auto* tq3_f = ggml_get_type_traits(GGML_TYPE_Q3_K);
        std::vector<float> wf((size_t) n_embd), af((size_t) n_embd);
        auto deq_q8k = [](const void* src, float* dst, int n) {
            const uint8_t* p = static_cast<const uint8_t*>(src);
            for (int b = 0; b < n / 256; ++b) {
                float d;
                std::memcpy(&d, p + (size_t) b * 292, 4);
                const int8_t* qs = reinterpret_cast<const int8_t*>(p + (size_t) b * 292 + 4);
                for (int k = 0; k < 256; ++k) dst[(size_t) b * 256 + (size_t) k] = d * (float) qs[k];
            }
        };
        int bad_b = 0;
        for (int t = 0; t < nt; ++t) {
            deq_q8k(ap[t], af.data(), n_embd);
            for (int r = 0; r < n_ff; ++r) {
                float g = 0.f, u = 0.f;
                tq3->vec_dot(n_embd, &g, 0, blob.data() + (size_t) r * q3_row, 0, ap[t], 0, 1);
                tq3->vec_dot(n_embd, &u, 0, blob.data() + up_off + (size_t) r * q3_row, 0, ap[t], 0, 1);
                const float ref_f = ref_glu(g, u, lim);
                if (std::memcmp(&out[t][r], &g, 4) != 0 || std::memcmp(&ff[t][r], &ref_f, 4) != 0) {
                    if (bad < 5)
                        std::printf("  q3k512 lim %g nt %d t %d r %d: row %.9g vs %.9g, gu %.9g vs %.9g\n",
                                    (double) lim, nt, t, r, out[t][r], g, ff[t][r], ref_f);
                    ++bad;
                }
                // Exact FP64 dot reference with condition-number norm (|fl(w.x) - w.x| <= eps * sum|w_i*x_i|).
                tq3_f->to_float(blob.data() + (size_t) r * q3_row, wf.data(), n_embd);
                double g64 = 0.0, gnorm = 0.0;
                for (int k = 0; k < n_embd; ++k) {
                    const double p = (double) wf[(size_t) k] * (double) af[(size_t) k];
                    g64 += p;
                    gnorm += std::fabs(p);
                }
                tq3_f->to_float(blob.data() + up_off + (size_t) r * q3_row, wf.data(), n_embd);
                double u64 = 0.0, unorm = 0.0;
                for (int k = 0; k < n_embd; ++k) {
                    const double p = (double) wf[(size_t) k] * (double) af[(size_t) k];
                    u64 += p;
                    unorm += std::fabs(p);
                }
                const float ref_f64 = ref_glu((float) g64, (float) u64, lim);
                const double err_r = std::fabs((double) out_b[t][r] - g64) / std::max(1.0, gnorm);
                const double g_scale = std::max({1.0, std::fabs((double) ref_f64), gnorm * std::max(1.0, std::fabs(u64)),
                                                 unorm * std::max(1.0, std::fabs(g64))});
                const double err_f = std::fabs((double) ff_b[t][r] - (double) ref_f64) / g_scale;
                if (err_r > 1e-6 || err_f > 2e-6 || !std::isfinite(out_b[t][r]) || !std::isfinite(ff_b[t][r])) {
                    if (bad_b < 5)
                        std::printf("  q3k512_bsums lim %g nt %d t %d r %d: row %.9g vs fp64 %.9g (err %.3e), gu %.9g vs %.9g (err %.3e)\n",
                                    (double) lim, nt, t, r, out_b[t][r], g64, err_r, ff_b[t][r], ref_f64, err_f);
                    ++bad_b;
                }
            }
        }
        bad += bad_b;
    }
    cpu::native_act_pack_gen_set(0);
    std::printf("q3k512_rows + q3k512_gu_rows (bitwise) + bsums (vs FP64) %d x %d, lim %g: %s\n", n_embd, n_ff, (double) lim,
                bad ? "DIFFERS" : "OK for nt 1..9 (incl. boundary values & r0 slices)");
    return bad;
}

int check_q3k_native(std::mt19937& rng, int n_embd, int n_ff, float lim, bool post_silu) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, n_embd, n_ff, f, err)) {
        std::printf("native_fmt Q3_K: %s\n", err.c_str());
        return 1;
    }
    f.swiglu_limit = lim;
    f.post_silu_clamp = post_silu;
    const auto* tq3 = ggml_get_type_traits_cpu(GGML_TYPE_Q3_K);
    const auto* tq8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    std::vector<uint8_t> blob(f.bytes);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> tmp((size_t) std::max(n_embd, n_ff));
    for (int r = 0; r < n_ff; ++r) {
        for (int c = 0; c < n_embd; ++c) tmp[(size_t) c] = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q3_K, tmp.data(), blob.data() + (size_t) r * f.gu_row, 0, 1, n_embd, nullptr);
        for (int c = 0; c < n_embd; ++c) tmp[(size_t) c] = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q3_K, tmp.data(), blob.data() + f.up_off + (size_t) r * f.gu_row, 0, 1, n_embd, nullptr);
    }
    for (int r = 0; r < n_embd; ++r) {
        for (int c = 0; c < n_ff; ++c) tmp[(size_t) c] = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q3_K, tmp.data(), blob.data() + f.down_off + (size_t) r * f.d_row, 0, 1, n_ff, nullptr);
    }
    int bad = 0;
    const size_t q8_e = ggml_row_size(GGML_TYPE_Q8_K, n_embd), q8_f = ggml_row_size(GGML_TYPE_Q8_K, n_ff);
    for (int nt : {1, 2, 6}) {
        std::vector<uint8_t> a((size_t) nt * q8_e), hq((size_t) nt * q8_f);
        std::vector<const void*> ap(nt), hp(nt);
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < n_embd; ++c) tmp[(size_t) c] = nd(rng);
            tq8->from_float(tmp.data(), a.data() + (size_t) t * q8_e, n_embd);
            ap[t] = a.data() + (size_t) t * q8_e;
        }
        std::vector<std::vector<float>> ff1(nt, std::vector<float>((size_t) n_ff)), ff2 = ff1;
        std::vector<std::vector<float>> o1(nt, std::vector<float>((size_t) n_embd)), o2 = o1;
        std::vector<float*> fp1(nt), fp2(nt), op1(nt), op2(nt);
        for (int t = 0; t < nt; ++t) {
            fp1[t] = ff1[t].data(); fp2[t] = ff2[t].data();
            op1[t] = o1[t].data(); op2[t] = o2[t].data();
        }
        cpu::native_gu_rows(f, blob.data(), ap.data(), nt, fp1.data(), 0, n_ff);
        cpu::native_gu_rows_split(f, blob.data(), blob.data() + f.up_off, ap.data(), nt, fp2.data(), 0, n_ff);
        for (int t = 0; t < nt; ++t) {
            cpu::native_quant_h(f, ff1[t].data(), hq.data() + (size_t) t * q8_f);
            hp[t] = hq.data() + (size_t) t * q8_f;
        }
        cpu::native_down_rows(f, blob.data(), hp.data(), nt, op1.data(), 0, n_embd);
        cpu::native_down_rows_at(f, blob.data() + f.down_off, hp.data(), nt, op2.data(), 0, n_embd);
        const char* q3e = std::getenv("STRATA_Q3K_MT");
        const int q3_mode = (!cpu512 || !q3e) ? 0 : (q3e[0] == '2' ? 2 : (q3e[0] == '1' ? 1 : 0));
        const auto* tq3_f = ggml_get_type_traits(GGML_TYPE_Q3_K);
        std::vector<float> wf((size_t) std::max(n_embd, n_ff)), af((size_t) std::max(n_embd, n_ff));
        auto deq_q8k = [](const void* src, float* dst, int n) {
            const uint8_t* p = static_cast<const uint8_t*>(src);
            for (int b = 0; b < n / 256; ++b) {
                float d;
                std::memcpy(&d, p + (size_t) b * 292, 4);
                const int8_t* qs = reinterpret_cast<const int8_t*>(p + (size_t) b * 292 + 4);
                for (int k = 0; k < 256; ++k) dst[(size_t) b * 256 + (size_t) k] = d * (float) qs[k];
            }
        };
        for (int t = 0; t < nt; ++t) {
            if (q3_mode == 2) deq_q8k(ap[t], af.data(), n_embd);
            for (int r = 0; r < n_ff; ++r) {
                float g = 0.f, u = 0.f;
                tq3->vec_dot(n_embd, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                tq3->vec_dot(n_embd, &u, 0, blob.data() + f.up_off + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                float ref = 0.f;
                if (post_silu && lim > 0.0f) {
                    const float sv = std::min(g / (1.f + std::exp(-g)), lim);
                    const float uv = std::clamp(u, -lim, lim);
                    ref = sv * uv;
                } else {
                    ref = ref_glu(g, u, lim);
                }
                if (q3_mode == 2) {
                    tq3_f->to_float(blob.data() + (size_t) r * f.gu_row, wf.data(), n_embd);
                    double g64 = 0.0, gn = 0.0;
                    for (int k = 0; k < n_embd; ++k) { const double p = (double) wf[(size_t) k] * (double) af[(size_t) k]; g64 += p; gn += std::fabs(p); }
                    tq3_f->to_float(blob.data() + f.up_off + (size_t) r * f.gu_row, wf.data(), n_embd);
                    double u64 = 0.0, un = 0.0;
                    for (int k = 0; k < n_embd; ++k) { const double p = (double) wf[(size_t) k] * (double) af[(size_t) k]; u64 += p; un += std::fabs(p); }
                    const float ref64 = (post_silu && lim > 0.0f)
                        ? std::min((float) g64 / (1.f + std::exp(-(float) g64)), lim) * std::clamp((float) u64, -lim, lim)
                        : ref_glu((float) g64, (float) u64, lim);
                    const double gs = std::max({1.0, std::fabs((double) ref64), gn * std::max(1.0, std::fabs(u64)), un * std::max(1.0, std::fabs(g64))});
                    const double r1 = std::fabs((double) ff1[t][r] - (double) ref64) / gs;
                    if (r1 > 2e-6 || std::memcmp(&ff1[t][r], &ff2[t][r], 4) != 0) ++bad;
                } else if (std::memcmp(&ff1[t][r], &ref, 4) != 0 || std::memcmp(&ff2[t][r], &ref, 4) != 0) {
                    ++bad;
                }
            }
            if (q3_mode == 2) deq_q8k(hp[t], af.data(), n_ff);
            for (int r = 0; r < n_embd; ++r) {
                float ref = 0.f;
                tq3->vec_dot(n_ff, &ref, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
                if (q3_mode == 2) {
                    tq3_f->to_float(blob.data() + f.down_off + (size_t) r * f.d_row, wf.data(), n_ff);
                    double d64 = 0.0, dn = 0.0;
                    for (int k = 0; k < n_ff; ++k) { const double p = (double) wf[(size_t) k] * (double) af[(size_t) k]; d64 += p; dn += std::fabs(p); }
                    const double r1 = std::fabs((double) o1[t][r] - d64) / std::max(1.0, dn);
                    if (r1 > 1e-6 || std::memcmp(&o1[t][r], &o2[t][r], 4) != 0) ++bad;
                } else if (std::memcmp(&o1[t][r], &ref, 4) != 0 || std::memcmp(&o2[t][r], &ref, 4) != 0) {
                    ++bad;
                }
            }
        }
    }
    const char* q3e = std::getenv("STRATA_Q3K_MT");
    const int q3_mode = (!cpu512 || !q3e) ? 0 : (q3e[0] == '2' ? 2 : (q3e[0] == '1' ? 1 : 0));
    std::printf("native Q3_K dispatch (all 5 paths, q3k_mt=%d) %d x %d lim %g post_silu %d: %s\n", q3_mode,
                n_embd, n_ff, (double) lim, (int) post_silu,
                bad ? "DIFFERS" : (q3_mode == 2 ? "exact integer dot (FP32 lane-order)" : "bitwise equal"));
    return bad;
}

int check_pack_cache(std::mt19937& rng) {
    if (!cpu512) return 0;
    const int n = 2048, rows = 32;
    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const size_t row = ggml_row_size(GGML_TYPE_MXFP4, n), arb = ggml_row_size(GGML_TYPE_Q8_0, n);
    const auto gate = random_mx_rows(rng, rows, n, false);
    const auto up = random_mx_rows(rng, rows, n, false);
    auto a = q8_0_rows(rng, 2, n);
    const void* ap[2] = {a.data(), a.data() + arb};
    std::vector<float> o1(rows), o2(rows), o3(rows), o4(rows);
    float* op1[2] = {o1.data(), o2.data()};
    float* op2[2] = {o3.data(), o4.data()};
    int bad = 0;
    // Always exercises PackCache<ActPackN2> (mx512_gu_rows uses PackCache unconditionally, regardless of STRATA_MX512_V)
    cpu::native_act_pack_gen_set(500);
    cpu::mx512_gu_rows(gate.data(), up.data(), row, n, ap, 2, op1, 0, rows, 0.0f);
    cpu::mx512_gu_rows(gate.data(), up.data(), row, n, ap, 2, op2, 0, rows, 0.0f);
    for (int r = 0; r < rows; ++r)
        if (std::memcmp(&o1[r], &o3[r], 4) != 0 || std::memcmp(&o2[r], &o4[r], 4) != 0) ++bad;
    // Mutate activation buffer in-place and bump generation -> PackCache must invalidate and match new reference
    const auto a_new = q8_0_rows(rng, 2, n);
    std::memcpy(a.data(), a_new.data(), a.size());
    cpu::native_act_pack_gen_set(501);
    cpu::mx512_gu_rows(gate.data(), up.data(), row, n, ap, 2, op2, 0, rows, 0.0f);
    for (int t = 0; t < 2; ++t)
        for (int r = 0; r < rows; ++r) {
            float g = 0.f, u = 0.f;
            tm->vec_dot(n, &g, 0, gate.data() + (size_t) r * row, 0, ap[t], 0, 1);
            tm->vec_dot(n, &u, 0, up.data() + (size_t) r * row, 0, ap[t], 0, 1);
            const float ref = ref_glu(g, u, 0.0f);
            const float got = t == 0 ? o3[r] : o4[r];
            if (std::memcmp(&ref, &got, 4) != 0) ++bad;
        }
    // Also exercise PackCache<ActPackQ2K> in q2k512_rows (always uses PackCache unconditionally)
    const auto* tq2 = ggml_get_type_traits_cpu(GGML_TYPE_Q2_K);
    const auto* tq8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const size_t q2_row = ggml_row_size(GGML_TYPE_Q2_K, n), q8_row = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> wq2((size_t) rows * q2_row), aq8(2 * q8_row);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> tmp((size_t) n);
    for (int r = 0; r < rows; ++r) {
        for (auto& v : tmp) v = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q2_K, tmp.data(), wq2.data() + (size_t) r * q2_row, 0, 1, n, nullptr);
    }
    for (int t = 0; t < 2; ++t) {
        for (auto& v : tmp) v = nd(rng);
        tq8->from_float(tmp.data(), aq8.data() + (size_t) t * q8_row, n);
    }
    const void* qp[2] = {aq8.data(), aq8.data() + q8_row};
    cpu::native_act_pack_gen_set(502);
    cpu::q2k512_rows(wq2.data(), q2_row, n, qp, 2, op1, 0, rows);
    cpu::q2k512_rows(wq2.data(), q2_row, n, qp, 2, op2, 0, rows);
    for (int r = 0; r < rows; ++r)
        if (std::memcmp(&o1[r], &o3[r], 4) != 0 || std::memcmp(&o2[r], &o4[r], 4) != 0) ++bad;
    for (int t = 0; t < 2; ++t) {
        for (auto& v : tmp) v = nd(rng);
        tq8->from_float(tmp.data(), aq8.data() + (size_t) t * q8_row, n);
    }
    cpu::native_act_pack_gen_set(503);
    cpu::q2k512_rows(wq2.data(), q2_row, n, qp, 2, op2, 0, rows);
    for (int t = 0; t < 2; ++t)
        for (int r = 0; r < rows; ++r) {
            float ref = 0.f;
            tq2->vec_dot(n, &ref, 0, wq2.data() + (size_t) r * q2_row, 0, qp[t], 0, 1);
            const float got = t == 0 ? o3[r] : o4[r];
            if (std::memcmp(&ref, &got, 4) != 0) ++bad;
        }
    // Also exercise PackCache<Q3KPack> in q3k512_rows (always uses PackCache unconditionally)
    const auto* tq3 = ggml_get_type_traits_cpu(GGML_TYPE_Q3_K);
    const size_t q3_row = ggml_row_size(GGML_TYPE_Q3_K, n);
    std::vector<uint8_t> wq3((size_t) rows * q3_row);
    for (int r = 0; r < rows; ++r) {
        for (auto& v : tmp) v = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q3_K, tmp.data(), wq3.data() + (size_t) r * q3_row, 0, 1, n, nullptr);
    }
    cpu::native_act_pack_gen_set(504);
    cpu::q3k512_rows(wq3.data(), q3_row, n, qp, 2, op1, 0, rows);
    cpu::q3k512_rows(wq3.data(), q3_row, n, qp, 2, op2, 0, rows);
    for (int r = 0; r < rows; ++r)
        if (std::memcmp(&o1[r], &o3[r], 4) != 0 || std::memcmp(&o2[r], &o4[r], 4) != 0) ++bad;
    for (int t = 0; t < 2; ++t) {
        for (auto& v : tmp) v = nd(rng);
        tq8->from_float(tmp.data(), aq8.data() + (size_t) t * q8_row, n);
    }
    cpu::native_act_pack_gen_set(505);
    cpu::q3k512_rows(wq3.data(), q3_row, n, qp, 2, op2, 0, rows);
    for (int t = 0; t < 2; ++t)
        for (int r = 0; r < rows; ++r) {
            float ref = 0.f;
            tq3->vec_dot(n, &ref, 0, wq3.data() + (size_t) r * q3_row, 0, qp[t], 0, 1);
            const float got = t == 0 ? o3[r] : o4[r];
            if (std::memcmp(&ref, &got, 4) != 0) ++bad;
        }
    cpu::native_act_pack_gen_set(0);
    std::printf("PackCache (mx512_gu_rows + q2k512_rows + q3k512_rows) reuse + gen invalidation: %s\n", bad ? "FAILED" : "OK");
    return bad;
}

int check_nongated_mxfp4(std::mt19937& rng, int n_embd, int n_ff, float clamp_scale) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt_nongated(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, n_embd, n_ff, clamp_scale, f, err)) {
        std::fprintf(stderr, "native_fmt_nongated failed: %s\n", err.c_str());
        return 1;
    }
    if (!f.non_gated || f.up_off != 0 || f.down_off != f.gu_row * (size_t) n_ff ||
        f.bytes != f.down_off + f.d_row * (size_t) n_embd) {
        std::fprintf(stderr, "native_fmt_nongated layout mismatch\n");
        return 1;
    }
    const auto w1 = random_mx_rows(rng, n_ff, n_embd, false);
    const auto w2 = random_mx_rows(rng, n_embd, n_ff, false);
    std::vector<uint8_t> blob(f.bytes);
    std::memcpy(blob.data(), w1.data(), w1.size());
    std::memcpy(blob.data() + f.down_off, w2.data(), w2.size());

    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    int bad = 0;
    for (int nt = 1; nt <= 8; ++nt) {
        const auto a = q8_0_rows(rng, nt, n_embd);
        const size_t arb = ggml_row_size(GGML_TYPE_Q8_0, n_embd);
        std::vector<const void*> ap(nt);
        std::vector<std::vector<float>> ff_b(nt, std::vector<float>((size_t) n_ff));
        std::vector<std::vector<float>> ff_s(nt, std::vector<float>((size_t) n_ff));
        std::vector<float*> fbp(nt), fsp(nt);
        for (int t = 0; t < nt; ++t) {
            ap[t] = a.data() + (size_t) t * arb;
            fbp[t] = ff_b[t].data();
            fsp[t] = ff_s[t].data();
        }
        cpu::native_gu_rows(f, blob.data(), ap.data(), nt, fbp.data(), 0, n_ff);
        cpu::native_gu_rows_split(f, w1.data(), w1.data(), ap.data(), nt, fsp.data(), 0, n_ff);
        const float inv = clamp_scale > 0.0f ? (1.0f / clamp_scale) : 0.0f;
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < n_ff; ++r) {
                float d = 0.f;
                tm->vec_dot(n_embd, &d, 0, w1.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                const float c = clamp_scale > 0.0f ? clamp_scale * std::tanh(d * inv) : d;
                const float v = c > 0.0f ? c : 0.0f;
                const float ref = v * v;
                if (std::memcmp(&ref, &ff_b[t][r], 4) != 0 || std::memcmp(&ref, &ff_s[t][r], 4) != 0) ++bad;
            }
        }
        // Also verify down projection with n_ff = 4096 (exercises kNativeHBytes = 8192)
        std::vector<uint8_t> hq((size_t) nt * cpu::kNativeHBytes);
        std::vector<const void*> hp(nt);
        std::vector<std::vector<float>> ob(nt, std::vector<float>((size_t) n_embd));
        std::vector<float*> obp(nt);
        for (int t = 0; t < nt; ++t) {
            cpu::native_quant_h(f, ff_b[t].data(), hq.data() + (size_t) t * cpu::kNativeHBytes);
            hp[t] = hq.data() + (size_t) t * cpu::kNativeHBytes;
            obp[t] = ob[t].data();
        }
        cpu::native_down_rows(f, blob.data(), hp.data(), nt, obp.data(), 0, n_embd);
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < n_embd; ++r) {
                float ref = 0.f;
                tm->vec_dot(n_ff, &ref, 0, w2.data() + (size_t) r * f.d_row, 0, hp[t], 0, 1);
                if (std::memcmp(&ref, &ob[t][r], 4) != 0) ++bad;
            }
        }
        // Exercise ExpertPool::run_split_multi_native (verifies kPoolMaxFF >= n_ff and full pool pipeline)
        if (nt == 1 || nt == 4) {
            cpu::ExpertPool pool(2, false, true);
            std::vector<std::vector<float>> po(nt, std::vector<float>((size_t) n_embd, 0.f));
            cpu::ExpertJobMulti jb{};
            jb.blob = blob.data();
            jb.nt = nt;
            for (int t = 0; t < nt; ++t) {
                jb.nact[t] = ap[t];
                jb.out[t] = po[t].data();
            }
            pool.run_split_multi_native(f, &jb, 1);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < n_embd; ++r)
                    if (std::memcmp(&ob[t][r], &po[t][r], 4) != 0) ++bad;
        }
    }
    std::printf("non-gated MXFP4 %d x %d clamp %.1f (blob + split + down + ExpertPool): %s\n", n_embd, n_ff, clamp_scale,
                bad ? "FAILED" : "bitwise equal for nt 1..8");
    return bad;
}

/// Activations with blocks of zeros, as a squared ReLU leaves them: the version-2 rows (STRATA_MX512_V=2) skip a block pair that
/// is zero for every token, and read only the others once enough are.  Each pattern at every width against ggml-cpu's dot, bit
/// for bit; the rows cover a chunk's end, the lengths an odd last block and more tokens than one pass over the packs holds.
int check_sparse(std::mt19937& rng, int n, int rows) {
    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const auto* tq = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    const size_t row = ggml_row_size(GGML_TYPE_MXFP4, n), arb = ggml_row_size(GGML_TYPE_Q8_0, n);
    const auto w = random_mx_rows(rng, rows, n, false);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    const char* names[] = {"half the pairs, each token its own", "most pairs, the same for all", "a tenth, the same for all",
                           "one token dense, the others zero", "all zero", "single blocks"};
    int bad = 0;
    for (int pat = 0; pat < 6; ++pat) {
        int pbad = 0;
        for (int nt = 1; nt <= 8; ++nt) {
            static uint64_t gen = 1ull << 40;
            cpu::native_act_pack_gen_set(++gen);   // (new contents: no pack of an earlier buffer at this address)
            const int nb = n / 32;
            std::vector<uint8_t> shared((size_t) (nb + 1) / 2);
            for (auto& z : shared) z = u01(rng) < (pat == 1 ? 0.95f : 0.1f);
            std::vector<uint8_t> a((size_t) nt * arb);
            std::vector<float> x((size_t) n);
            for (int t = 0; t < nt; ++t) {
                for (int b = 0; b < nb; ++b) {
                    if ((b & 1) == 0 && pat == 0 && t >= 0) shared[(size_t) b / 2] = u01(rng) < 0.5f;
                    const bool z = pat <= 2 ? shared[(size_t) b / 2] != 0
                                 : pat == 3 ? t != nt / 2
                                 : pat == 4 ? true : u01(rng) < 0.5f;
                    for (int i = 0; i < 32; ++i) x[(size_t) (b * 32 + i)] = z ? 0.0f : nd(rng);
                }
                tq->from_float(x.data(), a.data() + (size_t) t * arb, n);
            }
            std::vector<const void*> ap(nt);
            std::vector<std::vector<float>> o2(nt, std::vector<float>((size_t) rows, -1.f)), o5 = o2;
            std::vector<float*> p2(nt), p5(nt);
            for (int t = 0; t < nt; ++t) { ap[t] = a.data() + (size_t) t * arb; p2[t] = o2[t].data(); p5[t] = o5[t].data(); }
            cpu::mx256_rows(w.data(), row, n, ap.data(), nt, p2.data(), 0, rows);
            if (cpu512) cpu::mx512_rows(w.data(), row, n, ap.data(), nt, p5.data(), 0, rows);
            for (int r = 0; r < rows; ++r)
                for (int t = 0; t < nt; ++t) {
                    float s = -2.f;
                    tm->vec_dot(n, &s, 0, w.data() + (size_t) r * row, 0, ap[t], 0, 1);
                    pbad += std::memcmp(&s, &o2[t][r], 4) != 0;
                    pbad += cpu512 && std::memcmp(&s, &o5[t][r], 4) != 0;
                }
        }
        if (pbad) std::printf("sparse activations, %d values, %s: %d WRONG\n", n, names[pat], pbad);
        bad += pbad;
    }
    std::printf("sparse activations, %d values x %d rows, 6 patterns, nt 1..8: %s\n", n, rows, bad ? "FAILED" : "bitwise equal");
    return bad;
}

/// --approx: the two opt-in 16-wide activations (STRATA_M5_AVX512_TANH=1, STRATA_MX512_FAST_GLU=1; CMakeLists.txt sets them)
/// against the formula in doubles on the rows' own dots, which are exact: how far they may be from it.  They are not the default's
/// bits; this keeps a changed constant or a lost clamp from passing.
int check_approx(std::mt19937& rng) {
    if (!cpu512) {
        std::printf("approximate activations: no AVX-512BW here: SKIPPED\n");
        return 0;
    }
    if (!cpu::m5_avx512_tanh_enabled() || !cpu::mx512_fast_glu_enabled()) {
        std::printf("approximate activations: STRATA_M5_AVX512_TANH=1 and STRATA_MX512_FAST_GLU=1 are not both set: FAILED\n");
        return 1;
    }
    const int n = 1024, rows = 2048;
    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const size_t arb = ggml_row_size(GGML_TYPE_Q8_0, n);
    int bad = 0;
    for (const float lim : {0.0f, 10.0f, 16.0f}) {
        const bool tanh_form = lim == 16.0f;   // the squared ReLU of a tanh-clamped row; else SwiGLU, its clamp off and on
        cpu::NativeFmt f;
        std::string err;
        if (!(tanh_form ? cpu::native_fmt_nongated(39, 39, n, rows, lim, f, err) : cpu::native_fmt(39, 39, n, rows, f, err))) {
            std::printf("approximate activations: %s\n", err.c_str());
            return 1;
        }
        if (!tanh_form) f.swiglu_limit = lim;
        const auto g = random_mx_rows(rng, rows, n, false), up = random_mx_rows(rng, rows, n, false);
        std::vector<uint8_t> blob(f.bytes);
        std::memcpy(blob.data(), g.data(), g.size());
        if (!tanh_form) std::memcpy(blob.data() + f.up_off, up.data(), up.size());
        double worst = 0.0;
        long seen = 0, clamped = 0, curve = 0;
        for (int rep = 0; rep < 24; ++rep) {   // the dots' size from far past the clamp down to next to nothing
            const int nt = 1 + rep % 4;
            static uint64_t gen = 1ull << 41;
            cpu::native_act_pack_gen_set(++gen);
            std::vector<uint8_t> a((size_t) nt * arb);
            std::vector<float> x((size_t) n);
            std::normal_distribution<float> nd(0.f, std::pow(10.0f, -0.25f * (float) rep));
            for (int t = 0; t < nt; ++t) {
                for (auto& v : x) v = nd(rng);
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x.data(), a.data() + (size_t) t * arb, n);
            }
            std::vector<const void*> ap(nt);
            std::vector<std::vector<float>> ff(nt, std::vector<float>((size_t) rows, -1.f));
            std::vector<float*> fp(nt);
            for (int t = 0; t < nt; ++t) { ap[t] = a.data() + (size_t) t * arb; fp[t] = ff[t].data(); }
            cpu::native_gu_rows(f, blob.data(), ap.data(), nt, fp.data(), 0, rows);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows; ++r) {
                    float d = 0.f, u = 0.f;
                    tm->vec_dot(n, &d, 0, g.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                    double want;
                    if (tanh_form) {
                        const double c = lim * std::tanh((double) d / lim);
                        want = c > 0.0 ? c * c : 0.0;
                        clamped += std::fabs(d) > lim;
                    } else {
                        tm->vec_dot(n, &u, 0, up.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                        const double gv = lim > 0.0f ? std::min((double) d, (double) lim) : (double) d;
                        const double uv = lim > 0.0f ? std::clamp((double) u, -(double) lim, (double) lim) : (double) u;
                        want = gv / (1.0 + std::exp(-gv)) * uv;
                        clamped += lim > 0.0f && (d > lim || std::fabs(u) > lim);
                    }
                    const double got = ff[t][r];
                    // (relative, against a floor below which SiLU's own tail - e^g for g far under 0 - is nothing in a row's sum)
                    const double e = std::fabs(got - want) / std::max(std::fabs(want), 1e-6);
                    if (!(e <= worst)) worst = std::isnan(e) ? 1e30 : e;
                    curve += std::fabs(d) > 0.05 && std::fabs(d) < (tanh_form ? 2.0 * lim : 8.0);
                    ++seen;
                }
        }
        const bool wrong = worst > 1e-6 || curve < seen / 10;
        std::printf("approximate %s, limit %g: %ld values (%ld on the curve, %ld past the clamp), largest relative distance from the "
                    "formula %.2e: %s\n",
                    tanh_form ? "tanh + squared ReLU" : "SwiGLU", (double) lim, seen, curve, clamped, worst,
                    wrong ? "FAILED" : "within 1e-6");
        bad += wrong;
    }
    return bad;
}

void bench(std::mt19937& rng) {
    const int n = 4096, rows = 2048 * 24;   // 24 experts' gate rows (~107 MB): from DRAM
    const auto* tm = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const size_t row = ggml_row_size(GGML_TYPE_MXFP4, n), arb = ggml_row_size(GGML_TYPE_Q8_0, n);
    const auto w = random_mx_rows(rng, rows, n, false);
    for (int nt = 1; nt <= 4; ++nt) {
        const auto a = q8_0_rows(rng, nt, n);
        std::vector<const void*> ap(nt);
        std::vector<std::vector<float>> out(nt, std::vector<float>((size_t) rows));
        std::vector<float*> op(nt);
        for (int t = 0; t < nt; ++t) { ap[t] = a.data() + (size_t) t * arb; op[t] = out[t].data(); }
        auto t0 = std::chrono::steady_clock::now();
        cpu::mx256_rows(w.data(), row, n, ap.data(), nt, op.data(), 0, rows);
        const double k = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double k5 = 0.0;
        if (cpu::cpu_avx512bw_ok()) {
            t0 = std::chrono::steady_clock::now();
            cpu::mx512_rows(w.data(), row, n, ap.data(), nt, op.data(), 0, rows);
            k5 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < rows; ++r)
            for (int t = 0; t < nt; ++t) {
                float s;
                tm->vec_dot(n, &s, 0, w.data() + (size_t) r * row, 0, ap[t], 0, 1);
                out[t][r] = s;
            }
        const double g = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  nt %d: mx256 %.2f GB/s (%5.1f ns per row-token)   mx512 %.2f GB/s (%5.1f ns)   ggml-cpu rows %.2f GB/s (%5.1f ns)\n",
                    nt, rows * row / k / 1e9, 1e9 * k / rows / nt, k5 > 0 ? rows * row / k5 / 1e9 : 0.0,
                    k5 > 0 ? 1e9 * k5 / rows / nt : 0.0, rows * row / g / 1e9, 1e9 * g / rows / nt);
    }
    if (cpu::cpu_avx512bw_ok()) {
        const int qn = 5120, qrows = 2304 * 8;   // 8 experts' gate rows (~40.5 MB)
        const auto* tq3 = ggml_get_type_traits_cpu(GGML_TYPE_Q3_K);
        const auto* tq8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        const size_t q3_row = ggml_row_size(GGML_TYPE_Q3_K, qn), q8_row = ggml_row_size(GGML_TYPE_Q8_K, qn);
        std::vector<uint8_t> wq3((size_t) qrows * q3_row);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> tmp((size_t) qn);
        for (int r = 0; r < qrows; ++r) {
            if (r < 64) {
                for (auto& v : tmp) v = nd(rng);
                ggml_quantize_chunk(GGML_TYPE_Q3_K, tmp.data(), wq3.data() + (size_t) r * q3_row, 0, 1, qn, nullptr);
            } else {
                std::memcpy(wq3.data() + (size_t) r * q3_row, wq3.data() + (size_t) (r & 63) * q3_row, q3_row);
            }
        }
        std::printf("Q3_K bench (%d x %d, %.1f MB):\n", qrows, qn, qrows * q3_row / 1e6);
        for (int nt = 1; nt <= 6; ++nt) {
            std::vector<uint8_t> aq8((size_t) nt * q8_row);
            std::vector<const void*> ap(nt);
            std::vector<std::vector<float>> out(nt, std::vector<float>((size_t) qrows));
            std::vector<float*> op(nt);
            for (int t = 0; t < nt; ++t) {
                for (auto& v : tmp) v = nd(rng);
                tq8->from_float(tmp.data(), aq8.data() + (size_t) t * q8_row, qn);
                ap[t] = aq8.data() + (size_t) t * q8_row;
                op[t] = out[t].data();
            }
            auto t0 = std::chrono::steady_clock::now();
            cpu::q3k512_rows(wq3.data(), q3_row, qn, ap.data(), nt, op.data(), 0, qrows);
            const double k5 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < qrows; ++r)
                for (int t = 0; t < nt; ++t) {
                    float s;
                    tq3->vec_dot(qn, &s, 0, wq3.data() + (size_t) r * q3_row, 0, ap[t], 0, 1);
                    out[t][r] = s;
                }
            const double g = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  nt %d: q3k512 %.2f GB/s (%5.1f ns/row-tok)   ggml-cpu %.2f GB/s (%5.1f ns)   speedup %.2fx\n",
                        nt, qrows * q3_row / k5 / 1e9, 1e9 * k5 / qrows / nt, qrows * q3_row / g / 1e9,
                        1e9 * g / qrows / nt, g / k5);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_cpu_init();
    cpu512 = cpu::cpu_avx512bw_ok();
    std::mt19937 rng(20261010);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(rng);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--approx") == 0) return check_approx(rng) ? 1 : 0;
    int bad = 0;
    bad += check_rows(rng, 4096, 64, false);
    bad += check_rows(rng, 2048, 64, false);
    bad += check_rows(rng, 4096, 32, true);
    bad += check_rows(rng, 96, 16, true);   // 3 blocks: one pair + the scalar tail
    bad += check_rows(rng, 32, 16, false);  // 1 block: the tail only
    bad += check_native(rng, 4096, 2048, 0.0f);
    bad += check_native(rng, 4096, 2048, 10.0f);
    bad += check_mx512_gu(rng, 4096, 63, 0.0f);
    bad += check_mx512_gu(rng, 4096, 63, 10.0f);
    bad += check_mx512_gu(rng, 4096, 63, strata::kernels::kSituGlu);
    bad += check_q2k512(rng, 2560, 63, 0.0f);
    bad += check_q2k512(rng, 2560, 63, 10.0f);
    bad += check_q2k512(rng, 2560, 63, strata::kernels::kSituGlu);
    bad += check_q3k512(rng, 2560, 63, 0.0f);
    bad += check_q3k512(rng, 2560, 63, 10.0f);
    bad += check_q3k512(rng, 2560, 63, strata::kernels::kSituGlu);
    bad += check_q3k_native(rng, 512, 256, 0.0f, false);
    bad += check_q3k_native(rng, 512, 256, 7.0f, true);
    bad += check_pack_cache(rng);
    bad += check_nongated_mxfp4(rng, 768, 4096, 16.0f);
    bad += check_nongated_mxfp4(rng, 1024, 7168, 16.0f);
    bad += check_sparse(rng, 4096, 40);
    bad += check_sparse(rng, 2144, 33);   // 67 blocks: 33 pairs + the tail
    bad += check_sparse(rng, 64, 5);      // one pair
    std::printf("mx_avx2_parity: %s\n", bad ? "FAILED" : "all bitwise equal");
    return bad ? 1 : 0;
}
