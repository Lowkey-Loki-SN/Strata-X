// src/x/gemv_paths_parity.cpp - moex: the GEMV paths an engine turns on by default against the calls they stand for, bit for
// bit (GPU, synthetic, no model):
//   gemv_bf16_multi / gemv_fp8_multi (several matrices of one input in one launch, outputs at a stride of their own) against
//     one gemv_bf16_w / gemv_fp8_w a matrix - the same values, and nothing written outside the segments' rows;
//   gemv_bf16_w's short rows one warp a row (gemv_bf16_warp_short_default) against the preload kernels;
//   gemv_fp8_w's inline decode of every weight (gemv_fp8_marked_inline_default) against the out-of-line decode;
//   gemv_fp8_w's per-shape kernel choice (gemv_fp8_pipe_default: the pipe kernels, 2-warp blocks) against the kernels before;
//   gemv_fp8_heads (H groups in one launch) against one gemv_fp8_w a group, the per-shape choice on and off.
// T 1 .. 8, at the shapes Mistral 5 and DeepSeek-V4.1 run and odd ones; FP8 blocks with and without exponent-0 codes (the
// marked ones), scales over the range the loader accepts.  Registered three times: as is, with STRATA_X_FP8_MMA=3
// (DeepSeek-V4.1's FP8 kernels, where the pipe kernels run) and with 4 (one-row products by kernels of their own, which add
// up in another order).  With 4 the multi launches run alone, each matrix to 1e-5 of its own call in the same mode: an error
// that both share would not show there.  The switches' other variables are cleared first: each would override a default this
// test sets.
#include "strata/x/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace g = strata::x;

namespace {
int g_fail = 0, g_cases = 0, g_multi_ran = 0;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

template <typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { up(v); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& v) {
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));   // (a pageable copy can return before its last piece has landed: the tests launch on
    }                                         // streams of their own, which do not wait for it)
    std::vector<T> down() const {
        std::vector<T> v(n);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

constexpr uint32_t kUnwritten = 0x7FC0DEADu;   // (a NaN none of the kernels writes: an output left alone keeps it)

std::mt19937 rng(20261220);

std::vector<float> randn(size_t n) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

uint16_t bf16_of(float f) {   // round to nearest even (the values are finite)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

std::vector<uint16_t> bf16_matrix(int n_out, int n_in) {
    const std::vector<float> f = randn((size_t) n_out * n_in);
    std::vector<uint16_t> w(f.size());
    for (size_t i = 0; i < f.size(); ++i) w[i] = bf16_of(f[i] * 0.05f);
    return w;
}

/// E4M3FN codes (no NaN) and one scale byte a 32 values, as the loader's fp8_block makes them: S in [10, 127], bit 7 set where
/// the block holds an exponent-0 code (a zero or a denormal).  About half the blocks hold such codes (Mistral 5's matrices hold
/// exact zeros in most of theirs); a tenth of the scales come from the low end of the range
void fp8_matrix(int n_out, int n_in, std::vector<uint8_t>& W, std::vector<uint8_t>& S) {
    W.resize((size_t) n_out * n_in);
    S.resize((size_t) n_out * (n_in / 32));
    std::uniform_int_distribution<int> code(0, 255), pct(0, 99), s_hi(112, 127), s_lo(10, 30);
    for (size_t b = 0; b < S.size(); ++b) {
        const bool zeros = pct(rng) < 50;
        bool marked = false;
        for (int i = 0; i < 32; ++i) {
            uint8_t q;
            do q = (uint8_t) code(rng);
            while ((q & 0x7Fu) == 0x7Fu);
            if (zeros && pct(rng) < 25) q = (uint8_t) ((q & 0x80u) | (q & 7u));
            marked = marked || (q & 0x78u) == 0;
            W[b * 32 + (size_t) i] = q;
        }
        S[b] = (uint8_t) ((pct(rng) < 10 ? s_lo(rng) : s_hi(rng)) | (marked ? 0x80 : 0));
    }
}

std::vector<uint32_t> bits_of(const Dev<float>& d) {
    const std::vector<float> v = d.down();
    std::vector<uint32_t> b(v.size());
    std::memcpy(b.data(), v.data(), v.size() * 4);
    return b;
}

void clear(Dev<float>& d) { d.up(std::vector<float>(d.n, [] { float f; std::memcpy(&f, &kUnwritten, 4); return f; }())); }

void expect_same(const std::string& what, int n_in, int n_out, int T, const std::vector<uint32_t>& ref,
                 const std::vector<uint32_t>& got) {
    ++g_cases;
    size_t bad = 0, first = 0, unwritten = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] == kUnwritten) ++unwritten;
        if (ref[i] != got[i] && bad++ == 0) first = i;
    }
    if (bad || unwritten) {
        ++g_fail;
        std::fprintf(stderr, "FAIL %s, n_in %d n_out %d T %d: %zu of %zu outputs differ (the first at %zu), %zu unwritten\n",
                     what.c_str(), n_in, n_out, T, bad, ref.size(), first, unwritten);
    }
}

void expect_close(const std::string& what, int n_in, int n_out, int T, const std::vector<uint32_t>& ref_b,
                  const std::vector<uint32_t>& got_b, float tol) {
    ++g_cases;
    size_t bad = 0, first = 0, unwritten = 0;
    double ss = 0.0;
    for (size_t i = 0; i < ref_b.size(); ++i) {
        if (ref_b[i] == kUnwritten) continue;
        float r;
        std::memcpy(&r, &ref_b[i], 4);
        ss += (double) r * (double) r;
    }
    const float rms = (float) std::sqrt(ss / std::max<size_t>(1, ref_b.size()));
    float worst = 0.0f, w_ref = 0.0f, w_got = 0.0f;
    for (size_t i = 0; i < ref_b.size(); ++i) {
        if (ref_b[i] == kUnwritten || got_b[i] == kUnwritten) {
            ++unwritten;
            continue;
        }
        float r, g;
        std::memcpy(&r, &ref_b[i], 4);
        std::memcpy(&g, &got_b[i], 4);
        const float diff = std::fabs(r - g);
        const float lim = tol * (1.0f + rms + std::max(std::fabs(r), std::fabs(g)));
        if (!std::isfinite(g) || diff > lim) {
            if (bad++ == 0) first = i;
            if (diff > worst) {
                worst = diff;
                w_ref = r;
                w_got = g;
            }
        }
    }
    if (bad || unwritten) {
        ++g_fail;
        std::fprintf(stderr,
                     "FAIL %s, n_in %d n_out %d T %d: %zu of %zu outputs exceed tol %.1e (rms %.3g, first %zu, worst %.3e: ref %.6g got %.6g), %zu unwritten\n",
                     what.c_str(), n_in, n_out, T, bad, ref_b.size(), tol, rms, first, worst, w_ref, w_got, unwritten);
    }
}

struct Fp8 {
    int n_in, n_out;
    std::vector<uint8_t> w, s;
};

/// gemv_fp8_w with the inline decode and the per-shape kernels off, on and in both mixes: the same bits every time
void fp8_single(int n_in, int n_out) {
    Fp8 m{n_in, n_out, {}, {}};
    fp8_matrix(n_out, n_in, m.w, m.s);
    Dev<uint8_t> W(m.w), S(m.s);
    Dev<float> x(randn((size_t) 8 * n_in)), y((size_t) 8 * n_out);
    for (int T = 1; T <= 8; ++T) {
        auto run = [&](bool mi, bool pipe) {
            g::gemv_fp8_marked_inline_default(mi);
            g::gemv_fp8_pipe_default(pipe);
            clear(y);
            g::gemv_fp8_w(W.p, S.p, x.p, y.p, n_in, n_out, T, nullptr);
            std::vector<uint32_t> b = bits_of(y);
            b.resize((size_t) T * n_out);
            return b;
        };
        const std::vector<uint32_t> ref = run(false, false);
        expect_same("FP8 inline decode", n_in, n_out, T, ref, run(true, false));
        expect_same("FP8 per-shape kernels", n_in, n_out, T, ref, run(false, true));
        expect_same("FP8 inline decode + per-shape kernels", n_in, n_out, T, ref, run(true, true));
    }
    g::gemv_fp8_marked_inline_default(false);
    g::gemv_fp8_pipe_default(false);
}

/// gemv_fp8_heads: each group's rows those of its own gemv_fp8_w call (group h: W, S, x and y at its own offset), with the
/// per-shape kernel choice off and on
void fp8_heads(int n_in, int n_out, int H) {
    std::vector<uint8_t> w, sc;
    fp8_matrix(H * n_out, n_in, w, sc);
    Dev<uint8_t> W(w), S(sc);
    const size_t wh = (size_t) n_out * n_in, sh = (size_t) n_out * (n_in / 32);
    Dev<float> x(randn((size_t) H * 8 * n_in)), y((size_t) H * 8 * n_out);
    for (int T = 1; T <= 8; ++T) {
        std::vector<uint32_t> first;
        for (int pipe = 0; pipe < 2; ++pipe) {
            g::gemv_fp8_pipe_default(pipe == 1);
            clear(y);
            g::gemv_fp8_heads(W.p, S.p, x.p, y.p, n_in, n_out, T, H, nullptr);
            std::vector<uint32_t> heads = bits_of(y);
            heads.resize((size_t) H * T * n_out);
            clear(y);
            for (int h = 0; h < H; ++h)
                g::gemv_fp8_w(W.p + h * wh, S.p + h * sh, x.p + (size_t) h * T * n_in, y.p + (size_t) h * T * n_out, n_in, n_out,
                              T, nullptr);
            std::vector<uint32_t> calls = bits_of(y);
            calls.resize(heads.size());
            expect_same(std::string("FP8 heads (") + std::to_string(H) + ") against their calls" + (pipe ? ", per-shape kernels" : ""),
                        n_in, n_out, T, calls, heads);
            if (pipe == 0) first = heads;
            else expect_same("FP8 heads, per-shape kernels against without", n_in, n_out, T, first, heads);
        }
    }
    g::gemv_fp8_pipe_default(false);
}

/// gemv_bf16_w's kernel for rows past the preload kernels' widths (gemv_bf16_w_wide_default, Mistral 5 Flash) against the kernel
/// such rows take without it: the same bits
void bf16_wide(int n_in, int n_out) {
    Dev<uint16_t> W(bf16_matrix(n_out, n_in));
    Dev<float> x(randn((size_t) 8 * n_in)), y((size_t) 8 * n_out);
    for (int T = 1; T <= 8; ++T) {
        auto run = [&](bool wide) {
            g::gemv_bf16_w_wide_default(wide);
            clear(y);
            g::gemv_bf16_w(W.p, x.p, y.p, n_in, n_out, T, nullptr);
            std::vector<uint32_t> b = bits_of(y);
            b.resize((size_t) T * n_out);
            return b;
        };
        expect_same("BF16 wide rows a warp each", n_in, n_out, T, run(false), run(true));
    }
    g::gemv_bf16_w_wide_default(false);
}

/// gemv_bf16_w (the preload kernels on, as the engines that use these paths set) with short rows one warp a row: the same bits
void bf16_single(int n_in, int n_out) {
    Dev<uint16_t> W(bf16_matrix(n_out, n_in));
    Dev<float> x(randn((size_t) 8 * n_in)), y((size_t) 8 * n_out);
    for (int T = 1; T <= 8; ++T) {
        auto run = [&](bool warp_short) {
            g::gemv_bf16_warp_short_default(warp_short);
            clear(y);
            g::gemv_bf16_w(W.p, x.p, y.p, n_in, n_out, T, nullptr);
            std::vector<uint32_t> b = bits_of(y);
            b.resize((size_t) T * n_out);
            return b;
        };
        expect_same("BF16 short rows a warp each", n_in, n_out, T, run(false), run(true));
    }
    g::gemv_bf16_warp_short_default(false);
}

/// several matrices of one input: one multi launch against one call a matrix.  The first `strided` segments write into one
/// [T, C] buffer at their offsets (C their outputs' sum plus 3 floats nobody writes), the rest into buffers of their own
void multi(bool fp8, int n_in, const std::vector<int>& outs, int strided, bool exact = true) {
    const int n = (int) outs.size();
    std::vector<std::vector<uint16_t>> wb(n);
    std::vector<Fp8> wf(n);
    std::vector<Dev<uint8_t>*> dw(n), ds(n);
    for (int k = 0; k < n; ++k) {
        if (fp8) {
            fp8_matrix(outs[k], n_in, wf[k].w, wf[k].s);
            dw[k] = new Dev<uint8_t>(wf[k].w);
            ds[k] = new Dev<uint8_t>(wf[k].s);
        } else {
            wb[k] = bf16_matrix(outs[k], n_in);
            dw[k] = new Dev<uint8_t>(wb[k].size() * 2);
            CK(cudaMemcpy(dw[k]->p, wb[k].data(), wb[k].size() * 2, cudaMemcpyHostToDevice));
            ds[k] = nullptr;
        }
    }
    int C = 3, off[g::kMultiMax] = {};
    for (int k = 0; k < strided; ++k) {
        off[k] = C - 3;
        C += outs[k];
    }
    Dev<float> x(randn((size_t) 8 * n_in)), wide((size_t) 8 * C);
    std::vector<Dev<float>*> own(n), ref(n);
    for (int k = 0; k < n; ++k) {
        own[k] = new Dev<float>((size_t) 8 * outs[k]);
        ref[k] = new Dev<float>((size_t) 8 * outs[k]);
    }
    const std::string what = std::string(fp8 ? "FP8" : "BF16") + " multi (" + std::to_string(n) + " matrices)";
    for (int T = 1; T <= 8; ++T) {
        for (int k = 0; k < n; ++k) {
            clear(*ref[k]);
            if (fp8) g::gemv_fp8_w(dw[k]->p, ds[k]->p, x.p, ref[k]->p, n_in, outs[k], T, nullptr);
            else g::gemv_bf16_w(reinterpret_cast<const uint16_t*>(dw[k]->p), x.p, ref[k]->p, n_in, outs[k], T, nullptr);
            clear(*own[k]);
        }
        clear(wide);
        g::MultiSeg sg[g::kMultiMax];
        for (int k = 0; k < n; ++k) {
            sg[k].W = dw[k]->p;
            sg[k].S = fp8 ? ds[k]->p : nullptr;
            sg[k].n_out = outs[k];
            sg[k].y = k < strided ? wide.p + off[k] : own[k]->p;
            sg[k].ldy = k < strided ? C : 0;
        }
        const bool ran = fp8 ? g::gemv_fp8_multi(sg, n, x.p, n_in, T, nullptr) : g::gemv_bf16_multi(sg, n, x.p, n_in, T, nullptr);
        if (!ran) continue;   // (not this path's case: the calls run - nothing to compare)
        ++g_multi_ran;
        const std::vector<uint32_t> wb_bits = bits_of(wide);
        std::vector<char> seen((size_t) 8 * C, 0);
        for (int k = 0; k < n; ++k) {
            std::vector<uint32_t> r = bits_of(*ref[k]), gk;
            r.resize((size_t) T * outs[k]);
            if (k < strided) {
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < outs[k]; ++i) {
                        gk.push_back(wb_bits[(size_t) t * C + off[k] + i]);
                        seen[(size_t) t * C + off[k] + i] = 1;
                    }
            } else {
                gk = bits_of(*own[k]);
                gk.resize((size_t) T * outs[k]);
            }
            if (exact) expect_same(what + ", matrix " + std::to_string(k), n_in, outs[k], T, r, gk);
            else expect_close(what + ", matrix " + std::to_string(k), n_in, outs[k], T, r, gk, 1e-5f);
        }
        size_t stray = 0;   // the wide buffer past the segments' rows (the padding, later tokens): untouched
        for (size_t i = 0; i < wb_bits.size(); ++i)
            if (!seen[i] && wb_bits[i] != kUnwritten) ++stray;
        ++g_cases;
        if (stray) {
            ++g_fail;
            std::fprintf(stderr, "FAIL %s, n_in %d T %d: %zu floats written outside the segments' rows\n", what.c_str(), n_in,
                         T, stray);
        }
    }
    for (int k = 0; k < n; ++k) {
        delete dw[k];
        delete ds[k];
        delete own[k];
        delete ref[k];
    }
}

/// Mixed BF16 + FP8 segments in one gemv_mixed_multi launch vs separate gemv_fp8_w / gemv_bf16_w calls.
void mixed_multi(int n_in, const std::vector<int>& outs, const std::vector<bool>& is_fp8, int strided, bool exact) {
    const int n = (int) outs.size();
    std::vector<std::vector<uint16_t>> wb(n);
    std::vector<Fp8> wf(n);
    std::vector<Dev<uint8_t>*> dw(n), ds(n);
    for (int k = 0; k < n; ++k) {
        if (is_fp8[k]) {
            fp8_matrix(outs[k], n_in, wf[k].w, wf[k].s);
            dw[k] = new Dev<uint8_t>(wf[k].w);
            ds[k] = new Dev<uint8_t>(wf[k].s);
        } else {
            wb[k] = bf16_matrix(outs[k], n_in);
            dw[k] = new Dev<uint8_t>(wb[k].size() * 2);
            CK(cudaMemcpy(dw[k]->p, wb[k].data(), wb[k].size() * 2, cudaMemcpyHostToDevice));
            ds[k] = nullptr;
        }
    }
    int C = 3, off[g::kMultiMax] = {};
    for (int k = 0; k < strided; ++k) {
        off[k] = C - 3;
        C += outs[k];
    }
    Dev<float> x(randn((size_t) 8 * n_in)), wide((size_t) 8 * C);
    std::vector<Dev<float>*> own(n), ref(n);
    for (int k = 0; k < n; ++k) {
        own[k] = new Dev<float>((size_t) 8 * outs[k]);
        ref[k] = new Dev<float>((size_t) 8 * outs[k]);
    }
    const std::string what = "Mixed BF16+FP8 multi (" + std::to_string(n) + " matrices)";
    for (int T = 1; T <= 8; ++T) {
        for (int k = 0; k < n; ++k) {
            clear(*ref[k]);
            if (is_fp8[k]) g::gemv_fp8_w(dw[k]->p, ds[k]->p, x.p, ref[k]->p, n_in, outs[k], T, nullptr);
            else g::gemv_bf16_w(reinterpret_cast<const uint16_t*>(dw[k]->p), x.p, ref[k]->p, n_in, outs[k], T, nullptr);
            clear(*own[k]);
        }
        clear(wide);
        g::MultiSeg sg[g::kMultiMax];
        for (int k = 0; k < n; ++k) {
            sg[k].W = dw[k]->p;
            sg[k].S = is_fp8[k] ? ds[k]->p : nullptr;
            sg[k].n_out = outs[k];
            sg[k].y = k < strided ? wide.p + off[k] : own[k]->p;
            sg[k].ldy = k < strided ? C : 0;
        }
        const bool ran = g::gemv_mixed_multi(sg, n, x.p, n_in, T, nullptr);
        if (!ran) {
            ++g_fail;
            std::fprintf(stderr, "FAIL %s, n_in %d T %d: gemv_mixed_multi returned false unexpectedly\n", what.c_str(), n_in, T);
            continue;
        }
        ++g_multi_ran;
        const std::vector<uint32_t> wb_bits = bits_of(wide);
        std::vector<char> seen((size_t) 8 * C, 0);
        for (int k = 0; k < n; ++k) {
            std::vector<uint32_t> r = bits_of(*ref[k]), gk;
            r.resize((size_t) T * outs[k]);
            if (k < strided) {
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < outs[k]; ++i) {
                        gk.push_back(wb_bits[(size_t) t * C + off[k] + i]);
                        seen[(size_t) t * C + off[k] + i] = 1;
                    }
            } else {
                gk = bits_of(*own[k]);
                gk.resize((size_t) T * outs[k]);
            }
            if (exact) expect_same(what + ", matrix " + std::to_string(k), n_in, outs[k], T, r, gk);
            else expect_close(what + ", matrix " + std::to_string(k), n_in, outs[k], T, r, gk, 1e-5f);
        }
        size_t stray = 0;
        for (size_t i = 0; i < wb_bits.size(); ++i)
            if (!seen[i] && wb_bits[i] != kUnwritten) ++stray;
        ++g_cases;
        if (stray) {
            ++g_fail;
            std::fprintf(stderr, "FAIL %s, n_in %d T %d: %zu floats written outside the segments' rows\n", what.c_str(), n_in,
                         T, stray);
        }
    }
    for (int k = 0; k < n; ++k) {
        delete dw[k];
        delete ds[k];
        delete own[k];
        delete ref[k];
    }
}
}  // namespace

int main() {
    // (each would override a default set below; STRATA_X_FP8_MMA stays: two of the registrations set it)
    for (const char* e : {"STRATA_X_FP8_INLINE", "STRATA_X_BF16_WARP_SHORT", "STRATA_X_FP8_PIPE", "STRATA_X_MULTI",
                          "STRATA_DSV41_PRELOAD", "STRATA_DSV41_SPEC_OPT", "STRATA_SSD_SPEC_OPT", "STRATA_X_PAIR",
                          "STRATA_X_FP8_WARP", "STRATA_X_FP8_WARP_R", "STRATA_DSV41_FP8_ROWS", "STRATA_SSD_FP8_MMA",
                          "STRATA_DSV41_FP8_MMA"}) {
#ifdef _WIN32
        _putenv_s(e, "");
#else
        unsetenv(e);
#endif
    }
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) {
        std::puts("gemv_paths_parity: no GPU - skipped");
        return 77;
    }
    const char* mma = std::getenv("STRATA_X_FP8_MMA");
    const bool mma4 = mma && std::string(mma) == "4";
    g::gemv_bf16_w_preload_default(true);   // (the multi path and the short rows stand for the preload kernels)

    if (!mma4) {
        // FP8: Mistral 5's projections (3,072 wide, rows up to 4,096), DeepSeek-V4.1's shape classes, odd heights
        const int fp8_shapes[][2] = {{3072, 4096}, {3072, 4104}, {3072, 1024}, {3072, 32}, {3072, 9}, {3072, 1}, {768, 4096},
                                     {2048, 3072}, {4096, 4096}, {4096, 1536}, {8192, 1024}, {2048, 16384},
                                     {6144, 25600}, {8192, 5120}};   // (the last two: the pipe kernels' inputs-ahead-off and 2-warp R 4 classes)
        for (const auto& sh : fp8_shapes) fp8_single(sh[0], sh[1]);
        fp8_heads(4096, 1024, 8);   // (H > 1 with more than 1,536 rows in all)
        fp8_heads(512, 128, 4);     // (and with fewer)
        // BF16: rows of 256 .. 2,048 values (the short rows) and 3,072 (not short: both runs the preload kernels)
        const int bf16_shapes[][2] = {{256, 4096}, {768, 3072}, {768, 9}, {1024, 512}, {1536, 3072}, {2048, 4096}, {2048, 1},
                                      {3072, 1024}};
        for (const auto& sh : bf16_shapes) bf16_single(sh[0], sh[1]);
        const int wide_shapes[][2] = {{5632, 512}, {5632, 40}, {5632, 120}, {5632, 1024}, {5632, 1}, {8192, 1024}};
        for (const auto& sh : wide_shapes) bf16_wide(sh[0], sh[1]);
        // the multi launches, with each matrix's own kernel choices as an engine sets them
        for (int ws = 0; ws < 2; ++ws) {
            g::gemv_bf16_warp_short_default(ws == 1);
            multi(false, 3072, {4096, 1024, 1024, 32, 32, 32}, 3);   // (Mistral 5's GDP projections: q, k, v into one row)
            multi(false, 3072, {512, 768}, 0);                         // (its router and latent down-projection)
            multi(false, 2048, {256, 256, 256}, 3);
            multi(false, 768, {3072, 3072}, 0);
            multi(false, 3072, {9, 4104}, 1);
            multi(false, 5632, {40, 120}, 0);                          // (Mistral 5 Flash GDP decay + beta)
            multi(false, 5632, {128, 8}, 0);                           // (Mistral 5 Flash indexer k + weights)
        }
        g::gemv_bf16_warp_short_default(false);
    }
    g::gemv_fp8_marked_inline_default(true);   // (the FP8 multi launch stands for the inline decode's kernels)
    for (int pipe = 0; pipe < (mma4 ? 1 : 2); ++pipe) {
        g::gemv_fp8_pipe_default(pipe == 1);
        multi(true, 3072, {4096, 1024, 1024, 32, 32, 32}, 3, !mma4);
        multi(true, 3072, {512, 768}, 0, !mma4);
        multi(true, 2048, {256, 256, 256}, 3, !mma4);
        multi(true, 768, {3072, 3072}, 0, !mma4);
        multi(true, 3072, {9, 4104}, 1, !mma4);
        multi(true, 5632, {512, 1536, 768, 256}, 3, !mma4);               // (Mistral 5 Flash GDP FP8 q/k/v/gate)
        multi(true, 5632, {2048, 256, 256}, 0, !mma4);                    // (Mistral 5 Flash MQA 3-way FP8 >=1024 + <1024)
        if (mma4) {
            multi(true, 5632, {2560, 2560, 512}, 2, false);               // (fw16 big >= 4096 rows)
            multi(true, 1280, {2048, 512, 256}, 2, false);                // (hw16 r2 >= 2048 rows)
            multi(true, 1280, {512, 256}, 0, false);                      // (hw16 r1 < 2048 rows)
        }
        // Mixed BF16 + FP8 multi launches (Mistral 5 Flash Shortcut MoE, 6-way GDP, MQA KV-only, narrow n_in)
        mixed_multi(5632, {512, 1536}, {false, true}, 0, !mma4);
        mixed_multi(5632, {1024, 1536, 1024, 512, 40, 120}, {true, true, true, true, false, false}, 3, !mma4);
        mixed_multi(5632, {256, 256, 128}, {true, true, false}, 0, !mma4);
        mixed_multi(1536, {512, 256}, {false, true}, 0, !mma4);
    }
    g::gemv_fp8_marked_inline_default(false);
    g::gemv_fp8_pipe_default(false);

    std::printf("gemv_paths_parity (STRATA_X_FP8_MMA %s): %d cases, %d multi launches compared, %d failed\n",
                mma && *mma ? mma : "unset", g_cases, g_multi_ran, g_fail);
    if (g_multi_ran == 0) {
        std::fprintf(stderr, "FAIL: no multi launch ran - the test compared none of them\n");
        return 1;
    }
    return g_fail ? 1 : 0;
}
