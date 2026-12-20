// src/x/mistral5_kernels_parity.cpp - GPU vs FP32 CPU reference parity tests for Mistral 5 CUDA kernels.
#include "strata/x/mistral5_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace sx = strata::x;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));                        \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float sig(float x) { return x >= 0.0f ? (1.0f / (1.0f + std::exp(-x))) : (std::exp(x) / (1.0f + std::exp(x))); }
float silu(float x) { return x * sig(x); }
float sp(float x) { return x <= 20.0f ? std::log1p(std::exp(x)) : x; }

template <class T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) std::exit(2);
    return p;
}

struct Q81BlockHost {
    uint16_t d, s;
    int8_t qs[32];
};

int test_wide_residual(std::mt19937& rng) {
    const int T = 4, n = 3072, S = 3;
    const float eps = 1e-5f, mf = 0.1f;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t) T * n), rl(S), wl(S), retl(S), nw(n), upd((size_t) T * n);
    for (auto& v : x) v = nd(rng);
    for (auto& v : rl) v = nd(rng);
    for (auto& v : wl) v = nd(rng);
    for (auto& v : retl) v = nd(rng);
    for (auto& v : nw) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : upd) v = nd(rng);

    std::vector<float> ref_st((size_t) T * S * n), ref_out((size_t) T * n);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < S; ++s)
            for (int i = 0; i < n; ++i) ref_st[((size_t) t * S + s) * n + i] = x[(size_t) t * n + i];
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            float m = 0.0f;
            for (int s = 0; s < S; ++s) m += sig(rl[s]) * ref_st[((size_t) t * S + s) * n + i];
            ref_out[(size_t) t * n + i] = m;
            ss += (double) m * m;
        }
        const float inv = 1.0f / std::sqrt((float) (ss / n) + eps);
        for (int i = 0; i < n; ++i) ref_out[(size_t) t * n + i] *= inv * nw[i];
    }
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < S; ++s) {
            const float w = 2.0f * sig(wl[s]);
            const float r = 1.0f - mf * sig(-retl[s]);
            for (int i = 0; i < n; ++i)
                ref_st[((size_t) t * S + s) * n + i] = r * ref_st[((size_t) t * S + s) * n + i] + w * upd[(size_t) t * n + i];
        }

    float *dx = dalloc<float>(x.size()), *dst = dalloc<float>(ref_st.size()), *drl = dalloc<float>(S),
          *dwl = dalloc<float>(S), *dret = dalloc<float>(S), *dnw = dalloc<float>(n),
          *dout = dalloc<float>(ref_out.size()), *dupd = dalloc<float>(upd.size());
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drl, rl.data(), S * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwl, wl.data(), S * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dret, retl.data(), S * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dnw, nw.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dupd, upd.data(), upd.size() * 4, cudaMemcpyHostToDevice);

    sx::m5_wide_init(dx, dst, T, n, S, nullptr);
    sx::m5_wide_read_rms(dst, drl, dnw, dout, T, n, S, eps, nullptr);
    sx::m5_wide_write(dst, dupd, nullptr, dwl, dret, mf, T, n, S, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_out(ref_out.size()), got_st(ref_st.size());
    cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_st.data(), dst, got_st.size() * 4, cudaMemcpyDeviceToHost);
    const float e1 = max_abs(got_out, ref_out), e2 = max_abs(got_st, ref_st);
    cudaFree(dx); cudaFree(dst); cudaFree(drl); cudaFree(dwl); cudaFree(dret); cudaFree(dnw); cudaFree(dout); cudaFree(dupd);
    std::printf("wide_residual: read_rms max_abs=%.2e  write max_abs=%.2e  %s\n", e1, e2, (e1 < 1e-5f && e2 < 1e-5f) ? "PASS" : "FAIL");
    return (e1 < 1e-5f && e2 < 1e-5f) ? 0 : 1;
}

int test_gdp(std::mt19937& rng) {
    const int T = 4, H = 6, Dk = 128, Dv = 64, n_hh = 3, Kc = 4;
    const int q_dim = H * Dk, k_dim = H * n_hh * Dk, v_dim = H * n_hh * Dv, C = q_dim + k_dim + v_dim;
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<float> mixed((size_t) T * C), cw((size_t) C * Kc), dec((size_t) T * H), beta((size_t) T * H * n_hh),
                       alog(H), dtb(H), gate((size_t) T * H * Dv), onw((size_t) H * Dv);
    for (auto& v : mixed) v = nd(rng);
    for (auto& v : cw) v = nd(rng);
    for (auto& v : dec) v = nd(rng);
    for (auto& v : beta) v = nd(rng);
    for (auto& v : alog) v = nd(rng);
    for (auto& v : dtb) v = nd(rng);
    for (auto& v : gate) v = nd(rng);
    for (auto& v : onw) v = 1.0f + 0.1f * nd(rng);

    std::vector<float> cs((size_t) C * (Kc - 1), 0.0f), conv_out((size_t) T * C);
    std::vector<float> ref_cs_t1;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < Kc - 1; ++j) acc += cw[(size_t) c * Kc + j] * cs[(size_t) c * (Kc - 1) + j];
            acc += cw[(size_t) c * Kc + (Kc - 1)] * mixed[(size_t) t * C + c];
            conv_out[(size_t) t * C + c] = silu(acc);
            for (int j = 0; j < Kc - 2; ++j) cs[(size_t) c * (Kc - 1) + j] = cs[(size_t) c * (Kc - 1) + j + 1];
            cs[(size_t) c * (Kc - 1) + Kc - 2] = mixed[(size_t) t * C + c];
        }
        if (t == 1) ref_cs_t1 = cs;
    }
    std::vector<float> S((size_t) H * Dv * Dk, 0.0f), ref_o((size_t) T * H * Dv), ref_y((size_t) T * H * Dv);
    std::vector<float> ref_S_t1;
    const float q_scale = 1.0f / std::sqrt((float) Dk);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const float g = -std::exp(alog[h]) * sp(dec[(size_t) t * H + h] + dtb[h]);
            const float eg = std::exp(g);
            for (int i = 0; i < Dv * Dk; ++i) S[(size_t) h * Dv * Dk + i] *= eg;
            for (int hh = 0; hh < n_hh; ++hh) {
                const float* kp = conv_out.data() + (size_t) t * C + q_dim + ((size_t) h * n_hh + hh) * Dk;
                const float* vp = conv_out.data() + (size_t) t * C + q_dim + k_dim + ((size_t) h * n_hh + hh) * Dv;
                double ss = 0.0;
                for (int k = 0; k < Dk; ++k) ss += (double) kp[k] * kp[k];
                const float inv = 1.0f / std::sqrt((float) ss + 1e-6f);
                const float bt = sig(beta[((size_t) t * H + h) * n_hh + hh]);
                for (int v = 0; v < Dv; ++v) {
                    float pred = 0.0f;
                    for (int k = 0; k < Dk; ++k) pred += S[((size_t) h * Dv + v) * Dk + k] * (kp[k] * inv);
                    const float del = bt * (vp[v] - pred);
                    for (int k = 0; k < Dk; ++k) S[((size_t) h * Dv + v) * Dk + k] += del * (kp[k] * inv);
                }
            }
            const float* qp = conv_out.data() + (size_t) t * C + (size_t) h * Dk;
            double ss = 0.0;
            for (int k = 0; k < Dk; ++k) ss += (double) qp[k] * qp[k];
            const float inv = q_scale / std::sqrt((float) ss + 1e-6f);
            for (int v = 0; v < Dv; ++v) {
                float o = 0.0f;
                for (int k = 0; k < Dk; ++k) o += S[((size_t) h * Dv + v) * Dk + k] * (qp[k] * inv);
                ref_o[((size_t) t * H + h) * Dv + v] = o;
            }
            double gss = 0.0;
            for (int v = 0; v < Dv; ++v) {
                const size_t idx = ((size_t) t * H + h) * Dv + v;
                const float u = ref_o[idx] * silu(gate[idx]);
                ref_y[idx] = u;
                gss += (double) u * u;
            }
            const float ginv = 1.0f / std::sqrt((float) (gss / Dv) + 1e-5f);
            for (int v = 0; v < Dv; ++v) {
                const size_t idx = ((size_t) t * H + h) * Dv + v;
                ref_y[idx] = ref_y[idx] * ginv * onw[(size_t) h * Dv + v];
            }
        }
        if (t == 1) ref_S_t1 = S;
    }

    float *dm = dalloc<float>(mixed.size()), *dcw = dalloc<float>(cw.size()),
          *dcs = dalloc<float>(cs.size()), *dcs_snap = dalloc<float>((size_t) T * cs.size()),
          *dco = dalloc<float>(conv_out.size()),
          *ddec = dalloc<float>(dec.size()), *dbet = dalloc<float>(beta.size()),
          *dal = dalloc<float>(H), *ddtb = dalloc<float>(H), *dS = dalloc<float>(S.size()),
          *dS_snap = dalloc<float>((size_t) T * S.size()),
          *do_ = dalloc<float>(ref_o.size()), *dg = dalloc<float>(gate.size()),
          *donw = dalloc<float>(onw.size());
    cudaMemset(dcs, 0, cs.size() * 4);
    cudaMemset(dS, 0, S.size() * 4);
    cudaMemcpy(dm, mixed.data(), mixed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dcw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, dec.data(), dec.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dal, alog.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddtb, dtb.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(donw, onw.data(), onw.size() * 4, cudaMemcpyHostToDevice);

    sx::m5_gdp_conv_silu(dm, dcw, dcs, dcs_snap, dco, C, Kc, T, true, nullptr);
    sx::m5_gdp_recur(dco, ddec, dbet, dal, ddtb, dS, dS_snap, do_, H, Dk, Dv, n_hh, 0.0f, T, true, nullptr);
    // Test in-place gated RMSNorm (o == out)
    sx::m5_gdp_gated_rmsnorm(do_, dg, donw, do_, T, H, Dv, 1e-5f, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_y(ref_y.size()), got_S(S.size()), got_S1(S.size()), got_cs1(cs.size());
    cudaMemcpy(got_y.data(), do_, got_y.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_S.data(), dS, got_S.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_S1.data(), dS_snap + S.size(), got_S1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_cs1.data(), dcs_snap + cs.size(), got_cs1.size() * 4, cudaMemcpyDeviceToHost);
    const float ey = max_abs(got_y, ref_y), es = max_abs(got_S, S);
    const float es1 = max_abs(got_S1, ref_S_t1), ecs1 = max_abs(got_cs1, ref_cs_t1);
    cudaFree(dm); cudaFree(dcw); cudaFree(dcs); cudaFree(dcs_snap); cudaFree(dco); cudaFree(ddec); cudaFree(dbet);
    cudaFree(dal); cudaFree(ddtb); cudaFree(dS); cudaFree(dS_snap); cudaFree(do_); cudaFree(dg); cudaFree(donw);
    const bool ok = ey < 1e-4f && es < 1e-4f && es1 < 1e-4f && ecs1 < 1e-5f;
    std::printf("gdp (conv+recur+in-place gated_rmsnorm+snaps): out=%.2e state=%.2e snap_S=%.2e snap_conv=%.2e %s\n",
                ey, es, es1, ecs1, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_layernorm(std::mt19937& rng) {
    int bad = 0;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int D : {128, 3072}) {
        const int T = 8;
        const float eps = 1e-6f;
        std::vector<float> x((size_t) T * D), w(D), b(D), ref((size_t) T * D);
        for (auto& v : x) v = nd(rng);
        for (auto& v : w) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : b) v = 0.1f * nd(rng);
        for (int t = 0; t < T; ++t) {
            double sm = 0.0;
            for (int i = 0; i < D; ++i) sm += x[(size_t) t * D + i];
            const float mean = (float) (sm / D);
            double sv = 0.0;
            for (int i = 0; i < D; ++i) {
                const float d = x[(size_t) t * D + i] - mean;
                sv += (double) d * d;
            }
            const float rstd = 1.0f / std::sqrt((float) (sv / D) + eps);
            for (int i = 0; i < D; ++i) ref[(size_t) t * D + i] = (x[(size_t) t * D + i] - mean) * rstd * w[i] + b[i];
        }
        float *dx = dalloc<float>(x.size()), *dw = dalloc<float>(D), *db = dalloc<float>(D);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, b.data(), D * 4, cudaMemcpyHostToDevice);
        // Test in-place (x == out), which exercises both the WAR barrier fix and alias safety
        sx::m5_layernorm(dx, dw, db, dx, T, D, eps, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got(ref.size());
        cudaMemcpy(got.data(), dx, got.size() * 4, cudaMemcpyDeviceToHost);
        const float err = max_abs(got, ref);
        cudaFree(dx); cudaFree(dw); cudaFree(db);
        std::printf("m5_layernorm (D=%d in-place): max_abs=%.2e %s\n", D, err, err < 1e-5f ? "PASS" : "FAIL");
        if (err >= 1e-5f) ++bad;
    }
    return bad;
}

int test_clamped_relu2_q8(std::mt19937& rng) {
    const int pairs = 4, nf = 512;
    const float clamp = 16.0f;
    std::normal_distribution<float> nd(0.0f, 8.0f);
    std::vector<float> in((size_t) pairs * nf);
    for (auto& v : in) v = nd(rng);
    std::vector<int32_t> hslot = {0, -1, 2, 5};
    float* din = dalloc<float>(in.size());
    int32_t* dh = dalloc<int32_t>(pairs);
    Q81BlockHost* dq = dalloc<Q81BlockHost>((size_t) pairs * (nf / 32));
    cudaMemset(dq, 0x5A, (size_t) pairs * (nf / 32) * sizeof(Q81BlockHost));
    cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dh, hslot.data(), pairs * 4, cudaMemcpyHostToDevice);
    sx::m5_clamped_relu2_quant_masked(din, dq, dh, pairs, nf, clamp, nullptr);
    cudaDeviceSynchronize();
    std::vector<Q81BlockHost> got((size_t) pairs * (nf / 32));
    cudaMemcpy(got.data(), dq, got.size() * sizeof(Q81BlockHost), cudaMemcpyDeviceToHost);
    cudaFree(din); cudaFree(dh); cudaFree(dq);

    int bad = 0;
    for (int p = 0; p < pairs; ++p) {
        if (hslot[p] < 0) {
            // Masked-out pair must remain untouched (0x5A sentinel)
            if (got[(size_t) p * (nf / 32)].qs[0] != 0x5A) ++bad;
            continue;
        }
        for (int b = 0; b < nf / 32; ++b) {
            float vals[32], amax = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float c = clamp * std::tanh(in[(size_t) p * nf + b * 32 + i] / clamp);
                const float r = c > 0.0f ? c : 0.0f;
                vals[i] = r * r;
                amax = std::max(amax, std::fabs(vals[i]));
                sum += vals[i];
            }
            const float d = amax / 127.0f;
            const Q81BlockHost& blk = got[(size_t) p * (nf / 32) + b];
            const float gd = __half2float(__ushort_as_half(blk.d));
            const float gs = __half2float(__ushort_as_half(blk.s));
            if (std::fabs(gd - d) > 1e-2f * std::max(1.0f, d) || std::fabs(gs - sum) > 2e-2f * std::max(1.0f, sum)) ++bad;
            for (int i = 0; i < 32; ++i) {
                const int rq = amax == 0.0f ? 0 : std::clamp((int) std::round(vals[i] / d), -127, 127);
                if (std::abs((int) blk.qs[i] - rq) > 1) ++bad;
            }
        }
    }
    std::printf("m5_clamped_relu2_quant_masked: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

int test_sparse_mqa_and_indexer(std::mt19937& rng) {
    // Exercise both vis > topk (radix selection) and split-K attention merge in FP16 and FP8 modes
    const int max_ctx = 96, topk = 32, T = 4, H = 16, hd = 256, IH = 4, ID = 128, pos0 = 80;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> k_all((size_t) max_ctx * hd), v_all((size_t) max_ctx * hd), ik_all((size_t) max_ctx * ID);
    std::vector<float> q((size_t) T * H * hd), iq((size_t) T * IH * ID), iw((size_t) T * IH);
    for (auto& x : k_all) x = nd(rng);
    for (auto& x : v_all) x = nd(rng);
    for (auto& x : ik_all) x = nd(rng);
    for (auto& x : q) x = nd(rng);
    for (auto& x : iq) x = nd(rng);
    for (auto& x : iw) x = 0.5f + 0.2f * nd(rng);

    int bad = 0;
    for (bool fp8 : {false, true}) {
        float *dk = dalloc<float>(k_all.size()), *dv = dalloc<float>(v_all.size()), *dik = dalloc<float>(ik_all.size());
        float *dq = dalloc<float>(q.size()), *diq = dalloc<float>(iq.size()), *diw = dalloc<float>(iw.size());
        float *dscores = dalloc<float>((size_t) T * max_ctx), *dout = dalloc<float>((size_t) T * H * hd);
        float *dpart = dalloc<float>((size_t) T * H * 4 * (hd + 2));
        int32_t *dsel = dalloc<int32_t>((size_t) T * topk), *dcnt = dalloc<int32_t>(T);
        void *dkc = dalloc<uint16_t>((size_t) max_ctx * hd), *dvc = dalloc<uint16_t>((size_t) max_ctx * hd);
        void *dikc = dalloc<uint16_t>((size_t) max_ctx * ID);
        float *dks = dalloc<float>((size_t) max_ctx * 2), *dvs = dalloc<float>((size_t) max_ctx * 2), *diks = dalloc<float>(max_ctx);

        cudaMemcpy(dk, k_all.data(), k_all.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v_all.data(), v_all.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dik, ik_all.data(), ik_all.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(diq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(diw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice);

        sx::m5_mqa_kv_store(dk, dv, dkc, dvc, dks, dvs, pos0 + T, hd, 0, nullptr, fp8, nullptr);
        sx::m5_idx_k_store(dik, dikc, diks, pos0 + T, ID, 0, nullptr, fp8, nullptr);
        sx::m5_idx_q_prep(diq, diw, diq, diw, T, IH, ID, fp8, nullptr);
        sx::m5_idx_scores_topk(diq, diw, dikc, diks, dscores, dsel, dcnt, T, IH, ID, topk, max_ctx, pos0, nullptr, fp8, nullptr);
        sx::m5_sparse_mqa_attn(dq, dkc, dvc, dks, dvs, dsel, dcnt, dout, dpart, 4, T, H, hd, topk, 1.0f / 16.0f, fp8, nullptr);
        cudaDeviceSynchronize();

        std::vector<int32_t> gcnt(T), gsel((size_t) T * topk);
        std::vector<float> got(q.size()), gout1(q.size());
        cudaMemcpy(gcnt.data(), dcnt, T * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gsel.data(), dsel, gsel.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
        // Compare splits=4 vs splits=1 (must agree within fp32 rounding)
        sx::m5_sparse_mqa_attn(dq, dkc, dvc, dks, dvs, dsel, dcnt, dout, nullptr, 1, T, H, hd, topk, 1.0f / 16.0f, fp8, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(gout1.data(), dout, gout1.size() * 4, cudaMemcpyDeviceToHost);

        for (int t = 0; t < T; ++t) {
            if (gcnt[t] != topk) ++bad;
            std::vector<uint8_t> seen((size_t) (pos0 + t + 1), 0);
            for (int j = 0; j < topk; ++j) {
                const int p = gsel[(size_t) t * topk + j];
                if (p < 0 || p > pos0 + t || seen[(size_t) p]) ++bad;
                else seen[(size_t) p] = 1;
            }
        }
        const float ed = max_abs(got, gout1);
        if (ed >= 1e-5f || !std::isfinite(got[0])) ++bad;
        std::printf("sparse_mqa_and_indexer (fp8=%d, vis=%d > topk=%d, splits 4 vs 1): max_abs=%.2e %s\n",
                    fp8 ? 1 : 0, pos0 + T, topk, ed, bad ? "FAIL" : "PASS");
        cudaFree(dk); cudaFree(dv); cudaFree(dik); cudaFree(dq); cudaFree(diq); cudaFree(diw);
        cudaFree(dscores); cudaFree(dout); cudaFree(dpart); cudaFree(dsel); cudaFree(dcnt);
        cudaFree(dkc); cudaFree(dvc); cudaFree(dikc); cudaFree(dks); cudaFree(dvs); cudaFree(diks);
    }
    return bad ? 1 : 0;
}

int test_route(std::mt19937& rng) {
    const int T = 4, E = 512, k = 10;
    const float scale = 3.16f;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> logits((size_t) T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);

    int bad = 0;
    for (bool on_logits : {false, true}) {
        float *dl = dalloc<float>(logits.size()), *db = dalloc<float>(E), *dw = dalloc<float>((size_t) T * k);
        int32_t* di = dalloc<int32_t>((size_t) T * k);
        cudaMemcpy(dl, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);
        sx::m5_route(dl, db, nullptr, di, dw, E, k, T, scale, on_logits, nullptr);
        cudaDeviceSynchronize();
        std::vector<int32_t> gi((size_t) T * k);
        std::vector<float> gw((size_t) T * k);
        cudaMemcpy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gw.data(), dw, gw.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
        for (int t = 0; t < T; ++t) {
            std::vector<int> ord(E);
            for (int e = 0; e < E; ++e) ord[e] = e;
            auto key = [&](int e) {
                const float lg = logits[(size_t) t * E + e];
                return (on_logits ? lg : sig(lg)) + bias[e];
            };
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) > key(b); });
            float sum = 0.0f;
            for (int j = 0; j < k; ++j) sum += sig(logits[(size_t) t * E + ord[j]]);
            for (int j = 0; j < k; ++j) {
                const float rw = sig(logits[(size_t) t * E + ord[j]]) / sum * scale;
                if (gi[(size_t) t * k + j] != ord[j] || std::fabs(gw[(size_t) t * k + j] - rw) > 1e-5f) ++bad;
            }
        }
    }
    std::printf("m5_route (score + logit space): %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

// with M5_PARITY_DUMP_ROUTE=FILE: routings of 1-8 tokens (normal, heavily tied and wide logits; both bias spaces; no
// penalty, a penalty with -inf rows) through m5_route and m5_route_publish (its published ids, latent copy and signal too),
// written out so two runs (STRATA_M5_ROUTE_WARP=0 / default) can be compared byte for byte
int test_route_dump(std::mt19937& rng) {
    const char* f = std::getenv("M5_PARITY_DUMP_ROUTE");
    if (!f) return 0;
    FILE* fp = std::fopen(f, "wb");
    if (!fp) return 1;
    const int E = 512, k = 10, nx = 768;
    int cases = 0;
    for (const int T : {1, 2, 3, 4, 8}) {
        for (int shape = 0; shape < 3; ++shape) {
            for (const bool on_logits : {false, true}) {
                for (const bool with_pen : {false, true}) {
                    std::normal_distribution<float> nd(0.0f, shape == 2 ? 6.0f : 1.0f);
                    std::vector<float> lg((size_t) T * E), bias(E), pen(E, 0.0f), x((size_t) T * nx);
                    for (auto& v : lg) { v = nd(rng); if (shape == 1) v = std::round(v * 4.0f) / 4.0f; }
                    for (auto& v : bias) v = shape == 1 ? std::round(nd(rng) * 2.0f) / 64.0f : 0.05f * nd(rng);
                    if (with_pen)
                        for (int e = 0; e < E; ++e) pen[e] = e % 37 == 0 ? INFINITY : (e % 11 == 0 ? 0.25f : 0.0f);
                    for (auto& v : x) v = nd(rng);
                    float *dl = dalloc<float>(lg.size()), *db = dalloc<float>(E), *dp = dalloc<float>(E), *dx = dalloc<float>(x.size());
                    float *dw = dalloc<float>((size_t) T * k), *ddx = dalloc<float>(x.size());
                    int32_t *di = dalloc<int32_t>((size_t) T * k), *ddi = dalloc<int32_t>((size_t) T * k);
                    uint32_t *dseq = dalloc<uint32_t>(1), *dcnt = dalloc<uint32_t>(1);
                    CK(cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dp, pen.data(), E * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemset(dseq, 0, 4));
                    CK(cudaMemset(dcnt, 0, 4));
                    std::vector<int32_t> gi((size_t) T * k);
                    std::vector<float> gw((size_t) T * k), gx(x.size());
                    uint32_t seq = 0, cnt = 0;
                    sx::m5_route(dl, db, with_pen ? dp : nullptr, di, dw, E, k, T, 3.16f, on_logits, nullptr);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(gw.data(), dw, gw.size() * 4, cudaMemcpyDeviceToHost));
                    std::fwrite(gi.data(), 4, gi.size(), fp);
                    std::fwrite(gw.data(), 4, gw.size(), fp);
                    CK(cudaMemset(di, 0xFF, gi.size() * 4));
                    sx::m5_route_publish(dl, db, with_pen ? dp : nullptr, di, dw, E, k, T, 3.16f, on_logits, dx, T * nx, ddi, ddx,
                                         dseq, dcnt, nullptr);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(gw.data(), dw, gw.size() * 4, cudaMemcpyDeviceToHost));
                    std::fwrite(gi.data(), 4, gi.size(), fp);
                    std::fwrite(gw.data(), 4, gw.size(), fp);
                    CK(cudaMemcpy(gi.data(), ddi, gi.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(gx.data(), ddx, gx.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&seq, dseq, 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&cnt, dcnt, 4, cudaMemcpyDeviceToHost));
                    std::fwrite(gi.data(), 4, gi.size(), fp);
                    std::fwrite(gx.data(), 4, gx.size(), fp);
                    std::fwrite(&seq, 4, 1, fp);
                    std::fwrite(&cnt, 4, 1, fp);
                    cudaFree(dl); cudaFree(db); cudaFree(dp); cudaFree(dx); cudaFree(dw); cudaFree(ddx); cudaFree(di); cudaFree(ddi);
                    cudaFree(dseq); cudaFree(dcnt);
                    ++cases;
                }
            }
        }
    }
    std::fclose(fp);
    std::printf("m5_route / m5_route_publish: %d cases dumped (compare two runs' files)\n", cases);
    return 0;
}

// the DSA top-k: the CPU's definition (keys = the kernels' descending-order map; the topk smallest keys, ties lowest
// position first) against m5_idx_select - the same set, in ascending positions for the deterministic kernel (and the same
// bits on a second run); with STRATA_M5_SELECT_DET=0 the older kernel's set (its order varies by design)
uint32_t sel_key(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t u;
    const float g = std::isnan(f) ? -INFINITY : f;
    std::memcpy(&u, &g, 4);
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ~asc;
}

int test_select(std::mt19937& rng) {
    const char* e = std::getenv("STRATA_M5_SELECT_DET");
    const bool det = !(e && e[0] == '0');
    const int topk = 2048, TMAX = 32;
    int bad = 0, mc_cases = 0;
    void* ws = nullptr;
    CK(cudaMalloc(&ws, sx::m5_idx_select_ws_bytes()));
    CK(cudaMemset(ws, 0, sx::m5_idx_select_ws_bytes()));
    int64_t* d_gpos = dalloc<int64_t>(1);
    for (const int64_t max_ctx : {(int64_t) 262144, (int64_t) 1048576}) {   // the template's old window, and the model's 1M
        float* d_sc = dalloc<float>((size_t) TMAX * max_ctx);
        int32_t* d_sel = dalloc<int32_t>((size_t) TMAX * topk);
        int32_t* d_cnt = dalloc<int32_t>(TMAX);
        for (const int64_t pos0 : {(int64_t) 100, (int64_t) 2047, (int64_t) 2500, max_ctx == 262144 ? (int64_t) 70000 : (int64_t) 300000,
                                   max_ctx / 2 - 1, max_ctx - TMAX}) {
            for (int dist = 0; dist < 3; ++dist) {
                // rows: 3 (and 1 / 32 on the long contexts' middle case, the draft step and a prompt block)
                const int T = (pos0 == max_ctx / 2 - 1) ? (dist == 0 ? 1 : (dist == 1 ? 32 : 3)) : 3;
                std::vector<float> sc((size_t) T * max_ctx, 0.0f);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (auto& v : sc) {
                    float x = nd(rng);
                    if (dist == 1) x = std::round(x * 8.0f) / 8.0f;              // many ties
                    if (dist == 2) x = std::fabs(x) < 0.3f ? 0.0f : 1.0f + 1e-3f * std::round(x * 4.0f);   // big ties at the cut
                    v = x;
                }
                std::uniform_int_distribution<int64_t> pick(0, (int64_t) sc.size() - 1);
                for (int i = 0; i < 64; ++i) sc[(size_t) pick(rng)] = -0.0f;
                for (int i = 0; i < 16; ++i) sc[(size_t) pick(rng)] = NAN;
                CK(cudaMemcpy(d_sc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
                std::vector<int32_t> got1((size_t) T * topk), got2((size_t) T * topk), cnt(T);
                for (int run = 0; run < 2; ++run) {
                    sx::m5_idx_select(d_sc, d_sel, d_cnt, T, topk, max_ctx, pos0, nullptr, nullptr);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy((run ? got2 : got1).data(), d_sel, (size_t) T * topk * 4, cudaMemcpyDeviceToHost));
                }
                CK(cudaMemcpy(cnt.data(), d_cnt, T * 4, cudaMemcpyDeviceToHost));
                // the multi-block path (a workspace): host positions, then the graph's device position, twice each
                bool mc_ok = true;
                if (det) {
                    CK(cudaMemcpy(d_gpos, &pos0, sizeof pos0, cudaMemcpyHostToDevice));
                    for (int run = 0; run < 4; ++run) {
                        CK(cudaMemset(d_sel, 0xFF, (size_t) T * topk * 4));
                        CK(cudaMemset(d_cnt, 0xFF, (size_t) T * 4));
                        sx::m5_idx_select(d_sc, d_sel, d_cnt, T, topk, max_ctx, pos0, run >= 2 ? d_gpos : nullptr, nullptr, ws);
                        CK(cudaDeviceSynchronize());
                        std::vector<int32_t> mc((size_t) T * topk), mcnt(T);
                        CK(cudaMemcpy(mc.data(), d_sel, mc.size() * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(mcnt.data(), d_cnt, T * 4, cudaMemcpyDeviceToHost));
                        for (int t = 0; t < T; ++t) {
                            const int n = (int) std::min<int64_t>(pos0 + t + 1, topk);
                            if (mcnt[t] != cnt[t] || !std::equal(mc.begin() + (size_t) t * topk, mc.begin() + (size_t) t * topk + n,
                                                                 got1.begin() + (size_t) t * topk))
                                mc_ok = false;
                        }
                    }
                    if (pos0 + T > 32768) ++mc_cases;
                }
                for (int t = 0; t < T; ++t) {
                    const int64_t vis = pos0 + t + 1;
                    const int n = (int) std::min<int64_t>(vis, topk);
                    std::vector<int32_t> idx((size_t) vis);
                    for (int64_t m = 0; m < vis; ++m) idx[(size_t) m] = (int32_t) m;
                    const float* row = sc.data() + (size_t) t * max_ctx;
                    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return sel_key(row[a]) < sel_key(row[b]); });
                    std::vector<int32_t> want(idx.begin(), idx.begin() + n);
                    std::sort(want.begin(), want.end());
                    std::vector<int32_t> g(got1.begin() + (size_t) t * topk, got1.begin() + (size_t) t * topk + n);
                    std::vector<int32_t> gs = g;
                    std::sort(gs.begin(), gs.end());
                    const bool set_ok = gs == want && cnt[t] == n;
                    const bool order_ok = !det || g == want;
                    const bool repeat_ok = !det || std::equal(got1.begin() + (size_t) t * topk, got1.begin() + (size_t) t * topk + n,
                                                              got2.begin() + (size_t) t * topk);
                    if (!(set_ok && order_ok && repeat_ok && mc_ok)) {
                        if (bad < 6)
                            std::printf("  select mismatch: window %lld pos0 %lld dist %d row %d/%d: set %d order %d repeat %d multi-block %d (cnt %d of %d)\n",
                                        (long long) max_ctx, (long long) pos0, dist, t, T, set_ok, order_ok, repeat_ok, mc_ok, cnt[t], n);
                        ++bad;
                    }
                }
            }
        }
        cudaFree(d_sc);
        cudaFree(d_sel);
        cudaFree(d_cnt);
    }
    cudaFree(ws);
    cudaFree(d_gpos);
    std::printf("m5_idx_select (%s; windows 262144 and 1048576 x 6 contexts x 3 score shapes, 1 / 3 / 32 rows; multi-block path "
                "byte-identical on %d long cases, host and device positions, repeated): %s\n",
                det ? "deterministic: set, ascending order, repeat" : "older kernel: set", mc_cases, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

// the indexer's scores against a CPU emulation of the kernel's exact arithmetic (per lane: the fmaf chain over e; the xor
// butterfly 16, 8, 4, 2, 1 over lanes; on lane 0 the relu-gated fmaf over the heads in order): bit for bit, FP8 keys
float e4m3_cpu(uint8_t c) {
    const uint32_t sgn = (uint32_t) (c & 0x80u) << 24, e = (c >> 3) & 0xFu, m = c & 0x7u;
    if (e == 0u) {
        const float v = (float) m * (1.0f / 512.0f);
        return sgn ? -v : v;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t bits = sgn | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

int test_idx_scores_exact(std::mt19937& rng) {
    // (rows, pos0): a verify window, a draft step, rows on both sides of topk (no scores at vis <= topk), prompt blocks
    const int IH = 4, ID = 128, topk = 2048, TMAX = 32;
    const int64_t max_ctx = 8192;
    const struct { int T; int64_t pos0; } cases[] = {{3, 6000}, {1, 7000}, {2, 4000}, {4, 2040}, {17, 3000}, {32, 2030}, {32, 5000}};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<float> iq((size_t) TMAX * IH * ID), iw((size_t) TMAX * IH), ks((size_t) max_ctx);
    std::vector<uint8_t> kq((size_t) max_ctx * ID);
    float *d_iq = dalloc<float>(iq.size()), *d_iw = dalloc<float>(iw.size()), *d_ks = dalloc<float>(ks.size());
    uint8_t* d_kq = dalloc<uint8_t>(kq.size());
    float* d_sc = dalloc<float>((size_t) TMAX * max_ctx);
    int32_t* d_sel = dalloc<int32_t>((size_t) TMAX * topk);
    int32_t* d_cnt = dalloc<int32_t>(TMAX);
    long bad = 0, cases_n = 0;
    for (const auto& c : cases) {
        const int T = c.T;
        const int64_t pos0 = c.pos0;
        for (auto& v : iq) v = nd(rng);
        for (auto& v : iw) v = 0.5f * nd(rng);
        for (auto& v : ks) v = std::ldexp(1.0f, (int) (rng() % 7) - 3);
        for (auto& b : kq) b = (uint8_t) byte(rng);   // every code, the NaN codes too
        CK(cudaMemcpy(d_iq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kq, kq.data(), kq.size(), cudaMemcpyHostToDevice));
        sx::m5_idx_scores_topk(d_iq, d_iw, d_kq, d_ks, d_sc, d_sel, d_cnt, T, IH, ID, topk, max_ctx, pos0, nullptr, true, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> got((size_t) T * max_ctx);
        CK(cudaMemcpy(got.data(), d_sc, got.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const int64_t vis = pos0 + t + 1;
            if (vis <= topk) continue;   // no scores: the selection takes every position
            for (int64_t m = 0; m < vis; ++m) {
                float kreg[4][32];
                for (int e = 0; e < 4; ++e)
                    for (int l = 0; l < 32; ++l) kreg[e][l] = e4m3_cpu(kq[(size_t) m * ID + e * 32 + l]) * ks[(size_t) m];
                float total = 0.0f;
                for (int h = 0; h < IH; ++h) {
                    float lanev[32];
                    for (int l = 0; l < 32; ++l) {
                        float a = 0.0f;
                        for (int e = 0; e < 4; ++e) a = std::fma(iq[((size_t) t * IH + h) * ID + e * 32 + l], kreg[e][l], a);
                        lanev[l] = a;
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        float nv[32];
                        for (int l = 0; l < 32; ++l) nv[l] = lanev[l] + lanev[l ^ off];
                        std::memcpy(lanev, nv, sizeof nv);
                    }
                    if (lanev[0] > 0.0f) total = std::fma(iw[(size_t) t * IH + h], lanev[0], total);
                }
                const float g = got[(size_t) t * max_ctx + m];
                uint32_t ga, cb;
                std::memcpy(&ga, &g, 4);
                std::memcpy(&cb, &total, 4);
                ++cases_n;
                if (ga != cb) {
                    if (bad < 4) std::printf("  scores mismatch rows %d pos0 %lld t %d m %lld: gpu %.9g cpu %.9g\n", T, (long long) pos0, t,
                                             (long long) m, g, total);
                    ++bad;
                }
            }
        }
    }
    cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_ks); cudaFree(d_kq); cudaFree(d_sc); cudaFree(d_sel); cudaFree(d_cnt);
    const char* kg = std::getenv("STRATA_M5_IDX_SCORES_KG");
    std::printf("m5_idx_scores (%s) vs the CPU emulation of the 32-lane arithmetic (FP8 keys, every code; 1-32 rows; %ld scores): "
                "%ld differ: %s\n", kg && kg[0] == '0' ? "32-lane kernels" : "4-lane kernel", cases_n, bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

// the sparse attention at 2,048 selected keys (uneven counts: tiles with tails), FP8 and FP16 caches, split-K 16 and 1: with
// M5_PARITY_DUMP=FILE the outputs are written so two runs (STRATA_M5_MQA_TILE=0 / default) can be compared byte for byte
int test_mqa_dump(std::mt19937& rng) {
    const int T = 3, H = 16, hd = 256, topk = 2048, max_ctx = 6000;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<float> q((size_t) T * H * hd), kf((size_t) max_ctx * hd), vf((size_t) max_ctx * hd), ksc((size_t) max_ctx * 2), vsc((size_t) max_ctx * 2);
    std::vector<uint16_t> kh((size_t) max_ctx * hd), vh((size_t) max_ctx * hd);
    std::vector<uint8_t> k8((size_t) max_ctx * hd), v8((size_t) max_ctx * hd);
    for (auto& x : q) x = nd(rng);
    for (size_t i = 0; i < kh.size(); ++i) {
        kh[i] = __half_as_ushort(__float2half(nd(rng)));
        vh[i] = __half_as_ushort(__float2half(nd(rng)));
        uint8_t a = (uint8_t) byte(rng), b = (uint8_t) byte(rng);
        if (((a >> 3) & 0xF) == 15 && (a & 7) == 7) a &= 0xFE;
        if (((b >> 3) & 0xF) == 15 && (b & 7) == 7) b &= 0xFE;
        k8[i] = a;
        v8[i] = b;
    }
    for (auto& x : ksc) x = std::ldexp(1.0f, (int) (rng() % 5) - 4);
    for (auto& x : vsc) x = std::ldexp(1.0f, (int) (rng() % 5) - 4);
    std::vector<int32_t> sel((size_t) T * topk), cnt = {2048, 1999, 437};
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> all(max_ctx);
        for (int i = 0; i < max_ctx; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + cnt[t]);
        for (int i = 0; i < cnt[t]; ++i) sel[(size_t) t * topk + i] = all[i];
    }
    float* d_q = dalloc<float>(q.size());
    uint16_t *d_kh = dalloc<uint16_t>(kh.size()), *d_vh = dalloc<uint16_t>(vh.size());
    uint8_t *d_k8 = dalloc<uint8_t>(k8.size()), *d_v8 = dalloc<uint8_t>(v8.size());
    float *d_ks = dalloc<float>(ksc.size()), *d_vs = dalloc<float>(vsc.size());
    int32_t *d_sel = dalloc<int32_t>(sel.size()), *d_cnt = dalloc<int32_t>(T);
    float* d_out = dalloc<float>(q.size());
    float* d_part = dalloc<float>((size_t) T * H * 16 * (hd + 2));
    CK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kh, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vh, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k8, k8.data(), k8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v8, v8.data(), v8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ks, ksc.data(), ksc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vs, vsc.data(), vsc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cnt, cnt.data(), T * 4, cudaMemcpyHostToDevice));
    std::vector<float> all_out;
    for (const bool fp8 : {true, false})
        for (const int splits : {16, 1}) {
            sx::m5_sparse_mqa_attn(d_q, fp8 ? (const void*) d_k8 : (const void*) d_kh, fp8 ? (const void*) d_v8 : (const void*) d_vh,
                                   d_ks, d_vs, d_sel, d_cnt, d_out, splits > 1 ? d_part : nullptr, splits, T, H, hd, topk,
                                   1.0f / 16.0f, fp8, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<float> o(q.size());
            CK(cudaMemcpy(o.data(), d_out, o.size() * 4, cudaMemcpyDeviceToHost));
            all_out.insert(all_out.end(), o.begin(), o.end());
        }
    bool finite = true;
    for (float v : all_out) finite = finite && std::isfinite(v);
    if (const char* f = std::getenv("M5_PARITY_DUMP")) {
        FILE* fp = std::fopen(f, "wb");
        if (fp) { std::fwrite(all_out.data(), 4, all_out.size(), fp); std::fclose(fp); }
    }
    cudaFree(d_q); cudaFree(d_kh); cudaFree(d_vh); cudaFree(d_k8); cudaFree(d_v8); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_out); cudaFree(d_part);
    std::printf("m5_sparse_mqa_attn at 2,048 / 1,999 / 437 keys (FP8 + FP16, split-K 16 and 1): %s\n", finite ? "finite (compare dumps)" : "FAIL");
    return finite ? 0 : 1;
}

}  // namespace

// M5_BENCH=1: times the DSA indexer's scores + selection at depth instead of the checks (rows 1 / 2 / 32: a draft step, a
// 2-row verify window, a prompt block; contexts 131,072 / 524,288 / 1,048,576; FP8 keys as the layers keep them)
int bench_depth() {
    const int IH = 4, ID = 128, topk = 2048, TMAX = 32, reps = 10;
    const int64_t max_ctx = 1048576;
    std::mt19937 rng(7);
    std::vector<uint8_t> kq((size_t) max_ctx * ID);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : kq) {
        int x = byte(rng);
        if ((x & 0x7F) == 0x7F) x &= 0xF7;   // no NaN code
        v = (uint8_t) x;
    }
    std::vector<float> ks((size_t) max_ctx, 1.0f / 64.0f), q((size_t) TMAX * IH * ID), w((size_t) TMAX * IH);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : q) v = nd(rng);
    for (auto& v : w) v = 0.5f + 0.1f * nd(rng);
    uint8_t* d_kq = dalloc<uint8_t>(kq.size());
    float* d_ks = dalloc<float>(ks.size());
    float* d_q = dalloc<float>(q.size());
    float* d_w = dalloc<float>(w.size());
    float* d_sc = dalloc<float>((size_t) TMAX * max_ctx);
    int32_t* d_sel = dalloc<int32_t>((size_t) TMAX * topk);
    int32_t* d_cnt = dalloc<int32_t>(TMAX);
    CK(cudaMemcpy(d_kq, kq.data(), kq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    void* ws = nullptr;   // the multi-block selection's workspace (STRATA_M5_SELECT_MC=0 times the single-block kernel)
    CK(cudaMalloc(&ws, sx::m5_idx_select_ws_bytes()));
    CK(cudaMemset(ws, 0, sx::m5_idx_select_ws_bytes()));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time_ms = [&](auto&& fn) {
        fn();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) fn();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };
    // short contexts as a decode graph launches them (the device's position; grids sized for any length up to max_ctx)
    int64_t* d_gpos = dalloc<int64_t>(1);
    for (const int64_t n : {(int64_t) 200, (int64_t) 8192, (int64_t) 30000, (int64_t) 131072, (int64_t) 1048576}) {
        for (const int T : {1, 2}) {
            const int64_t pos0 = n - T;
            CK(cudaMemcpy(d_gpos, &pos0, sizeof pos0, cudaMemcpyHostToDevice));
            const float nw = time_ms([&] {
                sx::m5_idx_scores_topk(d_q, d_w, d_kq, d_ks, d_sc, d_sel, d_cnt, T, IH, ID, topk, max_ctx, pos0, d_gpos, true, nullptr, ws);
            });
            const float od = time_ms([&] {
                sx::m5_idx_scores_topk(d_q, d_w, d_kq, d_ks, d_sc, d_sel, d_cnt, T, IH, ID, topk, max_ctx, pos0, d_gpos, true, nullptr, nullptr);
            });
            std::printf("bench graph-style n %6lld rows %d: scores + select %6.1f us with the workspace, %6.1f us without\n",
                        (long long) n, T, 1000.0f * nw, 1000.0f * od);
        }
    }
    cudaFree(d_gpos);
    for (const int64_t n : {(int64_t) 131072, (int64_t) 524288, (int64_t) 1048576}) {
        for (const int T : {1, 2, TMAX}) {
            const int64_t pos0 = n - T;
            const float all = time_ms([&] {
                sx::m5_idx_scores_topk(d_q, d_w, d_kq, d_ks, d_sc, d_sel, d_cnt, T, IH, ID, topk, max_ctx, pos0, nullptr, true, nullptr, ws);
            });
            const float sel = time_ms([&] { sx::m5_idx_select(d_sc, d_sel, d_cnt, T, topk, max_ctx, pos0, nullptr, nullptr, ws); });
            std::printf("bench n %7lld rows %2d: scores + select %8.3f ms (scores %8.3f, select %7.3f) = %7.1f us a row\n",
                        (long long) n, T, all, all - sel, sel, 1000.0f * all / T);
        }
    }
    cudaFree(d_kq);
    cudaFree(d_ks);
    cudaFree(d_q);
    cudaFree(d_w);
    cudaFree(d_sc);
    cudaFree(d_sel);
    cudaFree(d_cnt);
    cudaFree(ws);
    return 0;
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("mistral5_kernels_parity: no CUDA device, skipping\n");
        return 77;
    }
    if (const char* b = std::getenv("M5_BENCH"); b && b[0] == '1') return bench_depth();
    std::mt19937 rng(12345);
    int bad = 0;
    bad += test_wide_residual(rng);
    bad += test_gdp(rng);
    bad += test_layernorm(rng);
    bad += test_clamped_relu2_q8(rng);
    bad += test_sparse_mqa_and_indexer(rng);
    bad += test_route(rng);
    bad += test_route_dump(rng);
    bad += test_select(rng);
    bad += test_idx_scores_exact(rng);
    bad += test_mqa_dump(rng);
    std::printf("mistral5_kernels_parity: %s\n", bad ? "FAILED" : "ALL PASS");
    return bad ? 1 : 0;
}
