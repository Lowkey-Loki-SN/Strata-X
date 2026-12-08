// src/x/inkling2_kernels_parity.cpp - GPU vs FP64 CPU reference parity test for every Inkling 2 CUDA kernel.
#include "strata/x/inkling2_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::x;

static int g_fail = 0;

static void check_tol(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        if (d > max_abs || !std::isfinite(got[i])) {
            max_abs = std::isfinite(got[i]) ? d : 1e9;
            worst = i;
        }
    }
    const bool ok = max_abs <= tol;
    std::printf("%-58s max_abs=%.3e (tol %.1e) %s\n", name, max_abs, tol, ok ? "PASS" : "FAIL");
    if (!ok) {
        std::printf("  worst[%zu]: got=%g ref=%g\n", worst, got[worst], ref[worst]);
        ++g_fail;
    }
}

static void check_bool(const char* name, bool ok) {
    std::printf("%-58s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

template <typename T>
static T* gpu_alloc_copy(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess) std::abort();
    if (!v.empty() && cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) std::abort();
    return d;
}

static void test_attn_res_mix(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int n_q : {1, 3}) {
        const int T = 5, n = 4608, n_blk = 4, blk_stride = 8;
        const float eps = 1e-6f;
        std::vector<float> h_blk((size_t) T * blk_stride * n), h_cur((size_t) T * n), h_q((size_t) n_q * n);
        for (float& x : h_blk) x = dist(rng);
        for (float& x : h_cur) x = dist(rng);
        for (float& x : h_q) x = dist(rng);

        float *d_blk = gpu_alloc_copy(h_blk), *d_cur = gpu_alloc_copy(h_cur), *d_q = gpu_alloc_copy(h_q), *d_out = nullptr;
        cudaMalloc(&d_out, (size_t) n_q * T * n * sizeof(float));
        inkling2_attn_res_mix(d_blk, d_cur, d_q, d_out, T, n, n_blk, blk_stride, n_q, eps, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) n_q * T * n);
        cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // FP64 CPU reference
        std::vector<double> ref(got.size(), 0.0);
        const int M = n_blk + 1;
        for (int t = 0; t < T; ++t) {
            std::vector<std::vector<double>> states(M, std::vector<double>(n));
            for (int m = 0; m < M; ++m) {
                const float* src = m < n_blk ? &h_blk[((size_t) t * blk_stride + m) * n] : &h_cur[(size_t) t * n];
                double s2 = 0.0;
                for (int i = 0; i < n; ++i) s2 += (double) src[i] * (double) src[i];
                const double ir = 1.0 / std::sqrt(s2 / n + eps);
                for (int i = 0; i < n; ++i) states[m][i] = (double) src[i] * ir;
            }
            for (int q = 0; q < n_q; ++q) {
                std::vector<double> sc(M);
                double mx = -1e30;
                for (int m = 0; m < M; ++m) {
                    double dot = 0.0;
                    for (int i = 0; i < n; ++i) dot += states[m][i] * (double) h_q[(size_t) q * n + i];
                    sc[m] = dot / std::sqrt((double) n);
                    mx = std::max(mx, sc[m]);
                }
                double sum = 0.0;
                for (int m = 0; m < M; ++m) {
                    sc[m] = std::exp(sc[m] - mx);
                    sum += sc[m];
                }
                for (int i = 0; i < n; ++i) {
                    double v = 0.0;
                    for (int m = 0; m < M; ++m) v += (sc[m] / sum) * states[m][i];
                    ref[((size_t) q * T + t) * n + i] = v;
                }
            }
        }
        check_tol(n_q == 1 ? "attn_res_mix (1-query SWA/FFN)" : "attn_res_mix (3-query global Q/K/V)", got, ref, 1e-5);
        cudaFree(d_blk);
        cudaFree(d_cur);
        cudaFree(d_q);
        cudaFree(d_out);
    }

    // Fused attn_res_mix_norm across M=2 (GSZ=256), M=6 (GSZ=128), M=9 (GSZ=64), n_q in {1,3},
    // plus n=129 (scalar fallback) and n=16384 (iters > kMaxReg fallback).
    struct ResNormCase { const char* name; int T, n, n_blk, bs, n_q; };
    const ResNormCase cases[] = {
        {"attn_res_mix_norm (n_q=1, M=2, GSZ=256)", 3, 4608, 1, 8, 1},
        {"attn_res_mix_norm (n_q=3, M=2, GSZ=256)", 3, 4608, 1, 8, 3},
        {"attn_res_mix_norm (n_q=1, M=6, GSZ=128)", 4, 4608, 5, 8, 1},
        {"attn_res_mix_norm (n_q=3, M=6, GSZ=128)", 4, 4608, 5, 8, 3},
        {"attn_res_mix_norm (n_q=1, M=9, GSZ=64)",  4, 4608, 8, 8, 1},
        {"attn_res_mix_norm (n_q=3, M=9, GSZ=64)",  4, 4608, 8, 8, 3},
        {"attn_res_mix_norm (n_q=3, n=129 scalar fallback)", 2, 129, 3, 4, 3},
        {"attn_res_mix_norm (n_q=3, n=16384 large-n fallback)", 2, 16384, 1, 2, 3},
    };
    for (const auto& c : cases) {
        const float eps = 1e-6f;
        std::vector<float> h_blk((size_t) c.T * c.bs * c.n), h_cur((size_t) c.T * c.n),
            h_q((size_t) c.n_q * c.n), h_nw((size_t) c.n_q * c.n);
        for (float& x : h_blk) x = dist(rng);
        for (float& x : h_cur) x = dist(rng);
        for (float& x : h_q) x = dist(rng);
        for (float& x : h_nw) x = 0.8f + 0.2f * dist(rng);
        float *d_blk = gpu_alloc_copy(h_blk), *d_cur = gpu_alloc_copy(h_cur), *d_q = gpu_alloc_copy(h_q), *d_nw = gpu_alloc_copy(h_nw);
        float *d_o0 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
        cudaMalloc(&d_o0, (size_t) c.T * c.n * sizeof(float));
        if (c.n_q == 3) {
            cudaMalloc(&d_o1, (size_t) c.T * c.n * sizeof(float));
            cudaMalloc(&d_o2, (size_t) c.T * c.n * sizeof(float));
        }
        inkling2_attn_res_mix_norm(d_blk, d_cur, d_q, d_nw, c.n_q == 3 ? d_nw + c.n : nullptr,
                                   c.n_q == 3 ? d_nw + 2 * c.n : nullptr, d_o0, d_o1, d_o2,
                                   c.T, c.n, c.n_blk, c.bs, c.n_q, eps, eps, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) c.n_q * c.T * c.n);
        cudaMemcpy(got.data(), d_o0, (size_t) c.T * c.n * sizeof(float), cudaMemcpyDeviceToHost);
        if (c.n_q == 3) {
            cudaMemcpy(got.data() + (size_t) c.T * c.n, d_o1, (size_t) c.T * c.n * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(got.data() + (size_t) 2 * c.T * c.n, d_o2, (size_t) c.T * c.n * sizeof(float), cudaMemcpyDeviceToHost);
        }
        std::vector<double> ref(got.size(), 0.0);
        const int M = c.n_blk + 1;
        for (int t = 0; t < c.T; ++t) {
            std::vector<std::vector<double>> states(M, std::vector<double>(c.n));
            for (int m = 0; m < M; ++m) {
                const float* src = m < c.n_blk ? &h_blk[((size_t) t * c.bs + m) * c.n] : &h_cur[(size_t) t * c.n];
                double s2 = 0.0;
                for (int i = 0; i < c.n; ++i) s2 += (double) src[i] * src[i];
                const double ir = 1.0 / std::sqrt(s2 / c.n + eps);
                for (int i = 0; i < c.n; ++i) states[m][i] = (double) src[i] * ir;
            }
            for (int q = 0; q < c.n_q; ++q) {
                std::vector<double> sc(M);
                double mx = -1e30;
                for (int m = 0; m < M; ++m) {
                    double dot = 0.0;
                    for (int i = 0; i < c.n; ++i) dot += states[m][i] * (double) h_q[(size_t) q * c.n + i];
                    sc[m] = dot / std::sqrt((double) c.n);
                    mx = std::max(mx, sc[m]);
                }
                double sum = 0.0;
                for (int m = 0; m < M; ++m) { sc[m] = std::exp(sc[m] - mx); sum += sc[m]; }
                std::vector<double> mixed(c.n, 0.0);
                double ms2 = 0.0;
                for (int i = 0; i < c.n; ++i) {
                    double v = 0.0;
                    for (int m = 0; m < M; ++m) v += (sc[m] / sum) * states[m][i];
                    mixed[i] = v;
                    ms2 += v * v;
                }
                const double mir = 1.0 / std::sqrt(ms2 / c.n + eps);
                for (int i = 0; i < c.n; ++i)
                    ref[((size_t) q * c.T + t) * c.n + i] = mixed[i] * mir * (double) h_nw[(size_t) q * c.n + i];
            }
        }
        check_tol(c.name, got, ref, 1e-5);
        cudaFree(d_blk); cudaFree(d_cur); cudaFree(d_q); cudaFree(d_nw);
        cudaFree(d_o0); if (d_o1) cudaFree(d_o1); if (d_o2) cudaFree(d_o2);
    }
}

static void test_short_conv(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 0.5f);
    for (int dyn : {0, 1}) {
        const int T = 7, C = dyn ? 1024 : 4608, n_conv = 4, H_dyn = dyn ? 8 : 0, hd = dyn ? (C / H_dyn) : C;
        std::vector<float> h_cur((size_t) T * C), h_w((size_t) C * n_conv), h_st((size_t) C * (n_conv - 1));
        std::vector<float> h_dyn(dyn ? (size_t) T * H_dyn * n_conv : 1);
        for (float& x : h_cur) x = dist(rng);
        for (float& x : h_w) x = dist(rng);
        for (float& x : h_st) x = dist(rng);
        for (float& x : h_dyn) x = dist(rng);

        float *d_cur = gpu_alloc_copy(h_cur), *d_w = gpu_alloc_copy(h_w), *d_st = gpu_alloc_copy(h_st);
        float *d_dyn = dyn ? gpu_alloc_copy(h_dyn) : nullptr;
        float *d_prev = nullptr, *d_in = nullptr;
        cudaMalloc(&d_prev, h_st.size() * sizeof(float));
        cudaMalloc(&d_in, h_cur.size() * sizeof(float));

        // Test in-place (cur == out) with speculative save enabled
        inkling2_short_conv(d_cur, d_w, d_dyn, d_st, d_cur, T, C, n_conv, H_dyn, d_prev, d_in, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got(h_cur.size()), got_st(h_st.size());
        cudaMemcpy(got.data(), d_cur, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_st.data(), d_st, got_st.size() * sizeof(float), cudaMemcpyDeviceToHost);

        const double scale = 1.0 / std::sqrt((double) ((dyn ? 2 : 1) * n_conv + 1));
        std::vector<double> ref(got.size()), ref_st(h_st.size()), ref_st3(h_st.size());
        for (int c = 0; c < C; ++c) {
            std::vector<double> x(3 + T);
            for (int k = 0; k < 3; ++k) x[k] = h_st[(size_t) c * 3 + k];
            for (int t = 0; t < T; ++t) x[3 + t] = h_cur[(size_t) t * C + c];
            const int h = dyn ? c / hd : 0;
            for (int t = 0; t < T; ++t) {
                double acc = 0.0;
                for (int k = 0; k < 4; ++k) acc += x[t + k] * h_w[(size_t) c * 4 + k];
                if (dyn) {
                    for (int lag = 0; lag < 4; ++lag)
                        acc += x[t + (3 - lag)] * h_dyn[((size_t) t * H_dyn + h) * 4 + lag];
                }
                ref[(size_t) t * C + c] = (x[3 + t] + acc) * scale;
            }
            for (int k = 0; k < 3; ++k) {
                ref_st[(size_t) c * 3 + k] = x[T + k];
                ref_st3[(size_t) c * 3 + k] = x[2 + k];   // rollback to accepted=2
            }
        }
        check_tol(dyn ? "short_conv4 dynamic (in-place)" : "short_conv4 static (in-place)", got, ref, 1e-5);
        check_tol(dyn ? "short_conv4 dynamic final state" : "short_conv4 static final state", got_st, ref_st, 0.0);

        // Verify speculative rollback to accepted=2
        inkling2_short_conv_rollback(d_prev, d_in, d_st, 2, C, n_conv, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got_st.data(), d_st, got_st.size() * sizeof(float), cudaMemcpyDeviceToHost);
        check_tol(dyn ? "short_conv4 dynamic rollback (accepted=2)" : "short_conv4 static rollback (accepted=2)", got_st, ref_st3, 0.0);

        cudaFree(d_cur);
        cudaFree(d_w);
        cudaFree(d_st);
        if (d_dyn) cudaFree(d_dyn);
        cudaFree(d_prev);
        cudaFree(d_in);
    }
}

static void test_clip_tau_and_vnorm(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 4.0f);
    const int T = 4, H = 48, D = 128;
    const float thresh = 22.627417f, alpha = 0.1f;
    const int64_t floor_n = 128000, pos0 = 200000;
    std::vector<float> h_x((size_t) T * H * D), h_sc((size_t) H * D);
    for (float& v : h_x) v = dist(rng);
    for (float& v : h_sc) v = 0.5f + 0.1f * dist(rng);

    float *d_x = gpu_alloc_copy(h_x), *d_sc = gpu_alloc_copy(h_sc);
    inkling2_clip_and_tau(d_x, d_sc, T, H, D, thresh, pos0, nullptr, floor_n, alpha, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got(h_x.size());
    cudaMemcpy(got.data(), d_x, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<double> ref(h_x.size());
    for (int t = 0; t < T; ++t) {
        const double tau = 1.0 + alpha * std::log(std::max(1.0, (double) (pos0 + t + 1) / (double) floor_n));
        for (int h = 0; h < H; ++h) {
            double s2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double v = (double) h_x[((size_t) t * H + h) * D + d] * (double) h_sc[(size_t) h * D + d];
                ref[((size_t) t * H + h) * D + d] = v;
                s2 += v * v;
            }
            const double fac = std::min(1.0, (double) thresh / (std::sqrt(s2) + 1e-6)) * tau;
            for (int d = 0; d < D; ++d) ref[((size_t) t * H + h) * D + d] *= fac;
        }
    }
    check_tol("clip_and_tau (Q with scale + L2 clip + log tau)", got, ref, 1e-4);
    cudaFree(d_x);
    cudaFree(d_sc);

    // V unit RMSNorm
    const int Hkv = 8;
    std::vector<float> h_v((size_t) T * Hkv * D);
    for (float& v : h_v) v = dist(rng);
    float* d_v = gpu_alloc_copy(h_v);
    inkling2_v_rms_norm(d_v, T, Hkv, D, 1e-6f, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got_v(h_v.size());
    cudaMemcpy(got_v.data(), d_v, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost);
    std::vector<double> ref_v(h_v.size());
    for (int i = 0; i < T * Hkv; ++i) {
        double s2 = 0.0;
        for (int d = 0; d < D; ++d) s2 += (double) h_v[(size_t) i * D + d] * h_v[(size_t) i * D + d];
        const double ir = 1.0 / std::sqrt(s2 / D + 1e-6);
        for (int d = 0; d < D; ++d) ref_v[(size_t) i * D + d] = h_v[(size_t) i * D + d] * ir;
    }
    check_tol("v_rms_norm (unit RMSNorm per KV head)", got_v, ref_v, 1e-5);
    cudaFree(d_v);
}

static void test_attention(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 0.35f);
    const int H = 48, H_kv = 8, D = 128, n_rel = 16, n_extent = 1024;
    const float scale = 1.0f / std::sqrt((float) D);

    // Test Global (pos0 = 1100, spanning dist < 1024 AND dist >= 1024, chunks=1, 16, 64), SWA (window=1024, circular ring),
    // chunks=64 DSpark non-causal (sinks=nullptr, rel_bias=nullptr), short sequence (pos0 < 64), and T=12 tile prefill
    for (int mode = 0; mode < 7; ++mode) {
        const bool is_swa = (mode == 3);
        const bool is_dspark_nc = (mode == 4);
        const bool is_short = (mode == 5);
        const int chunks = (mode == 1) ? 16 : (mode == 2 || is_dspark_nc || is_short) ? 64 : 1;
        const int T = (mode == 6) ? 12 : (mode == 0) ? 5 : is_dspark_nc ? 8 : 3;
        const int64_t pos0 = is_short ? 20 : 1100;
        const int64_t kv_rows = is_swa ? 1088 : 1200;
        const int window = is_swa ? 1024 : 0;

        std::vector<float> h_Q((size_t) T * H * D), h_R((size_t) T * H * n_rel), h_sinks((size_t) T * H);
        std::vector<float> h_rb((size_t) n_extent * n_rel);
        std::vector<uint16_t> h_kc((size_t) kv_rows * H_kv * D), h_vc((size_t) kv_rows * H_kv * D);
        for (float& x : h_Q) x = dist(rng);
        for (float& x : h_R) x = dist(rng);
        for (float& x : h_sinks) x = dist(rng) * 3.0f;
        for (float& x : h_rb) x = dist(rng);
        for (uint16_t& x : h_kc) x = __half_as_ushort(__float2half(dist(rng)));
        for (uint16_t& x : h_vc) x = __half_as_ushort(__float2half(dist(rng)));

        float *d_Q = gpu_alloc_copy(h_Q), *d_R = gpu_alloc_copy(h_R), *d_sinks = gpu_alloc_copy(h_sinks), *d_rb = gpu_alloc_copy(h_rb);
        uint16_t *d_kc = gpu_alloc_copy(h_kc), *d_vc = gpu_alloc_copy(h_vc);
        float *d_out = nullptr, *d_part = nullptr;
        cudaMalloc(&d_out, h_Q.size() * sizeof(float));
        if (chunks > 1) cudaMalloc(&d_part, (size_t) T * H * chunks * (D + 2) * sizeof(float));

        inkling2_attend_w(d_Q, is_dspark_nc ? nullptr : d_R, is_dspark_nc ? nullptr : d_sinks, is_dspark_nc ? nullptr : d_rb,
                          d_kc, d_vc, kv_rows, H, H_kv, D, is_dspark_nc ? 0 : n_rel, is_dspark_nc ? 0 : n_extent, window, scale,
                          d_out, d_part, chunks, pos0, T, nullptr, nullptr, is_dspark_nc);
        cudaDeviceSynchronize();
        std::vector<float> got(h_Q.size());
        cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<double> ref(h_Q.size(), 0.0);
        const int gqa = H / H_kv;
        for (int t = 0; t < T; ++t) {
            const int64_t pq = pos0 + t;
            const int64_t j_lo = window > 0 ? std::max<int64_t>(0, pq - window + 1) : 0;
            const int64_t j_hi = is_dspark_nc ? (pos0 + T - 1) : pq;
            for (int h = 0; h < H; ++h) {
                const int kvh = h / gqa;
                const float* qh = &h_Q[((size_t) t * H + h) * D];
                const float* rh = &h_R[((size_t) t * H + h) * n_rel];
                const double sink_v = h_sinks[(size_t) t * H + h];
                std::vector<double> sc((size_t) (j_hi + 1 - j_lo));
                double mx = is_dspark_nc ? -1e300 : sink_v;
                for (int64_t j = j_lo; j <= j_hi; ++j) {
                    const int64_t row = window > 0 ? (j % kv_rows) : j;
                    const uint16_t* kj = &h_kc[((size_t) row * H_kv + kvh) * D];
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double) qh[d] * (double) __half2float(__ushort_as_half(kj[d]));
                    dot *= scale;
                    if (!is_dspark_nc) {
                        const int64_t dist_j = pq - j;
                        if (dist_j < n_extent) {
                            for (int r = 0; r < n_rel; ++r) dot += (double) rh[r] * (double) h_rb[(size_t) dist_j * n_rel + r];
                        }
                    }
                    sc[(size_t) (j - j_lo)] = dot;
                    mx = std::max(mx, dot);
                }
                double denom = is_dspark_nc ? 0.0 : std::exp(sink_v - mx);
                std::vector<double> acc(D, 0.0);
                for (int64_t j = j_lo; j <= j_hi; ++j) {
                    const double w = std::exp(sc[(size_t) (j - j_lo)] - mx);
                    denom += w;
                    const int64_t row = window > 0 ? (j % kv_rows) : j;
                    const uint16_t* vj = &h_vc[((size_t) row * H_kv + kvh) * D];
                    for (int d = 0; d < D; ++d) acc[d] += w * (double) __half2float(__ushort_as_half(vj[d]));
                }
                for (int d = 0; d < D; ++d) ref[((size_t) t * H + h) * D + d] = acc[d] / denom;
            }
        }
        const char* label = mode == 0 ? "attend_w global (chunks=1, dist > 1024, sinks)"
                          : mode == 1 ? "attend_w global split-KV (chunks=16, dist > 1024)"
                          : mode == 2 ? "attend_w global split-KV (chunks=64, dist > 1024)"
                          : mode == 3 ? "attend_w SWA (window=1024, circular ring, sinks)"
                          : mode == 4 ? "attend_w global split-KV non-causal (chunks=64, no sinks)"
                          : mode == 5 ? "attend_w global split-KV short (chunks=64, pos0 < 64)"
                                      : "attend_w global tile prefill (chunks=1, T=12)";
        check_tol(label, got, ref, 1e-5);
        cudaFree(d_Q);
        cudaFree(d_R);
        cudaFree(d_sinks);
        cudaFree(d_rb);
        cudaFree(d_kc);
        cudaFree(d_vc);
        cudaFree(d_out);
        if (d_part) cudaFree(d_part);
    }
}

static void test_route_and_softcap(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 2.0f);
    const int T = 4, E = 384, k = 8, n_x = 128;
    const float scale = 8.0f, margin = 0.08f;
    std::vector<float> h_lg((size_t) T * E), h_b(E), h_pen(E, 0.0f), h_x((size_t) T * n_x);
    for (float& v : h_lg) v = dist(rng);
    for (float& v : h_b) v = dist(rng) * 0.2f;
    for (int e = 0; e < E; ++e) h_pen[e] = (e % 3 == 0) ? 0.05f : 0.0f;
    for (float& v : h_x) v = dist(rng);

    float *d_lg = gpu_alloc_copy(h_lg), *d_b = gpu_alloc_copy(h_b), *d_pen = gpu_alloc_copy(h_pen), *d_x = gpu_alloc_copy(h_x);
    int32_t *d_ids = nullptr, *d_ids2 = nullptr;
    float *d_wts = nullptr, *d_wts2 = nullptr;
    uint32_t* d_cnt = nullptr;
    cudaMalloc(&d_ids, (size_t) T * k * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t) T * k * sizeof(float));
    cudaMalloc(&d_ids2, (size_t) T * k * sizeof(int32_t));
    cudaMalloc(&d_wts2, (size_t) T * k * sizeof(float));
    cudaMalloc(&d_cnt, sizeof(uint32_t));
    cudaMemset(d_cnt, 0, sizeof(uint32_t));

    int32_t* m_ids = nullptr;
    float* m_x = nullptr;
    uint32_t* m_seq = nullptr;
    uint8_t* m_strong = nullptr;
    cudaHostAlloc(&m_ids, (size_t) T * k * sizeof(int32_t), cudaHostAllocMapped);
    cudaHostAlloc(&m_x, (size_t) T * n_x * sizeof(float), cudaHostAllocMapped);
    cudaHostAlloc(&m_seq, sizeof(uint32_t), cudaHostAllocMapped);
    cudaHostAlloc(&m_strong, (size_t) T * k, cudaHostAllocMapped);
    *m_seq = 0;

    inkling2_route(d_lg, d_b, E, k, scale, d_ids, d_wts, T, nullptr, d_pen);
    const bool rp = inkling2_route_publish(d_lg, d_b, E, k, scale, d_ids2, d_wts2, T, nullptr, d_pen, d_x, n_x,
                                           m_ids, m_x, m_seq, d_cnt, m_strong, margin);
    uint8_t* d_mark = nullptr;
    cudaMalloc(&d_mark, E);
    cudaMemset(d_mark, 0, E);
    inkling2_strong_mark(d_lg, d_b, E, k, T, margin, d_mark, nullptr);
    cudaDeviceSynchronize();

    std::vector<int32_t> ids1((size_t) T * k), ids2((size_t) T * k);
    std::vector<float> wts1((size_t) T * k), wts2((size_t) T * k);
    std::vector<uint8_t> mark(E);
    cudaMemcpy(ids1.data(), d_ids, ids1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ids2.data(), d_ids2, ids2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(wts1.data(), d_wts, wts1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(wts2.data(), d_wts2, wts2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(mark.data(), d_mark, E, cudaMemcpyDeviceToHost);

    // CPU reference
    std::vector<int32_t> ref_ids((size_t) T * k);
    std::vector<double> ref_wts((size_t) T * k);
    std::vector<uint8_t> ref_mark(E, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> ord(E), uord(E);
        std::vector<double> pr(E);
        for (int e = 0; e < E; ++e) {
            pr[e] = 1.0 / (1.0 + std::exp(-(double) h_lg[(size_t) t * E + e]));
            const double u = pr[e] + (double) h_b[e];
            uord[e] = {u, e};
            ord[e] = {u - (double) h_pen[e], e};
        }
        auto cmp = [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
        std::sort(ord.begin(), ord.end(), cmp);
        std::sort(uord.begin(), uord.end(), cmp);
        double wsum = 0.0;
        for (int j = 0; j < k; ++j) {
            ref_ids[(size_t) t * k + j] = ord[j].second;
            wsum += pr[ord[j].second];
        }
        for (int j = 0; j < k; ++j) ref_wts[(size_t) t * k + j] = pr[ord[j].second] * (scale / std::max(wsum, 1e-20));
        const double kth1 = uord[k].first;
        for (int j = 0; j < k; ++j)
            if (uord[j].first - kth1 > margin) ref_mark[uord[j].second] = 1;
    }

    std::vector<uint8_t> ref_strong((size_t) T * k, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<bool> chosen(E, false);
        for (int j = 0; j < k; ++j) chosen[ref_ids[(size_t) t * k + j]] = true;
        double r7 = -1e30;
        for (int e = 0; e < E; ++e) {
            if (chosen[e] || h_pen[e] > 0.0f) continue;
            const double p = 1.0 / (1.0 + std::exp(-(double) h_lg[(size_t) t * E + e]));
            const double s = p + h_b[e];
            if (s > r7) r7 = s;
        }
        for (int j = 0; j < k; ++j) {
            const int e = ref_ids[(size_t) t * k + j];
            const double p = 1.0 / (1.0 + std::exp(-(double) h_lg[(size_t) t * E + e]));
            const double s = p + h_b[e] - h_pen[e];
            ref_strong[(size_t) t * k + j] = (h_pen[e] > 0.0f || (s - r7 > margin)) ? 1u : 0u;
        }
    }
    std::vector<uint8_t> got_strong(m_strong, m_strong + T * k);

    check_bool("route ids match CPU ref & route_publish", rp && ids1 == ref_ids && ids2 == ref_ids && *m_seq == 1u);
    check_tol("route weights match CPU ref", wts1, ref_wts, 1e-5);
    check_bool("route_publish weights & mapped x bitwise match", wts1 == wts2 && std::memcmp(m_x, h_x.data(), h_x.size() * 4) == 0);
    check_bool("route_publish strong flags match CPU ref", got_strong == ref_strong);
    check_bool("strong_mark matches CPU ref", mark == ref_mark);

    // Logit softcap + attn_gate_mul
    std::vector<float> h_sc(4096), h_gt(4096);
    for (float& v : h_sc) v = dist(rng) * 20.0f;
    for (float& v : h_gt) v = dist(rng);
    float *d_sc = gpu_alloc_copy(h_sc), *d_gt = gpu_alloc_copy(h_gt);
    inkling2_logit_softcap(d_sc, (int64_t) h_sc.size(), 30.0f, nullptr);
    inkling2_attn_gate_mul(d_sc, d_gt, (int) h_sc.size(), nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got_sc(h_sc.size());
    cudaMemcpy(got_sc.data(), d_sc, got_sc.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<double> ref_sc(h_sc.size());
    for (size_t i = 0; i < h_sc.size(); ++i)
        ref_sc[i] = (30.0 * std::tanh((double) h_sc[i] / 30.0)) / (1.0 + std::exp(-(double) h_gt[i]));
    check_tol("logit_softcap + attn_gate_mul", got_sc, ref_sc, 1e-5);

    cudaFree(d_lg);
    cudaFree(d_b);
    cudaFree(d_pen);
    cudaFree(d_x);
    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_ids2);
    cudaFree(d_wts2);
    cudaFree(d_cnt);
    cudaFree(d_mark);
    cudaFree(d_sc);
    cudaFree(d_gt);
    cudaFreeHost(m_ids);
    cudaFreeHost(m_x);
    cudaFreeHost(m_seq);
    cudaFreeHost(m_strong);
}

void test_dspark_kernels(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 1. DFlare mix_rmsnorm (rows=5, n_taps=8, n=512)
    {
        const int rows = 5, taps = 8, n = 512;
        const float eps = 1e-6f;
        std::vector<float> h_t((size_t) rows * taps * n), h_a(taps), h_w(n);
        for (float& v : h_t) v = dist(rng);
        for (float& v : h_a) v = dist(rng) * 0.25f + 0.125f;
        for (float& v : h_w) v = 0.5f + std::fabs(dist(rng));
        float *d_t = gpu_alloc_copy(h_t), *d_a = gpu_alloc_copy(h_a), *d_w = gpu_alloc_copy(h_w), *d_o = nullptr;
        cudaMalloc(&d_o, (size_t) rows * n * sizeof(float));
        inkling2_dflare_mix_norm(d_t, d_a, d_w, d_o, rows, taps, n, eps, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) rows * n);
        cudaMemcpy(got.data(), d_o, got.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<double> ref((size_t) rows * n);
        for (int r = 0; r < rows; ++r) {
            std::vector<double> mx(n, 0.0);
            double s2 = 0.0;
            for (int j = 0; j < n; ++j) {
                for (int t = 0; t < taps; ++t) mx[j] += (double) h_a[t] * h_t[((size_t) r * taps + t) * n + j];
                s2 += mx[j] * mx[j];
            }
            const double ir = 1.0 / std::sqrt(s2 / n + eps);
            for (int j = 0; j < n; ++j) ref[(size_t) r * n + j] = mx[j] * ir * h_w[j];
        }
        check_tol("dflare_mix_norm (5x8x512)", got, ref, 1e-5);
        cudaFree(d_t); cudaFree(d_a); cudaFree(d_w); cudaFree(d_o);
    }

    // 2. Markov RNN inputs + gates + vec_add2
    {
        const int rank = 256, n = 512, vocab = 64, tok = 37;
        std::vector<float> h_st(rank), h_hid(n), h_frnn(n), h_proj(3 * rank), h_bias(3 * rank);
        std::vector<uint16_t> h_w1((size_t) vocab * rank);
        for (float& v : h_st) v = dist(rng);
        for (float& v : h_hid) v = dist(rng);
        for (float& v : h_frnn) v = dist(rng);
        for (float& v : h_proj) v = dist(rng);
        for (float& v : h_bias) v = dist(rng);
        for (uint16_t& u : h_w1) {
            const float f = dist(rng);
            uint32_t b = 0;
            std::memcpy(&b, &f, 4);
            u = (uint16_t) (b >> 16);
        }
        int32_t h_tok = tok;
        int32_t* d_tok = nullptr;
        cudaMalloc(&d_tok, sizeof(int32_t));
        cudaMemcpy(d_tok, &h_tok, sizeof(int32_t), cudaMemcpyHostToDevice);
        uint16_t* d_w1 = nullptr;
        cudaMalloc(&d_w1, h_w1.size() * 2);
        cudaMemcpy(d_w1, h_w1.data(), h_w1.size() * 2, cudaMemcpyHostToDevice);
        float *d_st = gpu_alloc_copy(h_st), *d_hid = gpu_alloc_copy(h_hid), *d_frnn = gpu_alloc_copy(h_frnn);
        float *d_proj = gpu_alloc_copy(h_proj), *d_bias = gpu_alloc_copy(h_bias);
        float *d_inp = nullptr, *d_lat = nullptr, *d_add = nullptr;
        cudaMalloc(&d_inp, (size_t) (2 * rank + 2 * n) * 4);
        cudaMalloc(&d_lat, (size_t) rank * 4);
        cudaMalloc(&d_add, (size_t) n * 4);

        inkling2_markov_rnn_inputs(d_st, d_tok, d_w1, d_hid, d_frnn, d_inp, rank, n, nullptr);
        inkling2_markov_rnn_gates(d_proj, d_bias, d_st, d_lat, rank, nullptr);
        inkling2_vec_add2(d_hid, d_frnn, d_hid, d_add, n, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> got_inp(2 * rank + 2 * n), got_st(rank), got_lat(rank), got_add(n);
        cudaMemcpy(got_inp.data(), d_inp, got_inp.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_st.data(), d_st, got_st.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_lat.data(), d_lat, got_lat.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_add.data(), d_add, got_add.size() * 4, cudaMemcpyDeviceToHost);

        std::vector<double> ref_inp(2 * rank + 2 * n), ref_st(rank), ref_lat(rank), ref_add(n);
        for (int i = 0; i < rank; ++i) {
            ref_inp[i] = h_st[i];
            uint32_t b = (uint32_t) h_w1[(size_t) tok * rank + i] << 16;
            float f = 0;
            std::memcpy(&f, &b, 4);
            ref_inp[rank + i] = f;
            const double g = 1.0 / (1.0 + std::exp(-(double) (h_proj[i] + h_bias[i])));
            const double c = std::tanh((double) (h_proj[rank + i] + h_bias[rank + i]));
            const double o = std::tanh((double) (h_proj[2 * rank + i] + h_bias[2 * rank + i]));
            ref_st[i] = g * h_st[i] + (1.0 - g) * c;
            ref_lat[i] = o;
        }
        for (int i = 0; i < n; ++i) {
            ref_inp[2 * rank + i] = h_hid[i];
            ref_inp[2 * rank + n + i] = h_frnn[i];
            ref_add[i] = 2.0 * (double) h_hid[i] + (double) h_frnn[i];
        }
        check_tol("markov_rnn_inputs", got_inp, ref_inp, 1e-6);
        check_tol("markov_rnn_gates state", got_st, ref_st, 1e-6);
        check_tol("markov_rnn_gates latent", got_lat, ref_lat, 1e-6);
        check_tol("vec_add2", got_add, ref_add, 1e-6);

        cudaFree(d_tok); cudaFree(d_w1); cudaFree(d_st); cudaFree(d_hid); cudaFree(d_frnn);
        cudaFree(d_proj); cudaFree(d_bias); cudaFree(d_inp); cudaFree(d_lat); cudaFree(d_add);
    }

    // 3. Non-causal GQA attention without sinks / rel_bias (both SWA and Global split-KV)
    {
        const int H = 48, Hkv = 8, D = 128, pos0 = 20, T = 8, kv_len = pos0 + T;
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> h_Q((size_t) T * H * D), h_K((size_t) kv_len * Hkv * D), h_V((size_t) kv_len * Hkv * D);
        for (float& v : h_Q) v = dist(rng) * 0.4f;
        for (float& v : h_K) v = dist(rng) * 0.4f;
        for (float& v : h_V) v = dist(rng) * 0.4f;
        float *d_Q = gpu_alloc_copy(h_Q), *d_K = gpu_alloc_copy(h_K), *d_V = gpu_alloc_copy(h_V);
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        const int64_t kv_rows = 64;
        cudaMalloc(&d_kc, (size_t) kv_rows * Hkv * D * 2);
        cudaMalloc(&d_vc, (size_t) kv_rows * Hkv * D * 2);
        inkling2_kv_store(d_K, d_V, d_kc, d_vc, kv_len, Hkv, D, kv_rows, false, 0, nullptr, nullptr);
        float *d_out1 = nullptr, *d_out4 = nullptr, *d_part = nullptr;
        cudaMalloc(&d_out1, (size_t) T * H * D * 4);
        cudaMalloc(&d_out4, (size_t) T * H * D * 4);
        cudaMalloc(&d_part, inkling2_attend_scratch_bytes(H, D, 4, T));

        inkling2_attend_w(d_Q, nullptr, nullptr, nullptr, d_kc, d_vc, kv_rows, H, Hkv, D, 0, 0, 0,
                          scale, d_out1, nullptr, 1, pos0, T, nullptr, nullptr, true);
        inkling2_attend_w(d_Q, nullptr, nullptr, nullptr, d_kc, d_vc, kv_rows, H, Hkv, D, 0, 0, 0,
                          scale, d_out4, d_part, 4, pos0, T, nullptr, nullptr, true);
        cudaDeviceSynchronize();
        std::vector<float> got1((size_t) T * H * D), got4((size_t) T * H * D);
        cudaMemcpy(got1.data(), d_out1, got1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got4.data(), d_out4, got4.size() * 4, cudaMemcpyDeviceToHost);

        std::vector<double> ref((size_t) T * H * D, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                const int kvh = h / (H / Hkv);
                std::vector<double> sc(kv_len);
                double mx = -1e300;
                for (int j = 0; j < kv_len; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += (double) h_Q[((size_t) t * H + h) * D + d] * (double) h_K[((size_t) j * Hkv + kvh) * D + d];
                    sc[j] = dot * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0.0;
                for (int j = 0; j < kv_len; ++j) {
                    sc[j] = std::exp(sc[j] - mx);
                    sum += sc[j];
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < kv_len; ++j) acc += sc[j] * (double) h_V[((size_t) j * Hkv + kvh) * D + d];
                    ref[((size_t) t * H + h) * D + d] = acc / sum;
                }
            }
        }
        check_tol("attend non_causal global (no sinks, chunks=1)", got1, ref, 2e-3);
        check_tol("attend non_causal global (no sinks, chunks=4)", got4, ref, 2e-3);
        std::vector<double> ref4(got1.begin(), got1.end());
        check_tol("attend non_causal global chunks=4 vs chunks=1", got4, ref4, 1e-5);

        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_kc); cudaFree(d_vc);
        cudaFree(d_out1); cudaFree(d_out4); cudaFree(d_part);
    }

    // 4. Tensor-Core FlashAttention prefill (T=37 partial tile, GQA=6, Global & SWA wrap-around, rel_bias + sinks)
    for (int swa_mode = 0; swa_mode < 2; ++swa_mode) {
        const bool swa = swa_mode == 1;
        const int H = 48, Hkv = 8, D = 128, n_rel = 16;
        const int pos0 = swa ? 140 : 200, T = 37, kv_len = pos0 + T;
        const int window = swa ? 64 : 0;
        const int n_extent = swa ? 64 : 96;
        const int64_t kv_rows = swa ? 128 : 512;
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> h_Q((size_t) T * H * D), h_R((size_t) T * H * n_rel), h_sinks((size_t) T * H);
        std::vector<float> h_rb((size_t) n_extent * n_rel);
        std::vector<float> h_K((size_t) kv_len * Hkv * D), h_V((size_t) kv_len * Hkv * D);
        for (float& v : h_Q) v = dist(rng) * 0.4f;
        for (float& v : h_R) v = dist(rng) * 0.3f;
        for (float& v : h_sinks) v = dist(rng) * 0.5f;
        for (float& v : h_rb) v = dist(rng) * 0.25f;
        for (float& v : h_K) v = dist(rng) * 0.4f;
        for (float& v : h_V) v = dist(rng) * 0.4f;

        float *d_Q = gpu_alloc_copy(h_Q), *d_R = gpu_alloc_copy(h_R), *d_sinks = gpu_alloc_copy(h_sinks);
        float *d_rb = gpu_alloc_copy(h_rb), *d_K = gpu_alloc_copy(h_K), *d_V = gpu_alloc_copy(h_V);
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        cudaMalloc(&d_kc, (size_t) kv_rows * Hkv * D * 2);
        cudaMalloc(&d_vc, (size_t) kv_rows * Hkv * D * 2);
        inkling2_kv_store(d_K, d_V, d_kc, d_vc, kv_len, Hkv, D, kv_rows, swa, 0, nullptr, nullptr);
        float* d_out = nullptr;
        cudaMalloc(&d_out, (size_t) T * H * D * 4);

        inkling2_attend_w(d_Q, d_R, d_sinks, d_rb, d_kc, d_vc, kv_rows, H, Hkv, D, n_rel, n_extent, window,
                          scale, d_out, nullptr, 1, pos0, T, nullptr, nullptr, false);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) T * H * D);
        cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);

        std::vector<double> ref((size_t) T * H * D, 0.0);
        for (int t = 0; t < T; ++t) {
            const int64_t pq = pos0 + t;
            const int64_t j_lo = (window > 0 && pq - window + 1 > 0) ? (pq - window + 1) : 0;
            const int64_t j_end = pq + 1;
            for (int h = 0; h < H; ++h) {
                const int kvh = h / (H / Hkv);
                double mx = (double) h_sinks[(size_t) t * H + h];
                std::vector<double> sc((size_t) (j_end - j_lo));
                for (int64_t j = j_lo; j < j_end; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += (double) h_Q[((size_t) t * H + h) * D + d] * (double) h_K[((size_t) j * Hkv + kvh) * D + d];
                    double s_val = dot * scale;
                    const int64_t dd = pq - j;
                    if (dd >= 0 && dd < n_extent) {
                        for (int f = 0; f < n_rel; ++f)
                            s_val += (double) h_R[((size_t) t * H + h) * n_rel + f] * (double) h_rb[(size_t) dd * n_rel + f];
                    }
                    sc[(size_t) (j - j_lo)] = s_val;
                    if (s_val > mx) mx = s_val;
                }
                double sum = std::exp((double) h_sinks[(size_t) t * H + h] - mx);
                for (double& sv : sc) {
                    sv = std::exp(sv - mx);
                    sum += sv;
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int64_t j = j_lo; j < j_end; ++j)
                        acc += sc[(size_t) (j - j_lo)] * (double) h_V[((size_t) j * Hkv + kvh) * D + d];
                    ref[((size_t) t * H + h) * D + d] = acc / sum;
                }
            }
        }
        check_tol(swa ? "attend prefill MMA SWA wrap (T=37)" : "attend prefill MMA global (T=37)", got, ref, 2e-3);

        cudaFree(d_Q); cudaFree(d_R); cudaFree(d_sinks); cudaFree(d_rb);
        cudaFree(d_K); cudaFree(d_V); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out);
    }

    // Fallback generic kernel + split-KV reduce parity at upper head-dim bound D = 256 (chunks=1 and chunks=4, with sinks + rel_bias)
    {
        const int H = 4, Hkv = 2, D = 256, T = 3, kv_rows = 32, n_rel = 4, n_extent = 16;
        const int64_t pos0 = 20;
        const float scale = 1.0f / std::sqrt((float) D);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::vector<float> h_Q((size_t) T * H * D), h_R((size_t) T * H * n_rel), h_sinks((size_t) T * H);
        std::vector<float> h_rb((size_t) n_extent * n_rel);
        std::vector<float> h_K((size_t) (pos0 + T) * Hkv * D), h_V((size_t) (pos0 + T) * Hkv * D);
        for (float& v : h_Q) v = dist(rng);
        for (float& v : h_R) v = dist(rng);
        for (float& v : h_sinks) v = dist(rng);
        for (float& v : h_rb) v = dist(rng);
        for (float& v : h_K) v = dist(rng);
        for (float& v : h_V) v = dist(rng);
        std::vector<uint16_t> h_kc((size_t) kv_rows * Hkv * D, 0), h_vc((size_t) kv_rows * Hkv * D, 0);
        for (int64_t j = 0; j < pos0 + T; ++j) {
            for (int i = 0; i < Hkv * D; ++i) {
                __half hk = __float2half(h_K[(size_t) j * Hkv * D + i]);
                __half hv = __float2half(h_V[(size_t) j * Hkv * D + i]);
                std::memcpy(&h_kc[(size_t) j * Hkv * D + i], &hk, 2);
                std::memcpy(&h_vc[(size_t) j * Hkv * D + i], &hv, 2);
                h_K[(size_t) j * Hkv * D + i] = __half2float(hk);
                h_V[(size_t) j * Hkv * D + i] = __half2float(hv);
            }
        }
        std::vector<double> ref((size_t) T * H * D, 0.0);
        for (int t = 0; t < T; ++t) {
            const int64_t pq = pos0 + t;
            for (int h = 0; h < H; ++h) {
                const int kvh = h / (H / Hkv);
                std::vector<double> sc((size_t) (pq + 1));
                double mx = (double) h_sinks[(size_t) t * H + h];
                for (int64_t j = 0; j <= pq; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += (double) h_Q[((size_t) t * H + h) * D + d] * (double) h_K[((size_t) j * Hkv + kvh) * D + d];
                    double s_val = dot * scale;
                    const int64_t dd = pq - j;
                    if (dd >= 0 && dd < n_extent) {
                        for (int f = 0; f < n_rel; ++f)
                            s_val += (double) h_R[((size_t) t * H + h) * n_rel + f] * (double) h_rb[(size_t) dd * n_rel + f];
                    }
                    sc[(size_t) j] = s_val;
                    if (s_val > mx) mx = s_val;
                }
                double sum = std::exp((double) h_sinks[(size_t) t * H + h] - mx);
                for (double& sv : sc) { sv = std::exp(sv - mx); sum += sv; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int64_t j = 0; j <= pq; ++j)
                        acc += sc[(size_t) j] * (double) h_V[((size_t) j * Hkv + kvh) * D + d];
                    ref[((size_t) t * H + h) * D + d] = acc / sum;
                }
            }
        }
        float *d_Q = nullptr, *d_R = nullptr, *d_sinks = nullptr, *d_rb = nullptr, *d_out = nullptr, *d_part = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        cudaMalloc(&d_Q, h_Q.size() * sizeof(float));
        cudaMalloc(&d_R, h_R.size() * sizeof(float));
        cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float));
        cudaMalloc(&d_rb, h_rb.size() * sizeof(float));
        cudaMalloc(&d_kc, h_kc.size() * sizeof(uint16_t));
        cudaMalloc(&d_vc, h_vc.size() * sizeof(uint16_t));
        cudaMalloc(&d_out, (size_t) T * H * D * sizeof(float));
        cudaMalloc(&d_part, (size_t) 4 * T * H * (D + 2) * sizeof(float));
        cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        for (int chunks : {1, 4}) {
            inkling2_attend_w(d_Q, d_R, d_sinks, d_rb, d_kc, d_vc, kv_rows, H, Hkv, D, n_rel, n_extent, 0, scale,
                              d_out, chunks > 1 ? d_part : nullptr, chunks, pos0, T, nullptr, nullptr, false);
            cudaDeviceSynchronize();
            std::vector<float> got((size_t) T * H * D);
            cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            check_tol(chunks == 1 ? "attend_gen D=256 (chunks=1, sinks+rb)" : "attend_gen+reduce D=256 (chunks=4, sinks+rb)", got, ref, 1e-4);
        }
        cudaFree(d_Q); cudaFree(d_R); cudaFree(d_sinks); cudaFree(d_rb);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out); cudaFree(d_part);
    }

    for (int bad_D : {0, 257}) {
        bool threw = false;
        try {
            inkling2_attend_w(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, 4, 2, bad_D, 0, 0, 0, 1.0f,
                              nullptr, nullptr, 1, 0, 1, nullptr, nullptr, false);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        std::printf("  %-36s %s\n", bad_D == 0 ? "attend_w reject D=0" : "attend_w reject D=257", threw ? "PASS" : "FAIL");
        if (!threw) ++g_fail;
    }

    // 5. Shared-KV multi-T decode MMA exhaustive parity:
    //    - G=6 (T=1,2,3,5,6,8 -> NW=1,2,3), G=4 (T=5 -> NW=2), G=8 (T=7 -> NW=4)
    //    - pos0=1500 > n_extent=1024 with chunks=64 (exercises both rel_active=false and rel_active=true chunks)
    //    - CUDA-graph dynamic gpos != nullptr (pos0=0, *d_gpos=actual_pos)
    //    - NaN-poisoned partials with short sequence pos0=20 < chunks=64 (verifies empty chunks initialize -INF, 0)
    //    - Non-causal DSpark (T=8, chunks=64, no sinks/rel_bias) and SWA wrap-around (causal & non-causal)
    {
        struct Case {
            const char* name;
            int H, Hkv, T, chunks, pos0, window, n_rel, n_extent, kv_rows;
            bool non_causal, use_sinks, use_gpos, poison_part;
        };
        const Case cases[] = {
            {"decode MMA G6 T=1 ch=64 (rel+sink)",          48, 8, 1, 64, 1500,  0, 16, 1024, 1600, false, true,  false, true},
            {"decode MMA G6 T=2 ch=64 (rel+sink)",          48, 8, 2, 64, 1500,  0, 16, 1024, 1600, false, true,  false, true},
            {"decode MMA G6 T=3 ch=64 (rel+sink)",          48, 8, 3, 64, 1500,  0, 16, 1024, 1600, false, true,  false, true},
            {"decode MMA G6 T=5 ch=64 (rel+sink)",          48, 8, 5, 64, 1500,  0, 16, 1024, 1600, false, true,  false, true},
            {"decode MMA G6 T=6 ch=64 (rel+sink)",          48, 8, 6, 64, 1500,  0, 16, 1024, 1600, false, true,  false, true},
            {"decode MMA G6 T=8 ch=64 (rel+sink)",          48, 8, 8, 64, 1500,  0, 16, 1024, 1600, false, true,  false, true},
            {"decode MMA G6 T=4 ch=64 gpos (CUDA graph)",   48, 8, 4, 64, 1500,  0, 16, 1024, 1600, false, true,  true,  true},
            {"decode MMA G6 T=3 pos0=20 ch=64 (NaN part)",  48, 8, 3, 64,   20,  0, 16,   64,  128, false, true,  false, true},
            {"decode MMA G6 T=8 ch=64 non-causal DSpark",   48, 8, 8, 64, 1500,  0,  0,    0, 1600, true,  false, false, true},
            {"decode MMA G6 T=6 SWA wrap causal ch=1",      48, 8, 6,  1,  140, 64, 16,   64,  128, false, true,  false, false},
            {"decode MMA G6 T=6 SWA wrap causal ch=16",     48, 8, 6, 16,  140, 64, 16,   64,  128, false, true,  false, true},
            {"decode MMA G6 T=3 SWA short ch=16 (NaN)",     48, 8, 3, 16,   10, 64, 16,   64,  128, false, true,  false, true},
            {"decode MMA G6 T=8 SWA wrap non-causal ch=1",  48, 8, 8,  1,  140, 64,  0,    0,  128, true,  false, false, false},
            {"decode MMA G6 T=8 SWA wrap non-causal ch=8",  48, 8, 8,  8,  140, 64,  0,    0,  128, true,  false, false, true},
            {"decode MMA G4 T=5 ch=8 (NW=2)",               16, 4, 5,  8,  300,  0, 16,  128,  400, false, true,  false, true},
            {"decode MMA G8 T=7 ch=8 (NW=4)",               32, 4, 7,  8,  300,  0, 16,  128,  400, false, true,  false, true},
        };
        const int D = 128;
        const float scale = 1.0f / std::sqrt((float) D);
        std::uniform_real_distribution<float> udist(-0.35f, 0.35f);
        for (const Case& c : cases) {
            const int kv_len = c.pos0 + c.T;
            std::vector<float> h_Q((size_t) c.T * c.H * D);
            std::vector<float> h_K((size_t) kv_len * c.Hkv * D), h_V((size_t) kv_len * c.Hkv * D);
            std::vector<float> h_R((size_t) c.T * c.H * std::max(1, c.n_rel));
            std::vector<float> h_sinks((size_t) c.T * c.H);
            std::vector<float> h_rb((size_t) std::max(1, c.n_extent) * std::max(1, c.n_rel));
            for (float& v : h_Q) v = udist(rng);
            for (float& v : h_K) v = udist(rng);
            for (float& v : h_V) v = udist(rng);
            for (float& v : h_R) v = udist(rng) * 0.5f;
            for (float& v : h_sinks) v = udist(rng);
            for (float& v : h_rb) v = udist(rng) * 0.4f;

            // Round K, V through FP16 for exact CPU reference matching KV cache contents
            std::vector<float> h_K16(h_K.size()), h_V16(h_V.size());
            for (size_t i = 0; i < h_K.size(); ++i) {
                h_K16[i] = __half2float(__float2half(h_K[i]));
                h_V16[i] = __half2float(__float2half(h_V[i]));
            }

            float *d_Q = gpu_alloc_copy(h_Q), *d_K = gpu_alloc_copy(h_K), *d_V = gpu_alloc_copy(h_V);
            float *d_R = c.n_rel > 0 ? gpu_alloc_copy(h_R) : nullptr;
            float *d_sinks = c.use_sinks ? gpu_alloc_copy(h_sinks) : nullptr;
            float *d_rb = c.n_rel > 0 ? gpu_alloc_copy(h_rb) : nullptr;
            uint16_t *d_kc = nullptr, *d_vc = nullptr;
            cudaMalloc(&d_kc, (size_t) c.kv_rows * c.Hkv * D * 2);
            cudaMalloc(&d_vc, (size_t) c.kv_rows * c.Hkv * D * 2);
            inkling2_kv_store(d_K, d_V, d_kc, d_vc, kv_len, c.Hkv, D, c.kv_rows, c.window > 0, 0, nullptr, nullptr);
            float *d_out = nullptr, *d_part = nullptr;
            cudaMalloc(&d_out, (size_t) c.T * c.H * D * 4);
            if (c.chunks > 1) {
                const size_t pn = (size_t) c.T * c.H * c.chunks * (D + 2);
                cudaMalloc(&d_part, pn * 4);
                if (c.poison_part) {
                    std::vector<float> nans(pn, std::numeric_limits<float>::quiet_NaN());
                    cudaMemcpy(d_part, nans.data(), pn * 4, cudaMemcpyHostToDevice);
                }
            }
            int64_t* d_gpos = nullptr;
            if (c.use_gpos) {
                const int64_t gp = c.pos0;
                cudaMalloc(&d_gpos, sizeof(int64_t));
                cudaMemcpy(d_gpos, &gp, sizeof(int64_t), cudaMemcpyHostToDevice);
            }

            inkling2_attend_w(d_Q, d_R, d_sinks, d_rb, d_kc, d_vc, c.kv_rows, c.H, c.Hkv, D, c.n_rel, c.n_extent,
                              c.window, scale, d_out, d_part, c.chunks, c.use_gpos ? 0 : c.pos0, c.T, nullptr, d_gpos,
                              c.non_causal);
            cudaDeviceSynchronize();
            std::vector<float> got((size_t) c.T * c.H * D);
            cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);

            // Spot-check all T rows and first 2 KV groups (sufficient & keeps test < 0.2s)
            const int gqa = c.H / c.Hkv;
            const int check_h = std::min(c.H, 2 * gqa);
            std::vector<float> got_sub;
            std::vector<double> ref_sub;
            got_sub.reserve((size_t) c.T * check_h * D);
            ref_sub.reserve((size_t) c.T * check_h * D);
            for (int t = 0; t < c.T; ++t) {
                const int64_t pq = c.pos0 + t;
                const int64_t anchor_lo = c.non_causal ? c.pos0 : pq;
                const int64_t j_lo = (c.window > 0 && anchor_lo - c.window + 1 > 0) ? (anchor_lo - c.window + 1) : 0;
                const int64_t j_end = c.non_causal ? (c.pos0 + c.T) : (pq + 1);
                for (int h = 0; h < check_h; ++h) {
                    const int kvh = h / gqa;
                    double mx = c.use_sinks ? (double) h_sinks[(size_t) t * c.H + h] : -1e300;
                    std::vector<double> sc((size_t) (j_end - j_lo));
                    for (int64_t j = j_lo; j < j_end; ++j) {
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d)
                            dot += (double) h_Q[((size_t) t * c.H + h) * D + d] *
                                   (double) h_K16[((size_t) j * c.Hkv + kvh) * D + d];
                        double sv = dot * scale;
                        if (c.n_rel > 0 && c.n_extent > 0) {
                            const int64_t dd = pq - j;
                            if (dd >= 0 && dd < c.n_extent) {
                                for (int f = 0; f < c.n_rel; ++f)
                                    sv += (double) h_R[((size_t) t * c.H + h) * c.n_rel + f] *
                                          (double) h_rb[(size_t) dd * c.n_rel + f];
                            }
                        }
                        sc[(size_t) (j - j_lo)] = sv;
                        if (sv > mx) mx = sv;
                    }
                    double sum = c.use_sinks ? std::exp((double) h_sinks[(size_t) t * c.H + h] - mx) : 0.0;
                    for (double& sv : sc) {
                        sv = std::exp(sv - mx);
                        sum += sv;
                    }
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int64_t j = j_lo; j < j_end; ++j)
                            acc += sc[(size_t) (j - j_lo)] * (double) h_V16[((size_t) j * c.Hkv + kvh) * D + d];
                        got_sub.push_back(got[((size_t) t * c.H + h) * D + d]);
                        ref_sub.push_back(acc / sum);
                    }
                }
            }
            check_tol(c.name, got_sub, ref_sub, 2e-4);

            cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V);
            if (d_R) cudaFree(d_R);
            if (d_sinks) cudaFree(d_sinks);
            if (d_rb) cudaFree(d_rb);
            cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out);
            if (d_part) cudaFree(d_part);
            if (d_gpos) cudaFree(d_gpos);
        }
    }
}

static void bench_decode_attention() {
    const int H = 48, Hkv = 8, D = 128, n_rel = 16, n_extent = 1024, max_T = 8, chunks = 64;
    const int64_t kv_rows = 524288;
    const size_t kv_bytes = (size_t) kv_rows * Hkv * D * sizeof(uint16_t);
    uint16_t *d_kc = nullptr, *d_vc = nullptr;
    float *d_Q = nullptr, *d_R = nullptr, *d_sinks = nullptr, *d_rb = nullptr, *d_out = nullptr, *d_part = nullptr;
    if (cudaMalloc(&d_kc, kv_bytes) != cudaSuccess || cudaMalloc(&d_vc, kv_bytes) != cudaSuccess) {
        std::printf("bench: insufficient VRAM for 512K KV (%zu MiB x 2)\n", kv_bytes >> 20);
        return;
    }
    cudaMemset(d_kc, 0x3c, kv_bytes);
    cudaMemset(d_vc, 0x3c, kv_bytes);
    cudaMalloc(&d_Q, (size_t) max_T * H * D * sizeof(float));
    cudaMalloc(&d_R, (size_t) max_T * H * n_rel * sizeof(float));
    cudaMalloc(&d_sinks, (size_t) max_T * H * sizeof(float));
    cudaMalloc(&d_rb, (size_t) n_extent * n_rel * sizeof(float));
    cudaMalloc(&d_out, (size_t) max_T * H * D * sizeof(float));
    cudaMalloc(&d_part, (size_t) max_T * H * chunks * (D + 2) * sizeof(float));
    cudaMemset(d_Q, 0, (size_t) max_T * H * D * sizeof(float));
    cudaMemset(d_R, 0, (size_t) max_T * H * n_rel * sizeof(float));
    cudaMemset(d_sinks, 0, (size_t) max_T * H * sizeof(float));
    cudaMemset(d_rb, 0, (size_t) n_extent * n_rel * sizeof(float));

    const float scale = 1.0f / std::sqrt((float) D);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    auto measure = [&](const char* label, int64_t pos0, int T, int ch, int win, bool nc, int reps) {
        const float* R = nc ? nullptr : d_R;
        const float* sk = nc ? nullptr : d_sinks;
        const float* rb = nc ? nullptr : d_rb;
        const int nr = nc ? 0 : n_rel;
        const int ne = nc ? 0 : n_extent;
        const int64_t kvr = win > 0 ? 1536 : kv_rows;
        for (int i = 0; i < 3; ++i)
            inkling2_attend_w(d_Q, R, sk, rb, d_kc, d_vc, kvr, H, Hkv, D, nr, ne, win, scale, d_out,
                              ch > 1 ? d_part : nullptr, ch, pos0, T, nullptr, nullptr, nc);
        cudaDeviceSynchronize();
        cudaEventRecord(ev0);
        for (int i = 0; i < reps; ++i)
            inkling2_attend_w(d_Q, R, sk, rb, d_kc, d_vc, kvr, H, Hkv, D, nr, ne, win, scale, d_out,
                              ch > 1 ? d_part : nullptr, ch, pos0, T, nullptr, nullptr, nc);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        ms /= (float) reps;
        const double kv_gb = (double) (win > 0 ? win : (pos0 + T)) * Hkv * D * 4.0 / 1e9;
        std::printf("  %-34s T=%d ch=%2d : %6.3f ms/layer  (8L=%6.2f ms, eff_KV=%.0f GB/s)\n",
                    label, T, ch, ms, ms * 8.0f, kv_gb / (ms * 1e-3));
    };

    const char* m_env = std::getenv("STRATA_INKLING2_DECODE_MMA");
    const char* kt_env = std::getenv("STRATA_INKLING2_DECODE_KT");
    std::printf("=== Inkling 2 decode attention benchmark (DECODE_MMA=%s KT=%s) ===\n",
                m_env ? m_env : "1", kt_env ? kt_env : "16");
    for (int T : {1, 2, 3, 4, 6, 8}) measure("Global 400K trunk (causal+rel)", 409600, T, 64, 0, false, 15);
    measure("Global 400K DSpark (non-causal)", 409600, 8, 64, 0, true, 15);
    for (int T : {1, 2, 3, 4, 6, 8}) measure("Global 512K trunk (causal+rel)", 524280, T, 64, 0, false, 12);
    measure("Global 512K DSpark (non-causal)", 524280, 8, 64, 0, true, 12);
    for (int ch : {1, 4, 8, 16, 32}) {
        for (int T : {1, 2, 4, 8}) measure("SWA 1024 trunk (causal+rel)", 2048, T, ch, 1024, false, 50);
        measure("SWA 1024 DSpark (non-causal)", 2048, 8, ch, 1024, true, 50);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_Q); cudaFree(d_R);
    cudaFree(d_sinks); cudaFree(d_rb); cudaFree(d_out); cudaFree(d_part);
}

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("no CUDA device - skipping\n");
        return 77;
    }
    cudaSetDevice(0);
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_decode_attention();
        return 0;
    }
    std::mt19937 rng(42);
    test_attn_res_mix(rng);
    test_short_conv(rng);
    test_clip_tau_and_vnorm(rng);
    test_attention(rng);
    test_route_and_softcap(rng);
    test_dspark_kernels(rng);

    // Fused short_conv_pair, short_conv_mix_out, clip_tau_vnorm_kvstore, attn_gate_mul_quant, and q6k_mma
    {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        // 1. short_conv_pair vs two short_conv calls
        {
            const int T = 5, C = 1024, nc = 4;
            std::vector<float> c0(T * C), c1(T * C), w0(C * 4), w1(C * 4), s0(C * 3), s1(C * 3);
            for (float& v : c0) v = dist(rng);
            for (float& v : c1) v = dist(rng);
            for (float& v : w0) v = dist(rng) * 0.3f;
            for (float& v : w1) v = dist(rng) * 0.3f;
            for (float& v : s0) v = dist(rng);
            for (float& v : s1) v = dist(rng);
            float *dc0 = gpu_alloc_copy(c0), *dc1 = gpu_alloc_copy(c1), *dw0 = gpu_alloc_copy(w0), *dw1 = gpu_alloc_copy(w1);
            float *ds0 = gpu_alloc_copy(s0), *ds1 = gpu_alloc_copy(s1);
            float *rc0 = gpu_alloc_copy(c0), *rc1 = gpu_alloc_copy(c1), *rs0 = gpu_alloc_copy(s0), *rs1 = gpu_alloc_copy(s1);
            inkling2_short_conv(rc0, dw0, nullptr, rs0, rc0, T, C, nc, 0, nullptr, nullptr, nullptr);
            inkling2_short_conv(rc1, dw1, nullptr, rs1, rc1, T, C, nc, 0, nullptr, nullptr, nullptr);
            inkling2_short_conv_pair(dc0, dw0, ds0, nullptr, nullptr, dc1, dw1, ds1, nullptr, nullptr, T, C, nc, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> gc0(T * C), gc1(T * C), ec0(T * C), ec1(T * C), gs0(C * 3), gs1(C * 3), es0(C * 3), es1(C * 3);
            cudaMemcpy(gc0.data(), dc0, gc0.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gc1.data(), dc1, gc1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ec0.data(), rc0, ec0.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ec1.data(), rc1, ec1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gs0.data(), ds0, gs0.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gs1.data(), ds1, gs1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(es0.data(), rs0, es0.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(es1.data(), rs1, es1.size() * 4, cudaMemcpyDeviceToHost);
            check_bool("short_conv_pair bit-exact vs 2x short_conv",
                       gc0 == ec0 && gc1 == ec1 && gs0 == es0 && gs1 == es1);
            cudaFree(dc0); cudaFree(dc1); cudaFree(dw0); cudaFree(dw1); cudaFree(ds0); cudaFree(ds1);
            cudaFree(rc0); cudaFree(rc1); cudaFree(rs0); cudaFree(rs1);
        }

        // 2. short_conv_mix_out (add mode AND block-boundary push+replace mode)
        for (int blk_mode : {0, 1}) {
            const int T = 4, C = 4608, nc = 4, bs = 8, bi = 3;
            std::vector<float> cur(T * C), w(C * 4), st(C * 3), Rr(T * C), blk(T * bs * C, 0.0f);
            for (float& v : cur) v = dist(rng);
            for (float& v : w) v = dist(rng) * 0.25f;
            for (float& v : st) v = dist(rng);
            for (float& v : Rr) v = dist(rng);
            float *d_cur = gpu_alloc_copy(cur), *d_w = gpu_alloc_copy(w), *d_st = gpu_alloc_copy(st),
                  *d_R = gpu_alloc_copy(Rr), *d_blk = gpu_alloc_copy(blk);
            float *r_cur = gpu_alloc_copy(cur), *r_st = gpu_alloc_copy(st),
                  *r_R = gpu_alloc_copy(Rr), *r_blk = gpu_alloc_copy(blk);
            inkling2_short_conv_mix_out(d_cur, d_w, d_st, d_R, blk_mode ? d_blk : nullptr, T, C, nc, bi, bs, nullptr, nullptr, nullptr);
            inkling2_short_conv(r_cur, d_w, nullptr, r_st, r_cur, T, C, nc, 0, nullptr, nullptr, nullptr);
            if (blk_mode) inkling2_push_block(r_R, r_blk, T, C, bi, bs, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> gR(T * C), gblk(T * bs * C), gst(C * 3), ec(T * C), eblk(T * bs * C), est(C * 3);
            cudaMemcpy(gR.data(), d_R, gR.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gblk.data(), d_blk, gblk.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gst.data(), d_st, gst.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ec.data(), r_cur, ec.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(eblk.data(), r_blk, eblk.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(est.data(), r_st, est.size() * 4, cudaMemcpyDeviceToHost);
            std::vector<float> eR(T * C);
            for (size_t i = 0; i < eR.size(); ++i) eR[i] = blk_mode ? ec[i] : (Rr[i] + ec[i]);
            check_bool(blk_mode ? "short_conv_mix_out (block push+replace) bit-exact"
                                : "short_conv_mix_out (residual add) bit-exact",
                       gR == eR && gst == est && (!blk_mode || gblk == eblk));
            cudaFree(d_cur); cudaFree(d_w); cudaFree(d_st); cudaFree(d_R); cudaFree(d_blk);
            cudaFree(r_cur); cudaFree(r_st); cudaFree(r_R); cudaFree(r_blk);
        }

        // 3. clip_tau_vnorm_kvstore (both SWA and global+gpos) vs 5 unfused kernels
        for (int is_global : {0, 1}) {
            const int T = 4, H = 48, Hkv = 8, D = 128, nr = 16;
            const int64_t kv_rows = is_global ? 256 : 64, pos0 = is_global ? 200 : 62;
            const float qk_t = 22.627417f, rel_t = 4.0f, eps = 1e-6f, alpha = is_global ? 0.1f : 0.0f;
            std::vector<float> Q(T * H * D), R(T * H * nr), K(T * Hkv * D), V(T * Hkv * D), qs(H * D), rs(H * nr);
            for (float& v : Q) v = dist(rng) * 3.0f;
            for (float& v : R) v = dist(rng) * 2.0f;
            for (float& v : K) v = dist(rng) * 3.0f;
            for (float& v : V) v = dist(rng) * 2.0f;
            for (float& v : qs) v = 0.5f + 0.1f * dist(rng);
            for (float& v : rs) v = 0.5f + 0.1f * dist(rng);
            std::vector<uint16_t> zkv((size_t) kv_rows * Hkv * D, 0);
            float *dQ = gpu_alloc_copy(Q), *dR = gpu_alloc_copy(R), *dK = gpu_alloc_copy(K), *dV = gpu_alloc_copy(V),
                  *dqs = gpu_alloc_copy(qs), *drs = gpu_alloc_copy(rs);
            float *rQ = gpu_alloc_copy(Q), *rR = gpu_alloc_copy(R), *rK = gpu_alloc_copy(K), *rV = gpu_alloc_copy(V);
            uint16_t *dkc = gpu_alloc_copy(zkv), *dvc = gpu_alloc_copy(zkv), *rkc = gpu_alloc_copy(zkv), *rvc = gpu_alloc_copy(zkv);
            int64_t* dgpos = nullptr;
            if (is_global) { cudaMalloc(&dgpos, sizeof(int64_t)); cudaMemcpy(dgpos, &pos0, sizeof(int64_t), cudaMemcpyHostToDevice); }
            inkling2_clip_tau_vnorm_kvstore(dQ, dqs, dR, drs, dK, dV, dkc, dvc, T, H, Hkv, D, nr, qk_t, rel_t, eps,
                                            kv_rows, !is_global, is_global ? 0 : pos0, dgpos, 100, alpha, nullptr);
            inkling2_clip_and_tau(rQ, dqs, T, H, D, qk_t, is_global ? 0 : pos0, dgpos, 100, alpha, nullptr);
            inkling2_clip_and_tau(rK, nullptr, T, Hkv, D, qk_t, is_global ? 0 : pos0, dgpos, 1, 0.0f, nullptr);
            inkling2_v_rms_norm(rV, T, Hkv, D, eps, nullptr);
            inkling2_clip_and_tau(rR, drs, T, H, nr, rel_t, is_global ? 0 : pos0, dgpos, 100, alpha, nullptr);
            inkling2_kv_store(rK, rV, rkc, rvc, T, Hkv, D, kv_rows, !is_global, is_global ? 0 : pos0, dgpos, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> gQ(Q.size()), eQ(Q.size()), gR(R.size()), eR(R.size());
            std::vector<uint16_t> gkc(zkv.size()), ekc(zkv.size()), gvc(zkv.size()), evc(zkv.size());
            cudaMemcpy(gQ.data(), dQ, gQ.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(eQ.data(), rQ, eQ.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gR.data(), dR, gR.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(eR.data(), rR, eR.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gkc.data(), dkc, gkc.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ekc.data(), rkc, ekc.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(gvc.data(), dvc, gvc.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(evc.data(), rvc, evc.size() * 2, cudaMemcpyDeviceToHost);
            check_bool(is_global ? "clip_tau_vnorm_kvstore (global+gpos) bit-exact"
                                 : "clip_tau_vnorm_kvstore (SWA wrap) bit-exact",
                       gQ == eQ && gR == eR && gkc == ekc && gvc == evc);
            cudaFree(dQ); cudaFree(dR); cudaFree(dK); cudaFree(dV); cudaFree(dqs); cudaFree(drs);
            cudaFree(rQ); cudaFree(rR); cudaFree(rK); cudaFree(rV);
            cudaFree(dkc); cudaFree(dvc); cudaFree(rkc); cudaFree(rvc);
            if (dgpos) cudaFree(dgpos);
        }

        // 4. attn_gate_mul_quant vs CPU reference
        {
            const int n = 4 * 6144;
            std::vector<float> att(n), gate(n);
            for (float& v : att) v = dist(rng) * 2.0f;
            for (float& v : gate) v = dist(rng);
            float *da = gpu_alloc_copy(att), *dg = gpu_alloc_copy(gate);
            uint8_t* dxq = nullptr;
            cudaMalloc(&dxq, (size_t) (n / 32) * 36);
            inkling2_attn_gate_mul_quant(da, dg, dxq, n, nullptr);
            cudaDeviceSynchronize();
            std::vector<uint8_t> got((size_t) (n / 32) * 36);
            cudaMemcpy(got.data(), dxq, got.size(), cudaMemcpyDeviceToHost);
            double max_d = 0.0;
            for (int b = 0; b < n / 32; ++b) {
                const uint8_t* blk = got.data() + (size_t) b * 36;
                uint16_t dh, sh;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&sh, blk + 2, 2);
                const double d = __half2float(__ushort_as_half(dh));
                const double s = __half2float(__ushort_as_half(sh));
                double ref_sum = 0.0, ref_amax = 0.0;
                double xv[32];
                for (int i = 0; i < 32; ++i) {
                    xv[i] = (double) att[b * 32 + i] / (1.0 + std::exp(-(double) gate[b * 32 + i]));
                    ref_sum += xv[i];
                    ref_amax = std::max(ref_amax, std::fabs(xv[i]));
                }
                max_d = std::max(max_d, std::fabs(s - ref_sum) / (std::fabs(ref_sum) + 1.0));
                for (int i = 0; i < 32; ++i) {
                    const double rec = d * (double) (int8_t) blk[4 + i];
                    max_d = std::max(max_d, std::fabs(rec - xv[i]) / (ref_amax + 1e-6));
                }
            }
            std::printf("%-58s max_rel=%.3e (tol 1.0e-2) %s\n", "attn_gate_mul_quant (Q8_1 dequant parity)",
                        max_d, max_d <= 1e-2 ? "PASS" : "FAIL");
            if (max_d > 1e-2) ++g_fail;
            cudaFree(da); cudaFree(dg); cudaFree(dxq);
        }

        // 5. q6k_mma vs FP64 CPU Q6_K x Q8_1 reference across NW=1,2,3,4 and tail rows
        {
            struct Q6Case { const char* name; int ni, no, T; };
            const Q6Case qcases[] = {
                {"q6k_mma (NW=2, tail rows, T=4)", 512, 37, 4},
                {"q6k_mma (NW=4, nsb=4, T=6)", 1024, 96, 6},
                {"q6k_mma (NW=3, wq 4608->128, T=8)", 4608, 128, 8},
                {"q6k_mma (NW=1, lm_head n_out>16384, T=5)", 512, 16405, 5},
            };
            for (const auto& qc : qcases) {
                const int nsb = qc.ni / 256, nb8 = qc.ni / 32;
                const size_t wb = (size_t) qc.no * nsb * 210;
                const size_t xb = (size_t) qc.T * nb8 * 36;
                std::vector<uint8_t> hw(wb), hx(xb);
                for (size_t i = 0; i < wb; ++i) hw[i] = (uint8_t) (rng() & 0xFFu);
                for (int r = 0; r < qc.no; ++r)
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint16_t dh = __half_as_ushort(__float2half(0.02f + 0.01f * (float) (sb & 3)));
                        std::memcpy(hw.data() + ((size_t) r * nsb + sb) * 210 + 208, &dh, 2);
                    }
                for (int c = 0; c < qc.T; ++c)
                    for (int kb = 0; kb < nb8; ++kb) {
                        uint8_t* blk = hx.data() + ((size_t) c * nb8 + kb) * 36;
                        const uint16_t dx = __half_as_ushort(__float2half(0.05f + 0.02f * (float) (kb & 3)));
                        const uint16_t sx = 0;
                        std::memcpy(blk, &dx, 2);
                        std::memcpy(blk + 2, &sx, 2);
                        for (int i = 0; i < 32; ++i) blk[4 + i] = (uint8_t) (int8_t) ((int) (rng() % 251) - 125);
                    }
                uint8_t *dw = gpu_alloc_copy(hw), *dx = gpu_alloc_copy(hx);
                float* dy = nullptr;
                cudaMalloc(&dy, (size_t) qc.T * qc.no * sizeof(float));
                const bool ran = inkling2_q6k_mma(dw, dx, dy, qc.ni, qc.no, qc.T, nullptr);
                if (!ran) {
                    std::printf("%-58s SKIP (pre-SM80)\n", qc.name);
                } else {
                    cudaDeviceSynchronize();
                    std::vector<float> got((size_t) qc.T * qc.no);
                    cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
                    // Spot-check every row when no <= 256, else first 64 + last 64 rows
                    std::vector<float> got_s;
                    std::vector<double> ref_s;
                    for (int c = 0; c < qc.T; ++c) {
                        for (int r = 0; r < qc.no; ++r) {
                            if (qc.no > 256 && r >= 64 && r < qc.no - 64) continue;
                            double sum = 0.0;
                            for (int sb = 0; sb < nsb; ++sb) {
                                const uint8_t* b = hw.data() + ((size_t) r * nsb + sb) * 210;
                                uint16_t dh;
                                std::memcpy(&dh, b + 208, 2);
                                const double d = __half2float(__ushort_as_half(dh));
                                const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
                                double sb_acc = 0.0;
                                for (int half = 0; half < 2; ++half) {
                                    const uint8_t* ql = b + half * 64;
                                    const uint8_t* qh = b + 128 + half * 32;
                                    for (int l = 0; l < 32; ++l) {
                                        const int is = l / 16;
                                        const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                                        const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                                        const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                                        const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                                        const int qv[4] = {q1, q2, q3, q4};
                                        for (int q = 0; q < 4; ++q) {
                                            const int kb = sb * 8 + half * 4 + q;
                                            const uint8_t* xb_p = hx.data() + ((size_t) c * nb8 + kb) * 36;
                                            uint16_t dxh;
                                            std::memcpy(&dxh, xb_p, 2);
                                            const double dxv = __half2float(__ushort_as_half(dxh));
                                            const int8_t xq_v = (int8_t) xb_p[4 + l];
                                            sb_acc += dxv * (double) (sc[half * 8 + q * 2 + is] * qv[q] * xq_v);
                                        }
                                    }
                                }
                                sum += d * sb_acc;
                            }
                            got_s.push_back(got[(size_t) c * qc.no + r]);
                            ref_s.push_back(sum);
                        }
                    }
                    double max_abs = 0.0, max_ref = 0.0;
                    for (size_t i = 0; i < got_s.size(); ++i) {
                        const double d = std::fabs((double) got_s[i] - ref_s[i]);
                        max_ref = std::max(max_ref, std::fabs(ref_s[i]));
                        if (d > max_abs || !std::isfinite(got_s[i])) max_abs = std::isfinite(got_s[i]) ? d : 1e9;
                    }
                    const double max_rel = max_abs / (max_ref + 1e-9);
                    const bool ok = max_rel <= 1e-5;
                    std::printf("%-58s max_rel=%.3e (tol 1.0e-05) %s\n", qc.name, max_rel, ok ? "PASS" : "FAIL");
                    if (!ok) ++g_fail;
                }
                cudaFree(dw); cudaFree(dx); cudaFree(dy);
            }
        }
    }

    std::printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
