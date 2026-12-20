// src/x/mistral5_vision_parity.cpp - Standalone GPU vision encoder parity test against moex/tools/mistral5/ref/model.py.
//   mistral5_vision_parity --weights FILE_OR_DIR --patches FILE.sv51 [--ref FILE.f32] [--out FILE.f32]
#include "strata/x/mistral5_vision.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sx = strata::x;

int main(int argc, char** argv) {
    std::string weights, patches_path, ref_path, out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing arg after %s\n", f); std::exit(1); }
            return std::string(argv[++i]);
        };
        if (a == "--weights") weights = need("--weights");
        else if (a == "--patches") patches_path = need("--patches");
        else if (a == "--ref") ref_path = need("--ref");
        else if (a == "--out") out_path = need("--out");
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (weights.empty() || patches_path.empty()) {
        std::fprintf(stderr, "usage: mistral5_vision_parity --weights FILE_OR_DIR --patches FILE.sv51 [--ref FILE.f32] [--out FILE.f32]\n");
        return 1;
    }
    FILE* pf = std::fopen(patches_path.c_str(), "rb");
    if (!pf) { std::fprintf(stderr, "cannot open %s\n", patches_path.c_str()); return 1; }
    int32_t hdr[4] = {};
    if (std::fread(hdr, 4, 4, pf) != 4 || hdr[0] != 0x31355653 || hdr[3] != sx::Mistral5Vision::kPatchIn) {
        std::fprintf(stderr, "invalid SV51 header\n");
        return 1;
    }
    const int gh = hdr[1], gw = hdr[2];
    if (sx::Mistral5Vision::workspace_bytes(gh, gw, 3072) == 0) {
        std::fprintf(stderr, "invalid SV51 grid dimensions %dx%d\n", gh, gw);
        std::fclose(pf);
        return 1;
    }
    std::vector<float> patches((size_t) gh * gw * sx::Mistral5Vision::kPatchIn);
    if (std::fread(patches.data(), 4, patches.size(), pf) != patches.size()) {
        std::fprintf(stderr, "short SV51 payload\n");
        return 1;
    }
    std::fclose(pf);

    sx::Mistral5Vision enc(
        [](size_t b) -> void* { void* p = nullptr; return cudaMallocHost(&p, b) == cudaSuccess ? p : nullptr; },
        [](void* p) { if (p) cudaFreeHost(p); });
    std::string err;
    if (!enc.load(weights, 0, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const size_t wsb = sx::Mistral5Vision::workspace_bytes(gh, gw, enc.out_dim());
    void* ws = nullptr;
    if (cudaMalloc(&ws, wsb) != cudaSuccess) { std::fprintf(stderr, "workspace malloc failed\n"); return 1; }
    cublasHandle_t blas = nullptr;
    cudaStream_t s = nullptr, cs = nullptr;
    cublasCreate(&blas);
    cudaStreamCreate(&s);
    cudaStreamCreate(&cs);

    const int64_t L = sx::Mistral5Vision::rows_of(gh, gw);
    std::vector<float> rows((size_t) L * (size_t) enc.out_dim());
    if (!enc.encode(blas, s, cs, ws, wsb, patches.data(), gh, gw, rows.data(), err)) {
        std::fprintf(stderr, "encode failed: %s\n", err.c_str());
        return 1;
    }
    if (!out_path.empty()) {
        FILE* of = std::fopen(out_path.c_str(), "wb");
        if (of) { std::fwrite(rows.data(), 4, rows.size(), of); std::fclose(of); }
    }
    if (!ref_path.empty()) {
        FILE* rf = std::fopen(ref_path.c_str(), "rb");
        if (!rf) { std::fprintf(stderr, "cannot open ref %s\n", ref_path.c_str()); return 1; }
        std::vector<float> ref(rows.size());
        if (std::fread(ref.data(), 4, ref.size(), rf) != ref.size()) { std::fprintf(stderr, "short ref\n"); return 1; }
        std::fclose(rf);
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < rows.size(); ++i) {
            max_abs = std::max(max_abs, (double) std::fabs(rows[i] - ref[i]));
            dot += (double) rows[i] * ref[i];
            na += (double) rows[i] * rows[i];
            nb += (double) ref[i] * ref[i];
        }
        const double cos = dot / std::sqrt(std::max(1e-30, na * nb));
        std::printf("mistral5_vision_parity (%dx%d -> %lld x %d): max_abs=%.3e cos=%.8f %s\n",
                    gh, gw, (long long) L, enc.out_dim(), max_abs, cos, (cos > 0.9999 && max_abs < 1e-2) ? "PASS" : "FAIL");
        if (!(cos > 0.9999 && max_abs < 1e-2)) return 1;
    } else {
        std::printf("mistral5_vision_parity (%dx%d -> %lld x %d): encoded OK (row0[0..3]=%.4f %.4f %.4f %.4f)\n",
                    gh, gw, (long long) L, enc.out_dim(), rows[0], rows[1], rows[2], rows[3]);
    }
    cudaFree(ws);
    cublasDestroy(blas);
    cudaStreamDestroy(s);
    cudaStreamDestroy(cs);
    return 0;
}
