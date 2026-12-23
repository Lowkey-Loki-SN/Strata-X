// src/kernels/cpu/native_pool_test.cpp - moex: the expert pool's native batches against the same rows on one thread, bit for
// bit.  No GPU, no model.
//
// What it drives: ExpertPool::run_split_multi_native in each of its forms (two phases; STRATA_POOL_PIPELINE=1; =2), and the
// split calls behind STRATA_SSD_SPLIT_IO (run_split_multi_native_gu / _dn) in the orders ssd_tier.cpp's run_cpu_jobs makes
// them.  The reference is native_gu_rows + native_quant_h + native_down_rows over whole experts, with nothing cached.
//
// What it is there to catch:
//   1. A PACKED ACTIVATION THAT OUTLIVES ITS CONTENTS.  The threads keep repacked activations by (generation, address), and the
//      engine's activation buffers and the pool's row buffers keep their addresses from layer to layer - as here.
//   2. ROWS NOBODY QUANTIZED.  With =2 an expert's gate/up tasks quantize their own slices, or its last task quantizes them all:
//      one decision per expert.  The widths, batches and thread counts below include the ones where the last slice is aligned to
//      a Q8_K block and the others are not.
//   3. A JOB AS THE ENGINE FILLS IT.  Its activations are in nact alone, its widths are any model's, and an expert read in place
//      from a GGUF mapping has its gate, up and down rows in three places (up / down set): the Q2_0 rows upstream's pack has are
//      not for such jobs.
//
// Which kernels run is the environment's choice, as in the engine: CMakeLists.txt registers it with the default ones and with
// STRATA_Q2K_MT / STRATA_Q3K_MT / STRATA_MX512_V=2 on.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

void set_env(const char* name, const char* value) {   // null: unset
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct Kind {
    const char* name;
    int gu, d;
    bool non_gated;
    float lim;   // the SwiGLU clamp, or the squared ReLU's
};

struct Layer {
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<std::vector<uint8_t>> gate, up, down;   // the same rows in three places
};

bool make_layer(std::mt19937& rng, const Kind& k, int ne, int nf, int experts, Layer& L) {
    std::string err;
    const bool ok = k.non_gated ? cpu::native_fmt_nongated(k.gu, k.d, ne, nf, k.lim, L.f, err)
                                : cpu::native_fmt(k.gu, k.d, ne, nf, L.f, err);
    if (!ok) {
        std::printf("  %s: %s\n", k.name, err.c_str());
        return false;
    }
    if (!k.non_gated) L.f.swiglu_limit = k.lim;
    std::normal_distribution<float> nd(0.f, 0.05f);
    const int mats = k.non_gated ? 1 : 2;
    for (int e = 0; e < experts; ++e) {
        std::vector<uint8_t> b(L.f.bytes);
        std::vector<float> w((size_t) mats * nf * ne);
        for (auto& v : w) v = nd(rng);
        ggml_quantize_chunk((ggml_type) k.gu, w.data(), b.data(), 0, mats * nf, ne, nullptr);
        for (auto& v : w) v = nd(rng);
        w.resize((size_t) nf * ne);
        ggml_quantize_chunk((ggml_type) k.d, w.data(), b.data() + L.f.down_off, 0, ne, nf, nullptr);
        const uint8_t* p = b.data();
        L.gate.emplace_back(p, p + (size_t) nf * L.f.gu_row);
        L.up.emplace_back();
        if (!k.non_gated) L.up.back().assign(p + L.f.up_off, p + L.f.up_off + (size_t) nf * L.f.up_row());
        L.down.emplace_back(p + L.f.down_off, p + L.f.down_off + (size_t) ne * L.f.d_row);
        L.blobs.push_back(std::move(b));
    }
    return true;
}

/// One expert for its tokens on this thread, nothing cached (the pack generation is 0 outside the pool)
void serial(const cpu::NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* out) {
    std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) f.n_ff));
    std::vector<std::vector<uint8_t>> hq((size_t) nt, std::vector<uint8_t>(cpu::kNativeHBytes));
    float* fp[cpu::MAXT];
    const void* hp[cpu::MAXT];
    for (int t = 0; t < nt; ++t) {
        fp[t] = ff[(size_t) t].data();
        hp[t] = hq[(size_t) t].data();
    }
    cpu::native_gu_rows(f, blob, act, nt, fp, 0, (int) f.n_ff);
    for (int t = 0; t < nt; ++t) cpu::native_quant_h(f, fp[t], hq[(size_t) t].data());
    cpu::native_down_rows(f, blob, hp, nt, out, 0, (int) f.n_embd);
}

/// The engine's side of a layer: its tokens' activations at addresses that never change, and jobs over them
struct Window {
    int nt;
    std::vector<std::vector<uint8_t>> act, ref_act;   // (the reference reads its own copies, so no shared pack serves it)
    explicit Window(int nt_) : nt(nt_) {
        act.assign((size_t) nt, std::vector<uint8_t>(cpu::kNativeActBytes));
        ref_act = act;
    }
    void next(std::mt19937& rng, const cpu::NativeFmt& f) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) f.n_embd);
        const void* p[cpu::MAXT];
        for (int t = 0; t < nt; ++t) {
            for (auto& v : x) v = nd(rng);
            cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
            ref_act[(size_t) t] = act[(size_t) t];
            p[t] = act[(size_t) t].data();
        }
        cpu::native_shared_pack_clear();
        cpu::native_shared_pack_set(f, p, nt);
    }
};

/// What one thread makes of every expert of a layer for a window's activations (once a window, however many batches read it)
struct Reference {
    std::vector<std::vector<float>> out;   // [expert * nt + t]
    void make(const Layer& L, const Window& w) {
        const size_t ne = (size_t) L.f.n_embd;
        out.assign(L.blobs.size() * (size_t) w.nt, std::vector<float>(ne));
        const void* a[cpu::MAXT];
        float* o[cpu::MAXT];
        for (int t = 0; t < w.nt; ++t) a[t] = w.ref_act[(size_t) t].data();
        for (size_t e = 0; e < L.blobs.size(); ++e) {
            for (int t = 0; t < w.nt; ++t) o[t] = out[e * (size_t) w.nt + (size_t) t].data();
            serial(L.f, L.blobs[e].data(), a, w.nt, o);
        }
    }
};

struct Batch {
    std::vector<int> expert;
    std::vector<std::vector<float>> out;
    std::vector<cpu::ExpertJobMulti> jobs;
    /// in_place: every second job's expert as a GGUF mapping holds it (the engine mixes the two in a batch)
    void make(const Layer& L, const Window& w, const std::vector<int>& ids, bool in_place = false) {
        const size_t ne = (size_t) L.f.n_embd;
        expert = ids;
        out.assign(ids.size() * (size_t) w.nt, std::vector<float>(ne, -1e30f));
        jobs.assign(ids.size(), cpu::ExpertJobMulti{});
        for (size_t e = 0; e < ids.size(); ++e) {
            const size_t x = (size_t) ids[e];
            jobs[e].blob = L.blobs[x].data();
            if (in_place && (e & 1) != 0) {
                jobs[e].blob = L.gate[x].data();
                jobs[e].up = L.up[x].empty() ? nullptr : L.up[x].data();
                jobs[e].down = L.down[x].data();
            }
            jobs[e].nt = w.nt;
            for (int t = 0; t < w.nt; ++t) {
                jobs[e].nact[t] = w.act[(size_t) t].data();
                jobs[e].out[t] = out[e * (size_t) w.nt + (size_t) t].data();
            }
        }
    }
    int wrong(const Reference& ref, const Window& w) const {
        int bad = 0;
        for (size_t e = 0; e < expert.size(); ++e)
            for (int t = 0; t < w.nt; ++t) {
                const std::vector<float>& want = ref.out[(size_t) expert[e] * (size_t) w.nt + (size_t) t];
                bad += std::memcmp(want.data(), out[e * (size_t) w.nt + (size_t) t].data(), want.size() * sizeof(float)) != 0;
            }
        return bad;
    }
};

struct PoolSet {
    std::unique_ptr<cpu::ExpertPool> p[3];   // STRATA_POOL_PIPELINE=0, 1, 2 (read by the constructor)
    PoolSet(int workers, int tasks) {
        const char* v[3] = {nullptr, "1", "2"};
        for (int i = 0; i < 3; ++i) {
            set_env("STRATA_POOL_PIPELINE", v[i]);
            set_env("STRATA_POOL_SPREAD", i ? "1" : nullptr);
            p[i].reset(new cpu::ExpertPool(workers, false, true, cpu::PoolAffinity::All, tasks));
        }
        set_env("STRATA_POOL_PIPELINE", nullptr);
        set_env("STRATA_POOL_SPREAD", nullptr);
    }
};

int report(const char* what, const Kind& k, int nf, int workers, int bad, int total) {
    if (bad) std::printf("  %-22s %s, n_ff %d, %d workers: %d of %d token outputs WRONG\n", what, k.name, nf, workers, bad, total);
    return bad != 0;
}

}  // namespace

int main() {
    if (!cpu::native_experts_available()) {
        std::printf("native_pool_test: built without native experts: SKIPPED\n");
        return 0;
    }
    std::mt19937 rng(7);
    const int NE = 256, NX = 5;   // NX distinct experts a layer: a batch of more takes some twice, as separate jobs
    const Kind kinds[] = {
        {"Q2_K", 10, 10, false, 0.0f},
        {"Q3_K", 11, 11, false, 10.0f},
        {"Q2_K gate/up, MXFP4 down", 10, 39, false, 10.0f},
        {"MXFP4", 39, 39, false, 10.0f},
        {"MXFP4, two matrices", 39, 39, true, 16.0f},
        {"Q2_0", 42, 42, false, 10.0f},
        {"Q2_K gate/up, Q2_0 down", 10, 42, false, 0.0f},
        {"MXFP4, two matrices, Q2_0 down", 39, 42, true, 16.0f},
    };
    int failures = 0;
    long total = 0;
    // 40 workers with 64 tasks: the batches whose tasks are not whole Q8_K blocks (the pool gives those up when the batch has
    // fewer blocks than twice its threads); 5 with 160: the ones that are
    const struct { int workers, tasks; } sizes[] = {{5, 160}, {40, 64}};
    const int widths[] = {1536, 2560};
    std::vector<Layer> layers(std::size(kinds) * std::size(widths));
    for (size_t i = 0; i < layers.size(); ++i)
        if (!make_layer(rng, kinds[i / std::size(widths)], NE, widths[i % std::size(widths)], NX, layers[i])) return 1;
    for (const auto& sz : sizes) {
        PoolSet pools(sz.workers, sz.tasks);
        for (size_t i = 0; i < layers.size(); ++i) {
            {
                const Kind& k = kinds[i / std::size(widths)];
                const int nf = widths[i % std::size(widths)];
                const Layer& L = layers[i];
                Reference ref;
                // the whole-batch forms
                const char* form[3] = {"two phases", "pipeline 1", "pipeline 2"};
                for (int pi = 0; pi < 3; ++pi) {
                    int bad = 0, n = 0;
                    Window w1(1), w3(3);
                    Batch b;
                    for (int nb = 1; nb <= 14; ++nb)
                        for (int rep = 0; rep < (pi == 2 ? 3 : 1); ++rep) {
                            Window& w = (nb + rep) % 4 == 0 ? w3 : w1;
                            w.next(rng, L.f);
                            ref.make(L, w);
                            std::vector<int> ids;
                            for (int e = 0; e < nb; ++e) ids.push_back((e + rep) % NX);
                            b.make(L, w, ids, nb % 3 == 2);
                            pools.p[pi]->run_split_multi_native(L.f, b.jobs.data(), nb);
                            bad += b.wrong(ref, w);
                            n += nb * w.nt;
                        }
                    failures += report(form[pi], k, nf, sz.workers, bad, n);
                    total += n;
                }
                // the split calls, as run_cpu_jobs orders them: the cached experts in a whole batch first (which fills the same
                // row buffers), then the reads' gate/up as they land and their down rows later, out of order
                cpu::ExpertPool& pool = *pools.p[2];
                int bad = 0, n = 0;
                Window w1(1), w2(2);
                Batch ram, a, c;
                for (int layer = 0; layer < 24; ++layer) {
                    Window& w = layer % 3 == 2 ? w2 : w1;
                    w.next(rng, L.f);
                    ref.make(L, w);
                    ram.make(L, w, {layer % NX, (layer + 1) % NX});
                    a.make(L, w, {(layer + 2) % NX, (layer + 3) % NX});
                    c.make(L, w, {(layer + 4) % NX});
                    const int sa[2] = {0, 1}, sc[1] = {2};
                    if (layer % 4 != 3) pool.run_split_multi_native(L.f, ram.jobs.data(), 2);
                    if (layer % 2 == 0) {
                        pool.run_split_multi_native_gu(L.f, a.jobs.data(), 2, sa);
                        pool.run_split_multi_native_dn(L.f, a.jobs.data(), 2, sa);
                        pool.run_split_multi_native_gu(L.f, c.jobs.data(), 1, sc);
                        pool.run_split_multi_native_dn(L.f, c.jobs.data(), 1, sc);
                    } else {
                        pool.run_split_multi_native_gu(L.f, c.jobs.data(), 1, sc);
                        pool.run_split_multi_native_gu(L.f, a.jobs.data(), 2, sa);
                        pool.run_split_multi_native_dn(L.f, c.jobs.data(), 1, sc);
                        pool.run_split_multi_native_dn(L.f, a.jobs.data() + 1, 1, sa + 1);
                        pool.run_split_multi_native_dn(L.f, a.jobs.data(), 1, sa);
                    }
                    if (layer % 4 != 3) { bad += ram.wrong(ref, w); n += 2 * w.nt; }
                    bad += a.wrong(ref, w) + c.wrong(ref, w);
                    n += 3 * w.nt;
                }
                failures += report("split gate/up, down", k, nf, sz.workers, bad, n);
                total += n;
                cpu::native_shared_pack_clear();
            }
        }
    }
    std::printf("native_pool_test: %ld expert outputs against one thread's: %s\n", total, failures ? "FAILED" : "identical");
    return failures ? 1 : 0;
}
