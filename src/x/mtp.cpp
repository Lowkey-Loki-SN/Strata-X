// src/x/mtp.cpp - THE DRAFTER: Strata's MtpDrafter (src/core/mtp.cpp, STRATA_QWEN_DESIGN.md 3.6) for GLM's NextN block.
//
//   cell i of the block's sequence pairs the trunk's post-norm hidden at position i with the token at position i + 1:
//       z = eh_proj([enorm(emb(tok)) | hnorm(h)])  ->  one pre-norm block (the DSA attention over the block's own caches,
//       its own MoE)  ->  shared_head_norm  ->  the shared head;     its output predicts the token at position i + 2, and
//       its own RESIDUAL feeds the next draft step (the chain).
//
// What makes Strata's draft step cheap, and what this file does the same way:
//   * the drafter's experts are ALL in VRAM for good (Strata: "all 512 experts resident in Q2_0, ~700 MB"; here the 288 of
//     the NextN layer in pinned tier slots): a draft step never waits for the host, so
//   * the step is ONE CAPTURED GRAPH per row count (a catch-up over the accepted rows, or one chain step), its inputs -
//     the embeddings, the hidden rows, the first position - in device buffers the host fills before each launch;
//   * the head runs on the last row only (the rows before it are tokens already known), and the same launch gives the
//     draft's PROBABILITY, which is what spec-min-p gates the chain on.
// A speculative cell (a chain step's, a rejected window row's) is just overwritten when its position is processed again:
// every cache the block has is positional.
#include "engine_impl.hpp"

#include "ggml.h"

#include <cstdio>
#include <cstring>

namespace strata::x {

/// The block's MoE with every routed expert in this GPU's slots: the router, the shared expert, the pairs' slots from the
/// residency table, the grouped launches, the combine - layer_graph_body's MoE without the doorbell (no CPU rows).
void Stage::mtp_moe_resident(int il, int T) {
    const Layer& l = L[(size_t) il];
    const int n = (int) hp.n_embd, E = (int) hp.n_expert, k = (int) hp.n_used, nf = (int) hp.ff_exp(il);
    const kc::NativeFmt& f = l.fmt;
    const bool lat = (bool) l.r_down;
    const int nx = lat ? (int) hp.ex() : n;
    const float* r_in = (hp.arch == Arch::mistral5 && l.m5_sc_norm) ? m5_sc_x : cur;
    gemv_dt(l.gate_inp, r_in, router, n, E, T);
    route(il, T, nullptr, nullptr);
    if (lat) hy4_moe_in(il, T, r_in);
    if (hp.shexp) swiglu_ffn(il, T, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il], cur, shared, /*keep_xq=*/!lat);
    else if (!lat) quant(cur, xq, n, T);
    if (lat) quant(hxl, xq, nx, T);
    hit_slots(ids, d_res + (size_t) il * E, d_hslot, T * k, s);
    if (f.non_gated) {
        kn::native_mmvq_grouped(f.gu_type, m.nx_base, m.nx_bytes, 0, 0, d_hslot, xq, k, hit_g, (size_t) nf, nullptr, 0, nx, nf,
                                T * k, s);
        m5_clamped_relu2(hit_g, hit_g, (int64_t) T * k * nf, f.relu2_clamp, s);
        quant(hit_g, hit_xq, T * k * nf, 1);
        kn::native_mmvq_grouped(f.d_type, m.nx_base, m.nx_bytes, f.down_off, 0, d_hslot, hit_xq, 1, hit_parts, (size_t) nx, nullptr, 0, nf, nx,
                                T * k, s);
    } else {
        if (f.mixed_gu()) {
            kn::native_mmvq_grouped(f.gu_type, m.nx_base, m.nx_bytes, 0, 0, d_hslot, xq, k, hit_g, (size_t) nf, nullptr, 0, nx, nf,
                                    T * k, s);
            kn::native_mmvq_grouped(f.up_type(), m.nx_base, m.nx_bytes, f.up_off, 0, d_hslot, xq, k, hit_u, (size_t) nf, nullptr, 0,
                                    nx, nf, T * k, s);
        } else {
            kn::native_mmvq_grouped(f.gu_type, m.nx_base, m.nx_bytes, 0, f.up_off, d_hslot, xq, k, hit_g, (size_t) nf, hit_u, (size_t) nf, nx, nf,
                                    T * k, s);
        }
        if (f.post_silu_clamp && f.swiglu_limit > 0.0f)
            bailingmoe3_swiglu_clamp(hit_g, hit_u, hit_g, (int64_t) T * k * nf, f.swiglu_limit, s);
        else
            swiglu_clamp(hit_g, hit_u, hit_g, T * k * nf, f.swiglu_limit, s);
        quant(hit_g, hit_xq, T * k * nf, 1);
        kn::native_mmvq_grouped(f.d_type, m.nx_base, m.nx_bytes, f.down_off, 0, d_hslot, hit_xq, 1, hit_parts, (size_t) nx, nullptr, 0, nf, nx,
                                T * k, s);
    }
    if (lat) {
        moe_combine_pairs(hit_parts, hit_parts, d_zero_mask, wts, nullptr, hml, nx, k, T, s);
        hy4_moe_out(il, T, out);
    } else {
        moe_combine_pairs(hit_parts, hit_parts, d_zero_mask, wts, hp.shexp ? shared : nullptr, out, n, k, T, s);
    }
}

bool Stage::mtp_body(int head, int Tm, int64_t pos0, bool last_head, bool res, std::string& err, bool run_head) {
    if (hp.arch == Arch::dsv4) return dsv4_mtp_body(Tm, pos0, last_head, err);   // dsv4_mtp.cpp
    const int n = (int) hp.n_embd, il = (int) hp.n_layer + head;
    const Layer& l = L[(size_t) il];
    if (hp.arch == Arch::mimo2) {   // mimo2.cpp graph_mtp: [enorm(e) | hnorm(h)] -> eh_proj -> GQA -> dense FFN -> out norm -> head
        try {
            rms_norm(mtp_e, l.enorm.f(), mtp_e, Tm, n, hp.rms_eps, s);
            rms_norm(mtp_hin, l.hnorm.f(), mtp_h, Tm, n, hp.rms_eps, s);
            // [e | h], mainline's order (checked 10-08: MiMo-7B's [h | e] order takes the acceptance from 16% to 0%)
            concat_rows(mtp_e, mtp_h, mtp_cat, n, Tm, s);
            quant(mtp_cat, xq, 2 * n, Tm);
            pj(l.eh_proj, mtp_cat, xq, mtp_z, Tm);
            rms_norm(mtp_z, l.attn_norm.f(), cur, Tm, n, hp.rms_eps, s);
            gqa(il, pos0, Tm, cur, out);
            add_f32(mtp_z, out, mtp_z, Tm * n, s);
            rms_norm(mtp_z, l.ffn_norm.f(), cur, Tm, n, hp.rms_eps, s);
            swiglu_ffn(il, Tm, l.ffn_gate, l.ffn_up, l.ffn_down, 0.0f, cur, out);
            add_f32(mtp_z, out, mtp_z, Tm * n, s);
            const float* zl = mtp_z + (size_t) (Tm - 1) * n;
            cudaMemcpyAsync(mtp_chain + (size_t) head * n, zl, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            if (last_head) {
                rms_norm(zl, l.out_norm.f(), mtp_hnlast, 1, n, hp.rms_eps, s);
                quant(mtp_hnlast, xq, n, 1);
                mm_t(m.output, xq, mtp_logits, 1);
                draft_pick();
            }
        } catch (const std::exception& e) {
            return m.fail(err, e.what());
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) return m.fail(err, cudaGetErrorString(ce));
        return true;
    }
    try {
        rms_norm(mtp_e, m.enorm.f(), mtp_e, Tm, n, hp.rms_eps, s);
        rms_norm(mtp_hin, m.hnorm.f(), mtp_h, Tm, n, hp.rms_eps, s);
        concat_rows(mtp_e, mtp_h, mtp_cat, n, Tm, s);
        if (m.eh_proj.type != 0 && m.eh_proj.type != GGML_TYPE_BF16 && m.eh_proj.type != kDtFP8)
            quant(mtp_cat, xq, 2 * n, Tm);
        pj(m.eh_proj, mtp_cat, xq, mtp_z, Tm);
        rms_norm(mtp_z, l.attn_norm.f(), cur, Tm, n, hp.rms_eps, s);
        // Mistral 5 single-head MTP (n_mtp == 1):
        //   - When !last_head (prompt KV catch-up), only the KV/indexer caches are ever read -> kv_only and return.
        //   - When last_head (decode catch-up / chain), only row (Tm - 1) feeds mtp_zlast / mtp_hnlast / head, while
        //     rows 0..Tm-2 only populate the KV/indexer caches! Populate rows 0..Tm-2 via kv_only, then run MQA + 1-row
        //     MoE on row (Tm - 1) ONLY (T=1 -> <=10 experts instead of 25-40). With shortcut MoE (Nano, l.m5_sc_norm),
        //     1-row CPU MoE overlaps with 1-row mistral5_mqa; without shortcut MoE (Flash), it runs right after MQA.
        const bool one_head = m.n_load - hp.n_layer == 1;   // (with more, the next head reads every row of mtp_z)
        if (hp.arch == Arch::mistral5 && one_head && hp.is_moe(il) && !m.rec && !last_head) {
            mistral5_mqa_kv_only(il, pos0, Tm, cur);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) return m.fail(err, cudaGetErrorString(ce));
            return true;
        }
        if (hp.arch == Arch::mistral5 && one_head && hp.is_moe(il) && l.m5_sc_norm && !res && !m.rec) {
            const int E = (int) hp.n_expert, k = (int) hp.n_used, nx = (int) hp.ex();
            float* zl = mtp_z + (size_t) (Tm - 1) * n;
            const float* cur_last = cur + (size_t) (Tm - 1) * n;
            rms_norm(zl, l.m5_sc_norm.f(), m5_sc_x, 1, n, hp.rms_eps, s);
            if (!pj_multi(1, m5_sc_x, {{&l.gate_inp, router}, {&l.r_down, hxl}})) {
                gemv_dt(l.gate_inp, m5_sc_x, router, n, E, 1);
                hy4_moe_in(il, 1, m5_sc_x);
            }
            route(il, 1, d_toks, m.route_pen_for(il));
            cudaMemcpyAsync(m.h_x, hxl, (size_t) nx * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(m.h_ids, ids, (size_t) k * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            cudaEventRecord(ev, s);

            if (Tm > 1) mistral5_mqa_kv_only(il, pos0, Tm - 1, cur);
            mistral5_mqa(il, pos0 + Tm - 1, 1, cur_last, out);
            add_f32(zl, out, zl, n, s);
            if (hp.shexp) {
                rms_norm(zl, l.ffn_norm.f(), cur, 1, n, hp.rms_eps, s);
                m5_relu2_ffn(il, 1, l.sh_up, l.sh_down, hp.m5_relu2_clamp, cur, shared);
            }

            const auto t0 = clk::now();
            if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "MTP router readback failed");
            st.ms_wait += ms_since(t0);
            m.trace_route(il, 1, k, m.h_ids);
            struct Miss {
                int e;
                int nt;
                int t[kc::MAXT], j[kc::MAXT];
            };
            std::vector<Miss> misses;
            m.miss_rows.clear();
            bool any_hit = false;
            for (int j = 0; j < k; ++j) {
                const int e = m.h_ids[j];
                if (e < 0 || e >= E) return m.fail(err, "router produced expert " + std::to_string(e));
                const size_t key = (size_t) il * E + e;
                if (!m.spec_filter_tier) {
                    m.heat[key] += 1.0f;
                    m.routed[key]++;
                }
                const int32_t slot = m.n_slots ? m.resident[key] : -1;
                if (slot >= 0) {
                    if (!any_hit) {
                        quant(hxl, xq, nx, 1);
                        any_hit = true;
                    }
                    gpu_expert(il, 0, m.slot_ptr(slot), parts + (size_t) j * nx);
                    st.hits++;
                    if (m.spec_filter_tier || m.spec_filter_ssd) m.spec_picks.push_back({(int32_t) key, 0u, 0u, 1u});
                    continue;
                }
                st.misses++;
                if (!m.spec_filter_tier) m.token_misses.push_back((int32_t) key);
                if (m.spec_filter_tier || m.spec_filter_ssd) m.spec_picks.push_back({(int32_t) key, 0u, 1u, 1u});
                m.miss_rows.push_back(j);
                misses.push_back(Miss{e, 1, {0}, {j}});
            }
            const auto t1 = clk::now();
            if (!misses.empty()) {
                kc::native_quant_act(l.fmt, m.h_x, m.act_q.data());
                std::vector<kc::ExpertJobMulti> jobs(misses.size());
                std::vector<int64_t> keys(misses.size());
                for (size_t mi = 0; mi < misses.size(); ++mi) {
                    kc::ExpertJobMulti& jb = jobs[mi];
                    const int e = misses[mi].e;
                    keys[mi] = (int64_t) il * E + e;
                    const Engine::Impl::Src sr = m.src((int64_t) il * E + e);
                    jb.blob = sr.g;
                    const bool one_blob = sr.u == sr.g + l.fmt.up_off && sr.d == sr.g + l.fmt.down_off;
                    jb.up = one_blob ? nullptr : sr.u;
                    jb.down = one_blob ? nullptr : sr.d;
                    jb.nt = 1;
                    jb.nact[0] = m.act_q.data();
                    jb.out[0] = m.h_parts + (size_t) misses[mi].j[0] * nx;
                }
                if (!m.run_cpu_jobs(il, jobs, keys, err)) return false;
            }
            st.ms_pool += ms_since(t1);
            if (m.miss_rows.size() == (size_t) k) {
                cudaMemcpyAsync(parts, m.h_parts, (size_t) k * nx * sizeof(float), cudaMemcpyHostToDevice, s);
            } else {
                for (int r : m.miss_rows)
                    cudaMemcpyAsync(parts + (size_t) r * nx, m.h_parts + (size_t) r * nx, (size_t) nx * sizeof(float),
                                    cudaMemcpyHostToDevice, s);
            }
            moe_combine_w(parts, wts, nullptr, hml, nx, k, 1, s);
            hy4_moe_out(il, 1, out);
            add_f32(zl, out, zl, n, s);
        } else if (hp.arch == Arch::mistral5 && one_head && hp.is_moe(il) && !m.rec && (!res || (gpos == nullptr && Tm > 1))) {
            // Mistral 5 non-shortcut CPU MTP (Flash: l.m5_sc_norm == null) or eager resident MTP catch-up (Tm > 1):
            // populate rows 0..Tm-2 via kv_only, then run MQA + 1-row MoE on row (Tm - 1) only.
            float* zl = mtp_z + (size_t) (Tm - 1) * n;
            const float* cur_last = cur + (size_t) (Tm - 1) * n;
            if (l.m5_sc_norm) rms_norm(zl, l.m5_sc_norm.f(), m5_sc_x, 1, n, hp.rms_eps, s);
            if (Tm > 1) mistral5_mqa_kv_only(il, pos0, Tm - 1, cur);
            mistral5_mqa(il, pos0 + Tm - 1, 1, cur_last, out);
            add_f32(zl, out, zl, n, s);
            rms_norm(zl, l.ffn_norm.f(), cur, 1, n, hp.rms_eps, s);
            if (res) mtp_moe_resident(il, 1);
            else if (!moe_window(il, 1, err)) return false;
            add_f32(zl, out, zl, n, s);
        } else {
            if (hp.arch == Arch::mistral5 && l.m5_sc_norm) rms_norm(mtp_z, l.m5_sc_norm.f(), m5_sc_x, Tm, n, hp.rms_eps, s);
            if (hp.arch == Arch::bailingmoe3) bailingmoe3_mla(il, pos0, Tm, cur, out);
            else if (hp.arch == Arch::mistral5) mistral5_mqa(il, pos0, Tm, cur, out);
            else dsa(il, pos0, Tm, cur, out);
            add_f32(mtp_z, out, mtp_z, Tm * n, s);
            if (hp.is_moe(il)) {
                rms_norm(mtp_z, l.ffn_norm.f(), cur, Tm, n, hp.rms_eps, s);
                if (res) mtp_moe_resident(il, Tm);
                else if (!moe_window(il, Tm, err)) return false;
                add_f32(mtp_z, out, mtp_z, Tm * n, s);
            } else if (hp.arch != Arch::mistral5 || hp.m5_ffn(il) == 1) {
                rms_norm(mtp_z, l.ffn_norm.f(), cur, Tm, n, hp.rms_eps, s);
                swiglu_ffn(il, Tm, l.ffn_gate, l.ffn_up, l.ffn_down, hp.clamp_sh[(size_t) il], cur, out, false);
                add_f32(mtp_z, out, mtp_z, Tm * n, s);
            }
        }
        if (last_head) {
            const float* zl = mtp_z + (size_t) (Tm - 1) * n;
            cudaMemcpyAsync(mtp_zlast, zl, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the chain's hidden
            rms_norm(zl, m.shead_norm.f(), mtp_hnlast, 1, n, hp.rms_eps, s);
            if (run_head) {
                if (m.head_lo > 0 || m.draft_q4_on) {
                    lm_head_draft(mtp_hnlast, mtp_logits, 1);
                } else if (m.output.type == 0 || m.output.type == GGML_TYPE_BF16 || m.output.type == kDtFP8) {
                    gemv_dt(m.output, mtp_hnlast, mtp_logits, n, (int) hp.n_vocab, 1);
                } else {
                    quant(mtp_hnlast, xq, n, 1);
                    mm_t(m.output, xq, mtp_logits, 1);
                }
                draft_pick();
            }
        } else {
            rms_norm(mtp_z, m.shead_norm.f(), mtp_h, Tm, n, hp.rms_eps, s);
            if (run_head) {
                if (m.head_lo > 0 || m.draft_q4_on) {
                    lm_head_draft(mtp_h, mtp_logits, Tm);
                } else if (m.output.type == 0 || m.output.type == GGML_TYPE_BF16 || m.output.type == kDtFP8) {
                    gemv_dt(m.output, mtp_h, mtp_logits, n, (int) hp.n_vocab, Tm);
                } else {
                    quant(mtp_h, xq, n, Tm);
                    mm_t(m.output, xq, mtp_logits, Tm);
                }
                argmax_w(mtp_logits, (int) hp.n_vocab, mtp_amax, Tm, s);
            }
        }
    } catch (const std::exception& e) {
        return m.fail(err, e.what());
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return m.fail(err, cudaGetErrorString(ce));
    return true;
}

/// The draft of the drafter's last row (mtp_logits[0]) into mtp_amax[0] / mtp_prob[0]: its argmax and that token's
/// softmax probability, coupled draft sampling (cd_on), or probabilistic draft acceptance (spec_prob_on: draws from q
/// with its own Philox stream and writes q's sparse list to row 0 of spec_q_d).
void Stage::draft_pick() {
    if (spec_prob_on && spec_q_d)
        strata::kernels::spec_draft_sample(mtp_logits, (int) hp.n_vocab, nullptr, nullptr, (int) hp.n_vocab, cd_params, cd_ring,
                                           kCdCap, 0, cd_cell_d, cd_scratch, mtp_amax, mtp_prob, spec_q_d,
                                           strata::core::spec_gate_pick() ? 1 : 0, strata::core::spec_draft_temp_scale(), s);
    else if (cd_on)
        strata::kernels::coupled_draft_sample(mtp_logits, (int) hp.n_vocab, nullptr, nullptr, (int) hp.n_vocab, cd_params, cd_ring,
                                              kCdCap, 0, cd_cell_d, cd_scratch, mtp_amax, mtp_prob, s);
    else
        argmax_prob_w(mtp_logits, (int) hp.n_vocab, mtp_amax, mtp_prob, 1, s);
}

bool Stage::mtp_capture(int head, int Tm, bool draft, std::string& err) {
    m.set_dev_now(dev);
    use(win);
    gpos = mtp_pos;
    cudaGraph_t g = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        gpos = nullptr;
        cudaGetLastError();
        return m.fail(err, "cannot begin the drafter's graph capture");
    }
    std::string why;
    const int n = (int) hp.n_embd;
    window_load(mtp_in_pos_d, mtp_in_rows_d, nullptr, mtp_pos, nullptr, 0, mtp_e, Tm, n, n, s);   // the inputs (mapped)
    // When the LM head is split across 2 GPUs (m.head_lo > 0), end the single-GPU graph right after shead_norm
    // and execute the 2-GPU lm_head_draft + draft_pick immediately after cudaGraphLaunch in mtp_run.
    const bool split_post = m.head_lo > 0;
    const bool ok = mtp_body(head, Tm, 0, draft, true, why, !split_post);
    if (ok && draft && !split_post) store_draft(mtp_amax, mtp_prob, mtp_out_tok_d, mtp_out_prob_d, s);   // the output (mapped)
    const cudaError_t ce = cudaStreamEndCapture(s, &g);
    gpos = nullptr;
    if (!ok || ce != cudaSuccess || !g) {
        cudaGetLastError();
        if (g) cudaGraphDestroy(g);
        return m.fail(err, "the drafter's graph capture failed: " + (why.empty() ? std::string(cudaGetErrorString(ce)) : why));
    }
    cudaGraphExec_t ex = nullptr;
    const cudaError_t ie = cudaGraphInstantiate(&ex, g, 0);
    cudaGraphDestroy(g);
    if (ie != cudaSuccess) {
        cudaGetLastError();
        return m.fail(err, std::string("the drafter's graph instantiation failed: ") + cudaGetErrorString(ie));
    }
    gx_mtp[mtp_key(head, Tm, draft)] = ex;
    if (m.opt.verbose)
        fprintf(stderr, "strata-x: GPU %d: captured the drafter graph for block %d, %d row%s%s\n", dev, head, Tm, Tm == 1 ? "" : "s",
                draft ? " + its draft" : "");
    return true;
}

bool Stage::mtp_run_launch(int head, int Tm, const int32_t* toks, const float* h_src, int64_t pos0, bool draft, std::string& err) {
    m.set_dev_now(dev);   // (whatever the record says: capture paths switch devices without it)
    use(win);
    const int n = (int) hp.n_embd;
    if (Tm < 1 || Tm > kTmax) return m.fail(err, "drafter rows");
    // the inputs through mapped memory and a copy kernel: nothing here waits behind the tier's swap DMAs on a copy engine
    const bool own_embd = m.dmtp && m.dmtp->embd;   // DeepSeek-V4's head reads its own embedding table (mainline's draft model)
    if (!(own_embd ? mtp_embd_rows(toks, Tm, mtp_in_rows_h, pos0 + 1) : embd_rows(toks, Tm, mtp_in_rows_h, pos0 + 1)))
        return m.fail(err, "MTP token out of range");   // toks[0] sits at pos0 + 1
    *mtp_in_pos_h = pos0;
    // the draft's MTP cell: its last row's position (it predicts the token two past it); the verify row that checks it
    // draws Philox(seed, cell + 1) - the next window's row j for chain step j (Strata's coupled_draft_counter)
    if (cd_cell_h) *(volatile int32_t*) cd_cell_h = draft_cell(pos0 + Tm - 1);
    if (h_src != mtp_hin) copy_f32(h_src, mtp_hin, (size_t) Tm * mtp_hw(), s);
    const int key = mtp_key(head, Tm, draft);
    bool graph = m.graphs_on && mtp_resident && !m.mtp_graphs_off;
    if (graph && !gx_mtp.count(key)) {
        if (++gx_mtp_uses[key] >= 2) {   // the first use of a variant runs eagerly
            std::string cerr;
            if (!mtp_capture(head, Tm, draft, cerr)) {
                fprintf(stderr, "strata-x: drafter graphs off: %s\n", cerr.c_str());
                m.mtp_graphs_off = true;
            }
        }
        graph = gx_mtp.count(key) != 0;
    }
    if (graph) {
        if (cudaGraphLaunch(gx_mtp[key], s) != cudaSuccess) return m.fail(err, "the drafter's graph launch failed");
        if (m.head_lo > 0) {
            m.set_dev(dev);
            if (draft) {
                lm_head_draft(mtp_hnlast, mtp_logits, 1);
                draft_pick();
                store_draft(mtp_amax, mtp_prob, mtp_out_tok_d, mtp_out_prob_d, s);
            } else {
                lm_head_draft(mtp_h, mtp_logits, Tm);
                argmax_w(mtp_logits, (int) hp.n_vocab, mtp_amax, Tm, s);
            }
        }
    } else {
        m.set_dev(dev);
        window_load(mtp_in_pos_d, mtp_in_rows_d, nullptr, mtp_pos, nullptr, 0, mtp_e, Tm, n, n, s);
        if (!mtp_body(head, Tm, pos0, draft, mtp_resident, err)) return false;
        if (draft) store_draft(mtp_amax, mtp_prob, mtp_out_tok_d, mtp_out_prob_d, s);
    }
    return true;
}

bool Stage::mtp_run_finish(int32_t& tok, float& prob, std::string& err) {
    m.set_dev_now(dev);
    if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "the draft readback failed");
    tok = *(volatile int32_t*) mtp_out_tok_h;
    prob = *(volatile float*) mtp_out_prob_h;
    return true;
}

bool Stage::mtp_run(int head, int Tm, const int32_t* toks, const float* h_src, int64_t pos0, bool draft, int32_t& tok, float& prob,
                    std::string& err) {
    static const bool timing = std::getenv("STRATA_X_MTP_TIMING") != nullptr;
    static cudaEvent_t e0 = nullptr, e1 = nullptr;
    static double sum_gpu = 0, sum_host = 0, sum_launch = 0;
    static int cnt = 0;
    const auto th = clk::now();
    if (timing) {
        m.set_dev_now(dev);
        if (!e0) {
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
        }
        cudaEventRecord(e0, s);
    }
    if (!mtp_run_launch(head, Tm, toks, h_src, pos0, draft, err)) return false;
    if (timing) {
        cudaEventRecord(e1, s);
        sum_launch += ms_since(th);
    }
    if (!draft) return true;   // a catch-up that only fills a block's caches: nothing to read back, nothing to wait for
    if (!mtp_run_finish(tok, prob, err)) return false;
    if (timing) {
        const bool graph = m.graphs_on && mtp_resident && !m.mtp_graphs_off && gx_mtp.count(mtp_key(head, Tm, draft)) != 0;
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        sum_gpu += ms;
        sum_host += ms_since(th);
        if (++cnt % 50 == 0)
            fprintf(stderr, "strata-x: drafter step (%s, %d rows): GPU %.2f ms, launch call %.2f ms, launch to readback %.2f ms (mean of %d)\n",
                    graph ? "graph" : "eager", Tm, sum_gpu / cnt, sum_launch / cnt, sum_host / cnt, cnt);
    }
    return true;
}

int Stage::mtp_heads() const {
    if (m.dsp) return m.dsp->block;   // DSpark: one block of drafts per step
    if (m.dfl) return m.dfl->block - 1;   // DFlash: the block's positions after the anchor
    if (m.dfy) return m.dfy->block - 1;   // DFly2: the block's positions after the bonus row
    if (m.ik_dsp) return m.ik_dsp->block - 1;   // Inkling 2 DSpark: block positions after anchor
    return hp.arch == Arch::mimo2 ? (int) (m.n_load - hp.n_layer) : 1;
}

bool Engine::Impl::drafter_read(int T, const int32_t* next_toks, int64_t pos0, std::string& err) {
    Stage& lg = last_stage();
    if (dsp) return lg.dspark_inject(T, pos0, err);
    if (dfl) return lg.dflash_inject(T, pos0, false, err);
    if (ik_dsp) return lg.ik_dspark_inject_win(T, pos0, err);
    if (dfy) return true;   // DFly2 reads the trunk's own caches: nothing of the prompt to take in
    int32_t tok = 0;
    float prob = 0;
    return lg.mtp_catchup(T, next_toks, lg.mtp_hsrc(), pos0, tok, prob, err);
}

bool Stage::mtp_catchup(int T, const int32_t* toks, const float* h_src, int64_t pos0, int32_t& tok, float& prob, std::string& err) {
    if (m.dsp) {   // DSpark: the window's kept rows into the rings, then the next block of drafts after its last emitted token
        // STRATA_DSV41_DSPARK_ROWS (opt-in, A/B): N > 0 drafts at most N positions, -1 as many as the window verifies (--spec W:
        // W - 1); unset, DSpark's whole block (5).  A window of 3 reads 2 drafts: the other rows cost the drafter's three blocks
        // (their experts on the CPU pool) and Markov-head syncs for nothing - but the block attends across its rows, so the
        // drafts themselves can change (the trunk verifies them: the output does not)
        static const int rows_env = std::getenv("STRATA_DSV41_DSPARK_ROWS") ? std::atoi(std::getenv("STRATA_DSV41_DSPARK_ROWS")) : 0;
        int nd = (int) m.dsp->block;
        if (rows_env > 0) nd = std::min(nd, rows_env);
        else if (rows_env < 0 && m.spec_cap > 1) nd = std::min(nd, (m.req_cap > 1 ? std::min(m.req_cap, m.spec_cap) : m.spec_cap) - 1);
        if (!dspark_inject(T, pos0, err, true) || !dspark_draft(toks[T - 1], pos0 + T, nd, err)) return false;
        tok = dsp_n > 0 ? dsp_tok[0] : 0;
        prob = dsp_n > 0 ? dsp_prob[0] : 0.0f;
        return true;
    }
    if (m.dfl) {   // DFlash: the window's kept rows into the rings, then the block after its last emitted token
        if (!dflash_step(T, toks[T - 1], pos0, err)) return false;
        tok = df_n > 0 ? df_tok[0] : 0;
        prob = df_n > 0 ? df_prob[0] : 0.0f;
        return true;
    }
    if (m.ik_dsp) {   // Inkling 2 DSpark: inject kept rows + draft block after last emitted token
        if (!ik_dspark_step(T, toks[T - 1], pos0, err)) return false;
        tok = df_n > 0 ? df_tok[0] : 0;
        prob = df_n > 0 ? df_prob[0] : 0.0f;
        return true;
    }
    if (m.dfy) {   // DFly2: the block after the window's last emitted token, from its last kept row
        if (!dfly_step(T, toks[T - 1], pos0, err)) return false;
        tok = dfy_n > 0 ? dfy_tok[0] : 0;
        prob = dfy_n > 0 ? dfy_prob[0] : 0.0f;
        return true;
    }
    // moex: only the blocks a window can draft with keep their caches (mainline's draft-mtp catches up every block whatever
    // its n_max): with --spec W, blocks 0 .. W - 2; MiMo at --spec 2 skips two of its three block passes a window
    const int cap_w = m.spec_cap > 0 ? std::min(m.spec_cap, m.snap_T) : m.snap_T;
    const int nh = std::max(1, std::min(mtp_heads(), cap_w - 1));
    for (int hd = nh - 1; hd >= 0; --hd)   // block 0 last: its draft is the one read back (the others only fill their caches)
        if (!mtp_run(hd, T, toks, h_src, pos0, hd == 0, tok, prob, err)) return false;
    return true;
}

bool Stage::mtp_m5_cpu_launch(int Tm, const int32_t* toks, const float* h_src, int64_t pos0, std::string& err) {
    m.set_dev_now(dev);
    use(win);
    const int n = (int) hp.n_embd, il = (int) hp.n_layer, E = (int) hp.n_expert, k = (int) hp.n_used, nx = (int) hp.ex();
    const Layer& l = L[(size_t) il];
    if (Tm < 1 || Tm > kTmax) return m.fail(err, "drafter rows");
    if (!embd_rows(toks, Tm, mtp_in_rows_h, pos0 + 1)) return m.fail(err, "MTP token out of range");
    *mtp_in_pos_h = pos0;
    if (cd_cell_h) *(volatile int32_t*) cd_cell_h = draft_cell(pos0 + Tm - 1);
    if (h_src != mtp_hin) copy_f32(h_src, mtp_hin, (size_t) Tm * mtp_hw(), s);
    try {
        m.set_dev(dev);
        window_load(mtp_in_pos_d, mtp_in_rows_d, nullptr, mtp_pos, nullptr, 0, mtp_e, Tm, n, n, s);
        rms_norm(mtp_e, m.enorm.f(), mtp_e, Tm, n, hp.rms_eps, s);
        rms_norm(mtp_hin, m.hnorm.f(), mtp_h, Tm, n, hp.rms_eps, s);
        concat_rows(mtp_e, mtp_h, mtp_cat, n, Tm, s);
        if (m.eh_proj.type != 0 && m.eh_proj.type != GGML_TYPE_BF16 && m.eh_proj.type != kDtFP8)
            quant(mtp_cat, xq, 2 * n, Tm);
        pj(m.eh_proj, mtp_cat, xq, mtp_z, Tm);
        rms_norm(mtp_z, l.attn_norm.f(), cur, Tm, n, hp.rms_eps, s);
        float* zl = mtp_z + (size_t) (Tm - 1) * n;
        const float* cur_last = cur + (size_t) (Tm - 1) * n;
        if (Tm > 1) mistral5_mqa_kv_only(il, pos0, Tm - 1, cur);
        mistral5_mqa(il, pos0 + Tm - 1, 1, cur_last, out);
        add_f32(zl, out, zl, n, s);
        rms_norm(zl, l.ffn_norm.f(), cur, 1, n, hp.rms_eps, s);
        if (!pj_multi(1, cur, {{&l.gate_inp, router}, {&l.r_down, hxl}})) {
            gemv_dt(l.gate_inp, cur, router, n, E, 1);
            hy4_moe_in(il, 1, cur);
        }
        route(il, 1, d_toks, m.route_pen_for(il));
        cudaMemcpyAsync(m.h_x, hxl, (size_t) nx * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(m.h_ids, ids, (size_t) k * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        cudaEventRecord(ev, s);
        if (hp.shexp) m5_relu2_ffn(il, 1, l.sh_up, l.sh_down, hp.m5_relu2_clamp, cur, shared);
    } catch (const std::exception& e) {
        return m.fail(err, e.what());
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return m.fail(err, cudaGetErrorString(ce));
    mtp_ov_Tm = Tm;
    return true;
}

bool Stage::mtp_m5_cpu_finish(int32_t& tok, float& prob, std::string& err) {
    m.set_dev_now(dev);
    use(win);
    const int n = (int) hp.n_embd, il = (int) hp.n_layer, E = (int) hp.n_expert, k = (int) hp.n_used, nx = (int) hp.ex();
    const Layer& l = L[(size_t) il];
    try {   // (the resident experts' launches throw too, and a caller may be spec.cpp's guard: a destructor)
        const auto t0 = clk::now();
        if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "MTP router readback failed");
        st.ms_wait += ms_since(t0);
        m.trace_route(il, 1, k, m.h_ids);
        m.miss_rows.clear();
        std::vector<int> miss_e, miss_j;
        bool xq_ready = false;
        for (int j = 0; j < k; ++j) {
            const int e = m.h_ids[j];
            if (e < 0 || e >= E) return m.fail(err, "MTP router produced expert " + std::to_string(e));
            const size_t key = (size_t) il * E + e;
            if (!m.spec_filter_tier) {   // (the VRAM tier's and the cache's counts, as mtp_body's one-row MoE keeps them)
                m.heat[key] += 1.0f;
                m.routed[key]++;
            }
            const int32_t slot = m.n_slots ? m.resident[key] : -1;
            if (slot >= 0) {
                if (!xq_ready) { quant(hxl, xq, nx, 1); xq_ready = true; }
                gpu_expert(il, 0, m.slot_ptr(slot), parts + (size_t) j * nx);
                st.hits++;
                if (m.spec_filter_tier || m.spec_filter_ssd) m.spec_picks.push_back({(int32_t) key, 0u, 0u, 1u});
                continue;
            }
            st.misses++;
            if (!m.spec_filter_tier) m.token_misses.push_back((int32_t) key);
            if (m.spec_filter_tier || m.spec_filter_ssd) m.spec_picks.push_back({(int32_t) key, 0u, 1u, 1u});
            m.miss_rows.push_back(j);
            miss_e.push_back(e);
            miss_j.push_back(j);
        }
        const auto t1 = clk::now();
        if (!miss_e.empty()) {
            kc::native_quant_act(l.fmt, m.h_x, m.act_q.data());
            std::vector<kc::ExpertJobMulti> jobs(miss_e.size());
            std::vector<int64_t> keys(miss_e.size());
            for (size_t mi = 0; mi < miss_e.size(); ++mi) {
                kc::ExpertJobMulti& jb = jobs[mi];
                const int e = miss_e[mi];
                keys[mi] = (int64_t) il * E + e;
                const Engine::Impl::Src sr = m.src(keys[mi]);
                jb.blob = sr.g;
                const bool one_blob = sr.u == sr.g + l.fmt.up_off && sr.d == sr.g + l.fmt.down_off;
                jb.up = one_blob ? nullptr : sr.u;
                jb.down = one_blob ? nullptr : sr.d;
                jb.nt = 1;
                jb.nact[0] = m.act_q.data();
                jb.out[0] = m.h_parts + (size_t) miss_j[mi] * nx;
            }
            if (!m.run_cpu_jobs(il, jobs, keys, err)) return false;
        }
        st.ms_pool += ms_since(t1);
        m.set_dev(dev);
        if ((int) m.miss_rows.size() == k) {
            cudaMemcpyAsync(parts, m.h_parts, (size_t) k * nx * sizeof(float), cudaMemcpyHostToDevice, s);
        } else {
            for (int r : m.miss_rows)
                cudaMemcpyAsync(parts + (size_t) r * nx, m.h_parts + (size_t) r * nx, (size_t) nx * sizeof(float),
                                cudaMemcpyHostToDevice, s);
        }
        float* zl = mtp_z + (size_t) (mtp_ov_Tm - 1) * n;
        moe_combine_w(parts, wts, nullptr, hml, nx, k, 1, s);
        hy4_moe_out(il, 1, out);
        add_f32(zl, out, zl, n, s);
        cudaMemcpyAsync(mtp_zlast, zl, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        rms_norm(zl, m.shead_norm.f(), mtp_hnlast, 1, n, hp.rms_eps, s);
        if (m.head_lo > 0 || m.draft_q4_on) {
            lm_head_draft(mtp_hnlast, mtp_logits, 1);
        } else if (m.output.type == 0 || m.output.type == GGML_TYPE_BF16 || m.output.type == kDtFP8) {
            gemv_dt(m.output, mtp_hnlast, mtp_logits, n, (int) hp.n_vocab, 1);
        } else {
            quant(mtp_hnlast, xq, n, 1);
            mm_t(m.output, xq, mtp_logits, 1);
        }
        draft_pick();
        store_draft(mtp_amax, mtp_prob, mtp_out_tok_d, mtp_out_prob_d, s);
    } catch (const std::exception& e) {
        return m.fail(err, e.what());
    }
    return mtp_run_finish(tok, prob, err);
}

bool Stage::mtp_catchup_launch(int T, const int32_t* toks, const float* h_src, int64_t pos0, std::string& err) {
    if (hp.arch == Arch::mistral5 && m.n_load - hp.n_layer == 1 && !mtp_resident && !m.rec && hp.is_moe(hp.n_layer) &&
        !L[(size_t) hp.n_layer].m5_sc_norm) {
        if (!mtp_m5_cpu_launch(T, toks, h_src, pos0, err)) return false;
        mtp_ov_cpu = true;
        return true;
    }
    mtp_ov_cpu = false;
    const int cap_w = m.spec_cap > 0 ? std::min(m.spec_cap, m.snap_T) : m.snap_T;
    const int nh = std::max(1, std::min(mtp_heads(), cap_w - 1));
    for (int hd = nh - 1; hd >= 0; --hd)
        if (!mtp_run_launch(hd, T, toks, h_src, pos0, hd == 0, err)) return false;
    return true;
}

bool Stage::mtp_catchup_finish(int32_t& tok, float& prob, std::string& err) {
    if (mtp_ov_cpu) {
        mtp_ov_cpu = false;
        return mtp_m5_cpu_finish(tok, prob, err);
    }
    return mtp_run_finish(tok, prob, err);
}

bool Stage::mtp_chain_step(int j, const int32_t* d, int64_t pos, int32_t& tok, float& prob, std::string& err) {
    if (m.dsp) {   // DSpark drafted the whole block in the catch-up
        if (j >= dsp_n) return m.fail(err, "a DSpark chain step past its block");
        tok = dsp_tok[j];
        prob = dsp_prob[j];
        return true;
    }
    if (m.dfl || m.ik_dsp) {   // ... and DFlash / Inkling 2 DSpark
        if (j >= df_n) return m.fail(err, "a DFlash/DSpark chain step past its block");
        tok = df_tok[j];
        prob = df_prob[j];
        return true;
    }
    if (m.dfy) {   // ... and DFly2
        if (j >= dfy_n) return m.fail(err, "a DFly2 chain step past its block");
        tok = dfy_tok[j];
        prob = dfy_prob[j];
        return true;
    }
    if (hp.arch != Arch::mimo2) {
        // DeepSeek-V4: the block's four output streams always (llama.cpp's t_h_nextn); GLM: its residual or its normed form
        const float* chain_h = m.mtp_chain_res || hp.arch == Arch::dsv4 ? mtp_zlast : mtp_hnlast;
        return mtp_run(0, 1, &d[j - 1], chain_h, pos + j - 1, true, tok, prob, err);
    }
    if (j >= mtp_heads()) return m.fail(err, "a chain step past the MTP blocks");
    // block j over rows pos .. pos + j - 1: draft i (the token after row i) with block i's residual at its last row
    return mtp_run(j, j, d, mtp_chain, pos, true, tok, prob, err);
}

}  // namespace strata::x
