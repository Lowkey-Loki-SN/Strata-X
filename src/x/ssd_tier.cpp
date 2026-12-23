// src/x/ssd_tier.cpp - Model-agnostic O_DIRECT SSD expert streaming tier for strata-x.
//
// Shared by every MoE architecture whose routed experts exceed host RAM (DeepSeek-V4.1, Inkling 2, and future
// SSD-streamed models): pack record files or GGUF virtual records (both 3-tensor gate/up/down and 2-tensor fused
// gate_up/down), Tier-2a pinned cache, Tier-2b elastic pageable cache + watchdog, dedicated lend buffer, DriveGuard
// integration, prompt-keep admission, route bias, strong-need lead tracing, and decode CPU job scheduling.
#include "engine_impl.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::x {

using ssd_policy::ssd_env;
using ssd_policy::ssd_env_flag;

/// THE RECORD SOURCE: layer il's routed experts are records of rec_stride bytes in the pack's file rec_file[il], expert e's at
/// e * stride, each a NativeFmt blob [gate rows | up rows | down rows] (moex/tools/dsv41/convert_pack.py) read in place from
/// a read-only mapping - the file tier, as a GGUF's expert tensors are read.  The tiers take them through Impl::src (the
/// record's parts) and init_cache's load pass (one read role per layer, the blob copied once into its slot / RAM blob).
bool Engine::Impl::load_experts_records(std::string& err) {
    return load_record_layers(err) && load_experts_tail(err);
}

/// The pack's record files, every MoE layer (load_experts_records; load_experts_gguf first, for the layers its set lacks)
bool Engine::Impl::load_record_layers(std::string& err) {
    if (opt.pack.empty()) return fail(err, "deepseek41: the routed experts are in a pack directory (--pack DIR)");
    if ((int64_t) hp.rec_type.size() < n_xl) hp.rec_type.resize((size_t) n_xl, -1);
    if ((int64_t) hp.rec_dtype.size() < n_xl) hp.rec_dtype.resize((size_t) n_xl, -1);
    if ((int64_t) hp.rec_stride.size() < n_xl) hp.rec_stride.resize((size_t) n_xl, 0);
    if ((int64_t) hp.rec_file.size() < n_xl) hp.rec_file.resize((size_t) n_xl);
    // a requantized pack (moex/tools/dsv41/requant_pack) names its records in experts.tsv: "layer type stride file" lines
    // override the GGUF's deepseek41.expert_record.* - the same dense file serves every expert pack.  moex: the type is "gu,d"
    // where the down matrices have their own (gate and up in gu, down in d); a plain "type" is both, as before
    if (FILE* f = fopen((opt.pack + "/experts.tsv").c_str(), "r")) {
        char line[1024];
        std::vector<int> seen((size_t) n_xl, 0);   // a layer named twice: its last line counts (requant_pack appends)
        std::string twice;
        while (fgets(line, sizeof line, f)) {
            int il = -1, ty = -1, dty = -1;
            unsigned long long stride = 0;
            char tys[32], rel[768];
            if (line[0] == '#' || sscanf(line, "%d\t%31s\t%llu\t%767s", &il, tys, &stride, rel) != 4) continue;
            const int nty = sscanf(tys, "%d,%d", &ty, &dty);
            if (nty < 1 || ty < 0 || (nty == 2 && dty < 0)) {
                fclose(f);
                return fail(err, opt.pack + "/experts.tsv: layer " + std::to_string(il) + ": type '" + tys + "' is neither T nor GU,D");
            }
            if (il < 0 || il >= n_xl) {
                fclose(f);
                return fail(err, opt.pack + "/experts.tsv: layer " + std::to_string(il) + " out of range");
            }
            if (seen[(size_t) il]++ == 1) twice += (twice.empty() ? "" : " ") + std::to_string(il);
            hp.rec_type[(size_t) il] = ty;
            hp.rec_dtype[(size_t) il] = nty == 2 ? dty : ty;
            hp.rec_stride[(size_t) il] = (uint64_t) stride;
            hp.rec_file[(size_t) il] = rel;
        }
        fclose(f);
        int n_over = 0;
        for (int c : seen) n_over += c > 0;
        if (opt.verbose) {
            fprintf(stderr, "strata-x: %s/experts.tsv: records of %d layers", opt.pack.c_str(), n_over);
            if (!twice.empty()) fprintf(stderr, " (layers %s named more than once: the last line of each counts)", twice.c_str());
            fprintf(stderr, "\n");
        }
    }
    const int64_t NE = hp.n_expert;
    for (int64_t il = hp.n_dense; il < n_xl; ++il) {
        if (!hp.is_moe(il)) continue;
        if (!xg_has.empty() && xg_has[(size_t) il]) continue;   // moex: its experts come from the GGUF set (load_experts_gguf)
        Layer& l = L[(size_t) il];
        if (hp.rec_type[(size_t) il] < 0 || hp.rec_dtype[(size_t) il] < 0 || hp.rec_file[(size_t) il].empty())
            return fail(err, opt.pack + ": layer " + std::to_string(il) + " has no expert record metadata or experts.tsv entry");
        const std::string path = opt.pack + "/" + hp.rec_file[(size_t) il];
        if (!kc::native_fmt(hp.rec_type[(size_t) il], hp.rec_dtype[(size_t) il], hp.ex(), hp.n_ff_exp, l.fmt, err))
            return fail(err, path + ": " + err);
        l.fmt.swiglu_limit = hp.clamp_exp[(size_t) il];
        const uint64_t stride = hp.rec_stride[(size_t) il];
        if (stride < l.fmt.bytes) return fail(err, path + ": record stride " + std::to_string(stride) + " below the blob's " +
                                                   std::to_string(l.fmt.bytes) + " bytes");
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return fail(err, "cannot open " + path);
        // exactly NE records: a stride that is not the file's (a stale experts.tsv line, a pack requantized again) used to pass
        // whenever the file was at least that long, and every expert past the first was read from the wrong place
        struct stat sb {};
        if (fstat(fd, &sb) != 0 || (uint64_t) sb.st_size != (uint64_t) NE * stride) {
            close(fd);
            return fail(err, path + ": " + std::to_string((unsigned long long) sb.st_size) + " bytes, not " + std::to_string(NE) +
                                 " records of " + std::to_string(stride) + " bytes (experts.tsv and the file disagree)");
        }
        void* p = mmap(nullptr, (size_t) sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return fail(err, "cannot map " + path);
        rec_maps.push_back({p, (size_t) sb.st_size});
        const uint8_t* base = static_cast<const uint8_t*>(p);
        l.eg = base;
        l.eu = base + l.fmt.up_off;
        l.ed = base + l.fmt.down_off;
        l.sg = l.su = l.fmt.gu_row * (size_t) hp.n_ff_exp;
        l.sd = l.fmt.d_row * (size_t) hp.n_embd;
        l.rec_stride = stride;
        l.blob_contiguous = true;
        blob_max = std::max(blob_max, l.fmt.bytes);
        if (mmq::built() && mmq::supported(l.fmt.gu_type) && mmq::supported(l.fmt.d_type)) {
            gub_max = std::max(gub_max, mmq::matrix_bytes(l.fmt.gu_type, 2 * hp.n_ff_exp, hp.n_embd));
            db_max = std::max(db_max, mmq::matrix_bytes(l.fmt.d_type, hp.n_embd, hp.n_ff_exp));
        } else {
            mmq_all = false;
        }
    }
    return true;
}

/// moex (the GGUF set, --experts-gguf; gguf_convert.py writes one from the release on disk, unsloth's are others): the
/// routed experts from a GGUF set as virtual records.  A layer's gate / up / down tensors ([n_embd, n_ff, NE] and [n_ff,
/// n_embd, NE]) hold expert e's slices at e * slice; rec_io reads the three into a slot - the gate at 0, where every
/// kernel reads it, up and down at 4 KiB-aligned places with room around them for the sectors a slice shares with its
/// neighbours (O_DIRECT reads whole 512-byte sectors; a GGUF aligns its tensors to 32 bytes).  Each slice must be whole
/// sectors (then an expert's slices all start at the same place in a sector), and the drive must take 32-byte aligned
/// buffers (its dma_alignment).  With --pack as well, a layer whose tensors are in a file not written yet keeps the pack's
/// record (a set written file by file is checked layer by layer); without, every layer must be in the set.  The tiers
/// work on a virtual record as on a record (fmt's places, rec_stride a slot).
bool Engine::Impl::load_experts_gguf(std::string& err) {
    const std::vector<std::string> paths = strata::gguf_split_paths(opt.experts_gguf, false);
    xg.clear();
    std::map<std::string, std::pair<size_t, const strata::TensorInfo*>> idx;
    std::string first;
    for (size_t i = 0; i < paths.size(); ++i) {
        std::unique_ptr<strata::GgufFile> g;
        struct stat sb {};
        if (::stat(paths[i].c_str(), &sb) == 0) {
            try {
                g = std::make_unique<strata::GgufFile>(paths[i]);
            } catch (const std::exception& ex) {
                return fail(err, std::string("--experts-gguf: ") + ex.what());
            }
            for (const auto& t : g->tensors()) idx[t.name] = {i, &t};
            if (first.empty()) first = paths[i];
        }
        xg.push_back(std::move(g));
    }
    if (first.empty()) return fail(err, "--experts-gguf " + opt.experts_gguf + ": no file of the set is there");
    // the layers the set holds; the pack's records (--pack) only for the others - so the pack's files of the layers the set
    // holds need not be there any more
    xg_has.assign((size_t) n_xl, 0);
    for (int64_t il = hp.n_dense; il < n_xl; ++il) {
        auto nm = [&](const char* r) { return "blk." + std::to_string(il) + ".ffn_" + r + "_exps.weight"; };
        const bool ng = hp.arch == Arch::mistral5 && idx.count(nm("up")) && idx.count(nm("down"));
        const bool sep = !ng && idx.count(nm("gate")) && idx.count(nm("up")) && idx.count(nm("down"));
        const bool fused = !ng && idx.count(nm("gate_up")) && idx.count(nm("down"));
        xg_has[(size_t) il] = sep || fused || ng;
    }
    if (!opt.pack.empty() && !load_record_layers(err)) return false;
    {   // the drive's O_DIRECT limits: 512-byte sectors, buffers aligned to at most 32 bytes (the slices' places allow no more)
        struct stat sb {};
        ::stat(first.c_str(), &sb);
        const std::string dev = "/sys/dev/block/" + std::to_string(major(sb.st_dev)) + ":" + std::to_string(minor(sb.st_dev));
        auto rd = [&](const char* what) -> long {
            for (const std::string& d : {dev + "/queue/", dev + "/../queue/"})
                if (FILE* f = fopen((d + what).c_str(), "r")) {
                    long v = -1;
                    if (fscanf(f, "%ld", &v) != 1) v = -1;
                    fclose(f);
                    return v;
                }
            return -1;
        };
        const long lbs = rd("logical_block_size"), dma = rd("dma_alignment");
        if (lbs > 512 || dma > 31 || lbs < 0 || dma < 0)
            return fail(err, "--experts-gguf: the drive under " + first + " reads O_DIRECT in " + std::to_string(lbs) +
                             "-byte blocks into buffers aligned to " + std::to_string(dma + 1) +
                             " bytes; the slices' reads need 512 and at most 32 (not read: " + dev + ")");
    }
    if ((int64_t) hp.rec_type.size() < n_xl) hp.rec_type.resize((size_t) n_xl, -1);
    if ((int64_t) hp.rec_dtype.size() < n_xl) hp.rec_dtype.resize((size_t) n_xl, -1);
    const int64_t NE = hp.n_expert;
    const int64_t ex = hp.ex();
    int n_gguf = 0, n_pack = 0, n_fused = 0, n_nongated = 0;
    for (int64_t il = hp.n_dense; il < n_xl; ++il) {
        if (!hp.is_moe(il)) continue;
        Layer& l = L[(size_t) il];
        const int64_t nf = hp.ff_exp(il);
        auto nm = [&](const char* r) { return "blk." + std::to_string(il) + ".ffn_" + r + "_exps.weight"; };
        const auto igu = idx.find(nm("gate_up")), ig = idx.find(nm("gate")), iu = idx.find(nm("up")), id = idx.find(nm("down"));
        const bool nongated = hp.arch == Arch::mistral5 && iu != idx.end() && id != idx.end();
        const bool fused = !nongated && igu != idx.end() && id != idx.end();
        const bool sep = !nongated && !fused && ig != idx.end() && iu != idx.end() && id != idx.end();
        if (!nongated && !fused && !sep) {
            if (opt.pack.empty()) return fail(err, "--experts-gguf: no " + nm("*") + " in the set's files there are (and no --pack)");
            ++n_pack;   // (its record from the pack: load_record_layers)
            continue;
        }
        const strata::TensorInfo* d = id->second.second;
        int gu_type = -1, u_type = -1;
        kc::NativeFmt f;
        uint64_t pg = 0, pu = 0, pd = 0;
        if (nongated) {
            const strata::TensorInfo* u = iu->second.second;
            gu_type = u_type = (int) u->type;
            if (u->shape.size() != 3 || d->shape.size() != 3 || (int64_t) u->shape[0] != ex ||
                (int64_t) u->shape[1] != nf || (int64_t) u->shape[2] != NE ||
                (int64_t) d->shape[0] != nf || (int64_t) d->shape[1] != ex || (int64_t) d->shape[2] != NE)
                return fail(err, nm("up") + " / " + nm("down") + ": unexpected mistral5 non-gated expert tensor shapes");
            if (!kc::native_fmt_nongated(gu_type, (int) d->type, ex, nf, hp.m5_relu2_clamp, f, err))
                return fail(err, nm("*") + ": " + err);
            pg = f.gu_row * (uint64_t) nf;
            pu = 0;
            pd = f.d_row * (uint64_t) ex;
            if (pg % 512 || pd % 512)
                return fail(err, nm("*") + ": an expert's slices are no whole 512-byte sectors (" + std::to_string(pg) + ", " +
                                 std::to_string(pd) + " bytes): no O_DIRECT reads of them");
            const size_t sh_u = iu->second.first, sh_d = id->second.first;
            const strata::GgufFile &gf_u = *xg[sh_u], &gf_d = *xg[sh_d];
            l.f_shard[0] = l.f_shard[1] = sh_u;
            l.f_shard[2] = sh_d;
            l.f_off[0] = l.f_off[1] = gf_u.data_start() + u->offset;
            l.f_off[2] = gf_d.data_start() + d->offset;
            if (l.f_off[0] + pg * (uint64_t) NE > gf_u.file_size())
                return fail(err, gf_u.path() + ": " + u->name + " runs past its end");
            if (l.f_off[2] + pd * (uint64_t) NE > gf_d.file_size())
                return fail(err, gf_d.path() + ": " + d->name + " runs past its end");
            const uint64_t head = (l.f_off[0] % 512) | (l.f_off[2] % 512);
            f.up_off = 0;
            if (!head) {
                f.down_off = (pg + 4095) & ~(uint64_t) 4095;
                f.bytes = f.down_off + pd;
                l.rec_stride = (f.bytes + 4095) & ~(uint64_t) 4095;
            } else {
                f.down_off = (pg + 1024 + 4095) & ~(uint64_t) 4095;
                f.bytes = f.down_off + pd;
                l.rec_stride = (f.bytes + 512 + 4095) & ~(uint64_t) 4095;
            }
            l.eg = xg[sh_u]->tensor_data(*u);
            l.eu = l.eg;
            l.ed = xg[sh_d]->tensor_data(*d);
            l.rec_fused = false;
            ++n_nongated;
        } else {
        if (fused) {
            const strata::TensorInfo* gu = igu->second.second;
            gu_type = u_type = (int) gu->type;
            if (gu->shape.size() != 3 || d->shape.size() != 3 || (int64_t) gu->shape[0] != ex ||
                (int64_t) gu->shape[1] != 2 * nf || (int64_t) gu->shape[2] != NE ||
                (int64_t) d->shape[0] != nf || (int64_t) d->shape[1] != ex || (int64_t) d->shape[2] != NE)
                return fail(err, nm("gate_up") + " / " + nm("down") + ": unexpected expert tensor shapes");
        } else {
            const strata::TensorInfo *g = ig->second.second, *u = iu->second.second;
            gu_type = (int) g->type;
            u_type = (int) u->type;
            if (g->shape.size() != 3 || u->shape != g->shape || d->shape.size() != 3 || (int64_t) g->shape[0] != ex ||
                (int64_t) g->shape[1] != nf || (int64_t) g->shape[2] != NE || (int64_t) d->shape[0] != nf ||
                (int64_t) d->shape[1] != ex || (int64_t) d->shape[2] != NE)
                return fail(err, nm("*") + ": not [ex, n_ff, n_expert] / [n_ff, ex, n_expert]");
        }
        if (!kc::native_fmt(gu_type, u_type, (int) d->type, ex, nf, f, err)) return fail(err, nm("*") + ": " + err);
        f.swiglu_limit = hp.clamp_exp[(size_t) il];
        f.post_silu_clamp = (hp.arch == Arch::bailingmoe3);
        pg = f.gu_row * (uint64_t) nf;
        pu = f.up_row() * (uint64_t) nf;
        pd = f.d_row * (uint64_t) ex;
        if (fused) {
            const strata::TensorInfo* gu = igu->second.second;
            if ((2 * pg) % 512 || pd % 512)
                return fail(err, nm("*") + ": an expert's slices are no whole 512-byte sectors (" + std::to_string(2 * pg) + ", " +
                                 std::to_string(pd) + " bytes): no O_DIRECT reads of them");
            const size_t sh_gu = igu->second.first, sh_d = id->second.first;
            const strata::GgufFile &gf_gu = *xg[sh_gu], &gf_d = *xg[sh_d];
            l.f_shard[0] = l.f_shard[1] = sh_gu;
            l.f_shard[2] = sh_d;
            l.f_off[0] = gf_gu.data_start() + gu->offset;
            l.f_off[1] = l.f_off[0] + pg;
            l.f_off[2] = gf_d.data_start() + d->offset;
            if (l.f_off[0] + (2 * pg) * (uint64_t) NE > gf_gu.file_size())
                return fail(err, gf_gu.path() + ": " + gu->name + " runs past its end");
            if (l.f_off[2] + pd * (uint64_t) NE > gf_d.file_size())
                return fail(err, gf_d.path() + ": " + d->name + " runs past its end");
            const uint64_t head = (l.f_off[0] % 512) | (l.f_off[2] % 512);
            f.up_off = pg;   // gate and up are concatenated back to back in ffn_gate_up_exps
            if (!head && (2 * pg) % 4096 == 0 && pd % 4096 == 0) {
                f.down_off = 2 * pg;
                f.bytes = 2 * pg + pd;
                l.rec_stride = (f.bytes + 4095) & ~(uint64_t) 4095;
            } else {
                f.down_off = (2 * pg + 1024 + 4095) & ~(uint64_t) 4095;
                f.bytes = f.down_off + pd;
                l.rec_stride = (f.bytes + 512 + 4095) & ~(uint64_t) 4095;
            }
            l.eg = xg[sh_gu]->tensor_data(*gu);
            l.eu = l.eg + pg;
            l.ed = xg[sh_d]->tensor_data(*d);
            l.rec_fused = true;
            ++n_fused;
        } else {
            const strata::TensorInfo *g = ig->second.second, *u = iu->second.second;
            if (pg % 512 || pu % 512 || pd % 512)
                return fail(err, nm("*") + ": an expert's slices are no whole 512-byte sectors (" + std::to_string(pg) + ", " +
                                 std::to_string(pu) + ", " + std::to_string(pd) + " bytes): no O_DIRECT reads of them");
            const strata::TensorInfo* t3[3] = {g, u, d};
            const size_t sh3[3] = {ig->second.first, iu->second.first, id->second.first};
            const uint64_t sz3[3] = {pg, pu, pd};
            uint64_t head = 0;
            for (int r = 0; r < 3; ++r) {
                const strata::GgufFile& gf = *xg[sh3[r]];
                l.f_shard[r] = sh3[r];
                l.f_off[r] = gf.data_start() + t3[r]->offset;
                if (l.f_off[r] + sz3[r] * (uint64_t) NE > gf.file_size())
                    return fail(err, gf.path() + ": " + t3[r]->name + " runs past its end");
                head |= l.f_off[r] % 512;
            }
            if (!head && pg % 4096 == 0 && pu % 4096 == 0 && pd % 4096 == 0) {
                f.up_off = pg;
                f.down_off = pg + pu;
                f.bytes = pg + pu + pd;
                l.rec_stride = (f.bytes + 4095) & ~(uint64_t) 4095;
            } else {
                f.up_off = (pg + 1024 + 4095) & ~(uint64_t) 4095;
                f.down_off = (f.up_off + pu + 1024 + 4095) & ~(uint64_t) 4095;
                f.bytes = f.down_off + pd;
                l.rec_stride = (f.bytes + 512 + 4095) & ~(uint64_t) 4095;
            }
            l.eg = xg[sh3[0]]->tensor_data(*g);
            l.eu = xg[sh3[1]]->tensor_data(*u);
            l.ed = xg[sh3[2]]->tensor_data(*d);
            l.rec_fused = false;
        }
        }
        l.fmt = f;
        l.sg = (size_t) pg;
        l.su = (size_t) pu;
        l.sd = (size_t) pd;
        l.rec_gguf = true;
        l.blob_contiguous = false;
        hp.rec_type[(size_t) il] = gu_type;
        hp.rec_dtype[(size_t) il] = (int) d->type;
        blob_max = std::max(blob_max, l.fmt.bytes);
        if (il < hp.n_layer || hp.arch == Arch::mistral5) {
            if (mmq::built() && mmq::supported(l.fmt.gu_type) && mmq::supported(l.fmt.up_type()) && mmq::supported(l.fmt.d_type)) {
                const size_t gu_need = l.fmt.non_gated
                                           ? mmq::matrix_bytes(l.fmt.gu_type, nf, ex)
                                           : l.fmt.mixed_gu()
                                                 ? mmq::matrix_bytes(l.fmt.gu_type, nf, ex) +
                                                       mmq::matrix_bytes(l.fmt.up_type(), nf, ex) + 4096 + 256
                                                 : mmq::matrix_bytes(l.fmt.gu_type, 2 * nf, ex);
                gub_max = std::max(gub_max, gu_need);
                db_max = std::max(db_max, mmq::matrix_bytes(l.fmt.d_type, ex, nf));
            } else {
                mmq_all = false;
            }
        }
        ++n_gguf;
    }
    if (opt.verbose)
        fprintf(stderr, "strata-x: routed experts of %d layers (%s) from the GGUF set %s (%zu files, %zu there)%s\n", n_gguf,
                n_nongated == n_gguf ? "2-slice non-gated up/down"
                : n_fused == n_gguf  ? "2-slice fused gate_up/down"
                : (n_fused > 0 || n_nongated > 0) ? "mixed expert layouts"
                                                  : "3-slice gate/up/down",
                opt.experts_gguf.c_str(), paths.size(),
                (size_t) std::count_if(xg.begin(), xg.end(), [](const auto& p) { return p != nullptr; }),
                n_pack ? (", " + std::to_string(n_pack) + " layers' records from the pack " + opt.pack).c_str() : "");
    return load_experts_tail(err);
}

/// The record readers and the CPU pool (after the layers' records: load_record_layers, load_experts_gguf)
bool Engine::Impl::load_experts_tail(std::string& err) {
    if (!rec_io_init(err)) return false;
    // Opt-in STRATA_POOL_TASKS=N: cut each row phase of the CPU pool into N tasks for finer load balance across
    // workers; every row is still computed by one thread, so outputs are unchanged.
    const char* pt = std::getenv("STRATA_POOL_TASKS");
    const int pool_tasks = pt ? std::clamp(std::atoi(pt), 0, kc::ExpertPool::kMaxTasks) : 0;
    pool = std::make_unique<kc::ExpertPool>(opt.threads, opt.pin, true, kc::PoolAffinity::All, pool_tasks);
    if (opt.verbose) {
        const std::string src_desc = !opt.pack.empty() ? ("record files in " + opt.pack) : ("GGUF set " + opt.experts_gguf);
        fprintf(stderr, "strata-x: routed experts from %lld layers (%s); CPU expert pool, %d workers + the host%s\n",
                (long long) (n_xl - hp.n_dense), src_desc.c_str(), pool->workers(),
                pool_tasks > 0 ? (", " + std::to_string(pool_tasks) + " tasks a phase (STRATA_POOL_TASKS)").c_str() : "");
    }
    act_q.resize((size_t) kTmax * kc::kNativeActBytes);
    return true;
}

/// /proc/meminfo's MemAvailable in bytes (0 when unreadable)
uint64_t mem_available_bytes() {
    uint64_t kb = 0;
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f))
            if (strncmp(line, "MemAvailable:", 13) == 0) {
                kb = strtoull(line + 13, nullptr, 10);
                break;
            }
        fclose(f);
    }
    return kb * 1024ull;
}

/// /proc/meminfo's MemFree in bytes (0 when unreadable)
static uint64_t mem_free_bytes() {
    uint64_t kb = 0;
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f))
            if (strncmp(line, "MemFree:", 8) == 0) {
                kb = strtoull(line + 8, nullptr, 10);
                break;
            }
        fclose(f);
    }
    return kb * 1024ull;
}

/// /proc/vmstat's cumulative pswpout pages (0 when unreadable)
static uint64_t vmstat_pswpout() {
    uint64_t v = 0;
    if (FILE* f = fopen("/proc/vmstat", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f))
            if (strncmp(line, "pswpout ", 8) == 0) {
                v = strtoull(line + 8, nullptr, 10);
                break;
            }
        fclose(f);
    }
    return v;
}

/// STRATA_DSV41_BOUNCE: stage si's bounce slots - N for every stage, or (moex, DSV41_BACKLOG #66) N0,N1,... stage by stage
/// (a stage the list leaves out keeps Stage::kRecBounce); unset: Stage::kRecBounce
static int bounce_slots(size_t si) {
    const char* e = ssd_env("BOUNCE");
    if (!e) return Stage::kRecBounce;
    if (!strchr(e, ',')) return std::atoi(e);
    for (size_t i = 0;; ++i) {
        if (i == si) return *e && *e != ',' ? std::atoi(e) : Stage::kRecBounce;
        const char* c = strchr(e, ',');
        if (!c) return Stage::kRecBounce;
        e = c + 1;
    }
}

/// Allocate pinned host blocks of the given sizes (4 KiB multiples) into out; reg[k] = block k's bytes when it was
/// registered (freed with cudaHostUnregister and munmap), 0 when cudaHostAlloc'ed (cudaFreeHost).
/// STRATA_SSD_FAST_PIN=1 (opt-in): anonymous memory faulted in by 8 threads a block ahead of cudaHostRegister
/// (portable, mapped) to avoid holding the driver lock across the whole allocation. Any block that fails to map
/// or register falls back to cudaHostAlloc; returns false if cudaHostAlloc fails.
bool huge_pin() {
    static const bool on = [] {
        const char* e = ssd_env("HUGE_PIN");
        return e && e[0] == '1';
    }();
    return on;
}


/// moex (DSV41_BACKLOG #102): an anonymous mapping of `bytes` starting on a 2 MiB boundary (the padding's head and tail
/// unmapped again, so munmap(p, bytes) frees it whole), or nullptr
static void* map_2m(uint64_t bytes) {
    constexpr uint64_t kAlign = 2ull << 20;
    void* raw = mmap(nullptr, (size_t) (bytes + kAlign), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t start = (uintptr_t) raw, aligned = (start + kAlign - 1) & ~(uintptr_t) (kAlign - 1);
    if (aligned > start) munmap(raw, aligned - start);
    const uintptr_t end = aligned + bytes, raw_end = start + bytes + kAlign;
    if (raw_end > end) munmap((void*) end, raw_end - end);
    return (void*) aligned;
}

namespace {
std::mutex huge_mu;
std::map<uint8_t*, uint64_t> huge_live;   // alloc_pinned's huge-page buffers (munmap'ed by free_pinned), the rest cudaHostAlloc'ed
}  // namespace

uint8_t* alloc_pinned(uint64_t bytes) {
    if (huge_pin()) {
        if (void* m = map_2m(bytes)) {
            bool huge = true;
            madvise(m, (size_t) bytes, MADV_DONTFORK);
            strata::core::fault_in_paced(m, bytes, 8, &huge, nullptr);
            if (cudaHostRegister(m, (size_t) bytes, cudaHostRegisterPortable) == cudaSuccess) {
                std::lock_guard<std::mutex> lk(huge_mu);
                huge_live[static_cast<uint8_t*>(m)] = bytes;
                return static_cast<uint8_t*>(m);
            }
            (void) cudaGetLastError();
            munmap(m, (size_t) bytes);
        }
    }
    uint8_t* p = nullptr;
    return cudaHostAlloc((void**) &p, (size_t) bytes, cudaHostAllocPortable) == cudaSuccess ? p : nullptr;
}

void free_pinned(uint8_t* p) {
    if (!p) return;
    {
        std::lock_guard<std::mutex> lk(huge_mu);
        if (auto it = huge_live.find(p); it != huge_live.end()) {
            cudaHostUnregister(p);
            munmap(p, (size_t) it->second);
            huge_live.erase(it);
            return;
        }
    }
    cudaFreeHost(p);
}

static bool pin_blocks(const std::vector<uint64_t>& bytes, std::vector<uint8_t*>& out, std::vector<uint64_t>& reg,
                       std::thread* async = nullptr, std::atomic<uint64_t>* pending = nullptr,
                       std::atomic<size_t>* faulted_out = nullptr, int dev = 0) {
    const size_t nb = bytes.size();
    out.assign(nb, nullptr);
    reg.assign(nb, 0);
    if (const char* e = ssd_env("FAST_PIN"); e && e[0] == '1' && async) {
        // moex (DSV41_PLAN §73): the blocks mapped now, faulted in and registered by *async (the caller joins it before the
        // memory is copied to a GPU): a block that maps not is cudaHostAlloc'ed now; one that registers not stays mapped,
        // unregistered (a copy from it takes the driver's staged path), its reg its size all the same (munmap at the end)
        const bool huge0 = huge_pin();
        std::vector<char> mapped(nb, 0);
        uint64_t tot = 0;
        for (size_t k = 0; k < nb; ++k) {
            void* m = huge0 ? map_2m(bytes[k])
                            : mmap(nullptr, (size_t) bytes[k], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m == MAP_FAILED || m == nullptr) {
                if (cudaHostAlloc((void**) &out[k], (size_t) bytes[k], cudaHostAllocPortable) != cudaSuccess) return false;
                continue;
            }
            madvise(m, (size_t) bytes[k], MADV_DONTFORK);
            out[k] = static_cast<uint8_t*>(m);
            mapped[k] = 1;
            tot += bytes[k];
        }
        pending->store(tot, std::memory_order_release);
        faulted_out->store(0, std::memory_order_release);
        *async = std::thread([bytes, mapped, &out, &reg, pending, faulted_out, huge0, dev] {
            bool huge = huge0;
            std::string huge_note;
            cudaSetDevice(dev);
            constexpr uint64_t kThreads = 8;
            for (size_t k = 0; k < bytes.size(); ++k) {
                if (mapped[k] && huge) {
                    strata::core::fault_in_paced(out[k], bytes[k], (int) kThreads, &huge, &huge_note);
                } else if (mapped[k]) {
                    if (huge_pin()) madvise(out[k], (size_t) bytes[k], MADV_NOHUGEPAGE);
                    const uint64_t pages = bytes[k] / 4096, per = (pages + kThreads - 1) / kThreads;
                    std::vector<std::thread> ts;
                    for (uint64_t t = 0; t < kThreads; ++t)
                        ts.emplace_back([&, t] {
                            volatile uint8_t* p = out[k];
                            for (uint64_t pg = t * per; pg < std::min(pages, (t + 1) * per); ++pg) p[pg * 4096] = 0;
                        });
                    for (auto& t : ts) t.join();
                }
                faulted_out->store(k + 1, std::memory_order_release);
                if (mapped[k]) {
                    if (cudaHostRegister(out[k], (size_t) bytes[k], cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess)
                        (void) cudaGetLastError();
                    reg[k] = bytes[k];
                    pending->fetch_sub(bytes[k], std::memory_order_acq_rel);
                }
            }
            if (!huge_note.empty()) fprintf(stderr, "strata-x: pinned blocks: %s\n", huge_note.c_str());
        });
        return true;
    }
    if (const char* e = ssd_env("FAST_PIN"); e && e[0] == '1') {
        // Opt-in STRATA_SSD_HUGE_PIN=1: align blocks to 2 MiB pages to reduce IOMMU/TLB overhead during GPU host reads.
        // Faulted in paced (strata::core::fault_in_paced) so huge-page requests stop for remaining blocks if compaction stalls.
        bool huge = huge_pin();
        for (size_t k = 0; k < nb; ++k) {
            void* m = huge ? map_2m(bytes[k])
                           : mmap(nullptr, (size_t) bytes[k], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m == MAP_FAILED || m == nullptr) continue;
            madvise(m, (size_t) bytes[k], MADV_DONTFORK);   // like the driver's allocation: never copied into a child
            out[k] = static_cast<uint8_t*>(m);
        }
        std::atomic<size_t> faulted{0};
        std::string huge_note;
        std::thread fl([&] {
            constexpr uint64_t kThreads = 8;
            for (size_t k = 0; k < nb; ++k) {
                if (out[k] && huge) {
                    strata::core::fault_in_paced(out[k], bytes[k], (int) kThreads, &huge, &huge_note);
                } else if (out[k]) {
                    if (huge_pin()) madvise(out[k], (size_t) bytes[k], MADV_NOHUGEPAGE);   // (stopped: the rest on 4 KB pages)
                    const uint64_t pages = bytes[k] / 4096, per = (pages + kThreads - 1) / kThreads;
                    std::vector<std::thread> ts;
                    for (uint64_t t = 0; t < kThreads; ++t)
                        ts.emplace_back([&, t] {
                            volatile uint8_t* p = out[k];
                            for (uint64_t pg = t * per; pg < std::min(pages, (t + 1) * per); ++pg) p[pg * 4096] = 0;
                        });
                    for (auto& t : ts) t.join();
                }
                faulted.store(k + 1, std::memory_order_release);
            }
        });
        for (size_t k = 0; k < nb; ++k) {
            while (faulted.load(std::memory_order_acquire) <= k) std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (!out[k]) continue;
            if (cudaHostRegister(out[k], (size_t) bytes[k], cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
                reg[k] = bytes[k];
            } else {
                (void) cudaGetLastError();   // a sticky error would name a later call
                munmap(out[k], (size_t) bytes[k]);
                out[k] = nullptr;
            }
        }
        fl.join();
        if (!huge_note.empty()) fprintf(stderr, "strata-x: pinned blocks: %s\n", huge_note.c_str());
    }
    for (size_t k = 0; k < nb; ++k)
        if (!out[k] && cudaHostAlloc((void**) &out[k], (size_t) bytes[k], cudaHostAllocPortable) != cudaSuccess) {
            out[k] = nullptr;
            return false;
        }
    return true;
}

bool Engine::Impl::rec_io_init(std::string& err) {
    // moex (DSV41_PLAN §18), opt-in STRATA_DSV41_DRIVE_GUARD=1 (=floor: held at its floor, a check): the drive guard, before
    // the record readers and init_cache's load pass, which ask it for their limits (drive_guard.hpp)
    if (const char* g = ssd_env("DRIVE_GUARD"); g && (std::strcmp(g, "1") == 0 || std::strcmp(g, "floor") == 0)) {
        const char* st = ssd_env("DRIVE_GUARD_STAT");
        const std::string where = !opt.pack.empty() ? opt.pack : opt.experts_gguf.substr(0, opt.experts_gguf.find_last_of('/'));
        const std::string path = st && st[0] ? std::string(st) : dsv41::DriveGuard::disk_stat(where);
        if (path.empty())
            fprintf(stderr, "strata-x: the drive guard: no disk counters for %s - it stays off\n", where.c_str());
        else
            dsv41::DriveGuard::start(path, std::strcmp(g, "floor") == 0, opt.verbose);
    }
    auto r = std::make_unique<RecordIo>();
    r->fd.assign((size_t) n_xl, -1);
    for (int64_t il = hp.n_dense; il < n_xl; ++il) {
        if (!L[(size_t) il].rec_stride) continue;
        if (L[(size_t) il].rec_stride % 4096) return fail(err, "deepseek41: a record stride that is no 4 KiB multiple (no O_DIRECT reads)");
        if (L[(size_t) il].rec_gguf) {   // moex (the GGUF set): its slices are read from the set's files (opened below)
            r->slot = std::max<uint64_t>(r->slot, L[(size_t) il].rec_stride);
            continue;
        }
        const std::string path = opt.pack + "/" + hp.rec_file[(size_t) il];
        const int fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) return fail(err, "cannot open " + path + " for O_DIRECT reads");
        // moex (DSV41_BACKLOG #102): the records are only read O_DIRECT, so what the page cache holds of them is dead weight -
        // dropped before the huge pages are asked for, so they find free memory instead of compacting (dsx's lesson)
        if (huge_pin()) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        r->fd[(size_t) il] = fd;
        r->slot = std::max<uint64_t>(r->slot, L[(size_t) il].rec_stride);
    }
    r->xfd.assign(xg.size(), -1);   // moex (the GGUF set): its files, O_DIRECT, as the record files
    for (size_t i = 0; i < xg.size(); ++i) {
        if (!xg[i]) continue;
        const int fd = open(xg[i]->path().c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) return fail(err, "cannot open " + xg[i]->path() + " for O_DIRECT reads");
        if (huge_pin()) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        r->xfd[i] = fd;
    }
    if (!r->slot) return true;   // no records
    // 4 MiB pieces of several records in flight; read-ahead on 2 readers at most (moex, §32: STRATA_DSV41_AHEAD_READERS=N;
    // opt-in STRATA_DSV41_IO_READERS=N overrides total reader threads, default 12)
    const char* ar = ssd_env("AHEAD_READERS");
    const char* nr = ssd_env("IO_READERS");
    const int n_readers = nr && nr[0] ? std::clamp(std::atoi(nr), 1, 16) : 12;
    r->n_readers = n_readers;
    r->io = std::make_unique<dsv41::ExpertIo>(n_readers, ar ? std::clamp(std::atoi(ar), 1, n_readers) : std::min(2, n_readers));
    set_dev(stages[0]->dev);
    // 64 slots: one window's layer misses, the next layer's read-ahead, and the last few layers' records again; more
    // (--ssd-cache-gib): the records the decode used lately, out of the RAM copy's budget (init_cache plans after this)
    r->layer_pool.assign((size_t) n_xl, 0);
    std::vector<uint64_t> pool_n;   // slots per pool
    if (opt.ssd_cache_gib > 0) {   // a pool per record size, its share of the bytes by its layers' record bytes
        std::map<uint64_t, uint64_t> share;   // stride -> total record bytes in this pool
        uint64_t all = 0;
        const bool b3_mtp_cpu = std::getenv("STRATA_B3_MTP_CPU") && std::getenv("STRATA_B3_MTP_CPU")[0] == '1';
        const bool m5_mtp_cpu = std::getenv("STRATA_M5_MTP_CPU") && std::getenv("STRATA_M5_MTP_CPU")[0] == '1';
        const bool has_nx_exps = mtp_on && n_xl > hp.n_layer &&
                                 (hp.arch == Arch::bailingmoe3 || (hp.arch == Arch::mistral5 && hp.is_moe(hp.n_layer)));
        const bool nx_vram = has_nx_exps && (hp.arch == Arch::bailingmoe3 ? !b3_mtp_cpu : !m5_mtp_cpu);
        const bool nx_want_pin = has_nx_exps && (hp.arch == Arch::bailingmoe3 ? b3_mtp_cpu : m5_mtp_cpu);
        const uint64_t nx_st = has_nx_exps ? L[(size_t) hp.n_layer].rec_stride : 0;
        for (int64_t il = hp.n_dense; il < n_xl; ++il)
            if (const uint64_t st = L[(size_t) il].rec_stride) {
                if ((nx_vram || nx_want_pin) && il >= hp.n_layer) continue;
                share[st] += st;
                all += st;
            }
        double bytes = opt.ssd_cache_gib * 1073741824.0;
        // moex (DSV41_BACKLOG #48): the cache is pinned before the RAM copy is sized (init_cache), so it keeps the RAM copy's
        // headroom itself - at most MemAvailable minus resident_headroom_gib (28 GiB: 17 GiB free froze the desktop twice); the
        // RAM copy then gets what is left above the headroom, 0 when the cache took it all
        const double head = (opt.experts_in_ram == 1 ? std::min(opt.resident_headroom_gib, 4.0) : opt.resident_headroom_gib) * 1073741824.0;
        if (const uint64_t avail = mem_available_bytes(); avail > 0 && bytes > (double) avail - head) {
            const double room = std::max(0.0, (double) avail - head);
            fprintf(stderr, "strata-x: SSD tier: the cache cut from %.1f to %.1f GiB: MemAvailable %.1f GiB, headroom %.0f GiB\n",
                    bytes / 1073741824.0, room / 1073741824.0, (double) avail / 1073741824.0, head / 1073741824.0);
            bytes = room;
        }
        // the drafter's own pool (STRATA_B3_MTP_CPU / STRATA_M5_MTP_CPU) comes out of the cache's budget.  A budget that cannot hold
        // it and 1 GiB for the trunk gives it none: its layer then shares the trunk's pools like any other, instead of its pool
        // being pinned beyond the budget
        const double nx_need = nx_want_pin ? (double) hp.n_expert * (double) nx_st : 0.0;
        const bool nx_pin_ram = nx_need > 0.0 && bytes > nx_need + 1073741824.0;
        const double trunk_bytes = nx_pin_ram ? bytes - nx_need : bytes;
        if (nx_need > 0.0 && !nx_pin_ram) {
            fprintf(stderr, "strata-x: SSD tier: a cache of %.1f GiB has no room for the MTP experts' own pool (%.1f GiB): they share "
                            "the trunk's\n", bytes / 1073741824.0, nx_need / 1073741824.0);
            for (int64_t il = hp.n_layer; il < n_xl; ++il)
                if (const uint64_t st = L[(size_t) il].rec_stride) {
                    share[st] += st;
                    all += st;
                }
        }
        // One pool per record size.  Opt-in STRATA_SSD_POOL_BUCKETS=1: sizes close to each other share a pool of the largest
        // one's slots, for sets whose layers' experts come in many sizes (Mistral 5 Flash's pruned early layers), where a pool
        // of its own leaves a layer few slots - the price: a smaller record leaves a part of its slot unused, so the same RAM
        // holds fewer of them.
        const bool bucket_on = ssd_env_flag("POOL_BUCKETS", false);
        std::vector<std::pair<uint64_t, uint64_t>> pools_spec;   // ascending (pool_stride, total_record_bytes)
        if (bucket_on && share.size() > 2) {
            struct SInfo {
                uint64_t st, min_st, bytes, nl;
            };
            std::vector<SInfo> sv;
            sv.reserve(share.size());
            for (const auto& [st, b] : share) sv.push_back({st, st, b, b / std::max<uint64_t>(1, st)});
            std::vector<SInfo> bk;   // built top-down so full-width layers keep 0% slack; reversed below
            for (size_t i = sv.size(); i-- > 0;) {
                if (bk.empty() || sv[i].st * 100 < bk.back().st * 72) {
                    bk.push_back(sv[i]);
                } else {
                    bk.back().min_st = sv[i].min_st;
                    bk.back().bytes += sv[i].bytes;
                    bk.back().nl += sv[i].nl;
                }
            }
            while (bk.size() >= 2 && bk.back().nl <= 2 && bk.back().min_st * 165 >= bk[bk.size() - 2].st * 100) {
                bk[bk.size() - 2].min_st = bk.back().min_st;
                bk[bk.size() - 2].bytes += bk.back().bytes;
                bk[bk.size() - 2].nl += bk.back().nl;
                bk.pop_back();
            }
            std::reverse(bk.begin(), bk.end());
            pools_spec.reserve(bk.size());
            for (const auto& b : bk) pools_spec.push_back({b.st, b.bytes});
            if (opt.verbose && pools_spec.size() < share.size())
                fprintf(stderr, "strata-x: SSD tier: the layers' %zu record sizes share %zu pools (STRATA_SSD_POOL_BUCKETS)\n",
                        share.size(), pools_spec.size());
        } else {
            pools_spec.reserve(share.size());
            for (const auto& [st, b] : share) pools_spec.push_back({st, b});
        }
        for (const auto& [st, b] : pools_spec) {
            r->pool_stride.push_back(st);
            const uint64_t want = (uint64_t) (trunk_bytes * (double) b / (double) std::max<uint64_t>(1, all) / (double) st);
            pool_n.push_back(std::max<uint64_t>(16, want));
        }
        const size_t n_trunk_pools = r->pool_stride.size();
        const auto trunk_end = r->pool_stride.begin() + (ptrdiff_t) n_trunk_pools;
        if (nx_pin_ram && nx_st > 0) {
            r->nx_pool = (int) r->pool_stride.size();
            r->pool_stride.push_back(nx_st);
            pool_n.push_back((uint64_t) hp.n_expert);
        } else if (nx_st > 0 &&
                   (bucket_on ? (std::lower_bound(r->pool_stride.begin(), trunk_end, nx_st) == trunk_end)
                              : (share.find(nx_st) == share.end()))) {
            r->pool_stride.push_back(nx_st);
            pool_n.push_back(16ull);
        }
        for (int64_t il = hp.n_dense; il < n_xl; ++il)
            if (const uint64_t st = L[(size_t) il].rec_stride) {
                if (il >= hp.n_layer && r->nx_pool >= 0) {
                    r->layer_pool[(size_t) il] = r->nx_pool;
                } else if (il < hp.n_layer || bucket_on) {
                    auto end_it = r->pool_stride.begin() + (ptrdiff_t) (il < hp.n_layer ? n_trunk_pools : r->pool_stride.size());
                    auto it = std::lower_bound(r->pool_stride.begin(), end_it, st);
                    r->layer_pool[(size_t) il] = (int) (it - r->pool_stride.begin());
                } else {
                    auto it = std::find(r->pool_stride.begin(), r->pool_stride.end(), st);
                    r->layer_pool[(size_t) il] = (int) (it - r->pool_stride.begin());
                }
            }
    } else {
        r->pool_stride.push_back(r->slot);
        pool_n.push_back(64);
    }
    r->pool_slots.resize(r->pool_stride.size());
    const auto ta = clk::now();
    std::vector<uint64_t> blk_bytes;   // the cache's blocks: kGroup slots of a pool each
    for (size_t pi = 0; pi < r->pool_stride.size(); ++pi)
        for (uint64_t i = 0; i < pool_n[pi]; i += RecordIo::kGroup)
            blk_bytes.push_back(std::min<uint64_t>(RecordIo::kGroup, pool_n[pi] - i) * r->pool_stride[pi]);
    static const bool pin_async = [] {   // moex (DSV41_PLAN §73): STRATA_DSV41_PIN_ASYNC=0: the cache pinned before this returns
        const char* e = ssd_env("PIN_ASYNC");
        return !(e && e[0] == '0');
    }();
    if (!(pin_async ? pin_blocks(blk_bytes, r->blocks, r->block_reg, &r->pin_thr, &r->pin_pending, &r->blocks_faulted, stages[0]->dev)
                    : pin_blocks(blk_bytes, r->blocks, r->block_reg)))
        return fail(err, "the SSD cache's pinned slots");
    for (size_t pi = 0, k = 0; pi < r->pool_stride.size(); ++pi) {
        const uint64_t st = r->pool_stride[pi];
        for (uint64_t i = 0; i < pool_n[pi]; i += RecordIo::kGroup, ++k) {
            const uint64_t n = std::min<uint64_t>(RecordIo::kGroup, pool_n[pi] - i);
            r->block_first.push_back((int) r->cs.size());   // (moex, §63 step 2: a block's slots, for lending it)
            r->block_n.push_back((int) n);
            for (uint64_t j = 0; j < n; ++j) {
                RecordIo::Slot c;
                c.p = r->blocks[k] + j * st;
                c.pool = (int) pi;
                r->pool_slots[pi].push_back((int) r->cs.size());
                r->cs.push_back(std::move(c));
            }
        }
    }
    r->slot_block.assign(r->cs.size(), 0);
    for (size_t k = 0; k < r->block_first.size(); ++k)
        for (int i = r->block_first[k]; i < r->block_first[k] + r->block_n[k]; ++i) r->slot_block[(size_t) i] = (int) k;
    const bool pin_bg = r->pin_thr.joinable();
    const size_t n_reg = pin_bg ? 0 : (size_t) std::count_if(r->block_reg.begin(), r->block_reg.end(), [](uint64_t b) { return b > 0; });
    r->ppin.assign(r->cs.size(), 0);
    r->hold.assign(r->cs.size(), 0);
    r->lent.assign(r->cs.size(), 0);
    r->dpin.assign(r->cs.size(), 0);
    // Keep lent experts' records in the SSD cache across the prompt for refill (on by default; STRATA_SSD_PROMPT_KEEP=0
    // disables). STRATA_SSD_PROMPT_KEEP_SHARE=F (0 by default) caps the fraction of each pool that other prompt reads may
    // occupy so prompt insertions do not evict records needed a few layers later.
    if (const char* e = ssd_env("PROMPT_KEEP"); !(e && e[0] == '0')) {
        const char* sh = ssd_env("PROMPT_KEEP_SHARE");
        const double f = sh ? std::clamp(std::atof(sh), 0.0, 1.0) : 0.0;
        r->keep_on = true;
        r->kept.assign(r->pool_slots.size(), 0);
        r->kept_done.assign(r->pool_slots.size(), 0);
        r->kept_cold.assign(r->pool_slots.size(), 0);
        for (const auto& ps : r->pool_slots) r->keep_cap.push_back((int) (f * (double) ps.size()));
        const char* lg = ssd_env("PROMPT_KEEP_LONG");   // opt-in: a long prompt's reads kept for its later chunks
        const double fl = lg ? std::clamp(std::atof(lg), 0.0, 1.0) : 0.0;
        for (const auto& ps : r->pool_slots) r->keep_cap_long.push_back((int) (fl * (double) ps.size()));
    }
    // Speculative decode read-ahead is opt-in (STRATA_SSD_AHEAD=d, 1..8 layers ahead) because mispredicted prefetches
    // consume drive bandwidth and evict useful cached records.
    if (const char* e = ssd_env("AHEAD"); e && e[0] >= '1' && e[0] <= '8') {
        r->ahead_on = true;
        ahead_d = e[0] - '0';
    }
    for (size_t si = 0; si < stages.size(); ++si) {   // the prompt stream's bounce slots, per stage (each stage's issuer reads
        Stage& g = *stages[si];                         // on its own thread)
        set_dev(g.dev);
        const int nb = std::clamp(bounce_slots(si), 4, 512);
        // Size each stage's bounce slots to that stage's max layer record stride (saves pinned RAM on stages holding smaller quants).
        uint64_t stage_slot = 0;
        const int64_t le_hi = g.last ? n_xl : g.le;
        for (int64_t il = g.lb; il < le_hi; ++il)
            if (L[(size_t) il].rec_stride) stage_slot = std::max<uint64_t>(stage_slot, L[(size_t) il].rec_stride);
        if (stage_slot == 0) stage_slot = r->slot;
        g.rbounce_stride = stage_slot;
        g.rbounce.assign((size_t) nb, nullptr);
        g.rbounce_ev.assign((size_t) nb, nullptr);
        std::vector<uint64_t> breg;   // a block each (never freed, as before: the process's end frees them)
        if (!pin_blocks(std::vector<uint64_t>((size_t) nb, stage_slot), g.rbounce, breg))
            return fail(err, "the SSD tier's bounce slots on GPU " + std::to_string(g.dev));
        for (int i = 0; i < nb; ++i)
            if (cudaEventCreateWithFlags(&g.rbounce_ev[i], cudaEventDisableTiming) != cudaSuccess)
                return fail(err, "the SSD tier's bounce slots on GPU " + std::to_string(g.dev));
    }
    reset_dev_cache();
    if (opt.verbose) {
        std::string pools;
        double gib = 0;
        for (size_t pi = 0; pi < r->pool_stride.size(); ++pi) {
            char b[96];
            snprintf(b, sizeof b, "%s%zu of %.1f MiB", pi ? " + " : "", r->pool_slots[pi].size(), r->pool_stride[pi] / 1048576.0);
            pools += b;
            gib += r->pool_slots[pi].size() * (double) r->pool_stride[pi] / 1073741824.0;
        }
        char how[160] = "";
        if (pin_bg) snprintf(how, sizeof how, ": %zu blocks mapped, faulted in and registered beside the load (STRATA_DSV41_PIN_ASYNC=0: first)",
                             r->blocks.size());
        else if (n_reg) snprintf(how, sizeof how, ": %zu of %zu blocks faulted in and registered, STRATA_DSV41_FAST_PIN", n_reg, r->blocks.size());
        fprintf(stderr, "strata-x: SSD tier: records read with O_DIRECT (%d readers, a cache of %s slots = %.1f GiB pinned in %.1f s%s, "
                        "read-ahead %s), never through the page cache\n", r->n_readers, pools.c_str(), gib, ms_since(ta) / 1000.0, how,
                r->ahead_on ? "on" : "off");
    }
    static const bool bounce_cache = ssd_env_flag("BOUNCE_CACHE", false);
    if (bounce_cache && !r->pool_slots.empty()) {
        // Borrow prompt rbounce pinned buffers as extra Tier-2a decode cache slots, distributed across compatible pools
        // (pool_stride[pi] <= brefs[idx].stride) so per-stage bounce buffers are never overrun.
        struct BRef {
            uint8_t* p;
            int stage;
            int b;
            uint64_t stride;
        };
        std::vector<BRef> brefs;
        for (size_t st_i = 0; st_i < stages.size(); ++st_i) {
            Stage& g = *stages[st_i];
            g.rbounce_used.assign(g.rbounce.size(), 0);
            const uint64_t bst = g.rbounce_stride ? g.rbounce_stride : r->slot;
            for (size_t bi = 0; bi < g.rbounce.size(); ++bi) brefs.push_back({g.rbounce[bi], (int) st_i, (int) bi, bst});
        }
        const size_t np = r->pool_slots.size();
        std::vector<size_t> w(np, 0), target(np, 0);
        size_t wsum = 0;
        for (size_t pi = 0; pi < np; ++pi) {
            if ((int) pi == r->nx_pool) continue;
            w[pi] = r->pool_slots[pi].size();
            wsum += w[pi];
        }
        for (size_t pi = 0; pi < np; ++pi)
            target[pi] = (int) pi == r->nx_pool ? 0 : (brefs.size() * w[pi] + wsum / 2) / std::max<size_t>(1, wsum);
        // Assign largest-stride pools first from bounce buffers big enough to hold them, then spill leftovers into
        // the largest compatible pool with remaining deficit (or largest compatible pool overall).
        std::vector<size_t> pool_order(np);
        for (size_t pi = 0; pi < np; ++pi) pool_order[pi] = pi;
        std::sort(pool_order.begin(), pool_order.end(), [&](size_t a, size_t b) { return r->pool_stride[a] > r->pool_stride[b]; });
        std::vector<uint8_t> used(brefs.size(), 0);
        std::vector<size_t> got(np, 0);
        double usable_gib = 0.0, raw_gib = 0.0;
        auto attach = [&](size_t bi, size_t pi) {
            used[bi] = 1;
            ++got[pi];
            RecordIo::Slot c;
            c.p = brefs[bi].p;
            c.pool = (int) pi;
            c.bounce = true;
            const int si = (int) r->cs.size();
            r->pool_slots[pi].push_back(si);
            r->cs.push_back(std::move(c));
            r->slot_block.push_back(-1);
            r->ppin.push_back(0);
            r->hold.push_back(0);
            r->lent.push_back(0);
            r->dpin.push_back(0);
            r->bounce_cache_slots.push_back({si, brefs[bi].stage, brefs[bi].b, -1, 0, 0});
            usable_gib += (double) r->pool_stride[pi] / 1073741824.0;
            raw_gib += (double) brefs[bi].stride / 1073741824.0;
        };
        for (size_t pi : pool_order) {
            for (size_t bi = 0; bi < brefs.size() && got[pi] < target[pi]; ++bi)
                if (!used[bi] && brefs[bi].stride >= r->pool_stride[pi]) attach(bi, pi);
        }
        for (size_t bi = 0; bi < brefs.size(); ++bi) {
            if (used[bi]) continue;
            for (size_t pi : pool_order) {
                if ((int) pi == r->nx_pool) continue;
                if (brefs[bi].stride >= r->pool_stride[pi]) {
                    attach(bi, pi);
                    break;
                }
            }
        }
        if (opt.verbose && !r->bounce_cache_slots.empty())
            fprintf(stderr, "strata-x: SSD tier: borrowed %zu prompt bounce buffers (+%.2f GiB usable pinned Tier-2a decode slots "
                            "in %.2f GiB bounce buffers; STRATA_SSD_BOUNCE_CACHE=1)\n",
                    r->bounce_cache_slots.size(), usable_gib, raw_gib);
    }
    if (opt.verbose) {
        if (r->keep_on)
            fprintf(stderr, "strata-x: SSD tier: a prompt's lent experts are kept in the SSD cache for it and its refill%s "
                            "(STRATA_DSV41_PROMPT_KEEP=0: off)\n", r->keep_cap[0] > 0 ? ", and its other reads up to STRATA_DSV41_PROMPT_KEEP_SHARE of "
                            "the slots" : "");
        // Print every SSD / DeepSeek switch set for this start (paths stripped to basename)
        std::string sw;
        for (char** e = environ; e && *e; ++e)
            if (strncmp(*e, "STRATA_DSV4", 11) == 0 || strncmp(*e, "STRATA_SSD_", 11) == 0) {
                std::string kv = *e + 7;
                if (const size_t eq = kv.find('='); eq != std::string::npos) {
                    std::string out = kv.substr(0, eq + 1), part;
                    for (size_t a = eq + 1; a <= kv.size(); ++a) {
                        if (a < kv.size() && kv[a] != ',') {
                            part += kv[a];
                            continue;
                        }
                        while (part.size() > 1 && (part.back() == '/' || part.back() == '\\')) part.pop_back();
                        if (const size_t sl = part.find_last_of("/\\"); sl != std::string::npos) part = part.substr(sl + 1);
                        out += part + (a < kv.size() ? "," : "");
                        part.clear();
                    }
                    kv = out;
                }
                sw += std::string(sw.empty() ? "" : " ") + kv;
            }
        fprintf(stderr, "strata-x: SSD/model switches: %s\n", sw.empty() ? "none" : sw.c_str());
    }
    rio = std::move(r);
    if (const char* ct = ssd_env("CACHE_TRACE"); ct && ct[0]) {   // (moex: a diagnosis, Impl::ctr)
        ctrace = std::fopen(ct, "wb");
        if (ctrace) {   // (its own buffer: glibc keeps its default size for a null one; flushed at each request's end)
            ctrace_buf.reset(new char[(size_t) 1 << 20]);
            std::setvbuf(ctrace, ctrace_buf.get(), _IOFBF, (size_t) 1 << 20);
        }
        FILE* pf = ctrace ? std::fopen((std::string(ct) + ".pools").c_str(), "w") : nullptr;
        if (ctrace && !pf) fprintf(stderr, "strata-x: STRATA_DSV41_CACHE_TRACE: its .pools file CANNOT OPEN\n");
        if (pf) {
            std::fprintf(pf, "%lld %lld %zu v2\n", (long long) n_xl, (long long) hp.n_expert, rio->pool_stride.size());
            for (size_t pi = 0; pi < rio->pool_stride.size(); ++pi)
                std::fprintf(pf, "%llu %zu\n", (unsigned long long) rio->pool_stride[pi], rio->pool_slots[pi].size());
            for (size_t il = 0; il < rio->layer_pool.size(); ++il) std::fprintf(pf, "%d%c", rio->layer_pool[il], il + 1 < rio->layer_pool.size() ? ' ' : '\n');
            std::fclose(pf);
        }
        const char* cb = std::strrchr(ct, '/');
        fprintf(stderr, "strata-x: STRATA_DSV41_CACHE_TRACE: the SSD cache's events into %s%s\n", cb ? cb + 1 : ct, ctrace ? "" : " - CANNOT OPEN");
    }
    if (const char* fr = ssd_env("FREE_REFILLED"); fr && fr[0] == '1' && !free_refilled())
        fprintf(stderr, "strata-x: STRATA_DSV41_FREE_REFILLED without STRATA_DSV41_SWAP_CACHE=1 and the async fills "
                        "(STRATA_DSV41_ASYNC_FILL not 0) - ignored (a swap-out would drop the record its cache copy was freed for)\n");
    return true;
}

namespace {
double memory_psi_some_avg10() {
    if (FILE* f = fopen("/proc/pressure/memory", "r")) {
        char line[256];
        double v = 0.0;
        while (fgets(line, sizeof line, f))
            if (strncmp(line, "some ", 5) == 0) {
                if (const char* p = strstr(line, "avg10=")) v = std::atof(p + 6);
                break;
            }
        fclose(f);
        return v;
    }
    return 0.0;
}

bool keep_own_pool() {
    static const bool on = [] {
        const char* e = ssd_env("KEEP_OWN_POOL");
        return e && e[0] == '1';
    }();
    return on;
}

int prompt_admit_cold() {
    static const int v = [] {
        const char* e = ssd_env("PROMPT_ADMIT_COLD");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}

void refund_elastic_kept(Engine::Impl::RecordIo& r, Engine::Impl::RecordIo::Slot& c, int64_t n_expert) {
    if (c.unpinned && c.kept_share && c.key >= 0) {
        const int64_t kl = c.key / n_expert;
        const int kp = r.layer_pool[(size_t) kl];
        if ((size_t) kp < r.kept.size() && r.kept[(size_t) kp] > 0) --r.kept[(size_t) kp];
        if (c.kept_share >= 2 && (size_t) kl < r.kept_layer.size() && r.kept_layer[(size_t) kl] > 0)
            --r.kept_layer[(size_t) kl];
    }
    c.kept_share = 0;
}

bool elastic_block_free(const Engine::Impl::RecordIo& r, size_t eb) {
    if (r.elastic_parked[eb] || r.elastic_reclaiming[eb]) return false;
    const int f = r.elastic_first[eb], n = r.elastic_n[eb];
    for (int i = f; i < f + n; ++i) {
        const auto& c = r.cs[(size_t) i];
        if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) return false;
        if (c.h && !c.h->done.load(std::memory_order_acquire)) return false;
    }
    return true;
}

/// Evict and MADV_DONTNEED coldest free active Tier-2b blocks until >= target_bytes reclaimed.
/// Returns (blocks_parked, bytes_reclaimed).  Calls madvise outside r.mu to keep r.mu hold time short.
std::pair<int, uint64_t> elastic_park_blocks(Engine::Impl& m, uint64_t target_bytes) {
    if (!m.rio || !m.rio->elastic_on || target_bytes == 0) return {0, 0};
    auto& r = *m.rio;
    std::vector<size_t> chosen;
    uint64_t planned = 0;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        const bool strong = Engine::Impl::strong_cache_on();
        struct Cand {
            uint64_t st;
            uint64_t t;
            size_t eb;
        };
        std::vector<Cand> cands;
        for (size_t eb = 0; eb < r.elastic_blocks.size(); ++eb) {
            if (!elastic_block_free(r, eb)) continue;
            if (!r.elastic_touched[eb]) continue;   // untouched virtual block holds 0 B physical RAM
            uint64_t mt = 0, mst = 0;
            for (int i = r.elastic_first[eb]; i < r.elastic_first[eb] + r.elastic_n[eb]; ++i) {
                mt = std::max(mt, r.cs[(size_t) i].tick);
                mst = std::max(mst, r.cs[(size_t) i].strong_tick);
            }
            cands.push_back({strong ? mst : 0u, mt, eb});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.st != b.st ? a.st < b.st : a.t < b.t;
        });
        if (r.cached.empty()) r.cached.assign((size_t) m.n_xl * m.hp.n_expert, 0);
        for (const Cand& cd : cands) {
            if (planned >= target_bytes) break;
            const size_t eb = cd.eb;
            for (int i = r.elastic_first[eb]; i < r.elastic_first[eb] + r.elastic_n[eb]; ++i) {
                auto& c = r.cs[(size_t) i];
                if (c.key >= 0) {
                    refund_elastic_kept(r, c, m.hp.n_expert);
                    m.ctr('E', c.key);
                    r.where.erase(c.key);
                    r.cached[(size_t) c.key] = 0;
                }
                c.key = -1;
                c.kept_share = 0;
                c.spec = false;
                c.tick = 0;
                c.strong_tick = 0;
            }
            r.elastic_parked[eb] = 1;
            r.elastic_reclaiming[eb] = 1;
            r.elastic_touched[eb] = 0;
            chosen.push_back(eb);
            planned += r.elastic_bytes[eb];
        }
    }
    for (const size_t eb : chosen) madvise(r.elastic_blocks[eb], (size_t) r.elastic_bytes[eb], MADV_DONTNEED);
    if (!chosen.empty()) {
        std::lock_guard<std::mutex> lk(r.mu);
        for (const size_t eb : chosen) r.elastic_reclaiming[eb] = 0;
    }
    return {(int) chosen.size(), planned};
}
}  // namespace

bool Engine::Impl::lend_buf_on() {
    static const bool on = [] {
        const char* e = ssd_env("LEND_BUF");
        return e && e[0] == '1';
    }();
    return on;
}

bool Engine::Impl::lend_persist_on() {
    static const bool on = [] {
        const char* e = ssd_env("LEND_PERSIST");
        return e && e[0] == '1';
    }();
    return on;
}

int Engine::Impl::strong_prob_pct() {
    static const int pct = [] {
        const char* e = ssd_env("STRONG_CACHE");
        if (!e || !e[0]) return 0;
        const int v = std::atoi(e);
        if (v < 2) return 0;
        return v == 2 ? 10 : std::clamp(v, 2, 50);
    }();
    return pct;
}

bool Engine::Impl::strong_cache_on() {
    static const bool on = [] {
        const char* e = ssd_env("STRONG_CACHE");
        return e && std::atoi(e) >= 1;
    }();
    return on;
}

/// Opt-in STRATA_DSV41_PROMPT_CACHE_GUARD=1 (0: off): enables long-prompt layer-ahead eviction protection
/// (long_below), active-slot probation sizing, and RING_KEEP no-evict handling under existing prompt-keep switches.
static bool prompt_cache_guard() {
    static const bool on = [] {
        const char* e = ssd_env("PROMPT_CACHE_GUARD");
        return e && e[0] == '1';
    }();
    return on;
}

bool Engine::Impl::init_ubounce(std::string& err) {
    if (!rio || !rio->slot) return true;
    for (size_t si = 0; si < stages.size(); ++si) {
        Stage& g = *stages[si];
        if (!g.ubounce.empty()) continue;
        set_dev(g.dev);
        g.ubounce.assign((size_t) Stage::kUBounce, nullptr);
        g.ubounce_ev.assign((size_t) Stage::kUBounce, nullptr);
        for (int i = 0; i < Stage::kUBounce; ++i) {
            g.ubounce[i] = alloc_pinned(rio->slot);
            if (!g.ubounce[i] || cudaEventCreateWithFlags(&g.ubounce_ev[i], cudaEventDisableTiming) != cudaSuccess)
                return fail(err, "the staging ring for unpinned cache / lend buffer on GPU " + std::to_string(g.dev));
        }
    }
    reset_dev_cache();
    return true;
}

uint64_t Engine::Impl::lend_buf_max_bytes() const {
    static const double env_gib = [] {
        const char* e = ssd_env("LEND_BUF_MAX_GIB");
        return (e && e[0]) ? std::atof(e) : -1.0;
    }();
    if (env_gib > 0.0) return (uint64_t) (env_gib * 1073741824.0);
    // The default reserve elastic_cache_init keeps above elastic_floor_gib with LEND_BUF (4.5 GiB), so large prompts stay
    // within it (with STRATA_SSD_ELASTIC_RESERVE_GIB lower, elastic_ensure_room parks blocks - dropping their records - before
    // the buffer grows); excess lent experts fall back to pinned Tier-2a slots via prompt_keep_take().  Without elastic_on, 8 GiB.
    if (rio && rio->elastic_on) return (uint64_t) (4.5 * 1073741824.0);
    return 8ull << 30;
}

void Engine::Impl::lend_buf_begin_prompt() {
    std::unique_lock<std::mutex> lk(lend_mu);
    lend_cv.wait(lk, [&] { return !lend_reclaiming && lend_readers == 0; });   // (the entries may move below: no reader in them)
    lend_active = true;
    if (lend_persist_on() && lend_buf && !lend_where.empty()) {
        // Near the cap, stale entries (experts swapped out of VRAM in prior turns) make room: the whole buffer goes, or with
        // LEND_KEEP only they do and the live ones move together. Pages stay faulted either way (lend_buf_peak preserved).
        const size_t max_b = (size_t) std::min<uint64_t>(lend_buf_cap, lend_buf_max_bytes());
        if (lend_buf_used + (128ull << 20) > max_b) {
            struct LiveEnt {
                size_t off;
                int64_t key;
                size_t aligned;
            };
            std::vector<LiveEnt> live;
            std::vector<int64_t> stale;
            size_t live_b = 0;
            live.reserve(lend_where.size());
            const int64_t NE = hp.n_expert;
            for (const auto& kv : lend_where) {
                const int64_t k = kv.first;
                if (k >= 0 && (size_t) k < resident.size() && resident[(size_t) k] >= 0) {
                    const size_t bytes = L[(size_t) (k / NE)].fmt.bytes;
                    const size_t aligned = (bytes + 4095) & ~(size_t) 4095;
                    live.push_back({(size_t) (kv.second - lend_buf), k, aligned});
                    live_b += aligned;
                } else {
                    stale.push_back(k);
                }
            }
            if (!lend_keep_on() && !stale.empty()) {
                for (const LiveEnt& e : live) stale.push_back(e.key);
                live.clear();
            }
            // (less than used: holes a failed loan's entries left, lend_buf_erase)
            if (!stale.empty() || (lend_keep_on() && live_b < lend_buf_used)) {
                for (int64_t k : stale) {
                    lend_where.erase(k);
                    if (k >= 0 && (size_t) k < lend_in_buf.size()) lend_in_buf[(size_t) k] = 0;
                }
                std::sort(live.begin(), live.end(), [](const LiveEnt& a, const LiveEnt& b) { return a.off < b.off; });
                size_t new_off = 0;
                for (const LiveEnt& e : live) {
                    if (e.off != new_off) std::memmove(lend_buf + new_off, lend_buf + e.off, e.aligned);
                    lend_where[e.key] = lend_buf + new_off;
                    new_off += e.aligned;
                }
                lend_buf_used = new_off;
                if (lend_where.empty()) lend_nonempty.store(false, std::memory_order_release);
            }
        }
    }
    if (lend_where.empty()) lend_buf_used = 0;   // (no entry left: what failed loans' entries took, lend_buf_erase, is free again)
    lend_active_bytes.store((uint64_t) lend_buf_used, std::memory_order_relaxed);
}

uint8_t* Engine::Impl::lend_buf_acquire(int64_t key, size_t bytes, bool& need_copy) {
    std::unique_lock<std::mutex> lk(lend_mu);
    lend_cv.wait(lk, [&] { return !lend_reclaiming; });
    lend_active = true;
    if (auto it = lend_where.find(key); it != lend_where.end()) {
        need_copy = false;
        return it->second;
    }
    const size_t aligned = (bytes + 4095) & ~(size_t) 4095;
    if (!lend_buf) {
        // Reserve virtual address space once (lazy anonymous mmap = 0 B physical RAM until touched; never reallocated)
        size_t vmax = 8ull << 30;
        for (const auto& gp : stages) vmax = std::max(vmax, (size_t) gp->n_slots * (size_t) std::max<uint64_t>(slot_bytes, 14ull << 20));
        vmax = std::max<size_t>(vmax * stages.size(), 16ull << 30);
        void* m = mmap(nullptr, vmax, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) {
            need_copy = false;
            return nullptr;
        }
        madvise(m, vmax, MADV_DONTFORK);
        madvise(m, vmax, MADV_NOHUGEPAGE);   // avoid THP compaction stalls under tight RAM
        lend_buf = static_cast<uint8_t*>(m);
        lend_buf_cap = vmax;
        lend_buf_used = 0;
        lend_buf_peak = 0;
    }
    const size_t max_b = (size_t) std::min<uint64_t>(lend_buf_cap, lend_buf_max_bytes());
    if (lend_buf_used + aligned > max_b) {
        need_copy = false;
        return nullptr;
    }
    if (rio && rio->elastic_on && lend_buf_used + aligned > lend_buf_peak) {
        const auto now = clk::now();
        if (lend_avail_cached == 0 || lend_avail_bytes >= (64ull << 20) ||
            std::chrono::duration<double, std::milli>(now - lend_avail_ts).count() >= 100.0) {
            lend_avail_cached = mem_available_bytes();
            lend_avail_bytes = 0;
            lend_avail_ts = now;
        }
        const uint64_t floor_b = (uint64_t) (rio->elastic_floor_gib * 1073741824.0);
        if (lend_avail_cached > 0 && lend_avail_cached < floor_b + aligned) {
            lend_avail_cached = mem_available_bytes();   // re-check fresh reading before refusing
            lend_avail_bytes = 0;
            lend_avail_ts = now;
            if (lend_avail_cached > 0 && lend_avail_cached < floor_b + aligned) {
                need_copy = false;
                return nullptr;
            }
        }
        lend_avail_bytes += aligned;
        if (lend_avail_cached > aligned) lend_avail_cached -= aligned;
    }
    uint8_t* dst = lend_buf + lend_buf_used;
    lend_buf_used += aligned;
    if (lend_buf_used > lend_buf_peak) lend_buf_peak = lend_buf_used;
    lend_where[key] = dst;
    lend_nonempty.store(true, std::memory_order_release);
    if (lend_in_buf.empty()) lend_in_buf.assign((size_t) n_xl * hp.n_expert, 0);
    if (key >= 0 && (size_t) key < lend_in_buf.size()) lend_in_buf[(size_t) key] = 1;
    lend_active_bytes.store((uint64_t) lend_buf_used, std::memory_order_relaxed);
    need_copy = true;
    return dst;
}

void Engine::Impl::lend_buf_erase(const std::vector<int64_t>& keys) {
    std::lock_guard<std::mutex> lk(lend_mu);
    for (const int64_t key : keys) {
        lend_where.erase(key);
        if (key >= 0 && (size_t) key < lend_in_buf.size()) lend_in_buf[(size_t) key] = 0;
    }
    if (lend_where.empty()) lend_nonempty.store(false, std::memory_order_release);
}

const uint8_t* Engine::Impl::lend_buf_ptr(int64_t key) const {
    if (!lend_buf_on() || !lend_nonempty.load(std::memory_order_acquire)) return nullptr;
    std::lock_guard<std::mutex> lk(lend_mu);
    if (lend_reclaiming || lend_where.empty()) return nullptr;
    const auto it = lend_where.find(key);
    return it != lend_where.end() ? it->second : nullptr;
}

bool Engine::Impl::lend_buf_copy(int64_t key, void* dst, size_t bytes) {
    if (!lend_buf_on() || !lend_nonempty.load(std::memory_order_acquire)) return false;
    const uint8_t* src_p = nullptr;
    {
        std::lock_guard<std::mutex> lk(lend_mu);
        if (lend_reclaiming) return false;
        const auto it = lend_where.find(key);
        if (it == lend_where.end()) return false;
        src_p = it->second;
        ++lend_readers;
    }
    bounce_copy_par(dst, src_p, bytes);
    {
        std::lock_guard<std::mutex> lk(lend_mu);
        if (--lend_readers == 0) lend_cv.notify_all();
    }
    return true;
}

void Engine::Impl::lend_buf_release() {
    std::unique_lock<std::mutex> lk(lend_mu);
    lend_active = false;
    lend_active_bytes.store(0, std::memory_order_relaxed);
    // Keep lend_buf pages faulted across turns when elastic watchdog is active to avoid 4 KB page-fault stalls;
    // with STRATA_DSV41_LEND_PERSIST=1 also keep the immutable expert map intact (bounded at lend_buf_max_bytes() by
    // lend_buf_acquire) across turns to avoid redundant D2H copies (reclaimed first by lend_buf_reclaim_idle() if RAM is needed).
    if (lend_persist_on() && rio && rio->elastic_on) return;
    lend_cv.wait(lk, [&] { return lend_readers == 0; });
    lend_buf_used = 0;
    lend_where.clear();
    lend_nonempty.store(false, std::memory_order_release);
    std::fill(lend_in_buf.begin(), lend_in_buf.end(), 0);
    if ((!rio || !rio->elastic_on) && lend_buf && lend_buf_peak > 0) {
        madvise(lend_buf, lend_buf_peak, MADV_DONTNEED);
        lend_buf_peak = 0;
    }
}

uint64_t Engine::Impl::lend_buf_reclaim_idle(bool* waited) {
    std::unique_lock<std::mutex> lk(lend_mu);
    if (lend_reclaiming) {
        if (waited) *waited = true;
        lend_cv.wait(lk, [&] { return !lend_reclaiming; });
        return 0;
    }
    if (!lend_buf || lend_active || lend_buf_peak == 0) return 0;
    // Block new decode/route readers and drain any in-flight run_cpu_jobs readers so decode reads never block idle reclaim.
    lend_reclaiming = true;
    lend_nonempty.store(false, std::memory_order_release);
    lend_cv.wait(lk, [&] { return lend_readers == 0; });
    uint8_t* const buf = lend_buf;
    const size_t peak = lend_buf_peak;
    lend_buf_used = 0;
    lend_where.clear();
    std::fill(lend_in_buf.begin(), lend_in_buf.end(), 0);
    lend_buf_peak = 0;
    lk.unlock();
    madvise(buf, peak, MADV_DONTNEED);
    lk.lock();
    lend_reclaiming = false;
    lend_cv.notify_all();
    return (uint64_t) peak;
}

bool Engine::Impl::elastic_cache_init(const std::vector<int32_t>& plan_slot, std::string& err) {
    if (!rio) return true;
    const char* fe = ssd_env("ELASTIC_FLOOR_GIB");
    const double floor_gib = fe && fe[0] ? std::atof(fe) : 0.0;
    RecordIo& r = *rio;
    const int64_t NE = hp.n_expert;
    const size_t np = r.pool_stride.size();
    r.pool_non_vram.assign(np, 0);
    for (int64_t il = hp.n_dense; il < n_xl; ++il) {
        if (!L[(size_t) il].rec_stride) continue;
        for (int64_t e = 0; e < NE; ++e) {
            const int64_t key = il * NE + e;
            const bool in_v = (size_t) key < plan_slot.size() && plan_slot[(size_t) key] >= 0;
            const bool in_r = !ram_off.empty() && (size_t) key < ram_off.size() && ram_off[(size_t) key] >= 0;
            if (!in_v && !in_r) r.pool_non_vram[(size_t) r.layer_pool[(size_t) il]]++;
        }
    }
    if (ssd_env_flag("POOL_BALANCE", false) && np >= 2) {
        // Opt-in STRATA_SSD_POOL_BALANCE=1: reassign surplus Tier-2a pinned blocks from pools whose pinned slot count
        // exceeds pool_non_vram (e.g., high-precision early layers largely resident in VRAM) to pools with deficit
        // whose record stride fits (pool_stride[src] >= pool_stride[dst]). Whole blocks move together so block_first,
        // block_n, slot_block, and cache_lend invariants stay intact and pin_thr remains race-free.
        size_t moved_slots = 0, moved_blocks = 0;
        for (size_t src = np; src-- > 0;) {
            if ((int) src == r.nx_pool) continue;
            const size_t keep = std::max<size_t>(16, r.pool_non_vram[src]);
            size_t ded_slots = 0;
            for (int si : r.pool_slots[src])
                if (!r.cs[(size_t) si].bounce) ++ded_slots;
            if (ded_slots <= keep) continue;
            size_t surplus = ded_slots - keep;
            auto pick_dst = [&](uint64_t cap_stride) -> int {
                int best = -1;
                double best_ratio = 0.0;
                for (size_t dst = 0; dst < np; ++dst) {
                    if (dst == src || (int) dst == r.nx_pool || r.pool_stride[dst] > cap_stride) continue;
                    if (r.pool_slots[dst].size() >= r.pool_non_vram[dst]) continue;
                    const double ratio = (double) (r.pool_non_vram[dst] - r.pool_slots[dst].size()) /
                                         (double) std::max<size_t>(1, r.pool_non_vram[dst]);
                    if (ratio > best_ratio || (ratio == best_ratio && best >= 0 && r.pool_stride[dst] > r.pool_stride[(size_t) best])) {
                        best_ratio = ratio;
                        best = (int) dst;
                    }
                }
                return best;
            };
            std::vector<uint8_t> moved_slot(r.cs.size(), 0);
            bool src_moved = false;
            for (size_t bk = 0; bk < r.block_first.size() && surplus > 0; ++bk) {
                const int bn = r.block_n[bk];
                if (bn <= 0 || (size_t) bn > surplus) continue;
                const int bf = r.block_first[bk];
                if (r.cs[(size_t) bf].pool != (int) src) continue;
                const int dst = pick_dst(r.pool_stride[src]);
                if (dst < 0) break;
                for (int si = bf; si < bf + bn; ++si) {
                    r.cs[(size_t) si].pool = dst;
                    r.pool_slots[(size_t) dst].push_back(si);
                    moved_slot[(size_t) si] = 1;
                }
                surplus -= (size_t) bn;
                moved_slots += (size_t) bn;
                ++moved_blocks;
                src_moved = true;
            }
            if (src_moved) {
                auto& ps = r.pool_slots[src];
                ps.erase(std::remove_if(ps.begin(), ps.end(), [&](int si) { return moved_slot[(size_t) si] != 0; }), ps.end());
            }
        }
        if (moved_slots > 0) {
            if (r.keep_on) {
                const char* sh = ssd_env("PROMPT_KEEP_SHARE");
                const double f = sh ? std::clamp(std::atof(sh), 0.0, 1.0) : 0.0;
                const char* lg = ssd_env("PROMPT_KEEP_LONG");
                const double fl = lg ? std::clamp(std::atof(lg), 0.0, 1.0) : 0.0;
                for (size_t pi = 0; pi < np; ++pi) {
                    r.keep_cap[pi] = (int) (f * (double) r.pool_slots[pi].size());
                    r.keep_cap_long[pi] = (int) (fl * (double) r.pool_slots[pi].size());
                }
            }
            if (const char* ct = ssd_env("CACHE_TRACE"); ct && ct[0] && ctrace) {
                if (FILE* pf = std::fopen((std::string(ct) + ".pools").c_str(), "w")) {
                    std::fprintf(pf, "%lld %lld %zu v2\n", (long long) n_xl, (long long) hp.n_expert, r.pool_stride.size());
                    for (size_t pi = 0; pi < r.pool_stride.size(); ++pi)
                        std::fprintf(pf, "%llu %zu\n", (unsigned long long) r.pool_stride[pi], r.pool_slots[pi].size());
                    for (size_t il = 0; il < r.layer_pool.size(); ++il)
                        std::fprintf(pf, "%d%c", r.layer_pool[il], il + 1 < r.layer_pool.size() ? ' ' : '\n');
                    std::fclose(pf);
                }
            }
            if (opt.verbose) {
                std::string pools;
                for (size_t pi = 0; pi < np; ++pi) {
                    char b[128];
                    snprintf(b, sizeof b, "%s%zu/%zu of %.1f MiB", pi ? " + " : "", r.pool_slots[pi].size(),
                             r.pool_non_vram[pi], r.pool_stride[pi] / 1048576.0);
                    pools += b;
                }
                fprintf(stderr, "strata-x: Tier-2a pool rebalance (STRATA_SSD_POOL_BALANCE=1): moved %zu blocks (%zu slots) -> %s\n",
                        moved_blocks, moved_slots, pools.c_str());
            }
        }
    }
    if (lend_buf_on() && !init_ubounce(err)) return false;
    if (floor_gib <= 0.0) return true;
    const uint64_t avail_now = mem_available_bytes();
    const uint64_t pend = r.pin_pending.load(std::memory_order_acquire);
    const uint64_t avail = avail_now > pend ? avail_now - pend : 0;
    // Opt-in STRATA_SSD_ELASTIC_RESERVE_GIB=N overrides the static reserve above elastic_floor_gib (default: 4.5 GiB with
    // LEND_BUF=1, 1.0 GiB otherwise); prompt.cpp calls elastic_ensure_room() dynamically before lend_buf grows.
    const double extra_res = [] {
        const char* re = ssd_env("ELASTIC_RESERVE_GIB");
        if (!re || !re[0]) return -1.0;
        char* end = nullptr;
        const double v = std::strtod(re, &end);
        if (end == re || *end != '\0' || !std::isfinite(v) || !(v > 0.0) || v > 1e6) {
            fprintf(stderr, "strata-x: ELASTIC_RESERVE_GIB '%s' is not a positive number of GiB: the default reserve\n", re);
            return -1.0;
        }
        if (v < 0.5) fprintf(stderr, "strata-x: ELASTIC_RESERVE_GIB %g raised to 0.5 GiB (the least it takes)\n", v);
        return std::max(0.5, v);
    }();
    const double reserve_gib = floor_gib + (extra_res >= 0.0 ? extra_res : (lend_buf_on() ? 4.5 : 1.0));   // keep room for lend_buf + runtime above floor
    const uint64_t reserve = (uint64_t) (reserve_gib * 1073741824.0);
    if (avail <= reserve) {
        if (opt.verbose)
            fprintf(stderr, "strata-x: elastic cache (STRATA_DSV41_ELASTIC_FLOOR_GIB=%.1f): MemAvailable %.1f GiB <= %.1f GiB reserve - 0 GiB added\n",
                    floor_gib, avail / 1073741824.0, reserve_gib);
        return true;
    }
    uint64_t budget = avail - reserve;
    if (const char* me = ssd_env("ELASTIC_MAX_GIB"); me && me[0] && std::atof(me) > 0.0)
        budget = std::min<uint64_t>(budget, (uint64_t) (std::atof(me) * 1073741824.0));
    const char* mle = ssd_env("ELASTIC_MIN_LAYER");
    const int min_layer = mle && mle[0] ? std::atoi(mle) : (hp.v41 ? 15 : 0);
    std::vector<uint8_t> pool_deep(np, 0);
    for (int64_t il = hp.n_dense; il < n_xl; ++il)
        if (L[(size_t) il].rec_stride && il >= min_layer) pool_deep[(size_t) r.layer_pool[(size_t) il]] = 1;
    std::vector<uint64_t> need(np, 0), add_slots(np, 0);
    for (size_t pi = 0; pi < np; ++pi)
        need[pi] = ((int) pi == r.nx_pool || r.pool_non_vram[pi] <= r.pool_slots[pi].size())
                       ? 0
                       : (uint64_t) (r.pool_non_vram[pi] - r.pool_slots[pi].size());
    // (opt-in STRATA_SSD_ELASTIC_REBAL=1: every elastic slot at the widest pool's stride, so a free block can move to any pool -
    // the price: fewer slots for the same RAM in the narrower pools, whether or not a block ever moves)
    const bool rebal_on = ssd_env_flag("ELASTIC_REBAL", false) && np >= 2;
    uint64_t max_stride = 0;
    for (size_t pi = 0; pi < np; ++pi) max_stride = std::max(max_stride, r.pool_stride[pi]);
    auto slot_stride = [&](size_t pi) -> uint64_t { return rebal_on ? max_stride : r.pool_stride[pi]; };
    auto alloc_pass = [&](bool deep_only) {
        if (budget == 0) return;
        for (int iter = 0; iter < 4 && budget > 0; ++iter) {
            double wsum = 0.0;
            for (size_t pi = 0; pi < np; ++pi) {
                if (deep_only && !pool_deep[pi]) continue;
                const uint64_t rem = need[pi] > add_slots[pi] ? need[pi] - add_slots[pi] : 0;
                wsum += (double) rem * (double) slot_stride(pi);
            }
            if (wsum <= 0.0) break;
            uint64_t used_iter = 0;
            for (size_t pi = 0; pi < np; ++pi) {
                if (deep_only && !pool_deep[pi]) continue;
                const uint64_t rem = need[pi] > add_slots[pi] ? need[pi] - add_slots[pi] : 0;
                if (rem == 0) continue;
                const uint64_t st = slot_stride(pi);
                const double share_b = (double) budget * ((double) rem * (double) st / wsum);
                const uint64_t take = std::min<uint64_t>(rem, (uint64_t) (share_b / (double) st));
                add_slots[pi] += take;
                used_iter += take * st;
            }
            if (used_iter == 0) break;
            budget = budget > used_iter ? budget - used_iter : 0;
        }
    };
    alloc_pass(true);
    alloc_pass(false);
    uint64_t tot_added_bytes = 0;
    size_t tot_added_slots = 0;
    for (size_t pi = 0; pi < np; ++pi) {
        const uint64_t st = slot_stride(pi);
        for (uint64_t i = 0; i < add_slots[pi]; i += RecordIo::kGroup) {
            const uint64_t n = std::min<uint64_t>(RecordIo::kGroup, add_slots[pi] - i);
            const uint64_t b = n * st;
            void* m = mmap(nullptr, (size_t) b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (m == MAP_FAILED) break;
            madvise(m, (size_t) b, MADV_DONTFORK);
            madvise(m, (size_t) b, MADV_NOHUGEPAGE);   // never trigger kcompactd on elastic pageable blocks
            const int eb = (int) r.elastic_blocks.size();
            r.elastic_blocks.push_back(static_cast<uint8_t*>(m));
            r.elastic_bytes.push_back(b);
            r.elastic_stride.push_back(st);
            r.elastic_first.push_back((int) r.cs.size());
            r.elastic_n.push_back((int) n);
            r.elastic_parked.push_back(0);
            r.elastic_reclaiming.push_back(0);
            r.elastic_touched.push_back(0);
            for (uint64_t j = 0; j < n; ++j) {
                RecordIo::Slot c;
                c.p = static_cast<uint8_t*>(m) + j * st;
                c.pool = (int) pi;
                c.unpinned = true;
                c.eblock = eb;
                r.pool_slots[pi].push_back((int) r.cs.size());
                r.cs.push_back(std::move(c));
                r.slot_block.push_back(-1);   // not a Tier-2a pinned block
                r.ppin.push_back(0);
                r.hold.push_back(0);
                r.lent.push_back(0);
                r.dpin.push_back(0);
            }
            tot_added_bytes += b;
            tot_added_slots += (size_t) n;
        }
    }
    if (tot_added_slots == 0) return true;
    if (rebal_on) {
        r.pool_rec_reads = std::make_unique<std::atomic<uint64_t>[]>(np);
        r.pool_rec_reads_n = np;
        for (size_t pi = 0; pi < np; ++pi) r.pool_rec_reads[pi].store(0, std::memory_order_relaxed);
    }
    // Update PROMPT_KEEP caps to reflect expanded pool sizes
    if (r.keep_on) {
        const char* sh = ssd_env("PROMPT_KEEP_SHARE");
        const double f = sh ? std::clamp(std::atof(sh), 0.0, 1.0) : 0.0;
        const char* lg = ssd_env("PROMPT_KEEP_LONG");
        const double fl = lg ? std::clamp(std::atof(lg), 0.0, 1.0) : 0.0;
        for (size_t pi = 0; pi < np; ++pi) {
            r.keep_cap[pi] = (int) (f * (double) r.pool_slots[pi].size());
            r.keep_cap_long[pi] = (int) (fl * (double) r.pool_slots[pi].size());
        }
    }
    if (!init_ubounce(err)) return false;
    r.elastic_on = true;
    r.elastic_floor_gib = floor_gib;
    if (const char* ct = ssd_env("CACHE_TRACE"); ct && ct[0] && ctrace) {
        if (FILE* pf = std::fopen((std::string(ct) + ".pools").c_str(), "w")) {
            std::fprintf(pf, "%lld %lld %zu v2\n", (long long) n_xl, (long long) hp.n_expert, r.pool_stride.size());
            for (size_t pi = 0; pi < r.pool_stride.size(); ++pi)
                std::fprintf(pf, "%llu %zu\n", (unsigned long long) r.pool_stride[pi], r.pool_slots[pi].size());
            for (size_t il = 0; il < r.layer_pool.size(); ++il)
                std::fprintf(pf, "%d%c", r.layer_pool[il], il + 1 < r.layer_pool.size() ? ' ' : '\n');
            std::fclose(pf);
        }
    }
    if (opt.verbose) {
        std::string pools;
        double tot_gib = 0.0;
        for (size_t pi = 0; pi < np; ++pi) {
            char b[128];
            snprintf(b, sizeof b, "%s%zu/%zu of %.1f MiB", pi ? " + " : "", r.pool_slots[pi].size(), r.pool_non_vram[pi],
                     r.pool_stride[pi] / 1048576.0);
            pools += b;
            tot_gib += r.pool_slots[pi].size() * (double) r.pool_stride[pi] / 1073741824.0;
        }
        fprintf(stderr, "strata-x: elastic Tier-2b: +%.1f GiB (%zu slots in %zu pageable unpinned blocks, pools for layers >= %d first; "
                        "total cache %.1f GiB: %s; floor %.1f GiB)\n",
                tot_added_bytes / 1073741824.0, tot_added_slots, r.elastic_blocks.size(), min_layer, tot_gib, pools.c_str(), floor_gib);
    }
    return true;
}

void Engine::Impl::elastic_watchdog_start() {
    if (!rio || !rio->elastic_on || rio->elastic_thr.joinable()) return;
    RecordIo& r = *rio;
    r.elastic_stop.store(false, std::memory_order_release);
    r.elastic_thr = std::thread([this] {
        RecordIo& rr = *rio;
        int quiet = 0;
        int rebal_ticks = 0;
        const size_t np_rebal = rr.pool_rec_reads_n;
        std::vector<uint64_t> prev_pool_reads(np_rebal, 0);
        uint64_t prev_pswpout = vmstat_pswpout();
        while (!rr.elastic_stop.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            if (rr.elastic_stop.load(std::memory_order_acquire)) break;
            const uint64_t avail = mem_available_bytes();
            if (avail == 0) continue;
            const uint64_t pswp = vmstat_pswpout();
            const uint64_t swp_delta = (prev_pswpout > 0 && pswp > prev_pswpout) ? (pswp - prev_pswpout) : 0;
            prev_pswpout = pswp;
            const double psi = memory_psi_some_avg10();
            const uint64_t floor_b = (uint64_t) (rr.elastic_floor_gib * 1073741824.0);
            const uint64_t lend_b = lend_active_bytes.load(std::memory_order_relaxed);
            const bool low_ram = avail < floor_b;
            const bool swap_active = swp_delta >= 128;   // >= 512 KiB swapped out in 250 ms: release into MemFree immediately
            const bool psi_hot = psi > 5.0 && avail < floor_b + (2ull << 30);
            if (low_ram || swap_active || psi_hot) {
                quiet = 0;
                rebal_ticks = 0;
                uint64_t target = 0;
                if (low_ram) target = std::max<uint64_t>(target, floor_b + (2ull << 30) - avail);
                if (swap_active) target = std::max<uint64_t>(target, 2ull << 30);
                if (psi_hot) target = std::max<uint64_t>(target, 1ull << 30);
                // First reclaim idle lend_buf (without evicting cache blocks) before parking any Tier-2b cache blocks
                if (const uint64_t lf = lend_buf_reclaim_idle(); lf > 0) {
                    fprintf(stderr, "strata-x: elastic Tier-2b: reclaimed idle lend buffer (%.2f GiB) [MemAvailable %.1f GiB, PSI %.1f, swp +%llu]\n",
                            lf / 1073741824.0, avail / 1073741824.0, psi, (unsigned long long) swp_delta);
                    target = target > lf ? target - lf : 0;
                }
                if (target > 0) {
                    const auto [nb, freed] = elastic_park_blocks(*this, target);
                    if (nb > 0) {
                        int active = 0;
                        {
                            std::lock_guard<std::mutex> lk(rr.mu);
                            for (uint8_t pk : rr.elastic_parked) active += !pk;
                        }
                        fprintf(stderr, "strata-x: elastic Tier-2b: released %d blocks (%.2f GiB) [MemAvailable %.1f GiB, PSI %.1f, swp +%llu]; "
                                        "active %d/%zu blocks\n",
                                nb, freed / 1073741824.0, avail / 1073741824.0, psi, (unsigned long long) swp_delta,
                                active, rr.elastic_blocks.size());
                    }
                }
            } else if (avail > floor_b + (2ull << 30) && psi < 1.0 && swp_delta == 0 && lend_b == 0) {
                if (++quiet >= 12) {
                    int unparked = -1, active = 0;
                    {
                        std::lock_guard<std::mutex> lk(rr.mu);
                        for (size_t eb = 0; eb < rr.elastic_blocks.size(); ++eb) {
                            if (unparked < 0 && rr.elastic_parked[eb] && !rr.elastic_reclaiming[eb]) {
                                rr.elastic_parked[eb] = 0;
                                unparked = (int) eb;
                                for (int i = rr.elastic_first[eb]; i < rr.elastic_first[eb] + rr.elastic_n[eb]; ++i)
                                    if (rr.cs[(size_t) i].key < 0) rr.note_free(i);
                            }
                            active += !rr.elastic_parked[eb];
                        }
                    }
                    if (unparked >= 0) {
                        quiet = 8;   // grow back smoothly at 1 block/s while verifying MemAvailable
                        fprintf(stderr, "strata-x: elastic Tier-2b: restored block %d (%.2f GiB) [MemAvailable %.1f GiB]; active %d/%zu blocks\n",
                                unparked, rr.elastic_bytes[(size_t) unparked] / 1073741824.0, avail / 1073741824.0,
                                active, rr.elastic_blocks.size());
                    } else {
                        quiet = 0;
                    }
                }
            } else {
                quiet = 0;
            }
            // Opt-in STRATA_SSD_ELASTIC_REBAL=1: every ~10 s when RAM is healthy, migrate one coldest free elastic block from
            // a low-miss-rate pool to a pool suffering >= 2.5x higher SSD reads per active slot (its slots are the widest pool's
            // stride: elastic_cache_init).  What the cache keeps changes, so with a route bias on the routing can change too
            if (!low_ram && !swap_active && !psi_hot && np_rebal >= 2 && rr.pool_rec_reads && ++rebal_ticks >= 40) {
                rebal_ticks = 0;
                std::vector<uint64_t> delta(np_rebal, 0);
                uint64_t sum_d = 0;
                for (size_t pi = 0; pi < np_rebal; ++pi) {
                    const uint64_t cur = rr.pool_rec_reads[pi].load(std::memory_order_relaxed);
                    delta[pi] = cur >= prev_pool_reads[pi] ? (cur - prev_pool_reads[pi]) : 0;
                    prev_pool_reads[pi] = cur;
                    sum_d += delta[pi];
                }
                if (sum_d >= 256) {
                    int moved_eb = -1, moved_src = -1, moved_dst = -1, moved_n = 0;
                    {
                        std::lock_guard<std::mutex> lk(rr.mu);
                        std::vector<size_t> active_cnt(np_rebal, 0);
                        for (size_t pi = 0; pi < np_rebal; ++pi) {
                            for (const int si : rr.pool_slots[pi]) {
                                const auto& c = rr.cs[(size_t) si];
                                if ((c.eblock >= 0 && rr.elastic_parked[(size_t) c.eblock]) || rr.lent[(size_t) si]) continue;
                                ++active_cnt[pi];
                            }
                        }
                        int dst = -1;
                        double best_rate = 0.0;
                        for (size_t pi = 0; pi < np_rebal; ++pi) {
                            if ((int) pi == rr.nx_pool || delta[pi] < 64 || active_cnt[pi] >= rr.pool_non_vram[pi]) continue;
                            const double rate = (double) delta[pi] / (double) std::max<size_t>(1, active_cnt[pi]);
                            if (rate > best_rate) {
                                best_rate = rate;
                                dst = (int) pi;
                            }
                        }
                        if (dst >= 0) {
                            const bool strong = Engine::Impl::strong_cache_on();
                            int best_src = -1, best_eb = -1;
                            double src_rate = 1e30;
                            uint64_t best_st = UINT64_MAX, best_t = UINT64_MAX;
                            for (size_t eb = 0; eb < rr.elastic_blocks.size(); ++eb) {
                                if (!elastic_block_free(rr, eb)) continue;
                                if (eb >= rr.elastic_stride.size() || rr.elastic_stride[eb] < rr.pool_stride[(size_t) dst]) continue;
                                const int bf = rr.elastic_first[eb], bn = rr.elastic_n[eb];
                                if (bn <= 0) continue;
                                const int src = rr.cs[(size_t) bf].pool;
                                if (src < 0 || (size_t) src >= np_rebal || src == dst) continue;
                                if (active_cnt[(size_t) src] < (size_t) bn + 16) continue;
                                const double r_src = (double) delta[(size_t) src] / (double) std::max<size_t>(1, active_cnt[(size_t) src]);
                                if (best_rate < 2.5 * r_src) continue;
                                uint64_t mt = 0, mst = 0;
                                for (int i = bf; i < bf + bn; ++i) {
                                    mt = std::max(mt, rr.cs[(size_t) i].tick);
                                    mst = std::max(mst, rr.cs[(size_t) i].strong_tick);
                                }
                                const uint64_t st_v = strong ? mst : 0u;
                                const bool better = best_eb < 0 || r_src < src_rate ||
                                                    (r_src == src_rate && (st_v != best_st ? st_v < best_st : mt < best_t));
                                if (better) {
                                    best_eb = (int) eb;
                                    best_src = src;
                                    src_rate = r_src;
                                    best_st = st_v;
                                    best_t = mt;
                                }
                            }
                            if (best_eb >= 0) {
                                const int bf = rr.elastic_first[(size_t) best_eb], bn = rr.elastic_n[(size_t) best_eb];
                                if (rr.cached.empty()) rr.cached.assign((size_t) n_xl * hp.n_expert, 0);
                                for (int i = bf; i < bf + bn; ++i) {
                                    auto& c = rr.cs[(size_t) i];
                                    if (c.key >= 0) {
                                        refund_elastic_kept(rr, c, hp.n_expert);
                                        ctr('E', c.key);
                                        rr.where.erase(c.key);
                                        rr.cached[(size_t) c.key] = 0;
                                    }
                                    c.key = -1;
                                    c.kept_share = 0;
                                    c.spec = false;
                                    c.tick = 0;
                                    c.strong_tick = 0;
                                    c.pool = dst;
                                    if ((size_t) i < rr.in_free.size()) rr.in_free[(size_t) i] = 0;
                                }
                                auto& ps = rr.pool_slots[(size_t) best_src];
                                ps.erase(std::remove_if(ps.begin(), ps.end(), [&](int si) { return si >= bf && si < bf + bn; }), ps.end());
                                if ((size_t) best_src < rr.pool_free_el.size()) {   // (elastic slots stack there only: note_free)
                                    auto& fs = rr.pool_free_el[(size_t) best_src];
                                    fs.erase(std::remove_if(fs.begin(), fs.end(), [&](int si) { return si >= bf && si < bf + bn; }), fs.end());
                                }
                                for (int i = bf; i < bf + bn; ++i) {
                                    rr.pool_slots[(size_t) dst].push_back(i);
                                    rr.note_free(i);
                                }
                                rr.freed_seq.fetch_add(1, std::memory_order_relaxed);
                                if (rr.keep_on) {
                                    const char* sh = ssd_env("PROMPT_KEEP_SHARE");
                                    const double f = sh ? std::clamp(std::atof(sh), 0.0, 1.0) : 0.0;
                                    const char* lg = ssd_env("PROMPT_KEEP_LONG");
                                    const double fl = lg ? std::clamp(std::atof(lg), 0.0, 1.0) : 0.0;
                                    for (size_t pi = 0; pi < np_rebal; ++pi) {
                                        rr.keep_cap[pi] = (int) (f * (double) rr.pool_slots[pi].size());
                                        rr.keep_cap_long[pi] = (int) (fl * (double) rr.pool_slots[pi].size());
                                    }
                                }
                                moved_eb = best_eb;
                                moved_src = best_src;
                                moved_dst = dst;
                                moved_n = bn;
                            }
                        }
                    }
                    if (moved_eb >= 0 && ctrace) {
                        static bool told = false;
                        if (!told) {
                            told = true;
                            fprintf(stderr, "strata-x: STRATA_SSD_ELASTIC_REBAL moves slots between pools: the CACHE_TRACE .pools "
                                            "map holds the pools as they started\n");
                        }
                    }
                    if (moved_eb >= 0 && opt.verbose)
                        fprintf(stderr, "strata-x: elastic Tier-2b rebalance (STRATA_SSD_ELASTIC_REBAL=1): moved block %d (%d slots) pool %d -> pool %d\n",
                                moved_eb, moved_n, moved_src, moved_dst);
                }
            }
        }
    });
}

void Engine::Impl::elastic_watchdog_stop() {
    if (!rio) return;
    rio->elastic_stop.store(true, std::memory_order_release);
    if (rio->elastic_thr.joinable()) rio->elastic_thr.join();
}

void Engine::Impl::elastic_ensure_room(uint64_t need_bytes, bool allow_lend_reclaim) {
    if (!rio || !rio->elastic_on || need_bytes == 0) return;
    const uint64_t floor_b = (uint64_t) (rio->elastic_floor_gib * 1073741824.0);
    const uint64_t want_avail = floor_b + need_bytes;
    uint64_t avail = 0, free_b = 0;
    auto calc_shortfall = [&]() -> uint64_t {
        avail = mem_available_bytes();
        if (avail == 0) return 0;
        free_b = mem_free_bytes();
        uint64_t sf = avail < want_avail ? want_avail - avail : 0;
        // Before a large anonymous burst (lend_buf / prompt handoff), also keep MemFree above kswapd's watermark -
        // with LEND_KEEP not while MemAvailable has ample (>= 4 GiB) reclaimable page-cache headroom above want_avail
        // (avoids parking warm Tier-2b cache whose recovery is throttled to 1 block/sec).
        if (need_bytes >= (256ull << 20) && free_b > 0 && (!lend_keep_on() || avail < want_avail + (4ull << 30))) {
            const uint64_t want_free = need_bytes + (2ull << 30);
            if (free_b < want_free) sf = std::max<uint64_t>(sf, want_free - free_b);
        }
        return sf;
    };
    uint64_t shortfall = calc_shortfall();
    if (shortfall > 0) {
        if (allow_lend_reclaim) {
            bool waited = false;
            const uint64_t lf = lend_buf_reclaim_idle(&waited);
            if (lf > 0) shortfall = shortfall > lf ? shortfall - lf : 0;
            else if (waited) shortfall = calc_shortfall();
        }
        if (shortfall > 0) {
            const auto [nb, freed] = elastic_park_blocks(*this, shortfall);
            if (nb > 0)
                fprintf(stderr, "strata-x: elastic Tier-2b: pre-alloc released %d blocks (%.2f GiB) for %.2f GiB [MemAvailable %.1f GiB, MemFree %.1f GiB]\n",
                        nb, freed / 1073741824.0, need_bytes / 1073741824.0, avail / 1073741824.0, free_b / 1073741824.0);
        }
    }
}

bool Engine::Impl::rec_read(int64_t il, const int64_t* es, int n, uint8_t* const* dst, std::string& err) {
    RecordIo& r = *rio;
    if (r.fd[(size_t) il] < 0 && !L[(size_t) il].rec_gguf) return fail(err, "rec_read: layer " + std::to_string(il) + " has no record file");
    std::vector<dsv41::ExpertIo::Handle> h((size_t) n);
    for (int i = 0; i < n; ++i) h[(size_t) i] = rec_io(il, es[i], dst[i], dsv41::IoClass::Demand);
    r.rec_reads.fetch_add(n, std::memory_order_relaxed);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        r.io->wait(h[(size_t) i]);
        if (h[(size_t) i]->error.load()) ok = false;
    }
    if (!ok) return fail(err, "an O_DIRECT read of layer " + std::to_string(il) + "'s records failed");
    return true;
}

dsv41::ExpertIo::Handle Engine::Impl::rec_submit(int64_t il, int64_t e, uint8_t* dst) {
    RecordIo& r = *rio;
    r.rec_reads.fetch_add(1, std::memory_order_relaxed);
    return rec_io(il, e, dst, dsv41::IoClass::Demand);
}

/// Opt-in STRATA_SSD_SPLIT_IO=1: a decode miss' gate and up rows are computed as soon as they have been read, while its down
/// rows still are (run_cpu_jobs); a record's read is cut there for it (rec_io)
static bool split_io_on() {
    static const bool on = ssd_env_flag("SPLIT_IO", false);
    return on;
}

/// moex (the GGUF set): expert e of layer il read into dst, a slot of rec_stride bytes (4 KiB aligned) - a pack's record in
/// one extent; a GGUF set's virtual record (load_experts_gguf) in its three slices, each into its place (0, up_off,
/// down_off): a slice that starts inside a sector is read from that sector's start, the bytes before it landing in the gap
/// before its place - except the gate's, whose first sector goes through the request's own buffer, so nothing is written
/// before the slot; the last sector's tail lands in the gap after the place (the layout leaves room: load_experts_gguf)
dsv41::ExpertIo::Handle Engine::Impl::rec_io(int64_t il, int64_t e, uint8_t* dst, dsv41::IoClass cls) {
    RecordIo& r = *rio;
    if (r.pool_rec_reads && (size_t) il < r.layer_pool.size()) {
        const size_t pi = (size_t) r.layer_pool[(size_t) il];
        if (pi < r.pool_rec_reads_n) r.pool_rec_reads[pi].fetch_add(1, std::memory_order_relaxed);
    }
    const Layer& l = L[(size_t) il];
    const bool split = split_io_on() && !l.fmt.non_gated;   // (only then a read has a first phase: gate + up, before down)
    if (!l.rec_gguf) {
        const uint64_t p1_b = (split && l.fmt.down_off > 0 && l.fmt.down_off < l.rec_stride) ? (uint64_t) l.fmt.down_off : 0ull;
        return r.io->submit(r.fd[(size_t) il], (uint64_t) e * l.rec_stride, l.rec_stride, dst, cls, p1_b);
    }
    dsv41::ExpertIo::Seg seg[dsv41::ExpertIo::kMaxSegs];
    dsv41::ExpertIo::Fix fix;
    int n = 0;
    const bool two_part = l.rec_fused || l.fmt.non_gated;
    const int n_parts = two_part ? 2 : 3;
    const int sh_idx[3] = {0, two_part ? 2 : 1, 2};
    const uint64_t len[3] = {l.rec_fused ? 2 * (uint64_t) l.sg : (uint64_t) l.sg,
                             two_part ? (uint64_t) l.sd : (uint64_t) l.su,
                             (uint64_t) l.sd};
    const size_t place[3] = {0, two_part ? l.fmt.down_off : l.fmt.up_off, l.fmt.down_off};
    for (int k = 0; k < n_parts; ++k) {
        const int si = sh_idx[k];
        const int fd = r.xfd[l.f_shard[si]];
        const uint64_t at = l.f_off[si] + (uint64_t) e * len[k], lo = at & ~(uint64_t) 511, h = at - lo;
        const uint64_t end = (at + len[k] + 511) & ~(uint64_t) 511;
        // (need: the slice's own bytes in each extent - the last sector may run past the end of the file)
        if (k == 0 && h) {
            fix.seg = n;
            fix.dst = dst;
            fix.skip = (uint32_t) h;
            fix.len = (uint32_t) std::min<uint64_t>(512 - h, len[k]);
            seg[n++] = {lo, 512, nullptr, fd, std::min<uint64_t>(512, h + len[k])};
            if (end > lo + 512) seg[n++] = {lo + 512, end - lo - 512, dst + (512 - h), fd, h + len[k] - 512};
        } else {
            seg[n++] = {lo, end - lo, dst + place[k] - h, fd, h + len[k]};
        }
    }
    const int p1_s = (split && n >= 2) ? (n - 1) : 0;   // (down is the last extent)
    return r.io->submit(r.xfd[l.f_shard[0]], seg, n, fix.seg >= 0 ? &fix : nullptr, cls, p1_s);
}

namespace {
/// STRATA_DSV41_READS_BY_LAYER=1 (a diagnosis): the decode's demand reads and cache hits per layer, printed by strata-x per
/// run (dsv41_reads_by_layer); the host thread only (ssd_slot's callers)
std::vector<int64_t> g_layer_reads(256), g_layer_hits(256), g_layer_reads0(256), g_layer_hits0(256);
}  // namespace

void dsv41_reads_by_layer(double tokens, int n_layer) {
    fprintf(stderr, "strata-x:          SSD reads / cache hits per token by layer:");
    for (int il = 0; il < n_layer && il < 256; ++il) {
        fprintf(stderr, " %d:%.2f/%.1f", il, (g_layer_reads[(size_t) il] - g_layer_reads0[(size_t) il]) / tokens,
                (g_layer_hits[(size_t) il] - g_layer_hits0[(size_t) il]) / tokens);
        g_layer_reads0[(size_t) il] = g_layer_reads[(size_t) il];
        g_layer_hits0[(size_t) il] = g_layer_hits[(size_t) il];
    }
    fprintf(stderr, "\n");
}

int Engine::Impl::ssd_victim(int64_t key, int64_t below, bool pinned_only, bool own_pool_only, int64_t long_below) {
    RecordIo& r = *rio;
    const int64_t il_k = key / hp.n_expert;
    const uint64_t need = L[(size_t) il_k].rec_stride;
    const size_t pi0 = (size_t) r.layer_pool[(size_t) il_k];
    const size_t pi_end = own_pool_only ? std::min(pi0 + 1, r.pool_stride.size()) : r.pool_stride.size();
    const bool strong = strong_cache_on();
    const int prob_pct = strong_prob_pct();
    // moex (opt-in STRATA_SSD_FREE_HINT=1): a slot of the request's own pool known to be free (RecordIo's stacks: regular
    // pinned, bounce, then unpinned Tier-2b slots - the scans' order) before the scans below, in each of which an empty slot
    // of that pool wins.  Entries are checked again; one free but pinned for now (this epoch, the prompt's, deep) or being
    // read goes back on its stack
    if (ssd_free_hint_on() && pi0 < r.pool_stride.size() && r.pool_stride[pi0] >= need) {
        std::vector<int> later;
        auto pop_free = [&](std::vector<int>& fv) -> int {
            int got = -1;
            later.clear();
            while (!fv.empty()) {
                const int i = fv.back();
                fv.pop_back();
                const RecordIo::Slot& c = r.cs[(size_t) i];
                // taken, parked, lent or held: off the stack (cache_unlend / rio_bounce_unlend / ssd_release put it back)
                if (c.key >= 0 || r.lent[(size_t) i] || r.hold[(size_t) i] ||
                    (c.eblock >= 0 && ((size_t) c.eblock >= r.elastic_parked.size() || r.elastic_parked[(size_t) c.eblock]))) {
                    if ((size_t) i < r.in_free.size()) r.in_free[(size_t) i] = 0;
                    continue;
                }
                if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] ||
                    (c.h && !c.h->done.load(std::memory_order_acquire))) {
                    later.push_back(i);   // free, blocked for now: back below
                    continue;
                }
                if ((size_t) i < r.in_free.size()) r.in_free[(size_t) i] = 0;
                got = i;
                break;
            }
            for (auto it = later.rbegin(); it != later.rend(); ++it) fv.push_back(*it);
            return got;
        };
        if (pi0 < r.pool_free_pin.size())
            if (const int i = pop_free(r.pool_free_pin[pi0]); i >= 0) return i;
        if (pi0 < r.pool_free_bounce.size())
            if (const int i = pop_free(r.pool_free_bounce[pi0]); i >= 0) return i;
        if (!pinned_only && pi0 < r.pool_free_el.size())
            if (const int i = pop_free(r.pool_free_el[pi0]); i >= 0) return i;
    }
    auto colder = [&](const RecordIo::Slot& a, const RecordIo::Slot& b) {
        if (strong) return a.strong_tick != b.strong_tick ? a.strong_tick < b.strong_tick : a.tick < b.tick;
        return a.tick < b.tick;
    };
    if (below >= 0)   // (moex, KEEP_DONE: an empty slot of its pool (or a larger one unless own_pool_only) first, whatever its tick)
        for (size_t pi = pi0; pi < pi_end; ++pi) {
            if ((il_k < hp.n_layer && (int) pi == r.nx_pool) || r.pool_stride[pi] < need) continue;
            for (const int i : r.pool_slots[pi]) {
                const RecordIo::Slot& c = r.cs[(size_t) i];
                if (c.eblock >= 0 && (pinned_only || r.elastic_parked[(size_t) c.eblock])) continue;
                if (c.key >= 0 || c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) continue;
                if (c.h && !c.h->done.load(std::memory_order_acquire)) continue;
                return i;
            }
        }
    if (prob_pct > 0) {
        const bool pcg = prompt_cache_guard();
        int best_prob = -1, best_prot = -1, pref_prob = -1, pref_prot = -1;
        size_t best_pi = pi_end;
        int prob_cnt = 0, active_cnt = 0;
        for (size_t pi = pi0; best_prob < 0 && best_prot < 0 && pi < pi_end; ++pi) {
            if ((il_k < hp.n_layer && (int) pi == r.nx_pool) || r.pool_stride[pi] < need) continue;
            best_pi = pi;
            prob_cnt = 0;
            active_cnt = 0;
            for (const int i : r.pool_slots[pi]) {
                const RecordIo::Slot& c = r.cs[(size_t) i];
                const bool parked = c.eblock >= 0 && r.elastic_parked[(size_t) c.eblock];
                if (pcg && !parked && !r.lent[(size_t) i]) ++active_cnt;
                if (c.key >= 0 && c.strong_tick == 0) ++prob_cnt;
                if (c.eblock >= 0 && (pinned_only || parked)) continue;
                if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) continue;
                if (c.h && !c.h->done.load(std::memory_order_acquire)) continue;
                if (below >= 0 && (c.key < 0 || c.key / hp.n_expert >= below)) continue;
                if (c.key < 0) return i;   // empty slot always wins immediately
                const int64_t v_il = c.key / hp.n_expert;
                const bool is_prob = c.strong_tick == 0;
                // Opt-in STRATA_DSV41_PROMPT_CACHE_GUARD=1: protect non-probation slots of current/later pass layers
                if (pcg && ssd_policy::long_below_skip(long_below, is_prob, v_il, r.prefer_ge)) continue;
                if (r.prefer_ge >= 0 && v_il >= r.prefer_ge) {
                    if (is_prob && (pref_prob < 0 || c.tick < r.cs[(size_t) pref_prob].tick)) pref_prob = i;
                    else if (!is_prob && (pref_prot < 0 || colder(c, r.cs[(size_t) pref_prot]))) pref_prot = i;
                }
                if (is_prob) {
                    if (best_prob < 0 || c.tick < r.cs[(size_t) best_prob].tick) best_prob = i;
                } else {
                    if (best_prot < 0 || colder(c, r.cs[(size_t) best_prot])) best_prot = i;
                }
            }
        }
        const size_t denom = best_pi < pi_end ? (pcg ? (size_t) std::max(1, active_cnt) : r.pool_slots[best_pi].size()) : 1;
        const int target = best_pi < pi_end ? std::max(1, (int) (denom * (size_t) prob_pct / 100)) : 1;
        const bool evict_prob = prob_cnt >= target;
        if (pref_prob >= 0 || pref_prot >= 0) {
            if (pref_prob >= 0 && (evict_prob || pref_prot < 0)) return pref_prob;
            if (pcg && best_prob >= 0 && evict_prob) return best_prob;
            return pref_prot;
        }
        if (best_prob >= 0 && (evict_prob || best_prot < 0)) return best_prob;
        return best_prot;
    }
    const bool pcg = prompt_cache_guard();
    int best = -1, pref = -1;   // the least recently used slot; ... among those holding a layer >= prefer_ge (a long prompt's)
    for (size_t pi = pi0; best < 0 && pi < pi_end; ++pi) {
        if ((il_k < hp.n_layer && (int) pi == r.nx_pool) || r.pool_stride[pi] < need) continue;
        for (const int i : r.pool_slots[pi]) {
            const RecordIo::Slot& c = r.cs[(size_t) i];
            if (c.eblock >= 0 && (pinned_only || r.elastic_parked[(size_t) c.eblock])) continue;
            if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) continue;
            if (c.h && !c.h->done.load(std::memory_order_acquire)) continue;
            if (below >= 0 && (c.key < 0 || c.key / hp.n_expert >= below)) continue;   // (KEEP_DONE's: a finished layer's)
            if (below < 0 && c.key < 0 && ssd_free_hint_on()) return i;   // (FREE_HINT: an empty slot at once)
            if (pcg && long_below >= 0) {
                if (c.key < 0) return i;   // empty slot always wins immediately
                if (ssd_policy::long_below_skip(long_below, false, c.key / hp.n_expert, r.prefer_ge)) continue;
            }
            if (r.prefer_ge >= 0 && (c.key < 0 || c.key / hp.n_expert >= r.prefer_ge) &&
                (pref < 0 || colder(c, r.cs[(size_t) pref])))
                pref = i;
            if (best < 0 || colder(c, r.cs[(size_t) best])) best = i;
        }
    }
    return pref >= 0 ? pref : best;
}

int Engine::Impl::ssd_slot(int64_t key, bool demand, bool strong, bool hold_slot) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    if (auto it = r.where.find(key); it != r.where.end()) {   // cached, or its read in flight
        RecordIo::Slot& c = r.cs[(size_t) it->second];
        if (demand && key / hp.n_expert < 256) ++g_layer_hits[(size_t) (key / hp.n_expert)];
        if (demand) {
            if (c.spec) {   // a read-ahead the layer asks for: its pieces not read yet move to the demand queue
                c.spec = false;
                ++r.ahead_used;
                if (c.h && !c.h->done.load(std::memory_order_acquire)) r.io->promote(c.h);
            }
            ++r.hits;
            c.tick = ++r.clock;
            if (strong) {
                if (spec_filter_ssd && strong_prob_pct() > 0 && c.strong_tick == 0) spec_ssd_new.push_back({(int32_t) key, 0u});
                c.strong_tick = ++r.strong_clock;
            }
            if (hold_slot) ++r.hold[(size_t) it->second];   // pipe mode holds per-batch slots without leaking epoch pins
            else c.pin = r.epoch;   // pin under r.mu before unlocking so elastic watchdog cannot park this slot mid-decode
            ctr('h', key);
        }
        return it->second;
    }
    // the least recently used slot of the record's pool (its size class) that is not pinned by this call and has no read in
    // flight; that pool full, a pool of larger slots (fall back even with KEEP_OWN_POOL so decode never fails on a full pool)
    int best = ssd_victim(key, -1, false, keep_own_pool());
    if (best < 0 && demand && keep_own_pool()) best = ssd_victim(key, -1, false, false);
    if (best < 0) return -1;
    RecordIo::Slot& c = r.cs[(size_t) best];
    if (r.cached.empty()) r.cached.assign((size_t) n_xl * hp.n_expert, 0);
    if (c.key >= 0) {
        refund_elastic_kept(r, c, hp.n_expert);
        r.where.erase(c.key);
        r.cached[(size_t) c.key] = 0;
        if (c.spec) ++r.ahead_wasted;
    }
    const int64_t il = key / hp.n_expert, e = key % hp.n_expert;
    c.key = key;
    c.kept_share = 0;
    c.spec = !demand;
    c.tick = ++r.clock;
    c.strong_tick = (strong_prob_pct() > 0 && (!demand || !strong)) ? 0 : ++r.strong_clock;
    if (demand && spec_filter_ssd && strong_prob_pct() > 0 && c.strong_tick > 0) spec_ssd_new.push_back({(int32_t) key, 1u});
    if (demand) {
        if (hold_slot) ++r.hold[(size_t) best];
        else c.pin = r.epoch;   // pin under r.mu before unlocking
    }
    if (c.eblock >= 0) r.elastic_touched[(size_t) c.eblock] = 1;
    ctr(demand ? 'm' : 'a', key);
    c.h = rec_io(il, e, c.p, demand ? dsv41::IoClass::Demand : dsv41::IoClass::Ahead);
    ++r.reads;
    if (demand && il < 256) ++g_layer_reads[(size_t) il];
    if (!demand) ++r.ahead_issued;
    r.where[key] = best;
    r.cached[(size_t) key] = 1;
    return best;
}

// Opt-in STRATA_SSD_PROMPT_LRU=1: refresh a record's LRU recency on prompt SSD cache hits just like decode hits.
// With route bias off, prompt outputs are unchanged; with route bias on, decode routing follows cache residency.
static bool prompt_lru() {
    static const bool on = [] {
        const char* e = ssd_env("PROMPT_LRU");
        return e && e[0] == '1';
    }();
    return on;
}

// Opt-in STRATA_SSD_PROMPT_KEEP_DONE=1: a short prompt's read past its share takes an empty slot of its pool (or a
// larger one) first, else the least recently used slot holding an expert from an already-finished lower layer (routed
// experts of the active chunk stay pinned via ppin) so reads stay cached for follow-ups without evicting records the
// same prompt needs in later layers. Only active for single-chunk calls and reads issued after the layer's routing,
// capped at a quarter of each pool's slots per request.
static bool prompt_keep_done() {
    static const bool on = [] {
        const char* e = ssd_env("PROMPT_KEEP_DONE");
        return e && e[0] == '1';
    }();
    return on;
}

// Two opt-in rules for a short prompt's reads past its share of the SSD cache (STRATA_SSD_PROMPT_KEEP_SHARE):
//  * STRATA_SSD_CACHE_FREE=1: admit into any empty slot without evicting existing records.
//  * STRATA_SSD_PROMPT_HOT=D: admit records routed by at least 1 / D of the chunk's rows into the LRU slot.
// Where a record is read from does not alter exact model outputs.
static bool cache_free() {
    static const bool on = [] {
        const char* e = ssd_env("CACHE_FREE");
        return e && e[0] == '1';
    }();
    return on;
}

/// moex (DSV41_PLAN §59 P6), STRATA_DSV41_KEEP_SPREAD=1: a long prompt's share of a pool (PROMPT_KEEP_LONG) split evenly among
/// the pool's layers below prefer_ge - the chunks' layers - instead of the first ones read taking all of it: every layer of a
/// window then reads part of its records from the drive and part from the cache, so the drive reads through the window rather
/// than only at its last layers.  The same slots and records: exact
static bool keep_spread() {
    static const bool on = [] {
        const char* e = ssd_env("KEEP_SPREAD");
        return e && e[0] == '1';
    }();
    return on;
}

static int prompt_hot() {
    static const int d = [] {
        const char* e = ssd_env("PROMPT_HOT");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return d;
}

// moex - KEEP_DONE's victim: an empty slot of the record's pool (or a larger one), else the least recently used
// one holding an expert of a layer below `il` the running prompt did not use (ssd_victim's `below`), while that slot's pool has
// had under a quarter of its slots evicted this way in the request (kept_done; prompt_keep_request zeroes it); -1: none
int Engine::Impl::keep_done_victim(int64_t key, int64_t il) {
    RecordIo& r = *rio;
    const int v = ssd_victim(key, il, false, keep_own_pool());
    if (v < 0 || r.cs[(size_t) v].key < 0) return v;
    const size_t vp = (size_t) r.cs[(size_t) v].pool;
    return r.kept_done[vp] < std::max(1, (int) r.pool_slots[vp].size() / 4) ? v : -1;
}

void Engine::Impl::prompt_keep_request() {
    if (!rio || rio->kept_done.empty()) return;
    std::lock_guard<std::mutex> lk(rio->mu);
    std::fill(rio->kept_done.begin(), rio->kept_done.end(), 0);
    std::fill(rio->kept_cold.begin(), rio->kept_cold.end(), 0);
}

int Engine::Impl::prompt_keep_slot(int64_t key, int cnt, int rows, int hot, bool below_done, bool ahead, bool no_evict, bool no_long) {   // hot: PROMPT_HOT's divisor (-1: its own)
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    if (auto it = r.where.find(key); it != r.where.end()) {   // cached (or read by the other stage just now): copied from there
        if (!r.cs[(size_t) it->second].unpinned && !r.dpin[(size_t) it->second]) r.ppin[(size_t) it->second] = 1;
        if (prompt_lru() && !no_evict) {
            r.cs[(size_t) it->second].tick = ++r.clock;
            if (cnt >= 4 || (strong_prob_pct() > 0 && r.cs[(size_t) it->second].strong_tick == 0))
                r.cs[(size_t) it->second].strong_tick = ++r.strong_clock;
        }
        if (!ahead) ctr('q', key);
        return -2;
    }
    const int64_t il = key / hp.n_expert, e = key % hp.n_expert;
    const int pool = r.layer_pool[(size_t) il];
    const bool lent = !lent_key.empty() && lent_key[(size_t) key];   // the refill reads it again: kept whatever the share
    int best = -1;
    bool share = true;   // counted in the prompt's share
    bool deep = false;   // (§63: a one-window call's read-ahead)
    const bool pcg = prompt_cache_guard();
    const bool no_evict_miss = no_evict || (pcg && no_long && r.long_now);
    if (no_evict_miss) {
        // Opt-in STRATA_DSV41_PIC_NO_EVICT=1 (no_evict) or STRATA_DSV41_PROMPT_CACHE_GUARD=1 on RING_KEEP layers:
        // keep lent VRAM experts and optionally fill empty slots (CACHE_FREE), without evicting cached experts.
        if (lent) {
            best = ssd_victim(key, -1, false, keep_own_pool());
        } else if (cache_free()) {
            for (const int i : r.pool_slots[(size_t) pool]) {
                const RecordIo::Slot& c = r.cs[(size_t) i];
                if (c.key >= 0 || (c.eblock >= 0 && r.elastic_parked[(size_t) c.eblock])) continue;
                if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) continue;
                if (c.h && !c.h->done.load(std::memory_order_acquire)) continue;
                best = i;
                r.adm_free.fetch_add(1, std::memory_order_relaxed);
                share = false;
                break;
            }
        }
    } else {
        const bool use_long = r.long_now && (!pcg || (!no_long && (r.prefer_ge <= 0 || il < r.prefer_ge)));
        const int cap = use_long ? r.keep_cap_long[(size_t) pool] : r.keep_cap[(size_t) pool];
        int eff_cap = cap;
        if (pcg && !lent) {
            int active_slots = (int) r.pool_slots[(size_t) pool].size();
            for (size_t eb = 0; eb < r.elastic_parked.size(); ++eb)
                if (r.elastic_parked[eb] && r.elastic_n[eb] > 0 && r.cs[(size_t) r.elastic_first[eb]].pool == pool)
                    active_slots -= r.elastic_n[eb];
            for (const int bk : r.lent_blocks)
                if (r.block_n[(size_t) bk] > 0 && r.cs[(size_t) r.block_first[(size_t) bk]].pool == pool)
                    active_slots -= r.block_n[(size_t) bk];
            for (const auto& br : r.bounce_cache_slots)
                if (r.cs[(size_t) br.slot].pool == pool && r.lent[(size_t) br.slot]) --active_slots;
            eff_cap = std::min(cap, std::max(0, active_slots));
        }
        bool layer_room = true;   // (§59 P6) the layer's part of the pool's long share
        if (use_long && keep_spread() && !lent && r.prefer_ge > 0 && il < r.prefer_ge) {
            int nl = 0;
            for (int64_t j = 0; j < r.prefer_ge && j < n_xl; ++j) nl += hp.is_moe(j) && r.layer_pool[(size_t) j] == pool;
            if (r.kept_layer.size() != (size_t) n_xl) r.kept_layer.assign((size_t) n_xl, 0);
            layer_room = nl <= 0 || r.kept_layer[(size_t) il] < (std::max(1, eff_cap) + nl - 1) / nl;
        }
        if (lent || (r.kept[(size_t) pool] < eff_cap && layer_room)) {
            const int64_t lb = (pcg && use_long && !lent && (keep_spread() || strong_cache_on())) ? il : -1;
            best = ssd_victim(key, -1, false, keep_own_pool(), lb);
        } else if (r.deep_cap > 0 && (r.deep_le < 0 || il < r.deep_le) && r.deep_n < r.deep_cap) {   // (moex, §63) past the share in a one-window call: the least recently
            if (tail_pf_l0 > 0 && il < tail_pf_l0) best = ssd_victim(key, tail_pf_l0, false, keep_own_pool());
            if (best < 0) best = ssd_victim(key, -1, false, keep_own_pool()); // used slot (a free one first), held until its layer has run
            deep = best >= 0;
            share = false;
        } else if (int v0; prompt_keep_done() && below_done && cnt > 0 && !r.long_now && (v0 = keep_done_victim(key, il)) >= 0) {
            best = v0;   // (moex, KEEP_DONE) past the share: a routed expert, every layer below finished
            if (r.cs[(size_t) v0].key >= 0) ++r.kept_done[(size_t) r.cs[(size_t) v0].pool];   // (an empty slot evicts nothing)
            r.adm_done.fetch_add(1, std::memory_order_relaxed);
            share = false;
        } else if (const int hd = hot >= 0 ? hot : prompt_hot(); !r.long_now && (cache_free() || hd > 0)) {   // (moex, §41) past the share
            const int v = ssd_victim(key, -1, false, keep_own_pool());   // (the least recently used: a slot never filled has tick 0)
            const bool hot_ok = hd > 0 && cnt > 0 && rows > 0 && (int64_t) cnt * hd >= rows;
            if (v >= 0 && cache_free() && r.cs[(size_t) v].key < 0) {
                best = v;
                r.adm_free.fetch_add(1, std::memory_order_relaxed);
            } else if (v >= 0 && hot_ok) {
                best = v;
                r.adm_hot.fetch_add(1, std::memory_order_relaxed);
            } else if (v >= 0 && r.cs[(size_t) v].key < 0) {
                r.note_free(v);   // (FREE_HINT: an empty slot not taken goes back on its stack; nothing without it)
            }
            share = false;
        }
        // Opt-in STRATA_DSV41_PROMPT_ADMIT_COLD=1 (or =2 unconditional): admit non-long prompt SSD reads that would otherwise be
        // dropped into bounce slots, into an empty slot or cold non-ppin slot of the record's own pool (tick <= prompt_start_clock)
        // when the pool covers >= 60% of its non-VRAM experts (capped at pool_size / 3 evictions per request for =1 so one huge
        // topic-shift prompt never flushes a whole pool)
        if (best < 0 && !r.long_now && !ahead && prompt_admit_cold() > 0) {
            size_t eff_pool_sz = r.pool_slots[(size_t) pool].size();
            for (const auto& br : r.bounce_cache_slots)
                if (r.cs[(size_t) br.slot].pool == pool && r.lent[(size_t) br.slot] && eff_pool_sz > 0) --eff_pool_sz;
            const bool pool_wide = prompt_admit_cold() >= 2 ||
                                   ((size_t) pool < r.pool_non_vram.size() && r.pool_non_vram[(size_t) pool] > 0 &&
                                    eff_pool_sz * 100 >= 60 * r.pool_non_vram[(size_t) pool]);
            const bool under_cap = prompt_admit_cold() >= 2 || (size_t) pool >= r.kept_cold.size() ||
                                   r.kept_cold[(size_t) pool] < std::max(1, (int) eff_pool_sz / 3);
            if (pool_wide) {
                const bool strong = strong_cache_on();
                const int prob_pct = strong_prob_pct();
                int cand = -1, cand_prob = -1, cand_prot = -1, prob_cnt = 0, active_cnt = 0;
                for (const int i : r.pool_slots[(size_t) pool]) {
                    const RecordIo::Slot& c = r.cs[(size_t) i];
                    const bool parked = c.eblock >= 0 && r.elastic_parked[(size_t) c.eblock];
                    if (pcg && !parked && !r.lent[(size_t) i]) ++active_cnt;
                    if (prob_pct > 0 && c.key >= 0 && c.strong_tick == 0) ++prob_cnt;
                    if (parked) continue;
                    if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) continue;
                    if (c.h && !c.h->done.load(std::memory_order_acquire)) continue;
                    if (c.key < 0) {
                        cand = i;
                        break;
                    }
                    if (!under_cap || c.tick > r.prompt_start_clock) continue;
                    if (prob_pct > 0) {
                        if (c.strong_tick == 0) {
                            if (cand_prob < 0 || c.tick < r.cs[(size_t) cand_prob].tick) cand_prob = i;
                        } else {
                            if (cand_prot < 0 || (c.strong_tick != r.cs[(size_t) cand_prot].strong_tick
                                                      ? c.strong_tick < r.cs[(size_t) cand_prot].strong_tick
                                                      : c.tick < r.cs[(size_t) cand_prot].tick))
                                cand_prot = i;
                        }
                    } else if (cand < 0 ||
                               (strong ? (c.strong_tick != r.cs[(size_t) cand].strong_tick ? c.strong_tick < r.cs[(size_t) cand].strong_tick
                                                                                            : c.tick < r.cs[(size_t) cand].tick)
                                       : c.tick < r.cs[(size_t) cand].tick))
                        cand = i;
                }
                if (cand < 0 && prob_pct > 0) {
                    const size_t denom = pcg ? (size_t) std::max(1, active_cnt) : r.pool_slots[(size_t) pool].size();
                    const int target = std::max(1, (int) (denom * (size_t) prob_pct / 100));
                    cand = (cand_prob >= 0 && (prob_cnt >= target || cand_prot < 0)) ? cand_prob : cand_prot;
                }
                if (cand >= 0) {
                    best = cand;
                    if (r.cs[(size_t) cand].key >= 0 && (size_t) pool < r.kept_cold.size()) ++r.kept_cold[(size_t) pool];
                    r.adm_done.fetch_add(1, std::memory_order_relaxed);
                    share = false;
                }
            }
        }
    }
    if (best < 0) return -1;   // (not kept: the issuer reads it into a bounce slot - its trace event there, once a read)
    RecordIo::Slot& c = r.cs[(size_t) best];
    if (r.cached.empty()) r.cached.assign((size_t) n_xl * hp.n_expert, 0);
    if (c.key >= 0) {
        refund_elastic_kept(r, c, hp.n_expert);
        r.where.erase(c.key);
        r.cached[(size_t) c.key] = 0;
    }
    c.key = key;
    c.kept_share = share ? (r.kept_layer.size() == (size_t) n_xl ? 2u : 1u) : 0u;
    c.spec = false;
    c.tick = ++r.clock;
    c.strong_tick = ((strong_prob_pct() > 0 || no_evict) && !lent) ? 0 : ++r.strong_clock;
    if (c.eblock >= 0) r.elastic_touched[(size_t) c.eblock] = 1;
    ctr(ahead ? 'g' : 'Q', key);
    c.h = rec_io(il, e, c.p, dsv41::IoClass::Demand);
    r.where[key] = best;
    r.cached[(size_t) key] = 1;
    if (c.unpinned) {
        if (!ahead) ++r.hold[(size_t) best];   // short-lived hold released by issue_entry / drop_before right after copy
    } else if (!deep) {
        r.ppin[(size_t) best] = 1;
    }
    if (deep && !r.dpin[(size_t) best]) {
        r.dpin[(size_t) best] = 1;
        ++r.deep_n;
        r.adm_deep.fetch_add(1, std::memory_order_relaxed);
    }
    if (share) ++r.kept[(size_t) pool];
    if (share && r.kept_layer.size() == (size_t) n_xl) ++r.kept_layer[(size_t) il];
    r.kept_total.fetch_add(1, std::memory_order_relaxed);
    r.rec_reads.fetch_add(1, std::memory_order_relaxed);
    return best;
}

int Engine::Impl::prompt_keep_take(int64_t key) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    if (auto it = r.where.find(key); it != r.where.end()) {
        if (!r.cs[(size_t) it->second].unpinned) r.ppin[(size_t) it->second] = 1;
        if (prompt_lru()) r.cs[(size_t) it->second].tick = ++r.clock;
        ctr('t', key);
        return -1;
    }
    const int best = ssd_victim(key, -1, true, keep_own_pool());   // pinned Tier-2a only: D2H copy into this slot
    if (best < 0) return -1;
    RecordIo::Slot& c = r.cs[(size_t) best];
    if (r.cached.empty()) r.cached.assign((size_t) n_xl * hp.n_expert, 0);
    if (c.key >= 0) {
        refund_elastic_kept(r, c, hp.n_expert);
        r.where.erase(c.key);
        r.cached[(size_t) c.key] = 0;
    }
    c.key = key;
    c.kept_share = 0;
    c.spec = false;
    c.tick = ++r.clock;
    c.strong_tick = ++r.strong_clock;
    ctr('T', key);
    c.h = nullptr;   // no read: the caller copies the record in (and waits for it) before anyone reads the slot
    r.where[key] = best;
    r.cached[(size_t) key] = 1;
    r.ppin[(size_t) best] = 1;
    return best;
}

void Engine::Impl::prompt_keep_drop(int slot) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    RecordIo::Slot& c = r.cs[(size_t) slot];
    if (c.key >= 0) {
        refund_elastic_kept(r, c, hp.n_expert);
        ctr('x', c.key);
        r.where.erase(c.key);
        if (!r.cached.empty()) r.cached[(size_t) c.key] = 0;
        c.key = -1;
        if (ssd_free_hint_on()) c.tick = 0;   // (FREE_HINT: the next record taken goes here, as after ssd_free_dup)
        c.strong_tick = 0;
        r.note_free(slot);
    }
    if (r.dpin[(size_t) slot]) {
        r.dpin[(size_t) slot] = 0;
        --r.deep_n;
    }
}

namespace {
/// moex (§63 step 2): block k of the cache can be lent - its bytes hold `bytes`, and none of its slots is pinned by a decode
/// layer's call, held, used by the running prompt, lent already or reading; never one of the drafter's own pool, whose
/// records no trunk read brings back.  Under r.mu
bool block_free(const Engine::Impl::RecordIo& r, size_t k, size_t bytes) {
    const int f = r.block_first[k], n = r.block_n[k];
    if (n > 0 && r.nx_pool >= 0 && r.cs[(size_t) f].pool == r.nx_pool) return false;
    if (n <= 0 || (size_t) n * r.pool_stride[(size_t) r.cs[(size_t) f].pool] < bytes) return false;
    for (int i = f; i < f + n; ++i) {
        const auto& c = r.cs[(size_t) i];
        if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) return false;
        if (c.h && !c.h->done.load(std::memory_order_acquire)) return false;
    }
    return true;
}
}  // namespace

int Engine::Impl::cache_lendable(size_t bytes) {
    if (!rio) return 0;
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    int n = 0;
    for (size_t k = 0; k < r.block_first.size(); ++k) n += block_free(r, k, bytes);
    // at most half the cache's blocks: the rest holds the call's lent VRAM experts for their refill and the records its later
    // windows read again - the 200K read lent all 34 of a 30 GiB cache's and read 473.6 GB, 1,008 of the refill's records among them
    return std::min(n, (int) r.block_first.size() / 2);
}

int Engine::Impl::cache_lend(int n, size_t bytes, std::vector<uint8_t*>& out) {
    out.clear();
    if (!rio || n <= 0) return 0;
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    std::vector<std::pair<uint64_t, size_t>> cand;   // (the block's latest use, the block): the least recently used lent first
    for (size_t k = 0; k < r.block_first.size(); ++k)
        if (block_free(r, k, bytes)) {
            uint64_t t = 0;
            for (int i = r.block_first[k]; i < r.block_first[k] + r.block_n[k]; ++i) t = std::max(t, r.cs[(size_t) i].tick);
            cand.push_back({t, k});
        }
    std::sort(cand.begin(), cand.end());
    if (r.cached.empty()) r.cached.assign((size_t) n_xl * hp.n_expert, 0);
    for (size_t q = 0; q < cand.size() && (int) out.size() < n; ++q) {
        const size_t k = cand[q].second;
        for (int i = r.block_first[k]; i < r.block_first[k] + r.block_n[k]; ++i) {
            RecordIo::Slot& c = r.cs[(size_t) i];
            if (c.key >= 0) {
                ctr('X', c.key);   // (lent: the record leaves the cache)
                r.where.erase(c.key);
                r.cached[(size_t) c.key] = 0;
            }
            c.key = -1;
            c.spec = false;
            c.tick = 0;
            c.strong_tick = 0;
            r.lent[(size_t) i] = 1;
        }
        r.lent_blocks.push_back((int) k);
        out.push_back(r.blocks[k]);
    }
    return (int) out.size();
}

void Engine::Impl::cache_unlend() {
    if (!rio) return;
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    for (const int k : r.lent_blocks)
        for (int i = r.block_first[(size_t) k]; i < r.block_first[(size_t) k] + r.block_n[(size_t) k]; ++i) {
            r.lent[(size_t) i] = 0;
            if (r.cs[(size_t) i].key < 0) r.note_free(i);
        }
    r.lent_blocks.clear();
}

int Engine::Impl::ssd_hold(int64_t key) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    const auto it = r.where.find(key);
    if (it == r.where.end()) return -1;
    const RecordIo::Slot& c = r.cs[(size_t) it->second];
    if (c.h && (!c.h->done.load(std::memory_order_acquire) || c.h->error.load())) return -1;
    ++r.hold[(size_t) it->second];
    return it->second;
}

void Engine::Impl::ssd_release(int slot) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.hold[(size_t) slot] > 0) --r.hold[(size_t) slot];
    if (r.cs[(size_t) slot].key < 0) r.note_free(slot);   // (FREE_HINT; nothing without it)
    if (r.hold[(size_t) slot] == 0 && !r.ppin[(size_t) slot] && r.dpin[(size_t) slot]) {
        r.dpin[(size_t) slot] = 0;
        --r.deep_n;
    }
}

void Engine::Impl::rio_bounce_lend() {
    if (!rio || rio->bounce_cache_slots.empty()) return;
    RecordIo& r = *rio;
    std::vector<dsv41::ExpertIo::Handle> wait_hs;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (auto& br : r.bounce_cache_slots) {
            r.lent[(size_t) br.slot] = 1;
            RecordIo::Slot& c = r.cs[(size_t) br.slot];
            if (c.h && !c.h->done.load(std::memory_order_acquire)) wait_hs.push_back(c.h);
        }
    }
    for (auto& h : wait_hs) r.io->wait(h);
    std::lock_guard<std::mutex> lk(r.mu);
    for (auto& br : r.bounce_cache_slots) {
        const int si = br.slot;
        RecordIo::Slot& c = r.cs[(size_t) si];
        if ((size_t) br.stage < stages.size() && (size_t) br.b < stages[(size_t) br.stage]->rbounce_used.size())
            stages[(size_t) br.stage]->rbounce_used[(size_t) br.b] = 0;
        const bool ok_bytes = c.key >= 0 && r.hold[(size_t) si] == 0 && (!c.h || c.h->error.load() == 0);
        br.saved_key = ok_bytes ? c.key : -1;
        br.saved_tick = ok_bytes ? c.tick : 0;
        br.saved_strong_tick = ok_bytes ? c.strong_tick : 0;
        if (c.key >= 0) {
            if (c.kept_share) {
                if (c.pool >= 0 && (size_t) c.pool < r.kept.size() && r.kept[(size_t) c.pool] > 0)
                    --r.kept[(size_t) c.pool];
                if (c.kept_share >= 2) {
                    const int64_t kl = c.key / hp.n_expert;
                    if ((size_t) kl < r.kept_layer.size() && r.kept_layer[(size_t) kl] > 0)
                        --r.kept_layer[(size_t) kl];
                }
            }
            r.where.erase(c.key);
            if ((size_t) c.key < r.cached.size()) r.cached[(size_t) c.key] = 0;
            c.key = -1;
            c.kept_share = 0;
        }
        c.spec = false;
        c.tick = 0;
        c.strong_tick = 0;
        c.pin = 0;
        c.h.reset();
        r.ppin[(size_t) si] = 0;
        r.dpin[(size_t) si] = 0;
    }
}

void Engine::Impl::rio_bounce_unlend() {
    if (!rio || rio->bounce_cache_slots.empty()) return;
    bool any_used = false;
    for (const auto& gp : stages)
        for (uint8_t u : gp->rbounce_used)
            if (u) any_used = true;
    if (any_used) {
        for (auto& gp : stages) {
            set_dev(gp->dev);
            cudaStreamSynchronize(gp->cs);
        }
        reset_dev_cache();
    }
    bool any_restored = false;
    {
        RecordIo& r = *rio;
        std::lock_guard<std::mutex> lk(r.mu);
        for (auto& br : r.bounce_cache_slots) {
            const int si = br.slot;
            r.lent[(size_t) si] = 0;
            const bool used = (size_t) br.stage < stages.size() &&
                              (size_t) br.b < stages[(size_t) br.stage]->rbounce_used.size() &&
                              stages[(size_t) br.stage]->rbounce_used[(size_t) br.b] != 0;
            if (!used && br.saved_key >= 0 && !r.where.count(br.saved_key) &&
                (br.saved_key >= (int64_t) resident.size() || resident[(size_t) br.saved_key] < 0)) {
                RecordIo::Slot& c = r.cs[(size_t) si];
                c.key = br.saved_key;
                c.tick = br.saved_tick;
                c.strong_tick = br.saved_strong_tick;
                c.spec = false;
                c.kept_share = 0;
                r.where[br.saved_key] = si;
                if ((size_t) br.saved_key < r.cached.size()) r.cached[(size_t) br.saved_key] = 1;
                any_restored = true;
            } else if (r.cs[(size_t) si].key < 0) {
                r.note_free(si);
            }
            br.saved_key = -1;
            br.saved_tick = 0;
            br.saved_strong_tick = 0;
        }
    }
    if (any_restored && route_pen) route_pen_update();
}

// moex (DSV41_PLAN §44, Impl::swap_cache): a VRAM-only victim's record into a cache slot of its own - the least recently used,
// held and unpublished until the copy lands (ssd_publish); the incoming record's slot freed once its VRAM copy has landed
namespace {
bool take_batch_on() {   // opt-in STRATA_DSV41_TAKE_BATCH=1 / STRATA_SSD_TAKE_BATCH=1
    // (off unless asked: a slot that turns eligible mid-round other than by being freed - a hold or a pin released - is not
    // in the lists until the next pass, so a pick can differ from ssd_victim's; which records the cache keeps, and with the
    // route bias the routing that follows them - STRATA_X_TAKE_CHECK=1 counts any difference)
    static const bool on = ssd_policy::ssd_env_flag("TAKE_BATCH", false);
    return on;
}
bool take_check_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_X_TAKE_CHECK"); return e && e[0] == '1'; }();
    return on;
}
std::atomic<long long> g_take_batched{0}, g_take_diff{0};
struct TakeCheckReport {
    ~TakeCheckReport() {
        if (take_check_on() && g_take_batched > 0)
            std::fprintf(stderr, "strata-x: STRATA_X_TAKE_CHECK: %lld batched victim picks, %lld differed from ssd_victim\n",
                         g_take_batched.load(), g_take_diff.load());
    }
} g_take_report;
}  // namespace

int Engine::Impl::take_victim_batched(int64_t key) {
    RecordIo& r = *rio;
    // the case batched: a swap round's copy-out (pinned_only, its own pool), ssd_victim's probation path, no FREE_HINT, no
    // long prompt's prefer_ge, no elastic reserve (its parking demotes records to probation: a slot outside the lists could
    // turn the coldest); anything else scans as before
    if (!take_round || !take_batch_on() || !keep_own_pool() || ssd_free_hint_on() || r.prefer_ge >= 0 || strong_prob_pct() <= 0 ||
        r.elastic_on)
        return -2;
    const int64_t il_k = key / hp.n_expert;
    const uint64_t need = L[(size_t) il_k].rec_stride;
    const size_t pi0 = (size_t) r.layer_pool[(size_t) il_k];
    if (pi0 >= r.pool_stride.size() || r.pool_stride[pi0] < need) return -2;
    if (take_batch.size() < r.pool_stride.size()) take_batch.resize(r.pool_stride.size());
    TakeBatch& b = take_batch[pi0];
    const bool strong = strong_cache_on();
    const bool pcg = prompt_cache_guard();
    constexpr int kTakeK = 24;   // a round takes at most its budget's victims (17 here) from a pool: the coldest 24 a segment
    auto colder = [&](const RecordIo::Slot& a, const RecordIo::Slot& c) {   // ssd_victim's
        if (strong) return a.strong_tick != c.strong_tick ? a.strong_tick < c.strong_tick : a.tick < c.tick;
        return a.tick < c.tick;
    };
    auto eligible = [&](int i) {   // ssd_victim's filters (pinned_only, below < 0)
        const RecordIo::Slot& c = r.cs[(size_t) i];
        if (c.eblock >= 0) return false;
        if (c.pin == r.epoch || r.ppin[(size_t) i] || r.dpin[(size_t) i] || r.hold[(size_t) i] || r.lent[(size_t) i]) return false;
        if (c.h && !c.h->done.load(std::memory_order_acquire)) return false;
        return true;
    };
    auto build = [&] {
        b = TakeBatch{};
        b.round = take_round;
        b.freed = r.freed_seq.load(std::memory_order_relaxed);
        int n_prob_all = 0, n_prot_all = 0, n_empty_all = 0;
        for (const int i : r.pool_slots[pi0]) {
            const RecordIo::Slot& c = r.cs[(size_t) i];
            if (!eligible(i)) continue;
            ++(c.key < 0 ? n_empty_all : c.strong_tick == 0 ? n_prob_all : n_prot_all);
            if (c.key < 0) {
                if ((int) b.empties.size() < kTakeK) b.empties.push_back(i);
                continue;
            }
            // the coldest kTakeK of each segment, in order: a later slot goes after the ones it does not beat (ties: scan order)
            if (c.strong_tick == 0) {
                if ((int) b.probs.size() == kTakeK && !(c.tick < r.cs[(size_t) b.probs.back()].tick)) continue;
                auto at = std::upper_bound(b.probs.begin(), b.probs.end(), i, [&](int x, int y) { return r.cs[(size_t) x].tick < r.cs[(size_t) y].tick; });
                b.probs.insert(at, i);
                if ((int) b.probs.size() > kTakeK) b.probs.pop_back();
            } else {
                if ((int) b.prots.size() == kTakeK && !colder(c, r.cs[(size_t) b.prots.back()])) continue;
                auto at = std::upper_bound(b.prots.begin(), b.prots.end(), i, [&](int x, int y) { return colder(r.cs[(size_t) x], r.cs[(size_t) y]); });
                b.prots.insert(at, i);
                if ((int) b.prots.size() > kTakeK) b.prots.pop_back();
            }
        }
        b.probs_full = n_prob_all > (int) b.probs.size();
        b.prots_full = n_prot_all > (int) b.prots.size();
        b.empties_full = n_empty_all > (int) b.empties.size();
        for (const int i : b.probs) b.p_tick.push_back(r.cs[(size_t) i].tick);
        for (const int i : b.prots) {
            b.q_tick.push_back(r.cs[(size_t) i].tick);
            b.q_stick.push_back(r.cs[(size_t) i].strong_tick);
        }
    };
    if (b.round != take_round || b.freed != r.freed_seq.load(std::memory_order_relaxed)) build();   // (a slot freed since: in the empties)
    for (int pass = 0; pass < 2; ++pass) {
        // ssd_victim: the first eligible empty slot in scan order wins at once
        while (b.ie < b.empties.size() && !(eligible(b.empties[b.ie]) && r.cs[(size_t) b.empties[b.ie]].key < 0)) ++b.ie;
        if (b.ie < b.empties.size()) return b.empties[b.ie];
        bool stale = false;
        while (b.ip < b.probs.size()) {
            const int i = b.probs[b.ip];
            const RecordIo::Slot& c = r.cs[(size_t) i];
            if (!eligible(i) || c.key < 0) { ++b.ip; continue; }
            if (c.tick != b.p_tick[b.ip] || c.strong_tick != 0) stale = true;
            break;
        }
        while (!stale && b.iq < b.prots.size()) {
            const int i = b.prots[b.iq];
            const RecordIo::Slot& c = r.cs[(size_t) i];
            if (!eligible(i) || c.key < 0) { ++b.iq; continue; }
            if (c.tick != b.q_tick[b.iq] || c.strong_tick != b.q_stick[b.iq]) stale = true;
            break;
        }
        if (stale) {   // (a candidate changed since the pass: a new pass, as ssd_victim would see it)
            build();
            continue;
        }
        if ((b.ip >= b.probs.size() && b.probs_full) || (b.iq >= b.prots.size() && b.prots_full) ||
            (b.ie >= b.empties.size() && b.empties_full)) {   // (a truncated list used up: the slots past it unknown - a new pass)
            if (pass == 0) {
                build();
                continue;
            }
            return -2;
        }
        const int best_prob = b.ip < b.probs.size() ? b.probs[b.ip] : -1;
        const int best_prot = b.iq < b.prots.size() ? b.prots[b.iq] : -1;
        // the probation count and its target as ssd_victim counts them now - a record a reader inserted since the pass (a new
        // record: never colder than the lists, but in the count) moves them; one plain pass over the pool's slots
        int prob_now = 0, active_now = 0;
        for (const int i : r.pool_slots[pi0]) {
            const RecordIo::Slot& c = r.cs[(size_t) i];
            const bool parked = c.eblock >= 0 && r.elastic_parked[(size_t) c.eblock];
            if (pcg && !parked && !r.lent[(size_t) i]) ++active_now;
            if (c.key >= 0 && c.strong_tick == 0) ++prob_now;
        }
        const size_t denom = pcg ? (size_t) std::max(1, active_now) : r.pool_slots[pi0].size();
        const int target_now = std::max(1, (int) (denom * (size_t) strong_prob_pct() / 100));
        const bool evict_prob = prob_now >= target_now;
        return (best_prob >= 0 && (evict_prob || best_prot < 0)) ? best_prob : best_prot;
    }
    return -2;
}

int Engine::Impl::ssd_take_for(int64_t key) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.where.count(key)) return -1;   // (cached already: nothing to copy)
    int v = take_victim_batched(key);
    if (v == -2) v = ssd_victim(key, -1, true, keep_own_pool());   // pinned Tier-2a only: D2H swap victim copy
    else if (take_check_on()) {
        ++g_take_batched;
        if (ssd_victim(key, -1, true, keep_own_pool()) != v) ++g_take_diff;
    }
    if (v < 0) return -1;
    RecordIo::Slot& c = r.cs[(size_t) v];
    if (r.cached.empty()) r.cached.assign((size_t) n_xl * hp.n_expert, 0);
    if (c.key >= 0) {
        refund_elastic_kept(r, c, hp.n_expert);
        r.where.erase(c.key);
        r.cached[(size_t) c.key] = 0;
        if (c.spec) ++r.ahead_wasted;
    }
    c.key = -1;   // unpublished until the copy lands
    c.kept_share = 0;
    c.h = nullptr;
    c.spec = false;
    ++r.hold[(size_t) v];
    return v;
}

// Opt-in STRATA_SSD_CACHE_WARM=1 (Upstream's RAM store starts this way): pre-fill the SSD RAM cache at startup with the
// profile's hottest non-VRAM/non-RAM experts alongside the VRAM load pass before READY. The hottest records are inserted
// last so LRU retains them longest; thereafter the cache adapts normally. Exact math is unchanged (VRAM swaps may draw
// from cache sooner under SWAP_CACHE).
void Engine::Impl::ssd_warm(const std::vector<int64_t>& rank, size_t n_prof, const std::vector<int32_t>* planned) {
    warm_slot.clear();
    warm_done.clear();
    if (!rio || !rio->io || (n_prof == 0 && rio->nx_pool < 0)) return;   // (without a profile: the drafter's own pool alone)
    const char* e = ssd_env("CACHE_WARM");
    if (!(e && (e[0] == '1' || e[0] == '2'))) return;   // (a value that starts with 1 is mode 1, as before)
    const bool fused_pass = e[0] == '2';
    RecordIo& r = *rio;
    const int64_t NE = hp.n_expert;
    std::vector<std::vector<int>> free_slots(r.pool_slots.size());   // each pool's empty slots
    for (size_t pi = 0; pi < r.pool_slots.size(); ++pi) {
        // Put unpinned Tier-2b slots at the bottom of the stack and pinned Tier-2a slots on top, so .back() assigns the
        // hottest profile experts to pinned Tier-2a slots first and warm experts to unpinned Tier-2b slots
        for (const int i : r.pool_slots[pi])
            if (r.cs[(size_t) i].unpinned && r.cs[(size_t) i].key < 0 && !r.lent[(size_t) i] && !r.hold[(size_t) i] &&
                !r.elastic_parked[(size_t) r.cs[(size_t) i].eblock])
                free_slots[pi].push_back(i);
        for (const int i : r.pool_slots[pi])
            if (!r.cs[(size_t) i].unpinned && !r.cs[(size_t) i].bounce && r.cs[(size_t) i].key < 0 && !r.lent[(size_t) i] && !r.hold[(size_t) i])
                free_slots[pi].push_back(i);
    }
    // (moex §73: started before the load pass, the VRAM plan says which experts the slots will hold - the residency table is
    //  filled after it; ending after it, the table)
    auto in_vram = [&](int64_t key) {
        if (planned) return key < (int64_t) planned->size() && (*planned)[(size_t) key] >= 0;
        return key < (int64_t) resident.size() && resident[(size_t) key] >= 0;
    };
    const bool own_only = r.elastic_on || keep_own_pool();
    warm_picks.clear();
    const size_t n_warm_limit = std::min(n_prof, rank.size());
    for (size_t j = 0; j < n_warm_limit; ++j) {
        const int64_t key = rank[j], il = key / NE;
        if (il < hp.n_dense || il >= n_xl) continue;
        const uint64_t need = L[(size_t) il].rec_stride;
        if (!need) continue;
        if (in_vram(key) || (!ram_off.empty() && ram_off[(size_t) key] >= 0) || r.where.count(key)) continue;
        int slot = -1;   // its pool's (or a pool of larger slots' unless own_only)
        const size_t pi0 = (size_t) r.layer_pool[(size_t) il];
        const size_t pi_end = own_only ? std::min(pi0 + 1, r.pool_stride.size()) : r.pool_stride.size();
        for (size_t pi = pi0; slot < 0 && pi < pi_end; ++pi)
            if (!(il < hp.n_layer && (int) pi == r.nx_pool) && r.pool_stride[pi] >= need && !free_slots[pi].empty()) {
                slot = free_slots[pi].back();
                free_slots[pi].pop_back();
            }
        if (slot >= 0) warm_picks.push_back({key, slot});
    }
    // Pre-warm CPU-pinned NextN MTP experts (r.nx_pool) so draft steps do not wait for cold SSD reads: every one the profile's
    // picks above do not hold already.
    if (r.nx_pool >= 0 && !free_slots[(size_t) r.nx_pool].empty()) {
        std::vector<uint8_t> picked((size_t) ((n_xl - hp.n_layer) * NE), 0);
        for (const auto& [key, slot] : warm_picks)
            if (key >= hp.n_layer * NE) picked[(size_t) (key - hp.n_layer * NE)] = 1;
        for (int64_t il = hp.n_layer; il < n_xl; ++il) {
            if (r.layer_pool[(size_t) il] != r.nx_pool || !L[(size_t) il].rec_stride) continue;
            for (int64_t ex = 0; ex < NE && !free_slots[(size_t) r.nx_pool].empty(); ++ex) {
                const int64_t key = il * NE + ex;
                if (picked[(size_t) (key - hp.n_layer * NE)]) continue;
                if (in_vram(key) || (!ram_off.empty() && ram_off[(size_t) key] >= 0) || r.where.count(key)) continue;
                const int slot = free_slots[(size_t) r.nx_pool].back();
                free_slots[(size_t) r.nx_pool].pop_back();
                warm_picks.push_back({key, slot});
            }
        }
    }
    warm_t0 = clk::now();
    if (fused_pass) {
        warm_hs.clear();
        warm_slot.assign((size_t) (n_load * NE), -1);
        warm_done.assign(warm_slot.size(), 0);   // (init_cache's pass marks each record it copied whole)
        for (const auto& [key, slot] : warm_picks)
            if (key >= 0 && (size_t) key < warm_slot.size()) warm_slot[(size_t) key] = slot;
        return;
    }
    warm_hs.assign(warm_picks.size(), nullptr);
    const bool warm_seq = ssd_env("WARM_SEQ") && ssd_env("WARM_SEQ")[0] == '1';
    // the reads submitted by a thread of their own, each once its slot's block is faulted in (§73: the fault-in writes a byte of
    // every page; it runs ahead of the drive); the demand class: before READY nothing else asks, the load pass reads beside
    warm_submit = std::thread([this, NE, warm_seq] {
        RecordIo& rr = *rio;
        std::vector<size_t> order(warm_picks.size());
        for (size_t j = 0; j < warm_picks.size(); ++j) order[j] = j;
        if (warm_seq) {
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                const int64_t ka = warm_picks[a].first, kb = warm_picks[b].first;
                const int64_t la = ka / NE, ea = ka % NE, lb = kb / NE, eb = kb % NE;
                const Layer &La = L[(size_t) la], &Lb = L[(size_t) lb];
                if (La.rec_gguf != Lb.rec_gguf) return La.rec_gguf < Lb.rec_gguf;
                if (La.rec_gguf) {
                    if (La.f_shard[0] != Lb.f_shard[0]) return La.f_shard[0] < Lb.f_shard[0];
                    return La.f_off[0] + (uint64_t) ea * (La.rec_fused ? 2 * La.sg : La.sg) <
                           Lb.f_off[0] + (uint64_t) eb * (Lb.rec_fused ? 2 * Lb.sg : Lb.sg);
                }
                return la != lb ? la < lb : ea < eb;
            });
        }
        for (const size_t j : order) {
            const int slot = warm_picks[j].second;
            const int blk = rr.slot_block[(size_t) slot];
            if (blk >= 0) {
                while (rr.blocks_faulted.load(std::memory_order_acquire) <= (size_t) blk)
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            warm_hs[j] = rec_io(warm_picks[j].first / NE, warm_picks[j].first % NE, rr.cs[(size_t) slot].p, dsv41::IoClass::Demand);
        }
    });
}

void Engine::Impl::ssd_warm_finish() {
    if (warm_submit.joinable()) warm_submit.join();
    if (warm_picks.empty() || !rio) {
        if (rio && ssd_free_hint_on()) {
            std::lock_guard<std::mutex> lk(rio->mu);
            rio->seed_free_slots();
        }
        warm_slot.clear();
        warm_done.clear();
        return;
    }
    RecordIo& r = *rio;
    const int64_t NE = hp.n_expert;
    const bool fused_pass = warm_hs.empty() && !warm_slot.empty();
    if (!fused_pass) {
        for (auto& h : warm_hs) r.io->wait(h);
    }
    // (the fused pass: its first four whole records, the hottest, against the load pass's hashes of the file - a difference and
    // the pass's slots stay empty, every one, as if none had been copied)
    bool fused_bad = false;
    if (fused_pass) {
        int checked = 0;
        const int64_t NE_ = hp.n_expert;
        for (size_t j = 0; j < warm_picks.size() && checked < 4; ++j) {
            const auto [key, slot] = warm_picks[j];
            if (key < 0 || (size_t) key >= warm_done.size() || !warm_done[(size_t) key] || (size_t) key >= khash_ok.size() ||
                !khash_ok[(size_t) key])
                continue;
            const Layer& l = L[(size_t) (key / NE_)];
            const uint8_t* q = r.cs[(size_t) slot].p;
            const bool same = slices_hash_host(q, l.sg) == khash[(size_t) key * 3 + 0] &&
                              slices_hash_host(q + l.fmt.up_off, l.su) == khash[(size_t) key * 3 + 1] &&
                              slices_hash_host(q + l.fmt.down_off, l.sd) == khash[(size_t) key * 3 + 2];
            ++checked;
            if (!same) {
                fused_bad = true;
                fprintf(stderr, "strata-x: ERROR: SSD tier: a warm slot the load pass filled (layer %lld expert %lld) differs from its "
                                "record as that pass read it: the warm fill's slots are left empty (STRATA_DSV41_CACHE_WARM=1 reads them on "
                                "their own)\n",
                        (long long) (key / NE_), (long long) (key % NE_));
                break;
            }
            if (opt.verbose)
                fprintf(stderr, "strata-x: SSD tier: a warm slot the load pass filled (layer %lld expert %lld): byte for byte its record as "
                                "that pass read it (STRATA_DSV41_CACHE_WARM=2, check %d of 4)\n", (long long) (key / NE_), (long long) (key % NE_),
                        checked);
        }
    }
    size_t ok = 0, bad = 0;
    uint64_t bytes = 0;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (r.cached.empty()) r.cached.assign((size_t) n_xl * NE, 0);
        const int prob_pct = strong_prob_pct();
        std::vector<size_t> warm_prob_rem(r.pool_slots.size(), 0);
        if (prob_pct > 0)
            for (size_t pi = 0; pi < r.pool_slots.size(); ++pi)
                warm_prob_rem[pi] = r.pool_slots[pi].size() * (size_t) prob_pct / 100;
        for (size_t j = warm_picks.size(); j-- > 0;) {   // the coldest first: the hottest get the latest ticks
            const auto [key, slot] = warm_picks[j];
            // (the fused pass: a pick the load pass did not copy whole - a layer it skips, a key it never reached - stays empty)
            const bool failed = fused_pass ? (fused_bad || key < 0 || (size_t) key >= warm_slot.size() || warm_slot[(size_t) key] != slot ||
                                              (size_t) key >= warm_done.size() || !warm_done[(size_t) key])
                                           : (warm_hs[j]->error.load() != 0);
            if (failed || r.where.count(key)) {
                bad += failed ? 1 : 0;
                continue;
            }
            RecordIo::Slot& c = r.cs[(size_t) slot];
            c.key = key;
            c.spec = false;
            c.tick = ++r.clock;
            if (prob_pct > 0 && (size_t) c.pool < warm_prob_rem.size() && warm_prob_rem[(size_t) c.pool] > 0) {
                --warm_prob_rem[(size_t) c.pool];
                c.strong_tick = 0;
            } else {
                c.strong_tick = ++r.strong_clock;
            }
            if (c.eblock >= 0) r.elastic_touched[(size_t) c.eblock] = 1;
            ctr('W', key);
            c.h = nullptr;
            r.where[key] = slot;
            r.cached[(size_t) key] = 1;
            bytes += L[(size_t) (key / NE)].fmt.bytes;
            ++ok;
        }
        r.seed_free_slots();
        if (ctrace) std::fflush(ctrace);   // (STRATA_DSV41_CACHE_TRACE: the start's events on disk now)
    }
    if (opt.verbose || bad)
        fprintf(stderr, "strata-x: SSD tier: the cache filled at the start with the profile's %zu hottest experts outside VRAM and the "
                        "RAM copy, %s the VRAM experts' load (%.1f GiB in %.1f s%s; STRATA_DSV41_CACHE_WARM=%d)\n", ok,
                fused_pass ? "in" : "beside", bytes / 1073741824.0, ms_since(warm_t0) / 1000.0,
                bad ? (", " + std::to_string(bad) + (fused_pass ? " not copied whole by the load pass" : " reads failed") +
                       " and left their slots empty").c_str() : "",
                fused_pass ? 2 : 1);
    warm_picks.clear();
    warm_hs.clear();
    warm_slot.clear();
    warm_done.clear();
}

void Engine::Impl::ssd_publish(int slot, int64_t key) {
    RecordIo& r = *rio;
    static std::atomic<int> checked{0};   // the first four victims' copies against their records, byte for byte (printed)
    if (const int k = checked.fetch_add(1); k < 4) {
        const int64_t il = key / hp.n_expert, e = key % hp.n_expert;
        const Layer& l = L[(size_t) il];
        uint8_t* buf = static_cast<uint8_t*>(std::aligned_alloc(4096, l.rec_stride));
        std::string err, parts;
        // the three slices, as the slot check compares them (moex, the GGUF set: its virtual record's gaps between them hold
        // whatever its reads' edge sectors and the slot's earlier use left there - no byte of the expert)
        const bool got = buf && rec_read(il, &e, 1, &buf, err);
        const uint8_t* p = r.cs[(size_t) slot].p;
        if (got) {
            const size_t at[3] = {0, l.fmt.up_off, l.fmt.down_off}, len[3] = {l.sg, l.su, l.sd};
            for (int s = 0; s < 3; ++s)
                if (std::memcmp(buf + at[s], p + at[s], len[s]) != 0)
                    parts += (parts.empty() ? " in its " : "+") + std::string(s == 0 ? "gate" : s == 1 ? "up" : "down");
        }
        std::free(buf);
        fprintf(stderr, "strata-x: SSD tier: a swap's victim (layer %lld expert %lld) into a cache slot from its VRAM copy: %s its "
                        "record%s (STRATA_DSV41_SWAP_CACHE, check %d of 4)\n", (long long) il, (long long) e,
                !got ? "NOT READ to compare with" : parts.empty() ? "byte for byte" : "UNLIKE", parts.c_str(), k + 1);
    }
    std::lock_guard<std::mutex> lk(r.mu);
    RecordIo::Slot& c = r.cs[(size_t) slot];
    if (r.cached.empty()) r.cached.assign((size_t) n_xl * hp.n_expert, 0);
    c.key = key;
    c.tick = ++r.clock;
    c.strong_tick = ++r.strong_clock;
    ctr('V', key);
    r.where[key] = slot;
    r.cached[(size_t) key] = 1;
    if (r.hold[(size_t) slot] > 0) --r.hold[(size_t) slot];
}

void Engine::Impl::ssd_free_dup(int slot, int64_t key) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    RecordIo::Slot& c = r.cs[(size_t) slot];
    if (c.key != key || r.hold[(size_t) slot] || r.ppin[(size_t) slot] || r.dpin[(size_t) slot] || (c.h && !c.h->done.load(std::memory_order_acquire))) return;
    refund_elastic_kept(r, c, hp.n_expert);
    ctr('X', key);
    r.where.erase(key);
    if (!r.cached.empty()) r.cached[(size_t) key] = 0;
    c.key = -1;
    c.tick = 0;   // the next record taken goes here
    c.strong_tick = 0;
    r.note_free(slot);
}

void Engine::Impl::prompt_keep_reset() {
    if (!rio) return;
    tail_ahead_stop();   // (moex, §37: a call that ended early)
    RecordIo& r = *rio;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        // moex (Impl::free_refilled, opt-in): the cache copies of the lent VRAM records the call's refill put back go free for the
        // decode's records - the next lend copies them out of VRAM again (the call's end: its pins go below; the refill's copies have
        // landed)
        if (free_refilled() && !lent_key.empty() && !r.cached.empty())
            for (size_t k = 0; k < lent_key.size(); ++k) {
                if (!lent_key[k] || k >= resident.size() || resident[k] < 0) continue;
                const auto it = r.where.find((int64_t) k);
                if (it == r.where.end()) continue;
                const int sl = it->second;
                RecordIo::Slot& c = r.cs[(size_t) sl];
                if (r.hold[(size_t) sl] || (c.h && !c.h->done.load(std::memory_order_acquire))) continue;
                ctr('X', (int64_t) k);
                r.where.erase(it);
                r.cached[k] = 0;
                c.key = -1;
                c.tick = 0;   // the next record taken goes here
                c.strong_tick = 0;
                r.note_free(sl);
            }
        for (auto& c : r.cs) c.kept_share = 0;
        std::fill(r.ppin.begin(), r.ppin.end(), 0);
        std::fill(r.dpin.begin(), r.dpin.end(), 0);
        r.deep_n = r.deep_cap = 0;
        r.deep_le = -1;
        std::fill(r.kept.begin(), r.kept.end(), 0);
        std::fill(r.kept_layer.begin(), r.kept_layer.end(), 0);
        std::fill(lent_key.begin(), lent_key.end(), 0);
        r.long_now = false;
        r.prefer_ge = -1;
    }
    lend_buf_release();   // clears active lend map outside r.mu (pages stay faulted unless watchdog reclaims idle lend_buf)
}

int Engine::Impl::prompt_keep_pin(int64_t key) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    const auto it = r.where.find(key);
    if (it == r.where.end()) return -1;
    if (!r.cs[(size_t) it->second].unpinned && !r.dpin[(size_t) it->second]) r.ppin[(size_t) it->second] = 1;
    return it->second;
}

bool Engine::Impl::prompt_keep_has_pinned(int64_t key) {
    if (!rio) return false;
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    const auto it = r.where.find(key);
    if (it == r.where.end()) return false;
    const RecordIo::Slot& c = r.cs[(size_t) it->second];
    if (c.unpinned) return false;
    if (c.h && (!c.h->done.load(std::memory_order_acquire) || c.h->error.load())) return false;
    if (!r.dpin[(size_t) it->second]) r.ppin[(size_t) it->second] = 1;
    if (prompt_lru()) r.cs[(size_t) it->second].tick = ++r.clock;
    ctr('t', key);
    return true;
}

int Engine::Impl::prompt_keep_ahead(int64_t key, int64_t below, bool protect_unpinned) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    if (auto it = r.where.find(key); it != r.where.end()) {
        if (!r.cs[(size_t) it->second].unpinned && !r.dpin[(size_t) it->second]) r.ppin[(size_t) it->second] = 1;
        return -2;
    }
    const int best = ssd_victim(key, below, false, keep_own_pool());
    if (best < 0) return -1;
    RecordIo::Slot& c = r.cs[(size_t) best];
    if (r.cached.empty()) r.cached.assign((size_t) n_xl * hp.n_expert, 0);
    if (c.key >= 0) {
        refund_elastic_kept(r, c, hp.n_expert);
        r.where.erase(c.key);
        r.cached[(size_t) c.key] = 0;
    }
    const int64_t il = key / hp.n_expert, e = key % hp.n_expert;
    c.key = key;
    c.kept_share = 0;
    c.spec = false;
    c.tick = ++r.clock;
    c.strong_tick = ((protect_unpinned && c.unpinned) || strong_prob_pct() == 0) ? ++r.strong_clock : 0;
    if (c.eblock >= 0) r.elastic_touched[(size_t) c.eblock] = 1;
    ctr('g', key);
    c.h = rec_io(il, e, c.p, dsv41::IoClass::Ahead);
    r.where[key] = best;
    r.cached[(size_t) key] = 1;
    if (!c.unpinned) r.ppin[(size_t) best] = 1;
    r.rec_reads.fetch_add(1, std::memory_order_relaxed);
    return best;
}

void Engine::Impl::prompt_keep_release(int64_t il, bool dpin_only) {
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    for (size_t i = 0; i < r.cs.size(); ++i) {
        const RecordIo::Slot& c = r.cs[i];
        if ((!r.ppin[i] && !r.dpin[i]) || c.key < 0 || c.key / hp.n_expert != il) continue;
        if (r.dpin[i] && !r.hold[i]) {   // (§63: a one-window call's read-ahead slot back in its budget)
            r.dpin[i] = 0;
            if (r.deep_n > 0) --r.deep_n;
        }
        if (!lent_key.empty() && lent_key[(size_t) c.key]) continue;   // the refill copies it back into its VRAM slot
        if (!dpin_only) r.ppin[i] = 0;
    }
}

void Engine::Impl::prompt_keep_release_dpin(int64_t l0, int64_t l1) {
    if (!rio) return;
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    for (size_t i = 0; i < r.cs.size(); ++i) {
        if (!r.dpin[i] || r.hold[i]) continue;
        const RecordIo::Slot& c = r.cs[i];
        const int64_t il = c.key >= 0 ? c.key / hp.n_expert : -1;
        if (c.key < 0 || (il >= l0 && il < l1)) {
            r.dpin[i] = 0;
            if (r.deep_n > 0) --r.deep_n;
        }
    }
}

void Engine::Impl::tail_ahead_start(int64_t l0, int64_t l1, bool pin_only, bool tail_opt) {
    tail_ahead_stop();
    std::vector<int64_t> keys;   // the tails' stream (prompt_tails): the layers' experts in no VRAM slot, by layer and id
    for (int64_t il = l0; il < l1 && il < n_xl; ++il) {
        if (!hp.is_moe(il) || !L[(size_t) il].rec_stride || last_ring_only(il)) continue;   // (§59 P1: no MoE there)
        for (int64_t e = 0; e < hp.n_expert; ++e) {
            const int64_t key = il * hp.n_expert + e;
            if (resident[(size_t) key] < 0 && on_ssd(key)) keys.push_back(key);
        }
    }
    {
        std::lock_guard<std::mutex> lk(rio->mu);
        rio->long_now = false;   // the last window's own reads are kept for no later window: their slots go to the tails
        rio->prefer_ge = -1;
        tail_pf_l0 = tail_opt ? l0 : -1;
    }
    tail_pf_stop = false;
    tail_pf_read = 0;
    tail_pf_held = 0;
    tail_pf_slots.clear();
    tail_pf = std::thread([this, keys, pin_only, l0, tail_opt] {
        std::vector<int64_t> want;
        for (const int64_t key : keys) {   // 1. those the cache holds, pinned for the tails before anything evicts them
            if (prompt_keep_pin(key) >= 0) ++tail_pf_held;
            else if (!pin_only) want.push_back(key);
        }
        // When prompt_tails is gated with prompt route bias, skip speculative SSD reads of unrouted tail experts (pin-only).
        for (size_t i = 0; i < want.size() && !tail_pf_stop.load(std::memory_order_acquire);) {   // 2. the others, in order
            if (tail_opt && eg_hold()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            const int ci = prompt_keep_ahead(want[i], tail_opt ? l0 : -1, tail_opt);
            if (ci == -1) {   // no slot free yet: the window releases each layer it has passed
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            if (ci >= 0) {
                ++tail_pf_read;
                std::lock_guard<std::mutex> lk(rio->mu);
                tail_pf_slots.push_back(ci);
            } else {
                ++tail_pf_held;
            }
            ++i;
        }
    });
}

void Engine::Impl::tail_ahead_stop() {
    if (!tail_pf.joinable()) return;
    tail_pf_stop.store(true, std::memory_order_release);
    tail_pf.join();
    {   // the reads still queued: the tails need them now
        std::lock_guard<std::mutex> lk(rio->mu);
        tail_pf_l0 = -1;
        for (const int ci : tail_pf_slots) {
            const RecordIo::Slot& c = rio->cs[(size_t) ci];
            if (c.h && !c.h->done.load(std::memory_order_acquire)) rio->io->promote(c.h);
        }
        tail_pf_slots.clear();
    }
    fprintf(stderr, "strata-x: the tails' records during the last window: %lld read ahead, %lld held from the cache "
                    "(STRATA_DSV41_TAIL_AHEAD)\n", (long long) tail_pf_read.load(), (long long) tail_pf_held.load());
}


bool Engine::Impl::route_bias_init(std::string& err) {
    const char* e = ssd_env("ROUTE_BIAS");
    const char* pm = ssd_env("ROUTE_BIAS_PROMPT_MARGIN");
    if (pm && pm[0] && rio && !(e && std::atof(e) > 0.0))
        fprintf(stderr, "strata-x: STRATA_SSD_ROUTE_BIAS_PROMPT_MARGIN without STRATA_SSD_ROUTE_BIAS - ignored\n");
    if (!rio || !e || std::atof(e) <= 0.0) {
        if (rio && strong_cache_on())
            fprintf(stderr, "strata-x: warning: STRATA_SSD_STRONG_CACHE without STRATA_SSD_ROUTE_BIAS>0 treats every decode hit as strong\n");
        return true;
    }
    route_margin = (float) std::atof(e);
    if (const char* p = ssd_env("ROUTE_BIAS_PROMPT"); p && p[0] == '1') route_bias_prompt = true;
    prompt_margin = prompt_margin_env();
    if (pm && pm[0] && !route_bias_prompt)
        fprintf(stderr, "strata-x: STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN without STRATA_DSV41_ROUTE_BIAS_PROMPT=1 - ignored\n");
    else if (pm && pm[0] && prompt_margin <= 0.0f)
        fprintf(stderr, "strata-x: STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN=%s is not above 0 - ignored\n", pm);
    if (prompt_margin > 0.0f)
        fprintf(stderr, "strata-x: STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN: the prompt's margin %g, the decode's %g\n", prompt_margin,
                route_margin);
    if (strong_cache_on() && hp.arch != Arch::mistral5) {
        const char* rp = ssd_env("ROUTE_PUBLISH");
        if (!rp || rp[0] != '1')
            fprintf(stderr, "strata-x: warning: STRATA_DSV41_STRONG_CACHE without STRATA_DSV41_ROUTE_PUBLISH=1 treats every decode hit as strong\n");
    }
    const size_t n = (size_t) hp.n_layer * hp.n_expert;
    if (cudaHostAlloc((void**) &route_pen, n * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
        return fail(err, "the route bias table");
    float* dp = nullptr;
    if (cudaHostGetDevicePointer((void**) &dp, route_pen, 0) != cudaSuccess || dp != route_pen)
        return fail(err, "the route bias table is not addressable at the same pointer on the GPUs (no UVA)");
    if (const char* pd = ssd_env("PEN_DEVICE"); pd && pd[0] == '1') {   // moex (§33): each stage's copy in VRAM
        route_pen_dev.assign(stages.size(), nullptr);
        for (size_t si = 0; si < stages.size(); ++si) {
            cudaSetDevice(stages[si]->dev);
            if (cudaMalloc((void**) &route_pen_dev[si], n * sizeof(float)) != cudaSuccess)
                return fail(err, "the route bias table's copy on GPU " + std::to_string(stages[si]->dev));
        }
    }
    route_pen_shadow.assign(n, -1.0f);
    route_pen_update();
    if (opt.verbose)
        fprintf(stderr, "strata-x: ROUTE BIAS ON (STRATA_DSV41_ROUTE_BIAS=%g%s): an expert the SSD would read is chosen only when it leads "
                        "the best resident one by more than %g - the output differs from the release's routing\n", route_margin,
                !route_bias_prompt ? ", decode only" : prompt_margin > 0.0f ? ", the prompt path by its own margin" : ", the prompt path too",
                route_margin);
    return true;
}

static bool pen_fast_on(bool v41) {   // STRATA_DSV41_PEN_FAST / STRATA_SSD_PEN_FAST: 0 off, else on; unset: DeepSeek-V4.1's
    static const int env = [] {
        const char* v = ssd_policy::ssd_env("PEN_FAST");
        return v ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return env >= 0 ? env == 1 : v41;
}

void Engine::Impl::route_pen_update() { route_pen_update_range(0, hp.n_layer); }

namespace {
/// moex: route_pen_update_range's per-layer work (the caller holds its locks), so the idle pool can run layer ranges at once
struct PenCtx {
    int64_t NE;
    float* sh_base;
    float* rp_base;
    const Layer* L;
    const int32_t* res_p;
    size_t res_sz;
    const int64_t* ram_p;
    const uint8_t* lend_p;
    size_t lend_sz;
    const uint8_t* cch_p;
    size_t cch_sz;
    float mg;
    int64_t l0, l1, per;   ///< (the parallel run: layers [l0 + i * per, ...) for task i)
    bool fast = false;     ///< PEN_FAST (pen_fast_on)
};
void pen_layer(const PenCtx& cx, int64_t il) {
    const int64_t NE = cx.NE;
    float* const sh_base = cx.sh_base;
    float* const rp_base = cx.rp_base;
    const Layer* const L = cx.L;
    const int32_t* const res_p = cx.res_p;
    const size_t res_sz = cx.res_sz;
    const int64_t* const ram_p = cx.ram_p;
    const uint8_t* const lend_p = cx.lend_p;
    const size_t lend_sz = cx.lend_sz;
    const uint8_t* const cch_p = cx.cch_p;
    const size_t cch_sz = cx.cch_sz;
    const float mg = cx.mg;
    const size_t base = (size_t) il * (size_t) NE;
    float* __restrict__ sh = sh_base + base;
    float* __restrict__ rp = rp_base + base;
    if (!L[(size_t) il].rec_stride) {
        for (int64_t e = 0; e < NE; ++e) {
            if (sh[e] != 0.0f) {
                sh[e] = 0.0f;
                rp[e] = 0.0f;
            }
        }
        return;
    }
    const bool has_res = base + (size_t) NE <= res_sz;
    const bool has_lend = lend_p && base + (size_t) NE <= lend_sz;
    const bool has_cch = cch_p && base + (size_t) NE <= cch_sz;
    // moex (STRATA_DSV41_PEN_FAST, on by default for DeepSeek-V4.1): the layer's held-somewhere mask first (branch-free, vectorizable),
    // then the table's changes - the loop below's values without its per-key branches (what remains of the table's time is
    // memory the swaps' copies keep busy, which STRATA_DSV41_PEN_PAR spreads)
    if (cx.fast && NE <= 512 && has_res && has_cch && (!lend_p || has_lend)) {
        alignas(64) uint8_t keep[512];
        const int32_t* __restrict__ r = res_p + base;
        const uint8_t* __restrict__ c = cch_p + base;
        for (int64_t e = 0; e < NE; ++e) keep[e] = (uint8_t) ((r[e] >= 0) | (c[e] != 0));
        if (ram_p) {
            const int64_t* __restrict__ rm = ram_p + base;
            for (int64_t e = 0; e < NE; ++e) keep[e] |= (uint8_t) (rm[e] >= 0);
        }
        if (lend_p) {
            const uint8_t* __restrict__ ld = lend_p + base;
            for (int64_t e = 0; e < NE; ++e) keep[e] |= (uint8_t) (ld[e] != 0);
        }
        for (int64_t e = 0; e < NE; ++e) {
            const float val = keep[e] ? 0.0f : mg;
            if (sh[e] != val) {
                sh[e] = val;
                rp[e] = val;
            }
        }
        return;
    }
    for (int64_t e = 0; e < NE; ++e) {
        const size_t key = base + (size_t) e;
        const bool in_res = has_res ? (res_p[key] >= 0) : (key < res_sz && res_p[key] >= 0);
        const bool in_ram = ram_p != nullptr && ram_p[key] >= 0;
        const bool in_lend = has_lend ? (lend_p[key] != 0) : (lend_p != nullptr && key < lend_sz && lend_p[key] != 0);
        const bool in_cch = has_cch ? (cch_p[key] != 0) : (cch_p != nullptr && key < cch_sz && cch_p[key] != 0);
        const float val = (in_res || in_ram || in_lend || in_cch) ? 0.0f : mg;
        if (sh[e] != val) {
            sh[e] = val;
            rp[e] = val;
        }
    }
}
void pen_layers_task(void* a, int i) {
    const PenCtx& cx = *static_cast<const PenCtx*>(a);
    const int64_t b = cx.l0 + (int64_t) i * cx.per, e = std::min(cx.l1, b + cx.per);
    for (int64_t il = b; il < e; ++il) pen_layer(cx, il);
}
bool pen_par_on(bool v41) {   // STRATA_DSV41_PEN_PAR / STRATA_SSD_PEN_PAR: 0 off, else on; unset: DeepSeek-V4.1's
    static const int env = [] {
        const char* v = ssd_policy::ssd_env("PEN_PAR");
        return v ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return env >= 0 ? env == 1 : v41;
}
}  // namespace

void Engine::Impl::route_pen_update_range(int64_t l0, int64_t l1) {
    if (!route_pen) return;
    l0 = std::clamp<int64_t>(l0, 0, hp.n_layer);
    l1 = std::clamp<int64_t>(l1, l0, hp.n_layer);
    if (l0 >= l1) return;
    const int64_t NE = hp.n_expert;
    const size_t total = (size_t) hp.n_layer * (size_t) NE;
    if (route_pen_shadow.size() != total) route_pen_shadow.assign(total, -1.0f);
    float* __restrict__ sh_base = route_pen_shadow.data();
    float* __restrict__ rp_base = route_pen;
    if (pen_prompt && !route_bias_prompt) {   // a prompt being read: its tokens route exactly, windows or not
        const size_t k0 = (size_t) l0 * (size_t) NE, k1 = (size_t) l1 * (size_t) NE;
        for (size_t key = k0; key < k1; ++key) {
            if (sh_base[key] != 0.0f) {
                sh_base[key] = 0.0f;
                rp_base[key] = 0.0f;
            }
        }
        return;
    }
    const float mg = (pen_prompt && prompt_margin > 0.0f) ? prompt_margin : route_margin;
    std::unique_lock<std::mutex> lk;
    if (rio) lk = std::unique_lock<std::mutex>(rio->mu);
    std::unique_lock<std::mutex> llk;
    const bool check_lend_lock = pen_prompt || lend_persist_on();
    if (check_lend_lock) llk = std::unique_lock<std::mutex>(lend_mu);
    // With STRATA_DSV41_LEND_PERSIST=1 and route bias on, decode skips penalizing experts held in lend_buf; under memory
    // pressure, when elastic_watchdog reclaims lend_buf, routing for subsequent windows depends on reclaim timing.
    const bool use_lend = check_lend_lock && !lend_reclaiming && (lend_active || lend_persist_on()) && !lend_in_buf.empty();
    const int32_t* const res_p = resident.data();
    const size_t res_sz = resident.size();
    const int64_t* const ram_p = ram_off.empty() ? nullptr : ram_off.data();
    const uint8_t* const lend_p = use_lend ? lend_in_buf.data() : nullptr;
    const size_t lend_sz = use_lend ? lend_in_buf.size() : 0;
    const uint8_t* const cch_p = (rio && !rio->cached.empty()) ? rio->cached.data() : nullptr;
    const size_t cch_sz = (rio && !rio->cached.empty()) ? rio->cached.size() : 0;
    PenCtx cx{NE, sh_base, rp_base, L.data(), res_p, res_sz, ram_p, lend_p, lend_sz, cch_p, cch_sz, mg, l0, l1, 0};
    cx.fast = pen_fast_on(hp.v41);
    // moex (STRATA_DSV41_PEN_PAR, on by default for DeepSeek-V4.1): between windows the CPU pool is idle - its workers take
    // the layers in ranges under the locks held here (the same table: each layer's keys are written by one task). The loop
    // waits on memory the swaps' copies keep busy; the pool's threads share that wait instead of the host thread alone. The
    // pool only while no other user holds it (pool_mu, never waited for: the loop below then, the same table)
    std::unique_lock<std::mutex> plk;
    if (pen_par_on(hp.v41) && upkeep_pool_free && pool && l1 - l0 >= 8) plk = std::unique_lock<std::mutex>(pool_mu, std::try_to_lock);
    if (plk.owns_lock()) {
        constexpr int kTasks = 8;
        cx.per = (l1 - l0 + kTasks - 1) / kTasks;
        pool->run_tasks(pen_layers_task, &cx, (int) ((l1 - l0 + cx.per - 1) / cx.per));
        return;
    }
    for (int64_t il = l0; il < l1; ++il) pen_layer(cx, il);
}

const uint8_t* Engine::Impl::ssd_cached(int64_t key, bool use, bool* unpinned_out, int* hold_slot_out) {
    RecordIo& r = *rio;
    if (hold_slot_out) *hold_slot_out = -1;
    const RecordIo::Slot* cp = nullptr;
    int held = -1;
    dsv41::ExpertIo::Handle wait_h;
    const uint8_t* ptr = nullptr;
    {
        std::unique_lock<std::mutex> lk(r.mu, std::defer_lock);
        if (r.keep_on || prompt_lru() || r.elastic_on) lk.lock();   // PROMPT_KEEP / elastic watchdog: guard the cache map
        const auto it = r.where.find(key);
        if (it == r.where.end()) return nullptr;
        const int sl = it->second;
        cp = &r.cs[(size_t) sl];
        if (cp->unpinned) {
            // Never set long-lived ppin on elastic Tier-2b slots so the watchdog can reclaim them mid-prompt;
            // use short-lived hold[] when the caller will copy from the slot.
            if (hold_slot_out) {
                ++r.hold[(size_t) sl];
                held = sl;
                *hold_slot_out = sl;
            }
        } else if (r.keep_on && !r.dpin[(size_t) sl]) {
            r.ppin[(size_t) sl] = 1;
        }
        if (prompt_lru()) r.cs[(size_t) sl].tick = ++r.clock;
        if (unpinned_out) *unpinned_out = cp->unpinned;
        wait_h = cp->h;
        ptr = cp->p;
        if (use && !r.keep_on) ctr('q', key);   // (STRATA_DSV41_CACHE_TRACE: with PROMPT_KEEP the issuer's lookup is the event)
    }
    if (wait_h) {
        r.io->wait(wait_h);
        if (wait_h->error.load()) {
            if (held >= 0) {
                ssd_release(held);
                *hold_slot_out = -1;
            }
            return nullptr;
        }
    }
    r.rec_cached.fetch_add(1, std::memory_order_relaxed);
    return ptr;
}

bool Engine::Impl::ssd_has_nonblocking(int64_t key, bool require_ready) const {
    if (!rio) return false;
    RecordIo& r = *rio;
    std::lock_guard<std::mutex> lk(r.mu);
    const auto it = r.where.find(key);
    if (it == r.where.end()) return false;
    const RecordIo::Slot& c = r.cs[(size_t) it->second];
    if (c.eblock >= 0 && r.elastic_parked[(size_t) c.eblock]) return false;
    if (require_ready && c.h && !c.h->done.load(std::memory_order_acquire)) return false;
    return true;
}

int64_t Engine::Impl::ahead_target(int64_t il) const {
    int64_t t = il + ahead_d;
    if (hp.arch == Arch::mistral5 && ahead_d == 1 && t < hp.n_layer && !hp.is_moe(t) && hp.m5_ffn(t) == 0)
        ++t;
    return t;
}

bool Engine::Impl::ahead_from(int64_t il) const {
    const int64_t t = ahead_target(il);   // the layer guessed: on this layer's GPU (its router's weights are there)
    return rio && rio->ahead_on && t < hp.n_layer && hp.is_moe(t) && ldev[(size_t) t] == ldev[(size_t) il] && L[(size_t) t].rec_stride > 0;
}

void Engine::Impl::ssd_ahead(int64_t il, const int32_t* ids, int n) {
    if (!rio || !rio->ahead_on || il >= hp.n_layer) return;
    const int64_t E = hp.E_of(il);
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= E) continue;
        const int64_t key = il * E + e;
        if ((!resident.empty() && resident[(size_t) key] >= 0) || !on_ssd(key)) continue;   // in VRAM or RAM already
        if (ssd_slot(key, false) < 0) return;   // the cache is busy: the rest are left to the demand
    }
}

bool Engine::Impl::save_cache_keys(const std::string& path, std::string& err) {
    if (!rio) return true;
    std::vector<std::pair<uint64_t, int64_t>> v;   // (tick, key): the records read for a use (not an unused read-ahead)
    {
        std::lock_guard<std::mutex> lk(rio->mu);
        for (const auto& c : rio->cs)
            if (c.key >= 0 && !c.spec) v.push_back({c.tick, c.key});
    }
    std::sort(v.begin(), v.end());
    FILE* f = fopen((path + ".tmp").c_str(), "w");
    if (!f) return fail(err, "cannot write " + path);
    fprintf(f, "# strata-x SSD cache: %zu records, least recently used first (layer expert)\n", v.size());
    for (const auto& [tick, key] : v) fprintf(f, "%lld %lld\n", (long long) (key / hp.n_expert), (long long) (key % hp.n_expert));
    const bool ok = fclose(f) == 0;
    if (!ok || std::rename((path + ".tmp").c_str(), path.c_str()) != 0) return fail(err, "cannot write " + path);
    return true;
}

int64_t Engine::Impl::refill_cache(const std::string& path) {
    if (!rio) return 0;
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return 0;
    int64_t n = 0;
    char line[96];
    while (fgets(line, sizeof line, f)) {
        long long il = -1, e = -1;
        if (line[0] == '#' || sscanf(line, "%lld %lld", &il, &e) != 2) continue;
        if (il < hp.n_dense || il >= n_xl || e < 0 || e >= hp.n_expert) continue;
        const int64_t key = il * hp.n_expert + e;
        if ((!resident.empty() && resident[(size_t) key] >= 0) || !on_ssd(key)) continue;   // in VRAM or RAM already
        if (ssd_slot(key, false) < 0) break;   // (in order: the last ones read become the most recent)
        ++n;
    }
    fclose(f);
    return n;
}

void Engine::Impl::trace_route(int64_t il, int T, int k, const int32_t* ids) {
    static FILE* f = [] {
        const char* p = std::getenv("STRATA_ROUTE_TRACE");
        return p && *p ? fopen(p, "wb") : nullptr;
    }();
    if (!f) return;
    static std::mutex mu;   // the stages' threads
    std::lock_guard<std::mutex> g(mu);
    const int32_t h[3] = {(int32_t) il, T, k};
    fwrite(h, sizeof h, 1, f);
    fwrite(ids, sizeof(int32_t), (size_t) T * k, f);
}

void Engine::Impl::lead_trace(int64_t il, int T, int k, const int32_t* ids, const float* router_d, const DT& bias, cudaStream_t s,
                              int stage) {
    static const bool want = [this] {
        const char* p = ssd_env("LEAD_TRACE");
        const char* q = ssd_env("LEAD_SEQ");
        const bool on = p && *p;
        if (on && !rio) fprintf(stderr, "strata-x: STRATA_SSD_LEAD_TRACE requires the SSD tier: nothing written for this model\n");
        if (!on && q && *q) fprintf(stderr, "strata-x: STRATA_SSD_LEAD_SEQ needs STRATA_SSD_LEAD_TRACE beside it: nothing written\n");
        return on;
    }();
    if (!want || !rio) return;
    struct Acc {
        std::string path;
        int64_t L = 0, E = 0, calls = 0;
        uint64_t neg = 0, all = 0;   // leads below -1e-3, of all: none when the trace matches the router's choice (a last bit aside)
        std::mutex mu;
        std::vector<uint64_t> n, n03, n1, c, c03, c1;   // routings; and chunks with one (any, lead > 0.3, lead > 1)
        std::vector<double> w;
        std::vector<std::vector<float>> b;   // [layer]: the bias (exp_probs_b), copied once
        FILE* seq = nullptr;                 // STRATA_DSV41_LEAD_SEQ
        void write() const {   // (the whole table again, through a temporary file: a run cut short keeps the last one)
            if (path.empty() || n.empty()) return;
            FILE* f = std::fopen((path + ".tmp").c_str(), "w");
            if (!f) {
                static bool said = false;
                if (!said) fprintf(stderr, "strata-x: STRATA_DSV41_LEAD_TRACE: cannot write the file it names\n");
                said = true;
                return;
            }
            std::fprintf(f, "# layer expert chosen lead>0.3 lead>1 weight chunks chunks_lead>0.3 chunks_lead>1 (%llu of %llu leads "
                            "below -0.001)\n", (unsigned long long) neg, (unsigned long long) all);
            for (int64_t i = 0; i < L * E; ++i)
                if (n[(size_t) i])
                    std::fprintf(f, "%lld %lld %llu %llu %llu %.4f %llu %llu %llu\n", (long long) (i / E), (long long) (i % E),
                                 (unsigned long long) n[(size_t) i], (unsigned long long) n03[(size_t) i], (unsigned long long) n1[(size_t) i],
                                 w[(size_t) i], (unsigned long long) c[(size_t) i], (unsigned long long) c03[(size_t) i],
                                 (unsigned long long) c1[(size_t) i]);
            if (std::fclose(f) == 0) std::rename((path + ".tmp").c_str(), path.c_str());
        }
    };
    // never destroyed - a stage thread may still call in while the process exits - and written at exit under its lock
    static Acc& acc = *[] {
        static Acc* a = new Acc;
        std::atexit([] {
            std::lock_guard<std::mutex> g(a->mu);
            a->write();
        });
        return a;
    }();
    static std::once_flag once;
    std::call_once(once, [this] {
        if (const char* p = ssd_env("LEAD_TRACE"); p && *p) acc.path = p;
        if (!acc.path.empty() && route_bias_prompt) {   // (the lead is against the routing's own choice, which the bias moves)
            fprintf(stderr, "strata-x: STRATA_DSV41_LEAD_TRACE is off: the prompt bias is on (STRATA_DSV41_ROUTE_BIAS_PROMPT) - "
                            "take the trace without it\n");
            acc.path.clear();
        }
        if (const char* p = ssd_env("LEAD_SEQ"); p && *p && !acc.path.empty())
            if (!(acc.seq = std::fopen(p, "wb"))) fprintf(stderr, "strata-x: STRATA_DSV41_LEAD_SEQ: cannot write the file it names\n");
    });
    if (acc.path.empty() || !rio || T <= 0 || k <= 0 || il < hp.n_hash || il >= hp.n_layer) return;   // (hash layers: no top-k)
    const int64_t E = hp.n_expert;
    std::vector<float> lg((size_t) T * E);
    if (cudaMemcpyAsync(lg.data(), router_d, lg.size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {   // (the error left for the engine's own checks: it may be earlier work's)
        fprintf(stderr, "strata-x: STRATA_DSV41_LEAD_TRACE: layer %lld's logits could not be read (%s); this call left out\n",
                (long long) il, cudaGetErrorString(cudaPeekAtLastError()));
        return;
    }
    std::vector<float> bv;
    {
        std::lock_guard<std::mutex> g(acc.mu);
        if (acc.n.empty()) {
            acc.L = hp.n_layer;
            acc.E = E;
            acc.n.assign((size_t) (acc.L * E), 0);
            acc.n03 = acc.n1 = acc.c = acc.c03 = acc.c1 = acc.n;
            acc.w.assign((size_t) (acc.L * E), 0.0);
            acc.b.assign((size_t) acc.L, {});
        }
        bv = acc.b[(size_t) il];
    }
    if (bv.empty()) {   // (the layer's bias, copied once - outside the lock; the same bytes whichever thread stores it)
        bv.assign((size_t) E, 0.0f);
        if (bias && (cudaMemcpyAsync(bv.data(), bias.f(), (size_t) E * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                     cudaStreamSynchronize(s) != cudaSuccess)) {
            fprintf(stderr, "strata-x: STRATA_DSV41_LEAD_TRACE: layer %lld's bias could not be read (%s); this call left out\n",
                    (long long) il, cudaGetErrorString(cudaPeekAtLastError()));   // (left for the engine's checks, as above)
            return;   // (not stored: the next call tries again)
        }
        std::lock_guard<std::mutex> g(acc.mu);
        acc.b[(size_t) il] = bv;
    }
    // this call's counts, outside the lock (the stages' threads call it together)
    std::vector<uint32_t> n((size_t) E, 0), n03((size_t) E, 0), n1((size_t) E, 0);
    std::vector<double> w((size_t) E, 0.0);
    std::vector<float> sw((size_t) E), pv((size_t) E);
    std::vector<uint8_t> chosen((size_t) E, 0), seen((size_t) E, 0);   // (seen: bit 0 any, 1 lead > 0.3, 2 lead > 1)
    uint64_t neg = 0, all = 0;
    for (int t = 0; t < T; ++t) {
        const float* x = lg.data() + (size_t) t * E;
        const int32_t* id = ids + (size_t) t * k;
        for (int64_t e = 0; e < E; ++e) {
            const float v = hp.v41 ? std::sqrt(x[e] > 20.0f ? x[e] : log1pf(expf(x[e]))) : (1.0f / (1.0f + expf(-x[e])));
            pv[(size_t) e] = std::isnan(v) ? -FLT_MAX : v;
            // (a router whose bias is on the logit ranks by that sum - Mistral 5 Flash, m5_strong_mark; its weights stay the sigmoid's)
            sw[(size_t) e] = (hp.m5_bias_on_logits && !std::isnan(x[e]) ? x[e] : pv[(size_t) e]) + bv[(size_t) e];
        }
        float wsum = 0.0f;
        for (int j = 0; j < k; ++j)
            if (id[j] >= 0 && id[j] < E) {
                chosen[(size_t) id[j]] = 1;
                wsum += pv[(size_t) id[j]];
            }
        // the best score among the experts not chosen: the margin a chosen one holds over the first left out
        float out_best = -INFINITY;
        for (int64_t e = 0; e < E; ++e)
            if (!chosen[(size_t) e]) out_best = std::max(out_best, sw[(size_t) e]);
        for (int j = 0; j < k; ++j) {
            const int32_t e = id[j];
            if (e < 0 || e >= E || !chosen[(size_t) e]) continue;   // (an id listed twice counts once)
            chosen[(size_t) e] = 0;
            const float lead = sw[(size_t) e] - out_best;
            ++all;
            neg += lead < -1e-3f;
            ++n[(size_t) e];
            n03[(size_t) e] += lead > 0.3f;
            n1[(size_t) e] += lead > 1.0f;
            w[(size_t) e] += wsum > 0.0f ? pv[(size_t) e] / wsum : 0.0f;
            seen[(size_t) e] |= (uint8_t) (1 | (lead > 0.3f ? 2 : 0) | (lead > 1.0f ? 4 : 0));
        }
    }
    std::lock_guard<std::mutex> g(acc.mu);
    acc.neg += neg;
    acc.all += all;
    for (int64_t e = 0; e < E; ++e) {
        const size_t key = (size_t) (il * E + e);
        acc.n[key] += n[(size_t) e];
        acc.n03[key] += n03[(size_t) e];
        acc.n1[key] += n1[(size_t) e];
        acc.w[key] += w[(size_t) e];
        acc.c[key] += (seen[(size_t) e] & 1) != 0;
        acc.c03[key] += (seen[(size_t) e] & 2) != 0;
        acc.c1[key] += (seen[(size_t) e] & 4) != 0;
    }
    // STRATA_DSV41_LEAD_SEQ=path, beside LEAD_TRACE: each call's record - int32 layer | stage << 16, T, n, then n int32 of
    // expert | flags << 16 (bit 0 chosen, 1 a lead > 0.3, 2 a lead > 1) - for replaying cache rules offline; a record is
    // written whole under acc.mu, and a call of several chunks runs its stages on different chunks at once, so a reader
    // splits each stage's records into chunks (its layers come in order) and pairs the stages' chunks in turn
    if (acc.seq) {
        std::vector<int32_t> rec;
        rec.reserve((size_t) E + 3);
        rec.push_back((int32_t) il | (int32_t) (stage << 16));
        rec.push_back(T);
        rec.push_back(0);
        for (int64_t e = 0; e < E; ++e)
            if (seen[(size_t) e]) rec.push_back((int32_t) e | ((int32_t) seen[(size_t) e] << 16));
        rec[2] = (int32_t) rec.size() - 3;
        std::fwrite(rec.data(), sizeof(int32_t), rec.size(), acc.seq);
        std::fflush(acc.seq);
    }
    if (++acc.calls % 512 == 0) acc.write();   // (about every 13 chunks of V4.1's 40 layers)
}

bool Engine::Impl::run_cpu_jobs(int64_t il, std::vector<kc::ExpertJobMulti>& jobs, const std::vector<int64_t>& keys, std::string& err,
                                const std::vector<int32_t>* ahead, int64_t ahead_layer, const std::vector<uint8_t>* strong,
                                const std::function<void()>& prep_act,
                                const std::function<const std::vector<int32_t>*(bool)>& fetch_ahead) {
    const kc::NativeFmt& f = L[(size_t) il].fmt;
    struct LendReadGuard {
        Engine::Impl* m = nullptr;
        void release() {
            if (!m) return;
            Engine::Impl* p = m;
            m = nullptr;
            std::lock_guard<std::mutex> lk(p->lend_mu);
            if (p->lend_readers > 0 && --p->lend_readers == 0) p->lend_cv.notify_all();   // (a reclaim or the next prompt waits)
        }
        ~LendReadGuard() { release(); }
    } lend_guard;
    std::vector<kc::ExpertJobMulti> ram, ssd;
    std::vector<int64_t> ssd_k;
    std::vector<uint8_t> ssd_s;
    if (lend_persist_on() && lend_nonempty.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(lend_mu);
        if (!lend_reclaiming && !lend_where.empty()) {
            bool used_lend = false;
            for (size_t i = 0; i < jobs.size(); ++i) {
                if (on_ssd(keys[i])) {
                    if (auto it = lend_where.find(keys[i]); it != lend_where.end()) {
                        kc::ExpertJobMulti jb = jobs[i];
                        jb.blob = it->second;
                        jb.up = jb.down = nullptr;
                        ram.push_back(jb);
                        used_lend = true;
                        continue;
                    }
                    ssd.push_back(jobs[i]);
                    ssd_k.push_back(keys[i]);
                    if (strong) ssd_s.push_back((*strong)[i]);
                } else {
                    ram.push_back(jobs[i]);
                }
            }
            if (used_lend) {
                ++lend_readers;
                lend_guard.m = this;
            }
        }
    }
    if (ram.empty() && ssd.empty()) {
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (on_ssd(keys[i])) {
                ssd.push_back(jobs[i]);
                ssd_k.push_back(keys[i]);
                if (strong) ssd_s.push_back((*strong)[i]);
            } else {
                ram.push_back(jobs[i]);
            }
        }
    }
    const bool pipe = pipe_active;
    // whoever runs the pool holds pool_mu, the decode too: bounce_copy_par and route_pen_update_range only try the lock, from
    // other threads, and may run the pool once they have it
    auto run_pool = [&](kc::ExpertJobMulti* jdata, int jn) {
        std::lock_guard<std::mutex> lk(pool_mu);
        pool->run_split_multi_native(f, jdata, jn);
    };
    auto run_gu = [&](std::vector<kc::ExpertJobMulti>& j, const std::vector<int>& sl) {
        std::lock_guard<std::mutex> lk(pool_mu);
        pool->run_split_multi_native_gu(f, j.data(), (int) j.size(), sl.data());
    };
    auto run_dn = [&](std::vector<kc::ExpertJobMulti>& j, const std::vector<int>& sl) {
        std::lock_guard<std::mutex> lk(pool_mu);
        pool->run_split_multi_native_dn(f, j.data(), (int) j.size(), sl.data());
    };
    if (pipe) {
        std::lock_guard<std::mutex> lk(pipe_cpu_mu);
        ssd_st.cpu_ram += (int64_t) ram.size();
        ssd_st.cpu_ssd += (int64_t) ssd.size();
    } else {
        ssd_st.cpu_ram += (int64_t) ram.size();
        ssd_st.cpu_ssd += (int64_t) ssd.size();
    }
    bool act_prepped = false;
    struct SharedPackGuard {
        bool active = false;
        ~SharedPackGuard() { if (active) kc::native_shared_pack_clear(); }
    } shared_pack_guard;
    auto ensure_act = [&]() {
        if (!act_prepped) {
            act_prepped = true;
            if (prep_act) prep_act();
            if (!pipe) {
                const void* uniq[kc::MAXT];
                int nuniq = 0;
                for (size_t i = 0; i < jobs.size() && nuniq < kc::MAXT; ++i) {
                    for (int t = 0; t < jobs[i].nt && nuniq < kc::MAXT; ++t) {
                        const void* p = jobs[i].nact[t];
                        if (!p) continue;
                        bool dup = false;
                        for (int u = 0; u < nuniq; ++u)
                            if (uniq[u] == p) { dup = true; break; }
                        if (!dup) uniq[nuniq++] = p;
                    }
                }
                if (nuniq > 0) {
                    kc::native_shared_pack_set(f, uniq, nuniq);
                    shared_pack_guard.active = true;
                }
            }
        }
    };
    bool ahead_sent = false;
    auto send_ahead = [&](bool blocking) {
        if (ahead_sent) return;
        const std::vector<int32_t>* ap = ahead;
        if (!ap && fetch_ahead) ap = fetch_ahead(blocking);
        if (ap) {
            ahead_sent = true;
            if (!ap->empty()) ssd_ahead(ahead_layer, ap->data(), (int) ap->size());
        } else if (blocking) {
            ahead_sent = true;
        }
    };
    if (ssd.empty()) {
        ensure_act();
        if (hp.arch != Arch::mistral5) send_ahead(true);   // nothing to wait for here: the guesses at once
        if (!ram.empty()) run_pool(ram.data(), (int) ram.size());
        if (hp.arch == Arch::mistral5) send_ahead(false);  // Shortcut MoE: non-blocking poll; decode.cpp finishes before doorbell release
        return true;
    }
    RecordIo& r = *rio;
    bool ram_done = false;
    for (size_t b0 = 0; b0 < ssd.size();) {   // as many as the cache takes at once (usually all of them)
        if (!pipe) {
            std::lock_guard<std::mutex> lk(r.mu);
            ++r.epoch;   // this batch's pins (applied inside ssd_slot under r.mu)
        }
        struct EpochRelease {
            RecordIo& r;
            bool use_epoch;
            ~EpochRelease() {
                if (!use_epoch || !r.elastic_on) return;
                std::lock_guard<std::mutex> lk(r.mu);
                ++r.epoch;   // release batch pins as soon as the pool finishes so elastic Tier-2b stays reclaimable
            }
        } epoch_rel{r, !pipe};
        std::vector<int> slot;
        struct HoldRelease {
            RecordIo& r;
            const std::vector<int>& slots;
            bool active;
            ~HoldRelease() {
                if (!active || slots.empty()) return;
                std::lock_guard<std::mutex> lk(r.mu);
                for (int sl : slots)
                    if (sl >= 0 && r.hold[(size_t) sl] > 0) --r.hold[(size_t) sl];
            }
        } hold_rel{r, slot, pipe};
        for (size_t i = b0; i < ssd.size(); ++i) {
            const bool is_strong = !strong || ssd_s[i] != 0;
            const int sl = ssd_slot(ssd_k[i], true, is_strong, pipe);
            if (sl < 0) break;
            slot.push_back(sl);
        }
        if (slot.empty()) return fail(err, "the SSD cache has no free slot (every one pinned or being read)");
        // Demand O_DIRECT reads are now in flight: overlap activation quantization behind NVMe DMA startup.
        ensure_act();
        if (b0 == 0 && hp.arch != Arch::mistral5) send_ahead(true);   // queued behind this layer's demand
        // Dispatch CPU jobs whose records are already in RAM or SSD cache while missing records are read from disk;
        // each job writes disjoint rows and the pool splits by rows, so execution order does not affect results.
        std::vector<kc::ExpertJobMulti> now, rest;
        if (!ram_done) now = ram;
        ram_done = true;
        std::vector<size_t> later;
        auto take = [&](size_t i, std::vector<kc::ExpertJobMulti>& to) -> bool {
            RecordIo::Slot& c = r.cs[(size_t) slot[i]];
            if (c.h && c.h->error.load() && c.key >= 0) {   // moex (DSV41_BACKLOG #61): read once more into the same slot, as the
                const int64_t kl = c.key / hp.n_expert, ke = c.key % hp.n_expert;   // prompt stream does (#47); the second
                auto h2 = rec_io(kl, ke, c.p, dsv41::IoClass::Demand);              // failure ends the request as before
                r.io->wait(h2);
                r.rec_reads.fetch_add(1, std::memory_order_relaxed);
                if (!h2->error.load()) c.h = h2;
            }
            if (c.h && c.h->error.load()) {   // a failed read leaves the cache
                prompt_keep_drop(slot[i]);   // (moex: under the cache's lock, as every other path changes the map)
                return fail(err, "an O_DIRECT read of layer " + std::to_string(il) + "'s records failed");
            }
            kc::ExpertJobMulti& jb = ssd[b0 + i];
            jb.blob = c.p;   // the whole record: the pool's one-blob form
            jb.up = jb.down = nullptr;
            to.push_back(jb);
            return true;
        };
        for (size_t i = 0; i < slot.size(); ++i) {
            const RecordIo::Slot& c = r.cs[(size_t) slot[i]];
            if (!c.h || (c.h->done.load(std::memory_order_acquire) && !c.h->error.load(std::memory_order_acquire))) {
                if (!take(i, now)) return false;
            } else {
                later.push_back(i);
            }
        }
        if (!now.empty()) run_pool(now.data(), (int) now.size());   // meanwhile
        // Mistral 5: after the RAM and cached experts' jobs, a look for the next layers' reads that does not wait
        if (b0 == 0 && hp.arch == Arch::mistral5) send_ahead(false);
        lend_guard.release();   // ram (lend_buf) jobs are done: release reader count before any SSD waits or error retries
        static const bool wait_any_on = ssd_env_flag("WAIT_ANY", false);
        double wait_ms = 0.0;
        if (split_io_on() && !pipe && !f.non_gated && !later.empty() && later.size() <= (size_t) kc::ExpertPool::kMaxSplitMulti) {
            // Opt-in STRATA_SSD_SPLIT_IO=1: a record's first phase (gate, up, the gated product and its quantization) as soon as
            // its gate and up rows have been read, its down rows once they are too - the same rows from the same kernels as in
            // one call (native_pool_test compares the two bit for bit)
            const size_t nl = later.size();
            std::vector<uint8_t> p1_ran(nl, 0), dn_done(nl, 0);
            size_t rem_cnt = nl;
            std::vector<dsv41::ExpertIo::Handle> hs;
            std::vector<uint8_t> p1_flags;
            std::vector<kc::ExpertJobMulti> gu_jobs, dn_jobs, full_jobs;
            std::vector<int> gu_slots, dn_slots, full_slots;
            hs.reserve(nl);
            p1_flags.reserve(nl);
            gu_jobs.reserve(nl);
            dn_jobs.reserve(nl);
            full_jobs.reserve(nl);
            gu_slots.reserve(nl);
            dn_slots.reserve(nl);
            full_slots.reserve(nl);
            while (rem_cnt > 0) {
                hs.clear();
                p1_flags.clear();
                for (size_t k = 0; k < nl; ++k) {
                    if (dn_done[k]) continue;
                    hs.push_back(r.cs[(size_t) slot[later[k]]].h);
                    p1_flags.push_back(p1_ran[k]);
                }
                const auto tw = clk::now();
                r.io->wait_any_ready(hs.data(), p1_flags.data(), hs.size());
                wait_ms += ms_since(tw);
                gu_jobs.clear(); gu_slots.clear();
                dn_jobs.clear(); dn_slots.clear();
                full_jobs.clear(); full_slots.clear();
                size_t p1_pending_cnt = 0;
                for (size_t k = 0; k < nl; ++k) {
                    if (dn_done[k]) continue;
                    const size_t i = later[k];
                    const RecordIo::Slot& c = r.cs[(size_t) slot[i]];
                    const bool is_done = !c.h || c.h->done.load(std::memory_order_acquire);
                    if (is_done) {
                        const bool had_err = c.h && c.h->error.load(std::memory_order_acquire) != 0;
                        if (p1_ran[k] && !had_err) {
                            kc::ExpertJobMulti& jb = ssd[b0 + i];
                            jb.blob = c.p;
                            jb.up = jb.down = nullptr;
                            dn_jobs.push_back(jb);
                            dn_slots.push_back((int) k);
                        } else {
                            if (!take(i, full_jobs)) return false;
                            full_slots.push_back((int) k);
                        }
                        dn_done[k] = 1;
                        --rem_cnt;
                    } else if (!p1_ran[k] && c.h->p1_done.load(std::memory_order_acquire) &&
                               c.h->error.load(std::memory_order_acquire) == 0) {
                        kc::ExpertJobMulti& jb = ssd[b0 + i];
                        jb.blob = c.p;
                        jb.up = jb.down = nullptr;
                        gu_jobs.push_back(jb);
                        gu_slots.push_back((int) k);
                        p1_ran[k] = 1;
                        ++p1_pending_cnt;
                    } else if (p1_ran[k]) {
                        ++p1_pending_cnt;
                    }
                }
                if (!dn_jobs.empty()) run_dn(dn_jobs, dn_slots);
                if (!full_jobs.empty()) {
                    if (p1_pending_cnt > 0) {
                        run_gu(full_jobs, full_slots);
                        run_dn(full_jobs, full_slots);
                    } else {
                        run_pool(full_jobs.data(), (int) full_jobs.size());
                    }
                }
                if (!gu_jobs.empty()) run_gu(gu_jobs, gu_slots);
            }
        } else if (!wait_any_on || later.size() <= 1) {
            const auto tw = clk::now();
            for (size_t i : later) {
                r.io->wait(r.cs[(size_t) slot[i]].h);
                if (!take(i, rest)) return false;
            }
            wait_ms += ms_since(tw);
            if (!rest.empty()) run_pool(rest.data(), (int) rest.size());
            if (b0 == 0 && hp.arch == Arch::mistral5) send_ahead(false);
        } else {
            // Overlap AVX-512 MoE execution of completed reads with remaining in-flight NVMe reads.
            // Each job writes disjoint output rows, so arrival-order dispatch is 100% bit-exact.
            std::vector<dsv41::ExpertIo::Handle> hs;
            std::vector<size_t> rem = later, still;
            hs.reserve(rem.size());
            still.reserve(rem.size());
            while (!rem.empty()) {
                hs.clear();
                for (size_t i : rem) hs.push_back(r.cs[(size_t) slot[i]].h);
                const auto tw = clk::now();
                r.io->wait_any(hs.data(), hs.size());
                wait_ms += ms_since(tw);
                rest.clear();
                still.clear();
                for (size_t i : rem) {
                    const RecordIo::Slot& c = r.cs[(size_t) slot[i]];
                    if (!c.h || c.h->done.load(std::memory_order_acquire)) {
                        if (!take(i, rest)) return false;
                    } else {
                        still.push_back(i);
                    }
                }
                if (!rest.empty()) run_pool(rest.data(), (int) rest.size());
                if (b0 == 0 && hp.arch == Arch::mistral5) send_ahead(false);
                rem.swap(still);
            }
        }
        if (pipe) {
            std::lock_guard<std::mutex> lk(pipe_cpu_mu);
            ssd_st.ms_ssd_wait += wait_ms;
        } else {
            ssd_st.ms_ssd_wait += wait_ms;
        }
        b0 += slot.size();
    }
    return true;
}


}  // namespace strata::x
