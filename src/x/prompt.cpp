// src/x/prompt.cpp - STRATA'S PROMPT PATH, for GLM-5.3-Flash (src/prefill/prefill.cpp; the audit is
// moex/docs/STRATA_QWEN_DESIGN.md section 4).  What carries over, decision by decision:
//
//   * THE CHUNK: Strata's --prefill auto - the largest chunk up to 8192 tokens (a 256 grid) whose buffers and ring
//     fit in the expert slots the stage can LEND (at most 90% of them, at least 128 kept), and a request lends only
//     what min(chunk, its segment) needs.  The slots go back, refilled with queued copies and one sync, afterwards.
//   * THE STREAM: every non-resident expert of every MoE layer of the stage, in (layer, id) order, through a ring of
//     Strata's byte budget (384 Q2_0 blobs = 506 MiB, here as GLM blobs), issued by ITS OWN HOST THREAD whatever the
//     routing, so the copy engine keeps working through the attention halves; slot k % ring is reused once the entry
//     `ring` before it is gathered (its `used` event), the consumer gives entries back a whole MMQ group at a time.
//   * THE MoE: per layer one sync for the routing, a counting sort by expert (token order kept), the activations
//     quantized once in that order, then ONE id-order walk over the routed experts - resident ones from their slots,
//     streamed ones from the ring, skipped stream entries only give their slot back - in MMQ groups of 16 gathered
//     in one launch: gate+up product, SwiGLU (GLM's clamp), q8_1, down product; the combine through the row map.
//   * THE STAGES: a layer split's stages are pipelined over the chunks - a stage hands its residual rows to the next
//     through a pinned double buffer and runs the next stage's chunk on another thread while it reads the next chunk.
//   * THE LAST TOKEN goes through the first decode window (no head here); the NextN block's caches are filled here.
//
// GLM's own: the mixers (KDA / DSA) and the dense FFN run in sub-batches (EngineOptions::prefill_sub) inside the chunk
// - their per-token buffers are ~10x Qwen's (a 64 x 512 absorbed query per token) - only the MoE needs the chunk.
#include "engine_impl.hpp"
#include "strata/x/dsv41_kernels.hpp"
#include "strata/x/mistral5_kernels.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <thread>

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace strata::x {

namespace {
constexpr uint64_t kQ2_0Blob = 1382400ull;   ///< the blob Strata's ring budget was measured with
constexpr int kRingCap = 512;               ///< Strata's ring_cap() without the fused Q2_0 kernels
constexpr size_t kMmqTail = 4096;            ///< the zeroed tail after a group's last expert (MMQ reads past it)
/// moex: the SwiGLU over the gate halves and the down rows over gu (Stage::lend); STRATA_X_MOE_ALIAS=0 = the separate
/// rows x nf and rows x n buffers, for an A/B (the same arithmetic: outputs must be bit-identical with a frozen tier)
bool moe_alias() {
    static const bool on = !(std::getenv("STRATA_X_MOE_ALIAS") && std::getenv("STRATA_X_MOE_ALIAS")[0] == '0');
    return on;
}

/// gu's row stride (floats).  moex (DSV41_PLAN §33), opt-in STRATA_DSV41_DM_ALIAS=1: the down rows over gu also where a down
/// row is longer than a gate+up row (n > 2 nf: DeepSeek-V4.1's 5120 against 2 x 2304) - gu's rows n floats apart, so row r's
/// down output lies in gu's row r, consumed (its group's SwiGLU quantized) before its group's down product writes there and
/// past every earlier group's: R x 2 nf floats less a chunk (1.04 GB at 9,439 rows), the same arithmetic at other addresses
int64_t gu_ld(const Hparams& hp) {
    if (hp.arch == Arch::mistral5) return std::max<int64_t>(hp.n_ff_exp, hp.ex());
    static const bool wide = ssd_policy::ssd_env("DM_ALIAS") && ssd_policy::ssd_env("DM_ALIAS")[0] == '1';
    const int64_t g = 2 * hp.n_ff_exp;
    return wide && moe_alias() ? std::max<int64_t>(g, hp.n_embd) : g;
}

/// Matches ggml-cuda mmq_get_q8_1_ds_layout: 0 = D4, 1 = DS4, 2 = D2S6.
int mmq_q8_layout(int t) {
    switch (t) {
        case 2: case 3: case 7: case 12: case 13: case 19: return 1;   // Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, IQ1_S -> DS4
        case 10: return 2;                                              // Q2_K -> D2S6
        default: return 0;                                              // IQ1_M, IQ2_*, IQ3_*, IQ4_*, Q5_0, Q6_K, Q3_K, Q8_0, Q2_0, MXFP4, NVFP4 -> D4
    }
}

/// moex (DSV41_BACKLOG #81): the prompt heartbeat's drive - the stat file of the disk holding `dir` (/sys/dev/block/M:m/stat,
/// the whole disk's for a partition: serve.cpp's statistics read the same) and its counters
std::string hb_disk_path(const std::string& dir) { return dsv41::DriveGuard::disk_stat(dir); }
struct HbDisk {
    bool ok = false;
    unsigned long long rd_ios = 0, rd_sec = 0, rd_ms = 0, in_flight = 0, io_ms = 0;
};
HbDisk hb_disk(const std::string& path) {
    HbDisk d;
    if (FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "r")) {
        unsigned long long v[10] = {};
        d.ok = std::fscanf(f, "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6],
                           &v[7], &v[8], &v[9]) == 10;
        std::fclose(f);
        d.rd_ios = v[0], d.rd_sec = v[2], d.rd_ms = v[3], d.io_ms = v[9];
    }
    // the requests in flight from the disk's inflight file: the stat file's own field read 0 throughout on this box's kernel
    // (7.0, 2026-10-22: 0 in 871 samples while the inflight file counted 1-2 reads)
    const std::string ip = path.size() > 4 ? path.substr(0, path.size() - 4) + "inflight" : "";
    if (FILE* f = ip.empty() ? nullptr : std::fopen(ip.c_str(), "r")) {
        unsigned long long rd = 0, wr = 0;
        if (std::fscanf(f, "%llu %llu", &rd, &wr) == 2) d.in_flight = rd + wr;
        std::fclose(f);
    }
    return d;
}

/// moex (DSV41_PLAN §18): the bytes this process has read from storage (/proc/self/io read_bytes: O_DIRECT reads and the
/// page cache's misses), or -1
int64_t io_read_bytes() {
    int64_t v = -1;
    if (FILE* f = std::fopen("/proc/self/io", "r")) {
        char key[64];
        long long x = 0;
        while (std::fscanf(f, "%63s %lld", key, &x) == 2)
            if (std::strcmp(key, "read_bytes:") == 0) v = x;
        std::fclose(f);
    }
    return v;
}

struct Lay {
    uint8_t* base;
    size_t off = 0;
    template <typename T>
    T* take(size_t n) {
        off = (off + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += std::max<size_t>(n, 1) * sizeof(T);
        return p;
    }
};

bool tail_lend_lm_on() {
    static const bool v = ssd_policy::ssd_env_flag("TAIL_LEND_LM", false);
    return v;
}
}  // namespace

/// A chunk's stream: the entries, where each layer's start, the issuer thread's and the consumer's positions.
struct Stream {
    struct Entry {
        int32_t l, e;
    };
    std::vector<Entry> seq;
    std::vector<size_t> start;   ///< [il]: the first entry of layer il (start[il + 1]: its end)
    std::atomic<size_t> issued{0}, consumed{0};
    std::atomic<bool> stop{false};
    std::atomic<int> issued_waiters{0};
    std::mutex issued_mu;
    std::condition_variable issued_cv;
    void set_issued(size_t n) {
        issued.store(n, std::memory_order_seq_cst);
        if (issued_waiters.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(issued_mu);
            issued_cv.notify_all();
        }
    }
    void wait_issued(size_t want, bool check_stop = false) {
        auto ready = [&] {
            return issued.load(std::memory_order_acquire) >= want || (check_stop && stop.load(std::memory_order_acquire));
        };
        if (ready()) return;
        for (int spin = 0; spin < 64; ++spin) {
            if (ready()) return;
            std::this_thread::yield();
        }
        issued_waiters.fetch_add(1, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lk(issued_mu);
        issued_cv.wait(lk, ready);
        issued_waiters.fetch_sub(1, std::memory_order_seq_cst);
    }
    std::thread issuer;
    size_t k = 0;                ///< the consumer's next entry
    /// DeepSeek-V4.1's SSD tier, a short chunk (Engine::Impl::stream_gate): the issuer reads only the routed experts - each
    /// layer's entries wait for its routing, which moe_prompt publishes, and the others are skipped (their slots go back
    /// unread).  Streaming every non-resident expert ahead read the whole SSD tier (~9,500 records) for a 32-token prompt.
    bool gate = false;
    /// ... and with STRATA_DSV41_GATE_AHEAD=N (opt-in, off: its A/B lay inside the drive's run-to-run swing, DSV41_BACKLOG #31)
    /// a gated chunk of N tokens or more reads the next
    /// layer's records before its routing is known: the drive idles otherwise while each layer's routing is computed (5.9 s
    /// of a 9,918-token chunk's 58.6 s, 2026-10-19), and a long chunk routes nearly every expert - a record it does not
    /// route is dropped once its read has landed (counted as unused)
    bool spec = false;
    bool one_piece = false;      ///< moex: the call is this one chunk (Stage::one_piece)
    bool no_evict = false;       ///< image-dominant stream: do not evict cached text experts or bump strong_tick
    /// moex (DSV41_PLAN §59 P15), STRATA_DSV41_FIRST_AHEAD=N (opt-in; N tokens and up, 2048 if 1): the stream's first layer read
    /// ahead of its routing as `spec` reads each next one - the drive is otherwise idle from the stream's start (on GPU 1: the
    /// hand-off from GPU 0) to its first layer's routing; such a chunk routes nearly every expert, the others are dropped
    int64_t first_l = -1;
    std::vector<uint8_t> routed;             ///< [layer * E + e]: the chunk's rows routed to it, at most 255 (valid up to routed_upto)
    std::atomic<int> rows{0};                ///< ... the chunk's rows (moex, §41: STRATA_DSV41_PROMPT_HOT's share of them)
    std::atomic<int64_t> routed_upto{-1};    ///< the last layer whose routing is in `routed`
    /// moex (DSV41_PLAN §62), STRATA_DSV41_PROMPT_GUESS: the issuer's - the layer whose guess it read ahead on, those experts,
    /// and the chunk's counts (read ahead, routed of them)
    int guess_l = -1;
    std::vector<int> guess_e;
    int64_t guess_read = 0, guess_used = 0;
    /// moex (DSV41_BACKLOG #76): a layer-major window's chunk before the last - its MoE reads the layer's streamed experts and
    /// keeps their ring slots for the chunks after it (the last one gives them back)
    bool hold = false;
    /// moex (STRATA_DSV41_WINDOW_GATE): a gated layer-major window's stream - each layer's routing is the
    /// union of the window's chunks', which its routing pass publishes (prompt_window); the SSD cache's keep rules get none of
    /// its counts, as from an ungated window (which records they see follows the union).  pre_ids / pre_wts, set around a chunk's FFN half:
    /// that chunk's ids and weights from the pass, which moe_prompt takes in place of routing again (the stream holds what
    /// they route)
    bool lm_gate = false;
    bool lm_route_ahead = false;           ///< opt-in STRATA_SSD_LM_ROUTE_AHEAD=1: route each chunk right after its attention pass
    std::unique_ptr<std::atomic<uint8_t>[]> routed_inc;   ///< [layer * E + e]: atomic 0/1 updated incrementally per chunk
    std::unique_ptr<std::atomic<uint32_t>[]> routed_cnt;  ///< [layer * E + e]: the tokens routed to it so far (m5_wave_prefetch_ssd,
                                                          ///< ROUTE_AHEAD_COUNTS); read routed_rows first
    std::unique_ptr<std::atomic<uint32_t>[]> routed_rows; ///< [layer]: ... and the rows routed so far, added after their counts
    std::unique_ptr<std::atomic<uint8_t>[]> ring_ahead;   ///< [layer * E + e]: 1 LM_ROUTE_AHEAD copies it to the ring, 2 the windows'
                                                          ///< CPU share computes it (0: neither yet; the first to mark it has it)
    std::atomic<int64_t> routed_partial_l{-1};            ///< layer currently receiving incremental per-chunk routing
    std::atomic<uint32_t> routed_chunks{0};               ///< incremented after each chunk publishes newly routed experts
    bool ram_ahead = false;      ///< opt-in STRATA_DSV41_RAM_AHEAD=N: pre-copy RAM-cached experts of the next layer into ring while waiting for routing (0 SSD reads)
    std::atomic<size_t> ram_pre_k{0};   ///< highest seq idx RAM_AHEAD has begun pre-copying (PROMPT_CPU_SHARE keeps < ram_pre_k on GPU)
    const int32_t* pre_ids = nullptr;
    const float* pre_wts = nullptr;
    const int32_t* pre_h_ids = nullptr;   ///< Host-side routed ids already read back during routing pass (skip Pass-1 D2H sync)
    const float* pre_cur = nullptr;       ///< Cached Pass-0 FFN mix_in cur output [T, n] (bit-exact skip of Pass-1 mix_in)
    const float* pre_coef = nullptr;      ///< Cached Pass-0 FFN mix_in coef output [T, 24]
    const float* pre_cpre_post = nullptr; ///< Cached Pass-0 FFN mix_in post-cpre [T, 24] (V4.1)
    bool l20_kv_only = false;             ///< Opt-in STRATA_DSV41_L20_SKIP=1: run Layer 20 KV/compressor caches only
    bool h_grp_pend = false;              ///< pinned h_grp H2D on Stage::s in flight (sync Stage::ev before overwriting h_grp)
    /// Mistral 5 wave-partitioned layer-major stream: GPU thread appends only routed non-resident experts per wave
    /// (each wave <= ring_n entries, guaranteeing zero wrap-around / deadlock even at 1M context on GPU 1).
    bool wave_mode = false;
    std::atomic<size_t> wave_pushed{0};
    std::atomic<bool> wave_done{false};
    std::atomic<int> wave_pre_l{-1};      ///< next MoE layer receiving incremental lookahead routing into routed_inc (-1: none,
                                          ///< from the moment its waves are pushed)
    size_t wave_end = 0;                  ///< current wave's exclusive end index in `seq`
    int32_t wave_e0 = 0, wave_e1 = 0;     ///< current wave's expert ID range [wave_e0, wave_e1)
    bool wave_have_hxl = false;           ///< wave > 0: hxl already restored from lm_hxl_h (skip hy4_moe_in)
    bool wave_skip_shared = false;        ///< wave < W - 1: defer shared expert to final wave
    bool wave_save_dm = false;            ///< wave < W - 1: D2H wave's dm rows to wave_dm_h + wave_dm_prev * nx and return
    bool wave_merge_dm = false;           ///< wave == W - 1 (W >= 2): H2D previous waves' rows from wave_dm_h before combine
    bool wave_gpu_accum = false;          ///< opt-in STRATA_M5_WAVE_GPU_ACCUM=1: accumulate weighted [T, nx] sums (10x smaller)
    bool wave_first = false;              ///< wave == 0 when wave_gpu_accum is true
    float* wave_dm_h = nullptr;           ///< current chunk's host staging slice for multi-wave dm merge
    float* wave_acc_d = nullptr;          ///< current chunk's VRAM accum buffer [TM, nx] (when free VRAM allows)
    float* wave_acc_h = nullptr;          ///< current chunk's host accum buffer [TM, nx] (fallback when VRAM tight)
    int32_t wave_dm_prev = 0;             ///< rows already stored in wave_dm_h by earlier waves (updated on save)
    int32_t wave_dm_saved = 0;            ///< rows written by this wave when wave_save_dm is true
    struct WaveCpuItem {
        int32_t e;
        const uint8_t *g, *u, *d;
    };
    const std::vector<WaveCpuItem>* wave_cpu = nullptr;   ///< Mistral 5 wave LM: layer-scoped RAM-resident CPU-offloaded experts
    const uint8_t* wave_cpu_is = nullptr;                 ///< [E]: 1 if expert e is offloaded to CPU for this layer
    bool wave_first_chunk = false;                        ///< chunk 0 of a wave (streams ring; skip GPU-only EMA sample)
    /// moex (DSV41_PLAN §33): the ring's records from the call's earlier chunks (Stage::ring_have) - the issuer skips those
    /// entries and marks the ones it adds; the MoE waits for each of a group's copies (they landed at different times)
    std::vector<uint8_t>* have = nullptr;
    /// DeepSeek-V4.1's engram rows of the chunk, fetched on a worker while the stream starts and layer 0 runs (the first engram
    /// layer waits for them): "" or the error.  Declared last, so a chunk that ends early waits for it before the rest goes
    std::future<std::string> eg;
    /// moex (DSV41_BACKLOG #147, DSV41_PLAN §76): where the chunk is fetched layer by layer (Impl::eg_split_ok) `eg` is the first
    /// engram layer's rows and `eg2` the others' - the first engram layer waits for `eg`, a later one for `eg2` - both set by
    /// one worker, `eg_job` (declared after them: a chunk that ends early waits for the worker first)
    std::shared_future<std::string> eg2;
    std::future<void> eg_job;
};

// ------------------------------------------------------------------ the loan

/// The prompt path's device bytes for a chunk of `rows` tokens: the chunk's scratch (mixers in sub-batches of `sub`),
/// the MoE's buffers and tables, the group buffers, the ring.
size_t Engine::Impl::ring_blob(int di) const {
    static const bool own = ssd_policy::ssd_env("STAGE_RING") && ssd_policy::ssd_env("STAGE_RING")[0] == '1';
    size_t b = 0;
    if (own && di >= 0) {   // moex (§25): GPU 0's layers of q3q2u hold 11.1-13.4 MiB experts, the largest blob is 14.5 MiB
        for (int64_t il = hp.n_dense; il < n_xl && il < (int64_t) ldev.size(); ++il)
            if (ldev[(size_t) il] == di) b = std::max<size_t>(b, L[(size_t) il].fmt.bytes);
    }
    if (b == 0) b = blob_max;
    return (b + 255) & ~(size_t) 255;
}

static bool m5_wave_batch_moe_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_M5_WAVE_BATCH_MOE");
        return e && e[0] == '1';
    }();
    return on;
}

/// Opt-in STRATA_M5_WAVE_GPU_ACCUM=1: a layer's waves add their weighted sums up on the GPU (Stage::prompt_window)
static bool m5_wave_gpu_accum_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_M5_WAVE_GPU_ACCUM");
        return e && e[0] == '1';
    }();
    return on;
}

size_t Engine::Impl::wcache_bytes_want() const {
    if (!ssd_policy::ssd_env_flag("WCACHE", true) || tc_planes_env() <= 0 || !(hp.v41 || hp.arch == Arch::mistral5))
        return 0;
    static const int env_mib = [] {
        const char* e = ssd_policy::ssd_env("WCACHE_MIB");
        return (e && *e) ? std::max(0, std::atoi(e)) : -1;
    }();
    if (env_mib >= 0) return (size_t) env_mib << 20;
    // Mistral 5 Flash (the wide one): a layer's GDP projections and its MoE's dense ones are 544.5 MiB widened, so 576 MiB hold
    // both where a chunk runs them one after the other; with WAVE_BATCH_MOE they run in passes of their own, and 384 MiB hold
    // either
    if (hp.arch == Arch::mistral5 && hp.n_embd > 4096)
        return (m5_wave_batch_moe_on() ? 384ull : 576ull) << 20;
    return 384ull << 20;
}

static int64_t moe_group_cap(const Engine::Impl& m, int rows) {
    const Hparams& hp = m.hp;
    const int64_t R = (int64_t) rows * hp.n_used;
    // moex: for latent non-gated Mistral 5 (when not collecting imatrix), group-scope gu/hq/xq to max(4096, rows)
    // rows and keep a dedicated latent dm [R, ex()]: the same sums in groups, in less of the loan.
    if (hp.arch == Arch::mistral5 && hp.ex() < hp.n_ff_exp && !m.imx && moe_alias())
        return std::min<int64_t>(R, std::max<int64_t>(4096, (int64_t) rows));
    return R;
}

static size_t moe_grp_ints(const Engine::Impl& m, int rows, int64_t cap_grp) {
    const Hparams& hp = m.hp;
    const int64_t R = (int64_t) rows * hp.n_used, E = hp.n_expert;
    const int64_t max_gr = (cap_grp < R) ? E : ((E + kGroup - 1) / kGroup);
    size_t n = (size_t) (2 * R + (E + 1) + max_gr * (kGroup + 1));
    if (hp.arch == Arch::mistral5) {
        // Room for Window-Batched MoE per-group tables: [src(nr) | rel(kGroup+1) | active_gt(nr) | g_off(nr+1) | g_row(nr) | g_wt(nr)]
        const size_t batch_n = (size_t) (5 * cap_grp + (kGroup + 1) + 16);
        if (batch_n > n) n = batch_n;
    }
    return n;
}

size_t Stage::prompt_bytes(const Engine::Impl& m, int rows, int sub, int ring, bool last, int di, size_t stride, int cand_rows) {
    const Hparams& hp = m.hp;
    const int64_t n = hp.n_embd, nf = hp.n_ff_exp, R = (int64_t) rows * hp.n_used;
    const int64_t cap_grp = moe_group_cap(m, rows);
    const bool grp_sc = cap_grp < R;
    const int64_t max_in = max_proj_in(hp);
    const int ik_blks = (di >= 0 && di < (int) m.stages.size()) ? m.stages[(size_t) di]->ik_blk_cap() : -1;
    size_t b = scratch_bytes(m, rows, sub, cand_rows, ik_blks);
    Lay c{nullptr};
    const int64_t xq_w = hp.arch == Arch::mistral5 ? hp.ex() : n;
    const int64_t dm_w = hp.arch == Arch::mistral5 ? hp.ex() : n;
    c.take<uint8_t>(std::max(mmq::q8_bytes(cap_grp, xq_w), mmq::q8_bytes(sub, max_in)));   // xq (the routings; dense MMQ)
    c.take<uint8_t>(mmq::q8_bytes(cap_grp, nf));                                           // hq
    const int64_t ldg = gu_ld(hp);
    c.take<float>((size_t) (cap_grp * ldg));                                               // gu (the SwiGLU in its gate halves)
    if (!moe_alias()) c.take<float>((size_t) (cap_grp * nf));                              // hb (A/B only)
    if (grp_sc || dm_w > ldg || !moe_alias()) c.take<float>((size_t) (R * dm_w));          // dm (else over gu)
    c.take<uint8_t>(kGroup * m.gub_max + kMmqTail);                                        // grp_gu
    c.take<uint8_t>(kGroup * m.db_max + kMmqTail);                                         // grp_d
    c.take<int32_t>((size_t) std::max<int64_t>(R, max_in) + 512);                          // ident (+ MMQ's read past its rows, #645)
    c.take<int32_t>(moe_grp_ints(m, rows, cap_grp));                                       // grp
    c.take<uint8_t>((size_t) ring * (stride ? stride : m.ring_blob(di)));                  // ring
    if (last) c.take<uint8_t>(dflash_tail_bytes(m, rows));                                 // DFlash: a chunk's tail features
    if (last) {
        if (const size_t ikb = ik_dspark_prompt_bytes(m, rows)) c.take<uint8_t>(ikb);      // Inkling 2 DSpark: chunk inject buffers
    }
    return b + c.off + 256;
}

namespace {
/// moex (DSV41_PLAN §63): /proc/meminfo's MemAvailable in bytes (0 when unreadable)
uint64_t lm_mem_available() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof line, f))
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            kb = strtoull(line + 13, nullptr, 10);
            break;
        }
    fclose(f);
    return kb * 1024;
}

/// DeepSeek-V4.1's candidate masks: one row's bytes (the kernels' stride, replay_shift's)
size_t lm_cand_row(const Engine::Impl& m) {
    return m.hp.v41 ? (size_t) dsv41_cand_bytes((int) m.dsv41_score_rows(), std::max(1, (int) m.hp.cand_bsize)) : 0;
}
}  // namespace

/// moex (DSV41_BACKLOG #76): what a layer-major window of k chunks of `rows` adds to the loan - the rows that cross layers of
/// every chunk after the first (Stage::LmRows, carved as lend carves them) and 2 k + 1 copies of the running state
size_t Stage::lm_extra_bytes(int rows, int k, int kw) const {
    if (k <= 0) return 0;
    const size_t snap = ((run_state_bytes() + 255) & ~(size_t) 255) + 256;
    const size_t per = (size_t) rows * hp.hc * hp.n_embd * sizeof(float) +
                       (hp.v41 ? (size_t) rows * 24 * sizeof(float) + (size_t) rows * hp.idx_topk * sizeof(int32_t) +
                                     (cand_rows() ? (size_t) rows * lm_cand_row(m) : 0)
                               : 0) +
                       (hp.arch == Arch::inkling2 ? (size_t) rows * (size_t) ik_blk_cap() * (size_t) hp.n_embd * sizeof(float) + 256 : 0) +
                       4 * 256;
    // moex (§63): with the rows in host memory the loan carves k staging sets, and a copy of the state for each chunk of kw
    // Mistral 5 keeps layer-major run_snaps in pinned host memory (Stage::lm_snap_h) so GPU 0 preserves ring slots for W=1.
    const size_t snap_vram = hp.arch == Arch::mistral5 ? 0 : (size_t) (2 * std::max(k, kw) + 1) * snap;
    return (size_t) (k - 1) * per + snap_vram;
}

/// moex (DSV41_PLAN §30): a deferred tail piece's rows - replay_shift's list (the streams, the carried pre-mix, layer 20's
/// top-k lists, its candidate masks)
size_t Stage::tail_rows_bytes(const Engine::Impl& m, int rows) {
    const Hparams& hp = m.hp;
    return (size_t) rows * ((size_t) hp.hc * hp.n_embd * sizeof(float) + 24 * sizeof(float) + (size_t) hp.idx_topk * sizeof(int32_t) +
                            lm_cand_row(m)) + 4 * 256;
}

size_t Stage::tail_dsp_bytes() const {
    if (!m.dsp || !last) return 0;
    const size_t b = (size_t) dsp_rows * m.dsp->tl.size() * (size_t) hp.n_embd * sizeof(float);
    return (b + 255) & ~(size_t) 255;
}

uint8_t* Stage::lend_top(size_t need, int64_t cap, bool& failed, std::string& err) {
    failed = false;
    int64_t k_lend = (int64_t) ((need + m.slot_bytes - 1) / m.slot_bytes);
    if (!slot_off.empty()) {   // moex (§24): sized slots - the fewest top slots whose bytes hold it
        k_lend = 0;
        while (k_lend < n_slots && lend_bytes(k_lend) < need) ++k_lend;
        if (lend_bytes(k_lend) < need) k_lend = n_slots + 1;
    }
    if (k_lend > cap) return nullptr;
    lent = k_lend;
    lent_keys.assign((size_t) lent, -1);
    const bool use_lend_buf = m.lend_buf_on() && m.rio && m.rio->keep_on && !ubounce.empty();
    if (use_lend_buf) {
        uint64_t lbytes = 0;
        size_t used = 0, peak = 0;
        {
            std::lock_guard<std::mutex> lk(m.lend_mu);
            for (int64_t i = 0; i < lent; ++i) {
                const int32_t key = m.owner[(size_t) (slot_base + n_slots - lent + i)];
                if (key >= 0 && m.on_ssd(key) && !m.lend_where.count(key)) lbytes += L[(size_t) (key / hp.n_expert)].fmt.bytes;
            }
            used = m.lend_buf_used;
            peak = m.lend_buf_peak;
        }
        // Count newly faulted bytes above lend_buf_peak across all stages (pages already faulted stay resident across turns)
        const uint64_t need_total = std::min<uint64_t>(used + lbytes, m.lend_buf_max_bytes());
        const uint64_t extra_b = need_total > peak ? need_total - peak : 0;
        if (extra_b > 0) m.elastic_ensure_room(extra_b, false);
    }
    struct LendCopy {
        int b;
        int64_t key;
        uint8_t* dst;
        size_t bytes;
    };
    std::deque<LendCopy> lend_q;
    std::vector<int64_t> acquired_lend_keys;
    auto drain_one = [&] {
        const LendCopy lc = lend_q.front();
        lend_q.pop_front();
        if (cudaEventSynchronize(ubounce_ev[lc.b]) != cudaSuccess) {
            cudaGetLastError();
            failed = true;
            return;
        }
        m.bounce_copy_par(lc.dst, ubounce[lc.b], lc.bytes);
    };
    bool to_cache = false;   // STRATA_DSV41_PROMPT_KEEP: lent experts' records copied into the SSD cache (below)
    for (int64_t i = 0; i < lent; ++i) {
        const int64_t slot = slot_base + n_slots - lent + i;
        const int32_t key = m.owner[(size_t) slot];
        lent_keys[(size_t) i] = key;
        if (key >= 0) m.resident[(size_t) key] = -1;
        if (key >= 0 && m.rio && m.rio->keep_on) {   // STRATA_DSV41_PROMPT_KEEP: its refill reads it again - keep it
            if (m.lent_key.empty()) m.lent_key.assign((size_t) m.n_xl * hp.n_expert, 0);
            m.lent_key[(size_t) key] = 1;
            // ... and while the slot still holds it, its record copied into the dedicated lend buffer (STRATA_DSV41_LEND_BUF=1,
            // avoiding SSD cache evictions) or an SSD cache slot: the prompt streams it from RAM and the refill takes it from there
            if (m.on_ssd(key)) {
                const size_t bytes = L[(size_t) (key / hp.n_expert)].fmt.bytes;
                if (m.lend_persist_on() && m.prompt_keep_has_pinned(key)) {
                    // Already held in a pinned Tier-2a slot (now ppin'd for this prompt + refill): skip D2H copy
                } else {
                    bool need_copy = false;
                    uint8_t* ldst = use_lend_buf ? m.lend_buf_acquire(key, bytes, need_copy) : nullptr;
                    if (use_lend_buf && ldst) {
                        if (need_copy) {
                            acquired_lend_keys.push_back(key);
                            if (lend_q.size() >= ubounce.size()) drain_one();
                            const int b = ubounce_next;
                            ubounce_next = (b + 1) % (int) ubounce.size();
                            if (cudaEventQuery(ubounce_ev[b]) != cudaSuccess) {
                                cudaGetLastError();
                                if (cudaEventSynchronize(ubounce_ev[b]) != cudaSuccess) {
                                    cudaGetLastError();
                                    failed = true;
                                }
                            }
                            if (!failed) {
                                if (cudaMemcpyAsync(ubounce[b], m.slot_ptr((int32_t) slot), bytes, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                                    cudaEventRecord(ubounce_ev[b], s) != cudaSuccess) {
                                    cudaGetLastError();
                                    failed = true;
                                } else {
                                    lend_q.push_back({b, key, ldst, bytes});
                                }
                            }
                        }
                    } else if (const int ci = m.prompt_keep_take(key); ci >= 0) {
                        cudaMemcpyAsync(m.rio->cs[(size_t) ci].p, m.slot_ptr((int32_t) slot), bytes, cudaMemcpyDeviceToHost, s);
                        to_cache = true;
                    }
                }
            }
        }
        m.res_dirty = true;
        m.owner[(size_t) slot] = -1;
    }
    while (!lend_q.empty()) drain_one();
    if (failed) {
        if (to_cache) cudaStreamSynchronize(s);   // let earlier cache-slot copies finish before returning
        if (!acquired_lend_keys.empty()) m.lend_buf_erase(acquired_lend_keys);
        m.fail(err, "copying the lent experts to the lend buffer failed");
        return nullptr;
    }
    if (to_cache && cudaStreamSynchronize(s) != cudaSuccess) {   // the copies out land before the slots become buffers
        failed = true;
        m.fail(err, "copying the lent experts to the SSD cache failed");
        return nullptr;
    }
    st.lent_slots = lent;
    return slots + (slot_off.empty() ? (size_t) (n_slots - lent) * m.slot_bytes : slot_off[(size_t) (n_slots - lent)]);
}

bool Stage::lend(int rows, int sub, int ring_slots, std::string& err) {
    cudaSetDevice(dev);
    if (cudaStreamSynchronize(s) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess)
        return m.fail(err, "a stream failed before the prompt");
    // moex (DSV41_BACKLOG #78): the running state's copies for a stop inside a chunk, after the rest of the loan; (#76) a
    // layer-major window's: 2 k + 1 of them (its start and every chunk end of two windows), and its other chunks' rows
    const int lmk = std::max(0, lm_k);
    const int lmw_n = lmk > 0 ? std::max(lmk, lm_win) : 0;   // (moex, §63: a window of more chunks than the sets)
    const int n_snap = lmk > 0 ? 2 * lmw_n + 1 : m.stop_layers ? run_snap_count() : 0;
    const size_t snap_bytes = n_snap > 0 ? (run_state_bytes() + 255) & ~(size_t) 255 : 0;
    size_t need = prompt_bytes(m, rows, sub, ring_slots, last, this->di, 0, cand_rows()) +
                  (lmk > 0 ? lm_extra_bytes(rows, lmk, lm_win) : (size_t) n_snap * (snap_bytes + 256));
    // moex (DSV41_PLAN §30): a call that defers its tails also holds their run (the chunk part carved again for the longest
    // tail with a ring of a whole layer) and, after it, every piece's rows and state copy; a loan without the room runs the
    // tails as before
    tail_chunk_bytes = 0;
    tails.clear();
    tail_snaps.clear();
    tail_rows_used = 0;
    ring_have.clear();   // (moex, §33: the ring is carved again)
    ring_kept_l = -1;
    keep_stride = 0;
    if (tail_batch && tail_cap > 0) {
        const size_t need0 = need;
        const int tr = (int) m.replay_tail;
        const size_t runner = prompt_bytes(m, tr, std::min(sub, tr), (int) hp.n_expert, last, this->di, 0, cand_rows()) + 256;
        const size_t full = (run_state_bytes() + 255) & ~(size_t) 255;
        const size_t dsp_b = tail_dsp_bytes();
        const size_t tail_meta = (size_t) tail_snap_cap * full + tail_rows_bytes(m, tail_rows_cap) +
                                 (size_t) tail_cap * (4 * 256 + (dsp_b ? 256 + dsp_b : 0));
        const size_t chunk_part = (std::max(need, runner) + 255) & ~(size_t) 255;   // (the pieces' buffers 256-aligned)
        const size_t with = chunk_part + tail_meta;
        const size_t tail_room = (n_slots > 0 && m.slot_bytes > 0) ? lend_bytes(tail_lend_lm_on() ? lendable_lm() : lendable()) : 0;
        if (tail_room >= with) {
            tail_chunk_bytes = chunk_part;
            need = with;
        } else {
            tail_batch = false;
        }
        // moex (DSV41_PLAN §33), STRATA_DSV41_RING_KEEP=1: the call's chunks stream only this stage's layers before
        // replay_layer (GPU 1's layer 20) - a ring of a whole layer at their blob, so each record is read once a call
        // (prompt_chunk), not once a chunk; without the room, the ring it had
        static const bool keep_env = std::getenv("STRATA_DSV41_RING_KEEP") && std::getenv("STRATA_DSV41_RING_KEEP")[0] == '1';
        if (tail_batch && keep_env && last && m.rio && m.replay_layer > lb && m.replay_layer <= le) {
            size_t b = 0;
            for (int64_t il = lb; il < m.replay_layer; ++il)
                if (hp.is_moe(il)) b = std::max<size_t>(b, L[(size_t) il].fmt.bytes);
            b = (b + 255) & ~(size_t) 255;
            const size_t need_k = prompt_bytes(m, rows, sub, (int) hp.n_expert, last, this->di, b, cand_rows()) +
                                  (size_t) n_snap * (snap_bytes + 256);
            const size_t chunk_k = (std::max(need_k, runner) + 255) & ~(size_t) 255;
            const size_t with_k = chunk_k + tail_meta;
            const size_t room = tail_room;
            if (b > 0 && room >= with_k) {
                keep_stride = b;
                ring_slots = (int) hp.n_expert;
                tail_chunk_bytes = chunk_k;
                need = with_k;
            }
            fprintf(stderr, "strata-x: GPU %d: the call's ring %s layer %lld's records (%lld x %.2f MiB, the loan %.2f of %.2f GiB; "
                            "STRATA_DSV41_RING_KEEP)\n", dev, keep_stride ? "keeps" : "has no room to keep", (long long) lb,
                    (long long) hp.n_expert, b / 1048576.0, with_k / 1073741824.0, room / 1073741824.0);
        }
        // A single-tail deferral is only worthwhile when RING_KEEP actually fit (to keep layer 20 in the ring across chunks)
        if (tail_batch && tail_cap == 1 && keep_stride == 0) {
            tail_batch = false;
            tail_chunk_bytes = 0;
            need = need0;
        }
    }
    uint8_t* base = nullptr;
    lent = 0;
    wcache = nullptr;   // (moex, WCACHE: this loan's, if any - below)
    wcache_cap = wcache_used = 0;
    wcache_ent.clear();
    static const bool no_lend = std::getenv("STRATA_X_NO_LEND") && std::getenv("STRATA_X_NO_LEND")[0] == '1';   // A/B, debugging
    // moex (STRATA_DSV41_WCACHE): a layer-major read's BF16 weight copies, carved last - only where the lendable
    // slots hold the loan with it, and only with STRATA_X_TC3 on.
    const size_t wc_bytes = m.wcache_bytes_want();
    size_t wc_take = 0;
    if (n_slots > 0 && m.slot_bytes > 0 && !no_lend && lmk > 0 && wc_bytes > 0 &&
        !tail_batch && lend_bytes(lendable_lm()) >= need + wc_bytes + 256) {
        wc_take = wc_bytes;
        need += wc_take + 256;
    }
    if (n_slots > 0 && m.slot_bytes > 0 && !no_lend) {
        bool failed = false;
        base = lend_top(need, (lmk > 0 || (tail_batch && tail_lend_lm_on())) ? lendable_lm() : lendable(), failed, err);   // (moex, §28: a layer-major read may lend more)
        if (failed) return false;
    }
    if (!base) wc_take = 0;   // (the own buffers: no cache in them)
    if (!base) {   // nothing to lend (no tier, or it is too small): the prompt path's own buffers
        if (own_prompt_bytes < need) {
            if (own_prompt) cudaFree(own_prompt);
            own_prompt = nullptr;
            own_prompt_bytes = 0;
            if (cudaMalloc(&own_prompt, need) != cudaSuccess) {
                cudaGetLastError();
                return m.fail(err, "the prompt path's buffers (" + std::to_string(need >> 20) + " MiB) fit neither the " +
                                       "lendable slots nor the free memory of GPU " + std::to_string(dev));
            }
            own_prompt_bytes = need;
        }
        base = own_prompt;
    }
    loan_base = base;   // (moex, §30: the tails' run carves the chunk part again)
    call_sub = sub;
    if (tail_batch) {   // the cuts' state copies right after the chunk part, the pieces' rows after them (tail_keep)
        const size_t full = (run_state_bytes() + 255) & ~(size_t) 255;
        tail_snaps.assign((size_t) tail_snap_cap, RunSnap{});
        for (int i = 0; i < tail_snap_cap; ++i) tail_snaps[(size_t) i].d = base + tail_chunk_bytes + (size_t) i * full;
    }
    // the layout: the chunk's scratch, then the MoE's buffers, then the ring
    carve(pr, base, rows, sub);
    Lay c{base, scratch_bytes(m, rows, sub, cand_rows(), ik_blk_cap())};   // (§59 P3: the carve's own size)
    const int64_t n = hp.n_embd, nf = hp.n_ff_exp, R = (int64_t) rows * hp.n_used;
    const int64_t cap_grp = moe_group_cap(m, rows);
    const bool grp_sc = cap_grp < R;
    const int64_t max_in = max_proj_in(hp);
    const int64_t xq_w = hp.arch == Arch::mistral5 ? hp.ex() : n;
    const int64_t dm_w = hp.arch == Arch::mistral5 ? hp.ex() : n;
    mb.rows = R;
    mb.cap_grp = cap_grp;
    mb.xq = c.take<uint8_t>(std::max(mmq::q8_bytes(cap_grp, xq_w), mmq::q8_bytes(sub, max_in)));
    mb.hq = c.take<uint8_t>(mmq::q8_bytes(cap_grp, nf));
    mb.ld_gu = gu_ld(hp);
    mb.gu = c.take<float>((size_t) (cap_grp * mb.ld_gu));
    // moex: no rows x nf SwiGLU buffer (written over the gate halves) and, when a down row fits in a gate+up row
    // (n <= 2 nf: MiMo, DSV4, GLM; DeepSeek-V4.1 with gu's rows n apart, gu_ld), the down rows over gu too - row r at
    // gu + r n, inside rows <= r of gu, every one of them consumed (its group's SwiGLU quantized) before its group's down
    // product writes there.  ~1.2-1.6 GB less a GPU at 8192 rows: as many slots fewer lent, so fewer experts streamed per chunk
    mb.hb = moe_alias() ? nullptr : c.take<float>((size_t) (cap_grp * nf));
    mb.dm = (!grp_sc && dm_w <= mb.ld_gu && moe_alias()) ? mb.gu : c.take<float>((size_t) (R * dm_w));
    mb.grp_gu = c.take<uint8_t>(kGroup * m.gub_max + kMmqTail);
    mb.grp_d = c.take<uint8_t>(kGroup * m.db_max + kMmqTail);
    const int64_t n_ident = std::max<int64_t>(R, max_in);
    // moex (Maya #645): llama.cpp's MMQ reads up to ~190 ids past a tile's last row; 512 more entries keep that read inside
    // this table (it landed in the next buffer of the same allocation, so it never faulted) - the same bits, 2 KiB
    mb.ident = c.take<int32_t>((size_t) n_ident + 512);
    const size_t grp_n = moe_grp_ints(m, rows, cap_grp);
    mb.grp = c.take<int32_t>(grp_n);
    mb.grp_cap = grp_n;
    ring_stride = keep_stride ? keep_stride : m.ring_blob(this->di);   // (moex, §33: the kept layer's blob)
    ring_n = ring_slots;
    ring = c.take<uint8_t>((size_t) ring_n * ring_stride);
    if (last && m.dfl) {   // DFlash: the chunk's last rows' features, their fusion and K / V (dflash_inject's tail buffers)
        const int64_t r = std::min(rows, m.dfl->cap), nt = (int64_t) m.dfl->tl.size(), kvw = m.dfl->nkv * m.dfl->hd;
        df_feat_pr = c.take<float>((size_t) (r * nt * n));
        df_g_pr = c.take<float>((size_t) (r * n));
        df_k_pr = c.take<float>((size_t) (2 * r * kvw));
    }
    if (last && m.ik_dsp) {   // Inkling 2 DSpark: chunk features, fused hidden and context K/V
        const int64_t r = rows, nt = (int64_t) m.ik_dsp->tl.size(), kvw = m.ik_dsp->nkv * m.ik_dsp->hd;
        ikd.feat_pr = c.take<float>((size_t) (r * nt * n));
        ikd.g_pr = c.take<float>((size_t) (r * n));
        ikd.k_pr = c.take<float>((size_t) (2 * r * kvw));
    }
    run_snaps.assign((size_t) n_snap, RunSnap{});   // moex (#78): none taken yet in this call
    run_snap_next = 0;
    if (hp.arch == Arch::mistral5 && lmk > 0 && n_snap > 0 && snap_bytes > 0) {
        const size_t total_sb = (size_t) n_snap * snap_bytes;
        if (total_sb > lm_snap_h_bytes) {
            if (lm_snap_h) host_free(lm_snap_h);
            lm_snap_h = nullptr;
            lm_snap_h_bytes = 0;
            m.elastic_ensure_room(total_sb);
            lm_snap_h = static_cast<uint8_t*>(host_buf(total_sb));
            if (!lm_snap_h) return m.fail(err, "mistral5 host run_snaps buffer (out of memory)");
            lm_snap_h_bytes = total_sb;
        }
        for (int i = 0; i < n_snap; ++i) {
            run_snaps[(size_t) i].d = lm_snap_h + (size_t) i * snap_bytes;
            run_snaps[(size_t) i].host = true;
        }
    } else {
        for (RunSnap& r : run_snaps) r.d = c.take<uint8_t>(snap_bytes);
    }
    lmw.assign((size_t) lmk, LmRows{});   // moex (#76): chunk 0 of a window keeps the scratch's rows, the others their own
    for (int k = 0; k < lmk; ++k) {
        LmRows& w = lmw[(size_t) k];
        if (k == 0) {
            w = {pr.R, pr.cpre, pr.dsel, pr.dcand, pr.ik_blk};
            continue;
        }
        w.R = c.take<float>((size_t) rows * hp.hc * hp.n_embd);
        if (hp.v41) {
            w.cpre = c.take<float>((size_t) rows * 24);
            w.dsel = c.take<int32_t>((size_t) rows * hp.idx_topk);
            w.dcand = cand_rows() ? c.take<uint8_t>((size_t) rows * lm_cand_row(m)) : nullptr;   // (§59 P3)
        }
        if (hp.arch == Arch::inkling2 && ik_blk_cap() > 0)
            w.ik_blk = c.take<float>((size_t) rows * (size_t) ik_blk_cap() * (size_t) hp.n_embd);
    }
    if (wc_take > 0) {   // (moex, WCACHE: the last of the loan)
        c.off = (c.off + 255) & ~(size_t) 255;
        if (c.off + wc_take <= need) {
            wcache = c.take<uint8_t>(wc_take);
            wcache_cap = wc_take;
        }
    }
    mmq::iota(mb.ident, n_ident + 512, s);   // (the pad too: ids MMQ may read, never uses)
    if (m.sync_check) {   // debugging: where everything of the loan lies
        auto rel = [&](const void* p) { return (long long) ((const uint8_t*) p - (const uint8_t*) base); };
        fprintf(stderr, "strata-x: GPU %d loan: %lld slots of %zu B = %lld B from slot %lld (n_slots %lld); scratch [0, %zu); xq %lld hq %lld gu %lld "
                        "hb %lld dm %lld grp_gu %lld grp_d %lld ident %lld grp %lld; ring [%lld, %lld) = %d x %zu; carve end %zu; need %zu\n",
                dev, (long long) lent, m.slot_bytes, (long long) lend_bytes(lent), (long long) (n_slots - lent), (long long) n_slots,
                scratch_bytes(m, rows, sub, cand_rows()), rel(mb.xq), rel(mb.hq), rel(mb.gu), rel(mb.hb), rel(mb.dm), rel(mb.grp_gu), rel(mb.grp_d),
                rel(mb.ident), rel(mb.grp), rel(ring), rel(ring + (size_t) ring_n * ring_stride), ring_n, ring_stride, c.off, need);
        fprintf(stderr, "strata-x: GPU %d scratch: R %lld cur %lld out %lld xq %lld xq2 %lld fg %lld fu %lld qkv %lld att %lld gpart %lld\n", dev,
                rel(pr.R), rel(pr.cur), rel(pr.out), rel(pr.xq), rel(pr.xq2), rel(pr.fg), rel(pr.fu), rel(pr.qkv), rel(pr.att), rel(pr.gpart));
    }
    if (copied.empty()) {
        copied.resize(kRingCap);
        used.resize(kRingCap);
        for (int i = 0; i < kRingCap; ++i)
            if (cudaEventCreateWithFlags(&copied[(size_t) i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&used[(size_t) i], cudaEventDisableTiming) != cudaSuccess)
                return m.fail(err, "ring events");
    }
    used_of.assign(kRingCap, 0);
    for (int i = 0; i < kRingCap; ++i) used_of[(size_t) i] = i;
    live.assign(kRingCap, 0);
    // the pinned host tables, a chunk's worth
    const size_t ints = grp_n;
    if (h_grp_cap < ints) {
        host_free(h_grp);
        h_grp_cap = 0;
        if (!(h_grp = static_cast<int32_t*>(host_buf(ints * sizeof(int32_t))))) return m.fail(err, "host tables (out of memory)");
        h_grp_cap = ints;
    }
    if (h_ids_cap < (size_t) R) {   // (on its own: the group tables' size does not always grow with the chunk's routings)
        host_free(h_ids);
        h_ids_cap = 0;
        if (!(h_ids = static_cast<int32_t*>(host_buf((size_t) R * sizeof(int32_t))))) return m.fail(err, "host tables (out of memory)");
        h_ids_cap = (size_t) R;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "prompt buffers");
    return true;
}

/// The lent slots back: their experts copied in again (queued, one sync), the tables restored.
void Stage::give_back_slots() {
    refill_issue();
    refill_finish();
}

/// give_back_slots' first half: the lent slots' copies queued on this stage's stream (moex: Engine::Impl::prompt queues
/// every stage's before it waits for any, so the two GPUs' refills share the time instead of running one after the other).
void Stage::refill_issue() {
    wcache = nullptr;   // (moex, WCACHE: the copies lived in the loan, which the refill takes back - none of them from here on)
    wcache_cap = wcache_used = 0;
    wcache_ent.clear();
    refilled.clear();
    if (lent == 0) return;
    static const bool refill_async = [] {   // moex (DSV41_PLAN §45), opt-in STRATA_DSV41_REFILL_ASYNC=1
        const char* e = ssd_policy::ssd_env("REFILL_ASYNC");
        return e && e[0] == '1';
    }();
    cudaSetDevice(dev);
    std::string err;
    if (m.sync_check && !sync_check("before the lent slots' refill", (int) lb, err)) fprintf(stderr, "strata-x: %s\n", err.c_str());
    cudaStreamSynchronize(cs);
    cudaStreamSynchronize(s);
    const int64_t NE = hp.n_expert;
    for (int64_t i = 0; i < lent; ++i) {
        const int32_t key = lent_keys[(size_t) i];
        if (key < 0) continue;
        const int32_t slot = (int32_t) (slot_base + n_slots - lent + i);
        const int64_t il = key / NE, e = key % NE;
        const Layer& l = L[(size_t) il];
        if (m.src(key).pinned) {
            cudaMemcpyAsync(m.slot_ptr(slot), m.src(key).g, l.fmt.bytes, cudaMemcpyHostToDevice, s);
            m.owner[(size_t) slot] = key;
            m.resident[(size_t) key] = slot;
        } else {
            bool from_lend = false;
            if (m.lend_buf_on() && m.khash_ok[(size_t) key] && !ubounce.empty() && m.lend_buf_ptr(key) != nullptr) {
                const int b = ubounce_next;
                cudaEventSynchronize(ubounce_ev[b]);
                if (m.lend_buf_copy(key, ubounce[b], l.fmt.bytes)) {
                    ubounce_next = (b + 1) % (int) ubounce.size();
                    cudaMemcpyAsync(m.slot_ptr(slot), ubounce[b], l.fmt.bytes, cudaMemcpyHostToDevice, s);
                    cudaEventRecord(ubounce_ev[b], s);
                    m.owner[(size_t) slot] = key;
                    m.resident[(size_t) key] = slot;
                    m.res_dirty = true;
                    ++m.rio->fill_cached;
                    from_lend = true;
                }
            }
            if (from_lend) {
            } else if (int cs = refill_async && m.rio && m.on_ssd(key) && m.khash_ok[(size_t) key] ? m.ssd_hold(key) : -1; cs >= 0) {
                // moex (DSV41_PLAN §45): queued from its held SSD cache slot like a RAM copy - fill_slot synced the stream before and
                // after each one, so a GPU's refills ran one at a time and GPU 1's waited for GPU 0's (3,402 after an 84K read)
                const auto& slc = m.rio->cs[(size_t) cs];
                if (slc.unpinned && !ubounce.empty()) {
                    const int b = ubounce_next;
                    ubounce_next = (b + 1) % (int) ubounce.size();
                    cudaEventSynchronize(ubounce_ev[b]);
                    m.bounce_copy_par(ubounce[b], slc.p, l.fmt.bytes);
                    cudaMemcpyAsync(m.slot_ptr(slot), ubounce[b], l.fmt.bytes, cudaMemcpyHostToDevice, s);
                    cudaEventRecord(ubounce_ev[b], s);
                } else {
                    cudaMemcpyAsync(m.slot_ptr(slot), slc.p, l.fmt.bytes, cudaMemcpyHostToDevice, s);
                }
                m.owner[(size_t) slot] = key;
                m.resident[(size_t) key] = slot;
                m.res_dirty = true;
                ++m.rio->fill_cached;
                refill_held.push_back(cs);
            } else {
                std::lock_guard<std::mutex> flk(m.fill_slot_mu);
                m.fill_slot(slot, il, e, err);
            }
        }
        refilled.push_back({slot, key});
    }
}

/// give_back_slots' second half: the copies waited for, verified, the window buffers back in use.
/// When verify == false, the caller runs a single combined verify_slots() across all stages (parallel across GPUs)
/// and clears `refilled` itself.
void Stage::refill_finish(bool verify) {
    if (lent == 0) {
        use(win);
        return;
    }
    cudaSetDevice(dev);
    std::string err;
    if (m.sync_check && !sync_check("the lent slots' refill", (int) lb, err)) fprintf(stderr, "strata-x: %s\n", err.c_str());
    cudaStreamSynchronize(s);
    for (const int cs : refill_held) m.ssd_release(cs);   // (moex, §45: the copies from them have landed)
    refill_held.clear();
    if (verify) {
        if (!m.verify_slots(refilled, false, err)) fprintf(stderr, "strata-x: the refilled slots' check: %s\n", err.c_str());
        refilled.clear();
    }
    lent = 0;
    lent_keys.clear();
    use(win);
}

// ------------------------------------------------------------------ the stream's issuer

namespace {
/// DeepSeek-V4.1's SSD tier: the issuer's records read ahead into the stage's bounce slots, all but one of them in flight,
/// in stream order - so the drive always has the next records queued while a copy is issued (one record at a time, the
/// gated 200-token prompt read at ~2.2 GB/s of the drive's ~2.7).  A gated chunk reads ahead only as far as its routing is
/// known.  The bounce slots are taken round robin and freed in the same order (each by its copy's event).
struct Prefetch {
    struct P {
        size_t idx;
        int b;   ///< its bounce slot; -1 - s: SSD cache slot s (STRATA_DSV41_PROMPT_KEEP)
        dsv41::ExpertIo::Handle h;
    };
    struct GuessSlot {
        int b;   ///< bounce slot held by STRATA_DSV41_LM_GUESS for layer lm_gl
        dsv41::ExpertIo::Handle h;
    };
    std::deque<P> q;
    size_t next = 0;   ///< the next stream entry to look at
    int lm_gl = -1;                              ///< layer whose LM_GUESS candidate list is loaded
    int lm_done_l = -1;                          ///< last layer whose LM_GUESS finish pass ran
    std::vector<int> lm_cand;                    ///< uncached top-profile SSD experts of lm_gl
    size_t lm_cand_pos = 0;                      ///< next candidate index in lm_cand
    std::vector<int> lm_e;                       ///< experts submitted by LM_GUESS for lm_gl (for hit-rate stats)
    std::unordered_map<int, GuessSlot> lm_b;     ///< bounce-slot reads in flight / landed for lm_gl
    std::vector<uint8_t> bounce_held;            ///< [b]: 1 while owned by pf.q or lm_b (never reused while in flight)
    dsv41::ExpertIo::Handle lm_inflight_h;       ///< latest LM_GUESS handle (at most 1 in flight at a time)
    std::chrono::steady_clock::time_point lm_last_sub{};
    double lm_gate_ms = 2000.0;                  ///< EMA of recent WINDOW_GATE routing waits (ms)
    bool lm_gate_ema = false;
    int64_t lm_read = 0, lm_used = 0;
    // Opt-in STRATA_SSD_LM_ROUTE_AHEAD=1: incremental per-chunk SSD read-ahead & H2D copy-ahead during WINDOW_GATE pass 0
    int inc_l = -1;
    uint32_t inc_chunks = 0;
    size_t inc_rlim = 0;
    bool inc_eg_was_held = false;
    bool inc_pending_retry = false;
    std::vector<uint8_t> inc_state;   ///< per-entry in [k0, k1): 0 new, 1 ram-wait-ring, 2 io-inflight, 3 copied, 4 cache-wait, 5 fallback
    struct IncIo {
        int slot;   ///< >= 0: bounce slot; < 0: SSD cache slot (-1 - slot)
        dsv41::ExpertIo::Handle h;
    };
    std::unordered_map<size_t, IncIo> inc_io;
    // Mistral 5 wave-partitioned layer-major lookahead SSD reads (keyed by il * E + e)
    int m5_io_l = -1;
    uint32_t m5_io_chunks = 0;
    bool m5_io_retry = false;
    std::vector<uint8_t> m5_io_seen;
    std::unordered_map<int64_t, IncIo> m5_io;
    int64_t inc_pre_idx[kRingCap];
    Prefetch() {
        for (int i = 0; i < kRingCap; ++i) inc_pre_idx[i] = -1;
    }
    size_t bounces() const {   // the reads in q (and inc_io / m5_io) into bounce slots (the others land in SSD cache slots)
        size_t k = 0;
        for (const P& x : q) k += x.b >= 0;
        for (const auto& kv : inc_io) k += kv.second.slot >= 0;
        for (const auto& kv : m5_io) k += kv.second.slot >= 0;
        return k;
    }
    bool idle() const {   // none of its reads in flight: the drive has no work of this stage's (the idle stats)
        for (const P& x : q)
            if (x.h && !x.h->done.load(std::memory_order_acquire)) return false;
        for (const auto& kv : inc_io)
            if (kv.second.h && !kv.second.h->done.load(std::memory_order_acquire)) return false;
        for (const auto& kv : m5_io)
            if (kv.second.h && !kv.second.h->done.load(std::memory_order_acquire)) return false;
        if (lm_inflight_h && !lm_inflight_h->done.load(std::memory_order_acquire)) return false;
        return true;
    }
};

/// Pick the next free bounce slot not owned by pf.q or lm_b; returns -1 when !block and no slot is immediately free,
/// or if every slot is currently held.
int take_free_bounce(Stage& g, Prefetch& pf, bool block) {
    const int nb = (int) g.rbounce.size();
    if (nb <= 0) return -1;
    if (pf.bounce_held.size() != (size_t) nb) pf.bounce_held.assign((size_t) nb, 0);
    auto finish = [&](int b) {
        if ((size_t) b < g.rbounce_used.size()) g.rbounce_used[(size_t) b] = 1;
        g.rbounce_next = (b + 1) % nb;
        return b;
    };
    // When BOUNCE_CACHE is active, reuse already-dirtied bounce slots first so untouched slots preserve decode cache.
    if (!g.rbounce_used.empty()) {
        for (int k = 0; k < nb; ++k) {
            const int b = (g.rbounce_next + k) % nb;
            if (pf.bounce_held[(size_t) b] || !g.rbounce_used[(size_t) b]) continue;
            if (cudaEventQuery(g.rbounce_ev[b]) == cudaSuccess) return finish(b);
            cudaGetLastError();
        }
    }
    // Prefer an unheld slot whose previous H2D copy has already completed.
    for (int k = 0; k < nb; ++k) {
        const int b = (g.rbounce_next + k) % nb;
        if (pf.bounce_held[(size_t) b]) continue;
        if (cudaEventQuery(g.rbounce_ev[b]) == cudaSuccess) return finish(b);
        cudaGetLastError();
    }
    if (!block) return -1;
    if (!g.rbounce_used.empty()) {
        for (int k = 0; k < nb; ++k) {
            const int b = (g.rbounce_next + k) % nb;
            if (pf.bounce_held[(size_t) b] || !g.rbounce_used[(size_t) b]) continue;
            return finish(b);
        }
    }
    for (int k = 0; k < nb; ++k) {
        const int b = (g.rbounce_next + k) % nb;
        if (pf.bounce_held[(size_t) b]) continue;
        return finish(b);
    }
    return -1;
}

/// Acquire a bounce slot for an on-the-spot sync/retry read; if all slots are held, release an unused LM_GUESS slot first.
int acquire_sync_bounce(Stage& g, Prefetch& pf, int cur_l, int cur_e) {
    int b = take_free_bounce(g, pf, true);
    if (b >= 0 || pf.lm_b.empty() || !g.m.rio) return b;
    for (auto it = pf.lm_b.begin(); it != pf.lm_b.end(); ++it) {
        if (cur_l == pf.lm_gl && it->first == cur_e) continue;
        g.m.rio->io->cancel(it->second.h);
        g.m.rio->io->wait(it->second.h);
        const int fb = it->second.b;
        if (fb >= 0 && (size_t) fb < pf.bounce_held.size()) pf.bounce_held[(size_t) fb] = 0;
        pf.lm_b.erase(it);
        return take_free_bounce(g, pf, true);
    }
    return -1;
}

/// the issuer's wait `what` (a spin's one turn) added to `acc` when none of the stage's reads is in flight meanwhile
template <class F> void idle_turn(Stage& g, const Prefetch& pf, std::atomic<int64_t> Engine::Impl::RecordIo::*acc, F&& what) {
    const bool idle = g.m.rio && pf.idle();
    const auto t = clk::now();
    what();
    if (idle) {
        const int64_t us = (int64_t) (ms_since(t) * 1000.0);
        (g.m.rio.get()->*acc).fetch_add(us, std::memory_order_relaxed);
        if (acc == &Engine::Impl::RecordIo::us_gate) g.us_gate_own.fetch_add(us, std::memory_order_relaxed);
    }
}

/// Records read ahead for stream entries before `end` that nothing took (an expert a read before the routing guessed and
/// the routing left out, or one issue_entry served from elsewhere): each read lands - its bounce slot is reused only then -
/// and leaves the queue, which so stays in step with the stream (a stale front would make every later record a read on
/// the spot)
void drop_before(Stage& g, Prefetch& pf, size_t end) {
    while (!pf.q.empty() && pf.q.front().idx < end) {
        const int b = pf.q.front().b;
        g.m.rio->io->wait(pf.q.front().h);
        pf.q.pop_front();
        if (b < 0) {
            const int ci = -1 - b;
            if (g.m.rio->cs[(size_t) ci].unpinned) g.m.ssd_release(ci);
        } else if ((size_t) b < pf.bounce_held.size()) {
            pf.bounce_held[(size_t) b] = 0;
        }
        g.m.rio->prompt_orphan.fetch_add(1, std::memory_order_relaxed);
    }
}

/// moex (DSV41_BACKLOG #51), STRATA_DSV41_EG_AHEAD=1: the next chunk's engram rows fetched while this chunk runs
bool eg_ahead() {
    static const bool v = std::getenv("STRATA_DSV41_EG_AHEAD") && std::getenv("STRATA_DSV41_EG_AHEAD")[0] == '1';
    return v;
}

/// STRATA_DSV41_GATE_AHEAD=N: the shortest chunk that reads each layer's records before its routing (Stream::spec); 0: off
int64_t gate_ahead() {
    static const int64_t v = [] {
        const char* e = ssd_policy::ssd_env("GATE_AHEAD");
        return e ? std::max<int64_t>(0, std::atoll(e)) : (int64_t) 0;
    }();
    return v;
}

/// moex, STRATA_DSV41_WINDOW_GATE=1 (opt-in): a layer-major window's stream gated (Stage::prompt_window)
bool window_gate() {
    static const bool v = ssd_policy::ssd_env("WINDOW_GATE") && ssd_policy::ssd_env("WINDOW_GATE")[0] == '1';
    return v;
}

/// Opt-in STRATA_SSD_LM_ROUTE_AHEAD=1: route each chunk immediately after its attention pass inside a gated layer-major
/// window (or deferred tails) so NVMe SSD reads and PCIe H2D ring copies overlap the remaining chunks' attention.
/// Exact when prompt route bias is off (supersedes STRATA_SSD_LM_GUESS in gated windows and deferred tails).
bool lm_route_ahead_on() {
    static const bool v = ssd_policy::ssd_env_flag("LM_ROUTE_AHEAD", false);
    return v;
}

int lm_guess();

void log_lm_route_ahead_once() {
    static std::atomic<bool> said_ra{false};
    if (!said_ra.exchange(true))
        fprintf(stderr, "strata-x: incremental window routing (STRATA_SSD_LM_ROUTE_AHEAD=1): each chunk routes right after "
                        "its attention pass so NVMe reads and PCIe ring copies overlap remaining chunks%s\n",
                lm_guess() > 0 ? " (supersedes STRATA_SSD_LM_GUESS in gated windows and deferred tails)" : "");
}

/// A gated stream's routing of layer il, which its issuer waits for: each expert's routed rows (at most 255; the issuer reads
/// the ones above 0) and the rows routed, then the layer - released after them (moe_prompt's, and a gated window's pass)
void gate_publish(Stream& str, int64_t il, const std::vector<int32_t>& cnt, int rows) {
    const size_t E = cnt.size();
    for (size_t e = 0; e < E; ++e) str.routed[(size_t) il * E + e] = (uint8_t) std::min<int32_t>(255, cnt[e]);
    str.rows.store(rows, std::memory_order_relaxed);
    str.routed_upto.store(il, std::memory_order_release);
}

static void h2d_unpinned(Stage& g, uint8_t* dst, const uint8_t* src_p, size_t bytes) {
    if (!g.ubounce.empty()) {
        const int b = g.ubounce_next;
        g.ubounce_next = (b + 1) % (int) g.ubounce.size();
        cudaEventSynchronize(g.ubounce_ev[b]);
        std::memcpy(g.ubounce[b], src_p, bytes);
        cudaMemcpyAsync(dst, g.ubounce[b], bytes, cudaMemcpyHostToDevice, g.cs);
        cudaEventRecord(g.ubounce_ev[b], g.cs);
    } else {
        cudaMemcpyAsync(dst, src_p, bytes, cudaMemcpyHostToDevice, g.cs);
    }
}

void issue_entry(Stage& g, const Stream::Entry& en, int sl, size_t idx, Prefetch& pf) {
    const Layer& l = g.L[(size_t) en.l];
    const int64_t key = (int64_t) en.l * g.hp.n_expert + en.e;
    uint8_t* dst = g.ring + (size_t) sl * g.ring_stride;
    if (g.m.sync_check && (sl < 0 || sl >= g.ring_n || l.fmt.bytes > g.ring_stride)) {
        fprintf(stderr, "strata-x: RING WRITE OUT OF RANGE: GPU %d slot %d of %d, layer %d expert %d, %zu B into a stride of %zu B\n", g.dev, sl,
                g.ring_n, en.l, en.e, l.fmt.bytes, g.ring_stride);
        abort();
    }
    if (g.live[(size_t) sl]) cudaStreamWaitEvent(g.cs, g.used[(size_t) g.used_of[(size_t) sl]], 0);
    drop_before(g, pf, idx);   // (none expected: the issuer drops a skipped entry's read itself)
    const Engine::Impl::Src sr = g.m.src(key);
    bool rc_unpinned = false;
    int rc_hold_slot = -1;
    if (sr.pinned) {   // the RAM copy: one blob
        cudaMemcpyAsync(dst, sr.g, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
    } else if (const uint8_t* lp = g.m.lend_buf_ptr(key); lp) {   // dedicated lend buffer (STRATA_DSV41_LEND_BUF=1)
        h2d_unpinned(g, dst, lp, l.fmt.bytes);
        g.m.ctr('L', key);
        if (g.m.rio) g.m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
    } else if (en.l == pf.lm_gl && !pf.lm_b.empty() && pf.lm_b.count(en.e)) {   // pre-read by STRATA_DSV41_LM_GUESS into a bounce slot
        const auto it = pf.lm_b.find(en.e);
        const int b = it->second.b;
        g.m.rio->io->wait(it->second.h);
        const bool ok = it->second.h->error.load() == 0;
        pf.lm_b.erase(it);
        if (b >= 0 && (size_t) b < pf.bounce_held.size()) pf.bounce_held[(size_t) b] = 0;
        if (!ok) {
            fprintf(stderr, "strata-x: the prompt stream: an O_DIRECT read of layer %d expert %d failed; reading it again\n", en.l,
                    en.e);
            std::string rerr;
            const int64_t e = en.e;
            g.m.ctr('b', key);
            if (!g.m.rec_read(en.l, &e, 1, &g.rbounce[b], rerr)) {
                g.read_failed.store(1 + key);
                memset(g.rbounce[b], 0, l.fmt.bytes);
            }
        }
        cudaMemcpyAsync(dst, g.rbounce[b], l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
        cudaEventRecord(g.rbounce_ev[b], g.cs);
    } else if (!pf.q.empty() && pf.q.front().idx == idx && pf.q.front().b < 0) {   // read ahead into an SSD cache slot
        // (STRATA_DSV41_PROMPT_KEEP): it stays there for the refill, the decode and the next prompts; the running prompt keeps
        // pinned slots from eviction via ppin, and unpinned elastic slots via short-lived hold until h2d_unpinned completes
        const int ci = -1 - pf.q.front().b;
        g.m.rio->io->wait(pf.q.front().h);
        const bool ok = pf.q.front().h->error.load() == 0;
        pf.q.pop_front();
        const bool unp = g.m.rio->cs[(size_t) ci].unpinned;
        if (ok) {
            const auto& slc = g.m.rio->cs[(size_t) ci];
            if (unp) {
                h2d_unpinned(g, dst, slc.p, l.fmt.bytes);
                g.m.ssd_release(ci);
            } else {
                cudaMemcpyAsync(dst, slc.p, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
            }
        } else {   // a failed read leaves the cache, and must not feed stale weights.  moex (DSV41_BACKLOG #47): the record is
                   // read once more, into a bounce slot; a second failure zeroes the slot and ends the chunk (prompt_layer)
            fprintf(stderr, "strata-x: the prompt stream: an O_DIRECT read of layer %d expert %d failed; reading it again\n", en.l,
                    en.e);
            g.m.prompt_keep_drop(ci);
            if (unp) g.m.ssd_release(ci);
            const int b = acquire_sync_bounce(g, pf, en.l, en.e);
            if (b < 0) {
                g.read_failed.store(1 + key);
                cudaMemsetAsync(dst, 0, l.fmt.bytes, g.cs);
            } else {
                cudaEventSynchronize(g.rbounce_ev[b]);   // its previous copy has left it
                std::string rerr;
                const int64_t e = en.e;
                g.m.ctr('b', key);   // (moex, STRATA_DSV41_CACHE_TRACE: read again, into a bounce slot)
                if (g.m.rec_read(en.l, &e, 1, &g.rbounce[b], rerr)) {
                    cudaMemcpyAsync(dst, g.rbounce[b], l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
                } else {
                    g.read_failed.store(1 + key);
                    cudaMemsetAsync(dst, 0, l.fmt.bytes, g.cs);
                }
                cudaEventRecord(g.rbounce_ev[b], g.cs);
            }
        }
    } else if (const uint8_t* rc = g.m.on_ssd(key) ? g.m.ssd_cached(key, true, &rc_unpinned, &rc_hold_slot) : nullptr; rc) {   // DeepSeek-V4.1's SSD tier: a
        if (rc_unpinned) {
            h2d_unpinned(g, dst, rc, l.fmt.bytes);   // unpinned Tier-2b staged via pinned ubounce
            if (rc_hold_slot >= 0) g.m.ssd_release(rc_hold_slot);
        } else {
            cudaMemcpyAsync(dst, rc, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);   // record the decode read lately, from its cache slot
        }
    } else if (g.m.on_ssd(key)) {   // ... else the record read ahead into a pinned bounce slot (O_DIRECT), then the copy
        int b;
        bool ok;
        if (!pf.q.empty() && pf.q.front().idx == idx) {
            b = pf.q.front().b;
            g.m.rio->io->wait(pf.q.front().h);
            ok = pf.q.front().h->error.load() == 0;
            pf.q.pop_front();
            if (b >= 0 && (size_t) b < pf.bounce_held.size()) pf.bounce_held[(size_t) b] = 0;
        } else {   // not read ahead (the read-ahead takes every SSD entry in order; kept for safety): one read now
            g.m.rio->prompt_sync.fetch_add(1, std::memory_order_relaxed);
            b = acquire_sync_bounce(g, pf, en.l, en.e);
            if (b < 0) {
                g.read_failed.store(1 + key);
                cudaMemsetAsync(dst, 0, l.fmt.bytes, g.cs);
                return;
            }
            cudaEventSynchronize(g.rbounce_ev[b]);   // its previous copy has left it
            std::string err;
            const int64_t e = en.e;
            g.m.ctr('b', key);   // (moex, STRATA_DSV41_CACHE_TRACE)
            ok = g.m.rec_read(en.l, &e, 1, &g.rbounce[b], err);
        }
        if (!ok) {   // moex (DSV41_BACKLOG #47): once more; a second failure zeroes the slot (no stale weights) and ends the chunk
            fprintf(stderr, "strata-x: the prompt stream: an O_DIRECT read of layer %d expert %d failed; reading it again\n", en.l,
                    en.e);
            std::string rerr;
            const int64_t e = en.e;
            g.m.ctr('b', key);   // (moex, STRATA_DSV41_CACHE_TRACE: read again)
            if (!g.m.rec_read(en.l, &e, 1, &g.rbounce[b], rerr)) {
                g.read_failed.store(1 + key);
                memset(g.rbounce[b], 0, l.fmt.bytes);
            }
        }
        cudaMemcpyAsync(dst, g.rbounce[b], l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
        cudaEventRecord(g.rbounce_ev[b], g.cs);
    } else {   // in place in the GGUF mapping: the three slices
        cudaMemcpyAsync(dst, sr.g, l.sg, cudaMemcpyHostToDevice, g.cs);
        cudaMemcpyAsync(dst + l.fmt.up_off, sr.u, l.su, cudaMemcpyHostToDevice, g.cs);
        cudaMemcpyAsync(dst + l.fmt.down_off, sr.d, l.sd, cudaMemcpyHostToDevice, g.cs);
    }
    cudaEventRecord(g.copied[(size_t) sl], g.cs);
    g.live[(size_t) sl] = 1;
    drop_before(g, pf, idx + 1);   // a record read ahead for this entry that the branches above did not take (none expected)
}

/// The read-ahead's next records from `from` on: SSD entries that issue_entry will read (not in RAM, not in the SSD cache,
/// routed when the chunk is gated), while the queue has room and the routing is known.  `block` = false (the ring is full):
/// only into bounce slots whose copy has landed - a copy queued behind the full ring waits for the consumer.
void read_ahead(Stage& g, Stream& str, Prefetch& pf, size_t from, bool block) {
    if (!g.m.rio) return;
    const int64_t E = g.hp.n_expert;
    if (pf.next < from) pf.next = from;
    // moex (DSV41_PLAN §59 P5), STRATA_DSV41_DEEP_AHEAD=1: the reads into SSD cache slots (PROMPT_KEEP) are not held to the
    // bounce slots' count - only the bounce reads are (a slot is reused round by round), and the queue to 4 x that: the drive
    // keeps reading while the ring is full.  The same records, the same slots: exact
    static const bool deep = ssd_policy::ssd_env("DEEP_AHEAD") && ssd_policy::ssd_env("DEEP_AHEAD")[0] == '1';
    // (§63: in a one-window call, whose read-ahead may take held cache slots past the share, the queue to 16 x)
    const bool deep_stage = g.m.rio->deep_cap > 0 && (g.m.rio->deep_le < 0 || g.lb < g.m.rio->deep_le);
    const size_t qmax = deep ? (deep_stage ? 16 : 4) * g.rbounce.size() : g.rbounce.size();
    const size_t seq_lim = str.wave_mode ? str.wave_pushed.load(std::memory_order_acquire) : str.seq.size();
    while (pf.q.size() + 1 < qmax && pf.next < seq_lim) {
        if (g.m.eg_hold()) break;   // moex (#76, §64): the engram's reads first
        if (str.have && (*str.have)[pf.next]) {   // moex (§33): in the ring from an earlier chunk
            ++pf.next;
            continue;
        }
        if (pf.inc_pre_idx[pf.next % (size_t) g.ring_n] == (int64_t) pf.next || pf.inc_io.count(pf.next)) {
            ++pf.next;
            continue;
        }
        const Stream::Entry& en = str.seq[pf.next];
        if (!pf.m5_io.empty() && pf.m5_io.count((int64_t) en.l * E + en.e)) {
            ++pf.next;
            continue;
        }
        int64_t gate_upto = -1;   // (moex, KEEP_DONE: the routing the gate saw - a read past it was issued after its layer's routing)
        if (str.gate) {
            const int64_t known = gate_upto = str.routed_upto.load(std::memory_order_acquire);
            if (known < en.l) {   // the layer's routing is not known yet: wait for it - or, a long chunk (Stream::spec), read
                // the next layer's records before it - or the stream's first layer's (§59 P15)
                if (!(str.spec && en.l == known + 1) && en.l != str.first_l) break;
            } else if (!str.routed[(size_t) en.l * E + en.e]) {
                ++pf.next;
                continue;
            }
        }
        const int64_t key = (int64_t) en.l * E + en.e;
        if (g.m.lend_buf_ptr(key) || (en.l == pf.lm_gl && pf.lm_b.count(en.e))) {   // already in lend buffer or LM_GUESS bounce
            ++pf.next;
            continue;
        }
        if (g.m.on_ssd(key) && g.m.rio->keep_on) {   // STRATA_DSV41_PROMPT_KEEP: into a cache slot while the prompt's share lasts
            // (§41: its routing count - moex: none from a gated window, as from an ungated one)
            // (opt-in STRATA_SSD_KEEP_DONE_LM=1: a single-window layer-major call passes it, as a chunk-major gated window does -
            // PROMPT_KEEP_DONE's admission then sees it, and so does a cached record's strong-cache recency)
            static const bool keep_done_lm = ssd_policy::ssd_env_flag("KEEP_DONE_LM", false);
            const bool gate_known = str.gate && str.routed_upto.load(std::memory_order_acquire) >= en.l;
            const bool known = gate_known && !str.lm_gate;
            const int cnt_arg = (known || (keep_done_lm && str.one_piece && gate_known)) ? str.routed[(size_t) en.l * E + en.e] : 0;
            const int ci = g.m.prompt_keep_slot(key, cnt_arg,
                                                 known ? str.rows.load(std::memory_order_relaxed) : 0, -1,
                                                 str.one_piece && gate_upto >= en.l, false, str.no_evict, str.have != nullptr);
            if (ci >= 0) {
                pf.q.push_back({pf.next, -1 - ci, g.m.rio->cs[(size_t) ci].h});
                ++pf.next;
                continue;
            }
            if (ci == -2) {   // cached already: issue_entry copies it from its slot
                ++pf.next;
                continue;
            }
        }
        bool need_bounce = g.m.on_ssd(key);
        if (need_bounce && !g.m.rio->keep_on) {
            if (g.m.rio->elastic_on) {
                std::lock_guard<std::mutex> lk(g.m.rio->mu);   // elastic watchdog may trim rio->where mid-prompt
                need_bounce = !g.m.rio->where.count(key);
            } else {
                need_bounce = !g.m.rio->where.count(key);
            }
        }
        if (need_bounce) {
            const size_t avail_b = g.rbounce.size() > pf.lm_b.size() ? g.rbounce.size() - pf.lm_b.size() : 0;
            if (pf.bounces() + 1 >= avail_b) break;   // leave 1 spare slot for sync/retry; every other available slot holds a read in flight
            const int b = take_free_bounce(g, pf, block);
            if (b < 0) break;
            if (cudaEventQuery(g.rbounce_ev[b]) != cudaSuccess) {   // its previous copy has not left it yet
                cudaGetLastError();
                idle_turn(g, pf, &Engine::Impl::RecordIo::us_bounce, [&] { cudaEventSynchronize(g.rbounce_ev[b]); });
            }
            pf.bounce_held[(size_t) b] = 1;
            g.m.ctr('b', key);   // (moex, STRATA_DSV41_CACHE_TRACE: a prompt's read into a bounce slot - not kept)
            pf.q.push_back({pf.next, b, g.m.rec_submit(en.l, en.e, g.rbounce[b])});
        }
        ++pf.next;
    }
}

/// moex (DSV41_PLAN §62), STRATA_DSV41_PROMPT_GUESS=N (opt-in; 0 off): the largest number of a layer's drive records a gated
/// chunk's issuer reads into SSD cache slots on the layer's guessed routing (Stage::moe_prompt's guess, one layer before)
/// while the routing comes - the drive is idle then.  Only with PROMPT_KEEP: a record read so stays in its slot, the
/// routing's read of it waits for that read (ssd_cached), and one it does not route stays cached.  Exact: where a record is
/// read from changes no result
int prompt_guess() {
    static const int v = [] {
        const char* e = ssd_policy::ssd_env("PROMPT_GUESS");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}
/// ... STRATA_DSV41_PROMPT_GUESS_HOT=D: such a read past the prompt's share takes the least recently used slot when D x its
/// guessed rows >= the chunk's rows (PROMPT_HOT's rule with its own divisor; unset: PROMPT_HOT's)
int prompt_guess_hot() {
    static const int v = [] {
        const char* e = ssd_policy::ssd_env("PROMPT_GUESS_HOT");
        return e ? std::max(0, std::atoi(e)) : -1;
    }();
    return v;
}

/// ... the reads, once the guess for layer L has landed and the drive has none of the stage's reads: the layer's experts
/// outside VRAM, the RAM copy and the SSD cache that two or more of the chunk's rows were guessed to - the N most guessed,
/// read in the order the MoE takes them (by id)
void guess_reads(Stage& g, Stream& str, const Prefetch& pf, int L) {
    if (prompt_guess() <= 0 || !g.m.rio || !g.m.rio->keep_on || str.guess_l == L) return;
    if (!pf.idle()) return;   // only once the layer before has every read landed: the drive idle, nothing to delay
    if (g.m.eg_hold()) return;   // (#76, §64: the engram's reads first)
    const int b = L & 1, E = (int) g.hp.n_expert;
    std::vector<int32_t> votes((size_t) E, 0);
    int rows = 0;
    {
        std::lock_guard<std::mutex> lk(g.gs_mu);
        if (g.gs_for[b] != L || g.gs_str[b] != &str) return;
        if (cudaEventQuery(g.gs_ev[b]) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        rows = g.gs_rows[b];
        const int32_t* gh = g.gs_hb[b];
        for (int i = 0; i < rows * (int) g.hp.n_used; ++i)
            if (gh[i] >= 0 && gh[i] < E) votes[(size_t) gh[i]]++;
    }
    str.guess_l = L;
    str.guess_e.clear();
    std::vector<int> cand;
    {
        std::lock_guard<std::mutex> lk(g.m.rio->mu);
        for (size_t i = str.start[(size_t) L]; i < str.start[(size_t) L + 1]; ++i) {
            const int e = str.seq[i].e;
            const int64_t key = (int64_t) L * E + e;
            if (votes[(size_t) e] >= 2 && !(str.have && (*str.have)[i]) && !g.m.src(key).pinned && !g.m.lend_buf_ptr(key) &&
                g.m.on_ssd(key) && !g.m.rio->where.count(key))
                cand.push_back(e);
        }
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int c) { return votes[(size_t) a] > votes[(size_t) c]; });
    if ((int) cand.size() > prompt_guess()) cand.resize((size_t) prompt_guess());
    std::sort(cand.begin(), cand.end());   // (the stream's order: the MoE's groups go by expert id)
    for (int e : cand)
        if (g.m.prompt_keep_slot((int64_t) L * E + e, votes[(size_t) e], rows, prompt_guess_hot(), false, true, str.no_evict,
                                 false) >= 0)
            str.guess_e.push_back(e);
    str.guess_read += (int64_t) str.guess_e.size();
}

/// Opt-in STRATA_DSV41_LM_GUESS=N (0: off, requires PROMPT_KEEP): during a gated layer-major window's (or deferred tails')
/// per-layer routing wait, pre-reads up to N uncached top-profile SSD experts of that layer (1 read in flight at a time,
/// paced across the routing wait).  Exact when route bias is off (where a record is read from changes no result; falls back
/// to bounce slots when the SSD cache cannot admit a guess); with route bias on, guesses use bounce slots instead of SSD cache
/// slots (preventing unrouted cache pollution), so routed guesses bypass prompt-cache admission and time-paced guesses can
/// still shift cache residency, later routing, and outputs across runs.
int lm_guess() {
    static const int v = [] {
        const char* e = ssd_policy::ssd_env("LM_GUESS");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}

/// Shared eligibility predicate for gating deferred tails (STRATA_DSV41_WINDOW_GATE=1) and matching TAIL_AHEAD pin-only.
bool tail_gate_eligible(const Stage& gl, bool check_mode) {
    return window_gate() && gl.hp.v41 && gl.m.rio && !gl.image_batch && !gl.img_mix && !gl.m.rec && !gl.lw_off &&
           (!check_mode || (!gl.cpu_moe && !gl.share));
}

/// Opt-in STRATA_DSV41_PIC_NO_EVICT=1 (0: off): avoid evicting cached experts during image-dominant prompt streams.
bool pic_no_evict() {
    static const bool v = std::getenv("STRATA_DSV41_PIC_NO_EVICT") && std::getenv("STRATA_DSV41_PIC_NO_EVICT")[0] == '1';
    return v;
}

/// Opt-in STRATA_DSV41_ROUTE_BIAS_REFRESH=1 (0: off): rebuild the prompt route-bias table partway through a prompt
/// (between layer-major windows, before deferred tails, and after prompt_keep_reset).  Changes routing and outputs;
/// window-to-window refresh may vary across runs when concurrent stages share cache pools.
bool route_bias_refresh() {
    static const bool v = ssd_policy::ssd_env("ROUTE_BIAS_REFRESH") && ssd_policy::ssd_env("ROUTE_BIAS_REFRESH")[0] == '1';
    return v;
}

int64_t image_span_overlap(const std::vector<ImageSpan>& spans, int64_t pos0, int T) {
    int64_t img_rows = 0;
    const int64_t p_end = pos0 + T;
    for (const ImageSpan& im : spans) {
        const int64_t lo = std::max(pos0, im.start), hi = std::min(p_end, im.start + im.n);
        if (hi > lo) img_rows += hi - lo;
    }
    return img_rows;
}

template <class EachSpan>
bool stream_pic_no_evict(const Stage& g, EachSpan&& each_span) {
    if (!pic_no_evict()) return false;
    if (g.image_batch) return true;
    if (!g.img_mix || g.m.img.empty()) return false;
    int64_t tot_rows = 0, img_rows = 0;
    each_span([&](int64_t pos0, int T) {
        tot_rows += T;
        img_rows += image_span_overlap(g.m.img, pos0, T);
    });
    return tot_rows > 0 && img_rows * 2 >= tot_rows;
}

bool lead_trace_env_on() {
    static const bool on = [] {
        const char* a = ssd_policy::ssd_env("LEAD_TRACE");   // (either of its names, as Engine::Impl::lead_trace reads it)
        const char* b = ssd_policy::ssd_env("LEAD_SEQ");
        return (a && a[0] != '\0') || (b && b[0] != '\0');
    }();
    return on;
}

/// Enqueue single-piece gated routing onto `g.s` (optional mix_in cache write + async D2H to `dst_h_ids`).
bool route_gated_enqueue(Stage& g, int64_t il, int c, int T, int32_t* dst_h_ids, bool d2h_on_s2, cudaEvent_t done_ev,
                         bool acc_smark, float* dst_cur, float* dst_coef, float* dst_cpre_post, std::string& err) {
    const int kk = (int) g.hp.n_used, n = (int) g.hp.n_embd;
    const size_t hcn = (size_t) g.hp.hc * (size_t) n;
    const Layer& l = g.L[(size_t) il];
    const int Rk = T * kk;
    if (g.hp.v41 && g.cpre && g.lw_cpre)
        cudaMemcpyAsync(g.lw_cpre, g.cpre, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
    for (int b0 = 0; b0 < T; b0 += g.SB) {
        const int tn = std::min(g.SB, T - b0);
        g.mix_in((int) il, tn, g.R + (size_t) b0 * hcn, g.cur + (size_t) b0 * n, g.coef + (size_t) b0 * 24, false);
    }
    if (dst_cur) {
        cudaMemcpyAsync(dst_cur, g.cur, (size_t) T * (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
        if (dst_coef)
            cudaMemcpyAsync(dst_coef, g.coef, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
        if (g.hp.v41 && g.cpre && dst_cpre_post)
            cudaMemcpyAsync(dst_cpre_post, g.cpre, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
    }
    if (g.hp.v41 && g.cpre && g.lw_cpre)
        cudaMemcpyAsync(g.cpre, g.lw_cpre, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
    if (!g.sync_check("FFN norm", (int) il, err) || !g.nan_check("FFN norm", (int) il, g.cur, (size_t) T * n, err))
        return false;
    g.gemv_dt(l.gate_inp, g.cur, g.router, n, (int) l.gate_inp.n_out(), T);
    g.route((int) il, T, g.d_toks, g.m.prompt_pen_for(il));
    g.strong_mark((int) il, T, acc_smark);
    if (!g.sync_check("MoE routing", (int) il, err)) return false;
    const size_t slice = (size_t) c * (size_t) g.lw_cap * (size_t) kk;
    cudaMemcpyAsync(g.lw_ids + slice, g.ids, (size_t) Rk * sizeof(int32_t), cudaMemcpyDeviceToDevice, g.s);
    cudaMemcpyAsync(g.lw_wts + slice, g.wts, (size_t) Rk * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
    if (d2h_on_s2 && g.s2 && g.fork_ev && done_ev) {
        cudaEventRecord(g.fork_ev, g.s);
        cudaStreamWaitEvent(g.s2, g.fork_ev, 0);
        cudaMemcpyAsync(dst_h_ids, g.lw_ids + slice, (size_t) Rk * sizeof(int32_t), cudaMemcpyDeviceToHost, g.s2);
        cudaEventRecord(done_ev, g.s2);
    } else {
        cudaMemcpyAsync(dst_h_ids, g.ids, (size_t) Rk * sizeof(int32_t), cudaMemcpyDeviceToHost, g.s);
        if (done_ev) cudaEventRecord(done_ev, g.s);
    }
    return true;
}

/// Validate landed host routing IDs, accumulate `cnt`, and publish incrementally to `inc_str` when set.
bool route_gated_publish_ids(Stage& g, int64_t il, int T, const int32_t* ids_h, std::vector<int32_t>& cnt, Stream* inc_str,
                             std::string& err) {
    const int E = (int) g.hp.n_expert, kk = (int) g.hp.n_used;
    const int Rk = T * kk;
    for (int i = 0; i < Rk; ++i) {
        const int e = ids_h[i];
        if (e < 0 || e >= E) return g.m.fail(err, "router produced expert " + std::to_string(e));
        ++cnt[(size_t) e];
    }
    if (inc_str && inc_str->routed_inc) {
        const size_t base = (size_t) il * (size_t) E;
        for (int e = 0; e < E; ++e) {
            const int32_t ce = cnt[(size_t) e];
            if (ce <= 0) continue;
            if (inc_str->routed_cnt)
                inc_str->routed_cnt[base + (size_t) e].store((uint32_t) ce, std::memory_order_relaxed);
            inc_str->routed_inc[base + (size_t) e].store(1, std::memory_order_release);
        }
        if (inc_str->routed_rows)   // after its counts: who reads the rows first never sees fewer counts than they gave
            inc_str->routed_rows[(size_t) il].fetch_add((uint32_t) T, std::memory_order_release);
        inc_str->routed_partial_l.store(il, std::memory_order_release);
        inc_str->routed_chunks.fetch_add(1, std::memory_order_release);
    }
    return true;
}

/// Single-piece gated routing (synchronous fallback for sync_check / lead_trace / no lw_h_ids).
bool route_gated_chunk(Stage& g, int64_t il, int c, int T, std::vector<int32_t>& cnt, Stream* inc_str,
                       const char* fail_msg, std::string& err, float* dst_cur = nullptr, float* dst_coef = nullptr,
                       float* dst_cpre_post = nullptr) {
    const int kk = (int) g.hp.n_used;
    const Layer& l = g.L[(size_t) il];
    const size_t slice = (size_t) c * (size_t) g.lw_cap * (size_t) kk;
    int32_t* dst_h = g.lw_h_ids ? (g.lw_h_ids + slice) : g.h_ids;
    if (!route_gated_enqueue(g, il, c, T, dst_h, false, g.ev, false, dst_cur, dst_coef, dst_cpre_post, err)) return false;
    const auto tw = clk::now();
    if (cudaEventSynchronize(g.ev) != cudaSuccess) return g.m.fail(err, fail_msg);
    if (inc_str) inc_str->h_grp_pend = false;
    g.st.ms_prefill_wait += ms_since(tw);
    g.strong_take();
    g.m.lead_trace(il, T, kk, dst_h, g.router, l.probs_b, g.s, g.di);
    return route_gated_publish_ids(g, il, T, dst_h, cnt, inc_str, err);
}

/// Shared gated-routing pass for Stage::prompt_window and Stage::prompt_tails: runs each piece's FFN pre-mix,
/// router, and top-k into lw_ids/lw_wts/lw_h_ids (single batched D2H sync across all pieces), runs optional
/// `before_pub(cnt)` (e.g. V4.1 PROMPT_CPU_SHARE), then publishes the union to `str`.
template <class BindPiece, class MixPtrs, class BeforePub>
bool route_gated_group(Stage& g, int64_t il, int count, Stream& str, const char* fail_msg, BindPiece&& bind_piece,
                       MixPtrs&& mix_ptrs, BeforePub&& before_pub, std::string& err) {
    const auto tr = clk::now();
    const int E = (int) g.hp.n_expert, kk = (int) g.hp.n_used;
    std::vector<int32_t> cnt((size_t) E, 0);
    int rows = 0;
    if (!g.m.last_ring_only(il)) {
        const bool batch_sync = g.lw_h_ids != nullptr && !g.m.sync_check && !lead_trace_env_on();
        if (batch_sync) {
            std::vector<int> c_T((size_t) count, 0);
            bool any_enq = false;
            for (int c = 0; c < count; ++c) {
                const int T = bind_piece(c);
                c_T[(size_t) c] = T;
                if (T <= 0) continue;
                float *dc = nullptr, *dco = nullptr, *dcp = nullptr;
                mix_ptrs(c, dc, dco, dcp);
                const size_t slice = (size_t) c * (size_t) g.lw_cap * (size_t) kk;
                if (!route_gated_enqueue(g, il, c, T, g.lw_h_ids + slice, false, nullptr, any_enq, dc, dco, dcp, err))
                    return false;
                any_enq = true;
                rows += T;
            }
            if (any_enq) {
                cudaEventRecord(g.ev, g.s);
                const auto tw = clk::now();
                if (cudaEventSynchronize(g.ev) != cudaSuccess) return g.m.fail(err, fail_msg);
                str.h_grp_pend = false;
                g.st.ms_prefill_wait += ms_since(tw);
                g.strong_take();
                for (int c = 0; c < count; ++c) {
                    if (c_T[(size_t) c] <= 0) continue;
                    const size_t slice = (size_t) c * (size_t) g.lw_cap * (size_t) kk;
                    if (!route_gated_publish_ids(g, il, c_T[(size_t) c], g.lw_h_ids + slice, cnt, nullptr, err)) return false;
                }
            }
        } else {
            for (int c = 0; c < count; ++c) {
                const int T = bind_piece(c);
                if (T <= 0) continue;
                float *dc = nullptr, *dco = nullptr, *dcp = nullptr;
                mix_ptrs(c, dc, dco, dcp);
                if (!route_gated_chunk(g, il, c, T, cnt, nullptr, fail_msg, err, dc, dco, dcp)) return false;
                str.h_grp_pend = false;
                rows += T;
            }
        }
        before_pub(cnt);
    }
    gate_publish(str, il, cnt, rows);
    g.st.ms_prefill_moe += ms_since(tr);
    return true;
}

/// Mistral 5 Shortcut MoE lookahead routing for layer `il` on chunk `c`: reads pre-mixer `g.R` (identical to the end of
/// layer `il - 1`) directly into `g.m5_sc_x` without touching attention, writes lw_ids/lw_wts in ping-pong half `half_idx`,
/// caches host ids in `dst_h_ids`, updates `cnt`, and publishes newly routed experts incrementally to `inc_str->routed_inc`.
bool route_m5_shortcut_chunk(Stage& g, int64_t il, int c, int K, int T, int half_idx, std::vector<int32_t>& cnt,
                             int32_t* dst_h_ids, Stream* inc_str, std::string& err) {
    const int E = (int) g.hp.n_expert, kk = (int) g.hp.n_used, n = (int) g.hp.n_embd;
    const size_t hcn = (size_t) g.hp.hc * (size_t) n;
    const Layer& l = g.L[(size_t) il];
    const int Rk = T * kk;
    for (int b0 = 0; b0 < T; b0 += g.SB) {
        const int tn = std::min(g.SB, T - b0);
        m5_wide_read_rms(g.R + (size_t) b0 * hcn, l.m5_sc_wr_read.f(), l.m5_sc_norm.f(), g.m5_sc_x + (size_t) b0 * n,
                         tn, n, (int) g.hp.hc, g.hp.rms_eps, g.s);
    }
    if (!g.sync_check("MoE shortcut norm", (int) il, err)) return false;
    g.gemv_dt(l.gate_inp, g.m5_sc_x, g.router, n, (int) l.gate_inp.n_out(), T);
    g.route((int) il, T, g.d_toks, g.m.prompt_pen_for(il));
    g.strong_mark((int) il, T);
    if (!g.sync_check("MoE routing", (int) il, err)) return false;
    const size_t slice = ((size_t) half_idx * (size_t) K + (size_t) c) * (size_t) g.lw_cap * (size_t) kk;
    cudaMemcpyAsync(g.lw_ids + slice, g.ids, (size_t) Rk * sizeof(int32_t), cudaMemcpyDeviceToDevice, g.s);
    cudaMemcpyAsync(g.lw_wts + slice, g.wts, (size_t) Rk * sizeof(float), cudaMemcpyDeviceToDevice, g.s);
    cudaMemcpyAsync(g.h_ids, g.ids, (size_t) Rk * sizeof(int32_t), cudaMemcpyDeviceToHost, g.s);
    cudaEventRecord(g.ev, g.s);
    const auto tw = clk::now();
    if (cudaEventSynchronize(g.ev) != cudaSuccess)
        return g.m.fail(err, "mistral5 layer-major lookahead routing readback failed");
    if (inc_str) inc_str->h_grp_pend = false;
    g.st.ms_prefill_wait += ms_since(tw);
    g.strong_take();
    if (dst_h_ids) std::memcpy(dst_h_ids, g.h_ids, (size_t) Rk * sizeof(int32_t));
    if (!g.image_batch && !g.img_mix) g.m.lead_trace(il, T, kk, g.h_ids, g.router, l.probs_b, g.s, g.di);
    for (int i = 0; i < Rk; ++i) {
        const int e = g.h_ids[i];
        if (e < 0 || e >= E) return g.m.fail(err, "router produced expert " + std::to_string(e));
        ++cnt[(size_t) e];
    }
    if (inc_str && inc_str->routed_inc) {
        const size_t base = (size_t) il * (size_t) E;
        for (int e = 0; e < E; ++e) {
            const int32_t ce = cnt[(size_t) e];
            if (ce <= 0) continue;
            if (inc_str->routed_cnt)
                inc_str->routed_cnt[base + (size_t) e].store((uint32_t) ce, std::memory_order_relaxed);
            inc_str->routed_inc[base + (size_t) e].store(1, std::memory_order_release);
        }
        if (inc_str->routed_rows)   // after its counts (route_gated_publish_ids)
            inc_str->routed_rows[(size_t) il].fetch_add((uint32_t) T, std::memory_order_release);
        inc_str->wave_pre_l.store((int) il, std::memory_order_release);
        inc_str->routed_chunks.fetch_add(1, std::memory_order_release);
    }
    return true;
}

void lm_guess_clear_bounce(Stage& g, Prefetch& pf) {
    for (auto& kv : pf.lm_b) {
        g.m.rio->io->cancel(kv.second.h);
        g.m.rio->io->wait(kv.second.h);
        if (kv.second.b >= 0 && (size_t) kv.second.b < pf.bounce_held.size()) pf.bounce_held[(size_t) kv.second.b] = 0;
    }
    pf.lm_b.clear();
}

void lm_guess_step(Stage& g, Stream& str, Prefetch& pf, int L) {
    const int cap = lm_guess();
    if (cap <= 0 || !str.lm_gate || !g.m.rio || !g.m.rio->keep_on) return;
    if (g.m.eg_hold()) return;
    if (const dsv41::DriveGuard* gd = dsv41::DriveGuard::get(); gd && gd->engaged()) return;
    const int E = (int) g.hp.n_expert;
    if (pf.lm_gl != L) {
        if (!pf.q.empty() && !pf.idle()) return;   // wait for prior layer's demand reads to finish before building guesses
        lm_guess_clear_bounce(g, pf);
        pf.lm_gl = L;
        pf.lm_cand.clear();
        pf.lm_cand_pos = 0;
        pf.lm_e.clear();
        pf.lm_last_sub = clk::time_point{};
        if (g.m.prior_rank.size() < (size_t) ((L + 1) * E)) return;
        // Restrict candidates to the hottest 65% of layer L in --expert-profile so we skip the cold tail avoided by route bias
        std::vector<std::pair<int32_t, int>> layer_ranks;
        layer_ranks.reserve((size_t) E);
        for (int e = 0; e < E; ++e) {
            const int32_t pr = g.m.prior_rank[(size_t) L * E + e];
            if (pr >= 0) layer_ranks.push_back({pr, e});
        }
        if (layer_ranks.empty()) return;
        std::sort(layer_ranks.begin(), layer_ranks.end());
        const size_t hot_n = std::max<size_t>(1, (size_t) E * 65 / 100);
        if (layer_ranks.size() > hot_n) layer_ranks.resize(hot_n);
        std::vector<int32_t> hot_rank((size_t) E, -1);
        for (size_t r = 0; r < layer_ranks.size(); ++r) hot_rank[(size_t) layer_ranks[r].second] = (int32_t) r;
        std::vector<std::pair<int32_t, int>> cand;
        {
            std::lock_guard<std::mutex> lk(g.m.rio->mu);
            for (size_t i = str.start[(size_t) L]; i < str.start[(size_t) L + 1]; ++i) {
                const int e = str.seq[i].e;
                if (hot_rank[(size_t) e] < 0) continue;
                const int64_t key = (int64_t) L * E + e;
                if (!(str.have && (*str.have)[i]) && !g.m.src(key).pinned && !g.m.lend_buf_ptr(key) &&
                    g.m.on_ssd(key) && !g.m.rio->where.count(key))
                    cand.push_back({hot_rank[(size_t) e], e});
            }
        }
        std::sort(cand.begin(), cand.end());
        if ((int) cand.size() > cap) cand.resize((size_t) cap);
        pf.lm_cand.reserve(cand.size());
        for (const auto& kv : cand) pf.lm_cand.push_back(kv.second);
    }
    if (pf.lm_cand_pos >= pf.lm_cand.size()) return;
    if (pf.lm_inflight_h && !pf.lm_inflight_h->done.load(std::memory_order_acquire)) return;
    const double pace_ms = std::clamp(pf.lm_gate_ms / (double) (pf.lm_cand.size() + 1), 40.0, 280.0);
    if (pf.lm_last_sub.time_since_epoch().count() > 0 && ms_since(pf.lm_last_sub) < pace_ms) return;
    while (pf.lm_cand_pos < pf.lm_cand.size()) {
        const int e = pf.lm_cand[pf.lm_cand_pos];
        const int64_t key = (int64_t) L * E + e;
        if (!g.m.route_pen) {
            const int ci = g.m.prompt_keep_slot(key, 0, 0, -1, false, true, str.no_evict, str.have != nullptr);
            if (ci == -2) {
                ++pf.lm_cand_pos;
                continue;   // already cached
            }
            if (ci >= 0) {
                ++pf.lm_cand_pos;
                std::lock_guard<std::mutex> lk(g.m.rio->mu);
                pf.lm_inflight_h = g.m.rio->cs[(size_t) ci].h;
                pf.lm_e.push_back(e);
                ++pf.lm_read;
                pf.lm_last_sub = clk::now();
                return;
            }
        }
        if (pf.lm_b.size() < g.rbounce.size() / 2 && pf.lm_b.size() + pf.bounces() + 1 < g.rbounce.size()) {
            if (pf.bounce_held.empty()) pf.bounce_held.assign(g.rbounce.size(), 0);
            const int b = take_free_bounce(g, pf, false);
            if (b < 0) {
                pf.lm_last_sub = clk::now();   // pace retries when all bounce slots are busy
                return;
            }
            ++pf.lm_cand_pos;
            pf.bounce_held[(size_t) b] = 1;
            g.m.rio->rec_reads.fetch_add(1, std::memory_order_relaxed);
            g.m.ctr('b', key);
            auto h = g.m.rec_io(L, e, g.rbounce[b], dsv41::IoClass::Ahead);
            pf.lm_b[e] = {b, h};
            pf.lm_inflight_h = h;
            pf.lm_e.push_back(e);
            ++pf.lm_read;
            pf.lm_last_sub = clk::now();
            return;
        }
        pf.lm_last_sub = clk::now();   // pace retries when neither cache nor bounce has room
        return;
    }
}

void lm_guess_finish(Stage& g, Stream& str, Prefetch& pf, int L) {
    if (pf.lm_gl != L || pf.lm_done_l == L) return;
    pf.lm_done_l = L;
    const int E = (int) g.hp.n_expert;
    for (int e : pf.lm_e) pf.lm_used += str.routed[(size_t) L * E + e] > 0;
    pf.lm_e.clear();
    for (auto it = pf.lm_b.begin(); it != pf.lm_b.end();) {
        if (!str.routed[(size_t) L * E + it->first]) {
            g.m.rio->io->cancel(it->second.h);
            g.m.rio->io->wait(it->second.h);
            if (it->second.b >= 0 && (size_t) it->second.b < pf.bounce_held.size())
                pf.bounce_held[(size_t) it->second.b] = 0;
            it = pf.lm_b.erase(it);
        } else {
            g.m.rio->io->promote(it->second.h);
            ++it;
        }
    }
    pf.lm_inflight_h.reset();
}

/// Opt-in STRATA_DSV41_RAM_AHEAD=N: gated chunks of >= N tokens pre-copy RAM-cached experts of the next layer into free
/// GPU ring slots while waiting for that layer's routing (zero SSD reads; exact when route bias is off, though under route
/// bias its cache lookups refresh LRU/pins and can shift later routing).  0: off (default).
int64_t ram_ahead_min() {
    static const int64_t v = [] {
        const char* e = ssd_policy::ssd_env("RAM_AHEAD");
        return e ? std::max<int64_t>(0, std::atoll(e)) : (int64_t) 0;
    }();
    return v;
}

/// Copy an entry into ring slot `sl` ONLY if it is already resident in RAM (pinned copy, lend_buf, or SSD RAM cache);
/// never submits an SSD read or touches Prefetch. Returns true if copied into `sl`, false if not in RAM.
bool issue_ram_only(Stage& g, const Stream::Entry& en, int sl) {
    const Layer& l = g.L[(size_t) en.l];
    const int64_t key = (int64_t) en.l * g.hp.n_expert + en.e;
    const Engine::Impl::Src sr = g.m.src(key);
    const uint8_t* lp = sr.pinned ? nullptr : g.m.lend_buf_ptr(key);
    bool rc_unpinned = false;
    int rc_hold_slot = -1;
    const uint8_t* rc = (!sr.pinned && !lp && g.m.on_ssd(key)) ? g.m.ssd_cached(key, true, &rc_unpinned, &rc_hold_slot) : nullptr;
    if (!sr.pinned && !lp && !rc) return false;
    uint8_t* dst = g.ring + (size_t) sl * g.ring_stride;
    if (g.live[(size_t) sl]) cudaStreamWaitEvent(g.cs, g.used[(size_t) g.used_of[(size_t) sl]], 0);
    if (sr.pinned) {
        cudaMemcpyAsync(dst, sr.g, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
    } else if (lp) {
        h2d_unpinned(g, dst, lp, l.fmt.bytes);
        g.m.ctr('L', key);
        if (g.m.rio) g.m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (rc_unpinned) {
            h2d_unpinned(g, dst, rc, l.fmt.bytes);
            if (rc_hold_slot >= 0) g.m.ssd_release(rc_hold_slot);
        } else {
            cudaMemcpyAsync(dst, rc, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
        }
    }
    cudaEventRecord(g.copied[(size_t) sl], g.cs);
    g.live[(size_t) sl] = 1;
    return true;
}

/// Copy a landed incremental read (from SSD cache slot `< 0` or bounce slot `>= 0`) into ring slot `sl`.
/// Releases any unpinned cache hold or bounce-slot ownership; logs and returns false on I/O error so caller retries.
bool inc_copy_ready(Stage& g, Prefetch& pf, const Stream::Entry& en, int sl, int slot, bool ok) {
    const Layer& l = g.L[(size_t) en.l];
    uint8_t* dst = g.ring + (size_t) sl * g.ring_stride;
    if (slot < 0) {
        const int ci = -1 - slot;
        const bool unp = g.m.rio->cs[(size_t) ci].unpinned;
        if (!ok) {
            fprintf(stderr, "strata-x: the prompt stream: an O_DIRECT read of layer %d expert %d failed; reading it again\n",
                    en.l, en.e);
            g.m.prompt_keep_drop(ci);
            if (unp) g.m.ssd_release(ci);
            return false;
        }
        if (g.live[(size_t) sl]) cudaStreamWaitEvent(g.cs, g.used[(size_t) g.used_of[(size_t) sl]], 0);
        const auto& slc = g.m.rio->cs[(size_t) ci];
        if (unp) {
            h2d_unpinned(g, dst, slc.p, l.fmt.bytes);
            g.m.ssd_release(ci);
        } else {
            cudaMemcpyAsync(dst, slc.p, l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
        }
        cudaEventRecord(g.copied[(size_t) sl], g.cs);
        g.live[(size_t) sl] = 1;
        return true;
    }
    const int b = slot;
    if (!ok) {
        fprintf(stderr, "strata-x: the prompt stream: an O_DIRECT read of layer %d expert %d failed; reading it again\n",
                en.l, en.e);
        if ((size_t) b < pf.bounce_held.size()) pf.bounce_held[(size_t) b] = 0;
        return false;
    }
    if (g.live[(size_t) sl]) cudaStreamWaitEvent(g.cs, g.used[(size_t) g.used_of[(size_t) sl]], 0);
    cudaMemcpyAsync(dst, g.rbounce[b], l.fmt.bytes, cudaMemcpyHostToDevice, g.cs);
    cudaEventRecord(g.rbounce_ev[b], g.cs);
    cudaEventRecord(g.copied[(size_t) sl], g.cs);
    g.live[(size_t) sl] = 1;
    if ((size_t) b < pf.bounce_held.size()) pf.bounce_held[(size_t) b] = 0;
    return true;
}

/// Incremental STRATA_SSD_LM_ROUTE_AHEAD=1 issuer step while waiting for `str.routed_upto >= L`:
/// drains completed incremental reads and scans [k0, k1) only when new chunks routed, ring room opened,
/// Engram hold cleared, or a bounce/cache retry is pending (never re-touching already-cached keys).
bool inc_route_step(Stage& g, Stream& str, Prefetch& pf, int L) {
    if (!str.lm_route_ahead || !str.routed_inc || !g.m.rio) return false;
    if (str.routed_partial_l.load(std::memory_order_acquire) < L) return false;
    const int E = (int) g.hp.n_expert;
    const size_t k0 = str.start[(size_t) L], k1 = str.start[(size_t) L + 1];
    if (pf.inc_l != L) {
        pf.inc_l = L;
        pf.inc_chunks = 0;
        pf.inc_rlim = 0;
        pf.inc_eg_was_held = false;
        pf.inc_pending_retry = true;
        pf.inc_state.assign(k1 - k0, 0);
    }
    const size_t rlim = str.consumed.load(std::memory_order_acquire) + (size_t) g.ring_n;
    bool did = false;
    // before a copy is queued: false when the window's CPU share has the expert (its layer's stream then leaves it out)
    auto claim = [&](const Stream::Entry& x) {
        uint8_t was = 0;
        return !str.ring_ahead || str.ring_ahead[(size_t) L * (size_t) E + (size_t) x.e].compare_exchange_strong(
                                      was, 1, std::memory_order_acq_rel) || was == 1;
    };
    // Phase 1: drain landed incremental reads that now fit in the ring (O(inc_io.size()), no full scan)
    for (auto it = pf.inc_io.begin(); it != pf.inc_io.end();) {
        const size_t k = it->first;
        if (k >= k0 && k < k1 && k < rlim && it->second.h->done.load(std::memory_order_acquire)) {
            const bool ok = it->second.h->error.load() == 0;
            const int slot = it->second.slot;
            const Stream::Entry& en = str.seq[k];
            const int sl = (int) (k % (size_t) g.ring_n);
            it = pf.inc_io.erase(it);
            (void) claim(en);   // (copied even when the CPU has it: that lets go of what the read landed in)
            if (inc_copy_ready(g, pf, en, sl, slot, ok)) {
                pf.inc_pre_idx[sl] = (int64_t) k;
                pf.inc_state[k - k0] = 3;
                did = true;
            } else {
                pf.inc_state[k - k0] = 5;
            }
        } else {
            ++it;
        }
    }
    // Phase 2: scan [k0, k1) only when something changed (new chunk routed, ring advanced, eg_hold dropped, or retry pending)
    const uint32_t rc = str.routed_chunks.load(std::memory_order_acquire);
    const bool eg_h = g.m.eg_hold();
    if (rc == pf.inc_chunks && rlim == pf.inc_rlim && (!pf.inc_eg_was_held || eg_h) && !pf.inc_pending_retry) return did;
    bool need_retry = false;
    for (size_t k = k0; k < k1; ++k) {
        if (str.stop.load(std::memory_order_acquire)) return false;
        uint8_t& st = pf.inc_state[k - k0];
        if (st == 2 || st == 3 || st == 5) continue;
        if (str.have && (*str.have)[k]) {
            st = 3;
            continue;
        }
        const Stream::Entry& en = str.seq[k];
        if (st == 0 && !str.routed_inc[(size_t) L * (size_t) E + (size_t) en.e].load(std::memory_order_acquire)) continue;
        const int sl = (int) (k % (size_t) g.ring_n);
        if (pf.inc_pre_idx[sl] == (int64_t) k) {
            st = 3;
            continue;
        }
        if (st == 1) {   // already known in RAM: copy once ring room opens
            if (k < rlim) {
                if (claim(en) && issue_ram_only(g, en, sl)) {
                    pf.inc_pre_idx[sl] = (int64_t) k;
                    st = 3;
                    did = true;
                } else {
                    st = 5;   // evicted between check and copy: leave for issue_entry (or the CPU share's: not in the stream)
                }
            }
            continue;
        }
        const int64_t key = (int64_t) L * E + en.e;
        if (st == 4) {   // already in cache / in-flight from another stage (never re-call prompt_keep_slot)
            if (k < rlim) {
                if (g.m.ssd_has_nonblocking(key, true)) {
                    if (claim(en) && issue_ram_only(g, en, sl)) {
                        pf.inc_pre_idx[sl] = (int64_t) k;
                        st = 3;
                        did = true;
                    } else {
                        st = 5;
                    }
                } else {
                    need_retry = true;
                }
            }
            continue;
        }
        // st == 0: newly routed expert
        const bool in_ram_now = g.m.src(key).pinned || g.m.lend_buf_ptr(key) != nullptr ||
                                (g.m.on_ssd(key) && g.m.ssd_has_nonblocking(key, true));
        if (in_ram_now) {
            if (k < rlim) {
                if (claim(en) && issue_ram_only(g, en, sl)) {
                    pf.inc_pre_idx[sl] = (int64_t) k;
                    st = 3;
                    did = true;
                } else {
                    st = 5;
                }
            } else {
                st = 1;
            }
            continue;
        }
        if (!g.m.on_ssd(key)) {
            st = 5;   // non-SSD unpinned (mmap in-place): issue_entry copies slices directly
            continue;
        }
        if (eg_h) continue;   // wait for eg_hold to drop (inc_eg_was_held re-triggers scan)
        if (g.m.rio->keep_on) {
            // no routing count, as every read of a gated window (read_ahead); opt-in STRATA_SSD_ROUTE_AHEAD_COUNTS=1: the
            // counts of the chunks routed so far, which PROMPT_HOT, PROMPT_KEEP_DONE and PROMPT_LRU's strong recency then see.
            // Which records stay cached then follows how far the routing had come: with a route bias, so can the output
            static const bool live_counts = ssd_policy::ssd_env_flag("ROUTE_AHEAD_COUNTS", false);
            const bool lc = live_counts && str.routed_cnt && str.routed_rows;
            const int rows_i = lc ? (int) str.routed_rows[(size_t) L].load(std::memory_order_acquire) : 0;   // (before the count)
            const int cnt_i = lc ? (int) str.routed_cnt[(size_t) L * (size_t) E + (size_t) en.e].load(std::memory_order_relaxed) : 0;
            const int ci = g.m.prompt_keep_slot(key, cnt_i, rows_i, -1, lc && str.one_piece, false, str.no_evict, str.have != nullptr);
            if (ci == -2) {
                st = 4;
                need_retry = true;
                continue;
            }
            if (ci >= 0) {
                pf.inc_io[k] = {-1 - ci, g.m.rio->cs[(size_t) ci].h};
                st = 2;
                did = true;
                continue;
            }
        }
        const size_t avail_b = g.rbounce.size() > pf.lm_b.size() ? g.rbounce.size() - pf.lm_b.size() : 0;
        if (pf.bounces() + 1 < avail_b) {
            const int b = take_free_bounce(g, pf, false);
            if (b >= 0) {
                pf.bounce_held[(size_t) b] = 1;
                g.m.ctr('b', key);
                pf.inc_io[k] = {b, g.m.rec_submit(L, en.e, g.rbounce[b])};
                st = 2;
                did = true;
                continue;
            }
        }
        need_retry = true;   // bounce slots temporarily full: retry on next wake
    }
    pf.inc_chunks = rc;
    pf.inc_rlim = rlim;
    pf.inc_eg_was_held = eg_h;
    pf.inc_pending_retry = need_retry;
    return did;
}

void start_issuer(Stage& g, Stream& str) {
    if (str.seq.empty()) return;
    str.issuer = std::thread([&g, &str] {
        cudaSetDevice(g.dev);
        Prefetch pf;
        int64_t pre_idx[kRingCap];
        for (int i = 0; i < kRingCap; ++i) pre_idx[i] = -1;
        size_t pre_k = 0;
        struct Drain {   // reads still in flight land before the bounce slots are used again
            Stage& g;
            Prefetch& pf;
            ~Drain() {
                for (const auto& x : pf.q) {
                    g.m.rio->io->wait(x.h);
                    if (x.b < 0) {
                        const int ci = -1 - x.b;
                        if (g.m.rio->cs[(size_t) ci].unpinned) g.m.ssd_release(ci);
                    } else if ((size_t) x.b < pf.bounce_held.size()) {
                        pf.bounce_held[(size_t) x.b] = 0;
                    }
                }
                for (const auto& kv : pf.inc_io) {
                    g.m.rio->io->wait(kv.second.h);
                    if (kv.second.slot < 0) {
                        const int ci = -1 - kv.second.slot;
                        if (g.m.rio->cs[(size_t) ci].unpinned) g.m.ssd_release(ci);
                    } else if ((size_t) kv.second.slot < pf.bounce_held.size()) {
                        pf.bounce_held[(size_t) kv.second.slot] = 0;
                    }
                }
                pf.inc_io.clear();
                if (g.m.rio) {
                    lm_guess_clear_bounce(g, pf);
                    if (pf.lm_inflight_h) g.m.rio->io->wait(pf.lm_inflight_h);
                }
            }
        } drain{g, pf};
        for (size_t idx = 0; idx < str.seq.size(); ++idx) {
            while (idx >= str.consumed.load(std::memory_order_acquire) + (size_t) g.ring_n) {
                if (str.stop.load(std::memory_order_acquire)) return;
                read_ahead(g, str, pf, idx, false);   // the drive works while the ring is full
                idle_turn(g, pf, &Engine::Impl::RecordIo::us_ring, [] { std::this_thread::yield(); });
            }
            if (str.have && (*str.have)[idx]) {   // moex (§33): in the ring from an earlier chunk of the call
                str.set_issued(idx + 1);
                g.hb_issued.store(idx + 1, std::memory_order_relaxed);
                continue;
            }
            const Stream::Entry& en = str.seq[idx];
            const int sl = (int) (idx % (size_t) g.ring_n);
            if (str.gate) {   // a short chunk on the SSD tier: the layer's routing first, then its routed experts only
                const auto t_gw0 = clk::now();
                bool waited_gate = false;
                while (str.routed_upto.load(std::memory_order_acquire) < en.l) {
                    waited_gate = true;
                    if (str.stop.load(std::memory_order_acquire)) return;
                    if (str.lm_route_ahead) {
                        if (inc_route_step(g, str, pf, (int) en.l)) continue;
                    } else {
                        if (str.spec || en.l == str.first_l) read_ahead(g, str, pf, idx, false);   // the layer's records while its
                                                                                                    // routing comes
                        if (!str.lm_gate) guess_reads(g, str, pf, (int) en.l);   // (moex, §62: or its guessed ones; none in a gated window)
                        else if (!str.spec && en.l != str.first_l) lm_guess_step(g, str, pf, (int) en.l);   // opt-in STRATA_DSV41_LM_GUESS=N
                    }
                    if (str.ram_ahead) {
                        if (pre_k < idx) pre_k = idx;
                        const size_t lend = str.start[(size_t) en.l + 1];
                        const size_t rlim = str.consumed.load(std::memory_order_acquire) + (size_t) g.ring_n;
                        bool copied_any = false;
                        while (pre_k < lend && pre_k < rlim) {
                            if (str.routed_upto.load(std::memory_order_acquire) >= en.l || str.stop.load(std::memory_order_acquire)) break;
                            const int sl2 = (int) (pre_k % (size_t) g.ring_n);
                            if (pre_idx[sl2] != (int64_t) pre_k) {
                                if (issue_ram_only(g, str.seq[pre_k], sl2)) {
                                    str.ram_pre_k.store(pre_k + 1, std::memory_order_release);
                                    pre_idx[sl2] = (int64_t) pre_k;
                                    copied_any = true;
                                }
                            }
                            ++pre_k;
                        }
                        if (copied_any) continue;
                    }
                    if (str.lm_route_ahead)
                        idle_turn(g, pf, &Engine::Impl::RecordIo::us_gate, [] { std::this_thread::sleep_for(std::chrono::microseconds(200)); });
                    else
                        idle_turn(g, pf, &Engine::Impl::RecordIo::us_gate, [] { std::this_thread::yield(); });
                }
                if (waited_gate && str.lm_gate) {
                    const double wms = ms_since(t_gw0);
                    if (wms >= 50.0) {
                        pf.lm_gate_ms = pf.lm_gate_ema ? (0.7 * pf.lm_gate_ms + 0.3 * wms) : wms;
                        pf.lm_gate_ema = true;
                    }
                }
                if (str.lm_gate && pf.lm_gl == (int) en.l) lm_guess_finish(g, str, pf, (int) en.l);
                if (str.guess_l == (int) en.l && !str.guess_e.empty()) {   // (§62) the guess's reads the routing took
                    for (int e : str.guess_e) str.guess_used += str.routed[(size_t) en.l * g.hp.n_expert + e] > 0;
                    str.guess_e.clear();
                }
                if (!str.routed[(size_t) en.l * g.hp.n_expert + en.e]) {   // the consumer gives its slot back unread
                    if (pre_idx[sl] == (int64_t) idx) pre_idx[sl] = -1;
                    if (pf.inc_pre_idx[sl] == (int64_t) idx) pf.inc_pre_idx[sl] = -1;
                    if (auto it = pf.inc_io.find(idx); it != pf.inc_io.end()) {
                        g.m.rio->io->wait(it->second.h);
                        if (it->second.slot < 0) {
                            const int ci = -1 - it->second.slot;
                            if (g.m.rio->cs[(size_t) ci].unpinned) g.m.ssd_release(ci);
                        } else if ((size_t) it->second.slot < pf.bounce_held.size()) {
                            pf.bounce_held[(size_t) it->second.slot] = 0;
                        }
                        pf.inc_io.erase(it);
                    }
                    drop_before(g, pf, idx + 1);   // ... and a read of it before the routing leaves the queue
                    str.set_issued(idx + 1);
                    if (str.lm_gate) g.hb_issued.store(idx + 1, std::memory_order_relaxed);   // (moex: a gated window's
                                                                                                  // heartbeat counts it too)
                    continue;
                }
            }
            if (pre_idx[sl] == (int64_t) idx) {   // already copied from RAM ahead of routing into ring slot `sl`
                pre_idx[sl] = -1;
                drop_before(g, pf, idx + 1);
                read_ahead(g, str, pf, idx + 1, true);
                str.set_issued(idx + 1);
                g.hb_issued.store(idx + 1, std::memory_order_relaxed);
                g.hb_ahead.store((int) pf.q.size(), std::memory_order_relaxed);
                continue;
            }
            if (pf.inc_pre_idx[sl] == (int64_t) idx) {   // already copied by LM_ROUTE_AHEAD into ring slot `sl`
                pf.inc_pre_idx[sl] = -1;
                drop_before(g, pf, idx + 1);
                read_ahead(g, str, pf, idx + 1, true);
                if (str.have) (*str.have)[idx] = 1;
                str.set_issued(idx + 1);
                g.hb_issued.store(idx + 1, std::memory_order_relaxed);
                g.hb_ahead.store((int) pf.q.size(), std::memory_order_relaxed);
                continue;
            }
            if (auto it = pf.inc_io.find(idx); it != pf.inc_io.end()) {   // incremental read already submitted during pass 0
                g.m.rio->io->wait(it->second.h);
                const bool ok = it->second.h->error.load() == 0;
                const int slot = it->second.slot;
                pf.inc_io.erase(it);
                if (inc_copy_ready(g, pf, en, sl, slot, ok)) {
                    drop_before(g, pf, idx + 1);
                    read_ahead(g, str, pf, idx + 1, true);
                    if (str.have) (*str.have)[idx] = 1;
                    str.set_issued(idx + 1);
                    g.hb_issued.store(idx + 1, std::memory_order_relaxed);
                    g.hb_ahead.store((int) pf.q.size(), std::memory_order_relaxed);
                    continue;
                }
            }
            if (g.m.eg_first || g.m.eg_urgent) {   // moex (#76, §64): while the engram's fetch has the drive (eg_hold), a record
                                                    // that needs a read of it waits
                auto needs_drive = [&] {
                    const int64_t key = (int64_t) en.l * g.hp.n_expert + en.e;
                    if (g.m.src(key).pinned || g.m.lend_buf_ptr(key) || (en.l == pf.lm_gl && pf.lm_b.count(en.e)) ||
                        (!pf.q.empty() && pf.q.front().idx == idx))
                        return false;
                    return g.m.on_ssd(key) && !g.m.ssd_has_nonblocking(key);
                };
                while (g.m.eg_hold() && needs_drive()) {
                    if (str.stop.load(std::memory_order_acquire)) return;
                    const auto t = clk::now();
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                    (g.m.eg_first ? g.m.us_eg_first : g.m.us_eg_urgent).fetch_add((int64_t) (ms_since(t) * 1000.0), std::memory_order_relaxed);
                }
            }
            read_ahead(g, str, pf, idx, true);
            issue_entry(g, en, sl, idx, pf);
            if (str.have) (*str.have)[idx] = 1;
            str.set_issued(idx + 1);
            g.hb_issued.store(idx + 1, std::memory_order_relaxed);   // moex (#81): the heartbeat's view
            g.hb_ahead.store((int) pf.q.size(), std::memory_order_relaxed);
        }
        if (str.guess_read > 0)   // (moex, §62)
            fprintf(stderr, "strata-x: prompt guess (GPU %d): %lld records read ahead of their layers' routing on its guess, %lld of "
                            "them routed\n", g.dev, (long long) str.guess_read, (long long) str.guess_used);
        if (pf.lm_read > 0)
            fprintf(stderr, "strata-x: window-gate guess (GPU %d, STRATA_DSV41_LM_GUESS=%d): %lld pre-read, %lld routed (%.1f%%)\n",
                    g.dev, lm_guess(), (long long) pf.lm_read, (long long) pf.lm_used,
                    100.0 * (double) pf.lm_used / (double) pf.lm_read);
    });
}

/// Submit non-blocking O_DIRECT SSD lookahead reads for uncached routed experts of Mistral 5's next MoE layer
/// (discovered incrementally by route_m5_shortcut_chunk while the current layer runs).
bool m5_wave_prefetch_ssd(Stage& g, Stream& str, Prefetch& pf) {
    if (!str.routed_inc || !g.m.rio) return false;
    const int L = str.wave_pre_l.load(std::memory_order_acquire);
    if (L < 0) return false;
    const int E = (int) g.hp.n_expert;
    if (pf.m5_io_l != L) {
        pf.m5_io_l = L;
        pf.m5_io_chunks = 0;
        pf.m5_io_retry = true;
        pf.m5_io_seen.assign((size_t) E, 0);
    }
    const uint32_t rc = str.routed_chunks.load(std::memory_order_acquire);
    if (rc == pf.m5_io_chunks && !pf.m5_io_retry) return false;
    const int rows = str.routed_rows ? (int) str.routed_rows[(size_t) L].load(std::memory_order_acquire) : 0;
    const size_t base = (size_t) L * (size_t) E;
    // Rank uncached routed experts hottest-first so PROMPT_HOT cache slots and bounce lookahead serve top experts first.
    struct PreCand {
        int e;
        int cnt;
    };
    std::vector<PreCand> cands;
    cands.reserve((size_t) E);
    for (int e = 0; e < E; ++e) {
        if (pf.m5_io_seen[(size_t) e]) continue;
        if (!str.routed_inc[base + (size_t) e].load(std::memory_order_acquire)) continue;
        if (g.m.n_slots && g.m.resident[base + (size_t) e] >= 0) {
            pf.m5_io_seen[(size_t) e] = 1;
            continue;
        }
        const int64_t key = (int64_t) L * (int64_t) E + e;
        if (g.m.src(key).pinned || g.m.lend_buf_ptr(key) != nullptr || !g.m.on_ssd(key) ||
            g.m.ssd_has_nonblocking(key, true) || pf.m5_io.count(key)) {
            pf.m5_io_seen[(size_t) e] = 1;
            continue;
        }
        const int ce = str.routed_cnt ? (int) str.routed_cnt[base + (size_t) e].load(std::memory_order_relaxed) : 0;
        cands.push_back({e, ce});
    }
    if (str.routed_cnt && cands.size() > 1)
        std::sort(cands.begin(), cands.end(), [](const PreCand& a, const PreCand& b) {
            return a.cnt != b.cnt ? a.cnt > b.cnt : a.e < b.e;
        });
    bool did = false, need_retry = false;
    for (const PreCand& pc : cands) {
        if (str.stop.load(std::memory_order_acquire)) return false;
        const int e = pc.e;
        const int64_t key = (int64_t) L * (int64_t) E + e;
        if (g.m.rio->keep_on) {
            const int ci = g.m.prompt_keep_slot(key, pc.cnt, rows, -1, str.one_piece, false, str.no_evict, false);
            if (ci == -2) {
                pf.m5_io_seen[(size_t) e] = 1;
                continue;
            }
            if (ci >= 0) {
                pf.m5_io[key] = {-1 - ci, g.m.rio->cs[(size_t) ci].h};
                pf.m5_io_seen[(size_t) e] = 1;
                did = true;
                continue;
            }
        }
        if (pf.bounces() + 4 < g.rbounce.size()) {
            const int b = take_free_bounce(g, pf, false);
            if (b >= 0) {
                if (cudaEventQuery(g.rbounce_ev[b]) != cudaSuccess) {
                    cudaGetLastError();
                    need_retry = true;
                    continue;
                }
                pf.bounce_held[(size_t) b] = 1;
                g.m.ctr('b', key);
                pf.m5_io[key] = {b, g.m.rec_submit(L, e, g.rbounce[b])};
                pf.m5_io_seen[(size_t) e] = 1;
                did = true;
                continue;
            }
        }
        need_retry = true;
    }
    pf.m5_io_chunks = rc;
    pf.m5_io_retry = need_retry;
    return did;
}

/// Reads m5_wave_prefetch_ssd sent ahead for a layer the stream has left: the CPU share took their experts (it holds their
/// cache slots itself while it reads them), so no ring entry comes to take them over.  Their holds end here instead of with the
/// window, and the slots can be evicted again; a read still under way waits for the next layer
void drop_m5_io_before(Stage& g, Prefetch& pf, int l) {
    const int64_t first = (int64_t) l * g.hp.n_expert;
    for (auto it = pf.m5_io.begin(); it != pf.m5_io.end();) {
        const Prefetch::IncIo& io = it->second;
        if (it->first >= first || (io.h && !io.h->done.load(std::memory_order_acquire))) {
            ++it;
            continue;
        }
        if (io.slot < 0) {
            const int ci = -1 - io.slot;
            if (g.m.rio->cs[(size_t) ci].unpinned) g.m.ssd_release(ci);
        } else if ((size_t) io.slot < pf.bounce_held.size()) {
            pf.bounce_held[(size_t) io.slot] = 0;
        }
        it = pf.m5_io.erase(it);
    }
}

/// Persistent issuer for Mistral 5 wave-partitioned layer-major windows: consumes compact routed waves appended to `str.seq`
/// up to `str.wave_pushed` (every wave has <= ring_n routed entries, eliminating unrouted ring-slot waste and deadlock even
/// at 1M context), while overlapping O_DIRECT SSD lookahead reads for the next MoE layer via `m5_wave_prefetch_ssd`.
void start_m5_wave_issuer(Stage& g, Stream& str) {
    str.issuer = std::thread([&g, &str] {
        cudaSetDevice(g.dev);
        Prefetch pf;
        struct Drain {
            Stage& g;
            Prefetch& pf;
            ~Drain() {
                for (const auto& x : pf.q) {
                    g.m.rio->io->wait(x.h);
                    if (x.b < 0) {
                        const int ci = -1 - x.b;
                        if (g.m.rio->cs[(size_t) ci].unpinned) g.m.ssd_release(ci);
                    } else if ((size_t) x.b < pf.bounce_held.size()) {
                        pf.bounce_held[(size_t) x.b] = 0;
                    }
                }
                for (const auto& kv : pf.m5_io) {
                    g.m.rio->io->wait(kv.second.h);
                    if (kv.second.slot < 0) {
                        const int ci = -1 - kv.second.slot;
                        if (g.m.rio->cs[(size_t) ci].unpinned) g.m.ssd_release(ci);
                    } else if ((size_t) kv.second.slot < pf.bounce_held.size()) {
                        pf.bounce_held[(size_t) kv.second.slot] = 0;
                    }
                }
                pf.m5_io.clear();
            }
        } drain{g, pf};
        const int64_t E = g.hp.n_expert;
        size_t idx = 0;
        int at_l = -1;   // the layer of the last entry taken: the stream runs through the layers in order
        for (;;) {
            if (str.stop.load(std::memory_order_acquire)) return;
            size_t avail = str.wave_pushed.load(std::memory_order_acquire);
            while (idx >= avail) {
                if (str.stop.load(std::memory_order_acquire)) return;
                if (str.wave_done.load(std::memory_order_acquire)) {
                    avail = str.wave_pushed.load(std::memory_order_acquire);
                    if (idx >= avail) return;
                    break;
                }
                if (m5_wave_prefetch_ssd(g, str, pf)) {
                    avail = str.wave_pushed.load(std::memory_order_acquire);
                    continue;
                }
                idle_turn(g, pf, &Engine::Impl::RecordIo::us_gate, [] { std::this_thread::sleep_for(std::chrono::microseconds(100)); });
                avail = str.wave_pushed.load(std::memory_order_acquire);
            }
            while (idx >= str.consumed.load(std::memory_order_acquire) + (size_t) g.ring_n) {
                if (str.stop.load(std::memory_order_acquire)) return;
                read_ahead(g, str, pf, idx, false);
                m5_wave_prefetch_ssd(g, str, pf);
                idle_turn(g, pf, &Engine::Impl::RecordIo::us_ring, [] { std::this_thread::yield(); });
            }
            const Stream::Entry& en = str.seq[idx];
            const int sl = (int) (idx % (size_t) g.ring_n);
            const int64_t key = (int64_t) en.l * E + en.e;
            if (en.l != at_l) {
                at_l = en.l;
                if (!pf.m5_io.empty()) drop_m5_io_before(g, pf, at_l);
            }
            if (auto it = pf.m5_io.find(key); it != pf.m5_io.end()) {
                g.m.rio->io->wait(it->second.h);
                const bool ok = it->second.h->error.load() == 0;
                const int slot = it->second.slot;
                pf.m5_io.erase(it);
                if (inc_copy_ready(g, pf, en, sl, slot, ok)) {
                    drop_before(g, pf, idx + 1);
                    read_ahead(g, str, pf, idx + 1, true);
                    str.set_issued(idx + 1);
                    g.hb_issued.store(idx + 1, std::memory_order_relaxed);
                    g.hb_ahead.store((int) pf.q.size(), std::memory_order_relaxed);
                    ++idx;
                    continue;
                }
            }
            read_ahead(g, str, pf, idx, true);
            issue_entry(g, en, sl, idx, pf);
            str.set_issued(idx + 1);
            g.hb_issued.store(idx + 1, std::memory_order_relaxed);
            g.hb_ahead.store((int) pf.q.size(), std::memory_order_relaxed);
            ++idx;
        }
    });
}

void stop_issuer(Stream& str) {
    if (!str.issuer.joinable()) return;
    str.stop.store(true, std::memory_order_seq_cst);
    if (str.issued_waiters.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(str.issued_mu);
        str.issued_cv.notify_all();
    }
    str.issuer.join();
}
}  // namespace

// ------------------------------------------------------------------ the MoE of a chunk

namespace {
/// Opt-in STRATA_DSV41_PROMPT_CPU_SHARE=N (0: off; 1: auto cost-balanced, cap 64 tokens/expert; >1: auto with cap N):
/// on gated single-chunk SSD-tier prompts, offload the lightest RAM-resident non-VRAM experts to the CPU pool in parallel
/// with GPU PCIe/SSD streaming (zero extra SSD reads; same native CPU kernels decode uses).
int prompt_cpu_share_cfg() {
    static const int v = [] {
        const char* e = ssd_policy::ssd_env("PROMPT_CPU_SHARE");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}
/// ... and in a gated layer-major window: opt-in STRATA_SSD_LM_CPU_SHARE=1 (Stage::prompt_window)
bool lm_cpu_share_on() {
    static const bool on = ssd_policy::ssd_env_flag("LM_CPU_SHARE", false);
    return on;
}
double ssd_share_units(int32_t tokens) {
    const int32_t jobs = (tokens + kc::MAXT - 1) / kc::MAXT;
    return (double) jobs + 0.2 * (double) (tokens - jobs);
}
}  // namespace

bool Stage::moe_prompt(int il, int T, Stream& str, std::string& err) {
    const Layer& l = L[(size_t) il];
    const kc::NativeFmt& f = l.fmt;
    const int n = (int) hp.n_embd, E = (int) hp.n_expert, k = (int) hp.n_used, nf = (int) hp.ff_exp(il);
    // Hy4-flash's and ERNIE-5.5's latent MoE (hy4.cpp): the router and the shared expert read cur, the routed experts xl, nx wide
    const bool lat = (bool) l.r_down;
    const int nx = lat ? (int) hp.ex() : n;
    const int R = T * k;
    const auto t0 = clk::now();
    const int cpu_sh_cfg = prompt_cpu_share_cfg();
    const bool ssd_share = cpu_sh_cfg > 0 && str.gate && !str.pre_ids && !str.hold && m.rio && m.pool && !m.imx && T <= 4096;
    const bool wave_sub = str.wave_mode && (str.wave_save_dm || str.wave_merge_dm);
    const bool wave_has_cpu = str.wave_cpu != nullptr && str.wave_cpu_is != nullptr &&
                              !str.wave_cpu->empty() && m.pool && !m.imx && T <= 8192;
    const int32_t* ids_host = str.pre_h_ids ? str.pre_h_ids : h_ids;
    bool wave_cpu_run = false;
    if (wave_has_cpu && !str.wave_save_dm && str.pre_h_ids) {
        for (int i = 0; i < R; ++i) {
            const int e = str.pre_h_ids[i];
            if (e >= 0 && e < E && str.wave_cpu_is[(size_t) e]) {
                wave_cpu_run = true;
                break;
            }
        }
    }
    if (ssd_share || wave_cpu_run) {
        if (h_cx_rows < T) {
            if (sh_ev[2]) cudaEventSynchronize(sh_ev[2]);
            host_free(h_cx);
            h_cx_rows = 0;
            if (!(h_cx = static_cast<float*>(host_buf((size_t) T * n * sizeof(float)))))
                return m.fail(err, "SSD CPU-share rows (out of memory)");
            h_cx_rows = T;
        }
        if (!sh_ev[0])
            for (cudaEvent_t& e : sh_ev)
                if (cudaEventCreate(&e) != cudaSuccess) return m.fail(err, "the SSD CPU-share's events");
    }
    if (ssd_share || (str.wave_mode && cpu_sh_cfg > 0)) {
        if (!ssd_sh_ev[0])
            for (cudaEvent_t& e : ssd_sh_ev)
                if (cudaEventCreate(&e) != cudaSuccess) return m.fail(err, "the SSD CPU-share's timing events");
    }
    if (str.wave_mode && m5_wave_ev_pend && ssd_sh_ev[0] && ssd_sh_ev[1]) {
        if (cudaEventQuery(ssd_sh_ev[1]) == cudaSuccess) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ssd_sh_ev[0], ssd_sh_ev[1]) == cudaSuccess && ms > 0.2f) {
                const double per_c = (double) ms / (double) m5_wave_ev_k;
                m5_wave_gpu_ms = m5_wave_gpu_ms > 0.0 ? m5_wave_gpu_ms + 0.3 * (per_c - m5_wave_gpu_ms) : per_c;
            }
            m5_wave_ev_pend = false;
        } else {
            cudaGetLastError();
        }
    }
    const float* r_in = (hp.arch == Arch::mistral5 && l.m5_sc_norm) ? m5_sc_x : cur;
    const float* w_use = str.pre_wts ? str.pre_wts : wts;
    if (str.pre_ids) {   // moex: a gated window's routing pass routed the chunk - its ids and weights
        // (`router` then holds the window's last chunk's logits, not this chunk's: nothing below reads it here)
        if (!str.pre_h_ids || m.sync_check)
            cudaMemcpyAsync(ids, str.pre_ids, (size_t) R * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    } else {
        gemv_dt(l.gate_inp, r_in, router, n, (int) l.gate_inp.n_out(), T);   // (ERNIE-5.5: 2 E logits)
        route(il, T, d_toks, m.prompt_pen_for(il));   // DeepSeek-V4's hash layers: the chunk's tokens (prompt_chunk uploaded them)
        strong_mark(il, T);   // (moex: STRATA_DSV41_STRONG_LEARN; a gated window's pass marks its own)
    }
    if (!sync_check("MoE routing", il, err)) return false;
    if (!str.pre_h_ids) {
        cudaMemcpyAsync(h_ids, ids, (size_t) R * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        cudaEventRecord(ev, s);
    }
    if ((ssd_share || wave_cpu_run) && lat && !str.wave_have_hxl) hy4_moe_in(il, T, r_in);   // needed before CPU-share D2H of hxl
    if (ssd_share || wave_cpu_run) {
        if (s2 && fork_ev) {
            cudaEventRecord(fork_ev, s);
            cudaStreamWaitEvent(s2, fork_ev, 0);
            cudaMemcpyAsync(h_cx, lat ? hxl : cur, (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToHost, s2);
            cudaEventRecord(sh_ev[2], s2);
        } else {
            cudaMemcpyAsync(h_cx, lat ? hxl : cur, (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaEventRecord(sh_ev[2], s);
        }
    }
    // the shared expert while the host waits for the routing (deferred to final wave when multi-wave)
    if (!str.wave_skip_shared) {
        for (int b0 = 0; hp.shexp && b0 < T; b0 += SB) {
            const int tn = std::min(SB, T - b0);
            swiglu_ffn(il, tn, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il], cur + (size_t) b0 * n,
                       shared + (size_t) b0 * n);
        }
    }
    if (!ssd_share && !wave_cpu_run && lat && !str.wave_have_hxl) hy4_moe_in(il, T, r_in);   // ... and the experts' latent input, meanwhile too
    if (!str.pre_h_ids) {
        const auto tw = clk::now();
        if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "the routing's readback failed");
        st.ms_prefill_wait += ms_since(tw);
    }
    strong_take();
    if (!str.wave_save_dm) m.trace_route(1000 + il, T, k, ids_host);   // (STRATA_ROUTE_TRACE: a prompt chunk's layer, marked + 1000)
    if (!image_batch && !img_mix && !str.pre_ids)   // (moex: LEAD_TRACE; text only - a gated window's routing pass traces its own)
        m.lead_trace(il, T, k, ids_host, router, l.probs_b, s, di);
    // the counting sort by expert (token order kept within an expert)
    std::vector<int32_t> cnt((size_t) E, 0), off((size_t) E + 1, 0);
    for (int i = 0; i < R; ++i) {
        const int e = ids_host[i];
        if (e < 0 || e >= E) return m.fail(err, "router produced expert " + std::to_string(e));
        cnt[(size_t) e]++;
    }
    for (int e = 0; e < E; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
    // moex (§62), STRATA_DSV41_PROMPT_GUESS_LOG=1: the guess one layer before, scored - of this layer's experts the stream would
    // read from the drive (not in VRAM, the RAM copy or the SSD cache), the ones with the most guessed rows first: how many of
    // the top K this layer routes.  STRATA_DSV41_PROMPT_GUESS=N: the issuer reads on the guess (guess_reads).  Then the next
    // layer's guess: its FFN norm, router and top-k on this layer's FFN rows (the decode read-ahead's guess, ahead_compute)
    static const bool guess_log = [] {
        const char* e = ssd_policy::ssd_env("PROMPT_GUESS_LOG");
        return e && e[0] == '1';
    }();
    // (a call of one chunk at a time: a layer-major window runs each layer over its chunks before the next layer)
    if ((guess_log || prompt_guess() > 0) && str.gate && m.rio && !str.hold && !str.lm_gate && T <= 4096) {
        if (guess_log && gs_for[il & 1] == il && gs_str[il & 1] == &str && gs_rows[il & 1] == T) {   // (its copy landed: the routing's sync came after it)
            const int32_t* gh = gs_hb[il & 1];
            std::vector<int32_t> votes((size_t) E, 0);
            for (int i = 0; i < R; ++i)
                if (gh[i] >= 0 && gh[i] < E) votes[(size_t) gh[i]]++;
            std::vector<int> cand;
            {
                std::lock_guard<std::mutex> lk(m.rio->mu);   // (where, not ssd_cached: the probe pins and ages nothing)
                for (size_t i = str.start[(size_t) il]; i < str.start[(size_t) il + 1]; ++i) {
                    const int e = str.seq[i].e;
                    const int64_t key = (int64_t) il * E + e;
                    if (!m.src(key).pinned && !m.lend_buf_ptr(key) && m.on_ssd(key) && !m.rio->where.count(key)) cand.push_back(e);
                }
            }
            std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return votes[(size_t) a] > votes[(size_t) b]; });
            int64_t drive = 0;
            for (int e : cand) drive += cnt[(size_t) e] > 0;
            gs_n[0]++;
            gs_n[1] += drive;
            const int Ks[4] = {8, 16, 24, 32};
            for (int q = 0; q < 4; ++q)
                for (int j = 0; j < (int) cand.size() && j < Ks[q] && votes[(size_t) cand[(size_t) j]] > 0; ++j) {
                    gs_n[2 + 2 * q]++;
                    gs_n[3 + 2 * q] += cnt[(size_t) cand[(size_t) j]] > 0;
                }
        }
        if (il + 1 < le && hp.is_moe(il + 1) && L[(size_t) il + 1].gate_inp) {
            const int b = (int) ((il + 1) & 1);
            {
                std::lock_guard<std::mutex> lk(gs_mu);   // the issuer leaves this buffer now
                gs_for[b] = -1;
                if (gs_cap < T) gs_for[0] = gs_for[1] = -1;
            }
            if (gs_cap < T) {   // (both buffers out of the issuer's reach above)
                const int64_t cap = std::max<int64_t>(T, 1024);
                for (int i = 0; i < 2; ++i) {
                    if (gs_hb[i]) cudaFreeHost(gs_hb[i]);
                    gs_hb[i] = nullptr;
                    if (!gs_ev[i] && cudaEventCreateWithFlags(&gs_ev[i], cudaEventDisableTiming) != cudaSuccess)
                        return m.fail(err, "the prompt guess's events");
                    if (cudaMallocHost(&gs_hb[i], (size_t) cap * k * sizeof(int32_t)) != cudaSuccess)
                        return m.fail(err, "the prompt guess's host buffers");
                }
                if (!(gs_x = dalloc<float>((size_t) cap * n, err)) ||
                    !(gs_ids = reinterpret_cast<int32_t*>(dalloc<float>((size_t) cap * k, err))) || !(gs_wts = dalloc<float>((size_t) cap * k, err)))
                    return m.fail(err, "the prompt guess's buffers");
                gs_cap = cap;
            }
            const Layer& nl = L[(size_t) il + 1];
            rms_norm(cur, nl.ffn_norm.f(), gs_x, T, n, rms_eps(), s);
            gemv_dt(nl.gate_inp, gs_x, router, n, E, T);
            dsv4_route(router, nl.probs_b ? nl.probs_b.f() : nullptr, nullptr, E, k, hp.ew_scale, gs_ids, gs_wts, T, s,
                       m.prompt_pen_for(il + 1), true);
            cudaMemcpyAsync(gs_hb[b], gs_ids, (size_t) R * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            cudaEventRecord(gs_ev[b], s);
            std::lock_guard<std::mutex> lk(gs_mu);
            gs_for[b] = (int) il + 1;
            gs_str[b] = &str;
            gs_rows[b] = T;
        }
        // the stage's last MoE layer (LAST_RING: the last layer runs no MoE): the chunk's line
        if (guess_log && (il + 1 == le || (il + 2 == le && m.last_ring_only(le - 1))) && gs_n[0] > 0) {
            const double ly = (double) gs_n[0];
            fprintf(stderr, "strata-x: prompt guess (GPU %d, %d rows): %lld layers, %.1f drive reads a layer; the guess's top 8 / 16 / "
                            "24 / 32 of them: %.1f / %.1f / %.1f / %.1f taken, %.1f / %.1f / %.1f / %.1f routed a layer\n",
                    dev, T, (long long) gs_n[0], gs_n[1] / ly, gs_n[2] / ly, gs_n[4] / ly, gs_n[6] / ly, gs_n[8] / ly, gs_n[3] / ly,
                    gs_n[5] / ly, gs_n[7] / ly, gs_n[9] / ly);
            std::fill(std::begin(gs_n), std::end(gs_n), 0);
        }
    }
    // Opt-in STRATA_DSV41_PROMPT_CPU_SHARE: offload lightest already-RAM-resident non-VRAM experts to the CPU pool while
    // the GPU streams heavy experts + SSD misses over PCIe (zero extra SSD reads; uses the CPU native kernels as decode does,
    // so floating-point reduction order differs from GPU MMQ and prompt output bits change).
    struct CpuItem {
        int32_t e;
        const uint8_t *g, *u, *d;
        int32_t cnt;
    };
    std::vector<CpuItem> cpu_items;
    std::vector<uint8_t> is_cpu;
    std::vector<int> held_slots;
    double cpu_units = 0.0;
    int share_n_ssd = 0;
    struct HoldGuard {
        Engine::Impl& m;
        std::vector<int>& slots;
        void release() {
            if (slots.empty() || !m.rio) return;
            std::lock_guard<std::mutex> lk(m.rio->mu);
            for (const int si : slots)
                if (m.rio->hold[(size_t) si] > 0) --m.rio->hold[(size_t) si];
            slots.clear();
        }
        ~HoldGuard() { release(); }
    } hold_guard{m, held_slots};
    if (ssd_share) {
        // Harvest previous layer's GPU copy-stream timing (ssd_sh_ev[0..1] on cs, separate from share_link)
        if (ssd_sh_pend_bytes > 0.0 && ssd_sh_ev[0] && ssd_sh_ev[1]) {
            float ms = 0.0f;
            if (cudaEventSynchronize(ssd_sh_ev[1]) == cudaSuccess &&
                cudaEventElapsedTime(&ms, ssd_sh_ev[0], ssd_sh_ev[1]) == cudaSuccess && ms > 0.2f) {
                if (ssd_sh_pend_n_ssd == 0 && ssd_sh_pend_n_gpu >= 8) {
                    const double v = std::clamp(ssd_sh_pend_bytes / (double) ms, 1.0e6, 64.0e6);
                    ssd_share_link = ssd_share_link > 0.0 ? ssd_share_link + 0.3 * (v - ssd_share_link) : v;
                } else if (ssd_sh_pend_n_ssd >= 8 && ssd_sh_pend_n_ssd * 2 >= ssd_sh_pend_n_gpu) {
                    const double ssd_b = ssd_sh_pend_bytes * ((double) ssd_sh_pend_n_ssd / (double) std::max(1, ssd_sh_pend_n_gpu));
                    const double v = std::clamp(ssd_b / (double) ms, 0.2e6, 20.0e6);
                    const double r = m.share_ssd_rate.load(std::memory_order_relaxed);
                    m.share_ssd_rate.store(r > 0.0 ? r + 0.3 * (v - r) : v, std::memory_order_relaxed);
                }
            }
            ssd_sh_pend_bytes = 0.0;
            ssd_sh_pend_n_ssd = 0;
            ssd_sh_pend_n_gpu = 0;
        }
        static const bool p_lru = [] {
            const char* e = ssd_policy::ssd_env("PROMPT_LRU");
            return e && e[0] == '1';
        }();
        static const double fixed_frac = [] {
            const char* e = ssd_policy::ssd_env("PROMPT_CPU_FRAC");
            return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
        }();
        const int32_t max_cnt = cpu_sh_cfg > 1 ? cpu_sh_cfg : 64;
        const size_t pre_lim = str.ram_ahead ? str.ram_pre_k.load(std::memory_order_acquire) : 0;
        std::vector<size_t> seq_idx((size_t) E, SIZE_MAX);
        for (size_t i = str.start[(size_t) il]; i < str.start[(size_t) il + 1]; ++i)
            seq_idx[(size_t) str.seq[i].e] = i;
        struct Cand {
            int32_t cnt, e;
            const uint8_t *g, *u, *d;
            int rio_slot;
            bool from_lend;
        };
        std::vector<Cand> cands;
        std::vector<int32_t> rio_check;
        int n_nonvram = 0, n_pre = 0, n_ssd = 0;
        for (int e = 0; e < E; ++e) {
            if (cnt[(size_t) e] == 0) continue;
            if (m.n_slots && m.resident[(size_t) il * E + e] >= 0) continue;
            ++n_nonvram;
            if (seq_idx[(size_t) e] < pre_lim) {
                ++n_pre;
                continue;
            }
            const int64_t key = (int64_t) il * E + e;
            const Engine::Impl::Src sr = m.src(key);
            if (sr.pinned) {
                if (cnt[(size_t) e] <= max_cnt) {
                    const bool one = sr.u == sr.g + f.up_off && sr.d == sr.g + f.down_off;
                    cands.push_back({cnt[(size_t) e], e, sr.g, one ? nullptr : sr.u, one ? nullptr : sr.d, -1, false});
                }
            } else if (const uint8_t* lp = m.lend_buf_ptr(key); lp) {
                if (cnt[(size_t) e] <= max_cnt) cands.push_back({cnt[(size_t) e], e, lp, nullptr, nullptr, -1, true});
            } else if (m.on_ssd(key)) {
                rio_check.push_back(e);
            }
        }
        {
            std::lock_guard<std::mutex> lk(m.rio->mu);
            for (const int32_t e : rio_check) {
                const int64_t key = (int64_t) il * E + e;
                auto it = m.rio->where.find(key);
                if (it == m.rio->where.end()) {
                    ++n_ssd;
                    continue;
                }
                const int si = it->second;
                const auto& slc = m.rio->cs[(size_t) si];
                // (a failed read is done too, over bytes that are not this record: the stream takes the expert, and reads it again)
                if ((slc.h && (!slc.h->done.load(std::memory_order_acquire) || slc.h->error.load())) ||
                    (slc.eblock >= 0 && m.rio->elastic_parked[(size_t) slc.eblock])) {
                    ++n_ssd;
                    continue;
                }
                if (cnt[(size_t) e] <= max_cnt) cands.push_back({cnt[(size_t) e], e, slc.p, nullptr, nullptr, si, false});
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                return a.cnt != b.cnt ? a.cnt < b.cnt : a.e < b.e;
            });
            constexpr double kSsdShareLinkPrior = 8.0e6, kSsdShareSsdPrior = 2.5e6, kSsdShareCpuPrior = 50.0e6;
            const double bytes = (double) f.bytes;
            const double link = ssd_share_link > 0.0 ? ssd_share_link : kSsdShareLinkPrior;
            const double rate0 = m.share_cpu_rate.load(std::memory_order_relaxed);
            const double rate = rate0 > 0.0 ? rate0 : kSsdShareCpuPrior;
            const double ssd0 = m.share_ssd_rate.load(std::memory_order_relaxed);
            const double ssd_rate = ssd0 > 0.0 ? ssd0 : kSsdShareSsdPrior;
            const double g_step = bytes / link;
            const double g_ssd = (double) n_ssd * bytes / ssd_rate;
            share_n_ssd = n_ssd;
            size_t take = 0;
            if (fixed_frac >= 0.0) {
                take = std::min(cands.size(), (size_t) std::llround(fixed_frac * (double) cands.size()));
            } else {
                double C = 0.0;
                double G = (double) (n_nonvram - n_pre) * g_step;
                for (; take < cands.size(); ++take) {
                    const double c = ssd_share_units(cands[take].cnt) * bytes / rate;
                    const double cur_max = std::max(C, std::max(G, g_ssd));
                    const double nxt_max = std::max(C + c, std::max(G - g_step, g_ssd));
                    if (nxt_max >= cur_max) break;
                    C += c;
                    G -= g_step;
                }
            }
            if (take > 0) {
                is_cpu.assign((size_t) E, 0);
                cpu_items.reserve(take);
                for (size_t i = 0; i < take; ++i) {
                    const Cand& cd = cands[i];
                    const int64_t key = (int64_t) il * E + cd.e;
                    if (cd.rio_slot >= 0) {
                        ++m.rio->hold[(size_t) cd.rio_slot];
                        held_slots.push_back(cd.rio_slot);
                        if (p_lru) {
                            m.rio->cs[(size_t) cd.rio_slot].tick = ++m.rio->clock;
                            if (cd.cnt >= 4 || (m.strong_prob_pct() > 0 && m.rio->cs[(size_t) cd.rio_slot].strong_tick == 0))
                                m.rio->cs[(size_t) cd.rio_slot].strong_tick = ++m.rio->strong_clock;
                        }
                        m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
                        m.ctr('q', key);
                    } else if (cd.from_lend) {
                        m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
                        m.ctr('L', key);
                    }
                    is_cpu[(size_t) cd.e] = 1;
                    cpu_items.push_back({cd.e, cd.g, cd.u, cd.d, cd.cnt});
                    cpu_units += ssd_share_units(cd.cnt);
                }
                std::sort(cpu_items.begin(), cpu_items.end(), [](const CpuItem& a, const CpuItem& b) { return a.e < b.e; });
            }
        }
    }
    if (wave_cpu_run) {
        is_cpu.assign(str.wave_cpu_is, str.wave_cpu_is + E);
        cpu_items.reserve(str.wave_cpu->size());
        for (const Stream::WaveCpuItem& wc : *str.wave_cpu) {
            const int32_t c_e = cnt[(size_t) wc.e];
            if (c_e <= 0) continue;
            cpu_items.push_back({wc.e, wc.g, wc.u, wc.d, c_e});
            cpu_units += ssd_share_units(c_e);
        }
    }
    // the issuer waits for this: a short chunk on the SSD tier reads only the routed experts (moex: a gated window's
    // routing pass published the union of its chunks')
    bool time_ssd_copies = false;
    if (str.gate && !str.pre_ids) {
        if (ssd_share && !str.ram_ahead && ssd_sh_ev[0] && ssd_sh_ev[1]) {
            m5_wave_ev_pend = false;
            cudaEventRecord(ssd_sh_ev[0], cs);
            time_ssd_copies = true;
        }
        if (!cpu_items.empty()) {
            std::vector<int32_t> gpu_cnt = cnt;
            for (const CpuItem& ci : cpu_items) gpu_cnt[(size_t) ci.e] = 0;
            gate_publish(str, il, gpu_cnt, T);
        } else {
            gate_publish(str, il, cnt, T);
        }
    }
    const uint8_t* skip_cpu = wave_has_cpu ? str.wave_cpu_is : (is_cpu.empty() ? nullptr : is_cpu.data());
    std::vector<int32_t> order;
    int32_t R_gpu = R, R_cpu = 0, R_cpu_base = R;
    if (wave_sub) {
        const int32_t e0 = str.wave_e0, e1 = str.wave_e1;
        int32_t p = 0;
        for (int e = e0; e < e1; ++e)
            if (cnt[(size_t) e] > 0 && !(skip_cpu && skip_cpu[(size_t) e])) {
                order.push_back(e);
                off[(size_t) e] = p;
                p += cnt[(size_t) e];
            }
        R_gpu = p;
        if (str.wave_merge_dm) {
            if (!str.wave_gpu_accum) {
                for (int e = 0; e < e0; ++e)
                    if (cnt[(size_t) e] > 0 && !(skip_cpu && skip_cpu[(size_t) e])) {
                        off[(size_t) e] = p;
                        p += cnt[(size_t) e];
                    }
            }
            R_cpu_base = p;
            for (const CpuItem& ci : cpu_items) {
                off[(size_t) ci.e] = p;
                p += ci.cnt;
            }
            R_cpu = p - R_cpu_base;
        }
    } else if (!cpu_items.empty()) {
        int32_t p = 0;
        for (int e = 0; e < E; ++e)
            if (cnt[(size_t) e] > 0 && !is_cpu[(size_t) e]) {
                order.push_back(e);
                off[(size_t) e] = p;
                p += cnt[(size_t) e];
            }
        R_gpu = p;
        R_cpu_base = p;
        R_cpu = R - R_gpu;
        for (const CpuItem& ci : cpu_items) {
            off[(size_t) ci.e] = p;
            p += ci.cnt;
        }
    } else {
        for (int e = 0; e < E; ++e)
            if (cnt[(size_t) e] > 0) order.push_back(e);
    }
    if (str.h_grp_pend) {
        if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "mistral5 wave h_grp sync failed");
        str.h_grp_pend = false;
    }
    int32_t* src_h = h_grp;
    int32_t* slot_h = h_grp + R;
    {
        std::vector<int32_t> fill(off.begin(), off.begin() + E);
        if (wave_sub) {
            const int32_t e0 = str.wave_e0, e1 = str.wave_e1;
            if (str.wave_gpu_accum) std::fill(slot_h, slot_h + R, -1);
            for (int i = 0; i < R; ++i) {
                const int e = ids_host[i];
                if (skip_cpu && skip_cpu[(size_t) e]) {
                    if (str.wave_merge_dm) {
                        const int32_t p = fill[(size_t) e]++;
                        slot_h[i] = p;
                        src_h[p] = i / k;
                    }
                } else if (e >= e0 && e < e1) {
                    const int32_t p = fill[(size_t) e]++;
                    slot_h[i] = p;
                    src_h[p] = i / k;
                } else if (str.wave_merge_dm && !str.wave_gpu_accum && e < e0) {
                    slot_h[i] = fill[(size_t) e]++;
                }
            }
        } else {
            for (int i = 0; i < R; ++i) {
                const int e = ids_host[i];
                const int32_t p = fill[(size_t) e]++;
                slot_h[i] = p;
                src_h[p] = i / k;
            }
        }
    }
    const int nu = (int) order.size();
    const bool grp_scoped = mb.cap_grp > 0 && mb.cap_grp < mb.rows;
    std::vector<int32_t> g_j0, g_ngx;
    if (grp_scoped) {
        g_j0.reserve((size_t) nu);
        g_ngx.reserve((size_t) nu);
        int j = 0;
        while (j < nu) {
            const int j0 = j;
            int64_t gr = 0;
            while (j < nu && j - j0 < kGroup) {
                const int64_t ce = cnt[(size_t) order[(size_t) j]];
                if (j > j0 && gr + ce > mb.cap_grp) break;
                gr += ce;
                ++j;
            }
            g_j0.push_back(j0);
            g_ngx.push_back(j - j0);
        }
    } else {
        const int ngr0 = (nu + kGroup - 1) / kGroup;
        g_j0.reserve((size_t) ngr0);
        g_ngx.reserve((size_t) ngr0);
        for (int gi = 0; gi < ngr0; ++gi) {
            const int j0 = gi * kGroup;
            g_j0.push_back(j0);
            g_ngx.push_back(std::min(kGroup, nu - j0));
        }
    }
    const int ngr = (int) g_j0.size();
    int32_t* abs_h = slot_h + R;
    int32_t* rel_h = abs_h + (nu + 1);
    for (int j = 0; j < nu; ++j) abs_h[j] = off[(size_t) order[(size_t) j]];
    abs_h[nu] = R_gpu;
    for (int gi = 0; gi < ngr; ++gi) {
        const int j0 = g_j0[(size_t) gi], ngx = g_ngx[(size_t) gi];
        for (int qi = 0; qi <= kGroup; ++qi)
            rel_h[gi * (kGroup + 1) + qi] = abs_h[j0 + std::min(ngx, qi)] - abs_h[j0];
    }
    const size_t ints = (size_t) (2 * R + (nu + 1) + ngr * (kGroup + 1));
    cudaMemcpyAsync(mb.grp, h_grp, ints * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (str.pre_h_ids) {
        cudaEventRecord(ev, s);
        str.h_grp_pend = true;
    }
    const int32_t* d_src = mb.grp;
    const int32_t* d_slot = mb.grp + R;
    const int32_t* d_abs = d_slot + R;
    const int32_t* d_rel = d_abs + (nu + 1);
    if (R_gpu > 0 && !grp_scoped) mmq::quantize(lat ? hxl : cur, d_src, mb.xq, f.gu_type, nx, nx, R_gpu, s);   // the activations once, in expert order
    double cpu_ms = 0.0;
    std::future<bool> cpu_fut;
    if (R_cpu > 0) {
        if (h_cdm_rows < R_cpu) {
            if (sh_cdm_pend && sh_ev[1]) {
                cudaEventSynchronize(sh_ev[1]);
                sh_cdm_pend = false;
            }
            const int64_t want = std::max<int64_t>(R_cpu, h_cdm_rows + h_cdm_rows / 2);
            host_free(h_cdm);
            h_cdm_rows = 0;
            if (!(h_cdm = static_cast<float*>(host_buf((size_t) want * n * sizeof(float)))))
                return m.fail(err, "SSD CPU-share expert rows (out of memory)");
            h_cdm_rows = want;
        }
        const bool wait_cdm = sh_cdm_pend;
        sh_cdm_pend = false;
        const double bytes = (double) f.bytes;
        cpu_fut = std::async(std::launch::async, [this, &f, &off, &cpu_items, &cpu_ms, src_h, R_cpu_base, T, nx, bytes, cpu_units, wait_cdm]() -> bool {
            const auto tc = clk::now();
            cudaSetDevice(dev);
            if (cact.size() < (size_t) T * kc::kNativeActBytes) cact.resize((size_t) T * kc::kNativeActBytes);
            std::vector<char> need((size_t) T, 0);
            for (const CpuItem& ci : cpu_items)
                for (int32_t q = 0; q < ci.cnt; ++q) need[(size_t) src_h[off[(size_t) ci.e] + q]] = 1;
            std::vector<int32_t> qidx;
            qidx.reserve((size_t) T);
            for (int t = 0; t < T; ++t)
                if (need[(size_t) t]) qidx.push_back(t);
            std::vector<kc::ExpertJobMulti> jobs;
            jobs.reserve(cpu_items.size() * 2);
            for (const CpuItem& ci : cpu_items) {
                for (int32_t q0 = 0; q0 < ci.cnt; q0 += kc::MAXT) {
                    kc::ExpertJobMulti jb;
                    jb.blob = ci.g;
                    jb.up = ci.u;
                    jb.down = ci.d;
                    jb.nt = std::min<int32_t>(kc::MAXT, ci.cnt - q0);
                    for (int qi = 0; qi < jb.nt; ++qi) {
                        const int32_t row = off[(size_t) ci.e] + q0 + qi;
                        jb.nact[qi] = cact.data() + (size_t) src_h[row] * kc::kNativeActBytes;
                        jb.out[qi] = h_cdm + (size_t) (row - R_cpu_base) * nx;
                    }
                    jobs.push_back(jb);
                }
            }
            if (cudaEventSynchronize(sh_ev[2]) != cudaSuccess) return false;
            const auto tw0 = clk::now();
            struct QCtx {
                const kc::NativeFmt* f;
                const float* h_cx;
                uint8_t* cact;
                const int32_t* qidx;
                int nq, nx;
            } qctx{&f, h_cx, cact.data(), qidx.data(), (int) qidx.size(), nx};
            // h_cdm's last rows have left it before the pool is taken: the other stage's share must not wait for this GPU
            if (wait_cdm && sh_ev[1] && cudaEventSynchronize(sh_ev[1]) != cudaSuccess) return false;
            std::lock_guard<std::mutex> lk(m.pool_mu);
            const auto tp = clk::now();
            if (qctx.nq >= 32) {
                constexpr int kQChunk = 16;
                const int ntasks = (qctx.nq + kQChunk - 1) / kQChunk;
                m.pool->run_tasks(
                    [](void* a, int ti) {
                        const auto* c = static_cast<const QCtx*>(a);
                        const int i0 = ti * 16, i1 = std::min(c->nq, i0 + 16);
                        for (int i = i0; i < i1; ++i) {
                            const int t = c->qidx[i];
                            kc::native_quant_act(*c->f, c->h_cx + (size_t) t * c->nx, c->cact + (size_t) t * kc::kNativeActBytes);
                        }
                    },
                    &qctx, ntasks);
            } else {
                for (int t : qidx) kc::native_quant_act(f, h_cx + (size_t) t * nx, cact.data() + (size_t) t * kc::kNativeActBytes);
            }
            m.pool->run_split_multi_native(f, jobs.data(), (int) jobs.size());
            const double work_ms = ms_since(tw0);
            const double pool_ms = ms_since(tp);
            cpu_ms = ms_since(tc);
            if (pool_ms > 0.5 && cpu_units > 0.0) {
                const double v = cpu_units * bytes / work_ms;
                const double r = m.share_cpu_rate.load(std::memory_order_relaxed);
                m.share_cpu_rate.store(r > 0.0 ? r + 0.3 * (v - r) : v, std::memory_order_relaxed);
            }
            return true;
        });
    }
    if (m.imx) {   // the imatrix collection: each routed expert's squared inputs (its tokens' FFN rows)
        cudaMemcpyAsync(imx_order, order.data(), (size_t) nu * sizeof(int32_t), cudaMemcpyHostToDevice, s);   // pageable: staged
        // moex (2026-11-27): a latent MoE's experts (Hy4-flash, ERNIE-5.5) read the latent rows, nx wide - the hidden rows
        // were summed here before; elsewhere nx = n and the rows are cur, as before
        dsv41_imx_sumsq(lat ? hxl : cur, nx, d_src, d_abs, imx_order, nu, nx, m.imx->gu[(size_t) il], s);
        for (int e = 0; e < E; ++e) m.imx->cnt[(size_t) il * E + e] += (uint64_t) cnt[(size_t) e];
    }
    // the walk: the routed experts in id order; resident from their slots, streamed from the ring
    const bool mix = f.mixed_gu();
    const bool ng = f.non_gated;
    const size_t gu_half = mmq::matrix_bytes(f.gu_type, nf, nx);
    const size_t up_half = mix ? mmq::matrix_bytes(f.up_type(), nf, nx) : gu_half;
    const size_t d_bytes = mmq::matrix_bytes(f.d_type, nx, nf);
    // THE GROUP STRIDE IS THIS LAYER'S: MMQ takes an expert's stride in blocks of its type (expert_bytes / type_size), and a
    // mixed GGUF's largest matrices (gub_max: MiMo's IQ3_XXS gate+up, 6,422,528 B) are no whole number of another type's blocks
    // (Q2_K's 84 B) - the stride truncated, every expert after a group's first read at a misaligned offset (NaN scales); the
    // group buffers are sized for the largest layer, so this layer's exact matrices always fit
    const size_t gub = ng ? gu_half : 2 * gu_half, db = d_bytes;
    const size_t up_base = mix ? (((size_t) kGroup * gu_half + kMmqTail + 255) & ~(size_t) 255) : 0;
    const bool same_q8 = !mix || mmq_q8_layout(f.gu_type) == mmq_q8_layout(f.up_type());
    const size_t kend = str.wave_mode ? str.wave_end : str.start[(size_t) il + 1];
    mmq::GatherGroup gg;
    int gslots[kGroup];
    int gn = 0;   // the open group's streamed slots not yet gathered
    auto flush = [&]() {
        if (gg.n <= gg.first) return;
        if (gn > 0) cudaStreamWaitEvent(s, copied[(size_t) gslots[gn - 1]], 0);   // the copies land in order
        if (str.have || str.ram_ahead || str.lm_route_ahead || str.wave_mode)   // moex (§33 / RAM_AHEAD / LM_ROUTE_AHEAD): slots may have landed out of order
            for (int i = 0; i + 1 < gn; ++i) cudaStreamWaitEvent(s, copied[(size_t) gslots[i]], 0);
        if (ng) {
            if (!mmq::gather_native_group_nongated(gg, gu_half, f.down_off, d_bytes, mb.grp_gu, gub, mb.grp_d, db, s))
                for (int i = gg.first; i < gg.n; ++i) {
                    const uint8_t* b = gg.blob[i];
                    mmq::gather_native_nongated(b, gu_half, b + f.down_off, d_bytes, mb.grp_gu + (size_t) i * gub,
                                                mb.grp_d + (size_t) i * db, s);
                }
        } else if (mix) {
            bailingmoe3_gather_mixed_group(gg.blob, gg.first, gg.n, f.up_off, gu_half, up_half, f.down_off, d_bytes,
                                           mb.grp_gu, mb.grp_gu + up_base, mb.grp_d, s);
        } else if (!mmq::gather_native_group(gg, f.up_off, gu_half, f.down_off, d_bytes, mb.grp_gu, gub, mb.grp_d, db, s))
            for (int i = gg.first; i < gg.n; ++i) {
                const uint8_t* b = gg.blob[i];
                mmq::gather_native(b, b + f.up_off, gu_half, b + f.down_off, d_bytes, mb.grp_gu + (size_t) i * gub,
                                   mb.grp_d + (size_t) i * db, s);
            }
        if (gn > 0 && !str.hold) {   // one event releases the group's slots (moex #76: not while a window holds them)
            const int rel = gslots[gn - 1];
            cudaEventRecord(used[(size_t) rel], s);
            for (int i = 0; i < gn; ++i) used_of[(size_t) gslots[i]] = rel;
        }
        gn = 0;
        gg.first = gg.n;
    };
    auto products = [&](int j0, int ngx, int gi) {
        const int32_t r0 = abs_h[j0], nr = abs_h[j0 + ngx] - r0;
        int32_t maxr = 0;
        for (int i = j0; i < j0 + ngx; ++i) maxr = std::max(maxr, cnt[(size_t) order[(size_t) i]]);
        if (mix) {
            cudaMemsetAsync(mb.grp_gu + (size_t) ngx * gu_half, 0, kMmqTail, s);
            cudaMemsetAsync(mb.grp_gu + up_base + (size_t) ngx * up_half, 0, kMmqTail, s);
            cudaMemsetAsync(mb.grp_d + (size_t) ngx * db, 0, kMmqTail, s);
            mmq::Product gp;
            gp.w = mb.grp_gu;
            gp.type = f.gu_type;
            gp.w_rows = nf;
            gp.w_cols = nx;
            gp.expert_bytes = gu_half;
            gp.n = ngx;
            gp.xq = mb.xq;
            gp.ids = mb.ident;
            gp.max_rows = maxr;
            gp.ld_dst = mb.ld_gu;
            mmq::Product up = gp;
            up.w = mb.grp_gu + up_base;
            up.type = f.up_type();
            up.expert_bytes = up_half;
            if (same_q8) {
                gp.bounds = d_abs + j0;
                gp.total_rows = R_gpu;
                gp.dst = mb.gu;
                mq->run(gp, s);
                up.bounds = d_abs + j0;
                up.total_rows = R_gpu;
                up.dst = mb.gu + nf;
                mq->run(up, s);
            } else {
                mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.gu_type, nx, nx, nr, s);
                gp.bounds = d_rel + gi * (kGroup + 1);
                gp.total_rows = nr;
                gp.dst = mb.gu + (size_t) r0 * mb.ld_gu;
                mq->run(gp, s);
                mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.up_type(), nx, nx, nr, s);
                up.bounds = d_rel + gi * (kGroup + 1);
                up.total_rows = nr;
                up.dst = mb.gu + (size_t) r0 * mb.ld_gu + nf;
                mq->run(up, s);
            }
        } else {
            cudaMemsetAsync(mb.grp_gu + (size_t) ngx * gub, 0, kMmqTail, s);
            cudaMemsetAsync(mb.grp_d + (size_t) ngx * db, 0, kMmqTail, s);
            if (grp_scoped) mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.gu_type, nx, nx, nr, s);
            mmq::Product gu;
            gu.w = mb.grp_gu;
            gu.type = f.gu_type;
            gu.w_rows = ng ? nf : 2 * nf;
            gu.w_cols = nx;
            gu.expert_bytes = gub;
            gu.n = ngx;
            gu.xq = mb.xq;
            gu.bounds = grp_scoped ? (d_rel + gi * (kGroup + 1)) : (d_abs + j0);
            gu.ids = mb.ident;
            gu.total_rows = grp_scoped ? nr : R_gpu;
            gu.max_rows = maxr;
            gu.dst = mb.gu;
            gu.ld_dst = mb.ld_gu;
            mq->run(gu, s);
        }
        float* gu_row = grp_scoped ? mb.gu : (mb.gu + (size_t) r0 * mb.ld_gu);
        float* hb_row = mb.hb ? (grp_scoped ? mb.hb : (mb.hb + (size_t) r0 * nf)) : nullptr;
        if (ng) {   // (Mistral 5's non-gated experts: the decode path's activation kernel, the exact tanhf - the MMQ library is
                    // built with -use_fast_math)
            static const bool fused_act_mmq = [] {
                const char* e = std::getenv("STRATA_M5_PREFILL_FUSED_ACT");
                return !(e && e[0] == '0');
            }();
            if (fused_act_mmq && !m.imx && f.d_type == 39 /* GGML_TYPE_MXFP4 */ && (nf & 3) == 0) {
                m5_clamped_relu2_quant_mmq_d4(gu_row, mb.ld_gu, mb.hq, nr, nf, f.relu2_clamp, s);
            } else {
                float* dst_act = hb_row ? hb_row : gu_row;
                if (mb.ld_gu == nf) {
                    m5_clamped_relu2(gu_row, dst_act, (int64_t) nr * nf, f.relu2_clamp, s);
                } else {
                    m5_clamped_relu2_strided(gu_row, mb.ld_gu, dst_act, hb_row ? nf : mb.ld_gu,
                                             nr, nf, f.relu2_clamp, s);
                }
                mmq::quantize(dst_act, nullptr, mb.hq, f.d_type, nf, hb_row ? nf : mb.ld_gu, nr, s);
            }
        } else {
            static const bool fused_glu_mmq = [] {
                const char* e = std::getenv("STRATA_DSV41_PREFILL_FUSED_ACT");
                return !(e && e[0] == '0');
            }();
            if (fused_glu_mmq && !m.imx &&
                swiglu_clamp_quant_mmq(gu_row, mb.ld_gu, mb.hq, f.d_type, nr, nf, f.swiglu_limit, f.post_silu_clamp, s)) {
                // Fused bit-exact SwiGLU + MMQ Q8_1 quantization completed directly into mb.hq.
            } else if (hb_row) {   // STRATA_X_MOE_ALIAS=0
                if (f.post_silu_clamp && f.swiglu_limit > 0.0f)
                    bailingmoe3_swiglu_clamp_split(gu_row, hb_row, nr, nf, f.swiglu_limit, s);
                else
                    swiglu_clamp_split(gu_row, hb_row, nr, nf, f.swiglu_limit, s);
                mmq::quantize(hb_row, nullptr, mb.hq, f.d_type, nf, nf, nr, s);
            } else {
                if (f.post_silu_clamp && f.swiglu_limit > 0.0f)
                    bailingmoe3_swiglu_clamp_inplace(gu_row, nr, nf, f.swiglu_limit, s, mb.ld_gu);
                else
                    swiglu_clamp_inplace(gu_row, nr, nf, f.swiglu_limit, s, mb.ld_gu);
                mmq::quantize(gu_row, nullptr, mb.hq, f.d_type, nf, mb.ld_gu, nr, s);
            }
        }
        if (m.imx)   // the imatrix: the group's SwiGLU rows (absolute rows; read before the down product reuses gu)
            dsv41_imx_sumsq(mb.hb ? mb.hb : mb.gu, mb.hb ? nf : mb.ld_gu, nullptr, d_abs + j0, imx_order + j0, ngx, nf,
                            m.imx->dn[(size_t) il], s);
        mmq::Product dn;
        dn.w = mb.grp_d;
        dn.type = f.d_type;
        dn.w_rows = nx;
        dn.w_cols = nf;
        dn.expert_bytes = db;
        dn.n = ngx;
        dn.xq = mb.hq;
        dn.bounds = d_rel + gi * (kGroup + 1);
        dn.ids = mb.ident;
        dn.total_rows = nr;
        dn.max_rows = maxr;
        dn.dst = mb.dm + (size_t) r0 * nx;
        dn.ld_dst = nx;
        mq->run(dn, s);
        if (m.sync_check) {
            std::string e2;
            if (!sync_check("MoE group products", il, e2)) fprintf(stderr, "strata-x: %s (types %d / %d, group of %d)\n", e2.c_str(), f.gu_type, f.d_type, ngx);
        }
    };
    auto give_back = [&]() {
        if (!str.hold) str.consumed.store(str.k, std::memory_order_release);
    };
    auto release_to = [&](int32_t e_stop) {   // stream entries the routing did not pick: only their slots go back
        while (str.k < kend && str.seq[str.k].e < e_stop) {
            if (str.hold) {   // moex (#76): the window's later chunks may route them - they stay
                ++str.k;
                continue;
            }
            if (gn > 0) flush();
            const int sl = (int) (str.k % (size_t) ring_n);
            cudaEventRecord(used[(size_t) sl], s);
            used_of[(size_t) sl] = sl;
            ++str.k;
            if (gn == 0) give_back();
        }
    };
    const bool time_m5_gpu = str.wave_mode && !str.wave_save_dm && !str.wave_first_chunk &&
                             cpu_sh_cfg > 0 && !m5_wave_ev_pend && ssd_sh_ev[0] && ssd_sh_ev[1] && nu > 0;
    if (time_m5_gpu) {
        ssd_sh_pend_bytes = 0.0;   // (a short read's sample not read yet: these events were its own)
        cudaEventRecord(ssd_sh_ev[0], s);
    }
    int n_gpu_streamed = 0;
    int cur_gi = 0;
    for (int j = 0; j < nu; ++j) {
        const int32_t e = order[(size_t) j];
        release_to(e);
        const int j0 = g_j0[(size_t) cur_gi], ngx = g_ngx[(size_t) cur_gi];
        const int qi = j - j0;
        const uint8_t* blob;
        if (str.k < kend && str.seq[str.k].e == e) {
            const int sl = (int) (str.k % (size_t) ring_n);
            str.wait_issued(str.k + 1);
            blob = ring + (size_t) sl * ring_stride;
            gslots[gn++] = sl;
            ++str.k;
            ++n_gpu_streamed;
            if (!str.hold) st.streamed++;
        } else {
            const int32_t slot = m.resident[(size_t) il * E + e];
            if (slot < 0) return m.fail(err, "an expert is neither resident nor streamed");
            blob = m.slot_ptr(slot);
        }
        gg.blob[qi] = blob;
        gg.n = qi + 1;
        if (qi + 1 == ngx) {
            flush();
            gg = mmq::GatherGroup{};
            give_back();   // the group is gathered: its ring slots are free for the issuer
            products(j0, ngx, cur_gi);
            ++cur_gi;
        }
    }
    if (time_m5_gpu) {
        cudaEventRecord(ssd_sh_ev[1], s);
        m5_wave_ev_pend = true;
        m5_wave_ev_k = 1;
    }
    release_to(wave_sub ? str.wave_e1 : E);
    give_back();
    if (str.wave_save_dm) {
        if (str.wave_gpu_accum) {
            if (str.wave_acc_d) {
                m5_wave_accum_rows(mb.dm, d_slot, w_use, str.wave_acc_d, nx, k, T, !str.wave_first, s);
            } else {
                if (!str.wave_first)
                    cudaMemcpyAsync(hml, str.wave_acc_h, (size_t) T * (size_t) nx * sizeof(float), cudaMemcpyHostToDevice, s);
                m5_wave_accum_rows(mb.dm, d_slot, w_use, hml, nx, k, T, !str.wave_first, s);
                cudaMemcpyAsync(str.wave_acc_h, hml, (size_t) T * (size_t) nx * sizeof(float), cudaMemcpyDeviceToHost, s);
            }
        } else {
            if (R_gpu > 0)
                cudaMemcpyAsync(str.wave_dm_h + (size_t) str.wave_dm_prev * (size_t) nx, mb.dm,
                                (size_t) R_gpu * (size_t) nx * sizeof(float), cudaMemcpyDeviceToHost, s);
            str.wave_dm_saved = R_gpu;
        }
        st.ms_prefill_moe += ms_since(t0);
        return true;
    }
    if (str.wave_merge_dm && !str.wave_gpu_accum) {
        const int32_t R_prev = R - R_gpu - R_cpu;
        if (R_prev != str.wave_dm_prev)
            return m.fail(err, "mistral5 wave merge row count mismatch (" + std::to_string(R_prev) + " vs " +
                                   std::to_string(str.wave_dm_prev) + ")");
        if (R_prev > 0)
            cudaMemcpyAsync(mb.dm + (size_t) R_gpu * (size_t) nx, str.wave_dm_h,
                            (size_t) R_prev * (size_t) nx * sizeof(float), cudaMemcpyHostToDevice, s);
    }
    if (time_ssd_copies && n_gpu_streamed >= 8) {
        str.wait_issued(kend, true);
        if (!str.stop.load(std::memory_order_acquire)) {
            cudaEventRecord(ssd_sh_ev[1], cs);
            ssd_sh_pend_bytes = (double) n_gpu_streamed * (double) f.bytes;
            ssd_sh_pend_n_ssd = share_n_ssd;
            ssd_sh_pend_n_gpu = n_gpu_streamed;
        }
    }
    if (R_cpu > 0) {
        const bool ok = cpu_fut.get();
        hold_guard.release();
        if (!ok) return m.fail(err, "the SSD CPU-share's FFN inputs failed to land");
        cudaMemcpyAsync(mb.dm + (size_t) R_cpu_base * nx, h_cdm, (size_t) R_cpu * nx * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaEventRecord(sh_ev[1], s);
        sh_cdm_pend = true;
        st.ms_prefill_cpu += cpu_ms;
    }
    if (lat) {   // the sum in the latent, then routed_up, the shared expert and the MLP's post-norm
        if (str.wave_gpu_accum && str.wave_merge_dm) {
            if (str.wave_acc_d) {
                m5_wave_accum_rows(mb.dm, d_slot, w_use, str.wave_acc_d, nx, k, T, true, s);
                cudaMemcpyAsync(hml, str.wave_acc_d, (size_t) T * (size_t) nx * sizeof(float), cudaMemcpyDeviceToDevice, s);
            } else {
                cudaMemcpyAsync(hml, str.wave_acc_h, (size_t) T * (size_t) nx * sizeof(float), cudaMemcpyHostToDevice, s);
                m5_wave_accum_rows(mb.dm, d_slot, w_use, hml, nx, k, T, true, s);
            }
        } else {
            moe_combine_rows(mb.dm, d_slot, w_use, nullptr, hml, nx, k, T, s);
        }
        hy4_moe_out(il, T, out);
    } else {
        moe_combine_rows(mb.dm, d_slot, w_use, hp.shexp ? shared : nullptr, out, n, k, T, s);
    }
    st.ms_prefill_moe += ms_since(t0);
    return true;
}

/// A chunk's MoE with no stream (EngineOptions::cpu_read, a mid-size prompt segment): the routing to the host as moe_prompt's,
/// then the routed experts split by the VRAM tier - the resident ones' rows first in the row map, walked as MMQ groups from
/// their slots on the GPU (moe_prompt's products), the others' rows after them, computed by the CPU pool at the same time: each
/// expert once over all of its tokens (jobs of up to MAXT tokens: the multi-token kernels decode a row once per job) from its
/// RAM copy - then one upload of the CPU's rows and moe_prompt's combine.  The arithmetic per routed pair is the decode
/// windows' (the GPU's MMQ or the pool's), only the grouping differs.
bool Stage::moe_prompt_cpu(int il, int T, std::string& err) {
    const Layer& l = L[(size_t) il];
    const kc::NativeFmt& f = l.fmt;
    const int n = (int) hp.n_embd, E = (int) hp.n_expert, k = (int) hp.n_used, nf = (int) hp.ff_exp(il);
    const bool lat = (bool) l.r_down;   // Hy4-flash's and ERNIE-5.5's latent MoE (moe_prompt's)
    const int nx = lat ? (int) hp.ex() : n;
    const int R = T * k;
    const auto t0 = clk::now();
    // the host's buffers for this chunk (pinned rows in, the CPU's expert rows out)
    if (h_cx_rows < T) {
        // moex (2026-11-26): the share path's last copy into h_cx (sh_ev[2]) may still be in flight - with no CPU rows nothing
        // waited for it - and the buffer is freed here
        if (sh_ev[2]) cudaEventSynchronize(sh_ev[2]);
        host_free(h_cx);
        h_cx_rows = 0;
        if (!(h_cx = static_cast<float*>(host_buf((size_t) T * n * sizeof(float))))) return m.fail(err, "CPU-read rows (out of memory)");   // (nx <= n)
        h_cx_rows = T;
    }
    if (h_cdm_rows < R) {
        if (sh_cdm_pend && sh_ev[1]) cudaEventSynchronize(sh_ev[1]);   // (a share's last copy out of it, as above)
        sh_cdm_pend = false;
        host_free(h_cdm);
        h_cdm_rows = 0;
        if (!(h_cdm = static_cast<float*>(host_buf((size_t) R * n * sizeof(float))))) return m.fail(err, "CPU expert rows (out of memory)");
        h_cdm_rows = R;
    }
    const float* r_in = (hp.arch == Arch::mistral5 && l.m5_sc_norm) ? m5_sc_x : cur;
    gemv_dt(l.gate_inp, r_in, router, n, (int) l.gate_inp.n_out(), T);   // (ERNIE-5.5: 2 E logits)
    route(il, T, d_toks, m.prompt_pen_for(il));
    if (!sync_check("MoE routing", il, err)) return false;
    cudaMemcpyAsync(h_ids, ids, (size_t) R * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (lat) hy4_moe_in(il, T, r_in);
    cudaMemcpyAsync(h_cx, lat ? hxl : cur, (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaEventRecord(ev, s);
    for (int b0 = 0; hp.shexp && b0 < T; b0 += SB) {   // the shared expert while the host waits for the routing
        const int tn = std::min(SB, T - b0);
        swiglu_ffn(il, tn, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il], cur + (size_t) b0 * n, shared + (size_t) b0 * n);
    }
    const auto tw = clk::now();
    if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "the routing's readback failed");
    st.ms_prefill_wait += ms_since(tw);
    m.trace_route(1000 + il, T, k, h_ids);   // (STRATA_ROUTE_TRACE: a prompt chunk's layer, marked + 1000)
    if (!image_batch && !img_mix) m.lead_trace(il, T, k, h_ids, router, l.probs_b, s, di);   // (moex: LEAD_TRACE; text only)
    // the counting sort, the resident experts' rows first
    std::vector<int32_t> cnt((size_t) E, 0), off((size_t) E, 0);
    for (int i = 0; i < R; ++i) {
        const int e = h_ids[i];
        if (e < 0 || e >= E) return m.fail(err, "router produced expert " + std::to_string(e));
        cnt[(size_t) e]++;
    }
    std::vector<int32_t> gpu_order, cpu_order;
    for (int e = 0; e < E; ++e)
        if (cnt[(size_t) e] > 0) (m.n_slots && m.resident[(size_t) il * E + e] >= 0 ? gpu_order : cpu_order).push_back(e);
    int32_t p = 0;
    for (int e : gpu_order) off[(size_t) e] = p, p += cnt[(size_t) e];
    const int32_t R_gpu = p;
    for (int e : cpu_order) off[(size_t) e] = p, p += cnt[(size_t) e];
    int32_t* src_h = h_grp;
    int32_t* slot_h = h_grp + R;
    {
        std::vector<int32_t> fill(off);
        for (int i = 0; i < R; ++i) {
            const int e = h_ids[i];
            const int32_t q = fill[(size_t) e]++;
            slot_h[i] = q;
            src_h[q] = i / k;
        }
    }
    const int nu = (int) gpu_order.size();
    const bool grp_scoped = mb.cap_grp > 0 && mb.cap_grp < mb.rows;
    std::vector<int32_t> g_j0, g_ngx;
    if (grp_scoped) {
        g_j0.reserve((size_t) nu);
        g_ngx.reserve((size_t) nu);
        int j = 0;
        while (j < nu) {
            const int j0 = j;
            int64_t gr = 0;
            while (j < nu && j - j0 < kGroup) {
                const int64_t ce = cnt[(size_t) gpu_order[(size_t) j]];
                if (j > j0 && gr + ce > mb.cap_grp) break;
                gr += ce;
                ++j;
            }
            g_j0.push_back(j0);
            g_ngx.push_back(j - j0);
        }
    } else {
        const int ngr0 = (nu + kGroup - 1) / kGroup;
        g_j0.reserve((size_t) ngr0);
        g_ngx.reserve((size_t) ngr0);
        for (int gi = 0; gi < ngr0; ++gi) {
            const int j0 = gi * kGroup;
            g_j0.push_back(j0);
            g_ngx.push_back(std::min(kGroup, nu - j0));
        }
    }
    const int ngr = (int) g_j0.size();
    int32_t* abs_h = slot_h + R;
    int32_t* rel_h = abs_h + (nu + 1);
    for (int j = 0; j < nu; ++j) abs_h[j] = off[(size_t) gpu_order[(size_t) j]];
    abs_h[nu] = R_gpu;
    for (int gi = 0; gi < ngr; ++gi) {
        const int j0 = g_j0[(size_t) gi], ngx = g_ngx[(size_t) gi];
        for (int qi = 0; qi <= kGroup; ++qi)
            rel_h[gi * (kGroup + 1) + qi] = abs_h[j0 + std::min(ngx, qi)] - abs_h[j0];
    }
    const size_t ints = (size_t) (2 * R + (nu + 1) + ngr * (kGroup + 1));
    cudaMemcpyAsync(mb.grp, h_grp, ints * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int32_t* d_src = mb.grp;
    const int32_t* d_slot = mb.grp + R;
    const int32_t* d_abs = d_slot + R;
    const int32_t* d_rel = d_abs + (nu + 1);
    // 1. the GPU's part, queued: the resident experts as MMQ groups from their slots (moe_prompt's walk without the ring)
    if (nu > 0) {
        const bool mix = f.mixed_gu();
        const bool ng = f.non_gated;
        const bool same_q8 = !mix || mmq_q8_layout(f.gu_type) == mmq_q8_layout(f.up_type());
        if (same_q8 && !grp_scoped) mmq::quantize(lat ? hxl : cur, d_src, mb.xq, f.gu_type, nx, nx, R_gpu, s);
        const size_t gu_half = mmq::matrix_bytes(f.gu_type, nf, nx);
        const size_t up_half = mix ? mmq::matrix_bytes(f.up_type(), nf, nx) : gu_half;
        const size_t d_bytes = mmq::matrix_bytes(f.d_type, nx, nf);
        const size_t gub = ng ? gu_half : 2 * gu_half, db = d_bytes;
        const size_t up_base = mix ? (((size_t) kGroup * gu_half + kMmqTail + 255) & ~(size_t) 255) : 0;
        for (int gi = 0; gi < ngr; ++gi) {
            const int j0 = g_j0[(size_t) gi], ngx = g_ngx[(size_t) gi];
            mmq::GatherGroup gg;
            for (int qi = 0; qi < ngx; ++qi) gg.blob[qi] = m.slot_ptr(m.resident[(size_t) il * E + gpu_order[(size_t) (j0 + qi)]]);
            gg.n = ngx;
            if (ng) {
                if (!mmq::gather_native_group_nongated(gg, gu_half, f.down_off, d_bytes, mb.grp_gu, gub, mb.grp_d, db, s))
                    for (int i = 0; i < ngx; ++i) {
                        const uint8_t* b = gg.blob[i];
                        mmq::gather_native_nongated(b, gu_half, b + f.down_off, d_bytes, mb.grp_gu + (size_t) i * gub,
                                                    mb.grp_d + (size_t) i * db, s);
                    }
            } else if (mix) {
                bailingmoe3_gather_mixed_group(gg.blob, 0, ngx, f.up_off, gu_half, up_half, f.down_off, d_bytes,
                                               mb.grp_gu, mb.grp_gu + up_base, mb.grp_d, s);
            } else if (!mmq::gather_native_group(gg, f.up_off, gu_half, f.down_off, d_bytes, mb.grp_gu, gub, mb.grp_d, db, s))
                for (int i = 0; i < ngx; ++i) {
                    const uint8_t* b = gg.blob[i];
                    mmq::gather_native(b, b + f.up_off, gu_half, b + f.down_off, d_bytes, mb.grp_gu + (size_t) i * gub,
                                       mb.grp_d + (size_t) i * db, s);
                }
            const int32_t r0 = abs_h[j0], nr = abs_h[j0 + ngx] - r0;
            int32_t maxr = 0;
            for (int i = j0; i < j0 + ngx; ++i) maxr = std::max(maxr, cnt[(size_t) gpu_order[(size_t) i]]);
            if (mix) {
                cudaMemsetAsync(mb.grp_gu + (size_t) ngx * gu_half, 0, kMmqTail, s);
                cudaMemsetAsync(mb.grp_gu + up_base + (size_t) ngx * up_half, 0, kMmqTail, s);
                cudaMemsetAsync(mb.grp_d + (size_t) ngx * db, 0, kMmqTail, s);
                mmq::Product gp;
                gp.w = mb.grp_gu;
                gp.type = f.gu_type;
                gp.w_rows = nf;
                gp.w_cols = nx;
                gp.expert_bytes = gu_half;
                gp.n = ngx;
                gp.xq = mb.xq;
                gp.ids = mb.ident;
                gp.max_rows = maxr;
                gp.ld_dst = mb.ld_gu;
                mmq::Product up = gp;
                up.w = mb.grp_gu + up_base;
                up.type = f.up_type();
                up.expert_bytes = up_half;
                if (same_q8) {
                    gp.bounds = d_abs + j0;
                    gp.total_rows = R_gpu;
                    gp.dst = mb.gu;
                    mq->run(gp, s);
                    up.bounds = d_abs + j0;
                    up.total_rows = R_gpu;
                    up.dst = mb.gu + nf;
                    mq->run(up, s);
                } else {
                    mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.gu_type, nx, nx, nr, s);
                    gp.bounds = d_rel + gi * (kGroup + 1);
                    gp.total_rows = nr;
                    gp.dst = mb.gu + (size_t) r0 * mb.ld_gu;
                    mq->run(gp, s);
                    mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.up_type(), nx, nx, nr, s);
                    up.bounds = d_rel + gi * (kGroup + 1);
                    up.total_rows = nr;
                    up.dst = mb.gu + (size_t) r0 * mb.ld_gu + nf;
                    mq->run(up, s);
                }
            } else {
                cudaMemsetAsync(mb.grp_gu + (size_t) ngx * gub, 0, kMmqTail, s);
                cudaMemsetAsync(mb.grp_d + (size_t) ngx * db, 0, kMmqTail, s);
                if (grp_scoped) mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.gu_type, nx, nx, nr, s);
                mmq::Product gu;
                gu.w = mb.grp_gu;
                gu.type = f.gu_type;
                gu.w_rows = ng ? nf : 2 * nf;
                gu.w_cols = nx;
                gu.expert_bytes = gub;
                gu.n = ngx;
                gu.xq = mb.xq;
                gu.bounds = grp_scoped ? (d_rel + gi * (kGroup + 1)) : (d_abs + j0);
                gu.ids = mb.ident;
                gu.total_rows = grp_scoped ? nr : R_gpu;
                gu.max_rows = maxr;
                gu.dst = mb.gu;
                gu.ld_dst = mb.ld_gu;
                mq->run(gu, s);
            }
            float* gu_row = grp_scoped ? mb.gu : (mb.gu + (size_t) r0 * mb.ld_gu);
            float* hb_row = mb.hb ? (grp_scoped ? mb.hb : (mb.hb + (size_t) r0 * nf)) : nullptr;
            if (ng) {
                static const bool fused_act_mmq = [] {
                    const char* e = std::getenv("STRATA_M5_PREFILL_FUSED_ACT");
                    return !(e && e[0] == '0');
                }();
                if (fused_act_mmq && f.d_type == 39 /* GGML_TYPE_MXFP4 */ && (nf & 3) == 0) {
                    m5_clamped_relu2_quant_mmq_d4(gu_row, mb.ld_gu, mb.hq, nr, nf, f.relu2_clamp, s);
                } else {
                    float* dst_act = hb_row ? hb_row : gu_row;
                    if (mb.ld_gu == nf) {
                        m5_clamped_relu2(gu_row, dst_act, (int64_t) nr * nf, f.relu2_clamp, s);
                    } else {
                        m5_clamped_relu2_strided(gu_row, mb.ld_gu, dst_act, hb_row ? nf : mb.ld_gu,
                                                 nr, nf, f.relu2_clamp, s);
                    }
                    mmq::quantize(dst_act, nullptr, mb.hq, f.d_type, nf, hb_row ? nf : mb.ld_gu, nr, s);
                }
            } else {
                static const bool fused_glu_mmq = [] {
                    const char* e = std::getenv("STRATA_DSV41_PREFILL_FUSED_ACT");
                    return !(e && e[0] == '0');
                }();
                if (fused_glu_mmq && !m.imx &&
                    swiglu_clamp_quant_mmq(gu_row, mb.ld_gu, mb.hq, f.d_type, nr, nf, f.swiglu_limit, f.post_silu_clamp, s)) {
                } else if (hb_row) {   // STRATA_X_MOE_ALIAS=0
                    if (f.post_silu_clamp && f.swiglu_limit > 0.0f)
                        bailingmoe3_swiglu_clamp_split(gu_row, hb_row, nr, nf, f.swiglu_limit, s);
                    else
                        swiglu_clamp_split(gu_row, hb_row, nr, nf, f.swiglu_limit, s);
                    mmq::quantize(hb_row, nullptr, mb.hq, f.d_type, nf, nf, nr, s);
                } else {
                    if (f.post_silu_clamp && f.swiglu_limit > 0.0f)
                        bailingmoe3_swiglu_clamp_inplace(gu_row, nr, nf, f.swiglu_limit, s, mb.ld_gu);
                    else
                        swiglu_clamp_inplace(gu_row, nr, nf, f.swiglu_limit, s, mb.ld_gu);
                    mmq::quantize(gu_row, nullptr, mb.hq, f.d_type, nf, mb.ld_gu, nr, s);
                }
            }
            mmq::Product dn;
            dn.w = mb.grp_d;
            dn.type = f.d_type;
            dn.w_rows = nx;
            dn.w_cols = nf;
            dn.expert_bytes = db;
            dn.n = ngx;
            dn.xq = mb.hq;
            dn.bounds = d_rel + gi * (kGroup + 1);
            dn.ids = mb.ident;
            dn.total_rows = nr;
            dn.max_rows = maxr;
            dn.dst = mb.dm + (size_t) r0 * nx;
            dn.ld_dst = nx;
            mq->run(dn, s);
        }
    }
    // 2. meanwhile the CPU's part: every other routed expert once over its tokens, from its RAM copy (or the file's mapping)
    if (R_gpu < R) {
        const auto tc = clk::now();
        if (cact.size() < (size_t) T * kc::kNativeActBytes) cact.resize((size_t) T * kc::kNativeActBytes);
        for (int t = 0; t < T; ++t) kc::native_quant_act(f, h_cx + (size_t) t * nx, cact.data() + (size_t) t * kc::kNativeActBytes);
        std::vector<kc::ExpertJobMulti> jobs;
        jobs.reserve(cpu_order.size() * 2);
        for (int e : cpu_order) {
            const Engine::Impl::Src sr = m.src((int64_t) il * E + e);
            const bool one_blob = sr.u == sr.g + f.up_off && sr.d == sr.g + f.down_off;
            for (int32_t q0 = 0; q0 < cnt[(size_t) e]; q0 += kc::MAXT) {
                kc::ExpertJobMulti jb;
                jb.blob = sr.g;
                jb.up = one_blob ? nullptr : sr.u;
                jb.down = one_blob ? nullptr : sr.d;
                jb.nt = std::min<int32_t>(kc::MAXT, cnt[(size_t) e] - q0);
                for (int qi = 0; qi < jb.nt; ++qi) {
                    const int32_t row = off[(size_t) e] + q0 + qi;
                    jb.nact[qi] = cact.data() + (size_t) src_h[row] * kc::kNativeActBytes;
                    jb.out[qi] = h_cdm + (size_t) (row - R_gpu) * nx;
                }
                jobs.push_back(jb);
            }
        }
        {
            std::lock_guard<std::mutex> lk(m.pool_mu);   // the stages' threads share the pool (a multi-chunk read)
            m.pool->run_split_multi_native(f, jobs.data(), (int) jobs.size());
        }
        cudaMemcpyAsync(mb.dm + (size_t) R_gpu * nx, h_cdm, (size_t) (R - R_gpu) * nx * sizeof(float), cudaMemcpyHostToDevice, s);
        st.ms_prefill_cpu += ms_since(tc);
    }
    if (lat) {
        moe_combine_rows(mb.dm, d_slot, wts, nullptr, hml, nx, k, T, s);
        hy4_moe_out(il, T, out);
    } else {
        moe_combine_rows(mb.dm, d_slot, wts, hp.shexp ? shared : nullptr, out, n, k, T, s);
    }
    // the copy above reads h_cdm, the next layer's rows overwrite it: wait for it (the GPU's part is long done by now)
    if (R_gpu < R && cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "the CPU expert rows' upload failed");
    st.ms_prefill_moe += ms_since(t0);
    return true;
}

namespace {
/// the share's priors (Stage::moe_prompt_share) until this process has measured: a GPU's copies (bytes per ms; this box's x8
/// links carry ~6.3 / ~8.1 GB/s) and the pool on prompt jobs (blob bytes per ms per job unit; MiMo's 8.4K-token CPU read,
/// 10-08: ~0.6 ms a job of 8 tokens, a 1-token job ~0.25 ms)
constexpr double kShareLinkPrior = 6.5e6, kShareCpuPrior = 30.0e6;
/// a routed expert's pool cost in job units: jobs of up to MAXT tokens, each 1 + 0.2 per token past the first (a job decodes
/// each row once; every token adds its dot products)
double share_units(int32_t tokens) {
    const int32_t jobs = (tokens + kc::MAXT - 1) / kc::MAXT;
    return (double) jobs + 0.2 * (double) (tokens - jobs);
}
}  // namespace

/// moex: Strata 0.1.41's CPU share (src/prefill/prefill.cpp, STRATA_PREFILL_CPU_SHARE), in this engine's prompt path.  The
/// chunk's MoE with the CPU pool and the stream SHARING the routed experts the VRAM tier does not hold.  Per layer: the routing
/// to the host first (and the chunk's FFN inputs, for the pool), then the split - those experts by their token counts, the
/// fewest first, to the pool while that shortens the longer of the two sides (its estimated time against the GPU's copies of
/// the rest); the GPU's streamed through the ring by an issuer thread (only routed experts: the stream does not run ahead of
/// the routing) and walked after the resident ones as moe_prompt's MMQ groups, while the pool computes the CPU's on another
/// thread (moe_prompt_cpu's jobs); then the CPU's rows uploaded and moe_prompt's combine.  Both speeds are measured: the
/// pool's on these jobs (Engine::Impl::share_cpu_rate) and this GPU's on its copies (share_link: its link), EMAs over the
/// shared layers.  Upstream hands the pool a measured fraction of the experts of at most MAXT tokens; here an expert costs
/// the pool its jobs, so the split goes as far as the two sides balance - on this box (x8 links of ~7 GB/s a GPU, a 20-core
/// pool) the pool computes a lightly routed expert from RAM in a fraction of the time its copy takes.  A routed pair's
/// arithmetic is a decode window's: the GPU's MMQ or the pool's kernels, as the VRAM tier decides in decode - so, as
/// upstream's, the share changes which rounding a pair gets, not what is computed.
bool Stage::moe_prompt_share(int il, int T, std::string& err) {
    const Layer& l = L[(size_t) il];
    const kc::NativeFmt& f = l.fmt;
    const int n = (int) hp.n_embd, E = (int) hp.n_expert, k = (int) hp.n_used, nf = (int) hp.ff_exp(il);
    const bool lat = (bool) l.r_down;   // Hy4-flash's and ERNIE-5.5's latent MoE (moe_prompt's)
    const int nx = lat ? (int) hp.ex() : n;
    const int R = T * k;
    const auto t0 = clk::now();
    if (h_cx_rows < T) {
        // moex (2026-11-26): the share path's last copy into h_cx (sh_ev[2]) may still be in flight - with no CPU rows nothing
        // waited for it - and the buffer is freed here
        if (sh_ev[2]) cudaEventSynchronize(sh_ev[2]);
        host_free(h_cx);
        h_cx_rows = 0;
        if (!(h_cx = static_cast<float*>(host_buf((size_t) T * n * sizeof(float))))) return m.fail(err, "CPU-share rows (out of memory)");
        h_cx_rows = T;
    }
    if (!sh_ev[0])
        for (cudaEvent_t& e : sh_ev)
            if (cudaEventCreate(&e) != cudaSuccess) return m.fail(err, "the share's events");
    const float* r_in = (hp.arch == Arch::mistral5 && l.m5_sc_norm) ? m5_sc_x : cur;
    gemv_dt(l.gate_inp, r_in, router, n, (int) l.gate_inp.n_out(), T);   // (ERNIE-5.5: 2 E logits)
    route(il, T, d_toks, m.prompt_pen_for(il));
    if (!sync_check("MoE routing", il, err)) return false;
    cudaMemcpyAsync(h_ids, ids, (size_t) R * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaEventRecord(ev, s);
    if (lat) hy4_moe_in(il, T, r_in);
    cudaMemcpyAsync(h_cx, lat ? hxl : cur, (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToHost, s);   // the pool's inputs
    cudaEventRecord(sh_ev[2], s);
    for (int b0 = 0; hp.shexp && b0 < T; b0 += SB) {   // the shared expert while the host waits for the routing
        const int tn = std::min(SB, T - b0);
        swiglu_ffn(il, tn, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il], cur + (size_t) b0 * n, shared + (size_t) b0 * n);
    }
    const auto tw = clk::now();
    if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "the routing's readback failed");
    st.ms_prefill_wait += ms_since(tw);
    m.trace_route(1000 + il, T, k, h_ids);   // (STRATA_ROUTE_TRACE: a prompt chunk's layer, marked + 1000)
    if (!image_batch && !img_mix) m.lead_trace(il, T, k, h_ids, router, l.probs_b, s, di);   // (moex: LEAD_TRACE; text only)
    // the previous shared layer's copies: done (this stream waited for them before its products), so their span is final
    if (sh_pend_bytes > 0.0) {
        float ms = 0.0f;
        if (cudaEventSynchronize(sh_ev[1]) == cudaSuccess && cudaEventElapsedTime(&ms, sh_ev[0], sh_ev[1]) == cudaSuccess && ms > 0.05f) {
            const double v = sh_pend_bytes / ms;
            share_link = share_link > 0.0 ? share_link + 0.3 * (v - share_link) : v;
        }
        sh_pend_bytes = 0.0;
    }
    std::vector<int32_t> cnt((size_t) E, 0), off((size_t) E, 0);
    for (int i = 0; i < R; ++i) {
        const int e = h_ids[i];
        if (e < 0 || e >= E) return m.fail(err, "router produced expert " + std::to_string(e));
        cnt[(size_t) e]++;
    }
    // THE SPLIT: the routed experts not in VRAM, the fewest tokens first, to the pool while that shortens the longer side
    std::vector<int32_t> res_order, str_order, cpu_order;
    std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
    for (int e = 0; e < E; ++e) {
        if (cnt[(size_t) e] == 0) continue;
        if (m.n_slots && m.resident[(size_t) il * E + e] >= 0) res_order.push_back(e);
        else cand.emplace_back(cnt[(size_t) e], e);
    }
    std::sort(cand.begin(), cand.end());
    const double bytes = (double) f.bytes;
    const double link = share_link > 0.0 ? share_link : kShareLinkPrior;
    const double rate0 = m.share_cpu_rate.load(std::memory_order_relaxed), rate = rate0 > 0.0 ? rate0 : kShareCpuPrior;
    const double g = bytes / link;   // ms a streamed expert
    size_t take = 0;
    static const double fixed = [] {   // STRATA_X_SHARE_FRAC=x (A/B): a fixed fraction of them to the pool, the fewest first
        const char* e = std::getenv("STRATA_X_SHARE_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
    }();
    if (fixed >= 0.0) {
        take = std::min(cand.size(), (size_t) std::llround(fixed * (double) cand.size()));
    } else {
        double C = 0.0, G = g * (double) cand.size();
        for (; take < cand.size(); ++take) {
            const double c = share_units(cand[take].first) * bytes / rate;
            if (std::max(C + c, G - g) >= std::max(C, G)) break;
            C += c;
            G -= g;
        }
    }
    double units = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        if (i < take) {
            cpu_order.push_back(cand[i].second);
            units += share_units(cand[i].first);
        } else {
            str_order.push_back(cand[i].second);
        }
    }
    std::sort(cpu_order.begin(), cpu_order.end());
    std::sort(str_order.begin(), str_order.end());
    // the row map: the resident experts' rows, the streamed ones', then the pool's
    int32_t p = 0;
    for (int e : res_order) off[(size_t) e] = p, p += cnt[(size_t) e];
    for (int e : str_order) off[(size_t) e] = p, p += cnt[(size_t) e];
    const int32_t R_gpu = p, R_cpu = R - R_gpu;
    for (int e : cpu_order) off[(size_t) e] = p, p += cnt[(size_t) e];
    int32_t* src_h = h_grp;
    int32_t* slot_h = h_grp + R;
    {
        std::vector<int32_t> fill(off);
        for (int i = 0; i < R; ++i) {
            const int e = h_ids[i];
            const int32_t q = fill[(size_t) e]++;
            slot_h[i] = q;
            src_h[q] = i / k;
        }
    }
    std::vector<int32_t> gpu_order(res_order);
    gpu_order.insert(gpu_order.end(), str_order.begin(), str_order.end());
    const int nres = (int) res_order.size(), nu = (int) gpu_order.size();
    const bool grp_scoped = mb.cap_grp > 0 && mb.cap_grp < mb.rows;
    std::vector<int32_t> g_j0, g_ngx;
    if (grp_scoped) {
        g_j0.reserve((size_t) nu);
        g_ngx.reserve((size_t) nu);
        int j = 0;
        while (j < nu) {
            const int j0 = j;
            int64_t gr = 0;
            while (j < nu && j - j0 < kGroup) {
                const int64_t ce = cnt[(size_t) gpu_order[(size_t) j]];
                if (j > j0 && gr + ce > mb.cap_grp) break;
                gr += ce;
                ++j;
            }
            g_j0.push_back(j0);
            g_ngx.push_back(j - j0);
        }
    } else {
        const int ngr0 = (nu + kGroup - 1) / kGroup;
        g_j0.reserve((size_t) ngr0);
        g_ngx.reserve((size_t) ngr0);
        for (int gi = 0; gi < ngr0; ++gi) {
            const int j0 = gi * kGroup;
            g_j0.push_back(j0);
            g_ngx.push_back(std::min(kGroup, nu - j0));
        }
    }
    const int ngr = (int) g_j0.size();
    int32_t* abs_h = slot_h + R;
    int32_t* rel_h = abs_h + (nu + 1);
    for (int j = 0; j < nu; ++j) abs_h[j] = off[(size_t) gpu_order[(size_t) j]];
    abs_h[nu] = R_gpu;
    for (int gi = 0; gi < ngr; ++gi) {
        const int j0 = g_j0[(size_t) gi], ngx = g_ngx[(size_t) gi];
        for (int qi = 0; qi <= kGroup; ++qi)
            rel_h[gi * (kGroup + 1) + qi] = abs_h[j0 + std::min(ngx, qi)] - abs_h[j0];
    }
    const size_t ints = (size_t) (2 * R + (nu + 1) + ngr * (kGroup + 1));
    cudaMemcpyAsync(mb.grp, h_grp, ints * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int32_t* d_src = mb.grp;
    const int32_t* d_slot = mb.grp + R;
    const int32_t* d_abs = d_slot + R;
    const int32_t* d_rel = d_abs + (nu + 1);
    // 1. this layer's stream: the GPU's non-resident experts in id order, copied by the issuer thread as the ring allows
    Stream str;
    for (int e : str_order) str.seq.push_back({(int32_t) il, (int32_t) e});
    if (!str.seq.empty()) cudaEventRecord(sh_ev[0], cs);
    struct Join {
        Stream& s;
        ~Join() { stop_issuer(s); }
    } join{str};
    start_issuer(*this, str);
    // 2. the pool's experts on their own thread, from their RAM copies (or the file's mapping), as moe_prompt_cpu's jobs
    double cpu_ms = 0.0;   // before cpu_fut: the thread writes it, and a future from std::async waits for it when destroyed
    std::future<bool> cpu_fut;
    if (R_cpu > 0) {
        if (h_cdm_rows < R_cpu) {
            const int64_t want = std::max<int64_t>(R_cpu, h_cdm_rows + h_cdm_rows / 2);   // grow by half: few reallocations
            if (sh_cdm_pend && sh_ev[1]) cudaEventSynchronize(sh_ev[1]);   // (a share's last copy out of it)
            sh_cdm_pend = false;
            host_free(h_cdm);
            h_cdm_rows = 0;
            if (!(h_cdm = static_cast<float*>(host_buf((size_t) want * n * sizeof(float)))))
                return m.fail(err, "CPU-share expert rows (out of memory)");
            h_cdm_rows = want;
        }
        cpu_fut = std::async(std::launch::async, [this, &f, &cnt, &off, &cpu_order, &cpu_ms, src_h, R_gpu, T, n = nx, il, E, bytes, units]() -> bool {
            const auto tc = clk::now();
            cudaSetDevice(dev);
            if (cudaEventSynchronize(sh_ev[2]) != cudaSuccess) return false;   // the FFN inputs are on the host
            if (cact.size() < (size_t) T * kc::kNativeActBytes) cact.resize((size_t) T * kc::kNativeActBytes);
            std::vector<char> need((size_t) T, 0);
            for (int e : cpu_order)
                for (int32_t q = 0; q < cnt[(size_t) e]; ++q) need[(size_t) src_h[off[(size_t) e] + q]] = 1;
            for (int t = 0; t < T; ++t)
                if (need[(size_t) t]) kc::native_quant_act(f, h_cx + (size_t) t * n, cact.data() + (size_t) t * kc::kNativeActBytes);
            std::vector<kc::ExpertJobMulti> jobs;
            jobs.reserve(cpu_order.size() * 2);
            for (int e : cpu_order) {
                const Engine::Impl::Src sr = m.src((int64_t) il * E + e);
                const bool one_blob = sr.u == sr.g + f.up_off && sr.d == sr.g + f.down_off;
                for (int32_t q0 = 0; q0 < cnt[(size_t) e]; q0 += kc::MAXT) {
                    kc::ExpertJobMulti jb;
                    jb.blob = sr.g;
                    jb.up = one_blob ? nullptr : sr.u;
                    jb.down = one_blob ? nullptr : sr.d;
                    jb.nt = std::min<int32_t>(kc::MAXT, cnt[(size_t) e] - q0);
                    for (int qi = 0; qi < jb.nt; ++qi) {
                        const int32_t row = off[(size_t) e] + q0 + qi;
                        jb.nact[qi] = cact.data() + (size_t) src_h[row] * kc::kNativeActBytes;
                        jb.out[qi] = h_cdm + (size_t) (row - R_gpu) * n;
                    }
                    jobs.push_back(jb);
                }
            }
            std::lock_guard<std::mutex> lk(m.pool_mu);   // the stages' threads share the pool (a multi-chunk read)
            const auto tp = clk::now();
            m.pool->run_split_multi_native(f, jobs.data(), (int) jobs.size());
            const double pool_ms = ms_since(tp);
            cpu_ms = ms_since(tc);
            if (pool_ms > 0.5) {   // the pool's speed on these jobs, for the next layers' splits (under the lock: both stages')
                const double v = units * bytes / cpu_ms, r = m.share_cpu_rate.load(std::memory_order_relaxed);
                m.share_cpu_rate.store(r > 0.0 ? r + 0.3 * (v - r) : v, std::memory_order_relaxed);
            }
            return true;
        });
    }
    // 3. the GPU's walk: the resident experts' groups first (no copy to wait for), then the streamed ones as they land
    if (nu > 0) {
        const bool mix = f.mixed_gu();
        const bool same_q8 = !mix || mmq_q8_layout(f.gu_type) == mmq_q8_layout(f.up_type());
        if (same_q8 && !grp_scoped) mmq::quantize(lat ? hxl : cur, d_src, mb.xq, f.gu_type, nx, nx, R_gpu, s);
        const size_t gu_half = mmq::matrix_bytes(f.gu_type, nf, nx);
        const size_t up_half = mix ? mmq::matrix_bytes(f.up_type(), nf, nx) : gu_half;
        const size_t d_bytes = mmq::matrix_bytes(f.d_type, nx, nf);
        const bool ng = f.non_gated;
        const size_t gub = ng ? gu_half : 2 * gu_half, db = d_bytes;   // THIS layer's stride (moe_prompt's note)
        const size_t up_base = mix ? (((size_t) kGroup * gu_half + kMmqTail + 255) & ~(size_t) 255) : 0;
        mmq::GatherGroup gg;
        int gslots[kGroup];
        int gn = 0;
        auto flush = [&]() {
            if (gg.n <= gg.first) return;
            if (gn > 0) cudaStreamWaitEvent(s, copied[(size_t) gslots[gn - 1]], 0);   // the copies land in order
            if (str.have)   // moex (§33): ... but a kept ring's were issued by different chunks
                for (int i = 0; i + 1 < gn; ++i) cudaStreamWaitEvent(s, copied[(size_t) gslots[i]], 0);
            if (ng) {
                if (!mmq::gather_native_group_nongated(gg, gu_half, f.down_off, d_bytes, mb.grp_gu, gub, mb.grp_d, db, s))
                    for (int i = gg.first; i < gg.n; ++i) {
                        const uint8_t* b = gg.blob[i];
                        mmq::gather_native_nongated(b, gu_half, b + f.down_off, d_bytes, mb.grp_gu + (size_t) i * gub,
                                                    mb.grp_d + (size_t) i * db, s);
                    }
            } else if (mix) {
                bailingmoe3_gather_mixed_group(gg.blob, gg.first, gg.n, f.up_off, gu_half, up_half, f.down_off, d_bytes,
                                               mb.grp_gu, mb.grp_gu + up_base, mb.grp_d, s);
            } else if (!mmq::gather_native_group(gg, f.up_off, gu_half, f.down_off, d_bytes, mb.grp_gu, gub, mb.grp_d, db, s))
                for (int i = gg.first; i < gg.n; ++i) {
                    const uint8_t* b = gg.blob[i];
                    mmq::gather_native(b, b + f.up_off, gu_half, b + f.down_off, d_bytes, mb.grp_gu + (size_t) i * gub,
                                       mb.grp_d + (size_t) i * db, s);
                }
            if (gn > 0) {   // one event releases the group's slots
                const int rel = gslots[gn - 1];
                cudaEventRecord(used[(size_t) rel], s);
                for (int i = 0; i < gn; ++i) used_of[(size_t) gslots[i]] = rel;
            }
            gn = 0;
            gg.first = gg.n;
        };
        int cur_gi = 0;
        for (int j = 0; j < nu; ++j) {
            const int32_t e = gpu_order[(size_t) j];
            const int j0 = g_j0[(size_t) cur_gi], ngx = g_ngx[(size_t) cur_gi];
            const int qi = j - j0;
            const uint8_t* blob;
            if (j >= nres) {
                const int sl = (int) (str.k % (size_t) ring_n);
                str.wait_issued(str.k + 1);
                blob = ring + (size_t) sl * ring_stride;
                gslots[gn++] = sl;
                ++str.k;
                st.streamed++;
            } else {
                blob = m.slot_ptr(m.resident[(size_t) il * E + e]);
            }
            gg.blob[qi] = blob;
            gg.n = qi + 1;
            if (qi + 1 == ngx) {
                flush();
                gg = mmq::GatherGroup{};
                str.consumed.store(str.k, std::memory_order_release);   // the group is gathered: its ring slots are free
                const int gi = cur_gi++;
                const int32_t r0 = abs_h[j0], nr = abs_h[j0 + ngx] - r0;
                int32_t maxr = 0;
                for (int i = j0; i < j0 + ngx; ++i) maxr = std::max(maxr, cnt[(size_t) gpu_order[(size_t) i]]);
                if (mix) {
                    cudaMemsetAsync(mb.grp_gu + (size_t) ngx * gu_half, 0, kMmqTail, s);
                    cudaMemsetAsync(mb.grp_gu + up_base + (size_t) ngx * up_half, 0, kMmqTail, s);
                    cudaMemsetAsync(mb.grp_d + (size_t) ngx * db, 0, kMmqTail, s);
                    mmq::Product gp;
                    gp.w = mb.grp_gu;
                    gp.type = f.gu_type;
                    gp.w_rows = nf;
                    gp.w_cols = nx;
                    gp.expert_bytes = gu_half;
                    gp.n = ngx;
                    gp.xq = mb.xq;
                    gp.ids = mb.ident;
                    gp.max_rows = maxr;
                    gp.ld_dst = mb.ld_gu;
                    mmq::Product up = gp;
                    up.w = mb.grp_gu + up_base;
                    up.type = f.up_type();
                    up.expert_bytes = up_half;
                    if (same_q8) {
                        gp.bounds = d_abs + j0;
                        gp.total_rows = R_gpu;
                        gp.dst = mb.gu;
                        mq->run(gp, s);
                        up.bounds = d_abs + j0;
                        up.total_rows = R_gpu;
                        up.dst = mb.gu + nf;
                        mq->run(up, s);
                    } else {
                        mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.gu_type, nx, nx, nr, s);
                        gp.bounds = d_rel + gi * (kGroup + 1);
                        gp.total_rows = nr;
                        gp.dst = mb.gu + (size_t) r0 * mb.ld_gu;
                        mq->run(gp, s);
                        mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.up_type(), nx, nx, nr, s);
                        up.bounds = d_rel + gi * (kGroup + 1);
                        up.total_rows = nr;
                        up.dst = mb.gu + (size_t) r0 * mb.ld_gu + nf;
                        mq->run(up, s);
                    }
                } else {
                    cudaMemsetAsync(mb.grp_gu + (size_t) ngx * gub, 0, kMmqTail, s);
                    cudaMemsetAsync(mb.grp_d + (size_t) ngx * db, 0, kMmqTail, s);
                    if (grp_scoped) mmq::quantize(lat ? hxl : cur, d_src + r0, mb.xq, f.gu_type, nx, nx, nr, s);
                    mmq::Product gu;
                    gu.w = mb.grp_gu;
                    gu.type = f.gu_type;
                    gu.w_rows = ng ? nf : 2 * nf;
                    gu.w_cols = nx;
                    gu.expert_bytes = gub;
                    gu.n = ngx;
                    gu.xq = mb.xq;
                    gu.bounds = grp_scoped ? (d_rel + gi * (kGroup + 1)) : (d_abs + j0);
                    gu.ids = mb.ident;
                    gu.total_rows = grp_scoped ? nr : R_gpu;
                    gu.max_rows = maxr;
                    gu.dst = mb.gu;
                    gu.ld_dst = mb.ld_gu;
                    mq->run(gu, s);
                }
                float* gu_row = grp_scoped ? mb.gu : (mb.gu + (size_t) r0 * mb.ld_gu);
                float* hb_row = mb.hb ? (grp_scoped ? mb.hb : (mb.hb + (size_t) r0 * nf)) : nullptr;
                if (ng) {
                    static const bool fused_act_mmq = [] {
                        const char* e = std::getenv("STRATA_M5_PREFILL_FUSED_ACT");
                        return !(e && e[0] == '0');
                    }();
                    if (fused_act_mmq && f.d_type == 39 /* GGML_TYPE_MXFP4 */ && (nf & 3) == 0) {
                        m5_clamped_relu2_quant_mmq_d4(gu_row, mb.ld_gu, mb.hq, nr, nf, f.relu2_clamp, s);
                    } else {
                        float* dst_act = hb_row ? hb_row : gu_row;
                        if (mb.ld_gu == nf) {
                            m5_clamped_relu2(gu_row, dst_act, (int64_t) nr * nf, f.relu2_clamp, s);
                        } else {
                            m5_clamped_relu2_strided(gu_row, mb.ld_gu, dst_act, hb_row ? nf : mb.ld_gu,
                                                     nr, nf, f.relu2_clamp, s);
                        }
                        mmq::quantize(dst_act, nullptr, mb.hq, f.d_type, nf, hb_row ? nf : mb.ld_gu, nr, s);
                    }
                } else {
                    static const bool fused_glu_mmq = [] {
                        const char* e = std::getenv("STRATA_DSV41_PREFILL_FUSED_ACT");
                        return !(e && e[0] == '0');
                    }();
                    if (fused_glu_mmq && !m.imx &&
                        swiglu_clamp_quant_mmq(gu_row, mb.ld_gu, mb.hq, f.d_type, nr, nf, f.swiglu_limit, f.post_silu_clamp, s)) {
                    } else if (hb_row) {   // STRATA_X_MOE_ALIAS=0
                        if (f.post_silu_clamp && f.swiglu_limit > 0.0f)
                            bailingmoe3_swiglu_clamp_split(gu_row, hb_row, nr, nf, f.swiglu_limit, s);
                        else
                            swiglu_clamp_split(gu_row, hb_row, nr, nf, f.swiglu_limit, s);
                        mmq::quantize(hb_row, nullptr, mb.hq, f.d_type, nf, nf, nr, s);
                    } else {
                        if (f.post_silu_clamp && f.swiglu_limit > 0.0f)
                            bailingmoe3_swiglu_clamp_inplace(gu_row, nr, nf, f.swiglu_limit, s, mb.ld_gu);
                        else
                            swiglu_clamp_inplace(gu_row, nr, nf, f.swiglu_limit, s, mb.ld_gu);
                        mmq::quantize(gu_row, nullptr, mb.hq, f.d_type, nf, mb.ld_gu, nr, s);
                    }
                }
                mmq::Product dn;
                dn.w = mb.grp_d;
                dn.type = f.d_type;
                dn.w_rows = nx;
                dn.w_cols = nf;
                dn.expert_bytes = db;
                dn.n = ngx;
                dn.xq = mb.hq;
                dn.bounds = d_rel + gi * (kGroup + 1);
                dn.ids = mb.ident;
                dn.total_rows = nr;
                dn.max_rows = maxr;
                dn.dst = mb.dm + (size_t) r0 * nx;
                dn.ld_dst = nx;
                mq->run(dn, s);
                if (m.sync_check) {
                    std::string e2;
                    if (!sync_check("MoE group products (shared)", il, e2)) fprintf(stderr, "strata-x: %s (types %d / %d, group of %d)\n", e2.c_str(), f.gu_type, f.d_type, ngx);
                }
            }
        }
    }
    stop_issuer(str);   // every entry was issued (the walk consumed them all)
    if (!str.seq.empty()) {
        cudaEventRecord(sh_ev[1], cs);
        sh_pend_bytes = bytes * (double) str.seq.size();
    }
    st.prefill_share_experts += (int64_t) cand.size();
    if (cpu_fut.valid()) {   // 4. the pool's rows after the GPU's, then the combine
        if (!cpu_fut.get()) return m.fail(err, "the CPU share's inputs did not arrive");
        cudaMemcpyAsync(mb.dm + (size_t) R_gpu * nx, h_cdm, (size_t) R_cpu * nx * sizeof(float), cudaMemcpyHostToDevice, s);
        st.ms_prefill_cpu += cpu_ms;
        st.prefill_cpu_experts += (int64_t) cpu_order.size();
    }
    if (lat) {
        moe_combine_rows(mb.dm, d_slot, wts, nullptr, hml, nx, k, T, s);
        hy4_moe_out(il, T, out);
    } else {
        moe_combine_rows(mb.dm, d_slot, wts, hp.shexp ? shared : nullptr, out, n, k, T, s);
    }
    // the upload above reads h_cdm and the next layer's pool writes it: wait for it
    if (R_cpu > 0 && cudaStreamSynchronize(s) != cudaSuccess) return m.fail(err, "the CPU share's rows' upload failed");
    st.ms_prefill_moe += ms_since(t0);
    return true;
}

bool Stage::moe_chunk(int il, int T, Stream& str, std::string& err) {
    if (str.pre_ids && (cpu_moe || share))   // (moex: a gated window's routing is moe_prompt's to take, and the stream's)
        return m.fail(err, "a gated window's routing reached a MoE that routes on its own");
    if (cpu_moe) return moe_prompt_cpu(il, T, err);
    if (share) return moe_prompt_share(il, T, err);
    return moe_prompt(il, T, str, err);
}

// ------------------------------------------------------------------ a chunk through the stage's layers

bool Stage::sync_check(const char* what, int il, std::string& err) {
    if (!m.sync_check) return true;
    cudaError_t e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(cs);   // the copy stream too (the prompt path's streamed experts)
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    return m.fail(err, std::string("sync check: ") + what + ", layer " + std::to_string(il) + ": " + cudaGetErrorString(e));
}

bool Stage::nan_check(const char* what, int il, const float* d, size_t n, std::string& err) {
    static const bool on = std::getenv("STRATA_X_SYNC_CHECK") && std::getenv("STRATA_X_SYNC_CHECK")[0] == '2';
    if (!on) return true;
    if (!sync_check(what, il, err)) return false;
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(h[i]))
            return m.fail(err, std::string("nan check: ") + what + ", layer " + std::to_string(il) + ": element " + std::to_string(i) +
                                   " of " + std::to_string(n) + " is " + (std::isnan(h[i]) ? "NaN" : "Inf"));
    return true;
}

struct PrefillPhaseTiming {
    double attn_hca_ms = 0, attn_dsa_ms = 0, ffn_front_ms = 0, moe_ms = 0, dense_ms = 0, mix_out_ms = 0;
    double stage_wall_ms = 0;
    int attn_hca_n = 0, attn_dsa_n = 0;
};
static PrefillPhaseTiming g_pf_time[8];

static int prefill_timing_level() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_X_PREFILL_TIMING");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

bool Stage::prompt_layer(int il, int T, int64_t pos0, Stream& str, std::string& err, int half) {
    const int n = (int) hp.n_embd;
    const int pt_lvl = prefill_timing_level();
    PrefillPhaseTiming* pt = (pt_lvl >= 2 && di >= 0 && di < 8) ? &g_pf_time[di] : nullptr;
    img_pos0 = pos0;   // (moex, #113: route()'s and the engram's rows by position)
    // moex (DSV41_PLAN §59 P7): half 1 runs the attention half alone, half 2 the FFN half alone (a layer-major window's two
    // passes: what crosses them is the chunk's own R and carried pre-mix, LmRows), 0 both
    const size_t hcn = (size_t) hp.hc * n;
    if (half != 2) {
        if (m.dsp && last) {   // DSpark: the features of the chunk's last rows (the drafter attends a 128-position window)
            const int tail = std::min(T, dsp_rows);
            dspark_capture(il, T - tail, tail);
        }
        if (m.dfl) {   // DFlash: the chunk's last rows' residual at a target layer's input (any stage; its window + the block)
            const int tail = std::min(T, m.dfl->cap);
            dflash_capture(il, T - tail, tail, true);
        }
        if (m.ik_dsp) ik_dspark_capture(il, 0, T, true);   // Inkling 2 DSpark: all chunk rows into pinned tap_h[tap_slot]
        clk::time_point t_attn{};
        if (pt) {
            cudaStreamSynchronize(s);
            t_attn = clk::now();
        }
        // the attention half, sub-batch by sub-batch (the KDA state, the conv state and the DSA caches carry over)
        if (str.l20_kv_only) {
            for (int b0 = 0; b0 < T; b0 += SB) {
                const int tn = std::min(SB, T - b0);
                float* Rr = R + (size_t) b0 * hcn;
                float* cr = cur + (size_t) b0 * n;
                float* co = coef + (size_t) b0 * 24;
                mix_in(il, tn, Rr, cr, co, true);
                if (!sync_check("attention norm", il, err) || !nan_check("attention norm", il, cr, (size_t) tn * n, err))
                    return false;
                dsv41_kv_only(il, pos0 + b0, tn, cr);
                if (!sync_check("kv_only", il, err)) return false;
            }
            return true;
        }
        for (int b0 = 0; b0 < T; b0 += SB) {
            const int tn = std::min(SB, T - b0);
            float* Rr = R + (size_t) b0 * hcn;
            float* cr = cur + (size_t) b0 * n;
            float* orr = out + (size_t) b0 * n;
            float* co = coef + (size_t) b0 * 24;
            if (m.sync_check && !m.dense_hash.empty() && b0 == 0 && !m.verify_dense(il, "before the layer runs", err)) return false;
            // DeepSeek-V4.1's engram (the chunk's rows; their fetch may still run beside the stream).  An image span's rows get none:
            // model.py shuts the gate there (engram_mask), which leaves the streams as they are
            if (m.eg_index(il) >= 0 && !image_batch) {
                if (str.eg.valid()) {
                    const auto tw = clk::now();
                    const std::string e2 = m.eg_await(str.eg);
                    m.us_eg_wait.fetch_add((int64_t) (ms_since(tw) * 1000.0), std::memory_order_relaxed);
                    if (!e2.empty()) return m.fail(err, e2);
                    // moex (DSV41_BACKLOG #51): this chunk's rows are in - the next chunk's are fetched from here on, beside this
                    // chunk's layers and the stream, into the second buffer (their positions are noted first: none below pos0 + T)
                    if (eg_ahead() && eg_next_T > 0 && eg_next_toks && !eg_nx.valid()) {
                        if (!eg_nx_grow(eg_next_T, err)) return false;
                        m.eg_note(eg_next_toks, eg_next_pos, eg_next_T);
                        eg_nx_pos = eg_next_pos;
                        eg_nx_T = eg_next_T;
                        // (moex #147: after this chunk's later layers' rows, if those are still being read - one fetch at a time)
                        eg_nx = std::async(std::launch::async,
                                           [this, p = eg_next_pos, t = eg_next_T, h = eg_nx_h, cap = eg_nx_cap, prev = str.eg2] {
                                               if (prev.valid()) prev.wait();
                                               std::string e3;
                                               return m.eg_rows(p, t, h, cap, 0, e3) ? std::string()
                                                                                    : (e3.empty() ? std::string("engram rows") : e3);
                                           });
                    }
                }
                if (m.eg_index(il) >= 1 && str.eg2.valid()) {   // moex (#147): a later engram layer - its rows are in first
                    const auto tw = clk::now();
                    const std::string e2 = m.eg_await(str.eg2);
                    m.us_eg_wait.fetch_add((int64_t) (ms_since(tw) * 1000.0), std::memory_order_relaxed);
                    str.eg2 = std::shared_future<std::string>();
                    if (!e2.empty()) return m.fail(err, e2);
                }
                if (!img_mix) engram(il, b0, tn, eg_pr_d, eg_pr_cap);
                else   // moex (#113): the text rows' runs only - a picture's rows get none (the shut gate)
                    for (int r0 = b0; r0 < b0 + tn;) {
                        const bool pic = m.image_row(pos0 + r0) != nullptr;
                        int r1 = r0 + 1;
                        while (r1 < b0 + tn && (m.image_row(pos0 + r1) != nullptr) == pic) ++r1;
                        if (!pic) engram(il, r0, r1 - r0, eg_pr_d, eg_pr_cap);
                        r0 = r1;
                    }
            }
            if (const int j = m.hy4_eg_index(il); j >= 0 && m.heg)   // Hy4-flash's Engram (hy4_eg_chunk uploaded the rows)
                hy4_engram(il, j - hy_egp_j0, b0, tn, hy_egp_rows, hy_egp_valid, hy_egp_cap);   // (this stage's slots alone)
            mix_in(il, tn, Rr, cr, co, true);
            if (hp.arch == Arch::mistral5 && hp.is_moe(il)) {
                const Layer& l = L[(size_t) il];
                m5_wide_read_rms(Rr, l.m5_sc_wr_read.f(), l.m5_sc_norm.f(), m5_sc_x + (size_t) b0 * n,
                                 tn, n, (int) hp.hc, hp.rms_eps, s);
            }
            if (!sync_check("attention norm", il, err) || !nan_check("attention norm", il, cr, (size_t) tn * n, err)) return false;
            attention(il, pos0 + b0, tn, cr, orr, false);
            if (!sync_check("attention", il, err)) return false;
            if (hp.arch == Arch::mimo2 && !nan_check("attention qkv", il, qkv, (size_t) tn * hp.qkv_width(il), err)) return false;
            if (hp.arch == Arch::mimo2 && !nan_check("attention heads", il, att, (size_t) tn * hp.n_head * hp.hd_v, err)) return false;
            if (!nan_check("attention out", il, orr, (size_t) tn * n, err)) return false;
            mix_out(il, tn, orr, Rr, co, true);
        }
        if (pt) {
            cudaStreamSynchronize(s);
            const double dt = ms_since(t_attn);
            if (hp.is_dsa(il) || hp.ernie_dsa(il)) {
                pt->attn_dsa_ms += dt;
                pt->attn_dsa_n++;
            } else {
                pt->attn_hca_ms += dt;
                pt->attn_hca_n++;
            }
        }
    }
    if (half == 1) return true;
    if (hp.arch == Arch::mistral5 && hp.m5_ffn(il) == 0) return true;
    if (m.last_ring_only(il)) return true;   // moex (§59 P1): the last layer's ring rows are in; its output is never read
    // the FFN half: the reads in sub-batches, the routed experts over the whole chunk (moex: a gated window's routing pass,
    // prompt_window's route_window, runs this front and moe_prompt's routing for every chunk first - keep them alike)
    clk::time_point t_ffn{};
    if (pt) {
        cudaStreamSynchronize(s);
        t_ffn = clk::now();
    }
    if (str.pre_cur) {
        cudaMemcpyAsync(cur, str.pre_cur, (size_t) T * (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        if (str.pre_coef)
            cudaMemcpyAsync(coef, str.pre_coef, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, s);
        if (hp.v41 && cpre && str.pre_cpre_post)
            cudaMemcpyAsync(cpre, str.pre_cpre_post, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, s);
    } else {
        for (int b0 = 0; b0 < T; b0 += SB) {
            const int tn = std::min(SB, T - b0);
            mix_in(il, tn, R + (size_t) b0 * hcn, cur + (size_t) b0 * n, coef + (size_t) b0 * 24, false);
        }
    }
    if (pt) {
        cudaStreamSynchronize(s);
        pt->ffn_front_ms += ms_since(t_ffn);
        t_ffn = clk::now();
    }
    if (!sync_check("FFN norm", il, err) || !nan_check("FFN norm", il, cur, (size_t) T * n, err)) return false;
    if (hp.is_moe(il)) {
        if (!moe_chunk(il, T, str, err)) return false;
        if (const int64_t k = read_failed.exchange(0); k > 0)   // moex (DSV41_BACKLOG #47): never a chunk without an expert
            return m.fail(err, "an O_DIRECT read of layer " + std::to_string((k - 1) / hp.n_expert) + " expert " +
                                   std::to_string((k - 1) % hp.n_expert) +
                                   " failed twice: the prompt is not read with that expert missing");
        if (!sync_check("MoE", il, err) || !nan_check("MoE out", il, out, (size_t) T * n, err)) return false;
        if (pt) {
            cudaStreamSynchronize(s);
            pt->moe_ms += ms_since(t_ffn);
            t_ffn = clk::now();
        }
    } else {
        const Layer& l = L[(size_t) il];
        for (int b0 = 0; b0 < T; b0 += SB) {
            const int tn = std::min(SB, T - b0);
            swiglu_ffn(il, tn, l.ffn_gate, l.ffn_up, l.ffn_down, hp.clamp_sh[(size_t) il], cur + (size_t) b0 * n,
                       out + (size_t) b0 * n);
        }
        if (l.ffn_post_norm) rms_norm(out, l.ffn_post_norm.f(), out, T, n, hp.rms_eps, s);   // Hy4-flash's sandwich norm
        if (pt) {
            cudaStreamSynchronize(s);
            pt->dense_ms += ms_since(t_ffn);
            t_ffn = clk::now();
        }
    }
    if (hp.arch == Arch::inkling2) inkling2_post_ffn_mix_out(il, T, out, R, false);
    else mix_out(il, T, out, R, coef, false);
    if (pt) {
        cudaStreamSynchronize(s);
        pt->mix_out_ms += ms_since(t_ffn);
    }
    return true;
}

bool Stage::prompt_chunk(const int32_t* toks, const float* hand_in, int T, int64_t pos0, const int32_t* next_toks,
                         int n_next, std::string& err) {
    cudaSetDevice(dev);
    use(pr);
    chunk_stopped = false;
    const int n = (int) hp.n_embd, E = (int) hp.n_expert;
    bool eg_now = false;   // DeepSeek-V4.1: the chunk's engram rows are to be fetched beside the stream
    bool eg_took = false;  // ... or were, by the previous chunk (STRATA_DSV41_EG_AHEAD): its fetch becomes this chunk's
    try {
        if (toks) {
            if (!upload_embd(toks, T, cur, pos0)) return m.fail(err, "token out of range");
            if (hp.arch == Arch::dsv4 && !upload_toks(toks, T, err)) return false;   // the hash layers' ids (this stage's)
            for (int hh = 0; hh < (int) hp.hc; ++hh)   // the residual streams (mHC's four, MiMo's one) start as the embedding
                cudaMemcpy2DAsync(R + (size_t) hh * n, (size_t) hp.hc * n * sizeof(float), cur, (size_t) n * sizeof(float),
                                  (size_t) n * sizeof(float), (size_t) T, cudaMemcpyDeviceToDevice, s);
            if (hp.arch == Arch::inkling2) inkling2_tok_norm(T, pos0);
            if (hp.v41) v41_pre_reset(T);   // DeepSeek-V4.1: layer 0's attention reads stream 0
            if (m.eg) {   // DeepSeek-V4.1's engram: the chunk's rows (this stage holds the engram layers)
                // moex (DSV41_BACKLOG #51): rows fetched ahead for exactly this chunk's start (and at least its length) are
                // taken over with their buffer; a guess for another chunk is waited out and left unused
                if (eg_nx_pos >= 0) {
                    if (eg_nx_pos == pos0 && T <= eg_nx_T && !image_batch) {
                        cudaStreamSynchronize(s);   // the previous chunk's kernels may still read the buffer given back
                        std::swap(eg_pr_h, eg_nx_h);
                        std::swap(eg_pr_d, eg_nx_d);
                        std::swap(eg_pr_cap, eg_nx_cap);
                        eg_took = true;
                    } else if (eg_nx.valid()) {
                        eg_nx.get();
                    }
                    eg_nx_pos = -1;
                }
                if (!eg_took && !eg_pr_grow(T, err)) return false;
                cudaStreamSynchronize(s);   // the previous chunk's kernels may still read the buffer
                m.eg_note(toks, pos0, T);   // an image span's positions: DEAD (eg_note)
                eg_now = !image_batch && !eg_took;   // fetched below, beside the stream (STRATA_DSV41_EG_SYNC=1: here, before
                                                     // it); an image span has none to fetch (its rows get no engram)
                static const bool eg_sync = std::getenv("STRATA_DSV41_EG_SYNC") && std::getenv("STRATA_DSV41_EG_SYNC")[0] == '1';
                if (eg_sync && eg_now) {
                    eg_now = false;
                    if (!m.eg_rows(pos0, T, eg_pr_h, eg_pr_cap, 0, err)) return false;
                }
            }
        } else {
            cudaMemcpyAsync(R, hand_in, (size_t) T * hp.hc * n * sizeof(float), cudaMemcpyHostToDevice, s);
            if (hp.v41)   // ... and a later stage's the previous stage's last FFN pre-mix, after the rows
                cudaMemcpyAsync(cpre, hand_in + (size_t) T * hp.hc * n, (size_t) T * 24 * sizeof(float), cudaMemcpyHostToDevice, s);
            if (hp.arch == Arch::inkling2) {
                const size_t n_cross = (size_t) hp.ik_blocks_before(m.stages[(size_t) di - 1]->le);
                if (n_cross > 0)
                    cudaMemcpy2DAsync(ik_blk, (size_t) ik_blk_stride * (size_t) n * sizeof(float),
                                      hand_in + (size_t) T * hp.hc * n, n_cross * (size_t) n * sizeof(float),
                                      n_cross * (size_t) n * sizeof(float), (size_t) T, cudaMemcpyHostToDevice, s);
            }
        }
        // the MTP block(s)' caches along the chunk (DSpark injects its rows below instead)
        const bool nextn = last && m.mtp_on && !m.dsp && !m.dfl && !m.dfy && !m.ik_dsp && n_next > 0 && next_toks != nullptr;   // (DFly2/Inkling 2 DSpark: none)
        // this chunk's stream: every non-resident expert of the stage's MoE layers, layer by layer in id order
        Stream str;
        str.start.assign((size_t) m.n_load + 1, 0);
        auto add_layer = [&](int64_t il) {
            str.start[(size_t) il] = str.seq.size();
            for (int32_t e = 0; e < E; ++e)
                if (m.resident[(size_t) il * E + e] < 0) str.seq.push_back({(int32_t) il, e});
            str.start[(size_t) il + 1] = str.seq.size();
        };
        // (the CPU read and the share stream nothing ahead of the routing: moe_chunk; the CPU read has no ring at all)
        const bool ahead = !cpu_moe && !share;
        bool first_ahead_on = false;   // (§59 P15: Stream::first_l once the stream's layers are in)
        if (ahead && m.rio && T <= m.stream_gate()) {   // DeepSeek-V4.1's SSD tier: a short chunk reads its routed experts only
            str.gate = true;
            str.routed.assign((size_t) m.n_load * E, 0);
            str.spec = gate_ahead() > 0 && T >= gate_ahead();
            static const int64_t first_ahead = [] {   // (§59 P15)
                const char* e = ssd_policy::ssd_env("FIRST_AHEAD");
                const int64_t v = e ? std::atoll(e) : 0;
                return v == 1 ? (int64_t) 2048 : v;
            }();
            first_ahead_on = first_ahead > 0 && T >= first_ahead;
        }
        // bounded replay: the rows [r0, T) the reads after this chunk need run the layers from replay_layer on; the others
        // stop before it (a chunk with none of them streams none of those layers' experts)
        int r0 = 0;
        int64_t tail_at = -1;   // (moex, §30) the read start this chunk's tail rows end at
        if (m.replay_layer >= 0 && m.replay_layer < le && !m.replay_ends.empty()) {
            r0 = T;
            const auto it = std::upper_bound(m.replay_ends.begin(), m.replay_ends.end(), pos0);   // the first read start after pos0
            if (it != m.replay_ends.end()) {
                r0 = (int) std::clamp<int64_t>(*it - m.replay_tail - pos0, 0, T);
                tail_at = *it;
            }
        }
        // (moex, §30: a deferred tail streams those layers in the tails' run, not here)
        const bool defer = tail_batch && m.replay_layer >= 0 && m.replay_layer < le && r0 < T && tail_at >= 0;
        // Opt-in STRATA_DSV41_L20_SKIP=1 (#77): when r0 >= T (no token enters replay_layer..le-1), Layer (replay_layer-1)
        // only needs its KV/compressor/index caches populated for later tail chunks — skip its attention & 384-expert MoE.
        static const bool l20_skip_env = [] {
            const char* e = std::getenv("STRATA_DSV41_L20_SKIP");
            return e && e[0] == '1';
        }();
        const int64_t l20_il = m.replay_layer - 1;
        const bool l20_skip = l20_skip_env && hp.v41 && m.replay_layer > lb && m.replay_layer <= le && r0 >= T &&
                              hp.cratio[(size_t) l20_il] > 0 && hp.kv_owner(l20_il) && m.eg_index(l20_il) < 0 &&
                              !m.rec && !m.imx && !m.dfl && !m.ik_dsp && !nextn && (!m.dsp || m.dsp_k(l20_il) < 0);
        // moex (#108): nor a layer whose cone holds none of this chunk's rows (pos0 + T at or before cut - 128 (40 - il), and so
        // every later one) - the layer loop stops there, and its entries left in the stream held the issuer at a full ring and
        // the chunk's last wait below forever (a call of 8,192 + 2,049-2,559 tokens with one read start: the audit of 2026-10-24)
        auto cone_empty = [&](int64_t il) {
            return replay_cone() && m.replay_layer >= 0 && il >= m.replay_layer && tail_at >= 0 && cone_rows(il, pos0, T, tail_at) <= 0;
        };
        for (int64_t il = lb; il < le; ++il)   // only the stage's MoE layers' (and the NextN's) starts are read
            if (hp.is_moe(il) && ahead && !(l20_skip && il == l20_il) &&
                !(m.replay_layer >= 0 && il >= m.replay_layer && (r0 >= T || defer)) && !cone_empty(il) &&
                !m.last_ring_only(il))
                add_layer(il);
        if (nextn && hp.arch == Arch::glm5 && ahead) add_layer(hp.n_layer);
        if (first_ahead_on && !str.seq.empty()) str.first_l = str.seq.front().l;   // (§59 P15)
        str.one_piece = one_piece;   // (moex, KEEP_DONE)
        str.no_evict = stream_pic_no_evict(*this, [&](auto&& fn) { fn(pos0, T); });
        // moex (DSV41_PLAN §33), STRATA_DSV41_RING_KEEP=1: a call's chunks that stream one layer, the tails deferred - the
        // records stay in the ring for the call's later chunks, each of which reads only the routed ones it lacks (the slot of
        // an entry is its index: the ring holds the whole layer)
        static const bool keep_env = std::getenv("STRATA_DSV41_RING_KEEP") && std::getenv("STRATA_DSV41_RING_KEEP")[0] == '1';
        const bool one_layer = keep_env && keep_stride > 0 && tail_batch && last && m.rio && ahead && !str.seq.empty() &&
                               str.seq.size() <= (size_t) ring_n && str.seq.front().l == str.seq.back().l;
        size_t had = 0;
        if (one_layer) {
            if (ring_kept_l != str.seq.front().l || ring_have.size() != str.seq.size()) {
                ring_have.assign(str.seq.size(), 0);
                ring_kept_l = str.seq.front().l;
            }
            had = (size_t) std::count(ring_have.begin(), ring_have.end(), (uint8_t) 1);
            str.hold = true;
            str.have = &ring_have;
        }
        if (str.gate && !str.lm_gate && !str.hold && !str.have && ram_ahead_min() > 0 && T >= ram_ahead_min())
            str.ram_ahead = true;
        struct Join {
            Stream& s;
            ~Join() { stop_issuer(s); }
        } join{str};
        hb_total = str.seq.size();
        hb_issued = 0;
        start_issuer(*this, str);
        if (eg_took) str.eg = std::move(eg_nx);   // moex (#51): the fetch begun by the previous chunk (layer 1 waits for it)
        if (eg_now && m.eg_split_ok(T)) {
            // moex (DSV41_BACKLOG #147, DSV41_PLAN §76): the first engram layer's rows, then the others' - layer 1 waits for
            // its own alone (the whole fetch was 1.3 s at 2K tokens, 2.5 s at 8K, half of it rows layer 14 reads 13 layers on)
            auto p1 = std::make_shared<std::promise<std::string>>(), p2 = std::make_shared<std::promise<std::string>>();
            str.eg = p1->get_future();
            str.eg2 = p2->get_future().share();
            str.eg_job = std::async(std::launch::async, [this, pos0, T, p1, p2] {
                std::string e1, e2;
                const bool ok1 = m.eg_rows(pos0, T, eg_pr_h, eg_pr_cap, 0, e1, 0, 1);
                p1->set_value(ok1 ? std::string() : (e1.empty() ? std::string("engram rows") : e1));
                const bool ok2 = ok1 && m.eg_rows(pos0, T, eg_pr_h, eg_pr_cap, 0, e2, 1, -1);
                p2->set_value(ok2 ? std::string() : (e2.empty() ? std::string("engram rows") : e2));
            });
        } else if (eg_now)   // the engram rows' page reads (1.3 s at 2K tokens, 2.5 s at 8K) beside the stream and layer 0, not before them
            str.eg = std::async(std::launch::async, [this, pos0, T] {
                std::string e2;
                return m.eg_rows(pos0, T, eg_pr_h, eg_pr_cap, 0, e2) ? std::string() : (e2.empty() ? std::string("engram rows") : e2);
            });
        int Tl = T;              // the rows the layers from here on run over (bounded replay: the chunk's tail)
        int64_t pl = pos0;
        // moex (DSV41_BACKLOG #78): a stop is looked for before each layer, and the running state as the chunk finds it is kept
        // for it (Impl::prompt puts it back once the chain is drained, if the last stage did not get past this chunk's start)
        const bool can_stop = m.stop_layers && !run_snaps.empty();
        if (can_stop) run_snap_take(pos0);
        int64_t stopped_at = -1;   // the layer a stop came before
        bool cone_stopped = false;   // moex: REPLAY_CONE=2 broke before target layers (skip stale dspark_inject)
        for (int64_t il = lb; il < le; ++il) {
            if (can_stop && m.stop_asked()) {
                stopped_at = il;
                if (il > lb) run_pos = -1;   // layers ran: the state is inside the chunk
                break;
            }
            if (m.replay_layer >= 0 && il == m.replay_layer && r0 > 0) {
                if (r0 >= T) {   // none of this chunk's rows is read later: the replayed layers skip it
                    m.pl_add(le - il);
                    break;
                }
                replay_shift(T, T - r0);
                Tl = T - r0;
                pl = pos0 + r0;
            }
            if (defer && il == m.replay_layer) {   // moex (§30): the tail's rows wait for the tails' run (its layers' units too)
                if (!tail_keep(Tl, pl, tail_at, pos0 + T == tail_at, err)) return false;
                break;
            }
            if (replay_cone() && m.replay_layer >= 0 && il >= m.replay_layer && tail_at >= 0) {   // moex (#108)
                const int need = cone_rows(il, pl, Tl, tail_at);
                if (need <= 0) {   // none of the rows left is read at this layer or later: the rest of the layers skip them
                    m.pl_add(le - il);
                    cone_stopped = true;
                    break;
                }
                if (need < Tl) {
                    replay_shift(Tl, need);
                    pl += Tl - need;
                    Tl = need;
                }
            }
            if (hp.is_moe(il) && !(l20_skip && il == l20_il)) str.k = str.start[(size_t) il];
            hb_il = (int) il;
            str.l20_kv_only = l20_skip && il == l20_il;
            const bool lay_ok = prompt_layer((int) il, Tl, pl, str, err);
            str.l20_kv_only = false;
            if (!lay_ok) return false;
            m.pl_add(1);
        }
        if (str.have && stopped_at < 0) {   // moex (§33): the issuer done with the chunk's entries before the next chunk's starts
            while (str.issued.load(std::memory_order_acquire) < str.seq.size()) std::this_thread::yield();
            stop_issuer(str);
            st.streamed += (int64_t) ((size_t) std::count(ring_have.begin(), ring_have.end(), (uint8_t) 1) - had);
        }
        if (stopped_at >= 0) {   // the rest of the chunk does not run: its stream stops (the reads in flight land first)
            stop_issuer(str);
            chunk_stopped = true;
            fprintf(stderr, "strata-x: a stop before layer %lld of the chunk at %lld (GPU %d)%s\n", (long long) stopped_at,
                    (long long) pos0, dev, run_pos < 0 ? ": its running state goes back" : "");
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) return m.fail(err, std::string("prompt chunk: ") + cudaGetErrorString(ce));
            return true;
        }
        if (m.dsp && last && !(m.replay_layer >= 0 && r0 >= T) && !cone_stopped && !defer) {   // DSpark: the trunk's output too, then the chunk's last
            const int tail = std::min(Tl, dsp_rows);                  // rows into the drafter's rings
            dspark_capture((int) hp.n_layer, Tl - tail, tail);
            if (!dspark_inject(tail, pl + Tl - tail, err)) return false;
        }
        if (m.dfl && last) {   // DFlash: the same (every chunk's: a checkpoint or a short next chunk may read from here)
            const int tail = std::min(T, m.dfl->cap);
            dflash_capture((int) hp.n_layer, T - tail, tail, true);
            if (!dflash_inject(tail, pos0 + T - tail, true, err)) return false;
        }
        if (m.ik_dsp && last) {   // Inkling 2 DSpark: post-output_norm h + all 8 taps -> draft KV + f_rnn
            inkling2_head_pre(T);
            if (!ik_dspark_inject_prompt(T, pos0, ikd.tap_in_base, ikd.tap_slot, err)) return false;
        }
        if (nextn && hp.arch == Arch::dsv4) {   // DeepSeek-V4's NextN head: the rows its first decode window reads
            if (!prompt_mtp_dsv4(T, n_next, pos0, next_toks, err)) return false;
        } else if (nextn && hp.arch == Arch::mimo2) {
            if (!prompt_mtp_mimo(T, n_next, pos0, next_toks, err)) return false;
        } else if (nextn) {
            str.k = str.start[(size_t) hp.n_layer];
            if (!prompt_nextn(T, n_next, pos0, next_toks, str, err)) return false;
        }
        // the issuer is done once every entry was consumed; wait for it before the stream's state goes away
        while (str.issuer.joinable() && str.issued.load(std::memory_order_acquire) < str.seq.size()) std::this_thread::yield();
        stop_issuer(str);
    } catch (const std::exception& e) {
        return m.fail(err, e.what());
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return m.fail(err, std::string("prompt chunk: ") + cudaGetErrorString(ce));
    run_pos = pos0 + T;
    st.tokens_prefill += T;
    return true;
}

// ------------------------------------------------------------------ moex (DSV41_BACKLOG #108): the replay's dependency cone

/// opt-in STRATA_DSV41_REPLAY_CONE=1: each replayed layer over the rows the reads after it still need, not all replay_tail of them.
/// A read start at `cut` needs each layer's KV ring there (its last 128 positions), and layer L's rows there need layer L - 1's
/// 127 positions before them: layer L runs [cut - 128 (n_layer - L), cut) - 2,432 rows at layer 21, 128 at layer 39, half the
/// replay's 19 x 2,560.  Off with a drafter (DSpark, NextN, DFlash read more of the trunk's last rows)
bool Stage::replay_cone() const {
    static const int on = [] {
        const char* e = std::getenv("STRATA_DSV41_REPLAY_CONE");
        return e ? std::atoi(e) : 0;
    }();
    if (on <= 0 || !hp.v41 || m.dfl) return false;
    if (on >= 2 && m.dsp && !m.dmtp && m.dsp_k(hp.n_layer) < 0 && dsp_rows <= 128) return true;
    return !m.dsp && !m.mtp_on;
}

/// rows [pos, pos + T) going into layer il, serving the read start `cut` (the first after them): how many of the last ones it needs
int Stage::cone_rows(int64_t il, int64_t pos, int T, int64_t cut) const {
    // With DSpark (REPLAY_CONE=2), a chunk ending within dsp_rows of cut (the few tail tokens run via decode windows)
    // must keep all dsp_rows at targets 37..39 so dspark_capture(37/38/39) stay row-aligned with dspark_inject.
    const int64_t end = (m.dsp && last && cut > pos + T && cut - (pos + T) < dsp_rows) ? (pos + T) : cut;
    const int64_t from = end - (int64_t) 128 * (hp.n_layer - il);
    return (int) std::clamp<int64_t>(pos + T - from, 0, T);
}

// ------------------------------------------------------------------ moex (DSV41_PLAN §30): the deferred tails

bool Stage::tail_keep(int T, int64_t pos, int64_t cut, bool at_cut, std::string& err) {
    const int tr = (int) m.replay_tail;
    int snaps_used = 0;
    for (const TailRows& t : tails) snaps_used += t.snap != nullptr;
    if ((int) tails.size() >= tail_cap || T > tr || T <= 0 || (at_cut && snaps_used >= tail_snap_cap))
        return m.fail(err, "a deferred tail the loan has no room for");
    const size_t full = (run_state_bytes() + 255) & ~(size_t) 255;
    Lay c{loan_base + tail_chunk_bytes + (size_t) tail_snap_cap * full + tail_rows_used};
    TailRows t;
    const size_t hcn = (size_t) hp.hc * hp.n_embd, cb = lm_cand_row(m);
    t.R = c.take<float>((size_t) T * hcn);
    t.cpre = c.take<float>((size_t) T * 24);
    t.dsel = c.take<int32_t>((size_t) T * hp.idx_topk);
    t.dcand = c.take<uint8_t>((size_t) T * cb);
    t.dsp_feat = m.dsp && last ? c.take<float>((size_t) dsp_rows * m.dsp->tl.size() * (size_t) hp.n_embd) : nullptr;
    tail_rows_used += (c.off + 255) & ~(size_t) 255;
    cudaMemcpyAsync(t.R, R, (size_t) T * hcn * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (cpre) cudaMemcpyAsync(t.cpre, cpre, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, s);
    else t.cpre = nullptr;
    if (dsel) cudaMemcpyAsync(t.dsel, dsel, (size_t) T * hp.idx_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    else t.dsel = nullptr;
    if (dcand) cudaMemcpyAsync(t.dcand, dcand, (size_t) T * cb, cudaMemcpyDeviceToDevice, s);
    else t.dcand = nullptr;
    t.T = T;
    t.pos = pos;
    t.cut = cut;
    if (at_cut) {   // the chunk ends at the cut: the running state there, its replayed layers completed by the tails' run
        RunSnap& r = tail_snaps[(size_t) snaps_used];
        std::vector<std::pair<void*, size_t>> reg;
        state_regions(reg);
        size_t off = 0;
        for (const auto& x : reg) {
            cudaMemcpyAsync(r.d + off, x.first, x.second, cudaMemcpyDeviceToDevice, s);
            off += x.second;
        }
        r.pos = cut;
        t.snap = &r;
    }
    tails.push_back(t);
    return true;
}

/// The call's deferred tails through the layers from replay_layer on, once its chunks are done: each layer's non-resident
/// experts stream once into a ring that holds the whole layer (the chunk part of the loan carved again for the longest
/// piece, with the chunks' own sub-batch), and every piece runs the layer from it in position order (Stream::hold until the
/// last) as its chunk would have run it - so the layers' rings end as the call's last tail leaves them, and a cut's state copy
/// takes each layer as the cut's last piece finishes it.  A stop is looked for before each (layer, piece): the call's
/// checkpoints at its cuts then lack this stage (not kept) and the state is exact nowhere (Impl::prompt).  past_stop: a call
/// stopped among its chunks runs the tails it has to the end, so the checkpoints at the cuts it passed are kept
bool Stage::prompt_tails(std::string& err, bool past_stop) {
    if (tails.empty()) return true;
    cudaSetDevice(dev);
    chunk_stopped = false;
    const int E = (int) hp.n_expert;
    int TM = 0;
    for (const TailRows& t : tails) TM = std::max(TM, t.T);
    const int sub = std::min(call_sub, TM);
    try {
        // the chunks' copies into the ring (a stopped chunk's may still be queued) land before the loan is carved again
        if (cudaStreamSynchronize(cs) != cudaSuccess) return m.fail(err, "the ring's copies failed before the deferred tails");
        uint8_t* base = loan_base;
        carve(pr, base, TM, sub);
        Lay c{base, scratch_bytes(m, TM, sub, cand_rows())};
        const int64_t n = hp.n_embd, nf = hp.n_ff_exp, R_ = (int64_t) TM * hp.n_used;
        const int64_t max_in = max_proj_in(hp);
        mb.rows = R_;
        mb.cap_grp = R_;
        mb.xq = c.take<uint8_t>(std::max(mmq::q8_bytes(R_, n), mmq::q8_bytes(sub, max_in)));
        mb.hq = c.take<uint8_t>(mmq::q8_bytes(R_, nf));
        mb.ld_gu = gu_ld(hp);
        mb.gu = c.take<float>((size_t) (R_ * mb.ld_gu));
        mb.hb = moe_alias() ? nullptr : c.take<float>((size_t) (R_ * nf));
        mb.dm = n <= mb.ld_gu && moe_alias() ? mb.gu : c.take<float>((size_t) (R_ * n));
        mb.grp_gu = c.take<uint8_t>(kGroup * m.gub_max + kMmqTail);
        mb.grp_d = c.take<uint8_t>(kGroup * m.db_max + kMmqTail);
        const int64_t n_ident = std::max<int64_t>(R_, max_in);
        mb.ident = c.take<int32_t>((size_t) n_ident + 512);   // (moex, Maya #645: MMQ's read past the last row)
        mb.grp_cap = (size_t) (2 * R_ + (E + 1) + ((E + kGroup - 1) / kGroup) * (kGroup + 1));
        mb.grp = c.take<int32_t>(mb.grp_cap);
        ring_stride = m.ring_blob(this->di);
        ring_n = E;
        ring = c.take<uint8_t>((size_t) ring_n * ring_stride);
        if (c.off > tail_chunk_bytes) return m.fail(err, "the tails' run does not fit the loan's chunk part");
        mmq::iota(mb.ident, n_ident + 512, s);
        use(pr);
        Stream str;
        str.start.assign((size_t) m.n_load + 1, 0);
        for (int64_t il = m.replay_layer; il < le; ++il) {
            if (!hp.is_moe(il) || m.last_ring_only(il)) continue;
            str.start[(size_t) il] = str.seq.size();
            for (int32_t e = 0; e < E; ++e)
                if (m.resident[(size_t) il * E + e] < 0) str.seq.push_back({(int32_t) il, e});
            str.start[(size_t) il + 1] = str.seq.size();
        }
        // Opt-in STRATA_DSV41_WINDOW_GATE=1: gate the deferred tails' stream too (each MoE layer's attention pass across
        // all active pieces, then their routing union published so the issuer reads only routed experts before FFN halves).
        bool tail_gate = false;
        if (tail_gate_eligible(*this, true)) {
            if (lw_grow((int) tails.size(), TM, err)) {
                tail_gate = true;
            } else {
                cudaGetLastError();
                fprintf(stderr, "strata-x: the window gate's buffers for deferred tails (GPU %d): %s - tails stream ungated\n", dev,
                        err.c_str());
                err.clear();
                lw_off = true;
            }
        }
        if (tail_gate) {
            str.gate = true;
            str.lm_gate = true;
            str.routed.assign((size_t) m.n_load * E, 0);
            if (lm_route_ahead_on() && tails.size() >= 2) {
                str.lm_route_ahead = true;
                str.routed_inc = std::make_unique<std::atomic<uint8_t>[]>((size_t) m.n_load * (size_t) E);
                str.routed_cnt = std::make_unique<std::atomic<uint32_t>[]>((size_t) m.n_load * (size_t) E);
                str.routed_rows = std::make_unique<std::atomic<uint32_t>[]>((size_t) m.n_load);
                for (size_t zi = 0; zi < (size_t) m.n_load * (size_t) E; ++zi) {
                    str.routed_inc[zi].store(0, std::memory_order_relaxed);
                    str.routed_cnt[zi].store(0, std::memory_order_relaxed);
                }
                for (size_t zi = 0; zi < (size_t) m.n_load; ++zi) str.routed_rows[zi].store(0, std::memory_order_relaxed);
                log_lm_route_ahead_once();
            }
        }
        if (ssd_policy::ssd_env_flag("KEEP_DONE_LM", false))   // (opt-in STRATA_SSD_KEEP_DONE_LM=1, single-window layer-major;
            str.one_piece = one_piece;                            // without it false, as before)
        str.no_evict = stream_pic_no_evict(*this, [&](auto&& fn) {
            for (const TailRows& t : tails) fn(t.pos, t.T);
        });
        struct Join {
            Stream& s;
            ~Join() { stop_issuer(s); }
        } join{str};
        struct DspFeatGuard {
            float*& dst;
            float* orig;
            ~DspFeatGuard() { dst = orig; }
        } dfg{dsp_feat, dsp_feat};
        hb_total = str.seq.size();
        hb_issued = 0;
        start_issuer(*this, str);
        const int kk = (int) hp.n_used;
        auto route_tails = [&](int64_t il) -> bool {
            return route_gated_group(
                *this, il, (int) tails.size(), str, "the deferred tails' routing readback failed",
                [&](int c) {
                    const TailRows& t = tails[(size_t) c];
                    if (t.T <= 0) return 0;
                    R = t.R;
                    cpre = t.cpre;
                    dsel = t.dsel;
                    dcand = t.dcand;
                    img_pos0 = t.pos;
                    return t.T;
                },
                [](int, float*& a, float*& b, float*& c) { a = b = c = nullptr; },
                [](std::vector<int32_t>&) {},
                err);
        };
        bool stopped = false;
        for (int64_t il = m.replay_layer; il < le && !stopped; ++il) {
            bool any_active = false;
            for (size_t ti = 0; ti < tails.size(); ++ti) {
                TailRows& t = tails[ti];
                if (replay_cone() && t.T > 0) {   // moex (#108): the piece's rows this layer and the later ones still read
                    R = t.R;
                    cpre = t.cpre;
                    dsel = t.dsel;
                    dcand = t.dcand;
                    const int need = cone_rows(il, t.pos, t.T, t.cut);
                    if (need < t.T) {
                        if (need > 0) replay_shift(t.T, need);
                        t.pos += t.T - std::max(need, 0);
                        t.T = std::max(need, 0);
                    }
                }
                if (t.T > 0) any_active = true;
            }
            const int n_pass = tail_gate ? 2 : 1;
            const bool inc_tail = tail_gate && str.lm_route_ahead && hp.is_moe(il) && !m.last_ring_only(il);
            const bool inc_async = inc_tail && lw_h_ids != nullptr && s2 != nullptr && fork_ev != nullptr &&
                                   lw_ev[0] != nullptr && lw_ev[1] != nullptr && !m.sync_check && !lead_trace_env_on();
            std::vector<int32_t> inc_cnt;
            int inc_rows = 0;
            clk::time_point inc_t0{};
            if (inc_tail) inc_cnt.assign((size_t) E, 0);
            for (int pass = 0; pass < n_pass && !stopped; ++pass) {
                const int half = !tail_gate ? 0 : pass == 0 ? 1 : 2;
                if (tail_gate && half == 2 && !inc_tail && hp.is_moe(il) && !m.last_ring_only(il)) {
                    if (!route_tails(il)) return false;
                }
                int prev_ti = -1, prev_slot = 0;
                bool any_inc_enq = false;
                auto flush_prev_tail = [&](bool publish) -> bool {
                    if (prev_ti < 0) return true;
                    const int pti = prev_ti, psl = prev_slot;
                    prev_ti = -1;
                    const auto tw = clk::now();
                    if (cudaEventSynchronize(lw_ev[psl]) != cudaSuccess)
                        return m.fail(err, "the deferred tails' routing readback failed");
                    str.h_grp_pend = false;
                    st.ms_prefill_wait += ms_since(tw);
                    if (!publish) return true;
                    const int pT = tails[(size_t) pti].T;
                    const size_t pslice = (size_t) pti * (size_t) lw_cap * (size_t) kk;
                    return route_gated_publish_ids(*this, il, pT, lw_h_ids + pslice, inc_cnt, &str, err);
                };
                for (size_t ti = 0; ti < tails.size(); ++ti) {
                    if (pass == 0 && (!tail_gate || ti == 0) && !past_stop && m.stop_asked()) {
                        stopped = true;
                        break;
                    }
                    TailRows& t = tails[ti];
                    if (t.T <= 0) {   // (a piece before its cut that no layer from here on reads: its units counted)
                        if (half != 1) m.pl_add(1);
                        continue;
                    }
                    R = t.R;
                    cpre = t.cpre;
                    dsel = t.dsel;
                    dcand = t.dcand;
                    if (m.dsp && last && t.dsp_feat) dsp_feat = t.dsp_feat;
                    if (half != 1 && hp.is_moe(il) && !m.last_ring_only(il)) {
                        str.k = str.start[(size_t) il];
                        str.hold = false;
                        for (size_t tj = ti + 1; tj < tails.size(); ++tj)
                            if (tails[tj].T > 0) {
                                str.hold = true;
                                break;
                            }
                    }
                    if (tail_gate && half == 2 && hp.is_moe(il) && !m.last_ring_only(il)) {
                        const size_t slice = ti * (size_t) lw_cap * (size_t) kk;
                        str.pre_ids = lw_ids + slice;
                        str.pre_wts = lw_wts + slice;
                        str.pre_h_ids = lw_h_ids ? (lw_h_ids + slice) : nullptr;
                    }
                    hb_il = (int) il;
                    hb_c = (int) ti;
                    const bool lay_ok = prompt_layer((int) il, t.T, t.pos, str, err, half);
                    str.pre_ids = nullptr;
                    str.pre_wts = nullptr;
                    str.pre_h_ids = nullptr;
                    if (!lay_ok) {
                        (void) flush_prev_tail(false);
                        return false;
                    }
                    if (half != 2 && t.snap) run_snap_layer(il, *t.snap);
                    if (inc_tail && half == 1) {
                        inc_t0 = clk::now();
                        img_pos0 = t.pos;
                        if (inc_async) {
                            if (!flush_prev_tail(true)) return false;
                            const int slot = (int) (ti & 1);
                            const size_t slice = ti * (size_t) lw_cap * (size_t) kk;
                            if (!route_gated_enqueue(*this, il, (int) ti, t.T, lw_h_ids + slice, true, lw_ev[slot],
                                                     any_inc_enq, nullptr, nullptr, nullptr, err))
                                return false;
                            any_inc_enq = true;
                            prev_ti = (int) ti;
                            prev_slot = slot;
                        } else {
                            if (!route_gated_chunk(*this, il, (int) ti, t.T, inc_cnt, &str,
                                                   "the deferred tails' routing readback failed", err))
                                return false;
                        }
                        inc_rows += t.T;
                        st.ms_prefill_moe += ms_since(inc_t0);
                    }
                    if (half != 1) m.pl_add(1);
                    if (half != 1 && il == le - 1 && m.dsp && last) {
                        const int tail = std::min(t.T, dsp_rows);
                        dspark_capture((int) hp.n_layer, t.T - tail, tail);
                        if (!dspark_inject(tail, t.pos + t.T - tail, err)) return false;
                        if (t.snap)
                            for (int64_t j = 0; j < m.dsp->n; ++j) run_snap_layer(m.dsp->base + j, *t.snap);
                    }
                }
                if (inc_async && pass == 0) {
                    if (!flush_prev_tail(!stopped)) return false;
                    if (!stopped) strong_take();
                }
                if (inc_tail && pass == 0 && !stopped) gate_publish(str, il, inc_cnt, inc_rows);
                if (!stopped && !any_active && half != 1 && hp.is_moe(il) && !m.last_ring_only(il))
                    str.consumed.store(str.start[(size_t) il + 1], std::memory_order_release);
            }
        }
        if (str.h_grp_pend) {
            cudaEventSynchronize(ev);
            str.h_grp_pend = false;
        }
        if (stopped) {
            stop_issuer(str);
            chunk_stopped = true;
            fprintf(stderr, "strata-x: a stop in the deferred tails' run (GPU %d): the call's checkpoints at its cuts and its state "
                            "go\n", dev);
        } else {
            while (str.issuer.joinable() && str.issued.load(std::memory_order_acquire) < str.seq.size()) std::this_thread::yield();
            stop_issuer(str);
        }
    } catch (const std::exception& e) {
        use(pr);
        return m.fail(err, e.what());
    }
    use(pr);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return m.fail(err, std::string("the deferred tails: ") + cudaGetErrorString(ce));
    return true;
}

// ------------------------------------------------------------------ moex (DSV41_BACKLOG #76): a layer-major window

void Stage::lm_rows(int c) {
    const LmRows& w = lmw[(size_t) c];
    R = w.R;
    if (w.cpre) cpre = w.cpre;
    if (w.dsel) dsel = w.dsel;
    if (w.dcand) dcand = w.dcand;
    if (w.ik_blk) ik_blk = w.ik_blk;
}

bool Stage::eg_lm_grow(int k, int rows, std::string& err) {
    (void) k;   // (two buffers, each a whole window's rows)
    if (eg_lm_h[0] && eg_lm_cap >= rows) return true;
    eg_lm_drop();
    cudaSetDevice(dev);
    cudaStreamSynchronize(s);   // the old buffers may still be read
    for (int b = 0; b < 2; ++b) {
        if (eg_lm_h[b]) cudaFreeHost(eg_lm_h[b]);
        eg_lm_h[b] = eg_lm_d[b] = nullptr;
    }
    eg_lm_cap = 0;
    const size_t bytes = (size_t) m.eg->L * rows * m.eg->row_bytes();
    for (int b = 0; b < 2; ++b)
        if (cudaHostAlloc((void**) &eg_lm_h[b], bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &eg_lm_d[b], eg_lm_h[b], 0) != cudaSuccess) {
            cudaGetLastError();
            return m.fail(err, "the engram's buffers of a layer-major window");
        }
    eg_lm_cap = rows;
    return true;
}

/// The rows of window w into buffer b on a worker, chunk by chunk (each chunk's own promise: its first engram layer waits for
/// that one only), after the other buffer's fetch has finished - one fetch at a time: two at once took each other's drive
void Stage::eg_lm_fetch(int b, const std::vector<LmChunk>& w) {
    if (eg_lm_job[b].valid()) eg_lm_job[b].get();   // (a fetch into it no window took: waited out)
    eg_lm_p[b] = std::vector<std::promise<std::string>>(w.size());
    eg_lm_cf[b].clear();
    for (auto& pr : eg_lm_p[b]) eg_lm_cf[b].push_back(pr.get_future().share());
    eg_lm_p2[b] = std::vector<std::promise<std::string>>(w.size());   // (moex #147: the engram layers after the first)
    eg_lm_cf2[b].clear();
    for (auto& pr : eg_lm_p2[b]) eg_lm_cf2[b].push_back(pr.get_future().share());
    std::vector<int> off;
    int T = 0;
    for (const LmChunk& c : w) {
        m.eg_note(c.toks, c.pos0, c.T);   // its positions noted first (none below this window's: the hashes read back only)
        off.push_back(T);
        T += c.T;
    }
    eg_lm_pos[b] = w.front().pos0;
    eg_lm_T[b] = T;
    m.hb_eg_queued += (int) w.size();
    const std::shared_future<std::string> before = eg_lm_cf2[1 - b].empty() ? std::shared_future<std::string>() : eg_lm_cf2[1 - b].back();
    // moex (DSV41_BACKLOG #147, DSV41_PLAN §76): two passes over the window's chunks where every chunk can be fetched layer by
    // layer - the first engram layer's rows of each chunk, then the other layers' - so the window's layer 1 has waited for
    // half the rows by the time it runs (layer 14's are read while layers 1-13 run); otherwise one pass, both promises a chunk
    bool split = true;
    for (const LmChunk& c : w) split = split && m.eg_split_ok(c.T);
    eg_lm_job[b] = std::async(std::launch::async, [this, b, w, off, before, split] {
        if (before.valid()) before.wait();
        if (split && m.eg_fast_on() && w.size() >= 2) {
            std::vector<Engine::Impl::EgChunkReq> reqs(w.size());
            for (size_t c = 0; c < w.size(); ++c) {
                reqs[c] = {w[c].pos0, w[c].T, egc.empty() ? eg_lm_h[b] : egc[(size_t) b * lmh_wk + c],
                           egc.empty() ? eg_lm_cap : egc_cap, egc.empty() ? off[c] : 0};
            }
            auto run_slice = [&](size_t c0, size_t c1, int j0, int j1, std::string& e) -> bool {
                if (c1 - c0 == 1)
                    return m.eg_rows(reqs[c0].pos0, reqs[c0].T, reqs[c0].buf, reqs[c0].cap, reqs[c0].r0, e, j0, j1);
                std::vector<Engine::Impl::EgChunkReq> sub(reqs.begin() + (ptrdiff_t) c0, reqs.begin() + (ptrdiff_t) c1);
                bool ok = m.eg_rows_window(sub, j0, j1, e);
                if (!ok && e.empty()) {
                    ok = true;
                    for (size_t c = c0; c < c1 && ok; ++c)
                        ok = m.eg_rows(reqs[c].pos0, reqs[c].T, reqs[c].buf, reqs[c].cap, reqs[c].r0, e, j0, j1);
                }
                return ok;
            };
            constexpr int64_t kSliceToks = 16384;   // bound window memory and unblock chunks progressively
            auto run_batched = [&](size_t start_c, int j0, int j1, bool pass1, std::vector<char>& good) {
                for (size_t c0 = start_c; c0 < w.size();) {
                    int64_t batch_t = 0;
                    size_t c1 = c0;
                    while (c1 < w.size() && (c1 == c0 || batch_t + reqs[c1].T <= kSliceToks)) {
                        batch_t += reqs[c1].T;
                        ++c1;
                    }
                    bool slice_good = true;
                    for (size_t c = c0; c < c1; ++c) slice_good = slice_good && good[c];
                    std::string e;
                    const bool ok = slice_good && run_slice(c0, c1, j0, j1, e);
                    const std::string res = ok ? std::string() : (e.empty() ? std::string("engram rows") : e);
                    for (size_t c = c0; c < c1; ++c) {
                        good[c] = ok ? 1 : 0;
                        if (!pass1) eg_lm_p[b][c].set_value(res);
                        else {
                            eg_lm_p2[b][c].set_value(res);
                            ++m.hb_eg_done;
                        }
                    }
                    c0 = c1;
                }
            };
            std::vector<char> good(w.size(), 1);
            // Pass 0 (first engram table): unblock chunk 0 quickly on >2-chunk windows, then bounded progressive slices
            if (w.size() > 2) {
                std::string e0;
                const bool ok0 = run_slice(0, 1, 0, 1, e0);
                good[0] = ok0 ? 1 : 0;
                eg_lm_p[b][0].set_value(ok0 ? std::string() : (e0.empty() ? std::string("engram rows") : e0));
                run_batched(1, 0, 1, false, good);
            } else {
                run_batched(0, 0, 1, false, good);
            }
            // Pass 1 (later engram tables): bounded progressive slices so chunks unblock without waiting for the whole window
            run_batched(0, 1, -1, true, good);
            return;
        }
        std::vector<char> good(w.size(), 1);
        for (int pass = 0; pass < (split ? 2 : 1); ++pass)
            for (size_t c = 0; c < w.size(); ++c) {
                std::string e;
                const int j0 = split ? pass : 0, j1 = split && pass == 0 ? 1 : -1;
                // (moex, §63 step 2: a host window's chunk c into its lent block's own engram rows)
                const bool ok = !good[c] ? false
                                : egc.empty() ? m.eg_rows(w[c].pos0, w[c].T, eg_lm_h[b], eg_lm_cap, off[c], e, j0, j1)
                                              : m.eg_rows(w[c].pos0, w[c].T, egc[(size_t) b * lmh_wk + c], egc_cap, 0, e, j0, j1);
                good[c] = ok ? 1 : 0;
                const std::string res = ok ? std::string() : (e.empty() ? std::string("engram rows") : e);
                if (!split || pass == 0) eg_lm_p[b][c].set_value(res);
                if (!split || pass == 1) {
                    eg_lm_p2[b][c].set_value(res);
                    ++m.hb_eg_done;
                }
            }
    });
}

void Stage::strong_mark(int il, int T, bool accumulate) {
    if (!m.strong_on || !h_smark || il < hp.n_hash || il >= hp.n_layer || image_batch || T <= 0) return;
    const int E = (int) hp.E_of(il), k = (int) hp.k_of(il);
    if (E != (int) hp.n_expert || k < 1 || k >= 32 || k >= E) return;   // (the trunk's routed layers only; the kernel's bounds)
    const Layer& l = L[(size_t) il];
    if (smark_il >= 0 && !(accumulate && smark_il == il)) {   // (a mark never taken - its call failed after it: dropped, once its kernel is done with the buffer)
        cudaStreamSynchronize(s);
        std::memset(h_smark, 0, (size_t) hp.n_expert);
    }
    // (the buffer is zero here: strong_take clears what it reads; the kernel only sets)
    smark_il = il;   // (before the launches: a launch that fails leaves marks the drop paths still find)
    const float* bias = l.probs_b ? l.probs_b.f() : nullptr;
    auto run_mark = [&](const float* lg, int nr) {
        if (hp.arch == Arch::inkling2)
            inkling2_strong_mark(lg, bias, E, k, nr, m.strong_margin, h_smark, s);
        else if (hp.arch == Arch::bailingmoe3)
            bailingmoe3_strong_mark(lg, bias, E, k, (int) hp.n_exp_group, (int) hp.n_exp_group_used, nr, m.strong_margin, h_smark, s);
        else if (hp.arch == Arch::mistral5)
            m5_strong_mark(lg, bias, E, k, nr, m.strong_margin, hp.m5_bias_on_logits, h_smark, s);
        else
            dsv41_strong_mark(lg, bias, E, k, nr, m.strong_margin, hp.v41, h_smark, s);
    };
    if (img_mix && img_pos0 >= 0 && !m.img.empty()) {   // text and picture rows in one batch: the text runs, as route() splits
        for (int r0 = 0; r0 < T;) {                     // them (the rows it routes with the text bias); the pictures' not counted
            const bool pic = m.image_row(img_pos0 + r0) != nullptr;
            int r1 = r0 + 1;
            while (r1 < T && (m.image_row(img_pos0 + r1) != nullptr) == pic) ++r1;
            if (!pic) run_mark(router + (size_t) r0 * E, r1 - r0);
            r0 = r1;
        }
    } else {
        run_mark(router, T);
    }
}

void Stage::strong_take() {
    if (smark_il < 0) return;
    const size_t E = (size_t) hp.n_expert, at = (size_t) smark_il * E;
    const bool keep = at + E <= m.strong_call.size();   // (the call's marks: a layer is its stage's alone - no key shared)
    for (size_t e = 0; e < E; ++e)
        if (h_smark[e]) {
            if (keep) m.strong_call[at + e] = 1;
            h_smark[e] = 0;
        }
    smark_il = -1;
}

void Engine::Impl::strong_fold() {
    if (!strong_on) return;
    for (auto& gp : stages)   // (a mark a failed call never took: dropped, once its kernel is done - never counted later)
        if (gp->smark_il >= 0) {
            cudaStreamSynchronize(gp->s);
            if (gp->h_smark) std::memset(gp->h_smark, 0, (size_t) hp.n_expert);
            gp->smark_il = -1;
        }
    if (std::find(strong_call.begin(), strong_call.end(), (uint8_t) 1) == strong_call.end()) return;   // (nothing marked)
    // a count a call: this run's earlier calls fade as the loaded profile's do (0.5^(1 / H) a call), so the score is one
    // recency-weighted count across runs, whenever they restart
    const float fade = (float) std::pow(0.5, 1.0 / (double) std::max<int64_t>(1, strong_half));
    for (size_t key = 0; key < strong_call.size(); ++key) {
        strong_run[key] = strong_run[key] * fade + (strong_call[key] ? 1.0f : 0.0f);
        strong_call[key] = 0;
    }
    ++strong_calls;
}

bool Stage::lw_grow(int K, int64_t rows, std::string& err) {
    if (lw_ids && lw_h_ids && lw_k >= K && lw_cap >= rows) return true;
    K = std::max(K, lw_k);   // (never smaller than before in either: windows of several shapes take turns)
    rows = std::max(rows, lw_cap);
    cudaSetDevice(dev);
    cudaStreamSynchronize(s);   // (the window before's chunks may still read the old ones)
    if (s2) cudaStreamSynchronize(s2);
    auto drop = [&] {
        for (void* p : {(void*) lw_ids, (void*) lw_wts, (void*) lw_cpre}) dfree(p);
        lw_ids = nullptr;
        lw_wts = nullptr;
        lw_cpre = nullptr;
        host_free(lw_h_ids);
        lw_h_ids = nullptr;
        lw_k = 0;
        lw_cap = 0;
    };
    drop();
    const size_t n = (size_t) K * (size_t) rows * (size_t) hp.n_used;
    if (!(lw_ids = dalloc<int32_t>(n, err)) || !(lw_wts = dalloc<float>(n, err)) || !(lw_cpre = dalloc<float>((size_t) rows * 24, err))) {
        drop();
        return false;
    }
    if (!(lw_h_ids = static_cast<int32_t*>(host_buf(n * sizeof(int32_t))))) {
        drop();
        return m.fail(err, "the window gate's host routing buffer (out of memory)");
    }
    for (cudaEvent_t& e : lw_ev) {
        if (!e && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            e = nullptr;
        }
    }
    // dalloc zeroes them on the legacy stream, which the stage's non-blocking streams do not wait for: done before any use
    if (cudaDeviceSynchronize() != cudaSuccess) {
        drop();
        err = "the window gate's buffers: their zeroing failed";
        return false;
    }
    lw_k = K;
    lw_cap = rows;
    return true;
}

void Stage::lm_wave_free() {
    if (lm_hxl_h) host_free(lm_hxl_h);
    if (lm_dm_h) host_free(lm_dm_h);
    if (lm_snap_h) {
        run_snaps.clear();
        host_free(lm_snap_h);
    }
    lm_hxl_h = nullptr;
    lm_dm_h = nullptr;
    lm_snap_h = nullptr;
    lm_hxl_cap = 0;
    lm_dm_cap = 0;
    lm_snap_h_bytes = 0;
}

/// `bytes` of the GPU's free memory for a call's windows (Stage::lm_mix), at most 256 MiB: false for more, or when that would
/// leave the first GPU under 256 MiB or a later one under its --vram-reserve-later-mib (the display's).  Tried once a call for
/// each size, freed at its end (Engine::Impl::prompt's WaveFreeEnd)
bool Stage::lm_mix_ensure(size_t bytes) {
    if (bytes > (256ull << 20)) return false;
    if (lm_mix && lm_mix_bytes >= bytes) return true;
    if (lm_mix_no && bytes >= lm_mix_no) return false;
    m.set_dev_now(dev);
    if (lm_mix) cudaStreamSynchronize(s);   // (the window before's chunks may still read it)
    lm_mix_free();
    const size_t keep = std::max<size_t>(256ull << 20, di == 0 ? 0 : (size_t) std::max<int64_t>(0, m.opt.vram_reserve_later_mib) << 20);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= bytes + keep && cudaMalloc(&lm_mix, bytes) == cudaSuccess) {
        lm_mix_bytes = bytes;
        return true;
    }
    cudaGetLastError();   // (no window's error)
    lm_mix = nullptr;
    lm_mix_no = bytes;
    static std::atomic<bool> said[2] = {};
    if (m.opt.verbose && !said[di == 0 ? 0 : 1].exchange(true))
        fprintf(stderr, "strata-x: GPU %d has no %zu MiB to spare for a window's mixer rows: the FFN pass runs the mixer again\n",
                dev, bytes >> 20);
    return false;
}

void Stage::lm_mix_free() {
    if (lm_mix) cudaFree(lm_mix);
    lm_mix = nullptr;
    lm_mix_bytes = 0;
}

bool Stage::lm_wave_ensure(size_t hxl_floats, size_t dm_floats, std::string& err) {
    if ((lm_hxl_h && hxl_floats > lm_hxl_cap) || (lm_dm_h && dm_floats > lm_dm_cap))
        cudaStreamSynchronize(s);   // (a copy to or from the smaller buffer may still be under way)
    if (hxl_floats > lm_hxl_cap) {
        if (lm_hxl_h) host_free(lm_hxl_h);
        lm_hxl_h = nullptr;
        lm_hxl_cap = 0;
        const size_t bytes = hxl_floats * sizeof(float);
        m.elastic_ensure_room(bytes);
        lm_hxl_h = static_cast<float*>(host_buf(bytes));
        if (!lm_hxl_h) return m.fail(err, "mistral5 wave hxl staging buffer (out of memory)");
        lm_hxl_cap = hxl_floats;
    }
    if (dm_floats > lm_dm_cap) {
        if (lm_dm_h) host_free(lm_dm_h);
        lm_dm_h = nullptr;
        lm_dm_cap = 0;
        const size_t bytes = dm_floats * sizeof(float);
        m.elastic_ensure_room(bytes);
        lm_dm_h = static_cast<float*>(host_buf(bytes));
        if (!lm_dm_h) return m.fail(err, "mistral5 wave dm staging buffer (out of memory)");
        lm_dm_cap = dm_floats;
    }
    return true;
}

void Stage::eg_lm_drop() {
    for (int b = 0; b < 2; ++b)
        if (eg_lm_job[b].valid()) eg_lm_job[b].get();
    for (int b = 0; b < 2; ++b) {
        eg_lm_cf[b].clear();
        eg_lm_p[b].clear();
        eg_lm_cf2[b].clear();
        eg_lm_p2[b].clear();
        eg_lm_pos[b] = -1;
        eg_lm_T[b] = 0;
    }
}

/// The window's chunks through this stage's layers, layer by layer (Impl::prompt: the first stage of DeepSeek-V4.1; it hands
/// the chunks on to the next stage after).  Every (layer, chunk) runs as prompt_chunk runs it - the same rows, positions,
/// sub-batches, routing and MoE groups, the layer's caches written in position order - so each chunk leaves the window as the
/// chunk loop leaves it.  The layer's non-resident experts stream once into the ring, which holds a whole layer, and stay until
/// the window's last chunk has run the layer (Stream::hold).  The running state at each chunk end is put together in a copy
/// of its own, layer by layer: the checkpoints there and a stop's way back read it.
bool Stage::prompt_window(const std::vector<LmChunk>& w, std::string& err) {
    cudaSetDevice(dev);
    use(pr);
    chunk_stopped = false;
    const int K = (int) w.size(), n = (int) hp.n_embd, E = (int) hp.n_expert;
    // moex (§63): more chunks than the loan's sets - their rows in host memory, the sets their staging ring
    const bool host = K > (int) lmw.size();
    const int NS = (int) lmw.size();
    if (K < 1 || (host && (K > lm_win || (int) lmh.size() < K || NS < 3)))
        return m.fail(err, "a layer-major window of " + std::to_string(K) + " chunks");
    const size_t rb = (size_t) hp.hc * n * sizeof(float),
                 pb = hp.v41 ? 24 * sizeof(float) : 0,
                 sb = hp.v41 ? (size_t) hp.idx_topk * sizeof(int32_t) : 0,
                 cb = hp.v41 && cand_rows() ? lm_cand_row(m) : 0,
                 ikb = hp.arch == Arch::inkling2 ? (size_t) ik_blk_cap() * (size_t) n * sizeof(float) : 0;
    // chunk c's rows <-> set k (the parts each T rows long, one after the other in its host buffer)
    auto rows_copy = [&](int c, int k, bool up, cudaStream_t cst) {
        const int T = w[(size_t) c].T;
        uint8_t* hb = lmh[(size_t) (lmh_off + c)];
        const LmRows& d = lmw[(size_t) k];
        const struct { void* dev; size_t row; } parts[] = {{d.R, rb}, {d.cpre, pb}, {d.dsel, sb}, {d.dcand, cb}, {d.ik_blk, ikb}};
        size_t off = 0;
        for (const auto& pt : parts) {
            const size_t bytes = (size_t) T * pt.row;
            if (pt.dev && bytes)
                cudaMemcpyAsync(up ? pt.dev : (void*) (hb + off), up ? (const void*) (hb + off) : pt.dev, bytes,
                                up ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, cst);
            off += bytes;
        }
    };
    int TM = 0;
    for (const LmChunk& c : w) TM = std::max(TM, c.T);
    // the chunk loop's engram buffer comes back after the window: the window's chunks read theirs from its buffer
    struct EgKeep {
        Stage& g;
        uint8_t *h, *d;
        int cap;
        ~EgKeep() {
            g.eg_pr_h = h;
            g.eg_pr_d = d;
            g.eg_pr_cap = cap;
            g.eg_rbase = 0;
        }
    } eg_keep{*this, eg_pr_h, eg_pr_d, eg_pr_cap};
    int eg_b = -1;                          // the buffer of this window's engram rows
    std::vector<int> eg_off((size_t) K, 0);   // each chunk's first row in it
    std::vector<char> eg_in((size_t) K, 0);   // ... and whether they are in
    std::vector<char> eg_in2((size_t) K, 0);  // (moex #147: ... its later engram layers')
    for (int c = 1; c < K; ++c) eg_off[(size_t) c] = eg_off[(size_t) c - 1] + w[(size_t) c - 1].T;
    int64_t stopped_il = -1;
    int stopped_c = -1;
    try {
        // 1. each chunk's streams start as its embedding, its carried pre-mix one-hot (prompt_chunk's first stage) - with the rows
        //    in host memory (§63), as each chunk comes to the window's first layer
        auto embed = [&](int c) -> bool {
            if (w[(size_t) c].toks) {
                if (!upload_embd(w[(size_t) c].toks, w[(size_t) c].T, cur, w[(size_t) c].pos0)) return false;
                for (int hh = 0; hh < (int) hp.hc; ++hh)
                    cudaMemcpy2DAsync(R + (size_t) hh * n, (size_t) hp.hc * n * sizeof(float), cur, (size_t) n * sizeof(float),
                                      (size_t) n * sizeof(float), (size_t) w[(size_t) c].T, cudaMemcpyDeviceToDevice, s);
                if (hp.arch == Arch::inkling2) inkling2_tok_norm(w[(size_t) c].T, w[(size_t) c].pos0);
                if (hp.v41) v41_pre_reset(w[(size_t) c].T);
                return true;
            }
            const float* hin = w[(size_t) c].hand_in;
            const int T = w[(size_t) c].T;
            cudaMemcpyAsync(R, hin, (size_t) T * hp.hc * n * sizeof(float), cudaMemcpyHostToDevice, s);
            if (hp.v41)
                cudaMemcpyAsync(cpre, hin + (size_t) T * hp.hc * n, (size_t) T * 24 * sizeof(float), cudaMemcpyHostToDevice, s);
            if (hp.arch == Arch::inkling2) {
                const size_t n_cross = (size_t) hp.ik_blocks_before(m.stages[(size_t) di - 1]->le);
                if (n_cross > 0)
                    cudaMemcpy2DAsync(ik_blk, (size_t) ik_blk_stride * (size_t) n * sizeof(float),
                                      hin + (size_t) T * hp.hc * n, n_cross * (size_t) n * sizeof(float),
                                      n_cross * (size_t) n * sizeof(float), (size_t) T, cudaMemcpyHostToDevice, s);
            }
            return true;
        };
        for (int c = 0; c < K && !host; ++c) {
            lm_rows(c);
            if (!embed(c)) return m.fail(err, "token out of range");
        }
        if (host) {   // (§63) the staging ring's copy streams and events, once
            for (cudaStream_t& cst : lm_cs)
                if (!cst && cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking) != cudaSuccess) return m.fail(err, "a copy stream");
            for (auto* evs : {&lm_up_ev, &lm_done_ev, &lm_dn_ev})
                while ((int) evs->size() < NS) {
                    cudaEvent_t ev = nullptr;
                    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return m.fail(err, "an event");
                    evs->push_back(ev);
                }
        }
        // 2. the engram rows, a window's in a buffer of its own, fetched chunk by chunk on a worker: this window's - queued
        //    behind the window before's, or now - and then the next window's (each chunk's first engram layer waits for its
        //    own).  A chunk's own fetch beside a whole layer's stream queued its page reads behind the records: 116.7 s of
        //    waits on the cold 44K read, against the chunk loop's 26.0; one fetch for a whole window, 196.9 s (2026-10-21)
        Stream str;
        std::vector<RunSnap*> ends((size_t) K, nullptr);
        const bool m5_wave = hp.arch == Arch::mistral5 && m.rio != nullptr && !m.rec;
        if (m5_wave) {
            const int kk = (int) hp.n_used;
            if (!lw_grow(2 * K, TM, err)) return false;
            str.wave_mode = true;
            str.gate = false;
            str.lm_gate = false;
            str.routed_inc = std::make_unique<std::atomic<uint8_t>[]>((size_t) m.n_load * (size_t) E);
            str.routed_cnt = std::make_unique<std::atomic<uint32_t>[]>((size_t) m.n_load * (size_t) E);
            str.routed_rows = std::make_unique<std::atomic<uint32_t>[]>((size_t) m.n_load);
            for (size_t zi = 0; zi < (size_t) m.n_load * (size_t) E; ++zi) {
                str.routed_inc[zi].store(0, std::memory_order_relaxed);
                str.routed_cnt[zi].store(0, std::memory_order_relaxed);
            }
            for (size_t zi = 0; zi < (size_t) m.n_load; ++zi) str.routed_rows[zi].store(0, std::memory_order_relaxed);
            str.seq.resize((size_t) (le - lb) * (size_t) E);
            if (ssd_policy::ssd_env_flag("KEEP_DONE_LM", false)) str.one_piece = one_piece;
            str.no_evict = stream_pic_no_evict(*this, [&](auto&& fn) {
                for (const LmChunk& c : w) fn(c.pos0, c.T);
            });
            static const bool deep_ring_dpin = ssd_policy::ssd_env_flag("DEEP_RING", false);
            struct DpinEnd {
                Stage& g;
                ~DpinEnd() {
                    if (deep_ring_dpin && g.lm_release) {
                        cudaStreamSynchronize(g.cs);
                        g.m.prompt_keep_release_dpin(g.lb, g.le);
                    }
                }
            } dpin_end{*this};
            struct WaveJoin {
                Stream& s;
                ~WaveJoin() {
                    s.wave_done.store(true, std::memory_order_release);
                    stop_issuer(s);
                }
            } wjoin{str};
            hb_total = 0;
            hb_issued = 0;
            start_m5_wave_issuer(*this, str);

            std::vector<int32_t> m5_h_ids[2];
            m5_h_ids[0].resize((size_t) K * (size_t) lw_cap * (size_t) kk);
            m5_h_ids[1].resize((size_t) K * (size_t) lw_cap * (size_t) kk);
            std::vector<int32_t> m5_cnt[2];
            int cur_half = 0;

            if (!run_snap_at(w[0].pos0)) run_snap_take(w[0].pos0);
            for (int c = 0; c < K; ++c) ends[(size_t) c] = run_snap_new(w[(size_t) c].pos0 + w[(size_t) c].T);

            if (lm_release && rel_ev.empty()) {
                rel_ev.assign((size_t) (le - lb), nullptr);
                for (auto& ev : rel_ev) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            }
            std::deque<int64_t> rel_q;
            auto release_done = [&](bool wait) {
                while (!rel_q.empty()) {
                    cudaEvent_t ev = rel_ev[(size_t) (rel_q.front() - lb)];
                    if (wait) cudaEventSynchronize(ev);
                    else if (cudaEventQuery(ev) != cudaSuccess) {
                        cudaGetLastError();
                        break;
                    }
                    m.prompt_keep_release(rel_q.front(), lm_release_dpin_only);
                    rel_q.pop_front();
                }
            };

            // If this stage's first layer is MoE (e.g. GPU 1 starting on an MoE layer), pre-route it once on entry R.
            if (hp.is_moe(lb) && !m.last_ring_only(lb)) {
                m5_cnt[cur_half].assign((size_t) E, 0);
                for (int c = 0; c < K; ++c) {
                    if (host) {
                        lm_rows(0);
                        if (!embed(c)) return m.fail(err, "token out of range");
                    } else {
                        lm_rows(c);
                    }
                    img_pos0 = w[(size_t) c].pos0;
                    if (!route_m5_shortcut_chunk(*this, lb, c, K, w[(size_t) c].T, cur_half, m5_cnt[cur_half],
                                                 m5_h_ids[cur_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk,
                                                 &str, err))
                        return false;
                }
            }

            struct WaveSpan {
                size_t s0, s1;
                int32_t e0, e1;
            };
            auto push_waves = [&](int64_t il, const std::vector<int32_t>& ucnt,
                                  const uint8_t* skip_e) -> std::vector<WaveSpan> {
                std::vector<int32_t> U;
                U.reserve((size_t) E);
                for (int32_t e = 0; e < E; ++e) {
                    if (ucnt[(size_t) e] <= 0) continue;
                    if (skip_e && skip_e[(size_t) e]) continue;
                    if (m.n_slots && m.resident[(size_t) il * (size_t) E + (size_t) e] >= 0) continue;
                    U.push_back(e);
                }
                std::vector<WaveSpan> ws;
                // the layer's waves go in together and the stream reads them itself: its look-ahead (m5_wave_prefetch_ssd) ends
                // here, or it would read the experts that came through a bounce slot a second time
                if (str.wave_pre_l.load(std::memory_order_relaxed) == (int) il) str.wave_pre_l.store(-1, std::memory_order_release);
                size_t p = str.wave_pushed.load(std::memory_order_relaxed);
                if (U.size() <= (size_t) ring_n) {
                    const size_t s0 = p;
                    for (int32_t e : U) str.seq[p++] = {(int32_t) il, e};
                    str.wave_pushed.store(p, std::memory_order_release);
                    hb_total.store(p, std::memory_order_relaxed);
                    ws.push_back({s0, p, 0, E});
                    return ws;
                }
                for (size_t u0 = 0; u0 < U.size(); u0 += (size_t) ring_n) {
                    const size_t u1 = std::min(U.size(), u0 + (size_t) ring_n);
                    const int32_t e0 = u0 == 0 ? 0 : U[u0];
                    const int32_t e1 = u1 == U.size() ? E : U[u1];
                    const size_t s0 = p;
                    for (size_t j = u0; j < u1; ++j) str.seq[p++] = {(int32_t) il, U[j]};
                    ws.push_back({s0, p, e0, e1});
                }
                str.wave_pushed.store(p, std::memory_order_release);
                hb_total.store(p, std::memory_order_relaxed);
                return ws;
            };

            const int cpu_sh_cfg = prompt_cpu_share_cfg();
            static const bool wave_p_lru = [] {
                const char* e = ssd_policy::ssd_env("PROMPT_LRU");
                return e && e[0] == '1';
            }();
            static const double wave_fixed_frac = [] {
                const char* e = ssd_policy::ssd_env("PROMPT_CPU_FRAC");
                return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
            }();
            size_t host_step = 0;
            const size_t nx = (size_t) hp.ex();
            const size_t hcn = (size_t) hp.hc * (size_t) n;
            // Hoist multi-wave & window-batched MoE VRAM scratch buffers outside the per-layer loop so cudaFree
            // never forces a device-wide sync barrier between layers (stalling issuer H2D copies).
            float* vram_hxl = nullptr;
            float* vram_acc = nullptr;
            float* h_batch_wts = nullptr;
            bool vram_hxl_tried = false, vram_acc_tried = false;
            struct WaveVramGuard {
                cudaStream_t s;
                float*& a;
                float*& b;
                float*& hw;
                ~WaveVramGuard() {
                    if (a || b || hw) cudaStreamSynchronize(s);   // (cudaFreeHost does not say it waits for the GPU)
                    if (a) { cudaFree(a); a = nullptr; }
                    if (b) { cudaFree(b); b = nullptr; }
                    if (hw) { host_free(hw); hw = nullptr; }
                }
            } wv_guard{s, vram_hxl, vram_acc, h_batch_wts};
            std::vector<int32_t> batch_tok_seen;
            std::vector<int32_t> tok_off((size_t) K + 1, 0);
            for (int c = 0; c < K; ++c) tok_off[(size_t) c + 1] = tok_off[(size_t) c] + w[(size_t) c].T;
            const int32_t T_tot = tok_off[(size_t) K];
            auto try_wave_vram = [&](bool want_hxl, bool want_acc, size_t head_b) {
                if ((!want_hxl || vram_hxl_tried) && (!want_acc || vram_acc_tried)) return;
                const size_t hxl_tot = (size_t) K * (size_t) TM * nx;
                size_t free_b = 0, tot_b = 0;
                if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                    if (want_hxl && !vram_hxl_tried) {
                        vram_hxl_tried = true;
                        if (free_b > hxl_tot * sizeof(float) + head_b) {
                            if (cudaMalloc(&vram_hxl, hxl_tot * sizeof(float)) == cudaSuccess)
                                free_b -= hxl_tot * sizeof(float);
                            else { cudaGetLastError(); vram_hxl = nullptr; }
                        }
                    }
                    if (want_acc && !vram_acc_tried) {
                        vram_acc_tried = true;
                        if (free_b > hxl_tot * sizeof(float) + head_b) {
                            if (cudaMalloc(&vram_acc, hxl_tot * sizeof(float)) != cudaSuccess) {
                                cudaGetLastError();
                                vram_acc = nullptr;
                            }
                        }
                    }
                } else {
                    if (want_hxl) vram_hxl_tried = true;
                    if (want_acc) vram_acc_tried = true;
                }
            };
            for (int64_t il = lb; il < le && stopped_il < 0; ++il) {
                if (lm_release) release_done(false);
                const bool is_moe_l = hp.is_moe(il) && !m.last_ring_only(il);
                const bool has_next_moe = (il + 1 < le) && hp.is_moe(il + 1) && !m.last_ring_only(il + 1);
                const int next_half = 1 - cur_half;
                if (has_next_moe) m5_cnt[next_half].assign((size_t) E, 0);

                // Opt-in STRATA_SSD_PROMPT_CPU_SHARE in m5_wave: peel lightest already-RAM-resident non-VRAM experts
                // onto the CPU pool BEFORE push_waves so they never consume PCIe bandwidth or ring slots (and can
                // collapse 2-wave layers down to 1 wave, eliminating the multi-wave host dm staging bounce).
                std::vector<Stream::WaveCpuItem> wave_cpu_items;
                std::vector<uint8_t> wave_cpu_is;
                std::vector<int> wave_held_slots;
                struct WaveHoldGuard {
                    Engine::Impl& m;
                    std::vector<int>& slots;
                    Stream& str;
                    void release() {
                        str.wave_cpu = nullptr;
                        str.wave_cpu_is = nullptr;
                        if (slots.empty() || !m.rio) return;
                        std::lock_guard<std::mutex> lk(m.rio->mu);
                        for (const int si : slots)
                            if (m.rio->hold[(size_t) si] > 0) --m.rio->hold[(size_t) si];
                        slots.clear();
                    }
                    ~WaveHoldGuard() { release(); }
                } wave_hold{m, wave_held_slots, str};
                if (is_moe_l && cpu_sh_cfg > 0 && m.rio && m.pool && !m.imx && TM <= 8192) {
                    const kc::NativeFmt& f = L[(size_t) il].fmt;
                    const int32_t max_cnt = cpu_sh_cfg > 1 ? cpu_sh_cfg : 64;
                    std::vector<int32_t> ccnt((size_t) K * (size_t) E, 0);
                    for (int c = 0; c < K; ++c) {
                        const int32_t* hi = m5_h_ids[cur_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk;
                        const int Rc = w[(size_t) c].T * kk;
                        int32_t* cc = ccnt.data() + (size_t) c * (size_t) E;
                        for (int i = 0; i < Rc; ++i) {
                            const int e = hi[i];
                            if (e >= 0 && e < E) ++cc[e];
                        }
                    }
                    struct WaveCand {
                        double tot_units;
                        int32_t tot_cnt, e;
                        const uint8_t *g, *u, *d;
                        int rio_slot;
                        bool from_lend;
                    };
                    std::vector<WaveCand> cands;
                    std::vector<int32_t> rio_check;
                    int n_nonvram = 0, n_ssd = 0;
                    auto add_cand = [&](int32_t e, const uint8_t* g, const uint8_t* u, const uint8_t* d,
                                        int rio_slot, bool from_lend) {
                        int32_t max_c = 0;
                        double tu = 0.0;
                        for (int c = 0; c < K; ++c) {
                            const int32_t cv = ccnt[(size_t) c * (size_t) E + (size_t) e];
                            if (cv > 0) {
                                if (cv > max_c) max_c = cv;
                                tu += ssd_share_units(cv);
                            }
                        }
                        if (max_c > 0 && max_c <= max_cnt)
                            cands.push_back({tu, m5_cnt[cur_half][(size_t) e], e, g, u, d, rio_slot, from_lend});
                    };
                    for (int32_t e = 0; e < E; ++e) {
                        if (m5_cnt[cur_half][(size_t) e] <= 0) continue;
                        if (m.n_slots && m.resident[(size_t) il * (size_t) E + (size_t) e] >= 0) continue;
                        ++n_nonvram;
                        const int64_t key = il * (int64_t) E + e;
                        const Engine::Impl::Src sr = m.src(key);
                        if (sr.pinned) {
                            const bool one = sr.u == sr.g + f.up_off && sr.d == sr.g + f.down_off;
                            add_cand(e, sr.g, one ? nullptr : sr.u, one ? nullptr : sr.d, -1, false);
                        } else if (const uint8_t* lp = m.lend_buf_ptr(key); lp) {
                            add_cand(e, lp, nullptr, nullptr, -1, true);
                        } else if (m.on_ssd(key)) {
                            rio_check.push_back(e);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(m.rio->mu);
                        for (const int32_t e : rio_check) {
                            const int64_t key = il * (int64_t) E + e;
                            auto it = m.rio->where.find(key);
                            if (it == m.rio->where.end()) {
                                ++n_ssd;
                                continue;
                            }
                            const int si = it->second;
                            const auto& slc = m.rio->cs[(size_t) si];
                            if ((slc.h && (!slc.h->done.load(std::memory_order_acquire) || slc.h->error.load())) ||
                                (slc.eblock >= 0 && m.rio->elastic_parked[(size_t) slc.eblock])) {
                                ++n_ssd;
                                continue;
                            }
                            add_cand(e, slc.p, nullptr, nullptr, si, false);
                        }
                        std::sort(cands.begin(), cands.end(), [](const WaveCand& a, const WaveCand& b) {
                            if (a.tot_units != b.tot_units) return a.tot_units < b.tot_units;
                            return a.tot_cnt != b.tot_cnt ? a.tot_cnt < b.tot_cnt : a.e < b.e;
                        });
                        const double bytes = (double) f.bytes;
                        const double link = ssd_share_link > 0.0 ? ssd_share_link : 8.0e6;
                        const double rate0 = m.share_cpu_rate.load(std::memory_order_relaxed);
                        const double eff_cpu = (rate0 > 0.0 ? rate0 : 50.0e6) / (m.stages.size() > 1 ? 2.0 : 1.0);
                        const double ssd0 = m.share_ssd_rate.load(std::memory_order_relaxed);
                        const double ssd_rate = ssd0 > 0.0 ? ssd0 : 2.5e6;
                        const double g_step = bytes / link;
                        const double g_ssd = (double) n_ssd * bytes / ssd_rate;
                        const double gpu_chunk_ms =
                            m5_wave_gpu_ms > 0.0 ? m5_wave_gpu_ms : std::max(4.0, (double) TM * (double) kk * 0.002);
                        std::vector<size_t> picked;
                        if (wave_fixed_frac >= 0.0) {
                            const size_t n_take = std::min(cands.size(), (size_t) std::llround(wave_fixed_frac * (double) cands.size()));
                            picked.reserve(n_take);
                            for (size_t i = 0; i < n_take; ++i) picked.push_back(i);
                        } else if (!cands.empty()) {
                            std::vector<double> ch_cpu((size_t) K, 0.0);
                            int rem_gpu = n_nonvram;
                            // Allow slightly higher per-chunk budget when offloading can collapse a 2-wave layer -> 1 wave
                            const bool can_collapse = n_nonvram > ring_n && (n_nonvram - (int) cands.size()) <= ring_n;
                            const double ch_frac = can_collapse ? 0.90 : 0.70;
                            const double ch_bud = ch_frac * gpu_chunk_ms;
                            for (size_t i = 0; i < cands.size(); ++i) {
                                const WaveCand& cd = cands[i];
                                const double c0_stream = 0.65 * std::max((double) std::min(rem_gpu, ring_n) * g_step, g_ssd);
                                const double bud0 = (K == 1 || rem_gpu <= ring_n) ? std::max(ch_bud, c0_stream) : ch_bud;
                                bool fits = true;
                                for (int c = 0; c < K; ++c) {
                                    const int32_t cv = ccnt[(size_t) c * (size_t) E + (size_t) cd.e];
                                    if (cv <= 0) continue;
                                    const double add_ms = ssd_share_units(cv) * bytes / eff_cpu;
                                    const double lim = (c == 0) ? bud0 : ch_bud;
                                    if (ch_cpu[(size_t) c] + add_ms > lim) {
                                        fits = false;
                                        break;
                                    }
                                }
                                if (!fits) continue;
                                for (int c = 0; c < K; ++c) {
                                    const int32_t cv = ccnt[(size_t) c * (size_t) E + (size_t) cd.e];
                                    if (cv > 0) ch_cpu[(size_t) c] += ssd_share_units(cv) * bytes / eff_cpu;
                                }
                                picked.push_back(i);
                                --rem_gpu;
                            }
                        }
                        if (!picked.empty()) {
                            wave_cpu_is.assign((size_t) E, 0);
                            wave_cpu_items.reserve(picked.size());
                            for (const size_t pi : picked) {
                                const WaveCand& cd = cands[pi];
                                const int64_t key = il * (int64_t) E + cd.e;
                                if (cd.rio_slot >= 0) {
                                    ++m.rio->hold[(size_t) cd.rio_slot];
                                    wave_held_slots.push_back(cd.rio_slot);
                                    if (wave_p_lru) {
                                        m.rio->cs[(size_t) cd.rio_slot].tick = ++m.rio->clock;
                                        if (cd.tot_cnt >= 4 || (m.strong_prob_pct() > 0 && m.rio->cs[(size_t) cd.rio_slot].strong_tick == 0))
                                            m.rio->cs[(size_t) cd.rio_slot].strong_tick = ++m.rio->strong_clock;
                                    }
                                    m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
                                    m.ctr('q', key);
                                } else if (cd.from_lend) {
                                    m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
                                    m.ctr('L', key);
                                }
                                wave_cpu_is[(size_t) cd.e] = 1;
                                wave_cpu_items.push_back({cd.e, cd.g, cd.u, cd.d});
                            }
                            std::sort(wave_cpu_items.begin(), wave_cpu_items.end(),
                                      [](const Stream::WaveCpuItem& a, const Stream::WaveCpuItem& b) { return a.e < b.e; });
                            str.wave_cpu = &wave_cpu_items;
                            str.wave_cpu_is = wave_cpu_is.data();
                        }
                    }
                }

                std::vector<WaveSpan> waves;
                if (is_moe_l) waves = push_waves(il, m5_cnt[cur_half], wave_cpu_is.empty() ? nullptr : wave_cpu_is.data());

                // Opt-in STRATA_M5_WAVE_BATCH_MOE=1: the window's K chunks through a layer's MoE at once, in three passes.
                // Pass 1: every chunk's attention and hy4_moe_in -> vram_hxl (the GDP projections stay in the wcache).
                // Pass 2: one MMQ pass over the rows of all K chunks: each expert gathered and read once (str.hold = false).
                // Pass 3: every chunk's FFN mix_in, shared expert (its weights stay in the wcache), hy4_moe_out, mix_out and
                // next route.
                bool use_batch_moe = m5_wave_batch_moe_on() && is_moe_l && K >= 2 && !m.imx &&
                                     (bool) L[(size_t) il].r_down && L[(size_t) il].fmt.non_gated &&
                                     !L[(size_t) il].fmt.mixed_gu();
                if (use_batch_moe) {
                    try_wave_vram(true, true, 192ull << 20);
                    if (!vram_hxl || !vram_acc) use_batch_moe = false;
                    if (use_batch_moe && !h_batch_wts) {
                        h_batch_wts = static_cast<float*>(host_buf((size_t) K * (size_t) lw_cap * (size_t) kk * sizeof(float)));
                        if (!h_batch_wts) use_batch_moe = false;
                    }
                }
                if (use_batch_moe) {
                    const Layer& l = L[(size_t) il];
                    const kc::NativeFmt& f = l.fmt;
                    const int nf = (int) hp.ff_exp(il);
                    // Kick off cur_half lw_wts D2H before Pass 1 so it runs behind the K attention chunks.
                    const size_t cur_wts_cnt = (size_t) K * (size_t) lw_cap * (size_t) kk;
                    cudaMemcpyAsync(h_batch_wts, lw_wts + (size_t) cur_half * cur_wts_cnt,
                                    cur_wts_cnt * sizeof(float), cudaMemcpyDeviceToHost, s);
                    if (!sh_ev[0])
                        for (cudaEvent_t& e : sh_ev)
                            if (cudaEventCreate(&e) != cudaSuccess) return m.fail(err, "mistral5 batch MoE events");
                    cudaEventRecord(sh_ev[0], s);

                    // ---- Pass 1: attention + hy4_moe_in for all K chunks
                    for (int c = 0; c < K; ++c) {
                        if (m.stop_asked()) {
                            stopped_il = il;
                            stopped_c = c;
                            break;
                        }
                        const int T = w[(size_t) c].T;
                        int set = c;
                        if (host) {
                            set = (int) (host_step++ % (size_t) NS);
                            lm_rows(set);
                            if (il == lb) {
                                cudaStreamWaitEvent(s, lm_dn_ev[(size_t) set], 0);
                                if (!embed(c)) return m.fail(err, "token out of range");
                            } else {
                                cudaStreamWaitEvent(lm_cs[0], lm_dn_ev[(size_t) set], 0);
                                rows_copy(c, set, true, lm_cs[0]);
                                cudaEventRecord(lm_up_ev[(size_t) set], lm_cs[0]);
                                cudaStreamWaitEvent(s, lm_up_ev[(size_t) set], 0);
                            }
                        } else {
                            lm_rows(c);
                        }
                        hb_il = (int) il;
                        hb_c = c;
                        if (!prompt_layer((int) il, T, w[(size_t) c].pos0, str, err, 1)) return false;
                        if (ends[(size_t) c]) run_snap_layer(il, *ends[(size_t) c]);
                        hy4_moe_in((int) il, T, m5_sc_x);
                        cudaMemcpyAsync(vram_hxl + (size_t) tok_off[(size_t) c] * nx, hxl,
                                        (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToDevice, s);
                        if (host) {
                            cudaEventRecord(lm_done_ev[(size_t) set], s);
                            cudaStreamWaitEvent(lm_cs[1], lm_done_ev[(size_t) set], 0);
                            rows_copy(c, set, false, lm_cs[1]);
                            cudaEventRecord(lm_dn_ev[(size_t) set], lm_cs[1]);
                        }
                    }

                    // ---- Pass 2: ONE window-batched MMQ pass across all K chunks (+ parallel CPU share)
                    if (stopped_il < 0) {
                        const auto t_moe0 = clk::now();
                        if (cudaEventSynchronize(sh_ev[0]) != cudaSuccess)
                            return m.fail(err, "mistral5 batch MoE weights D2H failed");
                        cudaMemsetAsync(vram_acc, 0, (size_t) T_tot * nx * sizeof(float), s);
                        if (m5_wave_ev_pend && ssd_sh_ev[0] && ssd_sh_ev[1]) {
                            if (cudaEventQuery(ssd_sh_ev[1]) == cudaSuccess) {
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, ssd_sh_ev[0], ssd_sh_ev[1]) == cudaSuccess && ms > 0.2f) {
                                    const double per_c = (double) ms / (double) m5_wave_ev_k;   // (its window's chunks)
                                    m5_wave_gpu_ms = m5_wave_gpu_ms > 0.0 ? m5_wave_gpu_ms + 0.3 * (per_c - m5_wave_gpu_ms) : per_c;
                                }
                                m5_wave_ev_pend = false;
                            } else {
                                cudaGetLastError();
                            }
                        }
                        if (cpu_sh_cfg > 0 && !ssd_sh_ev[0])
                            for (cudaEvent_t& e : ssd_sh_ev)
                                if (cudaEventCreate(&e) != cudaSuccess) return m.fail(err, "mistral5 batch MoE timing events");

                        std::vector<int32_t> tot_cnt((size_t) E, 0);
                        for (int c = 0; c < K; ++c) {
                            const int32_t* hi = m5_h_ids[cur_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk;
                            const int Rc = w[(size_t) c].T * kk;
                            m.trace_route(1000 + (int) il, w[(size_t) c].T, kk, hi);
                            for (int i = 0; i < Rc; ++i) {
                                const int e = hi[i];
                                if (e < 0 || e >= E) return m.fail(err, "router produced expert " + std::to_string(e));
                                ++tot_cnt[(size_t) e];
                            }
                        }
                        std::vector<int32_t> e_off((size_t) E + 1, 0);
                        for (int e = 0; e < E; ++e) e_off[(size_t) e + 1] = e_off[(size_t) e] + tot_cnt[(size_t) e];
                        const int32_t R_tot = e_off[(size_t) E];
                        std::vector<int32_t> all_gt((size_t) R_tot);
                        std::vector<float> all_wt((size_t) R_tot);
                        {
                            std::vector<int32_t> fill(e_off.begin(), e_off.begin() + E);
                            for (int c = 0; c < K; ++c) {
                                const int32_t base_gt = tok_off[(size_t) c];
                                const int32_t* hi = m5_h_ids[cur_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk;
                                const float* hw = h_batch_wts + (size_t) c * (size_t) lw_cap * (size_t) kk;
                                const int Rc = w[(size_t) c].T * kk;
                                for (int i = 0; i < Rc; ++i) {
                                    const int e = hi[i];
                                    const int32_t pos = fill[(size_t) e]++;
                                    all_gt[(size_t) pos] = base_gt + i / kk;
                                    all_wt[(size_t) pos] = hw[i];
                                }
                            }
                        }

                        // Parallel CPU share over all K chunks combined (runs concurrently with GPU waves)
                        int32_t R_cpu_tot = 0;
                        double cpu_units_tot = 0.0;
                        for (const auto& wi_c : wave_cpu_items) {
                            const int32_t ce = tot_cnt[(size_t) wi_c.e];
                            if (ce > 0) {
                                R_cpu_tot += ce;
                                cpu_units_tot += ssd_share_units(ce);
                            }
                        }
                        double cpu_ms = 0.0;
                        std::vector<int32_t> cpu_row_gt;
                        std::vector<float> cpu_row_wt;
                        std::future<bool> cpu_fut;   // after what its thread uses: a future from std::async waits for it when destroyed
                        if (R_cpu_tot > 0) {
                            const int64_t need_cx = std::max<int64_t>(TM, ((int64_t) T_tot * (int64_t) nx + n - 1) / n);
                            if (h_cx_rows < need_cx) {
                                if (sh_ev[2]) cudaEventSynchronize(sh_ev[2]);
                                host_free(h_cx);
                                h_cx_rows = 0;
                                if (!(h_cx = static_cast<float*>(host_buf((size_t) need_cx * n * sizeof(float)))))
                                    return m.fail(err, "mistral5 batch CPU-share rows (out of memory)");
                                h_cx_rows = need_cx;
                            }
                            const int64_t need_cdm = std::max<int64_t>(TM, ((int64_t) R_cpu_tot * (int64_t) nx + n - 1) / n);   // (rows of n floats)
                            if (h_cdm_rows < need_cdm) {
                                if (sh_cdm_pend && sh_ev[1]) {
                                    cudaEventSynchronize(sh_ev[1]);
                                    sh_cdm_pend = false;
                                }
                                host_free(h_cdm);
                                h_cdm_rows = 0;
                                if (!(h_cdm = static_cast<float*>(host_buf((size_t) need_cdm * n * sizeof(float)))))
                                    return m.fail(err, "mistral5 batch CPU-share expert rows (out of memory)");
                                h_cdm_rows = need_cdm;
                            }
                            if (s2 && fork_ev) {
                                cudaEventRecord(fork_ev, s);
                                cudaStreamWaitEvent(s2, fork_ev, 0);
                                cudaMemcpyAsync(h_cx, vram_hxl, (size_t) T_tot * nx * sizeof(float), cudaMemcpyDeviceToHost, s2);
                                cudaEventRecord(sh_ev[2], s2);
                            } else {
                                cudaMemcpyAsync(h_cx, vram_hxl, (size_t) T_tot * nx * sizeof(float), cudaMemcpyDeviceToHost, s);
                                cudaEventRecord(sh_ev[2], s);
                            }
                            cpu_row_gt.reserve((size_t) R_cpu_tot);
                            cpu_row_wt.reserve((size_t) R_cpu_tot);
                            for (const auto& wi_c : wave_cpu_items) {
                                const int32_t o0 = e_off[(size_t) wi_c.e], ce = tot_cnt[(size_t) wi_c.e];
                                for (int32_t q = 0; q < ce; ++q) {
                                    cpu_row_gt.push_back(all_gt[(size_t) (o0 + q)]);
                                    cpu_row_wt.push_back(all_wt[(size_t) (o0 + q)]);
                                }
                            }
                            const bool wait_cdm = sh_cdm_pend;
                            sh_cdm_pend = false;
                            const double bytes = (double) f.bytes;
                            cpu_fut = std::async(std::launch::async, [this, &f, &wave_cpu_items, &tot_cnt, &cpu_row_gt, &cpu_ms, T_tot, nx, bytes, cpu_units_tot, wait_cdm]() -> bool {
                                const auto tc = clk::now();
                                cudaSetDevice(dev);
                                std::vector<int32_t> tok_to_q((size_t) T_tot, -1);
                                std::vector<int32_t> qidx;
                                qidx.reserve((size_t) T_tot);
                                for (const int32_t gt : cpu_row_gt) {
                                    if (tok_to_q[(size_t) gt] < 0) {
                                        tok_to_q[(size_t) gt] = (int32_t) qidx.size();
                                        qidx.push_back(gt);
                                    }
                                }
                                if (cact.size() < qidx.size() * kc::kNativeActBytes)
                                    cact.resize(qidx.size() * kc::kNativeActBytes);
                                std::vector<kc::ExpertJobMulti> jobs;
                                jobs.reserve(wave_cpu_items.size() * 4);
                                int32_t crow = 0;
                                for (const auto& wi_c : wave_cpu_items) {
                                    const int32_t ce = tot_cnt[(size_t) wi_c.e];
                                    for (int32_t q0 = 0; q0 < ce; q0 += kc::MAXT) {
                                        kc::ExpertJobMulti jb;
                                        jb.blob = wi_c.g;
                                        jb.up = wi_c.u;
                                        jb.down = wi_c.d;
                                        jb.nt = std::min<int32_t>(kc::MAXT, ce - q0);
                                        for (int qi = 0; qi < jb.nt; ++qi) {
                                            const int32_t r_idx = crow + q0 + qi;
                                            const int32_t qslot = tok_to_q[(size_t) cpu_row_gt[(size_t) r_idx]];
                                            jb.nact[qi] = cact.data() + (size_t) qslot * kc::kNativeActBytes;
                                            jb.out[qi] = h_cdm + (size_t) r_idx * nx;
                                        }
                                        jobs.push_back(jb);
                                    }
                                    crow += ce;
                                }
                                if (cudaEventSynchronize(sh_ev[2]) != cudaSuccess) return false;
                                const auto tw0 = clk::now();
                                struct QCtx {
                                    const kc::NativeFmt* f;
                                    const float* h_cx;
                                    uint8_t* cact;
                                    const int32_t* qidx;
                                    int nq, nx;
                                } qctx{&f, h_cx, cact.data(), qidx.data(), (int) qidx.size(), (int) nx};
                                // (h_cdm's last rows have left it before the pool is taken, as moe_prompt's share)
                                if (wait_cdm && sh_ev[1] && cudaEventSynchronize(sh_ev[1]) != cudaSuccess) return false;
                                std::lock_guard<std::mutex> lk(m.pool_mu);
                                const auto tp = clk::now();
                                if (qctx.nq >= 32) {
                                    constexpr int kQChunk = 16;
                                    const int ntasks = (qctx.nq + kQChunk - 1) / kQChunk;
                                    m.pool->run_tasks(
                                        [](void* a, int ti) {
                                            const auto* c = static_cast<const QCtx*>(a);
                                            const int i0 = ti * 16, i1 = std::min(c->nq, i0 + 16);
                                            for (int i = i0; i < i1; ++i) {
                                                const int gt = c->qidx[i];
                                                kc::native_quant_act(*c->f, c->h_cx + (size_t) gt * c->nx,
                                                                     c->cact + (size_t) i * kc::kNativeActBytes);
                                            }
                                        },
                                        &qctx, ntasks);
                                } else {
                                    for (int i = 0; i < qctx.nq; ++i) {
                                        const int gt = qidx[(size_t) i];
                                        kc::native_quant_act(f, h_cx + (size_t) gt * nx, cact.data() + (size_t) i * kc::kNativeActBytes);
                                    }
                                }
                                m.pool->run_split_multi_native(f, jobs.data(), (int) jobs.size());
                                const double work_ms = ms_since(tw0);
                                const double pool_ms = ms_since(tp);
                                cpu_ms = ms_since(tc);
                                if (pool_ms > 0.5 && cpu_units_tot > 0.0) {
                                    const double v = cpu_units_tot * bytes / work_ms;
                                    const double r = m.share_cpu_rate.load(std::memory_order_relaxed);
                                    m.share_cpu_rate.store(r > 0.0 ? r + 0.3 * (v - r) : v, std::memory_order_relaxed);
                                }
                                return true;
                            });
                        }

                        // Compute safe per-group row cap bounded by cap_grp, mb.rows, and mb.grp_cap
                        int64_t batch_cap = std::min<int64_t>(mb.cap_grp > 0 ? mb.cap_grp : mb.rows, mb.rows);
                        if (mb.grp_cap > (size_t) (kGroup + 18))
                            batch_cap = std::min<int64_t>(batch_cap, (int64_t) ((mb.grp_cap - (size_t) (kGroup + 18)) / 5));
                        if (batch_cap < 1) batch_cap = 1;
                        if ((int32_t) batch_tok_seen.size() < T_tot) batch_tok_seen.assign((size_t) T_tot, -1);

                        const size_t gu_half = mmq::matrix_bytes(f.gu_type, nf, (int64_t) nx);
                        const size_t d_bytes = mmq::matrix_bytes(f.d_type, (int64_t) nx, nf);
                        const size_t gub = gu_half, db = d_bytes;
                        static const bool fused_act_mmq = [] {
                            const char* e = std::getenv("STRATA_M5_PREFILL_FUSED_ACT");
                            return !(e && e[0] == '0');
                        }();

                        auto run_batch_slice = [&](const int32_t* grp_e, int ngx, const int32_t* seg_off, const int32_t* seg_cnt) -> bool {
                            int32_t nr = 0, maxr = 0;
                            for (int q = 0; q < ngx; ++q) {
                                nr += seg_cnt[q];
                                if (seg_cnt[q] > maxr) maxr = seg_cnt[q];
                            }
                            if (nr <= 0) return true;
                            if (str.h_grp_pend) {
                                if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "mistral5 batch h_grp sync failed");
                                str.h_grp_pend = false;
                            }
                            int32_t* src_h = h_grp;
                            int32_t* rel_h = src_h + nr;
                            int32_t* agt_h = rel_h + (kGroup + 1);
                            int32_t r_cur = 0;
                            for (int q = 0; q <= kGroup; ++q) {
                                rel_h[q] = r_cur;
                                if (q < ngx) r_cur += seg_cnt[q];
                            }
                            // Build deterministic per-token CSR lists in ascending expert order
                            int32_t n_active = 0;
                            int32_t rr = 0;
                            for (int q = 0; q < ngx; ++q) {
                                const int32_t o0 = seg_off[q], cnt_q = seg_cnt[q];
                                for (int32_t k_i = 0; k_i < cnt_q; ++k_i, ++rr) {
                                    const int32_t gt = all_gt[(size_t) (o0 + k_i)];
                                    src_h[rr] = gt;
                                    if (batch_tok_seen[(size_t) gt] < 0) {
                                        batch_tok_seen[(size_t) gt] = n_active;
                                        agt_h[n_active++] = gt;
                                    }
                                }
                            }
                            int32_t* goff_h = agt_h + n_active;
                            int32_t* grow_h = goff_h + (n_active + 1);
                            float* gwt_h = reinterpret_cast<float*>(grow_h + nr);
                            std::fill(goff_h, goff_h + n_active + 1, 0);
                            for (int32_t r = 0; r < nr; ++r) ++goff_h[batch_tok_seen[(size_t) src_h[r]] + 1];
                            for (int32_t u = 0; u < n_active; ++u) goff_h[u + 1] += goff_h[u];
                            std::vector<int32_t> fill_u(goff_h, goff_h + n_active);
                            rr = 0;
                            for (int q = 0; q < ngx; ++q) {
                                const int32_t o0 = seg_off[q], cnt_q = seg_cnt[q];
                                for (int32_t k_i = 0; k_i < cnt_q; ++k_i, ++rr) {
                                    const int32_t gt = all_gt[(size_t) (o0 + k_i)];
                                    const int32_t u = batch_tok_seen[(size_t) gt];
                                    const int32_t pos = fill_u[(size_t) u]++;
                                    grow_h[pos] = rr;
                                    gwt_h[pos] = all_wt[(size_t) (o0 + k_i)];
                                }
                            }
                            for (int32_t u = 0; u < n_active; ++u) batch_tok_seen[(size_t) agt_h[u]] = -1;
                            const size_t words = (size_t) (nr + (kGroup + 1) + n_active + (n_active + 1) + 2 * nr);
                            cudaMemcpyAsync(mb.grp, h_grp, words * sizeof(int32_t), cudaMemcpyHostToDevice, s);
                            cudaEventRecord(ev, s);
                            str.h_grp_pend = true;
                            const int32_t* d_src_g = mb.grp;
                            const int32_t* d_rel_g = d_src_g + nr;
                            const int32_t* d_agt = d_rel_g + (kGroup + 1);
                            const int32_t* d_goff = d_agt + n_active;
                            const int32_t* d_grow = d_goff + (n_active + 1);
                            const float* d_gwt = reinterpret_cast<const float*>(d_grow + nr);

                            mmq::quantize(vram_hxl, d_src_g, mb.xq, f.gu_type, (int64_t) nx, (int64_t) nx, nr, s);
                            mmq::Product gu;
                            gu.w = mb.grp_gu;
                            gu.type = f.gu_type;
                            gu.w_rows = nf;
                            gu.w_cols = (int64_t) nx;
                            gu.expert_bytes = gub;
                            gu.n = ngx;
                            gu.xq = mb.xq;
                            gu.bounds = d_rel_g;
                            gu.ids = mb.ident;
                            gu.total_rows = nr;
                            gu.max_rows = maxr;
                            gu.dst = mb.gu;
                            gu.ld_dst = mb.ld_gu;
                            mq->run(gu, s);
                            if (fused_act_mmq && f.d_type == 39 /* GGML_TYPE_MXFP4 */ && (nf & 3) == 0) {
                                m5_clamped_relu2_quant_mmq_d4(mb.gu, mb.ld_gu, mb.hq, nr, nf, f.relu2_clamp, s);
                            } else {
                                float* dst_act = mb.hb ? mb.hb : mb.gu;
                                if (mb.ld_gu == nf)
                                    m5_clamped_relu2(mb.gu, dst_act, (int64_t) nr * nf, f.relu2_clamp, s);
                                else
                                    m5_clamped_relu2_strided(mb.gu, mb.ld_gu, dst_act, mb.hb ? nf : mb.ld_gu, nr, nf, f.relu2_clamp, s);
                                mmq::quantize(dst_act, nullptr, mb.hq, f.d_type, nf, mb.hb ? nf : mb.ld_gu, nr, s);
                            }
                            mmq::Product dn;
                            dn.w = mb.grp_d;
                            dn.type = f.d_type;
                            dn.w_rows = (int64_t) nx;
                            dn.w_cols = nf;
                            dn.expert_bytes = db;
                            dn.n = ngx;
                            dn.xq = mb.hq;
                            dn.bounds = d_rel_g;
                            dn.ids = mb.ident;
                            dn.total_rows = nr;
                            dn.max_rows = maxr;
                            dn.dst = mb.dm;
                            dn.ld_dst = (int64_t) nx;
                            mq->run(dn, s);
                            m5_wave_group_accum(mb.dm, d_agt, d_goff, d_grow, d_gwt, vram_acc, n_active, (int) nx, s);
                            (void) grp_e;
                            return true;
                        };

                        const bool time_gpu = cpu_sh_cfg > 0 && !m5_wave_ev_pend && ssd_sh_ev[0] && ssd_sh_ev[1];
                        if (time_gpu) {
                            ssd_sh_pend_bytes = 0.0;
                            cudaEventRecord(ssd_sh_ev[0], s);
                        }
                        for (size_t wi = 0; wi < waves.size(); ++wi) {
                            str.k = waves[wi].s0;
                            str.wave_end = waves[wi].s1;
                            str.hold = false;   // Every expert is visited ONCE across all K chunks -> release ring slots immediately!
                            const size_t kend = waves[wi].s1;
                            mmq::GatherGroup gg;
                            int gslots[kGroup];
                            int gn = 0;
                            int32_t grp_e[kGroup], seg_off[kGroup], seg_cnt[kGroup];
                            int ngx = 0;
                            int64_t grp_rows = 0;
                            auto flush_gather = [&]() {
                                if (gg.n <= gg.first) return;
                                if (gn > 0) cudaStreamWaitEvent(s, copied[(size_t) gslots[gn - 1]], 0);
                                for (int i = 0; i + 1 < gn; ++i) cudaStreamWaitEvent(s, copied[(size_t) gslots[i]], 0);
                                if (!mmq::gather_native_group_nongated(gg, gu_half, f.down_off, d_bytes, mb.grp_gu, gub, mb.grp_d, db, s))
                                    for (int i = gg.first; i < gg.n; ++i) {
                                        const uint8_t* b = gg.blob[i];
                                        mmq::gather_native_nongated(b, gu_half, b + f.down_off, d_bytes, mb.grp_gu + (size_t) i * gub,
                                                                    mb.grp_d + (size_t) i * db, s);
                                    }
                                if (gn > 0) {
                                    const int rel = gslots[gn - 1];
                                    cudaEventRecord(used[(size_t) rel], s);
                                    for (int i = 0; i < gn; ++i) used_of[(size_t) gslots[i]] = rel;
                                }
                                gn = 0;
                                gg.first = gg.n;
                            };
                            auto dispatch_group = [&]() -> bool {
                                if (ngx <= 0) return true;
                                flush_gather();
                                gg = mmq::GatherGroup{};
                                str.consumed.store(str.k, std::memory_order_release);
                                cudaMemsetAsync(mb.grp_gu + (size_t) ngx * gub, 0, kMmqTail, s);
                                cudaMemsetAsync(mb.grp_d + (size_t) ngx * db, 0, kMmqTail, s);
                                const bool ok = run_batch_slice(grp_e, ngx, seg_off, seg_cnt);
                                ngx = 0;
                                grp_rows = 0;
                                return ok;
                            };
                            auto release_to = [&](int32_t e_stop) {
                                while (str.k < kend && str.seq[str.k].e < e_stop) {
                                    if (gn > 0) flush_gather();
                                    const int sl = (int) (str.k % (size_t) ring_n);
                                    cudaEventRecord(used[(size_t) sl], s);
                                    used_of[(size_t) sl] = sl;
                                    ++str.k;
                                    if (gn == 0) str.consumed.store(str.k, std::memory_order_release);
                                }
                            };
                            for (int32_t e = waves[wi].e0; e < waves[wi].e1; ++e) {
                                const int32_t ce = tot_cnt[(size_t) e];
                                if (ce <= 0) continue;
                                if (!wave_cpu_is.empty() && wave_cpu_is[(size_t) e]) continue;
                                release_to(e);
                                // a full group first, before this expert's ring slot is taken: dispatch_group gives the issuer
                                // back every slot below str.k, and a slot not gathered yet must not be among them
                                if (ngx == kGroup || (ngx > 0 && grp_rows + ce > batch_cap)) {
                                    if (!dispatch_group()) return false;
                                }
                                const uint8_t* blob;
                                int stream_sl = -1;
                                if (str.k < kend && str.seq[str.k].e == e) {
                                    stream_sl = (int) (str.k % (size_t) ring_n);
                                    str.wait_issued(str.k + 1);
                                    blob = ring + (size_t) stream_sl * ring_stride;
                                    ++str.k;
                                    st.streamed++;
                                } else {
                                    const int32_t slot = m.resident[(size_t) il * E + e];
                                    if (slot < 0) return m.fail(err, "an expert is neither resident nor streamed");
                                    blob = m.slot_ptr(slot);
                                }
                                if (ce > batch_cap) {   // (on its own: any open group has just left)
                                    gg.blob[0] = blob;
                                    gg.n = 1;
                                    if (stream_sl >= 0) gslots[gn++] = stream_sl;
                                    flush_gather();
                                    gg = mmq::GatherGroup{};
                                    str.consumed.store(str.k, std::memory_order_release);
                                    cudaMemsetAsync(mb.grp_gu + gub, 0, kMmqTail, s);
                                    cudaMemsetAsync(mb.grp_d + db, 0, kMmqTail, s);
                                    for (int32_t s0 = 0; s0 < ce; s0 += (int32_t) batch_cap) {
                                        const int32_t sn = std::min<int32_t>((int32_t) batch_cap, ce - s0);
                                        const int32_t so = e_off[(size_t) e] + s0;
                                        if (!run_batch_slice(&e, 1, &so, &sn)) return false;
                                    }
                                    continue;
                                }
                                if (stream_sl >= 0) gslots[gn++] = stream_sl;
                                gg.blob[ngx] = blob;
                                gg.n = ngx + 1;
                                grp_e[ngx] = e;
                                seg_off[ngx] = e_off[(size_t) e];
                                seg_cnt[ngx] = ce;
                                ++ngx;
                                grp_rows += ce;
                            }
                            if (!dispatch_group()) return false;
                            release_to(waves[wi].e1);
                            str.consumed.store(str.k, std::memory_order_release);
                        }
                        if (time_gpu) {
                            cudaEventRecord(ssd_sh_ev[1], s);
                            m5_wave_ev_pend = true;
                            m5_wave_ev_k = K;
                        }
                        if (R_cpu_tot > 0) {
                            const bool ok = cpu_fut.get();
                            wave_hold.release();
                            if (!ok) return m.fail(err, "mistral5 batch CPU-share inputs failed to land");
                            // Fold CPU rows into vram_acc in slices of <= batch_cap using mb.dm + m5_wave_group_accum
                            for (int32_t c0 = 0; c0 < R_cpu_tot; c0 += (int32_t) batch_cap) {
                                const int32_t cn = std::min<int32_t>((int32_t) batch_cap, R_cpu_tot - c0);
                                if (str.h_grp_pend) {
                                    if (cudaEventSynchronize(ev) != cudaSuccess) return m.fail(err, "mistral5 batch CPU fold sync failed");
                                    str.h_grp_pend = false;
                                }
                                int32_t* agt_h = h_grp;
                                int32_t n_active = 0;
                                for (int32_t r = 0; r < cn; ++r) {
                                    const int32_t gt = cpu_row_gt[(size_t) (c0 + r)];
                                    if (batch_tok_seen[(size_t) gt] < 0) {
                                        batch_tok_seen[(size_t) gt] = n_active;
                                        agt_h[n_active++] = gt;
                                    }
                                }
                                int32_t* goff_h = agt_h + n_active;
                                int32_t* grow_h = goff_h + (n_active + 1);
                                float* gwt_h = reinterpret_cast<float*>(grow_h + cn);
                                std::fill(goff_h, goff_h + n_active + 1, 0);
                                for (int32_t r = 0; r < cn; ++r) ++goff_h[batch_tok_seen[(size_t) cpu_row_gt[(size_t) (c0 + r)]] + 1];
                                for (int32_t u = 0; u < n_active; ++u) goff_h[u + 1] += goff_h[u];
                                std::vector<int32_t> fill_u(goff_h, goff_h + n_active);
                                for (int32_t r = 0; r < cn; ++r) {
                                    const int32_t gt = cpu_row_gt[(size_t) (c0 + r)];
                                    const int32_t u = batch_tok_seen[(size_t) gt];
                                    const int32_t pos = fill_u[(size_t) u]++;
                                    grow_h[pos] = r;
                                    gwt_h[pos] = cpu_row_wt[(size_t) (c0 + r)];
                                }
                                for (int32_t u = 0; u < n_active; ++u) batch_tok_seen[(size_t) agt_h[u]] = -1;
                                const size_t words = (size_t) (n_active + (n_active + 1) + 2 * cn);
                                cudaMemcpyAsync(mb.grp, h_grp, words * sizeof(int32_t), cudaMemcpyHostToDevice, s);
                                cudaEventRecord(ev, s);
                                str.h_grp_pend = true;
                                cudaMemcpyAsync(mb.dm, h_cdm + (size_t) c0 * nx, (size_t) cn * nx * sizeof(float),
                                                cudaMemcpyHostToDevice, s);
                                const int32_t* d_agt = mb.grp;
                                const int32_t* d_goff = d_agt + n_active;
                                const int32_t* d_grow = d_goff + (n_active + 1);
                                const float* d_gwt = reinterpret_cast<const float*>(d_grow + cn);
                                m5_wave_group_accum(mb.dm, d_agt, d_goff, d_grow, d_gwt, vram_acc, n_active, (int) nx, s);
                            }
                            cudaEventRecord(sh_ev[1], s);
                            sh_cdm_pend = true;
                            st.ms_prefill_cpu += cpu_ms;
                        }
                        if (const int64_t kf = read_failed.exchange(0); kf > 0)
                            return m.fail(err, "an O_DIRECT read of layer " + std::to_string((kf - 1) / hp.n_expert) + " expert " +
                                                   std::to_string((kf - 1) % hp.n_expert) +
                                                   " failed twice: the prompt is not read with that expert missing");
                        if (!sync_check("MoE batch", (int) il, err)) return false;
                        st.ms_prefill_moe += ms_since(t_moe0);
                    }

                    // ---- Pass 3: FFN mix_in + shared + hy4_moe_out + mix_out + next route for all K chunks
                    if (stopped_il < 0) {
                        if (host && cudaStreamSynchronize(lm_cs[1]) != cudaSuccess)
                            return m.fail(err, "mistral5 batch Pass 1 host sync failed");
                        for (int c = 0; c < K; ++c) {
                            const int T = w[(size_t) c].T;
                            int set = c;
                            if (host) {
                                set = (int) (host_step++ % (size_t) NS);
                                lm_rows(set);
                                cudaStreamWaitEvent(lm_cs[0], lm_dn_ev[(size_t) set], 0);
                                rows_copy(c, set, true, lm_cs[0]);
                                cudaEventRecord(lm_up_ev[(size_t) set], lm_cs[0]);
                                cudaStreamWaitEvent(s, lm_up_ev[(size_t) set], 0);
                            } else {
                                lm_rows(c);
                            }
                            hb_il = (int) il;
                            hb_c = c;
                            for (int b0 = 0; b0 < T; b0 += SB) {
                                const int tn = std::min(SB, T - b0);
                                mix_in((int) il, tn, R + (size_t) b0 * hcn, cur + (size_t) b0 * n, coef + (size_t) b0 * 24, false);
                            }
                            if (!sync_check("FFN norm", (int) il, err) || !nan_check("FFN norm", (int) il, cur, (size_t) T * n, err))
                                return false;
                            for (int b0 = 0; hp.shexp && b0 < T; b0 += SB) {
                                const int tn = std::min(SB, T - b0);
                                swiglu_ffn((int) il, tn, l.sh_gate, l.sh_up, l.sh_down, hp.clamp_sh[(size_t) il],
                                           cur + (size_t) b0 * n, shared + (size_t) b0 * n);
                            }
                            cudaMemcpyAsync(hml, vram_acc + (size_t) tok_off[(size_t) c] * nx,
                                            (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToDevice, s);
                            hy4_moe_out((int) il, T, out);
                            if (!sync_check("MoE", (int) il, err) || !nan_check("MoE out", (int) il, out, (size_t) T * n, err))
                                return false;
                            mix_out((int) il, T, out, R, coef, false);
                            if (has_next_moe) {
                                img_pos0 = w[(size_t) c].pos0;
                                if (!route_m5_shortcut_chunk(*this, il + 1, c, K, T, next_half, m5_cnt[next_half],
                                                             m5_h_ids[next_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk,
                                                             &str, err))
                                    return false;
                            }
                            if (host) {
                                cudaEventRecord(lm_done_ev[(size_t) set], s);
                                cudaStreamWaitEvent(lm_cs[1], lm_done_ev[(size_t) set], 0);
                                rows_copy(c, set, false, lm_cs[1]);
                                cudaEventRecord(lm_dn_ev[(size_t) set], lm_cs[1]);
                            }
                            m.pl_add(1);
                        }
                    }
                } else if (!is_moe_l || waves.size() == 1) {
                    for (int c = 0; c < K; ++c) {
                        if (m.stop_asked()) {
                            stopped_il = il;
                            stopped_c = c;
                            break;
                        }
                        int set = c;
                        if (host) {
                            set = (int) (host_step++ % (size_t) NS);
                            lm_rows(set);
                            if (il == lb) {
                                cudaStreamWaitEvent(s, lm_dn_ev[(size_t) set], 0);
                                if (!embed(c)) return m.fail(err, "token out of range");
                            } else {
                                cudaStreamWaitEvent(lm_cs[0], lm_dn_ev[(size_t) set], 0);
                                rows_copy(c, set, true, lm_cs[0]);
                                cudaEventRecord(lm_up_ev[(size_t) set], lm_cs[0]);
                                cudaStreamWaitEvent(s, lm_up_ev[(size_t) set], 0);
                            }
                        } else {
                            lm_rows(c);
                        }
                        if (is_moe_l) {
                            str.k = waves[0].s0;
                            str.wave_end = waves[0].s1;
                            str.hold = c + 1 < K;
                            str.wave_first_chunk = (c == 0);
                            str.wave_e0 = 0;
                            str.wave_e1 = E;
                            str.wave_have_hxl = false;
                            str.wave_skip_shared = false;
                            str.wave_save_dm = false;
                            str.wave_merge_dm = false;
                            const size_t slc = ((size_t) cur_half * (size_t) K + (size_t) c) * (size_t) lw_cap * (size_t) kk;
                            str.pre_ids = lw_ids + slc;
                            str.pre_wts = lw_wts + slc;
                            str.pre_h_ids = m5_h_ids[cur_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk;
                        }
                        hb_il = (int) il;
                        hb_c = c;
                        const bool lay_ok = prompt_layer((int) il, w[(size_t) c].T, w[(size_t) c].pos0, str, err, 0);
                        str.pre_ids = nullptr;
                        str.pre_wts = nullptr;
                        str.pre_h_ids = nullptr;
                        if (!lay_ok) return false;
                        if (ends[(size_t) c]) run_snap_layer(il, *ends[(size_t) c]);
                        if (has_next_moe) {
                            img_pos0 = w[(size_t) c].pos0;
                            if (!route_m5_shortcut_chunk(*this, il + 1, c, K, w[(size_t) c].T, next_half, m5_cnt[next_half],
                                                         m5_h_ids[next_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk,
                                                         &str, err))
                                return false;
                        }
                        if (host) {
                            cudaEventRecord(lm_done_ev[(size_t) set], s);
                            cudaStreamWaitEvent(lm_cs[1], lm_done_ev[(size_t) set], 0);
                            rows_copy(c, set, false, lm_cs[1]);
                            cudaEventRecord(lm_dn_ev[(size_t) set], lm_cs[1]);
                        }
                        m.pl_add(1);
                    }
                } else {
                    // Multi-wave MoE (routed non-resident experts > ring_n):
                    // Default: exact bit-identical merge via host dm staging; keep hxl in VRAM (or in-place for K==1) to avoid PCIe bounce.
                    // Opt-in STRATA_M5_WAVE_GPU_ACCUM=1: accumulate weighted [K, TM, nx] sums (10x smaller; in VRAM when room allows).
                    const bool use_gpu_accum = m5_wave_gpu_accum_on() && (bool) L[(size_t) il].r_down;
                    const size_t hxl_tot = (size_t) K * (size_t) TM * nx;
                    const size_t dm_tot = use_gpu_accum ? hxl_tot : ((size_t) K * (size_t) TM * (size_t) kk * nx);
                    if ((K > 1 && !vram_hxl_tried) || (use_gpu_accum && !vram_acc_tried)) {
                        size_t free_b = 0, tot_b = 0;
                        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                            const size_t head_b = 256ull << 20;
                            if (K > 1 && !vram_hxl_tried) {
                                vram_hxl_tried = true;
                                if (free_b > hxl_tot * sizeof(float) + head_b) {
                                    if (cudaMalloc(&vram_hxl, hxl_tot * sizeof(float)) == cudaSuccess)
                                        free_b -= hxl_tot * sizeof(float);
                                    else { cudaGetLastError(); vram_hxl = nullptr; }
                                }
                            }
                            if (use_gpu_accum && !vram_acc_tried) {
                                vram_acc_tried = true;
                                if (free_b > hxl_tot * sizeof(float) + head_b) {
                                    if (cudaMalloc(&vram_acc, hxl_tot * sizeof(float)) != cudaSuccess) {
                                        cudaGetLastError();
                                        vram_acc = nullptr;
                                    }
                                }
                            }
                        } else {
                            vram_hxl_tried = true;
                            vram_acc_tried = true;
                        }
                    }
                    const size_t need_hxl_h = (K > 1 && !vram_hxl) ? hxl_tot : 0;
                    const size_t need_dm_h = (use_gpu_accum && vram_acc) ? 0 : dm_tot;
                    if ((need_hxl_h > 0 || need_dm_h > 0) && !lm_wave_ensure(need_hxl_h, need_dm_h, err))
                        return false;
                    if (host && cudaStreamSynchronize(lm_cs[1]) != cudaSuccess)
                        return m.fail(err, "mistral5 wave host sync failed");
                    std::vector<int32_t> chunk_dm_prev((size_t) K, 0);
                    for (size_t wi = 0; wi < waves.size() && stopped_il < 0; ++wi) {
                        const bool first_w = wi == 0;
                        const bool last_w = wi + 1 == waves.size();
                        for (int c = 0; c < K; ++c) {
                            if (first_w && m.stop_asked()) {
                                stopped_il = il;
                                stopped_c = c;
                                break;
                            }
                            const int T = w[(size_t) c].T;
                            if (host) {
                                lm_rows(0);
                                if (first_w) {
                                    if (il == lb) {
                                        if (!embed(c)) return m.fail(err, "token out of range");
                                    } else {
                                        rows_copy(c, 0, true, s);
                                    }
                                } else if (last_w) {
                                    rows_copy(c, 0, true, s);
                                }
                            } else {
                                lm_rows(c);
                            }
                            const size_t c_hxl_off = (size_t) c * (size_t) TM * nx;
                            float* ch_hxl = lm_hxl_h ? (lm_hxl_h + c_hxl_off) : nullptr;
                            float* ch_dm = (!use_gpu_accum && lm_dm_h) ? (lm_dm_h + (size_t) c * (size_t) TM * (size_t) kk * nx) : nullptr;
                            if (first_w) {
                                if (!prompt_layer((int) il, T, w[(size_t) c].pos0, str, err, 1)) return false;
                                if (ends[(size_t) c]) run_snap_layer(il, *ends[(size_t) c]);
                                if (host) rows_copy(c, 0, false, s);
                                hy4_moe_in((int) il, T, m5_sc_x);
                                if (K > 1) {
                                    if (vram_hxl)
                                        cudaMemcpyAsync(vram_hxl + c_hxl_off, hxl, (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToDevice, s);
                                    else
                                        cudaMemcpyAsync(ch_hxl, hxl, (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToHost, s);
                                }
                            } else if (K > 1) {
                                if (vram_hxl)
                                    cudaMemcpyAsync(hxl, vram_hxl + c_hxl_off, (size_t) T * nx * sizeof(float), cudaMemcpyDeviceToDevice, s);
                                else
                                    cudaMemcpyAsync(hxl, ch_hxl, (size_t) T * nx * sizeof(float), cudaMemcpyHostToDevice, s);
                            }
                            str.k = waves[wi].s0;
                            str.wave_end = waves[wi].s1;
                            str.hold = c + 1 < K;
                            str.wave_first_chunk = (c == 0);
                            str.wave_e0 = waves[wi].e0;
                            str.wave_e1 = waves[wi].e1;
                            str.wave_have_hxl = true;
                            str.wave_skip_shared = !last_w;
                            str.wave_save_dm = !last_w;
                            str.wave_merge_dm = last_w;
                            str.wave_gpu_accum = use_gpu_accum;
                            str.wave_first = first_w;
                            str.wave_dm_h = ch_dm;
                            str.wave_acc_d = (use_gpu_accum && vram_acc) ? (vram_acc + c_hxl_off) : nullptr;
                            str.wave_acc_h = (use_gpu_accum && !vram_acc && lm_dm_h) ? (lm_dm_h + c_hxl_off) : nullptr;
                            str.wave_dm_prev = chunk_dm_prev[(size_t) c];
                            str.wave_dm_saved = 0;
                            const size_t slc = ((size_t) cur_half * (size_t) K + (size_t) c) * (size_t) lw_cap * (size_t) kk;
                            str.pre_ids = lw_ids + slc;
                            str.pre_wts = lw_wts + slc;
                            str.pre_h_ids = m5_h_ids[cur_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk;
                            hb_il = (int) il;
                            hb_c = c;
                            bool step_ok = false;
                            if (!last_w) {
                                step_ok = moe_prompt((int) il, T, str, err);
                                chunk_dm_prev[(size_t) c] += str.wave_dm_saved;
                            } else {
                                step_ok = prompt_layer((int) il, T, w[(size_t) c].pos0, str, err, 2);
                            }
                            str.pre_ids = nullptr;
                            str.pre_wts = nullptr;
                            str.pre_h_ids = nullptr;
                            str.wave_have_hxl = false;
                            str.wave_skip_shared = false;
                            str.wave_save_dm = false;
                            str.wave_merge_dm = false;
                            str.wave_gpu_accum = false;
                            str.wave_first = false;
                            str.wave_acc_d = nullptr;
                            str.wave_acc_h = nullptr;
                            if (!step_ok) return false;
                            if (last_w) {
                                if (has_next_moe) {
                                    img_pos0 = w[(size_t) c].pos0;
                                    if (!route_m5_shortcut_chunk(*this, il + 1, c, K, T, next_half, m5_cnt[next_half],
                                                                 m5_h_ids[next_half].data() + (size_t) c * (size_t) lw_cap * (size_t) kk,
                                                                 &str, err))
                                        return false;
                                }
                                if (host) rows_copy(c, 0, false, s);
                                m.pl_add(1);
                            }
                        }
                    }
                    if (host && stopped_il < 0) {
                        for (int si = 0; si < NS; ++si) cudaEventRecord(lm_dn_ev[(size_t) si], s);
                    }
                }
                if (has_next_moe && stopped_il < 0) cur_half = next_half;
                if (lm_release && stopped_il < 0 && hp.is_moe(il)) {
                    cudaEventRecord(rel_ev[(size_t) (il - lb)], s);
                    rel_q.push_back(il);
                }
            }
            if (str.h_grp_pend) {   // the last group's table has landed before another window writes h_grp
                cudaEventSynchronize(ev);
                str.h_grp_pend = false;
            }
            if (lm_release) release_done(true);
            if (host && cudaStreamSynchronize(lm_cs[1]) != cudaSuccess) return m.fail(err, "a host window's rows back");
            if (stopped_il >= 0) {
                str.wave_done.store(true, std::memory_order_release);
                stop_issuer(str);
                chunk_stopped = true;
                if (stopped_il > lb || stopped_c > 0) run_pos = -1;
                fprintf(stderr, "strata-x: a stop before layer %lld of the layer-major window's chunk %d at %lld (GPU %d)%s\n",
                        (long long) stopped_il, stopped_c, (long long) w[(size_t) stopped_c].pos0, dev,
                        run_pos < 0 ? ": its running state goes back" : "");
            } else {
                str.wave_done.store(true, std::memory_order_release);
                const size_t total_p = str.wave_pushed.load(std::memory_order_acquire);
                while (str.issuer.joinable() && str.issued.load(std::memory_order_acquire) < total_p) std::this_thread::yield();
                stop_issuer(str);
            }
        } else {
        if (m.eg) {
            // (§63: every chunk's; step 2: each chunk's in its lent block, egc - the next window's then fetched as it starts,
            // its blocks the same)
            if (egc.empty() && !eg_lm_grow(K, (host ? K : (int) lmw.size()) * pr.rows, err)) return false;
            if (!egc.empty() && (int) egc.size() < lmh_off + K) return m.fail(err, "a host window's engram rows: fewer blocks than chunks");
            int Tw = 0;
            for (const LmChunk& c : w) Tw += c.T;
            if (!egc.empty() && lmh_wk > 0) {   // (two sets: the window's own, fetched ahead into it while the window before ran)
                eg_b = lmh_off / lmh_wk;
                if (!(eg_lm_pos[eg_b] == w[0].pos0 && eg_lm_T[eg_b] == Tw)) eg_lm_fetch(eg_b, w);
            } else {
                for (int bb = 0; bb < 2 && eg_b < 0; ++bb)
                    if (eg_lm_pos[bb] == w[0].pos0 && eg_lm_T[bb] == Tw) eg_b = bb;
                if (eg_b < 0) {
                    eg_b = eg_lm_pos[0] < 0 ? 0 : eg_lm_pos[1] < 0 ? 1 : 0;
                    eg_lm_fetch(eg_b, w);
                }
            }
            if (!lm_next.empty() && (egc.empty() || lmh_wk > 0)) eg_lm_fetch(1 - eg_b, lm_next);
        }
        eg_next_T = 0;   // (no fetch of prompt_layer's own: the window's are under way)
        // moex (DSV41_PLAN §59 P7), STRATA_DSV41_LM_SPLIT=1: each layer's attention halves of the window's chunks, then their
        // FFN halves - the next layer's records copy into the ring behind the K attention halves, not behind one; a stop only
        // at a layer's start (every chunk through the layer before).  The same kernels on the same rows: exact
        static const bool lm_split_env =
            (ssd_policy::ssd_env("LM_SPLIT") && ssd_policy::ssd_env("LM_SPLIT")[0] == '1') ||
            (std::getenv("STRATA_X_LM_SPLIT") && std::getenv("STRATA_X_LM_SPLIT")[0] == '1');
        const bool lm_split = lm_split_env && !host;   // (§63: a host window runs each layer whole - its rows go up once a layer)
        // 3. the stream: every non-resident expert of the stage's MoE layers, layer by layer in id order, ungated (the window
        //    routes nearly every expert, and the issuer reads the next layer while this one's chunks run) - or gated (below)
        str.start.assign((size_t) m.n_load + 1, 0);
        for (int64_t il = lb; il < le; ++il) {
            if (!hp.is_moe(il)) continue;
            str.start[(size_t) il] = str.seq.size();
            for (int32_t e = 0; e < E; ++e)
                if (m.resident[(size_t) il * E + e] < 0) str.seq.push_back({(int32_t) il, e});
            str.start[(size_t) il + 1] = str.seq.size();
            if (str.start[(size_t) il + 1] - str.start[(size_t) il] > (size_t) ring_n)
                return m.fail(err, "a layer-major window: layer " + std::to_string(il) + " streams more experts than the ring holds");
        }
        // moex, opt-in STRATA_DSV41_WINDOW_GATE=1: the stream gated - each MoE layer's routing, every chunk's, at the start
        // of its FFN pass (route_window), and the issuer reads only the experts some chunk routes.  Ungated the window reads
        // every non-resident expert of its layers, whose drive tail goes mostly unrouted under the prompt bias (the cached
        // ones' scores are not biased).  The split's FFN pass only (a chunk's routing needs its attention half),
        // DeepSeek-V4.1 on the SSD tier, text.  The drive no longer reads a layer ahead of its routing: a layer's reads wait
        // for its attention pass (without the prompt bias the window routes most of its experts: little is saved)
        bool wgate = false;
        if (window_gate()) {
            static const char* const whys[] = {"DeepSeek-V4.1 on the SSD tier", "STRATA_DSV41_LM_SPLIT=1",
                                               "a window whose rows stay on the GPU (not STRATA_DSV41_LM_HOST's)",
                                               "a text window streaming its experts", "a run without the probe recorder",
                                               "its buffers, which could not be had on this GPU"};
            const int why = !(hp.v41 || hp.arch == Arch::inkling2 || hp.arch == Arch::bailingmoe3) || !m.rio ? 0 : !lm_split_env ? 1 : host ? 2
                          : cpu_moe || share || image_batch || img_mix ? 3
                          : m.rec ? 4 : lw_off ? 5 : -1;   // (the recorder: the pass's FFN mixer would record its probes twice)
            wgate = why < 0;
            if (wgate && !lw_grow(K, TM, err)) {
                cudaGetLastError();   // (the failed allocation's error is no window's)
                fprintf(stderr, "strata-x: the window gate's buffers (GPU %d): %s - this stage's windows stream ungated from here on\n",
                        dev, err.c_str());
                err.clear();
                lw_off = true;   // (not tried again for every window: each try syncs the GPU)
                wgate = false;
            }
            static std::atomic<bool> said_on{false}, said_off[6] = {};
            if (wgate && !said_on.exchange(true))
                fprintf(stderr, "strata-x: the window gate (STRATA_DSV41_WINDOW_GATE): a layer-major window's stream is gated - each "
                                "layer's routing, every chunk's, before its FFN halves, and only the experts some chunk routes read\n");
            if (why >= 0 && why < 5 && !said_off[why].exchange(true))
                fprintf(stderr, "strata-x: the window gate (STRATA_DSV41_WINDOW_GATE) needs %s - a window's stream is not gated\n", whys[why]);
        }
        if (wgate) {
            str.gate = true;
            str.lm_gate = true;
            str.routed.assign((size_t) m.n_load * E, 0);
            if (lm_route_ahead_on() && K >= 2) {
                str.lm_route_ahead = true;
                str.routed_inc = std::make_unique<std::atomic<uint8_t>[]>((size_t) m.n_load * (size_t) E);
                str.routed_cnt = std::make_unique<std::atomic<uint32_t>[]>((size_t) m.n_load * (size_t) E);
                str.routed_rows = std::make_unique<std::atomic<uint32_t>[]>((size_t) m.n_load);
                for (size_t zi = 0; zi < (size_t) m.n_load * (size_t) E; ++zi) {
                    str.routed_inc[zi].store(0, std::memory_order_relaxed);
                    str.routed_cnt[zi].store(0, std::memory_order_relaxed);
                }
                for (size_t zi = 0; zi < (size_t) m.n_load; ++zi) str.routed_rows[zi].store(0, std::memory_order_relaxed);
                if (lm_cpu_share_on() && prompt_cpu_share_cfg() > 0)
                    str.ring_ahead = std::make_unique<std::atomic<uint8_t>[]>((size_t) m.n_load * (size_t) E);   // (zeroed)
                log_lm_route_ahead_once();
            }
        }
        if (ssd_policy::ssd_env_flag("KEEP_DONE_LM", false))   // (opt-in STRATA_SSD_KEEP_DONE_LM=1, single-window layer-major;
            str.one_piece = one_piece;                            // without it false, as before)
        str.no_evict = stream_pic_no_evict(*this, [&](auto&& fn) {
            for (const LmChunk& c : w) fn(c.pos0, c.T);
        });
        // Declared before Join so stop_issuer(str) runs first, then any remaining DEEP_RING dpin slots in [lb, le) release.
        static const bool deep_ring_dpin = ssd_policy::ssd_env_flag("DEEP_RING", false);
        struct DpinEnd {
            Stage& g;
            ~DpinEnd() {
                if (deep_ring_dpin && g.lm_release) {
                    cudaStreamSynchronize(g.cs);
                    g.m.prompt_keep_release_dpin(g.lb, g.le);
                }
            }
        } dpin_end{*this};
        struct Join {
            Stream& s;
            ~Join() { stop_issuer(s); }
        } join{str};
        hb_total = str.seq.size();
        hb_issued = 0;
        start_issuer(*this, str);
        // (the gate) the routing of layer il, every chunk's - its FFN mixer as the chunk's FFN half runs it, the router, the top-k
        // with the prompt's table - into the chunk's slice of lw_ids / lw_wts; then the union published, which the issuer
        // waits for.  V4.1's FFN mixer reads the chunk's carried pre-mix and leaves this half's in its place: it is put back
        // after, so the FFN half reads what it reads without the pass.  (It repeats prompt_layer's FFN-half front and moe_prompt's
        // routing: keep the three alike.)
        const int kk = (int) hp.n_used;
        // the routing pass's FFN mixer rows, kept for the FFN pass, which then copies them where it would run the same mixer again
        // (the same bits).  In the GPU's free memory, if it has the room (lm_mix_ensure): else the mixer runs twice
        const size_t mix_cur_stride = (size_t) TM * (size_t) n;
        const size_t mix_24_stride = (size_t) TM * 24;
        float *lm_mix_cur = nullptr, *lm_mix_coef = nullptr, *lm_mix_cpre = nullptr;
        if (wgate && !m.sync_check &&
            lm_mix_ensure((size_t) K * (mix_cur_stride + mix_24_stride * (hp.v41 ? 2 : 1)) * sizeof(float))) {
            lm_mix_cur = lm_mix;
            lm_mix_coef = lm_mix_cur + (size_t) K * mix_cur_stride;
            if (hp.v41) lm_mix_cpre = lm_mix_coef + (size_t) K * mix_24_stride;
        }
        auto mix_ptrs_for = [&](int c, float*& dc, float*& dco, float*& dcp) {
            if (lm_mix_cur) {
                dc = lm_mix_cur + (size_t) c * mix_cur_stride;
                dco = lm_mix_coef + (size_t) c * mix_24_stride;
                dcp = lm_mix_cpre ? (lm_mix_cpre + (size_t) c * mix_24_stride) : nullptr;
            } else {
                dc = dco = dcp = nullptr;
            }
        };
        const int lm_cpu_sh_cfg = lm_cpu_share_on() ? prompt_cpu_share_cfg() : 0;
        static const bool lm_p_lru = [] {
            const char* e = ssd_policy::ssd_env("PROMPT_LRU");
            return e && e[0] == '1';
        }();
        static const double lm_fixed_frac = [] {
            const char* e = ssd_policy::ssd_env("PROMPT_CPU_FRAC");
            return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
        }();
        // Opt-in STRATA_SSD_LM_CPU_SHARE=1, with PROMPT_CPU_SHARE: that share in a gated layer-major window too - its lightest
        // experts that are in RAM, not in VRAM and not copied to the ring yet go to the CPU pool before the layer's stream is
        // published.  The CPU's kernels round differently from the GPU's, and which experts go follows the measured rates
        auto pick_lm_cpu_share = [&](int64_t il, std::vector<int32_t>& layer_cnt,
                                     std::vector<Stream::WaveCpuItem>& out_items,
                                     std::vector<uint8_t>& out_is,
                                     std::vector<int>& out_held) {
            if (!(wgate && lm_cpu_sh_cfg > 0 && m.rio && m.pool && !m.imx && TM <= 8192 && lw_h_ids != nullptr)) return;
            const kc::NativeFmt& f = L[(size_t) il].fmt;
            const int32_t max_cnt = lm_cpu_sh_cfg > 1 ? lm_cpu_sh_cfg : 64;
            std::vector<int32_t> ccnt((size_t) K * (size_t) E, 0);
            for (int c = 0; c < K; ++c) {
                const int32_t* hi = lw_h_ids + (size_t) c * (size_t) lw_cap * (size_t) kk;
                const int Rc = w[(size_t) c].T * kk;
                int32_t* cc = ccnt.data() + (size_t) c * (size_t) E;
                for (int i = 0; i < Rc; ++i) {
                    const int e = hi[i];
                    if (e >= 0 && e < E) ++cc[e];
                }
            }
            struct LmCand {
                double tot_units;
                int32_t tot_cnt, e;
                const uint8_t *g, *u, *d;
                int rio_slot;
                bool from_lend;
            };
            std::vector<LmCand> cands;
            std::vector<int32_t> rio_check;
            int n_nonvram = 0, n_ssd = 0;
            auto add_cand = [&](int32_t e, const uint8_t* g, const uint8_t* u, const uint8_t* d,
                                int rio_slot, bool from_lend) {
                int32_t max_c = 0;
                double tu = 0.0;
                for (int c = 0; c < K; ++c) {
                    const int32_t cv = ccnt[(size_t) c * (size_t) E + (size_t) e];
                    if (cv > 0) {
                        if (cv > max_c) max_c = cv;
                        tu += ssd_share_units(cv);
                    }
                }
                if (max_c > 0 && max_c <= max_cnt)
                    cands.push_back({tu, layer_cnt[(size_t) e], e, g, u, d, rio_slot, from_lend});
            };
            for (int32_t e = 0; e < E; ++e) {
                if (layer_cnt[(size_t) e] <= 0) continue;
                if (m.n_slots && m.resident[(size_t) il * (size_t) E + (size_t) e] >= 0) continue;
                if (str.ring_ahead && str.ring_ahead[(size_t) il * (size_t) E + (size_t) e].load(std::memory_order_acquire))
                    continue;   // LM_ROUTE_AHEAD has copied it to the ring: the GPU's, or that copy was for nothing
                ++n_nonvram;
                const int64_t key = il * (int64_t) E + e;
                const Engine::Impl::Src sr = m.src(key);
                if (sr.pinned) {
                    const bool one = sr.u == sr.g + f.up_off && sr.d == sr.g + f.down_off;
                    add_cand(e, sr.g, one ? nullptr : sr.u, one ? nullptr : sr.d, -1, false);
                } else if (const uint8_t* lp = m.lend_buf_ptr(key); lp) {
                    add_cand(e, lp, nullptr, nullptr, -1, true);
                } else if (m.on_ssd(key)) {
                    rio_check.push_back(e);
                }
            }
            std::lock_guard<std::mutex> lk(m.rio->mu);
            for (const int32_t e : rio_check) {
                const int64_t key = il * (int64_t) E + e;
                auto it = m.rio->where.find(key);
                if (it == m.rio->where.end()) {
                    ++n_ssd;
                    continue;
                }
                const int si = it->second;
                const auto& slc = m.rio->cs[(size_t) si];
                if ((slc.h && (!slc.h->done.load(std::memory_order_acquire) || slc.h->error.load())) ||
                    (slc.eblock >= 0 && m.rio->elastic_parked[(size_t) slc.eblock])) {
                    ++n_ssd;
                    continue;
                }
                add_cand(e, slc.p, nullptr, nullptr, si, false);
            }
            std::sort(cands.begin(), cands.end(), [](const LmCand& a, const LmCand& b) {
                if (a.tot_units != b.tot_units) return a.tot_units < b.tot_units;
                return a.tot_cnt != b.tot_cnt ? a.tot_cnt < b.tot_cnt : a.e < b.e;
            });
            const double bytes = (double) f.bytes;
            const double link = ssd_share_link > 0.0 ? ssd_share_link : 8.0e6;
            const double rate0 = m.share_cpu_rate.load(std::memory_order_relaxed);
            const double eff_cpu = (rate0 > 0.0 ? rate0 : 50.0e6) / (m.stages.size() > 1 ? 2.0 : 1.0);
            const double ssd0 = m.share_ssd_rate.load(std::memory_order_relaxed);
            const double ssd_rate = ssd0 > 0.0 ? ssd0 : 2.5e6;
            const double g_step = bytes / link;
            const double g_ssd = (double) n_ssd * bytes / ssd_rate;
            const double gpu_chunk_ms = std::max(4.0, (double) TM * (double) kk * 0.002);
            std::vector<size_t> picked;
            if (lm_fixed_frac >= 0.0) {
                const size_t n_take = std::min(cands.size(), (size_t) std::llround(lm_fixed_frac * (double) cands.size()));
                picked.reserve(n_take);
                for (size_t i = 0; i < n_take; ++i) picked.push_back(i);
            } else if (!cands.empty()) {
                std::vector<double> ch_cpu((size_t) K, 0.0);
                int rem_gpu = n_nonvram;
                const double ch_bud = 0.70 * gpu_chunk_ms;
                for (size_t i = 0; i < cands.size(); ++i) {
                    const LmCand& cd = cands[i];
                    const double c0_stream = 0.65 * std::max((double) rem_gpu * g_step, g_ssd);
                    const double bud0 = std::max(ch_bud, c0_stream);
                    bool fits = true;
                    for (int c = 0; c < K; ++c) {
                        const int32_t cv = ccnt[(size_t) c * (size_t) E + (size_t) cd.e];
                        if (cv <= 0) continue;
                        const double add_ms = ssd_share_units(cv) * bytes / eff_cpu;
                        const double lim = (c == 0) ? bud0 : ch_bud;
                        if (ch_cpu[(size_t) c] + add_ms > lim) {
                            fits = false;
                            break;
                        }
                    }
                    if (!fits) continue;
                    for (int c = 0; c < K; ++c) {
                        const int32_t cv = ccnt[(size_t) c * (size_t) E + (size_t) cd.e];
                        if (cv > 0) ch_cpu[(size_t) c] += ssd_share_units(cv) * bytes / eff_cpu;
                    }
                    picked.push_back(i);
                    --rem_gpu;
                }
            }
            if (!picked.empty()) {
                out_is.assign((size_t) E, 0);
                out_items.reserve(picked.size());
                for (const size_t pi : picked) {
                    const LmCand& cd = cands[pi];
                    if (uint8_t was = 0; str.ring_ahead && !str.ring_ahead[(size_t) il * (size_t) E + (size_t) cd.e]
                                                                .compare_exchange_strong(was, 2, std::memory_order_acq_rel))
                        continue;   // (LM_ROUTE_AHEAD has begun its copy since the look above)
                    const int64_t key = il * (int64_t) E + cd.e;
                    if (cd.rio_slot >= 0) {
                        ++m.rio->hold[(size_t) cd.rio_slot];
                        out_held.push_back(cd.rio_slot);
                        if (lm_p_lru) {
                            m.rio->cs[(size_t) cd.rio_slot].tick = ++m.rio->clock;
                            if (cd.tot_cnt >= 4 || (m.strong_prob_pct() > 0 && m.rio->cs[(size_t) cd.rio_slot].strong_tick == 0))
                                m.rio->cs[(size_t) cd.rio_slot].strong_tick = ++m.rio->strong_clock;
                        }
                        m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
                        m.ctr('q', key);
                    } else if (cd.from_lend) {
                        m.rio->rec_cached.fetch_add(1, std::memory_order_relaxed);
                        m.ctr('L', key);
                    }
                    out_is[(size_t) cd.e] = 1;
                    out_items.push_back({cd.e, cd.g, cd.u, cd.d});
                    layer_cnt[(size_t) cd.e] = 0;   // issuer skips CPU-offloaded experts
                }
                std::sort(out_items.begin(), out_items.end(),
                          [](const Stream::WaveCpuItem& a, const Stream::WaveCpuItem& b) { return a.e < b.e; });
            }
        };
        // 4. the running state's copies: the window's start (when no copy holds it yet: a call's first window) and each
        //    chunk end, put together as each layer finishes that chunk
        if (!run_snap_at(w[0].pos0)) run_snap_take(w[0].pos0);
        for (int c = 0; c < K; ++c) ends[(size_t) c] = run_snap_new(w[(size_t) c].pos0 + w[(size_t) c].T);
        // 5. layer by layer, chunk by chunk; a stop is looked for before each (layer, chunk)
        // (moex, §37: the call's last window, its tails read ahead - each layer's kept cache slots go once its chunks' MoE has
        // run, which waited for every copy from them)
        if (lm_release && rel_ev.empty()) {
            rel_ev.assign((size_t) (le - lb), nullptr);
            for (auto& ev : rel_ev) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        }
        std::deque<int64_t> rel_q;
        auto release_done = [&](bool wait) {
            while (!rel_q.empty()) {
                cudaEvent_t ev = rel_ev[(size_t) (rel_q.front() - lb)];
                if (wait) cudaEventSynchronize(ev);
                else if (cudaEventQuery(ev) != cudaSuccess) {
                    cudaGetLastError();
                    break;
                }
                m.prompt_keep_release(rel_q.front(), lm_release_dpin_only);
                rel_q.pop_front();
            }
        };
        for (int64_t il = lb; il < le && stopped_il < 0; ++il) {
            if (lm_release) release_done(false);
            const bool inc_win = wgate && str.lm_route_ahead && hp.is_moe(il) && !m.last_ring_only(il);
            const bool inc_async = inc_win && lw_h_ids != nullptr && s2 != nullptr && fork_ev != nullptr &&
                                   lw_ev[0] != nullptr && lw_ev[1] != nullptr && !m.sync_check && !lead_trace_env_on();
            std::vector<int32_t> inc_cnt;
            int inc_rows = 0;
            if (inc_win) inc_cnt.assign((size_t) E, 0);
            std::vector<Stream::WaveCpuItem> lm_cpu_items;
            std::vector<uint8_t> lm_cpu_is;
            std::vector<int> lm_held_slots;
            struct LmHoldGuard {
                Engine::Impl& m;
                std::vector<int>& slots;
                Stream& str;
                void release() {
                    str.wave_cpu = nullptr;
                    str.wave_cpu_is = nullptr;
                    if (slots.empty() || !m.rio) return;
                    std::lock_guard<std::mutex> lk(m.rio->mu);
                    for (const int si : slots)
                        if (m.rio->hold[(size_t) si] > 0) --m.rio->hold[(size_t) si];
                    slots.clear();
                }
                ~LmHoldGuard() { release(); }
            } lm_hold{m, lm_held_slots, str};
            auto route_window = [&](int64_t il_r) -> bool {
                return route_gated_group(
                    *this, il_r, K, str, "a gated window's routing readback failed",
                    [&](int c) {
                        lm_rows(c);
                        img_pos0 = w[(size_t) c].pos0;
                        return w[(size_t) c].T;
                    },
                    mix_ptrs_for,
                    [&](std::vector<int32_t>& lcnt) {
                        pick_lm_cpu_share(il_r, lcnt, lm_cpu_items, lm_cpu_is, lm_held_slots);
                        if (!lm_cpu_items.empty()) {
                            str.wave_cpu = &lm_cpu_items;
                            str.wave_cpu_is = lm_cpu_is.data();
                        }
                    },
                    err);
            };
            for (int pass = 0; pass < (lm_split ? 2 : 1) && stopped_il < 0; ++pass) {
                int prev_c = -1, prev_slot = 0;
                bool any_inc_enq = false;
                auto flush_prev_win = [&](bool publish) -> bool {
                    if (prev_c < 0) return true;
                    const int pc = prev_c, psl = prev_slot;
                    prev_c = -1;
                    const auto tw = clk::now();
                    if (cudaEventSynchronize(lw_ev[psl]) != cudaSuccess)
                        return m.fail(err, "a gated window's routing readback failed");
                    str.h_grp_pend = false;
                    st.ms_prefill_wait += ms_since(tw);
                    if (!publish) return true;
                    const size_t pslice = (size_t) pc * (size_t) lw_cap * (size_t) kk;
                    return route_gated_publish_ids(*this, il, w[(size_t) pc].T, lw_h_ids + pslice, inc_cnt, &str, err);
                };
                for (int c = 0; c < K; ++c) {
                    if (pass == 0 && (!lm_split || c == 0) && m.stop_asked()) {
                        stopped_il = il;
                        stopped_c = c;
                        break;
                    }
                    int set = c;
                    if (host) {   // (§63) the chunk's rows into its set: its embedding at the window's first layer, else up from host memory
                        set = (int) (((il - lb) * K + c) % NS);
                        lm_rows(set);
                        if (il == lb) {
                            cudaStreamWaitEvent(s, lm_dn_ev[(size_t) set], 0);   // the set's last rows are back
                            if (!embed(c)) return m.fail(err, "token out of range");
                        } else {
                            cudaStreamWaitEvent(lm_cs[0], lm_dn_ev[(size_t) set], 0);
                            rows_copy(c, set, true, lm_cs[0]);
                            cudaEventRecord(lm_up_ev[(size_t) set], lm_cs[0]);
                            cudaStreamWaitEvent(s, lm_up_ev[(size_t) set], 0);
                        }
                    } else {
                        lm_rows(c);
                    }
                    if (m.eg) {
                        eg_pr_h = egc.empty() ? eg_lm_h[eg_b] : egc[(size_t) (lmh_off + c)];
                        eg_pr_d = egc.empty() ? eg_lm_d[eg_b] : egc_d[(size_t) (lmh_off + c)];
                        eg_pr_cap = egc.empty() ? eg_lm_cap : egc_cap;
                        eg_rbase = egc.empty() ? eg_off[(size_t) c] : 0;
                        if (m.eg_index(il) >= 0 && !eg_in[(size_t) c]) {   // its first engram layer: the chunk's rows are in first
                            const auto tw = clk::now();
                            const std::string e2 = m.eg_await(eg_lm_cf[eg_b][(size_t) c]);
                            m.us_eg_wait.fetch_add((int64_t) (ms_since(tw) * 1000.0), std::memory_order_relaxed);
                            if (!e2.empty()) return m.fail(err, e2);
                            eg_in[(size_t) c] = 1;
                        }
                        if (m.eg_index(il) >= 1 && !eg_in2[(size_t) c]) {   // moex (#147): a later engram layer's rows
                            const auto tw = clk::now();
                            const std::string e2 = m.eg_await(eg_lm_cf2[eg_b][(size_t) c]);
                            m.us_eg_wait.fetch_add((int64_t) (ms_since(tw) * 1000.0), std::memory_order_relaxed);
                            if (!e2.empty()) return m.fail(err, e2);
                            eg_in2[(size_t) c] = 1;
                        }
                    }
                    const int half = !lm_split ? 0 : pass == 0 ? 1 : 2;
                    if (half != 1 && hp.is_moe(il)) {
                        str.k = str.start[(size_t) il];
                        str.hold = c + 1 < K;
                    }
                    if (wgate && half == 2 && hp.is_moe(il)) {   // (the gate) the FFN pass: every chunk routed first, then each its own
                        if (c == 0 && !inc_win && !route_window(il)) return false;
                        lm_rows(c);   // (the pass moved the rows)
                        const size_t slice = (size_t) c * (size_t) lw_cap * (size_t) kk;
                        str.pre_ids = lw_ids + slice;
                        str.pre_wts = lw_wts + slice;
                        str.pre_h_ids = lw_h_ids ? (lw_h_ids + slice) : nullptr;
                        if (lm_mix_cur && !m.last_ring_only(il)) {
                            str.pre_cur = lm_mix_cur + (size_t) c * mix_cur_stride;
                            str.pre_coef = lm_mix_coef + (size_t) c * mix_24_stride;
                            str.pre_cpre_post = lm_mix_cpre ? (lm_mix_cpre + (size_t) c * mix_24_stride) : nullptr;
                        }
                    }
                    hb_il = (int) il;
                    hb_c = c;
                    if (m.ik_dsp) ikd.tap_slot = (last ? 0 : ikd.tap_out_base) + c;
                    const bool lay_ok = prompt_layer((int) il, w[(size_t) c].T, w[(size_t) c].pos0, str, err, half);
                    str.pre_ids = nullptr;
                    str.pre_wts = nullptr;
                    str.pre_h_ids = nullptr;
                    str.pre_cur = nullptr;
                    str.pre_coef = nullptr;
                    str.pre_cpre_post = nullptr;
                    if (!lay_ok) {
                        (void) flush_prev_win(false);
                        return false;
                    }
                    // the chunk end's copy of the layer's running state (its ring, its compressor's rows): the attention half
                    // writes it, so in the split it is taken after that half - before the next chunk's moves it on
                    if (half != 2 && ends[(size_t) c]) run_snap_layer(il, *ends[(size_t) c]);
                    if (half == 2 && hp.arch == Arch::inkling2 && ends[(size_t) c] && L[(size_t) il].ik_conv_fo) {
                        std::vector<std::pair<void*, size_t>> reg;
                        state_regions_layer(il, reg);
                        size_t off = state_layer_offset(il);
                        for (size_t ri = 0; ri + 1 < reg.size(); ++ri) off += reg[ri].second;
                        if (!reg.empty())
                            cudaMemcpyAsync(ends[(size_t) c]->d + off, reg.back().first, reg.back().second,
                                            cudaMemcpyDeviceToDevice, s);
                    }
                    if (inc_win && half == 1) {
                        const auto tr = clk::now();
                        img_pos0 = w[(size_t) c].pos0;
                        float *dc = nullptr, *dco = nullptr, *dcp = nullptr;
                        mix_ptrs_for(c, dc, dco, dcp);
                        if (inc_async) {
                            if (!flush_prev_win(true)) return false;
                            const int slot = c & 1;
                            const size_t slice = (size_t) c * (size_t) lw_cap * (size_t) kk;
                            if (!route_gated_enqueue(*this, il, c, w[(size_t) c].T, lw_h_ids + slice, true, lw_ev[slot],
                                                     any_inc_enq, dc, dco, dcp, err))
                                return false;
                            any_inc_enq = true;
                            prev_c = c;
                            prev_slot = slot;
                        } else {
                            if (!route_gated_chunk(*this, il, c, w[(size_t) c].T, inc_cnt, &str,
                                                   "a gated window's routing readback failed", err, dc, dco, dcp))
                                return false;
                        }
                        inc_rows += w[(size_t) c].T;
                        st.ms_prefill_moe += ms_since(tr);
                    }
                    if (host) {   // (§63) and back to host memory once its layer has run
                        cudaEventRecord(lm_done_ev[(size_t) set], s);
                        cudaStreamWaitEvent(lm_cs[1], lm_done_ev[(size_t) set], 0);
                        rows_copy(c, set, false, lm_cs[1]);
                        cudaEventRecord(lm_dn_ev[(size_t) set], lm_cs[1]);
                    }
                    if (half == 1) continue;
                    m.pl_add(1);
                }
                if (inc_async && pass == 0) {
                    if (!flush_prev_win(stopped_il < 0)) return false;
                    if (stopped_il < 0) strong_take();
                }
                if (inc_win && pass == 0 && stopped_il < 0) {
                    pick_lm_cpu_share(il, inc_cnt, lm_cpu_items, lm_cpu_is, lm_held_slots);
                    if (!lm_cpu_items.empty()) {
                        str.wave_cpu = &lm_cpu_items;
                        str.wave_cpu_is = lm_cpu_is.data();
                    }
                    gate_publish(str, il, inc_cnt, inc_rows);
                }
            }
            if (lm_release && stopped_il < 0 && hp.is_moe(il)) {
                cudaEventRecord(rel_ev[(size_t) (il - lb)], s);
                rel_q.push_back(il);
            }
        }
        if (str.h_grp_pend) {
            cudaEventSynchronize(ev);
            str.h_grp_pend = false;
        }
        if (lm_release) release_done(true);
        if (host && cudaStreamSynchronize(lm_cs[1]) != cudaSuccess) return m.fail(err, "a host window's rows back");   // (§63)
        if (stopped_il >= 0) {   // the rest of the window does not run: its stream stops (the reads in flight land first)
            stop_issuer(str);
            chunk_stopped = true;
            if (stopped_il > lb || stopped_c > 0) run_pos = -1;   // layers ran: the state is inside the window
            fprintf(stderr, "strata-x: a stop before layer %lld of the layer-major window's chunk %d at %lld (GPU %d)%s\n",
                    (long long) stopped_il, stopped_c, (long long) w[(size_t) stopped_c].pos0, dev,
                    run_pos < 0 ? ": its running state goes back" : "");
        } else {
            while (str.issuer.joinable() && str.issued.load(std::memory_order_acquire) < str.seq.size()) std::this_thread::yield();
            stop_issuer(str);
        }
        }
        // BailingMoE3 / Mistral 5 NextN MTP: populate positional KV/indexer cache rows for every chunk in the window.
        if ((hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5) && m.mtp_on && last && stopped_il < 0) {
            for (int c = 0; c < K; ++c) {
                if (w[(size_t) c].n_next <= 0 || !w[(size_t) c].next_toks) continue;
                if (host) {
                    lm_rows(0);
                    rows_copy(c, 0, true, s);
                } else {
                    lm_rows(c);
                }
                if (!prompt_nextn(w[(size_t) c].T, w[(size_t) c].n_next, w[(size_t) c].pos0, w[(size_t) c].next_toks, str, err))
                    return false;
            }
        }
        // Inkling 2 DSpark: inject every chunk's 8 taps (including post-output_norm h) in order and update any chunk snapshot
        if (m.ik_dsp && last && stopped_il < 0) {
            const size_t ik_off = state_layer_offset(le);
            for (int c = 0; c < K; ++c) {
                if (host) {
                    lm_rows(0);
                    rows_copy(c, 0, true, s);
                } else {
                    lm_rows(c);
                }
                inkling2_head_pre(w[(size_t) c].T);
                if (!ik_dspark_inject_prompt(w[(size_t) c].T, w[(size_t) c].pos0, ikd.tap_in_base + c, c, err)) return false;
                if (ends[(size_t) c]) {
                    size_t off = ik_off;
                    for (const auto& b : m.ik_dsp->b) {
                        if (!b.is_swa) continue;
                        const size_t bytes = (size_t) m.ik_dsp->ring * (size_t) m.ik_dsp->nkv * (size_t) m.ik_dsp->hd * 2;
                        cudaMemcpyAsync(ends[(size_t) c]->d + off, b.kc, bytes, cudaMemcpyDeviceToDevice, s);
                        off += bytes;
                        cudaMemcpyAsync(ends[(size_t) c]->d + off, b.vc, bytes, cudaMemcpyDeviceToDevice, s);
                        off += bytes;
                    }
                    if (ikd.f_rnn) {
                        const size_t fb = (size_t) hp.n_embd * sizeof(float);
                        cudaMemcpyAsync(ends[(size_t) c]->d + off, ikd.f_rnn, fb, cudaMemcpyDeviceToDevice, s);
                    }
                }
            }
        }
        // ERNIE-5.5's and DeepSeek-V4.1's DSpark drafter: the window's last rows into its ring (the captures hold the last chunk's
        // rows only: with a last chunk shorter than dsp_rows the ring's rows before it stay as they were - its drafts, not the
        // outputs), then the ring into EVERY chunk end's checkpoint: an earlier cut's drafter state is the window end's (real
        // rows - a read from that cut drafts worse at first, never from the snapshot's uninitialised memory)
        if (m.dsp && (hp.arch == Arch::ernie || hp.v41) && last && stopped_il < 0) {
            const int c = K - 1;
            if (host) {
                lm_rows(0);
                rows_copy(c, 0, true, s);
            } else {
                lm_rows(c);
            }
            const int Tl = w[(size_t) c].T;
            const int tail = std::min(Tl, dsp_rows);
            dspark_capture((int) hp.n_layer, Tl - tail, tail);
            if (!dspark_inject(tail, w[(size_t) c].pos0 + Tl - tail, err)) return false;
            for (int cc = 0; cc < K; ++cc)
                if (ends[(size_t) cc])
                    for (int64_t j = 0; j < m.dsp->n; ++j) run_snap_layer(m.dsp->base + j, *ends[(size_t) cc]);
        }
    } catch (const std::exception& e) {
        return m.fail(err, e.what());
    }
    use(pr);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return m.fail(err, std::string("a layer-major window: ") + cudaGetErrorString(ce));
    if (chunk_stopped) return true;
    run_pos = w.back().pos0 + w.back().T;
    for (const LmChunk& c : w) st.tokens_prefill += c.T;
    return true;
}

/// The NextN block over a chunk's positions pos0..pos0 + n_next - 1 (their next tokens known), to fill its caches:
/// the trunk's final hidden (the streams' mean, the output norm) and the next token's embedding, eh_proj, the DSA
/// attention, the MoE.  No head: drafts are not read during the prompt.
bool Stage::prompt_nextn(int T, int n_next, int64_t pos0, const int32_t* next_toks, Stream& str, std::string& err) {
    const int n = (int) hp.n_embd, il = (int) hp.n_layer;
    const Layer& l = L[(size_t) il];
    if (hp.arch == Arch::mistral5) {
        m5_wide_read_rms(R, m.m5_wide_readout.f(), m.output_norm.f(), h, T, n, (int) hp.hc, hp.rms_eps, s);
    } else if (hp.hc > 1) {
        mhc_mean_w(R, h, n, T, s);
        rms_norm(h, m.output_norm.f(), h, T, n, hp.rms_eps, s);
    } else {
        rms_norm(R, m.output_norm.f(), h, T, n, hp.rms_eps, s);
    }
    float* z = R;   // the streams are no longer needed: z (n_next, n) lives in their first rows
    const int Tm = std::min(T, n_next);
    for (int b0 = 0; b0 < Tm; b0 += SB) {
        const int tn = std::min(SB, Tm - b0);
        float* cr = cur + (size_t) b0 * n;
        float* orr = out + (size_t) b0 * n;
        // the drafter's input at position p is the NEXT position's embedding: an image row there when p + 1 is in a picture
        if (!upload_embd(next_toks + b0, tn, cr, pos0 + b0 + 1)) return m.fail(err, "MTP token out of range");
        rms_norm(cr, m.enorm.f(), cr, tn, n, hp.rms_eps, s);
        rms_norm(h + (size_t) b0 * n, m.hnorm.f(), orr, tn, n, hp.rms_eps, s);
        cudaMemcpy2DAsync(flat, (size_t) 2 * n * sizeof(float), cr, (size_t) n * sizeof(float), (size_t) n * sizeof(float),
                          (size_t) tn, cudaMemcpyDeviceToDevice, s);
        cudaMemcpy2DAsync(flat + n, (size_t) 2 * n * sizeof(float), orr, (size_t) n * sizeof(float),
                          (size_t) n * sizeof(float), (size_t) tn, cudaMemcpyDeviceToDevice, s);
        quant(flat, xq, 2 * n, tn);
        pj(m.eh_proj, flat, xq, z + (size_t) b0 * n, tn);
    }
    if (hp.arch == Arch::mistral5) {
        // Mistral 5's NextN block keeps only its positional Sparse MQA KV and DSA indexer K caches across prompt
        // chunks, so populate them directly without running full sparse attention or MoE.
        for (int b0 = 0; b0 < Tm; b0 += SB) {
            const int tn = std::min(SB, Tm - b0);
            float* cr = cur + (size_t) b0 * n;
            rms_norm(z + (size_t) b0 * n, l.attn_norm.f(), cr, tn, n, hp.rms_eps, s);
            mistral5_mqa_kv_only(il, pos0 + b0, tn, cr);
        }
        return true;
    }
    if (hp.arch == Arch::bailingmoe3) {
        // BailingMoE3's NextN block keeps only its MLA KV cache across prompt chunks (no KDA/conv state, no logits
        // read here), so populate l.kv_cache directly and skip the full-context attention and Q4_0 MoE pass.
        for (int b0 = 0; b0 < Tm; b0 += SB) {
            const int tn = std::min(SB, Tm - b0);
            float* cr = cur + (size_t) b0 * n;
            rms_norm(z + (size_t) b0 * n, l.attn_norm.f(), cr, tn, n, hp.rms_eps, s);
            quant(cr, xq, n, tn);
            pj(l.kv_a, cr, xq, hkv, tn);
            if (hy_mpos || b3_inv_freq) {
                bailingmoe3_kv_row_mrope_w(hkv, l.kv_a_norm.f(), hp.rms_eps, hp.rope_base, l.kv_cache, l.kv_rows,
                                           pos0 + b0, tn, s, gpos, hy_mpos, b3_inv_freq, m.b3_yarn_attn_scale);
            } else {
                hy4_kv_row_w(hkv, l.kv_a_norm.f(), hp.rms_eps, hp.rope_base, l.kv_cache, l.kv_rows, pos0 + b0, tn, s, gpos);
            }
        }
        return true;
    }
    for (int b0 = 0; b0 < Tm; b0 += SB) {
        const int tn = std::min(SB, Tm - b0);
        rms_norm(z + (size_t) b0 * n, l.attn_norm.f(), cur + (size_t) b0 * n, tn, n, hp.rms_eps, s);
        dsa(il, pos0 + b0, tn, cur + (size_t) b0 * n, out + (size_t) b0 * n);
    }
    add_f32(z, out, z, Tm * n, s);
    rms_norm(z, l.ffn_norm.f(), cur, Tm, n, hp.rms_eps, s);
    return moe_chunk(il, Tm, str, err);
}

/// MiMo's MTP blocks over a chunk's positions pos0 .. pos0 + n_next - 1 (their next tokens known), to fill their caches as
/// mainline's draft-mtp does after every target batch: each block over the trunk's final residual (h_nextn, still in R) and
/// the next tokens' embeddings.  No head: drafts are not read during the prompt.
bool Stage::prompt_mtp_mimo(int T, int n_next, int64_t pos0, const int32_t* next_toks, std::string& err) {
    const int n = (int) hp.n_embd, Tm = std::min(T, n_next);
    float* z = shared;   // MiMo has no shared expert: its rows are free here
    for (int hd = 0; hd < mtp_heads(); ++hd) {
        const int il = (int) hp.n_layer + hd;
        const Layer& l = L[(size_t) il];
        for (int b0 = 0; b0 < Tm; b0 += SB) {
            const int tn = std::min(SB, Tm - b0);
            float* e = cur + (size_t) b0 * n;
            float* hh = out + (size_t) b0 * n;
            float* zz = z + (size_t) b0 * n;
            if (!upload_embd(next_toks + b0, tn, e, pos0 + b0 + 1)) return m.fail(err, "MTP token out of range");
            rms_norm(e, l.enorm.f(), e, tn, n, hp.rms_eps, s);
            rms_norm(R + (size_t) b0 * n, l.hnorm.f(), hh, tn, n, hp.rms_eps, s);
            concat_rows(e, hh, flat, n, tn, s);
            quant(flat, xq, 2 * n, tn);
            pj(l.eh_proj, flat, xq, zz, tn);
            rms_norm(zz, l.attn_norm.f(), e, tn, n, hp.rms_eps, s);
            gqa(il, pos0 + b0, tn, e, hh);
            add_f32(zz, hh, zz, tn * n, s);
            rms_norm(zz, l.ffn_norm.f(), e, tn, n, hp.rms_eps, s);
            swiglu_ffn(il, tn, l.ffn_gate, l.ffn_up, l.ffn_down, 0.0f, e, hh);   // the block's output is not needed: only its caches
        }
    }
    return true;
}

// ------------------------------------------------------------------ the chunk choice and the pipeline

namespace {
int ring_slots_for(const Engine::Impl& m) {
    if (m.ring_req > 0) return std::clamp((int) m.ring_req, 2 * kGroup, kRingCap);   // a request's read_ring (an A/B key)
    if (m.opt.prefill_ring > 0) return std::clamp(m.opt.prefill_ring, 2 * kGroup, kRingCap);
    // Strata sizes its ring in BYTES (prefill.cpp ring_bytes: 384 Q2_0 blobs = 506 MiB, "96 slots 1153 tok/s, 384
    // 1294") because the right depth is a matter of TIME: the copy engine must be able to run through the attention
    // half of a layer while the compute stream is not consuming experts.  GLM's blobs are 5.7x bigger and its layers 288
    // experts; measured here (24K prompt, two 3080s, chunk 8192, 4 KB-page-or-THP arena): 64 slots 624 T/s, 160 -> 745,
    // 320 -> 722, 480 -> 705 - past ~0.55 of a layer every slot costs a resident expert (a lent slot is streamed again
    // on each chunk) for no copy-ahead it can use.  So: 55% of a layer's experts, in whole groups.  Not fully pinned
    // (the in-place mode): Strata's quarter budget, 96 Q2_0 blobs.
    if (!m.arena_pinned) {
        const int64_t r = m.blob_max ? (int64_t) (96ull * kQ2_0Blob / m.blob_max) : 0;
        return (int) std::clamp<int64_t>(r, 2 * kGroup, kRingCap);
    }
    // moex (ERNIE55_PLAN): EngineOptions::prefill_ring_frac in place of the 0.55 - ERNIE-5.5's layer has a longer attention and
    // dense half (FP32 SGEMMs at the cards' power limit) for the copies to run through: 24K read 49.7 s at 0.55 (288 slots),
    // 47.0 s at 448 slots
    const double frac = m.opt.prefill_ring_frac > 0.0 ? std::min(m.opt.prefill_ring_frac, 1.0) : 0.55;
    const int64_t r = ((int64_t) (frac * m.hp.n_expert) + kGroup / 2) / kGroup * kGroup;
    return (int) std::clamp<int64_t>(r, 2 * kGroup, kRingCap);
}
/// The ring of a read whose largest chunk is TM rows: ring_slots_for's, smaller for a short read.  Every lent slot is an
/// expert out of VRAM for the read and a refill after it, and a short chunk has little compute for the copy-ahead to hide
/// behind - Strata stages a read below 1024 tokens through 8 slots.  Measured on GLM-5.3-Flash UD-IQ3_XXS, 2x RTX 3080,
/// follow-up reads at 33K-103K context (medians of 3-4, moex/experiments/glm_prompt_ab.py): 300 tokens 5.48 s at the
/// 160-slot ring, 3.55 s at 32; 1000: 10.15 / 7.63 (64: 8.31); 2000: 14.33 / 11.16 (64: 11.72); 4096: 17.93 / 17.85,
/// 64: 16.89.  MiMo-V2.6 SX-124G (144 slots / this rule): 300 3.45 / 2.95 s, 1000 6.36 / 5.81, 2000 9.89 / 8.66, 4096
/// 15.39 / 14.48; DeepSeek-V4 Q3_K: 300 3.54 / 3.14, 2000 9.20 / 7.95.  So 32 slots below 3072 rows, 64 below 6144, the
/// full ring from there (the 8192-row chunk's measured best).
/// An explicit ring (a request's read_ring, --prefill-ring) wins; STRATA_X_SHORT_RING=0 keeps the full ring always.
int ring_for_read(const Engine::Impl& m, int TM) {
    const int full = ring_slots_for(m);
    static const bool on = [] { const char* e = std::getenv("STRATA_X_SHORT_RING"); return !(e && e[0] == '0'); }();
    if (!on || m.ring_req > 0 || m.opt.prefill_ring > 0 || !m.arena_pinned) return full;
    if (TM < 3072) return std::min(full, 2 * kGroup);
    if (TM < 6144) return std::min(full, 4 * kGroup);
    return full;
}
int round256(int v) { return (v + 255) / 256 * 256; }
}  // namespace

/// moex: THE LENT EXPERTS READ IN WHILE THE PROMPT RUNS.  A read lends each stage's top slots: their experts are streamed
/// from their sources on every chunk and copied back afterwards - from their RAM copies (the lend region), the rest from the
/// GGUF through the page cache (issue_entry's three slices, fill_slot).  The adaptive swaps put experts with no RAM copy into
/// those slots (the exchange hands the incoming expert's blob to the victim), and the load never cached their pages
/// (O_DIRECT): the first long read after a session read them from the disk, page fault by page fault.  MiMo-V2.6 SX-124G,
/// 20 GiB headroom, 2x RTX 3080, 8K fresh read after four 300-token follow-ups: 19.7-20.1 s with 3.35 GiB from the disk,
/// 16.1 s on the next read or with --no-adaptive (0.02 GiB).  So when the stages have lent, a thread reads those experts
/// into the page cache, in layer order, while the read computes: one part (gate / up / down) at a time - mincore, and a part
/// with a page missing gets POSIX_FADV_WILLNEED in 128 KiB pieces (one call reads at most the readahead window, 128 KiB on
/// this NVMe: an earlier MADV_WILLNEED try asked for whole parts and got their first 128 KiB) and a pread that waits for it.
/// The thread stays out of the page tables: touching the pages and MADV_DONTNEED-ing them, beside the stream's copies of
/// the same pages, ran at 0.02-0.3 GB/s instead of 2.2 (DeepSeek-V4, the sampled thread on its CPU the whole time).  The
/// disk queue holds one part (~3 MiB), never the job, and nothing is read that the read would not read.
/// STRATA_X_WARM_LEND=0: off; STRATA_X_WARM_LOG=1: every job in the log (else those of a second or more).
void Engine::Impl::warm_start() {
    static const bool on = [] { const char* e = std::getenv("STRATA_X_WARM_LEND"); return !(e && e[0] == '0'); }();
    if (!on || n_slots == 0 || slot_bytes == 0 || warm_thr.joinable()) return;
    struct Shard {
        const uint8_t* base;
        uint64_t size;
        int fd;
    };
    std::vector<Shard> sh;
    for (size_t i = 0; i < gm->size(); ++i) {
        const strata::GgufFile& f = gm->shard(i);
        if (f.tensors().empty()) continue;
        const strata::TensorInfo& t0 = f.tensors().front();
        const int fd = ::open(f.path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) sh.push_back({f.tensor_data(t0) - f.data_start() - t0.offset, f.file_size(), fd});
    }
    if (sh.empty()) return;
    auto work = [this, sh] {
        pthread_setname_np(pthread_self(), "strata-warm");
        static const bool log_all = std::getenv("STRATA_X_WARM_LOG") && std::getenv("STRATA_X_WARM_LOG")[0] == '1';
        const uintptr_t pg = 4096, kPiece = 128u << 10;
        std::vector<unsigned char> vec;
        std::vector<uint8_t> buf;
        for (;;) {
            std::vector<std::pair<const uint8_t*, size_t>> job;
            {
                std::unique_lock<std::mutex> lk(warm_mu);
                warm_cv.wait(lk, [&] { return warm_new.load() || warm_stop.load(); });
                if (warm_stop.load()) break;
                job.swap(warm_job);
                warm_new = false;
            }
            const auto t0 = clk::now();
            size_t parts = 0;
            uint64_t missing = 0;
            for (const auto& [p, n] : job) {
                if (warm_stop.load() || warm_new.load()) break;   // a newer job holds every expert still lent
                const uintptr_t a = (uintptr_t) p & ~(pg - 1), e = ((uintptr_t) p + n + pg - 1) & ~(pg - 1);
                vec.assign((e - a) / pg, 0);
                if (mincore((void*) a, e - a, vec.data()) == 0 &&
                    std::all_of(vec.begin(), vec.end(), [](unsigned char v) { return (v & 1) != 0; }))
                    continue;                                     // cached
                const Shard* s = nullptr;
                for (const Shard& x : sh)
                    if (p >= x.base && p < x.base + x.size) s = &x;
                if (!s) continue;
                const off_t off = (off_t) (a - (uintptr_t) s->base);
                for (uintptr_t c = 0; c < e - a; c += kPiece)
                    posix_fadvise(s->fd, off + (off_t) c, (off_t) std::min(kPiece, e - a - c), POSIX_FADV_WILLNEED);
                if (buf.size() < e - a) buf.resize(e - a);
                if (pread(s->fd, buf.data(), e - a, off) < 0) continue;   // waits for the part: the queue stays one part deep
                for (unsigned char v : vec) missing += (v & 1) ? 0 : pg;
                ++parts;
            }
            const double t = ms_since(t0) / 1000.0;
            if (opt.verbose && (t >= 1.0 || (log_all && !job.empty())))
                fprintf(stderr, "strata-x: the lent experts' file pages: %zu of %zu expert parts read in (%.2f GiB) in %.1f s\n",
                        parts, job.size(), missing / 1073741824.0, t);
        }
        for (const Shard& x : sh) ::close(x.fd);
    };
    try {
        warm_thr = std::thread(work);
    } catch (const std::exception&) {   // no thread (out of resources): the reads fault the pages in themselves, as before
        for (const Shard& x : sh) ::close(x.fd);
    }
}

void Engine::Impl::warm_lend() {
    if (!warm_thr.joinable()) return;
    const int64_t NE = hp.n_expert;
    std::vector<int32_t> keys;
    for (const auto& gp : stages)
        for (const int32_t key : gp->lent_keys)
            if (key >= 0 && (ram_off.empty() || ram_off[(size_t) key] < 0)) keys.push_back(key);   // not refilled from RAM
    if (keys.empty()) return;   // the slots of a short read hold the lend region's experts
    // by layer: the order the chunks stream them in (a lent expert is streamed from its source too), and the file's
    std::sort(keys.begin(), keys.end());
    std::vector<std::pair<const uint8_t*, size_t>> job;
    for (const int32_t key : keys) {
        const int64_t il = key / NE, e = key % NE;
        const Layer& l = L[(size_t) il];
        if (l.rec_stride) continue;   // a pack's record: never through the page cache (the refill reads it with O_DIRECT)
        if (l.rec_fused) {
            job.push_back({l.eg + (size_t) e * (2 * l.sg), 2 * l.sg});
            job.push_back({l.ed + (size_t) e * l.sd, l.sd});
        } else {
            job.push_back({l.eg + (size_t) e * l.sg, l.sg});
            job.push_back({l.eu + (size_t) e * l.su, l.su});
            job.push_back({l.ed + (size_t) e * l.sd, l.sd});
        }
    }
    {
        std::lock_guard<std::mutex> lk(warm_mu);
        warm_job.swap(job);
        warm_new = true;
    }
    warm_cv.notify_one();
}

/// Strata's --prefill auto: the largest chunk on a 256 grid up to 8192 (or EngineOptions::prefill_chunk) whose
/// buffers and ring fit every stage's lendable slots - or, with nothing to lend, its free memory; a segment lends
/// only what min(chunk, segment) needs.
int Engine::Impl::choose_chunk(int n, int cap) const {
    const int want = std::min(cap > 0 ? cap : opt.prefill_chunk > 0 ? opt.prefill_chunk : 8192, round256(n));
    auto fits = [&](int T) {
        const int ring = ring_for_read(*this, T);
        const int sub = std::min(opt.prefill_sub, T);
        for (const auto& gp : stages) {
            const Stage& g = *gp;
            // (moex: and the stop-inside-a-chunk copies of the running state Stage::lend adds - without them the chunk could fill
            // a stage's lendable slots to the byte and its lend fail: BF16 dense on GPU 1, 362 slots = 6,494 MiB, 2026-11-09)
            const size_t snaps = stop_layers ? (size_t) g.run_snap_count() * (((g.run_state_bytes() + 255) & ~(size_t) 255) + 256) : 0;
            const size_t need = Stage::prompt_bytes(*this, T, sub, ring, g.last, g.di, 0, g.cand_rows()) + snaps;
            uint64_t room = 0;
            if (g.n_slots > 0 && slot_bytes > 0) {
                room = (uint64_t) g.lend_bytes(g.lendable());
            }
            if (room < need) {
                size_t fr = 0, tot = 0;
                cudaSetDevice(g.dev);
                cudaMemGetInfo(&fr, &tot);
                room = std::max<uint64_t>(room, fr > (512ull << 20) ? fr - (512ull << 20) : 0);
            }
            if (room < need) return false;
        }
        return true;
    };
    for (int T = want; T >= 256; T -= 256)
        if (fits(T)) return T;
    return 256;
}

/// moex (DSV41_PLAN §18): k more of the call's (chunk, layer) units done - a progress line (pctl->work) when pl_on; the
/// stages' threads call it
void Engine::Impl::pl_add(int64_t k) {
    if (!pl_on) return;
    const int64_t d = pl_done.fetch_add(k, std::memory_order_relaxed) + k;
    pctl->work(std::min(d, pl_total), pl_total);
}

bool Engine::Impl::prompt(const int32_t* toks, int n, int64_t pos0, int n_avail, std::string& err) {
    if (n <= 0) return true;
    // moex (STRATA_DSV41_STRONG_LEARN): the call's marks into the run's counts on every way out, after the stages' threads
    struct StrongEnd {
        Engine::Impl& m;
        ~StrongEnd() { m.strong_fold(); }
    } strong_end{*this};
    // moex: where this call starts filling the engram row cache (Impl::eg_fill_from)
    {
        int64_t from = INT64_MIN;
        if (eg && eg->cache.on()) {
            const int64_t per = std::max<int64_t>(1, (int64_t) eg->L * eg->cols), half = (int64_t) (eg->cache.n_sets * 4 / 2) / per;
            if ((int64_t) n > half) from = pos0 + n - half;
        }
        eg_fill_from.store(from, std::memory_order_relaxed);
        eg_fill_end.store(pos0 + n, std::memory_order_relaxed);
    }
    // moex (STRATA_HY4_KV_GROW): the sparse/global layers' caches mapped through the read (before any slot is lent)
    if ((hp.arch == Arch::hy4 || hp.arch == Arch::ernie || hp.arch == Arch::inkling2 ||
         hp.arch == Arch::bailingmoe3 || hp.arch == Arch::mistral5) && kv_grow &&
        !hy4_kv_ensure(pos0 + n + kTmax + 16, err))
        return false;
    prompt_end = pos0 + n;
    finalize_swaps(true);   // a copy in flight into a slot must land before the slot is lent
    // STRATA_DSV41_PROMPT_KEEP: the slots this call reads into or copies from stay put until it returns (its refill included)
    prompt_keep_reset();
    if (rio) {
        std::lock_guard<std::mutex> lk(rio->mu);
        rio->prompt_start_clock = rio->clock;
    }
    struct KeepEnd {
        Engine::Impl& m;
        bool unlend_bounce = false;
        ~KeepEnd() {
            m.prompt_keep_reset();
            if (unlend_bounce) m.rio_bounce_unlend();
            if (m.route_bias_prompt && route_bias_refresh()) m.route_pen_update();   // opt-in STRATA_DSV41_ROUTE_BIAS_REFRESH=1
        }
    } keep_end{*this, false};
    const auto t_all = clk::now();
    // a small / mid-size segment: no stream, the non-resident experts on the CPU pool (EngineOptions::cpu_read; -1: auto, the
    // learned crossover; a request's read_cpu or STRATA_X_CPU_READ=N: fixed)
    static const int64_t cpu_env = std::getenv("STRATA_X_CPU_READ") ? std::atoll(std::getenv("STRATA_X_CPU_READ")) : -1;
    const int64_t cpu_read = cpu_read_req >= 0 ? cpu_read_req : cpu_env >= 0 ? cpu_env : opt.cpu_read;
    // moex: a segment up to the share's limit reads with the CPU sharing the experts (Stage::moe_prompt_share; it replaces the
    // auto CPU read - a request's read_share, STRATA_X_SHARE=N or EngineOptions::prefill_share: fixed, 0 off); an explicit
    // CPU read (cpu_read > 0) still wins below its limit, for A/B
    static const int64_t share_env = std::getenv("STRATA_X_SHARE") ? std::atoll(std::getenv("STRATA_X_SHARE")) : -1;
    const int64_t share_n = share_req >= 0 ? share_req : share_env >= 0 ? share_env : opt.prefill_share;
    // moex 10-09: the mode is each CHUNK's, not the segment's.  A checkpoint cut near the end (the last turn token) leaves a
    // chunk of a few tokens; streamed, it cost a whole pass over the experts (an 8K prompt read in 23.7 s instead of 14.9 s
    // once decode windows no longer read such tails, short_read 0) - shared or on the CPU it costs its tokens.
    const int64_t share_lim = pool && !rio && share_n != 0 ? (share_n < 0 ? share_limit() : share_n) : 0;
    // (DeepSeek-V4.1's SSD tier: the CPU read and the share read experts in place - not with records: the stream only)
    const int64_t cpu_lim = !pool || rio ? 0 : cpu_read > 0 ? cpu_read : share_n == 0 && cpu_read < 0 ? cpu_read_limit() : 0;
    auto mode_of = [&](int64_t T) -> int {   // 0 the stream, 1 the CPU read, 2 shared
        if (cpu_lim > 0 && T <= cpu_lim) return 1;
        if (share_lim > 0 && T <= share_lim) return 2;
        return 0;
    };
    std::atomic<int> n_mode[3] = {{0}, {0}, {0}};   // the first stage's chunks by mode (this call's costs, below)
    struct CpuOff {
        std::vector<std::unique_ptr<Stage>>& st;
        ~CpuOff() {
            for (auto& gp : st) gp->cpu_moe = gp->share = false;
        }
    } cpu_off{stages};
    static const bool lm_env =
        (ssd_policy::ssd_env("LAYER_MAJOR") && ssd_policy::ssd_env("LAYER_MAJOR")[0] == '1') ||
        (std::getenv("STRATA_X_LAYER_MAJOR") && std::getenv("STRATA_X_LAYER_MAJOR")[0] == '1');
    // (this call's, before choose_chunk counts the copies a stop inside a chunk needs: it read the last call's.  A layer-major
    // window's own copies are counted where the window is sized)
    static const bool stop_env = ssd_policy::ssd_env("STOP_LAYERS") && ssd_policy::ssd_env("STOP_LAYERS")[0] == '1';
    const bool stop_can = (hp.v41 || hp.arch == Arch::inkling2 || hp.arch == Arch::ernie || hp.arch == Arch::mistral5) &&
                          stages.size() >= 2 && pctl != nullptr;
    stop_layers = stop_env && stop_can;
    int TM0 = choose_chunk(n);
    bool m5_lm_capped = false;
    if (lm_env && hp.arch == Arch::mistral5 && rio && !rec && opt.prefill_chunk == 0 && n >= 4096) {
        static const int lm_chunk_cap = [] {
            const char* e = std::getenv("STRATA_X_LM_CHUNK");
            if (!e || !*e) e = ssd_policy::ssd_env("LM_CHUNK");
            return e && *e ? std::max(512, round256(std::atoi(e))) : 0;
        }();
        if (lm_chunk_cap > 0 && TM0 > lm_chunk_cap) {
            TM0 = lm_chunk_cap;
            m5_lm_capped = true;
        }
        auto m5_fits_ring = [&](int T, int k_sets, int min_r) {
            const int sb = std::min(opt.prefill_sub, T);
            const size_t lim_stages = std::min<size_t>(stages.size(), 2);
            for (size_t si = 0; si < lim_stages; ++si) {
                const Stage& g = *stages[si];
                const size_t cap = g.lend_bytes(g.lendable_lm());
                const size_t rb = ring_blob((int) si);
                const size_t need = Stage::prompt_bytes(*this, T, sb, 0, g.last, g.di, 0, g.cand_rows()) +
                                    g.lm_extra_bytes(T, k_sets, 0) + (size_t) min_r * rb;
                if (need > cap) return false;
            }
            return true;
        };
        if (lm_chunk_cap == 0) {
            // Prefer single-wave ring (>= 320 experts) with 3 staging sets so LM / LM_HOST avoids multi-wave host staging
            for (const int target_r : {320, 256}) {
                int cand = TM0;
                while (cand > 1024 && !m5_fits_ring(cand, 3, target_r)) cand = std::max(1024, cand - 256);
                if (m5_fits_ring(cand, 3, target_r)) {
                    if (cand < TM0) {
                        TM0 = cand;
                        m5_lm_capped = true;
                    }
                    break;
                }
            }
        }
        const int tm_plain = TM0;
        const bool capped_before = m5_lm_capped;
        while (TM0 > 512 && !m5_fits_ring(TM0, 2, 64)) {
            TM0 = std::max(512, TM0 - 256);
            m5_lm_capped = true;
        }
        if (!m5_fits_ring(TM0, 2, 64)) {   // no window fits at any size: the chunks run one by one, at the size they had
            TM0 = tm_plain;
            m5_lm_capped = capped_before;
        }
    }
    // THE PLAN (moex): chunks of TM0 that end at each checkpoint position - and a segment whose last chunk would be a small
    // remainder (a quarter of a chunk or less) spread over its other chunks instead.  Every chunk streams each non-resident
    // expert once, ~7 s a stage on this box whatever its length, so a remainder cost a whole chunk: MiMo's 8385 tokens read in
    // 24.5 s as 8192 + 193 and in 16.5 s as one chunk of 8448.  No larger than 1.25 x: past that a chunk loses the stages'
    // overlap (16384 tokens: 25.5 s as 2 x 8192, 27.9 s as one) and lends slots beyond the RAM copies.  Auto mode only.
    std::vector<int> plan;
    {
        std::vector<int64_t> bounds = {0, (int64_t) n};
        if (pctl)
            for (int64_t cut : pctl->cuts)
                if (cut - pos0 > 0 && cut - pos0 < n) bounds.push_back(cut - pos0);
        std::sort(bounds.begin(), bounds.end());
        bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
        const int merge_cap = (opt.prefill_chunk > 0 || m5_lm_capped) ? 0 : choose_chunk(std::min(n, TM0 + TM0 / 4), TM0 + TM0 / 4);
        for (size_t b = 0; b + 1 < bounds.size(); ++b) {
            const int64_t len = bounds[b + 1] - bounds[b];
            int64_t nc = (len + TM0 - 1) / TM0, c = TM0;
            if (nc >= 2 && merge_cap > TM0) {
                const int64_t c2 = (len + nc - 2) / (nc - 1);   // nc - 1 chunks
                if (c2 <= merge_cap) {
                    --nc;
                    c = c2;
                }
            }
            for (int64_t p = 0; p < len; p += c) plan.push_back((int) std::min(c, len - p));
        }
    }
    const int TM = *std::max_element(plan.begin(), plan.end());
    last_prompt_chunks = (int) plan.size();
    // Mistral 5's score rows sized to this prompt's last position (a multiple of 256, at least 4096) instead of the whole
    // context: the loan's room goes to the ring and WCACHE.  Only where the context is a multiple of 128 itself: the rows'
    // stride picks the selection kernel (m5_idx_select_impl), and it must stay the one the whole context's would
    struct M5CtxGuard {
        int64_t& dst;
        int64_t prev;
        ~M5CtxGuard() { dst = prev; }
    } m5_ctx_guard{prompt_m5_ctx, prompt_m5_ctx};
    if (hp.arch == Arch::mistral5 && opt.n_ctx % 128 == 0) {
        const int64_t need_ctx = std::min<int64_t>(opt.n_ctx, std::max<int64_t>(pos0 + n + 64, 4096));
        prompt_m5_ctx = std::min<int64_t>(opt.n_ctx, (need_ctx + 255) & ~255ll);
    }
    // moex: a call of one piece - the plan ends a chunk at every checkpoint cut (its bounds), so one chunk is
    // one piece, which the stages run one after the other (PROMPT_KEEP_DONE's "every layer below finished")
    for (auto& gp : stages) gp->one_piece = plan.size() == 1;
    if (rio && rio->keep_on && !rio->keep_cap_long.empty() && rio->keep_cap_long[0] > 0 && plan.size() >= 2 &&
        replay_layer >= 0) {   // STRATA_DSV41_PROMPT_KEEP_LONG: a long prompt's chunks share the layers below
        std::lock_guard<std::mutex> lk(rio->mu);                         // the replayed ones - kept for its later chunks
        rio->long_now = true;
        rio->prefer_ge = (int) replay_layer;
    }
    replay_ends.clear();   // bounded replay: where later reads start - this call's end and its checkpoint cuts
    if (replay_layer >= 0) {
        if (pctl)
            for (int64_t cut : pctl->cuts)
                if (cut > pos0 && cut < pos0 + n) replay_ends.push_back(cut);
        replay_ends.push_back(pos0 + n);
        std::sort(replay_ends.begin(), replay_ends.end());
    }
    reset_dev_cache();   // choose_chunk read every GPU's free memory
    const int sub = std::min(opt.prefill_sub, TM);
    bool any_ring = false;   // a chunk streams (shared or not): the ring is lent
    for (int T : plan) any_ring |= mode_of(T) != 1;
    if (any_ring) {
        rio_bounce_lend();   // opt-in STRATA_SSD_BOUNCE_CACHE=1: park borrowed rbounce slots while prompt may stream
        keep_end.unlend_bounce = true;
    }
    const int ring = any_ring ? ring_for_read(*this, TM) : 0;
    // moex (DSV41_BACKLOG #76), STRATA_DSV41_LAYER_MAJOR=1: the first stage reads windows of up to STRATA_DSV41_LM_CHUNKS
    // chunks (default 4) layer by layer - as many as its loan holds: a ring of a whole layer's experts, the window's other
    // chunks' rows, the copies of the running state - for a call of two or more streamed chunks (DeepSeek-V4.1 on two or more
    // stages, its SSD tier, a call the serving layer controls)
    static const int lm_max = [] {
        if (const char* e = std::getenv("STRATA_X_LM_CHUNKS"); e && e[0]) return std::max(2, std::atoi(e));
        if (const char* e = ssd_policy::ssd_env("LM_CHUNKS"); e && e[0]) return std::max(2, std::atoi(e));
        return 4;
    }();
    int lm_k = 0, lm_k1 = 0, lm_w = 0, lm_w1 = 0, lm_ring0 = 0, lm_ring1 = 0;
    bool lm_lend = false;           // (moex, §63 step 2: the host window's rows in the SSD cache's lent blocks)
    bool lm_dbl = false;            // ... two sets of them, one a window (STRATA_DSV41_LM_HOST=2)
    size_t lm_chunk_b = 0;          // ... a block's share: a chunk's rows, then its engram rows
    std::vector<uint8_t*> lm_blk;   // ... the blocks, lent as the window is sized (before the lend's own cache copies)
    // Free the windows' mixer rows (Stage::lm_mix), Mistral 5 multi-wave host staging buffers and borrowed GPU 1 lmh aliases on
    // every exit (runs after LendEnd).
    struct WaveFreeEnd {
        Engine::Impl& m;
        ~WaveFreeEnd() {
            for (auto& gp : m.stages) {
                if (gp->lm_mix || gp->lm_hxl_h || gp->lm_dm_h || gp->lm_snap_h || (gp->di > 0 && gp->lmh_lent)) {
                    m.set_dev_now(gp->dev);
                    cudaStreamSynchronize(gp->s);
                    for (cudaStream_t cst : gp->lm_cs)
                        if (cst) cudaStreamSynchronize(cst);
                }
                gp->lm_mix_free();
                gp->lm_mix_no = 0;
                gp->lm_wave_free();
                if (gp->di > 0 && gp->lmh_lent) {
                    gp->lmh.clear();
                    gp->lmh_bytes = 0;
                    gp->lmh_lent = false;
                    gp->lmh_off = gp->lmh_wk = 0;
                }
            }
        }
    } wave_free_end{*this};
    // moex (§63 step 2): the lent blocks back once every GPU is done with them (the rows' copies, the next stage's reads of
    // them, the engram fetch into them) - on every way out of the call
    struct LendEnd {
        Engine::Impl& m;
        bool on = false;
        ~LendEnd() {
            if (!on) return;
            for (auto& gp : m.stages) {
                cudaSetDevice(gp->dev);
                cudaStreamSynchronize(gp->s);
                cudaStreamSynchronize(gp->cs);
                for (cudaStream_t cst : gp->lm_cs)
                    if (cst) cudaStreamSynchronize(cst);
            }
            m.stages[0]->eg_lm_drop();
            for (auto& gp : m.stages) {
                if (gp->lmh_lent) {   // (a call that failed before taking them still holds its own host rows: they stay)
                    gp->lmh.clear();
                    gp->lmh_bytes = 0;
                    gp->lmh_lent = false;
                }
                gp->lmh_off = gp->lmh_wk = 0;
            }
            Stage& g0 = *m.stages[0];
            g0.egc.clear();
            g0.egc_d.clear();
            g0.egc_cap = 0;
            m.cache_unlend();
            m.reset_dev_cache();
        }
    } lend_end{*this};
   // (moex, §63: lm_w - a window's chunks when its rows are in host memory)
    const int lm_ring = (int) hp.n_expert;   // a layer's experts, every one of them lent at worst
    if (lm_env && (hp.v41 || hp.arch == Arch::inkling2 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::ernie) &&
        (stages.size() >= 2 || hp.arch == Arch::inkling2 || hp.arch == Arch::bailingmoe3) &&   // (ERNIE-5.5: 2 GPUs - stop_layers' rollback)
        ((pctl && rio) || hp.arch == Arch::ernie) && plan.size() >= 2 && lm_ring <= kRingCap &&
        std::all_of(plan.begin(), plan.end(), [&](int T) { return mode_of(T) == 0; })) {
        const Stage& g0 = *stages[0];
        const size_t cap = g0.lend_bytes(g0.lendable_lm()),
                     base = Stage::prompt_bytes(*this, TM, sub, lm_ring, g0.last, g0.di, 0, g0.cand_rows());
        auto fits_g0 = [&](int k) { return base + g0.lm_extra_bytes(TM, k) <= cap; };
        auto fits_g1 = [&](int k) {
            if (!(hp.arch == Arch::inkling2 || hp.arch == Arch::bailingmoe3 || hp.arch == Arch::ernie) || stages.size() < 2) return false;
            const Stage& g1 = *stages[1];
            const size_t cap1 = g1.lend_bytes(g1.lendable_lm()),
                         base1 = Stage::prompt_bytes(*this, TM, sub, lm_ring, g1.last, g1.di, 0, g1.cand_rows());
            return base1 + g1.lm_extra_bytes(TM, k) <= cap1;
        };
        for (int k = std::min<int>(lm_max, (int) plan.size()); k >= 2 && lm_k == 0; --k) {
            if (!fits_g0(k)) continue;
            if ((hp.arch == Arch::inkling2 || hp.arch == Arch::ernie) && stages.size() >= 2 && !fits_g1(k)) continue;
            lm_k = k;
            if (fits_g1(k)) lm_k1 = k;
        }
        if (lm_k == 0 && hp.arch == Arch::ernie) {
            for (int k = std::min<int>(lm_max, (int) plan.size()); k >= 2 && lm_k == 0; --k)
                if (fits_g0(k)) lm_k = k;
        }
        fprintf(stderr, "strata-x: layer-major: %zu chunks of up to %d tokens in windows of %d (GPU %d's loan: %.2f of %.2f GiB%s)\n",
                plan.size(), TM, lm_k, g0.dev, lm_k > 0 ? (double) (base + g0.lm_extra_bytes(TM, lm_k)) / 1073741824.0 : 0.0,
                (double) cap / 1073741824.0, lm_k1 > 0 ? ", GPU 1 too" : "");
        // moex (DSV41_PLAN §72): one window holds every chunk - the reads STRATA_DSV41_PROMPT_KEEP_LONG keeps "for its later
        // chunks" serve no later chunk then, and each took the least recently used slot of the replayed layers first (prefer_ge):
        // with a warm cache, the records the tails were about to read (2,073 cache hits in a 16K read against ~5,100 to expect).
        // Not kept; the hot ones still are (STRATA_DSV41_PROMPT_HOT).  Where a record is read from changes no result.
        // STRATA_DSV41_KEEP_LONG_ONE=1: kept as before
        static const bool keep_long_one = ssd_policy::ssd_env("KEEP_LONG_ONE") && ssd_policy::ssd_env("KEEP_LONG_ONE")[0] == '1';
        static const bool keep_done_lm = ssd_policy::ssd_env_flag("KEEP_DONE_LM", false);
        if (rio && lm_k >= (int) plan.size() && !keep_long_one) {
            std::lock_guard<std::mutex> lk(rio->mu);
            if (rio->long_now) {
                rio->long_now = false;
                rio->prefer_ge = -1;
                fprintf(stderr, "strata-x: layer-major: one window holds every chunk: the reads are not kept for later chunks "
                                "(STRATA_DSV41_KEEP_LONG_ONE=1: kept)\n");
            }
            if (keep_done_lm) {   // (opt-in STRATA_SSD_KEEP_DONE_LM=1: every layer below a layer's run is done for the call -
                                  // on GPU 1 too when its window also holds every chunk; V4.1's GPU 1 runs the chunks in turn)
                stages[0]->one_piece = true;
                if (stages.size() >= 2 && lm_k1 >= (int) plan.size()) stages[1]->one_piece = true;
            }
        }
        // moex (DSV41_PLAN §63), opt-in STRATA_DSV41_LM_HOST=1: more chunks than a window holds - the window's rows in pinned host
        // memory, the loan three staging sets and a copy of the state for each chunk: as many chunks a window as the loan and
        // MemAvailable (less the RAM copy's headroom) hold - every chunk of the call when they do, so each layer's records stream
        // once a call
        // (=2: two windows of half the call each, with a set of blocks each, so GPU 1 runs one while GPU 0 runs the other)
        static const int lm_host_env = ssd_policy::ssd_env("LM_HOST") ? std::atoi(ssd_policy::ssd_env("LM_HOST")) : 0;
        if (hp.v41 && lm_host_env >= 1 && (int) plan.size() > std::max(lm_k, 3)) {
            const size_t tok = (size_t) hp.hc * hp.n_embd * sizeof(float) + 24 * sizeof(float) + (size_t) hp.idx_topk * sizeof(int32_t) +
                               (g0.cand_rows() ? lm_cand_row(*this) : 0);
            // step 2: a chunk's rows and its engram rows in one of the SSD cache's pinned blocks, lent for the call (a single pass
            // reads each record once, into the ring: the blocks' records are the least recently used ones, dropped) - else
            // MemAvailable less the RAM copy's headroom (which the RAM copy fills; STRATA_DSV41_LM_HOST_KEEP_GIB: a check's floor)
            const size_t egb = eg ? ((size_t) eg->L * TM * eg->row_bytes() + 255) & ~(size_t) 255 : 0;
            lm_chunk_b = (((size_t) TM * tok + 255) & ~(size_t) 255) + egb;
            const int lendable = rio ? cache_lendable(lm_chunk_b) : 0;
            static const double keep_gib = ssd_policy::ssd_env("LM_HOST_KEEP_GIB") ? std::atof(ssd_policy::ssd_env("LM_HOST_KEEP_GIB"))
                                                                                         : opt.resident_headroom_gib;
            const uint64_t avail = lm_mem_available(), keep = (uint64_t) (keep_gib * 1073741824.0);
            const uint64_t room = avail > keep ? avail - keep : 0;
            int kw = 0;   // (a cut at each checkpoint can split a chunk: the window is counted in the cut chunks, each <= TM)
            const int nck = (int) plan.size() + (int) pctl->cuts.size();
            if (lm_host_env == 2 && nck >= 8) {   // two sets of up to half the call's chunks - and of the blocks free to lend -,
                                                 // one a window, the windows taking turns
                int half = std::min((nck + 1) / 2, lendable / 2);
                while (half >= 4 && base + g0.lm_extra_bytes(TM, 3, half) > cap) --half;
                // (only when it means fewer windows than GPU 0's loan holds: the same count is today's read with copies added)
                if (half >= 4 && (lm_k < 2 || (nck + half - 1) / half < (nck + lm_k - 1) / lm_k)) {
                    kw = half;
                    lm_lend = true;
                    lm_dbl = true;
                }
            }
            for (int k = nck; k > 3 && kw == 0; --k) {
                if (base + g0.lm_extra_bytes(TM, 3, k) > cap) continue;
                if (k <= lendable) {
                    kw = k;
                    lm_lend = true;
                } else if ((uint64_t) k * TM * tok <= room) {
                    kw = k;
                }
            }
            if (kw > lm_k) {
                lm_k = 3;
                lm_w = kw;
            } else {
                lm_lend = false;
                lm_dbl = false;
            }
            if (lm_lend) {
                lend_end.on = true;
                const int nb = lm_dbl ? 2 * lm_w : lm_w;
                if (cache_lend(nb, lm_chunk_b, lm_blk) < nb) {   // (counted just now under the same lock: not expected)
                    cache_unlend();
                    lm_blk.clear();
                    lm_lend = false;
                    lm_dbl = false;
                    lend_end.on = false;
                    lm_k = 0;
                    lm_w = 0;
                    fprintf(stderr, "strata-x: layer-major: the SSD cache could not lend the host window's blocks; windows as before\n");
                    for (int k = std::min<int>(lm_max, (int) plan.size()); k >= 2 && lm_k == 0; --k)
                        if (base + g0.lm_extra_bytes(TM, k) <= cap) lm_k = k;
                }
            }
            if (lm_w > 0 && !lm_dbl && lm_w >= nck && rio) {   // one window: its read-ahead may hold 3 layers' slots past the
                std::lock_guard<std::mutex> lk(rio->mu);          // share, a layer's back once its chunks have run it
                rio->deep_cap = 3 * (int) hp.n_expert;
                if (keep_done_lm && !keep_long_one) {   // (as with GPU 0's own window above: KEEP_LONG_ONE=1 keeps all as before)
                    if (rio->long_now) {
                        rio->long_now = false;
                        rio->prefer_ge = -1;
                    }
                    stages[0]->one_piece = true;
                }
            }
            fprintf(stderr, "strata-x: layer-major, the rows in host memory (STRATA_DSV41_LM_HOST): windows of %d chunks of up to %d "
                            "tokens, %.2f GiB of pinned host rows (%s), 3 staging sets (GPU %d's loan: %.2f of %.2f GiB)\n",
                    lm_w, TM, (double) (lm_dbl ? 2 : 1) * lm_w * (lm_lend ? lm_chunk_b : (size_t) TM * tok) / 1073741824.0,
                    lm_lend ? ("the SSD cache's blocks: " + std::to_string(lendable) + " free to lend").c_str()
                            : ("MemAvailable " + std::to_string((int) (avail / 1073741824.0)) + " GiB").c_str(),
                    g0.dev, lm_w > 0 ? (double) (base + g0.lm_extra_bytes(TM, 3, lm_w)) / 1073741824.0 : 0.0, (double) cap / 1073741824.0);
        }
    } else if (lm_env && hp.arch == Arch::mistral5 && rio && !rec && !imx && plan.size() >= 2 && lm_ring <= kRingCap &&   // (imx:
               // the imatrix counts a layer's tokens once a wave)
               std::all_of(plan.begin(), plan.end(), [&](int T) { return mode_of(T) == 0; })) {
        // Mistral 5 adaptive wave-partitioned layer-major: sizes each GPU's ring independently to its post-KV-growth loan
        // budget (up to hp.n_expert = 512, down to kMinRing = 64 at 1M context), with optional 2-GPU LM_HOST=1/2.
        const Stage& g0 = *stages[0];
        const size_t cap0 = g0.lend_bytes(g0.lendable_lm());
        const size_t rb0 = ring_blob(0);
        const bool has_g1 = stages.size() >= 2;
        const size_t cap1 = has_g1 ? stages[1]->lend_bytes(stages[1]->lendable_lm()) : 0;
        const size_t rb1 = has_g1 ? ring_blob(1) : 0;
        constexpr int kMinRing = 64;
        const size_t wc_want = wcache_bytes_want();
        const size_t wc_res = wc_want > 0 ? wc_want + 256 : 0;
        auto stage_ring = [&](int si, int k, int kw) -> int {
            const Stage& g = *stages[(size_t) si];
            const size_t cap = si == 0 ? cap0 : cap1;
            const size_t rb = si == 0 ? rb0 : rb1;
            if (rb == 0) return 0;
            const size_t fixed = Stage::prompt_bytes(*this, TM, sub, 0, g.last, g.di, 0, g.cand_rows()) +
                                 g.lm_extra_bytes(TM, k, kw);
            if (fixed >= cap) return 0;
            // Reserve WCACHE headroom whenever ring >= kMinRing still fits so Stage::lend() never starves wcache on GPU 1.
            const size_t avail = (wc_res > 0 && fixed + wc_res < cap && (cap - fixed - wc_res) / rb >= (size_t) kMinRing)
                                     ? (cap - fixed - wc_res)
                                     : (cap - fixed);
            const int r = (int) std::min<size_t>((size_t) hp.n_expert, avail / rb);
            return (r / kGroup) * kGroup;
        };
        // On 2 balanced GPUs, keep >= 4 overlapping windows (when >= 8 chunks) or >= 2 windows (when >= 4 chunks)
        // so GPU 0 and GPU 1 pipeline concurrently instead of serializing the whole prompt into 1 window.
        const int pipe_cap = has_g1
                                 ? ((int) plan.size() >= 8 ? std::max(2, (int) plan.size() / 4)
                                    : (int) plan.size() >= 4 ? std::max(2, (int) plan.size() / 2)
                                    : (int) plan.size())
                                 : (int) plan.size();
        int best_k = 0, best_r0 = 0, best_r1 = 0;
        for (const int min_r : {320, 256, kMinRing}) {
            for (int k = std::min<int>(lm_max, pipe_cap); k >= 2 && best_k == 0; --k) {
                const int r0 = stage_ring(0, k, 0);
                const int r1 = has_g1 ? stage_ring(1, k, 0) : (int) hp.n_expert;
                if (r0 >= min_r && (!has_g1 || r1 >= min_r)) {
                    best_k = k;
                    best_r0 = r0;
                    best_r1 = has_g1 ? r1 : 0;
                }
            }
            if (best_k > 0) break;
        }
        if (best_k == 0) {
            for (int k = std::min<int>(lm_max, (int) plan.size()); k >= 2 && best_k == 0; --k) {
                const int r0 = stage_ring(0, k, 0);
                if (r0 >= kMinRing) {
                    best_k = k;
                    best_r0 = r0;
                    best_r1 = 0;
                }
            }
        }
        // the window's routing buffers (Stage::lw_grow) are VRAM beside the loan: a GPU without room for them reads the prompt
        // chunk by chunk, as without the switch, or in the smaller window that did fit
        const auto room_for = [&](int k, bool on1) {
            std::string e2;
            const bool ok = stages[0]->lw_grow(2 * k, TM, e2) && (!on1 || stages[1]->lw_grow(2 * k, TM, e2));
            if (!ok) fprintf(stderr, "strata-x: mistral5 layer-major: no windows of %d chunks (%s)\n", k, e2.c_str());
            return ok;
        };
        if (best_k > 0 && !room_for(best_k, has_g1 && best_r1 >= kMinRing)) best_k = 0;
        if (best_k > 0) {
            lm_k = best_k;
            lm_ring0 = best_r0;
            if (has_g1 && best_r1 >= kMinRing) {
                lm_k1 = best_k;
                lm_ring1 = best_r1;
            }
        }
        static const bool keep_long_one = ssd_policy::ssd_env("KEEP_LONG_ONE") && ssd_policy::ssd_env("KEEP_LONG_ONE")[0] == '1';
        static const bool keep_done_lm = ssd_policy::ssd_env_flag("KEEP_DONE_LM", false);
        if (lm_k >= (int) plan.size() && !keep_long_one) {
            std::lock_guard<std::mutex> lk(rio->mu);
            if (rio->long_now) {
                rio->long_now = false;
                rio->prefer_ge = -1;
            }
            if (keep_done_lm) {
                stages[0]->one_piece = true;
                if (has_g1 && lm_k1 >= (int) plan.size()) stages[1]->one_piece = true;
            }
        }
        static const int lm_host_env = ssd_policy::ssd_env("LM_HOST") ? std::atoi(ssd_policy::ssd_env("LM_HOST")) : 0;
        static const int lm_host_max = [] {
            if (const char* e = ssd_policy::ssd_env("LM_HOST_MAX"); e && e[0]) return std::max(4, std::atoi(e));
            return 32;
        }();
        if (lm_host_env >= 1 && (int) plan.size() > std::max(lm_k, 3)) {
            const size_t tok = (size_t) hp.hc * hp.n_embd * sizeof(float);
            lm_chunk_b = ((size_t) TM * tok + 255) & ~(size_t) 255;
            const int lendable = cache_lendable(lm_chunk_b);
            static const double keep_gib = ssd_policy::ssd_env("LM_HOST_KEEP_GIB") ? std::atof(ssd_policy::ssd_env("LM_HOST_KEEP_GIB"))
                                                                                    : opt.resident_headroom_gib;
            const uint64_t avail = lm_mem_available(), keep = (uint64_t) (keep_gib * 1073741824.0);
            const uint64_t room = avail > keep ? avail - keep : 0;
            const int nck = (int) plan.size() + (pctl ? (int) pctl->cuts.size() : 0);
            const int kcap = std::min(nck, lm_host_max);
            // what a window of k chunks pins beside its rows, on each GPU that runs it: the copies of its running state
            // (Stage::lend) and, where the ring holds less than a layer's experts, the waves' staging (Stage::lm_wave_ensure:
            // all of it, for a GPU with no VRAM to spare)
            const auto host_extra = [&](int k, int r0, int r1) -> uint64_t {
                uint64_t b = 0;
                for (int si = 0; si < (has_g1 ? 2 : 1); ++si) {
                    const int r = si == 0 ? r0 : r1;
                    if (r < kMinRing) continue;
                    b += (uint64_t) (2 * k + 1) * ((stages[(size_t) si]->run_state_bytes() + 255) & ~(size_t) 255);
                    if (r < (int) hp.n_expert) {
                        const uint64_t hx = (uint64_t) k * (uint64_t) TM * (uint64_t) hp.ex() * sizeof(float);
                        b += hx + (m5_wave_gpu_accum_on() ? hx : hx * (uint64_t) hp.n_used);
                    }
                }
                return b;
            };
            int kw = 0, hr0 = 0, hr1 = 0;
            for (const int min_r1 : {320, 192, kMinRing}) {
                const int min_r0 = min_r1 >= 320 ? 320 : min_r1 >= 192 ? 256 : kMinRing;
                if (lm_host_env == 2 && nck >= 8) {
                    int half = std::min({(nck + 1) / 2, kcap, lendable / 2});
                    while (half >= 4) {
                        const int r0 = stage_ring(0, 3, half);
                        const int r1 = has_g1 ? stage_ring(1, 3, half) : (int) hp.n_expert;
                        if (r0 >= min_r0 && (!has_g1 || r1 >= min_r1)) break;
                        --half;
                    }
                    if (half >= 4 && (lm_k < 2 || (nck + half - 1) / half < (nck + lm_k - 1) / lm_k)) {
                        kw = half;
                        hr0 = stage_ring(0, 3, half);
                        hr1 = has_g1 ? stage_ring(1, 3, half) : 0;
                        lm_lend = true;
                        lm_dbl = true;
                        break;
                    }
                }
                for (int k = kcap; k > 3 && kw == 0; --k) {
                    const int r0 = stage_ring(0, 3, k);
                    const int r1 = has_g1 ? stage_ring(1, 3, k) : (int) hp.n_expert;
                    if (r0 < min_r0 || (has_g1 && r1 < min_r1)) continue;
                    if (k <= lendable) {
                        kw = k;
                        hr0 = r0;
                        hr1 = has_g1 ? r1 : 0;
                        lm_lend = true;
                    } else if ((uint64_t) k * (uint64_t) TM * tok + host_extra(k, r0, has_g1 ? r1 : 0) <= room) {
                        kw = k;
                        hr0 = r0;
                        hr1 = has_g1 ? r1 : 0;
                    }
                }
                if (kw > 0) break;
            }
            if (kw > lm_k && room_for(kw, has_g1 && hr1 >= kMinRing)) {
                const int prev_k = lm_k, prev_k1 = lm_k1, prev_r0 = lm_ring0, prev_r1 = lm_ring1;
                lm_k = 3;
                lm_w = kw;
                lm_ring0 = hr0;
                if (has_g1 && hr1 >= kMinRing) {
                    lm_k1 = 3;
                    lm_w1 = kw;
                    lm_ring1 = hr1;
                }
                if (lm_lend) {
                    lend_end.on = true;
                    const int nb = lm_dbl ? 2 * lm_w : lm_w;
                    if (cache_lend(nb, lm_chunk_b, lm_blk) < nb) {
                        cache_unlend();
                        lm_blk.clear();
                        lm_lend = false;
                        lm_dbl = false;
                        lend_end.on = false;
                        lm_k = prev_k;
                        lm_k1 = prev_k1;
                        lm_w = 0;
                        lm_w1 = 0;
                        lm_ring0 = prev_r0;
                        lm_ring1 = prev_r1;
                    }
                }
                if (lm_w > 0 && !lm_dbl && lm_w >= nck) {
                    std::lock_guard<std::mutex> lk(rio->mu);
                    rio->deep_cap = 3 * (int) hp.n_expert;
                    if (keep_done_lm && !keep_long_one) {
                        if (rio->long_now) {
                            rio->long_now = false;
                            rio->prefer_ge = -1;
                        }
                        stages[0]->one_piece = true;
                        if (has_g1 && lm_w1 >= nck) stages[1]->one_piece = true;
                    }
                }
            } else {
                lm_lend = false;
                lm_dbl = false;
            }
        }
        if (lm_w > 0 || lm_k > 0)
            fprintf(stderr, "strata-x: mistral5 layer-major: %zu chunks of up to %d tokens, windows of %d%s (GPU 0 ring %d, GPU 1 ring %d)\n",
                    plan.size(), TM, lm_w > 0 ? lm_w : lm_k, lm_w > 0 ? (lm_dbl ? " [LM_HOST=2]" : " [LM_HOST=1]") : "",
                    lm_ring0, lm_ring1);
        else
            fprintf(stderr, "strata-x: mistral5 layer-major: no window fits - %zu chunks of up to %d tokens, one by one\n", plan.size(), TM);
    }
    // moex (DSV41_BACKLOG #78), STRATA_DSV41_STOP_LAYERS=1 (and a layer-major window, whose copies it uses): a stop between a
    // chunk's layers (DeepSeek-V4.1 on two or more stages, a call the serving layer controls: never an image span, which is
    // read whole)
    stop_layers = (stop_env || lm_k > 0) && stop_can;
    // moex (#76): opt-in STRATA_DSV41_EG_FIRST=1, a layer-major call's engram reads first (Impl::eg_first).  Off: with the
    // record reads held while each fetch ran, the cold 44K read took 650.4 s against 204.5 s without (the drive in its slow
    // mode, 2026-10-21) - every read waited behind the slowest
    static const bool eg_first_env = std::getenv("STRATA_DSV41_EG_FIRST") && std::getenv("STRATA_DSV41_EG_FIRST")[0] == '1';
    eg_first = lm_k > 0 && eg && eg_first_env;
    struct EgFirstEnd {
        Engine::Impl& m;
        ~EgFirstEnd() { m.eg_first = false; }
    } eg_first_end{*this};
    // moex (DSV41_PLAN §64): opt-in STRATA_DSV41_EG_URGENT=1, any call's record reads held while a stage waits for its
    // chunk's engram rows (Impl::eg_urgent)
    static const bool eg_urgent_env = std::getenv("STRATA_DSV41_EG_URGENT") && std::getenv("STRATA_DSV41_EG_URGENT")[0] == '1';
    eg_urgent = eg && eg_urgent_env;
    // moex (DSV41_PLAN §30), opt-in STRATA_DSV41_TAIL_BATCH=1: the last stage defers the call's tails (two or more pieces, or
    // one piece on a 3+ chunk call when STRATA_DSV41_RING_KEEP=1 keeps layer 20 in its ring) to one run after its chunks, each
    // replayed layer streamed once for all of them (Stage::prompt_tails); with --draft-dspark, requires opt-in
    // STRATA_DSV41_TAIL_BATCH_DSPARK=1 (and all target layers in [replay_layer, n_layer]).  The lend gives it up without the room.
    static const bool tb_env = std::getenv("STRATA_DSV41_TAIL_BATCH") && std::getenv("STRATA_DSV41_TAIL_BATCH")[0] == '1';
    static const bool tb_dsp_env = std::getenv("STRATA_DSV41_TAIL_BATCH_DSPARK") && std::getenv("STRATA_DSV41_TAIL_BATCH_DSPARK")[0] == '1';
    static const bool rk_env = std::getenv("STRATA_DSV41_RING_KEEP") && std::getenv("STRATA_DSV41_RING_KEEP")[0] == '1';
    for (auto& gp : stages) {
        gp->tail_batch = false;
        gp->tail_cap = 0;
    }
    bool dsp_tail_ok = !dsp;
    if (tb_dsp_env && dsp && !dmtp && replay_layer >= 0) {
        dsp_tail_ok = true;
        for (int64_t tl : dsp->tl)
            if (tl < replay_layer || tl > hp.n_layer) dsp_tail_ok = false;
    }
    const bool nextn_on = mtp_on && !dsp && !dfl && !dfy && !ik_dsp;
    const bool single_ring_keep = rk_env && plan.size() >= 3 && !replay_ends.empty();
    if (tb_env && hp.v41 && replay_layer >= 0 && stages.size() >= 2 && pctl && dsp_tail_ok && !dfl && !dfy && !nextn_on &&
        (replay_ends.size() >= 2 || single_ring_keep) &&
        replay_layer >= stages.back()->lb && replay_layer < stages.back()->le) {
        int pieces = 0, rows = 0, at_cut = 0;
        size_t pj = 0;
        for (int c0 = 0; c0 < n; ++pj) {
            int T = pj < plan.size() ? plan[pj] : std::min(TM, n - c0);
            for (int64_t cut : pctl->cuts) {
                const int64_t rel = cut - pos0 - c0;
                if (rel > 0 && rel < T) T = (int) rel;
            }
            const int64_t p0 = pos0 + c0;
            const auto it = std::upper_bound(replay_ends.begin(), replay_ends.end(), p0);
            if (it != replay_ends.end() && *it - replay_tail - p0 < T) {
                ++pieces;
                rows += T - (int) std::clamp<int64_t>(*it - replay_tail - p0, 0, T);
                at_cut += p0 + T == *it;
            }
            c0 += T;
        }
        stages.back()->tail_batch = pieces >= 2 || (single_ring_keep && pieces >= 1);
        stages.back()->tail_cap = pieces;
        stages.back()->tail_rows_cap = rows;
        stages.back()->tail_snap_cap = at_cut;
    }
    const auto t_lend = clk::now();
    if (rio && rio->keep_on && lent_key.empty()) lent_key.assign((size_t) n_xl * hp.n_expert, 0);
    if (lend_buf_on()) lend_buf_begin_prompt();
    if (lend_persist_on() && stages.size() >= 2) {
        for (size_t si = 0; si < stages.size(); ++si) {
            stages[si]->lm_k = si == 0 ? lm_k : (si == 1 ? lm_k1 : 0);
            stages[si]->lm_win = si == 0 ? lm_w : (si == 1 ? lm_w1 : 0);
            stages[si]->lm_ring = si == 0 ? lm_ring0 : (si == 1 ? lm_ring1 : 0);
        }
        std::vector<std::string> lerrs(stages.size());
        std::vector<std::future<bool>> lfuts;
        lfuts.reserve(stages.size());
        for (size_t si = 0; si < stages.size(); ++si)
            lfuts.push_back(std::async(std::launch::async, [&, si] {
                Stage& g = *stages[si];
                const int gring = g.lm_k > 0 ? (g.lm_ring > 0 ? g.lm_ring : lm_ring) : ring;
                return g.lend(TM, sub, gring, lerrs[si]);
            }));
        bool lend_ok = true;
        for (size_t si = 0; si < stages.size(); ++si)
            if (!lfuts[si].get()) {
                if (lend_ok) err = lerrs[si];
                lend_ok = false;
            }
        reset_dev_cache();
        if (!lend_ok) {
            for (auto& g2 : stages) {
                g2->give_back_slots();
                g2->lm_k = 0;
                g2->lm_win = 0;
                g2->lm_ring = 0;
            }
            return false;
        }
    } else {
        for (size_t si = 0; si < stages.size(); ++si) {
            Stage& g = *stages[si];
            g.lm_k = si == 0 ? lm_k : (si == 1 ? lm_k1 : 0);
            g.lm_win = si == 0 ? lm_w : (si == 1 ? lm_w1 : 0);
            g.lm_ring = si == 0 ? lm_ring0 : (si == 1 ? lm_ring1 : 0);
            const int gring = g.lm_k > 0 ? (g.lm_ring > 0 ? g.lm_ring : lm_ring) : ring;
            if (!g.lend(TM, sub, gring, err)) {
                for (auto& g2 : stages) {
                    g2->give_back_slots();
                    g2->lm_k = 0;
                    g2->lm_win = 0;
                    g2->lm_ring = 0;
                }
                return false;
            }
        }
    }
    if (rio) rio->us_lend.fetch_add((int64_t) (ms_since(t_lend) * 1000.0), std::memory_order_relaxed);
    warm_lend();   // the lent experts without a RAM copy: read in while the chunks run, for the refill
    if (route_bias_prompt) route_pen_update();   // the opt-in prompt route bias: the residency after the lend
    const size_t row_bytes = (size_t) hp.hc * hp.n_embd * sizeof(float);
    const size_t pre_bytes = hp.v41 ? 24 * sizeof(float)
                           : (hp.arch == Arch::inkling2 && stages.size() >= 2)
                               ? (size_t) hp.ik_blocks_before(stages[0]->le) * (size_t) hp.n_embd * sizeof(float)
                               : 0;
    for (size_t si = 0; si + 1 < stages.size(); ++si) {   // the hand-off double buffers, a chunk's rows
        Stage& g = *stages[si];
        if (g.h_hand_rows < TM) {
            elastic_ensure_room(2ull * (size_t) TM * (row_bytes + pre_bytes));
            g.h_hand_rows = 0;
            for (float*& hb : g.h_hand) {
                host_free(hb);
                if (!(hb = static_cast<float*>(host_buf((size_t) TM * (row_bytes + pre_bytes))))) {
                    for (auto& g2 : stages) g2->give_back_slots();
                    return fail(err, "hand-off buffers (out of memory)");
                }
            }
            g.h_hand_rows = TM;
        }
    }
    if (lm_w > 0 && lm_lend) {   // (§63 step 2) the rows and engram rows of chunk c in lent block c
        Stage& g0 = *stages[0];
        const size_t bytes = (size_t) TM * (row_bytes + pre_bytes + (hp.v41 ? (size_t) hp.idx_topk * sizeof(int32_t) : 0) +
                                            (g0.cand_rows() ? lm_cand_row(*this) : 0));
        if (!g0.lmh_lent)
            for (uint8_t* hb : g0.lmh) host_free(hb);   // (a host window's own rows from an earlier call)
        g0.lmh.clear();
        g0.lmh_bytes = 0;
        g0.lmh_lent = true;
        const size_t eg_at = (bytes + 255) & ~(size_t) 255;
        for (uint8_t* b : lm_blk) {
            g0.lmh.push_back(b);
            if (eg) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, b + eg_at, 0) != cudaSuccess || !dp) {
                    cudaGetLastError();
                    for (auto& g2 : stages) g2->give_back_slots();
                    return fail(err, "a host window's engram rows: a lent block is not mapped on the GPU");
                }
                g0.egc.push_back(b + eg_at);
                g0.egc_d.push_back(static_cast<uint8_t*>(dp));
            }
        }
        g0.lmh_bytes = bytes;
        g0.egc_cap = TM;
    } else if (lm_w > 0) {   // moex (§63): each chunk of a host window its pinned rows - [R | pre-mix | top-k lists | candidate
        Stage& g0 = *stages[0];   // masks], T rows each: the first two the hand-off's layout, so the next stage reads them where
        const size_t bytes = (size_t) TM * (row_bytes + pre_bytes + (hp.v41 ? (size_t) hp.idx_topk * sizeof(int32_t) : 0) +   // they are
                                            (g0.cand_rows() ? lm_cand_row(*this) : 0));
        if (g0.lmh_lent) {   // (never: the call that lent them gave them back and cleared them)
            g0.lmh.clear();
            g0.lmh_lent = false;
        }
        if ((int) g0.lmh.size() < lm_w || g0.lmh_bytes < bytes) {
            for (uint8_t* hb : g0.lmh) host_free(hb);
            g0.lmh.assign((size_t) lm_w, nullptr);
            g0.lmh_bytes = 0;
            elastic_ensure_room((uint64_t) lm_w * bytes);
            for (uint8_t*& hb : g0.lmh)
                if (!(hb = static_cast<uint8_t*>(host_buf(bytes)))) {
                    for (uint8_t* p : g0.lmh) host_free(p);
                    g0.lmh.clear();
                    for (auto& g2 : stages) g2->give_back_slots();
                    return fail(err, "a host window's rows (out of memory)");
                }
            g0.lmh_bytes = bytes;
        }
    } else if (lm_k > 0) {   // moex (#76): a window's chunks handed on together - each chunk's rows a pinned buffer of its own: the
        Stage& g0 = *stages[0];   // chunk loop's two (unused in a layer-major call), then ones of the window's
        if ((int) g0.h_lm.size() < std::max(0, lm_k - 2) || g0.h_lm_rows < TM) {
            for (float* hb : g0.h_lm) host_free(hb);
            g0.h_lm.assign((size_t) std::max(0, lm_k - 2), nullptr);
            g0.h_lm_rows = 0;
            if (lm_k > 2) elastic_ensure_room((uint64_t) (lm_k - 2) * (size_t) TM * (row_bytes + pre_bytes));
            for (float*& hb : g0.h_lm)
                if (!(hb = static_cast<float*>(host_buf((size_t) TM * (row_bytes + pre_bytes))))) {
                    for (auto& g2 : stages) g2->give_back_slots();
                    return fail(err, "a layer-major window's hand-off buffers (out of memory)");
                }
            g0.h_lm_rows = TM;
        }
    }
    for (auto& gp : stages) {
        gp->st.prefill_chunk = TM;
        gp->st.prefill_ring = gp->lm_k > 0 ? (gp->lm_ring > 0 ? gp->lm_ring : lm_ring) : ring;
        gp->run_pos = pos0;   // moex (#78): every stage's running state is at the call's start
        gp->read_failed.store(0);   // (a call that was stopped can leave a mark that no check took: not this call's)
    }
    // moex (DSV41_BACKLOG #81), diagnostics on: a line every 20 s while a read of 4096 tokens or more runs - each GPU's chunk or
    // window, layer, stream and reads ahead, the window's engram fetches, the drive - so a read that stalls says where (the
    // statistics' line comes at its end, and only after a chunk is done)
    static const bool hb_quiet = std::getenv("STRATA_X_QUIET") && std::getenv("STRATA_X_QUIET")[0] == '1';
    std::atomic<bool> hb_stop{false};
    std::thread hb_th;
    struct HbJoin {
        std::atomic<bool>& s;
        std::thread& t;
        ~HbJoin() {
            s = true;
            if (t.joinable()) t.join();
        }
    } hb_join{hb_stop, hb_th};
    hb_win = -1;
    hb_eg_done = 0;
    hb_eg_queued = 0;
    for (auto& gp : stages) {
        gp->hb_il = -1;
        gp->hb_c = -1;
        gp->hb_issued = 0;
        gp->hb_total = 0;
        gp->hb_ahead = 0;
    }
    // moex (DSV41_PLAN §18): the call's progress lines (a read of 4096 tokens or more, under a PromptCtl with `work`): one as
    // each (chunk, layer) is done (pl_add), and one every 30 s while this process reads from storage - in the drive's slow
    // mode one layer can outlast the server's silence limit (300 s; the 670 s read of 2026-10-21 printed nothing), while an
    // engine that is stuck reads nothing and still meets it
    pl_on = pctl && pctl->work && n >= 4096;
    pl_done = 0;
    pl_total = (int64_t) plan.size() * hp.n_layer;
    const bool hb_on = !hb_quiet && n >= 4096;
    if (hb_on || pl_on)
        hb_th = std::thread([this, &hb_stop, n, lm_k, hb_on] {
            static const std::string disk = hb_disk_path(opt.pack);
            const auto t_start = clk::now();
            HbDisk d0 = hb_disk(disk);
            auto tp = clk::now();
            int64_t io0 = io_read_bytes();
            for (int tick = 1;; ++tick) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if (hb_stop.load()) break;
                if (pl_on && tick % 300 == 0) {   // 30 s
                    const int64_t io1 = io_read_bytes();
                    if (io1 > io0) pctl->work(std::min(pl_done.load(), pl_total), pl_total);
                    io0 = io1;
                }
                if (!hb_on || tick % 200 != 0) continue;   // the heartbeat: 20 s, diagnostics on
                const HbDisk d1 = hb_disk(disk);
                const double dt = ms_since(tp) / 1000.0;
                tp = clk::now();
                char drive[200] = "";
                if (d0.ok && d1.ok && dt > 0) {
                    auto ms32 = [](unsigned long long a, unsigned long long b) { return (double) ((b - a) & 0xffffffffull); };
                    const unsigned long long ios = d1.rd_ios - d0.rd_ios;
                    std::snprintf(drive, sizeof drive, "; the drive: %.0f MB/s, %.1f ms a request, busy %.0f%%, %llu in flight",
                                  (double) (d1.rd_sec - d0.rd_sec) * 512.0 / 1e6 / dt, ios ? ms32(d0.rd_ms, d1.rd_ms) / (double) ios : 0.0,
                                  100.0 * ms32(d0.io_ms, d1.io_ms) / (dt * 1e3), d1.in_flight);
                }
                d0 = d1;
                std::string gpus;
                for (const auto& gp : stages) {
                    char one[200];
                    std::snprintf(one, sizeof one, "; GPU %d at layer %d%s, its stream %zu of %zu records issued, %d read ahead", gp->dev,
                                  gp->hb_il.load(), gp->lm_k > 0 ? (" chunk " + std::to_string(gp->hb_c.load())).c_str() : "",
                                  gp->hb_issued.load(), gp->hb_total.load(), gp->hb_ahead.load());
                    gpus += one;
                }
                char eg[96] = "";
                if (lm_k > 0) std::snprintf(eg, sizeof eg, "; the engram rows: %d of %d chunks fetched", hb_eg_done.load(), hb_eg_queued.load());
                fprintf(stderr, "strata-x: prompt heartbeat at %.0f s (%d tokens): %s %d of %d%s%s%s\n", ms_since(t_start) / 1000.0, n,
                        lm_k > 0 ? "layer-major window" : "chunk", hb_win.load() + 1, hb_nwin.load(), gpus.c_str(), eg, drive);
            }
        });
    // Inkling 2 DSpark: ensure pinned prompt tap staging covers chunked ping-pong or double-buffered layer-major windows
    if (ik_dsp) {
        const int wk_cap = lm_k > 0 ? (lm_w > 0 ? lm_w : lm_k) : 1;
        const bool lm_tap_dbl = lm_k > 0 && stages.size() >= 2;
        for (auto& gp : stages) {
            const int need_slots = gp->last ? std::max(1, wk_cap) : std::max(2, (lm_tap_dbl ? 2 : 1) * wk_cap);
            if (!gp->ik_dspark_ensure_tap_host(need_slots, TM, err)) {
                for (auto& g2 : stages) g2->give_back_slots();
                return false;
            }
        }
    }
    const int pt_lvl = prefill_timing_level();
    double pt_lend_ms = 0;
    double pt_moe0[8] = {}, pt_wait0[8] = {};
    int64_t pt_str0[8] = {};
    if (pt_lvl > 0) {
        for (size_t i = 0; i < 8; ++i) g_pf_time[i] = {};
        for (size_t i = 0; i < std::min<size_t>(stages.size(), 8); ++i) {
            pt_moe0[i] = stages[i]->st.ms_prefill_moe;
            pt_wait0[i] = stages[i]->st.ms_prefill_wait;
            pt_str0[i] = stages[i]->st.streamed;
        }
        pt_lend_ms = ms_since(t_lend);
    }
    const auto t0 = clk::now();
    // stage si runs chunk c; hands its rows on and starts stage si + 1's run of the chunk on its own thread
    std::vector<std::future<bool>> next(stages.size());
    std::vector<std::string> errs(stages.size());
    std::vector<int> hb(stages.size(), 0);
    std::function<bool(size_t, const int32_t*, const float*, int, int64_t, int)> run =
        [&](size_t si, const int32_t* tk, const float* hin, int T, int64_t p0, int c0) -> bool {
        Stage& g = *stages[si];
        const int md = mode_of(T);   // a stage runs its chunks one after the other: its flags are this chunk's
        g.cpu_moe = md == 1;
        g.share = md == 2;
        if (si == 0) n_mode[md]++;
        const int n_next = g.last ? std::max(0, std::min(T, n_avail - c0 - 1)) : 0;
        g.dfl_par = hb[si];   // DFlash: this chunk's tails go to the hand-off buffer's twin
        if (ik_dsp) g.ikd.tap_slot = g.last ? 0 : hb[si];
        // Hy4-flash's Engram: the chunk's rows for this stage's layers, queued before its layers (toks: the whole prompt's)
        if (heg && !hy4_eg_chunk(g, toks + c0, p0, T, errs[si])) return false;
        const auto t_chunk_s = clk::now();
        if (!g.prompt_chunk(tk, hin, T, p0, g.last ? toks + c0 + 1 : nullptr, n_next, errs[si])) return false;
        if (pt_lvl > 0 && si < 8) g_pf_time[si].stage_wall_ms += ms_since(t_chunk_s);
        if (g.chunk_stopped) {   // moex (#78): a stop inside the chunk - no cut, no progress, nothing handed on
            pctl->stopped = true;
            return true;
        }
        if (pctl) {   // the serving layer: a checkpoint position this stage has reached, the whole pipeline's progress
            const int64_t pe = p0 + T;
            if (pctl->on_cut && !g.tail_batch && std::binary_search(pctl->cuts.begin(), pctl->cuts.end(), pe))   // (§30: the
                pctl->on_cut((int) si, pe);                                                                      // tails' run's)
            if (g.last) {
                pctl->done = pe;
                if (pctl->progress && !pctl->progress(pe)) pctl->stopped = true;
            }
        }
        if (si + 1 == stages.size()) return true;
        float* hbuf = g.h_hand[hb[si]];
        cudaMemcpyAsync(hbuf, g.R, (size_t) T * row_bytes, cudaMemcpyDeviceToHost, g.s);
        if (hp.v41 && pre_bytes)
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(hbuf) + (size_t) T * row_bytes, g.cpre, (size_t) T * pre_bytes,
                            cudaMemcpyDeviceToHost, g.s);
        else if (hp.arch == Arch::inkling2 && pre_bytes)
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(hbuf) + (size_t) T * row_bytes, g.ik_blk, (size_t) T * pre_bytes,
                            cudaMemcpyDeviceToHost, g.s);
        if (cudaStreamSynchronize(g.s) != cudaSuccess) {
            errs[si] = "the layer split's hand-off failed";
            return false;
        }
        if (next[si + 1].valid() && !next[si + 1].get()) return false;   // the next stage's previous chunk
        if (stop_layers && pctl->stopped.load()) return true;   // moex (#78): after a stop nothing more is handed on
        const float* fin = g.h_dfl[hb[si]];   // DFlash: this chunk's tails of this stage's target layers (null: none)
        const int g0_tap = hb[si];
        next[si + 1] = std::async(std::launch::async, [&, si, hbuf, fin, g0_tap, T, p0, c0] {
            stages[si + 1]->dfl_in = fin;
            if (ik_dsp) stages[si + 1]->ikd.tap_in_base = g0_tap;
            return run(si + 1, nullptr, hbuf, T, p0, c0);
        });
        hb[si] ^= 1;
        return true;
    };
    bool ok = true;
    size_t pi = 0;
    if (lm_k > 0) {   // moex (DSV41_BACKLOG #76): windows of lm_k chunks through the first stage, layer by layer
        struct Ck {
            int c0, T;
        };
        std::vector<Ck> cks;   // the chunks as the chunk loop below cuts them
        for (int c0 = 0; c0 < n; ++pi) {
            int T = pi < plan.size() ? plan[pi] : std::min(TM, n - c0);
            if (pctl)
                for (int64_t cut : pctl->cuts) {
                    const int64_t rel = cut - pos0 - c0;
                    if (rel > 0 && rel < T) T = (int) rel;
                }
            cks.push_back({c0, T});
            c0 += T;
        }
        Stage& g0 = *stages[0];
        // Pre-allocate deferred-tail gating buffers on the last stage before the window loop starts (while no async GPU 1 work
        // is in flight) so TAIL_AHEAD's pin_only check knows whether prompt_tails will actually gate or fall back to ungated.
        if (stages.back()->tail_batch && stages.back()->tail_cap > 0 && tail_gate_eligible(*stages.back(), false)) {
            Stage& gl = *stages.back();
            std::string lw_err;
            const int tail_tm = replay_tail > 0 ? std::min(TM, (int) replay_tail) : TM;
            if (!gl.lw_grow(gl.tail_cap, tail_tm, lw_err)) {
                cudaGetLastError();
                fprintf(stderr, "strata-x: the window gate's buffers for deferred tails (GPU %d): %s - tails stream ungated\n", gl.dev,
                        lw_err.c_str());
                gl.lw_off = true;
            }
            reset_dev_cache();
        }
        std::future<bool> s1;   // the next stage's run of the window before: its chunks one after the other
        static const bool deep_ring_env = ssd_policy::ssd_env_flag("DEEP_RING", false);
        int prev_deep_cap = 0, prev_deep_le = -1;
        bool deep_ring_active = false;
        if (deep_ring_env && rio && rio->keep_on) {
            std::lock_guard<std::mutex> lk(rio->mu);
            prev_deep_cap = rio->deep_cap;
            prev_deep_le = rio->deep_le;
            if (rio->deep_cap == 0) rio->deep_cap = (int) hp.n_expert;
            rio->deep_le = (int) g0.le;   // scope deep read-ahead budget to GPU 0's layer-major windows only
            deep_ring_active = true;
        }
        struct DeepRingEnd {
            Engine::Impl& m;
            bool active;
            int prev_cap, prev_le;
            ~DeepRingEnd() {
                if (active && m.rio) {
                    std::lock_guard<std::mutex> lk(m.rio->mu);
                    m.rio->deep_cap = prev_cap;
                    m.rio->deep_le = prev_le;
                }
            }
        } deep_ring_end{*this, deep_ring_active, prev_deep_cap, prev_deep_le};
        const size_t wk = (size_t) (lm_w > 0 ? lm_w : lm_k);   // (moex, §63: a host window's chunks)
        for (size_t a = 0; a < cks.size() && ok; a += wk) {
            if (pctl && (pctl->stopped.load() || (pctl->stop && pctl->stop()))) {
                pctl->stopped = true;
                break;
            }
            const size_t b = std::min(cks.size(), a + wk);
            hb_win = (int) (a / wk);
            hb_nwin = (int) ((cks.size() + wk - 1) / wk);
            std::vector<Stage::LmChunk> w;
            for (size_t i = a; i < b; ++i) {
                const int n_nx = stages.size() == 1 ? std::max(0, std::min(cks[i].T, n_avail - cks[i].c0 - 1)) : 0;
                w.push_back({toks + cks[i].c0, cks[i].T, pos0 + cks[i].c0, nullptr,
                             n_nx > 0 ? toks + cks[i].c0 + 1 : nullptr, n_nx});
            }
            g0.lm_next.clear();   // the next window (its engram rows fetched while this one runs)
            for (size_t i = b; i < std::min(cks.size(), b + wk); ++i)
                g0.lm_next.push_back({toks + cks[i].c0, cks[i].T, pos0 + cks[i].c0});
            set_dev(g0.dev);
            // moex (DSV41_PLAN §37), STRATA_DSV41_TAIL_AHEAD=1: the last window - the deferred tails' records read ahead meanwhile
            static const bool tail_ahead_env = std::getenv("STRATA_DSV41_TAIL_AHEAD") && std::getenv("STRATA_DSV41_TAIL_AHEAD")[0] == '1';
            g0.lm_release = false;
            g0.lm_release_dpin_only = false;
            if (deep_ring_active) {
                g0.lm_release = true;
                g0.lm_release_dpin_only = (b < cks.size());   // non-last windows release only deep pins (dpin), keeping ppin intact
            }
            if (tail_ahead_env && b == cks.size() && rio && rio->keep_on && stages.back()->tail_batch && replay_layer >= 0) {
                const Stage& gl = *stages.back();
                // When prompt_tails is gated with prompt route bias, keep TAIL_AHEAD pin-only: speculative reads of all
                // uncached tail experts read unrouted experts from SSD and evict warm prompt cache.  Matches prompt_tails'
                // exact gating condition (including lw_off fallback) so ungated tails keep normal read-ahead.
                const bool pin_only = route_bias_prompt && tail_gate_eligible(gl, false);
                const bool tail_opt = tail_lend_lm_on();
                const int64_t ta_l0 = (tail_opt && gl.keep_stride == 0 && replay_layer > gl.lb) ? gl.lb : replay_layer;
                tail_ahead_start(ta_l0, gl.le, pin_only, tail_opt);
                g0.lm_release = true;
                g0.lm_release_dpin_only = false;
            }
            // Opt-in STRATA_DSV41_ROUTE_BIAS_REFRESH=1: refresh GPU 0's prompt route-bias table before each window after the first
            // (changes routing and outputs; may vary across runs when concurrent GPU 1 evictions modify shared pools).
            if (a > 0 && route_bias_prompt && route_bias_refresh()) route_pen_update_range(g0.lb, g0.le);
            // (moex, §63) a host window's rows come back into the buffers the next stage reads the window before from: it finishes
            // that one first - with two sets (LM_HOST=2) the window before's are the other set's, and the next stage runs that
            // window while this one does
            const size_t hoff = lm_dbl ? ((a / wk) % 2) * wk : 0;
            const int tap_off = (ik_dsp && stages.size() >= 2) ? (int) (((a / wk) % 2) * wk) : 0;
            g0.lmh_off = (int) hoff;
            g0.lmh_wk = lm_dbl ? (int) wk : 0;
            if (ik_dsp) g0.ikd.tap_out_base = tap_off;
            if (lm_w > 0 && !lm_dbl && s1.valid() && !s1.get()) {
                ok = false;
                break;
            }
            const auto t_win0 = clk::now();
            const bool w_ok = g0.prompt_window(w, errs[0]);
            if (pt_lvl > 0) g_pf_time[0].stage_wall_ms += ms_since(t_win0);
            g0.lm_release = false;
            g0.lm_release_dpin_only = false;
            if (!w_ok) {
                ok = false;
                break;
            }
            if (g0.chunk_stopped) {
                if (pctl) pctl->stopped = true;
                break;
            }
            // the window's checkpoints: this stage's part from its copy of the state at each cut in it
            if (pctl)
                for (size_t i = a; i < b; ++i) {
                    const int64_t pe = pos0 + cks[i].c0 + cks[i].T;
                    if (!pctl->on_cut || !std::binary_search(pctl->cuts.begin(), pctl->cuts.end(), pe)) continue;
                    if (const Stage::RunSnap* r = g0.run_snap_at(pe)) {
                        g0.lm_snap_src = r->d;
                        g0.lm_snap_host = r->host;
                        pctl->on_cut(0, pe);
                        g0.lm_snap_src = nullptr;
                        g0.lm_snap_host = false;
                    }
                }
            if (stages.size() == 1) {
                if (pctl)
                    for (size_t i = a; i < b; ++i) {
                        const int64_t pe = pos0 + cks[i].c0 + cks[i].T;
                        pctl->done = pe;
                        if (pctl->progress && !pctl->progress(pe)) {
                            pctl->stopped = true;
                            break;
                        }
                    }
                continue;
            }
            // the hand-off: the next stage must be done with the window before (it reads the same buffers)
            if (s1.valid() && !s1.get()) {
                ok = false;
                break;
            }
            if (pctl && pctl->stopped.load()) break;
            const bool hostw = b - a > g0.lmw.size();   // (moex, §63: its rows came back to host memory in the hand-off's layout)
            auto hand = [&, hoff](size_t k) {   // chunk k of the window's buffer (a host call's: its host rows, whatever its size)
                return lm_w > 0 ? reinterpret_cast<float*>(g0.lmh[hoff + k]) : k < 2 ? g0.h_hand[k] : g0.h_lm[k - 2];
            };
            for (size_t i = a; i < b && !hostw; ++i) {
                const Stage::LmRows& rw = g0.lmw[i - a];
                float* hbuf = hand(i - a);
                cudaMemcpyAsync(hbuf, rw.R, (size_t) cks[i].T * row_bytes, cudaMemcpyDeviceToHost, g0.s);
                if (hp.v41 && pre_bytes)
                    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(hbuf) + (size_t) cks[i].T * row_bytes, rw.cpre,
                                    (size_t) cks[i].T * pre_bytes, cudaMemcpyDeviceToHost, g0.s);
                else if (hp.arch == Arch::inkling2 && pre_bytes)
                    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(hbuf) + (size_t) cks[i].T * row_bytes, rw.ik_blk,
                                    (size_t) cks[i].T * pre_bytes, cudaMemcpyDeviceToHost, g0.s);
            }
            if (cudaStreamSynchronize(g0.s) != cudaSuccess) {
                errs[0] = "the layer split's hand-off failed";
                ok = false;
                break;
            }
            if (stages[1]->lm_k > 0) {
                std::vector<Stage::LmChunk> w1;
                w1.reserve(b - a);
                for (size_t i = a; i < b; ++i) {
                    const int n_nx = std::max(0, std::min(cks[i].T, n_avail - cks[i].c0 - 1));
                    w1.push_back({nullptr, cks[i].T, pos0 + cks[i].c0, hand(i - a),
                                  n_nx > 0 ? toks + cks[i].c0 + 1 : nullptr, n_nx});
                }
                s1 = std::async(std::launch::async, [&, a, b, hoff, tap_off, w1 = std::move(w1)] {
                    Stage& g1 = *stages[1];
                    if (g1.lm_win > 0) {
                        g1.lmh = g0.lmh;
                        g1.lmh_bytes = g0.lmh_bytes;
                        g1.lmh_lent = true;
                        g1.lmh_off = (int) hoff;
                        g1.lmh_wk = lm_dbl ? (int) wk : 0;
                    }
                    if (ik_dsp) g1.ikd.tap_in_base = tap_off;
                    const auto t_win1 = clk::now();
                    if (!g1.prompt_window(w1, errs[1])) return false;
                    if (pt_lvl > 0) g_pf_time[1].stage_wall_ms += ms_since(t_win1);
                    if (g1.chunk_stopped) {
                        if (pctl) pctl->stopped = true;
                        return true;
                    }
                    if (pctl)
                        for (size_t i = a; i < b; ++i) {
                            const int64_t pe = pos0 + cks[i].c0 + cks[i].T;
                            if (pctl->on_cut && std::binary_search(pctl->cuts.begin(), pctl->cuts.end(), pe)) {
                                if (const Stage::RunSnap* r = g1.run_snap_at(pe)) {
                                    g1.lm_snap_src = r->d;
                                    g1.lm_snap_host = r->host;
                                    pctl->on_cut(1, pe);
                                    g1.lm_snap_src = nullptr;
                                    g1.lm_snap_host = false;
                                }
                            }
                            pctl->done = pe;
                            if (pctl->progress && !pctl->progress(pe)) {
                                pctl->stopped = true;
                                break;
                            }
                        }
                    return true;
                });
            } else {
                s1 = std::async(std::launch::async, [&, a, b, tap_off, hand] {
                    for (size_t i = a; i < b; ++i) {
                        if (ik_dsp) stages[1]->ikd.tap_in_base = tap_off + (int) (i - a);
                        if (!run(1, nullptr, hand(i - a), cks[i].T, pos0 + cks[i].c0, cks[i].c0)) return false;
                        if (pctl && pctl->stopped.load()) return true;
                    }
                    return true;
                });
            }
        }
        if (s1.valid() && !s1.get()) ok = false;
        g0.lm_next.clear();
        g0.eg_lm_drop();   // a fetch for a window this call did not read: waited out; no buffer names a window any more
        if (eg_first)
            fprintf(stderr, "strata-x: layer-major: the record reads waited %.1f s for the engram's (STRATA_DSV41_EG_FIRST)\n",
                    us_eg_first.exchange(0) / 1e6);
        if (rio && rio->deep_cap > 0)   // (§63)
            fprintf(stderr, "strata-x: layer-major, one window: its read-ahead took %lld cache slots past the share (at most %d "
                            "held)\n", (long long) rio->adm_deep.exchange(0), rio->deep_cap);
    }
    for (int c0 = 0; c0 < n && ok && lm_k == 0; ++pi) {
        int T = pi < plan.size() ? plan[pi] : std::min(TM, n - c0);
        if (pctl) {   // a chunk ends exactly at each checkpoint position (the plan's do); a stop ends the reading between chunks
            for (int64_t cut : pctl->cuts) {
                const int64_t rel = cut - pos0 - c0;
                if (rel > 0 && rel < T) T = (int) rel;
            }
            if (pctl->stopped.load() || (pctl->stop && pctl->stop())) {
                pctl->stopped = true;
                break;
            }
        }
        set_dev(stages[0]->dev);
        if (eg || heg) {   // moex (DSV41_BACKLOG #51; Hy4-flash 2026-11-19): the next chunk for stage 0's engram rows ahead (the plan's
                           // length: an upper bound)
            Stage& g0 = *stages[0];
            const int64_t nx = c0 + T;
            g0.eg_next_T = nx < n ? (int) std::min<int64_t>(pi + 1 < plan.size() ? plan[pi + 1] : TM, n - nx) : 0;
            g0.eg_next_toks = toks + nx;
            g0.eg_next_pos = pos0 + nx;
        }
        hb_win = (int) pi;
        hb_nwin = (int) plan.size();
        ok = run(0, toks + c0, nullptr, T, pos0 + c0, c0);
        c0 += T;
    }
    if (eg) {   // moex (#51): a fetch for a chunk this call did not read is waited out and dropped
        Stage& g0 = *stages[0];
        g0.eg_next_T = 0;
        if (g0.eg_nx.valid()) g0.eg_nx.get();
        g0.eg_nx_pos = -1;
        if (n >= 2048) {
            char held[160] = "";
            if (eg_urgent)
                std::snprintf(held, sizeof held, "; the record reads held %.1f s meanwhile (STRATA_DSV41_EG_URGENT)", us_eg_urgent.load() / 1e6);
            fprintf(stderr, "strata-x: prompt path: %d tokens waited %.1f s for their engram rows (%s)%s\n", n,
                    us_eg_wait.exchange(0) / 1e6, eg_ahead() ? "each chunk's fetched while the one before ran" : "fetched with each chunk",
                    held);
        } else {
            us_eg_wait.store(0);
        }
        us_eg_urgent.store(0);
    }
    // drain the chain
    for (size_t si = 1; si < stages.size(); ++si)
        if (next[si].valid() && !next[si].get()) ok = false;
    if (heg) {   // moex (2026-11-19): Hy4-flash's gatherings ahead into the row cache - any left (a stop, a cut) waited out and dropped
        stages[0]->eg_next_T = 0;
        std::lock_guard<std::mutex> lk(eg_pf_mu);
        for (auto* mp : {&eg_pf, &eg_pf0})
            for (auto& kv : *mp)
                if (kv.second.valid()) kv.second.wait();
        eg_pf.clear();
        eg_pf0.clear();
    }
    reset_dev_cache();
    for (auto& gp : stages) {
        cudaSetDevice(gp->dev);
        if (cudaStreamSynchronize(gp->s) != cudaSuccess) ok = false;
    }
    // moex (DSV41_PLAN §30): the last stage's deferred tails, then its checkpoints at the call's cuts (their state copies, the
    // replayed layers completed by the tails' run); a call stopped before or inside them keeps none of its cuts (a checkpoint
    // without every stage is not kept) and no exact state
    std::vector<uint8_t> early_refilled(stages.size(), 0);
    if (!stages.empty()) {
        Stage& gl = *stages.back();
        const int sl = (int) stages.size() - 1;
        if (ok && gl.tail_batch && !gl.tails.empty()) {
            // a call stopped among its chunks runs the tails it has (each piece's chunk finished its layers before replay_layer)
            // to the end first: the cuts it passed keep their checkpoints, as without the deferral; its live state goes
            const bool was_stopped = pctl->stopped.load();
            tail_ahead_stop();   // (moex, §37: the reads still queued promoted: the tails' run reads the records from the cache)
            if (tail_lend_lm_on() && gl.keep_stride == 0 && rio && rio->keep_on)
                for (int64_t il = gl.lb; il < replay_layer; ++il) prompt_keep_release(il);
            if (rio) {
                std::lock_guard<std::mutex> lk(rio->mu);
                rio->long_now = false;   // no later windows remain (also covers TAIL_AHEAD=0)
                rio->prefer_ge = -1;
            }
            if (route_bias_prompt && route_bias_refresh()) route_pen_update_range(replay_layer, gl.le);   // opt-in STRATA_DSV41_ROUTE_BIAS_REFRESH=1
            // Overlap earlier stages' (e.g. GPU 0) lent-slot refill H2D copies behind the last stage's deferred tails:
            // earlier stages already finished all chunks and own disjoint layers, VRAM slots, and streams.
            std::vector<std::future<void>> early_refill;
            if (!was_stopped && stages.size() >= 2) {
                early_refill.reserve(stages.size() - 1);
                for (size_t si = 0; si + 1 < stages.size(); ++si) {
                    if (stages[si]->lent > 0) {
                        early_refilled[si] = 1;
                        early_refill.push_back(std::async(std::launch::async, [p = stages[si].get()] { p->refill_issue(); }));
                    }
                }
            }
            set_dev(gl.dev);
            const auto t_tails = clk::now();
            bool ran = false;
            if (!gl.prompt_tails(errs[(size_t) sl], was_stopped)) ok = false;
            else ran = !gl.chunk_stopped;
            if (cudaStreamSynchronize(gl.s) != cudaSuccess) ok = false;
            for (auto& rf : early_refill) rf.get();
            fprintf(stderr, "strata-x: the deferred tails: %zu pieces through layers %lld-%lld in %.1f s (STRATA_DSV41_TAIL_BATCH)%s\n",
                    gl.tails.size(), (long long) replay_layer, (long long) gl.le - 1, ms_since(t_tails) / 1000.0,
                    was_stopped ? ", the call stopped: its cuts' checkpoints first" : "");
            if (ok && ran) {
                for (const Stage::TailRows& t : gl.tails)
                    if (t.snap && pctl->on_cut && std::binary_search(pctl->cuts.begin(), pctl->cuts.end(), t.cut)) {
                        snap_src = t.snap->d;
                        snap_src_si = sl;
                        pctl->on_cut(sl, t.cut);
                        snap_src = nullptr;
                        snap_src_si = -1;
                    }
            }
            if (ok && (was_stopped || !ran)) {   // the live state: the stop's way back (#78) went with the tails' loan
                pctl->stopped = true;
                pctl->torn = true;
                fprintf(stderr, "strata-x: a stop with deferred tails: the state is exact nowhere (the live tokens go; the next read "
                                "starts at a checkpoint)\n");
            }
        }
        gl.tail_batch = false;
        gl.tails.clear();
        reset_dev_cache();
    }
    // moex (DSV41_BACKLOG #78): after a stop every stage's running state goes back to where the last stage got - the start
    // of the chunk it did not finish, which each stage ahead of it kept (a stage that never got there keeps its own).  After
    // layer-major windows for every family and on one GPU too: a window's layers run past the position the call reports, and
    // its copies (Stage::lend) hold that position; before, only the families and GPU counts of stop_layers went back, and
    // the others' next request read on from a state ahead of its tokens
    const bool stopped_call = ok && pctl != nullptr && pctl->stopped.load();
    if (stopped_call && (stop_layers || lm_k > 0)) {
        const int64_t at = std::max<int64_t>(pos0, pctl->done);
        for (auto& gp : stages) {
            if (gp->run_pos == at) continue;
            cudaSetDevice(gp->dev);
            if (gp->run_snap_put(at)) {
                fprintf(stderr, "strata-x: after the stop, GPU %d's running state is back at %lld\n", gp->dev, (long long) at);
            } else {
                pctl->torn = true;
                fprintf(stderr, "strata-x: a stop inside a chunk: GPU %d kept no copy of its state at %lld - the state is exact "
                                "nowhere (the live tokens go)\n", gp->dev, (long long) at);
            }
            if (cudaStreamSynchronize(gp->s) != cudaSuccess) ok = false;
        }
    }
    // moex (§37): the tails' read-ahead ends before the refill reads the SSD cache's map without its lock - a call whose last
    // window stopped or failed never reached the tails' run, which stops it (the audit of 2026-10-24); a no-op when not running
    tail_ahead_stop();
    const auto t_refill = clk::now();
    std::vector<size_t> rem_refill;
    for (size_t si = 0; si < stages.size(); ++si)
        if (!early_refilled[si]) rem_refill.push_back(si);
    if (lend_persist_on() && rem_refill.size() >= 2) {
        std::vector<std::future<void>> rfuts;
        rfuts.reserve(rem_refill.size());
        for (size_t si : rem_refill)
            rfuts.push_back(std::async(std::launch::async, [p = stages[si].get()] { p->refill_issue(); }));
        for (auto& f : rfuts) f.get();
        reset_dev_cache();
    } else {
        for (size_t si : rem_refill) stages[si]->refill_issue();   // every remaining stage's copies queued, then waited for
    }
    // Wait for every stage's refill copies, release held SSD cache slots, then run one combined verify_slots() across all stages.
    std::vector<std::pair<int32_t, int32_t>> all_refilled;
    for (auto& gp : stages) {
        gp->refill_finish(false);
        all_refilled.insert(all_refilled.end(), gp->refilled.begin(), gp->refilled.end());
        gp->refilled.clear();
    }
    if (!all_refilled.empty()) {
        std::string verr;
        if (!verify_slots(all_refilled, false, verr)) fprintf(stderr, "strata-x: the refilled slots' check: %s\n", verr.c_str());
    }
    for (auto& gp : stages) {   // moex (#76): the window's buffers were the loan's
        gp->lm_k = 0;
        gp->lm_win = 0;
        gp->lm_ring = 0;
    }
    if (rio) rio->us_refill.fetch_add((int64_t) (ms_since(t_refill) * 1000.0), std::memory_order_relaxed);
    if (pt_lvl > 0) {
        const double pt_refill_ms = ms_since(t_refill);
        const double pt_total_ms = ms_since(t_all);
        fprintf(stderr, "strata-x: prefill timing (%d tok, %zu chunks, lm=%d/%d): total=%.1f ms lend=%.1f ms refill=%.1f ms\n",
                n, plan.size(), lm_k, lm_k1, pt_total_ms, pt_lend_ms, pt_refill_ms);
        for (size_t i = 0; i < std::min<size_t>(stages.size(), 8); ++i) {
            const Stage& g = *stages[i];
            const PrefillPhaseTiming& pt = g_pf_time[i];
            const double dmoe = g.st.ms_prefill_moe - pt_moe0[i];
            const double dwait = g.st.ms_prefill_wait - pt_wait0[i];
            const int64_t dstr = g.st.streamed - pt_str0[i];
            if (pt_lvl >= 2)
                fprintf(stderr,
                        "  GPU %d (L%lld..%lld): wall=%.1f ms | hca=%.1f ms (%d) dsa=%.1f ms (%d) ffn_in=%.1f ms moe=%.1f ms (wait=%.1f ms) dense=%.1f ms mix_out=%.1f ms | streamed=%lld lent=%lld\n",
                        g.dev, (long long) g.lb, (long long) g.le - 1, pt.stage_wall_ms, pt.attn_hca_ms, pt.attn_hca_n,
                        pt.attn_dsa_ms, pt.attn_dsa_n, pt.ffn_front_ms, pt.moe_ms, dwait, pt.dense_ms, pt.mix_out_ms,
                        (long long) dstr, (long long) g.st.lent_slots);
            else
                fprintf(stderr,
                        "  GPU %d (L%lld..%lld): wall=%.1f ms | moe_phase=%.1f ms (wait=%.1f ms) | streamed=%lld lent=%lld\n",
                        g.dev, (long long) g.lb, (long long) g.le - 1, pt.stage_wall_ms, dmoe, dwait,
                        (long long) dstr, (long long) g.st.lent_slots);
        }
    }
    reset_dev_cache();
    if (!ok) {
        for (const auto& e : errs)
            if (!e.empty()) return fail(err, e);
        return fail(err, "the prompt path failed");
    }
    stages[0]->st.ms_prefill += ms_since(t0);
    // the paths' costs (cpu_read_limit, share_limit): a token through the CPU-assisted read, a shared read, a chunk through the
    // stream
    const double ms = ms_since(t_all);
    const int nc = n_mode[0] + n_mode[1] + n_mode[2];   // a call whose chunks all took one mode measures it
    if (stopped_call || nc == 0) {   // moex (#78): a call cut short by a stop measures nothing, nor one of layer-major windows
    } else if (n_mode[1] == nc && n >= 128) {
        const double v = ms / n;
        cpu_ms_tok = cpu_ms_tok > 0.0 ? cpu_ms_tok + 0.3 * (v - cpu_ms_tok) : v;
    } else if (n_mode[2] == nc && n >= 32) {
        share_observe((double) n, ms);
    } else if (n_mode[0] == nc && nc == 1 && n <= 4096) {   // one small chunk: the stream's (nearly) fixed cost
        stream_chunk_ms = stream_chunk_ms > 0.0 ? stream_chunk_ms + 0.3 * (ms - stream_chunk_ms) : ms;
    }
    static const bool share_log = std::getenv("STRATA_X_SHARE_LOG") && std::getenv("STRATA_X_SHARE_LOG")[0] == '1';
    if (share_log) {
        EngineStats a;
        for (auto& gp : stages) {
            a.prefill_cpu_experts += gp->st.prefill_cpu_experts;
            a.prefill_share_experts += gp->st.prefill_share_experts;
        }
        {   // the experts in neither VRAM nor RAM (read from the GGUF when used), and the exchange blobs left
            int64_t file_only = 0;
            for (int64_t key = hp.n_dense * hp.n_expert; key < n_xl * hp.n_expert; ++key)
                if (hp.is_moe(key / hp.n_expert) && resident[(size_t) key] < 0 && (ram_off.empty() || ram_off[(size_t) key] < 0)) ++file_only;
            fprintf(stderr, "strata-x: experts in neither VRAM nor RAM: %lld; exchange blobs free: %zu\n", (long long) file_only,
                    xpool.size());
        }
        fprintf(stderr, "strata-x: read %d tokens in %.0f ms (%s) | share: limit %lld, links %s MB/s, pool %.0f MB/s a unit; "
                        "experts to the pool so far %lld of %lld\n",
                n, ms, [&] {
                    std::string t;
                    const char* nm[3] = {"stream", "CPU read", "shared"};
                    for (int i = 0; i < 3; ++i)
                        if (n_mode[i] > 0) t += (t.empty() ? "" : " + ") + std::to_string(n_mode[i].load()) + " " + nm[i];
                    return t;
                }().c_str(), (long long) share_limit(),
                [&] {
                    std::string t;
                    for (auto& gp : stages) t += (t.empty() ? "" : "/") + std::to_string((int) (gp->share_link / 1e3));
                    return t;
                }().c_str(),
                share_cpu_rate.load() / 1e3, (long long) a.prefill_cpu_experts, (long long) a.prefill_share_experts);
    }
    return true;
}

void Engine::Impl::share_observe(double n, double ms, double w) {
    constexpr double keep = 0.85;   // ~6 reads' memory: the depth a conversation reads at moves
    for (double& v : sh_fit) v *= keep;
    sh_fit[0] += w;
    sh_fit[1] += w * n;
    sh_fit[2] += w * n * n;
    sh_fit[3] += w * ms;
    sh_fit[4] += w * n * ms;
}

int64_t Engine::Impl::share_limit() const {
    // where a shared read of n tokens (a + b n) costs a streamed chunk.  The fit's priors: MiMo here, estimated 10-09 from the
    // link and pool speeds, on the slow side - ~5 s at 256 tokens, ~9 s at 2048 (every layer touches ~220 non-resident experts
    // once n is past ~100: their pool or copy time is the floor; the tokens add their attention and pool rows)
    constexpr double kN0 = 256.0, kMs0 = 5000.0, kN1 = 2048.0, kMs1 = 9000.0, kStreamChunkPrior = 12000.0;
    double f[5];
    for (int i = 0; i < 5; ++i) f[i] = sh_fit[i];
    const double wp = 0.3;   // the priors' weight: two observations' worth once the fit has decayed to a few reads
    f[0] += 2 * wp;
    f[1] += wp * (kN0 + kN1);
    f[2] += wp * (kN0 * kN0 + kN1 * kN1);
    f[3] += wp * (kMs0 + kMs1);
    f[4] += wp * (kN0 * kMs0 + kN1 * kMs1);
    const double det = f[0] * f[2] - f[1] * f[1];
    double b = det > 1e-9 ? (f[0] * f[4] - f[1] * f[3]) / det : (kMs1 - kMs0) / (kN1 - kN0);
    b = std::max(b, 0.1);   // a read never gets cheaper with more tokens
    const double a = (f[3] - b * f[1]) / f[0];
    // a streamed chunk: as measured (one small chunk through the stream), else the copies it makes - every non-resident
    // expert of every MoE layer - at the links' speeds the shared layers measured (copies bound it on this box: MiMo's
    // 86 GB at 6.3 / 8.1 GB/s = 12.2 s, its measured chunks ~12 s), else MiMo's measured chunk
    double sc = stream_chunk_ms;
    if (sc <= 0.0) {
        const int64_t E = hp.n_expert;
        double est = 0.0;
        for (const auto& gp : stages) {
            const Stage& g = *gp;
            if (g.share_link <= 0.0) {
                est = 0.0;
                break;
            }
            double bytes = 0.0;
            for (int64_t il = g.lb; il < g.le; ++il) {
                if (!hp.is_moe(il)) continue;
                int64_t nr = 0;
                for (int64_t e = 0; e < E; ++e) nr += resident[(size_t) (il * E + e)] < 0;
                bytes += (double) nr * (double) L[(size_t) il].fmt.bytes;
            }
            est += bytes / g.share_link;
        }
        sc = est > 0.0 ? est : kStreamChunkPrior;
    }
    return std::clamp<int64_t>((int64_t) ((sc - a) / b), 64, 8192);
}

int64_t Engine::Impl::cpu_read_limit() const {
    // where the CPU-assisted read of n tokens (~n x cpu_ms_tok) costs one small streamed chunk; until this process has
    // measured both, MiMo's on this box (10-08: the CPU read 25.7 ms a token over 8.4K tokens; a small chunk's stream ~12-14 s)
    constexpr double kCpuTokPrior = 25.7, kStreamChunkPrior = 12000.0;
    const double ct = cpu_ms_tok > 0.0 ? cpu_ms_tok : kCpuTokPrior, sc = stream_chunk_ms > 0.0 ? stream_chunk_ms : kStreamChunkPrior;
    return std::clamp<int64_t>((int64_t) (sc / ct), 64, 8192);
}

}  // namespace strata::x
