// src/kernels/cpu/pool.cpp - P2.S3: the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/glu_act.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <immintrin.h>

#include <cstdio>
#include <cstdlib>
#include <numeric>   // std::gcd (moex, §40)
#include <stdexcept>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "pool_affinity_win.hpp"
#else
#include <pthread.h>
#include <sched.h>
#include "pool_affinity_linux.hpp"
#endif

namespace strata::kernels::cpu {

namespace {
std::atomic<int> g_host_core{(int) HostCore::First};
}  // namespace

void set_host_core(HostCore where) { g_host_core.store((int) where); }
HostCore host_core_setting() { return (HostCore) g_host_core.load(); }

static CpuTopology detect_cpu_topology_impl(bool skip_first, PoolAffinity affinity);

CpuTopology detect_cpu_topology(bool skip_first, PoolAffinity affinity) {
    CpuTopology topo = detect_cpu_topology_impl(skip_first, affinity);
    // --host-core last: the host takes the last core, the workers the others (the first included)
    if (skip_first && host_core_setting() == HostCore::Last && !topo.is_hybrid && topo.host_core >= 0 &&
        !topo.worker_cores.empty()) {
        const int last = topo.worker_cores.back();
        topo.worker_cores.pop_back();
        topo.worker_cores.insert(topo.worker_cores.begin(), topo.host_core);
        topo.host_core = last;
    }
    return topo;
}

int planned_host_core(PoolAffinity affinity) { return detect_cpu_topology(true, affinity).host_core; }

static CpuTopology detect_cpu_topology_impl(bool skip_first, PoolAffinity affinity) {
    CpuTopology topo;
#if defined(_WIN32)
    // Ask the OS rather than assuming a layout.  `hardware_concurrency()` returns LOGICAL processors, and on
    // every SMT machine half of them are siblings - pinning one worker to each of the first N would put two
    // workers on each physical core and halve the bandwidth the expert kernel is bound by.
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        // Preserve group identity even when detailed core topology is unavailable.
        const WORD groups = GetActiveProcessorGroupCount();
        for (WORD group = 0; group < groups; ++group) {
            const DWORD count = GetActiveProcessorCount(group);
            if (count == 0 || count == (DWORD) -1 || count > 64) continue;
            for (DWORD i = 0; i < count; ++i) topo.worker_cores.push_back((int) group * 64 + (int) i);
        }
        if (skip_first && !topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
        }
        return topo;
    }
    std::vector<char> buf(len);
    if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                                         (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        const char* p = buf.data();
        const char* end = p + len;
        struct CoreDesc {
            uint8_t efficiency = 0;
            bool has_smt = false;
            std::vector<int> lps;
        };
        std::vector<CoreDesc> descs;
        while (p < end) {
            const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
            if (e->Relationship == RelationProcessorCore) {
                CoreDesc cd;
                cd.efficiency = e->Processor.EfficiencyClass;
                cd.has_smt = (e->Processor.Flags & LTP_PC_SMT) != 0;
                for (WORD group = 0; group < e->Processor.GroupCount; ++group) {
                    const GROUP_AFFINITY& g = e->Processor.GroupMask[group];
                    for (int bit = 0; bit < 64; ++bit) {
                        if (g.Mask & (KAFFINITY(1) << bit)) {
                            cd.lps.push_back((int) (g.Group * 64 + bit));
                        }
                    }
                }
                if (!cd.lps.empty()) {
                    descs.push_back(std::move(cd));
                }
            }
            p += e->Size;
        }

        uint8_t min_eff = 255, max_eff = 0;
        for (const auto& c : descs) {
            min_eff = (std::min)(min_eff, c.efficiency);
            max_eff = (std::max)(max_eff, c.efficiency);
        }

        topo.is_hybrid = (max_eff > min_eff);
        if (topo.is_hybrid) {
            for (const auto& c : descs) {
                if (c.efficiency == max_eff) {
                    topo.p_cores++;
                    topo.p_threads += (int) c.lps.size();
                } else {
                    topo.e_cores++;
                }
            }
        } else {
            topo.p_cores = (int) descs.size();
            for (const auto& c : descs) topo.p_threads += (int) c.lps.size();
        }

        if (affinity == PoolAffinity::All || !topo.is_hybrid) {
            // #642 (from Hardin22's fork): on a hybrid CPU the P-cores first (the host takes the first of them), so a
            // pool smaller than the core count (setup's --pool-workers for a hybrid CPU) runs on the P-cores and the
            // first E-cores rather than on whatever the OS numbered first.  All cores alike: the order is unchanged.
            if (topo.is_hybrid)
                std::stable_sort(descs.begin(), descs.end(),
                                 [](const CoreDesc& x, const CoreDesc& y) { return x.efficiency > y.efficiency; });
            for (const auto& c : descs) topo.worker_cores.push_back(c.lps[0]);
            if (skip_first && !topo.worker_cores.empty()) {
                topo.host_core = topo.worker_cores.front();
                topo.worker_cores.erase(topo.worker_cores.begin());
            }
            return topo;
        }

        // Hybrid CPU with Auto or PCores affinity:
        // Prioritize Performance cores:
        // 1. Primary logical processor of each P-core (avoids SMT resource contention)
        // 2. SMT sibling logical processors of P-cores
        // 3. E-cores (only as overflow in Auto mode)
        std::vector<int> p_primaries;
        std::vector<int> p_siblings;
        std::vector<int> e_cores;

        for (const auto& c : descs) {
            if (c.efficiency == max_eff) {
                p_primaries.push_back(c.lps[0]);
                for (size_t s = 1; s < c.lps.size(); ++s) {
                    p_siblings.push_back(c.lps[s]);
                }
            } else {
                for (int lp : c.lps) e_cores.push_back(lp);
            }
        }

        if (skip_first && !p_primaries.empty()) {
            topo.host_core = p_primaries.front();
            p_primaries.erase(p_primaries.begin());
        }

        for (int cpu : p_primaries) topo.worker_cores.push_back(cpu);
        for (int cpu : p_siblings) topo.worker_cores.push_back(cpu);
        if (affinity != PoolAffinity::PCores) {
            for (int cpu : e_cores) topo.worker_cores.push_back(cpu);
        }
        return topo;
    }
#else
    // The logical CPUs this process may run on, ONE PER PHYSICAL CORE (issue #40): SMT siblings share a core's
    // load/store bandwidth, so a worker on each would put two workers on one core, as the Windows branch above
    // explains.  sysfs names each CPU's (package, core); the first allowed CPU of each pair is kept, so a taskset
    // that leaves out the first sibling still gets its core.  Without sysfs every allowed CPU counts, as before.
    auto topo_read = [](int cpu, const char* what) -> long {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
        long v = -1;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };
    auto cap_read = [](int cpu) -> long {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        long v = -1;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };

    // #798: a cpulist ("0-7,16") of one of the hybrid PMU's CPU sets: /sys/devices/cpu_core/cpus and cpu_atom/cpus
    auto cpulist_read = [](const char* path, std::vector<int>& out) -> bool {
        std::FILE* f = std::fopen(path, "r");
        if (!f) return false;
        char text[1024] = {0};
        const size_t n = std::fread(text, 1, sizeof text - 1, f);
        std::fclose(f);
        text[n] = '\0';
        for (const char* p = text; *p;) {
            char* end = nullptr;
            const long lo = std::strtol(p, &end, 10);
            if (end == p) break;
            long hi = lo;
            if (*end == '-') {
                p = end + 1;
                hi = std::strtol(p, &end, 10);
            }
            for (long c = lo; c <= hi && c < 4096; ++c) out.push_back((int) c);
            p = end;
            while (*p == ',' || *p == ' ' || *p == '\n')  ++p;
        }
        return !out.empty();
    };

    std::vector<int> allowed;
    std::vector<unsigned long> allowed_mask;
    if (detail::get_thread_affinity(allowed_mask, &allowed) != 0) {
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) allowed.push_back((int) i);
    }

    struct CoreLinux {
        int cpu = -1;
        long pkg = -1;
        long core = -1;
        long cap = -1;
        bool is_sibling = false;
    };
    std::vector<CoreLinux> all_cpus;
    std::vector<std::pair<long, long>> seen_phys;
    long max_cap = 0, min_cap = 1000000;

    for (int cpu : allowed) {
        CoreLinux cl;
        cl.cpu = cpu;
        cl.pkg = topo_read(cpu, "physical_package_id");
        cl.core = topo_read(cpu, "core_id");
        cl.cap = cap_read(cpu);
        if (cl.cap > 0) {
            max_cap = (std::max)(max_cap, cl.cap);
            min_cap = (std::min)(min_cap, cl.cap);
        }
        if (cl.pkg >= 0 && cl.core >= 0) {
            const std::pair<long, long> key{cl.pkg, cl.core};
            if (std::find(seen_phys.begin(), seen_phys.end(), key) != seen_phys.end()) {
                cl.is_sibling = true;
            } else {
                seen_phys.push_back(key);
            }
        }
        all_cpus.push_back(cl);
    }

    // #798: which CPUs are E-cores.  Intel's hybrid PMU lists them (cpu_atom/cpus beside cpu_core/cpus); without it a
    // CPU is an E-core when its capacity is under 90% of the largest.  Turbo Boost Max 3.0 gives the "favored"
    // P-cores a slightly higher capacity (1024 against 1012 on a Core Ultra 7 270K Plus): "capacity == the maximum"
    // counted 2 of its 8 P-cores and started 1 pool worker.
    std::vector<int> pmu_core, pmu_atom;
    const bool pmu = cpulist_read("/sys/devices/cpu_core/cpus", pmu_core) &&
                     cpulist_read("/sys/devices/cpu_atom/cpus", pmu_atom);
    auto is_e = [&](const CoreLinux& cl) {
        if (pmu) return std::find(pmu_atom.begin(), pmu_atom.end(), cl.cpu) != pmu_atom.end();
        return max_cap > 0 && cl.cap > 0 && cl.cap * 10 < max_cap * 9;
    };
    bool any_e = false, any_p = false;
    for (const auto& cl : all_cpus) (is_e(cl) ? any_e : any_p) = true;
    topo.is_hybrid = any_e && any_p;
    if (topo.is_hybrid) {
        for (const auto& cl : all_cpus) {
            if (!is_e(cl)) {
                if (!cl.is_sibling) topo.p_cores++;
                topo.p_threads++;
            } else {
                if (!cl.is_sibling) topo.e_cores++;
            }
        }
    } else {
        topo.p_cores = (int) seen_phys.size();
        topo.p_threads = (int) all_cpus.size();
    }

    if (affinity == PoolAffinity::All || !topo.is_hybrid) {
        if (topo.is_hybrid)   // #642: the P-cores first (see the Windows branch)
            std::stable_sort(all_cpus.begin(), all_cpus.end(),
                             [&](const CoreLinux& x, const CoreLinux& y) {
                                 return is_e(x) != is_e(y) ? !is_e(x) : x.cap > y.cap;
                             });
        for (const auto& cl : all_cpus) {
            if (!cl.is_sibling) topo.worker_cores.push_back(cl.cpu);
        }
        if (skip_first && !topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
        }
        // moex: STRATA_POOL_SMT=1 (an A/B knob) - the SMT siblings too, after the primaries, except the host core's: the
        // i-quant experts' rows are bound by their codebook lookups, which a second thread per core may overlap
        if (const char* e = std::getenv("STRATA_POOL_SMT"); e != nullptr && e[0] == '1' && !topo.is_hybrid) {
            long host_pkg = -1, host_core = -1;
            for (const auto& cl : all_cpus)
                if (cl.cpu == topo.host_core) host_pkg = cl.pkg, host_core = cl.core;
            for (const auto& cl : all_cpus)
                if (cl.is_sibling && !(cl.pkg == host_pkg && cl.core == host_core)) topo.worker_cores.push_back(cl.cpu);
        }
        return topo;
    }

    // Hybrid CPU on Linux:
    std::vector<int> p_primaries;
    std::vector<int> p_siblings;
    std::vector<int> e_cores;

    for (const auto& cl : all_cpus) {
        if (!is_e(cl)) {
            if (!cl.is_sibling) p_primaries.push_back(cl.cpu);
            else p_siblings.push_back(cl.cpu);
        } else {
            e_cores.push_back(cl.cpu);
        }
    }

    if (skip_first && !p_primaries.empty()) {
        topo.host_core = p_primaries.front();
        p_primaries.erase(p_primaries.begin());
    }

    for (int cpu : p_primaries) topo.worker_cores.push_back(cpu);
    for (int cpu : p_siblings) topo.worker_cores.push_back(cpu);
    if (affinity != PoolAffinity::PCores) {
        for (int cpu : e_cores) topo.worker_cores.push_back(cpu);
    }
    return topo;
#endif
    return topo;
}

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

namespace {

bool pin_this_thread(int core, [[maybe_unused]] int worker = -1) {
    if (core < 0) return false;
#if defined(_WIN32)
    return detail::set_thread_group_affinity(core, worker);
#else
    const int error = detail::pin_thread_to_cpu(core);
    if (error != 0)
        std::fprintf(stderr, "strata cpu pool: affinity for worker %d (CPU %d) failed: %d; previous affinity kept\n",
                     worker, core, error);
    return error == 0;
#endif
}

}  // namespace

ThreadAffinity pin_current_thread(int core) {
    if (core < 0) return {};
#if defined(_WIN32)
    ThreadAffinity previous;
    ULONG target = 0;
    if (!detail::get_thread_cpu_sets(previous.cpu_sets) || !detail::cpu_set_for_core(core, target) ||
        !SetThreadSelectedCpuSets(GetCurrentThread(), &target, 1)) {
        std::fprintf(stderr, "strata cpu pool: host CPU Set selection for processor %d failed: %lu; previous placement kept\n",
                     core, (unsigned long) GetLastError());
        return {};
    }
    previous.valid = true;
    return previous;
#else
    ThreadAffinity previous;
    int error = detail::get_thread_affinity(previous.mask);
    if (error == 0) error = detail::pin_thread_to_cpu(core);
    if (error != 0) {
        std::fprintf(stderr, "strata cpu pool: host affinity for CPU %d failed: %d; previous affinity kept\n", core, error);
        return {};
    }
    previous.valid = true;
    return previous;
#endif
}

void restore_thread_affinity(const ThreadAffinity& previous) {
    if (!previous.valid) return;
#if defined(_WIN32)
    // Clearing an originally empty selection restores process-default/all-group eligibility without
    // turning the caller's implicit Windows 11 affinity into an explicit single-group hard mask.
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), previous.cpu_sets.empty() ? nullptr : previous.cpu_sets.data(),
                                 (ULONG) previous.cpu_sets.size()))
        std::fprintf(stderr, "strata cpu pool: host CPU Set restoration failed: %lu\n",
                     (unsigned long) GetLastError());
#else
    const int error = detail::set_thread_affinity(previous.mask);
    if (error != 0)
        std::fprintf(stderr, "strata cpu pool: host affinity restoration failed: %d\n", error);
#endif
}

namespace {
std::atomic<const ExpertPool*> g_diag_pool{nullptr};
void diag_active_pool(std::FILE* f) {
    if (const ExpertPool* p = g_diag_pool.load()) p->diag(f);
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

void ExpertPool::diag(std::FILE* f) const {
    uint32_t nparked = 0;
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].s.load(std::memory_order_relaxed);
        if (s == kParked || s == kSleeping) ++nparked;
    }
    const uint32_t cl = std::min<uint32_t>(next_.load(std::memory_order_relaxed), (uint32_t) njobs_);
    std::fprintf(f, "  expert pool: epoch %llu, open %llu: %u of %d jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", (unsigned long long) epoch_.load(), (unsigned long long) open_epoch_.load(),
                 cl, njobs_, done_.load(), nparked, n_, sleepers_.load(), mode_);
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].s.load();
        if (s == kParked) std::fprintf(f, " w%d=parked", i);
        else if (s == kSleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == kBetween) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const int32_t hs = hstate_.load();
    const char* hn = hs == kIdle ? "idle" : hs == kWaitParked ? "waiting for the workers to park"
                   : hs == kWaitDone ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms_.load()));
}

ExpertPool::ExpertPool(int n_workers, bool pin, bool host_works, PoolAffinity affinity, int tasks)
    : tasks_(tasks), host_works_(host_works), affinity_(affinity), topo_(detect_cpu_topology(true, affinity)) {
    if (tasks < 0 || tasks > kMaxTasks) throw std::invalid_argument("expert pool tasks must be in 0..4096");
    if (const char* e = std::getenv("STRATA_POOL_SPIN_US"))   // a test knob; see kSpinBeforeSleep
        spin_before_sleep_ = std::chrono::microseconds((std::max)(0, std::atoi(e)));
    if (const char* e = std::getenv("STRATA_POOL_SPREAD"); e && e[0] == '1') spread_ = true;   // moex (§40)
    if (const char* e = std::getenv("STRATA_POOL_PIPELINE"); e && (e[0] == '1' || e[0] == '2')) {   // moex (DSV41_BACKLOG #94)
        pipeline_ = e[0] - '0';
        pipe_.reset(new PipeSlot[kMaxSplitMulti]);
    }
    if (n_workers > 0) {
        n_ = n_workers;
    } else if (topo_.is_hybrid && affinity_ != PoolAffinity::All) {
        n_ = (std::max)(1, topo_.p_cores - 1);
    } else {
        n_ = (int) topo_.worker_cores.size();
    }
    if (n_ < 1) n_ = 1;
    scratch_.resize((size_t) n_);
    wstate_.reset(new WorkerState[(size_t) n_]);
    for (int i = 0; i < n_; ++i) wstate_[(size_t) i].s.store(kParked);
    hstate_ms_.store(now_ms());
    g_diag_pool.store(this);
    strata::core::diag_pool_fn().store(&diag_active_pool);
    split_.resize((size_t) kMaxSplit);
    split_multi_.resize((size_t) kMaxSplitMulti);
    threads_.reserve((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        const int core = pin ? (i < (int) topo_.worker_cores.size() ? topo_.worker_cores[(size_t) i] : -1) : -1;
        threads_.emplace_back([this, i, core] {
            strata::aux_cpus::note_owned_thread();   // --aux-cpus never moves a worker
            pin_this_thread(core, i);
            worker(i);
        });
    }
}

ExpertPool::~ExpertPool() {
    const ExpertPool* self = this;
    g_diag_pool.compare_exchange_strong(self, nullptr);
    stop_.store(true, std::memory_order_release);
    // Bump the epoch so a PARKED worker notices the stop flag rather than sleeping through it.
    publish();
    for (auto& t : threads_) t.join();
}

void ExpertPool::publish() {
    // Both sides are seq_cst, and that is the whole lost-wakeup argument: a worker going to sleep does
    // `sleepers_++` and then reads `epoch_`, the host does `epoch_++` and then reads `sleepers_`.  In one total
    // order at least one of them sees the other's write - the worker sees the new epoch and does not sleep, or
    // the host sees the sleeper and notifies under the mutex the worker holds until it is inside `wait`.
    // On x86 the fetch_add is a locked xadd either way, so this costs the token path nothing.
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
}

void ExpertPool::worker(int id) {
    uint64_t seen = 0;
    for (;;) {
        std::chrono::steady_clock::time_point parked_at{};
        uint32_t spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            if (spins == 1024u) { parked_at = std::chrono::steady_clock::now(); continue; }
            if (std::chrono::steady_clock::now() - parked_at < spin_before_sleep_) continue;
            std::unique_lock<std::mutex> lk(sleep_mu_);
            wstate_[(size_t) id].s.store(kSleeping, std::memory_order_relaxed);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_relaxed);
            });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            wstate_[(size_t) id].s.store(kParked, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = epoch_.load(std::memory_order_acquire);
        // 64-bit Dekker gate (issue #29): publish kBetween on our private cache line (seq_cst), THEN check open_epoch_.
        // Host closes open_epoch_ to 0 (seq_cst) BEFORE scanning wstate_[i], so if we observe open_epoch_ == seen, the
        // host is guaranteed to wait for us to return to kParked before touching batch metadata for the next epoch.
        wstate_[(size_t) id].s.exchange(kBetween, std::memory_order_seq_cst);
        if (open_epoch_.load(std::memory_order_seq_cst) == seen)
            drain(id, scratch_[(size_t) id]);
        wstate_[(size_t) id].s.store(kParked, std::memory_order_release);
    }
}

int ExpertPool::claim() {
    const uint32_t i = next_.fetch_add(1, std::memory_order_relaxed);
    return i < (uint32_t) njobs_ ? (int) i : -1;
}

uint64_t ExpertPool::begin_batch(int n) {
    if (n < 0 || n > 0xffff) {
        std::fprintf(stderr, "strata: expert pool batch of %d jobs is out of range\n", n);
        std::abort();
    }
    done_.store(0, std::memory_order_relaxed);
    next_.store(0, std::memory_order_relaxed);
    const uint64_t e = epoch_.load(std::memory_order_relaxed) + 1;
    open_epoch_.store(e, std::memory_order_release);
    publish();
    return e;
}

void ExpertPool::close_and_wait_parked(const char* what) {
    open_epoch_.store(0, std::memory_order_seq_cst);
    wait_parked(what);
}

void ExpertPool::wait_parked(const char* what) {
    hstate_.store(kWaitParked, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    uint32_t spins = 0;
    std::chrono::steady_clock::time_point t0{};
    for (;;) {
        uint32_t nparked = 0;
        for (int i = 0; i < n_; ++i) {
            // seq_cst, the gate's fourth access (open_epoch_'s store above, the worker's exchange and its load): in their one
            // total order a worker that saw the batch open is seen here as kBetween.  A plain load on x86.
            const int32_t s = wstate_[(size_t) i].s.load(std::memory_order_seq_cst);
            if (s == kParked || s == kSleeping) ++nparked;
        }
        if (nparked == (uint32_t) n_) return;
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (spins == 1024u) t0 = now;
        else if (now - t0 > kStall) {
            std::fprintf(stderr, "strata: the CPU expert pool stalled %s (%u of %d workers parked) - stopping the engine "
                                 "so the server can start it again (issue #29)\n",
                         what, nparked, n_);
            strata::core::release_gpu_waits(stderr);   // #267: the GPU may be spinning on this layer's flag
            std::fflush(stderr);
            std::abort();
        }
    }
}

void ExpertPool::wait_done(int n) {
    hstate_.store(kWaitDone, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    uint32_t spins = 0, seen = 0;
    std::chrono::steady_clock::time_point t0{};
    for (;;) {
        const uint32_t d = done_.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) return;                                // `>=`: never a wait that an overshoot outlives
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (spins == 1024u || d != seen) { t0 = now; seen = d; }     // progress restarts the clock
        else if (now - t0 > kStall) {
            uint32_t nparked = 0;
            for (int i = 0; i < n_; ++i) {
                const int32_t s = wstate_[(size_t) i].s.load(std::memory_order_relaxed);
                if (s == kParked || s == kSleeping) ++nparked;
            }
            std::fprintf(stderr, "strata: the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked - "
                                 "stopping the engine so the server can start it again (issue #29)\n",
                         d, n, nparked, n_);
            strata::core::release_gpu_waits(stderr);   // #267
            std::fflush(stderr);
            std::abort();
        }
    }
}

void ExpertPool::drain(int id, ExpertScratch& scratch) {
    (void) id;
    struct PackGenGuard {
        bool active;
        explicit PackGenGuard(uint64_t g, bool on) : active(on) { if (active) native_act_pack_gen_set(g); }
        ~PackGenGuard() { if (active) native_act_pack_gen_set(0); }
    } pack_guard(pack_gen_.load(std::memory_order_acquire), mode_ == 5 || mode_ == 6 || mode_ == 8 || mode_ == 9);
    if (id < 0) hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    uint32_t local_done = 0;
    for (;;) {
        const int ci = claim();
        if (ci < 0) break;
        const uint32_t i = (uint32_t) ci;
        if (id >= 0) wstate_[(size_t) id].s.store(ci, std::memory_order_relaxed);
        else hstate_.store(ci, std::memory_order_relaxed);
        if (mode_ == 0) {
            const ExpertJob& j = jobs_[i];
            s2_expert_vnni_q(j.blob, *j.act, j.out, scratch);
        } else if (mode_ == 7) {   // moex (§35): run_tasks
            task_fn_(task_arg_, (int) i);
        } else if (mode_ == 1) {
            const int e = (int) i / parts_a_, part = (int) i % parts_a_;
            const int r0 = FF * part / parts_a_, r1 = FF * (part + 1) / parts_a_;
            s2_expert_gu_rows(jobs_[e].blob, *jobs_[e].act, split_[(size_t) e].ff, r0, r1);
        } else if (mode_ == 2) {
            const int e = (int) i / parts_b_, part = (int) i % parts_b_;
            const int r0 = H * part / parts_b_, r1 = H * (part + 1) / parts_b_;
            s2_expert_down_rows(jobs_[e].blob, split_[(size_t) e].a2, jobs_[e].out, r0, r1);
        } else if (mode_ == 9) {   // opt-in STRATA_POOL_PIPELINE=2: cache-line-aligned wave-of-4 expert-major slices
            if ((int64_t) i < mtasks_gu_) {
                const int per = (int) nfmt_->n_ff;
                const int nb_w = mtasks_gu_ / p_gu_;
                int e, ti;
                if (nb_w >= 4) {   // wave-of-4 spread: 4-expert DRAM bank ILP while letting early waves finish before down
                    const int wtasks = 4 * p_gu_;
                    const int w = (int) i / wtasks, wi = (int) i - w * wtasks;
                    const int e0 = w * 4, ew = std::min(4, nb_w - e0), wt = ew * p_gu_;
                    const int st = (ew == 4) ? mspread_gu_ : mspread_gu_last_;
                    const int gi = spread_ ? (int) ((int64_t) wi * st % wt) : wi;
                    e = e0 + gi / p_gu_;
                    ti = gi - (gi / p_gu_) * p_gu_;
                } else {   // nb <= 3: expert-major order with intra-expert spread so expert 0 finishes early
                    e = (int) i / p_gu_;
                    const int pt = (int) i - e * p_gu_;
                    ti = spread_ ? (int) ((int64_t) pt * mspread_gu_ % p_gu_) : pt;
                }
                const int r0 = ti * rpt_gu_;
                const int r1 = std::min(per, r0 + rpt_gu_);
                // Who quantizes an expert's rows is ONE decision for all of its tasks, so it comes from the task size, never
                // from this task's own rows: a last slice that happens to be aligned while the others are not would let its
                // task skip native_quant_expert with their rows still unquantized.  (n_ff is whole blocks in both cases:
                // native_nongated_fused_q8_ok and native_quant_h_slice_align ask for it, so every slice is.)
                const bool fused_q8 = (rpt_gu_ & 31) == 0 && native_nongated_fused_q8_ok(*nfmt_, mjobs_[e].nt);
                const int q8k_align = (!fused_q8 && !nfmt_->non_gated) ? native_quant_h_slice_align(*nfmt_) : 0;
                const bool slice_q8k = q8k_align > 0 && (rpt_gu_ % q8k_align) == 0;
                if (fused_q8) {
                    void* hq[MAXT];
                    for (int t = 0; t < mjobs_[e].nt; ++t) hq[t] = split_multi_[(size_t) e].hq[t];
                    native_nongated_rows_q8(*nfmt_, mjobs_[e].blob, mjobs_[e].nact, mjobs_[e].nt, hq, r0, r1);
                } else {
                    native_rows(5, e, r0, r1);
                    if (slice_q8k) {
                        const int nt = mjobs_[e].nt;
                        auto& sp = split_multi_[(size_t) e];
                        for (int t = 0; t < nt; ++t)
                            native_quant_h_slice(*nfmt_, sp.ff[t] + r0, sp.hq[t], r0, r1);
                    }
                }
                if (pipe_[(size_t) e].gu_left.fetch_sub(r1 - r0, std::memory_order_acq_rel) == r1 - r0) {
                    if (!fused_q8 && !slice_q8k) native_quant_expert(e);
                    pipe_[(size_t) e].dn_ready.store(1, std::memory_order_release);
                }
            } else {
                const int k = (int) ((int64_t) i - mtasks_gu_);
                const int per = (int) nfmt_->n_embd;
                const int nb_w = mtasks_dn_ / p_dn_;
                int e, ti;
                if (nb_w >= 4) {
                    const int wtasks = 4 * p_dn_;
                    const int w = k / wtasks, wi = k - w * wtasks;
                    const int e0 = w * 4, ew = std::min(4, nb_w - e0), wt = ew * p_dn_;
                    const int st = (ew == 4) ? mspread_dn_ : mspread_dn_last_;
                    const int gi = spread_ ? (int) ((int64_t) wi * st % wt) : wi;
                    e = e0 + gi / p_dn_;
                    ti = gi - (gi / p_dn_) * p_dn_;
                } else {
                    e = k / p_dn_;
                    const int pt = k - e * p_dn_;
                    ti = spread_ ? (int) ((int64_t) pt * mspread_dn_ % p_dn_) : pt;
                }
                const int r0 = ti * rpt_dn_;
                const int r1 = std::min(per, r0 + rpt_dn_);
                while (pipe_[(size_t) e].dn_ready.load(std::memory_order_acquire) == 0) _mm_pause();
                native_rows(6, e, r0, r1);
            }
        } else if (mode_ == 8) {   // moex (DSV41_BACKLOG #94): the merged batch - its gate/up tasks, then its down tasks
            if ((int64_t) i < mtasks_gu_) {
                const int per = (int) nfmt_->n_ff;
                const int64_t ti = spread_ ? (int64_t) i * mspread_gu_ % mtasks_gu_ : (int64_t) i;
                const int64_t g0 = mrows_gu_ * ti / mtasks_gu_, g1 = mrows_gu_ * (ti + 1) / mtasks_gu_;
                for (int64_t r = g0; r < g1;) {
                    const int e = (int) (r / per), r0 = (int) (r % per);
                    const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
                    native_rows(5, e, r0, r1);
                    // the task that brings the expert's rows in quantizes them: acq_rel, so it sees every other task's rows
                    if (pipe_[(size_t) e].gu_left.fetch_sub(r1 - r0, std::memory_order_acq_rel) == r1 - r0) {
                        native_quant_expert(e);
                        pipe_[(size_t) e].dn_ready.store(1, std::memory_order_release);
                    }
                    r += r1 - r0;
                }
            } else {   // (every gate/up task is claimed before any down task: each one waited for is already running)
                const int64_t k = (int64_t) i - mtasks_gu_;
                const int per = (int) nfmt_->n_embd;
                const int64_t ti = spread_ ? k * mspread_dn_ % mtasks_dn_ : k;
                const int64_t g0 = mrows_dn_ * ti / mtasks_dn_, g1 = mrows_dn_ * (ti + 1) / mtasks_dn_;
                for (int64_t r = g0; r < g1;) {
                    const int e = (int) (r / per), r0 = (int) (r % per);
                    const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
                    while (pipe_[(size_t) e].dn_ready.load(std::memory_order_acquire) == 0) _mm_pause();
                    native_rows(6, e, r0, r1);
                    r += r1 - r0;
                }
            }
        } else if (mode_ >= 5) {
            // plan v0.3 P6: native layers, 5 = gate/up rows, 6 = down rows (moex: the layer's own n_ff / n_embd)
            const int per = mode_ == 5 ? (int) nfmt_->n_ff : (int) nfmt_->n_embd;
            const int64_t ti = spread_ ? (int64_t) i * mspread_ % mtasks_ : (int64_t) i;   // moex (§40)
            const int64_t g0 = mrows_ * ti / mtasks_, g1 = mrows_ * (ti + 1) / mtasks_;
            for (int64_t r = g0; r < g1;) {
                const int e = (int) (r / per), r0 = (int) (r % per);
                const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
                native_rows(mode_, e, r0, r1);
                r += r1 - r0;
            }
        } else {
            // plan v0.3 P6: an equal range of the phase's rows across ALL its experts (a range may span two)
            const int per = mode_ == 3 ? FF : H;
            const int64_t g0 = mrows_ * (int64_t) i / mtasks_, g1 = mrows_ * (int64_t) (i + 1) / mtasks_;
            for (int64_t r = g0; r < g1;) {
                const int e = (int) (r / per), r0 = (int) (r % per);
                const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
                SplitBufMulti& sb = split_multi_[(size_t) e];
                if (mode_ == 3) {
                    float* ff[MAXT];
                    for (int t = 0; t < mjobs_[e].nt; ++t) ff[t] = sb.ff[t];
                    s2_expert_gu_rows_multi(mjobs_[e].blob, mjobs_[e].act, mjobs_[e].nt, ff, r0, r1);
                } else {
                    const ActQ* a2[MAXT];
                    for (int t = 0; t < mjobs_[e].nt; ++t) a2[t] = &split_multi_a2_[(size_t) e].a2[t];
                    s2_expert_down_rows_multi(mjobs_[e].blob, a2, mjobs_[e].nt, mjobs_[e].out, r0, r1);
                }
                r += r1 - r0;
            }
        }
        if ((++local_done & 7u) == 0) {
            done_.fetch_add(local_done, std::memory_order_release);
            local_done = 0;
        }
    }
    if (local_done) done_.fetch_add(local_done, std::memory_order_release);
}

namespace {
/// moex: whether a job's gate / up rows, or its down rows, run on upstream's Q2_0 kernels (q2_rows_any).  Those are for its own
/// pack: activations quantized for them (act - src/prefill/prefill.cpp fills it for such a layer), experts of FF rows, one blob.
/// strata-x fills nact alone, and its models have other widths and experts read in place: such a job's rows are native_gu_rows'
/// and native_down_rows', as for every other native type.
bool q2_gu_job(const NativeFmt& f, const ExpertJobMulti& j) {
    return q2_native_kernels(f.gu_type) && f.n_ff == FF && j.act[0] != nullptr && j.up == nullptr;
}
bool q2_down_job(const NativeFmt& f, const ExpertJobMulti& j) {
    return q2_native_kernels(f.d_type) && f.n_ff == FF && j.down == nullptr;
}
}  // namespace

/// moex (DSV41_BACKLOG #94): expert e's gate/up rows [r0, r1) (mode 5) or its down rows (6) - the native phases' work, shared
/// with the merged batch (mode 8)
void ExpertPool::native_rows(int mode, int e, int r0, int r1) {
    const int sb_idx = mslots_ ? mslots_[e] : e;
    SplitBufMulti& sb = split_multi_[(size_t) sb_idx];
    if (mode == 5 && q2_gu_job(*nfmt_, mjobs_[e]) && !nfmt_->mixed_gu() && !nfmt_->post_silu_clamp && !nfmt_->non_gated) {
        // a native Q2_0 pack: gate and up rows on the Q2_0 kernels, then SwiGLU
        thread_local float gbuf[MAXT][FF], ubuf[MAXT][FF];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
        const int nbk = (int) (nfmt_->n_embd / 64);
        q2_rows_any(mjobs_[e].blob, nfmt_->gu_row, nbk, mjobs_[e].act, mjobs_[e].nt, gp, r0, r1);
        q2_rows_any(mjobs_[e].blob + nfmt_->up_off, nfmt_->gu_row, nbk, mjobs_[e].act, mjobs_[e].nt, up, r0, r1);
        const float lim = nfmt_->swiglu_limit;   // moex: GLM's / DeepSeek-V4.1's clamp, as native_gu_rows' scalar path
        for (int t = 0; t < mjobs_[e].nt; ++t)
            for (int r = r0; r < r1; ++r) {
                float g = gbuf[t][r], u = ubuf[t][r];
                if (lim < 0.0f) {   // moex (ERNIE-5.5): SiTU-GLU
                    sb.ff[t][r] = strata::kernels::situ_glu(g, u);
                    continue;
                }
                if (lim > 0.0f) {
                    g = std::min(g, lim);
                    u = std::clamp(u, -lim, lim);
                }
                sb.ff[t][r] = (g / (1.f + std::exp(-g))) * u;
            }
    } else if (mode == 5) {
        float* ff[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) ff[t] = sb.ff[t];
        if (mjobs_[e].up) native_gu_rows_split(*nfmt_, mjobs_[e].blob, mjobs_[e].up, mjobs_[e].nact, mjobs_[e].nt, ff, r0, r1);
        else native_gu_rows(*nfmt_, mjobs_[e].blob, mjobs_[e].nact, mjobs_[e].nt, ff, r0, r1);
    } else if (q2_down_job(*nfmt_, mjobs_[e])) {
        // Q2_0 down (most IQ layers): the AVX-512 kernel, ggml-cpu has only a scalar one on x86
        const ActQ* a2[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) a2[t] = &split_multi_a2_[(size_t) sb_idx].a2[t];
        q2_rows_any(mjobs_[e].blob + nfmt_->down_off, nfmt_->d_row, (int) (nfmt_->n_ff / 64), a2,
                    mjobs_[e].nt, mjobs_[e].out, r0, r1);
    } else {
        const void* hq[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) hq[t] = sb.hq[t];
        if (mjobs_[e].down) native_down_rows_at(*nfmt_, mjobs_[e].down, hq, mjobs_[e].nt, mjobs_[e].out, r0, r1);
        else native_down_rows(*nfmt_, mjobs_[e].blob, hq, mjobs_[e].nt, mjobs_[e].out, r0, r1);
    }
}

/// moex (#94): expert e's SwiGLU rows quantized for its down rows - what run_split_multi_native's host does between the phases
void ExpertPool::native_quant_expert(int e) {
    const NativeFmt& f = *nfmt_;
    const int sb_idx = mslots_ ? mslots_[e] : e;
    for (int t = 0; t < mjobs_[e].nt; ++t)
        if (q2_down_job(f, mjobs_[e])) act_quant_any(split_multi_[(size_t) sb_idx].ff[t], FF, split_multi_a2_[(size_t) sb_idx].a2[t]);
        else native_quant_h(f, split_multi_[(size_t) sb_idx].ff[t], split_multi_[(size_t) sb_idx].hq[t]);
}

void ExpertPool::run_phase(int mode, int n_tasks) {
    mode_ = mode;
    njobs_ = n_tasks;
    (void) begin_batch(n_tasks);
    if (host_works_) drain(-1, host_scratch_);
    wait_done(n_tasks);
    close_and_wait_parked("after a phase");
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
}

void ExpertPool::run_split(ExpertJob* jobs, int n) {
    if (n <= 0) return;
    if (n > kMaxSplit || n_ == 1 || expert_oracle_q8_0_enabled()) { run(jobs, n); return; }
    const auto t0 = std::chrono::steady_clock::now();
    jobs_ = jobs;
    const int threads = n_ + (host_works_ ? 1 : 0);
    // about three tasks per thread in each phase, so the tail is short
    parts_a_ = (std::max)(1, (3 * threads + n - 1) / n);
    parts_b_ = parts_a_;
    run_phase(1, n * parts_a_);
    for (int e = 0; e < n; ++e) act_quant_q8_1(split_[(size_t) e].ff, FF, split_[(size_t) e].a2);
    run_phase(2, n * parts_b_);
    mode_ = 0;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int ExpertPool::phase_tasks(int64_t rows) const {
    return tasks_ == 0 ? 3 * (n_ + (host_works_ ? 1 : 0)) : (int) (std::min)(rows, (int64_t) tasks_);
}

void ExpertPool::run_split_multi(ExpertJobMulti* jobs, int n) {
    if (n <= 0) return;
    if (n > kMaxSplitMulti || expert_oracle_q8_0_enabled()) {
        // one token at a time through the single-token path (the oracle contract has no multi kernel)
        std::vector<ExpertJob> single;
        for (int e = 0; e < n; ++e)
            for (int t = 0; t < jobs[e].nt; ++t) {
                ExpertJob j;
                j.blob = jobs[e].blob;
                j.act = jobs[e].act[t];
                j.out = jobs[e].out[t];
                single.push_back(j);
            }
        for (size_t i = 0; i < single.size(); i += kMaxSplit)
            run_split(single.data() + i, (int) (std::min)((size_t) kMaxSplit, single.size() - i));
        return;
    }
    if (split_multi_a2_.size() < (size_t) kMaxSplitMulti) split_multi_a2_.resize((size_t) kMaxSplitMulti);
    const auto t0 = std::chrono::steady_clock::now();
    mjobs_ = jobs;
    mrows_ = (int64_t) n * FF;
    mtasks_ = phase_tasks(mrows_);
    run_phase(3, mtasks_);
    const auto t1 = std::chrono::steady_clock::now();
    for (int e = 0; e < n; ++e)
        for (int t = 0; t < jobs[e].nt; ++t)
            act_quant_q8_1(split_multi_[(size_t) e].ff[t], FF, split_multi_a2_[(size_t) e].a2[t]);
    const auto t2 = std::chrono::steady_clock::now();
    mrows_ = (int64_t) n * H;
    mtasks_ = phase_tasks(mrows_);
    run_phase(4, mtasks_);
    const auto t3 = std::chrono::steady_clock::now();
    ms_multi_gu += std::chrono::duration<double, std::milli>(t1 - t0).count();
    ms_multi_q += std::chrono::duration<double, std::milli>(t2 - t1).count();
    ms_multi_down += std::chrono::duration<double, std::milli>(t3 - t2).count();
    multi_bytes += (int64_t) n * (int64_t) BLOB;
    mode_ = 0;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ExpertPool::run_tasks(void (*fn)(void*, int), void* arg, int n) {
    if (n <= 0) return;
    if (n_ == 1 || n > 0xffff) {   // no workers (or more tasks than a batch holds): inline
        for (int i = 0; i < n; ++i) fn(arg, i);
        return;
    }
    task_fn_ = fn;
    task_arg_ = arg;
    run_phase(7, n);
    mode_ = 0;
    task_fn_ = nullptr;
    task_arg_ = nullptr;
}

namespace {
/// The next generation for the threads' packed activations (native_act_pack_gen), process-wide.  A thread finds a pack by
/// (generation, address), and the activation buffers keep their addresses from batch to batch, so every pool call whose
/// buffers may hold new contents takes a new one.
uint64_t next_pack_gen() {
    static std::atomic<uint64_t> gen{0};
    return gen.fetch_add(1, std::memory_order_relaxed) + 1;
}
}  // namespace

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n) {
    if (n <= 0) return;
    if (f.n_ff > kPoolMaxFF) {
        std::fprintf(stderr, "ExpertPool: an expert of %lld rows is wider than the pool's buffers (%d)\n",
                     (long long) f.n_ff, kPoolMaxFF);
        std::abort();
    }
    if (q2_native_kernels(f.d_type) && f.n_ff == FF && split_multi_a2_.size() < (size_t) kMaxSplitMulti)
        split_multi_a2_.resize((size_t) kMaxSplitMulti);
    const auto t0 = std::chrono::steady_clock::now();
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        mjobs_ = jobs + b0;
        nfmt_ = &f;
        pack_gen_.store(next_pack_gen(), std::memory_order_release);
        if (pipeline_ == 2) {   // opt-in STRATA_POOL_PIPELINE=2: cache-line-aligned wave-of-4 expert-major slices
            const int threads = n_ + (host_works_ ? 1 : 0);
            auto stride = [&](int tasks) {
                if (tasks <= 1) return 1;
                int st = (std::max)(1, tasks / (std::max)(1, threads));
                while (std::gcd(st, tasks) != 1) ++st;
                return st;
            };
            auto plan_per = [&](int64_t per, int& p_out, int& rpt_out, int force_align) {
                const int align = (force_align > 0 && per >= force_align && (per % force_align) == 0)
                                      ? force_align
                                      : ((per >= 32 && (per % 32) == 0 && nb >= 2)
                                             ? 32
                                             : ((per >= 16 && (per % 16) == 0) ? 16 : 1));
                // Keep per-expert slices aligned and cap task count on tiny nb=1..2 batches (e.g. DSpark misses)
                const int cap = (nb <= 2) ? (nb * (std::max)(threads * 3, 64)) : 512;
                const int target_total = tasks_ > 0 ? (std::min)(tasks_, cap) : (nb == 1 ? 64 : (std::min)(512, nb * 64));
                const int target_p = (std::max)(1, (target_total + nb - 1) / nb);
                int rpt = (int) ((per + target_p - 1) / target_p);
                rpt = ((rpt + align - 1) / align) * align;
                if (rpt < align) rpt = align;
                if (rpt > (int) per) rpt = (int) per;
                const int p = (int) ((per + rpt - 1) / rpt);
                p_out = p;
                rpt_out = rpt;
            };
            const int q8k_al = !f.non_gated ? native_quant_h_slice_align(f) : 0;
            const int gu_align = f.non_gated ? 32
                                             : ((q8k_al > 0 && nb * (f.n_ff / q8k_al) >= threads * 2) ? q8k_al : 0);
            plan_per(f.n_ff, p_gu_, rpt_gu_, gu_align);
            plan_per(f.n_embd, p_dn_, rpt_dn_, 0);
            mtasks_gu_ = nb * p_gu_;
            mtasks_dn_ = nb * p_dn_;
            const int rem = nb & 3;
            mspread_gu_ = spread_ ? stride(nb >= 4 ? 4 * p_gu_ : p_gu_) : 1;
            mspread_dn_ = spread_ ? stride(nb >= 4 ? 4 * p_dn_ : p_dn_) : 1;
            mspread_gu_last_ = (spread_ && nb >= 4 && rem > 0) ? stride(rem * p_gu_) : 1;
            mspread_dn_last_ = (spread_ && nb >= 4 && rem > 0) ? stride(rem * p_dn_) : 1;
            for (int e = 0; e < nb; ++e) {
                pipe_[(size_t) e].gu_left.store(f.n_ff, std::memory_order_relaxed);
                pipe_[(size_t) e].dn_ready.store(0, std::memory_order_relaxed);
            }
            const auto a = std::chrono::steady_clock::now();
            run_phase(9, mtasks_gu_ + mtasks_dn_);
            ms_multi_gu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            continue;
        }
        if (pipeline_ == 1) {   // moex (DSV41_BACKLOG #94): the two phases as one batch (mode 8), each expert's down rows when it is ready
            const int threads = n_ + (host_works_ ? 1 : 0);
            auto stride = [&](int tasks) {
                int st = (std::max)(1, tasks / (std::max)(1, threads));
                while (std::gcd(st, tasks) != 1) ++st;
                return st;
            };
            mrows_gu_ = (int64_t) nb * f.n_ff;
            mtasks_gu_ = phase_tasks(mrows_gu_);
            mrows_dn_ = (int64_t) nb * f.n_embd;
            mtasks_dn_ = phase_tasks(mrows_dn_);
            mspread_gu_ = spread_ ? stride(mtasks_gu_) : 1;
            mspread_dn_ = spread_ ? stride(mtasks_dn_) : 1;
            for (int e = 0; e < nb; ++e) {
                pipe_[(size_t) e].gu_left.store(f.n_ff, std::memory_order_relaxed);
                pipe_[(size_t) e].dn_ready.store(0, std::memory_order_relaxed);
            }
            const auto a = std::chrono::steady_clock::now();
            run_phase(8, mtasks_gu_ + mtasks_dn_);   // (begin_batch's release orders the counters before any claim)
            ms_multi_gu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            continue;
        }
        mrows_ = (int64_t) nb * f.n_ff;
        mtasks_ = phase_tasks(mrows_);
        if (spread_) {   // moex (§40): a stride ~ the tasks a thread gets, coprime with the task count
            const int threads = n_ + (host_works_ ? 1 : 0);
            int st = (std::max)(1, mtasks_ / (std::max)(1, threads));
            while (std::gcd(st, mtasks_) != 1) ++st;
            mspread_ = st;
        }
        const auto a = std::chrono::steady_clock::now();
        run_phase(5, mtasks_);
        const auto b = std::chrono::steady_clock::now();
        for (int e = 0; e < nb; ++e)
            for (int t = 0; t < mjobs_[e].nt; ++t)
                if (q2_down_job(f, mjobs_[e])) act_quant_any(split_multi_[(size_t) e].ff[t], FF, split_multi_a2_[(size_t) e].a2[t]);
                else native_quant_h(f, split_multi_[(size_t) e].ff[t], split_multi_[(size_t) e].hq[t]);
        const auto c = std::chrono::steady_clock::now();
        mrows_ = (int64_t) nb * f.n_embd;
        mtasks_ = phase_tasks(mrows_);
        if (spread_) {
            const int threads = n_ + (host_works_ ? 1 : 0);
            int st = (std::max)(1, mtasks_ / (std::max)(1, threads));
            while (std::gcd(st, mtasks_) != 1) ++st;
            mspread_ = st;
        }
        run_phase(6, mtasks_);
        const auto d = std::chrono::steady_clock::now();
        ms_multi_gu += std::chrono::duration<double, std::milli>(b - a).count();
        ms_multi_q += std::chrono::duration<double, std::milli>(c - b).count();
        ms_multi_down += std::chrono::duration<double, std::milli>(d - c).count();
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    mode_ = 0;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/// The split calls' limits: the row buffers are kMaxSplitMulti slots of kPoolMaxFF rows, and a job's slot is the caller's choice
static void check_split_batch(const char* what, const NativeFmt& f, int n, const int* slots) {
    bool ok = n <= ExpertPool::kMaxSplitMulti && f.n_ff <= kPoolMaxFF;
    for (int e = 0; ok && slots && e < n; ++e) ok = slots[e] >= 0 && slots[e] < ExpertPool::kMaxSplitMulti;
    if (ok) return;
    std::fprintf(stderr, "ExpertPool::%s: a batch of %d experts of %lld rows, or one of its slots, is out of bounds\n", what, n,
                 (long long) f.n_ff);
    std::abort();
}

void ExpertPool::run_split_multi_native_gu(const NativeFmt& f, ExpertJobMulti* jobs, int n, const int* slots) {
    if (n <= 0) return;
    check_split_batch("run_split_multi_native_gu", f, n, slots);
    if (q2_native_kernels(f.d_type) && f.n_ff == FF && split_multi_a2_.size() < (size_t) kMaxSplitMulti)
        split_multi_a2_.resize((size_t) kMaxSplitMulti);
    const auto t0 = std::chrono::steady_clock::now();
    mjobs_ = jobs;
    mslots_ = slots;
    nfmt_ = &f;
    pack_gen_.store(next_pack_gen(), std::memory_order_release);   // a new layer's activations at the last one's address
    mrows_ = (int64_t) n * f.n_ff;
    mtasks_ = phase_tasks(mrows_);
    if (spread_) {
        const int threads = n_ + (host_works_ ? 1 : 0);
        int st = (std::max)(1, mtasks_ / (std::max)(1, threads));
        while (std::gcd(st, mtasks_) != 1) ++st;
        mspread_ = st;
    }
    run_phase(5, mtasks_);
    const auto t1 = std::chrono::steady_clock::now();
    for (int e = 0; e < n; ++e) native_quant_expert(e);
    const auto t2 = std::chrono::steady_clock::now();
    mslots_ = nullptr;
    mode_ = 0;
    ms_multi_gu += std::chrono::duration<double, std::milli>(t1 - t0).count();
    ms_multi_q += std::chrono::duration<double, std::milli>(t2 - t1).count();
    ms_drain_ += std::chrono::duration<double, std::milli>(t2 - t0).count();
}

void ExpertPool::run_split_multi_native_dn(const NativeFmt& f, ExpertJobMulti* jobs, int n, const int* slots) {
    if (n <= 0) return;
    check_split_batch("run_split_multi_native_dn", f, n, slots);
    const auto t0 = std::chrono::steady_clock::now();
    mjobs_ = jobs;
    mslots_ = slots;
    nfmt_ = &f;
    pack_gen_.store(next_pack_gen(), std::memory_order_release);   // the slots' rows are new since any earlier batch read them
    mrows_ = (int64_t) n * f.n_embd;
    mtasks_ = phase_tasks(mrows_);
    if (spread_) {
        const int threads = n_ + (host_works_ ? 1 : 0);
        int st = (std::max)(1, mtasks_ / (std::max)(1, threads));
        while (std::gcd(st, mtasks_) != 1) ++st;
        mspread_ = st;
    }
    run_phase(6, mtasks_);
    const auto t1 = std::chrono::steady_clock::now();
    mslots_ = nullptr;
    mode_ = 0;
    ms_multi_down += std::chrono::duration<double, std::milli>(t1 - t0).count();
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    ms_drain_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void ExpertPool::run(ExpertJob* jobs, int n) {
    if (n <= 0) return;
    if (n_ == 1) {   // no workers: run inline, so a single-core machine still produces a token
        for (int i = 0; i < n; ++i) s2_expert_vnni_q(jobs[i].blob, *jobs[i].act, jobs[i].out, scratch_[0]);
        return;
    }
    // No worker is in the drain loop here: the batch before closed the gate and waited until all of them were
    // parked (close_and_wait_parked, below), so the publish in begin_batch is the only thing that can move one in.
    //
    // THE PHASES ARE TIMED SEPARATELY.  They were one number, which cannot distinguish a pool that is
    // slow at the WORK from one that is slow at the SYNCHRONISATION - and those need opposite fixes.
    const auto t_b = std::chrono::steady_clock::now();
    jobs_ = jobs;
    njobs_ = n;
    mode_ = 0;
    (void) begin_batch(n);   // done, next, open_epoch (release), then epoch: the batch is described first

    if (host_works_) {
        for (;;) {
            const int ci = claim();
            if (ci < 0) break;
            hstate_.store(ci, std::memory_order_relaxed);
            hstate_ms_.store(now_ms(), std::memory_order_relaxed);
            const ExpertJob& j = jobs_[ci];
            s2_expert_vnni_q(j.blob, *j.act, j.out, host_scratch_);
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    wait_done(n);
    const auto t_c = std::chrono::steady_clock::now();
    close_and_wait_parked("after a batch");
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    const auto t_d = std::chrono::steady_clock::now();

    ms_drain_ += std::chrono::duration<double, std::milli>(t_c - t_b).count();
    ms_repark_ += std::chrono::duration<double, std::milli>(t_d - t_c).count();
}

}  // namespace strata::kernels::cpu
