// moex/tools/dsv41/expert_io_test.cpp - ExpertIo's requests on a small file, by hand (no model, no GPU): the bytes of plain,
// two-phase and multi-extent reads (the aligned ones through O_DIRECT too, where the file system has it), and what p1_done may
// promise - the first phase's bytes have landed, and it does come ahead of the rest; without a first phase it comes with done; a
// request whose first phase failed is not ready before it is done, and one whose second phase failed ends with the error.
#include "expert_io.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

using dsv41::ExpertIo;
using dsv41::IoClass;

namespace {

int g_bad = 0;
void check(bool ok, const char* what, long long a = 0, long long b = 0) {
    if (ok) return;
    if (++g_bad <= 20) std::fprintf(stderr, "FAIL: %s (%lld, %lld)\n", what, a, b);
}

struct Buf {   // 4 KiB aligned, a guard page's worth of bytes behind it
    size_t n;
    uint8_t* p;
    explicit Buf(size_t n_) : n(n_), p(static_cast<uint8_t*>(std::aligned_alloc(4096, n_ + 4096))) {
        if (!p) std::exit(2);
        std::memset(p, 0xA5, n + 4096);
    }
    ~Buf() { std::free(p); }
    bool guard_ok() const {
        for (size_t i = n; i < n + 4096; ++i)
            if (p[i] != 0xA5) return false;
        return true;
    }
};

}  // namespace

int main() {
    constexpr size_t kFile = 12u << 20, kPiece = 64u << 10;
    std::vector<uint8_t> file(kFile);
    std::mt19937_64 rng(11);
    for (size_t i = 0; i < kFile; i += 8) {
        const uint64_t v = rng();
        std::memcpy(&file[i], &v, 8);
    }
    char name[] = "expert_io_test.XXXXXX";
    const int fd = ::mkstemp(name);
    if (fd < 0) {
        std::fprintf(stderr, "expert_io_test: cannot make a file in the working folder\n");
        return 2;
    }
    const int fd_direct = ::open(name, O_RDONLY | O_DIRECT | O_CLOEXEC);   // (-1 on a file system without it)
    ::unlink(name);
    for (size_t at = 0; at < kFile;) {
        const ssize_t w = ::pwrite(fd, file.data() + at, kFile - at, (off_t) at);
        if (w <= 0) return 2;
        at += (size_t) w;
    }
    ::fsync(fd);

    int early = 0;   // first phases seen landed while the rest was still being read
    for (const int threads : {1, 3, 8}) {
        ExpertIo io(threads, std::max(1, threads - 1), kPiece);
        // one extent, with and without a first phase, each length around the piece's and the 4 KiB cut's edges
        const uint64_t len = 6u << 20;
        for (const uint64_t p1 : {uint64_t(0), uint64_t(1), uint64_t(4096), uint64_t(4097), uint64_t(kPiece), uint64_t(kPiece + 1),
                                  uint64_t(3 * kPiece - 5), len - 1, len, len + 999999}) {
            for (const uint64_t off : {uint64_t(0), uint64_t(8192), uint64_t(5u << 20)}) {
                Buf b(len);
                auto h = io.submit(fd_direct >= 0 && off ? fd_direct : fd, off, len, b.p, IoClass::Demand, p1);
                const uint64_t cut = std::min<uint64_t>((p1 + 4095) & ~uint64_t(4095), len);
                for (;;) {   // done is read first: if it is not set yet, a p1_done seen after it came on its own
                    const bool done = h->done.load(std::memory_order_acquire), ready = h->p1_done.load(std::memory_order_acquire);
                    if (ready && !done) {
                        const bool still = !h->done.load(std::memory_order_acquire);
                        // a plain read's p1_done comes with done (one just after the other): every byte is there, the end first
                        if (p1 == 0)
                            check(std::memcmp(b.p + len - kPiece, &file[off + len - kPiece], kPiece) == 0 &&
                                      std::memcmp(b.p, &file[off], len) == 0,
                                  "a plain read's p1_done before its bytes", (long long) off);
                        else check(std::memcmp(b.p, &file[off], cut) == 0, "p1_done before its bytes", (long long) p1, (long long) off);
                        early += p1 != 0 && still;
                        break;
                    }
                    if (done) break;
                }
                io.wait(h);
                check(h->p1_done.load() && h->error.load() == 0, "a finished read", (long long) p1, h->error.load());
                check(std::memcmp(b.p, &file[off], len) == 0 && b.guard_ok(), "the bytes of a read", (long long) p1, (long long) off);
            }
        }
        // three extents (gate, up | down), the last one's head inside a sector
        for (const int p1_segs : {0, 2}) {
            const uint64_t a = 1u << 20, u = (1u << 20) + 512, d = 5u << 20;
            Buf b(a + u + d + 4096);
            ExpertIo::Seg seg[4];
            seg[0] = {512, a, b.p};
            seg[1] = {2u << 20, u, b.p + a};
            seg[2] = {(6u << 20) + 512, d, b.p + a + u + 100};   // (its first 100 bytes come from the sector before)
            seg[3] = {6u << 20, 512, nullptr};
            ExpertIo::Fix fix;
            fix.seg = 3;
            fix.dst = b.p + a + u;
            fix.skip = 412;
            fix.len = 100;
            auto h = io.submit(fd, seg, 4, &fix, IoClass::Ahead, p1_segs);
            const uint8_t started = 0;
            io.wait_any_ready(&h, &started, 1);
            if (!p1_segs) check(std::memcmp(b.p + a + u, &file[(6u << 20) + 412], 100 + d) == 0, "extents: a plain read ready before its bytes");
            check(std::memcmp(b.p, &file[512], a) == 0 && std::memcmp(b.p + a, &file[2u << 20], u) == 0, "extents: ready before its first phase's bytes");
            io.wait(h);
            check(std::memcmp(b.p, &file[512], a) == 0 && std::memcmp(b.p + a, &file[2u << 20], u) == 0 &&
                      std::memcmp(b.p + a + u, &file[(6u << 20) + 412], 100 + d) == 0 && h->error.load() == 0,
                  "the bytes of three extents", p1_segs);
        }
        // a first phase past the file's end: an error, and ready only once the whole request is done
        for (int rep = 0; rep < 20; ++rep) {
            Buf b(4u << 20);
            ExpertIo::Seg seg[2];
            seg[0] = {kFile + 4096, 4096, b.p};
            seg[1] = {0, 3u << 20, b.p + 4096};
            auto h = io.submit(fd, seg, 2, nullptr, IoClass::Demand, 1);
            const uint8_t started = 0;
            io.wait_any_ready(&h, &started, 1);
            check(h->done.load(), "a failed first phase was reported ready before the request was done");
            io.wait(h);
            check(h->error.load() != 0, "a read past the file's end without an error");
        }
        // ... and a good first phase whose rest lies past the end: its bytes may be used once it is ready, the request ends
        // with the error
        for (int rep = 0; rep < 20; ++rep) {
            Buf b(4u << 20);
            ExpertIo::Seg seg[2];
            seg[0] = {0, 1u << 20, b.p};
            seg[1] = {kFile + 4096, 4096, b.p + (1u << 20)};
            auto h = io.submit(fd, seg, 2, nullptr, IoClass::Demand, 1);
            const uint8_t started = 0;
            io.wait_any_ready(&h, &started, 1);
            if (h->p1_done.load() && !h->done.load())
                check(std::memcmp(b.p, &file[0], 1u << 20) == 0, "a first phase ready before its bytes, the rest failing");
            io.wait(h);
            check(h->done.load() && h->error.load() != 0, "a second phase past the file's end without an error");
        }
        // two requests: the one whose first phase was taken already is ready again only when done
        {
            Buf x(4u << 20), y(4u << 20);
            std::shared_ptr<ExpertIo::Request> hs[2] = {io.submit(fd, 0, 4u << 20, x.p, IoClass::Demand, 8192),
                                                        io.submit(fd, 4u << 20, 4u << 20, y.p, IoClass::Demand, 8192)};
            uint8_t started[2] = {0, 0};
            int fin = 0, steps = 0;
            bool gone[2] = {false, false};
            while (fin < 2 && ++steps < 100) {
                ExpertIo::Handle live[2];
                uint8_t st[2];
                int idx[2], n = 0;
                for (int i = 0; i < 2; ++i)
                    if (!gone[i]) { live[n] = hs[i]; st[n] = started[i]; idx[n++] = i; }
                const int i = idx[io.wait_any_ready(live, st, (size_t) n)];
                if (hs[i]->done.load()) { gone[i] = true; ++fin; }
                else { check(!started[i], "a first phase reported twice", i); started[i] = 1; }
            }
            check(fin == 2 && steps <= 4, "two two-phase reads in at most four steps", fin, steps);
            check(std::memcmp(x.p, &file[0], 4u << 20) == 0 && std::memcmp(y.p, &file[4u << 20], 4u << 20) == 0, "the bytes of both");
        }
        // cancelled and promoted requests complete
        {
            Buf x(4u << 20), y(4u << 20);
            auto h1 = io.submit(fd, 0, 4u << 20, x.p, IoClass::Background, 8192);
            auto h2 = io.submit(fd, 0, 4u << 20, y.p, IoClass::Sweep);
            io.cancel(h1);
            io.promote(h2);
            io.wait(h1);
            io.wait(h2);
            check(h1->p1_done.load() && h2->p1_done.load() && std::memcmp(y.p, &file[0], 4u << 20) == 0, "cancel and promote");
        }
    }
    check(early > 0, "no first phase ever came ahead of the rest");
    if (fd_direct >= 0) ::close(fd_direct);
    ::close(fd);
    std::printf("expert_io_test: %s (%d first phases seen ahead of the rest; O_DIRECT %s)\n", g_bad ? "FAILED" : "PASS", early,
                fd_direct >= 0 ? "too" : "not on this file system");
    return g_bad ? 1 : 0;
}
