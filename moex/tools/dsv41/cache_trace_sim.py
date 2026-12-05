"""cache_trace_sim.py TRACE [POLICY,...] - replays a STRATA_DSV41_CACHE_TRACE file (DeepSeek-V4.1's SSD cache's events) against
replacement policies.

The trace is the engine's own sequence: every decode demand lookup (h hit / m miss), decode read-ahead (a; at the start also
STRATA_DSV41_CACHE_REFILL's reads), prompt lookup (q hit / Q read kept / b read not kept), prompt read-ahead (g), prompt hits
served from the lend buffer (L, skipped by cache replay), the inserts every policy takes as they come (W the warm fill - read at
the start, the same for every policy -, V a swap's victim, T a lent VRAM record), removals to VRAM (X), elastic Tier-2b evictions
(E, from watchdog or pre-alloc), failed reads (x), requests (R). A prompt read issued before its layer's routing
(STRATA_DSV41_FIRST_AHEAD / GATE_AHEAD) is a Q as a routed one is: the replay counts it as a use. Phase byte: 0 start, 1 prompt, 2 rest of a request, 3 between.

Each policy sees the same lookups and the same inserts; it decides what it keeps. A lookup of a key the policy does not
hold is a drive read. Per pool (the engine's size classes, TRACE.pools), capacity = the pool's slots; NAME*S scales every pool,
CAP_W=w,w,... each pool's bytes (the total kept); POOLS=1 prints each policy's reads by pool. A lent VRAM record the engine held
already (t) replays as one copied in (T). The trace's lookups are what the engine's routing asked for, and both route biases steer it to what the engine's cache held; the replay has no pins, no
KEEP_DONE and no spill into a larger pool's slots (each key stays in its layer's pool): a policy ranks here only roughly,
against the replay's own lru. A read-ahead (a / g) a policy would not keep is a read it does not make. The engine's A/B decides.

Policies:
  lru       insert what the engine inserted (m, a, Q, g; never b), evict least recently used - checks the replay against the engine
  lru_all   ... and keep b too (every read kept)
  slru25    a segmented LRU (probation 25% / protected; a use - not a read-ahead's first - promotes)
  2q        classic full 2Q: A1in FIFO 25%, A1out ghosts (50% of slots in keys), Am LRU; a miss whose key is a ghost goes to Am
  arc       ARC (Megiddo & Modha), per pool
  dprot     a decode demand miss goes protected (it was needed strongly: the route bias let it through), other reads probation
  lirsNN    LIRS (Jiang & Zhang) with NN% of a pool's slots for resident HIR records (01, 05, 10, 25), per pool: the warm fill
            by rank (each pool's coldest past its LIR size start in Q), a read-ahead in Q until its first use, a prompt's unkept
            read kept (10nb: not), an insert while Q is empty displacing S's bottom LIR record, S capped at 3 x the slots
  lru_noq   lru keeping no prompt read
  belady    Belady's MIN with bypass: evict (or do not keep) the record used again furthest ahead - a bound, needs the future
"""
import collections, heapq, os, sys
import numpy as np

path = sys.argv[1]
pols = sys.argv[2].split(",") if len(sys.argv) > 2 else ["lru", "lru_noq", "lru_all", "slru25", "2q", "arc", "lirs01", "lirs05", "lirs10", "belady"]
hdr = open(path + ".pools").read().split("\n")
if "v2" not in hdr[0].split():
    sys.exit(f"{path}.pools: not a trace this tool reads (no v2 on its first line)")
n_xl, n_exp, n_pools = map(int, hdr[0].split()[:3])
cap = [int(hdr[1 + i].split()[1]) for i in range(n_pools)]
stride = [int(hdr[1 + i].split()[0]) for i in range(n_pools)]
if os.environ.get("CAP_W"):   # each pool's bytes times its weight, the total bytes kept
    w = [float(x) for x in os.environ["CAP_W"].split(",")]
    tot_b = sum(c * st for c, st in zip(cap, stride))
    wb = [c * st * wi for c, st, wi in zip(cap, stride, w)]
    cap = [max(16, int(tot_b * b / sum(wb) / st)) for b, st in zip(wb, stride)]
    print("CAP_W:", cap)
layer_pool = list(map(int, hdr[1 + n_pools].split()))
raw = np.fromfile(path, dtype=np.uint8)
raw = raw[: raw.size // 8 * 8].reshape(-1, 8)
keys = raw[:, :4].copy().view(np.int32).ravel()
kind = raw[:, 4].tobytes().decode("latin-1")
phase = raw[:, 5].copy()
N = len(kind)
pool_of = lambda k: layer_pool[k // n_exp]   # noqa: E731
LOOK = set("hmqQbag")          # lookups (a / g: read-aheads - a lookup the engine made early)
DEMAND = set("hmqQb")
cnt = collections.Counter(kind)
eng_reads = sum(cnt[c] for c in "maQgb")
print(f"{path}: {N} events, pools {cap} ({sum(cap)} slots); kinds {dict(sorted(cnt.items()))}")
ph_name = {0: "start", 1: "prompt", 2: "decode", 3: "between"}
er = collections.Counter(int(phase[i]) for i in range(N) if kind[i] in "maQgb")
print(f"engine reads {eng_reads}: " + ", ".join(f"{ph_name[p]} {er[p]}" for p in sorted(er)))

# next use of each event's key (its next lookup, a read-ahead's too), for Belady - built only when it is asked for
INF = 1 << 60
nxt = np.full(N if any(pn.partition("*")[0] == "belady" for pn in pols) else 0, INF, dtype=np.int64)
last = {}
for i in range(len(nxt) - 1, -1, -1):
    k = int(keys[i])
    c = kind[i]
    if c in "RL":
        continue
    nxt[i] = last.get(k, INF)
    if c in LOOK:
        last[k] = i
W_POOL = collections.Counter(pool_of(int(keys[i])) for i in np.flatnonzero(raw[:, 4] == ord("W")))   # the warm fill by pool


class LRU:
    def __init__(s, cap, admit_b=False, admit_q=True):
        s.cap, s.d, s.admit_b, s.admit_q = cap, [collections.OrderedDict() for _ in cap], admit_b, admit_q

    def has(s, p, k):
        return k in s.d[p]

    def hit(s, p, k, c, i):
        s.d[p].move_to_end(k)

    def insert(s, p, k, c, i, read):
        if (c == "b" and not s.admit_b) or (c in "qQg" and not s.admit_q):
            return False
        d = s.d[p]
        if k in d:
            d.move_to_end(k)
            return
        if len(d) >= s.cap[p]:
            d.popitem(last=False)
        d[k] = 1

    def remove(s, p, k):
        s.d[p].pop(k, None)


class SLRU:   # a segmented LRU (no ghosts): probation share F; a use promotes (a read-ahead's first use does not)
    def __init__(s, cap, f=0.25, dprot=False):
        s.cap, s.f, s.dprot = cap, f, dprot
        s.prob = [collections.OrderedDict() for _ in cap]   # key -> fresh
        s.prot = [collections.OrderedDict() for _ in cap]

    def has(s, p, k):
        return k in s.prob[p] or k in s.prot[p]

    def hit(s, p, k, c, i):
        if k in s.prot[p]:
            s.prot[p].move_to_end(k)
            return
        fresh = s.prob[p][k]
        if s.dprot:   # dprot: hits refresh in place; only a decode demand miss's read goes protected
            s.prob[p].move_to_end(k)
            return
        if fresh:
            s.prob[p][k] = False
            s.prob[p].move_to_end(k)
        else:
            del s.prob[p][k]
            s.prot[p][k] = 1

    def _evict(s, p):
        if len(s.prob[p]) > s.f * s.cap[p] or not s.prot[p]:
            s.prob[p].popitem(last=False)
        else:
            s.prot[p].popitem(last=False)

    def insert(s, p, k, c, i, read):
        if c == "b":
            return
        if s.has(p, k):
            s.hit(p, k, c, i)
            return
        if len(s.prob[p]) + len(s.prot[p]) >= s.cap[p]:
            s._evict(p)
        if c in "WVT" or (s.dprot and c == "m"):
            s.prot[p][k] = 1
        else:
            s.prob[p][k] = c in "ag"

    def remove(s, p, k):
        s.prob[p].pop(k, None)
        s.prot[p].pop(k, None)


class TwoQ:   # Johnson & Shasha's full 2Q
    def __init__(s, cap, kin=0.25, kout=0.5):
        s.cap = cap
        s.kin = [max(1, int(kin * c)) for c in cap]
        s.kout = [max(1, int(kout * c)) for c in cap]
        s.a1in = [collections.OrderedDict() for _ in cap]
        s.a1out = [collections.OrderedDict() for _ in cap]
        s.am = [collections.OrderedDict() for _ in cap]

    def has(s, p, k):
        return k in s.am[p] or k in s.a1in[p]

    def hit(s, p, k, c, i):
        if k in s.am[p]:
            s.am[p].move_to_end(k)
        # a hit in A1in: no change (2Q's rule - correlated references)

    def _reclaim(s, p):
        if len(s.a1in[p]) + len(s.am[p]) < s.cap[p]:
            return
        if len(s.a1in[p]) > s.kin[p] or not s.am[p]:
            k, _ = s.a1in[p].popitem(last=False)
            s.a1out[p][k] = 1
            if len(s.a1out[p]) > s.kout[p]:
                s.a1out[p].popitem(last=False)
        else:
            s.am[p].popitem(last=False)

    def insert(s, p, k, c, i, read):
        if c == "b":
            return
        if s.has(p, k):
            s.hit(p, k, c, i)
            return
        s._reclaim(p)
        if c in "WVT":
            s.am[p][k] = 1
        elif k in s.a1out[p]:
            del s.a1out[p][k]
            s.am[p][k] = 1
        else:
            s.a1in[p][k] = 1

    def remove(s, p, k):
        s.a1in[p].pop(k, None)
        s.am[p].pop(k, None)


class ARC:
    def __init__(s, cap):
        s.c = cap
        s.p = [0.0 for _ in cap]
        s.t1 = [collections.OrderedDict() for _ in cap]
        s.t2 = [collections.OrderedDict() for _ in cap]
        s.b1 = [collections.OrderedDict() for _ in cap]
        s.b2 = [collections.OrderedDict() for _ in cap]

    def has(s, q, k):
        return k in s.t1[q] or k in s.t2[q]

    def hit(s, q, k, c, i):
        if k in s.t1[q]:
            del s.t1[q][k]
        else:
            del s.t2[q][k]
        s.t2[q][k] = 1

    def _replace(s, q, k):
        t1, t2, b1, b2 = s.t1[q], s.t2[q], s.b1[q], s.b2[q]
        if t1 and (len(t1) > s.p[q] or (k in b2 and len(t1) == s.p[q]) or not t2):
            x, _ = t1.popitem(last=False)
            b1[x] = 1
        elif t2:
            x, _ = t2.popitem(last=False)
            b2[x] = 1

    def insert(s, q, k, c, i, read):
        if c == "b":
            return
        if s.has(q, k):
            s.hit(q, k, c, i)
            return
        C = s.c[q]
        t1, t2, b1, b2 = s.t1[q], s.t2[q], s.b1[q], s.b2[q]
        if k in b1:
            s.p[q] = min(C, s.p[q] + max(len(b2) / max(len(b1), 1), 1))
            if len(t1) + len(t2) >= C:
                s._replace(q, k)
            del b1[k]
            t2[k] = 1
            return
        if k in b2:
            s.p[q] = max(0.0, s.p[q] - max(len(b1) / max(len(b2), 1), 1))
            if len(t1) + len(t2) >= C:
                s._replace(q, k)
            del b2[k]
            t2[k] = 1
            return
        if len(t1) + len(b1) >= C:
            if len(t1) < C:
                b1.popitem(last=False)
                if len(t1) + len(t2) >= C:
                    s._replace(q, k)
            else:
                t1.popitem(last=False)
        elif len(t1) + len(t2) + len(b1) + len(b2) >= C:
            if len(t1) + len(t2) + len(b1) + len(b2) >= 2 * C:
                (b2 if b2 else b1).popitem(last=False)
            if len(t1) + len(t2) >= C:
                s._replace(q, k)
        if c in "WVT":
            t2[k] = 1
        else:
            t1[k] = 1

    def remove(s, q, k):
        for d in (s.t1[q], s.t2[q]):
            d.pop(k, None)


class Belady:
    def __init__(s, cap, bypass=True):
        s.cap, s.bypass = cap, bypass
        s.nu = [dict() for _ in cap]      # key -> its next use
        s.h = [[] for _ in cap]           # max-heap of (-next use, key)

    def has(s, p, k):
        return k in s.nu[p]

    def _set(s, p, k, nu):
        s.nu[p][k] = nu
        heapq.heappush(s.h[p], (-nu, k))

    def hit(s, p, k, c, i):
        s._set(p, k, int(nxt[i]))

    def _top(s, p):
        h, nu = s.h[p], s.nu[p]
        while h:
            n, k = h[0]
            if nu.get(k) == -n:
                return k, -n
            heapq.heappop(h)
        return None, None

    def insert(s, p, k, c, i, read):
        n_i = int(nxt[i])
        if k in s.nu[p]:
            s._set(p, k, n_i)
            return
        if len(s.nu[p]) >= s.cap[p]:
            kt, nt = s._top(p)
            if s.bypass and n_i >= nt:
                return False   # used again later than every record held: not kept
            del s.nu[p][kt]
        s._set(p, k, n_i)

    def remove(s, p, k):
        s.nu[p].pop(k, None)


class LIRS:   # Jiang & Zhang 2002, per pool: LIR blocks (1 - f of the slots) + resident HIR (f); S the recency stack, Q the HIR queue
    def __init__(s, cap, f=0.01, admit_b=True, s_mult=3):
        s.cap, s.admit_b = cap, admit_b
        s.lh = [max(1, int(round(f * c))) for c in cap]
        s.ll = [c - h for c, h in zip(cap, s.lh)]
        s.S = [collections.OrderedDict() for _ in cap]   # bottom (oldest) first
        s.Q = [collections.OrderedDict() for _ in cap]   # front = next to evict
        s.st = [dict() for _ in cap]                     # key -> 'L' / 'H' (resident HIR) / 'N' (non-resident HIR in S)
        s.nl = [0 for _ in cap]
        s.smax = [s_mult * c for c in cap]
        s.nres = [collections.OrderedDict() for _ in cap]   # the non-resident HIR keys in S, oldest first (bounds S)
        nw = [W_POOL[p] for p in range(len(cap))]   # the warm fill (coldest first): each pool's coldest past its LIR size start HIR
        s.whir = [max(0, w - l) for w, l in zip(nw, s.ll)]

    def has(s, p, k):
        return s.st[p].get(k) in ("L", "H")

    def _prune(s, p):
        S, st = s.S[p], s.st[p]
        while S:
            b = next(iter(S))
            if st.get(b) == "L":
                break
            del S[b]
            if st.get(b) == "N":
                del st[b]
                s.nres[p].pop(b, None)

    def _demote_bottom(s, p):
        S, st = s.S[p], s.st[p]
        s._prune(p)
        if not S:
            return
        b = next(iter(S))
        del S[b]
        st[b] = "H"
        s.Q[p][b] = None
        s.nl[p] -= 1
        s._prune(p)

    def _bound(s, p):
        while len(s.S[p]) > s.smax[p] and s.nres[p]:
            k, _ = s.nres[p].popitem(last=False)
            s.S[p].pop(k, None)
            if s.st[p].get(k) == "N":
                del s.st[p][k]

    def hit(s, p, k, c, i):
        S, st = s.S[p], s.st[p]
        if st[k] == "L":
            was_bottom = next(iter(S)) == k
            S.move_to_end(k)
            if was_bottom:
                s._prune(p)
        else:   # a resident HIR block
            if k in S:
                S.move_to_end(k)
                st[k] = "L"
                del s.Q[p][k]
                s.nl[p] += 1
                if s.nl[p] > s.ll[p]:
                    s._demote_bottom(p)
            else:
                S[k] = None
                s.Q[p].move_to_end(k)

    def insert(s, p, k, c, i, read):
        if c == "b" and not s.admit_b:
            return
        S, st, Q = s.S[p], s.st[p], s.Q[p]
        if s.has(p, k):
            s.hit(p, k, c, i)
            return
        if s.nl[p] + len(Q) >= s.cap[p]:   # room: the front resident HIR block goes (stays in S as non-resident)
            if Q:
                v, _ = Q.popitem(last=False)
                if v in S:
                    st[v] = "N"
                    s.nres[p][v] = None
                else:
                    del st[v]
            else:   # (no resident HIR: the bottom LIR block goes)
                s._prune(p)
                v = next(iter(S))
                del S[v]
                del st[v]
                s.nl[p] -= 1
                s._prune(p)
        was_n = st.get(k) == "N"
        if was_n:
            s.nres[p].pop(k, None)
        if c in "ag":   # a read-ahead: in Q, S untouched - its first use is its access
            st[k] = "H"
            Q[k] = None
            return
        if c == "W":
            S[k] = None
            S.move_to_end(k)
            if s.whir[p] > 0:
                s.whir[p] -= 1
                st[k] = "H"
                Q[k] = None
                s._prune(p)
            else:
                st[k] = "L"
                s.nl[p] += 1
                if s.nl[p] > s.ll[p]:
                    s._demote_bottom(p)
            s._bound(p)
            return
        if s.nl[p] < s.ll[p]:   # warm-up (and the warm fill, coldest first): LIR
            st[k] = "L"
            S[k] = None
            S.move_to_end(k)
            s.nl[p] += 1
        elif was_n:   # its reuse came within S: a low inter-reference recency - LIR, the bottom LIR block demoted
            st[k] = "L"
            S.move_to_end(k)
            s.nl[p] += 1
            if s.nl[p] > s.ll[p]:
                s._demote_bottom(p)
        else:
            st[k] = "H"
            S[k] = None
            Q[k] = None
            s._prune(p)
        s._bound(p)

    def remove(s, p, k):
        S, st = s.S[p], s.st[p]
        x = st.get(k)
        if x == "L":   # (its key stays in S, non-resident)
            s.nl[p] -= 1
            st[k] = "N"
            s.nres[p][k] = None
            s._prune(p)
        elif x == "H":
            del s.Q[p][k]
            if k in S:
                st[k] = "N"
                s.nres[p][k] = None
            else:
                del st[k]


def run(name):
    base, _, sc = name.partition("*")   # NAME*S: every pool's capacity times S (the capacity curve)
    cp = [max(1, int(round(c * float(sc)))) for c in cap] if sc else cap
    P = {"lru": lambda: LRU(cp), "lru_all": lambda: LRU(cp, True), "lru_noq": lambda: LRU(cp, False, False), "slru25": lambda: SLRU(cp),
         "slru10": lambda: SLRU(cp, 0.10), "slru50": lambda: SLRU(cp, 0.50), "2q": lambda: TwoQ(cp),
         "arc": lambda: ARC(cp), "dprot": lambda: SLRU(cp, 0.25, True), "belady": lambda: Belady(cp),
         "lirs01": lambda: LIRS(cp, 0.01), "lirs05": lambda: LIRS(cp, 0.05), "lirs10": lambda: LIRS(cp, 0.10),
         "lirs10nb": lambda: LIRS(cp, 0.10, False), "lirs25": lambda: LIRS(cp, 0.25)}[base]()
    miss = collections.Counter()
    pmiss = collections.Counter()   # by pool (POOLS=1 prints it)
    for i in range(N):
        c = kind[i]
        if c in "RL":   # R: request marker; L: prompt hit served from lend_buf (does not touch SSD cache)
            continue
        k = int(keys[i])
        p = pool_of(k)
        if c in "XxE":   # X: VRAM/refill removal; x: failed read; E: elastic Tier-2b watchdog eviction
            P.remove(p, k)
            continue
        if c in "WVTt":   # inserts with no drive read (t: as T - the record comes from VRAM where the policy lacks it)
            P.insert(p, k, "T" if c == "t" else c, i, False)
            continue
        if c in LOOK:
            if P.has(p, k):
                if c in DEMAND or isinstance(P, Belady):   # (a read-ahead's hit is no use, as in the engine; Belady's next use moves on)
                    P.hit(p, k, c, i)
            elif P.insert(p, k, c, i, True) is not False or c not in "ag":   # (a read-ahead not kept: no read made)
                miss[int(phase[i])] += 1
                pmiss[p] += 1
    tot = sum(miss.values())
    if os.environ.get("POOLS"):
        print(f"  {name:10s} by pool: " + " ".join(f"{q}:{pmiss[q]}" for q in range(len(cap))), flush=True)
    print(f"  {name:10s} drive reads {tot:7d} ({100.0 * tot / max(eng_reads, 1) - 100:+6.1f}% vs the engine): " +
          ", ".join(f"{ph_name[q]} {miss[q]}" for q in sorted(miss)), flush=True)


for pn in pols:
    run(pn)
