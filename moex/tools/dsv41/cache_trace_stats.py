"""cache_trace_stats.py TRACE - what the SSD cache's drive reads were (a STRATA_DSV41_CACHE_TRACE: the cache's own - a VRAM fill's or
refill's read into staging is not traced): per key how often read, how concentrated
the repeats are, and each repeat's distance since the key's previous read (in drive reads, and in distinct keys used since -
the LRU stack distance: a repeat whose stack distance is below the cache's slots is one an LRU of that size would have kept,
which the engine's cache - its pins, its pools, its bounce reads not kept - gave up). The distance is over every pool at once,
against the sum of their slots (the pools themselves are separate size classes)."""
import collections, sys
import numpy as np
path = sys.argv[1]
hdr = open(path + ".pools").read().split("\n")
if "v2" not in hdr[0].split():
    sys.exit(f"{path}.pools: not a trace this tool reads (no v2 on its first line)")
n_xl, n_exp, n_pools = map(int, hdr[0].split()[:3])
cap = [int(hdr[1 + i].split()[1]) for i in range(n_pools)]
raw = np.fromfile(path, dtype=np.uint8)
raw = raw[: raw.size // 8 * 8].reshape(-1, 8)
keys = raw[:, :4].copy().view(np.int32).ravel()
kind = raw[:, 4]
phase = raw[:, 5]
READ = np.isin(kind, np.frombuffer(b"maQgb", dtype=np.uint8))
r_keys = keys[READ]
r_ph = phase[READ]
print(f"{path}: {READ.sum()} drive reads of {len(set(r_keys.tolist()))} distinct experts; slots {sum(cap)}")
if not READ.any():
    sys.exit(0)
cnt = collections.Counter(r_keys.tolist())
c = np.array(sorted(cnt.values(), reverse=True))
rep = c - 1
tot_rep = rep.sum()
for top in (100, 300, 1000, 3000):
    print(f"  the {top} most re-read experts: {100.0 * rep[:top].sum() / max(tot_rep, 1):.0f}% of the {tot_rep} repeats "
          f"(read {c[:top].min()}-{c[:top].max()} times each)")
# distances: per repeat read, reads since its previous read, and distinct keys used (any lookup) since its previous use
look = np.isin(kind, np.frombuffer(b"hmqQbagWVTt", dtype=np.uint8))
lk = keys[look]
lread = READ[look]
last_use, last_read = {}, {}
# stack distance via a Fenwick tree over lookup positions
n = len(lk)
bit = np.zeros(n + 1, dtype=np.int64)
def add(i, v):
    i += 1
    while i <= n:
        bit[i] += v
        i += i & -i
def pre(i):
    s = 0
    i += 1
    while i > 0:
        s += bit[i]
        i -= i & -i
    return s
sd, rd = [], []
nread = 0
for i in range(n):
    k = int(lk[i])
    if lread[i]:
        if k in last_use:
            j = last_use[k]
            sd.append(pre(i - 1) - pre(j))   # distinct keys used since its previous use
        if k in last_read:
            rd.append(nread - last_read[k])
        last_read[k] = nread
        nread += 1
    if k in last_use:
        add(last_use[k], -1)
    last_use[k] = i
    add(i, 1)
sd = np.array(sd)
S = sum(cap)
if not len(sd):
    print("  no repeat read")
    sys.exit(0)
print(f"  repeats with a previous use: {len(sd)}; their LRU stack distance (distinct experts used since): median {np.median(sd):.0f}, "
      f"p10 {np.percentile(sd, 10):.0f}, p90 {np.percentile(sd, 90):.0f}")
for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
    print(f"    under {f:.2f} x the slots ({int(f * S)}): {100.0 * (sd < f * S).mean():.0f}%")
rd = np.array(rd)
if len(rd):   # (a repeat whose earlier uses were all inserts or hits has no previous read)
    print(f"  repeats' drive reads since the expert's previous read: median {np.median(rd):.0f}, p10 {np.percentile(rd, 10):.0f}, p90 {np.percentile(rd, 90):.0f}")
