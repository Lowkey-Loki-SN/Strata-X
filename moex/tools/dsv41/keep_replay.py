#!/usr/bin/env python3
"""moex/tools/dsv41/keep_replay.py SEQ PROFILE - replay a lead sequence trace through a model of DeepSeek-V4.1's SSD tier under
the prompt bias, for the ways a short prompt could keep its drive reads.

SEQ is a STRATA_DSV41_LEAD_SEQ file (the prompt's chunks in order: each layer's chosen experts, flagged 1 chosen, 2 a lead over
0.3, 4 a lead over 1; take it with the prompt bias off). The model: the profile's first --vram experts in VRAM; a cache of
--slots-per-layer slots for each layer, pooled by record size as the engine pools them (--pools: the layers sharing a size;
the default is UD-Q2_K_XL's seven), warmed with the profile's next experts (the hottest the most recently used); a use of a
cached expert refreshes it (STRATA_DSV41_PROMPT_LRU); the prompt bias as a rule - an expert outside VRAM and the cache is read
from the drive when the chunk needs it by a lead over 0.3, else routed around. The rules for a read:
  none        today's (STRATA_DSV41_PROMPT_KEEP_SHARE 0): not kept (PROMPT_HOT's few left out)
  naive-stale every read kept in its pool's least recently used slot, the bias table the prompt's start's (KEEP_SHARE=1)
  naive-live  the same, the bias table following the evictions (an evicted expert routed around unless needed strongly)
  done-layers kept only in a slot of a layer the chunk has finished and did not use (STRATA_DSV41_PROMPT_KEEP_DONE=1)
Prints each rule's drive reads a chunk and their mean from the 2nd. A model, not the engine: no decode, no VRAM swaps, no
quarter-pool cap, no spill into a pool of larger slots, the hot rule (PROMPT_HOT) left out, no RAM copy (with one, its experts
would count as drive reads here); checked against the engine's own counts on a config with no RAM copy. The stages' chunks are
paired in turn, which holds for a trace of one-chunk text calls (soak.py's follow-ups): the diagnostic skips picture batches,
a tail pass adds records to its call's last chunk, a layer-major window runs each layer across its chunks, and a call whose
layer loop stops before a stage's layers (bounded replay's cone) writes none for that stage, so a trace with those pairs
wrongly."""
import argparse
import sys
from collections import OrderedDict

import numpy as np


def load_seq(path):
    """The prompt's chunks in order, each [(layer, [(expert, flags)])]: a record's first int is layer | stage << 16; each stage's
    records split into chunks where its layer goes down, then the stages' chunks paired in turn (a call of several chunks runs
    its stages on different chunks at once, so their records interleave in the file)."""
    raw = np.fromfile(path, dtype=np.int32)
    per = {}   # stage -> [chunk]
    last = {}
    i = 0
    while i + 3 <= len(raw):
        w, _t, n = int(raw[i]), int(raw[i + 1]), int(raw[i + 2])
        if n < 0 or i + 3 + n > len(raw):
            raise SystemExit(f"{path}: a record runs past the file's end at int {i} (a trace cut short?)")
        il, st = w & 0xFFFF, w >> 16
        ent = raw[i + 3:i + 3 + n]
        i += 3 + n
        if il <= last.get(st, 1 << 30):   # (a stage's layers come in order: a lower layer starts its next chunk)
            per.setdefault(st, []).append([])
        per[st][-1].append((il, [(int(v) & 0xFFFF, int(v) >> 16) for v in ent]))
        last[st] = il
    stages = sorted(per)
    n_chunks = max((len(per[s]) for s in stages), default=0)
    return [[rec for s in stages if c < len(per[s]) for rec in per[s][c]] for c in range(n_chunks)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("seq")
    ap.add_argument("profile")
    ap.add_argument("--vram", type=int, default=2207, help="the experts the engine placed in VRAM (its start line)")
    ap.add_argument("--slots-per-layer", type=int, default=182, help="the SSD cache's slots a layer (its start line: a pool's slots / its layers)")
    ap.add_argument("--pools", default="0-1,2-4,5-14,15-19,20-24,25-29,30-39", help="the layers of each pool, by record size")
    a = ap.parse_args()
    pool_of, caps = {}, []
    for pi, rg in enumerate(a.pools.split(",")):
        lo, hi = (int(x) for x in rg.split("-"))
        for il in range(lo, hi + 1):
            pool_of[il] = pi
        caps.append((hi - lo + 1) * a.slots_per_layer)
    chunks = load_seq(a.seq)
    order = []
    with open(a.profile) as f:
        for ln in f:
            p = ln.split()
            if not ln.startswith("#") and len(p) >= 3:
                order.append((int(p[0]), int(p[1])))
    if not chunks or not order:
        sys.exit("an empty trace or profile")

    def run(mode):
        vram = set(order[:a.vram])
        pools = [OrderedDict() for _ in caps]   # (the least recently used first)
        for k in order[a.vram:]:
            pi = pool_of.get(k[0])
            if pi is not None and len(pools[pi]) < caps[pi]:
                pools[pi][k] = True
        for pl in pools:   # (warm: the hottest the most recently used)
            for k in list(pl.keys()):
                pl.move_to_end(k, last=False)
        out = []
        for layers in chunks:
            table = set().union(*[set(pl) for pl in pools]) if mode == "naive-stale" else None
            used, reads = set(), 0
            for il, ents in layers:
                if il not in pool_of:
                    continue
                pl = pools[pool_of[il]]
                for e, fl in ents:
                    k = (il, e)
                    if k in vram:
                        continue
                    if k in pl:
                        pl.move_to_end(k)
                        used.add(k)
                        continue
                    if not (fl & 2) and not (table is not None and k in table):
                        continue   # routed around
                    reads += 1
                    if mode == "none":
                        continue
                    if mode == "done-layers":   # (an empty slot first, as the engine's rule)
                        victim = None if len(pl) < caps[pool_of[il]] else next((v for v in pl if v[0] < il and v not in used), None)
                        if victim is None and len(pl) >= caps[pool_of[il]]:
                            continue
                    else:
                        victim = next((v for v in pl if v not in used), None) if len(pl) >= caps[pool_of[il]] else None
                        if victim is None and len(pl) >= caps[pool_of[il]]:
                            continue
                    if victim is not None:
                        del pl[victim]
                    pl[k] = True
                    used.add(k)
            out.append(reads)
        return out

    print(f"{len(chunks)} chunks, {len(order)} experts in the profile, {a.vram} in VRAM, {sum(caps)} cache slots")
    for mode in ("none", "naive-stale", "naive-live", "done-layers"):
        r = run(mode)
        print(f"{mode:12s} drive reads a chunk from the 2nd: {np.mean(r[1:]) if len(r) > 1 else float('nan'):6.0f}   {r[:12]}", flush=True)


if __name__ == "__main__":
    main()
