#!/usr/bin/env python3
"""moex/tools/dsv41/strong_profile.py - a DeepSeek-V4.1 expert profile ordered by how often the routing NEEDS an expert,
for the SSD tier under the route bias.

The route bias (STRATA_DSV41_ROUTE_BIAS, and STRATA_DSV41_ROUTE_BIAS_PROMPT for prompts) routes around an expert the drive
would serve unless it leads the best resident one by more than the margin. So under the bias a drive read happens for the
experts chosen by a wide lead, and the experts worth keeping in RAM are the ones chosen that way most often - not the ones
chosen most often (the frequency profile the engine saves). This tool reads the engine's lead traces
(STRATA_DSV41_LEAD_TRACE=FILE: per expert the routings, those with a lead over the (k+1)-th score above 0.3 and 1, and the
prompt chunks with each) and writes a profile in the engine's format:

  1. the base profile's VRAM tier as it is (its first N lines: --vram N, by default its header's "N in VRAM" - the count the
     saving run had; pass the engine's own from its start line, "N in VRAM", and the GPUs hold the same experts and the decode's
     VRAM work is unchanged; with a smaller N the engine fills its other slots from the list below);
  2. then every other expert some trace's chunk needed by a lead above --lead (0.3 or 1), most such chunks first (summed over
     the traces; ties keep the base profile's order);
  3. then the rest in the base profile's order.

Each line keeps the base profile's count for its expert: the engine takes the ORDER from a profile (the VRAM plan, the SSD
cache's warm fill) and the counts as each expert's routed mass (a later save's prior, --layer-split auto's weights), which
stay true that way. The run configs save the learned profile every 10 minutes (`expert_profile_save`), and the server starts
from that saved file in place of the config's `--expert-profile` (serve/server.py): to run from this profile, point
`--expert-profile` at it AND drop `expert_profile_save` - pointed at another file, the save takes over again once that file
is first written (a save writes that run's frequency order).

Take the traces with the prompt bias off (`STRATA_DSV41_ROUTE_BIAS_PROMPT` unset): the lead is measured against the routing's
own choice, which the bias moves. Text only: the diagnostic skips image spans. Rank on one-chunk follow-ups (soak.py's): in a
call of several chunks bounded replay runs the upper layers only in the chunks near a read start, so their chunk counts would
be a fraction of the lower layers' and one ranking across layers would demote them.

    python3 strong_profile.py --base PROFILE --out NEW_PROFILE TRACE [TRACE ...] [--lead 0.3]
"""
from __future__ import annotations

import argparse
import re
import sys


def read_profile(path: str) -> tuple[list[tuple[int, int]], int, str, dict[tuple[int, int], str]]:
    order: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    count: dict[tuple[int, int], str] = {}
    head = ""
    with open(path) as f:
        for ln in f:
            if ln.startswith("#"):
                head = head or ln.strip()
                continue
            p = ln.split()
            if len(p) < 3:
                continue
            k = (int(p[0]), int(p[1]))
            if k not in seen:
                seen.add(k)
                order.append(k)
                count[k] = p[2]
    m = re.search(r"(\d+) in VRAM", head)
    return order, int(m.group(1)) if m else 0, head, count


def read_trace(path: str, col: int) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    with open(path) as f:
        for ln in f:
            if ln.startswith("#"):
                continue
            p = ln.split()
            if len(p) != 9:
                raise SystemExit(f"{path}: not a lead trace line: {ln.strip()!r}")
            out[(int(p[0]), int(p[1]))] = int(p[col])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="the profile the run config uses (its VRAM tier and order are kept)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lead", choices=("0.3", "1"), default="0.3", help="rank by chunks needing the expert by a lead above this")
    ap.add_argument("--vram", type=int, default=0, help="the VRAM tier's experts to keep in place, 1 or more (0, the default: the base header's count)")
    ap.add_argument("traces", nargs="+", help="STRATA_DSV41_LEAD_TRACE files")
    a = ap.parse_args()
    order, n_vram, head, count = read_profile(a.base)
    if a.vram > 0:
        n_vram = a.vram
    if n_vram > len(order):
        raise SystemExit(f"{a.base}: a VRAM tier of {n_vram} is more than its {len(order)} experts")
    if not order or n_vram <= 0:
        raise SystemExit(f"{a.base}: no experts, or no 'N in VRAM' in its header: {head!r}")
    col = 7 if a.lead == "0.3" else 8   # chunks_lead>0.3 | chunks_lead>1
    need: dict[tuple[int, int], int] = {}
    for t in a.traces:
        for k, v in read_trace(t, col).items():
            need[k] = need.get(k, 0) + v
    known = set(order)
    extra = sorted(k for k in need if k not in known)
    if extra:
        print(f"note: {len(extra)} traced experts are not in the base profile; ranked with the rest after its VRAM tier", file=sys.stderr)
    full = order + extra
    vram = order[:n_vram]   # (the base's own lines only; experts only the traces name are ranked with the rest)
    rest = order[n_vram:] + extra
    strong = sorted((k for k in rest if need.get(k, 0) > 0), key=lambda k: -need[k])   # stable: ties keep the base order
    weak = [k for k in rest if need.get(k, 0) == 0]
    rank = vram + strong + weak
    assert len(rank) == len(set(rank)) == len(full)
    # the header as the engine's save writes it (serve/server.py's profile_shape reads n_layer / n_expert; a pack's digest kept)
    m = re.search(r"n_layer (\d+) n_expert (\d+)", head)
    nl, ne = (int(m.group(1)), int(m.group(2))) if m else (max(k[0] for k in rank) + 1, max(k[1] for k in rank) + 1)
    pk = re.search(r"; pack fnv64:[0-9a-f]+", head)
    with open(a.out, "w") as f:
        f.write(f"# strata-x expert profile: n_layer {nl} n_expert {ne}, {len(rank)} experts, {n_vram} in VRAM (strong_profile.py: "
                f"the base profile's VRAM tier, then {len(strong)} experts by the prompt chunks needing them by a lead > {a.lead} in "
                f"{len(a.traces)} trace(s), then the base order; each line the base profile's count){pk.group(0) if pk else ''}\n")
        for il, e in rank:
            f.write(f"{il} {e} {count.get((il, e), '0.0')}\n")
    print(f"{a.out}: {n_vram} VRAM, {len(strong)} by strong need, {len(weak)} in the base order")
    return 0


if __name__ == "__main__":
    sys.exit(main())
