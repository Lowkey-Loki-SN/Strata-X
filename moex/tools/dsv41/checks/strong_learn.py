#!/usr/bin/env python3
"""moex/tools/dsv41/checks/strong_learn.py OUT - the strong-need learner (STRATA_DSV41_STRONG_LEARN) end to end on a
DeepSeek-V4.1 run config: what it counts, what it reads back, what it saves, and what a run without it does to the scores.
The GPUs must be free.

Phase 1: a start from the config's expert profile with a made-up 4th column (each line's score known: (line % 7) + 0.25), the
learner on (STRATA_DSV41_STRONG_LEARN=1) with a half-life of H = 4 calls (STRATA_DSV41_STRONG_HALF), the prompt route bias off, STRATA_DSV41_LEAD_TRACE and STRATA_DSV41_LEAD_SEQ on (the
trace's lead is the routing's own); CALLS one-chunk prompt calls (a 3,000-token start, then follow-ups of 600-1,099 new tokens,
8 reply tokens each) and QUIT, which saves the profile. Phase 2: a start from that saved profile with the learner off, QUIT at
once. Checks (each prints PASS / FAIL):
  1. every call was read as one chunk, and the sequence splits into CALLS calls
  2. the saved header names CALLS calls, the half-life and the margin, and every line has a 4th column
  3. every expert's saved score = its made-up score x 0.5^(CALLS / H) + the calls that needed it, each faded by 0.5^(1 / H) a
     later call - the calls' marks from the sequence's lead > 0.3 flag (each call one chunk, the layers in order). The trace
     recomputes the lead on the CPU and the kernel on the GPU: a lead at 0.3 itself may fall on either side, so up to 3 experts
     off by exactly one faded mark are reported, not failed
  4. after the VRAM tier, descending scores
  5. phase 2's save: every expert's 4th column as phase 1 saved it, and its header says the learner was off

Environment: CONFIG (the run config, default strata-dsv41-ud-q2kxl.json in the checkout), EXE (default the config's), CALLS
(default 4). The text: src/x/*.cpp at HEAD. Writes OUT.log / OUT.off.log (the engine's stderr), OUT.trace, OUT.seq, OUT.seed,
OUT.profile and OUT.off.profile."""
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

R = str(Path(__file__).resolve().parents[4])   # the checkout (moex/tools/dsv41/checks/strong_learn.py)
sys.path[:0] = [R, f"{R}/tools"]
from serve import families                             # noqa: E402
from serve.family_template import FamilyChatTemplate   # noqa: E402

if len(sys.argv) != 2:
    sys.exit(__doc__)
out = os.path.abspath(sys.argv[1])   # (the engine runs in the config's folder)
H, CALLS = 4, int(os.environ.get("CALLS", "4"))
CFG = json.loads(Path(os.environ.get("CONFIG") or f"{R}/strata-dsv41-ud-q2kxl.json").read_text())
EXE = os.environ.get("EXE", CFG["exe"])
spec = families.from_config(CFG)
if spec is None or spec.key != "deepseek41":
    sys.exit("the config is not a DeepSeek-V4.1 one")
rb = str(CFG.get("env", {}).get("STRATA_DSV41_ROUTE_BIAS", ""))
try:   # (the engine's rule: a value above 0 is the margin, anything else 0.3)
    margin = float(rb) if rb and float(rb) > 0 else 0.3
except ValueError:
    margin = 0.3
if abs(margin - 0.3) > 1e-9:
    sys.exit(f"the trace counts leads over 0.3 and the config's margin is {margin}: run with STRATA_DSV41_ROUTE_BIAS at 0.3 (or unset)")
tok = spec.load_tokenizer(Path(CFG["tokenizer"]))
sp = lambda s: list(tok.encode(s, parse_special=True))   # noqa: E731
tree = subprocess.run(["git", "-C", R, "ls-tree", "-r", "--name-only", "HEAD"], capture_output=True, text=True, check=True).stdout.split("\n")
files = [f for f in tree if f.startswith("src/x/") and "/" not in f[6:] and f.endswith(".cpp")]   # (src/x itself)
ids = list(tok.encode("\n\n".join(subprocess.run(["git", "-C", R, "show", f"HEAD:{f}"], capture_output=True, text=True,
                                                 check=True).stdout for f in files)))
args0 = list(CFG["args"])
if "--expert-profile" not in args0[:-1]:
    sys.exit("the config names no --expert-profile")
base = args0[args0.index("--expert-profile") + 1]
base = base if os.path.isabs(base) else os.path.join(CFG.get("cwd", R), base)
seed, made = f"{out}.seed", {}
with open(base) as fi, open(seed, "w") as fo:   # the config's profile with a known score a line
    n = 0
    for ln in fi:
        if ln.startswith("#"):
            fo.write(ln)
            continue
        f = ln.split()
        if len(f) < 3 or (int(f[0]), int(f[1])) in made:   # (the engine keeps a key's first line)
            continue
        made[(int(f[0]), int(f[1]))] = (n % 7) + 0.25
        fo.write(f"{f[0]} {f[1]} {f[2]} {(n % 7) + 0.25:.2f}\n")
        n += 1
saved, saved_off = f"{out}.profile", f"{out}.off.profile"
for pth in (saved, saved_off, f"{out}.trace", f"{out}.seq"):
    if os.path.exists(pth):
        os.remove(pth)


def engine(profile_in, profile_out, extra, logp):
    """An engine on the config, from profile_in, saving to profile_out at QUIT, extra environment over the config's."""
    args = list(args0)
    args[args.index("--expert-profile") + 1] = profile_in
    argv = [EXE, "--serve"] + args + ["--expert-profile-save", profile_out, "--expert-profile-save-every", "0", "--layer-split",
                                      str(CFG.get("layer_split", "20")), "--eos-ids", ",".join(map(str, spec.eos_ids)),
                                      "--turn-tokens", ",".join(map(str, spec.turn_token_ids))]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, CFG.get("gpu", [0, 1]))))
    env.update(CFG["env"])
    for q in ("STRATA_DSV41_STRONG_LEARN", "STRATA_DSV41_STRONG_HALF", "STRATA_X_QUIET", "STRATA_GLM_QUIET"):   # (its lines)
        env.pop(q, None)
    env.update(extra)
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(logp, "w"), text=True, bufsize=1, env=env,
                         cwd=CFG.get("cwd", R))
    for line in p.stdout:
        if line.startswith("READY"):
            return p
    sys.exit(f"the engine ended before READY (exit {p.wait()}): see {os.path.basename(logp)}")


def quit_engine(p):
    """QUIT, then wait (a forced stop mid-prompt is a last resort: 180 s, then terminate)."""
    if p.poll() is not None:
        return
    try:
        p.stdin.write("QUIT\n")
        p.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    try:
        p.wait(timeout=180)
    except subprocess.TimeoutExpired:
        p.terminate()
        p.wait(timeout=60)


def gen(p, prompt):
    p.stdin.write("GEN 8 temperature=0 " + ",".join(map(str, prompt)) + "\n")
    p.stdin.flush()
    toks = []
    for line in p.stdout:
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            return toks
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError("the engine ended")


# phase 1: the learner on
logp = f"{out}.log"
p = engine(seed, saved, dict(STRATA_DSV41_STRONG_LEARN="1", STRATA_DSV41_STRONG_HALF=str(H), STRATA_DSV41_ROUTE_BIAS_PROMPT="0", STRATA_DSV41_LEAD_TRACE=f"{out}.trace",
                             STRATA_DSV41_LEAD_SEQ=f"{out}.seq"), logp)
try:
    tmpl = FamilyChatTemplate(Path(R) / "serve" / "family_templates" / spec.template_file, spec)
    live = sp(tmpl.render([{"role": "user", "content": tok.decode(ids[0:3000]) + "\n\nSummarize the part above."}], enable_thinking=False))
    at = 3000
    for k in range(CALLS):
        r = gen(p, live)
        n_new = 600 + (k * 397) % 500
        live = live + r + sp("<｜User｜>") + ids[at:at + n_new] + list(tok.encode("\n\nWhat does this part add?")) + sp("<｜Assistant｜></think>")
        at += n_new
finally:
    quit_engine(p)
fails = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail and not ok else ""), flush=True)
    if not ok:
        fails.append(name)


def read_saved(path):
    head, rows = "", []
    with open(path) as f:
        for ln in f:
            if ln.startswith("#"):
                head = ln
            else:
                rows.append(ln.split())
    return head, rows


log_text = Path(logp).read_text(errors="replace")
reads = [(int(a), int(b)) for a, b in re.findall(r"serve: prompt path: (\d+) tokens, chunk (\d+)", log_text)]
check(f"1. every call read as one chunk: {len(reads)} reads", len(reads) == CALLS and all(c >= t for t, c in reads), str(reads))
# the calls' marks: the sequence's records (int32 layer | stage << 16, T, n, then n int32 expert | flags << 16, bit 1 a lead
# > 0.3), in order; a call of one chunk runs its layers upward (the stages in turn), so a layer at or below the last one starts
# the next call
if not os.path.exists(f"{out}.seq"):
    check("the engine wrote the sequence (STRATA_DSV41_LEAD_SEQ)", False, os.path.basename(f"{out}.seq"))
    print(f"FAIL: {len(fails)} failure(s)")
    sys.exit(1)
data, i, calls, last = Path(f"{out}.seq").read_bytes(), 0, [], 1 << 30
while i + 12 <= len(data):
    lay, _t, n = struct.unpack_from("<iii", data, i)
    if n < 0 or i + 12 + 4 * n > len(data):   # (a record cut short: the engine stopped while writing it)
        break
    ents = struct.unpack_from(f"<{n}i", data, i + 12)
    i += 12 + 4 * n
    il = lay & 0xFFFF
    if il <= last:
        calls.append(set())
    last = il
    calls[-1].update((il, x & 0xFFFF) for x in ents if (x >> 16) & 2)
check(f"1. the sequence holds {CALLS} calls", len(calls) == CALLS, str(len(calls)))
if not os.path.exists(saved):
    check("phase 1 saved its profile", False, os.path.basename(saved))
    print(f"FAIL: {len(fails)} failure(s)")
    sys.exit(1)
head, rows = read_saved(saved)
m = re.search(r"a lead over ([0-9.]+) - STRATA_DSV41_STRONG_LEARN, (\d+) calls this run, earlier ones halved every (\d+)", head)
check(f"2. the header names {CALLS} calls, a half-life of {H}, a lead over 0.3",
      bool(m) and float(m.group(1)) == 0.3 and m.group(2) == str(CALLS) and m.group(3) == str(H), head.strip()[:240])
four = bool(rows) and all(len(r) == 4 for r in rows)
check("2. every line has a 4th column", four)
if not four:
    print(f"FAIL: {len(fails)} failure(s)")
    sys.exit(1)
d = 0.5 ** (1.0 / H)
want = {k: v * 0.5 ** (CALLS / H) for k, v in made.items()}
for c, marks in enumerate(calls):
    for k in marks:
        want[k] = want.get(k, 0.0) + d ** (len(calls) - 1 - c)
units = [d ** j for j in range(len(calls))]
off = [(r[0], r[1], float(r[3]) - want.get((int(r[0]), int(r[1])), 0.0)) for r in rows
       if abs(float(r[3]) - want.get((int(r[0]), int(r[1])), 0.0)) > 0.006]
borderline = [x for x in off if any(abs(abs(x[2]) - u) <= 0.006 for u in units)]
check(f"3. every score = the seed's x 0.5^({CALLS}/{H}) + its calls' marks, each faded 0.5^(1/{H}) a later call",
      len(off) == len(borderline) and len(borderline) <= 3, f"{len(off)} differ ({len(borderline)} by one faded mark), e.g. {off[:3]}")
if borderline:
    print(f"      note: {len(borderline)} expert(s) off by one faded mark - a lead at 0.3 itself (CPU and GPU math): {borderline}")
nv = int(re.search(r"(\d+) in VRAM", head).group(1)) if re.search(r"(\d+) in VRAM", head) else -1
rest = [float(r[3]) for r in rows[nv:]] if nv >= 0 else []
check("4. after the VRAM tier, descending scores", nv > 0 and all(a >= b for a, b in zip(rest, rest[1:])), f"VRAM {nv}")
# phase 2: the learner off, from the saved profile; its save must carry the scores
p = engine(saved, saved_off, {}, f"{out}.off.log")
quit_engine(p)
if not os.path.exists(saved_off):
    check("phase 2 saved its profile", False, os.path.basename(saved_off))
    print(f"FAIL: {len(fails)} failure(s)")
    sys.exit(1)
head2, rows2 = read_saved(saved_off)
s1 = {(r[0], r[1]): float(r[3]) for r in rows}
s2 = {(r[0], r[1]): (float(r[3]) if len(r) == 4 else None) for r in rows2}
moved = [k for k in s1 if s2.get(k) is None or abs(s1[k] - s2[k]) > 2e-4]   # (each save writes 4 decimals of a float)
check("5. the learner off: its save carries every score unchanged", bool(rows2) and len(s2) == len(s1) and not moved,
      f"{len(moved)} differ")
check("5. ... and its header says so", "the learner off" in head2 and "a lead over 0.3" in head2, head2.strip()[:240])
print(f"{'PASS' if not fails else 'FAIL'}: {len(fails)} failure(s)")
sys.exit(1 if fails else 0)
