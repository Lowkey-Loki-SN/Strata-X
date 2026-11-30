#!/usr/bin/env python3
"""moex/tools/dsv41/checks/soak.py OUT MINUTES - a growing conversation of follow-ups on a DeepSeek-V4.1 run config as deployed
(its SSD cache, its switches, the real drive guard), to meet the drive's real episodes and count what each follow-up reads.
Serve protocol only: no HTTP server, no profile save, no conversation folder.

Each request: the prompt's time, the drive records its prompt read (the engine's "prompt path" line), the engram rows (asked,
from the row cache, the wait), the decode's tok/s, and the drive guard's own counts and lines. At the end: the drive records
a clean follow-up (from the 2nd), and the episodes the engine met against the bytes it read (/proc/<pid>/io).

The text: TEXT_FILES (git pathspecs, comma-separated; default moex/docs/DSV41_PLAN.md) at TEXT_REV (default HEAD), sent in
slices - 3,000 tokens and "Summarize", then 600-1,499 new tokens a follow-up ("What does this part add?"), 64 tokens of greedy
reply each. To compare runs made at different times, pin TEXT_REV: a file that changes at HEAD sends different text.

Environment: CONFIG (the run config, default strata-dsv41-ud-q2kxl.json in the checkout), EXE (default the config's), TURNS
(stop after N requests; 0: until MINUTES), REPEAT=1 (every third follow-up sends the slice of two turns before again - an agent
reading a file again), SWITCHES=K=V,... (more engine environment), PROFILE (an expert profile in place of the config's).
Writes OUT.log (the engine's stderr) and OUT.json."""
import atexit
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

R = str(Path(__file__).resolve().parents[4])   # the checkout (moex/tools/dsv41/checks/soak.py)
sys.path[:0] = [R, f"{R}/tools"]
from serve import families                             # noqa: E402
from serve.family_template import FamilyChatTemplate   # noqa: E402

if len(sys.argv) != 3:
    sys.exit(__doc__)
out, minutes = sys.argv[1], float(sys.argv[2])
CFG = json.loads(Path(os.environ.get("CONFIG") or f"{R}/strata-dsv41-ud-q2kxl.json").read_text())
EXE = os.environ.get("EXE", CFG["exe"])
spec = families.from_config(CFG)
if spec is None:
    sys.exit("the config names no model family soak.py knows")
tok = spec.load_tokenizer(Path(CFG["tokenizer"]))
sp = lambda s: list(tok.encode(s, parse_special=True))   # noqa: E731
rev = os.environ.get("TEXT_REV", "HEAD")
paths = os.environ.get("TEXT_FILES", "moex/docs/DSV41_PLAN.md").split(",")
tree = subprocess.run(["git", "-C", R, "ls-tree", "-r", "--name-only", rev], capture_output=True, text=True, check=True).stdout.split("\n")
files = [f for f in tree if f and any(fnmatch.fnmatchcase(f, pat) for pat in paths)]   # (git's pathspec: * crosses /)
text = "\n\n".join(subprocess.run(["git", "-C", R, "show", f"{rev}:{f}"], capture_output=True, text=True, check=True).stdout for f in files)
ids = list(tok.encode(text))
if len(ids) < 6000:
    sys.exit(f"the text is {len(ids)} tokens: too short for a session (TEXT_FILES={','.join(paths)} at {rev})")
args = list(CFG["args"])
if os.environ.get("PROFILE"):
    if "--expert-profile" in args[:-1]:
        args[args.index("--expert-profile") + 1] = os.environ["PROFILE"]
    else:
        args += ["--expert-profile", os.environ["PROFILE"]]
argv = [EXE, "--serve"] + args + ["--layer-split", str(CFG.get("layer_split", "20")), "--eos-ids", ",".join(map(str, spec.eos_ids)),
                                  "--turn-tokens", ",".join(map(str, spec.turn_token_ids))]
env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, CFG.get("gpu", [0, 1]))))   # (as speed_ab.py)
env.update(CFG["env"])
for q in ("STRATA_X_QUIET", "STRATA_GLM_QUIET"):   # (the request's lines are what it counts)
    env.pop(q, None)
for kv in filter(None, os.environ.get("SWITCHES", "").split(",")):
    if "=" not in kv:
        sys.exit(f"SWITCHES: {kv!r} has no value (K=V,...)")
    k, v = kv.split("=", 1)
    env[k] = v
TURNS = int(os.environ.get("TURNS", "0"))
logp = f"{out}.log"
log = open(logp, "w")
t0 = time.time()
p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, env=env, cwd=CFG.get("cwd", R))


def stop():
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


atexit.register(stop)   # (an error or Ctrl-C below still stops the engine, so no later check starts beside it)
for line in p.stdout:
    if line.startswith("READY"):
        break
else:
    sys.exit(f"the engine ended before READY (exit {p.wait()}): see {logp}")
print(f"ready in {time.time() - t0:.0f} s", flush=True)


def gen(prompt, n):
    mark = os.path.getsize(logp)
    p.stdin.write(f"GEN {n} temperature=0 " + ",".join(map(str, prompt)) + "\n")
    p.stdin.flush()
    toks = []
    for line in p.stdout:
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            f = line.split()
            # the engine writes the request's lines to stderr after DONE - its summary line first, then the ones that apply
            # (the prompt path's, the decode's for 64 tokens or more, ...): wait for the summary and 0.3 s without a new byte (each
            # request waits for its own, so none arrives late into the next one's window)
            text, t_wait, size, since = "", time.time(), -1, time.time()
            while time.time() - t_wait < 30:
                now = os.path.getsize(logp)
                if now != size:
                    size, since = now, time.time()
                with open(logp, errors="replace") as fh:
                    fh.seek(mark)
                    text = fh.read()
                if re.search(r"serve: \d+ prompt tokens \(", text) and time.time() - since >= 0.3:
                    break
                time.sleep(0.05)
            guard = [ln.strip() for ln in text.splitlines() if "drive guard:" in ln]
            m = re.search(r"serve: prompt path: \d+ tokens.*?; (\d+) experts streamed: (\d+) read from the SSD", text)
            m2 = re.search(r"the engram rows ([0-9.]+) s", text)
            m3 = re.search(r"\((\d+) of its (\d+) rows distinct(?:, (\d+) of them from the row cache)?", text)
            return dict(gen=int(f[1]), prompt_tokens=int(f[2]), prompt_ms=float(f[3]), decode_ms=float(f[4]), reused=int(f[8]),
                        episodes=int(f[16]) if len(f) > 17 else 0, slow_s=float(f[17]) if len(f) > 17 else 0.0, toks=toks, guard=guard,
                        ssd=int(m.group(2)) if m else -1, eg_wait=float(m2.group(1)) if m2 else -1.0,
                        eg_distinct=int(m3.group(1)) if m3 else -1, eg_cached=int(m3.group(3) or 0) if m3 else -1)
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError("the engine ended")


rows, hist = [], []
tmpl = FamilyChatTemplate(Path(R) / "serve" / "family_templates" / spec.template_file, spec)
live = sp(tmpl.render([{"role": "user", "content": tok.decode(ids[0:3000]) + "\n\nSummarize the part above."}], enable_thinking=False))
at, k = 3000, 0
t_end = time.time() + 60 * minutes
while time.time() < t_end and at + 1500 < len(ids) and (TURNS <= 0 or k < TURNS):
    ts = time.time() - t0
    r = gen(live, 64)
    k += 1
    read = r["prompt_tokens"] - r["reused"]
    tps = r["gen"] / max(r["decode_ms"], 1e-9) * 1000
    flag = f"  ** episodes {r['episodes']}, held back {r['slow_s']:.0f} s **" if r["episodes"] or r["slow_s"] >= 1 else ""
    print(f"{k:3d} t={ts:6.0f} s ctx {r['prompt_tokens']:6d} read {read:5d} in {r['prompt_ms'] / 1000:6.1f} s (drive records {r['ssd']}, "
          f"engram wait {r['eg_wait']:.1f} s, rows {r['eg_distinct']} distinct / {r['eg_cached']} cached), decode {tps:5.1f} tok/s{flag}", flush=True)
    for g in r["guard"]:
        print("      " + g[:200], flush=True)
    rows.append({kk: v for kk, v in r.items() if kk != "toks"} | dict(t=ts, read=read))
    n_new = 600 + (k * 397) % 900
    if os.environ.get("REPEAT") == "1" and k >= 3 and k % 3 == 0 and len(hist) >= 2:
        a0, n0 = hist[-2]
        live = live + r["toks"] + sp("<｜User｜>") + ids[a0:a0 + n0] + list(tok.encode("\n\nAnd this part again, briefly?")) + \
            sp("<｜Assistant｜></think>")
        continue
    hist.append((at, n_new))
    live = live + r["toks"] + sp("<｜User｜>") + ids[at:at + n_new] + list(tok.encode("\n\nWhat does this part add?")) + sp("<｜Assistant｜></think>")
    at += n_new


def io_read():
    try:
        for ln in open(f"/proc/{p.pid}/io"):
            if ln.startswith("read_bytes:"):
                return int(ln.split()[1])
    except OSError:
        pass
    return -1


rb = io_read()
t_run = time.time() - t0
stop()
Path(f"{out}.json").write_text(json.dumps(dict(rows=rows, read_bytes=rb, run_s=t_run)))
hit = [r for r in rows if r["episodes"] or r["slow_s"] >= 1]
clean = [r for r in rows if not (r["episodes"] or r["slow_s"] >= 1)]
mean = lambda L, key: sum(x[key] for x in L) / max(len(L), 1)   # noqa: E731
fu = [r for r in rows[1:] if not (r["episodes"] or r["slow_s"] >= 1) and r["ssd"] >= 0]   # (the follow-ups no episode touched)
print(f"drive records a follow-up (clean ones, from the 2nd request): {sum(r['ssd'] for r in fu) / max(len(fu), 1):.0f} ({len(fu)})")
print(f"{len(rows)} requests: {len(hit)} met the guard (episodes {sum(r['episodes'] for r in rows)}, held back "
      f"{sum(r['slow_s'] for r in rows):.0f} s); prompt read mean {mean(clean, 'prompt_ms') / 1000:.1f} s clean / "
      f"{mean(hit, 'prompt_ms') / 1000:.1f} s hit (read {mean(clean, 'read'):.0f} / {mean(hit, 'read'):.0f} tokens)")
eps = sum(r["episodes"] for r in rows)
print(f"the engine read {rb / 1e12:.2f} TB in {t_run / 60:.1f} min (load included): {eps} episodes, "
      f"{eps / max(rb / 1e12, 1e-9):.1f} per TB, {eps / max(t_run / 3600, 1e-9):.1f} an hour", flush=True)
