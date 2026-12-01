"""serve_agent_session.py OUT TURNS - a session shaped like an agent's, through the serve protocol on a run config (its
cache, its switches, the real drive guard): each turn a short tool-output-like follow-up (FOLLOW_MIN-FOLLOW_MAX new tokens of
code / docs), a long SAMPLED reply with thinking on (up to REPLY_N tokens, temperature 1.0, whole vocabulary, a seed a turn),
then an idle gap (GAP_MIN-GAP_MAX s, seeded) before the next request. Each reply stays whole in the next prompt, its thinking
too (DeepSeek-V4.1's template keeps every turn's when tools are given, as an agent's are); a reply cut at REPLY_N is closed as
the template closes one. DeepSeek-V4 templates only. A log tailer stamps every drive-guard
line with its wall time, so each episode's start falls in a phase: the start (before the first request), a prompt read, a
decode, or a gap between requests.

Per turn: the prompt's tokens / time / drive records, the decode's tokens / time / drive records (the serve line's per-token
mean x tokens), the engine's episodes. At the end: the drive records split prompt / decode, the episodes begun by phase, the
bytes the engine read (/proc io). Serve protocol only. Writes OUT.log (stderr), OUT.json, OUT.guard (stamped guard lines).

Environment: CONFIG (the run config, default strata-dsv41.json in this checkout), EXE, TEXT_REPO / TEXT_FILES (git pathspecs,
comma-separated) / TEXT_REV (a commit; default the checkout's files at HEAD), REPLY_N (default 2500), FOLLOW_MIN / FOLLOW_MAX (default 300 / 3000), GAP_MIN / GAP_MAX (s, default 5 / 60),
ARGS (FLAG=VALUE,... e.g. --ssd-cache-gib=78), SWITCHES (K=V,..., e.g. STRATA_DSV41_CACHE_TRACE=OUT.ctrace; a _WEIGHTS
list's commas written as colons), PROFILE, SAVE_REPLIES=1 (each reply's text to OUT.replies.jsonl)."""
import os as _os  # moex: paths from this checkout's place (moex/README.md, Paths)
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../../..'))
import fnmatch, json, os, random, re, subprocess, sys, threading, time
from pathlib import Path

R = _REPO
sys.path[:0] = [R, f"{R}/tools"]
from serve import families                             # noqa: E402
from serve.family_template import FamilyChatTemplate   # noqa: E402

out, turns = sys.argv[1], int(sys.argv[2])
if turns < 1:
    sys.exit("TURNS: 1 or more")
CFG = json.loads(Path(os.environ.get("CONFIG", f"{R}/strata-dsv41.json")).read_text())
EXE = os.environ.get("EXE", CFG["exe"])
spec = families.from_config(CFG)
if not spec.template_file.startswith("deepseek4"):   # (the turns below are written in DeepSeek-V4's tokens)
    sys.exit(f"{CFG.get('family')}: this session writes DeepSeek-V4's turns - not this family's")
tok = spec.load_tokenizer(Path(CFG["tokenizer"]))
sp = lambda s: list(tok.encode(s, parse_special=True))   # noqa: E731
THINK_END = sp("</think>")
REPO = os.environ.get("TEXT_REPO", R)
# TEXT_REV pins the text to a commit (arms run across commits read the same follow-ups); by default the files the checkout
# tracks, at HEAD
REV = subprocess.run(["git", "-C", REPO, "rev-parse", os.environ.get("TEXT_REV", "HEAD")], capture_output=True, text=True,
                     check=True).stdout.strip()
specs = os.environ.get("TEXT_FILES", "src/x/*.cpp,moex/tools/dsv41/*.py").split(",")
if os.environ.get("TEXT_REV"):   # (ls-tree takes no wildcards: the tree filtered as git's pathspecs match - * crosses /)
    tree = subprocess.run(["git", "-C", REPO, "ls-tree", "-r", "--name-only", REV], capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in tree if f and any(fnmatch.fnmatchcase(f, pat) for pat in specs)]
else:
    files = subprocess.run(["git", "-C", REPO, "ls-files"] + specs, capture_output=True, text=True, check=True).stdout.split()
text = "\n\n".join(subprocess.run(["git", "-C", REPO, "show", REV + ":" + f], capture_output=True, text=True).stdout for f in files)
ids = list(tok.encode(text))
if len(ids) < 6000:
    sys.exit(f"the text is {len(ids)} tokens: too short for a session (TEXT_FILES={','.join(specs)} at {REV[:12]})")
REPLY_N = int(os.environ.get("REPLY_N", "2500"))
FMIN, FMAX = int(os.environ.get("FOLLOW_MIN", "300")), int(os.environ.get("FOLLOW_MAX", "3000"))
GMIN, GMAX = float(os.environ.get("GAP_MIN", "5")), float(os.environ.get("GAP_MAX", "60"))
rng = random.Random(20261201)
args0 = list(CFG["args"])
if os.environ.get("PROFILE"):   # (another expert profile in place of the config's, or added)
    if "--expert-profile" in args0[:-1]:
        args0[args0.index("--expert-profile") + 1] = os.environ["PROFILE"]
    else:
        args0 += ["--expert-profile", os.environ["PROFILE"]]
for fv in filter(None, os.environ.get("ARGS", "").split(",")):
    if "=" not in fv:
        sys.exit(f"ARGS: {fv} is not FLAG=VALUE")
    fl, vv = fv.split("=", 1)
    if fl in args0[:-1]:
        args0[args0.index(fl) + 1] = vv
    else:
        args0 += [fl, vv]
argv = [EXE, "--serve"] + args0 + ["--layer-split", str(CFG.get("layer_split", "20")), "--eos-ids", ",".join(map(str, spec.eos_ids)),
                                  "--turn-tokens", ",".join(map(str, spec.turn_token_ids))]
env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, CFG.get("gpu", [0, 1]))))   # (as soak.py)
env.update({k: str(v) for k, v in CFG["env"].items()})
for q in ("STRATA_X_QUIET", "STRATA_GLM_QUIET"):
    env.pop(q, None)
for kv in filter(None, os.environ.get("SWITCHES", "").split(",")):
    if "=" not in kv:
        sys.exit(f"SWITCHES: {kv} is not K=V")
    kk, vv = kv.split("=", 1)
    env[kk] = vv.replace(":", ",") if kk.endswith("_WEIGHTS") else vv   # (a list's commas written as colons)
    if kk == "STRATA_DSV41_CACHE_TRACE":   # (the engine runs in the checkout: a relative path from here)
        env[kk] = os.path.abspath(vv)
logp = f"{out}.log"
log = open(logp, "w")
t0 = time.time()
p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, env=env, cwd=R)
guard, stop_tail = [], threading.Event()


def tail():
    """Stamp each drive-guard line with the wall time it appeared (polled every 0.25 s)."""
    pos, part = 0, ""
    while not stop_tail.is_set():
        try:
            with open(logp, errors="replace") as fh:
                fh.seek(pos)
                chunk = fh.read()
                pos = fh.tell()
        except OSError:
            chunk = ""
        now = time.time() - t0
        lines = (part + chunk).split("\n")
        part = lines.pop()   # (a line still being written: the next poll's)
        for ln in lines:
            if "drive guard: the drive's slow mode (" in ln or "drive guard: full depth again" in ln:
                guard.append((round(now, 2), "begin" if "slow mode (" in ln else "end", ln.strip()[:200]))
        time.sleep(0.25)


threading.Thread(target=tail, daemon=True).start()
for line in p.stdout:
    if line.startswith("READY"):
        break
t_ready = time.time() - t0
print(f"ready in {t_ready:.0f} s", flush=True)


def gen(prompt, n, seed):
    mark = os.path.getsize(logp)
    t_send = time.time() - t0
    p.stdin.write(f"GEN {n} temperature=1.0 top_p=1.0 top_k=0 seed={seed} " + ",".join(map(str, prompt)) + "\n")
    p.stdin.flush()
    toks = []
    for line in p.stdout:
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            t_done = time.time() - t0
            f = line.split()
            text_, t_wait, size, since = "", time.time(), -1, time.time()
            while time.time() - t_wait < 30:
                now = os.path.getsize(logp)
                if now != size:
                    size, since = now, time.time()
                with open(logp, errors="replace") as fh:
                    fh.seek(mark)
                    text_ = fh.read()
                if re.search(r"serve: \d+ prompt tokens \(", text_) and time.time() - since >= 0.3:
                    break
                time.sleep(0.05)
            m = re.search(r"serve: prompt path: \d+ tokens.*?; (\d+) experts streamed: (\d+) read from the SSD", text_)
            md = re.search(r"serve: decode: (\d+) tokens in ([0-9.]+) s; a token: .*?([0-9.]+) experts read from the SSD", text_)
            return dict(t_send=t_send, t_done=t_done, gen=int(f[1]), prompt_tokens=int(f[2]), prompt_ms=float(f[3]), decode_ms=float(f[4]),
                        reused=int(f[8]), episodes=int(f[16]) if len(f) > 17 else 0, slow_s=float(f[17]) if len(f) > 17 else 0.0,
                        toks=toks, prompt_records=int(m.group(2)) if m else -1,
                        decode_records=round(float(md.group(3)) * int(md.group(1))) if md else -1)
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError("the engine ended")


tmpl = FamilyChatTemplate(Path(R) / "serve" / "family_templates" / spec.template_file, spec)
first = rng.randint(FMIN, FMAX) * 2
live = sp(tmpl.render([{"role": "user", "content": tok.decode(ids[0:first]) + "\n\nRead this and tell me what it does."}],
                      enable_thinking=True))
at, rows, wrapped = first, [], False
for k in range(turns):
    r = gen(live, REPLY_N, 1000 + k)
    gap = rng.uniform(GMIN, GMAX) if k + 1 < turns else 0.0
    r.update(read=r["prompt_tokens"] - r["reused"], gap_s=round(gap, 1))
    rows.append({kk: v for kk, v in r.items() if kk != "toks"})
    if os.environ.get("SAVE_REPLIES") == "1":   # (the session's own replies, to read how they end - a test session's text)
        try:
            with open(f"{out}.replies.jsonl", "a") as fr:
                fr.write(json.dumps(dict(turn=k + 1, tokens=len(r["toks"]), text=tok.decode(r["toks"]))) + "\n")
        except Exception as e:   # (a reply that does not decode is noted, the session goes on)
            print(f"turn {k + 1}: reply not saved ({type(e).__name__})", flush=True)
    print(f"{k + 1:3d} t={r['t_send']:7.0f} s read {r['read']:6d} in {r['prompt_ms'] / 1000:6.1f} s ({r['prompt_records']} records) | "
          f"reply {r['gen']:5d} in {r['decode_ms'] / 1000:6.1f} s ({r['decode_records']} records) | episodes {r['episodes']} | gap {gap:4.0f} s",
          flush=True)
    n_new = rng.randint(FMIN, FMAX)
    if at + n_new > len(ids):   # the text ran out: the follow-ups start from its beginning again (said once)
        if not wrapped:
            print(f"the text ({len(ids)} tokens) ran out at turn {k + 1}: later follow-ups repeat it from its start", flush=True)
            wrapped = True
        at = 0
    reply = r["toks"]
    if not reply or reply[-1] not in spec.eos_ids:   # cut at REPLY_N: its thinking closed (if open) and its turn ended
        closed = len(THINK_END) == 1 and THINK_END[0] in reply
        reply = reply + ([] if closed else THINK_END) + [spec.eos_ids[0]]
    live = live + reply + sp("<｜User｜>") + ids[at:at + n_new] + list(tok.encode("\n\nWhat does this output tell us? Go on.")) + \
        sp("<｜Assistant｜><think>")
    at += n_new
    time.sleep(gap)
rb = -1
try:
    for ln in open(f"/proc/{p.pid}/io"):
        if ln.startswith("read_bytes:"):
            rb = int(ln.split()[1])
except OSError:
    pass
p.stdin.write("QUIT\n")
p.stdin.flush()
try:
    p.wait(timeout=180)
except subprocess.TimeoutExpired:
    p.terminate()
    p.wait(timeout=60)
time.sleep(0.5)
stop_tail.set()
# each episode's begin, by phase
phase_n = {"start": 0, "prompt": 0, "decode": 0, "gap": 0}
for t, kind, _ in guard:
    if kind != "begin":
        continue
    if t < rows[0]["t_send"]:
        phase_n["start"] += 1
        continue
    ph = "gap"
    for r in rows:
        t_pd = r["t_send"] + r["prompt_ms"] / 1000
        if r["t_send"] <= t < t_pd:
            ph = "prompt"
            break
        if t_pd <= t <= r["t_done"]:
            ph = "decode"
            break
    phase_n[ph] += 1
pr = sum(max(r["prompt_records"], 0) for r in rows)
dr = sum(max(r["decode_records"], 0) for r in rows)
Path(f"{out}.json").write_text(json.dumps(dict(rows=rows, guard=guard, phases=phase_n, read_bytes=rb, t_ready=t_ready, run_s=time.time() - t0,
                                             text_rev=REV, text_files=specs)))
Path(f"{out}.guard").write_text("\n".join(f"{t:8.2f} {k:5s} {ln}" for t, k, ln in guard) + "\n")
print(f"drive records: prompts {pr}, decodes {dr} ({100.0 * dr / max(pr + dr, 1):.0f}% decode); replies {sum(r['gen'] for r in rows)} tokens")
print(f"episodes begun: {phase_n} (the engine's own per-request count: {sum(r['episodes'] for r in rows)})")
print(f"the engine read {rb / 1e12:.2f} TB in {(time.time() - t0) / 60:.1f} min")
