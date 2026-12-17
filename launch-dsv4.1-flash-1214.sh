#!/bin/sh
# DeepSeek-V4.1-Flash-1214 with the 1-extent q3q2u expert pack (strata-dsv41-1214-q3q2u.json): lossless FP8 dense weights
# and lossless MXFP8 Engram from the mainline MXFP4 GGUF set (-m, STRATA_DSV41_ENGRAM_GGUF), q3q2u 4 KiB-aligned expert
# records via --pack (Q2_K/Q3_K + release MXFP4 downs on layers 0-1, 15-19, calibrated on the full 1214 weights), DSpark
# via --draft-dspark + --pack experts/M0..M2.bin, and release Vision encoder. Make strata-dsv41-1214-q3q2u.json from the
# template in moex/configs/strata-dsv41-1214-q3q2u.json (moex/configs/README.md).
# One server at a time: two engines do not fit this box's memory, and memory pressure has the user's slice killed - so
# this refuses while another Strata server runs.
# Optional server arguments are forwarded unchanged; no arguments keeps the current config/default loopback host.
# Local (unchanged): ./launch-dsv4.1-flash-1214.sh
# Non-loopback bind: STRATA_API_KEY='your-secret-key' ./launch-dsv4.1-flash-1214.sh --host 0.0.0.0
# Use STRATA_API_KEY (keeps the secret out of ps) or --api-key with any non-loopback --host argument; this guard
# checks CLI flags and STRATA_API_KEY only (not "host" or "api_key" in the run config).
# the checkout this launcher is in; moex/env.sh sets STRATA_X_ROOT, STRATA_MODELS, STRATA_X_DATA, STRATA_PYTHON
cd "$(dirname "$(readlink -f "$0")")" || exit 1
. moex/env.sh
cfg="$STRATA_X_ROOT/strata-dsv41-1214-q3q2u.json"
me=launch-dsv4.1-flash-1214.sh
bind_host=""
has_key=""
[ -n "${STRATA_API_KEY:-}" ] && has_key=1
prev=""
for arg in "$@"; do
    if [ "$prev" = "--host" ]; then
        bind_host=$arg; prev=""; continue
    elif [ "$prev" = "--api-key" ]; then
        [ -n "$arg" ] && has_key=1
        prev=""; continue
    fi
    case "$arg" in
        --ho|--hos|--host) prev="--host" ;;
        --ho=*|--hos=*|--host=*) bind_host=${arg#*=} ;;
        --api-k|--api-ke|--api-key) prev="--api-key" ;;
        --api-k=*|--api-ke=*|--api-key=*) [ -n "${arg#*=}" ] && has_key=1 ;;
    esac
done
case "$bind_host" in
    ""|127.0.0.1|localhost|::1) ;;
    *)
        if [ -z "$has_key" ]; then
            echo "$me: refusing non-loopback --host '$bind_host' without STRATA_API_KEY or --api-key" >&2
            exit 1
        fi
        ;;
esac
if pgrep -f "serve/server.py --engine strata" >/dev/null 2>&1; then
    echo "$me: a Strata server is running - stop it first (Ctrl+C in its terminal)" >&2
    exit 1
fi
if [ ! -f "$cfg" ]; then
    echo "$me: the run config $cfg is missing (make it from moex/configs/strata-dsv41-1214-q3q2u.json)" >&2
    exit 1
fi
"$STRATA_PYTHON" - "$cfg" "$me" "$STRATA_X_DATA" <<'PY' || exit 1
import json, os, re, sys

cfg_path, me, data_dir = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    cfg = json.load(open(cfg_path, encoding="utf-8"))
except Exception as ex:
    sys.exit(f"{me}: cannot read {cfg_path}: {ex}")
if not isinstance(cfg, dict):
    sys.exit(f"{me}: {cfg_path} must be a JSON object")

args = cfg.get("args") or []
env = cfg.get("env") or {}
base_cfg = os.path.basename(cfg_path)

def arg_val(flag):
    try:
        i = args.index(flag)
    except ValueError:
        return ""
    return args[i + 1] if i + 1 < len(args) else ""

model = arg_val("-m")
if not model:
    sys.exit(f"{me}: {base_cfg} names no model (\"-m\" in its args)")
m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", model)
if m:
    stem, k_str = m.group(1), m.group(2)
    n = int(k_str)
    if n <= 0:
        sys.exit(f"{me}: invalid shard count in model path {model}")
    for i in range(1, n + 1):
        shard = f"{stem}-{i:05d}-of-{k_str}.gguf"
        if not os.path.isfile(shard):
            sys.exit(f"{me}: file {i} of {n} of the GGUF set {os.path.basename(stem)} is not complete yet")
elif not os.path.isfile(model):
    sys.exit(f"{me}: the GGUF file {model} that {base_cfg} names is not there")

pack = arg_val("--pack")
dspark = arg_val("--draft-dspark")
if pack:
    if not os.path.isdir(pack):
        sys.exit(f"{me}: the pack directory {pack} is missing")
    tsv = os.path.join(pack, "experts.tsv")
    if os.path.isfile(tsv):
        by_layer = {}
        for raw in open(tsv, encoding="utf-8"):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                sys.exit(f"{me}: malformed line in {tsv}: {line}")
            try:
                il = int(parts[0])
            except ValueError:
                sys.exit(f"{me}: invalid layer index in {tsv}: {line}")
            by_layer[il] = parts[3]
        if not by_layer:
            sys.exit(f"{me}: {tsv} lists no expert record files")
        missing = [rel for rel in by_layer.values() if not os.path.isfile(os.path.join(pack, rel))]
        if missing:
            sys.exit(f"{me}: expert pack {pack} is missing {len(missing)} record file(s), e.g. {missing[0]}")
    if dspark:
        for j in range(3):
            mf = os.path.join(pack, "experts", f"M{j}.bin")
            if not os.path.isfile(mf):
                sys.exit(f"{me}: DSpark expert file {mf} is missing")

engram = env.get("STRATA_DSV41_ENGRAM_GGUF") or ""
if engram and not os.path.isfile(engram):
    sys.exit(f"{me}: the Engram GGUF file {engram} is missing")

if dspark and dspark != "builtin" and not os.path.isfile(dspark):
    sys.exit(f"{me}: the DSpark GGUF file {dspark} is missing")

tok = cfg.get("tokenizer") or os.path.join(data_dir, "tokenizers", "deepseek4")
if not os.path.isdir(tok):
    sys.exit(f"{me}: the tokenizer directory {tok} is missing")

exe = cfg.get("exe") or ""
if not exe or not os.access(exe, os.X_OK):
    sys.exit(f"{me}: the engine {exe or '(none)'} that {base_cfg} names is missing or not executable")
PY
# the request limit above dsh's 256 MiB of pictures a request
export STRATA_MAX_BODY_MIB=384
exec systemd-run --user --scope --quiet --collect -- "$STRATA_PYTHON" "$STRATA_X_ROOT/serve/server.py" "--engine" "strata" "--config" "$cfg" "--port" "1234" "$@"
