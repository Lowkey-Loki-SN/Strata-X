#!/bin/sh
# Ling-3.2-flash (inclusionAI/Ling-3.2-flash, GGUF arch bailingmoe3; strata-ling32-iq2m.json) from our IQ2_M GGUF set
# with builtin NextN MTP speculative drafting (--spec 4).  Make strata-ling32-iq2m.json from the template in
# moex/configs/strata-ling32-iq2m.json (moex/configs/README.md).  One server at a time: refuses to start while another
# Strata server is running, or before every shard named by "-m", the tokenizer directory, and the engine binary exist.
# Optional server arguments are forwarded unchanged; no arguments keeps the config/default loopback host (127.0.0.1).
# Local (unchanged): ./launch-ling3.2-flash.sh
# Non-loopback bind: STRATA_API_KEY='your-secret-key' ./launch-ling3.2-flash.sh --host 0.0.0.0
# Use STRATA_API_KEY (keeps the secret out of ps) or --api-key with any non-loopback --host argument; this guard
# checks CLI flags and STRATA_API_KEY only (not "host" or "api_key" in the run config).
# the checkout this launcher is in; moex/env.sh sets STRATA_X_ROOT, STRATA_MODELS, STRATA_X_DATA, STRATA_PYTHON
cd "$(dirname "$(readlink -f "$0")")" || exit 1
. moex/env.sh
cfg="$STRATA_X_ROOT/strata-ling32-iq2m.json"
me=launch-ling3.2-flash.sh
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
    echo "$me: the run config $cfg is missing (make it from moex/configs/strata-ling32-iq2m.json)" >&2
    exit 1
fi
# the GGUF set the run config names: its "-m", the set's first file (NAME-00001-of-0000K.gguf names all K of them)
model=$("$STRATA_PYTHON" -c 'import json, sys; a = json.load(open(sys.argv[1])).get("args", []); i = a.index("-m"); print(a[i + 1])' "$cfg" 2>/dev/null)
if [ -z "$model" ]; then
    echo "$me: $(basename "$cfg") names no model (\"-m\" in its args)" >&2
    exit 1
fi
case "$model" in
    *-00001-of-[0-9][0-9][0-9][0-9][0-9].gguf)
        base=${model%-00001-of-*}
        k=${model##*-of-}
        k=${k%.gguf}
        n=$(echo "$k" | sed 's/^0*//')
        if [ -z "$n" ] || [ "$n" -le 0 ]; then
            echo "$me: invalid shard count in model path $model" >&2
            exit 1
        fi
        i=1
        while [ "$i" -le "$n" ]; do
            if [ ! -f "$base-$(printf %05d "$i")-of-$k.gguf" ]; then
                echo "$me: file $i of $n of the GGUF set $(basename "$base") is not complete yet" >&2
                exit 1
            fi
            i=$((i + 1))
        done ;;
    *)
        if [ ! -f "$model" ]; then
            echo "$me: the GGUF file $model that $(basename "$cfg") names is not there" >&2
            exit 1
        fi ;;
esac
# tokenizer directory named by the run config (default: $STRATA_X_DATA/tokenizers/ling32)
tok=$("$STRATA_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("tokenizer", ""))' "$cfg" 2>/dev/null)
if [ -z "$tok" ]; then
    tok="$STRATA_X_DATA/tokenizers/ling32"
fi
if [ ! -d "$tok" ]; then
    echo "$me: the tokenizer directory $tok is missing (tools/strata_tokenizer_families.py --gguf FIRST_SHARD.gguf --out ...)" >&2
    exit 1
fi
exe=$("$STRATA_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("exe", ""))' "$cfg" 2>/dev/null)
if [ ! -x "$exe" ]; then
    echo "$me: the engine ${exe:-(none)} that $(basename "$cfg") names is missing" >&2
    exit 1
fi
exec systemd-run --user --scope --quiet --collect -- "$STRATA_PYTHON" "$STRATA_X_ROOT/serve/server.py" "--engine" "strata" "--config" "$cfg" "--port" "1234" "$@"
