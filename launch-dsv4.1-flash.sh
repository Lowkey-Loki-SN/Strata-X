#!/bin/sh
# DeepSeek-V4.1-Flash with the release's own MXFP4 expert bits (strata-dsv41-native.json): dense weights and FP8 Engram
# from the mainline MXFP4 GGUF set (-m, STRATA_DSV41_ENGRAM_GGUF; a complete mainline MXFP4 GGUF set at -m streams its
# own routed experts automatically, while a -m without routed experts reads experts/L00..L39.bin from --pack using
# deepseek41.expert_record.* metadata or experts.tsv), DSpark via --draft-dspark + --pack experts/M0..M2.bin (or remove
# --draft-dspark/--spec/--spec-policy/--spec-min-p/--pack to run GGUF-only from a complete mainline MXFP4 GGUF set -
# see moex/configs/README.md), decode route bias 0.3, port 1234, model name deepseek-v4.1-flash. One server at a time:
# two engines do not fit this box's memory, and memory pressure has the user's slice killed - so this refuses while
# another Strata server runs.
# Optional server arguments are forwarded unchanged; no arguments keeps the current config/default loopback host.
# Local (unchanged): ./launch-dsv4.1-flash.sh
# Non-loopback bind: STRATA_API_KEY='your-secret-key' ./launch-dsv4.1-flash.sh --host 0.0.0.0
# Use STRATA_API_KEY (keeps the secret out of ps) or --api-key with any non-loopback --host argument; this guard checks CLI flags and STRATA_API_KEY only (not "host" or "api_key" in the run config).
# the checkout this launcher is in; moex/env.sh sets STRATA_X_ROOT, STRATA_MODELS, STRATA_X_DATA, STRATA_PYTHON
cd "$(dirname "$(readlink -f "$0")")" || exit 1
. moex/env.sh
cfg="$STRATA_X_ROOT/strata-dsv41-native.json"
me=launch-dsv4.1-flash.sh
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
# as run-deepseek-v4.1-flash.sh: the request limit above dsh's 256 MiB of pictures a request
export STRATA_MAX_BODY_MIB=384
exec systemd-run --user --scope --quiet --collect -- "$STRATA_PYTHON" "$STRATA_X_ROOT/serve/server.py" "--engine" "strata" "--config" "$cfg" "--port" "1234" "$@"
