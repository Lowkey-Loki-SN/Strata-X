#!/bin/sh
# DeepSeek-V4.1-Flash with Unsloth's UD-Q2_K_XL routed experts (strata-dsv41-ud-q2kxl.json): experts via --experts-gguf
# (~/AI/Models/dsv41-1017/ud-q2kxl, files 1-6; file 7's Q5_K engram is unused), dense weights and FP8 Engram from the
# mainline MXFP4 GGUF set (gguf-mxfp4), and DSpark via --draft-dspark + --pack (optional for GGUF-only runs - see
# moex/configs/README.md). Uses its own tuned switch set (decode route bias 0.5, prompt route bias margin 0.3,
# WINDOW_GATE=1, --spec-policy gate), its own expert profile and conversation folder, port 1234, and model name
# deepseek-v4.1-flash. Starts only when files 1-6 are all present (saved conversations stamp every file of the set),
# and runs GPU kernel checks once before starting when $STRATA_X_DATA/checks-0be985bf/PASSED is absent. One server at a time, as launch-dsv4.1-flash.sh.
# Optional server arguments are forwarded unchanged; no arguments keeps the current config/default loopback host.
# Local (unchanged): ./launch-dsv4.1-flash-ud-q2kxl.sh
# Non-loopback bind: STRATA_API_KEY='your-secret-key' ./launch-dsv4.1-flash-ud-q2kxl.sh --host 0.0.0.0
# Use STRATA_API_KEY (keeps the secret out of ps) or --api-key with any non-loopback --host argument; this guard checks CLI flags and STRATA_API_KEY only (not "host" or "api_key" in the run config).
# the checkout this launcher is in; moex/env.sh sets STRATA_X_ROOT, STRATA_MODELS, STRATA_X_DATA, STRATA_PYTHON
cd "$(dirname "$(readlink -f "$0")")" || exit 1
. moex/env.sh
cfg="$STRATA_X_ROOT/strata-dsv41-ud-q2kxl.json"
me=launch-dsv4.1-flash-ud-q2kxl.sh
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
set_="$STRATA_MODELS/dsv41-1017/ud-q2kxl/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL"
for i in 1 2 3 4 5 6; do   # (the download gives a file its name only after its SHA-256 matched)
    if [ ! -f "$set_-0000$i-of-00007.gguf" ]; then
        echo "$me: file $i of the UD-Q2_K_XL set is not complete yet (~/AI/Models/dsv41-1017/ud-q2kxl-download.log)" >&2
        exit 1
    fi
done
chk="$STRATA_X_DATA/checks-0be985bf"
ok=1
run_check() {   # a check binary of this build and its arguments, on GPU 0
    n=$1
    shift
    if CUDA_VISIBLE_DEVICES=0 "$chk/$n" "$@" > "$chk/$n.log" 2>&1; then
        echo "  $n: pass"
    else
        echo "  $n: FAILED - $chk/$n.log" >&2
        ok=0
    fi
}
if [ ! -f "$chk/PASSED" ]; then
    echo "$me: the first start of this binary - its GPU kernel checks first (under a minute)"
    run_check iq_parity "$chk/fixtures"   # the GPU dequantizers against gguf-py's values
    run_check iq_multi_parity             # the MMVQ kernels against a double reference
    run_check mmvq_grouped_parity         # the grouped expert launch against single-column calls, bit for bit
    if [ "$ok" != 1 ]; then
        echo "$me: not started - a kernel check failed" >&2
        exit 1
    fi
    date > "$chk/PASSED"
fi
# as launch-dsv4.1-flash.sh: the request limit above dsh's 256 MiB of pictures a request
export STRATA_MAX_BODY_MIB=384
exec systemd-run --user --scope --quiet --collect -- "$STRATA_PYTHON" "$STRATA_X_ROOT/serve/server.py" "--engine" "strata" "--config" "$cfg" "--port" "1234" "$@"
