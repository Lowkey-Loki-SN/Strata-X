# Run configs

One `strata-<model>.json` per model this fork serves: the engine binary and its arguments, the tokenizer, sampling and the
server's options. The server reads the copy in the checkout's folder (`serve/server.py --engine strata --config
strata-<model>.json`). Those copies are per machine and stay out of git, as upstream's setup writes them; these are the
templates. Each names the engine as the build makes it (`build-dsv41/strata-x`, `moex/README.md`'s Build).

| Template | Model | Started by |
|---|---|---|
| `strata-dsv41.json` | DeepSeek-V4.1-Flash, dense part Q8_0, experts Unsloth UD-IQ3_XXS | `serve/server.py --config` |
| `strata-dsv41-1214-q3q2u.json` | DeepSeek-V4.1-Flash-1214, FP8 dense and MXFP8 Engram as released, experts from the 1-extent `q3q2u` pack (`--pack`), DSpark and vision. Tuned for speed: route bias and rounding-changing kernels are on ([what to remove for exact outputs](../docs/TUNING.md#5-exact-outputs-vs-speed-tuned-trade-offs)); `STRATA_MMVQ_GROUPED_FAST` needs a build with `-DSTRATA_COALESCED_GROUPED=ON` and is ignored without it | `launch-dsv4.1-flash-1214.sh` |
| `strata-dsv41-native.json` | DeepSeek-V4.1-Flash-1017, mainline MXFP4 GGUF dense/Engram + `mxfp4-pack` + DSpark (see below for GGUF-only) | `serve/server.py --config` |
| `strata-dsv41-ud-q2kxl.json` | DeepSeek-V4.1-Flash-1017, Unsloth UD-Q2_K_XL experts (`--experts-gguf`) + mainline MXFP4 dense/Engram + DSpark (see below for GGUF-only). Tuned for speed as the 1214 one ([what to remove](../docs/TUNING.md#5-exact-outputs-vs-speed-tuned-trade-offs)) | `serve/server.py --config` |
| `strata-dsv4.json` | DeepSeek-V4-Flash | `serve/server.py --config` |
| `strata-glm.json` | GLM-5.3-Flash | `serve/server.py --config` |
| `strata-mimo.json` | MiMo-V2.6-Flash | `serve/server.py --config` |
| `strata-hy4.json` | Hy4-flash | `launch-hy4-flash.sh` |
| `strata-ernie55.json` | ERNIE-5.5-Flash (our IQ3_S / IQ4_XS GGUF set; for the IQ3_XXS set, its `-m`) | `launch-ernie55-flash.sh` |
| `strata-inkling2-ud-q2kxl.json` | Inkling 2 Small from Unsloth's UD-Q2_K_XL GGUF set with DSpark drafter | `launch-inkling2-small.sh` |
| `strata-ling3-iq2m.json` | Ling-3.1-flash (`bailingmoe3`) IQ2_M GGUF set with builtin NextN MTP drafter | `serve/server.py --config` |
| `strata-ling32-iq2m.json` | Ling-3.2-flash (`bailingmoe3`) IQ2_M GGUF set with native GPU vision (`vision.safetensors`), `iq2_xxs` NextN MTP drafter, and sigmoid-scaled route bias (`0.08`; remove `STRATA_SSD_ROUTE_BIAS*` for exact routing) | `launch-ling3.2-flash.sh` |
| `strata-mistral5-nano-mxfp4.json` | Mistral 5 Nano (`mistral5`, NemoChonk-Nano-95B-A7B-Preview), an MXFP4 GGUF set of the release (the dense matrices it gives a scale for in FP8 at that scale, the others in BF16), with builtin 3-token MTP and Pixtral GPU vision (`mistral5-vision.safetensors`) | `launch-mistral5-nano.sh` |
| `strata-mistral5-flash-mxfp4.json` | Mistral 5 Flash (`mistral5`, NemoChonk-Flash-422B-A24B: the release's pruned MXFP4 experts and MXFP8 dense part, its values unchanged) with O_DIRECT SSD expert streaming, builtin 3-token MTP (`STRATA_M5_MTP_CPU=1`), and Pixtral GPU vision (`mistral5-flash-vision.safetensors`). The files are exact, the run is tuned for speed: route bias `2.0`, BF16 activations on prompts (`STRATA_X_TC3=3`) and other rounding-changing kernels are on ([what to remove for exact outputs](../docs/TUNING.md#5-exact-outputs-vs-speed-tuned-trade-offs)) | `launch-mistral5-flash.sh` |

The arguments (layer split, expert slots, RAM headroom, threads) were tuned on two RTX 3080 20 GB cards, 125 GB of RAM and a
20-core Xeon. On other hardware, start from them and leave the layout to the engine where it decides it itself; see
[`../docs/TUNING.md`](../docs/TUNING.md) for a step-by-step tuning guide and a reference of wired `strata-x` CLI flags and
`STRATA_*` switches.

To make one, fill in the folders (`moex/env.sh`, "Paths") and then point the model paths at your files:

```bash
. moex/env.sh
sed -e "s#<STRATA_X_ROOT>#$STRATA_X_ROOT#g" -e "s#<STRATA_X_DATA>#$STRATA_X_DATA#g" \
    -e "s#<STRATA_MODELS>#$STRATA_MODELS#g" -e "s#<STRATA_AI_DIR>#$STRATA_AI_DIR#g" \
    moex/configs/strata-ernie55.json > strata-ernie55.json
```

## DeepSeek-V4.1 templates: packs, DSpark, GGUF-only runs, and expert profiles

`strata-dsv41-native.json` and `strata-dsv41-ud-q2kxl.json` mirror the tuned local configs, which combine a mainline MXFP4 GGUF set with pack-derived files and strong-need profiles:

- **Pack & DSpark files:** Both templates enable `--draft-dspark <STRATA_MODELS>/dsv41-1017/dsv41-1017-dense-q8_0-dsp-eg.gguf` (`--spec 6`), which needs two artifacts built from the release (mainline llama.cpp's GGUF conversion omits `dspark.*` tensors):
  1. `dsv41-1017-dense-q8_0-dsp-eg.gguf`, written by `moex/tools/dsv41/write_dense_gguf.py` from the release's dense safetensors;
  2. `--pack DIR` containing the DSpark expert records `experts/M0.bin..M2.bin`, written by `moex/tools/dsv41/convert_pack.py`.
  In `strata-dsv41-native.json`, if `-m` is a complete mainline MXFP4 GGUF set containing `blk.0.ffn_gate_exps.weight`, `strata-x` streams the 40 trunk layers' routed MXFP4 experts straight from `-m` automatically and uses `--pack` only for DSpark's `experts/M0..M2.bin`. When `-m` lacks routed experts, `strata-x` reads `experts/L00.bin..L39.bin` from `--pack`: `convert_pack.py` writes `L00..L39.bin` and `M0..M2.bin` without `experts.tsv` (relying on `write_dense_gguf.py`'s `deepseek41.expert_record.*` metadata in `-m`), whereas `gguf_pack.py` writes `L00..L39.bin` and `experts.tsv` without `M0..M2.bin` — so pairing a dense+Engram `-m` lacking `deepseek41.expert_record.*` with `--pack` requires `experts.tsv` alongside `L00..L39.bin` (plus `M0..M2.bin` from `convert_pack.py` if DSpark is enabled). In `strata-dsv41-ud-q2kxl.json`, `--experts-gguf` supplies the main `UD-Q2_K_XL` experts from GGUF shards while `--pack .../native` supplies only `experts/M0..M2.bin`. Note that `serve/server.py`'s preflight `serve/quant_check.py` checks `-m`'s GGUF shards only (accepting `--experts-gguf` or `--pack` in `args` only as permission for `-m` to omit routed experts, without validating the files at `--experts-gguf`, `--draft-dspark`, `--pack`, or `STRATA_DSV41_ENGRAM_GGUF`); `serve/quant_check.py` has no `--experts-only` mode, so running it directly on an `--experts-gguf` set still enforces `-m` rules (all split shards on disk plus dense/Engram checks, exiting 1 and skipping slow-path notes on partial sets or non-MXFP8/IQ4_NL Engrams even while printing the `routed experts:` summary).
- **GGUF-only setup (without a pack or DSpark):** If you downloaded only complete GGUF shards, remove `--draft-dspark`, `--spec`, `--spec-policy`, `--spec-min-p`, and `--pack` from your local copy of the config (and drop the `STRATA_DSV41_DSPARK_*`, `STRATA_DSV41_DRAFT_*`, `STRATA_DSV41_SPEC_*`, and `STRATA_DSV41_ARENA_MAPPED` env vars). On `strata-dsv41-native.json`, a complete mainline MXFP4 GGUF set at `-m` then streams its own routed experts via `O_DIRECT` automatically (or pass `--experts-gguf` to read experts from another GGUF set).
- **Expert profiles on a fresh machine:** Profiles are not shipped in git. Both templates point `--expert-profile` at a `*-strong-5.txt` profile generated from lead traces (`STRATA_DSV41_LEAD_TRACE`, recorded with `STRATA_DSV41_ROUTE_BIAS_PROMPT` unset/`0`, since prompt route bias disables lead tracing) by `moex/tools/dsv41/strong_profile.py`. `strata-dsv41-native.json` omits `"expert_profile_save"` so frequency saves do not overwrite the strong-need order; `strata-dsv41-ud-q2kxl.json` runs the strong-need learner (`STRATA_DSV41_STRONG_LEARN=1`) and saves what it learns in a file of its own. When launched through `serve/server.py` (or the launchers), a missing `--expert-profile` is dropped automatically so the first run starts cold — add `"expert_profile_save": "<STRATA_X_DATA>/dsv41-expert-profile-<name>-learned.txt"` and `"expert_profile_save_every": 10` (as in `strata-dsv41.json`) to learn and persist a base profile across restarts. Note `serve/server.py` substitutes an existing `"expert_profile_save"` file in place of `--expert-profile` whenever `--expert-profile` is present in `"args"`, its model shape matches, and (for packs with `experts.tsv`) the pack's `experts.tsv` digest matches: after building a static `*-strong-5.txt` profile with `strong_profile.py`, remove `"expert_profile_save"` so the server stops loading `*-learned.txt`; or when using `strong_profile.py --strong-column` with `STRATA_DSV41_STRONG_LEARN=1`, write the 4-column seed directly to the `"expert_profile_save"` path (or remove the old 3-column `*-learned.txt` and point `"expert_profile_save"` at the seed). When invoking `strata-x` directly without `serve/server.py`, omit `--expert-profile` until the file exists.
