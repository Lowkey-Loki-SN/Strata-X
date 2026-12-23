# What each model runs from

`strata-x` reads GGUF files. A download runs only when two things hold: its architecture and layout are the ones the
engine reads for that model, and every tensor's type has a kernel on the path that tensor takes. This page says which files
those are, model by model. Check a file before you download it:

```bash
python3 serve/quant_check.py --hf ORG/REPO [FOLDER_OR_FILE]   # a Hugging Face set: its headers only, no download
python3 serve/quant_check.py FIRST_SHARD.gguf                 # files on disk (every shard of a split set)
```

The server runs the same check on a run config's `-m` set before it starts the engine (`STRATA_QUANT_CHECK=0` skips it):
a weight the engine has no kernel for stops the start with its name, and a slow path is said once. The check's rules are the
engine's own, each cited to its source in `serve/quant_check.py`.

## Quantization types, by where they run

| Type | GPU decode (experts in VRAM, and every dense weight) | Batched prompt path (experts) | CPU pool (experts in RAM) |
|---|---|---|---|
| Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | yes | yes | yes |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS | yes | yes | yes |
| MXFP4, NVFP4, Q2_0 | yes | yes | yes |
| Q4_0, Q5_0 | yes | no | yes |
| Q5_1 | yes, but decode never reads its VRAM slots | no | yes |
| Q4_1, TQ1_0, TQ2_0, Q1_0 | no | no | yes |
| F16, BF16 experts | no | no | yes (not DeepSeek-V4.1's) |
| F32 experts | no | no | no |

What a "no" costs:

- An expert type without a GPU kernel stays in RAM, and the CPU computes it: decode slows with every such expert.
- One MoE layer whose expert types have no batched prompt kernel switches that path off for the whole model. Prompts are then
  read in 8-token decode windows: about 25 tok/s on GLM-5.3, against 745-990 with it (`moex/docs/MOEX.md`, §7c and §7e).
- A layer's gate and up experts must be one type (except Ling-3.1-flash / `bailingmoe3`, which also loads mixed gate and
  up types sharing the same CPU `vec_dot` activation format, e.g. `IQ2_S` + `IQ4_XS`).
- Q5_0 and Q5_1 get prompt tiles with the build options `STRATA_ORCA_Q4KS_MMQ` / `STRATA_MMQ_KQUANTS` (`CMakeLists.txt`);
  Q4_0 and Q4_1 have none.

Dense weights (attention, shared experts, routers, the head) run on the GPU only: F32 or a type with a GPU decode kernel,
and BF16 where a model's section says so. F16 is refused by every model. The token embedding is read on the CPU and can be
any type.

Sets that mix expert types per layer (Unsloth's UD quantizations) load. SSD-streamed families (DeepSeek-V4.1, Inkling 2,
and Ling-3.1-flash) size VRAM slots per expert (`STRATA_SSD_SLOT_SIZES=1`, or legacy `STRATA_DSV41_SLOT_SIZES=1`); for
the others the layers with the larger experts stay in RAM.

## GLM-5.3-Flash

- **Files**: llama.cpp's conversion - mainline's and Unsloth's (`general.architecture` `glm5-next`), or the llama.cpp PR
  tree's (`glm5next`).
- **Dense weights**: F32 or a GPU type; the router F32. A set with BF16 or F16 projections or head does not load.
- **Run here**: a Q2_K set (the engine within KLD 0.0146 of llama.cpp on the same file, `moex/docs/PORT_AUDIT_GLM.md`) and
  Unsloth's UD-IQ3_XXS (`moex/docs/PORT_AUDIT_ALL.md`).
- **Also**: drafting with its MTP block (`--mtp`); images with an mmproj of projector type `glm5v` (`moex/docs/VISION.md`).

## DeepSeek-V4-Flash

- **Files**: mainline llama.cpp's `deepseek4` conversion, with YaRN rope scaling and no NextN blocks in the file. The MTP
  drafter is a separate file (`--draft-mtp`, for example ggml-org's `mtp-DeepSeek-V4-Flash-MXFP4.gguf`).
- **Dense weights**: F32 or a GPU type; the router BF16 or F32; `indexer.proj`, `indexer_compressor_ape` and `output_hc_fn`
  F32 only.
- **Does not load as published**: ggml-org's MXFP4 set (its `indexer.proj` is Q8_0) and tarruda's Q3_K (BF16 head,
  compressor and indexer-compressor weights). Both ran here once those tensors were re-quantized.
- **Run here**: a UD-IQ3_S set of the Vision-Exp release (the engine within KLD 0.0070 of llama.cpp,
  `moex/docs/PORT_AUDIT_ALL.md`) and the re-quantized Q3_K.
- **Also**: images with the release's mmproj (`moex/docs/VISION.md`).

## DeepSeek-V4.1-Flash

Two ways to give it the model:

1. **A GGUF set**: mainline llama.cpp's `deepseek41` conversion, or Unsloth's sets. `-m` names the first file, and the
   experts are read from the set in place (`--experts-gguf` names another set for them). Such a set needs:
   - `STRATA_DSV41_BF16_W=1` in the run config's env: the sets store five compressor / indexer weights as BF16
     (`moex/configs/strata-dsv41-ud-q2kxl.json` sets it);
   - the Engram table (`per_layer_token_embd.weight`) as MXFP8 or IQ4_NL. Mainline's stock converter writes it as BF16 and
     Unsloth's UD-IQ3_XXS set as Q6_K: those need another file's table (`STRATA_DSV41_ENGRAM_GGUF=FILE`) or a pack;
   - a drive with 512-byte logical sectors (the experts are read with O_DIRECT; a 4Kn drive is refused).
2. **This repo's dense GGUF and an expert pack** (`moex/tools/dsv41/`: `write_dense_gguf.py`, then `gguf_pack.py` from a
   GGUF set's experts or `convert_pack.py` from the release): the layout in `moex/configs/strata-dsv41.json`. Note that
   `convert_pack.py` writes `experts/L00..L39.bin` and DSpark `M0..M2.bin` without `experts.tsv` (relying on
   `write_dense_gguf.py`'s `deepseek41.expert_record.*` metadata), whereas `gguf_pack.py` writes `L00..L39.bin` and
   `experts.tsv` without `M0..M2.bin`. In `strata-dsv41-native.json`, when `-m` is a complete mainline MXFP4 GGUF set
   containing routed experts, `strata-x` streams them from `-m` automatically and uses `--pack` only for DSpark's
   `M0..M2.bin` (a dense-only `-m` lacking `deepseek41.expert_record.*` needs `experts.tsv` beside `L00..L39.bin`); removing
   `--draft-dspark`, `--spec`, `--spec-policy`, `--spec-min-p`, and `--pack` runs GGUF-only — see
   [`moex/configs/README.md`](../configs/README.md).

- **Dense weights**: F32, BF16 or a GPU type; BF16 matrices that hold exact FP8 values run as FP8. **Experts**: no F16 or BF16.
- **Run here**: the release's own MXFP4 experts, as a pack and as a GGUF set; Unsloth's UD-Q2_K_XL and UD-IQ1_M experts with
  the MXFP4 set's dense part and MXFP8 Engram table; Unsloth's UD-IQ3_XXS experts as a pack (KLD 0.0658 against the release,
  `moex/docs/DSV41_PLAN.md` §67). Not run here: an Unsloth set's own dense part.
- **Also**: images through the release's own encoder (`moex/docs/VISION.md`); DSpark drafting (`--draft-dspark` needs the
  repo's dense GGUF from `moex/tools/dsv41/write_dense_gguf.py` containing `dspark.*` tensors plus `--pack DIR` containing
  `experts/M0.bin..M2.bin` from `moex/tools/dsv41/convert_pack.py`, because mainline llama.cpp's GGUF conversion omits DSpark;
  `serve/server.py`'s preflight `serve/quant_check.py` checks `-m` only — treating `--experts-gguf` or `--pack` only as
  permission for `-m` to omit routed experts, without validating the files at `--experts-gguf`, `--draft-dspark`, `--pack`,
  or `STRATA_DSV41_ENGRAM_GGUF`; `serve/quant_check.py` has no `--experts-only` mode (running it directly on an
  `--experts-gguf` set still enforces `-m` rules such as all split shards on disk and dense/Engram checks, exiting 1 and
  skipping slow-path notes on partial sets or non-MXFP8/IQ4_NL Engrams even while printing the `routed experts:` summary);
  remove `--draft-dspark`, `--spec`, `--spec-policy`, `--spec-min-p`, and `--pack` for GGUF-only runs);
  strong-need expert profiles (`moex/tools/dsv41/strong_profile.py`, built from a learned profile + `STRATA_DSV41_LEAD_TRACE`
  with `STRATA_DSV41_ROUTE_BIAS_PROMPT` unset; fresh setups should add `"expert_profile_save"` as in `strata-dsv41.json` —
  see [`moex/configs/README.md`](../configs/README.md)).
- **Every public release up to and including 520cc8f0** (the builds since 2026-11-18) did not start DeepSeek-V4.1 from a
  set whose own Engram table is any type but 43 or Q8_0 - MXFP8 as ggml type 67 (the sets here), IQ4_NL, Q5_K, Q6_K or
  BF16 (the last ones with another file's table, as above) - nor from a pack; a later build does - run here on the
  type-67 sets (`moex/docs/DSV41_PLAN.md` §77), the others not run since.

## MiMo-V2.6-Flash

- **Files**: llama.cpp's `mimo2` conversion, which keeps the release's fused `attn_qkv`. A file with separate Q / K / V or
  a shared expert does not load.
- **Dense weights**: F32 or a GPU type; the router and the sinks F32.
- **Run here**: AesSedai's BPW3.0 set (the engine within KLD 0.0065-0.0068 of llama.cpp, `moex/docs/MXFP4.md`) and an
  SX-124G set.
- **Also**: images with an mmproj made by `moex/tools/convert_mimo_mmproj.py` (`moex/docs/VISION.md`).

## Hy4-flash

- **Files**: AngelSlim's `Hy4-flash-GGUF` sets (llama.cpp PR #32517's layout), with their Engram shard: the table as
  F8_E4M3 or Q8_0.
- **Dense weights**: F32, BF16 or a GPU type; the router F32.
- **Run here**: Q4_K_M, checked op by op against llama.cpp (`moex/docs/HY4_PORT.md`). The Q3_K, IQ2_AH and SPARK-4Bit sets
  were checked on re-quantized slices only, never as whole sets.
- **Also**: the DFly2 drafter (`moex/tools/hy4/dfly_to_gguf.py`, from the release); images with AngelSlim's mmproj and
  `serve/vision_hy4.py`.

## ERNIE-5.5-Flash

- **Files**: only a set made by this repo's converter (`moex/tools/ernie55/convert_gguf.cpp`) from
  `baidu/ERNIE-5.5-Flash-Preview-FP8`. No other ERNIE-5.5 GGUF loads, and llama.cpp has no ERNIE-5.5 support. The
  converter writes the experts in any type ggml quantizes to and keeps the dense weights as the release's exact FP8 values
  (stored as BF16).
- **Tokenizer**: the GGUF carries none; export it from the release:
  `"$STRATA_PYTHON" tools/strata_tokenizer_families.py --hf-json <release>/tokenizer.json --pre ernie55 --roles bos=2,eos=8,unk=0,pad=0 --eog 2,8 --out "$STRATA_X_DATA/tokenizers/ernie55"`.
- **Run here**: two sets on Hugging Face, one folder each, both with IQ4_XS down and an importance matrix (KLD against
  the FP8 release; `moex/docs/ERNIE55_PLAN.md` §10). A folder's name gives the down type first: Hugging Face labels a
  GGUF file by the last quantization name in its path, so the sets show as IQ3_S and IQ3_XXS.
  - IQ3_S gate / up, `IQ4_XS-IQ3_S/`: 143.5 GB, KLD 0.0389, the run-config template's set;
  - IQ3_XXS gate / up, `IQ4_XS-IQ3_XXS/`: 135.1 GB, KLD 0.0629, a little faster, and more of its experts fit in VRAM and
    the RAM copy.

## Inkling 2 Small

- **Files**: llama.cpp / Unsloth `inkling2` GGUF conversion (`general.architecture` `inkling2`), with fused
  `ffn_gate_up_exps` and `ffn_down_exps`. Sets that exceed VRAM + RAM stream routed experts via `O_DIRECT` (requires a
  drive with 512-byte logical sectors; a 4Kn drive is refused).
- **Dense weights**: F32, BF16, or a GPU decode type; the router (`ffn_gate_inp`) F32 or BF16. **Experts**: any type supported on the GPU/CPU/prompt paths above
  (mixed per-layer expert types such as Unsloth's `UD-Q2_K_XL` pack per-layer VRAM slots with `STRATA_SSD_SLOT_SIZES=1`).
- **Tokenizer**: exported from the first GGUF shard:
  `"$STRATA_PYTHON" tools/strata_tokenizer_families.py --gguf FIRST_SHARD.gguf --out "$STRATA_X_DATA/tokenizers/inkling2"`.
- **DSpark drafter**: convert the release's `mtp.safetensors` and `config.json` with
  `moex/tools/inkling2/dspark_to_gguf.py` (`--type q8_0` default, or `q4_0_mlp`, `q4_0`, `bf16`) and pass
  `--draft-dspark FILE`.
- **Run here**: Unsloth's `UD-Q2_K_XL` set (6 shards) with `dspark-inkling2-q8_0.gguf`
  (`moex/configs/strata-inkling2-ud-q2kxl.json`, `launch-inkling2-small.sh`). Other quant sets have not been tested yet.
  Inkling 2's on-GPU vision path (`mmproj-BF16.gguf` + `processor_config.json`, `"vision": {"gpu": true}`) is wired and
  deterministic, but is left opt-in (off in the template) until reference-checked against llama.cpp `mtmd` embeddings.

## Ling-3.1-flash / Ling-3.2-flash

- **Files**: `bailingmoe3` GGUF conversion (`general.architecture` `bailingmoe3`), with KDA safe-gate
  (`kda.safe_gate=true`, `kda.gate_lower_bound < 0`) and plain NORM RoPE, Ling-3.2 `[8, 12, 12]` `video_rope` M-RoPE,
  and opt-in YaRN scaling (`STRATA_B3_YARN_FACTOR=4` for 1M context matching upstream's `factor=4.0, orig=262144,
  beta_fast=32, beta_slow=1, mscale=1, mscale_all_dim=0` SGLang recipe; off by default so native 256K is byte-identical;
  other M-RoPE sections or scaling types are refused). For `inclusionAI/Ling-3.2-flash`,
  `moex/tools/ling3/stream_pipeline.py` + `ling3_stream_convert` stream-converts the block-FP8 text backbone directly
  into 4096-byte aligned `IQ2_M` GGUF shards with an FP8-calibrated imatrix while archiving `model.visual.*` and
  `linear_proj.*` into `vision.safetensors`. Sets streamed from SSD via `--ssd-cache-gib` use `O_DIRECT` (requires a
  drive with 512-byte logical sectors; a 4Kn drive is refused).
- **Vision (Ling-3.2-flash)**: in-engine GPU encoder (`src/x/ling32_vision.cu`, `"vision": {"mmproj": ".../vision.safetensors",
  "model": ".../preprocessor_config.json", "gpu": true}`), keeping weights (~870.5 MiB) in pinned RAM and borrowing GPU
  workspace only during `VENC` encoding (0 idle encoder VRAM; enabling vision holds ~3 MiB/GPU at 256K or ~12 MiB/GPU
  at 1M for the M-RoPE position table), paired with `bailingmoe3` `[8, 12, 12]` `video_rope` M-RoPE (`--image-pad 157157`).
  Verified bit-exact across repeated runs and against PyTorch FP32 `BailingMoeV3VLVisionModel + linear_proj` (TF32 off):
  `cos = 1.00000000`, `mean_abs = 1.77e-7`–`1.89e-7`, `max_abs = 2.55e-5`–`3.02e-5` on `640×480` (`179.6 ms`, `153 MiB`
  workspace) and `512×768` (`236.3 ms`, `162 MiB` workspace); `serve/vision_ling32_plan.py` matches `BailingMM2ImageProcessor`
  within `4.77e-7` on both unresized (`640×480`, `512×768`) and bicubic-resized (`1000×700`, `333×555`) images; live
  end-to-end multimodal server test passed across two `640×480` images + KV prefix reuse + same-size `ImageKey` invalidation.
- **1M YaRN 4× check (`STRATA_B3_YARN_FACTOR=4 --max-context 1048576`)**: matches PyTorch `BailingMoeV3VLRotaryEmbedding`
  (`inv_freq max_abs = 1.49e-8`, `attn_scale diff = 3.81e-10`, `[8, 12, 12]` M-RoPE `Q·K^T max_abs = 7.63e-6`); loads at
  the same `0.81 GiB` initial state (`KV_GROW_INIT=20480`, 0 VRAM expert slots lost) and measures `mean KLD = 0.0323 ±
  0.0022` (`median 0.0028`, `95.10%` same top-1, `PPL 2.1178` vs native 256K `2.1205`, ratio `0.9987`) on `6 × 512`
  unseen prose+code tokens (`kld-mixed.txt`, `RB=0`).
- **Dense weights**: F32, BF16, or a GPU decode type; the router (`ffn_gate_inp`) F32 or BF16 (`STRATA_B3_BF16_ROUTER=1`
  keeps exact BF16-valued F32 routers as BF16 and falls back to F32 otherwise). **Experts**: separate or fused
  `ffn_gate_up_exps`, including mixed gate/up types sharing a CPU `vec_dot` activation format (`serve/quant_check.py`),
  packed per-layer with `STRATA_SSD_SLOT_SIZES=1`.
- **Tokenizer**: exported from the first GGUF shard:
  `"$STRATA_PYTHON" tools/strata_tokenizer_families.py --gguf FIRST_SHARD.gguf --out "$STRATA_X_DATA/tokenizers/ling32"`
  (or `tokenizers/ling3` for Ling-3.1-flash).
- **Builtin MTP drafter**: enabled with `--spec N` (e.g. `--spec 4`) when the GGUF carries the NextN layer (`blk.72`);
  `STRATA_DSV41_DRAFT_EXPS_QTYPE=iq2_xxs` + `STRATA_SSD_DRAFT_EXPS_CACHE` compacts `blk.72`'s `Q4_0` routed experts from
  `4.22` to `1.93 GiB` VRAM, and `STRATA_B3_MTP_CPU=1` keeps them off VRAM on the CPU pool.
- **Templates**: `moex/configs/strata-ling3-iq2m.json` (Ling-3.1-flash) and `moex/configs/strata-ling32-iq2m.json`
  (Ling-3.2-flash, `"family": "ling32"`, tuned with `STRATA_IQ512_ZMM=1` without `STRATA_IQ512_BW`, `iq2_xxs` NextN cache,
  and sigmoid-scaled route bias `STRATA_SSD_ROUTE_BIAS=0.08` + `STRATA_SSD_ROUTE_BIAS_PROMPT=1` +
  `STRATA_SSD_ROUTE_BIAS_PROMPT_MARGIN=0.08`). Route bias **changes outputs**: measured on `Ling-3.2-flash-IQ2_M` over
  `6 × 512` unseen prose+code tokens against `strata-x`'s own exact routing (`PPL 5.0266`), `0.08` adds `0.0598 ± 0.0029`
  KLD (`90.98%` same top-1, `PPL 5.0247`, ratio `0.9996`); unset `STRATA_SSD_ROUTE_BIAS*` for exact routing. End-to-end
  KLD against llama.cpp has not been recorded yet for either Ling-3.1-flash or Ling-3.2-flash.

## Mistral 5 (NemoChonk)

- **Files**: a `mistral5` GGUF set made from a consolidated Hugging Face safetensors release by
  `convert_gguf_mistral5 --model HF_DIR --out PREFIX --vision-out FILE` (`moex/tools/mistral5/convert_gguf.cpp`). The
  file holds the values the release runs with, and the converter stops at one it could not store exactly, or at a scale it
  has no use for: a matrix that the
  release keeps in FP8 or MXFP4 is stored as it is, and one that it keeps in BF16 beside a `qscale_weight` (112 of
  Nano's dense matrices) is rounded to FP8 at that scale, which is what the scale is for. The exception is Flash's
  `w_beta` and `w_decay`: the release keeps them in BF16, a scale beside them, and they are stored unrounded. Two releases
  are read:
  - **Nano**: `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
  - **Flash**: `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`, a third party's quantization: MXFP4 experts that the
    release itself has narrowed ("pruned") in 16 of its layers, and MXFP8 dense matrices. Those are the release's choices
    and part of the set. About 218 GB for the model, so its experts stream from the drive (`--ssd-cache-gib`).
- **Dense weights**: BF16 or F32; dense matrices backed by `qscale_weight` in the release (Sparse MQA projections,
  dense FFN, shared experts, `nextn.eh_proj`; on Nano DSA `idx_wq_b` too, on Flash the GDP and latent MoE projections) are
  stored as exact OCP E4M3FN values in BF16 and packed bit-for-bit into `kDtFP8` at load. **Experts**: non-gated 2-matrix
  (`ffn_up_exps` + `ffn_down_exps`, no `ffn_gate_exps`) `MXFP4` bit-repacked losslessly from the release's OCP MXFP4
  routed experts, with clamped squared-ReLU activation (`relu(16 * tanh(x / 16))^2`).
- **Tokenizer**: Tekken v15 exported from `tekken.json` with zero `tiktoken` dependency:
  `"$STRATA_PYTHON" tools/strata_tokenizer_families.py --tekken HF_DIR/tekken.json --out "$STRATA_X_DATA/tokenizers/mistral5"`.
- **Builtin 3-token MTP**: enabled with `--spec N` (the Nano template runs `--spec 2`, one draft a step, the Flash one
  `--spec 4`, up to three) when the GGUF carries `blk.<n_layer>`
  (`STRATA_M5_MTP_CPU=1` keeps its experts off VRAM on the CPU pool).
- **Vision (Pixtral)**: in-engine GPU encoder (`src/x/mistral5_vision.cu`, `"vision": {"mmproj": ".../mistral5-vision.safetensors",
  "model": ".../params.json", "gpu": true}`), keeping weights (~3.11 GiB BF16) in pinned RAM and borrowing GPU
  workspace only during `VENC` encoding (0 idle VRAM), with `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` grid expansion.
- **Templates**: `moex/configs/strata-mistral5-nano-mxfp4.json` with `launch-mistral5-nano.sh`, and
  `moex/configs/strata-mistral5-flash-mxfp4.json` with `launch-mistral5-flash.sh`. The Flash template trades exact routing
  and rounding for speed; which of its switches do, and how to get the exact outputs, is in
  [`TUNING.md`](TUNING.md#5-exact-outputs-vs-speed-tuned-trade-offs). No KLD against another engine has been recorded for
  either release.

## Qwen3.8-Flash-Next (upstream Strata's engine)

Upstream's `setup.py` downloads the sets it supports, each pinned by its SHA-256: GSQ-RCO's Q2_0, IQ2_XS, IQ3_XXS and IQ3_S,
their Swift and Coder versions, and Unsloth's UD-IQ4_XS and UD-Q4_K_XL. For other files, see `docs/MODELS.md`.

## Not supported yet

The gaps a download can fall into, so that nobody downloads into them - each is work that would close it:

- BF16 or F16 dense weights on GLM-5.3, MiMo-V2.6 and DeepSeek-V4 (a BF16 decode path, as DeepSeek-V4.1 and ERNIE-5.5 have).
- Q4_0, Q4_1, Q5_0 and Q5_1 experts on the batched prompt path in the default build; Q4_1, TQ1_0, TQ2_0 and Q1_0 on the GPU.
- MiMo-V2.6 files with separate Q / K / V; DeepSeek-V4 files with NextN blocks.
- DeepSeek-V4.1 sets with a BF16 or Q6_K Engram table, without a second file's table.
- ERNIE-5.5 and Mistral 5 from any converter but this repo's (`convert_gguf_ernie55`, `convert_gguf_mistral5`).
