# Tuning Strata-X and Switch Reference

This guide helps you adapt a run-config template in [`moex/configs/`](../configs/README.md) to your own GPU, RAM, CPU, and NVMe setup, and documents the live, wired CLI flags and `STRATA_*` environment switches in `strata-x`.

> **Validation note:** The run-config templates in `moex/configs/` were tuned on one Linux PC (two 20 GB NVIDIA GPUs, 125 GiB system RAM, a 20-core AVX-512 CPU, and one NVMe SSD). Other hardware combinations are untested — start from the template for your model, leave automatic layout options on where you can, and adjust one setting at a time.

---

## How a run config works

Each model runs from a local `strata-<model>.json` copied from `moex/configs/` (kept out of git). It passes two sets of knobs to `strata-x`:

- **`"args"`** — CLI flags (model paths, GPU layout, context length, RAM/SSD cache budgets, drafter flags, checkpoints, conversation parking).
- **`"env"`** — `STRATA_*` environment variables (opt-in streaming, caching, speculative decoding, CPU kernel, and model-specific switches).

By policy:

- **Exactness first:** Changes that alter outputs (such as route bias or tensor-core rounding) stay **off by default** and are explicitly marked **Changes output** below.
- **Diagnostics off by default:** Tracing and logging switches are omitted from normal configs and should only be turned on when diagnosing a specific issue.

---

## Part 1: Hardware & Setup Tuning Guide

### 1. Pick a model and quantization

Before downloading any weights, check [`QUANTS.md`](QUANTS.md) for the exact layouts and quantization types each family loads, and pre-check Hugging Face repos from their headers:

```bash
python3 serve/quant_check.py --hf ORG/REPO FOLDER
```

Choose the quantization size based on your **VRAM + usable RAM**:

- **Fits in VRAM + RAM** (e.g., ERNIE-5.5, Hy4-flash, GLM-5.3, DeepSeek-V4, MiMo-V2.6): all non-VRAM experts stay pinned in RAM with zero SSD reads during inference.
- **Exceeds VRAM + RAM** (DeepSeek-V4.1-Flash, Inkling 2 Small): the engine streams uncached experts from NVMe via `O_DIRECT` into a managed RAM cache (Tier-2a pinned + optional Tier-2b elastic pageable RAM).

---

### 2. GPU and VRAM layout

`strata-x` places the dense weights, KV cache, and as many hot routed experts as fit into VRAM; the rest run on the CPU pool (or stream from SSD on DeepSeek-V4.1 and Inkling 2 Small).

| Hardware setup | What to set in `"args"` / `"env"` |
| --- | --- |
| **Single GPU** | Set `"gpu": [0]` (or `--device 0`) and remove `--layer-split`. |
| **Two GPUs** | Set `"gpu": [0, 1]` (or `--gpus 0,1`; `strata-x` supports 1 or 2 GPUs) and start with `--layer-split auto` (or tune `--layer-split N`, the first layer placed on GPU 1). For DeepSeek-V4.1, split points must keep each shared KV/indexer/candidate source on the same GPU as its consumers (`--layer-split 20` is valid on two cards). For Inkling 2 Small (`UD-Q2_K_XL` + DSpark), `--layer-split 30` balances global KV layers (5 on GPU 0, 4 on GPU 1) and per-layer expert slots across two equal cards up to 512K context. |
| **Desktop / display GPU** | Keep desktop memory free with `--vram-reserve-mib` (GPU 0, default `700`) and `--vram-reserve-later-mib` (later GPUs, default `2048`). Increase whichever card drives your monitor if you see desktop stutter or OOMs. |
| **Mixed-quant VRAM packing** | For SSD-streamed mixed-quant sets (e.g., DeepSeek-V4.1 and Inkling 2 Small `UD-Q2_K_XL`), enable `STRATA_SSD_SLOT_SIZES=1` (`STRATA_DSV41_SLOT_SIZES=1` alias) so VRAM slots are sized per layer rather than to the largest expert blob. |
| **Long context (`100K`–`1M`)** | Enable `STRATA_DSV41_KV_PACK=1` on DeepSeek-V4.1 (lossless bit-exact packed compressed KV). On Hy4-flash, enable `STRATA_HY4_KV_GROW=1` so KV grows on demand instead of reserving full context upfront (already on by default for ERNIE-5.5 via `STRATA_ERNIE_KV_GROW`, and for Inkling 2 Small above 32K context via `STRATA_SSD_KV_GROW` / `STRATA_INKLING2_KV_GROW`). |
| **Warm startup** | Point `--expert-profile` at a profile file so VRAM loads hot experts from token 0 instead of warming up from scratch. Profiles are not shipped in git: `serve/server.py` drops a missing `--expert-profile` automatically on cold start (while direct `strata-x` fails if the file does not exist). To learn and persist a base profile on a fresh setup, set `"expert_profile_save": "<path>"` and `"expert_profile_save_every": 10` in your local config (as in `strata-dsv41.json`; `0` saves on exit only). `strata-dsv41-native.json` and `strata-dsv41-ud-q2kxl.json` point at strong-need profiles (`*-strong-5.txt`, built from a learned base profile + `STRATA_DSV41_LEAD_TRACE` with `STRATA_DSV41_ROUTE_BIAS_PROMPT` unset/`0` via `moex/tools/dsv41/strong_profile.py`) and omit `"expert_profile_save"` so frequency saves do not overwrite the strong-need order. Because `serve/server.py` substitutes an existing `"expert_profile_save"` file in place of `--expert-profile` whenever `--expert-profile` is present in `"args"`, its model shape matches, and (for packs with `experts.tsv`) the pack's `experts.tsv` digest matches, remove `"expert_profile_save"` after generating a static `*-strong-5.txt` profile; or when using `strong_profile.py --strong-column` with `STRATA_DSV41_STRONG_LEARN=1`, write the 4-column seed directly to the `"expert_profile_save"` path (or remove the old 3-column learned file and point `"expert_profile_save"` at the seed). |

---

### 3. System RAM and tiered caching

#### A. RAM-resident models (GLM-5.3, DeepSeek-V4, MiMo-V2.6, Hy4-flash, ERNIE-5.5)

- **`--resident-headroom-gib G`** (default `28`): RAM left free for the OS and other apps when sizing the pinned RAM copy of non-VRAM experts.
  - On a **dedicated / headless server**, you can lower this (for example `8`–`16`) to pin more experts in RAM.
  - On a **shared desktop**, keep generous headroom (`20`–`28`+) to avoid desktop freezes or kswapd stalls.
- **`STRATA_SSD_HUGE_PIN=1`** (or `STRATA_DSV41_HUGE_PIN=1`): requests 2 MiB huge pages for the RAM copy (and the SSD cache), reducing TLB pressure and pin time; pair with `STRATA_SSD_FAST_PIN=1` (`STRATA_DSV41_FAST_PIN=1`, or `STRATA_ARENA_PREFAULT=1` for the `PinnedArena` RAM copy only — the SSD cache requires `STRATA_SSD_FAST_PIN=1`) to enable paced prefaulting (`fault_in_paced`) that aborts huge-page allocation if compaction stalls appear.
- **`--experts-in-place`**: disables the RAM copy completely and reads non-VRAM experts straight from the mmap'd GGUF (useful when RAM is too small to pin the complement).

#### B. SSD-streaming tier (DeepSeek-V4.1, Inkling 2 Small, Ling-3, Mistral 5 — 3-tier: VRAM → RAM cache → NVMe)

> **Switch naming (`STRATA_SSD_*` vs `STRATA_DSV41_*`):** Every shared SSD-tier switch checks the model-agnostic `STRATA_SSD_<NAME>` prefix first and falls back to `STRATA_DSV41_<NAME>` if unset, so existing DeepSeek-V4.1 configs continue to work unchanged while newer SSD-streamed models such as Inkling 2 Small use `STRATA_SSD_*`.

When total experts exceed RAM, size the RAM cache in two layers:

1. **Tier-2a (pinned RAM cache): `--ssd-cache-gib G`**
   - Set conservatively below free RAM after OS headroom and dense/engram buffers (for example, leave enough room for your desktop + ~4–5 GiB for the lend buffer).
   - Enable `STRATA_DSV41_FAST_PIN=1` and `STRATA_DSV41_HUGE_PIN=1` for fast startup pinning.
2. **Tier-2b (elastic pageable RAM cache, opt-in): `STRATA_DSV41_ELASTIC_FLOOR_GIB=F`**
   - Adds pageable unpinned cache blocks above the `F` GiB `MemAvailable` floor (prioritizing deeper layers `>= STRATA_DSV41_ELASTIC_MIN_LAYER`, default `15`, optionally capped by `STRATA_DSV41_ELASTIC_MAX_GIB`).
   - A 250 ms RAM/swap/PSI watchdog automatically reclaims idle lend memory first and then parks Tier-2b blocks via `MADV_DONTNEED` whenever other apps need RAM, restoring blocks once RAM is quiet again.
   - **Recommended starting floor:** `12`–`16` GiB on a desktop (`8` GiB on a headless box). Leave unset if you prefer fixed pinned RAM only.
3. **Dedicated lend buffer: `STRATA_DSV41_LEND_BUF=1`**
   - Keeps VRAM experts lent out during prompt processing in a separate pageable buffer (capped at 4.5 GiB when elastic Tier-2b is active, overridable with `STRATA_DSV41_LEND_BUF_MAX_GIB`) instead of evicting warm SSD cache slots.
   - Add `STRATA_DSV41_LEND_PERSIST=1` (requires both `STRATA_DSV41_LEND_BUF=1` and `STRATA_DSV41_ELASTIC_FLOOR_GIB > 0`) to keep those immutable lent experts resident across turns (avoiding repeat D2H copies and serving decode CPU hits from RAM; reclaimed first by the elastic watchdog under memory pressure). Without `STRATA_DSV41_ELASTIC_FLOOR_GIB > 0`, `lend_buf` is cleared at the end of every prompt.
4. **Cache retention policy:**
   - `STRATA_DSV41_STRONG_CACHE=5`: Strong-SLRU cache partitioning (`1` = strong-tick LRU; `2` = 10% probation; `3`–`50` = `N`% probation; requires `STRATA_DSV41_ROUTE_BIAS > 0` and, except on Mistral 5, `STRATA_DSV41_ROUTE_PUBLISH=1` to distinguish strong vs. weak decode hits) so one-off weak experts don't evict repeatedly routed hot experts.
   - `STRATA_DSV41_KEEP_OWN_POOL=1`: keeps mixed-size pools isolated so smaller experts don't steal larger-layer slots.
   - `STRATA_DSV41_CACHE_WARM=1` + `STRATA_DSV41_WARM_SEQ=1`: pre-warms the SSD cache at startup from `--expert-profile` in sequential file-offset order.

---

### 4. NVMe streaming, prompt reads, and drive health (DeepSeek-V4.1 & Inkling 2 Small)

- **Drive protection (`STRATA_DSV41_DRIVE_GUARD=1`, `STRATA_DSV41_EG_GUARD=1`):** Strongly recommended on consumer NVMe drives. Watches `/sys/block/<dev>/stat` every 250 ms and drops `O_DIRECT` concurrency down to 1 reader of 128 KiB pieces if the SSD enters read-disturb/reclaim slow mode, preventing desktop and OS I/O freezes.
- **Reader concurrency:** `STRATA_DSV41_IO_READERS` (default `12`) controls `O_DIRECT` worker threads; `STRATA_DSV41_BOUNCE=N,M` sizes the pinned bounce ring (`96,32` in the templates). Lower `IO_READERS` on slower or thermal-throttling NVMe drives.
- **Layer-major prompt streaming (multi-GPU):** `STRATA_DSV41_LAYER_MAJOR=1`, `STRATA_DSV41_LM_CHUNKS=8`, `STRATA_DSV41_LM_SPLIT=1`, `STRATA_DSV41_LM_KEEP=32`, `STRATA_DSV41_DEEP_AHEAD=1` read each missing expert once per window of chunks instead of once per chunk. For very long prompts whose chunks exceed GPU 0's VRAM window, `STRATA_DSV41_LM_HOST=1` (or `2` for double-buffered GPU 0 / GPU 1 overlap) stages window rows in host memory.
- **Deferred tails, bounded replay & last-layer skip:** `STRATA_DSV41_TAIL_BATCH=1`, `STRATA_DSV41_RING_KEEP=1`, `STRATA_DSV41_TAIL_AHEAD=1`, and `STRATA_DSV41_REPLAY_CONE=2` defer replayed upper-layer tails into a single pass and restrict them to causal-cone rows; with `--draft-dspark`, deferred tails stay off unless you also opt in with `STRATA_DSV41_TAIL_BATCH_DSPARK=1`. Separately, `STRATA_DSV41_LAST_RING=1` (or `2` with `--draft-dspark`) skips the final layer's FFN/MoE half during prompts, streaming attention KV-ring rows only.
- **Gated windows:** `STRATA_DSV41_WINDOW_GATE=1` computes each layer's routing across all chunks in a layer-major window (and deferred tails) before reading experts from SSD, skipping unrouted experts — most useful alongside prompt route bias.
- **Short prompts & hybrid CPU/GPU prompt sharing:** `--short-read` (default `0`, `96` in DeepSeek-V4.1 templates) routes tiny follow-ups through decode windows; `STRATA_DSV41_PROMPT_CPU_SHARE=128` lets the CPU pool compute low-row-count RAM-cached experts while the GPU streams heavier ones.

---

### 5. Exact outputs vs. speed-tuned trade-offs

Every switch below is **off by default** because it can change outputs (routing or floating-point rounding):

| Goal | Switches | Notes |
| --- | --- | --- |
| **Strict exact routing** | Leave `STRATA_DSV41_ROUTE_BIAS`, `STRATA_DSV41_ROUTE_BIAS_PROMPT`, `STRATA_DSV41_ROUTE_BIAS_REFRESH`, and `STRATA_X_TC3` unset. | Outputs match the model's exact routing regardless of what experts are in VRAM, RAM, or SSD. |
| **Faster SSD decode (approximate routing)** | `STRATA_DSV41_ROUTE_BIAS=0.3` (or `0.5` in `strata-dsv41-ud-q2kxl.json`) | Lowers the routing score of uncached SSD-only experts during decode by the margin, reducing SSD misses. Pair with `STRATA_DSV41_PEN_DEVICE=1`. |
| **Faster SSD prompts (approximate routing)** | Add `STRATA_DSV41_ROUTE_BIAS_PROMPT=1` (optional `STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN=M`) + `STRATA_DSV41_WINDOW_GATE=1` | Applies route bias during prompt streaming too so gated windows skip cold SSD experts. Optional `STRATA_DSV41_ROUTE_BIAS_REFRESH=1` refreshes the prompt bias table mid-prompt (run-to-run variable across shared cache pools). |
| **Faster BF16/FP8 prompt GEMMs** | `STRATA_X_TC3=1` | Uses tensor-core TF32/BF16 paths on dense prompt projections (different rounding order than SGEMM). |

**What the speed-tuned templates give up.** These templates trade exact outputs for speed. To get the model's own routing, remove the first group from your copy of the config; for the default kernels' rounding, remove the second as well.

| Template | Routing | Rounding |
| --- | --- | --- |
| `strata-mistral5-flash-mxfp4.json` | `STRATA_SSD_ROUTE_BIAS`, `STRATA_SSD_ROUTE_BIAS_PROMPT` | `STRATA_X_TC3` (`3`: BF16 activations), `STRATA_X_TC3_TILES`, `STRATA_M5_MQA_MMA`, `STRATA_M5_IDX_MMA`, `STRATA_M5_AVX512_TANH`, `STRATA_M5_WAVE_GPU_ACCUM`, `STRATA_M5_WAVE_BATCH_MOE`, `STRATA_X_LATENT_CHUNK`, `STRATA_X_FP8_MMA`, `STRATA_SSD_PROMPT_CPU_SHARE`, `STRATA_X_LAYER_MAJOR` (it may choose another chunk size); and set `STRATA_M5_WIDE_READ_REG=0`, `STRATA_M5_GDP_STRIDED=0`, both on without being set |
| `strata-dsv41-1214-q3q2u.json`, `strata-dsv41-ud-q2kxl.json` | `STRATA_DSV41_ROUTE_BIAS`, `_ROUTE_BIAS_PROMPT`, `_ROUTE_BIAS_PROMPT_MARGIN`, `_ROUTE_BIAS_REFRESH` | `STRATA_X_TC3`, `STRATA_X_TC3_TILES`, `STRATA_X_FP8_MMA`, `STRATA_Q3K_MT` (`1` instead of `2`), `STRATA_IQ_MT_MIN`, `STRATA_MMVQ_GROUPED_FAST` (1214 only), `STRATA_DSV41_PROMPT_CPU_SHARE`, `STRATA_SSD_LM_CPU_SHARE` |
| `strata-dsv41-native.json` | `STRATA_DSV41_ROUTE_BIAS` | `STRATA_DSV41_PROMPT_CPU_SHARE` |
| `strata-dsv41.json` | `STRATA_DSV41_ROUTE_BIAS` | - |
| `strata-ling32-iq2m.json` | `STRATA_SSD_ROUTE_BIAS`, `STRATA_SSD_ROUTE_BIAS_PROMPT`, `STRATA_SSD_ROUTE_BIAS_PROMPT_MARGIN` | `STRATA_SSD_PROMPT_CPU_SHARE`, `STRATA_IQ_MT_MIN`, `STRATA_MMVQ_GROUPED_FAST` |
| `strata-ling3-iq2m.json`, `strata-inkling2-ud-q2kxl.json` | - | `STRATA_SSD_PROMPT_CPU_SHARE`, `STRATA_IQ_MT_MIN` |
| `strata-ernie55.json` | - | `STRATA_X_TC3` |

> **Note on `STRATA_DSV41_LEND_PERSIST=1` + route bias:** When both are enabled, experts held in `lend_buf` carry no decode route penalty; under memory pressure, if the elastic watchdog reclaims `lend_buf`, routing for subsequent windows depends on reclaim timing.

---

### 6. Speculative decoding and prompt lookup

Speculative drafting never alters the target model's greedy output (and preserves sampling distribution under coupled draft sampling when route bias is off).

| Model family | Drafter flag | Recommended paired flags / switches |
| --- | --- | --- |
| **GLM-5.3-Flash** | `--mtp` | `--spec N`, `--spec-min-p` |
| **DeepSeek-V4-Flash** | `--draft-mtp FILE` | `--spec N`, `--spec-min-p` |
| **Hy4-flash** | `--draft-dfly FILE` | `--spec N`, `--spec-policy cost` (default cost-aware gate; `gate` uses `--spec-min-p` only), coupled drafting on by default for DFly2 (`STRATA_SPEC_COUPLED=0` disables) |
| **MiMo-V2.6-Flash** | `--draft-dflash FILE` | `--spec N`, `--spec-policy cost` (default) |
| **DeepSeek-V4.1-Flash** | `--draft-dspark FILE` | `--spec 6`, `--spec-min-p 0`, `--spec-policy cost` + `STRATA_DSV41_DSPARK_GATE_CONF=1` (all three DSpark templates), `STRATA_DSV41_SPEC_OPT=1`, `STRATA_DSV41_DSPARK_CONF`, `STRATA_DSV41_DSPARK_CUM`, `STRATA_DSV41_DSPARK_GRAPH=1`, `STRATA_DSV41_DSPARK_LOOKUP=1`, `STRATA_DSV41_DRAFT_Q4_HEAD=1`, `STRATA_DSV41_DRAFT_EXPS_QTYPE=iq2_xxs` + `STRATA_DSV41_DRAFT_EXPS_CACHE=<path>`, `STRATA_DSV41_DSPARK_BF16_MARKOV=1`, `STRATA_DSV41_ARENA_MAPPED=1`. Optional phase-2 filtering: `STRATA_DSV41_SPEC_FILTER=1` (filters tier upkeep & SSD admissions to accepted rows only, and pauses cost-gate exploration during DriveGuard slow mode). Requires the repo's DSpark dense GGUF (`write_dense_gguf.py`) plus `--pack DIR` containing `experts/M0..M2.bin` (`convert_pack.py`); remove `--draft-dspark`/`--spec*` and `--pack` for GGUF-only runs ([`moex/configs/README.md`](../configs/README.md)). |
| **Inkling 2 Small** | `--draft-dspark FILE` | `--spec 8`, `--spec-policy cost`, `--spec-min-p 0`, `STRATA_SSD_SPEC_OPT=1`, `STRATA_SSD_SPEC_FILTER=1`, `STRATA_SSD_DSPARK_EARLY=1`, `--suffix-draft 3`, `--lookup-window 8`. |
| **Any family (prompt lookup)** | `--suffix-draft 3` (on by default) | `--lookup-window 8` — zero-VRAM n-gram continuation drafting when output repeats context (code edits, structured formats). Set `--suffix-draft 0` to disable. |

---

### 7. CPU pool and SIMD kernels

- **`--threads N`** (default: all physical cores minus 1): leave at least 1 physical core for GPU synchronization and OS/I/O threads. Use `--no-pin` if running inside a container or CPU-pinned cgroup where core pinning conflicts.
- **Pool scheduling:** `STRATA_POOL_SPREAD=1` + `STRATA_POOL_PIPELINE=1` (or `2`) + `STRATA_POOL_TASKS=N` (`160`-`320` in the templates) improves multi-core load balance across expert rows. `STRATA_POOL_SMT=1` opts in to SMT/Hyper-Threading siblings on non-hybrid CPUs.
- **AVX-512 CPUs (Intel AVX-512 / AMD Zen 4+):**
  - `STRATA_MX512_V=2` + `STRATA_MX512_MIN=1` (MXFP4 experts)
  - `STRATA_IQ_MT_MIN=1` (IQ2/IQ3 experts): CPUs with AVX-512 VNNI+VBMI automatically use `iq_avx512.cpp`; on AVX-512BW-without-VNNI CPUs, choose **either** `STRATA_IQ512_ZMM=1` (`iq_avx2.cpp` ZMM path, leaving `STRATA_IQ512_BW` unset) **or** `STRATA_IQ512_BW=1` (`iq_avx512.cpp`, which bypasses `STRATA_IQ512_ZMM`)
  - `STRATA_Q2K_MT=1` (Q2_K experts) and `STRATA_Q3K_MT=1` (Q3_K experts; `2` adds the same exact integer products in another FP32 order, so its last bits differ)
- **AVX2-only CPUs (no AVX-512):** Leave the `MX512`/`IQ512` switches unset; the engine automatically selects AVX2 / AVX-VNNI kernels.

---

### 8. Conversations, checkpoints, and vision

- **In-conversation checkpoints:** `--prompt-cache-every 65536 --prompt-cache-deep 16` bounds re-read work on long branches and edits.
- **Multi-conversation RAM & disk parking (DeepSeek-V4 / V4.1, Inkling 2 Small, Ling-3, Mistral 5):** `--conversation-cache-mib 4096` parks inactive conversations in RAM; add `--conversation-dir <dir>` (with `"conversation_dir"` in the config) to persist parked states across server restarts (state tensors and token hashes only, never raw prompt text).
- **Vision (DeepSeek-V4.1, Hy4-flash; experimental on Inkling 2 Small):**
  - **On-GPU encoder (default in DeepSeek-V4.1 / Hy4 / Ling-3.2 templates; opt-in on Inkling 2):** Pass `--vision-weights` or set `"vision": {"gpu": true, ...}` in the run config to run the in-engine GPU encoder (`src/x/vision.cpp` / `dsv41_vision.cu`, `hy4_vision.cu`, `inkling2_vision.cu`, or `ling32_vision.cu`; weights stay in pinned host RAM and stream into temporary GPU workspace with zero permanent VRAM held between calls). For Ling-3.2-flash, set `"vision": {"mmproj": ".../vision.safetensors", "model": ".../preprocessor_config.json", "gpu": true}` (`STRATA_LING32_VENC_FUSED=0` falls back from the fused fp32 attention kernel to the cuBLAS SGEMM attention path). For Inkling 2 Small (experimental — wired and deterministic, not yet reference-checked against llama.cpp `mtmd`), add `"vision": {"mmproj": ".../mmproj-BF16.gguf", "model": ".../processor_config.json", "gpu": true}`; `STRATA_INKLING2_VENC_FUSED=0` falls back from the fused fp32 attention kernel to the cuBLAS SGEMM attention path.
  - **CPU subprocess worker (`"gpu": false`, DeepSeek-V4.1):** Configure `serve/vision_dsv41.py` with `STRATA_DSV41_VISION_ATTN=fused`, `STRATA_DSV41_VISION_ATTN_ROWS=1024`, `STRATA_DSV41_VISION_DTYPE=fp32`, `STRATA_DSV41_VISION_EARLY=1`, `STRATA_DSV41_VISION_WARMUP=1`.
  - **Prompt handling (DeepSeek-V4.1):** `STRATA_DSV41_PIC_MERGE=1` merges picture spans with adjacent text into one prompt batch (works with or without `--draft-dspark`). Add `STRATA_DSV41_PIC_NO_EVICT=1` to stop image-heavy prompts from evicting cached text experts.

---

### 9. Starting recipes by hardware class

| Machine class | Recommended starting adjustments from templates |
| --- | --- |
| **1× 16–24 GB GPU + 64 GB RAM** | Remove `--layer-split`; set `"gpu": [0]`. For RAM-resident models, choose a smaller quant (`QUANTS.md`) or raise `--resident-headroom-gib` / use `--experts-in-place`. For DeepSeek-V4.1 SSD tier: lower `--ssd-cache-gib` (e.g., `24`–`32`), set `STRATA_DSV41_ELASTIC_FLOOR_GIB=10`, disable `STRATA_DSV41_LAYER_MAJOR` (multi-GPU only), keep `STRATA_DSV41_DRIVE_GUARD=1`. |
| **2× 20–24 GB GPUs + 128 GB RAM** | Start directly from `moex/configs/strata-*.json`. For the model's own routing on DeepSeek-V4.1, remove `STRATA_DSV41_ROUTE_BIAS` (and `STRATA_DSV41_ROUTE_BIAS_PROMPT` if set); for the default kernels' rounding as well, the second group of the table in [section 5](#5-exact-outputs-vs-speed-tuned-trade-offs). Keep `STRATA_DSV41_ELASTIC_FLOOR_GIB=12`, `STRATA_DSV41_LEND_BUF=1`, `STRATA_DSV41_DRIVE_GUARD=1`. |
| **256+ GB RAM workstation** | Raise `--ssd-cache-gib` on DeepSeek-V4.1 so most or all experts stay pinned in RAM (or combine high `--ssd-cache-gib` with `STRATA_DSV41_CACHE_WARM=1` + `STRATA_DSV41_ELASTIC_FLOOR_GIB=16`). Lower `--resident-headroom-gib` on RAM-resident models so 100% of experts stay pinned. |
| **Desktop-shared or thermal-throttling NVMe** | Always keep `STRATA_DSV41_DRIVE_GUARD=1` and `STRATA_DSV41_EG_GUARD=1`; consider lowering `STRATA_DSV41_IO_READERS` (e.g., `6`–`8`) and leaving `STRATA_DSV41_CACHE_WARM` off if you want faster startup with less initial drive heat. |

---

## Part 2: Wired CLI & Switch Reference

Every entry below was verified directly against the current `strata-x` source tree (`src/x/`, `include/strata/x/`, `src/kernels/cpu/`, `serve/`, and the shared `strata-x` runtime paths in `moex/tools/dsv41/`, `src/core/pinned.cu`, `src/platform/direct_file.cpp`, and `src/kernels/cuda/sampler.cu`). Upstream Qwen-only or unreachable paths (`src/program/`, `src/core/{mtp,verify}`, `--batch`/multi-replica/SYCL server options, and low-level `src/kernels/cuda/` micro-knobs) are omitted.

### A. `strata-x` CLI flags (`src/x/main.cpp`)

#### Model, GPU & memory layout
| Flag | Default | Purpose |
| --- | --- | --- |
| `-m FILE` | required | Primary model GGUF (first shard for split sets). |
| `--pack DIR` | none | DeepSeek-V4.1 pack directory (record files and/or legacy Engram tables). |
| `--experts-gguf FILE` | none | DeepSeek-V4.1 and ERNIE-5.5 routed experts read via `O_DIRECT` from a separate GGUF set (first shard). |
| `--device N` | `0` | Run on a single GPU index `N`. |
| `--gpus LIST` | up to first 2 visible | Comma-separated GPU indices (`strata-x` supports 1 or 2 GPUs, e.g., `0,1`). |
| `--layer-split N\|auto` / `--split N` | `auto` (`-1`) | First layer index placed on GPU 1 in a 2-GPU split (`--layer-split` parses only the first integer). |
| `--expert-slots N` | `-1` (auto) | Cap total VRAM expert slots (`-1` = fill remaining VRAM, `0` = none). |
| `--vram-reserve-mib M` | `700` | VRAM kept free on GPU 0 (MiB) once the model is loaded. The buffers of a Mistral 5 prompt window borrow from it while it runs, as on the later GPUs (next row). |
| `--vram-reserve-later-mib M` | `2048` | VRAM kept free on each later GPU (MiB) once the model is loaded. Short work borrows from it while it runs: the image encoder, and the buffers of a Mistral 5 prompt window (`STRATA_M5_WAVE_BATCH_MOE`, and layers that need more experts than the ring holds). |
| `--expert-profile FILE` | none | Initial hot-expert ordering (`<layer> <expert> <count>`) loaded into VRAM at startup. |
| `--expert-profile-save FILE` / `--profile-save FILE` | none | Save learned expert routing profile to `FILE`. |
| `--expert-profile-save-every MIN` | `10` | Periodic profile save interval in minutes in `--serve` mode (`0` = save on exit only). |
| `--no-adaptive` | adaptive on | Disable dynamic VRAM expert swaps during decode. |
| `--adapt-every N` | `4` | Windows between adaptive VRAM swap rounds. |
| `--adapt-swaps N` | `0` (256 MiB budget, 8–96) | Max VRAM expert swaps per adaptive round. |
| `--adapt-decay F` | `0.7` | Exponential decay applied to routing heat each swap round. |
| `--resident-headroom-gib G` | `28.0` | RAM left free when sizing the auto-enabled pinned RAM expert copy (`experts_in_ram = -1`). |
| `--resident-experts` / `--experts-in-ram` | auto (`-1`) | Sets `experts_in_ram = 1`, capping RAM headroom to `min(resident_headroom_gib, 4.0)` GiB (4 GiB ceiling, not floor). |
| `--experts-in-place` | auto (`-1`) | Sets `experts_in_ram = 0`, disabling the pinned RAM copy and reading non-VRAM experts directly from mmap'd GGUF. |
| `--exchange-blobs N` | `96` | Staging blobs reserved for adaptive VRAM swaps. |
| `--ssd-cache-gib G` | `0` (64 slots) | Pinned RAM cache size (GiB) for SSD-streamed experts (DeepSeek-V4.1, Inkling 2 Small, Ling-3, Mistral 5, ERNIE-5.5). |
| `--arena-thp` | off | Request transparent huge pages (`MADV_HUGEPAGE`) for the RAM copy. |
| `--threads N` | physical cores − 1 | CPU expert pool worker thread count. |
| `--no-pin` | pinning on | Disable pinning CPU worker threads to physical cores. |
| `--pin-gguf` | off | Currently a no-op (`EngineOptions::register_experts` is unused in `src/x/`). |
| `--no-graphs` / `--no-warmup` | graphs & warmup on | Disable CUDA graph capture or startup graph warmup. |

#### Context, prompt streaming, checkpoints & conversation parking
| Flag | Default | Purpose |
| --- | --- | --- |
| `--max-context N` / `--ctx N` | `4096` | Maximum sequence length allocated in the KV cache. |
| `--kv SPEC` | `fp16` | Accepts `fp16` only (no-op; exits with code 2 for any other value). |
| `--prefill N\|auto\|off` / `--prefill-chunk N` | `auto` (`0`, up to `8192`) | Prompt streaming chunk size (`off` / `-1` = decode windows; `auto` / `0` aligns prompt length up to multiples of `256` up to `8192`; positive `N` sets an upper chunk cap stepped down by `256`, minimum `256`, without rounding `N` itself up). |
| `--prefill-sub N` | `512` | Attention/dense mixer sub-batch size inside a prompt chunk. |
| `--prefill-ring N` | `0` (auto) | Explicit prompt streaming ring slot count. |
| `--prefill-ring-frac F` | `0` (`0.55`) | Full prompt ring size as a fraction of a layer's experts. |
| `--short-read N` | `0` | Prompt segments `<= N` tokens run through decode windows instead of the prompt stream. |
| `--cpu-read N` | `-1` (auto) | Prompt segments `<= N` tokens run non-VRAM experts on the CPU pool (`0` = off). |
| `--share N` | `-1` (auto) | Prompt segments `<= N` tokens split non-VRAM experts between CPU pool and GPU stream (`0` = off). |
| `--prompt-cache N` | `6` | Number of turn prompt-state checkpoints kept in memory (`0` = off). |
| `--prompt-cache-every N` | `16384` | Token interval between automatic prompt checkpoints (e.g., `65536`; `0` = off). |
| `--prompt-cache-root N` | `2048` | Minimum token position after which the first turn boundary is kept as the root checkpoint (`0` = off). |
| `--prompt-cache-deep N` | `4` | Deep checkpoint retention slots kept apart from `--prompt-cache` (`0` = off). |
| `--conversation-cache-mib M` | `0` (off) | RAM budget (MiB) for parking inactive conversations (DeepSeek-V4 / V4.1, Inkling 2 Small, Ling-3, Mistral 5). |
| `--conversation-cache-slots N` | `4` | Max simultaneously parked conversations in RAM. |
| `--conversation-cache-min-tokens N` | `8192` | Minimum conversation length eligible for parking. |
| `--conversation-cache-min-free-mib M` | `8192` | Minimum `MemAvailable` (MiB) required before parking a conversation. |
| `--conversation-dir DIR` | none | Persist parked/live conversations to `DIR` across clean restarts (requires `--conversation-cache-mib > 0`). |
| `--conversation-dir-mib M` | `8192` | Disk budget (MiB) for `--conversation-dir`. |

#### Speculative decoding, server protocol & vision
| Flag | Default | Purpose |
| --- | --- | --- |
| `--mtp` | off | Enable built-in MTP drafter (GLM-5.3; sets minimum `--spec` window `3`). |
| `--draft-mtp FILE` | none | External MTP drafter GGUF (DeepSeek-V4). |
| `--draft-dfly FILE` | none | DFly2 drafter GGUF (Hy4-flash). |
| `--draft-dflash FILE` | none | DFlash block drafter GGUF (MiMo-V2.6). |
| `--draft-dspark FILE` | none | DSpark drafter GGUF (DeepSeek-V4 / V4.1, ERNIE-5.5 - an `ernie55_dspark` GGUF from `moex/tools/ernie55/convert_gguf.cpp --dspark-only` -, Inkling 2 Small; ERNIE-5.5 and Inkling 2 need `--spec N`). |
| `--dspark-mask ID` | `-1` (vocab mask) | Mask token ID used in DSpark draft positions. |
| `--spec N` | `0` | Maximum verify window size (`1 + drafts`, up to `8`). |
| `--spec-policy cost\|gate` | `cost` | `cost` (any value other than `gate`) = cost-aware expected-tokens/ms gate; `gate` = `--spec-min-p` threshold only. |
| `--spec-min-p P` | `0.5` | Minimum draft token probability floor (`0` disables probability cut). Where the cost gate decides (`--spec-policy cost` with an external drafter, `STRATA_X_MTP_COST_GATE=1` with the built-in one) only a request's own value counts. |
| `--coupled-draft` / `--no-coupled-draft` | off (default-ON for DFly2 and DSV4.1 DSpark+`SPEC_OPT`) | Sample drafts with the request's sampling chain and shared Philox uniform (exact when route bias is off). `--no-coupled-draft` only clears the CLI flag; use `STRATA_SPEC_COUPLED=0` to disable DFly2/`SPEC_OPT` defaults. |
| `--suffix-draft N` | `3` | Prompt-lookup minimum n-gram match length (`0` = off). |
| `--lookup-window N` | `0` (auto, up to `8`) | Maximum verify window for prompt-lookup drafts. |
| `--vision-weights PATH` | none | Vision encoder manifest (DeepSeek-V4.1) or mmproj GGUF (Hy4-flash, Inkling 2 Small). |
| `--image-pad ID` | none | Token ID marking image spans in `--serve` mode. |
| `--serve` | off | Run line-based engine server protocol (used by `serve/server.py`). |
| `--eos` / `--eos-ids LIST` | vocab EOS | Stop token IDs. |
| `--turn-token ID` / `--turn-tokens LIST` | none | Turn-boundary token IDs for checkpoint placement. |

*(CLI benchmarking & parity flags in `src/x/main.cpp` for development: `-t`, `-n`, `-o`, `--runs`, `--decode-runs`, `--warm-tokens`, `--warm-file`, `--tokens-file`, `--print-ids`, `--top`, `--match`, `--oracle`, `--tol`, `--probe-from`, `--check-layers`, `--expert-check`, `--kld`, `--kld-mode`, `--kld-chunks`, `--kld-save`, `--kld-window`, `--imatrix`, `--imatrix-chunk`.)*

---

### B. Wired Environment Switches (`STRATA_*`)

Legend for **Exact?**:
- **Exact** — does not change model outputs.
- **Exact (no bias)** — exact when route bias is off; can shift cache residency and therefore routing/outputs when route bias is on.
- **Changes output** — alters routing or numerical rounding by design.

> **Prefix equivalence for SSD-tier switches:** Every shared SSD-tier switch in §§B.1–B.5 (streaming, elastic cache, `ELASTIC_REBAL`, lend buffer, prompt streaming, `KEEP_DONE_LM`, route bias, split head, `STOP_LAYERS`, `PROMPT_CACHE_GUARD`, `ROOT_AT_SYSTEM`, `SPEC_OPT`, `SPEC_FILTER`, `GATE_CONCAVE`, `DSPARK_EARLY`, `SUFFIX_POOL`, `LOOKUP_CHAIN`, `MISS_BUDGET`, `SPEC_PIPE`), plus `HASH_POOL`, `HASH_WIDE`, `ROUTE_PUBLISH`, and `DM_ALIAS` in §B.9, accepts the model-agnostic **`STRATA_SSD_<NAME>`** prefix first and falls back to **`STRATA_DSV41_<NAME>`** when unset (`src/x/ssd_policy.hpp`). `STRATA_MMVQ_GROUPED_FAST` and `STRATA_X_FP8_MMA` check their own primary name (`STRATA_MMVQ_GROUPED_FAST` / `STRATA_X_*`) first and fall back to `STRATA_SSD_*` / `STRATA_DSV41_*`. DeepSeek-V4.1, Inkling 2 Small, Ling-3.1-flash, Ling-3.2, Mistral 5 and ERNIE-5.5 share the SSD tier. The **Scope** of a shared switch names the family it was made for; it can act on the others too, and the templates a row names are examples: `moex/configs/` shows what each family sets. DeepSeek-V4.1-only switches (Engram, vision, DSV4.1-specific kernel fusions, other `DSPARK_*`, `DRAFT_*` but where a row names other families, `SPEC_SLOW_*`, `ARENA_MAPPED`, `KV_PACK`, `TAIL_BATCH`, `TAIL_AHEAD`, `RING_KEEP`, `REPLAY_CONE`, `LAST_RING`, `DENSE_Q6K`/`Q8`) stay under `STRATA_DSV41_*`.

#### 1. Core memory, VRAM & multi-GPU layout
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_DSV41_HUGE_PIN` | `0` | All families (RAM copy & DSV4.1 cache) | Exact | Request 2 MiB huge pages for pinned RAM; pair with `STRATA_DSV41_FAST_PIN=1` (or `STRATA_ARENA_PREFAULT=1` for the `PinnedArena` RAM copy only — DeepSeek-V4.1's SSD cache requires `STRATA_DSV41_FAST_PIN=1`) for paced prefaulting (`fault_in_paced`) that aborts on THP compaction stalls. |
| `STRATA_DSV41_FAST_PIN` | `0` | All families (RAM copy) & DSV4.1 cache | Exact | Parallelize startup pinning of the SSD cache and prefault `PinnedArena` (`STRATA_ARENA_PREFAULT=1`). |
| `STRATA_DSV41_SLOT_SIZES` | `0` | DSV4.1 | Exact | Size VRAM expert slots per layer's actual blob size (packs more experts in mixed quants). |
| `STRATA_DSV41_STAGE_RING` | `0` | DSV4.1 | Exact | Size each GPU's prompt staging ring to the largest expert blob among that GPU's own layers rather than the global max. |
| `STRATA_DSV41_XBLOBS` | `96` (flag default) | DSV4.1 | Exact | Override host `PinnedArena` adaptive exchange blob count (`xpool`; `8` in `strata-dsv41-native.json` and `strata-dsv41-ud-q2kxl.json` saves pinned system RAM for the SSD cache and OS, not GPU VRAM). |
| `STRATA_DSV41_KV_PACK` | `0` | DSV4.1 | Exact | Store compressed KV rows bit-packed in VRAM (large savings at 1M context). |
| `STRATA_DSV41_HEAD_SPLIT` | `45` (`0` = off) | DSV4.1 / ERNIE-5.5 (2 GPUs) | Exact | Split LM-head vocab projection across 2 GPUs (percentage `0`–`90` on GPU 0; `50` in `strata-dsv41-native.json` and `strata-dsv41-ud-q2kxl.json`). Stays off under `--draft-dspark` unless `STRATA_DSV41_DRAFT_Q4_HEAD=1` is also set. |
| `STRATA_DSV41_DRAFT_HEAD_SPLIT` | unset (the verify head's split) | Split Q4_0 draft head (`STRATA_DSV41_DRAFT_Q4_HEAD=1`, 2 GPUs): DSV4.1, ERNIE-5.5, Mistral 5 | Exact | The Q4_0 draft head's own split: P% of the vocabulary rows on GPU 0 (`1`-`99`). Its logits travel GPU 0 -> mapped memory -> the last GPU, so its best split is not the verify head's; any split gives the same logits. `38` in `strata-dsv41-1214-q3q2u.json` (with `STRATA_DSV41_HEAD_SPLIT=47`), `52` in `strata-mistral5-nano-mxfp4.json`. |
| `STRATA_SSD_HEAD_SPLIT_FAST` | `0` | Two GPUs with the LM head split (`HEAD_SPLIT`; `STRATA_DSV41_*` alias) | Exact | Each GPU draws the best token of its own vocabulary rows and only that winner crosses between them, instead of a part's logits; the better of the two is the token the joined logits would give. Runs where the sampling allows it - greedy, or the whole vocabulary at a temperature (`top_k` 0, `top_p` 1, `min_p` 0) - and not with penalties, a logit bias, `STRATA_SPEC_PROB`'s acceptance or a recorder; every other window goes the joined way (so `strata-mistral5-flash-mxfp4.json`, whose sampling has `min_p` 0.005, uses it for greedy requests only). Never on ERNIE-5.5 (its MultiMax reads the whole vocabulary) or a model with a softcap on its logits (Inkling 2). |
| `STRATA_DSV41_ARENA_MAPPED` | `0` | DSV4.1 / DSV4 + `--draft-dspark` | Exact | Allocate `cudaHostAllocMapped` host I/O staging buffers for drafter `arena_moe` and DSpark window I/O to bypass PCIe copy-engine DMAs (expert weights stay in CPU `PinnedArena`; currently skipped on `--draft-mtp` due to load order). |
| `STRATA_X_STAGE_SLOTS` | unset | All families | Exact | Cap (upper bound on) per-GPU VRAM slot counts (comma-separated list; empty entry = no cap). |
| `STRATA_X_KEEP_PROMPT_BUFS` | `0` | All families | Exact | Retain temporary prompt scratch buffers between requests. |
| `STRATA_X_NO_LEND` | `0` | All families | Exact | Forbid lending VRAM expert slots for prompt rings (uses only free VRAM). |
| `STRATA_X_RECYCLE` | `0` | All (non-SSD, `!rio`) | Exact | Reclaim duplicate pinned RAM blobs (`ram_off`) owned by VRAM-resident experts into `xpool`, allow swaps to wait for owed blobs, and restrict file-read victims to `xpool` surplus (no-op on DeepSeek-V4.1 SSD tier). |
| `STRATA_ARENA_PREFAULT` | `0` | All families (`pinned.cu`) | Exact | Prefault normal-page `PinnedArena` memory during load (set automatically by `STRATA_DSV41_FAST_PIN=1`). |
| `STRATA_NO_ARENA_THP` / `STRATA_NO_LARGEPAGES` | off (unset) | All families (`pinned.cu`) | Exact | Skip `MADV_HUGEPAGE` requests (`NO_ARENA_THP`, set automatically unless `--arena-thp` or `HUGE_PIN=1`) or disable large-page arena backing (`NO_LARGEPAGES`); **any** set value (including `0`) enables the skip. |
| `STRATA_ARENA_THP_FLOOR_GIB` | `0` (off) | All families (`pinned.cu`; arenas faulted in by threads with huge pages: `STRATA_ARENA_PREFAULT=1`, the SSD tier's cache with `STRATA_DSV41_HUGE_PIN=1`) | Exact | Stop asking for `MADV_HUGEPAGE` on the rest of such an arena once `MemAvailable` would fall below this many GiB, so the kernel's synchronous compaction does not push other programs' pages to swap. |
| `STRATA_ARENA_PIN_GIB` / `STRATA_ARENA_LOCK` | unset / `1` | All families (`pinned.cu`) | Exact | Sliced-pin GiB cap (`auto` or `N`) and `mlock` fallback on unpinned tail (`0` = off). |

#### 2. DeepSeek-V4.1 SSD tier, elastic Tier-2b cache & lend buffer
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_DSV41_IO_READERS` | `12` (`1`–`16`) | DSV4.1 | Exact | Total `O_DIRECT` reader threads in the shared `ExpertIo` pool. |
| `STRATA_DSV41_AHEAD_READERS` | `min(2, IO_READERS)` | DSV4.1 | Exact | Max concurrent non-demand read-ahead jobs inside the shared `IO_READERS` pool (clamped `1..IO_READERS`). |
| `STRATA_IO_THREADS` | `16` (Linux) / `4` (Windows) | All (`direct_file.cpp`, e.g. `EG_READER`) | Exact | Issuing threads (`1`–`64`) for `DirectFile` / `PleReader` I/O. |
| `STRATA_DSV41_BOUNCE` | default ring | DSV4.1 / Inkling 2 | Exact | `N,M` pinned bounce slots for prompt streaming (GPU 0, later GPUs; `96,32` in templates). |
| `STRATA_DSV41_BOUNCE_CACHE` | `0` | DSV4.1 / Inkling 2 (`STRATA_SSD_*` alias) | Exact (no bias) | Repurpose idle prompt `rbounce` pinned buffers as extra Tier-2a SSD cache slots during decode (skipped during startup `CACHE_WARM`; untouched bounce slots are restored intact after prompts). |
| `STRATA_DSV41_ASYNC_KHASH` | `0` | DSV4.1 / Inkling 2 (`STRATA_SSD_*` alias) | Exact | Offload first-time SSD expert record hashing onto a background worker thread during swap issue and synchronize before swap finalization (`finalize_swaps`). |
| `STRATA_SSD_WAIT_ANY` | `0` | The SSD tier (`STRATA_DSV41_*` alias) | Exact | Dispatch completed NVMe demand reads to the CPU pool in arrival order (`wait_any`) instead of waiting for the full layer batch before dispatching. |
| `STRATA_SSD_SPLIT_IO` | `0` | The SSD tier, gated experts (`STRATA_DSV41_*` alias; not Mistral 5's two-matrix experts) | Exact | A decode miss's gate and up rows are computed as soon as they have been read, while its down rows are still being read. |
| `STRATA_SSD_POOL_BALANCE` | `0` | The SSD tier (`STRATA_DSV41_*` alias) | Exact (no bias) | After VRAM slot planning, reassign surplus Tier-2a pinned blocks from pools whose pinned slots exceed `pool_non_vram` to deficit pools with compatible stride (`pool_stride[src] >= pool_stride[dst]`). |
| `STRATA_SSD_POOL_BUCKETS` | `0` | The SSD tier with experts of many record sizes (Mistral 5 Flash's pruned layers; `STRATA_DSV41_*` alias) | Exact (no bias) | Record sizes close to each other share one pool of the largest one's slots, where each size otherwise has a pool of its own and a layer can be left with few slots. The price: a smaller record leaves a part of its slot unused. |
| `STRATA_SSD_RETIRE_RESCUE` | `0` | Families whose KV caches grow into the expert slots (Hy4, ERNIE-5.5, Inkling 2, Ling-3, Mistral 5; `STRATA_DSV41_*` alias) | Exact (no bias) | When the growing context takes expert slots away, an expert in a leaving slot that has been used more than the least used one in a slot that stays takes its place, instead of going out with its slot. |
| `STRATA_DSV41_CROSS_LAYER_SWAP` | `0` | Adaptive VRAM tier (`STRATA_SSD_*` alias) | Exact (no bias) | `1`: an adaptive VRAM swap may take its victim from any layer of the same GPU whose records have the same size, the hottest expert outside VRAM against the coldest one in it. `2`: with `SLOT_SIZES=1`, also from a layer whose slot holds the incoming record and is at most 1.25x its size (without sized slots: as `1`; Mistral 5 Flash's pruned layers have experts of many sizes). `2` in `strata-mistral5-flash-mxfp4.json`, `strata-dsv41-1214-q3q2u.json` and `strata-dsv41-ud-q2kxl.json`. |
| `STRATA_DSV41_DRIVE_GUARD` | `0` | DSV4.1 | Exact | Monitor NVMe latency every 250 ms; throttle to slow-mode floor during SSD slow mode (`1` = adaptive, `floor` = hold continuously at floor). |
| `STRATA_DSV41_GUARD_FLOOR` | `0` | DSV4.1 (`drive_guard.hpp`) | Exact | Slow-mode concurrency floor level (`0..kTop-1`; `0` = 1 reader of 128 KiB calls) used when `DRIVE_GUARD` engages. |
| `STRATA_DSV41_CACHE_WARM` | `0` | DSV4.1 | Exact (no bias) | Pre-fill the SSD RAM cache at startup with hottest `--expert-profile` experts: `1` = their own reads beside the VRAM experts' load; `2` = copied by the load pass itself as it reads each layer (a record it does not copy whole leaves its slot empty). |
| `STRATA_DSV41_WARM_SEQ` | `0` | DSV4.1 | Exact (no bias) | Sort `CACHE_WARM=1`'s reads by shard and file offset for sequential NVMe throughput. No effect with `CACHE_WARM=2`, which reads nothing of its own. |
| `STRATA_DSV41_ELASTIC_FLOOR_GIB` | `0` (off) | DSV4.1 | Exact (no bias) | Enable pageable Tier-2b SSD cache above this `MemAvailable` floor (GiB), with 250 ms RAM/swap/PSI watchdog. |
| `STRATA_DSV41_ELASTIC_MIN_LAYER` | `15` for DeepSeek-V4.1, `0` for the others | The SSD tier (`STRATA_SSD_*` alias) | Exact (no bias) | Prioritize elastic Tier-2b capacity for layers `>= N` first. |
| `STRATA_DSV41_ELASTIC_MAX_GIB` | `0` (no cap) | DSV4.1 | Exact (no bias) | Upper bound (GiB) on elastic Tier-2b allocation. |
| `STRATA_DSV41_ELASTIC_RESERVE_GIB` | `4.5` (`LEND_BUF=1`) / `1.0` | The SSD tier (DSV4.1, Inkling 2, Ling-3, Mistral 5, ERNIE-5.5; `STRATA_SSD_*` alias) | Exact (no bias) | Override the static startup reserve (GiB, at least `0.5`; a value that is not a positive number keeps the default) kept above `ELASTIC_FLOOR_GIB` when sizing elastic Tier-2b. Below the default, a prompt's lend buffer gets its room from `elastic_ensure_room()`, which parks elastic blocks and drops their records; below 2 GiB (`2.0`, the edge, in `strata-dsv41-1214-q3q2u.json` and `strata-dsv41-ud-q2kxl.json`) the filled cache sits inside the RAM watchdog's band (`ELASTIC_FLOOR_GIB` + 2 GiB), where memory pressure parks blocks and only the room they free lets them back. |
| `STRATA_SSD_ELASTIC_REBAL` | `0` | The SSD tier with `ELASTIC_FLOOR_GIB > 0` (`STRATA_DSV41_*` alias) | Exact (no bias) | Allocate elastic Tier-2b blocks at the widest pool stride and periodically (~10 s, when RAM is healthy) migrate the coldest free elastic block from a low-miss-rate pool to a pool with ≥2.5× higher reads per active slot. |
| `STRATA_SSD_FREE_HINT` | `0` | The SSD tier (`STRATA_DSV41_*` alias) | Exact (no bias) | Take a free SSD-cache slot from per-pool stacks (regular pinned, then bounce, then elastic slots) instead of scanning the pool for one, and give an empty slot at once in the plain scan. Exact without a route bias: a record's bytes are the same in whichever slot it lands; which slot can differ, and with it later evictions (parked and lent blocks, bounce slots) and drive reads. With a route bias the cache's contents steer routing, so tokens can differ. |
| `STRATA_DSV41_LEND_BUF` | `0` | DSV4.1 | Exact | Store lent VRAM experts during prompts in a separate pageable buffer instead of SSD cache slots. |
| `STRATA_DSV41_LEND_BUF_MAX_GIB` | `4.5` (elastic) / `8` | DSV4.1 | Exact | Override cap (GiB) on the dedicated lend buffer. |
| `STRATA_DSV41_LEND_PERSIST` | `0` | DSV4.1 | Exact (no bias) | Keep immutable lent experts in `lend_buf` across turns (requires both `LEND_BUF=1` and `ELASTIC_FLOOR_GIB > 0`) to skip repeat D2H copies and serve CPU decode hits; under route bias, skips penalizing experts in `lend_buf` (timing-dependent if watchdog reclaims under memory pressure). |
| `STRATA_DSV41_LEND_KEEP` | `0` | Every model on the SSD tier (`STRATA_SSD_*` alias) | Exact (no bias) | `1`: a prompt's loan takes less of what RAM holds already. A lend buffer near its cap (`LEND_PERSIST=1`) drops only the experts that left VRAM, not all of them; and the elastic cache is not parked just to raise free memory while the available memory is at least 4 GiB above what is needed. `0`: one stale expert empties a full buffer, and free memory alone can park the cache. |
| `STRATA_DSV41_STRONG_CACHE` | `0` | DSV4.1 | Exact (no bias) | `1` = strong-tick LRU; `2` = Strong-SLRU with 10% probation; `3`–`50` = Strong-SLRU with `N`% probation (`5` in `strata-dsv41-native.json` and `strata-dsv41-ud-q2kxl.json`). Without `ROUTE_BIAS > 0` and `ROUTE_PUBLISH=1` (Mistral 5 needs only the first), every decode hit is treated as strong. |
| `STRATA_DSV41_STRONG_LEARN` | `0` | The SSD tier (`STRATA_SSD_*` alias) | Exact (no bias) | Weight saved expert profiles by strong-routing counts. Without a profile that is saved (`"expert_profile_save"`), the counts are kept for nothing. |
| `STRATA_DSV41_STRONG_HALF` | `200` | DSV4.1 | Exact (no bias) | Call half-life (`>= 1`) for exponential decay in strong-routing profile learning. |
| `STRATA_DSV41_KEEP_OWN_POOL` | `0` | DSV4.1 | Exact (no bias) | Keep prompt/cache evictions within each size-class pool (decode still falls back if a pool is full). |
| `STRATA_DSV41_CACHE_FREE` | `0` | DSV4.1 | Exact (no bias) | Always admit into empty cache slots past the prompt share without evicting. |
| `STRATA_DSV41_SWAP_CACHE` | `0` | DSV4.1 | Exact (no bias) | Copy evicted VRAM experts into the SSD RAM cache instead of dropping them. |
| `STRATA_DSV41_SWAP_CACHE_CAP` | `0` | Every model on the SSD tier (`STRATA_SSD_*` alias) | Exact (no bias) | With `STRATA_DSV41_SWAP_CACHE=1`: these swaps count towards the 8 fills a swap round takes from the SSD cache, like every other one, so a round moves fewer experts at once. `0`: only the round's own budget limits them (`--adapt-swaps`). |
| `STRATA_DSV41_FREE_REFILLED` | `0` | DSV4.1 | Exact (no bias) | Evict SSD-cache duplicate slots of refilled lent VRAM experts at prompt end so decode can reuse them (requires both `STRATA_DSV41_SWAP_CACHE=1` and `STRATA_DSV41_ASYNC_FILL != 0`, otherwise ignored). |
| `STRATA_DSV41_REFILL_ASYNC` | `0` | DSV4.1 | Exact | Overlap VRAM slot refills asynchronously across stages. |
| `STRATA_DSV41_CACHE_REFILL` | `0` | DSV4.1 | Exact (no bias) | Requires `--expert-profile-save` (`"expert_profile_save"`); writes `<expert_profile_save>.ssd-cache` on profile saves and refills those records in the background at `--serve` startup (no-op without `--expert-profile-save`). |
| `STRATA_DSV41_AHEAD` | `0` | DSV4.1 | Exact (no bias) | Lookahead distance (layers) for speculative SSD read-ahead during decode. |

#### 3. DeepSeek-V4.1 prompt streaming, gating, caching & deferred tails
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_DSV41_LAYER_MAJOR` | `0` | DSV4.1 and ERNIE-5.5 (2 GPUs), Inkling 2, Ling-3, Mistral 5; all but ERNIE-5.5 on the SSD tier (`STRATA_SSD_*` / `STRATA_X_LAYER_MAJOR` aliases) | Exact | Stream GPU 0 across windows of chunks layer by layer so each missing expert reads once per window. On Mistral 5 it may also shorten the prompt's chunks so that its ring fits (`STRATA_X_LM_CHUNK`'s row): then the rounding can differ. |
| `STRATA_DSV41_LM_CHUNKS` | `4` | Layer-major windows, every family (`STRATA_SSD_*` / `STRATA_X_LM_CHUNKS` aliases) | Exact | Max chunks per layer-major window (`16` in `strata-mistral5-flash-mxfp4.json`, `8` in the other templates that set it). |
| `STRATA_DSV41_LM_SPLIT` | `0` | DSV4.1, Inkling 2, Ling-3, ERNIE-5.5 (`STRATA_SSD_*` / `STRATA_X_LM_SPLIT` aliases) | Exact | Run all chunks' attention halves then FFN halves per layer so expert copies hide behind attention. |
| `STRATA_DSV41_LM_KEEP` | `0` | Layer-major windows (DSV4.1, Inkling 2, Ling-3, ERNIE-5.5) | Exact | Number of hot experts kept resident on GPU 0 during layer-major lending (`32` in templates). |
| `STRATA_DSV41_LM_HOST` | `0` | DSV4.1, Mistral 5 (`STRATA_SSD_*` alias) | Exact | `1` = stage large layer-major windows in pinned host RAM; `2` = double-buffered GPU 0 / GPU 1 overlap. |
| `STRATA_DSV41_LM_HOST_KEEP_GIB` | headroom | DSV4.1, Mistral 5 (`STRATA_SSD_*` alias) | Exact | Minimum RAM kept free when sizing `LM_HOST` buffers. |
| `STRATA_SSD_LM_HOST_MAX` | `32` (at least `4`) | Mistral 5, layer-major prompts with `LM_HOST` (`STRATA_DSV41_*` alias) | Exact | The most chunks an `LM_HOST` window may hold. |
| `STRATA_X_LM_CHUNK` | auto | Mistral 5 on the SSD tier, layer-major prompts from 4,096 tokens (`STRATA_SSD_LM_CHUNK` alias) | **Changes output** (rounding) | Cap (tokens, at least `512`) on such a prompt's chunk. Unset: the largest chunk whose buffers leave the ring room for a layer's experts. Another chunk size groups the prompt's matrix products differently, so their rounding can differ. |
| `STRATA_DSV41_WINDOW_GATE` | `0` | DSV4.1 | Exact | Compute each layer's routing across all chunks in a layer-major window (and deferred tails) before reading experts from SSD. |
| `STRATA_DSV41_TAIL_BATCH` | `0` | DSV4.1 (2 GPUs) | Exact | Defer bounded-replay upper-layer tails to one combined streaming pass after chunks finish. |
| `STRATA_DSV41_TAIL_BATCH_DSPARK` | `0` | DSV4.1 + DSpark | Exact | Opt-in to allow `TAIL_BATCH` (and `RING_KEEP` / `TAIL_AHEAD`) when `--draft-dspark` is active. |
| `STRATA_DSV41_TAIL_LEND_LM` | `0` | DSV4.1 (2 GPUs; `STRATA_SSD_*` alias) | Exact (no bias) | Allow deferred-tail lending to borrow up to `lendable_lm()` VRAM slots (matching layer-major lending depth); also enables opt-in `TAIL_AHEAD` refinements (pre-replay layer prefetch when `RING_KEEP` does not fit, finished-layer victim preference, unpinned strong-tick preservation, Engram-hold yielding, and pre-tail pin release). |
| `STRATA_DSV41_LM_ROUTE_AHEAD` | `0` | DSV4.1 / Inkling 2 (2 GPUs; `STRATA_SSD_*` alias) | Exact (no bias) | In gated multi-chunk layer-major prompt windows and deferred tails (`WINDOW_GATE=1`), route each chunk right after its attention pass and start SSD reads / ring H2D copies incrementally ahead of full-layer completion (supersedes `STRATA_DSV41_LM_GUESS` in gated windows and deferred tails). |
| `STRATA_SSD_ROUTE_AHEAD_COUNTS` | `0` | `LM_ROUTE_AHEAD=1` with `PROMPT_KEEP` (`STRATA_DSV41_*` alias) | Exact (no bias) | Those early reads tell the cache's admission (`PROMPT_HOT`, `PROMPT_KEEP_DONE`, `PROMPT_LRU`) how many tokens have asked for the expert so far, where they otherwise give no count. Which records stay cached then follows how far the routing had come. |
| `STRATA_DSV41_L20_SKIP` | `0` | DSV4.1 with bounded replay (`STRATA_DSV41_REPLAY`) | Exact (no bias) | In a prompt chunk none of whose rows goes on into the replayed layers, the layer before them only fills its caches: its attention and MoE, whose output nothing reads, are left out. |
| `STRATA_DSV41_DEEP_RING` | `0` | DSV4.1 / Inkling 2 (2 GPUs; `STRATA_SSD_*` alias) | Exact (no bias) | Enable host SSD-cache read-ahead past the prompt share on GPU 0's layer-major windows (`deep_cap = hp.n_expert` when unset, scoped to GPU 0's layers and restored after the window loop) and release completed GPU 0 layer pins after each layer (`dpin` only on non-last windows so long-share `ppin` stays intact; both on the last window). |
| `STRATA_DSV41_RING_KEEP` | `0` | DSV4.1 | Exact | Keep single-layer GPU 1 experts in the ring across chunks (also defers single tail piece on 3+ chunk calls). |
| `STRATA_DSV41_TAIL_AHEAD` | `0` | DSV4.1 | Exact (no bias) | Pre-read (or pin-only when `WINDOW_GATE` + prompt route bias are active) deferred-tail experts during the last window. |
| `STRATA_DSV41_REPLAY_CONE` | `0` | DSV4.1 | Exact | Skip upper-layer rows outside the causal cone needed by the last token / checkpoints (`1` = disabled under DSpark, used in `strata-dsv41.json`; `2` = also enabled under `--draft-dspark` when DSpark does not read the final layer and `dsp_rows <= 128`, used in `-native` / `-ud-q2kxl`). |
| `STRATA_DSV41_LAST_RING` | `0` | DSV4.1 | Exact | Skip the final layer's (`n_layer - 1`) entire FFN/MoE half during prompts, streaming attention KV-ring rows only (`1` = disabled under DSpark, used in `strata-dsv41.json`; `2` = also enabled under DSpark when DSpark does not read the final layer, used in `-native` / `-ud-q2kxl`). |
| `STRATA_DSV41_DEEP_AHEAD` | `0` | DSV4.1 | Exact | Allow SSD cache read-ahead queue deeper than the bounce slot count (`4×`, or `16×` in one-window `LM_HOST`). |
| `STRATA_DSV41_STREAM_GATE` | unbounded (all chunks) | DSV4.1 | Exact | Max chunk token count using gated per-chunk streaming (`0` disables gated per-chunk streaming so every non-resident expert streams ahead). |
| `STRATA_DSV41_FIRST_AHEAD` | `0` | DSV4.1 | Exact | Speculatively stream the first layer ahead of routing for chunks `>= N` tokens (`1` = `2048`). |
| `STRATA_DSV41_GATE_AHEAD` | `0` | DSV4.1 | Exact | Speculatively stream the next layer ahead of routing in gated chunks `>= N` tokens. |
| `STRATA_DSV41_STOP_LAYERS` | `0` | DSV4.1, Inkling 2, ERNIE-5.5, Mistral 5 (each on 2 GPUs) | Exact | Allow cancellation between layers with rollback to last consistent chunk snapshot (on by itself in layer-major windows). |
| `STRATA_DSV41_ROOT_AT_SYSTEM` | `0` | DSV4.1 | Exact | Align root prompt checkpoint to the end of the system prompt. |
| `STRATA_DSV41_MARK_MIN` | `4096` | DSV4.1 | Exact | Minimum new-token span before placing a mid-read checkpoint mark (`0` = every read). |
| `STRATA_DSV41_PROMPT_KEEP_SHARE` | `0` (`0.0`–`1.0`) | DSV4.1 | Exact (no bias) | Fraction of SSD cache slots a prompt may fill under `PROMPT_KEEP`. |
| `STRATA_DSV41_PROMPT_KEEP_LONG` | `0` (`0.0`–`1.0`) | DSV4.1 | Exact (no bias) | Fraction of SSD cache slots retained for later chunks on multi-chunk prompts (`1` in templates). |
| `STRATA_DSV41_KEEP_LONG_ONE` | `0` | DSV4.1 | Exact (no bias) | Keep `PROMPT_KEEP_LONG` active even when a single layer-major window holds all chunks. |
| `STRATA_DSV41_KEEP_SPREAD` | `0` | DSV4.1 | Exact (no bias) | Spread `PROMPT_KEEP_LONG` share evenly across lower layers. |
| `STRATA_DSV41_PROMPT_KEEP_DONE` | `0` | DSV4.1 | Exact (no bias) | Past the share on short prompts, admit routed experts into slots from already-finished lower layers. |
| `STRATA_SSD_KEEP_DONE_LM` | `0` | SSD-tier layer-major prompts (`STRATA_DSV41_*` alias) | Exact (no bias) | Allow `PROMPT_KEEP_DONE` finished-layer slot recycling on 2–8 chunk single-window layer-major prompts (where each lower layer is read once and never revisited in the call). |
| `STRATA_DSV41_PROMPT_HOT` | `0` | DSV4.1 | Exact (no bias) | Past the share, admit experts routed by at least `1/N` of the chunk's rows (`26` in templates). |
| `STRATA_DSV41_PROMPT_LRU` | `0` | DSV4.1 | Exact (no bias) | Refresh SSD cache LRU/strong recency on prompt cache hits. |
| `STRATA_DSV41_PROMPT_ADMIT_COLD` | `0` | DSV4.1 | Exact (no bias) | Admit non-long prompt SSD reads into cold pre-prompt slots (`1` = capped at 1/3 pool when pool covers ≥60%; `2` = unconditional). |
| `STRATA_DSV41_PROMPT_CACHE_GUARD` | `0` | DSV4.1 | Exact (no bias) | Protect current/future-layer slots during `PROMPT_KEEP_LONG`, scale caps to active unparked slots, and prevent `RING_KEEP` evictions. |
| `STRATA_DSV41_PROMPT_CPU_SHARE` | `0` | The SSD tier (`STRATA_SSD_*` alias) | Exact (rounding) | Offload low-row-count RAM-cached experts to the CPU pool during prompt streaming (`1` = 64-token cap; `> 1` = cap `N` tokens/expert; `128` in the SSD-tier templates that set it). Single gated chunks, and Mistral 5's layer-major windows; the other families' layer-major windows with `STRATA_SSD_LM_CPU_SHARE=1`. Alters prompt rounding order vs. pure GPU (and adaptive EMA split varies unless `PROMPT_CPU_FRAC` is set). |
| `STRATA_SSD_LM_CPU_SHARE` | `0` | Gated layer-major windows with `PROMPT_CPU_SHARE` (`STRATA_DSV41_*` alias) | **Changes output** (rounding) | `PROMPT_CPU_SHARE` in those windows too: the layer's lightest experts held in RAM go to the CPU pool while the GPU takes the others. The CPU's kernels round differently from the GPU's, and which experts go follows measured rates, so the last bits can vary from run to run. |
| `STRATA_DSV41_PROMPT_CPU_FRAC` | `-1` (auto) | DSV4.1 | Exact (rounding) | Fixed fraction (`0.0`–`1.0`) of candidate RAM-cached layer experts sent to CPU under `PROMPT_CPU_SHARE` (overrides adaptive EMA split). |
| `STRATA_DSV41_PROMPT_GUESS` | `0` | DSV4.1 | Exact (no bias) | Max experts pre-read into cache per layer from one-layer-ahead router guesses in gated chunks. |
| `STRATA_DSV41_PROMPT_GUESS_HOT` | `-1` (`PROMPT_HOT`) | DSV4.1 | Exact (no bias) | Hotness divisor override for `PROMPT_GUESS` admissions. |
| `STRATA_DSV41_LM_GUESS` | `0` | DSV4.1 (`PROMPT_KEEP`) | Exact (no bias) | During `WINDOW_GATE` routing waits, pace up to `N` top-profile SSD reads; with route bias on, uses bounce slots (bypasses cache admission and is time-paced, so outputs can vary). |
| `STRATA_DSV41_RAM_AHEAD` | `0` | DSV4.1 | Exact (no bias) | In gated chunks `>= N` tokens, pre-copy RAM-cached experts of the next layer into free ring slots during routing wait. |
| `STRATA_X_CPU_READ` / `STRATA_X_SHARE` | `-1` (auto) | All (non-SSD) | Exact (rounding) | Env overrides for `--cpu-read` and `--share` (CPU vs. GPU prompt reduction rounding differs). |
| `STRATA_X_SHARE_FRAC` | auto | All (non-SSD) | Exact (rounding) | Fixed CPU/GPU split fraction for shared prompt streaming. |

#### 4. Route bias & output-changing switches
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_DSV41_ROUTE_BIAS` | `0` | DSV4.1 / Inkling 2 / Ling-3 / Mistral 5 | **Changes output** | Penalty subtracted from uncached SSD experts' router scores during decode (`0.3` in `strata-dsv41.json` and `strata-dsv41-native.json`; `0.5` in `strata-dsv41-ud-q2kxl.json` and `strata-dsv41-1214-q3q2u.json`; unset in the Inkling 2 and Ling-3.1 templates). The margin is on the scale the model's router ranks its experts by, so a value means different things to different models: Ling-3 and Mistral 5 Nano rank by a sigmoid between 0 and 1 plus a per-expert bias (`0.08` in `strata-ling32-iq2m.json`), Mistral 5 Flash by the logit plus that bias (`mistral5.router_bias_on_logits` in its file; `2.0` in `strata-mistral5-flash-mxfp4.json`). |
| `STRATA_DSV41_ROUTE_BIAS_PROMPT` | `0` | DSV4.1 / Inkling 2 / Ling-3 / Mistral 5 | **Changes output** | Apply route bias during prompt streaming as well as decode (`1` in `strata-dsv41-ud-q2kxl.json`, `strata-dsv41-1214-q3q2u.json`, `strata-ling32-iq2m.json` and `strata-mistral5-flash-mxfp4.json`). |
| `STRATA_DSV41_ROUTE_BIAS_PROMPT_MARGIN` | `ROUTE_BIAS` | DSV4.1 / Inkling 2 / Ling-3 / Mistral 5 | **Changes output** | Separate route-bias margin used during prompt streaming (`0.3` in `strata-dsv41-ud-q2kxl.json` and `strata-dsv41-1214-q3q2u.json`). |
| `STRATA_DSV41_ROUTE_BIAS_REFRESH` | `0` | DSV4.1 | **Changes output** | Rebuild the prompt route-bias table partway through a prompt (between windows, before tails, after reset; can vary across runs with concurrent stages). |
| `STRATA_DSV41_PEN_DEVICE` | `0` | DSV4.1 | Exact | Upload route-penalty table to device memory once per update instead of mapped host reads. |
| `STRATA_X_TC3` | `0` | All families | **Changes output** | Run prompt BF16/FP8 dense projections on tensor cores (`1` in ERNIE-5.5 template): `1` splits the activations exactly into 3 BF16 planes (exact products, FP32 sums in cuBLAS's order), `2` into 2 planes (16-bit mantissas) and `3` into 1 (BF16 activations) - `2` and `3` round the activations, a KLD check's choice. The tensor cores take a sub-batch only where the weights' and its planes fit the widening scratch; `STRATA_X_TC3_TILES=1` takes the others in token tiles, and an FP8 matrix larger than the scratch in row and token tiles. |
| `STRATA_X_TC3_TILES` | `0` | `STRATA_X_TC3` >= 1 | **Changes output** | Tiles for the sub-batches and matrices that do not fit the widening scratch whole, so that `TC3` covers them as well; without it those keep SGEMM. |
| `STRATA_X_TC3_HEADS` | `0` | All families (with `STRATA_X_TC3` >= 1) | **Changes output** | Run the per-head prompt products (`heads_mm`, such as ERNIE-5.5's and DeepSeek-V4.1's grouped `wo_a`) as batched strided tensor-core GEMMs, as many heads a call as the widening scratch holds, instead of one GEMM per head; the batched kernels sum in another order. CUDA only (the AMD gfx906 build keeps one GEMM per head). |
| `STRATA_DSV41_DENSE_Q6K` | `0` | DSV4.1 | **Changes output** | Re-quantize `Q8_0` dense projections to `Q6_K` at load to save VRAM. |
| `STRATA_DSV41_DENSE_Q8` | `0` | DSV4.1 | **Changes output** | Quantize `BF16` dense projections to `Q8_0` at load to save VRAM. |
| `STRATA_DSV41_ATTN_FAST_FP16` | `0` | DSV4, DSV4.1 and ERNIE-5.5 tensor-core attention | **Changes output** | The queries and the attention's probabilities as one scaled FP16 value each instead of a high + low pair: half the products, about 11 bits instead of 22. |
| `STRATA_DSV41_MHC_FUSE` | `0` | DSV4.1 decode | **Changes output** (rounding) | The mHC mixers' RMS in the same launch as the combine that writes its input; its sum runs in another order. |
| `STRATA_X_LATENT_CHUNK` | `0` | Latent-MoE families (Hy4, ERNIE-5.5, Mistral 5) | **Changes output** (rounding) | A prompt chunk's projections into and out of the latent MoE in one product over all its rows instead of one a sub-batch. Decode windows are the same either way. |
| `STRATA_M5_WAVE_BATCH_MOE` | `0` | Mistral 5 on the SSD tier, layer-major windows of 2 chunks and more | **Changes output** (rounding) | A layer's MoE once for all chunks of the window: each expert multiplies every chunk's rows in one product and leaves the GPU's ring at once, where it otherwise stays there until the window's last chunk and is multiplied once a chunk. An expert is read once a window either way. Its two buffers come out of the free VRAM for the window's length, a later GPU's `--vram-reserve-later-mib` included, if that leaves 192 MiB free; else the layer runs as at `0`. With a CPU share (`PROMPT_CPU_SHARE`) the last bits can vary from run to run. |
| `STRATA_M5_WAVE_GPU_ACCUM` | `0` | Mistral 5 layer-major windows whose layer needs more experts than the ring holds | **Changes output** (rounding) | Adds up the experts' weighted outputs on the GPU wave by wave, where the default keeps each one and merges them in routing order (more memory traffic, the single pass's bits). The waves' order can follow measured times when the CPU takes a share, so the last bits can vary from run to run. |

#### 5. Speculative decoding (DSpark, DFly2, DFlash, MTP)
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_SPEC_COUPLED_FULL` | `0` | Coupled drafts of requests that sample the whole vocabulary (`top_k` 0, `top_p` 1, `min_p` 0) | Exact (no bias) | `1`: the draft is drawn from the whole vocabulary with the noise the target's row will use, instead of from its 64 best tokens (`0`). Only the drafts change, and the probabilities the cost gate and `--spec-min-p` read with them. `1` in the DeepSeek-V4.1 templates with `SPEC_OPT` (`-1214-q3q2u`, `-native`, `-ud-q2kxl`). |
| `STRATA_SPEC_COUPLED` | unset (auto) | All families | Exact (no bias) | `1` enables coupled draft sampling; `0` disables default coupled drafting on DFly2 and DSV4.1 / ERNIE-5.5 DSpark+`SPEC_OPT` (does not override `--coupled-draft` or per-request settings). |
| `STRATA_SPEC_PROB` | `0` | Built-in MTP (Mistral 5, GLM-5.3, Ling-3, MiMo, DSV4) & DSpark (DSV4.1, ERNIE-5.5) | Exact in distribution (no bias) | Probabilistic speculative rejection sampling (Leviathan/Chen): drafter samples from `q` (`STRATA_SPEC_PROB_GATE`, `STRATA_SPEC_PROB_DT`, `STRATA_SPEC_MIN_TEMP`) and verifier runs exact rejection sampling `min(1, p(d)/q(d))` with residual `norm(max(0, p - q))`, including exact full-vocabulary rejection sampling when `top_k == 0`, `min_p == 0`, `top_p >= 1.0`. Falls back automatically on full-vocab nucleus (`top_k == 0, min_p == 0, top_p < 1.0`). |
| `STRATA_X_MTP_COST_GATE` | `0` | Built-in MTP drafters (Mistral 5, GLM-5.3, Ling-3, MiMo, DSV4) | Exact (no bias) | Enable renewal-reward `DflashGate` cost-aware draft depth selection for sequential MTP drafters (skipping extra chain steps when even `q = 1` cannot improve expected tokens/ms). |
| `STRATA_X_MTP_OVERLAP` | `0` | Built-in MTP drafters: resident ones, and Mistral 5's with its experts on the CPU pool | Exact | Launch resident MTP catch-up asynchronously right after verify sampling to overlap GPU drafting behind CPU upkeep, suffix updates, token emission, and recurrent rollback. |
| `STRATA_X_SFX_OVERRIDE` | `0` | All families with MTP/DSpark + `--suffix-draft` | Exact (no bias) | Allow long verbatim prompt-lookup matches (`>= 16` token match, `>= 3` continuation) to override an uncertain first draft (`d_prob[0] < 0.70`). |
| `STRATA_DSV41_SPEC_OPT` | `0` | DSV4.1, ERNIE-5.5 and every family on the SSD tier | Exact (no bias) | Enables DSpark cost-aware window gating (subtracting SSD wait from verify cost), coupled DSpark drafting, and robust gate smoothing. ERNIE-5.5's DSpark runs the cost gate with `--spec-policy cost` alone; `SPEC_OPT=1` adds the SSD-wait subtraction, coupled drafts by default, the robust smoothing and `STRATA_DSV41_DSPARK_GATE_CONF`. |
| `STRATA_SSD_GATE_CONCAVE` | `0` | `DflashGate` with `SPEC_OPT=1` (`STRATA_DSV41_*` alias) | Exact (no bias) | Fit verify window cost as sub-linear `a + b * (T - 1)^0.8` instead of linear `a + b * (T - 1)` to match cross-token CPU expert batching. |
| `STRATA_DSV41_SPEC_FILTER` | `0` | DSV4.1 / Inkling 2 / ERNIE-5.5 (SSD tier) | Exact (no bias) | Filters VRAM tier upkeep and SSD Strong-SLRU promotions to accepted draft rows only, and pauses cost-gate exploration while `DRIVE_GUARD` is engaged (`STRATA_DSV41_SPEC_SLOW_SKIP=1`: those windows also stay out of the gate's cost model). |
| `STRATA_SSD_DSPARK_EARLY` | `0` | Inkling 2 / DSV4.1 / ERNIE-5.5 + DSpark | Exact | Early-stops sequential DSpark Markov steps: on Inkling 2 via renewal-reward upper bound (`STRATA_SSD_DSPARK_EARLY` / `STRATA_DSV41_DSPARK_EARLY`); on DSV4.1 / ERNIE-5.5 (`STRATA_DSV41_DSPARK_EARLY=1`) once `DSPARK_CONF` / `DSPARK_CUM` cuts off further verification. |
| `STRATA_SSD_SUFFIX_POOL` | `0` | All families (`STRATA_X_SUFFIX_POOL` / `STRATA_DSV41_SUFFIX_POOL` aliases) | Exact (no bias) | Keep earlier turns in the suffix-lookup pool across requests with turn-boundary sentinels and incremental prefix bridging, and allow a long verbatim suffix match (`>= 10` tokens, `>= 2` continuation) to override an uncertain first draft (`< 0.45`). |
| `STRATA_SSD_LOOKUP_CHAIN` | `0` | All families (`STRATA_X_LOOKUP_CHAIN` / `STRATA_DSV41_LOOKUP_CHAIN` aliases) | Exact (no bias) | Chain suffix-lookup continuations after confident MTP/DSpark/DFlash drafts up to the active window cap (`SuffixDrafter::propose_after` + `DraftPolicy::chain`). |
| `STRATA_SSD_MISS_BUDGET` | `0` | SSD-streamed families (`STRATA_DSV41_MISS_BUDGET` alias) | Exact (no bias) | Track row-0 base SSD wait separately from marginal per-draft-row SSD wait inside `DflashGate` so both `--spec-policy cost` and `--spec-policy gate` trim draft budgets during SSD-heavy stretches. `STRATA_DSV41_SPEC_SLOW_SKIP=1` leaves the windows run while `DRIVE_GUARD` is engaged out of the gate's model. |
| `STRATA_SSD_SPEC_PIPE` | `0` | 2-GPU graph-captured decode (`STRATA_X_SPEC_PIPE` / `STRATA_DSV41_SPEC_PIPE` aliases) | Exact (no bias) | Pipeline two-GPU speculative verification (`T >= 4`) by splitting each window into halves `A` and `B`, overlapping GPU 1 on `A` with GPU 0 on `B` and skipping GPU 1 on `B` when `A` rejects early or hits EOS/`max_new`. On CPU-pool-bound SSD-streamed models, splitting `T` reduces cross-token CPU expert batching and hurts high-acceptance decode; leave off unless GPU decode dominates. |
| `STRATA_DSV41_DSPARK_CONF` | `0` | DSV4.1 / ERNIE-5.5 + DSpark | Exact (no bias) | Per-draft DSpark confidence-head floor (`0.30`–`0.65` in templates). |
| `STRATA_DSV41_DSPARK_CUM` | `0` | DSV4.1 / ERNIE-5.5 + DSpark | Exact (no bias) | Cumulative DSpark confidence product floor (`0.20`–`0.55` in templates). |
| `STRATA_DSV41_DSPARK_GATE_CONF` | `0` | DSV4.1 / ERNIE-5.5 + DSpark (with `STRATA_DSV41_SPEC_OPT=1`) | Exact (no bias) | Feed DSpark confidence-head probabilities into the cost-aware gate (`1` in the three DSpark templates of DeepSeek-V4.1). |
| `STRATA_DSV41_SPEC_SLOW_CONF` / `STRATA_DSV41_SPEC_SLOW_CUM` | `0` | DSV4.1 / ERNIE-5.5 (SSD tier) + DSpark | Exact (no bias) | Stricter confidence / cumulative floors applied while `DRIVE_GUARD` is engaged (requires `STRATA_DSV41_SPEC_OPT=1`). |
| `STRATA_DSV41_SPEC_SLOW_SKIP` | `0` | Drafting with `SPEC_FILTER` or `MISS_BUDGET` on the SSD tier | Exact (no bias) | `1` = windows run while `DRIVE_GUARD` is engaged are left out of the window gate's cost and rate model and the lookahead policy's (their times are the drive's). |
| `STRATA_DSV41_DSPARK_GRAPH` | `0` | DSV4.1 / ERNIE-5.5 + DSpark | Exact | Capture DSpark drafter forward pass in a CUDA graph. |
| `STRATA_DSV41_DSPARK_LOOKUP` | `0` | DSV4.1 / ERNIE-5.5 + DSpark | Exact (no bias) | Allow `--suffix-draft` prompt lookup alongside DSpark. |
| `STRATA_DSV41_DSPARK_ROWS` | auto | DSV4.1 / ERNIE-5.5 + DSpark | Exact | Override DSpark draft block length (`-1` = match request verify window). |
| `STRATA_DSV41_DSPARK_ROWS_DYN` | `0` | DSV4.1 / ERNIE-5.5 + DSpark | Exact | Dynamically size DSpark draft block length (`2..block`) from EMA accepted drafts (capped to `2` during DriveGuard slow mode; overridden by explicit `STRATA_DSV41_DSPARK_ROWS`). |
| `STRATA_DSV41_DSPARK_BF16_MARKOV` | `0` (ERNIE-5.5: on) | DSV4.1 / ERNIE-5.5 + DSpark | Exact | Keep DSpark Markov/transition weights in BF16 (ERNIE-5.5's drafter keeps them so unless `0`). |
| `STRATA_DSV41_DSPARK_W1_HOST` | `0` | DSV4.1 + DSpark | Exact (no bias) | The Markov head's embedding table (one row read a draft) in pinned RAM instead of VRAM; the VRAM it leaves goes to the expert slots. The same drafts. |
| `STRATA_DSV41_DSPARK_Q4_MARKOV` | `0` | DSV4.1 + DSpark | Exact (draft only) | The Markov head's output matrix as Q4_0 (its embedding in BF16): less VRAM, other drafts. |
| `STRATA_DSV41_DRAFT_Q4_HEAD` | `0` | DSV4.1 / ERNIE-5.5 + DSpark; Ling-3 and Mistral 5 + built-in MTP | Exact (draft only) | Quantize the drafter's LM head to Q4 to save drafter VRAM and speed up drafting (the verify keeps the full head: outputs unchanged; `1` in `strata-mistral5-nano-mxfp4.json`). |
| `STRATA_DSV41_DRAFT_HEAD_UNSPLIT` | `0` | DSV4.1 + DSpark (`DRAFT_Q4_HEAD=1`) | Exact (draft only) | Keep DSpark's Q4 LM head unsplit on the drafter's GPU so `dspark_draft` runs `lm_head_draft` + `argmax_prob_w` inside its captured CUDA graph without a cross-GPU PCIe hop (uses +178 MiB on the drafter's GPU). |
| `STRATA_DSV41_DSPARK_VRAM_MIB` | `0` | DSV4.1 / ERNIE-5.5 + DSpark (`STRATA_DSV41_DSPARK_GRAPH=1`) | Exact (draft only) | Keep DSpark's most routed experts on the drafter's GPU: `N` MiB of its VRAM, taken before the trunk's expert slots are sized. A block's routed experts that are resident run in the grouped GPU kernels, the others in the CPU pool; between draft steps an expert that is routed more often takes a free slot or a colder one's. |
| `STRATA_DSV41_DSPARK_VRAM_FAST` | `0` | DSV4.1 + DSpark (`DSPARK_VRAM_MIB > 0`) | Exact (draft only) | Warm empty DSpark VRAM slots at up to 8 experts/step with a `0.5` heat floor (matching ERNIE-5.5) instead of 2 experts/step at `2.5`. |
| `STRATA_DSV41_DSPARK_VRAM_PROFILE` | none | DSV4.1 / ERNIE-5.5 + DSpark (`DSPARK_VRAM_MIB > 0`) | Exact (draft only) | File path to load saved DSpark VRAM expert heat at startup (preloading the hottest experts before token 0) and persist accumulated heat atomically on exit. |
| `STRATA_DSV41_DRAFT_EXPS_QTYPE` | none | DSV4.1 + DSpark; Ling-3 + resident MTP; Mistral 5 + resident MTP by `STRATA_SSD_DRAFT_EXPS_QTYPE` / `_CACHE` only | Exact (draft only) | Re-quantize drafter routed experts (e.g., `q2_K`, `iq2_xxs`): shrinks DSV4.1 DSpark's pinned RAM arena & CPU MoE compute, and shrinks Ling-3 / Mistral 5 resident MTP VRAM (freeing trunk VRAM expert slots). |
| `STRATA_DSV41_DRAFT_EXPS_CACHE` | none | DSV4.1 + DSpark; Ling-3 and Mistral 5 + resident MTP (`STRATA_SSD_*` alias) | Exact (draft only) | Disk cache path for re-quantized drafter expert weights (avoids re-quantizing every start). Ling-3's and Mistral 5's is made again when the model file's size or time changes. |
| `STRATA_X_MTP_ARENA` / `STRATA_X_MTP_VRAM` / `STRATA_X_MTP_TRUNK_HEAD` | `0` | DSV4 + `--draft-mtp` | Exact | Placement overrides for `--draft-mtp` weights (`ARENA` = pinned RAM, `VRAM` = GPU resident, `TRUNK_HEAD` = reuse trunk embedding/head). |
| `STRATA_X_MTP_CHAIN_H` | `res` | GLM-5.3 + `--mtp` | Exact (draft only) | MTP chain input: `res` (residual, default) or `norm` (normed block output; ignored on DeepSeek-V4). |

#### 6. Engram (DeepSeek-V4.1 & Hy4-flash)
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_DSV41_ENGRAM_GGUF` | none | DSV4.1 | Exact | Path to the GGUF shard holding `per_layer_token_embd.weight` when sharing one Engram table across quants. |
| `STRATA_DSV41_EG_ROW_CACHE_MIB` | `256` (`0` = off) | DSV4.1 | Exact | RAM row cache size (MiB) for Engram table lookups (`512` in `strata-dsv41-native.json`, `1024` in `strata-dsv41-1214-q3q2u.json` and `strata-dsv41-ud-q2kxl.json`). |
| `STRATA_DSV41_EG_CACHE_PATH` | none | DSV4.1 (`EG_ROW_CACHE_MIB` > 0) | Exact | A file the Engram row cache is written to when the engine ends and read back from at the next start. It carries the table's identity and checksums; a file of another table, or a damaged one, is not used. |
| `STRATA_DSV41_EG_CLOCK` | `0` | DSV4.1 / Hy4 | Exact | Use 4-way CLOCK replacement instead of FIFO in the Engram row cache. |
| `STRATA_DSV41_EG_FAST` | `0` | DSV4.1 | Exact | Read direct-GGUF prompt Engram misses through a coalesced `io_uring` pipeline (with multi-threaded `pread` fallback), deduplicating 4 KiB pages within each `<= 16,384`-token slice and coalescing contiguous spans (0 gap bytes). |
| `STRATA_DSV41_EG_QD` | `48` (`1`–`128`) | DSV4.1 (`EG_FAST=1`) | Exact | Queue depth for `STRATA_DSV41_EG_FAST=1` `io_uring` Engram submissions; when `STRATA_DSV41_EG_GUARD=1` and `DRIVE_GUARD` engages, throttles to `min(QD, 8)` while an Engram fetch is actively waited on and `1` otherwise (a decode window's reads: `STRATA_DSV41_EG_DECODE_ROWS`). |
| `STRATA_DSV41_EG_DECODE_DIRECT` | `1` with `EG_FAST=1` | DSV4.1 | Exact | Windows of fewer than 64 tokens read their Engram rows through `EG_FAST`'s pipeline too. `0`: through the mapped table, as without `EG_FAST`. |
| `STRATA_DSV41_EG_GUARD` | `0` | DSV4.1 | Exact | Throttle direct Engram reads when `DRIVE_GUARD` detects SSD slow mode (those of windows under 64 tokens follow it without this switch). |
| `STRATA_DSV41_EG_AHEAD` | `0` | DSV4.1 | Exact | Prefetch next chunk's Engram rows while current chunk runs. |
| `STRATA_DSV41_EG_LATE` | `0` | DSV4.1 | Exact | Fetch decode-window (`T <= kTmax`) Engram rows on a helper thread after launching CUDA graphs rather than before graph launch (waits inside GPU 0's graph before the first Engram layer; does not affect prompt chunks). |
| `STRATA_DSV41_EG_WINDOW` | `0` (unbounded) | DSV4.1 | Exact | Batch window size for Engram row prefetches (`1024` in templates; bounded when DriveGuard engages). |
| `STRATA_DSV41_EG_SCALES_PRELOAD` | `0` | DSV4.1 | Exact | Read the binary Engram pack's scale tables into the page cache at startup. No effect where the Engram table comes from a GGUF (`-m` or `STRATA_DSV41_ENGRAM_GGUF`): its rows carry their scales. |
| `STRATA_DSV41_EG_RING` | `1` (`0` = off) | DSV4.1 | Exact | Enable early Engram staging ring under `EG_LATE`. |
| `STRATA_DSV41_EG_DECODE_ROWS` | `32` | DSV4.1 | Exact | The reads a decode window (up to 8 tokens) keeps in flight while the drive guard holds the rest down, at most `STRATA_DSV41_EG_QD` (`0`: held down like the rest). |
| `STRATA_DSV41_EG_DEDUP` / `STRATA_DSV41_EG_FIRST` / `STRATA_DSV41_EG_URGENT` / `STRATA_DSV41_EG_SYNC` | `0` | DSV4.1 | Exact | Fine-grained scheduling/priority knobs for Engram vs. expert SSD reads. |
| `STRATA_DSV41_EG_DIRECT` / `STRATA_DSV41_EG_READER` | `0` | DSV4.1 (legacy pack) | Exact | Direct-I/O and reader-thread switches for the older binary Engram pack layout. |
| `STRATA_DSV41_EG_CACHE_MIB` / `STRATA_DSV41_EG_INFLIGHT` | `1024` / `64` | DSV4.1 (legacy pack) | Exact | Cache size (MiB) and max in-flight reads for the older binary Engram pack layout. |
| `STRATA_DSV41_NO_ENGRAM` | `0` | DSV4.1 | **Changes output** | Disable Engram layers entirely (testing/ablation only). |
| `STRATA_HY4_EG_CACHE_MIB` | `2048` (`0` = off) | Hy4-flash | Exact | Engram row cache size (MiB) for Hy4-flash. |
| `STRATA_HY4_EG_AHEAD_THREADS` / `STRATA_HY4_EG_WILLNEED_PROMPT` | `32` / `0` | Hy4-flash | Exact | Hy4-flash Engram prefetch thread count and prompt `WILLNEED` hint. |
| `STRATA_HY4_EG_QK_EPS` | F32 machine eps (`1.1920929e-7`) | Hy4-flash | **Changes output** | Override Engram Q/K RMSNorm epsilon (e.g., `bf16` = `2^-7` = `0.0078125`). |

#### 7. Vision encoders & image batches
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_DSV41_VISION_ATTN` | default | DSV4.1 (`vision_dsv41.py`) | Exact | Set `fused` to use fused scaled dot-product attention in the ViT worker. |
| `STRATA_DSV41_VISION_ATTN_ROWS` | `0` (all) | DSV4.1 (`vision_dsv41.py`) | Exact | Tile ViT attention queries `N` rows at a time (`1024` in templates). |
| `STRATA_DSV41_VISION_DTYPE` | `bf16` | DSV4.1 (`vision_dsv41.py`) | Exact/precision | ViT compute dtype (`fp32` or `bf16`; `fp32` in templates). |
| `STRATA_DSV41_VISION_EARLY` | `0` | DSV4.1 (`server.py` / `vision_dsv41.py`) | Exact | Allow engine startup to proceed once vision weights are in RAM. |
| `STRATA_DSV41_VISION_WARMUP` | `0` | DSV4.1 (`vision_dsv41.py`) | Exact | Run one warm-up image encode before marking the vision worker ready. |
| `STRATA_DSV41_PIC_MERGE` | `0` | DSV4.1 | Exact | Merge picture spans with adjacent text into one prompt batch (works with or without `--draft-dspark`). |
| `STRATA_DSV41_PIC_NO_EVICT` | `0` | DSV4.1 | Exact (no bias) | Avoid evicting cached text experts during image-dominant prompt streams. |
| `STRATA_DSV41_VENC_LEND` | `0` | DSV4.1 | Exact | Force on-GPU vision workspace to borrow GPU 0 expert slots even if free VRAM exists. |
| `STRATA_HY4_VISION_DTYPE` | `fp32` | Hy4-flash (`vision_hy4.py`) | Precision | Hy4 vision worker compute dtype (`fp32` or `bf16`). |
| `STRATA_HY4_VISION_GELU` | `tanh` | Hy4-flash (`vision_hy4.py` / `hy4_vision.cu`) | Precision | Hy4 vision GELU variant (`tanh` or `erf`). |

#### 8. CPU pool & SIMD kernels (`src/kernels/cpu/`)
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_POOL_SPREAD` | `0` | All families | Exact | Spread expert-row jobs evenly across CPU workers. |
| `STRATA_POOL_PIPELINE` | `0` | All families | Exact | `1` pipelines the gate/up and down CPU pool stages; `2` also gives each expert cache-line-aligned slices in wave-of-4 expert-major order so parallel experts stay L2/L3-hot without head-of-line tail stalls (the same outputs). |
| `STRATA_POOL_TASKS` | `0` (auto) | All families | Exact | Target task granularity per CPU pool dispatch (`160`–`320` in templates). |
| `STRATA_POOL_SMT` | `0` | All families | Exact | Include SMT siblings after physical cores on non-hybrid CPUs. |
| `STRATA_POOL_SPIN_US` | `20000` (20 ms) | All families | Exact | Worker spin-wait duration (microseconds) before sleeping. |
| `STRATA_MX512_V` | `1` | AVX-512 CPUs (MXFP4) | Exact | `2` enables AoS activation pack + pre-offset FP4 table (`2` in `strata-dsv41-native.json`, `strata-dsv41-ud-q2kxl.json`, `strata-dsv41-1214-q3q2u.json` and `strata-mistral5-flash-mxfp4.json`). |
| `STRATA_MX512_MIN` | `2` | AVX-512 CPUs (MXFP4) | Exact | Min tokens per expert to run the 512-bit MXFP4 kernel (`1` in the `strata-dsv41-native.json`, `-ud-q2kxl` and `-1214-q3q2u` templates and in `strata-mistral5-flash-mxfp4.json`). |
| `STRATA_MX512_FAST_GLU` | `0` | AVX-512 CPUs, experts with SwiGLU in MXFP4, Q2_K, Q3_K or an IQ format (not ERNIE-5.5's SiTU-GLU) | **Changes output** (rounding) | The experts' SwiGLU on the CPU with a 16-wide exponential whose last bits can differ from the default's. MXFP4, Q2_K and Q3_K: in the multi-token kernels only, with `STRATA_MX512_V=2` / `STRATA_Q2K_MT` / `STRATA_Q3K_MT` (an MXFP4 expert with one token: with `STRATA_MX512_MIN=1`). The IQ formats: in the rows of `STRATA_IQ512_ZMM=1` only (its row says on which CPUs they run). |
| `STRATA_M5_AVX512_TANH` | `0` | AVX-512 CPUs, Mistral 5 | **Changes output** (rounding) | The experts' clamped squared-ReLU on the CPU with a 16-wide tanh whose last bits can differ from `std::tanh`'s. Needs `STRATA_MX512_V=2`; an expert with one token takes it with `STRATA_MX512_MIN=1`. |
| `STRATA_MX512_PF` | `0` (rows) | AVX-512 CPUs (MXFP4) | Exact | Software prefetch row distance for MXFP4 AVX-512 rows (`0` = off). |
| `STRATA_NO_MX512` | off (unset) | AVX-512 CPUs (MXFP4) | Exact | Disable the 512-bit MXFP4 CPU kernel and the 512-bit Q8_K activation quantizer (both fall back to AVX2 / ggml, the same bytes); any set value disables. The Q2_K / Q3_K kernels have their own switches (`STRATA_Q2K_MT`, `STRATA_Q3K_MT`). |
| `STRATA_MX256_MIN` / `STRATA_MX256_PF` / `STRATA_NO_MX256` | `4` / `0` / off (unset) | AVX2 CPUs (MXFP4) | Exact | Multi-token threshold, prefetch row distance, or disable for AVX2 MXFP4 kernel. |
| `STRATA_IQ512_ZMM` | `0` | AVX-512BW CPUs (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`) | Exact | 512-bit ZMM decode/multiply path inside `iq_avx2.cpp` for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS` (`1` in `strata-dsv41-native.json`, `strata-dsv41-ud-q2kxl.json`, and `strata-inkling2-ud-q2kxl.json`). For `IQ2`/`IQ3` formats, reached when `iq512_rows_ok()` is false (non-VNNI CPUs with `STRATA_IQ512_BW` unset, or an AVX-512BW CPU with `STRATA_NO_IQ512` set), never on a CPU with AVX-VNNI; for `IQ4_XS` (not in `iq_avx512.cpp`), reached on non-VNNI AVX-512BW CPUs even when `STRATA_IQ512_BW=1`, and not reached on AVX-512-VNNI CPUs even with `STRATA_NO_IQ512=1`. |
| `STRATA_IQ512_BW` / `STRATA_NO_IQ512` | `0` / off (unset) | AVX-512BW CPUs (IQ2/IQ3) | Exact | Opt in to `iq_avx512.cpp` on AVX-512BW-without-VNNI CPUs (`=1`; overrides and bypasses `STRATA_IQ512_ZMM`), or disable `iq_avx512.cpp` (any set value). |
| `STRATA_IQ512_BW_MIN` | `1` | AVX-512 CPUs (IQ2/IQ3) | **Changes output** | Minimum token-group size to prefer the AVX-512 `iq512` kernel over the AVX2 `iq256` kernel; values `> 1` change rounding by group size even when `STRATA_IQ_MT_MIN=1` is set. |
| `STRATA_IQ_GATHER` | off (unset) | AVX-512BW CPUs (IQ2/IQ3) | Exact | Opt in to AVX-512 gather lookups; **any** set value (including `0`) turns it ON — leave unset to disable. |
| `STRATA_IQ_MT_MIN` | `2` (or `1` on gathered AVX2 IQ) | IQ2/IQ3 | Exact (rounding on 1-tok) | Min tokens per expert for multi-token IQ kernel (`1` in the `strata-dsv41-native.json`, `-ud-q2kxl` and `-1214-q3q2u` templates and in the Inkling 2 and Ling-3 ones). |
| `STRATA_IQ3S_MT1` | off (unset) | IQ3_S (gathered AVX2) | Exact (1-tok rounding) | Use multi-token IQ3_S kernel for 1-token groups; **any** set value (including `0`) turns it ON — leave unset to disable. |
| `STRATA_IQ256_GATHER` / `STRATA_IQ_PREFETCH` | auto / `2048` (bytes) | IQ2/IQ3 | Exact | AVX2 gather override (`0`/`1`) and software prefetch distance in bytes (`0` = off). |
| `STRATA_NO_IQ_ONE` | off (unset) | IQ2/IQ3 (AVX2) | Exact (rounding fallback) | Disable the automatic `mt_min=1` single-token multi-token threshold override on gathered AVX2 IQ formats (restores `mt_min=2`). |
| `STRATA_NO_IQ256` / `STRATA_NO_IQ128` / `STRATA_NO_IQ4NL` | off (unset) | IQ2/IQ3/IQ4_NL | Exact (rounding fallback) | Escape hatches disabling AVX2 IQ, AVX1 IQ, or multi-token IQ4_NL CPU kernels (any set value disables). |
| `STRATA_Q2K_MT` / `STRATA_Q3K_MT` / `STRATA_KQ256` / `STRATA_Q2_BITPLANE` | `0` | Q2_K / Q3_K / Q4_K,Q5_1,Q8_0 / Q2_0 | Exact; `Q3K_MT=2`: **changes output** (rounding) | Opt-in multi-token AVX-512BW Q2_K (`1` in `strata-dsv41-*.json`) and Q3_K (`1` = bitwise-equal direct AVX-512BW; `2` = the same exact integer sums through `BlockQ8K::bsums`, added up in another FP32 lane order, so an output's last bits can differ: `2` in `strata-dsv41-1214-q3q2u.json` and `strata-dsv41-ud-q2kxl.json`, `1` for the default's bits), multi-token AVX2 Q4_K gate/up + Q5_1/Q8_0 down, and bit-plane Q2_0 CPU kernels. |
| `STRATA_CPU_YMM` | off (unset) | Q2_0 (AVX-512) | Exact (rounding) | Drop Q2_0 row dot from 512-bit ZMM to 256-bit YMM lanes (any set value). |
| `STRATA_FORCE_AVX2` / `STRATA_FORCE_ISA` / `STRATA_NO_AVXVNNI` | off (unset) | CPU dispatch (tests) | Exact | Force CPU ISA dispatch down to `avx2`, `avx`, or `sse`, or disable AVX-VNNI detection. |
| `STRATA_NO_Q8K_AVX2` / `STRATA_NO_Q8K_AVX1` | off (unset) | CPU activation quant | Exact | Fall back to scalar Q8_K quantization (any set value). |

#### 9. Model-specific layout & execution switches
| Switch | Default | Scope | Exact? | Purpose |
| --- | --- | --- | --- | --- |
| `STRATA_HY4_KV_GROW` | `0` | Hy4-flash | Exact | Allocate Hy4 sparse KV cache dynamically as context grows (`1` in `strata-hy4.json`). |
| `STRATA_HY4_KV_GROW_INIT` / `STRATA_HY4_KV_GROW_STEP` | auto | Hy4-flash | Exact | Initial size and growth increment (tokens) for `STRATA_HY4_KV_GROW`. |
| `STRATA_ERNIE_KV_GROW_INIT` / `STRATA_ERNIE_KV_GROW_STEP` | auto | ERNIE-5.5 | Exact | Initial size and growth increment (tokens) for ERNIE-5.5 dynamic KV (`STRATA_ERNIE_KV_GROW` is on by default). |
| `STRATA_INKLING2_KV_GROW` / `STRATA_SSD_KV_GROW` | auto (on when `--max-context > 32768`) | Inkling 2 Small | Exact | Allocate Inkling 2 global attention and DSpark global KV caches dynamically via CUDA VMM as context grows (`STRATA_INKLING2_KV_GROW` takes precedence over `STRATA_SSD_KV_GROW` / `STRATA_DSV41_KV_GROW`). |
| `STRATA_SSD_KV_GROW_INIT` / `STRATA_SSD_KV_GROW_STEP` | `16384` / `16384` | Inkling 2 Small | Exact | Initial mapped rows (min `1024`; `20480` in `strata-inkling2-ud-q2kxl.json`) and growth increment (min `256`) for Inkling 2 dynamic KV (falls back to `STRATA_DSV41_KV_GROW_*`, then `STRATA_HY4_KV_GROW_*`). |
| `STRATA_INKLING2_MMA_GEMV` | `1` (SM 8.0+) | Inkling 2 Small | **Changes output** (`T >= 2`) | INT8 tensor-core `Q6_K` (`T >= 2`) and `Q8_0` (`T >= 3`) decode projections and LM head on SM 8.0+; Inkling 2 speculative decoding is exact in distribution, and setting `STRATA_INKLING2_MMA_GEMV=0` falls back to `native_mmvq` for output identical to plain decoding. |
| `STRATA_ERNIE_PERMUTE_COPY` | `0` | ERNIE-5.5 | Exact | Force explicit `permute_abc` layout copies during 1-token ERNIE decode (`T == 1`; prompt streaming `T > 1` always runs them, while `0` skips identity copies in place at `T == 1`). |
| `STRATA_ERNIE_FUSE` | `0` | ERNIE-5.5 | **Changes output** | Fuse ERNIE-5.5 kernels: VHA with its RoPE or its sigmoid gate, the HCA compressor's one-token step, the attention gate into `wo_a`'s FP8 kernel (one token) or its permute (windows and prompt reads), the mHC post-mix with the next half's RMS, and FP8 projection pairs (`q_b` + the attention gate, `q_a` + `kv_a`, the shared expert's gate + up) through `gemv_pair_w`. The RMS's sum runs in another order (and, under `STRATA_X_FP8_MMA=4`, the pairs' kernel too), so the outputs are not `0`'s bits. The mHC + RMS fusion runs in captured decode graphs only: eager windows (before a window's graph is captured, under a recorder, graphs off) keep the separate RMS. |
| `STRATA_HY4_MMA_ATTN` | `0` | Hy4-flash (sparse and sliding-window layers, the DFly2 drafter), ERNIE-5.5 (DSA layers); SM 8.0+ | **Changes output** | Tensor-core attention over the selected cells (FP16 high + low operand pairs, FP32 accumulation, the softmax in the log2 domain) in place of the scalar kernel. |
| `STRATA_DSV41_PRELOAD` | `0` (on by default for Hy4, ERNIE-5.5, Inkling 2 and Mistral 5 BF16/F32 GEMVs and `combine_pairs`) | All families (`kernels.cu`, `dsv4_kernels.cu`) | Exact | Preload each thread's values/weights before the inner loop in `rms_norm`, `combine_pairs`, F32/BF16/FP8 GEMVs (`gemv_f32_w`, `gemv_f32_part_launch`, `gemv_pair_w`, `gemv_bf16_w`, `gemv_fp8_w`), and `dsv4_route` / `dsv4_route_publish` (`1` in all three `strata-dsv41*.json` templates and `strata-inkling2-ud-q2kxl.json`; `0` disables Hy4/ERNIE/Inkling 2/Mistral 5 defaults). |
| `STRATA_DSV41_HASH_POOL` / `STRATA_DSV41_HASH_WIDE` / `STRATA_DSV41_ROUTE_PUBLISH` | `0` | DSV4.1 / Inkling 2 (`STRATA_SSD_*` alias) | Exact | Parallel CPU-pool record hashing, wide hash staging, and async route-table publication (`1` in all three `strata-dsv41-*.json` templates and `strata-inkling2-ud-q2kxl.json`). |
| `STRATA_DSV41_DM_ALIAS` | `0` | Any family with `n_embd > 2 * n_ff_exp` (`STRATA_SSD_DM_ALIAS` alias) | Exact | Alias prompt MoE down-projection scratch over `gu` rows (`1` in all three `strata-dsv41-*.json` templates; requires `STRATA_X_MOE_ALIAS` on). |
| `STRATA_DSV41_BF16_W` / `STRATA_DSV41_CAND_ONLY` / `STRATA_DSV41_CAND_STAGE` / `STRATA_DSV41_HC_SPLIT` / `STRATA_DSV41_HEADS_MMVQ` / `STRATA_DSV41_IDX32` / `STRATA_DSV41_MIX_FUSED` / `STRATA_DSV41_MIX_SIDE` / `STRATA_DSV41_WOA_BATCH` | `0` | DSV4.1 | Exact | Opt-in DeepSeek-V4.1 GPU kernel fusions enabled together (`1`) in all three `moex/configs/strata-dsv41-*.json` templates. |
| `STRATA_DSV41_CAND_KEYS` | `1` | DSV4.1 | Exact | The candidate blocks of the attention's indexer (layer `candidate_source_layer`) are picked from the blocks' best scores computed once, where the selection otherwise reads the scores again at every step - a cost that grows with the context. The same blocks either way. Up to four selections of a run, outside captured graphs (the first, then the first past 64K, 256K and 768K visible rows), are checked against the one kernel; rows that differ are replaced by its own, and the run keeps it from then on, its decode windows without graphs. Its block keys take 4 bytes per block of 8 visible rows per row of a score block on the stage that holds that layer (at a 1,048,576-position context: 8 rows of the decode scratch, 64 of a prompt's), which `0` leaves out. `0` = the one kernel. |
| `STRATA_DSV41_SEL_LIST` | `1` | DSV4.1 (`STRATA_DSV41_CAND_ONLY=1`) | Exact | An index source after the candidates' source picks its top-k from the candidates' rows alone, where it otherwise masks and reads every visible row - a cost that grows with the context. The same rows in the same order; checked as `STRATA_DSV41_CAND_KEYS` is. `0` = the mask and the select over every row. |
| `STRATA_B3_KV_GROW` / `STRATA_B3_KV_GROW_INIT` / `STRATA_B3_KV_GROW_STEP` | auto (on when `--max-context > 16384`) / `16384` / `16384` | Ling-3.1 / 3.2-flash | Exact | Dynamic VMM growth for Ling-3 MLA KV caches (disabled if any of `STRATA_SSD_KV_GROW`, `STRATA_DSV41_KV_GROW`, or `STRATA_B3_KV_GROW` is `0`; `INIT`/`STEP` read `STRATA_SSD_KV_GROW_*`, then `STRATA_DSV41_KV_GROW_*`, then `STRATA_B3_KV_GROW_*`). |
| `STRATA_B3_BF16_ROUTER` | `0` | Ling-3.1 / 3.2-flash | Exact | Store exact BF16-valued F32 MoE routers in BF16 (automatically falls back to F32 if any weight is non-BF16; `1` in `strata-ling3-iq2m.json` and `strata-ling32-iq2m.json`). |
| `STRATA_B3_MTP_CPU` | `0` | Ling-3.1 / 3.2-flash + `--spec` | Exact | Keep NextN MTP routed experts off VRAM on the CPU pool instead of reserving resident VRAM slots. On the SSD tier they get a pinned pool of their own in the RAM cache, out of `--ssd-cache-gib`, which the trunk's experts never evict. |
| `STRATA_B3_NO_MLA_MMA` | `0` | Ling-3.1 / 3.2-flash (SM 8.0+) | **Changes output** | Disable the default SM 8.0+ Tensor-Core MLA attention kernel and fall back to the scalar CUDA MLA kernel. |
| `STRATA_B3_MLA_FAST_FP16` | `0` | Ling-3.1 / 3.2-flash (SM 8.0+) | **Changes output** | Use single-FP16 Q/P operands instead of hi+lo FP16 split pairs in the Tensor-Core MLA attention kernel. |
| `STRATA_B3_YARN_FACTOR` (+ `STRATA_B3_YARN_ORIG_CTX`, `_BETA_FAST`, `_BETA_SLOW`, `_MSCALE`, `_MSCALE_ALL`) | unset (`1.0`, off) | Ling-3.1 / 3.2-flash (`bailingmoe3`) | **Changes output** | Opt-in YaRN RoPE scaling for 1M context (`STRATA_B3_YARN_FACTOR=4` with `--max-context 1048576`, defaults `orig=262144, beta_fast=32, beta_slow=1, mscale=1, mscale_all=0` matching upstream's SGLang override; off by default so native 256K is byte-identical). |
| `STRATA_LING32_VENC_FUSED` | `1` | Ling-3.2-flash (`vision`) | Exact (fp32) | Fused fp32 online-softmax attention in `ling32_vision.cu`; `0` falls back to cuBLAS SGEMM + `k_softmax`. |
| `STRATA_M5_KV_GROW` / `STRATA_M5_KV_GROW_INIT` / `STRATA_M5_KV_GROW_STEP` | auto (on when `--max-context > 16384`) / `16384` / `16384` | Mistral 5 (`mistral5`) | Exact | Dynamic VMM growth for Mistral 5 Sparse MQA KV and DSA indexer caches (disabled if `STRATA_SSD_KV_GROW`, `STRATA_DSV41_KV_GROW`, or `STRATA_M5_KV_GROW` is `0`). |
| `STRATA_M5_IDX_SCORES_KG` | `1` | Mistral 5 (`mistral5`) | Exact | The DSA indexer's scores with 4 lanes a position (2 positions a group, prompt blocks' rows sharing each key's loads); `0`: the 32-lane kernels. |
| `STRATA_M5_IDX_MMA` | `0` | Mistral 5 (`mistral5`, SM 8.0+ CUDA) | **Changes output** | The FP8 DSA indexer's scores (4 or 8 heads of 128) on FP16 `mma.sync.aligned.m16n8k16` tensor cores: prompt blocks from 4 rows (4 heads) or 2 rows (8 heads: Mistral 5 Flash, so its decode windows of two rows and more too). The FP8 inputs are held exactly and the sums are FP32, but in another order than the default kernel's: the scores' last bits differ and so can the 2,048 positions a row picks. `1` in `strata-mistral5-flash-mxfp4.json`. |
| `STRATA_M5_MQA_MMA` | `0` | Mistral 5 (`mistral5`, FP8 KV, SM 8.0+ CUDA) | **Changes output** | Prompt rows' sparse attention on FP16 tensor cores: the queries and the probabilities as FP16 values, each selected key and value staged once for all heads. |
| `STRATA_M5_SELECT_MC` | `1` | Mistral 5 (`mistral5`) | Exact | The top-2048 selection over several blocks a row past 32,768 positions (blocks of more than 8 rows past 262,144, or past 32,768 too where the scores came with their tile keys: `STRATA_M5_SEL_PRUNE`); the same positions in the same order; `0`: one block a row. |
| `STRATA_M5_MQA_HEADS16` | `1` | Mistral 5 (`mistral5`) | Exact | Prompt rows' sparse attention with 16 query heads a block (each selected key gathered once); `0`: 8 heads a block. Decode's split-K takes 16 too once its grid has 48 blocks at that width (splits x heads/16 x rows), else 8. The same bits either way. |
| `STRATA_X_FP8_INLINE` | engine default (`1` for Mistral 5, `0` otherwise) | FP8 warp kernels | Exact | Decode every FP8 weight inline (the same values) instead of an out-of-line call for blocks holding an exponent-0 code: the code's bits placed as an F32's and one multiply by the block's power of two (`e4m3_sm`; the same float for all 256 codes at every scale byte the loader makes, 10-127; PTX `mul.rn.f32`, no flush to zero). With it, a two-column window over an input at most 3,072 wide and at most 4,096 rows runs one row a warp (the same bits as two). `1` in both `strata-dsv41-1214-q3q2u.json` and `strata-dsv41-ud-q2kxl.json`. Off: the kernels without inline decode. |
| `STRATA_X_FP8_PIPE` | engine default (`1` for DeepSeek-V4.1, `0` otherwise) | FP8 GEMVs (`STRATA_X_FP8_MMA` 3/4 windows, one-column warp path) | Exact | Windows of 2-8 rows: the multi-row kernel with each 256-column chunk's weights loaded a chunk ahead (and for most shapes the window's inputs before the decode), rows a warp chosen per shape class; one column: one row a warp. The same products in the same order, so the same bits for every choice. `0`: the kernels as before. |
| `STRATA_DSV41_BOUNCE_PAR` | `1` for DeepSeek-V4.1 and Mistral 5, `0` for the other families | The SSD tier (`STRATA_SSD_*` alias; `0`/`1` decides for every family) | Exact | Between windows, an incoming swap from an unpinned (Tier-2b) cache slot is copied into its pinned bounce buffer by the idle CPU pool in 16 slices instead of one host `memcpy` (the same bytes). `0`: one memcpy. |
| `STRATA_DSV41_TAKE_BATCH` | `0` | DSV4.1 SSD tier (`STRATA_SSD_*` alias) | Cache contents (not proven the same picks) | Opt-in: a swap round's copy-out victims picked from one pass over the pool's slots (including under elastic Tier-2b; the coldest 24 of each segment, ties in scan order, the probation share recounted at each pick; a changed candidate, a freed/parked slot or a used-up list means a new pass) instead of one full scan a swap. A slot that turns eligible mid-round other than by being freed (a hold or a pin released) is not seen until the next pass, so a pick can differ from the scan's: which records the cache keeps (with the route bias, the routing that follows them). `STRATA_X_TAKE_CHECK=1` also runs the scan and counts any difference. |
| `STRATA_DSV41_PEN_FAST` | `1` for DeepSeek-V4.1, `0` for the other families | DSV4.1 route bias (`STRATA_SSD_*` alias; `0`/`1` decides for every family) | Exact | The route bias's table rebuilt a layer at a time from a held-somewhere mask (branch-free) instead of per-key branches: the same table. `0`: the per-key loop. |
| `STRATA_DSV41_PEN_PAR` | `1` for DeepSeek-V4.1, `0` for the other families | DSV4.1 route bias (`STRATA_SSD_*` alias; `0`/`1` decides for every family) | Exact | Between windows the idle CPU pool rebuilds the route bias's table in layer ranges (one task a range, under the host's locks): the same table. `0`: the host alone. |
| `STRATA_DSV41_KHASH_CACHE` | `$STRATA_X_DATA/khash` (unset `STRATA_X_DATA`: off) | The SSD tier's record packs and GGUF sets, every family (`STRATA_SSD_*` alias) | Exact | A folder for the record hashes the slot checks compare with (`0`: off). A record's first fill takes its hashes from the file an earlier run wrote instead of hashing its bytes on a thread beside the CPU pool; the hashes turn known where they did without it, so nothing keyed on them changes. The file is named by the record files' identity (inode, size, times, layout), checksummed, and checked against the load pass's own hashes at every start (a difference drops it); a slot check that fails on a hash from it drops it too. |
| `STRATA_DSV41_ATTN_PF` | unset: on for packed compressed rows (`STRATA_DSV41_KV_PACK`), off for F16 | DSV4.1 decode and prompt attention (`attn_mma_kernel`) | Exact | `1`/`0` force it. Each 32-key chunk's rows are asked into L2 at the start of the chunk before them, so the gather at that chunk's end finds them there - the same rows, staging and arithmetic. (The same change set decodes the packed rows' E2M1 codes from their bits instead of a 16-entry `__constant__` table a warp read at 16 addresses: every code the same float, no switch.) |
| `STRATA_DSV41_WCACHE` / `STRATA_DSV41_WCACHE_MIB` | `1` / `384` (Mistral 5 Flash: `576`, or `384` with `STRATA_M5_WAVE_BATCH_MOE`) | DSV4.1 and Mistral 5 layer-major prompt reads with `STRATA_X_TC3` (`STRATA_SSD_*` alias) | Exact | A region of the prompt read's loan (lent slots, given back with the loan) for the FP8 projections' BF16 copies: a layer's first chunk widens each one into it, its other chunks use them; the activation planes and tiles stay where they were, so every GEMM is the same call (on DeepSeek-V4.1, `STRATA_X_WCACHE_CHECK=1` compares the words at every hit). Only when the lendable slots hold the loan with it. `0`: off. |
| `STRATA_X_MULTI` | `1` | Decode windows of 1 to 8 tokens: Mistral 5; DeepSeek-V4.1's FP8 projections with `STRATA_X_FP8_INLINE=1` | Exact | Several projections of one input in one launch. Mistral 5: a GDP layer's six BF16 projections, the attention's FP8 q/k/v, the indexer's k and weights, the router with the latent down-projection. DeepSeek-V4.1: the shared expert's gate and up, a KV source layer's projection with its compressor's. Each row runs the code of the kernel its own call would run, so the outputs are the separate calls' (under `STRATA_X_FP8_MMA=4` the fused kernels are sized for the projections together and their last bits can differ from the separate calls'). `0`: one launch each. |
| `STRATA_X_BF16_WARP_SHORT` | engine default (`1` for Mistral 5, `0` otherwise) | BF16 decode GEMVs with rows of at most 2,048 values (T 1-8, preload on) | Exact | One warp a row (`gemv_bf16_warp_t_kernel`, whose bits are the preload kernels': the same values a thread sums, in the same order, and the same reduction tree) instead of 256 threads a row; longer rows keep the preload kernels. |
| `STRATA_MMVQ_GROUPED_WARP` | `0` (`4` in both `strata-mistral5-*.json` templates) | Grouped MMVQ short rows (`STRATA_MMVQ_GROUPED_ROWS=8` with the short-row packing: Mistral 5's latent experts) | Exact | `1`/`2`/`4`: those rows one warp a row (R rows a warp) instead of two warps a row - each lane takes the two packed threads' terms, adds them as the packed kernel's warps do, the same warp sum (`mmvq_grouped_parity 768` checks it). |
| `STRATA_MMVQ_GROUPED_PACK` | engine default (`1` for Mistral 5, `0` otherwise) | Grouped expert MMVQ at `STRATA_MMVQ_GROUPED_ROWS=8` | Exact | Short rows (a row's blocks fit two warps: Mistral 5's 768-input latent experts) two to a block, each row's terms and order as before. Off: the kernels as before. |
| `STRATA_MMVQ_GROUPED_SHORT` | engine default (`1` for Mistral 5, `0` otherwise) | Grouped expert MMVQ, MXFP4 | Exact | MXFP4 matrices whose rows are shorter than one full iteration of blocks (Mistral 5's 768-wide latent experts) taken by the grouped kernel (checked against the single-column calls: `mmvq_grouped_parity 768`); `0` keeps the rule the other families' sets have, under which those rows go to the CPU. |
| `STRATA_M5_MTP_CPU` | `0` | Mistral 5 + `--spec` | Exact | Keep NextN MTP routed experts off VRAM on the CPU pool instead of reserving resident VRAM slots; on the SSD tier in a pinned pool of their own, as `STRATA_B3_MTP_CPU` (`1` in `strata-mistral5-flash-mxfp4.json`). The pool comes out of `--ssd-cache-gib`; a cache smaller than it and 1 GiB gives it none, and those experts share the trunk's. |
| `STRATA_M5_ATTN_CHUNKS` | auto (`16` for `topk >= 1024`) | Mistral 5 | Exact (within fp32 reduction order) | Split-K chunk count for Sparse MQA decode attention. |
| `STRATA_M5_WIDE_READ_REG` | `1` | Mistral 5 | Exact up to 4,096 wide (Nano); wider (Flash): rounding | `0` = the loop kernel for the wide-residual read + RMSNorm; `1` holds each thread's values in registers and issues every load up front (the same fmaf chain, square order and reductions: the same bits). Three streams wider than 4,096 (Mistral 5 Flash) take a kernel that adds the squares four at a time: its last bits can differ from the loop kernel's. |
| `STRATA_M5_GDP_STRIDED` | `1` with dense MXFP8 (Mistral 5 Flash), else `0` | Mistral 5, prompts | Same products; rounding not compared | cuBLAS writes a GDP layer's q, k and v projections straight into the rows the layer reads, instead of into buffers of their own that are then copied. No test compares cuBLAS's last bits for the two layouts yet, so Nano keeps the copy. |
| `STRATA_MMVQ_GROUPED_ROWS` | `1` | All families (VRAM expert tier, grouped launches) | Exact | Rows a block (`1`, `2`, `4`, `8`) in the grouped expert MMVQ: each row's terms are the one-row kernel's (`mmvq_grouped_parity` checks it); `8` in both `strata-mistral5-*.json` templates (narrow latent experts), `strata-dsv41-1214-q3q2u.json` and `strata-dsv41-ud-q2kxl.json`. |
| `STRATA_IQ_GROUPED_ROWS` | `4` | All families (VRAM expert tier, IQ formats) | Exact | Rows a block (`4` or `8`) in the grouped IQ expert kernels; one warp a row either way. `8` in `strata-dsv41-1214-q3q2u.json` and `strata-dsv41-ud-q2kxl.json`. |
| `STRATA_M5_FP8_KV` / `STRATA_M5_FP8_IDX` | model metadata | Mistral 5 | **Changes output** | Override FP8 E4M3 UE8M0 KV cache (`0` -> FP16) or FP8 DSA indexer (`0` -> FP16) for A/B checks. |
| `STRATA_MMVQ_GROUPED_FAST` | `0` | All families (VRAM expert tier, `T >= 2` at `1`, `T >= 1` at `2`, `T * k <= 128`; requires `-DSTRATA_COALESCED_GROUPED=ON`; `STRATA_X_MMVQ_GROUPED_FAST` / `STRATA_SSD_MMVQ_GROUPED_FAST` aliases) | **Changes output** | `1`: coalesce duplicate resident expert slots across multi-token verify windows (`T >= 2`, including DSpark VRAM MoE) on device so each shared hot expert is loaded and dequantized once per group using 1-warp-per-row kernels (`RPW = 2` for `n_out >= 1024`), masked SwiGLU skipping non-resident pairs, and shared-memory LUT staging on IQ formats. Bitwise exact on the IQ1 to IQ3 formats; on the others (K, Q and FP4 formats, IQ4_XS, IQ4_NL) the last bits can differ from 4-warp grouped MMVQ at any row width. `2`: one-token windows take that kernel as well, so on those formats plain decoding's rounding changes too (`2` in `strata-dsv41-1214-q3q2u.json`, `1` in `strata-ling32-iq2m.json`). |
| `STRATA_X_FP8_MMA` | `0` | CUDA, `1` / `2` on SM 8.0+ (`gemv_fp8_w` / `gemv_fp8_heads`; `STRATA_SSD_FP8_MMA` / `STRATA_DSV41_FP8_MMA` aliases) | **Changes output** | Opt-in FP8 decode GEMV for windows of 2-8 rows. `1` = TF32 tensor-core MMA `m16n8k8`, `2` = BF16 tensor-core MMA `m16n8k16`: both decode the E4M3 weights exactly, accumulate in FP32 and use the scalar warp kernels on small-`T` single-head shapes where those are faster. `3` = multi-row FP32 warp kernels: exact E4M3 weights and FP32 activations, FP32 products and sums, no tensor cores; with `STRATA_DSV41_SPEC_OPT=1` and the BF16 preload it also runs the tall BF16 matrices, such as the split LM head, at 1-8 rows. One-row FP8 products keep their own kernel, so a row's sums in a window can differ in their last bits from its one-row sums. `4` = `3` plus 16-byte kernels of its own for one-row FP8 products (single matrices and `gemv_fp8_heads` groups), paired one-row products (`gemv_pair_w`), windows of 2-8 rows with `n_in % 256 == 0` (`eff_out >= 512`) and, with `STRATA_DSV41_SPEC_OPT=1` and the BF16 preload, BF16 matrices of `n_out >= 128`: the same exact weights and FP32 arithmetic, the sums in another order. Where several projections run in one launch (`STRATA_X_MULTI`, `gemv_pair_w`), `4` sizes the kernel for them together, so a projection's last bits can also differ from those of its own call. The FP8 kernels are bypassed when `STRATA_DSV41_FP8_ROWS` is set. |
| `STRATA_X_Q8_MMA` | `0` | CUDA SM 8.0+ (`Q8_0` dense/drafter projections, `T >= 4`, `n_in % 256 == 0`) | Exact (INT8) | Use INT8 tensor-core `mma.sync.aligned.m16n8k32.s32.s8.s8.s32` (`q8_mma_w`) for multi-token `Q8_0` dense projections and DSpark `wo_a`. |
| `STRATA_DSV41_GRAPH_FORK` | `0` | DSV4.1 | Exact | Fork CUDA graph decode streams across parallel work (`1` in the `strata-dsv41-native.json`, `-ud-q2kxl` and `-1214-q3q2u` templates). |

#### 10. Server (`serve/`) & launcher path switches
Set these in the environment launching `serve/server.py` (the run config's `"env"` is passed only to engine/vision child processes):

| Switch | Default | Purpose |
| --- | --- | --- |
| `STRATA_API_KEY` | none | Bearer / `x-api-key` secret required when binding beyond `127.0.0.1` (preferred over `--api-key` on the CLI). |
| `STRATA_ALLOWED_HOSTS` | localhost | Comma-separated additional `Host` headers accepted by the HTTP server. |
| `STRATA_ENGINE_READY_S` | `900` | Startup sign-of-life readiness window in seconds (resets on engine log output or disk read progress). |
| `STRATA_ENGINE_STALL_S` | `90` | Frozen-engine watchdog in seconds (requires `psutil`; kills only when stdout is silent AND CPU `<= 0.5` s AND I/O `<= 1` MiB; distinct from active mid-request silence timeout `"engine_silence_s"`, default `300` s in run config). |
| `STRATA_VISION_READY_S` / `STRATA_VISION_ENCODE_S` | `300` / `300` | Vision worker startup and per-encode timeouts in seconds (`0` = wait indefinitely). |
| `STRATA_PEER_STALL_S` / `STRATA_STREAM_WRITE_TIMEOUT_S` | `120` / `60` | Per-operation client HTTP socket stall timeout and client SSE stream write timeout in seconds (`0` = unbounded). |
| `STRATA_MAX_BODY_MIB` | `256` | Maximum HTTP request body size in MiB (`0` = default 256 MiB). |
| `STRATA_HTTP_BACKLOG` | `256` | Listening socket `listen()` backlog (minimum `5`). |
| `STRATA_QUANT_CHECK` | `1` | Pre-start quantization compatibility check (`0` disables). |
| `STRATA_DROP_CACHE_ON_EXIT` | `0` | Drop OS page cache on clean server exit. |
| `STRATA_PROMPT_MEMO` | `1` | Server-side prompt tokenization/memoization switch (`0` disables). |
| `STRATA_KEEP_EMPTY_TURNS` | `0` | Preserve empty chat turns in frontend normalization. |
| `STRATA_GENI_COMBINED` | off (unset) | Force combined GENI input instead of manifest mode (A/B testing); **any** non-empty value (including `0`) turns it ON — leave unset to disable. |
| `STRATA_X_DATA` | `$STRATA_AI_DIR/Strata-X-data` | Fork data directory (tokenizers, profiles, parked conversations; also set by `moex/env.sh`). |
| `STRATA_X_QUIET` / `STRATA_GLM_QUIET` | `0` | Suppress engine/vision stderr diagnostics (both set automatically when `"diagnostics": false` in the run config; `STRATA_GLM_QUIET` covers pre-2026-11-26 binaries). |

#### 11. Default-ON escape hatches, safety guards & low-level kernel A/B knobs
**Default-ON optimizations & safety guards** (`=0` restores legacy path or disables the guard unless noted; set only for A/B verification or troubleshooting):

- **DeepSeek-V4.1 (and shared ERNIE-5.5 FP8):** `STRATA_DSV41_CAND_KEYS`, `STRATA_DSV41_SEL_LIST` (their rows: section 9), `STRATA_DSV41_PROMPT_KEEP`, `STRATA_DSV41_PIN_ASYNC`, `STRATA_DSV41_ASYNC_FILL`, `STRATA_DSV41_DENSE_FP8` (DSV4.1 & ERNIE-5.5), `STRATA_DSV41_EG_GGUF_DIRECT`, `STRATA_DSV41_EG_PRE`, `STRATA_DSV41_EG_SPLIT`, `STRATA_DSV41_REPLAY`, `STRATA_DSV41_SLOT_CHECK_ASYNC`, `STRATA_DSV41_DSPARK_OVERLAP` (the next draft starts while the window's upkeep runs), `STRATA_DSV41_EG_DECODE_DIRECT` (decode's Engram misses read as a prompt's are: `EG_FAST=1`), `STRATA_DSV41_ATTN_RAW_SHARE` (two neighbouring rows of a window read the raw keys they share once; also DeepSeek-V4 and DSpark), `STRATA_DSV41_IDX_T4` and `STRATA_DSV41_SEL_MC` (the indexer's scores four rows a block, its selection over several blocks past 32,768 rows), `STRATA_DSV41_PREFILL_FUSED_ACT` (all gated families: the experts' SwiGLU and its quantization in one launch on the prompt path). All of them give the same bits as `0`.
- **ERNIE-5.5 / Hy4 / DeepSeek-V4 / Inkling 2:** `STRATA_ERNIE_KV_GROW`, `STRATA_ERNIE_IDX_FP8`, `STRATA_ERNIE_MIX_SIDE`, `STRATA_ERNIE_ROUTE_PUBLISH`, `STRATA_ERNIE_ROUTE_WARP`, `STRATA_ERNIE_VHA_SPLIT`, `STRATA_HY4_EG_AHEAD`, `STRATA_HY4_EG_WILLNEED`, `STRATA_HY4_SCORES_MM`, `STRATA_HY4_SCORES_TILE`, `STRATA_HY4_SELECT_SAMPLED`, `STRATA_HY4_VENC_FUSED`, `STRATA_DSV4_NORM_ROPE`, `STRATA_DSV4_MMA`, `STRATA_DSV4_MMA_ATTN`, `STRATA_DSV4_MMA_LID`, `STRATA_INKLING2_FA` (Tensor-Core FlashAttention prefill kernel on SM 8.0+; `=0` restores the scalar FlashAttention prefill path), `STRATA_INKLING2_DECODE_MMA` (shared-KV multi-row Tensor-Core decode attention on SM 8.0+; `=0` restores the per-row tiled decode path), `STRATA_INKLING2_FUSE_OPS` (fused AttnRes mix+RMSNorm, paired SWA short-conv, clip/tau/v-norm/KV-store, output-gate+Q8_1 quant, and post-conv residual-mix kernels; `=0` runs each op separately), `STRATA_INKLING2_MMA_GEMV` (INT8 tensor-core `Q6_K`/`Q8_0` multi-token decode projections on SM 8.0+; `=0` falls back to `native_mmvq` for speculative output identical to plain decoding; see §B.9), `STRATA_INKLING2_BF16_ROUTER` (stores exact BF16-valued F32 MoE routers in BF16 with automatic F32 fallback if any weight is non-BF16; `=0` keeps F32), `STRATA_INKLING2_VENC_FUSED` (fused fp32 online-softmax attention in `inkling2_vision.cu`; `=0` falls back to cuBLAS SGEMM attention).
- **Mistral 5** (the same bits as `0`): `STRATA_M5_FUSE_ACT_Q` and `STRATA_M5_PREFILL_FUSED_ACT` (the experts' activation and its quantization in one launch, decode and prompts), `STRATA_M5_FUSED_Q8` (the same on the CPU), `STRATA_M5_GDP_FUSED` (a GDP layer's decode step in one launch), `STRATA_M5_HIT_OVERLAP` (the experts in VRAM run on a second GPU stream beside the layer's other work), `STRATA_M5_SEL_PRUNE` (the selection skips tiles that cannot hold a picked position), `STRATA_M5_ROUTE_FUSED` (the router's scores, bias and top-k in one launch); and those with rows in section 9: `STRATA_M5_IDX_SCORES_KG`, `STRATA_M5_SELECT_MC`, `STRATA_M5_MQA_HEADS16`, `STRATA_DSV41_BOUNCE_PAR`.
- **Shared prompt / CPU / CUDA kernels, sampler & safety guards:** `STRATA_NAN_GUARD` (checks logits for NaN/Inf on every decode window; `=0` disables), `STRATA_X_SHORT_RING`, `STRATA_X_WARM_LEND`, `STRATA_X_MOE_ALIAS`, `STRATA_IQ256_WIDE`, `STRATA_X_PAIR`, `STRATA_X_F32_CHUNK`, `STRATA_X_F32_WARPS`, `STRATA_X_FP8_WARP`, `STRATA_X_HEADS_ROWS`, `STRATA_X_HEADS_TILED`, `STRATA_X_GQA_MMA`, `STRATA_X_GQA_TILED`, `STRATA_X_GQA_SHARED`, `STRATA_X_GQA_DECODE_MMA`, `STRATA_X_ATTN_MMA`, `STRATA_X_DSA_TILED`, `STRATA_FULL_NUCLEUS` (full-vocab `top_p` nucleus; `=0` reverts to 64-token list), `STRATA_X_NO_GRAPHS` (set `1` to disable CUDA graphs), `STRATA_X_NO_DENSE_MMQ` (unset = enabled; **any** value including `0` disables dense MMQ), `STRATA_X_DFLASH_MMVQ` (unset = Q8 MMA enabled; **any** value including `0` forces MMVQ).

**Low-level CUDA tile/warp/sampler/precision A/B overrides** (for kernel development; NOT enabled by default unless stated):

- **Exact tile/warp & sampler tuning:** `STRATA_DSV4_ATTN_SPLITS` (default target `128` blocks; `auto` scales target blocks to `2 * SM_count`, or `1`–`32` fixed splits), `STRATA_DSV41_FP8_ROWS` (auto), `STRATA_X_ATTN_STAGES` (default `2`; `1` = single-stage), `STRATA_X_FP8_WARP_R` (`0` = auto), `STRATA_X_GQA_CHUNKS` (default `128`, range `2`–`1024`), `STRATA_X_GQA_DECODE_KT` (auto), `STRATA_INKLING2_DECODE_KT` (auto; `16` or `32`), `STRATA_X_GQA_MMA_WARPS` (auto), `STRATA_X_PAIR_MODES` (unset = all modes), `STRATA_X_Q8MMA_BS` (default `0`; `1` = opt-in shared-memory activation staging), `STRATA_OLD_SAMPLER` (default `0`; `1` = legacy sampler path), `STRATA_SAMPLER_ONE_BLOCK` (default `0`; `1` = one-block sampler path).
- **Output-changing precision & sampler A/B:** `STRATA_X_BF16_ACT` (default `0`, **Changes output** — `1` rounds Hy4-flash decode inputs to BF16 before BF16 GEMV to match ggml-cpu), `STRATA_SPEC_GUMBEL` (default `0`, **Changes output** — `1` forces Gumbel-max target sampling in `sampler.cu`, altering sampled tokens for a fixed seed and breaking `strata-x` coupled draft/target alignment when `top_k > 0`, `top_p < 1.0`, or `min_p > 0.0` because `strata-x` does not forward `STRATA_SPEC_GUMBEL` into coupled draft staging; full-vocab `top_k=0, top_p=1.0` already uses Gumbel automatically on both sides).

#### 12. Diagnostics, tracing & fault-injection switches (development only)
Leave all of these **off** in normal operation (some write files or inject deliberate faults for tests):

- **Traces & logs:** `STRATA_X_PREFILL_TIMING` (prompt-read phase times; `2` also per half-layer, synchronising the stream), `STRATA_DSV41_CACHE_TRACE`, `STRATA_DSV41_LEAD_TRACE`, `STRATA_DSV41_LEAD_SEQ`, `STRATA_DSV41_DRIVE_GUARD_STAT`, `STRATA_DSV41_PROMPT_GUESS_LOG`, `STRATA_DSV41_READS_BY_LAYER`, `STRATA_ROUTE_TRACE`, `STRATA_HY4_DFLY_TRACE`, `STRATA_HY4_EG_TRACE`, `STRATA_HY4_MPOS_DUMP`, `STRATA_X_ATTN_TIMING`, `STRATA_X_DFLASH_GATE` (prints cost-gate stats for DFlash, DFly2, or DSpark+`SPEC_OPT` when set), `STRATA_X_DFLASH_PRINT`, `STRATA_X_DFLASH_TIMING`, `STRATA_X_DSPARK_PRINT`, `STRATA_X_DSPARK_TIMING`, `STRATA_X_MTP_TIMING`, `STRATA_X_FIRST_TOP`, `STRATA_X_EVERY_TOP`, `STRATA_X_PRINT_IDS`, `STRATA_X_SHARE_LOG`, `STRATA_X_WARM_LOG`, `STRATA_PROFILE_RUN`, `STRATA_DEBUG`, `STRATA_BATCH_TRACE`, `STRATA_REQUEST_LINES`.
- **Integrity & fault-injection checks:** `STRATA_X_SYNC_CHECK`, `STRATA_X_TIER_CHECK`, `STRATA_X_CHECK_DETAIL`, `STRATA_X_CHECK_LIMIT`, `STRATA_DSV41_EG_VERIFY`, `STRATA_NAN_INJECT`, `STRATA_X_EG_FAIL`, `STRATA_X_SLOT_CHECK_FAULT`, `STRATA_X_TEST_PAGEABLE`.
