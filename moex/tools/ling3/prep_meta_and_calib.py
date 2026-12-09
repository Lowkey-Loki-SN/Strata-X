"""moex/tools/ling3/prep_meta_and_calib.py - export Ling-3.2-flash tokenizer, GGUF metadata KV blob,
calibration token matrix (int32[N_seq, L]), and per-layer shard schedule.

Provenance: GGUF metadata keys follow llama.cpp's bailingmoe3 conversion (MIT); model config and
tokenizer schema follow inclusionAI/Ling-3.2-flash (MIT; see THIRD_PARTY_NOTICES.md).
Uses only stdlib + tools/strata_tokenizer_families.py (no torch / safetensors / transformers required).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer_families as stf  # noqa: E402

# GGUF metadata value type IDs (gguf spec v3)
GGUF_U32 = 4
GGUF_I32 = 5
GGUF_F32 = 6
GGUF_BOOL = 7
GGUF_STR = 8
GGUF_ARR = 9


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class KVBuilder:
    def __init__(self) -> None:
        self.entries: list[bytes] = []

    def _add(self, key: str, vtype: int, payload: bytes) -> None:
        self.entries.append(pack_str(key) + struct.pack("<I", vtype) + payload)

    def u32(self, key: str, val: int) -> None:
        self._add(key, GGUF_U32, struct.pack("<I", val))

    def i32(self, key: str, val: int) -> None:
        self._add(key, GGUF_I32, struct.pack("<i", val))

    def f32(self, key: str, val: float) -> None:
        self._add(key, GGUF_F32, struct.pack("<f", val))

    def b(self, key: str, val: bool) -> None:
        self._add(key, GGUF_BOOL, struct.pack("<B", 1 if val else 0))

    def s(self, key: str, val: str) -> None:
        self._add(key, GGUF_STR, pack_str(val))

    def arr_u32(self, key: str, vals: list[int]) -> None:
        self._add(key, GGUF_ARR, struct.pack("<IQ", GGUF_U32, len(vals)) + struct.pack(f"<{len(vals)}I", *vals))

    def arr_i32(self, key: str, vals: list[int]) -> None:
        self._add(key, GGUF_ARR, struct.pack("<IQ", GGUF_I32, len(vals)) + struct.pack(f"<{len(vals)}i", *vals))

    def arr_f32(self, key: str, vals: list[float]) -> None:
        self._add(key, GGUF_ARR, struct.pack("<IQ", GGUF_F32, len(vals)) + struct.pack(f"<{len(vals)}f", *vals))

    def arr_str(self, key: str, vals: list[str]) -> None:
        parts = [struct.pack("<IQ", GGUF_STR, len(vals))]
        parts.extend(pack_str(v) for v in vals)
        self._add(key, GGUF_ARR, b"".join(parts))

    def to_bytes(self) -> bytes:
        return struct.pack("<I", len(self.entries)) + b"".join(self.entries)


def build_vocab(tokenizer_json: pathlib.Path, vocab_size: int):
    cfg_hf = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = cfg_hf["model"]
    if model.get("type") != "BPE" or model.get("ignore_merges"):
        raise ValueError("expected a BPE tokenizer.json without ignore_merges")
    vocab: dict[str, int] = model["vocab"]
    tokens: list[str | None] = [None] * vocab_size
    types: list[int] = [5] * vocab_size  # GGUF_TOKEN_UNUSED by default
    for tok, tid in vocab.items():
        if tid < 0 or tid >= vocab_size:
            raise ValueError(f"vocab id {tid} out of range [0, {vocab_size})")
        tokens[tid] = tok
        types[tid] = 1  # NORMAL
    for a in cfg_hf.get("added_tokens", []):
        tid = int(a["id"])
        if tid < 0 or tid >= vocab_size:
            raise ValueError(f"added_token id {tid} out of range [0, {vocab_size})")
        tokens[tid] = a["content"]
        types[tid] = 3 if a.get("special") else 4  # CONTROL vs USER_DEFINED
    for i in range(vocab_size):
        if tokens[i] is None:
            tokens[i] = f"[PAD{i}]"
            types[i] = 5  # UNUSED
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    return tokens, types, merges


def export_tokenizer_dir(
    tokens: list[str],
    types: list[int],
    merges: list[str],
    out_dir: pathlib.Path,
    chat_template: str | None,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    eog_ids: list[int],
) -> stf.FamilyTokenizer:
    pre = "bailingmoe2"
    roles = {"bos": bos_id, "eos": eos_id, "eot": pad_id, "pad": pad_id}
    special_ids = {
        "tokenizer.ggml.bos_token_id": bos_id,
        "tokenizer.ggml.eos_token_id": eos_id,
        "tokenizer.ggml.padding_token_id": pad_id,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
    }
    tk = stf.FamilyTokenizer(
        tokens,
        merges,
        types,
        pre,
        special_ids,
        meta={
            "attr": [stf.TYPE_TO_ATTR.get(t, 0) for t in types],
            "eog": sorted(set(eog_ids)),
            "ids": {r: roles.get(r) for r in stf.GGUF_ID_KEYS},
        },
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": "gpt2",
        "pre": pre,
        "llama_pre_type": stf.FAMILY_PRE[pre]["llama"],
        "vocab_size": len(tokens),
        "n_merges": len(tk.ranks),
        "special_ids": special_ids,
        "add_bos_token": False,
        "add_eos_token": False,
        "ignore_merges": False,
        "pre_patterns": list(stf.FAMILY_PRE[pre]["exprs"]),
        "pre_pattern_source": "llama.cpp src/llama-vocab.cpp llm_tokenizer_bpe (LLAMA_VOCAB_PRE_TYPE_BAILINGMOE)",
        "meta": {"attr_overrides": {}, "eog": sorted(set(eog_ids)), "ids": tk.role_ids},
        "special_tokens": len(tk.special_tokens),
        "special_overlaps": len(tk.special_overlaps),
        "source": "tokenizer.json",
    }
    (out_dir / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out_dir / "merges.txt").write_text(
        "\n".join("%s %s" % k for k, _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])),
        encoding="utf-8",
    )
    (out_dir / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out_dir / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    if chat_template is not None:
        (out_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
    return tk


def build_meta_kvs(
    cfg: dict,
    tokens: list[str],
    types: list[int],
    merges: list[str],
    chat_template: str | None,
    n_layers_out: int,
    include_mtp: bool,
    model_name: str,
    bos_id: int,
    eos_id: int,
    pad_id: int,
) -> bytes:
    tc = cfg.get("text_config", cfg)
    n_trunk = int(tc["num_hidden_layers"])
    if n_layers_out <= 0:
        n_layers_out = n_trunk
    block_count = n_layers_out + (1 if include_mtp else 0)
    layer_group_size = int(tc["layer_group_size"])

    def is_full_attn(bid: int) -> bool:
        return bid >= n_trunk or (bid + 1) % layer_group_size == 0

    head_kv = [1 if is_full_attn(il) else 0 for il in range(n_layers_out)]
    if include_mtp:
        head_kv.append(1)

    def clamp_arr(key: str) -> list[float]:
        raw = tc.get(key) or []
        vals = [0.0 if v is None else float(v) for v in raw[:n_layers_out]]
        vals += [0.0] * (n_layers_out - len(vals))
        if include_mtp:
            vals.append(0.0)
        return vals

    kv_lora = int(tc["kv_lora_rank"])
    qk_nope = int(tc["qk_nope_head_dim"])
    qk_rope = int(tc["qk_rope_head_dim"])
    v_dim = int(tc["v_head_dim"])

    kv = KVBuilder()
    A = "bailingmoe3."
    kv.s("general.architecture", "bailingmoe3")
    kv.s("general.type", "model")
    kv.s("general.name", model_name)
    kv.s("general.basename", model_name)
    kv.u32("general.quantization_version", 2)
    kv.u32("general.file_type", 29)  # LLAMA_FTYPE_MOSTLY_IQ2_M
    kv.u32("general.alignment", 4096)

    kv.u32(A + "vocab_size", int(tc["vocab_size"]))
    kv.u32(A + "context_length", int(tc["max_position_embeddings"]))
    kv.u32(A + "embedding_length", int(tc["hidden_size"]))
    kv.u32(A + "block_count", block_count)
    if include_mtp:
        kv.u32(A + "nextn_predict_layers", 1)
    kv.u32(A + "feed_forward_length", int(tc["intermediate_size"]))
    kv.u32(A + "leading_dense_block_count", int(tc["first_k_dense_replace"]))

    kv.u32(A + "attention.head_count", int(tc["num_attention_heads"]))
    kv.arr_u32(A + "attention.head_count_kv", head_kv)
    kv.u32(A + "attention.key_length", kv_lora + qk_rope)
    kv.u32(A + "attention.value_length", int(tc["head_dim"]))
    kv.u32(A + "attention.key_length_mla", qk_nope + qk_rope)
    kv.u32(A + "attention.value_length_mla", v_dim)
    if tc.get("q_lora_rank") is not None:
        kv.u32(A + "attention.q_lora_rank", int(tc["q_lora_rank"]))
    kv.u32(A + "attention.kv_lora_rank", kv_lora)
    kv.f32(A + "attention.layer_norm_rms_epsilon", float(tc["rms_norm_eps"]))

    kv.u32(A + "rope.dimension_count", qk_rope)
    kv.f32(A + "rope.freq_base", float(tc["rope_theta"]))
    mrope_sec = tc.get("mrope_section")
    if mrope_sec:
        sec4 = [int(x) for x in mrope_sec] + [0] * max(0, 4 - len(mrope_sec))
        kv.arr_i32(A + "rope.dimension_sections", sec4[:4])

    kv.u32(A + "ssm.conv_kernel", int(tc["short_conv_kernel_size"]))
    kv.u32(A + "kda.head_dim", int(tc["head_dim"]))
    kv.b(A + "kda.safe_gate", bool(tc.get("kda_safe_gate", True)))
    kv.f32(A + "kda.gate_lower_bound", float(tc["kda_lower_bound"]))

    kv.u32(A + "expert_count", int(tc["num_experts"]))
    kv.u32(A + "expert_used_count", int(tc["num_experts_per_tok"]))
    kv.u32(A + "expert_group_count", int(tc["n_group"]))
    kv.u32(A + "expert_group_used_count", int(tc["topk_group"]))
    kv.u32(A + "expert_feed_forward_length", int(tc["moe_intermediate_size"]))
    kv.u32(A + "expert_shared_feed_forward_length", int(tc["moe_shared_expert_intermediate_size"]))
    kv.u32(A + "expert_shared_count", int(tc.get("num_shared_experts", 1)))
    kv.f32(A + "expert_weights_scale", float(tc["routed_scaling_factor"]))
    kv.b(A + "expert_weights_norm", bool(tc.get("norm_topk_prob", True)))
    kv.u32(A + "expert_gating_func", 2)  # SIGMOID
    kv.arr_f32(A + "swiglu_clamp_exp", clamp_arr("expert_swiglu_limit_list"))
    kv.arr_f32(A + "swiglu_clamp_shexp", clamp_arr("share_expert_swiglu_limit_list"))

    kv.s("tokenizer.ggml.model", "gpt2")
    kv.s("tokenizer.ggml.pre", "bailingmoe2")
    kv.arr_str("tokenizer.ggml.tokens", tokens)
    kv.arr_i32("tokenizer.ggml.token_type", types)
    kv.arr_str("tokenizer.ggml.merges", merges)
    kv.u32("tokenizer.ggml.bos_token_id", bos_id)
    kv.u32("tokenizer.ggml.eos_token_id", eos_id)
    kv.u32("tokenizer.ggml.padding_token_id", pad_id)
    kv.b("tokenizer.ggml.add_bos_token", False)
    kv.b("tokenizer.ggml.add_eos_token", False)
    if chat_template is not None:
        kv.s("tokenizer.chat_template", chat_template)

    return kv.to_bytes()


CHAT_CALIB_SAMPLES = [
    (
        "Write a thread-safe bounded ring buffer in C++20 without locks for a single producer and single consumer.",
        "We need an SPSC lock-free ring buffer with power-of-two capacity, acquire/release memory ordering on head and tail atomics, and cache-line padding to avoid false sharing between producer and consumer indices.",
        "```cpp\n#include <atomic>\n#include <cstddef>\n#include <array>\n\ntemplate <typename T, std::size_t N>\nrequires ((N & (N - 1)) == 0 && N > 1)\nclass SpscRing {\n    alignas(64) std::atomic<std::size_t> head_{0};\n    alignas(64) std::atomic<std::size_t> tail_{0};\n    std::array<T, N> buf_{};\npublic:\n    bool push(const T& v) {\n        const auto h = head_.load(std::memory_order_relaxed);\n        const auto next = (h + 1) & (N - 1);\n        if (next == tail_.load(std::memory_order_acquire)) return false;\n        buf_[h] = v;\n        head_.store(next, std::memory_order_release);\n        return true;\n    }\n    bool pop(T& out) {\n        const auto t = tail_.load(std::memory_order_relaxed);\n        if (t == head_.load(std::memory_order_acquire)) return false;\n        out = buf_[t];\n        tail_.store((t + 1) & (N - 1), std::memory_order_release);\n        return true;\n    }\n};\n```",
    ),
    (
        "Prove that for every prime p > 3, p^2 - 1 is divisible by 24.",
        "Factor p^2 - 1 = (p - 1)(p + 1). Since p > 3 is prime, p is odd, so p - 1 and p + 1 are two consecutive even integers; one is divisible by 2 and the other by 4, giving a factor of 8. Also among three consecutive integers p - 1, p, p + 1, one is a multiple of 3; since p > 3 is prime, 3 does not divide p, so 3 divides (p - 1)(p + 1). Because gcd(8, 3) = 1, 24 divides p^2 - 1.",
        "Since $p > 3$ is prime, $p$ is odd and not divisible by $3$. Factoring $p^2 - 1 = (p-1)(p+1)$:\n1. Both $p-1$ and $p+1$ are consecutive even integers, so one is divisible by $4$ and the other by $2$, hence $8 \\mid (p^2 - 1)$.\n2. Exactly one of $p-1, p, p+1$ is divisible by $3$, and $3 \\nmid p$, so $3 \\mid (p^2 - 1)$.\nSince $\\gcd(8, 3) = 1$, it follows that $24 \\mid (p^2 - 1)$.",
    ),
    (
        "Check the disk usage of /var/log and list the 5 largest files using the available shell tool.",
        "I should call run_shell to inspect /var/log safely with du and find, then summarize the largest log files.",
        "<tool_call>run_shell\n<arg_key>command</arg_key>\n<arg_value>du -sh /var/log && find /var/log -type f -printf '%s %p\\n' | sort -nr | head -n 5</arg_value>\n</tool_call>",
    ),
    (
        "Explain why block-wise FP8 quantization (128x128) preserves accuracy far better than per-tensor FP8 on MoE models.",
        "Think about activation and weight outliers across rows and columns. Per-tensor FP8 has a single scale factor for millions of elements, so one outlier shifts the dynamic range and underflows normal weights to zero. A 128x128 tile restricts each E4M3 scale factor to 16,384 weights, bounding outlier blast radius while keeping GEMM scaling hardware-friendly on Tensor Cores.",
        "Block-wise $128 \\times 128$ FP8 assigns an independent FP32 scale factor to every $128 \\times 128$ tile instead of sharing one scale across the entire matrix. This isolates heavy-tailed outliers inside a single tile rather than crushing the precision of normal weights elsewhere, preserves subnormal fidelity in sparse MoE experts, and aligns cleanly with Tensor Core MMA tile dimensions.",
    ),
]


def sample_chunks_from_text(tk: stf.FamilyTokenizer, text: str, n_chunks: int, seq_len: int) -> list[list[int]]:
    if n_chunks <= 0 or not text:
        return []
    # Slice evenly spaced windows of 8 * seq_len chars (min 4096) across the full text so we sample all domains cleanly.
    win_chars = max(seq_len * 8, 4096)
    total = len(text)
    chunks: list[list[int]] = []
    if total <= win_chars:
        ids = tk.encode(text, parse_special=False)
        for off in range(0, len(ids) - seq_len + 1, seq_len):
            chunks.append(ids[off : off + seq_len])
            if len(chunks) >= n_chunks:
                break
        return chunks
    stride = max(1, (total - win_chars) // max(1, n_chunks))
    for i in range(n_chunks):
        pos = min(total - win_chars, i * stride)
        # Advance to a clean line boundary when possible
        nl = text.find("\n", pos, min(total, pos + 256))
        if nl != -1 and nl + 1 < total:
            pos = nl + 1
        frag = text[pos : pos + win_chars]
        ids = tk.encode(frag, parse_special=False)
        if len(ids) >= seq_len:
            chunks.append(ids[:seq_len])
    return chunks


def build_chat_chunks(tk: stf.FamilyTokenizer, n_chunks: int, seq_len: int) -> list[list[int]]:
    if n_chunks <= 0:
        return []
    # Build multi-turn Ling-3.2-flash chat conversations with thinking + tool calls
    stream_ids: list[int] = []
    turn_idx = 0
    while len(stream_ids) < n_chunks * seq_len + seq_len:
        prompt, think, ans = CHAT_CALIB_SAMPLES[turn_idx % len(CHAT_CALIB_SAMPLES)]
        mode = "detailed thinking on" if (turn_idx % 3 != 2) else "detailed thinking off"
        if mode.endswith("on"):
            text = (
                f"<role>SYSTEM</role>You are a helpful assistant.\n{mode}<|role_end|>"
                f"<role>HUMAN</role>{prompt}<|role_end|>"
                f"<role>ASSISTANT</role>\n<think>{think}</think>{ans}<|role_end|>"
            )
        else:
            text = (
                f"<role>SYSTEM</role>You are a helpful assistant.\n{mode}<|role_end|>"
                f"<role>HUMAN</role>{prompt}<|role_end|>"
                f"<role>ASSISTANT</role>\n<think></think>{ans}<|role_end|>"
            )
        if "<tool_call>" in ans:
            text += (
                "<role>OBSERVATION</role>\n<tool_response>\n"
                "142M\t/var/log\n52428800 /var/log/syslog\n18874368 /var/log/kern.log\n"
                "</tool_response><|role_end|>"
                "<role>ASSISTANT</role>\n<think>The largest logs are syslog (50 MiB) and kern.log (18 MiB).</think>"
                "Total `/var/log` usage is 142M; the largest files are `syslog` (50 MiB) and `kern.log` (18 MiB).<|role_end|>"
            )
        stream_ids.extend(tk.encode(text, parse_special=True))
        turn_idx += 1
    return [stream_ids[i * seq_len : (i + 1) * seq_len] for i in range(n_chunks)]


def build_schedule(index_json: pathlib.Path, hf_tree_json: pathlib.Path | None) -> dict:
    wm: dict[str, str] = json.loads(index_json.read_text(encoding="utf-8"))["weight_map"]
    dense_shards: set[str] = set()
    layer_shards: dict[int, set[str]] = collections.defaultdict(set)
    for k, sh in wm.items():
        if k.startswith(("model.visual.", "linear_proj.")):
            continue
        if ".mlp.experts." in k:
            m = re.match(r"model\.layers\.(\d+)\.", k)
            if not m:
                raise ValueError(f"unexpected expert tensor name: {k}")
            layer_shards[int(m.group(1))].add(sh)
        else:
            dense_shards.add(sh)
    # Determine the last layer that uses each non-dense shard so we know the exact deletion point
    shard_last_layer: dict[str, int] = {}
    for il, shs in layer_shards.items():
        for sh in shs:
            if sh not in dense_shards:
                shard_last_layer[sh] = max(shard_last_layer.get(sh, -1), il)
    delete_after_layer: dict[int, list[str]] = collections.defaultdict(list)
    for sh, last_il in sorted(shard_last_layer.items()):
        delete_after_layer[last_il].append(sh)

    sha_map: dict[str, dict] = {}
    if hf_tree_json and hf_tree_json.exists():
        for item in json.loads(hf_tree_json.read_text(encoding="utf-8")):
            p = item.get("path", "")
            if p.endswith(".safetensors"):
                sha_map[p] = {
                    "size": int(item["size"]),
                    "sha256": (item.get("lfs") or {}).get("oid", ""),
                }

    if len(dense_shards) > 4:
        print(
            f"WARNING: {len(dense_shards)} shards hold non-expert tensors and will be retained until FINALIZE "
            "(bounded scratch assumes dense tensors are packed in the first 1-4 shards)",
            file=sys.stderr,
        )
    return {
        "dense_shards": sorted(dense_shards),
        "layer_shards": {str(il): sorted(shs) for il, shs in sorted(layer_shards.items())},
        "delete_after_layer": {str(il): shs for il, shs in sorted(delete_after_layer.items())},
        "shards": sha_map,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="folder with config.json, tokenizer.json, index.json, etc.")
    ap.add_argument("--tokenizer-out", required=True, help="exported Strata tokenizer directory")
    ap.add_argument("--meta-out", required=True, help="output binary GGUF KV blob")
    ap.add_argument("--calib-out", required=True, help="output binary calibration tokens (u32 N_seq, u32 L, i32[N_seq*L])")
    ap.add_argument("--schedule-out", required=True, help="output shard-layer schedule JSON")
    ap.add_argument("--calib-main", required=True, help="main multi-domain calibration text file")
    ap.add_argument("--calib-code", default="", help="optional extra technical/code calibration text file")
    ap.add_argument("--n-seq", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--layers", type=int, default=72, help="trunk layers to export (default 72)")
    ap.add_argument("--no-mtp", action="store_true", help="omit blk.72 NextN MTP layer")
    ap.add_argument("--model-name", default="Ling-3.2-flash")
    a = ap.parse_args()

    mdir = pathlib.Path(a.model_dir)
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    vocab_size = int(tc["vocab_size"])
    gen_cfg_path = mdir / "generation_config.json"
    gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.exists() else {}
    bos_id = int(gen_cfg.get("bos_token_id", 156891))
    eos_id = int(tc.get("eos_token_id", 156895))
    pad_id = int(tc.get("pad_token_id", 156892))
    eog_raw = gen_cfg.get("eos_token_id", [pad_id, eos_id])
    eog_ids = [int(x) for x in (eog_raw if isinstance(eog_raw, list) else [eog_raw])]

    ct_path = mdir / "chat_template.jinja"
    chat_template = ct_path.read_text(encoding="utf-8") if ct_path.exists() else None

    tokens, types, merges = build_vocab(mdir / "tokenizer.json", vocab_size)
    tk = export_tokenizer_dir(
        tokens, types, merges, pathlib.Path(a.tokenizer_out), chat_template, bos_id, eos_id, pad_id, eog_ids
    )
    print(f"exported tokenizer: vocab={len(tokens)}, merges={len(merges)}, specials={len(tk.special_tokens)}")

    meta_bytes = build_meta_kvs(
        cfg,
        tokens,
        types,
        merges,
        chat_template,
        n_layers_out=a.layers,
        include_mtp=not a.no_mtp,
        model_name=a.model_name,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
    )
    pathlib.Path(a.meta_out).write_bytes(meta_bytes)
    print(f"wrote {a.meta_out}: {len(meta_bytes) / 1e6:.2f} MB")

    # Build diverse calibration token matrix: ~69% multi-domain main, ~19% code/docs, ~12% chat+thinking+tools
    n_chat = min(8, max(2, a.n_seq // 8))
    n_code = min(12, max(0, a.n_seq // 5)) if a.calib_code else 0
    n_main = a.n_seq - n_chat - n_code

    main_text = pathlib.Path(a.calib_main).read_text(encoding="utf-8", errors="replace")
    chunks = sample_chunks_from_text(tk, main_text, n_main, a.seq_len)
    if n_code > 0:
        code_text = pathlib.Path(a.calib_code).read_text(encoding="utf-8", errors="replace")
        chunks.extend(sample_chunks_from_text(tk, code_text, n_code, a.seq_len))
    chunks.extend(build_chat_chunks(tk, a.n_seq - len(chunks), a.seq_len))
    if len(chunks) != a.n_seq:
        raise RuntimeError(f"expected {a.n_seq} calibration chunks, got {len(chunks)}")

    flat = [tok for ch in chunks for tok in ch]
    assert len(flat) == a.n_seq * a.seq_len
    assert min(flat) >= 0 and max(flat) < vocab_size
    out_calib = pathlib.Path(a.calib_out)
    out_calib.write_bytes(struct.pack("<II", a.n_seq, a.seq_len) + struct.pack(f"<{len(flat)}i", *flat))
    uniq = len(set(flat))
    print(f"wrote {out_calib}: {a.n_seq}x{a.seq_len} = {len(flat)} tokens ({uniq} unique IDs)")

    hf_tree = mdir / "hf_tree.json"
    sched = build_schedule(mdir / "model.safetensors.index.json", hf_tree if hf_tree.exists() else None)
    pathlib.Path(a.schedule_out).write_text(json.dumps(sched, indent=2), encoding="utf-8")
    print(
        f"wrote {a.schedule_out}: {len(sched['dense_shards'])} dense shards, "
        f"{len(sched['layer_shards'])} MoE layers, {len(sched['shards'])} shards with SHA-256"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
