#!/usr/bin/env python3
"""moex/tools/inkling2/dspark_to_gguf.py - Inkling 2's DSpark/DFlare drafter (mtp.safetensors + config.json)
as a GGUF for strata-x's --draft-dspark.

    ~/AI/Strata/.venv/bin/python -I moex/tools/inkling2/dspark_to_gguf.py \
        ~/AI/Models/inkling-2-small/dspark/mtp.safetensors \
        ~/AI/Models/inkling-2-small/reference/config.json \
        OUT.gguf [--type q8_0|q4_0_mlp|q4_0|bf16]

Architecture spec: Thinking Machines Inkling 2 MTP (DFlare per-layer target fusion + hybrid SWA/Global
GQA backbone + rnn_hidden Markov head; Markov RNN gate follows SGLang python/sglang/srt/models/dspark.py,
commit f4284f2, RNNHead._rnn_step, Apache-2.0 — see THIRD_PARTY_NOTICES.md).

Weight storage:
- norms, biases, fuse_weight and mask_embed: F32 (exact BF16 values);
- markov.w1.weight: BF16 [markov_rank, vocab_size];
- 2-D matrices: Q8_0 (default), Q4_0, Q4_0 on MLP weights with Q8_0 on attention/Markov (q4_0_mlp), or BF16.
"""
import argparse
import json
import struct
import sys

import numpy as np

STR, ARR, U32, F32 = 8, 9, 4, 6
T_F32, T_Q4_0, T_Q8_0, T_BF16 = 0, 2, 8, 30


def read_safetensors(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    base = 8 + n

    def load(name):
        v = hdr[name]
        if v["dtype"] != "BF16":
            raise SystemExit(f"{name}: {v['dtype']}, BF16 expected")
        a, b = v["data_offsets"]
        f.seek(base + a)
        return np.frombuffer(f.read(b - a), dtype=np.uint16).reshape(v["shape"])

    return hdr, load, f


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def q8_0(x):
    """ggml quantize_row_q8_0_ref over the last axis (a multiple of 32): 34-byte blocks {fp16 d, 32 int8}."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, n = x.reshape(-1, x.shape[-1]).shape
    if n % 32:
        raise SystemExit(f"rows of {n} values are not whole Q8_0 blocks")
    b = x.reshape(rows, n // 32, 32)
    amax = np.max(np.abs(b), axis=-1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    v = (b * idv[..., None]).astype(np.float32)
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)
    out = np.empty((rows, n // 32, 34), dtype=np.uint8)
    out[..., 0:2] = d.astype(np.float16).view(np.uint8).reshape(rows, n // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def q4_0(x):
    """ggml quantize_row_q4_0_ref over the last axis (a multiple of 32): 18-byte blocks {fp16 d, 16 nib-pairs}."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, n = x.reshape(-1, x.shape[-1]).shape
    if n % 32:
        raise SystemExit(f"rows of {n} values are not whole Q4_0 blocks")
    b = x.reshape(rows, n // 32, 32)
    idx = np.argmax(np.abs(b), axis=-1)
    maxv = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = (maxv / np.float32(-8.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    scaled = b * idv[..., None]
    q = np.clip(np.trunc(scaled + np.float32(8.5)).astype(np.int32), 0, 15).astype(np.uint8)
    lo = q[..., :16]
    hi = q[..., 16:]
    packed = lo | (hi << 4)
    out = np.empty((rows, n // 32, 18), dtype=np.uint8)
    out[..., 0:2] = d.astype(np.float16).view(np.uint8).reshape(rows, n // 32, 2)
    out[..., 2:] = packed
    return out.tobytes()


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")

    def w(self, fmt, v):
        self.f.write(struct.pack(fmt, v))

    def s(self, x):
        b = x.encode("utf-8")
        self.w("<Q", len(b))
        self.f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", help="path to mtp.safetensors")
    ap.add_argument("config", help="path to Inkling 2 config.json")
    ap.add_argument("out", help="output GGUF path")
    ap.add_argument("--type", default="q8_0", choices=("q8_0", "q4_0_mlp", "q4_0", "bf16"))
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    mc = cfg.get("mtp_config")
    if not mc:
        raise SystemExit("config.json has no mtp_config")
    hdr, load, st_f = read_safetensors(a.shard)

    n_layer = int(mc["num_hidden_layers"])
    n = int(mc["hidden_size"])
    n_ff = int(mc["intermediate_size"])
    H = int(mc["num_attention_heads"])
    H_kv = int(mc["num_key_value_heads"])
    hd = int(mc["head_dim"])
    eps = float(mc["rms_norm_eps"])
    rope_theta = float(mc["rope_theta"])
    swa = int(mc["sliding_window_size"])
    local_layers = [int(x) for x in mc["local_layer_ids"]]
    block_size = int(mc["block_size"])
    markov_rank = int(mc["markov_rank"])
    target_layers = [int(x) for x in mc["target_layer_ids"]]

    tensors = []   # (name, ggml_type, ggml_dims, bytes)

    def mat(name, w_u16, qmode):
        dims = [int(w_u16.shape[1]), int(w_u16.shape[0])]   # ggml order: [in, out]
        if qmode == "bf16":
            tensors.append((name, T_BF16, dims, np.ascontiguousarray(w_u16).tobytes()))
        elif qmode == "q4_0":
            tensors.append((name, T_Q4_0, dims, q4_0(bf16_to_f32(w_u16))))
        else:
            tensors.append((name, T_Q8_0, dims, q8_0(bf16_to_f32(w_u16))))

    def vec_f32(name, w_u16, dims=None):
        arr = np.ascontiguousarray(bf16_to_f32(w_u16), dtype=np.float32)
        if dims is None:
            dims = [int(arr.size)]
        tensors.append((name, T_F32, dims, arr.tobytes()))

    attn_q = "q8_0" if a.type == "q4_0_mlp" else a.type
    mlp_q = "q4_0" if a.type == "q4_0_mlp" else a.type
    head_q = "q8_0" if a.type in ("q4_0_mlp", "q4_0") else a.type

    # Top-level tensors
    fw = load("fuse_weight")   # [num_stages + 1, num_taps]
    vec_f32("fuse_weight", fw, [int(fw.shape[1]), int(fw.shape[0])])
    vec_f32("mask_embed", load("mask_embed"))
    vec_f32("output_norm.weight", load("norm.weight"))

    # Markov RNN head
    vec_f32("markov.dflare_norm.weight", load("markov_head.dflare_norm.weight"))
    w1 = load("markov_head.markov_w1.weight")   # [vocab, markov_rank] BF16
    tensors.append(("markov.w1.weight", T_BF16, [int(w1.shape[1]), int(w1.shape[0])], np.ascontiguousarray(w1).tobytes()))
    mat("markov.rnn_proj.weight", load("markov_head.rnn_proj.weight"), head_q)
    vec_f32("markov.rnn_proj.bias", load("markov_head.rnn_proj.bias"))
    mat("markov.hidden_out.weight", load("markov_head.hidden_out.weight"), head_q)
    vec_f32("markov.hidden_out.bias", load("markov_head.hidden_out.bias"))

    # 5 draft layers
    for i in range(n_layer):
        L = f"layers.{i}."
        o = f"blk.{i}."
        vec_f32(o + "dflare_norm.weight", load(L + "dflare_norm.weight"))
        vec_f32(o + "attn_norm.weight", load(L + "input_layernorm.weight"))
        vec_f32(o + "ffn_norm.weight", load(L + "post_attention_layernorm.weight"))
        mat(o + "attn_q.weight", load(L + "self_attn.q_proj.weight"), attn_q)
        mat(o + "attn_k.weight", load(L + "self_attn.k_proj.weight"), attn_q)
        mat(o + "attn_v.weight", load(L + "self_attn.v_proj.weight"), attn_q)
        mat(o + "attn_output.weight", load(L + "self_attn.o_proj.weight"), attn_q)
        vec_f32(o + "attn_q_norm.weight", load(L + "self_attn.q_norm.weight"))
        vec_f32(o + "attn_k_norm.weight", load(L + "self_attn.k_norm.weight"))
        mat(o + "attn_k_ctx.weight", load(L + "self_attn.k_proj_ctx.weight"), attn_q)
        mat(o + "attn_v_ctx.weight", load(L + "self_attn.v_proj_ctx.weight"), attn_q)
        vec_f32(o + "attn_k_norm_ctx.weight", load(L + "self_attn.k_norm_ctx.weight"))
        mat(o + "ffn_gate.weight", load(L + "mlp.gate_proj.weight"), mlp_q)
        mat(o + "ffn_up.weight", load(L + "mlp.up_proj.weight"), mlp_q)
        mat(o + "ffn_down.weight", load(L + "mlp.down_proj.weight"), mlp_q)

    st_f.close()

    meta = [
        ("general.architecture", STR, "inkling2_dspark"),
        ("general.name", STR, "Inkling 2 DSpark (moex dspark_to_gguf)"),
        ("inkling2_dspark.block_count", U32, n_layer),
        ("inkling2_dspark.block_size", U32, block_size),
        ("inkling2_dspark.embedding_length", U32, n),
        ("inkling2_dspark.feed_forward_length", U32, n_ff),
        ("inkling2_dspark.attention.head_count", U32, H),
        ("inkling2_dspark.attention.head_count_kv", U32, H_kv),
        ("inkling2_dspark.attention.key_length", U32, hd),
        ("inkling2_dspark.attention.layer_norm_rms_epsilon", F32, eps),
        ("inkling2_dspark.attention.sliding_window", U32, swa),
        ("inkling2_dspark.attention.local_layers", ARR, (U32, local_layers)),
        ("inkling2_dspark.rope.freq_base", F32, rope_theta),
        ("inkling2_dspark.markov_rank", U32, markov_rank),
        ("inkling2_dspark.target_layers", ARR, (U32, target_layers)),
    ]

    w = Writer(a.out)
    w.f.write(b"GGUF")
    w.w("<I", 3)
    w.w("<Q", len(tensors))
    w.w("<Q", len(meta))
    for k, t, v in meta:
        w.s(k)
        w.w("<I", t)
        if t == STR:
            w.s(v)
        elif t == U32:
            w.w("<I", v)
        elif t == F32:
            w.w("<f", v)
        elif t == ARR:
            et, items = v
            w.w("<I", et)
            w.w("<Q", len(items))
            for it in items:
                w.w("<I", it)

    align, off = 32, 0
    for name, t, dims, data in tensors:
        w.s(name)
        w.w("<I", len(dims))
        for d in dims:
            w.w("<Q", int(d))
        w.w("<I", t)
        w.w("<Q", off)
        off += (len(data) + align - 1) // align * align

    pos = w.f.tell()
    w.f.write(b"\0" * ((pos + align - 1) // align * align - pos))
    total = 0
    for name, t, dims, data in tensors:
        w.f.write(data)
        w.f.write(b"\0" * ((len(data) + align - 1) // align * align - len(data)))
        total += len(data)
    w.f.close()
    print(f"{a.out}: {len(tensors)} tensors, {total / 1e9:.3f} GB ({a.type}), "
          f"{n_layer} layers ({H}H/{H_kv}KVx{hd}, FFN {n_ff}), block {block_size}, "
          f"local {local_layers}, taps {target_layers}")


if __name__ == "__main__":
    sys.exit(main())
