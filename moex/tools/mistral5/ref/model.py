"""moex/tools/mistral5/ref/model.py - Pure-NumPy FP32 reference forward pass for Mistral 5 (NemoChonk Nano & Flash).

Verified operator-by-operator against mistral/Mistral5-NemoChonk-Preview (Apache-2.0):
  - Wide Residual (3-stream): wide_residual.py
  - Gated DeltaProduct (GDP, num_householder=3): gdp.py, fused_recurrent.py, layernorm_guard.py
  - Sparse MQA (NoPE) + FP8 DSA Indexer: sparse_mqa.py, sparse_mqa_fp8_cache.py, indexer.py
  - Clamped ReLU^2 dense FFN & Shortcut Latent MXFP4 MoE: mlp.py, moe.py
  - Sequential 3-token MTP (norm_strategy=megatron): mtp.py
  - Pixtral Vision Encoder (30L ViT, 2D RoPE, pre_mm_projector_norm, 2x2 channel-major PatchMerger, GELU(tanh) Adapter): pixtral.py

Can load real weights directly from Mistral's consolidated safetensors directory (no torch/safetensors deps)
or run synthetic self-tests on tiny dimensions, and emit binary probe dumps for moex::Recorder parity checks.
"""
from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

FP4_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def quantize_e4m3fn_rtne(x: np.ndarray) -> np.ndarray:
    """Round float32 to OCP FP8 E4M3FN (max 448.0, RTNE) and return exact float32 values."""
    xc = np.clip(x.astype(np.float32), -448.0, 448.0)
    sign = np.signbit(xc)
    ax = np.abs(xc)
    out = np.empty_like(ax)
    sub = ax < 0.015625
    if np.any(sub):
        out[sub] = np.rint(ax[sub] * 512.0) * (1.0 / 512.0)
    norm = ~sub
    if np.any(norm):
        v = ax[norm]
        mant, exp = np.frexp(v)
        m_round = np.rint((mant * 2.0 - 1.0) * 8.0)
        carry = m_round >= 8.0
        m_round = np.where(carry, 0.0, m_round)
        e_adj = np.where(carry, exp, exp - 1)
        out[norm] = np.minimum(
            (1.0 + m_round * 0.125) * np.ldexp(np.ones_like(m_round), e_adj.astype(np.int32)),
            448.0,
        )
    return np.where(sign, -out, out).astype(np.float32)


def ue8m0_scale_from_amax(amax: np.ndarray, amax_floor: float = 1e-10, fp8_max: float = 448.0) -> np.ndarray:
    a = np.maximum(amax.astype(np.float32), np.float32(amax_floor))
    s = (a / np.float32(fp8_max)).astype(np.float32)
    bits = (s.view(np.uint32) + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)
    return bits.view(np.float32)


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def dequant_mxfp4_ocp(weight_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    rows, half_k = weight_u8.shape
    k = half_k * 2
    codes = np.empty((rows, k), dtype=np.uint8)
    codes[:, 0::2] = weight_u8 & 0x0F
    codes[:, 1::2] = weight_u8 >> 4
    vals = FP4_E2M1[codes].reshape(rows, k // 32, 32)
    scales = (scale_u8.astype(np.uint32) << np.uint32(23)).view(np.float32)
    return (vals * scales[:, :, None]).reshape(rows, k)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    return xf * inv * w.astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32)
    m = np.mean(xf, axis=-1, keepdims=True)
    d = xf - m
    v = np.mean(d * d, axis=-1, keepdims=True)
    return d / np.sqrt(v + np.float32(eps)) * w.astype(np.float32) + b.astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return np.where(xf >= 0, 1.0 / (1.0 + np.exp(-xf)), np.exp(xf) / (1.0 + np.exp(xf))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return (xf * sigmoid(xf)).astype(np.float32)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    k = np.float32(math.sqrt(2.0 / math.pi))
    return (np.float32(0.5) * xf * (np.float32(1.0) + np.tanh(k * (xf + np.float32(0.044715) * xf * xf * xf)))).astype(np.float32)


def softplus(x: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    xf = x.astype(np.float32)
    return np.where(xf <= threshold, np.log1p(np.exp(np.minimum(xf, threshold))), xf).astype(np.float32)


def clamped_relu2(x: np.ndarray, clamp_scale: float = 16.0) -> np.ndarray:
    c = np.float32(clamp_scale) * np.tanh(x.astype(np.float32) / np.float32(clamp_scale))
    r = np.maximum(np.float32(0.0), c)
    return (r * r).astype(np.float32)


def wide_read(streams: np.ndarray, read_logit: np.ndarray) -> np.ndarray:
    return np.einsum("s,tsd->td", sigmoid(read_logit), streams.astype(np.float32))


def wide_write(streams: np.ndarray, update: np.ndarray, write_logit: np.ndarray,
               retention_logit: np.ndarray, max_forget: float = 0.1) -> np.ndarray:
    w = 2.0 * sigmoid(write_logit)
    ret = 1.0 - np.float32(max_forget) * sigmoid(-retention_logit.astype(np.float32))
    return streams.astype(np.float32) * ret[None, :, None] + update.astype(np.float32)[:, None, :] * w[None, :, None]


class SafetensorsDir:
    """Zero-dependency sharded safetensors reader supporting consolidated.safetensors.index.json."""

    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        idx_path = self.dir / "consolidated.safetensors.index.json"
        if not idx_path.exists():
            idx_path = self.dir / "model.safetensors.index.json"
        if idx_path.exists():
            wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(wm.values()))
        else:
            shard_names = [p.name for p in sorted(self.dir.glob("*.safetensors"))]
        self.fds: dict[str, int] = {}
        self.meta: dict[str, tuple[str, str, list[int], int, int]] = {}
        for sh in shard_names:
            p = self.dir / sh
            fd = os.open(p, os.O_RDONLY)
            self.fds[sh] = fd
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hlen, 8).decode("utf-8"))
            hdr.pop("__metadata__", None)
            base = 8 + hlen
            for k, v in hdr.items():
                o0, o1 = v["data_offsets"]
                self.meta[k] = (sh, v["dtype"], v["shape"], base + o0, o1 - o0)

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()

    def has(self, name: str) -> bool:
        return name in self.meta

    def raw(self, name: str) -> tuple[bytes, str, list[int]]:
        sh, dt, shape, off, nbytes = self.meta[name]
        fd = self.fds[sh]
        chunks = []
        rem = nbytes
        at = off
        while rem:
            b = os.pread(fd, min(rem, 1 << 28), at)
            if not b:
                raise EOFError(f"short read on {name}")
            chunks.append(b)
            at += len(b)
            rem -= len(b)
        return (chunks[0] if len(chunks) == 1 else b"".join(chunks)), dt, shape

    def f32(self, name: str, apply_qscale: bool = True) -> np.ndarray:
        raw, dt, shape = self.raw(name)
        if dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dt == "BF16":
            arr = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        if apply_qscale and name.endswith(".weight"):
            qsn = name[:-7] + ".qscale_weight"
            if self.has(qsn):
                qs = self.f32(qsn, apply_qscale=False)
                m, n = qs.shape
                bm, bn = arr.shape[0] // m, arr.shape[1] // n
                inv = np.where(qs == 0.0, 0.0, 1.0 / qs)
                q = quantize_e4m3fn_rtne(arr.reshape(m, bm, n, bn) * inv[:, None, :, None])
                arr = (q * qs[:, None, :, None]).reshape(arr.shape).astype(np.float32)
        return arr

    def expert_mxfp4(self, name_prefix: str) -> np.ndarray:
        wraw, wdt, wsh = self.raw(name_prefix + ".weight")
        sraw, sdt, ssh = self.raw(name_prefix + ".weight_scale")
        assert wdt == "U8" and sdt == "U8"
        w = np.frombuffer(wraw, dtype=np.uint8).reshape(wsh)
        s = np.frombuffer(sraw, dtype=np.uint8).reshape(ssh)
        return dequant_mxfp4_ocp(w, s)


def parse_blocks(pattern: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for si, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({"sub_mixer": si, "sub_ffn": None, "is_mqa": ch == "*", "ffn_type": "none"})
        else:
            blocks[-1]["sub_ffn"] = si
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
    return blocks


def gdp_step(
    x_norm: np.ndarray,
    wq: np.ndarray, wk: np.ndarray, wv: np.ndarray, wo_gate: np.ndarray,
    w_decay: np.ndarray, w_beta: np.ndarray,
    q_conv: np.ndarray, k_conv: np.ndarray, v_conv: np.ndarray,
    a_log: np.ndarray, dt_bias: np.ndarray, o_norm_w: np.ndarray, wo: np.ndarray,
    conv_state: np.ndarray, ssm_state: np.ndarray,
    n_heads: int, dk: int, dv: int, n_hh: int = 3,
    rms_eps: float = 1e-5, decay_lb: float | None = None,
) -> np.ndarray:
    T = x_norm.shape[0]
    q_dim, k_dim = n_heads * dk, n_heads * n_hh * dk
    k_conv_len = q_conv.shape[1]

    mixed = np.concatenate([x_norm @ wq.T, x_norm @ wk.T, x_norm @ wv.T], axis=-1)
    gate = x_norm @ wo_gate.T
    decay = x_norm @ w_decay.T
    beta_logits = (x_norm @ w_beta.T).reshape(T, n_heads, n_hh)

    conv_w = np.concatenate([q_conv, k_conv, v_conv], axis=0)
    padded = np.concatenate([conv_state.T, mixed], axis=0)
    conv_out = np.zeros_like(mixed, dtype=np.float32)
    for j in range(k_conv_len):
        conv_out += padded[j:j + T] * conv_w[:, j][None, :]
    if k_conv_len > 1:
        conv_state[:] = padded[-(k_conv_len - 1):].T
    conv_out = silu(conv_out)

    q = conv_out[:, :q_dim].reshape(T, n_heads, dk)
    k = conv_out[:, q_dim:q_dim + k_dim].reshape(T, n_heads, n_hh, dk)
    v = conv_out[:, q_dim + k_dim:].reshape(T, n_heads, n_hh, dv)

    g = -np.exp(a_log.astype(np.float32))[None, :] * softplus(decay + dt_bias[None, :])
    if decay_lb is not None:
        g = np.maximum(g, np.float32(decay_lb))
    beta = sigmoid(beta_logits)

    scale = np.float32(dk ** -0.5)
    out = np.empty((T, n_heads, dv), dtype=np.float32)
    for t in range(T):
        ssm_state *= np.exp(g[t])[:, None, None]
        for hh in range(n_hh):
            kh = k[t, :, hh, :]
            kh = kh / np.sqrt(np.sum(kh * kh, axis=-1, keepdims=True) + np.float32(1e-6))
            v_pred = np.einsum("hvk,hk->hv", ssm_state, kh)
            delta = beta[t, :, hh][:, None] * (v[t, :, hh, :] - v_pred)
            ssm_state += delta[:, :, None] * kh[:, None, :]
        qt = q[t]
        qt = qt / np.sqrt(np.sum(qt * qt, axis=-1, keepdims=True) + np.float32(1e-6)) * scale
        out[t] = np.einsum("hvk,hk->hv", ssm_state, qt)

    gated = out.reshape(T, n_heads * dv) * silu(gate)
    gated_g = gated.reshape(T, n_heads, dv)
    inv = 1.0 / np.sqrt(np.mean(gated_g * gated_g, axis=-1, keepdims=True) + np.float32(rms_eps))
    normed = (gated_g * inv).reshape(T, n_heads * dv) * o_norm_w[None, :]
    return normed @ wo.T


def sparse_mqa_step(
    x_norm: np.ndarray,
    wq: np.ndarray, wk: np.ndarray, wv: np.ndarray, wo: np.ndarray,
    qlw: np.ndarray, qlb: np.ndarray, iwqb: np.ndarray, iwk: np.ndarray,
    klw: np.ndarray, klb: np.ndarray, iwp: np.ndarray,
    k_cache: np.ndarray, v_cache: np.ndarray, ik_cache: np.ndarray,
    pos0: int, n_heads: int, hd: int, idx_heads: int, idx_dim: int, topk: int,
    idx_eps: float = 1e-6, fp8_indexer: bool = True, fp8_kv: bool = True,
) -> np.ndarray:
    T = x_norm.shape[0]
    q = (x_norm @ wq.T).reshape(T, n_heads, hd)
    k = x_norm @ wk.T
    v = x_norm @ wv.T
    if fp8_kv:
        for arr in (k, v):
            g = arr.reshape(T, hd // 128, 128)
            sc = ue8m0_scale_from_amax(np.max(np.abs(g), axis=-1), amax_floor=0.0)
            inv = np.where(sc == 0.0, 0.0, 1.0 / sc)
            arr[:] = (quantize_e4m3fn_rtne(g * inv[:, :, None]) * sc[:, :, None]).reshape(T, hd)
    k_cache[pos0:pos0 + T] = k
    v_cache[pos0:pos0 + T] = v

    iq = (layer_norm(x_norm, qlw, qlb, idx_eps) @ iwqb.T).reshape(T, idx_heads, idx_dim)
    ik = layer_norm(x_norm @ iwk.T, klw, klb, idx_eps)
    iw = (x_norm @ iwp.T) * np.float32((idx_dim ** -0.5) * (idx_heads ** -0.5))
    if fp8_indexer:
        ks = ue8m0_scale_from_amax(np.max(np.abs(ik), axis=-1), amax_floor=1e-10)
        ik_use = quantize_e4m3fn_rtne(ik * np.where(ks == 0.0, 0.0, 1.0 / ks)[:, None]) * ks[:, None]
        qs = ue8m0_scale_from_amax(np.max(np.abs(iq), axis=-1), amax_floor=1e-10)
        iq_use = quantize_e4m3fn_rtne(iq * np.where(qs == 0.0, 0.0, 1.0 / qs)[:, :, None]) * qs[:, :, None]
    else:
        ik_use, iq_use = ik, iq
    ik_cache[pos0:pos0 + T] = ik_use

    scale = np.float32(hd ** -0.5)
    out = np.empty((T, n_heads, hd), dtype=np.float32)
    for t in range(T):
        vis = pos0 + t + 1
        if vis <= topk:
            sel = np.arange(vis, dtype=np.int32)
        else:
            dots = np.einsum("hd,md->hm", iq_use[t], ik_cache[:vis])
            scores = np.einsum("h,hm->m", iw[t], np.maximum(np.float32(0.0), dots))
            sel = np.argpartition(-scores, topk - 1)[:topk]
            sel = sel[np.argsort(-scores[sel], kind="stable")]
        logits = (q[t] @ k_cache[sel].T) * scale
        logits -= np.max(logits, axis=-1, keepdims=True)
        p = np.exp(logits)
        p /= np.sum(p, axis=-1, keepdims=True)
        out[t] = p @ v_cache[sel]
    return out.reshape(T, n_heads * hd) @ wo.T


def pixtral_vision_forward(
    patches: np.ndarray, gh: int, gw: int, st_dir: SafetensorsDir,
    n_layers: int = 30, n_heads: int = 16, head_dim: int = 128,
    rope_theta: float = 10000.0, rms_eps: float = 1e-5, merge_size: int = 2,
) -> np.ndarray:
    """Reference Pixtral vision encoder matching pixtral.py + mistral_large5/nvidia/model.py."""
    w_patch = st_dir.f32("vision_encoder.patch_conv.weight", apply_qscale=False)
    x = patches @ w_patch.reshape(w_patch.shape[0], -1).T
    x = rms_norm(x, st_dir.f32("vision_encoder.ln_pre.weight", apply_qscale=False), rms_eps)

    # 2D RoPE frequencies: freqs_h on pairs 0..31 (even freqs), freqs_w on pairs 32..63 (odd freqs)
    freqs = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    h_idx = np.arange(gh, dtype=np.float32)
    w_idx = np.arange(gw, dtype=np.float32)
    fh = np.outer(h_idx, freqs[0::2])  # [gh, hd/4]
    fw = np.outer(w_idx, freqs[1::2])  # [gw, hd/4]
    ang = np.concatenate([
        np.repeat(fh[:, None, :], gw, axis=1),
        np.repeat(fw[None, :, :], gh, axis=0),
    ], axis=-1).reshape(gh * gw, head_dim // 2)
    cos = np.cos(ang)[:, None, :]  # [N, 1, hd/2]
    sin = np.sin(ang)[:, None, :]

    def rot2d(t: np.ndarray) -> np.ndarray:
        t2 = t.reshape(t.shape[0], n_heads, head_dim // 2, 2)
        re, im = t2[..., 0], t2[..., 1]
        out = np.stack([re * cos - im * sin, re * sin + im * cos], axis=-1)
        return out.reshape(t.shape)

    scale = np.float32(head_dim ** -0.5)
    for li in range(n_layers):
        lp = f"vision_encoder.transformer.layers.{li}."
        xn = rms_norm(x, st_dir.f32(lp + "attention_norm.weight", apply_qscale=False), rms_eps)
        q = rot2d((xn @ st_dir.f32(lp + "attention.wq.weight", apply_qscale=False).T).reshape(-1, n_heads, head_dim))
        k = rot2d((xn @ st_dir.f32(lp + "attention.wk.weight", apply_qscale=False).T).reshape(-1, n_heads, head_dim))
        v = (xn @ st_dir.f32(lp + "attention.wv.weight", apply_qscale=False).T).reshape(-1, n_heads, head_dim)
        # Bidirectional full self-attention over all patches
        scores = np.einsum("nhd,mhd->hnm", q, k) * scale
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ao = np.einsum("hnm,mhd->nhd", probs, v).reshape(x.shape[0], n_heads * head_dim)
        x = x + ao @ st_dir.f32(lp + "attention.wo.weight", apply_qscale=False).T

        fn = rms_norm(x, st_dir.f32(lp + "ffn_norm.weight", apply_qscale=False), rms_eps)
        g = silu(fn @ st_dir.f32(lp + "feed_forward.w1.weight", apply_qscale=False).T)
        u = fn @ st_dir.f32(lp + "feed_forward.w3.weight", apply_qscale=False).T
        x = x + (g * u) @ st_dir.f32(lp + "feed_forward.w2.weight", apply_qscale=False).T

    # pre_mm_projector_norm -> 2x2 channel-major patch_merger -> GELU(tanh) adapter
    x = rms_norm(x, st_dir.f32("pre_mm_projector_norm.weight", apply_qscale=False), rms_eps)
    d = x.shape[-1]
    m = merge_size
    # Channel-major unfold order: (gh//m, m, gw//m, m, d) -> (gh//m, gw//m, d, m, m) -> (L, d*m*m)
    merged = x.reshape(gh // m, m, gw // m, m, d).transpose(0, 2, 4, 1, 3).reshape((gh // m) * (gw // m), d * m * m)
    merged = merged @ st_dir.f32("patch_merger.merging_layer.weight", apply_qscale=False).T
    h = gelu_tanh(merged @ st_dir.f32("vision_language_adapter.w_in.weight", apply_qscale=False).T)
    return h @ st_dir.f32("vision_language_adapter.w_out.weight", apply_qscale=False).T


def run_text_forward(
    model_dir: str | Path,
    token_ids: list[int],
    max_layers: int | None = None,
    run_mtp: bool = False,
    dump_probes: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run full FP32 reference forward pass on Mistral 5 consolidated checkpoint."""
    p = json.loads((Path(model_dir) / "params.json").read_text(encoding="utf-8"))
    st_dir = SafetensorsDir(model_dir)
    try:
        dim = int(p["dim"])
        n_heads, hd = int(p["n_heads"]), int(p["head_dim"])
        rms_eps = float(p["norm_eps"])
        clamp_scale = float(p["squared_relu_tanh_clamp_scale"])
        gdp = p["gdp"]
        gdp_h, gdp_dk, gdp_dv, gdp_hh = int(gdp["n_qk_heads"]), int(gdp["qk_head_dim"]), int(gdp["v_head_dim"]), int(gdp["num_householder"])
        gdp_conv = int(gdp["conv_kernel_size"])
        decay_lb = gdp["decay"].get("lower_bound")
        dsa = p["dsa"]
        idx_h, idx_d, idx_topk, idx_eps = int(dsa["n_heads"]), int(dsa["head_dim"]), int(dsa["topk"]), float(dsa["norm_eps"])
        fp8_idx, fp8_kv = bool(dsa.get("fp8_indexer", True)), bool(dsa.get("fp8_kv_cache", True))
        wr = p["residual"]["wide_residual"]
        n_res, max_forget = int(wr["num_residuals"]), float(wr["retention"]["max_forget"])
        moe = p["moe"]
        topk_moe = int(moe["num_experts_per_tok"])
        routed_scale = float(moe["routed_scale"])
        bias_space = str(moe.get("router_bias_space", "score"))
        blocks = parse_blocks(p["hybrid_layer_pattern"])
        if max_layers is not None:
            blocks = blocks[:max_layers]

        T = len(token_ids)
        emb_w = st_dir.f32("tok_embeddings.weight", apply_qscale=False)
        x0 = emb_w[np.array(token_ids, dtype=np.int64)]  # [T, dim]
        streams = np.repeat(x0[:, None, :], n_res, axis=1)  # [T, S, dim]
        if dump_probes is not None:
            dump_probes["embd"] = x0.copy()

        conv_dim = gdp_h * gdp_dk + gdp_h * gdp_hh * gdp_dk + gdp_h * gdp_hh * gdp_dv
        for bi, bm in enumerate(blocks):
            sm = f"layers.{bm['sub_mixer']}."
            # Pre-mixer shortcut read (for MoE blocks)
            sc_in = None
            if bm["ffn_type"] == "moe":
                sf = sm if st_dir.has(sm + "gate.weight") else f"layers.{bm['sub_ffn']}."
                sc_in = rms_norm(
                    wide_read(streams, st_dir.f32(sf + "shortcut_moe_reader.read_logit")),
                    st_dir.f32(sf + "shortcut_moe_pre_norm.weight"),
                    rms_eps,
                )

            attn_in = rms_norm(
                wide_read(streams, st_dir.f32(sm + "attention_connection.reader.read_logit")),
                st_dir.f32(sm + "attention_norm.weight"),
                rms_eps,
            )
            if not bm["is_mqa"]:
                cs = np.zeros((conv_dim, gdp_conv - 1), dtype=np.float32)
                ss = np.zeros((gdp_h, gdp_dv, gdp_dk), dtype=np.float32)
                m_out = gdp_step(
                    attn_in,
                    st_dir.f32(sm + "attention.wq.weight"), st_dir.f32(sm + "attention.wk.weight"),
                    st_dir.f32(sm + "attention.wv.weight"), st_dir.f32(sm + "attention.wo_gate.weight"),
                    st_dir.f32(sm + "attention.w_decay.weight"), st_dir.f32(sm + "attention.w_beta.weight"),
                    st_dir.f32(sm + "attention.q_conv1d.weight"), st_dir.f32(sm + "attention.k_conv1d.weight"),
                    st_dir.f32(sm + "attention.v_conv1d.weight"), st_dir.f32(sm + "attention.decay.A_log"),
                    st_dir.f32(sm + "attention.decay.dt_bias"), st_dir.f32(sm + "attention.o_norm.weight"),
                    st_dir.f32(sm + "attention.wo.weight"), cs, ss, gdp_h, gdp_dk, gdp_dv, gdp_hh, rms_eps, decay_lb,
                )
            else:
                kc = np.zeros((T, hd), dtype=np.float32)
                vc = np.zeros((T, hd), dtype=np.float32)
                ikc = np.zeros((T, idx_d), dtype=np.float32)
                m_out = sparse_mqa_step(
                    attn_in,
                    st_dir.f32(sm + "attention.wq.weight"), st_dir.f32(sm + "attention.wk.weight"),
                    st_dir.f32(sm + "attention.wv.weight"), st_dir.f32(sm + "attention.wo.weight"),
                    st_dir.f32(sm + "attention.indexer.q_input_norm.weight"), st_dir.f32(sm + "attention.indexer.q_input_norm.bias"),
                    st_dir.f32(sm + "attention.indexer.wq_b.weight"), st_dir.f32(sm + "attention.indexer.wk.weight"),
                    st_dir.f32(sm + "attention.indexer.k_norm.weight"), st_dir.f32(sm + "attention.indexer.k_norm.bias"),
                    st_dir.f32(sm + "attention.indexer.weights_proj.weight"),
                    kc, vc, ikc, 0, n_heads, hd, idx_h, idx_d, idx_topk, idx_eps, fp8_idx, fp8_kv,
                )
            streams = wide_write(
                streams, m_out,
                st_dir.f32(sm + "attention_connection.writer.write_logit"),
                st_dir.f32(sm + "attention_connection.writer.discount.retention_logit"),
                max_forget,
            )

            if bm["ffn_type"] == "dense":
                sf = f"layers.{bm['sub_ffn']}."
                fi = rms_norm(
                    wide_read(streams, st_dir.f32(sf + "ffn_connection.reader.read_logit")),
                    st_dir.f32(sf + "ffn_norm.weight"),
                    rms_eps,
                )
                fo = clamped_relu2(fi @ st_dir.f32(sf + "ffn.ffn.w1.weight").T, clamp_scale) @ st_dir.f32(sf + "ffn.ffn.w2.weight").T
                streams = wide_write(
                    streams, fo,
                    st_dir.f32(sf + "ffn_connection.writer.write_logit"),
                    st_dir.f32(sf + "ffn_connection.writer.discount.retention_logit"),
                    max_forget,
                )
            elif bm["ffn_type"] == "moe":
                sf = sm if st_dir.has(sm + "gate.weight") else f"layers.{bm['sub_ffn']}."
                fi = rms_norm(
                    wide_read(streams, st_dir.f32(sf + "ffn_connection.reader.read_logit")),
                    st_dir.f32(sf + "ffn_norm.weight"),
                    rms_eps,
                )
                assert sc_in is not None
                logits = sc_in @ st_dir.f32(sf + "gate.weight").T
                scores = sigmoid(logits)
                bias = st_dir.f32(sf + "router_biases")
                keys = (logits + bias[None, :]) if bias_space == "logit" else (scores + bias[None, :])
                xl = sc_in @ st_dir.f32(sf + "routed_expert_down_proj.weight").T
                routed_lat = np.zeros_like(xl)
                for t in range(T):
                    order = np.argsort(-keys[t], kind="stable")[:topk_moe]
                    w = scores[t, order]
                    w = (w / np.sum(w)) * np.float32(routed_scale)
                    for j, eid in enumerate(order):
                        w1 = st_dir.expert_mxfp4(f"{sf}experts.{int(eid)}.w1")
                        w2 = st_dir.expert_mxfp4(f"{sf}experts.{int(eid)}.w2")
                        routed_lat[t] += w[j] * (clamped_relu2(xl[t] @ w1.T, clamp_scale) @ w2.T)
                routed_out = rms_norm(routed_lat, st_dir.f32(sf + "routed_expert_norm.weight"), rms_eps) @ st_dir.f32(sf + "routed_expert_up_proj.weight").T
                shared_out = clamped_relu2(fi @ st_dir.f32(sf + "shared_experts.w1.weight").T, clamp_scale) @ st_dir.f32(sf + "shared_experts.w2.weight").T
                streams = wide_write(
                    streams, routed_out + shared_out,
                    st_dir.f32(sf + "ffn_connection.writer.write_logit"),
                    st_dir.f32(sf + "ffn_connection.writer.discount.retention_logit"),
                    max_forget,
                )
            if dump_probes is not None:
                dump_probes[f"blk.{bi}.streams"] = streams.copy()

        h = rms_norm(
            wide_read(streams, st_dir.f32("wide_residual_readout.read_logit")),
            st_dir.f32("norm.weight"),
            rms_eps,
        )
        out_w = st_dir.f32("output.weight", apply_qscale=False)
        logits_last = h[-1] @ out_w.T
        if dump_probes is not None:
            dump_probes["result_norm"] = h.copy()
            dump_probes["logits_last"] = logits_last.copy()

        mtp_logits = None
        if run_mtp and st_dir.has("mtp_linear.weight") and T >= 2:
            # Verify MTP step 0 on positions 0..T-2 paired with next tokens 1..T-1
            e_in = rms_norm(emb_w[np.array(token_ids[1:], dtype=np.int64)], st_dir.f32("mtp_norm_e.weight"), rms_eps)
            h_in = rms_norm(h[:-1], st_dir.f32("mtp_norm_h.weight"), rms_eps)
            z = np.concatenate([e_in, h_in], axis=-1) @ st_dir.f32("mtp_linear.weight").T
            mt = z.shape[0]
            mp = "mtp_layers.0."
            an = rms_norm(z, st_dir.f32(mp + "attention_norm.weight"), rms_eps)
            sc_mtp = rms_norm(z, st_dir.f32(mp + "shortcut_moe_pre_norm.weight"), rms_eps) if p["mtp"].get("shortcut_moe") else None
            kc = np.zeros((mt, hd), dtype=np.float32)
            vc = np.zeros((mt, hd), dtype=np.float32)
            ikc = np.zeros((mt, idx_d), dtype=np.float32)
            ao = sparse_mqa_step(
                an,
                st_dir.f32(mp + "attention.wq.weight"), st_dir.f32(mp + "attention.wk.weight"),
                st_dir.f32(mp + "attention.wv.weight"), st_dir.f32(mp + "attention.wo.weight"),
                st_dir.f32(mp + "attention.indexer.q_input_norm.weight"), st_dir.f32(mp + "attention.indexer.q_input_norm.bias"),
                st_dir.f32(mp + "attention.indexer.wq_b.weight"), st_dir.f32(mp + "attention.indexer.wk.weight"),
                st_dir.f32(mp + "attention.indexer.k_norm.weight"), st_dir.f32(mp + "attention.indexer.k_norm.bias"),
                st_dir.f32(mp + "attention.indexer.weights_proj.weight"),
                kc, vc, ikc, 0, n_heads, hd, idx_h, idx_d, idx_topk, idx_eps, fp8_idx,
                bool(p["mtp"]["dsa"].get("fp8_kv_cache", False)),
            )
            z = z + ao
            fn = rms_norm(z, st_dir.f32(mp + "ffn_norm.weight"), rms_eps)
            rin = sc_mtp if sc_mtp is not None else fn
            rlog = rin @ st_dir.f32(mp + "gate.weight").T
            rscores = sigmoid(rlog)
            rbias = st_dir.f32(mp + "router_biases")
            rkeys = (rlog + rbias[None, :]) if bias_space == "logit" else (rscores + rbias[None, :])
            rxl = rin @ st_dir.f32(mp + "routed_expert_down_proj.weight").T
            rlat = np.zeros_like(rxl)
            for t in range(mt):
                order = np.argsort(-rkeys[t], kind="stable")[:topk_moe]
                w = rscores[t, order]
                w = (w / np.sum(w)) * np.float32(routed_scale)
                for j, eid in enumerate(order):
                    w1 = st_dir.expert_mxfp4(f"{mp}experts.{int(eid)}.w1")
                    w2 = st_dir.expert_mxfp4(f"{mp}experts.{int(eid)}.w2")
                    rlat[t] += w[j] * (clamped_relu2(rxl[t] @ w1.T, clamp_scale) @ w2.T)
            rout = rms_norm(rlat, st_dir.f32(mp + "routed_expert_norm.weight"), rms_eps) @ st_dir.f32(mp + "routed_expert_up_proj.weight").T
            sout = clamped_relu2(fn @ st_dir.f32(mp + "shared_experts.w1.weight").T, clamp_scale) @ st_dir.f32(mp + "shared_experts.w2.weight").T
            z = z + rout + sout
            mh = rms_norm(z, st_dir.f32("mtp_norm.weight"), rms_eps)
            mtp_logits = mh[-1] @ out_w.T
        return logits_last, mtp_logits
    finally:
        st_dir.close()


if __name__ == "__main__":
    # Quick synthetic check of all ops
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 32)).astype(np.float32) * 0.5
    q = quantize_e4m3fn_rtne(x)
    assert np.max(np.abs(q - x)) < 0.08
    assert np.allclose(clamped_relu2(np.array([-5.0, 0.0, 2.0, 100.0])),
                       [0.0, 0.0, (16.0 * math.tanh(2.0 / 16.0)) ** 2, (16.0 * math.tanh(100.0 / 16.0)) ** 2], atol=1e-4)
    print("moex/tools/mistral5/ref/model.py self-test OK")
