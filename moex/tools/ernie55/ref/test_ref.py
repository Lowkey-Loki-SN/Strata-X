"""moex/tools/ernie55/ref/test_ref.py - some of the reference model's modules (the mHC post, FP8 rounding, Hadamard, YaRN,
RoPE) against their definitions, and its caches against themselves: a prompt read in one call and the same prompt fed one
token at a time must give the same outputs.

    ~/AI/vLLM/.venv/bin/python -I moex/tools/ernie55/ref/test_ref.py [--model DIR] [--index FILE] [--real]

Without --real only synthetic inputs (no model files); with --real, layers 0, 1 and 7 of the release (an HCA layer with the
dense FFN, an HCA layer with the MoE, an MLA + DSA layer) on a short prompt.
"""
from __future__ import annotations
import os as _os  # moex: paths from this checkout's place (moex/README.md, Paths)
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../../..'))
_AI = _os.environ.get("STRATA_AI_DIR") or _os.path.dirname(_REPO)
_MODELS = _os.environ.get("STRATA_MODELS") or _os.path.join(_AI, "Models")

import argparse
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import model as M  # noqa: E402

torch.manual_seed(0)
FAILS = []


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


# ------------------------------------------------------------------------------------------------ synthetic checks
def synthetic(cfg: M.Cfg) -> None:
    T, S, n = 7, 4, 4096
    R = torch.randn(T, S, n)
    hp = M.HcParams(fn=torch.randn(24, S * n) * 1e-2, base=torch.randn(24) * 0.1, scale=torch.tensor([0.9, 1.1, 0.8]))
    _, post, comb = M.mhc_pre(R, hp, cfg)
    y = torch.randn(T, n)
    Rn = M.mhc_post(y, R, post, comb)
    ref = post.unsqueeze(-1) * y.unsqueeze(1) + torch.einsum("tjk,tjh->tkh", comb, R)
    exp = torch.stack([post[:, k:k + 1] * y + sum(comb[:, j, k:k + 1] * R[:, j] for j in range(S)) for k in range(S)], 1)
    check(torch.allclose(Rn, exp, rtol=1e-5, atol=1e-5) and torch.equal(Rn, ref), "mHC post: R'[k] = post[k] y + sum_j comb[j][k] R[j]")
    # FP8 (UE8M0) rounding: every value an E4M3 code times a power-of-two scale, within half a step
    x = torch.randn(5, 64, 128) * torch.logspace(-3, 3, 64)[None, :, None]
    q = M.fp8_fake(x)
    s = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448)))
    codes = (q / s).to(torch.float8_e4m3fn).to(torch.float32)
    check(torch.equal(codes, q / s) and bool(((q / s).abs() <= 448).all()), "FP8 fake-quant: E4M3 codes x a power-of-two scale")
    check(bool(((q - x).abs() <= 0.0625 * x.abs() + 1e-30 + s * 2 ** -9).all()), "FP8 fake-quant: within E4M3's half step")
    h = M.hadamard(torch.eye(128))
    check(torch.allclose(h @ h.T, torch.eye(128), atol=1e-6), "Hadamard 128: orthonormal")
    a, b = torch.randn(10, 128), torch.randn(10, 128)
    check(torch.allclose((M.hadamard(a) * M.hadamard(b)).sum(-1), (a * b).sum(-1), rtol=1e-5, atol=1e-5), "Hadamard keeps q . k")
    # YaRN: the correction range for dim 64, base 1.6e5, 65,536 is 15 .. 25
    def corr(rot):
        return (64 * math.log(65536 / (rot * 2 * math.pi))) / (2 * math.log(160000.0))
    check(math.floor(corr(32)) == 15 and math.ceil(corr(1)) == 25, "YaRN correction range 15 .. 25")
    inv = M.inv_freq_yarn(64, 160000.0, 16.0, 65536, 32.0, 1.0)
    base = 160000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    check(torch.allclose(inv[:15], 1 / base[:15]) and torch.allclose(inv[25:], 1 / (16 * base[25:])), "YaRN: kept below 15, / 16 from 25")
    # RoPE: a rotation (norms kept), and the inverse undoes it
    x = torch.randn(6, 3, 64)
    pos = torch.arange(6) * 1000
    y = M.rope_gptj(x, pos, inv)
    check(torch.allclose(y.norm(dim=-1), x.norm(dim=-1), rtol=1e-5) and torch.allclose(M.rope_gptj(y, pos, inv, inverse=True), x, atol=1e-4),
          "GPT-J RoPE: norm kept, inverse undoes it")


# ------------------------------------------------------------------------------------------------ the release's layers
def real(model_dir: str, index: str | None) -> None:
    m = M.Model(model_dir, index)
    cfg = m.cfg
    check(cfg.n_layer == 43 and [i for i in range(43) if cfg.is_dsa(i)] == [7, 14, 21, 28, 35, 42], "the layer kinds: DSA at 7, 14, 21, 28, 35, 42")
    w = m.w.f32("model.layers.7.self_attn.kv_a_proj_with_mqa.weight")
    raw = m.w.raw("model.layers.7.self_attn.kv_a_proj_with_mqa.weight")
    sc = m.w.raw("model.layers.7.self_attn.kv_a_proj_with_mqa.weight_scale_inv")
    check(tuple(sc.shape) == (5, 32) and w[575, 4095].item() == raw[575, 4095].float().item() * sc[4, 31].item(),
          "FP8 dequant: the edge block (576 rows: 5 blocks of 128)")
    pw = torch.log2(sc.float())
    check(torch.equal(pw, pw.round()), "the block scales are powers of two")
    # one call against one token at a time, through layers 0 (HCA + dense), 1 (HCA + MoE) and 7 (DSA + MoE)
    torch.manual_seed(1)
    T = 12
    x = torch.randn(T, cfg.hidden) * 0.05
    for il, kind in ((0, "hca"), (1, "hca"), (7, "dsa")):
        pre = f"model.layers.{il}."
        attn = m.attn_dsa if kind == "dsa" else m.attn_hca
        lc1 = M.LayerCache()
        y1 = attn(il, x, torch.arange(T), lc1, pre)
        lc2 = M.LayerCache()
        y2 = torch.cat([attn(il, x[t:t + 1], torch.tensor([t]), lc2, pre) for t in range(T)], 0)
        f1 = m.ffn(il, y1, pre)
        f2 = torch.cat([m.ffn(il, y1[t:t + 1], pre) for t in range(T)], 0)
        m.clear()
        da = ((y1 - y2).abs().max() / y1.abs().max()).item()
        df = ((f1 - f2).abs().max() / f1.abs().max()).item()
        ok = math.isfinite(da) and math.isfinite(df) and da < 1e-5 and df < 1e-5
        check(ok, f"layer {il} ({kind}): one call = one token at a time (attention {da:.1e}, FFN {df:.1e} relative)")


def long(model_dir: str, index: str | None) -> None:
    """The attention caches past their short-prompt regime: 2,400 positions through layer 1 (HCA: 18 compressed blocks)
    and layer 7 (DSA: the indexer selects 2,048 of the candidates from position 2,176 on), in one call against chunks of
    uneven sizes that straddle the blocks (and single tokens at the end)"""
    m = M.Model(model_dir, index)
    cfg = m.cfg
    torch.manual_seed(2)
    T = 2400
    x = torch.randn(T, cfg.hidden) * 0.05
    sizes = [97, 128, 1, 255, 300, 513, 129, 700]
    sizes += [1] * (T - sum(sizes))
    for il, kind, fp8 in ((1, "hca", True), (7, "dsa", False), (7, "dsa", True)):
        M.IDX_FP8 = fp8
        pre = f"model.layers.{il}."
        attn = m.attn_dsa if kind == "dsa" else m.attn_hca
        sel1, sel2 = [], []
        m.hooks = {"dsa_sel": lambda n, l, t: sel1.append(t)}
        lc1 = M.LayerCache()
        y1 = attn(il, x, torch.arange(T), lc1, pre)
        m.hooks = {"dsa_sel": lambda n, l, t: sel2.append(t)}
        lc2 = M.LayerCache()
        out, at = [], 0
        for n in sizes:
            out.append(attn(il, x[at:at + n], torch.arange(at, at + n), lc2, pre))
            at += n
        y2 = torch.cat(out, 0)
        m.hooks = {}
        m.clear()
        d = ((y1 - y2).abs().max() / y1.abs().max()).item()
        extra = ""
        if kind == "hca":
            extra = f", {len(lc1.comp)} / {len(lc2.comp)} compressed rows"
            ok = len(lc1.comp) == len(lc2.comp) == T // 128
            check(ok and math.isfinite(d) and d < 1e-5, f"layer {il} ({kind}), {T} positions: one call = chunks ({d:.1e} relative{extra})")
        else:
            same = len(sel1) == len(sel2) and all(torch.equal(a, b) for a, b in zip(sel1, sel2))
            diff = [len(set(a.tolist()) ^ set(b.tolist())) // 2 for a, b in zip(sel1, sel2)]
            extra = (f", {len(sel1)} selections of {cfg.idx_topk}: {sum(x > 0 for x in diff)} differ, by at most {max(diff, default=0)} "
                     f"of the {cfg.idx_topk}")
            n_ok = len(sel1) == T - (cfg.idx_topk + cfg.window)
            if not fp8:   # exact scores: the same selections and outputs
                check(n_ok and same and math.isfinite(d) and d < 1e-5,
                      f"layer {il} (dsa, exact index scores), {T} positions: one call = chunks ({d:.1e} relative{extra})")
            else:   # E4M3-rounded scores: a key at a rounding edge can move a candidate across the 2,048th place
                check(n_ok and max(diff, default=0) <= 8,
                      f"layer {il} (dsa, E4M3-rounded index scores), {T} positions: one call vs chunks "
                      f"({d:.1e} relative{extra})")
        M.IDX_FP8 = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=_os.path.join(_MODELS, 'HF/ERNIE-5.5-Flash-Preview-FP8'))
    ap.add_argument("--index", default=None, help="model.safetensors.index.json, when the model directory has none yet")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--long", action="store_true", help="also the 2,400-position cache check (layers 1 and 7)")
    a = ap.parse_args()
    cfg = M.Cfg.load(pathlib.Path(a.model) / "config.json")
    synthetic(cfg)
    if a.real:
        real(a.model, a.index)
    if a.long:
        long(a.model, a.index)
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
