#!/usr/bin/env python3
"""moex/tools/inkling2/inkling2_slice.py - a layer/expert slice of an Inkling 2 GGUF as a smaller runnable model.

    python3 -I moex/tools/inkling2/inkling2_slice.py <shard-1.gguf> ... <out.gguf> [--layers 12] [--experts 12]

Creates a valid single-file `inkling2` GGUF keeping the first K layers (default 12: two complete 6-layer AttnRes
blocks, two global layers at 5 and 11, and a clean 2-GPU split boundary at 6) and optionally the first E experts
per layer (must be >= expert_used_count), for fast CPU oracle runs (`llama_dump`) and GPU op-by-op parity checks.
Standard library only.
"""
import argparse
import struct
import sys

# ggml type -> (elements per block, bytes per block)
TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
}

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
SCALAR = {
    U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
    F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d",
}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.path = path

    def rd(self, fmt):
        n = struct.calcsize(fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit(f"{self.path}: short read in the header")
        return struct.unpack(fmt, b)[0]

    def s(self):
        return self.f.read(self.rd("<Q")).decode("utf-8")

    def val(self, t):
        if t in SCALAR:
            return t, self.rd(SCALAR[t])
        if t == STR:
            return t, self.s()
        if t == ARR:
            et, n = self.rd("<I"), self.rd("<Q")
            return t, (et, [self.val(et)[1] for _ in range(n)])
        raise SystemExit(f"{self.path}: unknown value type {t}")

    def header(self):
        if self.f.read(4) != b"GGUF":
            raise SystemExit(f"{self.path}: not a GGUF")
        ver, nt, nkv = self.rd("<I"), self.rd("<Q"), self.rd("<Q")
        kv = {}
        for _ in range(nkv):
            k = self.s()
            kv[k] = self.val(self.rd("<I"))
        tens = []
        for _ in range(nt):
            name = self.s()
            nd = self.rd("<I")
            dims = [self.rd("<Q") for _ in range(nd)]
            tens.append({"name": name, "dims": dims, "type": self.rd("<I"), "off": self.rd("<Q")})
        align = kv.get("general.alignment", (U32, 32))[1]
        data = (self.f.tell() + align - 1) // align * align
        return ver, kv, tens, data


def nbytes(dims, tp, name=""):
    be, bb = TYPES[tp]
    if dims[0] % be:
        raise SystemExit(f"{name}: dim0={dims[0]} not divisible by block size {be} for type {tp}")
    n = 1
    for d in dims:
        n *= d
    return n // be * bb


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")

    def w(self, fmt, v):
        self.f.write(struct.pack(fmt, v))

    def s(self, x):
        b = x.encode("utf-8")
        self.w("<Q", len(b))
        self.f.write(b)

    def val(self, t, v):
        if t in SCALAR:
            self.w(SCALAR[t], v)
        elif t == STR:
            self.s(v)
        elif t == ARR:
            et, items = v
            self.w("<I", et)
            self.w("<Q", len(items))
            for it in items:
                self.val(et, it)
        else:
            raise SystemExit(f"unknown value type {t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", help="input GGUF shard(s) followed by output .gguf path")
    ap.add_argument("--layers", type=int, default=12, help="number of leading layers to keep (default 12)")
    ap.add_argument("--experts", type=int, default=0, help="if > 0, keep only the first E experts per layer")
    a = ap.parse_args()
    if len(a.shards) < 2:
        raise SystemExit("need at least one input GGUF and one output GGUF path")
    in_paths, out_path = a.shards[:-1], a.shards[-1]

    readers = [Reader(p) for p in in_paths]
    ver = None
    kv = {}
    all_tens = []
    for r in readers:
        v, rkv, tens, data = r.header()
        if ver is None:
            ver = v
            kv = rkv
        for t in tens:
            all_tens.append((r, data, t))

    arch = kv["general.architecture"][1]
    if arch != "inkling2":
        raise SystemExit(f"{in_paths[0]}: architecture {arch!r}, expected 'inkling2'")
    pre = arch + "."
    n_layer = kv[pre + "block_count"][1]
    n_expert = kv[pre + "expert_count"][1]
    n_used = kv[pre + "expert_used_count"][1]
    K = a.layers
    E = a.experts if a.experts > 0 else n_expert
    if K < 1 or K > n_layer:
        raise SystemExit(f"--layers {K} out of range 1..{n_layer}")
    if E < n_used or E > n_expert:
        raise SystemExit(f"--experts {E} out of range {n_used}..{n_expert}")

    out_kv = {}
    for k, (t, v) in kv.items():
        if k.startswith("split."):
            continue
        if t == ARR and k.startswith(pre) and len(v[1]) == n_layer:
            v = (v[0], v[1][:K])
        out_kv[k] = (t, v)
    out_kv[pre + "block_count"] = (U32, K)
    out_kv[pre + "expert_count"] = (U32, E)
    out_kv["general.name"] = (STR, f"Inkling-2 slice ({K}L, {E}E)")
    align = 512  # 512-byte alignment so O_DIRECT works cleanly on the slice too
    out_kv["general.alignment"] = (U32, align)

    srcs = []
    for r, data, t in all_tens:
        nm = t["name"]
        dims = list(t["dims"])
        if nm.startswith("blk."):
            parts = nm.split(".", 2)
            il = int(parts[1])
            if il >= K:
                continue
            suf = parts[2]
            if E < n_expert:
                if suf == "ffn_gate_inp.weight" and len(dims) == 2 and dims[1] == n_expert:
                    dims[1] = E
                elif suf == "exp_probs_b.bias" and len(dims) == 1 and dims[0] == n_expert:
                    dims[0] = E
                elif suf in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight") and len(dims) == 3 and dims[2] == n_expert:
                    dims[2] = E
        srcs.append((r, data, t, dims))

    w = Writer(out_path)
    w.f.write(b"GGUF")
    w.w("<I", ver)
    w.w("<Q", len(srcs))
    w.w("<Q", len(out_kv))
    for k, (t, v) in out_kv.items():
        w.s(k)
        w.w("<I", t)
        w.val(t, v)

    off = 0
    plan = []
    for r, data, t, dims in srcs:
        nb = nbytes(dims, t["type"], t["name"])
        w.s(t["name"])
        w.w("<I", len(dims))
        for x in dims:
            w.w("<Q", x)
        w.w("<I", t["type"])
        w.w("<Q", off)
        plan.append((r, data + t["off"], nb))
        off += (nb + align - 1) // align * align

    pos = w.f.tell()
    w.f.write(b"\0" * ((pos + align - 1) // align * align - pos))
    total = 0
    for r, at, nb in plan:
        r.f.seek(at)
        left = nb
        while left:
            b = r.f.read(min(left, 64 << 20))
            if not b:
                raise SystemExit(f"{r.path}: unexpected EOF at {at}")
            w.f.write(b)
            left -= len(b)
        total += nb
        pad = (nb + align - 1) // align * align - nb
        if pad:
            w.f.write(b"\0" * pad)
    w.f.close()
    for r in readers:
        r.f.close()
    print(f"{out_path}: {len(srcs)} tensors, {total / 1e9:.2f} GB, {K} layers, {E} experts")


if __name__ == "__main__":
    sys.exit(main())
