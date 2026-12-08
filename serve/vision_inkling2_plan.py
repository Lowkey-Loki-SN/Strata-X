"""serve/vision_inkling2_plan.py - Inkling 2 Small's image plan and patcher without torch (moex):
follows Thinking Machines Lab's Inkling2ImageProcessor (Apache-2.0) and llama.cpp's
mtmd_image_preprocessor_inkling2v (MIT; see THIRD_PARTY_NOTICES.md).

Images keep their native resolution unless padding to multiples of align = patch_size * merge_size (40)
would exceed max_tokens merged cells (default 4,096, the mtmd limit), in which case they are downscaled
preserving aspect ratio.  Right/bottom border padding uses -1.0f BEFORE the fused (pixel - mean/rescale) /
(std/rescale) normalization (yielding (-1 - 127.5)/127.5 for padded pixels), matching the reference.
"""
from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

PATCH, MERGE = 20, 2
ALIGN = PATCH * MERGE   # 40
MAX_TOKENS = 4096       # mtmd inkling2v limit (64 x 64 merged cells = 2560 x 2560 pixels)
SVI_MAGIC = 0x31495653  # "SVI1": int32 {magic, gh, gw, 1200}, then gh * gw * 1200 f32


def processor_limits(path: str | Path | None) -> dict:
    """Read Inkling 2 processor_config.json image_processor fields, falling back to release defaults."""
    out = {
        "patch_size": PATCH,
        "merge_size": MERGE,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "rescale_factor": 1.0 / 255.0,
        "max_tokens": MAX_TOKENS,
    }
    if not path or not str(path).endswith(".json"):
        return out
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    ip = cfg.get("image_processor", cfg) if isinstance(cfg, dict) else {}
    for k in ("image_mean", "image_std", "rescale_factor", "patch_size", "merge_size", "max_tokens"):
        if k in ip:
            out[k] = ip[k]
    return out


def _align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def plan(width: int, height: int, max_tokens: int = 0, limits: dict | None = None) -> tuple[int, int, int, int]:
    """Return (resize_h, resize_w, padded_h, padded_w) for a width x height picture.
    Native resolution is preserved whenever aligned size fits within max_tokens; otherwise downscales
    preserving aspect ratio to multiples of align = patch_size * merge_size."""
    if min(width, height) < 1:
        raise ValueError(f"an image of {width}x{height} pixels")
    lim = limits or processor_limits(None)
    p = int(lim["patch_size"])
    m = int(lim["merge_size"])
    align = p * m
    cap = min(MAX_TOKENS, int(lim.get("max_tokens") or MAX_TOKENS))
    if max_tokens > 0:
        cap = min(cap, max_tokens)
    max_pixels = cap * align * align
    aw = _align_up(width, align)
    ah = _align_up(height, align)
    if aw * ah <= max_pixels:
        return height, width, ah, aw

    # Aspect-ratio-preserving downscale to align-multiple dimensions within max_pixels (floor-aligned).
    beta = math.sqrt((float(height) * float(width)) / float(max_pixels))
    rh = max(align, int(math.floor((height / beta) / align)) * align)
    rw = max(align, int(math.floor((width / beta) / align)) * align)
    while rh * rw > max_pixels:
        if rh >= rw and rh > align:
            rh -= align
        elif rw > align:
            rw -= align
        else:
            break
    if rh * rw > max_pixels:
        raise ValueError(f"image {width}x{height} cannot fit within {cap} image tokens")
    return rh, rw, rh, rw


def image_rows(width: int, height: int, max_tokens: int = 0, limits: dict | None = None) -> int:
    """Merged token count for a width x height picture: (padded_h / align) * (padded_w / align)."""
    lim = limits or processor_limits(None)
    align = int(lim["patch_size"]) * int(lim["merge_size"])
    _, _, ph, pw = plan(width, height, max_tokens, lim)
    return (ph // align) * (pw // align)


def max_rows(max_tokens: int = 0, limits: dict | None = None) -> int:
    """Upper bound on merged tokens for a picture of unknown size."""
    lim = limits or processor_limits(None)
    cap = min(MAX_TOKENS, int(lim.get("max_tokens") or MAX_TOKENS))
    return min(cap, max_tokens) if max_tokens > 0 else cap


def normalizer(limits: dict):
    """Fused byte-scale (offset, divisor) in float32: (val - mean/rescale) / (std/rescale).
    Copied from serve/vision_hy4_plan.py (following vLLM's image processor, Apache-2.0; see THIRD_PARTY_NOTICES.md)."""
    import numpy as np
    into = np.float32(1.0 / float(limits["rescale_factor"]))
    off = np.asarray([np.float32(m) * into for m in limits["image_mean"]], dtype=np.float32)
    div = np.asarray([np.float32(s) * into for s in limits["image_std"]], dtype=np.float32)
    return off, div


def to_rgb_array(data: bytes):
    """Decode image bytes upright (EXIF), compositing alpha over white, as (h, w, 3) uint8.
    Copied from serve/vision_hy4_plan.py (following vLLM's image processor, Apache-2.0; see THIRD_PARTY_NOTICES.md)."""
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            image = image.convert("RGBA")
            bg = Image.new("RGB", image.size, (255, 255, 255))
            bg.paste(image, mask=image.split()[-1])
            image = bg
        else:
            image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8).copy()


def patches_of(data: bytes, limits: dict | None = None, max_tokens: int = 0):
    """Convert raw image bytes into Inkling 2's SVI1 patches: (float32 [gh * gw, 1200], gh, gw)."""
    import numpy as np
    from PIL import Image
    lim = limits or processor_limits(None)
    p = int(lim["patch_size"])
    rgb = to_rgb_array(data)
    h0, w0 = rgb.shape[:2]
    rh, rw, ph, pw = plan(w0, h0, max_tokens, lim)
    if (rh, rw) != (h0, w0):
        rgb = np.asarray(Image.fromarray(rgb).resize((rw, rh), Image.Resampling.BICUBIC), dtype=np.uint8)
    canvas = np.full((ph, pw, 3), -1.0, dtype=np.float32)
    canvas[:rh, :rw, :] = rgb.astype(np.float32)
    off, div = normalizer(lim)
    x = (canvas - off) / div
    gh, gw = ph // p, pw // p
    patches = x.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3).reshape(gh * gw, 3 * p * p)
    return np.ascontiguousarray(patches, dtype=np.float32), gh, gw


def write_patches(path, patches, gh: int, gw: int) -> None:
    """Write one picture's SVI1 file for strata-x VENC."""
    import numpy as np
    a = np.ascontiguousarray(patches, dtype=np.float32)
    if a.shape != (gh * gw, 3 * PATCH * PATCH):
        raise ValueError(f"patches of shape {a.shape} for {gh} x {gw}")
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", SVI_MAGIC, gh, gw, a.shape[1]))
        f.write(a.tobytes())
