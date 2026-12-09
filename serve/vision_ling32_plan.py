"""serve/vision_ling32_plan.py - Ling-3.2-flash's image plan and patcher without torch (moex):
follows inclusionAI/Ling-3.2-flash's BailingMM2ImageProcessor (image_processing_bailingmm2.py, Apache-2.0;
see THIRD_PARTY_NOTICES.md).

Images are smart-resized to multiples of align = patch_size * merge_size (32) within [min_pixels, max_pixels]
(default 4,096 .. 4,194,304 -> 4 .. 4,096 merged tokens), rescaled by 1/255, CLIP-normalized, duplicated across
temporal_patch_size = 2, and packed in 2x2 merge-block order (mh, mw, kh, kw, c, t, py, px) into SVL1 records.
"""
from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

PATCH, TEMPORAL, MERGE = 16, 2, 2
ALIGN = PATCH * MERGE   # 32
MIN_PIXELS = 4096       # 64 x 64 (4 merged tokens)
MAX_PIXELS = 4194304    # 2048 x 2048 (4,096 merged tokens)
MAX_TOKENS = MAX_PIXELS // (ALIGN * ALIGN)   # 4,096
SVL_MAGIC = 0x314C5653  # "SVL1": int32 {magic, gh, gw, 1536}, then gh * gw * 1536 f32


def processor_limits(path: str | Path | None) -> dict:
    """Read Ling-3.2 preprocessor_config.json image processor fields, falling back to release defaults."""
    out = {
        "patch_size": PATCH,
        "temporal_patch_size": TEMPORAL,
        "merge_size": MERGE,
        "min_pixels": MIN_PIXELS,
        "max_pixels": MAX_PIXELS,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "rescale_factor": 1.0 / 255.0,
    }
    if not path or not str(path).endswith(".json"):
        return out
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    ip = cfg.get("image_processor", cfg) if isinstance(cfg, dict) else {}
    for k in ("patch_size", "temporal_patch_size", "merge_size", "min_pixels", "max_pixels",
              "image_mean", "image_std", "rescale_factor"):
        if k in ip:
            out[k] = ip[k]
    return out


def smart_resize(height: int, width: int, factor: int = ALIGN,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """Exact smart_resize from image_processing_bailingmm2.py."""
    if min(height, width) < 1:
        raise ValueError(f"an image of {width}x{height} pixels")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return max(factor, int(h_bar)), max(factor, int(w_bar))


def plan(width: int, height: int, max_tokens: int = 0, limits: dict | None = None) -> tuple[int, int]:
    """Return (resized_h, resized_w) for a width x height picture."""
    lim = limits or processor_limits(None)
    p = int(lim["patch_size"])
    m = int(lim["merge_size"])
    align = p * m
    min_px = int(lim.get("min_pixels") or MIN_PIXELS)
    max_px = min(MAX_PIXELS, int(lim.get("max_pixels") or MAX_PIXELS))
    cap = max(1, max_px // (align * align))
    if max_tokens > 0:
        min_toks = max(1, (min_px + align * align - 1) // (align * align))
        eff_toks = min(cap, max(min_toks, max_tokens))
        max_px = eff_toks * align * align
    rh, rw = smart_resize(height, width, factor=align, min_pixels=min_px, max_pixels=max_px)
    while rh * rw > max_px:
        if rh >= rw and rh > align:
            rh -= align
        elif rw > align:
            rw -= align
        else:
            break
    return rh, rw


def image_rows(width: int, height: int, max_tokens: int = 0, limits: dict | None = None) -> int:
    """Merged token count for a width x height picture: (resized_h / align) * (resized_w / align)."""
    lim = limits or processor_limits(None)
    align = int(lim["patch_size"]) * int(lim["merge_size"])
    rh, rw = plan(width, height, max_tokens, lim)
    return (rh // align) * (rw // align)


def max_rows(max_tokens: int = 0, limits: dict | None = None) -> int:
    """Upper bound on merged tokens for a picture of unknown size."""
    lim = limits or processor_limits(None)
    align = int(lim["patch_size"]) * int(lim["merge_size"])
    min_px = int(lim.get("min_pixels") or MIN_PIXELS)
    max_px = min(MAX_PIXELS, int(lim.get("max_pixels") or MAX_PIXELS))
    cap = max(1, max_px // (align * align))
    if max_tokens > 0:
        min_toks = max(1, (min_px + align * align - 1) // (align * align))
        return min(cap, max(min_toks, max_tokens))
    return cap


def to_rgb_image(data: bytes):
    """Decode image bytes upright (EXIF), compositing alpha over white, as PIL RGB Image."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            image = image.convert("RGBA")
            bg = Image.new("RGB", image.size, (255, 255, 255))
            bg.paste(image, mask=image.split()[-1])
            return bg
        return image.convert("RGB")


def patches_of(data: bytes, limits: dict | None = None, max_tokens: int = 0):
    """Preprocess image bytes into (patches [gh * gw, 1536] float32, gh, gw) matching BailingMM2ImageProcessor."""
    import numpy as np
    from PIL import Image
    lim = limits or processor_limits(None)
    p = int(lim["patch_size"])
    t = int(lim["temporal_patch_size"])
    m = int(lim["merge_size"])
    img = to_rgb_image(data)
    w, h = img.size
    rh, rw = plan(w, h, max_tokens, lim)
    if (rh, rw) != (h, w):
        img = img.resize((rw, rh), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    scale = np.float32(lim.get("rescale_factor", 1.0 / 255.0))
    mean = np.asarray(lim["image_mean"], dtype=np.float32)
    std = np.asarray(lim["image_std"], dtype=np.float32)
    arr = (arr * scale - mean) / std
    # HWC -> CHW, duplicate across temporal_patch_size = 2
    chw = np.transpose(arr, (2, 0, 1))
    frames = np.repeat(chw[None, :, :, :], t, axis=0)   # (t, 3, rh, rw)
    gh, gw = rh // p, rw // p
    # Match image_processing_bailingmm2.py: (grid_t=1, t, c, gh//m, m, p, gw//m, m, p) -> permute(0,3,6,4,7,2,1,5,8)
    grid = frames.reshape(1, t, 3, gh // m, m, p, gw // m, m, p)
    grid = np.transpose(grid, (0, 3, 6, 4, 7, 2, 1, 5, 8))
    flat = np.ascontiguousarray(grid.reshape(gh * gw, 3 * t * p * p), dtype=np.float32)
    return flat, gh, gw


def write_patches(path: str | Path, patches, gh: int, gw: int) -> None:
    """Write SVL1 patches atomically: int32 {SVL_MAGIC, gh, gw, 1536} + gh * gw * 1536 float32."""
    import numpy as np
    arr = np.ascontiguousarray(patches, dtype="<f4")
    patch_in = 3 * TEMPORAL * PATCH * PATCH
    if arr.shape != (gh * gw, patch_in):
        raise ValueError(f"unexpected patches shape {arr.shape} for {gh}x{gw}")
    dst = Path(path)
    part = dst.with_suffix(dst.suffix + ".part")
    try:
        with open(part, "wb") as f:
            f.write(struct.pack("<4i", SVL_MAGIC, int(gh), int(gw), patch_in))
            f.write(arr.tobytes())
        part.replace(dst)
    except Exception:
        part.unlink(missing_ok=True)
        raise
