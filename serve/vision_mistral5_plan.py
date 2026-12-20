"""serve/vision_mistral5_plan.py - Mistral 5 (Pixtral) image plan and patcher without torch.

Follows mistralai/mistral-common's ImageEncoder (image.py, Apache-2.0) and
mistral/Mistral5-NemoChonk-Preview's VisionTransformer (pixtral.py, Apache-2.0; see THIRD_PARTY_NOTICES.md).

Images are composited onto white if non-RGB, sized so they fit within max_image_size (1540) and round up to multiples of
patch_size * spatial_merge_size (14 * 2 = 28), resized as mistral-common's transform_image resizes them (OpenCV bicubic
on float32 pixels: OpenCV is required, as mistral-common requires it), CLIP-normalized with DATASET_MEAN/STD as its
normalize() does (in float64), and packed into SV51 patch records [gh, gw, 588] float32 (gh = height_tokens * 2,
gw = width_tokens * 2).
"""
from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

PATCH = 14
MERGE = 2
ALIGN = PATCH * MERGE                    # 28
MAX_SIZE = 1540                          # 55 x 55 merged tokens = 3,025 tokens = 110 x 110 raw patches
MAX_TOKENS = (MAX_SIZE // ALIGN) ** 2    # 3,025
PATCH_IN = 3 * PATCH * PATCH             # 588
SV5_MAGIC = 0x31355653                   # "SV51": int32 {magic, gh, gw, 588}, then gh * gw * 588 f32
DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)


def processor_limits(path: str | Path | None) -> dict:
    """Read Mistral 5 params.json or tekken.json image limits, falling back to NemoChonk defaults."""
    out = {
        "patch_size": PATCH,
        "spatial_merge_size": MERGE,
        "max_image_size": MAX_SIZE,
    }
    if not path or not str(path).endswith(".json"):
        return out
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(cfg, dict):
        return out
    ve = cfg.get("vision_encoder") or cfg.get("image") or {}
    if isinstance(ve, dict):
        if "patch_size" in ve:
            out["patch_size"] = int(ve["patch_size"])
        elif "image_patch_size" in ve:
            out["patch_size"] = int(ve["image_patch_size"])
        if "spatial_merge_size" in ve:
            out["spatial_merge_size"] = int(ve["spatial_merge_size"])
        if "max_image_size" in ve:
            out["max_image_size"] = int(ve["max_image_size"])
        elif "image_size" in ve:
            out["max_image_size"] = int(ve["image_size"])
    return out


def convert_to_rgb(image: Image.Image) -> Image.Image:
    """Composite transparent images over white and return RGB (mistral_common image._convert_to_rgb)."""
    if image.mode == "RGB":
        return image
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    bg = Image.new("RGBA", image.size, "WHITE")
    bg.paste(image, (0, 0), image)
    return bg.convert("RGB")


def plan_grid(width: int, height: int, max_tokens: int = 0, limits: dict | None = None) -> tuple[int, int]:
    """Return (width_tokens, height_tokens) in merged tokens, matching mistral_common ImageEncoder._image_to_num_tokens."""
    if width < 1 or height < 1:
        raise ValueError(f"an image of {width}x{height} pixels")
    lim = limits or processor_limits(None)
    p = int(lim["patch_size"])
    m = int(lim["spatial_merge_size"])
    max_sz = int(lim["max_image_size"])
    align = p * m
    ratio = max(height / float(max_sz), width / float(max_sz))
    if ratio > 1.0:
        wi = max(round(width / ratio), 1)
        hi = max(round(height / ratio), 1)
    else:
        wi, hi = int(width), int(height)
    wt = (wi - 1) // align + 1
    ht = (hi - 1) // align + 1
    cap = min(MAX_TOKENS, (max_sz // align) ** 2)
    if max_tokens > 0:
        cap = min(cap, int(max_tokens))
    if wt * ht > cap:
        scale = math.sqrt(cap / float(wt * ht))
        wt = max(1, int(math.floor(wt * scale)))
        ht = max(1, int(math.floor(ht * scale)))
        while wt * ht > cap:
            if wt >= ht and wt > 1:
                wt -= 1
            elif ht > 1:
                ht -= 1
            else:
                break
    return int(wt), int(ht)


def image_rows(width: int, height: int, max_tokens: int = 0, limits: dict | None = None) -> int:
    """Total prompt tokens an image consumes: (width_tokens + 1) * height_tokens (includes [IMG_BREAK]/[IMG_END])."""
    wt, ht = plan_grid(width, height, max_tokens=max_tokens, limits=limits)
    return (wt + 1) * ht


def max_rows(max_tokens: int = 0, limits: dict | None = None) -> int:
    """Upper bound on prompt tokens for an image of unknown size."""
    lim = limits or processor_limits(None)
    align = int(lim["patch_size"]) * int(lim["spatial_merge_size"])
    side = int(lim["max_image_size"]) // align
    cap = side * side
    if max_tokens > 0:
        cap = min(cap, int(max_tokens))
    return cap + side


OPENCV_NEEDED = ("Mistral 5's pictures need OpenCV, which mistral-common resizes them with "
                 "(python -m pip install opencv-python-headless)")


def require_cv2():
    """The cv2 module, or a ValueError that says how to install it: no other resampler gives mistral-common's pixels."""
    try:
        import cv2
    except ImportError:
        raise ValueError(OPENCV_NEEDED) from None
    return cv2


def patches_of(raw_bytes: bytes, limits: dict | None = None, max_tokens: int = 0) -> tuple[np.ndarray, int, int]:
    """Return (patches [gh*gw, 588] float32, gh, gw) matching Pixtral VisionTransformer.forward_packed: the pixels of
    mistral-common's transform_image, rounded to float32 once, at the end."""
    cv2 = require_cv2()
    lim = limits or processor_limits(None)
    p = int(lim["patch_size"])
    m = int(lim["spatial_merge_size"])
    img = convert_to_rgb(Image.open(io.BytesIO(raw_bytes)))
    wt, ht = plan_grid(img.size[0], img.size[1], max_tokens=max_tokens, limits=lim)
    gh, gw = ht * m, wt * m
    # transform_image: the float32 pixels resized by cv2 (INTER_CUBIC); normalize(): / 255.0 (float32), then the mean and
    # std tuples (float64), as written there
    arr = cv2.resize(np.array(img, dtype=np.float32), (gw * p, gh * p), interpolation=cv2.INTER_CUBIC)
    arr = arr / 255.0
    arr = (arr - DATASET_MEAN) / DATASET_STD
    chw = arr.transpose(2, 0, 1)  # (3, gh*p, gw*p)
    patches = chw.reshape(3, gh, p, gw, p).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 3 * p * p)
    return np.ascontiguousarray(patches, dtype=np.float32), gh, gw


def write_patches(path: str | Path, patches: np.ndarray, gh: int, gw: int) -> None:
    arr = np.ascontiguousarray(patches, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (gh * gw, PATCH_IN):
        raise ValueError(f"bad Pixtral patches shape {arr.shape} for {gh}x{gw}")
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", SV5_MAGIC, gh, gw, PATCH_IN))
        f.write(arr.tobytes())
