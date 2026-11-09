"""Image preprocessing driven by the model's OWN ``preprocessor_config.json`` (HF image-processor format).

No default mean/std/size is invented: if the file is missing or uses an unsupported option, this raises.
(The /255-only preprocessing in the author's unused notebook is deliberately not reproduced.)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

CONFIG_NAME = "preprocessor_config.json"


def load_preprocessor_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        p = p / CONFIG_NAME
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: the model's own preprocessing config is required")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{p} must contain a JSON object")
    return cfg


def _target_size(size: Any, what: str) -> tuple[int, int] | int:
    """Return (height, width) for explicit sizes or an int for ``shortest_edge``."""
    if isinstance(size, int):
        return (size, size)
    if isinstance(size, dict):
        if "height" in size and "width" in size:
            return (int(size["height"]), int(size["width"]))
        if "shortest_edge" in size:
            return int(size["shortest_edge"])
    raise ValueError(f"unsupported {what} {size!r} in preprocessor config")


def preprocess_image(image: Any, cfg: dict[str, Any]) -> np.ndarray:
    """Convert an HxWx3 uint8 array (or PIL image) to a float32 ``(1, 3, H, W)`` array following ``cfg``."""
    from PIL import Image

    img = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
    if cfg.get("do_convert_rgb", True):
        img = img.convert("RGB")
    if cfg.get("do_resize", True):
        if "size" not in cfg:
            raise ValueError("preprocessor config has do_resize but no 'size'")
        target = _target_size(cfg["size"], "size")
        resample = int(cfg.get("resample", 2))  # PIL enum value, same convention as HF
        if isinstance(target, tuple):
            img = img.resize((target[1], target[0]), resample=resample)
        else:
            w, h = img.size
            scale = target / min(w, h)
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample=resample)
    if cfg.get("do_center_crop", False):
        crop = _target_size(cfg.get("crop_size"), "crop_size")
        if not isinstance(crop, tuple):
            crop = (crop, crop)
        w, h = img.size
        if h < crop[0] or w < crop[1]:
            raise ValueError(f"image {h}x{w} smaller than crop_size {crop}")
        top, left = (h - crop[0]) // 2, (w - crop[1]) // 2
        img = img.crop((left, top, left + crop[1], top + crop[0]))
    arr = np.asarray(img, dtype=np.float32)
    if cfg.get("do_rescale", True):
        arr = arr * np.float32(cfg.get("rescale_factor", 1 / 255))
    if cfg.get("do_normalize", True):
        if "image_mean" not in cfg or "image_std" not in cfg:
            raise ValueError("preprocessor config has do_normalize but no image_mean/image_std")
        arr = (arr - np.asarray(cfg["image_mean"], np.float32)) / np.asarray(cfg["image_std"], np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None].astype(np.float32))


def synthetic_images(n: int, seed: int, size: int = 256) -> list[np.ndarray]:
    """Seeded uint8 noise images; fine for latency and numeric agreement, meaningless as captions."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8) for _ in range(n)]


def load_images(paths: list[str | Path]) -> list[Any]:
    from PIL import Image

    return [Image.open(p).convert("RGB") for p in paths]
