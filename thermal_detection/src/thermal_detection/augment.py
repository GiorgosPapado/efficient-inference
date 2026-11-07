"""Small numpy augmentations for training (horizontal flip + brightness/contrast); torch-free and seeded."""
from __future__ import annotations

import numpy as np


def hflip(img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flip HWC image and normalised xyxy boxes horizontally."""
    out = boxes.copy()
    if len(out):
        out[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]
    return img[:, ::-1].copy(), out


def jitter(img: np.ndarray, rng: np.random.Generator, brightness: float, contrast: float) -> np.ndarray:
    """Random brightness/contrast on a uint8 image (factors drawn from 1 +/- amount)."""
    b = 1.0 + rng.uniform(-brightness, brightness)
    c = 1.0 + rng.uniform(-contrast, contrast)
    x = img.astype(np.float32)
    x = (x - x.mean()) * c + x.mean()
    return np.clip(x * b, 0, 255).astype(np.uint8)


def augment(img: np.ndarray, boxes: np.ndarray, rng: np.random.Generator, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < cfg.get("hflip", 0.0):
        img, boxes = hflip(img, boxes)
    if cfg.get("brightness", 0.0) or cfg.get("contrast", 0.0):
        img = jitter(img, rng, cfg.get("brightness", 0.0), cfg.get("contrast", 0.0))
    return img, boxes
