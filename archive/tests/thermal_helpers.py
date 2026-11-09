"""Synthetic YOLO-format dataset for the thermal_detection tests (not collected by pytest)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

COUNTS = {"train": 5, "valid": 3, "test": 4}


def make_yolo_dataset(root: Path, counts: dict[str, int] | None = None, size: int = 64) -> Path:
    """Write images with one bright 'person' rectangle each (last image of every split has no person)."""
    rng = np.random.default_rng(0)
    for split, n in (counts or COUNTS).items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(n):
            img = rng.integers(0, 40, (size, size, 3), dtype=np.uint8)
            lines = []
            if i < n - 1:
                x0, y0 = 10 + i, 12
                img[y0 : y0 + 30, x0 : x0 + 16] = 230
                cx, cy, w, h = (x0 + 8) / size, (y0 + 15) / size, 16 / size, 30 / size
                lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            Image.fromarray(img).save(root / split / "images" / f"{split}_{i}.jpg")
            (root / split / "labels" / f"{split}_{i}.txt").write_text("\n".join(lines), encoding="utf-8")
    return root
