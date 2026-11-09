"""YOLO-format dataset loading, validation and split reporting (numpy + pillow only; no torch)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SPLITS = ("train", "valid", "test")
DATA_DIR_ENV = "THERMAL_DATA_DIR"
SUBSETS = {"full": "thermal_recognition", "short": "thermal_recognition_short"}


def resolve_data_dir(cfg_value: str | None = None, subset: str | None = None) -> Path:
    """Dataset root: env ``THERMAL_DATA_DIR`` wins over the config key ``data_dir``.

    ``subset`` ('short' or 'full') appends the matching folder name only when the resolved directory does
    not itself contain a ``train`` folder, so a direct path to either dataset also works.
    """
    raw = os.environ.get(DATA_DIR_ENV) or cfg_value
    if not raw:
        raise ValueError(f"dataset location not set: export {DATA_DIR_ENV} or set data_dir in the config")
    root = Path(raw).expanduser()
    if subset and not (root / "train").is_dir():
        root = root / SUBSETS.get(subset, subset)
    return root


@dataclass
class Sample:
    image: Path
    label: Path | None
    boxes: np.ndarray  # (n, 4) xyxy normalised to [0, 1]
    classes: np.ndarray  # (n,) int


def parse_label_file(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Parse a YOLO label file (``cls cx cy w h`` normalised). Returns xyxy boxes, classes and problems."""
    problems: list[str] = []
    boxes, classes = [], []
    if not path.exists():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64), problems
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append(f"{path.name}:{ln}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            problems.append(f"{path.name}:{ln}: non-numeric field")
            continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            problems.append(f"{path.name}:{ln}: box outside [0,1]")
            continue
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        classes.append(cls)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(classes, np.int64), problems


def list_split(root: Path, split: str, limit: int | None = None) -> list[Sample]:
    """Samples of one split sorted by file name; ``limit`` takes an evenly spaced deterministic slice."""
    img_dir, lbl_dir = root / split / "images", root / split / "labels"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"missing image directory {img_dir}")
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if limit is not None and 0 < limit < len(paths):
        step = len(paths) / limit
        paths = [paths[int(i * step)] for i in range(limit)]
    out = []
    for img in paths:
        lbl = lbl_dir / (img.stem + ".txt")
        boxes, classes, _ = parse_label_file(lbl)
        out.append(Sample(img, lbl if lbl.exists() else None, boxes, classes))
    return out


def load_image(path: Path, size: int | None = None) -> np.ndarray:
    """Load an RGB image as uint8 HWC, optionally resized to ``size`` x ``size`` (boxes stay normalised)."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if size is not None and im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im)


def to_input(img_hwc: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float32 NCHW in [0, 1] (the models normalise internally)."""
    return (img_hwc.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


@dataclass
class SplitReport:
    split: str
    images: int = 0
    labels: int = 0
    missing_labels: int = 0
    orphan_labels: int = 0
    empty_images: int = 0
    boxes: int = 0
    bad_classes: int = 0
    problems: list[str] = field(default_factory=list)

    def ok(self) -> bool:
        return not (self.missing_labels or self.orphan_labels or self.bad_classes or self.problems)


def validate_split(root: Path, split: str, num_classes: int = 1) -> SplitReport:
    rep = SplitReport(split)
    img_dir, lbl_dir = root / split / "images", root / split / "labels"
    if not img_dir.is_dir():
        rep.problems.append(f"missing {img_dir}")
        return rep
    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    labels = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else {}
    rep.images, rep.labels = len(images), len(labels)
    rep.missing_labels = len(images.keys() - labels.keys())
    rep.orphan_labels = len(labels.keys() - images.keys())
    for stem in images.keys() & labels.keys():
        boxes, classes, probs = parse_label_file(labels[stem])
        rep.problems.extend(probs[:3])
        rep.boxes += len(boxes)
        rep.empty_images += int(len(boxes) == 0)
        rep.bad_classes += int(((classes < 0) | (classes >= num_classes)).sum())
    rep.problems = rep.problems[:20]
    return rep


def validate_dataset(root: Path, num_classes: int = 1, expected: dict[str, int] | None = None) -> dict:
    """Validate all splits; ``expected`` maps split -> image count (a mismatch is reported, not raised)."""
    splits = {s: validate_split(root, s, num_classes) for s in SPLITS}
    count_errors = [
        f"{s}: expected {n} images, found {splits[s].images}"
        for s, n in (expected or {}).items()
        if s in splits and splits[s].images != n
    ]
    return {
        "root": str(root),
        "splits": {s: r.__dict__ for s, r in splits.items()},
        "count_errors": count_errors,
        "ok": all(r.ok() for r in splits.values()) and not count_errors,
    }


def format_report(report: dict) -> str:
    from ort_common.report import markdown_table

    rows = [{"split": s, **{k: v for k, v in r.items() if k != "problems"}} for s, r in report["splits"].items()]
    cols = ["split", "images", "labels", "boxes", "empty_images", "missing_labels", "orphan_labels", "bad_classes"]
    lines = [markdown_table(rows, cols)]
    lines += [f"- {e}" for e in report["count_errors"]]
    for s, r in report["splits"].items():
        lines += [f"- {s}: {p}" for p in r["problems"][:5]]
    lines.append(f"\nOK: {report['ok']}")
    return "\n".join(lines)
