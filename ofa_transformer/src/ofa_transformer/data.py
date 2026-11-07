"""EMG gesture data: download/cache, parsing, windowing, subject-wise splits, normalisation, generic npz interface.

Numpy only (no torch). The generic interchange format is ``<name>.npz`` with arrays ``X`` (N, T, C) float32,
``y`` (N,) int64 and optionally ``subject`` (N,) int64, plus ``<name>.meta.json`` (free-form, see :func:`save_npz`).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import urllib.request
import warnings
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

UCI_URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"
UCI_ZIP_NAME = "emg_data_for_gestures.zip"
N_CHANNELS = 8
CLASS_NAMES = {0: "unmarked", 1: "rest", 2: "fist", 3: "wrist_flexion", 4: "wrist_extension",
               5: "radial_deviation", 6: "ulnar_deviation", 7: "extended_palm"}
SPLITS = ("train", "val", "test")
# Optional 4th split (config split.search_val_subjects > 0): "val" is the SELECT validation split used for checkpoint
# selection; "search_val" is a separate subject-disjoint split meant for the architecture search, so that the numbers
# of search winners are not selected and reported on the same subjects.
ALL_SPLITS = ("train", "val", "test", "search_val")
MANIFEST_NAME = "data_manifest.json"


# ----------------------------------------------------------------------------------------------- download / cache
def default_data_dir() -> Path:
    """``$EFFICIENT_INFERENCE_DATA``, else ``%LOCALAPPDATA%/efficient-inference/data``, else ``~/.cache/...``."""
    env = os.environ.get("EFFICIENT_INFERENCE_DATA")
    if env:
        return Path(env).expanduser()
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / ".cache"
    return base / "efficient-inference" / "data"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_zip(url: str, dest_dir: str | Path, expected_size: int | None = None, timeout_s: float = 60,
                 name: str = UCI_ZIP_NAME) -> dict[str, Any]:
    """Download ``url`` to ``dest_dir/name`` unless a file of the expected size is already there.

    The size is verified and the sha256 recorded in ``<name>.json`` next to the zip. Never resumes.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / name
    downloaded = False
    if not (zpath.is_file() and (expected_size is None or zpath.stat().st_size == expected_size)):
        part = zpath.with_suffix(zpath.suffix + ".part")
        with urllib.request.urlopen(url, timeout=timeout_s) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out)
        part.replace(zpath)
        downloaded = True
    size = zpath.stat().st_size
    if expected_size is not None and size != expected_size:
        raise RuntimeError(f"{zpath} has {size} bytes, expected {expected_size}; delete it and retry")
    info = {"url": url, "file": zpath.name, "size_bytes": size, "sha256": sha256_file(zpath),
            "downloaded_now": downloaded}
    zpath.with_suffix(zpath.suffix + ".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def safe_extract(zip_path: str | Path, dest_dir: str | Path) -> list[Path]:
    """Extract a zip, refusing absolute paths, drive letters, backslash tricks and ``..`` components."""
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for m in members:  # validate everything before writing anything
            name = m.filename
            parts = PurePosixPath(name.replace("\\", "/")).parts
            if (PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute() or ".." in parts
                    or PureWindowsPath(name).drive or name.startswith(("/", "\\"))):
                raise ValueError(f"Refusing unsafe path in zip: {name!r}")
            target = (dest / Path(*parts)).resolve() if parts else dest
            if target != dest and dest not in target.parents:
                raise ValueError(f"Refusing path escaping the target directory: {name!r}")
        for m in members:
            parts = PurePosixPath(m.filename.replace("\\", "/")).parts
            target = dest / Path(*parts) if parts else dest
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            out.append(target)
    return out


# ----------------------------------------------------------------------------------------------------- parsing
@dataclass
class Recording:
    subject: int
    series: int
    time_ms: np.ndarray      # (n,) float64
    x: np.ndarray            # (n, C) float32
    cls: np.ndarray          # (n,) int16
    anomalies: dict[str, int] = field(default_factory=dict)


_SERIES_RE = re.compile(r"^(\d+)_.*\.txt$", re.IGNORECASE)


def parse_recording_file(path: str | Path, subject: int, series: int, n_channels: int = N_CHANNELS) -> Recording:
    """Parse one whitespace/tab separated file: time, ``n_channels`` channels, class. A header line is skipped.

    Real UCI files: tab separated, CRLF, header ``time channel1..channel8 class``. Rows that are malformed (wrong
    column count, non-numeric, NaN) are dropped, as are rows whose timestamp does not increase strictly; all are
    counted in ``Recording.anomalies``.
    """
    ncol = n_channels + 2
    anomalies = {"header_lines": 0, "malformed_rows": 0, "nan_rows": 0, "duplicate_or_backwards_time": 0}
    rows: list[list[float]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                is_header = not rows and anomalies["header_lines"] == 0
                anomalies["header_lines" if is_header else "malformed_rows"] += 1
                continue
            if len(vals) != ncol:
                anomalies["malformed_rows"] += 1
                continue
            rows.append(vals)
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, ncol)
    finite = np.isfinite(arr).all(axis=1)
    anomalies["nan_rows"] = int((~finite).sum())
    arr = arr[finite]
    if len(arr):
        running_max = np.maximum.accumulate(arr[:, 0])
        keep = np.ones(len(arr), bool)
        keep[1:] = arr[1:, 0] > running_max[:-1]
        anomalies["duplicate_or_backwards_time"] = int((~keep).sum())
        arr = arr[keep]
    return Recording(subject, series, arr[:, 0].copy(), arr[:, 1:1 + n_channels].astype(np.float32),
                     arr[:, -1].astype(np.int16), anomalies)


def find_recordings(root: str | Path) -> list[tuple[int, int, Path]]:
    """Find ``<subject dir>/<series>_*.txt`` under ``root`` (subject dirs have numeric names; README is ignored)."""
    found = []
    for p in sorted(Path(root).rglob("*.txt")):
        m = _SERIES_RE.match(p.name)
        if m and p.parent.name.isdigit():
            found.append((int(p.parent.name), int(m.group(1)), p))
    return found


def load_recordings(root: str | Path, n_channels: int = N_CHANNELS) -> list[Recording]:
    recs = [parse_recording_file(p, s, k, n_channels) for s, k, p in find_recordings(root)]
    if not recs:
        raise FileNotFoundError(f"No '<subject>/<series>_*.txt' recordings found under {root}")
    return recs


def measure_sampling_rate(recs: Sequence[Recording], gap_ms: float = 100.0) -> dict[str, float]:
    """Sampling rate from the Time column (ms): 1000 / mean step, ignoring steps above ``gap_ms`` (dropouts)."""
    all_steps = [np.diff(r.time_ms) for r in recs if len(r.time_ms) > 1]
    steps = np.concatenate(all_steps)
    ok = steps[steps <= gap_ms]
    per_file = [1000.0 / s[s <= gap_ms].mean() for s in all_steps]
    return {"rate_hz": float(1000.0 / ok.mean()), "median_step_ms": float(np.median(ok)),
            "mean_step_ms": float(ok.mean()), "per_file_min_hz": float(min(per_file)),
            "per_file_max_hz": float(max(per_file)), "steps_above_gap": int((steps > gap_ms).sum()),
            "max_step_ms": float(steps.max())}


# --------------------------------------------------------------------------------------------------- container
@dataclass
class WindowDataset:
    """Torch-free dataset: X (N, T, C) float32, y (N,) int64, subject (N,) int64 or None."""

    X: np.ndarray
    y: np.ndarray
    subject: np.ndarray | None = None
    class_names: list[str] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.int64)
        if self.X.ndim != 3:
            raise ValueError(f"X must be (N, T, C), got shape {self.X.shape}")
        if self.y.shape != (len(self.X),):
            raise ValueError(f"y must have shape ({len(self.X)},), got {self.y.shape}")
        if self.subject is not None:
            self.subject = np.asarray(self.subject, dtype=np.int64)
            if self.subject.shape != self.y.shape:
                raise ValueError("subject must have the same shape as y")

    def __len__(self) -> int:
        return len(self.X)

    def select(self, mask: np.ndarray) -> WindowDataset:
        return WindowDataset(self.X[mask], self.y[mask], None if self.subject is None else self.subject[mask],
                             self.class_names, dict(self.meta))


def _meta_path(path: Path) -> Path:
    return path.with_name(path.stem + ".meta.json")


def save_npz(path: str | Path, ds: WindowDataset) -> tuple[Path, Path]:
    """Write ``path`` (.npz with X, y[, subject]) and ``<stem>.meta.json`` (meta + class_names + shape info)."""
    p = Path(path)
    if p.suffix != ".npz":
        p = p.with_suffix(".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {"X": ds.X, "y": ds.y}
    if ds.subject is not None:
        arrays["subject"] = ds.subject
    np.savez_compressed(p, **arrays)
    meta = dict(ds.meta)
    meta.update({"class_names": ds.class_names, "n": int(len(ds)), "window_len": int(ds.X.shape[1]),
                 "n_channels": int(ds.X.shape[2]), "has_subject": ds.subject is not None})
    mp = _meta_path(p)
    mp.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return p, mp


def load_npz(path: str | Path) -> WindowDataset:
    """Load the generic format; the meta json is optional. Arrays are loaded without pickle."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        if "X" not in z.files or "y" not in z.files:
            raise ValueError(f"{p} must contain arrays 'X' and 'y' (found {z.files})")
        X, y = z["X"], z["y"]
        subject = z["subject"] if "subject" in z.files else None
    meta: dict[str, Any] = {}
    mp = _meta_path(p)
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    names = meta.pop("class_names", None)
    return WindowDataset(X, y, subject, names, meta)


# --------------------------------------------------------------------------------------------------- windowing
def _resample_block(t: np.ndarray, x: np.ndarray, c: np.ndarray, hz: float):
    grid = t[0] + np.arange(int((t[-1] - t[0]) * hz / 1000.0) + 1) * (1000.0 / hz)
    xr = np.stack([np.interp(grid, t, x[:, j]) for j in range(x.shape[1])], axis=1).astype(np.float32)
    cr = c[np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(c) - 1)]
    return xr, cr


def window_recording(rec: Recording, window_len: int, stride: int, classes: Sequence[int], purity: float = 1.0,
                     gap_ms: float = 100.0, target_hz: float | None = None):
    """Slide windows over each gap-free block. Returns (X, raw_labels, drop_counts).

    A window gets the majority class among its samples and is kept only if that class is in ``classes`` (so never
    0) and holds at least ``purity`` of the samples; with ``purity=1.0`` any window touching class 0 or a second
    class is dropped. Windows never span a timestamp gap larger than ``gap_ms``.
    """
    drops = {"unmarked_or_unselected_majority": 0, "impure": 0}
    xs, ys = [], []
    cuts = np.flatnonzero(np.diff(rec.time_ms) > gap_ms) + 1
    for t, x, c in zip(np.split(rec.time_ms, cuts), np.split(rec.x, cuts), np.split(rec.cls, cuts), strict=True):
        if target_hz is not None and len(t) > 1:
            x, c = _resample_block(t, x, c, target_hz)
        n = len(x)
        if n < window_len:
            continue
        starts = np.arange(0, n - window_len + 1, stride)
        vals, inv = np.unique(c, return_inverse=True)
        csum = np.zeros((n + 1, len(vals)), np.int64)
        csum[1:, :] = np.cumsum(np.eye(len(vals), dtype=np.int64)[inv], axis=0)
        counts = csum[starts + window_len] - csum[starts]
        maj = counts.argmax(axis=1)
        label = vals[maj]
        frac = counts[np.arange(len(starts)), maj] / window_len
        in_cls = np.isin(label, list(classes))
        pure = frac >= purity - 1e-9
        drops["unmarked_or_unselected_majority"] += int((~in_cls).sum())
        drops["impure"] += int((in_cls & ~pure).sum())
        keep = in_cls & pure
        if keep.any():
            idx = starts[keep][:, None] + np.arange(window_len)[None, :]
            xs.append(x[idx])
            ys.append(label[keep])
    if not xs:
        return np.zeros((0, window_len, rec.x.shape[1]), np.float32), np.zeros(0, np.int64), drops
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.int64), drops


def build_windows(recs: Sequence[Recording], window_ms: float, stride_ms: float, classes: Sequence[int],
                  purity: float = 1.0, gap_ms: float = 100.0, target_hz: float | None = None,
                  rate_hz: float | None = None) -> tuple[WindowDataset, dict[str, Any]]:
    """Window every recording; labels are remapped to 0..K-1 following the order of ``classes``."""
    if rate_hz is None:
        rate_hz = measure_sampling_rate(recs, gap_ms)["rate_hz"]
    eff_hz = target_hz if target_hz is not None else rate_hz
    window_len = max(1, round(window_ms * eff_hz / 1000.0))
    stride = max(1, round(stride_ms * eff_hz / 1000.0))
    classes = list(classes)
    remap = {c: i for i, c in enumerate(classes)}
    Xs, ys, ss = [], [], []
    total_drops = {"unmarked_or_unselected_majority": 0, "impure": 0}
    for r in recs:
        X, y, d = window_recording(r, window_len, stride, classes, purity, gap_ms, target_hz)
        for k in total_drops:
            total_drops[k] += d[k]
        if len(X):
            Xs.append(X)
            ys.append(np.array([remap[int(v)] for v in y], np.int64))
            ss.append(np.full(len(X), r.subject, np.int64))
    n_ch = recs[0].x.shape[1]
    ds = WindowDataset(np.concatenate(Xs) if Xs else np.zeros((0, window_len, n_ch), np.float32),
                       np.concatenate(ys) if ys else np.zeros(0, np.int64),
                       np.concatenate(ss) if ss else np.zeros(0, np.int64),
                       [CLASS_NAMES.get(c, str(c)) for c in classes])
    info = {"window_len": window_len, "stride": stride, "effective_rate_hz": eff_hz, "dropped_windows": total_drops}
    return ds, info


# ------------------------------------------------------------------------------------------- split / normalise
def _split_counts(n: int, spec: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in ("val", "test"):
        v = spec.get(name, 0)
        if isinstance(v, bool) or v < 0:
            raise ValueError(f"split.{name} must be a non-negative number, got {v!r}")
        if isinstance(v, int):
            counts[name] = v
        else:
            counts[name] = max(1, int(np.floor(v * n + 1e-9))) if v > 0 else 0
    sv = spec.get("search_val", 0)
    if isinstance(sv, bool) or not isinstance(sv, int) or sv < 0:
        raise ValueError(f"split.search_val_subjects must be a non-negative integer count, got {sv!r}")
    if sv:
        counts["search_val"] = sv
    tr = spec.get("train")
    rest = n - counts["val"] - counts["test"] - sv
    counts["train"] = tr if isinstance(tr, int) and not isinstance(tr, bool) else rest
    if counts["train"] < 1 or sum(counts.values()) > n:
        raise ValueError(f"Cannot split {n} subjects into {counts}")
    return counts


def split_subjects(subjects: Sequence[int], spec: dict[str, Any], seed: int = 0) -> dict[str, list[int]]:
    """Seeded subject-wise split; ints in ``spec`` are counts, floats are fractions (train gets the remainder)."""
    uniq = np.array(sorted({int(s) for s in subjects}))
    counts = _split_counts(len(uniq), spec)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    out, pos = {}, 0
    for name in ALL_SPLITS:
        if name not in counts:
            continue
        out[name] = sorted(int(s) for s in uniq[perm[pos:pos + counts[name]]])
        pos += counts[name]
    names = list(out)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (set(out[a]) & set(out[b])), f"subject splits {a}/{b} overlap"
    return out


def fit_normaliser(train_X: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over all train windows and time steps (zero std -> 1)."""
    mean = train_X.mean(axis=(0, 1), dtype=np.float64)
    std = train_X.std(axis=(0, 1), dtype=np.float64)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normaliser(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def split_and_normalise(ds: WindowDataset, spec: dict[str, Any], seed: int = 0
                        ) -> tuple[dict[str, WindowDataset], dict[str, Any]]:
    """Subject-wise split of ``ds`` then train-only normalisation applied to every split."""
    if ds.subject is None:
        raise ValueError("A subject array is required for subject-wise splitting")
    groups = split_subjects(ds.subject, spec, seed)
    parts = {name: ds.select(np.isin(ds.subject, groups[name])) for name in groups}
    if len(parts["train"]) == 0:
        raise ValueError("Train split has no windows")
    mean, std = fit_normaliser(parts["train"].X)
    for name, p in parts.items():
        p.X = apply_normaliser(p.X, mean, std)
        p.meta.update({"split": name, "norm_mean": mean.tolist(), "norm_std": std.tolist(), "split_seed": seed})
    return parts, {"subjects": groups, "norm_mean": mean.tolist(), "norm_std": std.tolist()}


def class_counts(ds: WindowDataset, n_classes: int) -> list[int]:
    return np.bincount(ds.y, minlength=n_classes).tolist() if len(ds) else [0] * n_classes


# ------------------------------------------------------------------------------------- provenance / manifest
def npz_subjects(path: str | Path) -> list[int]:
    """Sorted unique subject ids stored in an npz (only the ``subject`` array is read)."""
    with np.load(Path(path), allow_pickle=False) as z:
        if "subject" not in z.files:
            raise ValueError(f"{path} has no 'subject' array; subject-wise provenance is impossible")
        return sorted(int(s) for s in np.unique(z["subject"]))


def split_file(data_dir: str | Path, split: str) -> Path:
    return Path(data_dir) / f"windows_{split}.npz"


def build_manifest(data_dir: str | Path, split_seed: int | None = None) -> dict[str, Any]:
    """sha256 + subject list of every ``windows_<split>.npz`` present, and the train normaliser stats.

    Reads ALL splits including test, so it is only called by ``prepare-data`` (or by hand on legacy data); the
    training commands read the resulting ``data_manifest.json`` instead of opening the test file.
    """
    d = Path(data_dir)
    files, subjects = {}, {}
    for name in ALL_SPLITS:
        p = split_file(d, name)
        if p.is_file():
            files[name] = sha256_file(p)
            subjects[name] = npz_subjects(p)
    if "train" not in files:
        raise FileNotFoundError(f"{d} has no windows_train.npz")
    meta = json.loads(_meta_path(split_file(d, "train")).read_text(encoding="utf-8"))
    return {"version": 1, "npz_sha256": files, "subjects": subjects, "norm_mean": meta.get("norm_mean"),
            "norm_std": meta.get("norm_std"),
            "split_seed": split_seed if split_seed is not None else meta.get("split_seed")}


def write_manifest(data_dir: str | Path, split_seed: int | None = None) -> dict[str, Any]:
    m = build_manifest(data_dir, split_seed)
    (Path(data_dir) / MANIFEST_NAME).write_text(json.dumps(m, indent=2, sort_keys=True) + chr(10),
                                                   encoding="utf-8")
    return m


# ---------------------------------------------------------------------------------------------- end to end
def _uci_dataset(dcfg: dict[str, Any], wcfg: dict[str, Any], report: dict[str, Any]) -> WindowDataset:
    data_dir = Path(dcfg["data_dir"]).expanduser() if dcfg.get("data_dir") else default_data_dir()
    info = download_zip(dcfg.get("url", UCI_URL), data_dir, dcfg.get("expected_size"), float(dcfg.get("timeout_s", 60)))
    extract_dir = data_dir / "extracted"
    if not (extract_dir.is_dir() and find_recordings(extract_dir)):
        safe_extract(data_dir / info["file"], extract_dir)
    recs = load_recordings(extract_dir)
    gap_ms = float(wcfg.get("gap_ms", 100))
    rate = measure_sampling_rate(recs, gap_ms)
    classes = list(wcfg.get("classes", [1, 2, 3, 4, 5, 6]))
    target_hz = wcfg.get("target_hz")
    ds, winfo = build_windows(recs, float(wcfg.get("window_ms", 200)), float(wcfg.get("stride_ms", 100)), classes,
                              float(wcfg.get("purity", 1.0)), gap_ms, target_hz, rate["rate_hz"])
    ds.meta.update({"source": "UCI EMG Data for Gestures (id 481), CC BY 4.0, DOI 10.24432/C5ZP5C",
                    "sampling_rate_hz": winfo["effective_rate_hz"], "window_ms": wcfg.get("window_ms", 200),
                    "stride_ms": wcfg.get("stride_ms", 100), "raw_classes": classes})
    subjects = sorted({r.subject for r in recs})
    has_class = {c: sorted({r.subject for r in recs if (r.cls == c).any()}) for c in range(8)}
    report["source"] = {"type": "uci_emg_481", "zip": info, "n_subjects": len(subjects), "n_recordings": len(recs),
                        "rows_total": int(sum(len(r.time_ms) for r in recs))}
    report["sampling"] = rate
    report["window_params"] = {"window_ms": wcfg.get("window_ms", 200), "stride_ms": wcfg.get("stride_ms", 100),
                               "purity": wcfg.get("purity", 1.0), "gap_ms": gap_ms, "target_hz": target_hz,
                               "classes": classes, **winfo}
    report["subjects_with_class"] = {CLASS_NAMES[c]: v for c, v in has_class.items()}
    counts: dict[str, int] = {}
    files: dict[str, list[str]] = {}
    for r in recs:
        for k, v in r.anomalies.items():
            if k != "header_lines" and v:
                counts[k] = counts.get(k, 0) + v
                files.setdefault(k, []).append(f"{r.subject:02d}/{r.series}")
    report["anomalies"] = {"counts": counts, "files": files,
                           "header_lines_files": sum(1 for r in recs if r.anomalies["header_lines"])}
    for c in range(1, 8):
        if c not in classes and has_class[c]:
            report["warnings"].append(f"class {c} ({CLASS_NAMES[c]}) not selected; present for only "
                                      f"{len(has_class[c])} of {len(subjects)} subjects: {has_class[c]}")
        if c in classes and len(has_class[c]) < len(subjects):
            report["warnings"].append(f"selected class {c} ({CLASS_NAMES[c]}) is missing for "
                                      f"{len(subjects) - len(has_class[c])} subjects")
    return ds


def prepare(cfg: dict[str, Any]) -> tuple[dict[str, WindowDataset], dict[str, Any]]:
    """Build split+normalised datasets and a report dict from a config (see configs/data.yaml)."""
    dcfg, wcfg, scfg = cfg.get("data", {}), cfg.get("windowing", {}), cfg.get("split", {})
    seed = int(scfg.get("seed", 0))
    spec = {k: scfg[k] for k in SPLITS if k in scfg}
    if scfg.get("search_val_subjects"):
        spec["search_val"] = scfg["search_val_subjects"]
    report: dict[str, Any] = {"window_params": {}, "warnings": []}
    if dcfg.get("source_npz"):
        ds = load_npz(dcfg["source_npz"])
        report["source"] = {"type": "npz", "path": str(dcfg["source_npz"])}
        report["window_params"] = {"from_meta": ds.meta}
    else:
        ds = _uci_dataset(dcfg, wcfg, report)
    parts, sinfo = split_and_normalise(ds, spec, seed)
    n_cls = len(ds.class_names) if ds.class_names else int(ds.y.max()) + 1
    names = ds.class_names or [str(i) for i in range(n_cls)]
    report["class_names"] = names
    report["split"] = {"seed": seed, "spec": spec, "norm_mean": sinfo["norm_mean"], "norm_std": sinfo["norm_std"]}
    report["splits"] = {}
    for name, p in parts.items():
        cc = class_counts(p, n_cls)
        report["splits"][name] = {"subjects": sinfo["subjects"][name], "n_subjects": len(sinfo["subjects"][name]),
                                  "n_windows": len(p), "windows_per_class": dict(zip(names, cc, strict=True))}
        miss = [n for n, k in zip(names, cc, strict=True) if k == 0]
        if miss:
            msg = f"split '{name}' has no windows for classes {miss}"
            report["warnings"].append(msg)
            warnings.warn(msg, stacklevel=2)
    report["shape"] = {"window_len": int(ds.X.shape[1]), "n_channels": int(ds.X.shape[2]), "total_windows": len(ds)}
    return parts, report


def report_markdown(rep: dict[str, Any]) -> str:
    names = rep["class_names"]
    src = rep["source"]
    lines = ["# Data report", ""]
    head = f"Source: `{src['type']}`"
    if "n_subjects" in src:
        head += f", {src['n_subjects']} subjects, {src['n_recordings']} recordings, {src['rows_total']} rows"
    lines.append(head)
    if "zip" in src:
        lines.append(f"Zip: {src['zip']['size_bytes']} bytes, sha256 `{src['zip']['sha256']}`")
    if "sampling" in rep:
        s = rep["sampling"]
        lines += ["", f"Measured sampling rate: **{s['rate_hz']:.1f} Hz** (mean step {s['mean_step_ms']:.4f} ms, "
                  f"median {s['median_step_ms']} ms; per-file {s['per_file_min_hz']:.1f}-"
                  f"{s['per_file_max_hz']:.1f} Hz; "
                  f"{s['steps_above_gap']} step(s) above the gap threshold, largest {s['max_step_ms']} ms)"]
    lines += ["", "Window parameters:", "", "```json", json.dumps(rep["window_params"], indent=2, default=str), "```",
              "", f"Window tensor: {rep['shape']['window_len']} steps x {rep['shape']['n_channels']} channels, "
              f"{rep['shape']['total_windows']} windows in total.", "", "## Splits (by subject)", "",
              "| split | subjects | windows | " + " | ".join(names) + " |",
              "| --- | --- | --- | " + " | ".join("---" for _ in names) + " |"]
    for name, s in rep["splits"].items():
        lines.append(f"| {name} | {s['n_subjects']} | {s['n_windows']} | "
                     + " | ".join(str(s["windows_per_class"][n]) for n in names) + " |")
    lines.append("")
    for name, s in rep["splits"].items():
        lines.append(f"- {name} subjects: {s['subjects']}")
    if "anomalies" in rep:
        a = rep["anomalies"]
        lines += ["", "## Anomalies", "", f"Files with a header line: {a['header_lines_files']}",
                  f"Counts: {a['counts'] or 'none'}", f"Files: {a['files'] or 'none'}"]
    if "subjects_with_class" in rep:
        lines += ["", "Subjects that have each raw class: "
                  + "; ".join(f"{k}: {len(v)}" for k, v in rep["subjects_with_class"].items())]
    if rep["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in rep["warnings"]]
    return "\n".join(lines) + "\n"
