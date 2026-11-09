"""Regenerate the README figures from raw run outputs (needs numpy + matplotlib only).

    python scripts/make_figures.py [--runs runs]   (falls back to results/ofa when runs/ is absent) [--out docs/figures]

Predicted-vs-measured latency is not plotted: out-of-fold predictions are not stored in the run, and the package
predictor needs torch to import. Figure (a) therefore shows measured latency vs parameter count, annotated with the
5-fold CV metrics read from latency_predictor_report.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

COMMITTED = Path(__file__).resolve().parent.parent / "results" / "ofa"

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _train_dir(runs: Path) -> Path:
    """Raw run dir if present, else the committed copy under results/ofa."""
    raw = runs / "ofa_train_gpu" / "gpu-main"
    return raw if raw.is_dir() else COMMITTED / "train"


def _latency_dir(runs: Path) -> Path:
    raw = runs / "ofa_latency_v2"
    return raw if raw.is_dir() else COMMITTED / "latency"


def _best_epoch(runs: Path) -> int:
    p = _train_dir(runs) / "metrics.json"
    try:
        return int(json.loads(p.read_text(encoding="utf-8"))["best"]["epoch"])
    except (OSError, KeyError, ValueError) as e:
        raise SystemExit(f"cannot read best epoch from {p}: {e!r}")


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _report_metrics(path: Path) -> tuple[str, str] | None:
    m = re.search(r"^\| ridge \| [^|]+\| ([\d.]+%) \| ([\d.]+) \|", path.read_text(encoding="utf-8"), re.M)
    return (m.group(1), m.group(2)) if m else None


def latency_figure(runs: Path, out: Path) -> Path:
    d = _latency_dir(runs)
    rows = _read_csv(d / "latency_table.csv")
    params = [float(r["params"]) for r in rows]
    lat = [float(r["latency_ms"]) for r in rows]
    metrics = _report_metrics(d / "latency_predictor_report.md")
    fig, ax = plt.subplots(figsize=(6, 4.2), facecolor="white")
    ax.scatter(params, lat, s=14, alpha=0.7, color="#1f77b4")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parameters (count)")
    ax.set_ylabel("Measured latency (ms, ONNX Runtime CPU)")
    ax.set_title(f"Measured latency vs size, {len(rows)} sub-networks")
    ax.grid(alpha=0.3)
    if metrics:
        ax.text(0.03, 0.97, f"Ridge predictor, 5-fold CV:\nMAPE {metrics[0]}, Spearman {metrics[1]}\n"
                "(predictions not plotted)", transform=ax.transAxes, va="top", fontsize=8,
                bbox={"boxstyle": "round", "fc": "white", "ec": "0.6"})
    fig.tight_layout()
    path = out / "latency_predictor.png"
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def accuracy_figure(runs: Path, out: Path) -> Path:
    rows = _read_csv(_train_dir(runs) / "history.csv")
    best_epoch = _best_epoch(runs)
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 4.2), facecolor="white")
    for col, label, color in (("val_acc_max", "max subnet", "#1f77b4"), ("val_acc_mean", "mean subnet", "#2ca02c"),
                              ("val_acc_min", "min subnet", "#d62728")):
        if col in rows[0]:
            ax.plot(ep, [float(r[col]) for r in rows], label=label, color=color, lw=1.3)
    ax.axvline(best_epoch, color="0.3", ls="--", lw=1, label=f"best epoch {best_epoch} (by mean subnet)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (fraction, 5 val subjects)")
    ax.set_title("Supernet validation accuracy per epoch (single seed)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = out / "supernet_val_accuracy.png"
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in (latency_figure(a.runs, a.out), accuracy_figure(a.runs, a.out)):
        print(p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
