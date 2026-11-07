"""Classification metrics with scikit-learn semantics (numpy only) and subject-level bootstrap intervals."""
from __future__ import annotations

from typing import Any

import numpy as np


def classification_metrics(y: np.ndarray, pred: np.ndarray, n_classes: int) -> dict[str, Any]:
    """Accuracy, per-class precision/recall/F1/support and macro-F1.

    Labels are fixed to ``range(n_classes)`` (like ``labels=`` in scikit-learn): macro-F1 is the mean over ALL classes,
    a class with no true and no predicted samples counts as F1 = 0 (``zero_division=0``), so an absent class lowers the
    score exactly as in ``f1_score(average="macro", labels=..., zero_division=0)``. Recall of a class without true
    samples is undefined and reported as ``None`` (JSON ``null``); likewise precision without predictions.
    """
    y, pred = np.asarray(y), np.asarray(pred)
    recalls, precisions, f1s, support = [], [], [], []
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        support.append(tp + fn)
        recalls.append(tp / (tp + fn) if tp + fn else None)
        precisions.append(tp / (tp + fp) if tp + fp else None)
        f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return {"accuracy": float((pred == y).mean()) if len(y) else float("nan"), "macro_f1": float(np.mean(f1s)),
            "per_class_recall": recalls, "per_class_precision": precisions, "per_class_f1": f1s,
            "per_class_support": support, "n": int(len(y))}


def per_subject_accuracy(y: np.ndarray, pred: np.ndarray, subject: np.ndarray | None) -> dict[int, float]:
    if subject is None:
        return {}
    return {int(s): float((pred[subject == s] == y[subject == s]).mean()) for s in np.unique(subject)}


def bootstrap_subject_ci(y: np.ndarray, pred: np.ndarray, subject: np.ndarray, n_classes: int, n_boot: int = 1000,
                         seed: int = 0, level: float = 0.95) -> dict[str, Any]:
    """Percentile bootstrap over SUBJECTS (windows of one subject are not independent): resample subjects with
    replacement, pool their windows, recompute accuracy and macro-F1.

    ``pred`` is (N,) or (n_archs, N); with several archs the metrics are averaged over them inside every resample
    (the same subject resample for all archs), which gives an interval for the "mean subnet" number.
    Returns point estimates and [lo, hi] intervals.
    """
    P = np.atleast_2d(np.asarray(pred))
    subs = np.unique(subject)
    idx_by = [np.flatnonzero(subject == s) for s in subs]
    rng = np.random.default_rng(seed)

    def stat(idx: np.ndarray) -> tuple[float, float]:
        ms = [classification_metrics(y[idx], p[idx], n_classes) for p in P]
        return float(np.mean([m["accuracy"] for m in ms])), float(np.mean([m["macro_f1"] for m in ms]))

    accs, f1s = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(subs), len(subs))
        a, f = stat(np.concatenate([idx_by[i] for i in pick]))
        accs.append(a)
        f1s.append(f)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    acc, f1 = stat(np.arange(len(y)))
    return {"n_subjects": int(len(subs)), "n_boot": n_boot, "level": level, "accuracy": acc,
            "accuracy_ci": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))], "macro_f1": f1,
            "macro_f1_ci": [float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))]}
