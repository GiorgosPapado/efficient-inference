"""Prediction, scoring and validation summaries (accuracy / macro-F1 / per-subject / bootstrap CIs)."""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import nn

from . import data
from .elastic import ArchConfig, SearchSpace
from .metrics import bootstrap_subject_ci, classification_metrics, per_subject_accuracy
from .supernet import ElasticSupernet


@torch.no_grad()
def predict(model: nn.Module, ds: data.WindowDataset, arch: ArchConfig | None, device: torch.device,
            batch_size: int = 512) -> np.ndarray:
    was = model.training
    model.eval()
    out = []
    X = torch.from_numpy(ds.X)
    for i in range(0, len(X), batch_size):
        xb = X[i:i + batch_size].to(device)
        logits = model(xb, arch) if arch is not None else model(xb)
        out.append(logits.argmax(-1).cpu())
    model.train(was)
    return torch.cat(out).numpy()


def score(model: nn.Module, ds: data.WindowDataset, arch: ArchConfig | None, device: torch.device,
          n_classes: int, batch_size: int = 512) -> dict[str, Any]:
    return classification_metrics(ds.y, predict(model, ds, arch, device, batch_size), n_classes)


def fixed_eval_archs(space: SearchSpace, n: int, seed: int) -> list[ArchConfig]:
    return [space.random_arch(random.Random(seed * 1000 + i)) for i in range(n)]


def val_predictions(net: ElasticSupernet, val: data.WindowDataset, archs: list[ArchConfig], device: torch.device,
                    bs: int) -> dict[str, Any]:
    sp = net.space
    return {"max": predict(net, val, sp.max_arch(), device, bs), "min": predict(net, val, sp.min_arch(), device, bs),
            "random": [predict(net, val, a, device, bs) for a in archs]}


def summarise_val(val: data.WindowDataset, preds: dict[str, Any], n_classes: int) -> dict[str, Any]:
    """Row of validation numbers: accuracy / macro-F1 of the max, min and mean-of-random archs, plus per-subject
    accuracy (dict subject -> accuracy; the mean entry averages the random archs per subject)."""
    mx = classification_metrics(val.y, preds["max"], n_classes)
    mn = classification_metrics(val.y, preds["min"], n_classes)
    rnd = [classification_metrics(val.y, p, n_classes) for p in preds["random"]]
    row = {"val_acc_max": mx["accuracy"], "val_f1_max": mx["macro_f1"],
           "val_acc_min": mn["accuracy"], "val_f1_min": mn["macro_f1"],
           "val_acc_mean": float(np.mean([r["accuracy"] for r in rnd])) if rnd else float("nan"),
           "val_f1_mean": float(np.mean([r["macro_f1"] for r in rnd])) if rnd else float("nan")}
    sm = per_subject_accuracy(val.y, preds["max"], val.subject)
    row["val_subj_acc_max"] = sm
    row["val_subj_acc_min"] = per_subject_accuracy(val.y, preds["min"], val.subject)
    per = [per_subject_accuracy(val.y, p, val.subject) for p in preds["random"]]
    row["val_subj_acc_mean"] = {s: float(np.mean([d[s] for d in per])) for s in sm} if per else {}
    return row


def validate_supernet(net: ElasticSupernet, val: data.WindowDataset, archs: list[ArchConfig],
                      device: torch.device, bs: int) -> dict[str, Any]:
    return summarise_val(val, val_predictions(net, val, archs, device, bs), net.space.num_classes)


def val_confidence_intervals(preds: dict[str, Any], val: data.WindowDataset, n_classes: int, n_boot: int,
                             seed: int) -> dict[str, Any]:
    """Subject-level bootstrap CIs of the max / min / mean-of-random numbers (empty when disabled)."""
    if n_boot <= 0 or val.subject is None:
        return {}
    out = {"max": bootstrap_subject_ci(val.y, preds["max"], val.subject, n_classes, n_boot, seed),
           "min": bootstrap_subject_ci(val.y, preds["min"], val.subject, n_classes, n_boot, seed)}
    if preds["random"]:
        out["mean_random"] = bootstrap_subject_ci(val.y, np.stack(preds["random"]), val.subject, n_classes,
                                                  n_boot, seed)
    return out
