"""Run-directory, history, RNG-state and resume helpers for the training loops."""
from __future__ import annotations

import copy
import csv
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from . import provenance
from .checkpoint import dumps
from .supernet import ElasticSupernet


def run_dir(cfg: dict[str, Any], kind: str) -> Path:
    rid = cfg["run"]["id"] or f"{kind}-{datetime.now():%Y%m%d-%H%M%S}"
    d = Path(cfg["run"]["out_dir"]) / str(rid)
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_history(run: Path, rows: list[dict[str, Any]]) -> None:
    """history.csv (dict-valued columns, e.g. per-subject accuracy, are JSON strings) and history.json."""
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(run / "history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                        for k, v in r.items()})
    (run / "history.json").write_text(dumps(rows), encoding="utf-8")


def py_state(rng: random.Random) -> list:
    v, internal, gauss = rng.getstate()
    return [v, list(internal), gauss]


def set_py_state(rng: random.Random, st: list) -> None:
    rng.setstate((st[0], tuple(st[1]), st[2]))



def make_teacher(net: ElasticSupernet) -> ElasticSupernet:
    teacher = copy.deepcopy(net).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def loader_state(loader: DataLoader) -> torch.Tensor:
    return loader.generator.get_state()



def check_resume(rs: dict[str, Any], cfg: dict[str, Any], ident: dict[str, Any]) -> None:
    done = int(rs["stage"]) + 1
    old, new = rs["config"], cfg
    if rs["data_identity"]["npz_sha256"]["train"] != ident["npz_sha256"]["train"] or \
            rs["data_identity"]["npz_sha256"]["val"] != ident["npz_sha256"]["val"]:
        raise provenance.DataMismatchError("cannot resume: the data differs from the checkpoint's data")
    keys = ("seed", "batch_size", "weight_decay", "grad_clip", "sandwich", "kd", "augment", "reorder")
    for k in keys:
        if old[k] != new[k]:
            raise ValueError(f"cannot resume: config key '{k}' changed ({old[k]!r} -> {new[k]!r})")
    if [dict(s) for s in old["stages"][:done]] != [dict(s) for s in new["stages"][:done]]:
        raise ValueError("cannot resume: the already completed stages differ from the checkpoint's config")
