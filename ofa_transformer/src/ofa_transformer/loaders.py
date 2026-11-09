"""Train / val / search_val data loading and the seeded training DataLoader. Never opens the test split."""
from __future__ import annotations

import functools
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import data, provenance


class _Tensors(Dataset):
    def __init__(self, ds: data.WindowDataset):
        self.X, self.y = torch.from_numpy(ds.X), torch.from_numpy(ds.y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def _seed_worker(seed: int, worker_id: int) -> None:
    s = seed + worker_id
    np.random.seed(s)
    random.seed(s)
    torch.manual_seed(s)


def _worker_init(seed: int) -> Callable[[int], None]:
    return functools.partial(_seed_worker, seed)   # picklable (Windows workers are spawned)


def make_train_loader(ds: data.WindowDataset, cfg: dict[str, Any]) -> DataLoader:
    seed, nw = int(cfg["seed"]), int(cfg["num_workers"])
    return DataLoader(_Tensors(ds), batch_size=int(cfg["batch_size"]), shuffle=True, drop_last=True,
                      num_workers=nw, generator=torch.Generator().manual_seed(seed + 2),
                      worker_init_fn=_worker_init(seed + 100) if nw else None, persistent_workers=nw > 0)


def load_data(cfg: dict[str, Any]) -> tuple[data.WindowDataset, data.WindowDataset, dict[str, Any]]:
    """Train + (select) val windows and the data identity. Asserts the subject sets are disjoint. Never opens test."""
    d = Path(cfg["data"]["dir"])
    ident = provenance.training_identity(d, ("train", "val"))
    train_ds, val_ds = data.load_npz(d / "windows_train.npz"), data.load_npz(d / "windows_val.npz")
    for name, ds in (("train", train_ds), ("val", val_ds)):
        if ds.subject is None:
            raise provenance.DataMismatchError(f"windows_{name}.npz has no subject array")
    if set(np.unique(train_ds.subject).tolist()) & set(np.unique(val_ds.subject).tolist()):
        raise provenance.DataMismatchError("train and val subject sets are not disjoint")
    return train_ds, val_ds, ident


def load_search_val(cfg: dict[str, Any]) -> data.WindowDataset:
    """The optional ``search_val`` split (for the architecture search; never for checkpoint selection)."""
    p = Path(cfg["data"]["dir"]) / "windows_search_val.npz"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found: set split.search_val_subjects > 0 in the data config and re-run "
                                "prepare-data")
    return data.load_npz(p)


def class_support(ds: data.WindowDataset, n_classes: int) -> list[int]:
    return data.class_counts(ds, n_classes)
