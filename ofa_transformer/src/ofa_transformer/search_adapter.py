"""Supernet accuracy oracle for the evolutionary search (phase 5 adapter; needs torch).

``build_accuracy_fn`` binds a supernet checkpoint to the prepared data (same hashes / subjects / normaliser as at
training time, see :mod:`provenance`) and scores sub-architectures on the ``search_val`` split (or the select ``val``
split). It can never score ``train`` or ``test``: the split name is whitelisted and the test npz is never opened
(its hash is only compared through ``data_manifest.json``).

The supernet has no batch norm (pre-LN blocks), so no normalisation re-calibration is needed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import data, provenance, train
from .checkpoint import load_checkpoint
from .elastic import ArchConfig, SearchSpace
from .metrics import per_subject_accuracy
from .search import AccuracyFn, Budget, FrontierResult, save_results, search_frontier
from .supernet import ElasticSupernet

ALLOWED_SPLITS = ("search_val", "val")


def build_accuracy_fn(checkpoint: str | Path, data_dir: str | Path, split: str = "search_val", *,
                      device: str = "cpu", batch_size: int = 512) -> AccuracyFn:
    """Return ``arch -> {'accuracy', 'per_subject'}`` for a supernet checkpoint on ``split``.

    Raises :class:`provenance.DataMismatchError` when the data on disk is not the data the checkpoint was trained on
    (npz hashes, subject lists, normaliser statistics) and ``ValueError`` for any split other than
    ``search_val`` / ``val``. ``per_subject`` is a list ordered by subject id.
    """
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split must be one of {ALLOWED_SPLITS} (never train or test), got {split!r}")
    ck = load_checkpoint(checkpoint, kinds=("supernet",))
    d = Path(data_dir)
    # hashes of train/val/split are recomputed from disk; other splits (test) come from the manifest, unopened
    wanted = tuple(dict.fromkeys(("train", "val", split)))
    provenance.check_identity(ck.get("data_identity"), provenance.training_identity(d, wanted))
    if split not in ck["data_identity"]["subjects"]:
        raise provenance.DataMismatchError(f"the checkpoint's data has no '{split}' split (set "
                                           "split.search_val_subjects > 0 in prepare-data and retrain)")
    ds = data.load_npz(data.split_file(d, split))
    space = SearchSpace(**ck["space"])
    dev = train.pick_device(device)
    net = ElasticSupernet(space).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()

    def accuracy_fn(arch: ArchConfig) -> dict[str, Any]:
        pred = train.predict(net, ds, arch, dev, batch_size)
        ps = per_subject_accuracy(ds.y, pred, ds.subject)
        return {"accuracy": float((pred == ds.y).mean()), "per_subject": [ps[k] for k in sorted(ps)]}

    accuracy_fn.space = space  # type: ignore[attr-defined]
    accuracy_fn.n_windows = len(ds)  # type: ignore[attr-defined]
    return accuracy_fn


def run_search(cfg: dict[str, Any]) -> FrontierResult:
    """Config-driven frontier search (``configs/search.yaml``); writes the results to ``out_dir``."""
    from .latency import LatencyPredictor

    accuracy_fn = build_accuracy_fn(cfg["checkpoint"], cfg["data_dir"], cfg.get("split", "search_val"),
                                    device=cfg.get("device", "cpu"))
    space = accuracy_fn.space  # type: ignore[attr-defined]
    pp = cfg.get("predictor")
    predictor = LatencyPredictor.load(pp) if pp and Path(pp).is_file() else None
    s = cfg.get("search", {})
    budgets = [Budget(**b) for b in cfg.get("budgets") or []] or None
    fr = search_frontier(
        space, budgets, accuracy_fn, predictor, quantiles=cfg.get("latency_quantiles"), seed=int(cfg.get("seed", 0)),
        population_size=int(s.get("population_size", 100)), generations=int(s.get("generations", 30)),
        parent_ratio=float(s.get("parent_ratio", 0.25)), mutation_prob=float(s.get("mutation_prob", 0.1)),
        top_k=int(s.get("top_k", 5)), baselines=bool(s.get("baselines", True)))
    save_results(fr, cfg.get("out_dir", "runs/ofa_search"))
    return fr
