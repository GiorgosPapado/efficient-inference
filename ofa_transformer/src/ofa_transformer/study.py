"""Multi-seed x multi-subject-split study driver: one report with mean/std and bootstrap CIs.

A *cell* is one (split seed, model seed) pair. Split seeds change which subjects land in train / select_val / test
(prepare the data once per split seed, see :func:`prepare_split_dirs`); model seeds change init, sampling and
augmentation. For every cell a supernet (and optionally standalone baselines of fixed archs) is trained on the cell's
data. All numbers are on the select_val split (the split that picks the checkpoint) and are therefore optimistic: the
report says so (winner's curse). Test windows are never read here.

Statistics over cells: mean, sample std (ddof=1) and a percentile bootstrap CI of the MEAN (resampling cells with
replacement; a CI from fewer than ~5 cells is only indicative, the report states n). The per-split-seed means are
given too, because cells that share a split are not independent of each other.
"""
from __future__ import annotations

import copy
import itertools
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .checkpoint import dumps

MIN_CELLS_FOR_CI = 5


def summarise(values: list[float], n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict[str, Any]:
    """mean, sample std (None for n=1) and percentile bootstrap CI of the mean (None for n=1 or n_boot=0)."""
    v = np.asarray(values, float)
    out: dict[str, Any] = {"n": int(len(v)), "values": [float(x) for x in v], "mean": float(v.mean()),
                           "std": float(v.std(ddof=1)) if len(v) > 1 else None, "ci": None, "level": level}
    if len(v) > 1 and n_boot > 0:
        rng = np.random.default_rng(seed)
        means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
        out["ci"] = [float(np.percentile(means, (1 - level) / 2 * 100)),
                     float(np.percentile(means, (1 + level) / 2 * 100))]
    return out


def prepare_split_dirs(data_cfg: dict[str, Any], split_seeds: list[int], root: str | Path) -> dict[int, str]:
    """Run prepare-data once per split seed into ``<root>/split<k>``; returns split seed -> directory."""
    from .cli import prepare_data

    dirs = {}
    for k in split_seeds:
        c = copy.deepcopy(data_cfg)
        c.setdefault("split", {})["seed"] = int(k)
        c.setdefault("output", {})["out_dir"] = str(Path(root) / f"split{k}")
        prepare_data(c)
        dirs[int(k)] = c["output"]["out_dir"]
    return dirs


def _metric_keys(best: dict[str, Any]) -> list[str]:
    return [k for k in best if k.startswith(("val_acc", "val_f1")) and not k.startswith("val_subj")]


def run_study(cfg: dict[str, Any], seeds: list[int], split_dirs: dict[int, str],
              standalone_archs: list[str] | None = None,
              variant: str = "compute_matched", n_boot: int = 2000) -> dict[str, Any]:
    """Train every (split seed, seed) cell and write ``<out_dir>/<id>-study/{study.json,study_report.md}``.

    ``standalone_archs`` (arch specs) get one standalone run per cell with ``variant`` (default: compute-matched).
    ``cfg`` is a train config; its ``data.dir`` is replaced per split seed.

    ``variant="with_kd"`` is rejected up front when standalone archs are requested (the study has no teacher; use
    ce_only or compute_matched). For ``compute_matched`` a non-zero ``standalone.epochs`` would silently override
    the FLOP/pass matching, so it is cleared per cell; the effective match mode and epochs go in the report."""
    from . import train

    if not seeds or not split_dirs:
        raise ValueError("need at least one seed and one split seed")
    if variant == "with_kd" and standalone_archs:
        raise ValueError("variant 'with_kd' needs a teacher checkpoint, which the study does not take; "
                         "use 'ce_only' or 'compute_matched'")
    cfg = train.resolve_config(cfg)
    base = cfg["run"]["id"] or f"study-{datetime.now():%Y%m%d-%H%M%S}"
    cells: list[dict[str, Any]] = []
    for ss, s in itertools.product(sorted(split_dirs), seeds):
        c = copy.deepcopy(cfg)
        c["seed"], c["data"]["dir"], c["run"]["id"] = int(s), str(split_dirs[ss]), f"{base}-split{ss}-seed{s}"
        sup = train.train_supernet(c)
        cell: dict[str, Any] = {"split_seed": int(ss), "seed": int(s), "supernet_run": sup["run_dir"],
                                "supernet": {k: sup["best"][k] for k in _metric_keys(sup["best"])},
                                "supernet_ci": sup["best_val_ci"], "standalone": {}}
        for spec in standalone_archs or []:
            sc = copy.deepcopy(c)
            sc["run"]["id"] = f"{base}-split{ss}-seed{s}-sa-{spec.replace(':', '')}"
            if variant == "compute_matched":
                sc["standalone"]["epochs"] = None       # a fixed epoch count would override the matching
            m = train.train_standalone(sc, spec, variant)
            cell["standalone"][spec] = {"run": m["run_dir"], "val_acc": m["best"]["val_acc"],
                                        "val_f1": m["best"]["val_f1"], "epochs": m["epochs"], "passes": m["passes"],
                                        "match": m["passes"].get("match")}
        cells.append(cell)

    def agg(getter) -> dict[str, Any]:
        vals = [getter(c) for c in cells]
        out = summarise(vals, n_boot, int(cfg["seed"]))
        out["per_split_mean"] = {str(ss): float(np.mean([getter(c) for c in cells if c["split_seed"] == ss]))
                                 for ss in sorted(split_dirs)}
        return out

    summary: dict[str, Any] = {"supernet": {k: agg(lambda c, k=k: c["supernet"][k]) for k in cells[0]["supernet"]},
                               "standalone": {}}
    for spec in standalone_archs or []:
        summary["standalone"][spec] = {k: agg(lambda c, k=k, spec=spec: c["standalone"][spec][k])
                                       for k in ("val_acc", "val_f1")}
    res = {"seeds": [int(s) for s in seeds], "split_seeds": sorted(int(k) for k in split_dirs),
           "n_cells": len(cells), "standalone_variant": variant if standalone_archs else None, "std_ddof": 1,
           "ci": f"percentile bootstrap of the mean over cells, {n_boot} resamples", "cells": cells,
           "summary": summary, "evaluated_split": "select_val", "test_split_used": False,
           "split_usage": train.SPLIT_USAGE, "caveat": train.WINNERS_CURSE}
    out = Path(cfg["run"]["out_dir"]) / f"{base}-study"
    out.mkdir(parents=True, exist_ok=True)
    (out / "study.json").write_text(dumps(res), encoding="utf-8")
    (out / "study_report.md").write_text(study_markdown(res), encoding="utf-8")
    res["dir"] = str(out)
    return res


def _fmt(s: dict[str, Any]) -> str:
    std = "n/a" if s["std"] is None else f"{s['std']:.4f}"
    ci = "n/a" if s["ci"] is None else f"[{s['ci'][0]:.4f}, {s['ci'][1]:.4f}]"
    return f"{s['mean']:.4f} | {std} | {ci}"


def study_markdown(res: dict[str, Any]) -> str:
    n = res["n_cells"]
    lines = ["# Multi-seed / multi-split study (select_val numbers)", "",
             f"{n} cells = {len(res['split_seeds'])} split seed(s) {res['split_seeds']} x {len(res['seeds'])} model "
             f"seed(s) {res['seeds']}. std = sample std (ddof=1); CI = {res['ci']}.", ""]
    if n < MIN_CELLS_FOR_CI:
        lines += [f"WARNING: only {n} cells (< {MIN_CELLS_FOR_CI}); the CIs are only indicative.", ""]
    lines += ["| model | metric | mean | std | 95% CI of mean |", "|---|---|---|---|---|"]
    for k, s in res["summary"]["supernet"].items():
        lines.append(f"| supernet | {k} | {_fmt(s)} |")
    for spec, ms in res["summary"]["standalone"].items():
        for k, s in ms.items():
            lines.append(f"| standalone {spec} ({res['standalone_variant']}) | {k} | {_fmt(s)} |")
    for spec in res["summary"]["standalone"]:
        eff = [c["standalone"][spec] for c in res["cells"]]
        lines.append(f"\nstandalone {spec}: variant {res['standalone_variant']}, match "
                     f"{eff[0].get('match') or 'n/a'}, epochs per cell {sorted({e['epochs'] for e in eff})}, "
                     f"passes per cell {sorted({e['passes']['standalone_passes'] for e in eff})}")
    lines += ["", "Per split-seed means (cells sharing a split are not independent):", ""]
    for k, s in res["summary"]["supernet"].items():
        if k.startswith("val_acc"):
            lines.append(f"- supernet {k}: " + ", ".join(f"split {a}: {v:.4f}" for a, v in s["per_split_mean"].items()))
    lines += ["", "These numbers are on the select_val split, which picked each checkpoint: they are "
              "optimistic and NOT test results. The test split was not read.", "",
              res["split_usage"], "", res["caveat"], ""]
    return "\n".join(lines)


def add_parser(sub) -> None:
    p = sub.add_parser("study", help="multi-seed x multi-split-seed supernet (+ standalone) study with one report")
    p.add_argument("--config", default="ofa_transformer/configs/train.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--split-seeds", type=int, nargs="+", required=True)
    p.add_argument("--data-root", required=True, help="directory holding prepared data as split<k>/ per split seed")
    p.add_argument("--archs", nargs="*", default=[], help="standalone baseline arch specs trained in every cell")
    p.add_argument("--variant", default="compute_matched", choices=["ce_only", "compute_matched"])


def run(args, cfg: dict[str, Any]) -> int:
    dirs = {k: str(Path(args.data_root) / f"split{k}") for k in args.split_seeds}
    res = run_study(cfg, args.seeds, dirs, args.archs, args.variant)
    print(f"study report: {res['dir']}/study_report.md ({res['n_cells']} cells)")
    return 0


__all__ = ["add_parser", "prepare_split_dirs", "run", "run_study", "study_markdown", "summarise"]
