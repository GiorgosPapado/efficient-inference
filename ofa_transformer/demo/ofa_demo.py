"""Budget -> architecture selection for the demo, from the committed evidence in results/ofa/.

No accuracy is read or shown: search accuracies are winner's-curse inflated (see README caveats). The candidate
ranking used here is a capacity proxy (parameter count) among candidates whose PREDICTED latency fits the budget.
Needs the `ofa` extra (the predictor lives in ofa_transformer.latency); onnxruntime is imported lazily.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from ofa_transformer.elastic import ArchConfig
from ofa_transformer.latency import LatencyPredictor

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "ofa"

CAVEATS = (
    "Single seed (seed 0) and sanity level; no multi-seed or multi-split study has been run.",
    "Latency is an ONNX Runtime CPU proxy measured on one laptop (i5-11400H, batch 1, per-arch noise up to 39%), "
    "not a measurement on the real target. Predicted latency is a ridge model (5-fold CV MAPE 3.9% over the 150 "
    "measured archs).",
    "Search accuracies are winner's-curse inflated and are deliberately not shown or reported as results.",
    "One seed only: the test split was scored once (see results/ofa/test/), with no confidence interval.",
    "Candidates are ordered by parameter count (a capacity proxy), not by accuracy.",
)


def _key(arch: dict) -> tuple:
    a = ArchConfig.from_dict(arch)
    return (a.depth, a.d_model, a.heads, a.ffn)


def load_resources(results_dir: Path | str = RESULTS) -> dict[str, Any]:
    """Read predictor.json, latency_table.csv and candidates.json; attach predicted ms, params and (if the arch
    is in the 150-arch table) the measured ms to every candidate."""
    rd = Path(results_dir)
    predictor = LatencyPredictor.load(rd / "latency" / "predictor.json")
    space = predictor.space
    measured: dict[tuple, dict] = {}
    with open(rd / "latency" / "latency_table.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            arch = {"depth": int(row["depth"]), "d_model": int(row["d_model"]),
                    "heads": [int(v) for v in row["heads"].split()], "ffn": [int(v) for v in row["ffn"].split()]}
            measured[_key(arch)] = {"table_id": int(row["id"]), "measured_ms": float(row["latency_ms"]),
                                    "noise_rel": float(row["noise_rel"])}
    cands = []
    for c in json.loads((rd / "report" / "candidates.json").read_text(encoding="utf-8")):
        arch = ArchConfig.from_dict(c["arch"])
        rec = {"id": c["id"], "tags": c["tags"], "arch": arch.to_dict(), "params": space.count_parameters(arch),
               "predicted_ms": predictor.predict(arch)}
        rec.update(measured.get(_key(c["arch"]), {"table_id": None, "measured_ms": None, "noise_rel": None}))
        cands.append(rec)
    return {"candidates": cands, "n_table_archs": len(measured), "space": space, "predictor": predictor,
            "table_range_ms": (min(m["measured_ms"] for m in measured.values()),
                               max(m["measured_ms"] for m in measured.values()))}


def select(candidates: list[dict], budget_ms: float) -> dict[str, Any]:
    """Pick the candidate with the most parameters whose predicted latency is <= budget_ms (ties: lower latency).

    Returns {"status": "ok", "best": rec, "feasible": [...]} or {"status": "infeasible", "fastest": rec}."""
    if not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("budget_ms must be a positive finite number")
    feasible = sorted((c for c in candidates if c["predicted_ms"] <= budget_ms),
                      key=lambda c: (-c["params"], c["predicted_ms"], c["id"]))
    if feasible:
        return {"status": "ok", "budget_ms": budget_ms, "best": feasible[0], "feasible": feasible}
    return {"status": "infeasible", "budget_ms": budget_ms,
            "fastest": min(candidates, key=lambda c: (c["predicted_ms"], c["id"]))}


def find_onnx(rec: dict, onnx_dirs: list[Path]) -> Path | None:
    """<dir>/<candidate id>.onnx, or <dir>/arch_<table id>.onnx when the arch is in the latency table."""
    names = [f"{rec['id']}.onnx"]
    if rec.get("table_id") is not None:
        names.append(f"arch_{rec['table_id']:04d}.onnx")
    for d in onnx_dirs:
        for n in names:
            if (Path(d) / n).is_file():
                return Path(d) / n
    return None


def run_onnx(path: Path, space, calls: int = 20) -> dict[str, Any]:
    """Run the subnet on a fixed synthetic input. This only shows the file loads and runs; it is not a benchmark."""
    import time

    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(1, space.input_len, space.in_channels)).astype(np.float32)
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: x})[0]
    times = []
    for _ in range(calls):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    return {"output_shape": list(out.shape), "finite": bool(np.isfinite(out).all()),
            "local_median_ms": times[len(times) // 2],
            "note": "synthetic input; timing is this machine, a single quick check, not the committed measurement"}
