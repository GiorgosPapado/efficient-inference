"""End-to-end smoke test of the real pipeline on tiny synthetic data (CPU, no downloads, well under 2 minutes).

prepare-data -> train-supernet (1 epoch) -> export a sub-network to ONNX and run it -> build-latency-table
-> fit-latency-predictor -> search. Goes through the public CLI wherever there is a command for the step.
Run alone with ``make smoke``. Skips only (locally) when the optional ML stack is missing (CI's `ofa` job installs it).
"""
import importlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest


def _need(name):
    """importorskip locally; with FAIL_ON_SKIP=1 (CI's ofa job) a missing extra is a failure, not a skip."""
    if os.environ.get("FAIL_ON_SKIP"):
        return importlib.import_module(name)
    return pytest.importorskip(name)


for _m in ("torch", "yaml", "onnx", "sklearn", "scipy"):
    _need(_m)
ort = _need("onnxruntime")

import yaml  # noqa: E402

from ofa_helpers import SPACE, STAGES  # noqa: E402
from ofa_transformer import checkpoint, cli, export  # noqa: E402
from ofa_transformer.elastic import SearchSpace  # noqa: E402
from ofa_transformer.latency import LatencyPredictor  # noqa: E402
from test_ofa_training_extras import _prep  # noqa: E402


def _write(path: Path, cfg: dict) -> str:
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def test_pipeline_end_to_end(tmp_path):
    # 1. synthetic windows split into train / val / test / search_val
    _prep(tmp_path, 2)
    windows = tmp_path / "windows"
    assert (windows / "windows_search_val.npz").is_file()

    # 2. train the supernet for one epoch through the CLI
    runs = tmp_path / "runs"
    train_cfg = {"seed": 1, "device": "cpu", "batch_size": 32, "data": {"dir": str(windows)},
                 "search_space": dict(SPACE), "run": {"out_dir": str(runs), "id": "smoke"},
                 "stages": [dict(STAGES[0])], "test": {"ledger": str(tmp_path / "ledger.jsonl")}}
    assert cli.main(["train-supernet", "--config", _write(tmp_path / "train.yaml", train_cfg)]) == 0
    ckpt = runs / "smoke" / "supernet_best.pt"
    metrics = json.loads((runs / "smoke" / "metrics.json").read_text())
    assert ckpt.is_file() and math.isfinite(metrics["best"]["val_acc_max"])
    assert not (tmp_path / "ledger.jsonl").exists(), "training must not touch the test ledger"

    # 3. export one sub-network to ONNX and check ORT reproduces the torch logits
    import torch

    from ofa_transformer.supernet import ElasticSupernet
    space = SearchSpace(**SPACE)
    net = ElasticSupernet(space)
    net.load_state_dict(checkpoint.load_checkpoint(ckpt, ("supernet",))["model"])
    net.eval()
    arch = space.min_arch()
    sub = export.extract_subnet(net, arch).eval()
    onnx_path = export.export_onnx(sub, tmp_path / "sub.onnx", space)
    x = np.random.default_rng(0).normal(size=(1, space.input_len, space.in_channels)).astype(np.float32)
    got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    with torch.no_grad():
        want = sub(torch.from_numpy(x)).numpy()
    assert got.shape == (1, space.num_classes) and np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-4)

    # 4. latency table (few archs, minimal repeats) on the trained checkpoint
    lat_out = tmp_path / "latency"
    lat_cfg = {"seed": 0, "search_space": dict(SPACE), "checkpoint": str(ckpt), "n_archs": 12,
               "out_dir": str(lat_out), "cache_dir": str(tmp_path / "onnx"), "keep_onnx": True,
               "measure": {"warmup": 1, "repeats": 3, "rounds": 2, "intra_op_threads": 1, "inter_op_threads": 1,
                           "cuda": False},
               "predictor": {"kfold": 3, "gradient_boosting": False}}
    lat_path = _write(tmp_path / "latency.yaml", lat_cfg)
    assert cli.main(["build-latency-table", "--config", lat_path]) == 0
    table = json.loads((lat_out / "latency_table.json").read_text())
    assert len(table["rows"]) == 12
    assert all(math.isfinite(r["latency_ms"]) and r["latency_ms"] > 0 for r in table["rows"])
    assert (lat_out / "latency_table.csv").is_file()
    assert len(list((tmp_path / "onnx").glob("*.onnx"))) == 12

    # 5. latency predictor
    assert cli.main(["fit-latency-predictor", "--config", lat_path]) == 0
    pred_path = lat_out / "predictor.json"
    assert pred_path.is_file() and (lat_out / "latency_predictor_report.md").is_file()
    pred = LatencyPredictor.load(pred_path)
    lat_min, lat_max = pred.predict(space.min_arch()), pred.predict(space.max_arch())
    assert math.isfinite(lat_min) and math.isfinite(lat_max) and lat_min > 0 and lat_max > 0

    # 6. tiny evolutionary search under a predicted-latency budget
    budget_ms = (lat_min + lat_max) / 2
    out = tmp_path / "search"
    search_cfg = {"seed": 0, "checkpoint": str(ckpt), "data_dir": str(windows), "split": "search_val",
                  "predictor": str(pred_path), "out_dir": str(out), "batch_size": 64,
                  "search": {"population_size": 6, "generations": 2, "top_k": 2, "baselines": True},
                  "budgets": [{"max_latency_ms": float(budget_ms)}]}
    assert cli.main(["search", "--config", _write(tmp_path / "search.yaml", search_cfg)]) == 0
    res = json.loads((out / "search_result.json").read_text())
    assert (out / "frontier.md").is_file()
    top = res["evolution"][0]["top_k"]
    assert top, "search returned no candidates"
    for rec in top:
        assert math.isfinite(rec["search_val_accuracy"]) and 0.0 <= rec["search_val_accuracy"] <= 1.0
        assert "accuracy" not in rec
    assert res["provenance"]["split"] == "search_val"
    assert not (tmp_path / "ledger.jsonl").exists(), "search must never open the test ledger"
