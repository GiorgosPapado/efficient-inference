"""Phase 4: analytic MACs, arch sampling, size budget, latency table builder, predictor (synthetic ground truth)."""
import json

import numpy as np
import pytest

from ofa_transformer import cli, latency
from ofa_transformer.elastic import ArchConfig, SearchSpace

TINY = dict(max_layers=3, max_heads=2, head_dim=4, max_ffn=16, max_d_model=16, depth_choices=(1, 2, 3),
            heads_choices=(1, 2), ffn_choices=(8, 16), d_model_choices=(8, 16), input_len=32, in_channels=4,
            num_classes=3, stem_kernel=4, stem_stride=2, stem_padding=1, dropout=0.0)


def test_mac_counter_hand_cases():
    sp = SearchSpace(**TINY)                      # tokens T = (32 + 2 - 4) // 2 + 1 = 16
    assert sp.n_tokens == 16
    a = ArchConfig(1, 8, (1,), (8,))
    stem = 16 * 8 * 4 * 4                         # T * d * C_in * k
    qkv = 3 * 16 * 8 * 4                          # 3 * T * d * (heads * head_dim)
    attn = 2 * 16 * 16 * 4                        # QK^T and attn @ V
    out = 16 * 4 * 8
    ffn = 2 * 16 * 8 * 8
    head = 8 * 3
    assert (stem, qkv, attn, out, ffn, head) == (2048, 1536, 2048, 512, 2048, 24)
    assert latency.count_macs(sp, a) == 2048 + 1536 + 2048 + 512 + 2048 + 24
    # two heads: inner doubles, so qkv, attention and out double
    b = ArchConfig(1, 8, (2,), (8,))
    assert latency.count_macs(sp, b) - latency.count_macs(sp, a) == qkv + attn + out
    # a second identical layer adds exactly one layer's cost
    c = ArchConfig(2, 8, (1, 1), (8,) * 2)
    assert latency.count_macs(sp, c) - latency.count_macs(sp, a) == qkv + attn + out + ffn


def test_mac_counter_default_space_monotone():
    sp = SearchSpace()
    assert latency.count_macs(sp, sp.min_arch()) < latency.count_macs(sp, sp.max_arch())


def test_sample_archs_stratified_unique_seeded():
    sp = SearchSpace()
    a = latency.sample_archs(sp, 60, seed=3)
    assert a == latency.sample_archs(sp, 60, seed=3)
    assert a != latency.sample_archs(sp, 60, seed=4)
    assert len(a) == len(set(a)) == 60
    assert sp.min_arch() in a and sp.max_arch() in a
    assert {x.depth for x in a} == set(sp.depth_choices) and {x.d_model for x in a} == set(sp.d_model_choices)
    assert all(sp.is_valid(x) for x in a)
    tiny = SearchSpace(**TINY)
    assert 0 < len(latency.sample_archs(tiny, 10_000, seed=0)) <= 10_000


def test_size_budget():
    sp = SearchSpace()
    mn, mx = sp.min_arch(), sp.max_arch()
    assert latency.size_of(sp, mx) == sp.count_parameters(mx)
    assert latency.size_of(sp, mn, "onnx_bytes") == 4 * sp.count_parameters(mn)
    assert latency.size_of(sp, mn, "onnx_bytes", (4.0, 1000.0)) == 4 * sp.count_parameters(mn) + 1000
    assert latency.within_size_budget(sp, mn, sp.count_parameters(mn)) is True
    assert latency.within_size_budget(sp, mx, sp.count_parameters(mn)) is False
    with pytest.raises(ValueError):
        latency.size_of(sp, mn, "bogus")


# ------------------------------------------------------------------------------------------------ predictor

def _synthetic_table(sp, n=120, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, a in enumerate(latency.sample_archs(sp, n, seed)):
        macs = latency.count_macs(sp, a)
        ms = (0.05 + 4e-7 * macs + 0.02 * a.depth) * (1 + noise * rng.standard_normal())
        rows.append({"id": i, "arch": a.to_dict(), "params": sp.count_parameters(a), "macs": macs,
                     "onnx_bytes": 4 * sp.count_parameters(a) + 5000, "latency_ms": ms, "noise_rel": 0.01})
    return {"meta": {}, "rows": rows}


def test_predictor_recovers_synthetic_function(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    sp = SearchSpace()
    table = _synthetic_table(sp)
    pred, rep = latency.fit_predictor(table, sp, {"kfold": 5}, seed=0)
    r = rep["metrics"]["ridge"]
    assert r["spearman"] > 0.9 and r["mape"] < 0.1
    assert set(rep["metrics"]) == {"ridge", "params_only", "macs_only", "gradient_boosting"}
    assert rep["kfold"] == 5 and rep["n"] == 120
    assert rep["onnx_bytes_fit"][0] == pytest.approx(4.0, rel=1e-3)
    # predict(arch) after a JSON round trip gives identical numbers
    pred.save(tmp_path / "p.json")
    loaded = latency.LatencyPredictor.load(tmp_path / "p.json")
    archs = [ArchConfig.from_dict(r["arch"]) for r in table["rows"][:10]]
    assert np.allclose(pred.predict_many(archs), loaded.predict_many(archs))
    assert pred.predict(sp.min_arch()) < pred.predict(sp.max_arch())
    md = latency.report_markdown(rep)
    assert "Spearman" in md and "params_only" in md


def test_predictor_beats_params_baseline_when_latency_is_not_params():
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    sp = SearchSpace()
    table = _synthetic_table(sp, noise=0.02)
    # latency dominated by attention (depth and heads), unrelated to FFN-heavy parameter counts
    for r in table["rows"]:
        a = ArchConfig.from_dict(r["arch"])
        r["latency_ms"] = 0.1 + 0.05 * a.depth * (sum(a.heads) / a.depth)
    _, rep = latency.fit_predictor(table, sp, {"kfold": 4, "gradient_boosting": False}, seed=1)
    assert "gradient_boosting" not in rep["metrics"]
    assert rep["metrics"]["ridge"]["mae_ms"] < rep["metrics"]["params_only"]["mae_ms"]


def test_regression_metrics():
    pytest.importorskip("scipy")
    m = latency.regression_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 5.0])
    assert m["mae_ms"] == pytest.approx(0.25) and m["spearman"] == pytest.approx(1.0)
    assert m["within_10pct"] == pytest.approx(0.75) and m["mape"] == pytest.approx(0.0625)


# ------------------------------------------------------------------------------------------- table builder

def test_build_table_tiny_and_cli_fit(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    sp = SearchSpace(**TINY)
    cfg = {"seed": 0, "n_archs": 5, "out_dir": str(tmp_path / "out"), "cache_dir": str(tmp_path / "onnx"),
           "measure": {"warmup": 1, "repeats": 2, "rounds": 3, "intra_op_threads": 1, "inter_op_threads": 1,
                       "cuda": True},
           "predictor": {"kfold": 2, "gradient_boosting": False}}
    t = latency.build_table(cfg, sp)
    assert len(t["rows"]) == 5
    must = {"id", "arch", "depth", "d_model", "params", "macs", "flops", "onnx_bytes", "latency_ms", "p95_ms",
            "noise_rel", "round_medians_ms", "cuda_latency_ms"}
    for r in t["rows"]:
        assert must <= set(r)
        assert r["latency_ms"] > 0 and r["p95_ms"] >= r["latency_ms"] * 0.5 and r["noise_rel"] >= 0
        assert len(r["round_medians_ms"]) == 3
        assert r["params"] == sp.count_parameters(ArchConfig.from_dict(r["arch"]))
        assert r["flops"] == 2 * r["macs"] and r["onnx_bytes"] > 4 * r["params"] * 0.5
    meta = t["meta"]
    orders = meta["round_orders"]
    assert len(orders) == 3 and all(sorted(o) == list(range(5)) for o in orders)
    assert len({tuple(o) for o in orders}) > 1, "arch order must be reshuffled between rounds"
    hw = meta["hardware"]
    assert "CPUExecutionProvider" in hw["session_providers"] and hw["onnxruntime"] and hw["cpu_model"]
    assert hw["hardware"] and hw["intra_op_threads"] == 1 and hw["inter_op_threads"] == 1
    # CUDA is a secondary column: either measured, or skipped gracefully with a note and null values
    if not meta["cuda"]["measured"]:
        assert "not available" in meta["cuda"]["note"] and all(r["cuda_latency_ms"] is None for r in t["rows"])
    assert (tmp_path / "out" / "latency_table.csv").read_text().splitlines()[0].startswith("id,depth")
    assert json.loads((tmp_path / "out" / "latency_table.json").read_text())["rows"][0]["id"] == 0
    assert len(list((tmp_path / "onnx").glob("*.onnx"))) == 5
    # CUDA absence is graceful even when requested
    from ort_common import providers as pv
    assert pv.select_providers([latency.CUDA], available=["CPUExecutionProvider"]) == ["CPUExecutionProvider"]

    # fit through the CLI on the produced table
    (tmp_path / "cfg.yaml").write_text(json.dumps({"seed": 0, "search_space": TINY, "out_dir": str(tmp_path / "out"),
                                                    "predictor": cfg["predictor"]}), encoding="utf-8")
    assert cli.main(["fit-latency-predictor", "--config", str(tmp_path / "cfg.yaml")]) == 0
    assert (tmp_path / "out" / "predictor.json").exists()
    assert (tmp_path / "out" / "latency_predictor_report.md").exists()
    assert "ridge" in capsys.readouterr().out
