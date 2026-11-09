"""Demo logic: latency budget -> candidate selection from the committed results/ofa files (no UI, no accuracy)."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")  # ofa_transformer.latency imports checkpoint -> torch
pytest.importorskip("sklearn")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ofa_transformer" / "demo"))
import ofa_demo  # noqa: E402


def _c(i, params, ms):
    return {"id": i, "tags": [], "arch": {}, "params": params, "predicted_ms": ms}


def test_select_picks_most_params_within_budget():
    cs = [_c("a", 100, 0.4), _c("b", 300, 0.9), _c("c", 200, 0.8), _c("d", 900, 2.0)]
    assert ofa_demo.select(cs, 1.0)["best"]["id"] == "b"
    assert ofa_demo.select(cs, 0.85)["best"]["id"] == "c"
    assert ofa_demo.select(cs, 0.9)["best"]["id"] == "b"           # boundary is inclusive
    assert ofa_demo.select(cs, 5.0)["best"]["id"] == "d"
    assert [c["id"] for c in ofa_demo.select(cs, 0.85)["feasible"]] == ["c", "a"]


def test_select_infeasible_and_bad_budget():
    cs = [_c("a", 100, 0.4), _c("b", 300, 0.9)]
    r = ofa_demo.select(cs, 0.1)
    assert r["status"] == "infeasible" and r["fastest"]["id"] == "a"
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ofa_demo.select(cs, bad)


def test_committed_results_load_and_are_monotone_in_budget():
    res = ofa_demo.load_resources()
    cs = res["candidates"]
    assert len(cs) == 10 and res["n_table_archs"] == 150
    assert all(c["params"] > 0 and c["predicted_ms"] > 0 for c in cs)
    assert not any("accuracy" in k for c in cs for k in c)         # accuracy is never exposed
    lo, hi = res["table_range_ms"]
    assert (lo, hi) == (pytest.approx(0.330, abs=1e-3), pytest.approx(2.573, abs=1e-3))
    prev = 0
    for budget in (0.3, 0.5, 0.8, 1.2, 2.0, 3.0):
        r = ofa_demo.select(cs, budget)
        if r["status"] == "ok":
            assert r["best"]["predicted_ms"] <= budget
            assert r["best"]["params"] >= prev                      # larger budget never gives fewer params
            prev = r["best"]["params"]
    json.dumps(cs)                                                  # JSON-serialisable for the HTTP API


def test_find_onnx_metadata_only_when_missing(tmp_path):
    rec = {"id": "c00", "table_id": 3}
    assert ofa_demo.find_onnx(rec, [tmp_path]) is None
    (tmp_path / "arch_0003.onnx").write_bytes(b"x")
    assert ofa_demo.find_onnx(rec, [tmp_path]).name == "arch_0003.onnx"
