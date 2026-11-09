import json
from pathlib import Path

import pytest
import yaml

from ort_common.config import apply_overrides, get_nested, is_absolute_anywhere, load_yaml, resolve_path
from ort_common.providers import select_providers, uses_gpu
from ort_common.report import markdown_table, write_results
from ort_common.stats import latency_stats, percentile, time_callable

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [ROOT / "archive/bert_qa/configs/bert_qa.yaml", ROOT / "archive/seq2seq_translation/configs/m2m100.yaml"]


def test_percentile_matches_known_values():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5.0
    assert percentile(list(range(101)), 95) == 95.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_latency_stats():
    s = latency_stats([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4 and s["median_ms"] == 2.5 and s["mean_ms"] == 2.5
    assert s["min_ms"] == 1.0 and s["max_ms"] == 4.0
    assert s["p95_ms"] == pytest.approx(3.85)


def test_time_callable_warmup_and_repeats():
    calls = []
    samples = time_callable(lambda: calls.append(1), warmup=3, repeats=5)
    assert len(calls) == 8 and len(samples) == 5 and all(x >= 0 for x in samples)
    with pytest.raises(ValueError):
        time_callable(lambda: None, warmup=0, repeats=0)


def test_overrides_and_get_nested():
    cfg = {"a": {"b": 1}, "c": [1]}
    out = apply_overrides(cfg, ["a.b=5", "a.new=[x, y]", "d.e=true"])
    assert out["a"]["b"] == 5 and out["a"]["new"] == ["x", "y"] and out["d"]["e"] is True
    assert cfg["a"]["b"] == 1  # input untouched
    assert get_nested(out, "a.b") == 5 and get_nested(out, "a.zzz", "dflt") == "dflt"
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["no_equals"])


def test_load_yaml_rejects_non_mapping(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml(p)
    p.write_text("", encoding="utf-8")
    assert load_yaml(p) == {}


def test_path_handling(tmp_path):
    assert resolve_path("models/x", tmp_path) == tmp_path / "models/x"
    abs_p = tmp_path / "abs"
    assert resolve_path(abs_p, "ignored") == abs_p
    assert is_absolute_anywhere("C:\\Users\\x") and is_absolute_anywhere("/home/x")
    assert not is_absolute_anywhere("models/x")


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_are_portable(path):
    cfg = load_yaml(path)
    assert cfg["runtime"]["providers"][-1] == "CPUExecutionProvider"
    for value in cfg["paths"].values():
        assert not is_absolute_anywhere(value), value
    text = path.read_text(encoding="utf-8")
    for needle in ("/home/", "/data1", "C:\\", "Users"):
        assert needle not in text


def test_bert_config_keys():
    cfg = load_yaml(CONFIGS[0])
    assert cfg["evaluate"]["subset_size"] is None or cfg["evaluate"]["subset_size"] > 0
    assert cfg["benchmark"]["warmup"] >= 0 and cfg["benchmark"]["repeats"] >= 1


def test_select_providers_cpu_fallback():
    avail = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_providers(["CUDAExecutionProvider"], avail) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_providers(["CUDAExecutionProvider"], ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    assert select_providers(None, ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    assert select_providers(["CPUExecutionProvider", "CUDAExecutionProvider"], avail)[-1] == "CPUExecutionProvider"
    assert uses_gpu(["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert not uses_gpu(["CPUExecutionProvider"])


def test_markdown_table_and_write_results(tmp_path):
    rows = [{"variant": "a", "median_ms": 1.23456}, {"variant": "b"}]
    table = markdown_table(rows, ["variant", "median_ms"])
    assert table.splitlines() == ["| variant | median_ms |", "| --- | --- |", "| a | 1.235 |", "| b | n/a |"]
    j, m = write_results(tmp_path / "out" / "deeper", "res", {"rows": rows}, table)
    assert json.loads(j.read_text(encoding="utf-8"))["rows"][0]["variant"] == "a"
    assert m.read_text(encoding="utf-8").startswith("| variant")


def test_yaml_roundtrip_of_configs():
    for p in CONFIGS:
        assert yaml.safe_load(p.read_text(encoding="utf-8"))


PERSONAL_PATH_NEEDLES = ("/data1", "/home/", "C:\\Users", "C:/Users", "giorgospap", "Sadassa")
SKIP_DIRS = {".git", ".venv", "venv", "build", "dist", "runs", "models", "__pycache__", ".pytest_cache",
             ".ruff_cache", "notebooks"}


def test_no_personal_absolute_paths_in_sources_configs_readmes():
    scanned = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT).parts
        if not p.is_file() or any(x in SKIP_DIRS or x.endswith(".egg-info") for x in rel):
            continue
        if p.name in {"LEGACY_NOTES.md", "test_common.py", "prepublish_check.py"}:
            continue
        if p.suffix in {".py", ".yaml", ".yml", ".md", ".toml", ".txt"} or p.name == "Makefile":
            scanned.append(p)
    assert any(p.name == "pipeline.py" for p in scanned) and any(p.suffix == ".yaml" for p in scanned)
    bad = [(str(p.relative_to(ROOT)), n) for p in scanned for n in PERSONAL_PATH_NEEDLES
           if n in p.read_text(encoding="utf-8", errors="ignore")]
    assert not bad, bad


def test_notebooks_have_no_personal_paths():
    for nb in ROOT.glob("archive/*/notebooks/*.ipynb"):
        text = nb.read_text(encoding="utf-8")
        assert "/data1" not in text and "giorgospap" not in text, nb
