"""ML-review fixes in ofa_transformer.train: final-epoch numbers, supernet acc at archs, epoch ratio, device_strict."""
import json
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")

from ofa_helpers import SPACE  # noqa: E402
from ofa_transformer import train  # noqa: E402
from ofa_transformer.elastic import SearchSpace  # noqa: E402


def _metrics(m):
    return json.loads((Path(m["run_dir"]) / "metrics.json").read_text(encoding="utf-8"))


def test_supernet_final_epoch_and_archs(env):
    cfg, _ = env
    cfg = {**cfg, "train": {"supernet_eval_archs": ["max", "min", "random:3"]}}
    m = _metrics(train.train_supernet(cfg))
    fe = m["final_epoch"]
    assert fe["epoch"] == m["epochs"] == m["final"]["epoch"]
    assert fe["val_acc_mean"] == m["final"]["val_acc_mean"]
    at = m["supernet_val_acc_at_archs"]
    assert set(at) == {"max", "min", "random:3"} and all(0.0 <= v <= 1.0 for v in at.values())
    # the 'max'/'min' entries equal the selected checkpoint's val numbers
    assert at["max"] == pytest.approx(m["best"]["val_acc_max"]) and at["min"] == pytest.approx(m["best"]["val_acc_min"])
    assert m["test_split_used"] is False
    rep = (Path(m["run_dir"]) / "report.md").read_text(encoding="utf-8")
    assert "Selection asymmetry" in rep and "Final epoch" in rep


def test_supernet_default_has_empty_archs(env):
    cfg, _ = env
    assert _metrics(train.train_supernet(cfg))["supernet_val_acc_at_archs"] == {}


def test_standalone_final_epoch_and_passes_not_called_flop(env):
    cfg, _ = env
    cfg = {**cfg, "standalone": {"variant": "compute_matched"}}
    m = _metrics(train.train_standalone(cfg, "min"))
    assert m["final_epoch"]["epoch"] == m["epochs"] and m["flops_matched"] is None
    rep = (Path(m["run_dir"]) / "report.md").read_text(encoding="utf-8")
    assert "Selection asymmetry" in rep and "NOT by FLOPs" in rep
    assert "FLOP-matched" not in rep


def test_flops_matched_logs_ratio_and_warns(env):
    cfg, _ = env
    cfg = {**cfg, "standalone": {"variant": "compute_matched", "match": "flops"}}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = _metrics(train.train_standalone(cfg, "min"))
    fm = m["flops_matched"]
    assert fm["supernet_train_macs"] > 0 and fm["standalone_train_macs"] > 0
    assert fm["epoch_ratio"] == pytest.approx(m["epochs"] / fm["supernet_epochs"])
    over = fm["epoch_ratio"] > 5
    assert fm["ratio_exceeds_threshold"] is over
    assert any("FLOP-matched" in str(x.message) for x in w) is over
    rep = (Path(m["run_dir"]) / "report.md").read_text(encoding="utf-8")
    assert ("WARNING: FLOP matching" in rep) is over


def test_flops_ratio_warning_forced(env, monkeypatch):
    cfg, _ = env
    monkeypatch.setattr(train, "EPOCH_RATIO_WARN", 0.01)
    cfg = {**cfg, "standalone": {"variant": "compute_matched", "match": "flops"}}
    with pytest.warns(UserWarning, match="FLOP-matched"):
        m = _metrics(train.train_standalone(cfg, "min"))
    assert m["flops_matched"]["ratio_exceeds_threshold"] is True
    assert "WARNING: FLOP matching" in (Path(m["run_dir"]) / "report.md").read_text(encoding="utf-8")


def test_device_strict(monkeypatch, env):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.warns(UserWarning):
        assert train.pick_device("cuda").type == "cpu"
    with pytest.raises(RuntimeError, match="device_strict"):
        train.pick_device("cuda", strict=True)
    assert train.pick_device("cpu", strict=True).type == "cpu"
    cfg, _ = env
    with pytest.raises(RuntimeError, match="device_strict"):
        train.train_supernet({**cfg, "device": "cuda", "device_strict": True})
    with pytest.raises(ValueError):
        train.resolve_config({**cfg, "device_strict": "yes"})
    assert train.resolve_config(cfg)["device_strict"] is False
    SearchSpace(**SPACE)
