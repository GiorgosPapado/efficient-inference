"""search_adapter: checkpoint/data binding, split whitelist, test split never opened, CLI search on a tiny supernet."""
import json

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from ofa_helpers import SPACE, STAGES  # noqa: E402
from ofa_transformer import cli, data, provenance, search_adapter, train  # noqa: E402
from ofa_transformer.elastic import SearchSpace  # noqa: E402
from test_ofa_training_extras import _prep  # noqa: E402


@pytest.fixture()
def prepared(tmp_path):
    _prep(tmp_path, 2)
    d = tmp_path / "windows"
    cfg = {"seed": 1, "device": "cpu", "batch_size": 32, "data": {"dir": str(d)}, "search_space": dict(SPACE),
           "run": {"out_dir": str(tmp_path / "runs"), "id": "sv"}, "stages": [dict(STAGES[0])],
           "test": {"ledger": str(tmp_path / "l.jsonl")}}
    train.train_supernet(cfg)
    return d, tmp_path / "runs" / "sv" / "supernet_best.pt", tmp_path


def test_accuracy_fn_scores_search_val(prepared):
    d, ck, _ = prepared
    fn = search_adapter.build_accuracy_fn(ck, d)
    space = SearchSpace(**SPACE)
    out = fn(space.max_arch())
    n_sub = len(set(data.load_npz(d / "windows_search_val.npz").subject.tolist()))
    assert 0.0 <= out["accuracy"] <= 1.0 and len(out["per_subject"]) == n_sub
    assert fn(space.max_arch()) == out                                # deterministic
    assert 0.0 <= fn(space.min_arch())["accuracy"] <= 1.0


def test_refuses_changed_data_and_bad_split(prepared):
    d, ck, _ = prepared
    for bad in ("test", "train"):
        with pytest.raises(ValueError, match="never train or test"):
            search_adapter.build_accuracy_fn(ck, d, bad)
    sv = d / "windows_search_val.npz"
    ds = data.load_npz(sv)
    ds.X[0, 0, 0] += 1.0                                              # edit the data after training
    data.save_npz(sv, ds)
    with pytest.raises(provenance.DataMismatchError):
        search_adapter.build_accuracy_fn(ck, d)


def test_refuses_checkpoint_without_identity(prepared):
    d, ck, tmp = prepared
    raw = torch.load(ck, weights_only=True)
    raw.pop("data_identity")
    torch.save(raw, tmp / "noident.pt")
    with pytest.raises(provenance.DataMismatchError):
        search_adapter.build_accuracy_fn(tmp / "noident.pt", d)


def test_test_split_is_never_opened(prepared, monkeypatch):
    d, ck, _ = prepared
    opened = []
    orig_load, orig_hash = data.load_npz, data.sha256_file
    monkeypatch.setattr(data, "load_npz", lambda p, *a, **k: (opened.append(str(p)), orig_load(p, *a, **k))[1])
    monkeypatch.setattr(data, "sha256_file", lambda p, *a, **k: (opened.append(str(p)), orig_hash(p, *a, **k))[1])
    fn = search_adapter.build_accuracy_fn(ck, d)
    fn(SearchSpace(**SPACE).max_arch())
    assert opened and not any("windows_test" in p for p in opened)
    assert not (d.parent / "l.jsonl").exists()                        # nothing written to the test ledger


def test_search_cli_writes_results(prepared):
    d, ck, tmp = prepared
    out = tmp / "search_out"
    cfgp = tmp / "search.yaml"
    cfgp.write_text(yaml.safe_dump({
        "seed": 0, "checkpoint": str(ck), "data_dir": str(d), "split": "search_val", "out_dir": str(out),
        "search": {"population_size": 6, "generations": 2, "top_k": 2, "baselines": True},
        "budgets": [{"max_params": 5000}]}), encoding="utf-8")
    assert cli.main(["search", "--config", str(cfgp)]) == 0
    res = json.loads((out / "search_result.json").read_text())
    assert res["evolution"][0]["top_k"] and "WARNING" in res["warning"]
    assert (out / "frontier.md").is_file()


def test_val_split_needs_explicit_flag(prepared, caplog):
    d, ck, _ = prepared
    with pytest.raises(ValueError, match="allow_select_val"):
        search_adapter.build_accuracy_fn(ck, d, "val")
    with caplog.at_level("WARNING"):
        search_adapter.build_accuracy_fn(ck, d, "val", allow_select_val=True)
    assert "SELECT 'val'" in caplog.text


def test_subject_lcb():
    from ofa_transformer.search import subject_lcb
    assert subject_lcb([0.5, 0.6]) is None and subject_lcb(None) is None
    assert subject_lcb([0.4, 0.5, 0.6]) == pytest.approx(0.5 - 0.1 / 3 ** 0.5)


def test_run_search_provenance_and_labels(prepared):
    d, ck, tmp = prepared
    out = tmp / "so"
    cfg = {"seed": 0, "checkpoint": str(ck), "data_dir": str(d), "out_dir": str(out), "batch_size": 16,
           "search": {"population_size": 4, "generations": 1, "top_k": 1}, "budgets": [{"max_params": 5000}]}
    search_adapter.run_search(cfg)
    res = json.loads((out / "search_result.json").read_text())
    pv = res["provenance"]
    assert pv["split"] == "search_val" and pv["checkpoint"]["file"] == "supernet_best.pt"
    assert len(pv["checkpoint"]["sha256"]) == 64 and pv["checkpoint"]["data_identity"]["npz_sha256"]
    top = res["evolution"][0]["top_k"][0]
    assert "search_val_accuracy" in top and "accuracy" not in top and "search_val_lcb" in top
    md = (out / "frontier.md").read_text()
    assert "search_val_accuracy" in md and "LCB" in md


def test_run_search_config_errors(prepared):
    d, ck, tmp = prepared
    with pytest.raises(ValueError, match="'checkpoint'"):
        search_adapter.run_search({"data_dir": str(d)})
    with pytest.raises(ValueError, match="'data_dir'"):
        search_adapter.run_search({"checkpoint": str(ck)})
    with pytest.raises(FileNotFoundError):
        search_adapter.run_search({"checkpoint": str(ck), "data_dir": str(d), "predictor": str(tmp / "nope.json")})
