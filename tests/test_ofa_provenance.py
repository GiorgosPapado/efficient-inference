"""Data/checkpoint binding, the test ledger (bypass attempts), weights_only loading."""
import builtins
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from ofa_helpers import SPACE, STAGES, _windows  # noqa: E402
from ofa_transformer import checkpoint, cli, data, provenance, train  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "ofa_transformer" / "src" / "ofa_transformer"


def _train(cfg, rid="r1", stages=1):
    cfg = {**cfg, "run": {**cfg["run"], "id": rid}, "stages": [dict(s) for s in STAGES[:stages]]}
    train.train_supernet(cfg)
    return cfg, Path(cfg["run"]["out_dir"]) / rid / "supernet_best.pt"


# ------------------------------------------------------------------------------------------ (1) data binding
def test_checkpoint_stores_data_identity(env):
    cfg, tmp = env
    cfg, ck_path = _train(cfg)
    d = Path(cfg["data"]["dir"])
    ck = checkpoint.load_checkpoint(ck_path)
    ident = ck["data_identity"]
    for split in ("train", "val", "test"):
        assert ident["npz_sha256"][split] == data.sha256_file(d / f"windows_{split}.npz")
        assert ident["subjects"][split] == data.npz_subjects(d / f"windows_{split}.npz")
    assert set(ident["subjects"]["train"]) == {0, 1, 2, 3} and set(ident["subjects"]["test"]) == {20, 21, 22, 23}
    meta = json.loads((d / "windows_train.meta.json").read_text())
    assert ident["norm_mean"] == meta.get("norm_mean")
    assert provenance.check_identity(ident, provenance.full_identity(d)) is None


def test_training_never_opens_test_npz_np_load_open_or_hash(env, monkeypatch):
    cfg, tmp = env
    touched = []
    orig_np_load, orig_open, orig_sha = np.load, builtins.open, data.sha256_file

    def spy_np(p, *a, **k):
        touched.append(("np.load", str(p)))
        return orig_np_load(p, *a, **k)

    def spy_open(p, *a, **k):
        touched.append(("open", str(p)))
        return orig_open(p, *a, **k)

    def spy_sha(p):
        touched.append(("sha", str(p)))
        return orig_sha(p)

    monkeypatch.setattr(np, "load", spy_np)
    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(data, "sha256_file", spy_sha)
    cfg1, _ = _train(cfg, "sup")
    train.train_standalone({**cfg1, "run": {**cfg1["run"], "id": "sa"}, "standalone": {"epochs": 1}}, "min")
    assert any("windows_train" in p for _, p in touched)             # the spy sees reads
    assert not [t for t in touched if "windows_test" in t[1]]
    # positive control: evaluate does read the test file through the same spies
    touched.clear()
    train.evaluate_checkpoint(Path(cfg1["run"]["out_dir"]) / "sup" / "supernet_best.pt", ["max"], cfg1)
    assert any("windows_test" in p for _, p in touched)


def _overlap_env(env):
    cfg, tmp = env
    d = Path(cfg["data"]["dir"])
    ds = data.load_npz(d / "windows_val.npz")
    ds.subject = ds.subject.copy()
    ds.subject[:5] = 1                                              # a train subject appears in val
    data.save_npz(d / "windows_val.npz", ds)
    data.write_manifest(d, 0)
    return cfg


def test_train_refuses_overlapping_train_val_subjects(env):
    cfg = _overlap_env(env)
    with pytest.raises(provenance.DataMismatchError, match="share subjects"):
        train.train_supernet(cfg)
    with pytest.raises(provenance.DataMismatchError, match="share subjects"):
        train.train_standalone(cfg, "min")


def test_train_refuses_file_changed_after_manifest(env):
    cfg, _ = env
    d = Path(cfg["data"]["dir"])
    ds = data.load_npz(d / "windows_train.npz")
    ds.X = ds.X + 1.0
    data.save_npz(d / "windows_train.npz", ds)                      # manifest still has the old hash
    with pytest.raises(provenance.DataMismatchError, match="manifest"):
        train.train_supernet(cfg)


def test_train_needs_manifest(env):
    cfg, _ = env
    (Path(cfg["data"]["dir"]) / data.MANIFEST_NAME).unlink()
    with pytest.raises(provenance.DataMismatchError, match="prepare-data"):
        train.train_supernet(cfg)


def test_check_identity_unit_cases(env):
    cfg, _ = env
    d = Path(cfg["data"]["dir"])
    actual = provenance.full_identity(d)
    good = json.loads(json.dumps(actual))
    provenance.check_identity(good, actual)
    with pytest.raises(provenance.DataMismatchError, match="no data identity"):
        provenance.check_identity(None, actual)
    bad = json.loads(json.dumps(actual))
    bad["subjects"]["test"] = [1, 99]                               # test subject 1 is also a train subject
    bad_actual = json.loads(json.dumps(actual))
    bad_actual["subjects"]["test"] = [1, 99]
    with pytest.raises(provenance.DataMismatchError, match="intersect"):
        provenance.check_identity(bad, bad_actual)
    bad2 = json.loads(json.dumps(actual))
    bad2["norm_std"] = [9.0] * 4
    with pytest.raises(provenance.DataMismatchError, match="normaliser"):
        provenance.check_identity(bad2, actual)
    bad3 = json.loads(json.dumps(actual))
    bad3["subjects"]["val"] = [10]
    with pytest.raises(provenance.DataMismatchError, match="subjects differ"):
        provenance.check_identity(bad3, actual)


def _prepare_cfg(src_npz, out, seed):
    return {"data": {"source_npz": str(src_npz)}, "split": {"train": 8, "val": 2, "test": 2, "seed": seed},
            "output": {"out_dir": str(out)}}


def _synthetic_source(path, n_subjects=12):
    rng = np.random.default_rng(0)
    parts = []
    for s in range(n_subjects):
        w = _windows(40, 100 + s)
        w.subject = np.full(40, s)
        w.X = (w.X + rng.normal(size=(1, 1, 4))).astype(np.float32)
        parts.append(w)
    ds = data.WindowDataset(np.concatenate([p.X for p in parts]), np.concatenate([p.y for p in parts]),
                            np.concatenate([p.subject for p in parts]), ["a", "b", "c"])
    data.save_npz(path, ds)


def test_resplit_with_other_seed_makes_evaluate_refuse_old_checkpoint(tmp_path):
    src, out = tmp_path / "src.npz", tmp_path / "windows"
    _synthetic_source(src)
    cli.prepare_data(_prepare_cfg(src, out, seed=0))
    cfg = {"seed": 1, "device": "cpu", "batch_size": 32, "data": {"dir": str(out)}, "search_space": dict(SPACE),
           "run": {"out_dir": str(tmp_path / "runs"), "id": "old"}, "stages": [dict(STAGES[0])],
           "test": {"ledger": str(tmp_path / "ledger.jsonl")}}
    train.train_supernet(cfg)
    ck = tmp_path / "runs" / "old" / "supernet_best.pt"
    cli.prepare_data(_prepare_cfg(src, out, seed=1))                # same dir, different subject split
    with pytest.raises(provenance.DataMismatchError, match="differs from the checkpoint"):
        train.evaluate_checkpoint(ck, ["max"], cfg)
    assert not (tmp_path / "ledger.jsonl").exists()                 # a refusal on mismatch does not burn the checkpoint
    cli.prepare_data(_prepare_cfg(src, out, seed=0))                # restoring the split makes it valid again
    assert train.evaluate_checkpoint(ck, ["max"], cfg)["results"]


def test_evaluate_reads_identity_from_checkpoint_not_config(env):
    cfg, tmp = env
    cfg, ck = _train(cfg)
    other = tmp / "other_npz"
    shutil.copytree(cfg["data"]["dir"], other)
    test = data.load_npz(other / "windows_test.npz")
    test.y = (test.y + 1) % 3                                       # tampered labels
    data.save_npz(other / "windows_test.npz", test)
    with pytest.raises(provenance.DataMismatchError, match="windows_test.npz sha256"):
        train.evaluate_checkpoint(ck, ["max"], {**cfg, "data": {"dir": str(other)}})


def test_evaluate_refuses_checkpoint_without_identity(env):
    cfg, tmp = env
    cfg, ck_path = _train(cfg)
    ck = checkpoint.load_checkpoint(ck_path)
    del ck["data_identity"]
    legacy = tmp / "legacy" / "supernet_best.pt"
    legacy.parent.mkdir()
    checkpoint.save_checkpoint(legacy, ck)
    with pytest.raises(provenance.DataMismatchError, match="no data identity"):
        train.evaluate_checkpoint(legacy, ["max"], cfg)


# ----------------------------------------------------------------------------------------------- (2) ledger
def _ledger(cfg):
    return Path(cfg["test"]["ledger"])


def test_ledger_entry_written_before_scoring_and_blocks_second_scoring(env, monkeypatch):
    cfg, tmp = env
    cfg, ck = _train(cfg)

    def boom(*a, **k):
        raise RuntimeError("scoring crashed")

    monkeypatch.setattr(train, "score", boom)
    with pytest.raises(RuntimeError):
        train.evaluate_checkpoint(ck, ["max"], cfg)
    entries = provenance.read_ledger(_ledger(cfg))
    assert [e["event"] for e in entries] == ["start"]               # written although scoring never finished
    e = entries[0]
    assert e["checkpoint_sha256"] == data.sha256_file(ck) and e["archs"] == ["max"] and e["n_archs"] == 1
    assert e["test_npz_sha256"] == data.sha256_file(Path(cfg["data"]["dir"]) / "windows_test.npz")
    assert e["ts"] and e["force"] is False and e["max_archs"] == 5
    monkeypatch.undo()
    with pytest.raises(provenance.LedgerError, match="already scored"):
        train.evaluate_checkpoint(ck, ["max"], cfg)


def test_bypass_delete_test_results_json(env):
    cfg, _ = env
    cfg, ck = _train(cfg)
    train.evaluate_checkpoint(ck, ["max"], cfg)
    (ck.parent / "test_results.json").unlink()
    (ck.parent / "test_results.md").unlink()
    with pytest.raises(provenance.LedgerError, match="already scored"):
        train.evaluate_checkpoint(ck, ["min"], cfg)


def test_bypass_copy_checkpoint_and_resave(env):
    cfg, tmp = env
    cfg, ck = _train(cfg)
    train.evaluate_checkpoint(ck, ["max"], cfg)
    copy = tmp / "copy" / "supernet_best.pt"
    copy.parent.mkdir()
    shutil.copy(ck, copy)
    with pytest.raises(provenance.LedgerError, match="already scored"):
        train.evaluate_checkpoint(copy, ["max"], cfg)
    resaved = tmp / "resaved" / "supernet_best.pt"                  # different bytes, same weights
    resaved.parent.mkdir()
    d = checkpoint.load_checkpoint(ck)
    d["epoch"] = 999
    checkpoint.save_checkpoint(resaved, d)
    assert data.sha256_file(resaved) != data.sha256_file(ck)
    with pytest.raises(provenance.LedgerError, match="already scored"):
        train.evaluate_checkpoint(resaved, ["max"], cfg)


def test_force_is_allowed_and_logged(env):
    cfg, _ = env
    cfg, ck = _train(cfg)
    train.evaluate_checkpoint(ck, ["max"], cfg)
    rep = train.evaluate_checkpoint(ck, ["min"], cfg, force=True)
    assert rep["force"] is True
    starts = [e for e in provenance.read_ledger(_ledger(cfg)) if e["event"] == "start"]
    assert [e["force"] for e in starts] == [False, True] and starts[1]["overrides_prior"] == starts[0]["ts"]


def test_bypass_many_archs_is_capped(env):
    cfg, _ = env
    cfg, ck = _train(cfg)
    many = [f"random:{i}" for i in range(30)]
    with pytest.raises(provenance.LedgerError, match="cap"):
        train.evaluate_checkpoint(ck, many, cfg)
    assert not _ledger(cfg).exists()                                # refusal before the ledger: nothing burnt
    with pytest.raises(provenance.LedgerError, match="cap"):
        train.evaluate_checkpoint(ck, many[:6], cfg, force=True)    # --force does not lift the cap
    rep = train.evaluate_checkpoint(ck, ["max", "max", "min"], cfg)  # duplicates collapse: 2 distinct archs
    assert [r["arch_spec"] for r in rep["results"]] == ["max", "min"]
    assert provenance.read_ledger(_ledger(cfg))[0]["n_archs"] == 2


def test_cap_is_configurable(env):
    cfg, _ = env
    cfg, ck = _train(cfg)
    rep = train.evaluate_checkpoint(ck, ["random:1", "random:2", "random:3"], cfg, max_archs=3)
    assert len(rep["results"]) == 3
    cfg2 = {**cfg, "test": {**cfg["test"], "max_archs": 1}}
    with pytest.raises(provenance.LedgerError, match="cap"):
        train.evaluate_checkpoint(ck, [], cfg2, force=True)         # default min+max = 2 > 1


def test_ledger_must_be_outside_run_dir(env):
    cfg, _ = env
    cfg, ck = _train(cfg)
    with pytest.raises(provenance.LedgerError, match="inside the run directory"):
        train.evaluate_checkpoint(ck, ["max"], cfg, ledger=ck.parent / "test_ledger.jsonl")


def test_ledger_tampering_is_detected(env):
    cfg, tmp = env
    cfg, ck = _train(cfg, "a")
    _, ck_b = _train({**cfg, "seed": 8}, "b")                       # other seed -> other weights
    _, ck_c = _train({**cfg, "seed": 9}, "c")
    for c in (ck, ck_b, ck_c):
        train.evaluate_checkpoint(c, ["max"], cfg)
    lp = _ledger(cfg)
    lines = lp.read_text().splitlines()
    assert len(lines) == 6
    lp.write_text("\n".join(lines[2:]) + "\n")                      # drop the oldest entries
    ck2 = tmp / "d" / "supernet_best.pt"
    ck2.parent.mkdir()
    shutil.copy(ck_c, ck2)
    with pytest.raises(provenance.LedgerError, match="hash chain"):
        train.evaluate_checkpoint(ck2, ["max"], cfg)


def test_cli_evaluate_flags(env, capsys):
    cfg, tmp = env
    cp = tmp / "train.yaml"
    cfg = {**cfg, "stages": [dict(STAGES[0])]}
    cp.write_text(yaml.safe_dump(cfg))
    assert cli.main(["train-supernet", "--config", str(cp), "--set", "run.id=c1"]) == 0
    ck = tmp / "runs" / "c1" / "supernet_best.pt"
    led = tmp / "elsewhere" / "led.jsonl"
    with pytest.raises(provenance.LedgerError):
        cli.main(["evaluate", "--config", str(cp), "--checkpoint", str(ck), "--ledger", str(led), "--max-archs", "1"])
    assert cli.main(["evaluate", "--config", str(cp), "--checkpoint", str(ck), "--ledger", str(led),
                     "--arch", "max"]) == 0
    assert led.is_file()
    with pytest.raises(provenance.LedgerError):
        cli.main(["evaluate", "--config", str(cp), "--checkpoint", str(ck), "--ledger", str(led), "--force",
                  "--max-archs", "1"])
    assert cli.main(["evaluate", "--config", str(cp), "--checkpoint", str(ck), "--ledger", str(led), "--force",
                     "--arch", "min"]) == 0


# ----------------------------------------------------------------------------------------- (7) weights_only
def test_no_unsafe_torch_load_in_package():
    for p in SRC.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "weights_only=False" not in text, p
        if p.name != "checkpoint.py":
            assert not re.search(r"torch\.load\(", text), f"{p.name} must go through checkpoint.load_checkpoint"


class _Evil:
    def __reduce__(self):
        return (print, ("pwned",))


def test_load_checkpoint_refuses_pickled_objects_and_bad_kind(tmp_path):
    bad = tmp_path / "evil.pt"
    torch.save({"kind": "supernet", "model": {}, "x": _Evil()}, bad)
    with pytest.raises(Exception, match="Weights only load failed|Unsupported"):
        checkpoint.load_checkpoint(bad)
    wrong = tmp_path / "wrong.pt"
    torch.save({"kind": "bogus", "model": {}}, wrong)
    with pytest.raises(ValueError, match="kind"):
        checkpoint.load_checkpoint(wrong)
    ok = tmp_path / "ok.pt"
    checkpoint.save_checkpoint(ok, {"kind": "standalone", "model": {"w": torch.zeros(2)}, "n": np.float64(1.5),
                                    "v": torch.__version__, "t": (1, 2)})
    with pytest.raises(ValueError, match="expected one of"):
        checkpoint.load_checkpoint(ok, ("supernet",))
    got = checkpoint.load_checkpoint(ok)
    assert got["n"] == 1.5 and got["t"] == [1, 2]
    notck = tmp_path / "t.pt"
    torch.save(torch.zeros(2), notck)
    with pytest.raises(ValueError, match="not a checkpoint"):
        checkpoint.load_checkpoint(notck)
    with pytest.raises(ValueError):
        checkpoint.save_checkpoint(tmp_path / "x.pt", {"kind": "evil", "model": {}})


def test_latency_loader_uses_safe_loader(env, monkeypatch):
    cfg, tmp = env
    cfg, ck = _train(cfg)
    from ofa_transformer import latency
    assert latency.load_checkpoint is checkpoint.load_checkpoint
    seen = []
    orig = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: seen.append(k.get("weights_only")) or orig(*a, **k))
    checkpoint.load_checkpoint(ck)
    assert seen == [True]
