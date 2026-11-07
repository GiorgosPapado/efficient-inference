"""Compute-matched (FLOP) baseline, multi-seed/multi-split study driver, split usage + caveat in reports, device/AMP."""
import json
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from ofa_helpers import SPACE, STAGES, _windows  # noqa: E402
from ofa_transformer import cli, data, study, train  # noqa: E402
from ofa_transformer.elastic import SearchSpace  # noqa: E402
from ofa_transformer.latency import count_macs  # noqa: E402


def test_flop_matched_epochs_and_accounting():
    cfg = train.resolve_config({"stages": [dict(s) for s in STAGES], "sandwich": {"k_random": 2},
                                "standalone": {"variant": "compute_matched", "match": "flops"}})
    sp = SearchSpace(**SPACE)
    spe = 3
    e_max, info = train.standalone_epochs(cfg, spe, sp, sp.max_arch())
    e_min, info_min = train.standalone_epochs(cfg, spe, sp, sp.min_arch())
    assert info["match"] == "flops" and e_min > e_max >= 1          # a smaller net gets more epochs for equal FLOPs
    assert info_min["supernet_train_macs"] == info["supernet_train_macs"] > 0
    # the standalone budget reaches the supernet's and overshoots by less than one epoch
    one_epoch = 3 * spe * count_macs(sp, sp.min_arch())
    assert 0 <= info_min["standalone_train_macs"] - info_min["supernet_train_macs"] < one_epoch
    # all-max sandwich would equal the pass count x max-arch MACs; real sandwich is cheaper per pass
    assert info["supernet_train_macs"] < 3 * info["supernet_passes"] * count_macs(sp, sp.max_arch())
    assert train.standalone_epochs(cfg, spe, sp, sp.min_arch())[0] == e_min        # deterministic
    with pytest.raises(ValueError, match="needs the search space"):
        train.standalone_epochs(cfg, spe)
    with pytest.raises(ValueError, match="match"):
        train.resolve_config({"standalone": {"match": "bogus"}})


def test_flop_matched_end_to_end(env):
    cfg, _ = env
    cfg = {**cfg, "standalone": {"variant": "compute_matched", "match": "flops"}}
    m = train.train_standalone(cfg, "min")
    assert m["passes"]["match"] == "flops" and m["epochs"] > 33 // 2
    assert "Winner's curse" in (m and open(m["run_dir"] + "/report.md", encoding="utf-8").read())


def test_summarise_stats():
    s = study.summarise([0.5, 0.7, 0.9], n_boot=500, seed=1)
    assert s["mean"] == pytest.approx(0.7) and s["std"] == pytest.approx(0.2)
    lo, hi = s["ci"]
    assert 0.5 <= lo <= 0.7 <= hi <= 0.9
    assert s == study.summarise([0.5, 0.7, 0.9], n_boot=500, seed=1)
    one = study.summarise([0.4])
    assert one["std"] is None and one["ci"] is None


def _split_dir(tmp, k):
    d = tmp / f"split{k}"
    for name, n, s, base in (("train", 96, 1 + k, 0), ("val", 40, 2 + k, 10), ("test", 40, 3 + k, 20)):
        data.save_npz(d / f"windows_{name}.npz", _windows(n, s, base))
    data.write_manifest(d, k)
    return d


def test_study_driver_and_report(env, capsys):
    cfg, tmp = env
    cfg = {**cfg, "stages": [dict(STAGES[0])], "standalone": {"epochs": 1}}
    dirs = {k: str(_split_dir(tmp, k)) for k in (0, 1)}
    res = study.run_study(cfg, [1, 2], dirs, ["min"], variant="ce_only", n_boot=100)
    assert res["n_cells"] == 4 and res["test_split_used"] is False
    for k in (0, 1):
        for s in (1, 2):
            assert (tmp / "runs" / f"r1-split{k}-seed{s}" / "metrics.json").is_file()
    a = res["summary"]["supernet"]["val_acc_max"]
    assert a["n"] == 4 and a["mean"] == pytest.approx(np.mean(a["values"]))
    assert a["std"] == pytest.approx(np.std(a["values"], ddof=1)) and a["ci"][0] <= a["ci"][1]
    assert set(a["per_split_mean"]) == {"0", "1"}
    assert res["summary"]["standalone"]["min"]["val_acc"]["n"] == 4
    on_disk = json.loads((tmp / "runs" / "r1-study" / "study.json").read_text())
    assert on_disk["n_cells"] == 4
    md = (tmp / "runs" / "r1-study" / "study_report.md").read_text(encoding="utf-8")
    for needle in ("only 2 split seed(s) (4 cells", "Winner's curse", "search_val", "NOT test results", "val_acc_max"):
        assert needle in md
    # cells differ across split seeds (different data), so the driver really used per-split data
    assert len({json.dumps(c["supernet"]) for c in res["cells"]}) > 1
    cp = tmp / "t.yaml"
    cp.write_text(yaml.safe_dump({**cfg, "run": {**cfg["run"], "id": "cl"}}))
    argv = ["study", "--config", str(cp), "--seeds", "3", "--split-seeds", "0", "1", "--data-root", str(tmp)]
    assert cli.main(argv) == 0 and "2 cells" in capsys.readouterr().out
    with pytest.raises(ValueError):
        study.run_study(cfg, [], dirs)


def test_cluster_summarise_and_incremental_cells(env):
    g = {"0": [0.5, 0.6], "1": [0.8, 0.9], "2": [0.7]}
    a = study.cluster_summarise(g, n_boot=300, seed=1)
    assert a["n"] == 5 and a["n_splits"] == 3 and a["ci"][0] <= a["mean"] <= a["ci"][1]
    assert a == study.cluster_summarise(g, n_boot=300, seed=1)
    cfg, tmp = env
    cfg = {**cfg, "stages": [dict(STAGES[0])], "standalone": {"epochs": 1}}
    res = study.run_study(cfg, [1, 2], {0: str(_split_dir(tmp, 0)), 1: str(_split_dir(tmp, 1))}, ["min"],
                          variant="ce_only", n_boot=50)
    assert res["n_splits"] == 2 and any("split seed" in w for w in res["warnings"])
    on_disk = json.loads((tmp / "runs" / "r1-study" / "study.json").read_text())
    assert on_disk["warnings"] == res["warnings"]
    assert len(list((tmp / "runs" / "r1-study" / "cells").glob("*.json"))) == 4
    e = res["cells"][0]["standalone"]["min"]
    assert e["epoch_ratio"] == e["epochs"] / e["supernet_epochs"]
    # the supernet scored the standalone arch itself, so the paired delta exists for every cell
    assert e["delta_val_acc"] is not None
    assert res["summary"]["delta_vs_supernet"]["min"]["n"] == 4


def test_delta_unavailable_when_supernet_lacks_arch(env, monkeypatch):
    """A supernet without the per-arch accuracy must yield 'unavailable', never an invented comparison."""
    cfg, tmp = env
    cfg = {**cfg, "stages": [dict(STAGES[0])]}
    orig_sup = train.train_supernet

    def sup(c):
        m = orig_sup(c)
        m["supernet_val_acc_at_archs"] = {}
        return m
    monkeypatch.setattr(train, "train_supernet", sup)
    res = study.run_study(cfg, [1], {0: str(_split_dir(tmp, 0))}, ["min"], n_boot=0)
    assert res["summary"]["delta_vs_supernet"]["min"]["available"] is False
    assert res["cells"][0]["standalone"]["min"]["delta_val_acc"] is None
    assert "unavailable" in (tmp / "runs" / "r1-study" / "study_report.md").read_text(encoding="utf-8")


def test_paired_delta_and_epoch_ratio_warning(env, monkeypatch):
    cfg, tmp = env
    cfg = {**cfg, "stages": [dict(STAGES[0])]}
    orig_sup, orig_sa = train.train_supernet, train.train_standalone

    def sup(c):
        m = orig_sup(c)
        m["supernet_val_acc_at_archs"] = {"min": 0.25}
        return m

    def sa(c, spec, variant=None):
        m = orig_sa(c, spec, variant)
        m["epochs"] = 50
        return m
    monkeypatch.setattr(train, "train_supernet", sup)
    monkeypatch.setattr(train, "train_standalone", sa)
    res = study.run_study(cfg, [1, 2], {0: str(_split_dir(tmp, 0))}, ["min"], n_boot=50)
    d = res["summary"]["delta_vs_supernet"]["min"]
    c0 = res["cells"][0]["standalone"]["min"]
    assert d["n"] == 2 and c0["delta_val_acc"] == pytest.approx(c0["val_acc"] - 0.25)
    assert any("x the supernet epochs" in w for w in res["warnings"])
    assert "paired delta min" in (tmp / "runs" / "r1-study" / "study_report.md").read_text(encoding="utf-8")


def test_study_asks_supernet_to_score_standalone_archs(env):
    """End to end (no stand-ins): the real supernet metrics must feed the paired delta."""
    cfg, tmp = env
    cfg = {**cfg, "stages": [dict(STAGES[0])]}
    res = study.run_study(cfg, [1], {0: str(_split_dir(tmp, 0))}, ["min"], n_boot=0)
    cell = res["cells"][0]
    assert set(cell["supernet_val_acc_at_archs"]) == {"min"}
    assert "delta_val_acc" in cell["standalone"]["min"]


def test_with_kd_rejected_before_training(env, monkeypatch):
    cfg, tmp = env
    monkeypatch.setattr(train, "train_supernet", lambda *a, **k: pytest.fail("training started"))
    with pytest.raises(ValueError, match="ce_only"):
        study.run_study(cfg, [1], {0: str(tmp)}, ["min"], variant="with_kd")


def test_compute_matched_ignores_standalone_epochs(env):
    cfg, tmp = env
    cfg = {**cfg, "stages": [dict(STAGES[0])], "standalone": {"epochs": 5}}
    res = study.run_study(cfg, [1], {0: str(_split_dir(tmp, 0))}, ["min"], n_boot=0)
    sa = res["cells"][0]["standalone"]["min"]
    assert sa["epochs"] != 5 and sa["match"] == "passes"
    md = (tmp / "runs" / "r1-study" / "study_report.md").read_text(encoding="utf-8")
    assert "match passes" in md and f"epochs per cell [{sa['epochs']}]" in md


def test_reports_state_split_usage_and_caveat(env):
    cfg, tmp = env
    m = train.train_supernet(cfg)
    md = (tmp / "runs" / "r1" / "report.md").read_text(encoding="utf-8")
    assert train.WINNERS_CURSE in md and train.SPLIT_USAGE in md and "select_val" in md
    assert m["caveat"] == train.WINNERS_CURSE and "search_val" in m["split_usage"]
    rep = train.evaluate_checkpoint(tmp / "runs" / "r1" / "supernet_best.pt", ["max"], cfg)
    tm = (tmp / "runs" / "r1" / "test_results.md").read_text(encoding="utf-8")
    assert train.WINNERS_CURSE in tm and rep["results"]


def test_training_never_reads_search_val_or_test(env, monkeypatch):
    cfg, tmp = env
    d = tmp / "npz"
    data.save_npz(d / "windows_search_val.npz", _windows(30, 9, 30))
    data.write_manifest(d, 0)
    opened = []
    orig = data.load_npz
    monkeypatch.setattr(data, "load_npz", lambda p, *a, **k: opened.append(str(p)) or orig(p, *a, **k))
    train.train_supernet(cfg)
    train.train_standalone({**cfg, "standalone": {"epochs": 1}}, "min")
    names = {p.replace("\\", "/").rsplit("/", 1)[-1] for p in opened}
    assert names == {"windows_train.npz", "windows_val.npz"}
    assert len(train.load_search_val(cfg)) == 30                    # only the explicit accessor opens it
    assert "search_val" in opened[-1]


# ------------------------------------------------------------------------------------ device / AMP on CPU
def test_pick_device_and_env_info_cpu(monkeypatch):
    assert train.pick_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert train.pick_device("cuda").type == "cpu" and any("falling back" in str(x.message) for x in w)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                              # auto falls back silently
        assert train.pick_device("auto").type == "cpu"
    assert "cuda_device" not in train.env_info(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert train.pick_device("auto").type == "cuda" and train.pick_device("cpu").type == "cpu"


def test_amp_is_off_on_cpu_and_run_reports_it(env):
    cfg, _ = env
    m = train.train_supernet({**cfg, "amp": {"enabled": True, "dtype": "bf16"}, "stages": [dict(STAGES[0])]})
    assert m["amp"] is False and m["device"] == "cpu"


def test_autocast_bf16_on_cpu_forward_backward_is_finite():
    """Same autocast call as _Amp.ctx, but on CPU/bf16 so the mixed-precision path is exercised without CUDA."""
    from ofa_transformer.supernet import ElasticSupernet

    sp = SearchSpace(**SPACE)
    net = ElasticSupernet(sp)
    x = torch.randn(4, 32, 4)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        logits = net(x, sp.min_arch())
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.zeros(4, dtype=torch.long))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_cuda_standalone_amp_smoke(env, dtype):
    cfg, _ = env
    m = train.train_standalone({**cfg, "device": "cuda", "amp": {"enabled": True, "dtype": dtype},
                                "standalone": {"epochs": 1}}, "min")
    assert m["device"] == "cuda" and np.isfinite(m["final"]["train_loss"])
