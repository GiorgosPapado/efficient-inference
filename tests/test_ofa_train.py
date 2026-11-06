"""Torch tests for ofa_transformer.train: stages, sandwich, KD, augmentation, selection on val, guards, determinism."""
import csv
import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from ofa_transformer import cli, data, train  # noqa: E402
from ofa_transformer.elastic import SearchSpace  # noqa: E402
from ofa_transformer.supernet import ElasticSupernet  # noqa: E402

SPACE = dict(max_layers=3, max_heads=2, head_dim=4, max_ffn=16, max_d_model=16, depth_choices=(1, 2, 3),
             heads_choices=(1, 2), ffn_choices=(8, 16), d_model_choices=(8, 16), input_len=32, in_channels=4,
             num_classes=3, stem_kernel=4, stem_stride=2, stem_padding=1, dropout=0.0)
STAGES = [
    {"name": "max_only", "epochs": 1, "lr": 1e-3, "elastic": []},
    {"name": "depth", "epochs": 2, "lr": 1e-3, "elastic": ["depth"]},
    {"name": "ffn", "epochs": 2, "lr": 1e-3, "elastic": ["depth", "ffn"]},
    {"name": "heads", "epochs": 2, "lr": 1e-3, "elastic": ["depth", "ffn", "heads"]},
    {"name": "d_model", "epochs": 2, "lr": 1e-3, "elastic": ["depth", "ffn", "heads", "d_model"]},
]


def _windows(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, 32, 4)).astype(np.float32)
    X[:, :, 0] += y[:, None] * 1.5
    return data.WindowDataset(X, y, rng.integers(0, 4, n), ["a", "b", "c"])


@pytest.fixture()
def env(tmp_path):
    d = tmp_path / "npz"
    for name, n, s in (("train", 96, 1), ("val", 40, 2), ("test", 40, 3)):
        data.save_npz(d / f"windows_{name}.npz", _windows(n, s))
    cfg = {"seed": 5, "device": "cpu", "batch_size": 32, "data": {"dir": str(d)}, "search_space": dict(SPACE),
           "run": {"out_dir": str(tmp_path / "runs"), "id": "r1"}, "stages": [dict(s) for s in STAGES],
           "val": {"n_random_archs": 3, "arch_seed": 7, "batch_size": 64}}
    return cfg, tmp_path


def _with_id(cfg, rid):
    return {**cfg, "run": {**cfg["run"], "id": rid}}


def test_stages_unlock_exactly_intended_dims(env, monkeypatch):
    cfg, _ = env
    sp = SearchSpace(**SPACE)
    seen = []
    orig = train.sample_sandwich

    def spy(space, unlocked, rng, k):
        out = orig(space, unlocked, rng, k)
        seen.append((frozenset(unlocked), out))
        return out

    monkeypatch.setattr(train, "sample_sandwich", spy)
    train.train_supernet({**cfg, "sandwich": {"k_random": 3}})
    dims = {"depth": lambda a: {a.depth}, "d_model": lambda a: {a.d_model}, "heads": lambda a: set(a.heads),
            "ffn": lambda a: set(a.ffn)}
    mx = sp.max_arch()
    by_stage: dict = {}
    for unlocked, archs in seen:
        by_stage.setdefault(unlocked, []).extend(archs)
    assert len(by_stage) == 5
    for unlocked, archs in by_stage.items():
        for name, vals in dims.items():
            observed = set().union(*(vals(a) for a in archs))
            if name in unlocked:
                assert len(observed) > 1, f"{name} never varied while unlocked {set(unlocked)}"
            else:
                assert observed == vals(mx), f"{name} varied while locked {set(unlocked)}"
        assert all(sp.is_valid(a) for a in archs)


def test_forward_archs_come_from_sandwich(env, monkeypatch):
    cfg, _ = env
    sw, fw = [], []
    orig_s, orig_f = train.sample_sandwich, ElasticSupernet.forward

    def spy_s(*a):
        out = orig_s(*a)
        sw.extend(out)
        return out

    def spy_f(self, x, arch=None):
        if self.training:
            fw.append(arch)
        return orig_f(self, x, arch)

    monkeypatch.setattr(train, "sample_sandwich", spy_s)
    monkeypatch.setattr(ElasticSupernet, "forward", spy_f)
    train.train_supernet(cfg)
    assert fw and set(fw) <= set(sw)


def test_sandwich_has_max_and_min():
    sp = SearchSpace(**SPACE)
    rng = random.Random(0)
    assert train.sample_sandwich(sp, frozenset(), rng, 4) == [sp.max_arch()]
    for unlocked in (frozenset({"depth"}), frozenset({"depth", "ffn", "heads", "d_model"})):
        archs = train.sample_sandwich(sp, unlocked, rng, 4)
        assert len(archs) == 6 and archs[0] == sp.max_arch()
        assert archs[1] == train.sample_arch(sp, unlocked, rng, "min")
    full = train.sample_sandwich(sp, frozenset(train.UNLOCK_ORDER), rng, 2)
    assert full[1] == sp.min_arch()


def test_kd_loss_matches_manual():
    g = torch.Generator().manual_seed(0)
    s, t = torch.randn(5, 3, generator=g), torch.randn(5, 3, generator=g)
    y = torch.tensor([0, 1, 2, 1, 0])
    alpha, temp = 0.3, 2.5
    ps, pt = torch.softmax(s / temp, -1), torch.softmax(t / temp, -1)
    kl = (pt * (pt.log() - ps.log())).sum(-1).mean()
    ce = -torch.log_softmax(s, -1)[torch.arange(5), y].mean()
    expect = alpha * ce + (1 - alpha) * temp * temp * kl
    assert torch.allclose(train.kd_loss(s, t, y, alpha, temp), expect, atol=1e-6)
    assert torch.allclose(train.kd_loss(s, None, y, alpha, temp), ce, atol=1e-6)


def test_augment_seeded_and_effective():
    x = torch.randn(8, 32, 4, generator=torch.Generator().manual_seed(1))
    kw = dict(noise_std=0.1, amp_scale=0.2, max_shift=3)
    a = train.augment(x, torch.Generator().manual_seed(9), **kw)
    b = train.augment(x, torch.Generator().manual_seed(9), **kw)
    c = train.augment(x, torch.Generator().manual_seed(10), **kw)
    assert a.shape == x.shape and torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(a, x)
    assert torch.equal(train.augment(x, torch.Generator().manual_seed(0)), x)
    shifted = train.augment(x, torch.Generator().manual_seed(2), max_shift=3)  # circular: a permutation in time
    assert torch.allclose(shifted.sort(dim=1).values, x.sort(dim=1).values)


def test_augmentation_train_batches_only(env, monkeypatch):
    cfg, _ = env
    calls, eval_inputs = [], []
    orig_a, orig_f = train.augment, ElasticSupernet.forward

    def spy_a(x, *a, **k):
        calls.append(tuple(x.shape))
        return orig_a(x, *a, **k)

    def spy_f(self, x, arch=None):
        if not self.training:
            eval_inputs.append(x.cpu().clone())
        return orig_f(self, x, arch)

    monkeypatch.setattr(train, "augment", spy_a)
    monkeypatch.setattr(ElasticSupernet, "forward", spy_f)
    train.train_supernet({**cfg, "stages": [dict(STAGES[0])]})
    assert calls == [(32, 32, 4)] * 3                      # 96 train windows / 32; nothing else is augmented
    val = data.load_npz(cfg["data"]["dir"] + "/windows_val.npz")
    assert torch.equal(eval_inputs[0], torch.from_numpy(val.X))  # validation inputs are untouched


def test_test_split_never_loaded_and_best_chosen_on_val(env, monkeypatch):
    cfg, tmp = env
    paths = []
    orig = data.load_npz

    def spy(p):
        paths.append(str(p))
        return orig(p)

    monkeypatch.setattr(data, "load_npz", spy)
    m = train.train_supernet(cfg)
    assert paths and not any(Path(p).name == "windows_test.npz" for p in paths)
    assert m["test_split_used"] is False
    run = tmp / "runs" / "r1"
    assert not (run / "test_results.json").exists()
    with open(run / "history.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    accs = [float(r["val_acc_mean"]) for r in rows]
    best_ep = int(np.argmax(accs)) + 1                     # first maximum, matching the strict '>' selection
    assert m["best"]["epoch"] == best_ep
    ck = torch.load(run / "supernet_best.pt", weights_only=False)
    assert ck["epoch"] == best_ep
    for f in ("config.resolved.yaml", "metrics.json", "history.csv", "supernet_best.pt"):
        assert (run / f).is_file()
    assert len(rows) == sum(s["epochs"] for s in STAGES)


def test_evaluate_guard_and_force(env):
    cfg, tmp = env
    train.train_supernet(cfg)
    ck = tmp / "runs" / "r1" / "supernet_best.pt"
    rep = train.evaluate_checkpoint(ck, ["min", "max", "random:3"], cfg)
    assert [r["arch_spec"] for r in rep["results"]] == ["min", "max", "random:3"]
    r = rep["results"][0]
    assert len(r["per_class_recall"]) == 3 and r["params"] > 0 and 0 <= r["accuracy"] <= 1
    assert (ck.parent / "test_results.json").is_file() and (ck.parent / "test_results.md").is_file()
    with pytest.raises(FileExistsError):
        train.evaluate_checkpoint(ck, ["max"], cfg)
    assert train.evaluate_checkpoint(ck, ["max"], cfg, force=True)["force"] is True


def test_determinism_same_seed_same_history(env):
    cfg, tmp = env
    train.train_supernet(_with_id(cfg, "a"))
    train.train_supernet(_with_id(cfg, "b"))
    ha = (tmp / "runs" / "a" / "history.csv").read_text()
    assert ha == (tmp / "runs" / "b" / "history.csv").read_text()
    train.train_supernet(_with_id({**cfg, "seed": 6}, "c"))
    assert ha != (tmp / "runs" / "c" / "history.csv").read_text()


def test_standalone_trains_and_evaluates(env):
    cfg, tmp = env
    cfg = {**cfg, "standalone": {"epochs": 2}}
    sp = SearchSpace(**SPACE)
    m = train.train_standalone(_with_id(cfg, "s1"), "min")
    assert m["epochs"] == 2 and m["params"] == sp.count_parameters(sp.min_arch())
    run = tmp / "runs" / "s1"
    assert (run / "standalone_best.pt").is_file() and (run / "history.csv").is_file()
    rep = train.evaluate_checkpoint(run / "standalone_best.pt", [], cfg)
    assert rep["kind"] == "standalone" and rep["results"][0]["params"] == m["params"]


def test_parse_arch_and_config_validation(tmp_path):
    sp = SearchSpace(**SPACE)
    f = tmp_path / "a.json"
    f.write_text('{"depth": 1, "d_model": 8, "heads": [2], "ffn": [8]}')
    assert train.parse_arch(str(f), sp).depth == 1
    assert train.parse_arch("random:4", sp) == sp.random_arch(4)
    with pytest.raises(ValueError):
        train.parse_arch("nope", sp)
    with pytest.raises(ValueError):
        train.resolve_config({"stages": [{"epochs": 1, "lr": 1e-3, "elastic": ["depth"]}]})
    with pytest.raises(ValueError):
        train.resolve_config({"stages": [{"epochs": 1, "lr": 1e-3, "elastic": ["bogus"]}]})


def test_cli_train_and_evaluate(env, capsys):
    cfg, tmp = env
    cfg = {**cfg, "stages": [dict(STAGES[0]), dict(STAGES[1])]}
    cp = tmp / "train.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    assert cli.main(["train-supernet", "--config", str(cp), "--set", "run.id=cli"]) == 0
    ck = tmp / "runs" / "cli" / "supernet_best.pt"
    assert ck.is_file()
    assert cli.main(["evaluate", "--config", str(cp), "--checkpoint", str(ck), "--arch", "max"]) == 0
    assert "test acc" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        cli.main(["evaluate", "--config", str(cp), "--checkpoint", str(ck)])
