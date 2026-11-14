"""Validation splits/noise, standalone baselines, KD, seeds/resume, optimiser, metrics, augmentation, AMP."""
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from ofa_helpers import SPACE, STAGES  # noqa: E402
from ofa_transformer import checkpoint, cli, data, metrics, provenance, train  # noqa: E402
from ofa_transformer.elastic import SearchSpace  # noqa: E402
from ofa_transformer.export import extract_subnet  # noqa: E402
from ofa_transformer.supernet import ElasticSupernet  # noqa: E402


def _rid(cfg, rid, **extra):
    return {**cfg, "run": {**cfg["run"], "id": rid}, **extra}


# --------------------------------------------------------------------------------------- (4) val splits / noise
def test_history_has_per_subject_val_accuracy_and_metrics_have_bootstrap_ci(env):
    cfg, tmp = env
    m = train.train_supernet({**cfg, "val": {**cfg["val"], "bootstrap": 200}})
    with open(tmp / "runs" / "r1" / "history.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 9
    for r in rows:
        for k in ("val_subj_acc_max", "val_subj_acc_min", "val_subj_acc_mean"):
            d = json.loads(r[k])
            assert set(d) == {"10", "11", "12", "13"} and all(0 <= v <= 1 for v in d.values())
    hj = json.loads((tmp / "runs" / "r1" / "history.json").read_text())
    assert hj[0]["val_subj_acc_max"].keys() == {"10", "11", "12", "13"}
    ci = m["best_val_ci"]
    assert set(ci) == {"max", "min", "mean_random"}
    for v in ci.values():
        lo, hi = v["accuracy_ci"]
        assert v["n_subjects"] == 4 and lo <= hi and lo - 1e-9 <= v["accuracy"] <= hi + 1e-9
        assert 0 <= v["macro_f1_ci"][0] <= v["macro_f1_ci"][1] <= 1
    assert ci["max"]["accuracy"] == pytest.approx(m["best"]["val_acc_max"])
    assert train.train_supernet(_rid({**cfg, "val": {**cfg["val"], "bootstrap": 0}}, "nb"))["best_val_ci"] == {}


def test_bootstrap_ci_properties():
    rng = np.random.default_rng(0)
    subj = np.repeat(np.arange(10), 30)
    y = rng.integers(0, 3, len(subj))
    perfect = metrics.bootstrap_subject_ci(y, y, subj, 3, 100)
    assert perfect["accuracy_ci"] == [1.0, 1.0]
    pred = np.where(rng.random(len(y)) < 0.7, y, (y + 1) % 3)
    a = metrics.bootstrap_subject_ci(y, pred, subj, 3, 300, seed=1)
    b = metrics.bootstrap_subject_ci(y, pred, subj, 3, 300, seed=1)
    assert a == b and a["accuracy_ci"][0] < a["accuracy"] < a["accuracy_ci"][1]
    assert 0.0 < a["accuracy_ci"][1] - a["accuracy_ci"][0] < 0.2
    two = metrics.bootstrap_subject_ci(y, np.stack([pred, y]), subj, 3, 50)   # mean over archs
    assert two["accuracy"] == pytest.approx((a["accuracy"] + 1.0) / 2)


def test_search_val_split_is_disjoint_and_default_is_unchanged():
    subs = list(range(20))
    base = data.split_subjects(subs, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=3)
    assert set(base) == {"train", "val", "test"}
    sv = data.split_subjects(subs, {"train": 0.6, "val": 4, "test": 4, "search_val": 3}, seed=3)
    assert set(sv) == {"train", "val", "test", "search_val"} and len(sv["search_val"]) == 3
    names = list(sv)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(sv[a]) & set(sv[b])
    assert sum(len(v) for v in sv.values()) == 20 or len(sv["train"]) == 12   # explicit train count of 12
    with pytest.raises(ValueError):
        data.split_subjects(subs, {"val": 4, "test": 4, "search_val": -1})
    with pytest.raises(ValueError):
        data.split_subjects(subs, {"val": 4, "test": 4, "search_val": 1.5})


def _prep(tmp_path, n_sv, seed=0):
    from test_ofa_provenance import _synthetic_source
    src = tmp_path / "src.npz"
    if not src.exists():
        _synthetic_source(src)
    cfg = {"data": {"source_npz": str(src)}, "split": {"train": 6, "val": 2, "test": 2, "seed": seed,
                                                       "search_val_subjects": n_sv},
           "output": {"out_dir": str(tmp_path / "windows")}}
    return cli.prepare_data(cfg)


def test_prepare_data_search_val_files_manifest_and_training(tmp_path):
    rep = _prep(tmp_path, 2)
    d = tmp_path / "windows"
    assert (d / "windows_search_val.npz").is_file() and rep["splits"]["search_val"]["n_subjects"] == 2
    man = json.loads((d / data.MANIFEST_NAME).read_text())
    assert set(man["npz_sha256"]) == {"train", "val", "test", "search_val"}
    allsub = [set(v) for v in man["subjects"].values()]
    assert sum(len(s) for s in allsub) == len(set().union(*allsub)) == 12
    cfg = {"seed": 1, "device": "cpu", "batch_size": 32, "data": {"dir": str(d)}, "search_space": dict(SPACE),
           "run": {"out_dir": str(tmp_path / "runs"), "id": "sv"}, "stages": [dict(STAGES[0])],
           "test": {"ledger": str(tmp_path / "l.jsonl")}}
    m = train.train_supernet(cfg)
    assert set(m["data_identity"]["subjects"]) == {"train", "val", "test", "search_val"}
    assert m["data_identity"]["subjects"]["search_val"] == man["subjects"]["search_val"]
    assert len(train.load_search_val(cfg)) > 0
    assert train.evaluate_checkpoint(tmp_path / "runs" / "sv" / "supernet_best.pt", ["max"], cfg)["results"]
    _prep(tmp_path, 0)                                              # stale search_val file and entry removed
    assert not (d / "windows_search_val.npz").exists()
    assert "search_val" not in json.loads((d / data.MANIFEST_NAME).read_text())["subjects"]
    with pytest.raises(FileNotFoundError):
        train.load_search_val(cfg)


# ------------------------------------------------------------------------------------ (5) standalone baselines
def test_standalone_epochs_variants():
    cfg = train.resolve_config({"stages": [dict(s) for s in STAGES], "sandwich": {"k_random": 2}})
    # sandwich sizes: stage 0 -> 1 pass; later stages -> max + min + 2 random = 4 passes
    spe = 3
    e, p = train.standalone_epochs(cfg, spe)
    assert e == 9 and p["supernet_passes"] == spe * (1 * 1 + 4 * 8) and p["standalone_passes"] == spe * 9
    cfg["standalone"]["variant"] = "compute_matched"
    e, p = train.standalone_epochs(cfg, spe)
    assert e == 33 and p["standalone_passes"] == p["supernet_passes"]
    cfg["sandwich"]["k_random"] = 0
    assert train.standalone_epochs(cfg, 5)[0] == 1 + 2 * 8
    cfg["standalone"]["epochs"] = 7
    assert train.standalone_epochs(cfg, 5)[0] == 7                  # explicit override wins


def test_standalone_variants_end_to_end_and_kd_teacher(env, monkeypatch):
    cfg, tmp = env
    train.train_supernet(cfg)
    teacher = tmp / "runs" / "r1" / "teacher.pt"
    # ce_only: no teacher, no KD
    seen = []
    orig = train.kd_loss
    monkeypatch.setattr(train, "kd_loss", lambda s, t, y, a, T: seen.append(t is not None) or orig(s, t, y, a, T))
    base = _rid(cfg, "ce", standalone={"epochs": 2})
    m = train.train_standalone(base, "min")
    assert m["variant"] == "ce_only" and m["teacher"] is None and not any(seen) and seen
    # compute_matched: epochs = ceil(passes / steps)
    mm = train.train_standalone(_rid(cfg, "cm"), "min", variant="compute_matched")
    assert mm["epochs"] == 33 and mm["passes"]["standalone_passes"] == mm["passes"]["supernet_passes"] == 99 * 1
    # with_kd needs a teacher
    with pytest.raises(ValueError, match="teacher"):
        train.train_standalone(_rid(cfg, "kd0", standalone={"epochs": 1}), "min", variant="with_kd")
    seen.clear()
    mk = train.train_standalone(_rid(cfg, "kd", standalone={"epochs": 2}), "min", variant="with_kd", teacher=teacher)
    assert all(seen) and seen
    assert mk["teacher"]["kind"] == "supernet" and 0 <= mk["teacher_val"]["accuracy"] <= 1
    with open(tmp / "runs" / "kd" / "history.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert all(float(r["teacher_val_acc"]) == pytest.approx(mk["teacher_val"]["accuracy"]) for r in rows)
    ck = checkpoint.load_checkpoint(tmp / "runs" / "kd" / "standalone_best.pt")
    assert ck["variant"] == "with_kd" and ck["teacher"]["sha256"]
    assert "n_boot" in mk["best_val_ci"] and mk["class_support"]["val"]


def test_standalone_teacher_trained_on_other_data_is_refused(env):
    cfg, tmp = env
    train.train_supernet(cfg)
    teacher = tmp / "runs" / "r1" / "teacher.pt"
    ck = checkpoint.load_checkpoint(teacher)
    ck["data_identity"]["npz_sha256"]["train"] = "0" * 64
    bad = tmp / "bad_teacher.pt"
    checkpoint.save_checkpoint(bad, ck)
    with pytest.raises(provenance.DataMismatchError, match="teacher"):
        train.train_standalone(_rid(cfg, "x", standalone={"epochs": 1}), "min", variant="with_kd", teacher=bad)


def test_standalone_init_is_the_supernet_slice(env, monkeypatch):
    cfg, _ = env
    sp = SearchSpace(**SPACE)
    captured = {}

    class _Stop(Exception):
        """Abort train_standalone right after capturing the initial weights."""

    def _capture_and_stop(**kw):
        captured["init"] = {k: v.clone() for k, v in kw["model"].state_dict().items()}
        raise _Stop

    monkeypatch.setattr(train, "_train_epochs", _capture_and_stop)
    for init in ("supernet_slice", "default"):
        captured.clear()
        with pytest.raises(_Stop):
            train.train_standalone(_rid(cfg, "i" + init, standalone={"init": init, "epochs": 1}), "min")
        torch.manual_seed(cfg["seed"])
        ref = extract_subnet(ElasticSupernet(sp), sp.min_arch()).state_dict()
        same = all(torch.equal(captured["init"][k], ref[k]) for k in ref)
        assert same == (init == "supernet_slice")


# ------------------------------------------------------------------------------------------- (6) KD cleanup
def test_teacher_logits_once_per_batch_and_kd_skipped_in_stage0(env, monkeypatch):
    cfg, _ = env
    sp = SearchSpace(**SPACE)
    calls, forwards, kd = [], [], []
    orig_fn, orig_kd, orig_fw = train._teacher_logits_fn, train.kd_loss, ElasticSupernet.forward

    def spy_fn(teacher, space, amp):
        f = orig_fn(teacher, space, amp)
        return lambda xb: calls.append(1) or f(xb)

    def spy_fw(self, x, arch=None):
        if self.training:
            forwards.append(arch)
        return orig_fw(self, x, arch)

    monkeypatch.setattr(train, "_teacher_logits_fn", spy_fn)
    monkeypatch.setattr(train, "kd_loss", lambda s, t, y, a, T: kd.append(t is not None) or orig_kd(s, t, y, a, T))
    monkeypatch.setattr(ElasticSupernet, "forward", spy_fw)
    m = train.train_supernet(cfg)
    steps = 3                                                       # 96 windows / batch 32
    assert len(calls) == steps * 8                                  # stages 1-4: 8 epochs, ONE teacher call per step
    assert len(kd) == len(forwards)
    assert kd[:steps] == [False] * steps and forwards[:steps] == [sp.max_arch()] * steps   # stage 0: CE only
    later = list(zip(forwards[steps:], kd[steps:]))
    assert later and all((t == (a != sp.max_arch())) for a, t in later)   # apply_to_max=false: max arch is CE only
    assert m["kd"]["apply_to_max"] is False


def test_apply_to_max_switch(env, monkeypatch):
    cfg, _ = env
    sp = SearchSpace(**SPACE)
    forwards, kd = [], []
    orig_kd, orig_fw = train.kd_loss, ElasticSupernet.forward
    monkeypatch.setattr(train, "kd_loss", lambda s, t, y, a, T: kd.append(t is not None) or orig_kd(s, t, y, a, T))
    monkeypatch.setattr(ElasticSupernet, "forward",
                        lambda self, x, arch=None: (forwards.append(arch) if self.training else None,
                                                    orig_fw(self, x, arch))[1])
    train.train_supernet({**cfg, "kd": {"apply_to_max": True}})
    later = list(zip(forwards[3:], kd[3:]))
    assert all(t for _, t in later) and any(a == sp.max_arch() for a, _ in later)


def test_teacher_is_frozen_eval_and_unchanged_after_later_stages(env):
    cfg, tmp = env
    m = train.train_supernet(cfg)
    t = m["teacher"]
    assert t["sha256_start"] == t["sha256_end"] and t["training"] is False and t["requires_grad_any"] is False
    assert 0 <= t["val"]["accuracy"] <= 1
    run = tmp / "runs" / "r1"
    final = checkpoint.load_checkpoint(run / "supernet_last.pt")
    assert checkpoint.state_sha256(final["model"]) != t["sha256_start"]    # the student moved on, the teacher did not
    assert checkpoint.state_sha256(final["teacher_model"]) == t["sha256_start"]
    assert checkpoint.state_sha256(checkpoint.load_checkpoint(run / "teacher.pt")["model"]) == t["sha256_start"]


# ------------------------------------------------------------------------------- (8) seeds, resume, last.pt
def test_global_seeding_and_env_recorded(env):
    train.seed_everything(123)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    train.seed_everything(123)
    assert a == (random.random(), np.random.rand(), torch.rand(1).item())
    cfg, _ = env
    m = train.train_supernet({**cfg, "stages": [dict(STAGES[0])]})
    assert m["env"]["torch"] == str(torch.__version__) and m["env"]["device"] == "cpu" and m["seed"] == 5


def test_last_checkpoint_each_stage_and_resume_reproduces_uninterrupted_run(env):
    cfg, tmp = env
    train.train_supernet(_rid(cfg, "full"))
    part = _rid(cfg, "part", stages=[dict(s) for s in STAGES[:2]])
    train.train_supernet(part)
    last = tmp / "runs" / "part" / "supernet_last.pt"
    ck = checkpoint.load_checkpoint(last)
    assert ck["stage"] == 1 and ck["epoch"] == 3 and len(ck["history"]) == 3
    m = train.train_supernet(_rid(cfg, "ignored"), resume=last)       # all 5 stages, continues in the part dir
    assert Path(m["run_dir"]) == last.parent
    assert not (tmp / "runs" / "ignored").exists()
    full = (tmp / "runs" / "full" / "history.csv").read_text()
    assert (tmp / "runs" / "part" / "history.csv").read_text() == full
    assert checkpoint.load_checkpoint(last)["stage"] == 4
    a = checkpoint.load_checkpoint(tmp / "runs" / "full" / "supernet_last.pt")["model"]
    b = checkpoint.load_checkpoint(last)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resume_refuses_changed_config_or_data(env):
    cfg, tmp = env
    train.train_supernet(_rid(cfg, "p", stages=[dict(s) for s in STAGES[:2]]))
    last = tmp / "runs" / "p" / "supernet_last.pt"
    with pytest.raises(ValueError, match="config key 'seed'"):
        train.train_supernet({**cfg, "seed": 99}, resume=last)
    changed = [dict(s) for s in STAGES]
    changed[1]["epochs"] = 5
    with pytest.raises(ValueError, match="completed stages"):
        train.train_supernet({**cfg, "stages": changed}, resume=last)
    d = Path(cfg["data"]["dir"])
    ds = data.load_npz(d / "windows_val.npz")
    ds.X = ds.X + 0.5
    data.save_npz(d / "windows_val.npz", ds)
    data.write_manifest(d, 0)
    with pytest.raises(provenance.DataMismatchError, match="resume"):
        train.train_supernet(cfg, resume=last)


def test_seeds_aggregate_and_cli(env, capsys):
    cfg, tmp = env
    one = {**cfg, "stages": [dict(STAGES[0])], "run": {**cfg["run"], "id": "multi"}}
    agg = train.train_supernet_seeds(one, [1, 2, 3])
    assert agg["seeds"] == [1, 2, 3] and len(agg["runs"]) == 3
    for s in (1, 2, 3):
        assert (tmp / "runs" / f"multi-seed{s}" / "metrics.json").is_file()
    vals = agg["metrics"]["val_acc_max"]["values"]
    assert agg["metrics"]["val_acc_max"]["mean"] == pytest.approx(np.mean(vals))
    assert agg["metrics"]["val_acc_max"]["std"] == pytest.approx(np.std(vals, ddof=1))
    on_disk = json.loads((tmp / "runs" / "multi-aggregate" / "aggregate.json").read_text())
    assert on_disk["metrics"]["val_acc_mean"]["values"] == agg["metrics"]["val_acc_mean"]["values"]
    seeds_best = [json.loads((tmp / "runs" / f"multi-seed{s}" / "metrics.json").read_text())["best"]["val_acc_max"]
                  for s in (1, 2, 3)]
    assert seeds_best == vals
    cp = tmp / "t.yaml"
    cp.write_text(yaml.safe_dump({**one, "run": {**one["run"], "id": "viacli"}}))
    assert cli.main(["train-supernet", "--config", str(cp), "--seeds", "4", "5"]) == 0
    assert "aggregate over seeds [4, 5]" in capsys.readouterr().out
    assert (tmp / "runs" / "viacli-aggregate" / "aggregate.json").is_file()


# ------------------------------------------------------------------------------------ (9) optimiser groups
def test_no_weight_decay_on_norm_bias_and_pos(env, monkeypatch):
    sp = SearchSpace(**SPACE)
    net = ElasticSupernet(sp)
    groups = train.param_groups(net, 0.01)
    decay = {id(p) for p in groups[0]["params"]}
    nodecay = {id(p) for p in groups[1]["params"]}
    assert groups[0]["weight_decay"] == 0.01 and groups[1]["weight_decay"] == 0.0 and not decay & nodecay
    for name, p in net.named_parameters():
        want_nodecay = name.endswith("bias") or ".ln" in name or name.startswith("norm") or name == "pos"
        assert (id(p) in nodecay) == want_nodecay, name
    assert id(net.stem.weight) in decay and id(net.blocks[0].attn.q.weight) in decay
    assert len(decay) + len(nodecay) == len(list(net.parameters()))
    cfg, _ = env
    made = []
    orig = torch.optim.AdamW
    monkeypatch.setattr(torch.optim, "AdamW", lambda groups, **k: made.append([g["weight_decay"] for g in groups])
                        or orig(groups, **k))
    train.train_supernet({**cfg, "stages": [dict(STAGES[0])]})
    assert made == [[0.01, 0.0]]


def test_lr_logged_per_epoch(env):
    cfg, tmp = env
    st = [{"name": "s0", "epochs": 3, "lr": 1e-2, "warmup_epochs": 1, "elastic": []}]
    train.train_supernet({**cfg, "stages": st})
    rows = list(csv.DictReader(open(tmp / "runs" / "r1" / "history.csv", encoding="utf-8")))
    fn = train._lr_lambda(9, 3)
    expect = [np.mean([1e-2 * fn(s) for s in range(e * 3, e * 3 + 3)]) for e in range(3)]
    assert [float(r["lr"]) for r in rows] == pytest.approx(expect)
    assert len({r["lr"] for r in rows}) == 3


# ------------------------------------------------------------------------------------------- (10) metrics
def test_classification_metrics_missing_class_matches_sklearn():
    y = np.array([0, 0, 1, 1, 1, 0])
    pred = np.array([0, 1, 1, 1, 0, 0])
    m = train.classification_metrics(y, pred, 3)                    # class 2 never occurs
    assert m["per_class_recall"][2] is None and m["per_class_support"] == [3, 3, 0]
    assert m["per_class_precision"][2] is None and m["per_class_f1"][2] == 0.0
    assert m["macro_f1"] == pytest.approx(np.mean(m["per_class_f1"]))
    assert m["macro_f1"] < (m["per_class_f1"][0] + m["per_class_f1"][1]) / 2     # absent class lowers the mean
    sk = pytest.importorskip("sklearn.metrics")
    assert m["macro_f1"] == pytest.approx(sk.f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))
    assert m["accuracy"] == pytest.approx(sk.accuracy_score(y, pred))
    rec = sk.recall_score(y, pred, labels=[0, 1], average=None)
    assert m["per_class_recall"][:2] == pytest.approx(list(rec))
    # a predicted-but-absent class
    m2 = train.classification_metrics(y, np.array([2, 2, 1, 1, 1, 0]), 3)
    assert m2["macro_f1"] == pytest.approx(sk.f1_score(y, [2, 2, 1, 1, 1, 0], labels=[0, 1, 2], average="macro",
                                                       zero_division=0))
    assert m2["per_class_recall"][2] is None and m2["per_class_precision"][2] == 0.0


def test_nan_recall_is_null_in_json_and_support_logged(env):
    m = train.classification_metrics(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    assert json.loads(checkpoint.dumps(m))["per_class_recall"][2] is None
    cfg, tmp = env
    met = train.train_supernet({**cfg, "stages": [dict(STAGES[0])]})
    raw = (tmp / "runs" / "r1" / "metrics.json").read_text()
    assert "NaN" not in raw and met["class_support"]["train"] and sum(met["class_support"]["val"]) == 40
    rep = train.evaluate_checkpoint(tmp / "runs" / "r1" / "supernet_best.pt", ["max"], cfg)
    r = json.loads((tmp / "runs" / "r1" / "test_results.json").read_text())["results"][0]
    assert len(r["per_class_support"]) == 3 and sum(r["per_class_support"]) == rep["n_test"]
    md = train.results_markdown({**rep, "results": [{**rep["results"][0], "per_class_recall": [None, 0.5, 1.0]}]})
    assert "n/a" in md


# ------------------------------------------------------------------------------------ (11) augmentation
def test_shift_is_crop_pad_not_circular():
    x = torch.arange(1, 13, dtype=torch.float32).reshape(1, 12, 1).repeat(6, 1, 2)
    out = train.augment(x, torch.Generator().manual_seed(0), max_shift=3)
    seen = set()
    for i in range(6):
        nz = (out[i, :, 0] != 0)
        s = 0 if nz.all() else (int(torch.argmax(nz.int())) if out[i, 0, 0] == 0 else -int((~nz).sum()))
        seen.add(s)
        ref = torch.zeros(12)
        if s >= 0:
            ref[s:] = x[i, :12 - s, 0]
        else:
            ref[:s] = x[i, -s:, 0]
        assert torch.equal(out[i, :, 0], ref) and torch.equal(out[i, :, 1], ref)
    assert len(seen) > 1                                           # different windows get different shifts


def test_channel_gain_jitter_and_rotation():
    g = lambda s: torch.Generator().manual_seed(s)  # noqa: E731
    x = torch.rand(64, 20, 8) + 0.5
    j = train.augment(x, g(1), gain_jitter=0.3)
    ratio = j / x
    assert torch.allclose(ratio, ratio[:, :1, :].expand_as(ratio), atol=1e-5)    # constant over time per window+channel
    assert ratio[:, 0, :].std() > 0.1 and ratio.min() > 0                         # varies over windows and channels
    assert (ratio[:, 0, :].std(dim=1) > 0).all()
    assert torch.equal(train.augment(x, g(1), channel_rotation=0), x)
    r = train.augment(x, g(2), channel_rotation=1)
    used = set()
    for i in range(len(x)):
        for k in (-1, 0, 1):
            if torch.equal(r[i], torch.roll(x[i], shifts=-k, dims=1)):
                used.add(k)
                break
        else:
            raise AssertionError("window is not a cyclic channel shift by -1/0/1")
    assert used == {-1, 0, 1}
    assert train.augment(x, g(3), channel_rotation=2).shape == x.shape


def test_augment_flags_reach_the_loop(env, monkeypatch):
    cfg, _ = env
    kw = []
    orig = train.augment
    monkeypatch.setattr(train, "augment", lambda x, gen, *a, **k: kw.append(a) or orig(x, gen, *a, **k))
    train.train_supernet({**cfg, "stages": [dict(STAGES[0])],
                          "augment": {"gain_jitter": 0.2, "channel_rotation": 1, "max_shift": 2}})
    assert kw and all(a[3:] == (0.2, 1) and a[2] == 2 for a in kw)


# ------------------------------------------------------------------------- (12) determinism, AMP, CUDA smoke
def test_determinism_with_dataloader_workers(env):
    cfg, tmp = env
    one = {**cfg, "stages": [dict(STAGES[0])]}
    def run(nw, rid):
        # Windows/CPython flake under heavy CPU load: a spawned DataLoader worker can die in
        # multiprocessing.Queue.get (WinError 6 on sem.release), which is an OS-level worker crash and
        # not a training result. Retry only that error, from a clean run dir; the history comparison
        # below stays exact.
        for attempt in range(4):
            shutil.rmtree(tmp / "runs" / rid, ignore_errors=True)
            try:
                return train.train_supernet(_rid({**one, "num_workers": nw}, rid))
            except RuntimeError as e:
                if "DataLoader worker" not in str(e) or attempt == 3:
                    raise

    run(0, "w0")
    run(2, "w2a")
    run(2, "w2b")
    h = {k: (tmp / "runs" / k / "history.csv").read_text() for k in ("w0", "w2a", "w2b")}
    assert h["w2a"] == h["w2b"] == h["w0"]


class _FakeScaler:
    log: list = []

    def __init__(self, *a, **k):
        _FakeScaler.log.append("init")

    def scale(self, loss):
        _FakeScaler.log.append("scale")
        return loss

    def unscale_(self, opt):
        _FakeScaler.log.append("unscale")

    def step(self, opt):
        _FakeScaler.log.append("step")

    def update(self):
        _FakeScaler.log.append("update")


def test_amp_wrapper_logic_without_cuda(monkeypatch):
    cpu = torch.device("cpu")
    a = train._Amp(train.resolve_config({"amp": {"enabled": True, "dtype": "fp16"}}), cpu)
    assert a.on is False and a.scaler is None and a.dtype == torch.float16
    with a.ctx():                                                   # no-op autocast on CPU
        assert (torch.ones(2) * 2).dtype == torch.float32
    w = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([w], lr=1.0)
    a.backward((w * 3).sum())
    a.step(opt, [w], clip=1.0)
    assert torch.allclose(w, torch.ones(2) - 1.0 / 2 ** 0.5, atol=1e-5)   # clipped to norm 1
    monkeypatch.setattr(torch.amp, "GradScaler", _FakeScaler)
    cuda = torch.device("cuda")
    f16 = train._Amp(train.resolve_config({"amp": {"enabled": True, "dtype": "fp16"}}), cuda)
    b16 = train._Amp(train.resolve_config({"amp": {"enabled": True, "dtype": "bf16"}}), cuda)
    off = train._Amp(train.resolve_config({"amp": {"enabled": False}}), cuda)
    assert f16.on and f16.dtype == torch.float16 and isinstance(f16.scaler, _FakeScaler)
    assert b16.on and b16.dtype == torch.bfloat16 and b16.scaler is None and not off.on and off.scaler is None
    _FakeScaler.log.clear()
    f16.backward(w.sum())
    f16.step(opt, [w], clip=1.0)
    assert _FakeScaler.log == ["scale", "unscale", "step", "update"]   # unscale before clipping, then step/update
    with pytest.raises(ValueError):
        train.resolve_config({"amp": {"dtype": "fp32"}})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_cuda_amp_smoke(env, dtype):
    cfg, _ = env
    m = train.train_supernet({**cfg, "device": "cuda", "amp": {"enabled": True, "dtype": dtype},
                              "stages": [dict(STAGES[0]), dict(STAGES[1])]})
    assert m["amp"] is True and m["env"]["device"].startswith("cuda") and np.isfinite(m["final"]["train_loss"])
