"""Importance-based reordering: function preservation, sortedness, subnet extraction, training integration."""
import random

import pytest

torch = pytest.importorskip("torch")

from ofa_helpers import SPACE, STAGES  # noqa: E402
from ofa_transformer import checkpoint, reorder, train  # noqa: E402
from ofa_transformer.elastic import SearchSpace  # noqa: E402
from ofa_transformer.export import extract_subnet  # noqa: E402
from ofa_transformer.supernet import ElasticSupernet  # noqa: E402


def _net(seed=0):
    sp = SearchSpace(**SPACE)
    torch.manual_seed(seed)
    net = ElasticSupernet(sp)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():                       # make importances distinct and 1-D params non-trivial
        for p in net.parameters():
            p.mul_(torch.exp(torch.randn(p.shape, generator=g)))
            if p.dim() == 1:
                p.add_(torch.randn(p.shape, generator=g) * 0.1)
    return sp, net.eval()


def _x(sp, n=16, seed=3):
    return torch.randn(n, sp.input_len, sp.in_channels, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("use_batch", [False, True])
def test_full_network_output_unchanged_by_reordering(use_batch):
    sp, net = _net()
    x = _x(sp)
    with torch.no_grad():
        before = net(x, sp.max_arch())
        info = reorder.reorder_by_importance(net, x if use_batch else None)
        after = net(x, sp.max_arch())
    assert (before - after).abs().max() < 1e-5
    moved = sum(int(a != b) for a, b in zip(info["channels"], range(len(info["channels"]))))
    assert moved > 0 and any(o != sorted(o) for o in info["heads"] + info["ffn"])   # not a no-op


def test_importance_is_sorted_after_reordering():
    sp, net = _net(1)
    x = _x(sp)
    reorder.reorder_by_importance(net, None)
    ci = reorder.channel_importance(net)
    assert torch.all(ci[:-1] >= ci[1:] - 1e-6)
    for i in range(sp.max_layers):
        hi, fi = reorder.head_importance(net, i), reorder.ffn_importance(net, i)
        assert torch.all(hi[:-1] >= hi[1:] - 1e-6) and torch.all(fi[:-1] >= fi[1:] - 1e-6)
    sp, net = _net(1)
    reorder.reorder_by_importance(net, x)
    acts = reorder.ffn_activation_means(net, x)
    for i in range(sp.max_layers):
        fi = reorder.ffn_importance(net, i, acts[i])
        assert torch.all(fi[:-1] >= fi[1:] - 1e-5)


def test_first_n_keeps_the_most_important_and_subnets_match_slices():
    sp, net = _net(2)
    x = _x(sp)
    before = reorder.channel_importance(net)
    reorder.reorder_by_importance(net, x)
    after = reorder.channel_importance(net)
    k = sp.d_model_choices[0]
    assert after[:k].sum() >= before[:k].sum()
    rng = random.Random(0)
    archs = [sp.min_arch(), sp.max_arch()] + [sp.random_arch(rng) for _ in range(12)]
    with torch.no_grad():
        for a in archs:
            sub = extract_subnet(net, a).eval()
            assert (sub(x) - net(x, a)).abs().max() < 1e-5


def test_reorder_is_idempotent():
    sp, net = _net(3)
    reorder.reorder_by_importance(net, None)
    w = {k: v.clone() for k, v in net.state_dict().items()}
    info = reorder.reorder_by_importance(net, None)
    assert info["channels"] == list(range(sp.max_d_model))
    assert all(torch.equal(w[k], v) for k, v in net.state_dict().items())


def test_training_reorders_after_stage0_and_teacher_is_reordered_net(env):
    cfg, tmp = env
    m = train.train_supernet({**cfg, "reorder": {"n_windows": 64}})
    r = m["reorder"]
    assert r["enabled"] is True and r["max_abs_output_change"] < 1e-4 and "channels" not in r
    run = tmp / "runs" / "r1"
    teacher = checkpoint.load_checkpoint(run / "teacher.pt")
    assert checkpoint.state_sha256(teacher["model"]) == m["teacher"]["sha256_start"]
    last = checkpoint.load_checkpoint(run / "supernet_last.pt")
    assert last["reorder"]["enabled"] is True and "channels" in last["reorder"]


def test_reorder_switch_off_is_the_ablation(env, monkeypatch):
    cfg, tmp = env
    calls = []
    orig = reorder.reorder_by_importance
    monkeypatch.setattr(train, "reorder_by_importance", lambda *a, **k: calls.append(1) or orig(*a, **k))
    m = train.train_supernet({**cfg, "reorder": {"enabled": False}})
    assert calls == [] and m["reorder"] == {"enabled": False}
    m2 = train.train_supernet({**cfg, "run": {**cfg["run"], "id": "on"}})
    assert calls == [1] and m2["reorder"]["enabled"] is True


def test_reordering_does_not_change_stage0_validation_numbers(env):
    cfg, tmp = env
    one = {**cfg, "stages": [dict(STAGES[0])]}
    a = train.train_supernet({**one, "run": {**one["run"], "id": "on"}})
    b = train.train_supernet({**one, "reorder": {"enabled": False}, "run": {**one["run"], "id": "off"}})
    assert a["best"]["val_acc_max"] == b["best"]["val_acc_max"]       # same function after stage 0
