"""Torch tests: supernet slicing, standalone extraction, gradients, ONNX parity."""
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ofa_transformer.elastic import ArchConfig, SearchSpace  # noqa: E402
from ofa_transformer.export import count_parameters, export_onnx, extract_subnet  # noqa: E402
from ofa_transformer.supernet import ElasticSupernet  # noqa: E402


def _archs(sp, n=20, seed=0):
    rng = random.Random(seed)
    return [sp.min_arch(), sp.max_arch()] + [sp.random_arch(rng) for _ in range(n - 2)]


@pytest.fixture(scope="module", params=["first", "evenly"])
def setup(request):
    sp = SearchSpace(depth_mode=request.param)
    torch.manual_seed(0)
    net = ElasticSupernet(sp).eval()
    with torch.no_grad():  # non-trivial biases / LN params so slicing errors show
        for p in net.parameters():
            if p.dim() == 1:
                p.normal_(std=0.05)
    return sp, net


def _x(n=4, seed=1):
    return torch.randn(n, 193, 8, generator=torch.Generator().manual_seed(seed))


def test_supernet_size_and_output_shape(setup):
    sp, net = setup
    assert count_parameters(net) < 1_300_000
    assert net(_x()).shape == (4, 6)


def test_sliced_equals_extracted(setup):
    sp, net = setup
    x = _x()
    for arch in _archs(sp):
        with torch.no_grad():
            a, b = net(x, arch), extract_subnet(net, arch).eval()(x)
        assert (a - b).abs().max().item() < 1e-5, arch


def test_param_count_analytic(setup):
    sp, net = setup
    for arch in _archs(sp):
        assert count_parameters(extract_subnet(net, arch)) == sp.count_parameters(arch)
    assert sp.count_parameters(sp.min_arch()) < sp.count_parameters(sp.max_arch()) < 1_300_000


def test_grad_only_in_used_slice():
    sp = SearchSpace()
    net = ElasticSupernet(sp).train()
    arch = ArchConfig(2, 64, (2, 4), (128, 256))
    net(_x(), arch).sum().backward()
    g = net.blocks[0].attn.q.weight.grad
    assert g[:32, :64].abs().sum() > 0
    assert g[32:].abs().sum() == 0 and g[:, 64:].abs().sum() == 0
    f = net.blocks[1].ffn.fc1.weight.grad
    assert f[:256, :64].abs().sum() > 0 and f[256:].abs().sum() == 0 and f[:, 64:].abs().sum() == 0
    assert net.stem.weight.grad[:64].abs().sum() > 0 and net.stem.weight.grad[64:].abs().sum() == 0
    assert net.pos.grad[:, 64:].abs().sum() == 0
    assert net.head.weight.grad[:, 64:].abs().sum() == 0
    for blk in net.blocks[2:]:  # unused layers: no grad (None) or zeros
        assert all(p.grad is None or p.grad.abs().sum() == 0 for p in blk.parameters())


def test_deterministic_given_seed():
    outs = []
    for _ in range(2):
        torch.manual_seed(5)
        net = ElasticSupernet().eval()
        outs.append(net(_x(), SearchSpace().random_arch(9)))
    assert torch.equal(outs[0], outs[1])


def test_invalid_arch_rejected(setup):
    _, net = setup
    with pytest.raises(ValueError):
        net(_x(), ArchConfig(3, 64, (2, 2, 2), (128, 128, 128)))
    with pytest.raises(ValueError):
        extract_subnet(net, ArchConfig(2, 64, (3, 2), (128, 128)))


def test_train_eval_and_dropout():
    sp = SearchSpace(dropout=0.3)
    net = ElasticSupernet(sp)
    x, arch = _x(), sp.max_arch()
    net.eval()
    assert torch.equal(net(x, arch), net(x, arch))
    net.train()
    assert not torch.equal(net(x, arch), net(x, arch))
    sub = extract_subnet(net, arch)
    assert sub.training
    sub.eval()
    assert torch.equal(sub(x), sub(x))
    assert net(x, arch).dtype == torch.float32


def test_onnx_parity(setup, tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    sp, net = setup
    x = _x(3)
    for i, arch in enumerate(_archs(sp, 5, seed=7)):
        sub = extract_subnet(net, arch).eval()
        path = export_onnx(sub, tmp_path / f"m{i}.onnx", sp)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"x": x.numpy()})[0]
        with torch.no_grad():
            ref = sub(x).numpy()
        assert np.abs(got - ref).max() < 1e-4, arch
