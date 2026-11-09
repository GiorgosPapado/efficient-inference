# ruff: noqa: E402  (imports follow pytest.importorskip)
"""Torch-gated tests: random-init SSDLite (no weight download) through the export wrapper and ONNX parity."""
import numpy as np
import pytest

from thermal_detection.train import lr_at


def test_lr_schedule_warmup_then_cosine():
    cfg = {"lr": 1.0, "warmup_epochs": 1}
    assert lr_at(0, 10, cfg, 5) == pytest.approx(0.01)
    assert lr_at(10, 10, cfg, 5) == pytest.approx(1.0)
    assert lr_at(50, 10, cfg, 5) == pytest.approx(0.1)
    assert lr_at(30, 10, cfg, 5) < lr_at(20, 10, cfg, 5)


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from thermal_detection.export import export_onnx
from thermal_detection.models import build_ssdlite, make_export_wrapper, torch_forward

SIZE = 320


@pytest.fixture(scope="module")
def wrapper():
    torch.manual_seed(0)
    return make_export_wrapper(build_ssdlite(1, pretrained=False), SIZE)


def test_wrapper_outputs_normalised_boxes_and_probabilities(wrapper):
    x = np.random.default_rng(0).random((1, 3, SIZE, SIZE), dtype=np.float32)
    boxes, scores = torch_forward(wrapper, x)
    assert boxes.shape[1] == 4 and boxes.shape[0] == scores.shape[0] > 1000
    assert boxes.min() >= 0 and boxes.max() <= 1 and scores.min() >= 0 and scores.max() <= 1


def test_onnx_export_matches_pytorch(wrapper, tmp_path):
    path = export_onnx(wrapper, tmp_path / "m.onnx", SIZE, opset=17)
    x = np.random.default_rng(1).random((1, 3, SIZE, SIZE), dtype=np.float32)
    ref_b, ref_s = torch_forward(wrapper, x)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    b, s = sess.run(None, {"images": x})
    np.testing.assert_allclose(b[0], ref_b, atol=1e-3)
    np.testing.assert_allclose(s[0], ref_s, atol=1e-3)
