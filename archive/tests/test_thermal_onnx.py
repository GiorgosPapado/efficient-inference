# ruff: noqa: E402  (imports follow pytest.importorskip)
"""ONNX-level tests on a tiny hand-built graph (skipped without onnx / onnxruntime / pillow)."""
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("PIL")

from onnx import TensorProto, helper, numpy_helper

from thermal_detection.benchmark import benchmark_model
from thermal_detection.evaluate import compare_variants, load_eval_samples, make_ort_runner
from thermal_detection.export import add_nms_to_graph, check_onnx
from thermal_detection.quantize import ImageCalibrationReader, calibration_paths, quantize_int8
from thermal_helpers import make_yolo_dataset

SIZE = 32
A = 4  # anchors in the toy model


def toy_model(path):
    """images (1,3,S,S) -> boxes (1,A,4) fixed, scores (1,A) from the mean brightness (constant per anchor)."""
    boxes = np.array([[[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9], [0, 0, 1, 1]]], np.float32)
    w = numpy_helper.from_array(np.array([[0.9, 0.8, 0.7, 0.1]], np.float32), "w")
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["gap"]),
        helper.make_node("ReduceMean", ["gap"], ["m"], axes=[1], keepdims=1),
        helper.make_node("Flatten", ["m"], ["m2"]),
        helper.make_node("Mul", ["m2", "w"], ["raw"]),
        helper.make_node("Sigmoid", ["raw"], ["scores"]),
        helper.make_node("Identity", ["boxes_c"], ["boxes"]),
    ]
    g = helper.make_graph(
        nodes, "toy",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, A, 4]),
         helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, A])],
        [w, numpy_helper.from_array(boxes, "boxes_c")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(path))
    return path


@pytest.fixture()
def toy(tmp_path):
    return toy_model(tmp_path / "toy.onnx")


def test_check_onnx(toy):
    info = check_onnx(toy)
    assert info["opset"] == 17 and info["outputs"] == ["boxes", "scores"]
    assert info["inputs"][0][1] == [1, 3, SIZE, SIZE]


def test_nms_graph_matches_numpy_decode(toy, tmp_path):
    nms_path = add_nms_to_graph(toy, tmp_path / "toy_nms.onnx", iou=0.5, score=0.01, max_det=10)
    x = np.full((1, 3, SIZE, SIZE), 0.5, np.float32)
    plain, _ = make_ort_runner(toy)
    with_nms, sess = make_ort_runner(nms_path)
    assert with_nms.has_nms and [o.name for o in sess.get_outputs()][-1] == "selected"
    from thermal_detection.postprocess import decode

    b0, s0 = decode(*plain(x), conf_thr=0.01, iou_thr=0.5, max_det=10)
    b1, s1 = with_nms(x)
    np.testing.assert_allclose(np.sort(s0), np.sort(s1), atol=1e-6)
    assert len(b1) == len(b0) == 3  # the 0.12-shifted duplicate of box 0 is suppressed


def test_evaluate_variants_and_delta(toy, tmp_path):
    root = make_yolo_dataset(tmp_path / "ds")
    samples = load_eval_samples(root, "test", None)
    r1, _ = make_ort_runner(toy)
    r2, _ = make_ort_runner(toy)
    ev = {"conf_thr": 0.01, "iou_thr": 0.5, "max_det": 10}
    res = compare_variants({"a": r1, "b": r2}, samples, SIZE, ev)
    assert res["a"]["images"] == 4 and res["a"]["gt_boxes"] == 3
    assert res["b"]["delta_AP50_vs_a"] == pytest.approx(0.0)


def test_benchmark_records_actual_providers(toy):
    row = benchmark_model(toy, SIZE, "CPUExecutionProvider", warmup=1, repeats=5)
    assert row["providers"] == ["CPUExecutionProvider"]
    assert row["batch"] == 1 and row["image_size"] == SIZE and row["n"] == 5
    assert row["median_ms"] <= row["p95_ms"] and row["hardware"]
    # asking for an unavailable provider silently falls back to CPU and the row says so
    row = benchmark_model(toy, SIZE, "CUDAExecutionProvider", warmup=0, repeats=1)
    assert "CPUExecutionProvider" in row["providers"]


def test_static_int8_quantisation_of_a_conv_model(tmp_path):
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.normal(size=(4, 3, 3, 3)).astype(np.float32), "cw")
    nodes = [
        helper.make_node("Conv", ["images", "cw"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["boxes"]),
    ]
    g = helper.make_graph(
        nodes, "conv",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, 4, SIZE, SIZE])], [w],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    src = tmp_path / "conv.onnx"
    onnx.save(m, str(src))
    root = make_yolo_dataset(tmp_path / "ds")
    reader = ImageCalibrationReader(calibration_paths(root, 4), SIZE, "images")
    out = quantize_int8(src, tmp_path / "conv_int8.onnx", reader)
    ops = {n.op_type for n in onnx.load(str(out)).graph.node}
    assert "QuantizeLinear" in ops and "DequantizeLinear" in ops
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"images": np.full((1, 3, SIZE, SIZE), 0.5, np.float32)})[0]
    assert y.shape == (1, 4, SIZE, SIZE)
