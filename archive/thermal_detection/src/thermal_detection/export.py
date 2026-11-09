"""ONNX export with a fixed input size, opset 17, with or without an in-graph NMS node."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def add_nms_to_graph(model_path: str | Path, out_path: str | Path, iou: float, score: float, max_det: int) -> Path:
    """Append an ONNX ``NonMaxSuppression`` node (single class) to a model with ``boxes``/``scores`` outputs.

    Adds a third output ``selected`` (K, 3) of (batch, class, box_index); decode it with
    :func:`thermal_detection.postprocess.decode_nms_output`.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(model_path))
    g = m.graph
    consts = {
        "nms_max": numpy_helper.from_array(np.array([max_det], np.int64), "nms_max"),
        "nms_iou": numpy_helper.from_array(np.array([iou], np.float32), "nms_iou"),
        "nms_score": numpy_helper.from_array(np.array([score], np.float32), "nms_score"),
    }
    g.initializer.extend(consts.values())
    g.node.extend(
        [
            helper.make_node("Unsqueeze", ["scores", "nms_axes"], ["scores_c"], name="nms_unsq"),
            helper.make_node(
                "NonMaxSuppression",
                ["boxes", "scores_c", "nms_max", "nms_iou", "nms_score"],
                ["selected"],
                name="nms",
            ),
        ]
    )
    g.initializer.append(numpy_helper.from_array(np.array([1], np.int64), "nms_axes"))
    g.output.append(helper.make_tensor_value_info("selected", TensorProto.INT64, ["K", 3]))
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))
    return Path(out_path)


def export_onnx(wrapper, out_path: str | Path, input_size: int, opset: int = 17) -> Path:
    """Export a fixed-shape (1, 3, S, S) wrapper to ONNX using the TorchScript exporter."""
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, input_size, input_size)
    kwargs: dict[str, Any] = {
        "input_names": ["images"],
        "output_names": ["boxes", "scores"],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(wrapper, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(wrapper, dummy, str(out_path), **kwargs)
    return out_path


def check_onnx(path: str | Path) -> dict[str, Any]:
    import onnx

    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    ins = [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
    return {
        "path": str(path),
        "opset": max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")),
        "inputs": ins,
        "outputs": [o.name for o in m.graph.output],
        "size_mb": Path(path).stat().st_size / 1e6,
    }
