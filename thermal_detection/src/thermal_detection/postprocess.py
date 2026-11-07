"""Numpy decoding shared by every model variant (PyTorch, ONNX fp32/fp16/INT8): confidence filter + NMS."""
from __future__ import annotations

import numpy as np

from thermal_detection.metrics import iou_matrix


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy NMS; returns kept indices ordered by descending score."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep: list[int] = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=np.int64)


def decode(
    boxes: np.ndarray,
    scores: np.ndarray,
    conf_thr: float = 0.01,
    iou_thr: float = 0.6,
    max_det: int = 100,
    pre_nms_top_k: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn raw per-anchor ``boxes (A,4)`` xyxy and ``scores (A,)`` into final detections."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    scores = np.asarray(scores, np.float32).reshape(-1)
    mask = scores >= conf_thr
    boxes, scores = boxes[mask], scores[mask]
    if len(scores) > pre_nms_top_k:
        top = np.argsort(-scores, kind="stable")[:pre_nms_top_k]
        boxes, scores = boxes[top], scores[top]
    keep = nms(boxes, scores, iou_thr)[:max_det]
    return boxes[keep], scores[keep]


def decode_nms_output(boxes: np.ndarray, scores: np.ndarray, selected: np.ndarray, max_det: int = 100):
    """Decode a graph that already ran ONNX NonMaxSuppression: ``selected`` rows are (batch, class, box_index)."""
    idx = np.asarray(selected).reshape(-1, 3)[:, 2]
    b = np.asarray(boxes).reshape(-1, 4)[idx]
    s = np.asarray(scores).reshape(-1)[idx]
    order = np.argsort(-s, kind="stable")[:max_det]
    return b[order], s[order]
