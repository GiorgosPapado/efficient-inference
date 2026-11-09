"""COCO-style average precision for a single class (numpy only).

AP uses the 101-point interpolated precision envelope as in pycocotools. Detections are matched greedily
by descending score to the highest-IoU unmatched ground truth, per image. No crowd / area-range handling.
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between xyxy boxes ``a`` (n,4) and ``b`` (m,4)."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def average_precision(
    detections: list[tuple[np.ndarray, np.ndarray]],
    ground_truth: list[np.ndarray],
    iou_thr: float,
) -> float:
    """AP at one IoU threshold. ``detections[i] = (boxes (n,4), scores (n,))``, ``ground_truth[i] = boxes (m,4)``."""
    if len(detections) != len(ground_truth):
        raise ValueError("detections and ground_truth must have one entry per image")
    n_gt = sum(len(g) for g in ground_truth)
    if n_gt == 0:
        return float("nan")
    scores_all, tp_all = [], []
    for (boxes, scores), gt in zip(detections, ground_truth, strict=True):
        scores = np.asarray(scores, np.float64).reshape(-1)
        order = np.argsort(-scores, kind="stable")
        boxes = np.asarray(boxes).reshape(-1, 4)[order]
        scores = scores[order]
        ious = iou_matrix(boxes, gt)
        taken = np.zeros(len(gt), bool)
        tp = np.zeros(len(boxes), bool)
        for d in range(len(boxes)):
            if len(gt) == 0:
                break
            cand = np.where(taken, -1.0, ious[d])
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                taken[j] = True
                tp[d] = True
        scores_all.append(scores)
        tp_all.append(tp)
    scores_c = np.concatenate(scores_all) if scores_all else np.zeros(0)
    if len(scores_c) == 0:
        return 0.0
    tp_c = np.concatenate(tp_all)[np.argsort(-scores_c, kind="stable")]
    tpc = np.cumsum(tp_c)
    fpc = np.cumsum(~tp_c)
    recall = tpc / n_gt
    precision = tpc / np.maximum(tpc + fpc, 1e-12)
    for i in range(len(precision) - 2, -1, -1):  # monotone envelope
        precision[i] = max(precision[i], precision[i + 1])
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    q = np.array([precision[i] if i < len(precision) else 0.0 for i in idx])
    return float(q.mean())


def coco_ap(detections: list[tuple[np.ndarray, np.ndarray]], ground_truth: list[np.ndarray]) -> dict[str, float]:
    """AP@0.5, AP@0.75 and AP@[.5:.95] (mean over 10 thresholds)."""
    aps = [average_precision(detections, ground_truth, float(t)) for t in IOU_THRESHOLDS]
    return {"AP50": aps[0], "AP75": aps[5], "AP50_95": float(np.mean(aps))}
