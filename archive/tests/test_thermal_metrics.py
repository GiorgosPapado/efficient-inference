import math

import numpy as np
import pytest

from thermal_detection.metrics import average_precision, coco_ap, iou_matrix
from thermal_detection.postprocess import decode, decode_nms_output, nms

GT = np.array([[0.0, 0.0, 1.0, 1.0]])


def det(boxes, scores):
    return (np.array(boxes, float).reshape(-1, 4), np.array(scores, float))


def test_iou_hand_computed():
    a = np.array([[0, 0, 2, 2]])
    b = np.array([[1, 1, 3, 3], [0, 0, 2, 2], [5, 5, 6, 6]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1 / 7, 1.0, 0.0]])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_perfect_detection_is_one():
    assert average_precision([det([[0, 0, 1, 1]], [0.9])], [GT], 0.5) == pytest.approx(1.0)


def test_half_recall_gives_51_of_101_points():
    gts = [np.array([[0, 0, 1, 1]]), np.array([[0, 0, 0.5, 0.5]])]
    dets = [det([[0, 0, 1, 1]], [0.9]), det([[0.6, 0.6, 1, 1]], [0.8])]  # second image: a miss + false positive
    assert average_precision(dets, gts, 0.5) == pytest.approx(51 / 101)


def test_false_positive_ranked_first_halves_precision():
    d = [det([[0.5, 0.5, 0.6, 0.6], [0, 0, 1, 1]], [0.9, 0.8])]
    assert average_precision(d, [GT], 0.5) == pytest.approx(0.5)


def test_duplicate_detection_counts_as_false_positive():
    d = [det([[0, 0, 1, 1], [0, 0, 1, 1]], [0.9, 0.8])]
    # TP then FP: recall 1.0 reached with precision 1.0 at rank 1 -> envelope keeps 1.0
    assert average_precision(d, [GT], 0.5) == pytest.approx(1.0)
    gts = [np.array([[0, 0, 1, 1], [0, 0, 0.1, 0.1]])]
    # second gt never found; duplicate is FP: precision stays 1 up to recall .5 only
    assert average_precision([det([[0, 0, 1, 1], [0, 0, 1, 1]], [0.9, 0.8])], gts, 0.5) == pytest.approx(51 / 101)


def test_iou_threshold_sweep():
    d = [det([[0, 0, 0.72, 1]], [0.9])]  # IoU 0.72 -> matches thresholds 0.50 .. 0.70 (5 of 10)
    res = coco_ap(d, [GT])
    assert res["AP50"] == pytest.approx(1.0)
    assert res["AP75"] == pytest.approx(0.0)
    assert res["AP50_95"] == pytest.approx(0.5)


def test_edge_cases():
    assert math.isnan(average_precision([det([], [])], [np.zeros((0, 4))], 0.5))
    assert average_precision([det([], [])], [GT], 0.5) == 0.0
    with pytest.raises(ValueError):
        average_precision([], [GT], 0.5)


def test_nms_suppresses_overlap_keeps_disjoint():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    keep = nms(boxes, np.array([0.8, 0.9, 0.7]), 0.5)
    assert keep.tolist() == [1, 2]
    assert nms(boxes, np.array([0.8, 0.9, 0.7]), 0.99).tolist() == [1, 0, 2]
    assert len(nms(np.zeros((0, 4)), np.zeros(0), 0.5)) == 0


def test_decode_threshold_and_max_det():
    boxes = np.array([[0, 0, 1, 1], [0, 0, 0.1, 0.1], [0.5, 0.5, 0.9, 0.9]], np.float32)
    scores = np.array([0.9, 0.005, 0.6], np.float32)
    b, s = decode(boxes, scores, conf_thr=0.01, iou_thr=0.5)
    assert s.tolist() == pytest.approx([0.9, 0.6])
    b, s = decode(boxes, scores, conf_thr=0.01, iou_thr=0.5, max_det=1)
    assert len(s) == 1 and b.shape == (1, 4)


def test_decode_nms_output_selects_rows():
    boxes = np.array([[[0, 0, 1, 1], [0, 0, 2, 2], [3, 3, 4, 4]]], np.float32)
    scores = np.array([[0.2, 0.9, 0.5]], np.float32)
    sel = np.array([[0, 0, 2], [0, 0, 1]], np.int64)
    b, s = decode_nms_output(boxes, scores, sel)
    assert s.tolist() == pytest.approx([0.9, 0.5])
    assert b[0].tolist() == [0, 0, 2, 2]
