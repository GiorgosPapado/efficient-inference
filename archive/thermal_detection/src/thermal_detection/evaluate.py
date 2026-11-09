"""Evaluate PyTorch vs ONNX fp32 / fp16 / INT8 on the SAME images with the same numpy post-processing + AP."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from thermal_detection.data import Sample, list_split, load_image, to_input
from thermal_detection.metrics import coco_ap
from thermal_detection.postprocess import decode, decode_nms_output

Runner = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # NCHW float32 -> (boxes (A,4), scores (A,))


def make_ort_runner(
    path: str | Path,
    providers: list[str] | None = None,
    nms_max_det: int = 100,
    intra_op_threads: int | None = None,
):
    """Return ``(runner, session)``. Handles models with or without the in-graph NMS ``selected`` output."""
    import onnxruntime as ort

    from ort_common.providers import select_providers

    opts = ort.SessionOptions()
    if intra_op_threads:
        opts.intra_op_num_threads = int(intra_op_threads)
    sess = ort.InferenceSession(str(path), opts, providers=select_providers(providers or []))
    outs = [o.name for o in sess.get_outputs()]
    name = sess.get_inputs()[0].name

    def run(x: np.ndarray):
        res = dict(zip(outs, sess.run(None, {name: x}), strict=True))
        boxes, scores = res["boxes"][0], res["scores"][0]
        if "selected" in res:
            return decode_nms_output(boxes, scores, res["selected"], nms_max_det)
        return boxes, scores

    run.has_nms = "selected" in outs  # type: ignore[attr-defined]
    return run, sess


def predict(runner: Runner, samples: list[Sample], size: int, conf_thr: float, iou_thr: float, max_det: int):
    """Detections per sample. Runners that already applied NMS (``has_nms``) only get the confidence filter."""
    dets = []
    for s in samples:
        boxes, scores = runner(to_input(load_image(s.image, size)))
        if getattr(runner, "has_nms", False):
            keep = scores >= conf_thr
            dets.append((boxes[keep][:max_det], scores[keep][:max_det]))
        else:
            dets.append(decode(boxes, scores, conf_thr, iou_thr, max_det))
    return dets


def evaluate_runner(
    runner: Runner, samples: list[Sample], size: int, conf_thr: float = 0.01, iou_thr: float = 0.6, max_det: int = 100
) -> dict[str, float]:
    dets = predict(runner, samples, size, conf_thr, iou_thr, max_det)
    gts = [s.boxes[s.classes == 0] for s in samples]
    res = coco_ap(dets, gts)
    res["images"] = len(samples)
    res["gt_boxes"] = int(sum(len(g) for g in gts))
    res["detections"] = int(sum(len(d[0]) for d in dets))
    return res


def compare_variants(runners: dict[str, Runner], samples: list[Sample], size: int, ev: dict) -> dict:
    """Score every variant on identical samples; ``delta_vs_<first>`` are AP differences to the first runner."""
    results = {
        name: evaluate_runner(r, samples, size, ev["conf_thr"], ev["iou_thr"], ev["max_det"])
        for name, r in runners.items()
    }
    ref_name = next(iter(results))
    for name, r in results.items():
        for k in ("AP50", "AP50_95"):
            r[f"delta_{k}_vs_{ref_name}"] = r[k] - results[ref_name][k]
    return results


def load_eval_samples(root: Path, split: str, limit: int | None) -> list[Sample]:
    return list_split(root, split, limit=limit)
