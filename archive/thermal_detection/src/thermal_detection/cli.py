"""Command line: ``thermal-detection prepare-check | train | export | quantize | evaluate | benchmark``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from thermal_detection.config import DEFAULT_CONFIG, load_config
from thermal_detection.data import format_report, resolve_data_dir, validate_dataset

COMMANDS = ("prepare-check", "train", "export", "quantize", "evaluate", "benchmark")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="thermal-detection", description="Thermal person detection: inference optimisation"
    )
    sub = p.add_subparsers(dest="command", required=True)
    helps = {
        "prepare-check": "validate the YOLO-format dataset and print the split report",
        "train": "fine-tune the COCO-pretrained detector (GPU recommended)",
        "export": "export the detector to a fixed-size ONNX model (opset 17)",
        "quantize": "INT8 (static, calibrated) and fp16 ONNX models from the fp32 export",
        "evaluate": "AP@0.5 and AP@[.5:.95] for PyTorch vs ONNX fp32/fp16/INT8 on the same test images",
        "benchmark": "batch-1 latency (median/p95) of the ONNX variants per execution provider",
    }
    for name in COMMANDS:
        sp = sub.add_parser(name, help=helps[name])
        sp.add_argument("--config", default=DEFAULT_CONFIG)
        sp.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. subset=full or train.batch_size=4 (repeatable)")
        if name == "export":
            sp.add_argument("--with-nms", action="store_true", help="also write a model with an in-graph NMS node")
        if name in ("evaluate", "benchmark"):
            sp.add_argument("--no-pytorch", action="store_true", help="skip the PyTorch reference runner")
    return p


def _paths(cfg: dict) -> dict[str, Path]:
    out = Path(cfg["out_dir"])
    return {
        "dir": out,
        "fp32": out / "model_fp32.onnx",
        "nms": out / "model_fp32_nms.onnx",
        "int8": out / "model_int8.onnx",
        "fp16": out / "model_fp16.onnx",
    }


def _existing_variants(cfg: dict) -> dict[str, Path]:
    p = _paths(cfg)
    return {k: p[k] for k in ("fp32", "fp16", "int8", "nms") if p[k].exists()}


def _write(cfg: dict, name: str, payload: dict, markdown: str) -> None:
    from ort_common.report import write_results

    j, m = write_results(cfg["out_dir"], name, payload, markdown)
    print(markdown)
    print(f"\nwrote {j} and {m}")


def cmd_prepare_check(cfg: dict) -> int:
    root = resolve_data_dir(cfg.get("data_dir"), cfg.get("subset"))
    report = validate_dataset(root, cfg["model"]["num_classes"], cfg.get("expected_counts"))
    print(f"dataset root: {root}")
    print(format_report(report))
    return 0 if report["ok"] else 1


def cmd_train(cfg: dict) -> int:
    from thermal_detection.train import train

    res = train(cfg)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    return 0


def cmd_export(cfg: dict, with_nms: bool = False) -> int:
    from thermal_detection.export import add_nms_to_graph, check_onnx, export_onnx
    from thermal_detection.models import build_detector, make_export_wrapper

    size, ec, p = cfg["model"]["input_size"], cfg["export"], _paths(cfg)
    wrapper = make_export_wrapper(build_detector(cfg), size)
    export_onnx(wrapper, p["fp32"], size, ec["opset"])
    info = {"fp32": check_onnx(p["fp32"])}
    if with_nms or ec.get("with_nms"):
        add_nms_to_graph(p["fp32"], p["nms"], ec["nms_iou"], ec["nms_score"], ec["nms_max_det"])
        info["fp32_nms"] = check_onnx(p["nms"])
    info["detector"] = "COCO-pretrained" if not cfg["model"].get("checkpoint") else cfg["model"]["checkpoint"]
    _write(cfg, "export", info, "```json\n" + json.dumps(info, indent=2) + "\n```")
    return 0


def cmd_quantize(cfg: dict) -> int:
    from ort_common.report import markdown_table
    from thermal_detection.quantize import (
        ImageCalibrationReader,
        calibration_paths,
        convert_fp16,
        file_sizes,
        quantize_int8,
    )

    p, qc, size = _paths(cfg), cfg["quantize"], cfg["model"]["input_size"]
    root = resolve_data_dir(cfg.get("data_dir"), cfg.get("subset"))
    reader = ImageCalibrationReader(calibration_paths(root, qc["calibration_images"]), size)
    quantize_int8(p["fp32"], p["int8"], reader, qc["per_channel"])
    if qc.get("fp16"):
        convert_fp16(p["fp32"], p["fp16"])
    sizes = file_sizes({"fp32": p["fp32"], "fp16": p["fp16"], "int8": p["int8"]})
    rows = [{"variant": k, "size_mb": v, "ratio_vs_fp32": v / sizes["fp32"]} for k, v in sizes.items()]
    _write(cfg, "quantize", {"sizes_mb": sizes, "calibration_images": len(reader)},
           f"calibration images: {len(reader)}\n\n" + markdown_table(rows, ["variant", "size_mb", "ratio_vs_fp32"]))
    return 0


def cmd_evaluate(cfg: dict, no_pytorch: bool = False) -> int:
    from ort_common.report import markdown_table
    from thermal_detection.evaluate import compare_variants, load_eval_samples, make_ort_runner

    size, ev = cfg["model"]["input_size"], cfg["evaluate"]
    root = resolve_data_dir(cfg.get("data_dir"), cfg.get("subset"))
    samples = load_eval_samples(root, ev["split"], ev["images"])
    runners = {}
    if not no_pytorch:
        from thermal_detection.models import build_detector, make_export_wrapper, torch_forward

        wrapper = make_export_wrapper(build_detector(cfg), size)
        runners["pytorch"] = lambda x: torch_forward(wrapper, x)
    for name, path in _existing_variants(cfg).items():
        if name == "nms":
            continue
        try:
            runners[f"onnx_{name}"] = make_ort_runner(path, ["CPUExecutionProvider"])[0]
        except Exception as exc:  # e.g. fp16 unsupported on this CPU build
            print(f"skipping {name}: {type(exc).__name__}: {exc}")
    results = compare_variants(runners, samples, size, ev)
    label = "fine-tuned" if cfg["model"].get("checkpoint") else "COCO-pretrained, NOT fine-tuned (sanity check only)"
    cols = ["variant", "AP50", "AP50_95", "images", "gt_boxes", "detections"]
    cols += [c for c in next(iter(results.values())) if c.startswith("delta_")]
    rows = [{"variant": k, **v} for k, v in results.items()]
    md = (f"detector: {label}; split: {ev['split']}; images: {len(samples)}; subset: {cfg.get('subset')}\n\n"
          + markdown_table(rows, cols, digits=4))
    _write(cfg, "evaluate", {"detector": label, "split": ev["split"], "results": results}, md)
    return 0


def cmd_benchmark(cfg: dict) -> int:
    from ort_common.report import markdown_table
    from thermal_detection.benchmark import benchmark_all

    models = _existing_variants(cfg)
    rows = benchmark_all(models, cfg["model"]["input_size"], cfg["benchmark"])
    cols = ["variant", "requested_provider", "providers", "median_ms", "p95_ms", "size_mb", "image_size", "error"]
    md = markdown_table(rows, cols)
    if rows:
        md += f"\n\nhardware: {rows[0].get('hardware')}; batch 1; warmup {cfg['benchmark']['warmup']}; " \
              f"repeats {cfg['benchmark']['repeats']}"
    _write(cfg, "benchmark", {"rows": rows}, md)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles: non-ASCII dataset paths must not crash printing
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    cfg = load_config(args.config, args.overrides)
    cmd = args.command
    if cmd == "prepare-check":
        return cmd_prepare_check(cfg)
    if cmd == "train":
        return cmd_train(cfg)
    if cmd == "export":
        return cmd_export(cfg, args.with_nms)
    if cmd == "quantize":
        return cmd_quantize(cfg)
    if cmd == "evaluate":
        return cmd_evaluate(cfg, args.no_pytorch)
    return cmd_benchmark(cfg)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
