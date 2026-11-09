"""Command line: ``python -m spatial_captioning.cli <step> [--config <yaml>]`` (default config under archive/)."""
from __future__ import annotations

import argparse
from pathlib import Path

from ort_common.config import apply_overrides, load_yaml
from ort_common.report import markdown_table, write_results

STEPS = ("bench-caption", "compare-variants", "bench-vqa")
LAT_COLS = ["stage", "n", "median_ms", "p95_ms", "mean_ms", "min_ms", "max_ms"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="spatial-captioning", description="voxreality ONNX captioning / VQA benchmarks")
    p.add_argument("step", choices=STEPS)
    p.add_argument("--config", default="archive/spatial_captioning/configs/default.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. benchmark.repeats=5 (repeatable)")
    return p


def caption_markdown(name: str, res: dict) -> str:
    rows = [{"stage": k, **v} for k, v in res["rows"].items() if isinstance(v, dict)]
    speed = res["rows"].get("cache_speedup_median")
    return (f"## {name}\n\nproviders: {', '.join(res['providers'])}; steps={res['steps']}; "
            f"warmup={res['warmup']} repeats={res['repeats']} seed={res['seed']}; hidden {res['hidden_shape']} "
            f"{res['hidden_dtype']}\n\n" + markdown_table(rows, LAT_COLS)
            + (f"\n\nKV-cache speed-up (median, whole loop): {speed:.2f}x\n" if speed else "\n"))


def compare_markdown(res: dict) -> str:
    rows = [{"variant": k, **{kk: vv for kk, vv in v.items() if not isinstance(vv, list)}}
            for k, v in res["variants"].items()]
    cols = ["variant", "status", "cache_matches_no_cache", "encoder_max_abs_diff", "encoder_min_cosine",
            "all_sequences_exact", "mean_token_agreement"]
    return (f"# Variant agreement vs `{res['reference']}`\n\nimages={res['n_images']} steps={res['steps']}\n\n"
            + markdown_table(rows, cols, digits=5) + f"\n\n{res['note']}\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    out_dir = Path(cfg["paths"]["results_dir"])
    from spatial_captioning import bench

    if args.step == "bench-caption":
        cap = cfg["caption"]
        pix = bench.load_pixel_inputs(cfg, cfg.get("preprocessor_dir") or cap["variants"][cap["reference"]])
        results = {}
        for name, d in cap["variants"].items():
            try:
                results[name] = bench.benchmark_caption(cfg, d, pix)
            except FileNotFoundError as exc:
                results[name] = {"status": "missing", "detail": str(exc)}
        md = "# Caption latency\n\n" + "\n".join(caption_markdown(k, v) for k, v in results.items() if "rows" in v)
        md += "\n" + bench.IMAGE_NOTE
        print(write_results(out_dir, "bench_caption", results, md))
    elif args.step == "compare-variants":
        cap = cfg["caption"]
        pix = bench.load_pixel_inputs(cfg, cfg.get("preprocessor_dir") or cap["variants"][cap["reference"]])
        res = bench.compare_variants(cfg, pix)
        print(write_results(out_dir, "compare_variants", res, compare_markdown(res)))
    else:
        res = bench.benchmark_vqa(cfg)
        md = (f"# VQA graph latency\n\nmodel `{res['model']}`; providers: {', '.join(res['providers'])}; "
              f"warmup={res['warmup']} repeats={res['repeats']}\n\n"
              + markdown_table([{"stage": "vqa", **res["stats"]}], LAT_COLS)
              + "\n\nInputs:\n\n" + markdown_table(res["inputs"], ["name", "shape", "dtype", "source"])
              + f"\n\n{res['note']}\n")
        print(write_results(out_dir, "bench_vqa", res, md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
