"""Command line: ``python -m bert_qa.cli <step> --config bert_qa/configs/bert_qa.yaml [--set key=value]``."""
from __future__ import annotations

import argparse
from pathlib import Path

from ort_common.config import apply_overrides, load_yaml
from ort_common.report import write_results

STEPS = ("export", "optimise", "benchmark", "evaluate", "all")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bert-qa", description="BERT QA ONNX pipeline")
    p.add_argument("step", choices=STEPS)
    p.add_argument("--config", default="bert_qa/configs/bert_qa.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. evaluate.subset_size=200 (repeatable)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    from bert_qa import pipeline as pl

    results_dir = Path(cfg["paths"]["results_dir"])
    steps = STEPS[:-1] if args.step == "all" else (args.step,)
    for step in steps:
        if step == "export":
            print("exported to", pl.export_onnx(cfg))
        elif step == "optimise":
            print("produced", {k: str(v) for k, v in pl.optimise(cfg).items()})
        elif step == "benchmark":
            res = pl.benchmark(cfg)
            print(write_results(results_dir, "benchmark", res, pl.benchmark_markdown(res)))
        elif step == "evaluate":
            res = pl.evaluate(cfg)
            print(write_results(results_dir, "evaluation", res, pl.evaluation_markdown(res)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
