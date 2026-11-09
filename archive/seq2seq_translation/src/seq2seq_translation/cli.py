"""Command line: ``python -m seq2seq_translation.cli <step> [--config <yaml>]`` (default config under archive/)."""
from __future__ import annotations

import argparse
from pathlib import Path

from ort_common.config import apply_overrides, load_yaml
from ort_common.report import markdown_table, write_results

STEPS = ("export", "smoke", "benchmark", "fetch-tokenizer")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="seq2seq-translation", description="M2M100 ONNX pipeline")
    p.add_argument("step", choices=STEPS)
    p.add_argument("--config", default="archive/seq2seq_translation/configs/m2m100.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. benchmark.repeats=5 (repeatable)")
    p.add_argument("--tokenizer-out", default="archive/seq2seq_translation/assets/tokenizer",
                   help="target directory for the fetch-tokenizer step")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    results_dir = Path(cfg["paths"]["results_dir"])

    if args.step == "export":
        from seq2seq_translation.onnx_config import export_m2m100

        e = cfg["export"]
        print("exported to", export_m2m100(cfg["model"]["id"], cfg["paths"]["onnx_dir"],
                                           e["output_attentions"], e["no_post_process"]))
    elif args.step == "fetch-tokenizer":
        from transformers import M2M100Tokenizer

        M2M100Tokenizer.from_pretrained(cfg["model"]["id"]).save_pretrained(args.tokenizer_out)
        print("tokenizer saved to", args.tokenizer_out)
    elif args.step == "smoke":
        from seq2seq_translation import inference

        res = inference.smoke_test(cfg)
        md = "# Translation smoke test\n\n" + markdown_table([res], ["input", "output", "non_empty", "hf_greedy_output",
                                                                     "matches_hf_greedy",
                                                                     "matches_notebook_reference_informational"])
        print(write_results(results_dir, "smoke", res, md))
        return 0 if res["non_empty"] and res["matches_hf_greedy"] is not False else 1
    elif args.step == "benchmark":
        from seq2seq_translation import inference

        res = inference.benchmark(cfg)
        md = (f"# M2M100 combined-session latency\n\nseed={res['seed']} warmup={res['warmup']} "
              f"repeats={res['repeats']}  \nproviders: {', '.join(res['providers'])}\n\n"
              + f"input tokens: {res['input_tokens']}; generated tokens: {res['generated_tokens']}; "
              f"decoder steps: {res['decoder_steps']}\n\n"
              + markdown_table([{"stage": k, **v} for k, v in res["stages"].items()],
                               ["stage", "n", "median_ms", "p95_ms", "mean_ms", "min_ms", "max_ms"]))
        print(write_results(results_dir, "benchmark", res, md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
