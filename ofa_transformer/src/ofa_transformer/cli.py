"""Command line: ``ofa-transformer prepare-data | train-supernet | train-standalone | evaluate``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ofa_transformer import data
from ort_common.config import apply_overrides, load_yaml


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ofa-transformer", description="Elastic transformer supernet experiments")
    sub = p.add_subparsers(dest="command", required=True)
    pd_ = sub.add_parser("prepare-data", help="download the UCI EMG data, build windows, write npz + data report")
    pd_.add_argument("--config", default="ofa_transformer/configs/data.yaml")
    pd_.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                     help="override a config value, e.g. windowing.window_ms=250 (repeatable)")
    ts = sub.add_parser("train-supernet", help="progressive-shrinking supernet training with sandwich + KD")
    _train_args(ts)
    tsa = sub.add_parser("train-standalone", help="train one arch from scratch with the same budget (baseline)")
    _train_args(tsa)
    tsa.add_argument("--arch", required=True, help="min | max | random:SEED | path to a json/yaml arch file")
    ev = sub.add_parser("evaluate", help="score the TEST windows once for a checkpoint (guarded against re-runs)")
    _train_args(ev)
    ev.add_argument("--checkpoint", required=True, help="supernet_best.pt or standalone_best.pt")
    ev.add_argument("--arch", action="append", default=[], dest="archs",
                    help="arch spec (repeatable; default: min and max); supernet checkpoints only")
    ev.add_argument("--force", action="store_true", help="overwrite an existing test_results.json")
    return p


def _train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="ofa_transformer/configs/train.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. run.id=x or seed=3 (repeatable; lists are replaced whole)")


def prepare_data(cfg: dict) -> dict:
    parts, report = data.prepare(cfg)
    out = Path(cfg.get("output", {}).get("out_dir", "runs/ofa_data"))
    out.mkdir(parents=True, exist_ok=True)
    for name, ds in parts.items():
        data.save_npz(out / f"windows_{name}.npz", ds)
    (out / "data_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
                                          encoding="utf-8")
    (out / "data_report.md").write_text(data.report_markdown(report), encoding="utf-8")
    return report


def _run_train_command(args, cfg: dict) -> int:
    from ofa_transformer import train  # torch is only needed for the training commands

    if args.command == "train-supernet":
        m = train.train_supernet(cfg)
        print(f"run dir: {m['run_dir']}  wall time {m['wall_time_s']:.0f}s")
        b = m["best"]
        print(f"best epoch {b['epoch']}: val acc max {b['val_acc_max']:.4f} min {b['val_acc_min']:.4f} "
              f"mean {b['val_acc_mean']:.4f}")
    elif args.command == "train-standalone":
        m = train.train_standalone(cfg, args.arch)
        print(f"run dir: {m['run_dir']}  params {m['params']:,}  best val acc {m['best']['val_acc']:.4f}")
    else:
        rep = train.evaluate_checkpoint(args.checkpoint, args.archs, cfg, force=args.force)
        for r in rep["results"]:
            print(f"{r['arch_spec']}: params {r['params']:,} test acc {r['accuracy']:.4f} macro-F1 {r['macro_f1']:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    if args.command != "prepare-data":
        return _run_train_command(args, cfg)
    report = prepare_data(cfg)
    out = cfg.get("output", {}).get("out_dir", "runs/ofa_data")
    print(f"wrote {out}/windows_{{train,val,test}}.npz and data_report.{{json,md}}")
    for name, s in report["splits"].items():
        print(f"  {name}: {s['n_subjects']} subjects, {s['n_windows']} windows")
    for w in report["warnings"]:
        print("  warning:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
