"""Command line: ``ofa-transformer prepare-data --config ofa_transformer/configs/data.yaml [--set key=value]``."""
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
    return p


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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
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
