"""Command line: ``ofa-transformer prepare-data | train-supernet | train-standalone | evaluate | build-latency-table
| fit-latency-predictor``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ofa_transformer import data, study
from ofa_transformer.paths import resolve_config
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
    ts.add_argument("--resume", default=None, metavar="supernet_last.pt",
                    help="continue a run from its supernet_last.pt (saved at the end of every stage)")
    ts.add_argument("--seeds", type=int, nargs="+", default=None, metavar="SEED",
                    help="train one supernet per seed and write <run.id>-aggregate/aggregate.json (mean/std)")
    tsa = sub.add_parser("train-standalone", help="train one arch from scratch with the same budget (baseline)")
    _train_args(tsa)
    tsa.add_argument("--variant", choices=["ce_only", "with_kd", "compute_matched"], default=None,
                     help="ce_only (default), with_kd (needs --teacher) or compute_matched (pass-matched epochs)")
    tsa.add_argument("--teacher", default=None, help="teacher checkpoint for with_kd (e.g. <run>/teacher.pt)")
    tsa.add_argument("--arch", required=True, help="min | max | random:SEED | path to a json/yaml arch file")
    ev = sub.add_parser("evaluate", help="score the TEST windows once for a checkpoint (guarded against re-runs)")
    _train_args(ev)
    ev.add_argument("--checkpoint", required=True, help="supernet_best.pt or standalone_best.pt")
    ev.add_argument("--arch", action="append", default=[], dest="archs",
                    help="arch spec (repeatable; default: min and max); supernet checkpoints only")
    ev.add_argument("--force", action="store_true",
                    help="score although the checkpoint is in the test ledger / test_results.json exists (logged)")
    ev.add_argument("--ledger", default=None,
                    help="append-only test ledger (default: test.ledger = runs/test_ledger.jsonl)")
    ev.add_argument("--max-archs", type=int, default=None,
                    help="cap on archs scored per call (default: test.max_archs = 5)")
    se = sub.add_parser("search", help="evolutionary search over the supernet on the search_val split")
    se.add_argument("--config", default="ofa_transformer/configs/search.yaml")
    se.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. search.population_size=20 (repeatable)")
    study.add_parser(sub)
    bl = sub.add_parser("build-latency-table", help="export sampled subnets to ONNX and measure CPU latency")
    fl = sub.add_parser("fit-latency-predictor", help="fit + cross-validate the latency predictor on the table")
    for q in (bl, fl):
        q.add_argument("--config", default="ofa_transformer/configs/latency.yaml")
        q.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. n_archs=50 or measure.rounds=3 (repeatable)")
    bl.add_argument("--checkpoint", default=None, help="optional supernet_best.pt (default: random-init supernet)")
    return p


def _train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="ofa_transformer/configs/train.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. run.id=x or seed=3 (repeatable; lists are replaced whole)")


def prepare_data(cfg: dict) -> dict:
    parts, report = data.prepare(cfg)
    out = Path(cfg.get("output", {}).get("out_dir", "runs/ofa_data"))
    out.mkdir(parents=True, exist_ok=True)
    (out / data.MANIFEST_NAME).unlink(missing_ok=True)
    for name in data.ALL_SPLITS:  # remove stale files of splits that this run does not produce
        if name not in parts:
            for stale in (out / f"windows_{name}.npz", out / f"windows_{name}.meta.json"):
                stale.unlink(missing_ok=True)
    for name, ds in parts.items():
        data.save_npz(out / f"windows_{name}.npz", ds)
    data.write_manifest(out, int(cfg.get("split", {}).get("seed", 0)))
    (out / "data_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
                                          encoding="utf-8")
    (out / "data_report.md").write_text(data.report_markdown(report), encoding="utf-8")
    return report


def _run_train_command(args, cfg: dict) -> int:
    from ofa_transformer import train  # torch is only needed for the training commands

    if args.command == "train-supernet" and args.seeds:
        if args.resume:
            raise SystemExit("--resume and --seeds cannot be combined")
        agg = train.train_supernet_seeds(cfg, args.seeds)
        print(f"aggregate over seeds {agg['seeds']}: {agg['dir']}/aggregate.json")
        for k, v in agg["metrics"].items():
            if k.startswith("val_acc"):
                print(f"  {k}: mean {v['mean']:.4f} std {v['std'] if v['std'] is None else round(v['std'], 4)}")
    elif args.command == "train-supernet":
        m = train.train_supernet(cfg, resume=args.resume)
        print(f"run dir: {m['run_dir']}  wall time {m['wall_time_s']:.0f}s")
        b = m["best"]
        print(f"best epoch {b['epoch']}: val acc max {b['val_acc_max']:.4f} min {b['val_acc_min']:.4f} "
              f"mean {b['val_acc_mean']:.4f}")
    elif args.command == "train-standalone":
        m = train.train_standalone(cfg, args.arch, args.variant, args.teacher)
        print(f"run dir: {m['run_dir']}  params {m['params']:,}  best val acc {m['best']['val_acc']:.4f}")
    else:
        rep = train.evaluate_checkpoint(args.checkpoint, args.archs, cfg, force=args.force, ledger=args.ledger,
                                        max_archs=args.max_archs)
        for r in rep["results"]:
            print(f"{r['arch_spec']}: params {r['params']:,} test acc {r['accuracy']:.4f} macro-F1 {r['macro_f1']:.4f}")
    return 0


def _run_latency_command(args, cfg: dict) -> int:
    from ofa_transformer import latency
    from ofa_transformer.elastic import SearchSpace

    ss = cfg["search_space"]
    space = SearchSpace(**ss) if isinstance(ss, dict) else SearchSpace.from_yaml(ss)
    out = cfg.get("out_dir", "runs/ofa_latency")
    if args.command == "build-latency-table":
        if args.checkpoint:
            cfg["checkpoint"] = args.checkpoint
        t = latency.build_table(cfg, space)
        lat = [r["latency_ms"] for r in t["rows"]]
        print(f"wrote {out}/latency_table.{{json,csv}}: {len(lat)} archs, latency {min(lat):.3f}-{max(lat):.3f} ms")
        print("  " + t["meta"]["hardware"]["hardware"])
        if t["meta"]["cuda"].get("note"):
            print("  note:", t["meta"]["cuda"]["note"])
    else:
        rep = latency.run_fit(cfg, space)
        print(f"wrote {out}/predictor.json and latency_predictor_report.md")
        for name, m in rep["metrics"].items():
            print(f"  {name}: MAE {m['mae_ms']:.4f} ms MAPE {m['mape']:.1%} Spearman {m['spearman']:.3f} "
                  f"within10 {m['within_10pct']:.1%}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(load_yaml(resolve_config(args.config)), args.overrides)
    if args.command == "search":
        from ofa_transformer import search_adapter

        fr = search_adapter.run_search(cfg)
        print(f"wrote {cfg.get('out_dir', 'runs/ofa_search')}/search_result.json and frontier.md "
              f"({len(fr.evaluated)} distinct archs scored on {cfg.get('split', 'search_val')})")
        return 0
    if args.command in ("build-latency-table", "fit-latency-predictor"):
        return _run_latency_command(args, cfg)
    if args.command == "study":
        return study.run(args, cfg)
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
