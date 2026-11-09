"""Markdown reports and the verbatim split-usage / winner's-curse caveats."""
from __future__ import annotations

from typing import Any

# Stated verbatim in every generated report. `val` is the SELECT split (checkpoint choice); `search_val` is the
# SEARCH split (architecture search); `test` is touched once by `evaluate`.
SPLIT_USAGE = ("Split usage: `val` (select_val) picks the checkpoint/epoch during training; `search_val` is only for "
               "the architecture search (never for checkpoint selection); `test` is scored once per checkpoint by "
               "`evaluate`.")
WINNERS_CURSE = ("Winner's curse: any number on a split that was used to pick the winner (best epoch on select_val, "
                 "top architecture on search_val) is optimistically biased. Report only numbers on a split that did "
                 "not take part in the selection (test, scored once), and confirm searched architectures by "
                 "standalone retraining.")


def run_report_markdown(m: dict[str, Any]) -> str:
    """Short training-run report; always states the split usage and the winner's-curse caveat."""
    b = m["best"]
    lines = [f"# {m['kind']} run (seed {m['seed']})", "", f"Selection: {m['selection']}.", ""]
    if m["kind"] == "supernet":
        lines.append(f"Selected epoch {b['epoch']}: select_val accuracy max {b['val_acc_max']:.4f}, min "
                     f"{b['val_acc_min']:.4f}, mean subnet {b['val_acc_mean']:.4f}.")
    else:
        lines += [f"Variant {m['variant']}, arch {m['arch_spec']}, {m['epochs']} epochs; selected epoch "
                  f"{b['epoch']}: select_val accuracy {b['val_acc']:.4f}.", "", f"Budget accounting: {m['passes']}"]
        if m["passes"].get("match") == "passes":
            lines += ["", "Budget matching is by forward/backward passes, NOT by FLOPs."]
        fm = m.get("flops_matched")
        if fm and fm["ratio_exceeds_threshold"]:
            lines += ["", f"WARNING: FLOP matching gave this arch {fm['epoch_ratio']:.1f}x the supernet's epochs "
                      f"({fm['standalone_epochs']} vs {fm['supernet_epochs']}; threshold "
                      f"{fm['ratio_warn_threshold']:g}x); the epoch budget is far from the supernet's."]
    fe = m["final_epoch"]
    fin = (f"mean subnet {fe['val_acc_mean']:.4f}, max {fe['val_acc_max']:.4f}, min {fe['val_acc_min']:.4f}"
           if m["kind"] == "supernet" else f"{fe['val_acc']:.4f}")
    lines += ["", f"Final epoch ({fe['epoch']}) select_val accuracy (not selected): {fin}.",
              "", "Selection asymmetry: the supernet keeps the best epoch by mean accuracy over several archs, the "
              "standalone keeps the best epoch for its own single arch on select_val, so the standalone enjoys a "
              "larger selection advantage (winner's-curse inflation). Compare best-vs-best only with this in mind; "
              "the final-epoch numbers are the unselected like-for-like point."]
    lines += ["", "These are select_val numbers (optimistic, the checkpoint was chosen on them), not test results.",
              "", SPLIT_USAGE, "", WINNERS_CURSE, ""]
    return "\n".join(lines)


def results_markdown(rep: dict[str, Any]) -> str:
    names = rep["class_names"] or [str(i) for i in range(len(rep["results"][0]["per_class_recall"]))]
    lines = [f"# Test results ({rep['kind']}, checkpoint epoch {rep['checkpoint_epoch']}, n={rep['n_test']})", "",
             "| arch | params | accuracy | macro-F1 | " + " | ".join(f"recall {n}" for n in names) + " |",
             "|---|---|---|---|" + "---|" * len(names)]
    for r in rep["results"]:
        rec = " | ".join("n/a" if v is None else f"{v:.3f}" for v in r["per_class_recall"])
        lines.append(f"| {r['arch_spec']} | {r['params']:,} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {rec} |")
    lines += ["", "Test numbers are from the one-shot test split (not used for any selection).", SPLIT_USAGE,
              "", WINNERS_CURSE]
    return "\n".join(lines) + "\n"
