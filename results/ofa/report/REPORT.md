# OFA transformer GPU follow-up: PARTIAL REPORT (stopped on instruction after 4 of 20 standalone runs)

Sanity-level only: single seed (0), 5 select_val subjects, tiny n. The test split was never read; test ledger untouched.
Hardware: RTX 3060 Laptop 6 GB, ran 83-95 C during training (temps in sa_runs.log); CPU i5-11400H; another agent used the CPU (~15-25% busy) during latency measurement.

## Commands run (repo root, venv C:\v\ofa)
1. Binding check: build_accuracy_fn(supernet_best.pt, runs/ofa_data_sv, search_val) -> OK (1682 windows; subjects train 22 / val 5 / test 5 / search_val 4).
2. build-latency-table --checkpoint runs/ofa_train_gpu/gpu-main/supernet_best.pt --set out_dir=runs/ofa_latency_v2 --set cache_dir=runs/ofa_latency_v2/onnx : 13m33s (runs/ofa_report/latency_build.log), 150 archs, 0.330-2.573 ms, CUDA column skipped (no CUDAExecutionProvider). New dir used so the old runs/ofa_latency stays intact.
3. fit-latency-predictor (same --set): 30 s (latency_fit.log). ridge MAPE 3.9%, Spearman 0.994, within10 95.3%; params_only MAPE 17.1%/0.930; macs_only 15.1%/0.948; GB 4.2%/0.992. (runs/ofa_latency_v2/latency_predictor_report.md)
4. search sanity (pop 20, gens 5): 1m27s, 168 archs (runs/ofa_search_sanity, search_sanity.log).
5. search full config default (pop 100, gens 30, budgets {lat<=1.0} and {lat<=2.0, params<=400k}), device cuda: 18m20s, 1770 distinct archs -> runs/ofa_search/{search_result.json,frontier.md,history.csv} (search_full2.log). A first identical attempt (search_full.log) produced no output files (apparently killed when the session tool call was interrupted); it was re-run once and succeeded. search_val accuracies are winner's-curse inflated and are NOT quoted.
6. Candidates (runs/ofa_report/candidates.json, archs/c00..c09.json): smallest, largest, top-5 Pareto (latency front) by search_val accuracy, random:101/102/103.
7. Supernet accuracy at each candidate on select_val via search_adapter.build_accuracy_fn(split="val", allow_select_val=True), supernet_best.pt: supernet_select_val.json (all 10). Note this is the split that chose the checkpoint epoch, so optimistic.
8. train-standalone --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=sa-<cNN>-ce_only --arch runs/ofa_report/archs/<cNN>.json --variant ce_only, for c00-c03 only (wall times in each metrics.json).

## Completed standalone ce_only runs vs supernet (select_val acc)
| id | arch | params | supernet | standalone best | standalone final (ep 95) | wall |
|---|---|---|---|---|---|---|
| c00 | smallest | 58,118 | 0.8122 | 0.8161 | 0.7907 | 198 s |
| c01 | largest | 1,205,126 | 0.8166 | 0.8298 | 0.8018 | 974 s |
| c02 | pareto_top1 | 390,214 | 0.8199 | 0.8194 | 0.7852 | 544 s |
| c03 | pareto_top2 | 357,126 | 0.8348 | 0.8172 | 0.7858 | 620 s |
Source: runs/ofa_train_gpu/sa-cNN-ce_only/metrics.json; supernet column from runs/ofa_report/supernet_select_val.json.
Standalone best is the max over epochs on select_val (selection-biased, like the supernet's best epoch).

Rank agreement (n=4 only, computed by a scratch script, not a committed tool): Kendall tau 0.0, Spearman 0.2 (supernet vs standalone best); tau -0.33, rho -0.6 vs final epoch. Bootstrap CI over archs is [-1, 1] for both: uninformative at n=4. Mean paired delta (standalone - supernet): best -0.0003, final -0.030. No conclusion about supernet rank fidelity can be drawn.

## Not done (stopped on instruction)
- ce_only for c04-c09 (pareto_top3-5, random:101/102/103).
- All compute_matched runs (c00-c09).
- Meaningful tau/Spearman/bootstrap over the 10 archs.
- Extra supernet seeds gpu-seed1 / gpu-seed2.
- Step 3 of the checks "GPU temp sane": temps reached 92-95 C during standalone training (guard only between jobs, threshold 88 C).

## Resume commands (repo root)
Per remaining arch id <cNN> in c04..c09 and variant in ce_only, compute_matched (plus compute_matched for c00-c03):
  C:\v\ofa\Scripts\ofa-transformer.exe train-standalone --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=sa-<cNN>-<variant> --arch runs/ofa_report/archs/<cNN>.json --variant <variant>
Then seeds:
  ofa-transformer train-supernet --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=gpu-seed1 --set seed=1   (and seed=2 / gpu-seed2)
Driver script (skips finished runs): scratchpad run_sa.sh; ~10 min per mid-size arch ce_only.
