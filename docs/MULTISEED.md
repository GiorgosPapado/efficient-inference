# Multi-seed run

Goal: replace the single-seed sanity numbers with mean and std over seeds, and score the test split once.

Note (2026-12-19): the single-seed checkpoint `gpu-main` has already been scored on these test subjects
([`test_results.md`](../results/ofa/test/test_results.md)). The protocol below was written before that; do not change
it on the basis of those numbers.

Files: `ofa_transformer/src/ofa_transformer/configs/multiseed.yaml` (the committed run's resolved config; only
`run.id` and `run.out_dir` differ), `multiseed_data.yaml` (the same 22/5/5/4 subject split), `scripts/run_multiseed.ps1`.

Protocol, fixed before any test number is seen:
- Checkpoint per run: best epoch by mean-subnet select_val accuracy (as before).
- Reported archs: `min`, `max`, `random:7`.
- Supernets: seeds 0-4. Standalone `ce_only` baselines: the 3 archs x seeds 0-2.
- The test split is scored once per checkpoint, after all training, with `evaluate` (ledger-guarded).

Run from the repo root, in an environment with `pip install -e ".[ofa]"` and a CUDA torch build:

```
.\scripts\run_multiseed.ps1 -Stage data         # skipped if runs/ofa_data_sv already exists
.\scripts\run_multiseed.ps1 -Stage train        # ~2.6 h estimated; resumable per run via --resume
.\scripts\run_multiseed.ps1 -Stage standalone   # ~1.5 h estimated; finished runs are skipped
.\scripts\run_multiseed.ps1 -Stage test         # asks for YES; each checkpoint can be scored once
```

Equivalent single commands: `ofa-transformer train-supernet --config <multiseed.yaml> --seeds 0 1 2 3 4`, then
`train-standalone --arch min --variant ce_only --set seed=0 --set run.id=sa-min-seed0`, then
`evaluate --checkpoint runs/ofa_multiseed/ms-seed0/supernet_best.pt --arch min --arch max --arch random:7`.

Outputs: `runs/ofa_multiseed/ms-seed<k>/`, `ms-aggregate/aggregate.json` (val mean and sample std),
`test_results.json` per checkpoint, and the ledger `runs/test_ledger.jsonl`. Copy the small JSON and markdown files
into `results/` afterwards, as for the single-seed run.

Report val and test separately. Timing figures are extrapolated from the single committed run (1,871 s per supernet).
