# GPU guide (RTX 3060, Windows, Python 3.12)

How to run the `ofa_transformer` experiments on the GPU. All commands are run from the repository root in
PowerShell. Every command and flag below was checked against `ofa_transformer/src/ofa_transformer/cli.py` and the
configs in `ofa_transformer/configs/`.
## Ground rules

- **Training happens once, on the GPU.** The CPU path exists for sanity checks (tests, a tiny smoke run), not for
  results. Do not start the full schedule on CPU.
- **Latency is measured on CPU on purpose.** `build-latency-table` times ONNX Runtime on the CPU provider, with
  fixed thread counts, because the deployment target is CPU inference and it is the reproducible number. The CUDA
  latency column is an optional secondary column (see below), never the search objective.
- **Full-schedule time (single measurement).** One run of the full 95-epoch supernet schedule took 1871 s on an
  RTX 3060 Laptop 6 GB (CUDA venv, torch 2.14.1+cu126), seed 0; thermals reached about 90-95 C. This is one run, not
  an average. Measure on your own machine with the 1-epoch command below before committing to the full schedule.

## 1. Install the CUDA build of PyTorch

```powershell
python --version                      # expect 3.12.x
python -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
nvidia-smi                            # note the driver's "CUDA Version"; pick a wheel index not newer than it
```

Install torch from the PyTorch CUDA index first (pick the `cuXXX` that pytorch.org lists for your driver, for
example `cu126`; check https://pytorch.org/get-started/locally/ for the current one):

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Then the project, with the `ofa` extra (includes `onnx`, `onnxruntime` and `scipy` for the latency table; torch is already satisfied, so pip keeps the CUDA build; if it reinstalls
a CPU torch, repeat the previous command with `--force-reinstall`):

```powershell
python -m pip install -e ".[ofa,dev]"
```

Do NOT use the `ml` or `gpu` extras here: they are for the BERT/translation projects and pull in an onnxruntime
wheel (see the CUDA latency section).

## 2. Verify CUDA

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected: a version ending in `+cuXXX`, `True`, and the RTX 3060 name. If `False`, you have a CPU wheel or a
driver problem; fix it before continuing. Note that `device: auto` in `train.yaml` falls back to CPU silently (only an
explicit `device: cuda` warns) when CUDA is missing, so check the run's `metrics.json` (`env.device`) afterwards, or
force it with `--set device=cuda`.

Run the tests once as a sanity check (CPU is fine here): `python -m pytest tests -q`.

## 3. Prepare the data

```powershell
ofa-transformer prepare-data
```

Downloads the UCI EMG zip (size-checked) to the cache dir, writes `runs/ofa_data/windows_{train,val,test}.npz`,
`data_manifest.json` and `data_report.{json,md}`. Split is over subjects, seed from `split.seed` (default 0).

Optional but recommended if you will search: a separate subject-disjoint split for the search so the checkpoint
selection set is not reused as the search objective:

```powershell
ofa-transformer prepare-data --set split.search_val_subjects=4
```

(`search_val_subjects` is a count of subjects; with it > 0, `val` is used for checkpoint selection only and
`search_val` for the search only. Pick the number yourself; the value 4 is only an example.)

## 4. One-epoch timing run (measure before committing to the full schedule)

The default schedule has five stages (30+15+15+15+20 epochs). The sandwich stages train several subnets per step, so
they cost more per epoch than stage 0. To time both kinds, run a 2-stage, 1-epoch-each schedule:

```powershell
ofa-transformer train-supernet --set device=cuda --set run.id=timing --set "stages=[{name: max_only, epochs: 1, lr: 0.001, warmup_epochs: 0, elastic: []}, {name: depth, epochs: 1, lr: 0.0005, warmup_epochs: 0, elastic: [depth]}]"
```

It prints `wall time <N>s` and writes `runs/ofa_train/timing/metrics.json` (`wall_time_s`, `epochs`) and
`history.csv`. This wall time includes the validation passes, importance reordering and the final best-checkpoint
evaluation. For the full-schedule estimate, take the per-epoch time of each kind from `history.csv` and multiply by
the epochs of the stages in `train.yaml` (30 for stage 0; 15, 15, 15, 20 for the sandwich stages, where later stages
unlock more dims and may be slower). Record the measured value in your results notes. If the PowerShell quoting of
the list gives trouble, copy `train.yaml` to a new file, edit `stages`, and pass it with `--config`.

Delete `runs/ofa_train/timing` afterwards so it is not mistaken for a result.

## 5. Full training

```powershell
ofa-transformer train-supernet --set device=cuda --set run.id=main
```

Outputs in `runs/ofa_train/main/`: `supernet_best.pt`, `supernet_last.pt` (written after every stage),
`teacher.pt`, `history.csv`, `metrics.json`. If it is interrupted:

```powershell
ofa-transformer train-supernet --set device=cuda --set run.id=main --resume runs/ofa_train/main/supernet_last.pt
```

(`--resume` requires unchanged completed stages, seed and data.) Keep `num_workers: 0` on Windows (the default).

For results you intend to report, use several seeds (one run per seed, ids `main-seed<k>`, plus
`main-aggregate/aggregate.json` with mean/std):

```powershell
ofa-transformer train-supernet --set device=cuda --set run.id=main --seeds 0 1 2
```

`--seeds` cannot be combined with `--resume`. After `--seeds`, there is no `runs/ofa_train/main/` any more: the run
dirs are `main-seed<k>`, so later steps (search, latency) must point `checkpoint=` at e.g.
`runs/ofa_train/main-seed0/supernet_best.pt`.

For a multi-seed x multi-split-seed study with one report (`<run.out_dir>/<run.id>-study/study_report.md`):

```powershell
ofa-transformer study --set device=cuda --set run.id=study --seeds 0 1 2 --split-seeds 0 1 --data-root runs/ofa_study_data
```

`--seeds` and `--split-seeds` are required. `--data-root` must already hold prepared data as `split<k>/` (one
directory per split seed, e.g. `runs/ofa_study_data/split0`); `study` does not run `prepare-data` itself (run
`prepare-data` once per split seed with `--set split.seed=<k> --set output.out_dir=runs/ofa_study_data/split<k>`).
Optional: `--archs <spec> ...` (standalone baselines trained in every cell; `min`, `max`, `random:SEED` or a file),
`--variant {ce_only,with_kd,compute_matched}` (default `compute_matched`), `--config` (default `train.yaml`).
Numbers are on the selection-validation split, not test.

## 6. Latency table and predictor (CPU, on purpose)

```powershell
ofa-transformer build-latency-table --checkpoint runs/ofa_train/main-seed0/supernet_best.pt
ofa-transformer fit-latency-predictor
```

(Use the actual run directory; with a single `run.id=main` run it is `runs/ofa_train/main/`.) Latency does not depend
on trained weight values, so `--checkpoint` is optional for the timing itself; the reported table is `runs/ofa_latency_v2`, built with `--checkpoint runs/ofa_train_gpu/gpu-main/supernet_best.pt`. Close other heavy programs while this runs; the config reshuffles
arch order over `measure.rounds` to reduce drift. Outputs: `runs/ofa_latency/latency_table.{json,csv}`,
`predictor.json`, `latency_predictor_report.md`.

## 7. Evolutionary search

Requirements: `prepare-data` was run with `--set split.search_val_subjects=N` (N > 0, section 3) and the supernet was
(re)trained on that data, plus the latency predictor from section 6 exists.

```powershell
ofa-transformer search --set checkpoint=runs/ofa_train/main/supernet_best.pt
```

Flags: `--config` (default `ofa_transformer/configs/search.yaml`) and repeatable `--set KEY=VALUE`. The template
already points to `runs/ofa_train/main/supernet_best.pt`, `data_dir: runs/ofa_data`,
`predictor: runs/ofa_latency/predictor.json`, `split: search_val`, outputs to `runs/ofa_search`. If you trained with
`--seeds`, the run dirs are `main-seed<k>`, so you must override `checkpoint=` (for example
`--set checkpoint=runs/ofa_train/main-seed0/supernet_best.pt`). Budgets come from `budgets` or the
`latency_quantiles` in the config. Details: `ofa_transformer/SEARCH.md`. Confirm the search uses `search_val`, not
`test`.

## 8. Standalone retraining (fair baselines)

`--arch` takes `min`, `max`, `random:SEED`, or the path to a json/yaml arch file (e.g. the winners from `search`). Variants: `ce_only` (default), `with_kd` (needs `--teacher`), `compute_matched`.

```powershell
ofa-transformer train-standalone --set device=cuda --set run.id=sa-max-ce --arch max
ofa-transformer train-standalone --set device=cuda --set run.id=sa-min-kd --arch min --variant with_kd --teacher runs/ofa_train/main/teacher.pt
ofa-transformer train-standalone --set device=cuda --set run.id=sa-min-cm --arch min --variant compute_matched
ofa-transformer train-standalone --set device=cuda --set run.id=sa-win1 --arch path\to\winner1.json
```

Default budget equals the supernet's total epochs, so each standalone run is a full training run. Use the same
`seed` and data as the supernet (the `with_kd` teacher requires the same train data).

## 9. Test evaluation (once)

```powershell
ofa-transformer evaluate --checkpoint runs/ofa_train/main/supernet_best.pt --arch min --arch max
ofa-transformer evaluate --checkpoint runs/ofa_train/sa-win1/standalone_best.pt
```

`evaluate` refuses a checkpoint already in the append-only ledger (`runs/test_ledger.jsonl`) unless `--force`
(logged), and scores at most `test.max_archs` (5) archs per call. Choose archs on validation data, then score the
test set once.

## 10. Optional: CUDA latency column (separate environment)

`latency.yaml` has `measure.cuda: true`; the column `cuda_latency_ms` is filled only when ONNX Runtime exposes
`CUDAExecutionProvider`. Otherwise it is skipped with a note. `onnxruntime-gpu` and the CPU `onnxruntime` package
conflict (they install the same module), so do not install it in `.venv-gpu`. Use a second environment:

```powershell
python -m venv .venv-ortgpu
.\.venv-ortgpu\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[ofa-cuda-latency]"   # same deps as `ofa` but onnxruntime-gpu; never combine with `ofa` in one env
# if the default onnxruntime-gpu build does not match your CUDA/cuDNN, install the right one per the ORT docs
python -c "import onnxruntime as o; print(o.get_available_providers())"   # must list CUDAExecutionProvider
ofa-transformer build-latency-table --set out_dir=runs/ofa_latency_cuda --set cache_dir=runs/ofa_latency_cuda/onnx
```

Note: the ORT CPU timings taken in this environment come from the `onnxruntime-gpu` wheel's CPU provider; keep the
reported CPU latency from the CPU-only environment and use this run only for the CUDA column. The `ofa` and
`ofa-cuda-latency` extras are mutually exclusive in one environment (CPU `onnxruntime` vs `onnxruntime-gpu`).

## Results-reporting checklist

- [ ] Several training seeds (`--seeds`), report mean and std from `aggregate.json`, not a single run.
- [ ] State the subject-split seed (`split.seed`, in `data_manifest.json`). Repeat `prepare-data` with other
      `split.seed` values and retrain to see split variance; seed variance and split variance are different things.
- [ ] Per-subject results and the subject-level bootstrap CIs (`val.bootstrap`) rather than window-level CIs.
- [ ] Winner's curse: the searched winners were selected on a validation split, so their val accuracy is optimistically
      biased. Report them on data not used for selection (the `search_val` split for checkpoint selection vs search,
      and the test split once at the end).
- [ ] Compare against fair standalone baselines (`ce_only`, `with_kd`, `compute_matched`) trained with the same
      data and seed policy.
- [ ] Test ledger: keep `runs/test_ledger.jsonl`; list how many checkpoints and archs touched the test set; do not use
      `--force` for reported numbers.
- [ ] Latency: CPU ONNX Runtime numbers with the hardware/thread/version info from the table metadata; predicted vs
      measured for the winners; CUDA column labelled secondary.
- [ ] Record GPU, driver, torch version and the measured wall time (from `metrics.json`).
