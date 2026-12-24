# ofa_transformer: elastic transformer supernet

Long-form documentation for the `ofa_transformer` sub-project (moved from the top-level README, content unchanged apart from link paths). The short summary and the numbers actually measured so far are in the [README](../README.md). All results are single-seed sanity-level runs; see the caveats there.

Plan: train one weight-sharing transformer supernet whose depth, width, number of heads and FFN size can be varied
("elastic"), search it with an evolutionary algorithm for sub-networks that meet a latency / size budget, and export the
selected sub-networks to ONNX for ONNX Runtime. This is a **from-scratch reproduction inspired by Once-for-All** (Cai
et al., ICLR 2020), **HAT** (Wang et al., ACL 2020) and **DynaBERT** (Hou et al., NeurIPS 2020); it does not reuse their
code or weights and makes no claim to match their results.

Status: the code covers the data pipeline, the elastic supernet, standalone subnet extraction and ONNX export,
supernet and standalone training (`train-supernet`, `train-standalone`), guarded test-split scoring (`evaluate`), the CPU
latency table and latency predictor (`build-latency-table`, `fit-latency-predictor`), the evolutionary-search adapter
(`search`) and a multi-seed study driver (`study`). Measured numbers so far (single seed, sanity level) are summarised in the [README](../README.md).

First dataset: UCI "EMG Data for Gestures" (id 481), 36 subjects x 2 series of 8-channel Myo armband EMG, 6 core
gestures plus "extended palm" for only 2 subjects. Licence CC BY 4.0. Cite: Lobov S., Krilova N., Kastalskiy I.,
Kazantsev V., Makarov V.A., "Latent Factors Limiting the Performance of sEMG-Interfaces", Sensors 18(4):1122, 2018,
doi:10.3390/s18041122; dataset DOI 10.24432/C5ZP5C (UCI Machine Learning Repository).

Running on a GPU (RTX 3060, Windows): see [ofa_transformer/GPU_GUIDE.md](../ofa_transformer/GPU_GUIDE.md).

Default configs live in the package (`ofa_transformer/src/ofa_transformer/configs/*.yaml`, shipped as package data). The
CLI defaults and any legacy `ofa_transformer/configs/<name>.yaml` path are resolved to these files from any working
directory (`ofa_transformer.paths`); pass your own file with `--config` to use a copy.

```
pip install -e ".[ofa,dev]"                   # ofa = torch, numpy, scikit-learn, scipy, pyyaml, onnx, onnxruntime (CPU)
                                              # (".[dev]" alone is enough for prepare-data: numpy + pyyaml)
ofa-transformer prepare-data                  # or: python -m ofa_transformer.cli prepare-data [--config ...] [--set key=value]
# -> runs/ofa_data/windows_{train,val,test}.npz (+ .meta.json), data_manifest.json and data_report.{json,md}
```

`prepare-data` downloads the 16.9 MB zip once, outside the repo (`$EFFICIENT_INFERENCE_DATA`, else
`%LOCALAPPDATA%/efficient-inference/data`, else `~/.cache/efficient-inference/data`), checks its size, records its
sha256 in a json next to it and extracts it refusing unsafe zip paths. Data is never committed (`runs/` is ignored).
Windows (default 200 ms, stride 100 ms; configurable in `data.yaml` in the package configs) never contain class 0
("unmarked") or more than one class (`windowing.purity`), never span a timestamp gap, and all windows of a subject go to
one split (subject-wise, seeded). Per-channel mean/std are fitted on the train split only. Real-data findings are in
the generated `data_report.md`. Sampling rate is measured from the Time column (about 964 Hz, not stated by the source).

Own data: any `X` (N, T, C) float32, `y` (N,) int, optional `subject` (N,) in an `.npz` (+ optional `.meta.json`) loads
with `ofa_transformer.data.load_npz`; set `data.source_npz` to split and normalise it. The sibling project
`vr-gesture-recognition` has `training/components/ml/src/export_npz.py` producing this format.

### Search space and supernet

Defined in the package config `search_space.yaml` (`elastic.SearchSpace`). Input (193, 8) goes through a strided
Conv1d stem (kernel 8, stride 4, padding 2 -> 48 tokens), a learned positional embedding, pre-LN transformer blocks,
mean pooling and a linear classifier. Maxima: 6 layers, d_model 128, 8 heads of head_dim 16, FFN 512 (1,205,126
parameters). Choices: depth {2,4,6}, d_model {64,96,128}, heads {2,4,8} and FFN {128,256,512} **per layer**
(~1e8 distinct archs). Smallest arch 58,118 parameters, largest 1,205,126 (analytic count equals the real count).

- d_model is global (it is the residual width; per-layer widths would need projections and break weight sharing);
  heads and FFN are per layer. The attention inner dim is n_heads*head_dim, independent of d_model.
- Subnets use the leading slice of every weight (first channels / heads / FFN units). Attention is a own
  implementation, not `nn.MultiheadAttention`.
- Depth: `depth_mode: first` (default, as in OFA/DynaBERT: layers 0..k-1, nested subnets) or `evenly` (evenly spaced
  layers).
- `export.extract_subnet(supernet, arch)` copies the slice into a plain static module (fixed sequence length, no
  slicing logic) that `export.export_onnx` writes with opset 17 and a dynamic batch axis. Tests check sliced vs
  extracted output (<1e-5), gradients confined to the used slice, and ONNX Runtime CPU parity (<1e-4).

### Training

```bash
ofa-transformer train-supernet  --config ofa_transformer/configs/train.yaml [--set run.id=main --set seed=1 ...]
ofa-transformer train-supernet  ... --seeds 0 1 2            # one run per seed + <run.id>-aggregate/aggregate.json (mean/std)
ofa-transformer train-supernet  ... --resume runs/ofa_train/main/supernet_last.pt
ofa-transformer train-standalone --arch min|max|random:SEED|path/to/arch.json [--variant ce_only|with_kd|compute_matched --teacher runs/ofa_train/main/teacher.pt]
ofa-transformer evaluate --checkpoint runs/ofa_train/main/supernet_best.pt --arch min --arch max [--ledger PATH --max-archs 5 --force]
```

Everything is configured in the package config `train.yaml` (`--set a.b=value`; lists such as `stages` are
replaced whole). Training reads only `windows_train.npz` and `windows_val.npz`.

- **Progressive shrinking** (`stages`): stage 0 trains the max net only; it is then (optionally reordered, see below)
  copied and frozen as the KD teacher (also saved as `teacher.pt`). Default schedule (epochs): max only 30, + elastic
  depth 15, + FFN width 15, + heads 15, + d_model 20. Each step uses the sandwich: max, min of the unlocked space,
  `sandwich.k_random` random archs (gradients accumulated, one optimiser step).
- **Distillation** (stages >= 1): `alpha*CE + (1-alpha)*T^2*KL(teacher_soft || student_soft)`. Teacher logits are
  computed once per batch and reused across the sandwich. The max arch is trained with CE only by default
  (`kd.apply_to_max: false`; its teacher is a copy of itself); set `true` for the ablation. The teacher val accuracy,
  its weight hash at the start and end of training and its frozen/eval state are recorded in `metrics.json`.
- **Importance reordering** (`reorder.enabled`, default true; the request named `stages.reorder`, but `stages` is a
  list, so the switch is a top-level block): after stage 0 attention heads (L1 of their output-projection slice), FFN
  units (L1 of the fc2 column times mean absolute activation on `reorder.n_windows` train windows) and residual
  channels (L1 over all weights touching the channel) are sorted by importance and the weights are permuted
  consistently (q/k/v/out, fc1/fc2, all LayerNorm gains/biases, conv stem, positional embedding, classifier input), so
  "first n" keeps the most important units. The max net function is unchanged (checked at run time; tests require
  < 1e-5). **Ablation:** `--set reorder.enabled=false` runs the same schedule without it; compare `val_acc_mean` and
  `val_acc_min` in `history.csv` (use `--seeds` to see whether a difference exceeds the seed noise).
- **Augmentation** (training batches only, seeded `torch.Generator`): gaussian noise, per-window per-channel gain
  (`amp_scale`), optional log-normal gain jitter (`gain_jitter`), time shift with zero padding / cropping (no
  wrap-around), optional electrode rotation by up to `channel_rotation` positions (0 = off, 1 = +-1 electrode).
- **Optimisation**: AdamW (no weight decay on LayerNorm, biases and the positional embedding), linear warmup + cosine
  per stage, grad clipping; AMP (bf16 or fp16 + GradScaler) only on CUDA, falls back to CPU. `lr` in `history.csv` is
  the mean learning rate of the epoch. Python, numpy and torch are seeded globally; torch/numpy/python versions and the
  device are recorded in `metrics.json`. `supernet_last.pt` is written at the end of every stage; `--resume` continues
  from it (RNG states included; completed stages, seed, data and KD/aug/sandwich/reorder settings must be unchanged)
  and reproduces the uninterrupted run exactly on CPU. With `num_workers > 0` results equal `num_workers: 0`
  (augmentation and shuffling happen in the main process).
- **Validation** each epoch on the subject-disjoint val windows: accuracy and macro-F1 of the max arch, min arch and
  the mean over `val.n_random_archs` fixed seeded random archs, plus **per-subject accuracy** for all three
  (`val_subj_acc_*`: JSON in `history.csv`, dicts in `history.json`). The checkpoint with the best mean-subnet val
  accuracy is kept. `metrics.json` has subject-level **bootstrap 95% CIs** (`best_val_ci`, `val.bootstrap` resamples)
  for the selected checkpoint; with a handful of val subjects they are wide, treat differences inside them as noise.
  Macro-F1 follows scikit-learn (labels fixed to all classes; a class absent from both truth and prediction counts
  as 0); undefined recalls are `null` in JSON; per-class support per split is in `metrics.json` (`class_support`)
  and in the test results. `metrics.json` also has `final_epoch` (metrics of the last epoch, as opposed to the
  selected best checkpoint) and `supernet_val_acc_at_archs` (select-val accuracy of the selected supernet checkpoint at the archs listed in
  `train.supernet_eval_archs`, for comparison with standalone baselines of the same archs). Config `device_strict: true` makes `device: cuda` raise instead of
  silently falling back to CPU when CUDA is unavailable (default false: warn and fall back).
- **Optional second validation split**: `split.search_val_subjects: N` (data config, default 0 = off) carves N further
  subjects into `windows_search_val.npz`. `val` is then the **select_val** split (checkpoint selection only) and
  `search_val` is for the evolutionary search (`train.load_search_val`). **Do not report validation scores of search
  winners as results**: a winner is picked for having a high score on the search split (winner curse). Report test
  numbers from `evaluate` for the few archs chosen, or numbers on a split that took no part in any selection.
- **Standalone baselines** (`train-standalone --variant`): `ce_only` (default, same total epochs as the supernet),
  `with_kd` (same KD loss from `--teacher`, which must have been trained on the same train split) and
  `compute_matched` (epochs = ceil(supernet forward/backward passes / steps per epoch); matched in passes, not FLOPs,
  because the supernet passes include smaller subnets; `--set standalone.match=flops` instead matches analytic
  training MACs, 3x the forward MACs of the sandwich archs summed over all steps, teacher/reorder/eval excluded; the
  epoch count is uncapped, and a warning plus a note in the report appear when a FLOP-matched arch would get more than
  5x the supernet's epochs).
  `ofa-transformer study --seeds 0 1 2 --split-seeds 0 1 2 --data-root DIR [--archs min max] [--variant ce_only|compute_matched]`
  trains every (split seed, seed) cell on `DIR/split<k>` (prepared with `prepare-data --set split.seed=k`), writes each
  cell to `cells/split<k>-seed<s>.json` as it finishes (so a crash keeps completed cells) and one `study.json` /
  `study_report.md` with mean, sample std and a two-level (cluster) percentile bootstrap CI of the mean (split seeds,
  then model seeds; the CI is only indicative with few split seeds, and splits drawn from ~36 subjects overlap). Reports state that `val` (select_val) picks
  checkpoints, `search_val` is search-only, and that numbers on a selection split are optimistic (winner's curse). Init is the matching slice of a fresh same-seed supernet
  (`standalone.init: supernet_slice`, or `default`); lr schedule family (warmup + cosine), augmentation and optimiser
  are the same. Val accuracy per epoch, teacher val accuracy and bootstrap CIs are logged.
- **Data bound to the checkpoint**: `prepare-data` writes `data_manifest.json` (sha256 and subjects of every split).
  Every checkpoint stores the sha256 of the train/val/test npz files, the subject lists per split and the normaliser
  statistics; `train-*` refuse overlapping train/val/search_val subjects or files changed since `prepare-data`, and
  never open the test npz (test hash and subjects come from the manifest). Data directories made before this change
  need `prepare-data` re-run (or `ofa_transformer.data.write_manifest(dir)`).
- **Evaluate** (test split) is guarded. (1) The data directory must match the identity stored in the checkpoint
  (hashes, subjects, normaliser; test subjects must not intersect the train subjects), otherwise it refuses, e.g.
  after `prepare-data` with another `split.seed`. (2) An append-only, hash-chained **ledger** (`test.ledger`, default
  `runs/test_ledger.jsonl`, must be outside the run directory) records checkpoint sha256, weights sha256, test npz
  sha256, timestamp and archs, written BEFORE scoring. A checkpoint already in the ledger (by file hash or weights
  hash, so copies and re-saves count) is refused unless `--force`, which is itself logged; deleting
  `test_results.json` does not help. (3) At most `test.max_archs` (default 5) distinct archs per call, also with
  `--force`; choose archs on val. Limits: the ledger is a plain file, so deleting it as a whole (or truncating its
  tail) is not detectable, while editing or removing entries in the middle breaks the hash chain; a crash after the
  ledger write burns the checkpoint (use `--force`, logged). Writes `test_results.{json,md}`.
- All checkpoints are loaded with `torch.load(weights_only=True)` (`ofa_transformer.checkpoint.load_checkpoint`) and
  their `kind` is validated.

#### Test scores (seed 0, scored once on 2026-12-19)

Checkpoint `gpu-main`, epoch 80; test subjects 15, 23, 25, 26, 28 (1808 windows, 6 classes). The five archs were fixed
before any test number was seen. Source: [`results/ofa/test/`](../results/ofa/test/test_results.md) (scores and ledger).

| Arch | Params | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| min | 58,118 | 0.827 | 0.827 |
| random:7 | 257,222 | 0.829 | 0.828 |
| c03 (search pick) | 357,126 | 0.832 | 0.831 |
| c02 (search pick) | 390,214 | 0.842 | 0.841 |
| max | 1,205,126 | 0.833 | 0.833 |

One seed, 5 subjects, no confidence interval: the 1.5-point spread does not rank these archs or show that the search
found a better one. These subjects are no longer unseen for later design choices.

### Reproducing the committed run

The files in [`results/ofa/`](../results/ofa/) come from seed 0 on an RTX 3060 Laptop GPU with torch 2.14.1 (cu126). Install
the GPU build of torch as in the [GPU guide](../ofa_transformer/GPU_GUIDE.md), then rebuild the data and the supernet:

```
ofa-transformer prepare-data --set split.search_val_subjects=4 --set output.out_dir=runs/ofa_data_sv
ofa-transformer train-supernet --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=gpu-main
```

- Compare the npz hashes with [`data_manifest.json`](training/ofa_resume/data_manifest.json). If they differ, the
  committed results are not comparable.
- Training took about 31 minutes. A retrained supernet is not bit-identical, so recompute its accuracy for all 10
  candidates before comparing it with standalone models.

The 10 candidate architectures are in [`training/ofa_resume/archs/`](training/ofa_resume/archs/). To train one separately
(`ce_only` is done for c00-c03 only; no `compute_matched` run is done):

```
ofa-transformer train-standalone --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=sa-c04-ce_only --arch docs/training/ofa_resume/archs/c04.json --variant ce_only
```

The laptop GPU reached 92-95 C during these runs, so watch the temperature. Do not score the test split while
experimenting: `gpu-main` has already been scored once.

### Latency

```bash
ofa-transformer build-latency-table    --config ofa_transformer/configs/latency.yaml [--checkpoint runs/ofa_train/main/supernet_best.pt] [--set n_archs=100 --set measure.rounds=7]
ofa-transformer fit-latency-predictor  --config ofa_transformer/configs/latency.yaml
```

- **Table**: `n_archs` (default 150) architectures are sampled from the search space (seeded, de-duplicated,
  stratified over every depth x d_model cell with min and max always included), extracted with `extract_subnet`
  (random-init supernet with a fixed seed unless `--checkpoint`: latency does not depend on trained weights), exported
  to ONNX (opset 17, length 193, batch 1) into `cache_dir` (under `runs/`, gitignored) and timed with ONNX Runtime
  (`ort_common.stats.time_callable`). Each model is timed in `rounds` rounds of `repeats` calls after `warmup`; the model
  order is reshuffled every round to spread drift on a shared machine. Reported: median of the round medians
  (`latency_ms`), pooled p95, and `noise_rel` = (max - min of round medians) / median. Intra-op threads default 4,
  inter-op 1; the table records the CPU model, thread count, onnxruntime version and session providers. A CUDA column
  is added only if `CUDAExecutionProvider` exists (skipped with a note otherwise). Also stored per arch: exact
  parameter count, ONNX bytes and analytic MACs/FLOPs (`latency.count_macs`: conv stem, q/k/v/out, QK^T and AV, FFN,
  classifier; norms/softmax/GELU not counted). Outputs: `runs/ofa_latency/latency_table.{json,csv}` by default; the reported table is committed as `results/ofa/latency/` (originally `runs/ofa_latency_v2`), built with `--checkpoint runs/ofa_train_gpu/gpu-main/supernet_best.pt`.
- **Predictor**: ridge on engineered features (depth, d_model, mean heads/ffn from `SearchSpace.encode`, log params,
  log MACs, products) predicting log-latency; K-fold cross-validated against params-only and MACs-only linear fits
  (and gradient boosting for comparison). Reports MAE, MAPE, Spearman and within-10%
  in `latency_predictor_report.md`. `predictor.json` is pure numpy at inference:
  `LatencyPredictor.load(path).predict(arch)` returns milliseconds.
- **Size budget**: `latency.size_of(space, arch, "params" | "onnx_bytes")` and `within_size_budget` (needs no
  measurements; ONNX bytes use the linear fit stored in `predictor.json`, default 4 bytes/param).
- **Caveat**: these are ONNX Runtime CPU latencies on the machine that ran the benchmark, a proxy for Unity/WebXR
  and not a measurement of it. On a shared laptop per-arch noise is large (see `noise_rel`); the predictor averages over it.

### Evolutionary search

```
ofa-transformer search --config ofa_transformer/configs/search.yaml [--set search.generations=5 ...]
```

Runs one evolutionary search per latency / size budget on the supernet, using its accuracy on the `search_val` split
as the oracle (`ofa_transformer.search_adapter.build_accuracy_fn`). The select `val` split is refused unless
`allow_select_val: true` is set. Result tables label the accuracy `search_val_accuracy` and add a subject-level LCB
(mean minus one standard error over subjects) and a winner's-curse warning. It refuses a checkpoint whose data hashes,
subjects or normaliser do not match the prepared data, and never reads the test split. Requires `prepare-data` with
`split.search_val_subjects > 0` before training. Output: `runs/ofa_search/{search_result.json,frontier.md,history.csv}`.
Search winners are optimistically biased (winner's curse): retrain them standalone and compare ranks before
reporting anything (a search has been run, see [`results/ofa/report/REPORT.md`](../results/ofa/report/REPORT.md); its search_val accuracies are winner's-curse inflated and are not reported as results). Details: [ofa_transformer/SEARCH.md](../ofa_transformer/SEARCH.md).
