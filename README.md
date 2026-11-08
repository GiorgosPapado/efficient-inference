# efficient-inference

Experiments in efficient transformer inference. The first two (ONNX Runtime) consolidate two earlier sets of
notebooks (this repo was previously called `onnx-inference-optimization`); the third, `ofa_transformer/`, is new work:

- `bert_qa/` - extractive question answering with a BERT-large SQuAD v2 model: ONNX export, ONNX Runtime transformer
  optimisation, fp16 conversion (GPU) or dynamic int8 quantisation (CPU), latency benchmark and SQuAD v2 evaluation.
- `seq2seq_translation/` - M2M100 (418M) translation: ONNX export of encoder / decoder / decoder-with-past with a
  custom `OnnxConfig`, combined encoder + decoder session inference, latency benchmark and a smoke test.
- `ofa_transformer/` - elastic transformer supernet (Once-for-All style) with evolutionary search, exported to ONNX.
  Data pipeline, supernet training, evaluation, latency table and predictor, search adapter and
  study driver exist; see [ofa_transformer](#ofa_transformer-elastic-transformer-supernet).

The original notebooks are kept (outputs stripped) under `*/notebooks/`. Pipeline code lives in `common/src/ort_common`
(config, stats, provider selection, reports), `bert_qa/src/bert_qa`, `seq2seq_translation/src/seq2seq_translation` and `ofa_transformer/src/ofa_transformer`.
What was dropped from the notebooks is listed in [LEGACY_NOTES.md](LEGACY_NOTES.md).

> Status: the scripts have been unit-tested only (no models were downloaded and no benchmark was run). All numbers
> below come from the **saved outputs of the original notebooks**, not from the scripts.

## Results from the notebooks' saved outputs

These are the saved outputs of **one un-seeded run per notebook in 2023**. They are anecdotal evidence, not a
benchmark, and do not support strong claims.

**Traceability.** The notebooks committed here have their outputs stripped. Every number below comes from a cell of the
original notebooks (`bert_optimization_benchmark.ipynb` and `onnx_optimization_methods.ipynb`, which this repo
consolidates). To make the numbers checkable inside this repo, the text outputs of
only the cited cells are copied to [results/cited_cells_outputs/](results/cited_cells_outputs/)
(`bert_qa_cells.md`, `m2m100_cells.md`). Cell numbers are 0-based indices in the original notebooks. Longer tables:
[bert_qa/results/notebook_saved_outputs.md](bert_qa/results/notebook_saved_outputs.md) and
[seq2seq_translation/results/notebook_saved_outputs.md](seq2seq_translation/results/notebook_saved_outputs.md).

Hardware: **not recorded**. The outputs show CUDA available and ORT providers
`TensorrtExecutionProvider, CUDAExecutionProvider, AzureExecutionProvider, CPUExecutionProvider`; the BERT models were
evaluated with `CUDAExecutionProvider`. Library versions visible in logs: torch 2.0.1+cu118 (BERT), torch 2.1.1+cu121
(M2M100).

### BERT QA (pruned `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1`; cells 22, 29, 30)

SQuAD v2 validation, 10000 examples shuffled with seed 123 (cell 22). F1 is `best_f1`. Latency in this table is the
**evaluator's per-example latency, which includes pre- and post-processing** (tokenisation, span decoding), so it is
not comparable to the direct model latency table below. Size in GiB.

| Variant | best_f1 | evaluator latency (s/example) | size (GiB) |
| --- | --- | --- | --- |
| Pruned (PyTorch) | 82.667436 | 0.014359 | 1.059044 |
| ONNX | 82.670769 | 0.009796 | 1.059406 |
| ONNX Optimized | 82.667436 | 0.008509 | 1.058974 |
| ONNX Optimized FP16 | 82.658651 | 0.005555 | 0.539513 |
| *Base model (PyTorch), not comparable* | *86.078114* | *0.015008* | *1.244727* |

What this supports: on this one un-seeded run the F1 differences between the pruned PyTorch model and its ONNX
variants (about 0.01 points at most) are within noise; **no measurable F1 difference was seen on one run**. It does not
show that the conversions are lossless, and no confidence interval or repeat exists.

The *Base model* row is a different, **unpruned** checkpoint (`madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2`)
that the notebook evaluated with the **pruned** model tokenizer (cells 25, 27). It is therefore **not comparable** and
must not be used as evidence for the cost of pruning.

Direct model latency (`timeit`-style mean ms of 100 calls after 10 warmup calls, **model call only**, no
pre/post-processing; cell 19 for the short example, cell 20 for N tokens of context). The PyTorch timings have no
explicit CUDA synchronisation.

| Variant | short example | 1 tok | 64 tok | 256 tok | 512 tok |
| --- | --- | --- | --- | --- | --- |
| Pytorch | 15.631 | 15.584 | 16.132 | 16.019 | 28.163 |
| Pruned Pytorch | 15.736 | 15.582 | 16.509 | 15.871 | 21.023 |
| Pruned ONNX | 3.538 | 3.514 | 5.004 | 10.106 | 15.780 |
| Pruned ONNX optimized | 2.387 | 2.432 | 3.833 | 9.041 | 13.382 |
| Pruned ONNX optimized fp16 | 2.096 | 2.094 | 2.116 | 4.606 | 6.032 |

(The 4-token column is in the results file. The "N tok" inputs were built as N repeated words; the realised token
counts were not recorded in the notebook.)

### M2M100 418M, Greek to English (cells 4 and 8) - anecdotal, not a comparison

Input `αυτή είναι μια πάρα πολύ δύσκολη μέρα`; both outputs: "This is a very difficult day."

| Backend | One pipeline call (ms) |
| --- | --- |
| PyTorch pipeline (`device=0`), cell 4 | 89.31591796875 |
| `ORTModelForSeq2SeqLM` export pipeline (`device=0`), cell 8 | 152.038330078125 |

Each is a **single un-warmed `time.time()` call**. The ONNX Runtime provider that the second pipeline actually used is
unknown, and the provenance of cell 8 is ambiguous: it has no saved execution count and follows an export cell (cell 9)
whose saved output ends in an error after "Optimizing model...". These two numbers must not be read as "ONNX is slower
than PyTorch" or the reverse. The optimised and combined-session experiments failed or have no saved results, so there
are no numbers for them.

## ofa_transformer: elastic transformer supernet

Plan: train one weight-sharing transformer supernet whose depth, width, number of heads and FFN size can be varied
("elastic"), search it with an evolutionary algorithm for sub-networks that meet a latency / size budget, and export the
selected sub-networks to ONNX for ONNX Runtime. This is a **from-scratch reproduction inspired by Once-for-All** (Cai
et al., ICLR 2020), **HAT** (Wang et al., ACL 2020) and **DynaBERT** (Hou et al., NeurIPS 2020); it does not reuse their
code or weights and makes no claim to match their results.

Status: the code covers the data pipeline, the elastic supernet, standalone subnet extraction and ONNX export,
supernet and standalone training (`train-supernet`, `train-standalone`), guarded test-split scoring (`evaluate`), the CPU
latency table and latency predictor (`build-latency-table`, `fit-latency-predictor`), the evolutionary-search adapter
(`search`) and a multi-seed study driver (`study`). No model results are reported here.

First dataset: UCI "EMG Data for Gestures" (id 481), 36 subjects x 2 series of 8-channel Myo armband EMG, 6 core
gestures plus "extended palm" for only 2 subjects. Licence CC BY 4.0. Cite: Lobov S., Krilova N., Kastalskiy I.,
Kazantsev V., Makarov V.A., "Latent Factors Limiting the Performance of sEMG-Interfaces", Sensors 18(4):1122, 2018,
doi:10.3390/s18041122; dataset DOI 10.24432/C5ZP5C (UCI Machine Learning Repository).

Running on a GPU (RTX 3060, Windows): see [ofa_transformer/GPU_GUIDE.md](ofa_transformer/GPU_GUIDE.md).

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
  classifier; norms/softmax/GELU not counted). Outputs: `runs/ofa_latency/latency_table.{json,csv}`.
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
reporting anything (no search results exist yet). Details: [ofa_transformer/SEARCH.md](ofa_transformer/SEARCH.md).

## Reproduce

Python 3.10+. From the repo root:

```
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[ml,dev]"                           # CPU;  GPU instead: ".[gpu,dev]" (never both)
make lint && make test                               # no model downloads needed

# BERT QA (downloads the model and SQuAD v2; edit bert_qa/configs/bert_qa.yaml or use --set)
python -m bert_qa.cli export
python -m bert_qa.cli optimise
python -m bert_qa.cli benchmark
python -m bert_qa.cli evaluate        # full validation split (subset_size: null)
# -> runs/bert_qa/{optimise,benchmark,evaluation}.{json,md}
# Smoke run only: --set evaluate.subset_size=200  (flagged "smoke_setting" in evaluation.json; not reportable)

# M2M100 (downloads facebook/m2m100_418M, ~1.9 GB of weights)
python -m seq2seq_translation.cli export
python -m seq2seq_translation.cli smoke      # compares greedy output with HF generate(num_beams=1) if torch is installed
python -m seq2seq_translation.cli benchmark
# -> runs/seq2seq_translation/smoke.*, benchmark.*
```

The provider list is read from the config (`runtime.providers`); providers that are not installed are dropped and
`CPUExecutionProvider` is always appended. Export and optimisation use CUDA or CPU, never TensorRT. The benchmark and
evaluation JSON record the providers the sessions **actually** reported (`get_providers()`), not only the requested
list. fp16 (`keep_io_types=True`) is only produced when a GPU provider is active; on CPU the optimised model is
dynamically quantised to int8 instead (new, not in the notebooks; `onnx.int8_per_channel` is optional).
`optimise` writes `optimise.json` with the max abs logit difference of `optimized.onnx` vs `model.onnx`, and of the
fp16 / int8 file vs the fp32 optimised one, plus a NaN/inf check. `evaluate` reports `HasAns_f1` / `NoAns_f1`, records
the pipeline kwargs (`max_seq_len`, `doc_stride`), dataset and model revision info, evaluates int8 vs fp32 on the same
examples and marks the int8/fp16 row `UNVERIFIED` (with a warning) if it fails or loses more than 1 F1 point.
`evaluate.subset_size` defaults to `null` (full validation split); small values such as 1000 are a **smoke setting**
and their results are not reportable. Latencies from `evaluate` (per example, incl. pre/post-processing) and
`benchmark` (direct `session.run`) are different quantities. Tokenizer files are fetched from the Hub (see
`seq2seq_translation/assets/README.md`).

## Requirements

`requirements.txt` and the extras in `pyproject.toml` use the same bounds: `torch>=2.0`, `transformers>=4.35,<5`,
`optimum[onnxruntime]>=1.14,<2` (plus onnx, datasets, evaluate, sentencepiece, pandas). **They are not a full pin**:
the notebooks did not record their library versions (only torch and, via `config.json`, transformers 4.35.2 are
visible). Freeze an environment after a successful run if you need reproducibility.

Extras (see `pyproject.toml`): `ml` (CPU), `gpu` (needs a matching CUDA/cuDNN setup), `ofa` (supernet; includes onnx,
onnxruntime and scipy for the latency table), `ofa-cuda-latency` (like `ofa` but with `onnxruntime-gpu`, for the separate
CUDA-latency environment in GPU_GUIDE.md), `thermal`, `spatial` and `dev` (pytest, ruff). **`ml` and `gpu` are mutually
exclusive** because they pull different onnxruntime wheels (`onnxruntime` vs `onnxruntime-gpu`); installing both gives
a broken environment. The same applies to `ofa`, `thermal` and `spatial` (CPU `onnxruntime`) versus
`gpu` or `ofa-cuda-latency` (`onnxruntime-gpu`) in one environment: `ofa-cuda-latency` is mutually exclusive with
`ofa`, `spatial` and `thermal`. For a CPU-only machine, install the small CPU torch wheel first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install ".[ml,dev]"`; GPU users pick
the CUDA wheel index matching their driver (`https://download.pytorch.org/whl/cuXXX`).

## Limitations

- The scripted pipelines have not been run end to end against real models.
- Results are from a single, un-seeded run per notebook in 2023 (ORT log timestamps 2023-10-10 and 2023-11-22); library versions
  other than torch are unverified, and current optimum / onnxruntime releases may behave differently.
- Hardware is not recorded, so timings are not comparable across machines. No repeats, median or p95 were recorded.
- The BERT "ONNX" rows are exports of the pruned model; the "Base model" row is a different (unpruned) checkpoint,
  and in the notebook both PyTorch rows were evaluated with the pruned model's tokenizer (not comparable).
- The PyTorch timings in the notebook have no explicit CUDA synchronisation.
- The combined-session decoder (`inference.py`), the CPU int8 path and the scripted benchmarks are new code that has
  not been run against real models. The combined-session loop is greedy and cache-free, unlike the beam-search
  pipelines in the notebook.
- The two M2M100 timings are single un-warmed calls with unknown provider and ambiguous provenance (anecdotal).

## CI

`.github/workflows/ci.yml`: the `dev` job runs `ruff check .` and `pytest -q -rs` on Ubuntu and Windows with Python
3.10, 3.11 and 3.12 (no ML stack, so optional-dependency tests skip); `packaging` installs non-editably and runs
`--help` of all five console scripts (`bert-qa`, `seq2seq-translation`, `ofa-transformer`, `thermal-detection`,
`spatial-captioning`) from outside the repo; `optional` installs CPU torch plus `.[ml,thermal,spatial,dev]` and sets
`FAIL_ON_SKIP=1` (a `tests/conftest.py` hook turns skipped thermal / spatial tests into failures); `ofa` installs
`.[ofa,dev]` and runs `tests/test_ofa_*.py`.

## Models and licences

- `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` (baseline in the notebook) and its pruned variant
  `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` (the model actually exported).
- `facebook/m2m100_418M` (model id used in the M2M100 notebook).
- Datasets: SQuAD v2 (`rajpurkar/squad_v2`).
- `voxreality/rgb_language_cap_onnx` and `voxreality/rgb_language_vqa_onnx` (used by `spatial_captioning`).

Licences, as stated on the Hugging Face pages checked on 2026-11-08:

| Item | Licence | Notes |
| --- | --- | --- |
| `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` | not stated on the model card | TODO(author): licence unknown; do not redistribute weights or ONNX files derived from it. |
| `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` | MIT | |
| `facebook/m2m100_418M` | MIT | Fan et al. 2020, "Beyond English-Centric Multilingual Machine Translation", arXiv:2010.11125. |
| SQuAD v2 (`rajpurkar/squad_v2`) | CC BY-SA 4.0 (per dataset metadata) | Rajpurkar, Jia, Liang 2018, arXiv:1806.03822; Rajpurkar et al. 2016, arXiv:1606.05250. |
| `voxreality/rgb_language_cap_onnx`, `voxreality/rgb_language_vqa_onnx` | Apache-2.0 | |

This repo contains no model weights.

## thermal_detection: thermal person detection, ONNX and INT8

Fine-tune a small detector (torchvision SSDLite, a reproduction of 2023 YOLO-NAS coursework), export to ONNX, quantise
(static INT8, fp16), benchmark latency and compare AP across variants. Dataset is not stored here (Roboflow Universe,
CC BY 4.0; set `THERMAL_DATA_DIR`). Sanity numbers use the COCO-pretrained, not fine-tuned model. See
[thermal_detection/README.md](thermal_detection/README.md). Install with `pip install -e ".[thermal,dev]"`, run `thermal-detection --help`.

## spatial_captioning: voxreality ONNX captioning and VQA benchmarks

Latency (with and without KV cache), fp16/INT8 output agreement and a VQA-graph benchmark for the author's Hugging Face
ONNX models, using each model's own preprocessing config. No accuracy claims. See
[spatial_captioning/README.md](spatial_captioning/README.md). Install with `pip install -e ".[spatial,dev]"`.

## License

Code: MIT, see [LICENSE](LICENSE).
