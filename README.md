# efficient-inference

Experiments in efficient transformer inference. The first two (ONNX Runtime) were merged from two earlier notebook
repos (this repo was previously called `onnx-inference-optimization`); the third, `ofa_transformer/`, is new work:

- `bert_qa/` - extractive question answering with a BERT-large SQuAD v2 model: ONNX export, ONNX Runtime transformer
  optimisation, fp16 conversion (GPU) or dynamic int8 quantisation (CPU), latency benchmark and SQuAD v2 evaluation.
- `seq2seq_translation/` - M2M100 (418M) translation: ONNX export of encoder / decoder / decoder-with-past with a
  custom `OnnxConfig`, combined encoder + decoder session inference, latency benchmark and a smoke test.
- `ofa_transformer/` - elastic transformer supernet (Once-for-All style) with evolutionary search, exported to ONNX.
  Phase 1 (data pipeline) exists; see [ofa_transformer](#ofa_transformer-elastic-transformer-supernet).

The original notebooks are kept (outputs stripped) under `*/notebooks/`. Pipeline code lives in `common/src/ort_common`
(config, stats, provider selection, reports), `bert_qa/src/bert_qa`, `seq2seq_translation/src/seq2seq_translation` and `ofa_transformer/src/ofa_transformer`.
What was dropped from the notebooks is listed in [LEGACY_NOTES.md](LEGACY_NOTES.md).

> Status: the scripts have been unit-tested only (no models were downloaded and no benchmark was run). All numbers
> below come from the **saved outputs of the original notebooks**, not from the scripts.

## Results from the notebooks' saved outputs

These are the saved outputs of **one un-seeded run per notebook in 2023**. They are anecdotal evidence, not a
benchmark, and do not support strong claims.

**Traceability.** The notebooks committed here have their outputs stripped. Every number below comes from a cell of the
original notebooks in the source repos: `Bert-Optimization-Methods` commit `4a17607` and
`m2m_onnx_with_combined_sessions` commit `243fad8`. To make the numbers checkable inside this repo, the text outputs of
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

Status: **phases 1-2: data pipeline, elastic supernet, standalone subnet extraction and ONNX export.** There is no
training, evolutionary search or latency predictor yet, and no model results.

First dataset: UCI "EMG Data for Gestures" (id 481), 36 subjects x 2 series of 8-channel Myo armband EMG, 6 core
gestures plus "extended palm" for only 2 subjects. Licence CC BY 4.0. Cite: Lobov S., Krilova N., Kastalskiy I.,
Kazantsev V., Makarov V.A., "Latent Factors Limiting the Performance of sEMG-Interfaces", Sensors 18(4):1122, 2018,
doi:10.3390/s18041122; dataset DOI 10.24432/C5ZP5C (UCI Machine Learning Repository).

```
pip install -e ".[dev]"                       # phase 1 needs only numpy + pyyaml; ".[ofa]" adds torch/sklearn for later phases
ofa-transformer prepare-data                  # or: python -m ofa_transformer.cli prepare-data [--config ...] [--set key=value]
# -> runs/ofa_data/windows_{train,val,test}.npz (+ .meta.json) and data_report.{json,md}
```

`prepare-data` downloads the 16.9 MB zip once, outside the repo (`$EFFICIENT_INFERENCE_DATA`, else
`%LOCALAPPDATA%/efficient-inference/data`, else `~/.cache/efficient-inference/data`), checks its size, records its
sha256 in a json next to it and extracts it refusing unsafe zip paths. Data is never committed (`runs/` is ignored).
Windows (default 200 ms, stride 100 ms; configurable in `ofa_transformer/configs/data.yaml`) never contain class 0
("unmarked") or more than one class (`windowing.purity`), never span a timestamp gap, and all windows of a subject go to
one split (subject-wise, seeded). Per-channel mean/std are fitted on the train split only. Real-data findings are in
the generated `data_report.md`. Sampling rate is measured from the Time column (about 964 Hz, not stated by the source).

Own data: any `X` (N, T, C) float32, `y` (N,) int, optional `subject` (N,) in an `.npz` (+ optional `.meta.json`) loads
with `ofa_transformer.data.load_npz`; set `data.source_npz` to split and normalise it. The sibling project
`vr-gesture-recognition` has `training/components/ml/src/export_npz.py` producing this format.

### Search space and supernet (phase 2)

Defined in `ofa_transformer/configs/search_space.yaml` (`elastic.SearchSpace`). Input (193, 8) goes through a strided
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

### Training (phase 3)

```bash
ofa-transformer train-supernet  --config ofa_transformer/configs/train.yaml [--set run.id=main --set seed=1 ...]
ofa-transformer train-standalone --arch min|max|random:SEED|path/to/arch.json [--set run.id=sa_min]   # baseline
ofa-transformer evaluate --checkpoint runs/ofa_train/main/supernet_best.pt --arch min --arch max --arch random:3
```

Everything is configured in `ofa_transformer/configs/train.yaml` (`--set a.b=value`; lists such as `stages` are
replaced whole). Training reads only `windows_train.npz` and `windows_val.npz`.

- **Progressive shrinking** (`stages`): stage 0 trains the max net only; it is then copied and frozen as the KD
  teacher. Default schedule (epochs): max only 30, + elastic depth 15, + FFN width 15, + heads 15, + d_model 20. Dims not
  yet unlocked stay at max. Each step uses the sandwich: max, min of the unlocked space, `sandwich.k_random` random archs
  (gradients accumulated, one optimiser step).
- **Distillation** (stages >= 1): `alpha*CE + (1-alpha)*T^2*KL(teacher_soft || student_soft)`, the standard
  Hinton form (`kd.alpha`, `kd.temperature`); the teacher always runs the max arch.
- **Augmentation** (training batches only, seeded `torch.Generator`): gaussian noise, per-channel gain, circular shift.
- **Optimisation**: AdamW, linear warmup + cosine per stage, grad clipping; AMP (bf16 or fp16 + GradScaler) only on CUDA;
  `device: auto|cpu|cuda` (falls back to CPU); `num_workers: 0` by default (Windows).
- **Validation** each epoch on the subject-disjoint val windows: accuracy and macro-F1 of the max arch, min arch and the
  mean over `val.n_random_archs` fixed seeded random archs. The checkpoint with the best mean-subnet val accuracy is kept.
  Outputs in `runs/<run.out_dir>/<run.id>/`: `history.csv`, `config.resolved.yaml`, `supernet_best.pt`, `metrics.json`.
- **Standalone baseline**: a plain static net of one arch trained from scratch with CE only, same data/aug/optimiser and
  total epoch budget (`standalone.*` to override), for the supernet-vs-standalone comparison.
- **Evaluate** scores the test windows once per run directory: it refuses to run if `test_results.json` already exists
  next to the checkpoint unless `--force` (guard against peeking). Writes `test_results.{json,md}` (accuracy, macro-F1,
  per-class recall, params).

### Latency (phase 4)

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

Extras: `ml` (CPU), `gpu` (needs a matching CUDA/cuDNN setup) and `dev` (pytest, ruff). **`ml` and `gpu` are mutually
exclusive** because they pull different onnxruntime wheels (`onnxruntime` vs `onnxruntime-gpu`); installing both gives
a broken environment. For a CPU-only machine, install the small CPU torch wheel first:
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

## Models and licences

- `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` (baseline in the notebook) and its pruned variant
  `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` (the model actually exported).
- `facebook/m2m100_418M` (model id used in the M2M100 notebook).
- Datasets: SQuAD v2 (`squad_v2`).

TODO(author): confirm the licences and required attribution of these models and the dataset on their Hub pages
before redistributing any derived weights or ONNX files. This repo contains no model weights.

## thermal_detection: thermal person detection, ONNX and INT8

Fine-tune a small detector (torchvision SSDLite, a reproduction of 2023 YOLO-NAS coursework), export to ONNX, quantise
(static INT8, fp16), benchmark latency and compare AP across variants. Dataset is not stored here (Roboflow Universe,
CC BY 4.0; set `THERMAL_DATA_DIR`). Sanity numbers use the COCO-pretrained, not fine-tuned model. See
[thermal_detection/README.md](thermal_detection/README.md). Install with `pip install -e ".[thermal,dev]"`, run `thermal-detection --help`.

## License

Code: MIT, see [LICENSE](LICENSE) (copyright line has a TODO to confirm the full name).
