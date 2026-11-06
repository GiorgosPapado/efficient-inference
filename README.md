# onnx-inference-optimization

Two experiments in speeding up transformer inference with ONNX Runtime, merged from two earlier notebook repos:

- `bert_qa/` - extractive question answering with a BERT-large SQuAD v2 model: ONNX export, ONNX Runtime transformer
  optimisation, fp16 conversion (GPU) or dynamic int8 quantisation (CPU), latency benchmark and SQuAD v2 evaluation.
- `seq2seq_translation/` - M2M100 (418M) translation: ONNX export of encoder / decoder / decoder-with-past with a
  custom `OnnxConfig`, combined encoder + decoder session inference, latency benchmark and a smoke test.

The original notebooks are kept (outputs stripped) under `*/notebooks/`. Pipeline code lives in `common/src/ort_common`
(config, stats, provider selection, reports), `bert_qa/src/bert_qa` and `seq2seq_translation/src/seq2seq_translation`.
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

## License

Code: MIT, see [LICENSE](LICENSE) (copyright line has a TODO to confirm the full name).
