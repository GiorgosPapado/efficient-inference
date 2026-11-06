# onnx-inference-optimization

Two experiments in speeding up transformer inference with ONNX Runtime, merged from two earlier notebook repos:

- `bert_qa/` - extractive question answering with a BERT-large SQuAD v2 model: ONNX export, ONNX Runtime transformer
  optimisation, fp16 conversion (GPU) or dynamic int8 quantisation (CPU), latency benchmark and SQuAD v2 evaluation.
- `seq2seq_translation/` - M2M100 (418M) translation: ONNX export of encoder / decoder / decoder-with-past with a
  custom `OnnxConfig`, combined encoder + decoder session inference, latency benchmark and a smoke test.

The original notebooks are kept (outputs stripped) under `*/notebooks/`. Pipeline code lives in `common/src/ort_common`
(config, stats, provider selection, reports), `bert_qa/src/bert_qa` and `seq2seq_translation/src/seq2seq_translation`.
What was dropped from the notebooks is listed in [LEGACY_NOTES.md](LEGACY_NOTES.md).

> Status: the scripts have been unit-tested only (no models were downloaded and no benchmark was run when this repo was
> assembled). All numbers below come from the **saved outputs of the original notebooks**, not from the scripts.

## Results from the notebooks' saved outputs

Full tables with cell references: [bert_qa/results/notebook_saved_outputs.md](bert_qa/results/notebook_saved_outputs.md)
and [seq2seq_translation/results/notebook_saved_outputs.md](seq2seq_translation/results/notebook_saved_outputs.md).
Cell numbers are 0-based indices in the original notebooks.

Hardware: **not recorded** (no GPU/CPU model in the outputs). The outputs show CUDA available and ORT providers
`TensorrtExecutionProvider, CUDAExecutionProvider, AzureExecutionProvider, CPUExecutionProvider`; the BERT models were
evaluated with `CUDAExecutionProvider`. Library versions visible in logs: torch 2.0.1+cu118 (BERT), torch 2.1.1+cu121
(M2M100).

### BERT QA (pruned `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1`; cells 22, 29, 30)

SQuAD v2 validation, 10000 examples shuffled with seed 123. "Base model" is the unpruned
`madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2`. Latency is the evaluator-reported per-example
latency (seconds); size in GiB.

| Variant | best_f1 | latency (s) | size (GiB) |
| --- | --- | --- | --- |
| Base model (PyTorch) | 86.078114 | 0.015008 | 1.244727 |
| Pruned (PyTorch) | 82.667436 | 0.014359 | 1.059044 |
| ONNX | 82.670769 | 0.009796 | 1.059406 |
| ONNX Optimized | 82.667436 | 0.008509 | 1.058974 |
| ONNX Optimized FP16 | 82.658651 | 0.005555 | 0.539513 |

Direct model latency, mean ms of 100 calls after 10 warmup calls (cell 19 for the short example; cell 20 for N tokens
of context):

| Variant | short example | 1 tok | 64 tok | 256 tok | 512 tok |
| --- | --- | --- | --- | --- | --- |
| Pytorch | 15.631 | 15.584 | 16.132 | 16.019 | 28.163 |
| Pruned Pytorch | 15.736 | 15.582 | 16.509 | 15.871 | 21.023 |
| Pruned ONNX | 3.538 | 3.514 | 5.004 | 10.106 | 15.780 |
| Pruned ONNX optimized | 2.387 | 2.432 | 3.833 | 9.041 | 13.382 |
| Pruned ONNX optimized fp16 | 2.096 | 2.094 | 2.116 | 4.606 | 6.032 |

(The 4-token column is in the results file.)

### M2M100 418M, Greek to English (cells 4 and 8)

Input `αυτή είναι μια πάρα πολύ δύσκολη μέρα`; both outputs: "This is a very difficult day."

| Backend | One pipeline call (ms) |
| --- | --- |
| PyTorch pipeline (`device=0`) | 89.31591796875 |
| `ORTModelForSeq2SeqLM` export pipeline (`device=0`) | 152.038330078125 |

Each is a single un-warmed `time.time()` measurement. The optimised and combined-session experiments in the notebook
failed or have no saved results, so there are no numbers for them.

## Reproduce

Python 3.10+. From the repo root:

```
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[ml,dev]"                           # CPU;  GPU: pip install -e ".[gpu,dev]"
make lint && make test                               # no model downloads needed

# BERT QA (downloads the model and SQuAD v2; edit bert_qa/configs/bert_qa.yaml or use --set)
python -m bert_qa.cli export
python -m bert_qa.cli optimise
python -m bert_qa.cli benchmark
python -m bert_qa.cli evaluate --set evaluate.subset_size=200
# -> runs/bert_qa/benchmark.{json,md}, runs/bert_qa/evaluation.{json,md}

# M2M100 (downloads facebook/m2m100_418M, ~1.9 GB of weights)
python -m seq2seq_translation.cli export
python -m seq2seq_translation.cli smoke
python -m seq2seq_translation.cli benchmark
# -> runs/seq2seq_translation/smoke.*, benchmark.*
```

The provider list is read from the config (`runtime.providers`); providers that are not installed are dropped and
`CPUExecutionProvider` is always appended. fp16 is only produced when a GPU provider is active; on CPU the optimised
model is dynamically quantised to int8 instead (new, not in the notebooks). Tokenizer files are fetched from the Hub
(see `seq2seq_translation/assets/README.md`).

## Requirements

`requirements.txt` lists the packages with lower bounds only; **it is not a full pin** because the notebooks did not
record their library versions (only torch and, via `config.json`, transformers 4.35.2 are visible). Extras in
`pyproject.toml`: `ml` (CPU stack), `gpu` (uses `optimum[onnxruntime-gpu]`, which needs a matching CUDA/cuDNN setup),
`dev` (pytest, ruff). If you need a reproducible environment, freeze one after a successful run.

## Limitations

- Results are from a single run per notebook in 2023 (ORT log timestamps 2023-10-10 and 2023-11-22); library versions
  other than torch are unverified, and current optimum / onnxruntime releases may behave differently.
- Hardware is not recorded, so timings are not comparable across machines. No repeats, median or p95 were recorded.
- The BERT "ONNX" rows are exports of the pruned model; the "Base model" row is a different (unpruned) checkpoint,
  and in the notebook both PyTorch rows were evaluated with the pruned model's tokenizer.
- The PyTorch timings in the notebook have no explicit CUDA synchronisation.
- The combined-session decoder (`inference.py`), the CPU int8 path and the scripted benchmarks are new code that has
  not been run against real models. The combined-session loop is greedy and cache-free, unlike the beam-search
  pipelines in the notebook.
- The M2M100 ONNX pipeline was slower than PyTorch in the one recorded run.

## Models and licences

- `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` (baseline in the notebook) and its pruned variant
  `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` (the model actually exported).
- `facebook/m2m100_418M` (model id used in the M2M100 notebook).
- Datasets: SQuAD v2 (`squad_v2`).

TODO(author): confirm the licences and required attribution of these models and the dataset on their Hub pages
before redistributing any derived weights or ONNX files. This repo contains no model weights.

## License

Code: MIT, see [LICENSE](LICENSE) (copyright line has a TODO to confirm the full name).
