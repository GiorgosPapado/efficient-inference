# BERT QA - saved notebook outputs

Source: `bert_optimization_benchmark.ipynb` (original clone `Bert-Optimization-Methods`), cell indices are 0-based; the numbers below are copied from the saved outputs of those cells and were not re-run. Hardware (GPU model, CPU) is **not recorded** in the outputs. Cell 5 shows `torch.cuda.is_available()` = True; cell 6/17 show available ORT providers `TensorrtExecutionProvider, CUDAExecutionProvider, AzureExecutionProvider, CPUExecutionProvider`. Cell 18 (session creation with providers `[Tensorrt, CUDA]`) has no saved execution count; the cell 9 / 28 ONNX models used `CUDAExecutionProvider`. Logs show torch 2.0.1+cu118 and an ORT log timestamp of 2023-10-10. Single run; no repeats/p95 recorded.

## Latency, short fixed example (cells 12 and 19; `timeit` mean of 100 calls after 10 warmup calls; question "Who was Jim Henson?", context "Jim Henson was a nice puppet")

| Variant | ms per call |
| --- | --- |
| Pytorch | 15.631 |
| Pruned Pytorch | 15.736 |
| Pruned ONNX | 3.538 |
| Pruned ONNX optimized | 2.387 |
| Pruned ONNX optimized fp16 | 2.096 |

## Latency vs. input length (cell 20, same method, question "Who was Jim Henson?" + N repeated "word")

| Variant | 1 tok | 4 tok | 64 tok | 256 tok | 512 tok |
| --- | --- | --- | --- | --- | --- |
| Pytorch | 15.584 | 15.570 | 16.132 | 16.019 | 28.163 |
| Pruned Pytorch | 15.582 | 15.658 | 16.509 | 15.871 | 21.023 |
| Pruned ONNX | 3.514 | 3.592 | 5.004 | 10.106 | 15.780 |
| Pruned ONNX optimized | 2.432 | 2.452 | 3.833 | 9.041 | 13.382 |
| Pruned ONNX optimized fp16 | 2.094 | 2.102 | 2.116 | 4.606 | 6.032 |

## Accuracy, evaluator latency and model size (cells 29 and 31)

SQuAD v2 `validation`, `.shuffle(seed=123).select(range(10000))` (cell 22), `evaluate` question-answering evaluator, metric `squad_v2`. `latency_in_seconds` is the value reported by the evaluator (cell 29). Model size = file size / 1073741824 in GiB (cell 30) of `pytorch_model.bin` / `.onnx` files.

| Variant | best_f1 | latency_in_seconds | model size (GiB) |
| --- | --- | --- | --- |
| Base model | 86.078114 | 0.015008 | 1.244727 |
| Pruned | 82.667436 | 0.014359 | 1.059044 |
| ONNX | 82.670769 | 0.009796 | 1.059406 |
| ONNX Optimized | 82.667436 | 0.008509 | 1.058974 |
| ONNX Optimized FP16 | 82.658651 | 0.005555 | 0.539513 |

Note: in cells 25 and 27 the "Base model" and "Pruned" PyTorch rows are both evaluated with the **pruned** model tokenizer (`madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1`), and all ONNX variants are exports of the pruned model (cell 9). Evaluation ran on `device = "cuda"` / `CUDAExecutionProvider` (cells 25, 28).

## Sanity checks (cells 35 and 37)

Question "What is VOXReality?", context "VOXReality is a great project":

| Model | answer | score | start | end |
| --- | --- | --- | --- | --- |
| PyTorch pipeline (cell 35) | a great project | 0.9116794466972351 | 14 | 29 |
| ONNX pipeline, `bert_onnx_pruned` (cell 37; saved execution count 39) | a great project | 0.9354177713394165 | 14 | 29 |
