# Outputs of cited cells (text only)

Extracted from `bert_optimization_benchmark.ipynb` at commit 4a17607 of the source repo `Bert-Optimization-Methods`. Cell indices are 0-based. Only code-cell outputs are included (stream text, text/plain results, error name/value); no source code, images or HTML. Personal paths replaced by DATA_DIR.

## Cell 5 (execution_count=9)
First source line: `cuda_available = torch.cuda.is_available()`
```
True
True
```

## Cell 6 (execution_count=10)
First source line: `import onnxruntime`
```
['TensorrtExecutionProvider',
 'CUDAExecutionProvider',
 'AzureExecutionProvider',
 'CPUExecutionProvider']
```

## Cell 9 (execution_count=13)
First source line: `model_onnx_path = Path("models/bert_onnx_pruned")`
```
Framework not specified. Using pt to export to ONNX.
Using the export variant default. Available variants are:
	- default: The default ONNX variant.
Using framework PyTorch: 2.0.1+cu118
Overriding 1 configuration item(s)
	- use_cache -> False
```
```
============= Diagnostic Run torch.onnx.export version 2.0.1+cu118 =============
verbose: False, log level: Level.ERROR
======================= 0 NONE 0 NOTE 0 WARNING 0 ERROR ========================
```
```
2023-10-10 17:27:53.992043550 [W:onnxruntime:, session_state.cc:1162 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.
2023-10-10 17:27:53.992067031 [W:onnxruntime:, session_state.cc:1164 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.
```

## Cell 12 (execution_count=16)
First source line: `question, text = "Who was Jim Henson?", "Jim Henson was a nice puppet"`

## Cell 17 (execution_count=21)
First source line: `ort.get_available_providers()`
```
['TensorrtExecutionProvider',
 'CUDAExecutionProvider',
 'AzureExecutionProvider',
 'CPUExecutionProvider']
```

## Cell 19 (execution_count=23)
First source line: `# %% Test inference times for all variants`
```
Pytorch: 15.631 ms
Pruned Pytorch: 15.736 ms
Pruned ONNX: 3.538 ms
Pruned ONNX optimized: 2.387 ms
Pruned ONNX optimized fp16: 2.096 ms
```

## Cell 20 (execution_count=24)
First source line: `MAX_SEQUENCE_LENGTH=512`
```
Truncation was not explicitly activated but `max_length` is provided a specific value, please use `truncation=True` to explicitly truncate examples to max length. Defaulting to 'longest_first' truncation strategy. If you encode pairs of sequences (GLUE-style) with the tokenizer you can select this strategy more precisely by providing a specific strategy to `truncation`.
Truncation was not explicitly activated but `max_length` is provided a specific value, please use `truncation=True` to explicitly truncate examples to max length. Defaulting to 'longest_first' truncation strategy. If you encode pairs of sequences (GLUE-style) with the tokenizer you can select this strategy more precisely by providing a specific strategy to `truncation`.
```
```
====== Tokens 1 ======
Pytorch (1 tokens): 15.584 ms
Pruned Pytorch (1 tokens): 15.582 ms
Pruned ONNX (1 tokens): 3.514 ms
Pruned ONNX optimized (1 tokens): 2.432 ms
Pruned ONNX optimized fp16 (1 tokens): 2.094 ms
====== Tokens 4 ======
Pytorch (4 tokens): 15.570 ms
Pruned Pytorch (4 tokens): 15.658 ms
Pruned ONNX (4 tokens): 3.592 ms
Pruned ONNX optimized (4 tokens): 2.452 ms
Pruned ONNX optimized fp16 (4 tokens): 2.102 ms
====== Tokens 64 ======
Pytorch (64 tokens): 16.132 ms
Pruned Pytorch (64 tokens): 16.509 ms
Pruned ONNX (64 tokens): 5.004 ms
Pruned ONNX optimized (64 tokens): 3.833 ms
Pruned ONNX optimized fp16 (64 tokens): 2.116 ms
====== Tokens 256 ======
Pytorch (256 tokens): 16.019 ms
Pruned Pytorch (256 tokens): 15.871 ms
Pruned ONNX (256 tokens): 10.106 ms
Pruned ONNX optimized (256 tokens): 9.041 ms
Pruned ONNX optimized fp16 (256 tokens): 4.606 ms
====== Tokens 512 ======
Pytorch (512 tokens): 28.163 ms
Pruned Pytorch (512 tokens): 21.023 ms
Pruned ONNX (512 tokens): 15.780 ms
Pruned ONNX optimized (512 tokens): 13.382 ms
Pruned ONNX optimized fp16 (512 tokens): 6.032 ms
```

## Cell 22 (execution_count=26)
First source line: `# Load the dataset for evaluation`
```
Found cached dataset squad_v2 (DATA_DIR/home_user/.cache/huggingface/datasets/squad_v2/squad_v2/2.0.0/09187c73c1b837c95d9a249cd97c2c3f1cebada06efe667b4427714b27639b1d)
Loading cached shuffled indices for dataset at DATA_DIR/home_user/.cache/huggingface/datasets/squad_v2/squad_v2/2.0.0/09187c73c1b837c95d9a249cd97c2c3f1cebada06efe667b4427714b27639b1d/cache-47b303506e027dc6.arrow
```

## Cell 25 (execution_count=28)
First source line: `model_path = Path("models/bert")`

## Cell 27 (execution_count=29)
First source line: `model_pruned_path = Path("models/bert_pruned")`

## Cell 28 (execution_count=30)
First source line: `model_files = ["model.onnx", "optimized.onnx", "optimized_fp16.onnx"]`
```
2023-10-10 17:45:25.382745082 [W:onnxruntime:, session_state.cc:1162 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.
2023-10-10 17:45:25.382765581 [W:onnxruntime:, session_state.cc:1164 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.
2023-10-10 17:45:26.297321034 [W:onnxruntime:, session_state.cc:1162 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.
2023-10-10 17:45:26.297336322 [W:onnxruntime:, session_state.cc:1164 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.
The ONNX file optimized.onnx is not a regular name used in optimum.onnxruntime, the ORTModel might not behave as expected.
The ONNX file optimized_fp16.onnx is not a regular name used in optimum.onnxruntime, the ORTModel might not behave as expected.
```

## Cell 29 (execution_count=62)
First source line: `results_df = pd.DataFrame(results, index=index)`
```
                       best_f1  latency_in_seconds
Base model           86.078114            0.015008
Pruned               82.667436            0.014359
ONNX                 82.670769            0.009796
ONNX Optimized       82.667436            0.008509
ONNX Optimized FP16  82.658651            0.005555
```

## Cell 30 (execution_count=76)
First source line: `import os`
```
[1.244727117009461,
 1.059044343419373,
 1.05940649099648,
 1.0589743750169873,
 0.5395128857344389]
```

## Cell 35 (execution_count=38)
First source line: `res = nlp(QA_input)`
```
{'score': 0.9116794466972351,
 'start': 14,
 'end': 29,
 'answer': 'a great project'}
```

## Cell 37 (execution_count=39)
First source line: `pred = onnx_qa(QA_input)`
```
{'score': 0.9354177713394165,
 'start': 14,
 'end': 29,
 'answer': 'a great project'}
```
