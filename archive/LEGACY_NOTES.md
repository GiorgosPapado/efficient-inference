# Legacy notes

What was dropped or changed when the two earlier sets of notebooks were consolidated into this repo. The notebooks under `*/notebooks/` are kept as
they were (outputs stripped; source otherwise unchanged except that the original machine-specific
data and home directory paths were **scrubbed and replaced by the placeholder `DATA_DIR`** in the committed
notebook sources, so those cells no longer point at real locations); the scripts and configs contain only the working
pipeline. The original outputs are not in the committed notebooks; the cited cells' text outputs are in
`results/cited_cells_outputs/`.

Cell indices are 0-based.

## bert_qa (`bert_optimization_benchmark.ipynb`)

Dropped from the scripts:
- Cell 0: commented `pip install` line (replaced by `requirements.txt`).
- Cell 1/2/16: repeated imports and an `ort.get_device()` check (replaced by provider selection from config).
- Cells 7-8, 13-15, 30: saving the PyTorch models into `models/bert*`, `ls -lh` size listings and `os.path.getsize`
  on hard-coded `/data1/...` paths. The scripts report ONNX file sizes (MB) in the benchmark output instead. The
  PyTorch baselines and the "Base model" row (`madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2`) are
  therefore not part of the scripted pipeline; their numbers remain in `archive/bert_qa/results/notebook_saved_outputs.md`.
- Cells 24 and 26: commented-out evaluation trials (ORT model loaded with CUDA / TensorRT provider).
- Cells 18-20: the `timeit` benchmark with fixed 10 warmup / 100 repeats and mean only; replaced by a seeded loop
  with configurable warmup/repeats and median/p95. The notebook's PyTorch timing did not call
  `torch.cuda.synchronize()`; this was not carried over.
- Cells 32-33: matplotlib plots (not scripted).
- Cells 34-37: manual QA sanity pipelines against hard-coded local model paths.

Changed or added (not in the notebook):
- Providers come from config with CPU fallback; the notebook hard-coded `CUDAExecutionProvider` /
  `TensorrtExecutionProvider` and `use_gpu=True`.
- Dynamic int8 quantisation (`onnxruntime.quantization.quantize_dynamic`) is new, used instead of fp16 when no GPU
  provider is active. The notebook had no quantisation. It has not been run.
- Evaluation subset size is a config value (default `null` = full validation split; notebook: 10000; 1000 is a smoke setting).
- `truncation=True` is passed explicitly to the tokenizer (the notebook relied on the default and printed a warning).
- Cell 31 produced a pandas `SettingWithCopyWarning`; no pandas is used in the scripts.

## seq2seq_translation (`onnx_optimization_methods.ipynb`)

Dropped from the scripts:
- Cells 1-2: commented PyTorch generation trial.
- Cells 6-8: `ORTModelForSeq2SeqLM(export=True)` pipeline timing. The saved output of cell 6 shows an error, and the
  timing is a single un-warmed call (kept in the results file).
- Cell 9: `AutoOptimizationConfig.O2()` optimiser trial (error output; saved under the directory name
  `distilbert_optimized`, apparently adapted from the optimum docs).
- Cell 10: `sshleifer/distilbart-cnn-12-6` example apparently from the optimum docs (unrelated model, no output).
- Cell 11: `optimize_model` on `decoder_with_past_model.onnx` with `use_gpu=True` and a hard-coded `/home/...` path.
  It did run (saved output has only ORT warnings), but the optimised file was never used afterwards, so it is not
  in the pipeline.
- Cell 12: fully commented-out Whisper variant of the custom OnnxConfig (the M2M100 config in cells 13-16 is a
  copy of it; the leftover comment "WhisperEncoder" was reworded).
- Cells 17-18: commented `ORTModelForCustomTasks` trials.
- Cell 19: `onnx.checker` + plain sessions for encoder/decoder (no provider choice); folded into
  `CombinedSeq2SeqSession`.
- Cell 20: `onnxt5` `GenerativeT5` trial (T5-specific; error output `'content-length'`).
- Cells 21-22: manual encoder/decoder session calls that errored (cell 21: wrong input name `input_features`) or
  referenced an undefined `processor` (cell 22; Whisper leftover).

Changed or added (not in the notebook):
- The export output directory was `custom_whisper_onnx` (a Whisper leftover); it is now configurable
  (`paths.onnx_dir`, default `models/m2m100_onnx`).
- **Combined-session inference is new code.** The notebook never got a working manual encoder + decoder
  generation loop (cells 19-22 failed). `inference.py` implements a greedy loop with `encoder_model.onnx` and
  `decoder_model.onnx` (no KV cache). The notebook's pipelines used the default generation config (num_beams=5 in the
  shipped `generation_config.json`); greedy decoding can give different translations. Not run against a real export.
- Tokenizer and config files that were checked into the earlier notebook clone are not copied; see
  `archive/seq2seq_translation/assets/README.md`.
