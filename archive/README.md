# Archive: earlier ONNX Runtime experiments

These sub-projects predate the headline project (`ofa_transformer/`, latency-aware subnet search for sEMG gesture
recognition) and are kept for reference. They are earlier ONNX Runtime export / optimisation / latency experiments and
are not maintained as results; read their caveats before quoting any number.

- `bert_qa/` - BERT-large SQuAD v2 export, optimisation, fp16 (int8 path not run), latency.
- `seq2seq_translation/` - M2M100 (418M) encoder / decoder export and combined session.
- `thermal_detection/` - thermal person detection (SSDLite), ONNX export, INT8 / fp16, AP and latency comparison.
- `spatial_captioning/` - toy latency / output-agreement benchmarks for ONNX captioning and VQA models.
- `docs/bert_seq2seq_results.md` - notebook-derived results with all their caveats; `results/cited_cells_outputs/` holds the cited cells.
- `LEGACY_NOTES.md` - what was dropped or changed when the original notebooks were consolidated.
- `tests/` - their unit tests (collected by the normal `pytest` run).

The packages stay installable from here (`pip install -e .` maps them via `package-dir` in `pyproject.toml`), and their
console scripts (`bert-qa`, `seq2seq-translation`, `thermal-detection`, `spatial-captioning`) still work. Config paths in
commands are relative to the repository root, e.g. `archive/bert_qa/configs/bert_qa.yaml`. Shared helpers are in `common/`.
