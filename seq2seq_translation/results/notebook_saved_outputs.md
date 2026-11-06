# M2M100 translation - saved notebook outputs

Source: `onnx_optimization_methods.ipynb` (original clone `m2m_onnx_with_combined_sessions`); cell indices are 0-based. Numbers are copied from the saved outputs and were not re-run. Hardware (GPU model, CPU) is **not recorded**. Cell 5 lists available ORT providers `TensorrtExecutionProvider, CUDAExecutionProvider, AzureExecutionProvider, CPUExecutionProvider`; both pipelines were created with `device=0` (cells 3 and 7). The export logs (cells 9 and 16) show torch 2.1.1+cu121; the ORT log timestamp is 2023-11-22. Which ONNX Runtime provider the `ORTModelForSeq2SeqLM` pipeline actually used is not recorded.

Model: `facebook/m2m100_418M`. Input (cell 0): `αυτή είναι μια πάρα πολύ δύσκολη μέρα` (Greek, `translation_el_to_en` pipeline).

| Backend | Cell | Output | Wall time of one pipeline call (ms) |
| --- | --- | --- | --- |
| PyTorch `M2M100ForConditionalGeneration` pipeline | 4 | This is a very difficult day. | 89.31591796875 |
| `ORTModelForSeq2SeqLM(export=True)` pipeline | 8 | This is a very difficult day. | 152.038330078125 |

Method: a single call timed with `time.time()`, no warmup, no repeats, so these are single observations (cell 8 has no saved execution count). They show the ONNX pipeline slower than PyTorch in that run; no conclusion about the optimised or combined-session variants can be drawn because those cells have error outputs (cells 6, 9, 20, 21) or have no saved output (cells 10, 22).

The saved output of cell 16 (custom-config `main_export`) contains only export logs and TracerWarnings; no timing or translation is recorded for the exported files.
