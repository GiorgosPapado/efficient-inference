# spatial_captioning: latency and variant checks for ONNX captioning and VQA models

Benchmarks for ONNX models you supply (none are shipped or downloaded):

* an image captioner exported as `encoder`, `decoder` and, optionally, `decoder_with_past` ONNX files;
* a visual question answering model exported as a single ONNX file.

This module works from the ONNX files only. **There is no export code here**, and **no accuracy claim**: everything below
measures latency or numeric agreement between variants. Agreement with a reference is not accuracy. Check the licence of
any model you use.

## What it does

| Step | Question answered |
| --- | --- |
| `bench-caption` | Latency of the encoder, and of a fixed-length greedy decode loop with the plain `decoder` (full re-run each step) versus `decoder` + `decoder_with_past` (KV cache), per variant directory. Reports the whole-loop median speed-up. EOS is ignored so both loops run the same number of steps. |
| `compare-variants` | For each variant (e.g. fp32, fp16, INT8) versus the reference: encoder max abs difference and min cosine, exact match of the greedy token sequences, mean token agreement, first divergence index; also whether the cached and non-cached loops agree inside each variant. Missing variants are reported as `missing`. |
| `bench-vqa` | Latency of the single VQA graph on synthesized inputs; the report lists how each input was made and the output shapes. |

## Preprocessing

Images are preprocessed from the model's **own** `preprocessor_config.json` (HF image-processor fields: `size`,
`resample`, `do_rescale`/`rescale_factor`, `do_normalize`/`image_mean`/`image_std`, optional center crop). Nothing is
defaulted: a missing file or an unsupported option raises. The `/255`-only preprocessing in the author's unused notebook
is intentionally not used. Place the file next to the ONNX files (or set `preprocessor_dir`).

## Usage

```
pip install -e ".[spatial,dev]"
# download the ONNX files yourself into models/... (nothing is downloaded by this module), then:
spatial-captioning bench-caption     --config archive/spatial_captioning/configs/default.yaml
spatial-captioning compare-variants  --config archive/spatial_captioning/configs/default.yaml --set caption.steps=24
spatial-captioning bench-vqa         --config archive/spatial_captioning/configs/default.yaml --set benchmark.repeats=50
```

Results are written to `runs/spatial_captioning/*.json` and `*.md`. Without `data.images`, seeded random-noise images
are used: this is valid for latency and numeric agreement but says nothing about caption quality. For VQA, image inputs
come from the preprocessor config when it yields the declared shape, other inputs default to ones or seeded noise;
override per input with `vqa.inputs.<name>.shape` / `.fill` (real token ids need the model's tokenizer, which is not
bundled).

## Model layout

One directory per captioner variant, holding `encoder_model.onnx`, `decoder_model.onnx`,
`decoder_with_past_model.onnx` (or set `caption.files`), `config.json` and `preprocessor_config.json`. The VQA directory
holds `model.onnx` and `preprocessor_config.json`. If the image axes are dynamic, set
`vqa.inputs.pixel_values.shape`, for example `[1, 3, 384, 384]`.

The commands were run end to end on CPU on 2026-12-19 with real exported fp32 models (a captioner and a single-graph VQA
model); the cached and non-cached decode loops produced the same tokens.

Each id is taken from the config (`caption.*`) if set, otherwise from the variant directory's `config.json`. A missing
EOS id means no early stop; a missing start id raises. No latency numbers are recorded in this repo; run the commands on
your hardware. The unit tests use tiny synthetic ONNX graphs, not real models.

The decoding loops reuse `checked_inputs` from `seq2seq_translation.inference`, so both modules must be installed.

## Tests

`pytest -q tests/test_spatial_captioning.py` builds the tiny graphs (fp32 and fp16 variants, a perturbed variant, a toy
VQA graph) in a temporary directory; no network or model download.
