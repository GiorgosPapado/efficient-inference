# spatial_captioning: latency and variant checks for the voxreality ONNX models

Benchmarks for the author's Hugging Face ONNX models (Apache-2.0):

* `voxreality/rgb_language_cap_onnx`: captioner as `encoder`, `decoder` and `decoder_with_past` ONNX files.
* `voxreality/rgb_language_vqa_onnx`: visual question answering as a single `model.onnx`.

The PyTorch repositories are gated, so this module works from the ONNX files only. **There is no export code here**, and
**no accuracy claim**: the model cards report none and the SADAMB test data is not public. Everything below measures
latency or numeric agreement between variants. Agreement with a reference is not accuracy.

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

## Assumptions to verify (TODO(author))

* The Hub file layout and variant file names (config expects one directory per variant with `encoder_model.onnx` or
  `encoder.onnx`, etc., Optimum-style `past_key_values.*` inputs and matching `present.*` decoder outputs).
* `decoder_start_token_id` / `eos_token_id`: each is taken from the config (`caption.*`) if set, otherwise from the
  variant directory's `config.json`; if only one of the two is set in the config, the other is still read from
  `config.json`. A missing EOS id means no early stop; a missing start id raises.
* No latency numbers are recorded in this repo; run the commands on your hardware.
* The code was tested only on tiny synthetic ONNX graphs built inside the tests (still the case); it has not been run on the real models.

The decoding loops reuse `checked_inputs` from `seq2seq_translation.inference`, so both modules must be installed.

## Tests

`pytest -q tests/test_spatial_captioning.py` builds the tiny graphs (fp32 and fp16 variants, a perturbed variant, a toy
VQA graph) in a temporary directory; no network or model download.
