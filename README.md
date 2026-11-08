# efficient-inference

Experiments in efficient transformer inference: an elastic-transformer supernet with latency-aware search, plus earlier ONNX Runtime optimisation work.

## Headline: a Once-for-All style supernet for sEMG gesture recognition

`ofa_transformer/` is a from-scratch reproduction inspired by Once-for-All (Cai et al.), HAT (Wang et al.) and DynaBERT
(Hou et al.). It trains one weight-sharing transformer whose depth, width, heads and FFN size are elastic, measures CPU
latency of exported ONNX sub-networks, fits a latency predictor and runs an evolutionary search. It does not reuse their
code or weights and makes no claim to match their results. Data: UCI "EMG Data for Gestures" (CC BY 4.0).

| What | Result | Source |
| --- | --- | --- |
| Latency table | 150 archs, 0.330-2.573 ms (ONNX Runtime 1.31.1, CPU i5-11400H, batch 1) | `runs/ofa_latency_v2/latency_predictor_report.md` |
| Latency predictor (5-fold CV) | ridge on log-latency: MAPE 3.9%, Spearman 0.994 (median per-arch measurement noise 13.3%, max 39.1%); linear-in-params 17.1%, linear-in-MACs 15.1% (5-fold CV over the 150 archs, same table; random-arch CV, not held-out hardware) | same report |
| Supernet, best epoch 80 of 95 (epoch chosen by mean-subnet val accuracy) | select_val accuracy 0.8166 (max arch) / 0.8122 (min arch, 58,118 params); final epoch 95: 0.790 (max) / 0.796 (min) | `runs/ofa_train_gpu/gpu-main/metrics.json` |
| Evolutionary search (search_val = 4 subjects) | 1770 distinct archs evaluated in about 18 min (GPU); accuracy deliberately not quoted | `runs/ofa_report/REPORT.md` |
| Standalone vs supernet check | stopped at n=4 archs, tau 0.0, bootstrap CI [-1,1]; computed with a scratch script not in the repo; rank correlation not interpretable | `runs/ofa_report/REPORT.md` |

![Measured CPU latency vs parameter count](docs/figures/latency_predictor.png)

*Measured ONNX Runtime CPU latency (a proxy, one laptop) of the 150 archs vs parameters (log-log axes); predictions are not plotted, CV metrics only.*

![Supernet validation accuracy per epoch](docs/figures/supernet_val_accuracy.png)

*Validation accuracy per epoch for max/mean/min subnets, single seed, 5 val subjects; best epoch 80 was picked on this split; y-axis autoscaled.*

`runs/` is gitignored (raw outputs are not in the repo). Details: [docs/ofa_transformer.md](docs/ofa_transformer.md).

### Caveats (read before quoting anything above)

- **Single seed** (seed 0) and sanity level; no multi-seed or multi-split study has been run.
- The supernet accuracies are on **5 validation subjects**, and the best epoch was **selected on that same split**, so
  they are optimistic and have wide uncertainty.
- Search accuracies are winner's-curse inflated and are not reported as results.
- Latency is an ONNX Runtime **CPU proxy** on one laptop (per-arch noise up to 39%; measured on a shared machine with another process using ~15-25% CPU), not a measurement on the real target.
- The **test split has never been evaluated**; no result here is final.
- Latency was measured on ONNX exports of sub-networks of the trained `supernet_best.pt` (latency does not depend on weight values); 150 archs from one table.

## Sub-projects

- [`ofa_transformer/`](docs/ofa_transformer.md) - elastic transformer supernet, latency table and predictor, evolutionary search, guarded test ledger (see above).
- [`bert_qa/`](docs/bert_seq2seq_results.md) - earlier ONNX Runtime experiment: BERT-large SQuAD v2 export, optimisation, fp16 (the int8 path is new and has not been run), latency. Only 2023 anecdotal notebook numbers exist (one un-seeded run, hardware not recorded).
- [`seq2seq_translation/`](docs/bert_seq2seq_results.md) - earlier ONNX Runtime experiment: M2M100 (418M) encoder / decoder export and combined session. Two single un-warmed timings, anecdotal.
- [`thermal_detection/`](thermal_detection/README.md) - thermal person detection (SSDLite), ONNX export, INT8 and fp16, AP and latency comparison; dataset not stored here.
- [`spatial_captioning/`](spatial_captioning/README.md) - **toy** latency / output-agreement benchmarks for the author's voxreality ONNX captioning and VQA models; quality is unevaluated.

The original notebooks (outputs stripped) are under `*/notebooks/`; what was dropped is in [LEGACY_NOTES.md](LEGACY_NOTES.md).
Notebook-derived results with all their caveats: [docs/bert_seq2seq_results.md](docs/bert_seq2seq_results.md).

## Quick start

```
pip install -e ".[ofa,dev]"      # Python 3.10+; ".[dev]" alone is enough for prepare-data
ofa-transformer prepare-data     # downloads the 16.9 MB UCI zip once, outside the repo; writes runs/ofa_data/
make lint && make test           # no model downloads needed
```

Training, evaluation, latency and search commands: [docs/ofa_transformer.md](docs/ofa_transformer.md). GPU notes:
[ofa_transformer/GPU_GUIDE.md](ofa_transformer/GPU_GUIDE.md). ONNX pipelines for BERT QA and M2M100: see the
Reproduce section in [docs/bert_seq2seq_results.md](docs/bert_seq2seq_results.md).

## Status, CI and tests

The unit tests run in CI (`.github/workflows/ci.yml`: `ruff check .` and `pytest -q -rs` on Ubuntu and Windows,
Python 3.10-3.12; a packaging job; an `optional` job with torch; an `ofa` job). The ofa pipeline has been run end to end
on real data (numbers above). The BERT QA / M2M100 scripts are covered only by unit tests of parsers and helpers with synthetic inputs; the code path against real models has not been run, and no benchmark with them has been run, so their
numbers are the notebooks' saved outputs, not script output.

## Models and licences

- `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` (baseline in the notebook) and its pruned variant
  `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` (the model actually exported).
- `facebook/m2m100_418M` (model id used in the M2M100 notebook).
- Datasets: SQuAD v2 (`rajpurkar/squad_v2`).
- `voxreality/rgb_language_cap_onnx` and `voxreality/rgb_language_vqa_onnx` (used by `spatial_captioning`).

Licences, as stated on the Hugging Face pages checked on 2026-11-08:

| Item | Licence | Notes |
| --- | --- | --- |
| `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` | not stated on the model card | TODO(author): licence unknown; do not redistribute weights or ONNX files derived from it. |
| `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` | MIT | |
| `facebook/m2m100_418M` | MIT | Fan et al. 2020, "Beyond English-Centric Multilingual Machine Translation", arXiv:2010.11125. |
| SQuAD v2 (`rajpurkar/squad_v2`) | CC BY-SA 4.0 (per dataset metadata) | Rajpurkar, Jia, Liang 2018, arXiv:1806.03822; Rajpurkar et al. 2016, arXiv:1606.05250. |
| `voxreality/rgb_language_cap_onnx`, `voxreality/rgb_language_vqa_onnx` | Apache-2.0 | |

UCI EMG Data for Gestures: CC BY 4.0 (Lobov et al., Sensors 18(4):1122, 2018, doi:10.3390/s18041122). This repo contains no model weights.

## License

Code: MIT, see [LICENSE](LICENSE).
