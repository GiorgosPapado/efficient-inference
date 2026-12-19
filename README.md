# efficient-inference: latency-aware subnet search for sEMG gesture recognition

A Once-for-All style elastic-transformer supernet for sEMG gesture recognition, with measured ONNX Runtime CPU latency,
a latency predictor and an evolutionary subnet search. Earlier ONNX Runtime experiments (BERT QA, M2M100, thermal
detection, spatial captioning) are kept under [`archive/`](archive/README.md).

**Result:** over 150 exported sub-networks, CPU latency spans 0.330-2.573 ms and a small predictor estimates it with 3.9%
mean error (5-fold CV, one laptop). Test accuracy of five sub-networks on 5 unseen subjects is
0.827-0.842. Single seed ([caveats](#caveats-read-before-quoting-anything-above)).

![Demo page: the latency-budget explorer](docs/figures/demo.png)

```
pip install -e ".[ofa,dev]"   # Python 3.10+
make demo                     # http://127.0.0.1:8000  (without make: python ofa_transformer/demo/app.py)
```

## Headline: a Once-for-All style supernet for sEMG gesture recognition

`ofa_transformer/` is a from-scratch reproduction inspired by Once-for-All (Cai et al.), HAT (Wang et al.) and DynaBERT
(Hou et al.). It trains one weight-sharing transformer whose depth, width, heads and FFN size are elastic, measures CPU
latency of exported ONNX sub-networks, fits a latency predictor and runs an evolutionary search. It does not reuse their
code or weights and makes no claim to match their results. Data: UCI "EMG Data for Gestures" (CC BY 4.0).

| What | Result | Source |
| --- | --- | --- |
| Latency table | 150 archs, 0.330-2.573 ms (ONNX Runtime 1.31.1, CPU i5-11400H, batch 1) | [`results/ofa/latency/latency_predictor_report.md`](results/ofa/latency/latency_predictor_report.md) |
| Latency predictor (5-fold CV) | ridge on log-latency: MAPE 3.9%, Spearman 0.994 (median per-arch measurement noise 13.3%, max 39.1%); linear-in-params 17.1%, linear-in-MACs 15.1% (5-fold CV over the 150 archs, same table; random-arch CV, not held-out hardware) | same report |
| Supernet, best epoch 80 of 95 (epoch chosen by mean-subnet val accuracy) | select_val accuracy 0.8166 (max arch) / 0.8122 (min arch, 58,118 params); final epoch 95: 0.790 (max) / 0.796 (min) | [`results/ofa/train/metrics.json`](results/ofa/train/metrics.json) |
| **Test split** (5 subjects, 1808 windows, scored once on 2026-12-19) | accuracy / macro-F1: min 0.827 / 0.827 (58,118 params), max 0.833 / 0.833 (1,205,126), random:7 0.829 / 0.828, search pick c02 0.842 / 0.841 (390,214), search pick c03 0.832 / 0.831; no confidence interval | [`results/ofa/test/test_results.md`](results/ofa/test/test_results.md) |
| Evolutionary search (search_val = 4 subjects) | 1770 distinct archs evaluated in about 18 min (GPU); accuracy deliberately not quoted | [`results/ofa/report/REPORT.md`](results/ofa/report/REPORT.md) |
| Standalone vs supernet check | stopped at n=4 archs, tau 0.0, bootstrap CI [-1,1]; computed with a scratch script not in the repo; rank correlation not interpretable | [`results/ofa/report/REPORT.md`](results/ofa/report/REPORT.md) |

![Measured CPU latency vs parameter count](docs/figures/latency_predictor.png)

*Measured ONNX Runtime CPU latency (a proxy, one laptop) of the 150 archs vs parameters (log-log axes); predictions are not plotted, CV metrics only.*

![Supernet validation accuracy per epoch](docs/figures/supernet_val_accuracy.png)

*Validation accuracy per epoch for max/mean/min subnets, single seed, 5 val subjects; best epoch 80 was picked on this split; y-axis autoscaled.*

Small evidence files are committed under [`results/ofa/`](results/ofa/); `runs/` is gitignored (raw outputs, checkpoints and ONNX files are not in the repo). Details: [docs/ofa_transformer.md](docs/ofa_transformer.md).

### Caveats (read before quoting anything above)

- **Single seed** (seed 0) and sanity level; no multi-seed or multi-split study has been run.
- The supernet accuracies are on **5 validation subjects**, and the best epoch was **selected on that same split**, so
  they are optimistic and have wide uncertainty.
- Search accuracies are winner's-curse inflated and are not reported as results.
- Latency is an ONNX Runtime **CPU proxy** on one laptop (per-arch noise up to 39%; measured on a shared machine with another process using ~15-25% CPU), not a measurement on the real target.
- The test split was scored **once**, on one checkpoint (seed 0), for five sub-networks fixed beforehand. With 5 subjects,
  one seed and no confidence interval, the 1.5-point spread does not rank them. Radial and ulnar deviation are the
  weakest classes (recall 0.67-0.74).
- Latency was measured on ONNX exports of sub-networks of the trained `supernet_best.pt` (latency does not depend on weight values); 150 archs from one table.

## Demo

```
pip install -e ".[ofa]"
make demo        # http://127.0.0.1:8000
```

[`ofa_transformer/demo/`](ofa_transformer/demo/) is a stdlib HTTP server with one page: pick a latency budget (ms) and it shows the
candidate from [`results/ofa/report/candidates.json`](results/ofa/report/candidates.json) with the most parameters whose
*predicted* latency (committed predictor) fits, with its parameter count and, where the arch is in the 150-arch table,
the measured latency. It runs the ONNX sub-network only if a matching `.onnx` file exists locally (`--onnx-dir`; ONNX files
are gitignored and none are shipped), otherwise it says that only metadata is shown. It never shows accuracy, and the
caveats above are displayed in the page. Candidates are ordered by parameter count, not accuracy.

Design rationale, costs and limits: [docs/DECISIONS.md](docs/DECISIONS.md). Model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).
`make smoke` runs the whole pipeline (train, ONNX export, latency, predictor, search) on tiny synthetic data in about a minute on CPU.
A CPU `Dockerfile` and a ruff `.pre-commit-config.yaml` are provided.

## Project layout

- [`ofa_transformer/`](docs/ofa_transformer.md) - elastic transformer supernet, latency table and predictor, evolutionary search, guarded test ledger (see above).
- [`common/`](common/src/ort_common) - shared helpers (config, latency statistics, providers, reporting) used by `ofa_transformer`.
- [`results/ofa/`](results/ofa/) - committed evidence files cited above.
- [`archive/`](archive/README.md) - earlier experiments, see the bottom of this file.

## Quick start

```
pip install -e ".[ofa,dev]"      # Python 3.10+; ".[dev]" alone is enough for prepare-data
ofa-transformer prepare-data --set split.search_val_subjects=4 --set output.out_dir=runs/ofa_data_sv
                                 # the split behind the results above (22/5/5/4 subjects); downloads the 16.9 MB UCI zip once
make lint && make test           # no model downloads needed
make smoke                       # without make: python -m ruff check . ; python -m pytest -q
```

Training, evaluation, latency and search commands: [docs/ofa_transformer.md](docs/ofa_transformer.md). GPU notes:
[ofa_transformer/GPU_GUIDE.md](ofa_transformer/GPU_GUIDE.md). ONNX pipelines for BERT QA and M2M100: see the
Reproduce section in [archive/docs/bert_seq2seq_results.md](archive/docs/bert_seq2seq_results.md).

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

Licences, as stated on the Hugging Face pages checked on 2026-12-19:

| Item | Licence | Notes |
| --- | --- | --- |
| `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` | not stated on the model card | Licence unknown: used only as a PyTorch baseline in the 2023 notebook. No weights or ONNX files from it are in this repo or its history; do not redistribute any. |
| `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` | MIT | |
| `facebook/m2m100_418M` | MIT | Fan et al. 2020, "Beyond English-Centric Multilingual Machine Translation", arXiv:2010.11125. |
| SQuAD v2 (`rajpurkar/squad_v2`) | CC BY-SA 4.0 (per dataset metadata) | Rajpurkar, Jia, Liang 2018, arXiv:1806.03822; Rajpurkar et al. 2016, arXiv:1606.05250. |
| `voxreality/rgb_language_cap_onnx`, `voxreality/rgb_language_vqa_onnx` | Apache-2.0 | |

UCI EMG Data for Gestures: CC BY 4.0 (Lobov et al., Sensors 18(4):1122, 2018, doi:10.3390/s18041122). This repo contains no model weights.

## License

Code: MIT, see [LICENSE](LICENSE).

## Archive: earlier ONNX Runtime experiments

Moved to [`archive/`](archive/README.md) (still installable and tested; see that file). Their caveats are unchanged:

- [`archive/bert_qa/`](archive/docs/bert_seq2seq_results.md) - earlier ONNX Runtime experiment: BERT-large SQuAD v2 export, optimisation, fp16 (the int8 path is new and has not been run), latency. Only 2023 anecdotal notebook numbers exist (one un-seeded run, hardware not recorded).
- [`archive/seq2seq_translation/`](archive/docs/bert_seq2seq_results.md) - earlier ONNX Runtime experiment: M2M100 (418M) encoder / decoder export and combined session. Two single un-warmed timings, anecdotal.
- [`archive/thermal_detection/`](archive/thermal_detection/README.md) - thermal person detection (SSDLite), ONNX export, INT8 and fp16, AP and latency comparison; dataset not stored here.
- [`archive/spatial_captioning/`](archive/spatial_captioning/README.md) - **toy** latency / output-agreement benchmarks for the author's voxreality ONNX captioning and VQA models; quality is unevaluated.

The original notebooks (outputs stripped) are under `archive/*/notebooks/`; what was dropped is in [archive/LEGACY_NOTES.md](archive/LEGACY_NOTES.md).
Notebook-derived results with all their caveats: [archive/docs/bert_seq2seq_results.md](archive/docs/bert_seq2seq_results.md).
