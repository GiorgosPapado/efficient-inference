# efficient-inference: pick the best gesture model for a latency budget

- **Goal:** Pick the best gesture model for a speed limit without training again.
- **What I did:** Trained one adjustable transformer, measured 150 smaller versions of it and built a demo.
- **Result:** Speed predicted with 3.9% mean error, against 17.1% from the parameter count alone.
- **Not included:** More seeds, a classical baseline, tests on a target device.
- **Finished:** 26 December 2026

Train one transformer once, then pull out a smaller version for any latency budget without retraining. The task is hand-gesture recognition from muscle signals (surface EMG), and the smaller models run on a CPU with ONNX Runtime.

- **Speed:** 150 sub-networks run in 0.33 to 2.57 ms on a laptop CPU.
- **Latency prediction:** a small model estimates that time with 3.9% mean error, against 17.1% when using the parameter count alone.
- **Accuracy:** five sub-networks score 0.827 to 0.842 on 5 people never seen in training. The smallest has 58,118 parameters, the largest 1,205,126.

All accuracies are from one seed, and no classical baseline has been run yet (see [Limits](#limits)).

![Demo page: choose a latency budget and see which sub-network fits](docs/figures/demo.png)

Try the demo (Python 3.10+):

```
pip install -e ".[ofa,dev]"
make demo                     # http://127.0.0.1:8000  (without make: python ofa_transformer/demo/app.py)
```

## Results

| What | Result | Details |
| --- | --- | --- |
| Measured latency | 0.330-2.573 ms over 150 sub-networks (one CPU, batch 1) | [latency report](results/ofa/latency/latency_predictor_report.md) |
| Latency predictor | 3.9% mean error, rank correlation 0.994 (5-fold CV) | [latency report](results/ofa/latency/latency_predictor_report.md) |
| Test accuracy | 0.827 smallest, 0.833 largest, 0.842 best of five (5 people) | [test results](results/ofa/test/test_results.md) |
| Validation accuracy | 0.812 smallest, 0.817 largest (at the selected epoch) | [training metrics](results/ofa/train/metrics.json) |
| Architecture search | 1,770 sub-networks evaluated in about 18 min on a laptop GPU | [run report](results/ofa/report/REPORT.md) |
| Check against separate training | Not conclusive: 4 of 10 sub-networks compared | [run report](results/ofa/report/REPORT.md) |

![Measured CPU latency vs parameter count](docs/figures/latency_predictor.png)

*Measured ONNX Runtime CPU latency of the 150 sub-networks against their parameter count (log-log axes).*

![Supernet validation accuracy per epoch](docs/figures/supernet_val_accuracy.png)

*Validation accuracy per epoch for the largest, average and smallest sub-networks. One seed, 5 validation people; epoch 80 was chosen on this same data.*

## How it works

[`ofa_transformer/`](docs/ofa_transformer.md) is written from scratch, inspired by Once-for-All (Cai et al.), HAT (Wang et al.) and DynaBERT (Hou et al.). It does not reuse their code or weights and makes no claim to match their results.

1. **Train** one weight-sharing transformer (a supernet) whose depth, width, attention heads and feed-forward size can all shrink.
2. **Export** sub-networks to ONNX and measure their CPU latency.
3. **Fit** a predictor that estimates latency from the architecture.
4. **Search** for accurate sub-networks that fit a latency budget.

The data is UCI "EMG Data for Gestures" (CC BY 4.0): 8-channel armband recordings, six gesture classes, split by person.

The demo is a small local web page. You set a latency budget and it shows the largest candidate whose predicted latency fits. It shows no accuracy, and runs the ONNX model only if you have exported one, because no model files are shipped.

More detail: [full documentation](docs/ofa_transformer.md), [design decisions](docs/DECISIONS.md), [model card](docs/MODEL_CARD.md), [GPU guide](ofa_transformer/GPU_GUIDE.md).

## Limits

- **One seed.** Every accuracy comes from seed 0. No study over several seeds or subject splits has been run.
- **No classical baseline.** Nothing here shows that a transformer beats a simple method, such as LDA on standard EMG features.
- **Small test set.** The test split has 5 people and was scored once, with no confidence interval. The 1.5-point spread does not rank the five sub-networks. Radial and ulnar deviation are the weakest classes (recall 0.67-0.74).
- **Optimistic validation scores.** The best epoch was chosen on the same 5 people. Search accuracies are not reported at all, because picking the winner inflates them.
- **Latency is from one laptop, not a target device.** The machine was not idle during the measurement, so the medians are usable but the tail latency (`p95_ms` in the [latency table](results/ofa/latency/latency_table.csv)) is not. Medians for the same sub-network varied by up to 39% between rounds.

## Not done

These would make the results stronger. None is planned.

1. Run a classical baseline, such as LDA on standard EMG features, on the same split.
2. Repeat the training over several seeds, following the [multi-seed protocol](docs/MULTISEED.md).
3. Measure latency on the real target device, on an idle machine.

The full list is in the [roadmap](docs/ROADMAP.md).

## Development

```
make lint && make test           # no model downloads needed
make smoke                       # whole pipeline on tiny synthetic data, about a minute on CPU
ofa-transformer prepare-data --set split.search_val_subjects=4 --set output.out_dir=runs/ofa_data_sv
                                 # the 22/5/5/4 split behind the results; downloads the 16.9 MB UCI zip once
```

Without `make`, run `python -m ruff check .` and `python -m pytest -q`. Commands for training, evaluation, latency and search are in the [documentation](docs/ofa_transformer.md). A CPU `Dockerfile` and a ruff `.pre-commit-config.yaml` are provided.

CI runs the linter and tests on Ubuntu and Windows with Python 3.10-3.12, plus a packaging job and jobs with CPU torch.

| Folder | Contents |
| --- | --- |
| [`ofa_transformer/`](docs/ofa_transformer.md) | supernet, latency table and predictor, search, demo |
| [`common/`](common/src/ort_common) | shared helpers: config, latency statistics, reporting |
| [`results/ofa/`](results/ofa/) | the result files cited above; checkpoints and ONNX files are not in the repository |
| [`archive/`](archive/README.md) | earlier experiments |

## Archive: earlier ONNX Runtime experiments

These are still installable and tested; see [`archive/`](archive/README.md).

- [`archive/bert_qa/`](archive/docs/bert_seq2seq_results.md): BERT-large question answering, exported and optimised with fp16. The only numbers are from one 2023 notebook run on unrecorded hardware; the later scripts have not been run on real models.
- [`archive/seq2seq_translation/`](archive/docs/bert_seq2seq_results.md): M2M100 (418M) encoder and decoder export. It has two single timings, so treat them as anecdotal.
- [`archive/thermal_detection/`](archive/thermal_detection/README.md): thermal person detection, with INT8 and fp16 comparison. The dataset is not stored here.
- [`archive/spatial_captioning/`](archive/spatial_captioning/README.md): toy latency benchmarks for captioning and VQA models. Quality was not evaluated.

What was dropped from the original notebooks is listed in [archive/LEGACY_NOTES.md](archive/LEGACY_NOTES.md).

## Models, data and licences

Code: MIT, see [LICENSE](LICENSE). This repository contains no model weights. Licences below are as stated on the Hugging Face pages on 2026-12-19.

| Item | Licence | Notes |
| --- | --- | --- |
| UCI EMG Data for Gestures | CC BY 4.0 | Lobov et al., Sensors 18(4):1122, 2018, doi:10.3390/s18041122 |
| `madlag/bert-large-uncased-whole-word-masking-finetuned-squadv2` | not stated on the model card | Licence unknown: used only as a PyTorch baseline in the 2023 notebook. No weights or ONNX files from it are in this repo or its history; do not redistribute any. |
| `madlag/bert-large-uncased-wwm-squadv2-x2.63-f82.6-d16-hybrid-v1` | MIT | The pruned variant that was exported |
| `facebook/m2m100_418M` | MIT | Fan et al. 2020, "Beyond English-Centric Multilingual Machine Translation", arXiv:2010.11125. |
| SQuAD v2 (`rajpurkar/squad_v2`) | CC BY-SA 4.0 (per dataset metadata) | Rajpurkar, Jia, Liang 2018, arXiv:1806.03822; Rajpurkar et al. 2016, arXiv:1606.05250. |

## Finished

Finished on 26 December 2026. No further work is planned.
Known limits: see [Limits](#limits) and [Not done](#not-done).
