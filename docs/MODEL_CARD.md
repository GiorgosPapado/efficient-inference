# Model card: OFA-style elastic transformer for sEMG gesture recognition

**No weights are shipped.** This repository contains code and small evidence files only (`results/ofa/`); checkpoints
and ONNX files live in the gitignored `runs/`. To get a model you train one (see
[ofa_transformer.md](ofa_transformer.md)).

## Intended use

- Research and engineering exploration of latency-constrained sub-network selection for 8-channel sEMG (Myo armband)
  gesture classification: one weight-sharing supernet, a CPU latency table and predictor, and an evolutionary search.
- Teaching / reference for the pipeline (data split by subject, guarded test ledger, ONNX export, latency predictor).

## Out of scope

- Any safety-relevant, medical or prosthetic-control use. No claim of accuracy on unseen subjects is made.
- Other sensors, sampling rates, electrode placements or gesture sets without retraining and re-validation.
- Quoting latency as a figure for any device other than the laptop it was measured on.

## Data

UCI "EMG Data for Gestures" (id 481): 36 subjects, 8-channel Myo armband, 6 core gestures. Licence **CC BY 4.0**.
Cite Lobov et al., Sensors 18(4):1122, 2018, doi:10.3390/s18041122. The data is downloaded by `prepare-data` outside
the repo and is not redistributed here. Splits are subject-wise (train 22 / val 5 / test 5 / search_val 4 subjects in
the committed run).

## Model

Strided Conv1d stem, learned positional embedding, pre-LN transformer blocks, mean pooling, linear classifier.
Elastic depth, width, heads and FFN size; 58,118 to 1,205,126 parameters. Trained with progressive shrinking, sandwich
sampling and self-distillation. Details: [ofa_transformer.md](ofa_transformer.md), rationale: [DECISIONS.md](DECISIONS.md).

## Evidence and limits

- Single seed, and no classical baseline has been run. Supernet select_val accuracy 0.8166 (max) / 0.8122 (min arch) at the selected epoch 80, on 5 subjects
  that also picked the epoch (optimistic); final epoch 0.790 / 0.796.
- Search accuracies are winner's-curse inflated and deliberately not reported.
- Latency: ONNX Runtime CPU, one laptop (i5-11400H), batch 1, per-arch noise up to 39%; predictor 5-fold CV MAPE 3.9%.
- Test split (5 subjects, 1808 windows, scored once on 2026-12-19): accuracy 0.827 (min arch) to 0.842 (search pick
  c02), max arch 0.833; see [`test_results.md`](../results/ofa/test/test_results.md). Single seed, no confidence
  interval. Radial and ulnar deviation recall is 0.67-0.74. No fairness or per-subject robustness analysis has been done.
- Code licence MIT; data licence CC BY 4.0 (attribution required for anything derived from it).
