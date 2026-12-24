# Design decisions

Every number below comes from the committed files in [`results/ofa/`](../results/ofa/) or the [README](../README.md);
nothing else is claimed. Read the README caveats first: single seed, 5 validation subjects, CPU latency proxy, test
split scored once on seed 0 with no confidence interval.

## Problem

Classify hand gestures from 8-channel Myo armband sEMG (UCI "EMG Data for Gestures", 6 core gestures, 200 ms windows)
on an **edge device with a latency budget**. The budget is not known in advance: a different headset or phone gives a
different limit. The question is therefore not "what is the best model" but "what is the best model at X ms, for
several X, without paying for a separate training run per X".

## Why an elastic supernet plus latency-aware search

One weight-sharing transformer (depth {2,4,6}, d_model {64,96,128}, per-layer heads {2,4,8} and FFN {128,256,512};
about 1e8 architectures, 58,118 to 1,205,126 parameters) is trained once. Any sub-network is then extracted without
retraining, exported to ONNX, and priced by a latency predictor. A new budget costs a search, not a training run.

| Alternative | What it gives | Why it was not the main route | Cost / status here |
| --- | --- | --- | --- |
| Distillation into one small student | One good small model | One model per budget; needs a student shape chosen up front | Used **inside** supernet training (KD from a frozen copy of the max net). Not evaluated as a standalone alternative. |
| Pruning a trained model | Smaller version of one model | Gives a handful of points on one trade-off curve; unstructured sparsity does not reduce ONNX Runtime CPU latency by itself | Not run in this repo. |
| Post-training quantization | Smaller / faster weights | Orthogonal: it can be applied to any chosen sub-network afterwards | Not run for the sEMG model. |
| Train N standalone models | The reference answer per arch | Cost grows with N | 4 standalone runs of the 10 candidates finished: 198 s, 974 s, 544 s, 620 s on the GPU (2,336 s total). |

## Cost, as measured (seed 0, RTX 3060 Laptop GPU, i5-11400H CPU)

- Supernet training: 95 epochs, wall time 1,871 s (about 31 min, GPU), best epoch 80 chosen on select_val
  ([`train/metrics.json`](../results/ofa/train/metrics.json)).
- Latency table: 150 archs, 0.330-2.573 ms, ONNX Runtime CPU, batch 1. Building it took 13 min 33 s; fitting the
  predictor 30 s ([`report/REPORT.md`](../results/ofa/report/REPORT.md)).
- Predictor: ridge on log-latency, 5-fold CV MAPE 3.9%, Spearman 0.994, against 17.1% for linear-in-params and 15.1%
  for linear-in-MACs. Median per-arch measurement noise is 13.3% (max 39.1%), so the predictor error is of the order of
  the measurement noise.
- Evolutionary search: 1,770 distinct archs evaluated in 18 min 20 s on the GPU (population 100, 30 generations, two
  budgets). Search accuracies are winner's-curse inflated and are not reported as results.

Break-even is not computed: only 4 standalone runs exist and no per-budget comparison against a full set was run.

## When NOT to use this

- You need **one** model at **one** known budget: train that architecture directly. In the 4 archs compared, standalone
  training came within about +/-1.5 points of the supernet select_val accuracy, with mixed sign (n=4 archs) (e.g. smallest arch 0.8161 standalone best vs 0.8122
  supernet; both selection-biased), at 198 s for that arch. The n=4 comparison is uninformative about rank fidelity
  (tau 0.0, bootstrap CI [-1, 1]), so this is not evidence that the supernet is worse either.
- Your target hardware's latency does not look like the proxy used here (see limits). The table and predictor must be
  re-measured on the real device.
- The search space is not worth ~1e8 points: for a few budgets a hand-picked grid of 10-20 archs is simpler.
- You need guarantees on accuracy. The only test numbers are one seed on 5 subjects ([`test_results.md`](../results/ofa/test/test_results.md)).

## What it would take to productionise

1. A fresh, untouched evaluation set: the test subjects have been scored once, so later design choices must not be tuned
   against them.
2. Several seeds and several subject splits; report intervals, not single numbers.
3. Re-measure the latency table on the real target runtime and device (the table is a CPU proxy), on an otherwise idle
   machine, and refit the predictor there.
4. Finish the supernet-vs-standalone comparison (6 of 10 candidates and all compute-matched runs are not done).
5. Evaluate quantization and pruning of the selected sub-networks; none has been run.
6. Pin dependencies in a lockfile generated in CI, add data/model versioning and a monitored release process. No
   weights are shipped today ([model card](MODEL_CARD.md)).

## Honest limits

- **Single seed** (seed 0). No multi-seed or multi-split study has been run.
- Supernet accuracies (0.8166 max arch, 0.8122 min arch at epoch 80) are on **5 validation subjects** that also chose
  the epoch; the final epoch gives 0.790 / 0.796. Treat them as optimistic with wide uncertainty.
- Latency is an ONNX Runtime **CPU proxy** on one laptop with another process using about 15-25% CPU, not the target.
  The machine was not idle, so the medians are usable but the tail latency (`p95_ms`) is not.
- The predictor's CV is random-architecture CV over the same 150 archs, not held-out hardware.
- The **test split was scored once**, on seed 0 and 5 subjects, with no confidence interval.
- **No classical baseline** (such as LDA on standard EMG features) has been run, so nothing here shows that a
  transformer is needed for this task.
- The supernet-vs-standalone check stopped at n=4 and was computed with a scratch script that is not in the repo.
