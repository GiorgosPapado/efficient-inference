# Next steps

What would make the results stronger, in order. Current numbers are single-seed; see the README caveats.

## 1. More seeds
Run the protocol in [MULTISEED.md](MULTISEED.md) (supernets for seeds 0-4, standalone baselines for seeds 0-2) and report
mean and standard deviation on validation. The protocol was fixed before any test number was seen: do not change it
because of the scores in [`results/ofa/test/`](../results/ofa/test/test_results.md).

## 2. Finish the supernet-versus-standalone comparison
4 of 20 runs are done. Missing: `ce_only` for c04-c09 and all `compute_matched` runs, then Kendall tau over the 10
architectures with a bootstrap interval. Commands: [TRAINING_HANDOVER.md](TRAINING_HANDOVER.md). Add the tau script to the
repo, because the n=4 value was computed with a script that is not in it.

## 3. Better evaluation
Use several subject splits and report intervals. The 5 test subjects have already been scored once, so later design
choices must not be tuned against them. Look at why radial and ulnar deviation are the weakest classes, using validation
data only.

## 4. Latency on the real target
Re-measure the latency table on the target runtime and device, on an otherwise idle machine, and refit the predictor. The
current table is a CPU proxy from one laptop with up to 39% per-architecture noise.

## 5. Compression
Try INT8 quantization and pruning on the selected sub-networks and compare accuracy and latency. Neither has been run.

## 6. Housekeeping
Pin dependencies in a lockfile and version the data and model artifacts.
