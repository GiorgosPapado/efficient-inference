# Roadmap

What would make the results stronger, in order. All current accuracies are from one seed; see the limits in the [README](../README.md#limits).

1. **Run a classical baseline.** None has been run. Train a simple method, such as LDA on standard EMG features, on the same training subjects and report it next to the sub-networks. Choose its settings on validation data only.
2. **Use more seeds.** Follow the protocol in [MULTISEED.md](MULTISEED.md): supernets for seeds 0-4 and standalone baselines for seeds 0-2, reported as mean and standard deviation. The protocol was fixed before any test number was seen, so do not change it because of the [test scores](../results/ofa/test/test_results.md).
3. **Finish the comparison with separately trained models.** 4 of 20 runs are done. Still missing are `ce_only` for c04-c09 and all `compute_matched` runs. Commands: [Reproducing the committed run](ofa_transformer.md#reproducing-the-committed-run). The rank-correlation script must be added too, because the value for the first 4 came from a script that is not in the repository.
4. **Improve the evaluation.** Use several subject splits and report intervals. The 5 test subjects have been scored once, so later choices must not be tuned against them. Study the weakest classes, radial and ulnar deviation, on validation data.
5. **Measure latency on the real target.** Repeat the latency table on the target device, on an idle machine, and refit the predictor.
6. **Try compression.** Apply INT8 quantization and pruning to the selected sub-networks. Neither has been run.
7. **Pin the environment.** Add a lockfile, and version the data and model files.
