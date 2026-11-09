# supernet run (seed 0)

Selection: best mean-subnet val accuracy (select_val split).

Selected epoch 80: select_val accuracy max 0.8166, min 0.8122, mean subnet 0.8015.

Final epoch (95) select_val accuracy (not selected): mean subnet 0.7854, max 0.7902, min 0.7957.

Selection asymmetry: the supernet keeps the best epoch by mean accuracy over several archs, the standalone keeps the best epoch for its own single arch on select_val, so the standalone enjoys a larger selection advantage (winner's-curse inflation). Compare best-vs-best only with this in mind; the final-epoch numbers are the unselected like-for-like point.

These are select_val numbers (optimistic, the checkpoint was chosen on them), not test results.

Split usage: `val` (select_val) picks the checkpoint/epoch during training; `search_val` is only for the architecture search (never for checkpoint selection); `test` is scored once per checkpoint by `evaluate`.

Winner's curse: any number on a split that was used to pick the winner (best epoch on select_val, top architecture on search_val) is optimistically biased. Report only numbers on a split that did not take part in the selection (test, scored once), and confirm searched architectures by standalone retraining.
