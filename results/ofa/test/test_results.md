# Test results (supernet, checkpoint epoch 80, n=1808)

| arch | params | accuracy | macro-F1 | recall rest | recall fist | recall wrist_flexion | recall wrist_extension | recall radial_deviation | recall ulnar_deviation |
|---|---|---|---|---|---|---|---|---|---|
| min | 58,118 | 0.8274 | 0.8266 | 0.960 | 0.897 | 0.808 | 0.838 | 0.711 | 0.741 |
| max | 1,205,126 | 0.8335 | 0.8329 | 0.947 | 0.945 | 0.825 | 0.861 | 0.684 | 0.731 |
| random:7 | 257,222 | 0.8291 | 0.8278 | 0.938 | 0.924 | 0.848 | 0.874 | 0.673 | 0.708 |
| runs/ofa_report/archs/c02.json | 390,214 | 0.8424 | 0.8413 | 0.954 | 0.935 | 0.875 | 0.858 | 0.707 | 0.718 |
| runs/ofa_report/archs/c03.json | 357,126 | 0.8319 | 0.8315 | 0.944 | 0.876 | 0.902 | 0.861 | 0.694 | 0.704 |

Test numbers are from the one-shot test split (not used for any selection).
Split usage: `val` (select_val) picks the checkpoint/epoch during training; `search_val` is only for the architecture search (never for checkpoint selection); `test` is scored once per checkpoint by `evaluate`.

Winner's curse: any number on a split that was used to pick the winner (best epoch on select_val, top architecture on search_val) is optimistically biased. Report only numbers on a split that did not take part in the selection (test, scored once), and confirm searched architectures by standalone retraining.
