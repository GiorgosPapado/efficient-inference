# Evolutionary architecture search

Module: `ofa_transformer/src/ofa_transformer/search.py`. Config template: `ofa_transformer/src/ofa_transformer/configs/search.yaml` (packaged; the legacy
`ofa_transformer/configs/search.yaml` path is resolved to it from any working directory).
The core is torch-free and decoupled from training: the accuracy oracle is injected as a callable.

## Algorithm

Per budget, one evolutionary search (OFA / HAT style):

1. Genome = `(depth, d_model, heads[L], ffn[L])`, `L = max(depth_choices)`. Only the first `depth` entries of
   `heads`/`ffn` are decoded into the `ArchConfig`. Slots beyond the active depth are **latent genes**: they are
   kept and inherited but ignored, so every genome decodes to an arch that passes `SearchSpace.validate` and
   `encode`, and a later depth increase reuses them. `elastic.py` is not modified.
2. Initial population: the min arch plus random feasible, de-duplicated archs (rejection sampling, `max_tries`
   attempts each).
3. Each generation: evaluate (cached), keep the top `parent_ratio` as parents (elitism, unchanged), then fill the
   rest half by mutation (each gene resampled with probability `mutation_prob`) and half by uniform crossover of two
   parents. Children are rejection-sampled until feasible and not already in the population; if that fails, a
   random feasible arch is used.
4. `generations + 1` populations are evaluated; the per-generation history records best, mean, population size and
   cumulative evaluations. Top-k are the k best distinct archs ever evaluated.

An infeasible budget (even the smallest arch violates it) raises `InfeasibleBudgetError`.

## Parameters

| parameter | default | meaning |
|---|---|---|
| `population_size` | 100 | individuals per generation |
| `generations` | 30 | evolution rounds |
| `parent_ratio` | 0.25 | fraction kept as parents/elites |
| `mutation_prob` | 0.1 | per-gene resample probability |
| `max_tries` | 200 | rejection-sampling attempts per individual |
| `top_k` | 5 | distinct archs returned per budget |
| `seed` | 0 | numpy `Generator` seed; runs are deterministic |

`Budget(max_latency_ms, max_params, max_macs, max_onnx_bytes)`: any subset; all set limits must hold. Latency uses
`LatencyPredictor.predict` (ms, loaded from `predictor.json`); params/MACs are analytic; ONNX bytes use the
predictor's `onnx_bytes_fit` (default 4 bytes/param).

## API summary

- `EvolutionSearch(space, accuracy_fn, budget, predictor, ...).run() -> SearchResult`
- `random_search(...)` (same number of evaluations) and `largest_feasible_arch` / `largest_arch_baseline` (greedy
  shrink from the max arch; one evaluation).
- `search_frontier(space, budgets | quantiles, accuracy_fn, predictor, ...) -> FrontierResult`: one EA per budget
  (explicit or latency quantiles of the predictor over a random sample), baselines at equal evaluation count,
  Pareto fronts (accuracy vs predicted latency, accuracy vs params) over all EA-evaluated archs.
- `pareto_front(costs, accuracies)`, `rank_agreement(a, b)` (Kendall tau-b, Spearman rho).
- `save_results(frontier, out_dir)` writes `search_result.json`, `frontier.md`, `history.csv`, and `frontier.png`
  when matplotlib is installed.

## Plugging in the real supernet accuracy

`AccuracyFn = Callable[[ArchConfig], float | dict]`. A dict must contain `accuracy` and may contain `per_subject`
(list of per-subject accuracies, for later bootstrap confidence intervals).

The adapter lives in `ofa_transformer/search_adapter.py` (needs torch):

```python
def build_accuracy_fn(checkpoint, data_dir, split="search_val", *, device="cpu", batch_size=512,
                      allow_select_val=False) -> AccuracyFn: ...
```

It loads the supernet (`weights_only`), activates each sub-architecture and returns `{"accuracy", "per_subject"}`
(per-subject list ordered by subject id) on the given split. The supernet uses pre-LN blocks without batch norm, so
no normalisation re-calibration is done. Because every arch is evaluated at most once per search (cache), the cost
is `evaluations` supernet passes over that split.

Guards:

- The checkpoint is bound to the data: npz sha256 of train/val/the chosen split, all subject lists and the
  normaliser statistics must equal the ones stored at training time, otherwise `DataMismatchError`. A checkpoint
  without a data identity is refused.
- Only `search_val` (default) and `val` are accepted, and `val` only with `allow_select_val=True` (config key
  `allow_select_val: true`); otherwise it raises `ValueError`. `train` and `test` raise `ValueError`; the test npz is never
  opened (its hash is only compared through `data_manifest.json`) and the test ledger is never touched.
- `search_val` exists only if `prepare-data` ran with `split.search_val_subjects > 0` before training.
  `val` is the select split used for checkpoint selection, so scores on it are more optimistic.

CLI (`search.yaml`, any value overridable with `--set`):

```
ofa-transformer search --config ofa_transformer/configs/search.yaml \
    [--set checkpoint=runs/ofa_train/main/supernet_best.pt --set search.generations=5 ...]
# -> runs/ofa_search/{search_result.json,frontier.md,history.csv[,frontier.png]}
```

The latency predictor is optional (`predictor.json`); without it only `max_params` / `max_macs` budgets work and
`latency_quantiles` cannot be used (set `budgets` explicitly).

## Winner's-curse caveat

The search picks the maximum over thousands of noisy supernet accuracy estimates on one split, so the winner's
reported accuracy is optimistically biased, and the supernet ranking need not match standalone training. Before
reporting any result: retrain winners standalone, and use `rank_agreement` on a sample of archs (supernet vs
standalone accuracy) to check how far the supernet can be trusted. Every generated `frontier.md` carries an
explicit warning line to this effect.

**Never quote search_val accuracy as a result.** Final candidates must be retrained standalone and evaluated
once through the test ledger.

Reporting conventions:

- Accuracies are labelled `search_val_accuracy` in `frontier.md` and `search_result.json`, next to a subject-level
  LCB: mean minus one standard error across the per-subject accuracies (`std(ddof=1)/sqrt(n)`, n stated in the
  cell). With fewer than 3 subjects the LCB is unavailable. The LCB does not correct the selection bias.
- `split: val` is the split that selected the checkpoint; it is refused unless `allow_select_val: true` is set
  (a loud warning is logged). Prefer `search_val`.
- `search_result.json` has a `provenance` block: `split`, checkpoint file name/path/sha256 (best vs last is visible
  from the file name) and the checkpoint's `data_identity`.
- Config: `checkpoint` and `data_dir` are required; `predictor`, if set, must exist (else `FileNotFoundError`;
  omit or null for none); `batch_size` defaults to 512.
