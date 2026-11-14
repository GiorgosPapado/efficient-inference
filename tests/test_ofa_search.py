"""Phase 5: evolutionary search core, torch-free (synthetic accuracy landscape + fake latency predictor)."""
import json
import math

import numpy as np
import pytest

from ofa_transformer import search as S
from ofa_transformer.elastic import ArchConfig, SearchSpace

SP = SearchSpace()
TARGET_H = (2, 8, 4, 4, 8, 2)
TARGET_F = (512, 128, 256, 512, 128, 256)


class FakePredictor:
    """Latency (ms) grows with params and depth; no hardware needed."""
    extra: dict = {}

    def predict(self, arch):
        return SP.count_parameters(arch) / 1e5 + 0.1 * arch.depth


def landscape(arch):
    """Per-layer sweet spots (rugged, interacting with depth) plus a mild size term."""
    s = 0.0
    for i, (h, f) in enumerate(zip(arch.heads, arch.ffn)):
        s += 1 - 0.5 * abs(math.log2(h / TARGET_H[i])) / 2 - 0.5 * abs(math.log2(f / TARGET_F[i])) / 2
    return 0.7 * s / 6 + 0.2 * arch.depth / 6 + 0.1 * arch.d_model / 128


class Counting:
    def __init__(self, fn=landscape):
        self.fn, self.calls = fn, []

    def __call__(self, arch):
        self.calls.append(arch)
        return self.fn(arch)


BUDGET = S.Budget(max_latency_ms=2.5)


def small_run(seed=0, fn=None, budget=BUDGET, **kw):
    kw = {"population_size": 20, "generations": 5, **kw}
    return S.EvolutionSearch(SP, fn or landscape, budget, FakePredictor(), seed=seed, **kw).run()


def test_deterministic_per_seed():
    a, b, c = small_run(1), small_run(1), small_run(2)
    assert a.to_dict() == b.to_dict()
    assert a.to_dict() != c.to_dict()


def test_everything_feasible_and_valid():
    r = small_run(3)
    assert r.evaluated
    for rec in r.evaluated:
        arch = ArchConfig.from_dict(rec["arch"])
        assert SP.is_valid(arch) and BUDGET.feasible(arch, SP, FakePredictor())
        SP.encode(arch)
    assert len(r.top_k) == 5 and len({json.dumps(t["arch"]) for t in r.top_k}) == 5
    accs = [t["accuracy"] for t in r.top_k]
    assert accs == sorted(accs, reverse=True)
    assert r.history[-1]["evaluations"] == r.evaluations and len(r.history) == 6


def test_cache_prevents_reevaluation():
    fn = Counting()
    r = small_run(4, fn=fn)
    assert len(fn.calls) == len(set(fn.calls)) == r.evaluations
    ev = S.Evaluator(SP, fn)
    ev(SP.min_arch())
    ev(SP.min_arch())
    assert ev.evaluations == 1


def test_dict_accuracy_and_per_subject():
    ev = S.Evaluator(SP, lambda a: {"accuracy": 0.5, "per_subject": [0.4, 0.6]}, FakePredictor())
    rec = ev(SP.min_arch())
    assert rec["accuracy"] == 0.5 and rec["per_subject"] == [0.4, 0.6] and rec["latency_ms"] > 0


def test_infeasible_budget_errors():
    with pytest.raises(S.InfeasibleBudgetError, match="infeasible"):
        S.EvolutionSearch(SP, landscape, S.Budget(max_params=10), FakePredictor()).run()
    with pytest.raises(S.InfeasibleBudgetError):
        S.largest_feasible_arch(SP, S.Budget(max_latency_ms=0.01), FakePredictor())
    with pytest.raises(ValueError, match="predictor"):
        S.Budget(max_latency_ms=1).feasible(SP.min_arch(), SP, None)


def test_tight_budget_still_feasible():
    tight = S.Budget(max_params=SP.count_parameters(SP.min_arch()) + 1000)
    r = S.EvolutionSearch(SP, landscape, tight, population_size=10, generations=3, seed=0).run()
    assert all(tight.feasible(ArchConfig.from_dict(x["arch"]), SP) for x in r.evaluated)


def test_budget_dimensions():
    a = SP.max_arch()
    assert not S.Budget(max_macs=1).feasible(a, SP)
    assert S.Budget(max_macs=10**12, max_params=10**9, max_onnx_bytes=10**10).feasible(a, SP)
    assert not S.Budget(max_onnx_bytes=1000).feasible(a, SP)
    assert S.Budget().feasible(a, SP)


def test_latent_genes_and_operators_valid():
    rng = np.random.default_rng(0)
    pa, pb = (S.random_genome(SP, rng) for _ in range(2))
    for _ in range(500):
        for g in (S.mutate(SP, pa, rng, 0.3), S.crossover(SP, pa, pb, rng), S.random_genome(SP, rng)):
            arch = g.decode()
            SP.validate(arch)
            assert len(arch.heads) == len(arch.ffn) == arch.depth
            SP.encode(arch)
    g = S.genome_from_arch(SP, SP.min_arch())
    assert g.decode() == SP.min_arch() and len(g.heads) == max(SP.depth_choices)
    # raising depth reuses latent slots and stays valid
    SP.validate(S.Genome(6, g.d_model, g.heads, g.ffn).decode())


def test_pareto_hand_cases():
    # (cost, acc): B dominates C; D is the cheapest; E equals A (duplicate)
    costs = [3, 2, 4, 1, 3]
    accs = [0.8, 0.7, 0.6, 0.5, 0.8]
    assert S.pareto_front(costs, accs) == [3, 1, 0]
    assert S.pareto_front([1, 2, 3], [0.9, 0.8, 0.7]) == [0]
    assert S.pareto_front([1, 2, 3], [0.1, 0.2, 0.3]) == [0, 1, 2]
    assert S.pareto_front([1, 1], [0.5, 0.9]) == [1]
    assert S.pareto_front([], []) == []


def test_rank_agreement_hand_cases():
    pytest.importorskip("scipy")
    r = S.rank_agreement([1, 2, 3, 4], [10, 20, 30, 40])
    assert r["kendall_tau"] == pytest.approx(1) and r["spearman_rho"] == pytest.approx(1)
    r = S.rank_agreement([1, 2, 3, 4], [4, 3, 2, 1])
    assert r["kendall_tau"] == pytest.approx(-1) and r["spearman_rho"] == pytest.approx(-1)
    r = S.rank_agreement([1, 2, 3, 4], [1, 2, 4, 3])   # one discordant pair of 6
    assert r["kendall_tau"] == pytest.approx(4 / 6) and r["spearman_rho"] == pytest.approx(0.8)
    assert math.isnan(S.rank_agreement([1, 1, 1], [1, 2, 3])["kendall_tau"])
    with pytest.raises(ValueError):
        S.rank_agreement([1], [1])


def test_largest_feasible_arch():
    pred = FakePredictor()
    a = S.largest_feasible_arch(SP, BUDGET, pred)
    assert BUDGET.feasible(a, SP, pred)
    assert S.largest_feasible_arch(SP, S.Budget(), pred) == SP.max_arch()
    # no single-step growth of one gene stays feasible and larger is not required; sanity: not the min arch
    assert SP.count_parameters(a) > SP.count_parameters(SP.min_arch())


def test_budgets_from_quantiles():
    bs = S.budgets_from_quantiles(SP, FakePredictor(), [0.1, 0.5, 0.9], n_samples=300, seed=0)
    lat = [b.max_latency_ms for b in bs]
    assert lat == sorted(lat) and lat[0] < lat[-1]
    assert bs == S.budgets_from_quantiles(SP, FakePredictor(), [0.1, 0.5, 0.9], n_samples=300, seed=0)


def test_ea_beats_random_search_equal_evaluations():
    ea_best, rs_best = [], []
    for seed in range(10):
        r = S.EvolutionSearch(SP, landscape, BUDGET, FakePredictor(), seed=seed, population_size=30,
                              generations=8).run()
        rnd = S.random_search(SP, landscape, BUDGET, FakePredictor(), n_evals=r.evaluations, seed=seed)
        assert rnd.evaluations == r.evaluations
        ea_best.append(r.top_k[0]["accuracy"])
        rs_best.append(rnd.top_k[0]["accuracy"])
    assert np.mean(ea_best) > np.mean(rs_best) + 0.01


def test_search_frontier_and_reports(tmp_path):
    fr = S.search_frontier(SP, None, landscape, FakePredictor(), quantiles=[0.3, 0.7], seed=0, population_size=16,
                           generations=3)
    assert len(fr.evolution) == len(fr.random) == len(fr.largest) == 2
    assert all(r.evaluations == e.evaluations for r, e in zip(fr.random, fr.evolution))
    accs = [r["accuracy"] for r in fr.pareto_latency]
    lats = [r["latency_ms"] for r in fr.pareto_latency]
    assert lats == sorted(lats) and accs == sorted(accs) and len(set(accs)) == len(accs)
    assert fr.pareto_params
    paths = S.save_results(fr, tmp_path)
    doc = json.loads(paths["json"].read_text())
    assert doc["budgets"] and doc["evolution"][0]["history"] and doc["evolution"][0]["top_k"]
    assert doc["config"]["population_size"] == 16 and doc["seed"] == 0
    md = paths["markdown"].read_text()
    assert "SEARCH validation split" in md and "standalone retraining" in md
    assert paths["csv"].read_text().startswith("budget_index,method,generation")
    with pytest.raises(ValueError):
        S.search_frontier(SP, None, landscape, None)
