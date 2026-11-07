"""Evolutionary architecture search over the elastic search space (phase 5, torch-free core).

Inspired by OFA / HAT: an evolutionary search with parents / crossover / mutation, under hard hardware budgets
(predicted latency, params, MACs, ONNX bytes). The accuracy oracle is injected (:data:`AccuracyFn`), so the
search is decoupled from training and can be tested with synthetic landscapes.

Genome: ``(depth, d_model, heads[L], ffn[L])`` with ``L = max(depth_choices)``. Only the first ``depth`` entries
of heads/ffn are decoded into an :class:`ArchConfig`; the remaining slots are LATENT genes that are kept and
inherited (so a later depth increase reuses them) but never affect the decoded arch. Every genome therefore
decodes to an arch that passes ``SearchSpace.validate`` and ``encode``.
"""
from __future__ import annotations

import csv
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .elastic import ArchConfig, SearchSpace
from .latency import count_macs, within_size_budget

# arch -> float, or dict with 'accuracy' and optionally 'per_subject' (list of per-subject accuracies)
AccuracyFn = Callable[[ArchConfig], "float | dict"]
WARNING_LINE = ("WARNING: accuracies come from the SEARCH validation split. Winners are selected on it (winner's "
                "curse), so re-check them on a different split and by standalone retraining before reporting "
                "them as results.")


class InfeasibleBudgetError(ValueError):
    """No arch satisfying the budget could be found."""


# ------------------------------------------------------------------------------------------------- budget

@dataclass(frozen=True)
class Budget:
    max_latency_ms: float | None = None
    max_params: float | None = None
    max_macs: float | None = None
    max_onnx_bytes: float | None = None

    def feasible(self, arch: ArchConfig, space: SearchSpace, predictor=None) -> bool:
        """True if `arch` is valid and meets every set limit. A latency limit needs a predictor."""
        if not space.is_valid(arch):
            return False
        if self.max_params is not None and not within_size_budget(space, arch, self.max_params, "params"):
            return False
        if self.max_onnx_bytes is not None:
            fit = getattr(predictor, "extra", {}).get("onnx_bytes_fit") if predictor is not None else None
            if not within_size_budget(space, arch, self.max_onnx_bytes, "onnx_bytes",
                                      tuple(fit) if fit else None):
                return False
        if self.max_macs is not None and count_macs(space, arch) > self.max_macs:
            return False
        if self.max_latency_ms is not None:
            if predictor is None:
                raise ValueError("max_latency_ms needs a latency predictor")
            if predictor.predict(arch) > self.max_latency_ms:
                return False
        return True

    def to_dict(self) -> dict:
        return asdict(self)


def budgets_from_quantiles(space: SearchSpace, predictor, quantiles: Sequence[float], n_samples: int = 500,
                           seed: int = 0) -> list[Budget]:
    """Latency budgets at the given quantiles of the predictor over a random sample of the space."""
    import random

    rng = random.Random(seed)
    lat = np.array([predictor.predict(space.random_arch(rng)) for _ in range(n_samples)])
    return [Budget(max_latency_ms=float(np.quantile(lat, q))) for q in quantiles]


# ------------------------------------------------------------------------------------------------- genome

@dataclass(frozen=True)
class Genome:
    depth: int
    d_model: int
    heads: tuple[int, ...]   # length L = max(depth_choices); entries beyond `depth` are latent
    ffn: tuple[int, ...]

    def decode(self) -> ArchConfig:
        return ArchConfig(self.depth, self.d_model, self.heads[:self.depth], self.ffn[:self.depth])


def _n_slots(space: SearchSpace) -> int:
    return max(space.depth_choices)


def _pick(rng: np.random.Generator, choices) -> int:
    return int(choices[int(rng.integers(len(choices)))])


def random_genome(space: SearchSpace, rng: np.random.Generator) -> Genome:
    n = _n_slots(space)
    return Genome(_pick(rng, space.depth_choices), _pick(rng, space.d_model_choices),
                  tuple(_pick(rng, space.heads_choices) for _ in range(n)),
                  tuple(_pick(rng, space.ffn_choices) for _ in range(n)))


def genome_from_arch(space: SearchSpace, arch: ArchConfig) -> Genome:
    """Embed an arch; latent slots repeat the last active layer."""
    pad = _n_slots(space) - arch.depth
    return Genome(arch.depth, arch.d_model, arch.heads + (arch.heads[-1],) * pad, arch.ffn + (arch.ffn[-1],) * pad)


def mutate(space: SearchSpace, g: Genome, rng: np.random.Generator, prob: float = 0.1) -> Genome:
    """Resample each gene (depth, d_model, every heads/ffn slot) independently with probability `prob`."""
    def m(v, choices):
        return _pick(rng, choices) if rng.random() < prob else v

    return Genome(m(g.depth, space.depth_choices), m(g.d_model, space.d_model_choices),
                  tuple(m(h, space.heads_choices) for h in g.heads), tuple(m(f, space.ffn_choices) for f in g.ffn))


def crossover(space: SearchSpace, a: Genome, b: Genome, rng: np.random.Generator) -> Genome:
    """Uniform crossover: each gene is taken from either parent with probability 1/2."""
    def c(x, y):
        return x if rng.random() < 0.5 else y

    return Genome(c(a.depth, b.depth), c(a.d_model, b.d_model),
                  tuple(c(x, y) for x, y in zip(a.heads, b.heads)), tuple(c(x, y) for x, y in zip(a.ffn, b.ffn)))


# ------------------------------------------------------------------------------------------------- evaluation

class Evaluator:
    """Wraps an AccuracyFn with a per-arch cache and an evaluation counter; adds predicted costs."""

    def __init__(self, space: SearchSpace, accuracy_fn: AccuracyFn, predictor=None):
        self.space, self.accuracy_fn, self.predictor = space, accuracy_fn, predictor
        self.cache: dict[ArchConfig, dict] = {}
        self.evaluations = 0

    def __call__(self, arch: ArchConfig) -> dict:
        rec = self.cache.get(arch)
        if rec is None:
            out = self.accuracy_fn(arch)
            self.evaluations += 1
            if isinstance(out, dict):
                acc, per = float(out["accuracy"]), out.get("per_subject")
            else:
                acc, per = float(out), None
            rec = {"arch": arch.to_dict(), "accuracy": acc,
                   "per_subject": [float(v) for v in per] if per is not None else None,
                   "latency_ms": float(self.predictor.predict(arch)) if self.predictor is not None else None,
                   "params": int(self.space.count_parameters(arch)), "macs": int(count_macs(self.space, arch))}
            self.cache[arch] = rec
        return rec


@dataclass
class SearchResult:
    method: str
    budget: Budget
    seed: int
    history: list[dict]
    top_k: list[dict]
    evaluations: int
    evaluated: list[dict]

    def to_dict(self) -> dict:
        return {"method": self.method, "budget": self.budget.to_dict(), "seed": self.seed,
                "history": self.history, "top_k": self.top_k, "evaluations": self.evaluations}


def _top_k(ev: Evaluator, k: int) -> list[dict]:
    return sorted(ev.cache.values(), key=lambda r: -r["accuracy"])[:k]


class EvolutionSearch:
    def __init__(self, space: SearchSpace, accuracy_fn: AccuracyFn, budget: Budget | None = None, predictor=None,
                 *, seed: int = 0, population_size: int = 100, generations: int = 30, parent_ratio: float = 0.25,
                 mutation_prob: float = 0.1, max_tries: int = 200, top_k: int = 5):
        self.space, self.budget, self.predictor = space, budget or Budget(), predictor
        self.seed, self.population_size, self.generations = seed, population_size, generations
        self.parent_ratio, self.mutation_prob = parent_ratio, mutation_prob
        self.max_tries, self.top_k = max_tries, top_k
        self.rng = np.random.default_rng(seed)
        self.evaluator = Evaluator(space, accuracy_fn, predictor)

    def feasible(self, arch: ArchConfig) -> bool:
        return self.budget.feasible(arch, self.space, self.predictor)

    @property
    def evaluations(self) -> int:
        return self.evaluator.evaluations

    def _sample(self, make: Callable[[], Genome], taken: set[ArchConfig]) -> Genome | None:
        for _ in range(self.max_tries):
            g = make()
            a = g.decode()
            if a not in taken and self.feasible(a):
                return g
        return None

    def _init_population(self) -> list[Genome]:
        sp = self.space
        if not self.feasible(sp.min_arch()):
            raise InfeasibleBudgetError(f"budget {self.budget} is infeasible: even the smallest arch "
                                        f"{sp.min_arch().to_dict()} violates it")
        pop = [genome_from_arch(sp, sp.min_arch())]
        taken = {pop[0].decode()}
        while len(pop) < self.population_size:
            g = self._sample(lambda: random_genome(sp, self.rng), taken)
            if g is None:
                break
            taken.add(g.decode())
            pop.append(g)
        return pop

    def run(self) -> SearchResult:
        sp, rng, ev = self.space, self.rng, self.evaluator
        pop = self._init_population()
        history: list[dict] = []
        n_par = max(1, int(round(self.parent_ratio * self.population_size)))
        for gen in range(self.generations + 1):
            scored = sorted(((ev(g.decode())["accuracy"], i, g) for i, g in enumerate(pop)),
                            key=lambda t: (-t[0], t[1]))
            accs = [s[0] for s in scored]
            history.append({"generation": gen, "best": accs[0], "mean": float(np.mean(accs)),
                            "population": len(pop), "evaluations": ev.evaluations})
            if gen == self.generations:
                break
            parents = [s[2] for s in scored[:n_par]]
            new = list(parents)                                   # elitism: parents survive unchanged
            taken = {g.decode() for g in new}
            n_mut = (self.population_size - len(new)) // 2
            n_cross = self.population_size - len(new) - n_mut

            def pick_parent():
                return parents[int(rng.integers(len(parents)))]

            for kind, n in (("mut", n_mut), ("cross", n_cross)):
                for _ in range(n):
                    if kind == "mut":
                        def make():
                            return mutate(sp, pick_parent(), rng, self.mutation_prob)
                    else:
                        def make():
                            return crossover(sp, pick_parent(), pick_parent(), rng)
                    g = self._sample(make, taken) or self._sample(lambda: random_genome(sp, rng), taken)
                    if g is not None:
                        taken.add(g.decode())
                        new.append(g)
            pop = new
        return SearchResult("evolution", self.budget, self.seed, history, _top_k(ev, self.top_k), ev.evaluations,
                            list(ev.cache.values()))


# ------------------------------------------------------------------------------------------------- baselines

def random_search(space: SearchSpace, accuracy_fn: AccuracyFn, budget: Budget, predictor=None, *,
                  n_evals: int, seed: int = 0, top_k: int = 5, max_tries: int = 200) -> SearchResult:
    """Uniform random feasible archs (distinct), `n_evals` accuracy evaluations."""
    rng = np.random.default_rng(seed)
    ev = Evaluator(space, accuracy_fn, predictor)
    if not budget.feasible(space.min_arch(), space, predictor):
        raise InfeasibleBudgetError(f"budget {budget} is infeasible: even the smallest arch violates it")
    hist: list[dict] = []
    best = -float("inf")
    while ev.evaluations < n_evals:
        for _ in range(max_tries):
            a = random_genome(space, rng).decode()
            if a not in ev.cache and budget.feasible(a, space, predictor):
                best = max(best, ev(a)["accuracy"])
                break
        else:
            break
        hist.append({"generation": len(hist), "best": best, "evaluations": ev.evaluations})
    return SearchResult("random", budget, seed, hist, _top_k(ev, top_k), ev.evaluations, list(ev.cache.values()))


def _shrink_neighbors(space: SearchSpace, a: ArchConfig) -> list[ArchConfig]:
    def below(v, choices):
        lower = [c for c in choices if c < v]
        return max(lower) if lower else None

    out = []
    d = below(a.depth, space.depth_choices)
    if d is not None:
        out.append(ArchConfig(d, a.d_model, a.heads[:d], a.ffn[:d]))
    m = below(a.d_model, space.d_model_choices)
    if m is not None:
        out.append(ArchConfig(a.depth, m, a.heads, a.ffn))
    for i in range(a.depth):
        h = below(a.heads[i], space.heads_choices)
        if h is not None:
            out.append(ArchConfig(a.depth, a.d_model, a.heads[:i] + (h,) + a.heads[i + 1:], a.ffn))
        f = below(a.ffn[i], space.ffn_choices)
        if f is not None:
            out.append(ArchConfig(a.depth, a.d_model, a.heads, a.ffn[:i] + (f,) + a.ffn[i + 1:]))
    return out


def largest_feasible_arch(space: SearchSpace, budget: Budget, predictor=None) -> ArchConfig:
    """Heuristic: start at the max arch and greedily take the single-step shrink that keeps the most parameters
    until the budget is met. Needs no accuracy evaluations."""
    a = space.max_arch()
    while not budget.feasible(a, space, predictor):
        nb = _shrink_neighbors(space, a)
        if not nb:
            raise InfeasibleBudgetError(f"budget {budget} is infeasible: even the smallest arch violates it")
        a = max(nb, key=lambda x: (space.count_parameters(x), x.depth, x.d_model))
    return a


def largest_arch_baseline(space: SearchSpace, accuracy_fn: AccuracyFn, budget: Budget, predictor=None,
                          seed: int = 0) -> SearchResult:
    ev = Evaluator(space, accuracy_fn, predictor)
    ev(largest_feasible_arch(space, budget, predictor))
    return SearchResult("largest_feasible", budget, seed, [], _top_k(ev, 1), ev.evaluations,
                        list(ev.cache.values()))


# ------------------------------------------------------------------------------------------------- pareto

def pareto_front(costs: Sequence[float], accuracies: Sequence[float]) -> list[int]:
    """Indices of non-dominated points (minimise cost, maximise accuracy), sorted by increasing cost.
    A point is dominated if another is no worse on both and strictly better on one. Exact duplicates keep the
    first index only."""
    order = sorted(range(len(costs)), key=lambda i: (costs[i], -accuracies[i], i))
    front, best = [], -float("inf")
    for i in order:
        if accuracies[i] > best:
            front.append(i)
            best = accuracies[i]
    return front


def rank_agreement(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Kendall tau-b and Spearman rho between two score lists (e.g. supernet vs standalone accuracy)."""
    from scipy.stats import kendalltau, spearmanr

    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need two equal-length sequences with at least 2 items")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"kendall_tau": float("nan"), "spearman_rho": float("nan"), "n": len(a)}
    return {"kendall_tau": float(kendalltau(a, b).statistic), "spearman_rho": float(spearmanr(a, b).statistic),
            "n": len(a)}


# ------------------------------------------------------------------------------------------------- frontier

@dataclass
class FrontierResult:
    seed: int
    config: dict
    budgets: list[Budget]
    evolution: list[SearchResult]
    random: list[SearchResult]
    largest: list[SearchResult]
    evaluated: list[dict]            # union over all EA runs (de-duplicated)
    pareto_latency: list[dict]       # accuracy vs predicted latency (empty without predictor)
    pareto_params: list[dict]        # accuracy vs params


def search_frontier(space: SearchSpace, budgets: Sequence[Budget] | None, accuracy_fn: AccuracyFn, predictor=None,
                    *, quantiles: Sequence[float] | None = None, seed: int = 0, population_size: int = 100,
                    generations: int = 30, parent_ratio: float = 0.25, mutation_prob: float = 0.1, top_k: int = 5,
                    baselines: bool = True) -> FrontierResult:
    """One EA per budget (explicit, or latency quantiles of the predictor), plus optional baselines with the same
    number of accuracy evaluations. Pareto fronts are computed over every arch evaluated by the EAs."""
    if budgets is None:
        if not quantiles or predictor is None:
            raise ValueError("give budgets, or quantiles together with a predictor")
        budgets = budgets_from_quantiles(space, predictor, quantiles, seed=seed)
    cfg = {"population_size": population_size, "generations": generations, "parent_ratio": parent_ratio,
           "mutation_prob": mutation_prob, "top_k": top_k, "quantiles": list(quantiles) if quantiles else None}
    evo, rnd, lrg = [], [], []
    for i, b in enumerate(budgets):
        r = EvolutionSearch(space, accuracy_fn, b, predictor, seed=seed + i, population_size=population_size,
                            generations=generations, parent_ratio=parent_ratio, mutation_prob=mutation_prob,
                            top_k=top_k).run()
        evo.append(r)
        if baselines:
            rnd.append(random_search(space, accuracy_fn, b, predictor, n_evals=r.evaluations, seed=seed + i,
                                     top_k=top_k))
            lrg.append(largest_arch_baseline(space, accuracy_fn, b, predictor, seed + i))
    seen: dict[str, dict] = {}
    for r in evo:
        for rec in r.evaluated:
            seen.setdefault(json.dumps(rec["arch"], sort_keys=True), rec)
    allrecs = list(seen.values())
    accs = [r["accuracy"] for r in allrecs]
    pl: list[dict] = []
    if predictor is not None and allrecs:
        pl = [allrecs[i] for i in pareto_front([r["latency_ms"] for r in allrecs], accs)]
    pp = [allrecs[i] for i in pareto_front([r["params"] for r in allrecs], accs)] if allrecs else []
    return FrontierResult(seed, cfg, list(budgets), evo, rnd, lrg, allrecs, pl, pp)


# ------------------------------------------------------------------------------------------------- reporting

def _arch_summary(a: dict) -> str:
    return f"d{a['depth']} m{a['d_model']} h{'/'.join(map(str, a['heads']))} f{'/'.join(map(str, a['ffn']))}"


def _fmt(v, spec="{:.3f}") -> str:
    return "-" if v is None else spec.format(v)


def subject_lcb(per_subject) -> float | None:
    """Subject-level lower confidence bound: mean - one standard error across subjects.

    With n subjects, LCB = mean(acc_i) - std(acc_i, ddof=1) / sqrt(n). Needs n >= 3; with fewer (or no
    ``per_subject``) the LCB is unavailable and ``None`` is returned. It ignores selection bias, so it does not
    remove the winner's curse.
    """
    if not per_subject or len(per_subject) < 3:
        return None
    n = len(per_subject)
    m = sum(per_subject) / n
    var = sum((v - m) ** 2 for v in per_subject) / (n - 1)
    return m - (var / n) ** 0.5


def _lcb_cell(rec: dict) -> str:
    per = rec.get("per_subject")
    v = subject_lcb(per)
    return f"n/a (n={len(per) if per else 0})" if v is None else f"{v:.4f} (n={len(per)})"


def _relabel(obj):
    """Copy of a result tree with record key 'accuracy' renamed 'search_val_accuracy' and an LCB field added."""
    if isinstance(obj, dict):
        out = {("search_val_accuracy" if k == "accuracy" else k): _relabel(v) for k, v in obj.items()}
        if "accuracy" in obj and "arch" in obj:
            out["search_val_lcb"] = subject_lcb(obj.get("per_subject"))
            out["n_subjects"] = len(obj["per_subject"]) if obj.get("per_subject") else 0
        return out
    if isinstance(obj, list):
        return [_relabel(v) for v in obj]
    return obj


def frontier_markdown(fr: FrontierResult) -> str:
    lines = ["# Search frontier", "", WARNING_LINE, "",
             "| budget | method | arch | pred. latency (ms) | params | MACs | "
             "search_val_accuracy | LCB (mean-1SE) | evals |",
             "|---|---|---|---|---|---|---|---|---|"]
    groups = [("evolution", fr.evolution), ("random", fr.random), ("largest_feasible", fr.largest)]
    for i, b in enumerate(fr.budgets):
        label = ", ".join(f"{k}={v:g}" for k, v in b.to_dict().items() if v is not None) or "unconstrained"
        for name, res in groups:
            if i < len(res) and res[i].top_k:
                t = res[i].top_k[0]
                lines.append(f"| {label} | {name} | {_arch_summary(t['arch'])} | {_fmt(t['latency_ms'])} | "
                             f"{t['params']:,} | {t['macs']:,} | {t['accuracy']:.4f} | {_lcb_cell(t)} | "
                             f"{res[i].evaluations} |")
    lines += ["", "## Pareto front (search_val_accuracy vs predicted latency)", "",
              "| arch | latency (ms) | search_val_accuracy | LCB |", "|---|---|---|---|"]
    lines += [f"| {_arch_summary(r['arch'])} | {_fmt(r['latency_ms'])} | {r['accuracy']:.4f} | {_lcb_cell(r)} |"
              for r in fr.pareto_latency]
    lines += ["", "## Pareto front (search_val_accuracy vs params)", "",
              "| arch | params | search_val_accuracy | LCB |", "|---|---|---|---|"]
    lines += [f"| {_arch_summary(r['arch'])} | {r['params']:,} | {r['accuracy']:.4f} | {_lcb_cell(r)} |"
              for r in fr.pareto_params]
    lines += ["", WARNING_LINE, ""]
    return "\n".join(lines)


def save_results(fr: FrontierResult, out_dir, extra: dict | None = None) -> dict[str, Path]:
    """Write search_result.json, frontier.md, history.csv (and frontier.png if matplotlib is available)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"seed": fr.seed, "config": fr.config, "budgets": [b.to_dict() for b in fr.budgets],
           "warning": WARNING_LINE,
           "evolution": [r.to_dict() for r in fr.evolution], "random": [r.to_dict() for r in fr.random],
           "largest_feasible": [r.to_dict() for r in fr.largest],
           "evaluations": {"evolution": [r.evaluations for r in fr.evolution],
                           "random": [r.evaluations for r in fr.random],
                           "unique_archs_evaluated": len(fr.evaluated)},
           "pareto_latency": fr.pareto_latency, "pareto_params": fr.pareto_params}
    doc = _relabel(doc)
    doc.update(extra or {})
    paths = {"json": out / "search_result.json", "markdown": out / "frontier.md", "csv": out / "history.csv"}
    paths["json"].write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    paths["markdown"].write_text(frontier_markdown(fr), encoding="utf-8")
    with open(paths["csv"], "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["budget_index", "method", "generation", "best", "mean", "evaluations"])
        for name, res in (("evolution", fr.evolution), ("random", fr.random)):
            for i, r in enumerate(res):
                for h in r.history:
                    w.writerow([i, name, h["generation"], h["best"], h.get("mean", ""), h["evaluations"]])
    png = plot_frontier(fr, out / "frontier.png")
    if png:
        paths["plot"] = png
    return paths


def plot_frontier(fr: FrontierResult, path) -> Path | None:
    """Scatter of all evaluated archs with the latency Pareto front; None when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if not fr.pareto_latency:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter([r["latency_ms"] for r in fr.evaluated], [r["accuracy"] for r in fr.evaluated], s=6, alpha=0.4,
               label="evaluated")
    ax.plot([r["latency_ms"] for r in fr.pareto_latency], [r["accuracy"] for r in fr.pareto_latency], "r.-",
            label="Pareto")
    ax.set_xlabel("predicted latency (ms)")
    ax.set_ylabel("search-split accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)
