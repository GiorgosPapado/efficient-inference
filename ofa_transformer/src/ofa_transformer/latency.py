"""Latency table, analytic MACs and a fast latency predictor for the elastic transformer (phase 4).

Latency is measured with ONNX Runtime on THIS machine (a proxy for the real target, e.g. Unity/WebXR). Only
numpy/sklearn/scipy are needed for sampling, MAC counting and the predictor; torch/onnxruntime are imported lazily
by :func:`build_table`.
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from ort_common import providers as ort_providers
from ort_common.stats import latency_stats, time_callable

from .checkpoint import load_checkpoint
from .elastic import ArchConfig, SearchSpace

CUDA = "CUDAExecutionProvider"


def _space_dict(space: SearchSpace) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(space).items()}


# ------------------------------------------------------------------------------------------------ analytics

def count_macs(space: SearchSpace, arch: ArchConfig) -> int:
    """Analytic multiply-accumulates of one forward pass, batch 1. Counts conv stem, q/k/v/out projections,
    QK^T and attention-times-V, both FFN matmuls and the classifier. Layer norms, softmax, GELU, residual adds and
    the positional-embedding add are ignored (not MACs). FLOPs ~= 2 * MACs."""
    space.validate(arch)
    t, d, hd = space.n_tokens, arch.d_model, space.head_dim
    macs = t * d * space.in_channels * space.stem_kernel
    for h, f in zip(arch.heads, arch.ffn):
        inner = h * hd
        macs += 3 * t * d * inner          # q, k, v
        macs += 2 * t * t * inner          # scores + attn @ v (summed over heads)
        macs += t * inner * d              # output projection
        macs += 2 * t * d * f              # fc1 + fc2
    macs += d * space.num_classes
    return macs


def size_of(space: SearchSpace, arch: ArchConfig, metric: str = "params",
            onnx_fit: tuple[float, float] | None = None) -> float:
    """Pure size cost: ``params`` (exact) or ``onnx_bytes`` (linear fit bytes = a * params + b from the table;
    default 4 bytes per float32 parameter)."""
    p = space.count_parameters(arch)
    if metric == "params":
        return float(p)
    if metric == "onnx_bytes":
        a, b = onnx_fit or (4.0, 0.0)
        return a * p + b
    raise ValueError(f"unknown size metric {metric!r}")


def within_size_budget(space: SearchSpace, arch: ArchConfig, budget: float, metric: str = "params",
                       onnx_fit: tuple[float, float] | None = None) -> bool:
    return size_of(space, arch, metric, onnx_fit) <= budget


# ------------------------------------------------------------------------------------------------- sampling

def sample_archs(space: SearchSpace, n: int, seed: int = 0) -> list[ArchConfig]:
    """Seeded, de-duplicated, stratified sample. Includes min and max arch, cycles through every
    (depth, d_model) cell, and draws per-layer heads/ffn from a randomly biased distribution so the full range of
    mean widths is covered. Returns fewer than n if the space has fewer distinct archs."""
    rng = random.Random(seed)
    out: list[ArchConfig] = []
    seen: set[ArchConfig] = set()

    def add(a: ArchConfig) -> bool:
        if a in seen:
            return False
        seen.add(a)
        out.append(a)
        return True

    def pick(choices, d):
        w = [rng.random() ** 2 for _ in choices]           # random bias toward a narrow or a wide end
        if rng.random() < 0.3:                             # sometimes uniform over layers
            return (rng.choices(choices, w)[0],) * d
        return tuple(rng.choices(choices, w)[0] for _ in range(d))

    add(space.min_arch())
    add(space.max_arch())
    cells = [(d, m) for d in space.depth_choices for m in space.d_model_choices]
    i, misses = 0, 0
    while len(out) < n and misses < 50 * max(n, 1):
        d, m = cells[i % len(cells)]
        i += 1
        if add(ArchConfig(d, m, pick(space.heads_choices, d), pick(space.ffn_choices, d))):
            misses = 0
        else:
            misses += 1
    return out[:n]


# ------------------------------------------------------------------------------------------------ hardware

def cpu_model() -> str:
    try:
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:  # noqa: BLE001 - non-Windows or restricted registry
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def hardware_info(ort_version: str, session_providers: list[str], intra: int, inter: int) -> dict[str, Any]:
    model, threads = cpu_model(), os.cpu_count()
    return {"cpu_model": model, "logical_threads": threads, "machine": platform.machine(),
            "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "onnxruntime": ort_version, "session_providers": session_providers,
            "intra_op_threads": intra, "inter_op_threads": inter,
            "hardware": f"{model} ({threads} logical threads), {platform.system()} {platform.release()}, "
                        f"onnxruntime {ort_version}, intra={intra} inter={inter}"}


# ------------------------------------------------------------------------------------------------ measuring

def _make_session(ort, path: str, providers: list[str], intra: int, inter: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = inter
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=providers)


def measure_rounds(ort, paths: list[str], providers: list[str], space: SearchSpace, *, warmup: int, repeats: int,
                   rounds: int, intra: int, inter: int, seed: int) -> dict[str, Any]:
    """Time every model `rounds` times; the model order is reshuffled in every round. Returns per-model stats
    plus the order used in each round."""
    x = np.zeros((1, space.input_len, space.in_channels), dtype=np.float32)
    rng = random.Random(seed)
    idx = list(range(len(paths)))
    round_meds: list[list[float]] = [[] for _ in paths]
    pooled: list[list[float]] = [[] for _ in paths]
    orders = []
    for _ in range(rounds):
        rng.shuffle(idx)
        orders.append(list(idx))
        for i in idx:
            sess = _make_session(ort, paths[i], providers, intra, inter)
            name = sess.get_inputs()[0].name
            samples = time_callable(lambda s=sess, n=name: s.run(None, {n: x}), warmup, repeats)
            round_meds[i].append(latency_stats(samples)["median_ms"])
            pooled[i] += samples
            del sess
    results = []
    for i in range(len(paths)):
        meds = round_meds[i]
        med = statistics.median(meds)
        results.append({"latency_ms": med, "p95_ms": latency_stats(pooled[i])["p95_ms"],
                        "noise_rel": (max(meds) - min(meds)) / med if med > 0 else float("nan"),
                        "round_medians_ms": meds})
    return {"results": results, "round_orders": orders}


def build_table(cfg: dict[str, Any], space: SearchSpace) -> dict[str, Any]:
    """Sample archs, export ONNX, measure, and write latency_table.{json,csv} into cfg['out_dir']."""
    import onnxruntime as ort
    import torch

    from .export import count_parameters, export_onnx, extract_subnet
    from .supernet import ElasticSupernet

    m = cfg.get("measure", {})
    seed = int(cfg.get("seed", 0))
    warmup, repeats, rounds = int(m.get("warmup", 10)), int(m.get("repeats", 30)), int(m.get("rounds", 5))
    intra, inter = int(m.get("intra_op_threads", 4)), int(m.get("inter_op_threads", 1))
    out_dir, cache = Path(cfg.get("out_dir", "runs/ofa_latency")), Path(cfg.get("cache_dir", "runs/ofa_latency/onnx"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    net = ElasticSupernet(space)
    ck = cfg.get("checkpoint")
    if ck:
        net.load_state_dict(load_checkpoint(ck, ("supernet",))["model"])
    net.eval()

    archs = sample_archs(space, int(cfg.get("n_archs", 150)), seed)
    rows, paths = [], []
    for i, arch in enumerate(archs):
        sub = extract_subnet(net, arch).eval()
        p = export_onnx(sub, cache / f"arch_{i:04d}.onnx", space, int(m.get("opset", 17)))
        paths.append(str(p))
        params = count_parameters(sub)
        if params != space.count_parameters(arch):
            raise RuntimeError(f"parameter count mismatch for arch {i}")
        macs = count_macs(space, arch)
        rows.append({"id": i, "arch": arch.to_dict(), "depth": arch.depth, "d_model": arch.d_model,
                     "mean_heads": sum(arch.heads) / arch.depth, "mean_ffn": sum(arch.ffn) / arch.depth,
                     "params": params, "macs": macs, "flops": 2 * macs, "onnx_bytes": p.stat().st_size})

    cpu_prov = ort_providers.select_providers(None)
    cpu = measure_rounds(ort, paths, cpu_prov, space, warmup=warmup, repeats=repeats, rounds=rounds, intra=intra,
                         inter=inter, seed=seed)
    for row, res in zip(rows, cpu["results"]):
        row.update(res)
    probe = _make_session(ort, paths[0], cpu_prov, intra, inter)
    hw = hardware_info(ort.__version__, probe.get_providers(), intra, inter)
    del probe

    cuda_info: dict[str, Any] = {"requested": bool(m.get("cuda", True)), "measured": False}
    if cuda_info["requested"]:
        gp = ort_providers.select_providers([CUDA])
        if CUDA in gp:
            cu = measure_rounds(ort, paths, gp, space, warmup=warmup, repeats=repeats, rounds=rounds, intra=intra,
                                inter=inter, seed=seed + 1)
            for row, res in zip(rows, cu["results"]):
                row["cuda_latency_ms"], row["cuda_noise_rel"] = res["latency_ms"], res["noise_rel"]
            cuda_info.update(measured=True, providers=gp)
        else:
            cuda_info["note"] = "CUDAExecutionProvider not available; CUDA column skipped"
    if not cuda_info["measured"]:
        for row in rows:
            row["cuda_latency_ms"] = row["cuda_noise_rel"] = None

    table = {"meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": seed, "n_archs": len(rows),
                      "warmup": warmup, "repeats": repeats, "rounds": rounds, "round_orders": cpu["round_orders"],
                      "weights": ck or f"random-init (seed {seed})",
                      "input_shape": [1, space.input_len, space.in_channels],
                      "opset": int(m.get("opset", 17)), "hardware": hw, "cuda": cuda_info,
                      "latency_definition": "median over rounds of per-round median (ms), batch 1, "
                                            "noise_rel = (max-min of round medians)/median",
                      "space": _space_dict(space)},
             "rows": rows}
    if not cfg.get("keep_onnx", True):
        for p in paths:
            Path(p).unlink(missing_ok=True)
    save_table(table, out_dir)
    return table


CSV_FIELDS = ["id", "depth", "d_model", "mean_heads", "mean_ffn", "heads", "ffn", "params", "macs", "flops",
              "onnx_bytes", "latency_ms", "p95_ms", "noise_rel", "cuda_latency_ms"]


def save_table(table: dict, out_dir) -> None:
    out_dir = Path(out_dir)
    (out_dir / "latency_table.json").write_text(json.dumps(table, indent=2, default=str) + "\n", encoding="utf-8")
    with open(out_dir / "latency_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, CSV_FIELDS)
        w.writeheader()
        for r in table["rows"]:
            w.writerow({**{k: r.get(k) for k in CSV_FIELDS},
                        "heads": " ".join(map(str, r["arch"]["heads"])), "ffn": " ".join(map(str, r["arch"]["ffn"]))})


def load_table(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------- predictor

FEATURE_NAMES = ["depth", "d_model", "mean_heads", "mean_ffn", "log_params", "log_macs", "sum_heads", "sum_ffn",
                 "depth*d_model", "depth*mean_heads", "depth*mean_ffn", "d_model*mean_heads", "d_model*mean_ffn",
                 "depth*d_model*mean_heads", "depth*d_model*mean_ffn"]


def features(space: SearchSpace, arch: ArchConfig) -> list[float]:
    """Engineered features from ArchConfig.encode (depth, d_model, mean heads, mean ffn; scaled to (0, 1]) plus
    exact log params, log MACs and products."""
    dep, dm, h, f = space.encode(arch)[:4]
    return [dep, dm, h, f, math.log(space.count_parameters(arch)), math.log(count_macs(space, arch)),
            sum(arch.heads) / space.max_heads / space.max_layers, sum(arch.ffn) / space.max_ffn / space.max_layers,
            dep * dm, dep * h, dep * f, dm * h, dm * f, dep * dm * h, dep * dm * f]


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    from scipy.stats import spearmanr

    y, p = np.asarray(y_true, float), np.maximum(np.asarray(y_pred, float), 1e-9)
    rel = np.abs(p - y) / y
    rho = float(spearmanr(y, p).statistic) if len(y) > 2 and np.ptp(p) > 0 else float("nan")
    return {"mae_ms": float(np.mean(np.abs(p - y))), "mape": float(np.mean(rel)), "spearman": rho,
            "within_10pct": float(np.mean(rel <= 0.10))}


class LatencyPredictor:
    """Ridge on standardised engineered features -> log-latency. Pure numpy at predict time; JSON round-trip."""

    def __init__(self, space: SearchSpace, mean, scale, coef, intercept, alpha: float, extra: dict | None = None):
        self.space = space
        self.mean, self.scale, self.coef = (np.asarray(v, float) for v in (mean, scale, coef))
        self.intercept, self.alpha, self.extra = float(intercept), float(alpha), extra or {}

    def predict(self, arch: ArchConfig) -> float:
        """Predicted latency in ms."""
        z = (np.asarray(features(self.space, arch)) - self.mean) / self.scale
        return float(math.exp(float(z @ self.coef) + self.intercept))

    def predict_many(self, archs) -> np.ndarray:
        return np.array([self.predict(a) for a in archs])

    def to_dict(self) -> dict:
        return {"type": "ridge_log_latency", "feature_names": FEATURE_NAMES, "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "coef": self.coef.tolist(), "intercept": self.intercept,
                "alpha": self.alpha, "space": _space_dict(self.space), **self.extra}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> LatencyPredictor:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        extra = {k: d[k] for k in ("onnx_bytes_fit", "trained_on") if k in d}
        return cls(SearchSpace(**d["space"]), d["mean"], d["scale"], d["coef"], d["intercept"], d["alpha"], extra)


def _ridge(alphas):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), RidgeCV(alphas=list(alphas)))


def fit_predictor(table: dict, space: SearchSpace, pcfg: dict[str, Any] | None = None,
                  seed: int = 0) -> tuple[LatencyPredictor, dict[str, Any]]:
    """K-fold CV of ridge (+ optional gradient boosting) and two linear baselines, then a final ridge fit on all
    rows. Returns (predictor, report dict). CV metrics are out-of-fold, computed in ms."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold

    pcfg = pcfg or {}
    rows = table["rows"]
    archs = [ArchConfig.from_dict(r["arch"]) for r in rows]
    X = np.array([features(space, a) for a in archs])
    y = np.array([r["latency_ms"] for r in rows], float)
    ly = np.log(y)
    k = max(2, min(int(pcfg.get("kfold", 5)), len(y)))
    alphas = pcfg.get("alphas", [0.001, 0.01, 0.1, 1.0, 10.0])
    params = np.array([r["params"] for r in rows], float)[:, None]
    macs = np.array([r["macs"] for r in rows], float)[:, None]

    oof = {n: np.zeros(len(y)) for n in ("ridge", "params_only", "macs_only", "gradient_boosting")}
    use_gb = bool(pcfg.get("gradient_boosting", True))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        oof["ridge"][te] = np.exp(_ridge(alphas).fit(X[tr], ly[tr]).predict(X[te]))
        oof["params_only"][te] = LinearRegression().fit(params[tr], y[tr]).predict(params[te])
        oof["macs_only"][te] = LinearRegression().fit(macs[tr], y[tr]).predict(macs[te])
        if use_gb:
            gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                           random_state=seed)
            oof["gradient_boosting"][te] = np.exp(gb.fit(X[tr], ly[tr]).predict(X[te]))
    metrics = {n: regression_metrics(y, p) for n, p in oof.items() if n != "gradient_boosting" or use_gb}

    pipe = _ridge(alphas).fit(X, ly)
    sc, rg = pipe.named_steps["standardscaler"], pipe.named_steps["ridgecv"]
    ob = np.array([r["onnx_bytes"] for r in rows], float)
    a, b = np.polyfit(params[:, 0], ob, 1) if len(set(params[:, 0])) > 1 else (4.0, 0.0)
    hw = table.get("meta", {}).get("hardware", {})
    pred = LatencyPredictor(space, sc.mean_, sc.scale_, rg.coef_, rg.intercept_, rg.alpha_,
                            {"onnx_bytes_fit": [float(a), float(b)],
                             "trained_on": {"n": len(y), "hardware": hw.get("hardware") if isinstance(hw, dict)
                                            else None}})
    noise = [r["noise_rel"] for r in rows if r.get("noise_rel") is not None]
    report = {"n": len(y), "kfold": k, "metrics": metrics, "ridge_alpha": float(rg.alpha_),
              "latency_ms": {"min": float(y.min()), "max": float(y.max()), "median": float(np.median(y))},
              "measurement_noise_rel": {"median": float(np.median(noise)), "max": float(np.max(noise))} if noise
              else None,
              "corr_log_latency_log_params": float(np.corrcoef(np.log(params[:, 0]), ly)[0, 1]),
              "corr_log_latency_log_macs": float(np.corrcoef(np.log(macs[:, 0]), ly)[0, 1]),
              "params": {"min": int(params.min()), "max": int(params.max())},
              "top_features": sorted(zip(FEATURE_NAMES, rg.coef_.tolist()), key=lambda t: -abs(t[1]))[:5],
              "onnx_bytes_fit": [float(a), float(b)], "n_features": X.shape[1]}
    return pred, report


def report_markdown(report: dict, table_meta: dict | None = None) -> str:
    lines = ["# Latency predictor report", ""]
    if table_meta:
        lines += [f"Hardware: {table_meta.get('hardware', {}).get('hardware')}", "",
                  "Latency is measured with ONNX Runtime on this machine: a proxy for the real target "
                  "(Unity/WebXR), not a prediction for it.", ""]
    lm = report["latency_ms"]
    lines += [f"- archs: {report['n']}, {report['kfold']}-fold CV (out-of-fold metrics), "
              f"ridge alpha {report['ridge_alpha']}",
              f"- measured latency: min {lm['min']:.3f} ms, median {lm['median']:.3f} ms, max {lm['max']:.3f} ms "
              f"({lm['max'] / lm['min']:.1f}x)",
              f"- parameters: {report['params']['min']:,} to {report['params']['max']:,}",
              f"- corr(log latency, log params) {report['corr_log_latency_log_params']:.3f}, "
              f"corr(log latency, log MACs) {report['corr_log_latency_log_macs']:.3f}"]
    if report.get("measurement_noise_rel"):
        nz = report["measurement_noise_rel"]
        lines.append(f"- measurement noise (relative spread across rounds): median {nz['median']:.1%}, "
                     f"max {nz['max']:.1%}")
    lines += ["", "| model | MAE (ms) | MAPE | Spearman | within 10% |", "|---|---|---|---|---|"]
    for name, m in report["metrics"].items():
        lines.append(f"| {name} | {m['mae_ms']:.4f} | {m['mape']:.1%} | {m['spearman']:.3f} | "
                     f"{m['within_10pct']:.1%} |")
    lines += ["", "Baselines are linear fits of latency (ms) on params only or MACs only. Ridge and gradient boosting "
              "predict log-latency from engineered features.", "",
              "Top ridge coefficients (standardised features): "
              + ", ".join(f"{n} {c:+.3f}" for n, c in report["top_features"]), ""]
    return "\n".join(lines)


def run_fit(cfg: dict[str, Any], space: SearchSpace) -> dict[str, Any]:
    out_dir = Path(cfg.get("out_dir", "runs/ofa_latency"))
    table = load_table(out_dir / "latency_table.json")
    pred, report = fit_predictor(table, space, cfg.get("predictor", {}), int(cfg.get("seed", 0)))
    pred.save(out_dir / "predictor.json")
    (out_dir / "latency_predictor_report.md").write_text(report_markdown(report, table["meta"]), encoding="utf-8")
    (out_dir / "latency_predictor_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
