"""Latency benchmarks and variant-agreement checks. Reports numbers only; makes no accuracy claims."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ort_common.config import get_nested
from ort_common.providers import select_providers
from ort_common.stats import latency_stats, set_seed, time_callable
from spatial_captioning.preprocess import (
    load_images,
    load_preprocessor_config,
    preprocess_image,
    synthetic_images,
)
from spatial_captioning.runtime import CaptionSessions, np_dtype, open_session

IMAGE_NOTE = ("Inputs are seeded random-noise images unless data.images is set: valid for latency and numeric "
              "agreement, not for judging caption quality.")


def _providers(cfg: dict[str, Any]) -> list[str]:
    return select_providers(get_nested(cfg, "runtime.providers", []))


def resolve_token_ids(cfg: dict[str, Any], model_dir: str | Path) -> tuple[int, int | None]:
    start = get_nested(cfg, "caption.decoder_start_token_id")
    eos = get_nested(cfg, "caption.eos_token_id")
    if start is None or eos is None:
        cfg_path = Path(model_dir) / "config.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        dec = raw.get("decoder") or {}
        if start is None:
            start = raw.get("decoder_start_token_id", dec.get("decoder_start_token_id"))
        if eos is None:
            eos = raw.get("eos_token_id", dec.get("eos_token_id"))
    if start is None:
        raise ValueError("decoder_start_token_id unknown: set caption.decoder_start_token_id or provide config.json")
    return int(start), (None if eos is None else int(eos))


def load_pixel_inputs(cfg: dict[str, Any], pre_cfg_dir: str | Path) -> list[np.ndarray]:
    pre = load_preprocessor_config(pre_cfg_dir)
    paths = get_nested(cfg, "data.images") or []
    images = load_images(paths) if paths else synthetic_images(
        int(get_nested(cfg, "data.n_synthetic", 3)), int(cfg["benchmark"]["seed"]),
        int(get_nested(cfg, "data.synthetic_size", 256)))
    return [preprocess_image(im, pre) for im in images]


def _make_sessions(cfg: dict[str, Any], model_dir: str, use_eos: bool) -> CaptionSessions:
    if not Path(model_dir).is_dir():
        raise FileNotFoundError(f"model directory {model_dir} not found")
    start, eos = resolve_token_ids(cfg, model_dir)
    return CaptionSessions(model_dir, _providers(cfg), get_nested(cfg, "caption.files") or {}, start,
                           eos if use_eos else None)


def benchmark_caption(cfg: dict[str, Any], model_dir: str, pixel_inputs: list[np.ndarray]) -> dict[str, Any]:
    """Encoder latency and a fixed-length greedy loop with and without KV cache (EOS ignored: equal step counts)."""
    b, steps = cfg["benchmark"], int(get_nested(cfg, "caption.steps", 16))
    set_seed(b["seed"])
    s = _make_sessions(cfg, model_dir, use_eos=False)
    pix = pixel_inputs[0]
    hidden = s.encode(pix)
    rows = {"encoder": latency_stats(time_callable(lambda: s.encode(pix), b["warmup"], b["repeats"]))}
    rows["decode_no_cache"] = latency_stats(
        time_callable(lambda: s.generate_no_cache(hidden, steps), b["warmup"], b["repeats"]))
    if s.decoder_past is not None:
        rows["decode_with_cache"] = latency_stats(
            time_callable(lambda: s.generate_cached(hidden, steps), b["warmup"], b["repeats"]))
        rows["decode_with_cache"]["steps"] = steps
        rows["decode_no_cache"]["steps"] = steps
        rows["cache_speedup_median"] = rows["decode_no_cache"]["median_ms"] / rows["decode_with_cache"]["median_ms"]
    return {"model_dir": str(model_dir), "providers": s.providers, "steps": steps, "hidden_shape": list(hidden.shape),
            "hidden_dtype": str(hidden.dtype), "warmup": b["warmup"], "repeats": b["repeats"], "seed": b["seed"],
            "rows": rows, "note": IMAGE_NOTE}


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else float("nan")


def token_agreement(ref: list[int], other: list[int]) -> dict[str, Any]:
    """Position-wise agreement over the longer sequence; first divergence index or None."""
    n = max(len(ref), len(other))
    same = sum(1 for a, c in zip(ref, other, strict=False) if a == c)
    div = next((i for i, (a, c) in enumerate(zip(ref, other, strict=False)) if a != c), None)
    if div is None and len(ref) != len(other):
        div = min(len(ref), len(other))
    return {"exact": ref == other, "token_agreement": (same / n) if n else 1.0, "first_divergence": div}


def compare_variants(cfg: dict[str, Any], pixel_inputs: list[np.ndarray]) -> dict[str, Any]:
    """Compare each variant's encoder output and greedy tokens against the reference variant."""
    cap = cfg["caption"]
    variants: dict[str, str] = cap["variants"]
    ref_name = cap["reference"]
    steps = int(cap.get("steps", 16))
    results: dict[str, Any] = {}
    outputs: dict[str, list[tuple[np.ndarray, list[int]]]] = {}
    for name, d in variants.items():
        try:
            s = _make_sessions(cfg, d, use_eos=True)
        except FileNotFoundError as exc:
            results[name] = {"status": "missing", "detail": str(exc)}
            continue
        per_image, cache_vs_nocache = [], []
        for pix in pixel_inputs:
            hidden = s.encode(pix)
            toks = s.generate_no_cache(hidden, steps)
            per_image.append((hidden, toks))
            if s.decoder_past is not None:
                cache_vs_nocache.append(token_agreement(toks, s.generate_cached(hidden, steps))["exact"])
        outputs[name] = per_image
        results[name] = {"status": "ok", "providers": s.providers, "tokens": [t for _, t in per_image],
                         "cache_matches_no_cache": (all(cache_vs_nocache) if cache_vs_nocache else None)}
    if ref_name not in outputs:
        raise RuntimeError(f"reference variant {ref_name!r} could not be loaded: {results.get(ref_name)}")
    for name, per_image in outputs.items():
        if name == ref_name:
            continue
        diffs, cos, agree = [], [], []
        for (h_ref, t_ref), (h, t) in zip(outputs[ref_name], per_image, strict=True):
            diffs.append(float(np.max(np.abs(h_ref.astype(np.float32) - h.astype(np.float32)))))
            cos.append(_cosine(h_ref, h))
            agree.append(token_agreement(t_ref, t))
        results[name].update({
            "encoder_max_abs_diff": max(diffs), "encoder_min_cosine": min(cos),
            "all_sequences_exact": all(a["exact"] for a in agree),
            "mean_token_agreement": sum(a["token_agreement"] for a in agree) / len(agree),
            "first_divergence": [a["first_divergence"] for a in agree]})
    return {"reference": ref_name, "n_images": len(pixel_inputs), "steps": steps, "variants": results,
            "note": IMAGE_NOTE + " Agreement with the reference is not accuracy."}


def _concrete_shape(name: str, shape: list[Any], overrides: dict[str, Any], dyn: int) -> list[int]:
    ov = (overrides.get(name) or {}).get("shape")
    if ov:
        return [int(x) for x in ov]
    return [d if isinstance(d, int) and d > 0 else (1 if i == 0 else dyn) for i, d in enumerate(shape)]


def build_vqa_feed(session: Any, cfg: dict[str, Any], pre_cfg: dict[str, Any] | None) -> tuple[dict, list[dict]]:
    """Synthesize one feed for every declared input; documents how each was made (it is a latency input)."""
    v = cfg.get("vqa", {})
    overrides, dyn = v.get("inputs") or {}, int(v.get("dynamic_dim", 8))
    rng = np.random.default_rng(int(cfg["benchmark"]["seed"]))
    feed, specs = {}, []
    for inp in session.get_inputs():
        shape = _concrete_shape(inp.name, list(inp.shape), overrides, dyn)
        dt = np_dtype(inp.type)
        fill = (overrides.get(inp.name) or {}).get("fill")
        if np.issubdtype(dt, np.floating) and len(shape) == 4 and pre_cfg is not None:
            img = preprocess_image(synthetic_images(1, int(cfg["benchmark"]["seed"]))[0], pre_cfg)
            if list(img.shape) != shape:
                raise ValueError(f"input {inp.name!r} expects {shape} but the preprocessor config yields "
                                 f"{list(img.shape)}; set vqa.inputs.{inp.name}.shape")
            arr, how = img.astype(dt), "preprocessed synthetic image"
        elif fill is not None:
            arr, how = np.full(shape, fill, dtype=dt), f"constant {fill}"
        elif np.issubdtype(dt, np.floating):
            arr, how = rng.standard_normal(shape).astype(dt), "seeded normal noise"
        elif dt == np.bool_:
            arr, how = np.ones(shape, dtype=dt), "ones"
        else:
            arr, how = np.ones(shape, dtype=dt), "ones (set vqa.inputs.<name>.fill for real token ids)"
        feed[inp.name] = arr
        specs.append({"name": inp.name, "shape": shape, "dtype": str(dt), "source": how})
    return feed, specs


def benchmark_vqa(cfg: dict[str, Any]) -> dict[str, Any]:
    """Latency of the single VQA graph. Inputs are synthesized; outputs are not interpreted."""
    v, b = cfg["vqa"], cfg["benchmark"]
    set_seed(b["seed"])
    model_dir = Path(v["model_dir"])
    path = model_dir / v.get("file", "model.onnx")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    pre_cfg = load_preprocessor_config(model_dir) if (model_dir / "preprocessor_config.json").exists() else None
    sess = open_session(path, _providers(cfg))
    feed, specs = build_vqa_feed(sess, cfg, pre_cfg)
    outs = sess.run(None, feed)
    stats = latency_stats(time_callable(lambda: sess.run(None, feed), b["warmup"], b["repeats"]))
    return {"model": str(path), "providers": sess.get_providers(), "inputs": specs,
            "outputs": [{"name": o.name, "shape": list(a.shape), "dtype": str(a.dtype)}
                        for o, a in zip(sess.get_outputs(), outs, strict=True)],
            "used_model_preprocessing": pre_cfg is not None, "stats": stats, "warmup": b["warmup"],
            "repeats": b["repeats"], "seed": b["seed"],
            "note": "Synthetic inputs; latency only, no accuracy claim."}
