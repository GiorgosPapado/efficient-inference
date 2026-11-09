"""Pipeline steps. Heavy dependencies (torch, optimum, onnxruntime, datasets) are imported lazily."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from ort_common.config import get_nested
from ort_common.providers import select_providers, uses_gpu
from ort_common.report import markdown_table
from ort_common.stats import latency_stats, set_seed, time_callable

VARIANT_FILES = {
    "onnx": "model.onnx",
    "onnx_optimized": "optimized.onnx",
    "onnx_optimized_fp16": "optimized_fp16.onnx",
    "onnx_optimized_int8": "optimized_int8.onnx",
}


def onnx_dir(cfg: dict[str, Any]) -> Path:
    return Path(get_nested(cfg, "paths.onnx_dir", "models/bert_onnx"))


def providers_from_cfg(cfg: dict[str, Any]) -> list[str]:
    return select_providers(get_nested(cfg, "runtime.providers", []))


def gpu_or_cpu_provider(providers: list[str]) -> str:
    """Provider for export: CUDA if available, else CPU. TensorRT is never used for export."""
    return "CUDAExecutionProvider" if "CUDAExecutionProvider" in providers else "CPUExecutionProvider"


def without_tensorrt(providers: list[str]) -> list[str]:
    return [p for p in providers if p != "TensorrtExecutionProvider"] or ["CPUExecutionProvider"]


def ort_provider_kwargs(model_cls: Any, providers: list[str]) -> dict[str, Any]:
    """Pass the full provider list (``providers=``) where optimum supports it, else a single ``provider=``."""
    import inspect

    params = inspect.signature(model_cls.from_pretrained).parameters
    kwargs: dict[str, Any] = {"provider": providers[0]}
    if "providers" in params:
        kwargs["providers"] = providers
    return kwargs


def export_onnx(cfg: dict[str, Any]) -> Path:
    """Export the QA model to ONNX via optimum (as notebook cell 9) and save model + tokenizer."""
    from optimum.onnxruntime import ORTModelForQuestionAnswering
    from transformers import AutoTokenizer

    model_id = cfg["model"]["id"]
    revision = get_nested(cfg, "model.revision")
    out = onnx_dir(cfg)
    export_provider = gpu_or_cpu_provider(providers_from_cfg(cfg))
    model = ORTModelForQuestionAnswering.from_pretrained(
        model_id, export=True, revision=revision, provider=export_provider
    )
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(model_id, revision=revision).save_pretrained(out)
    info = {"model_id": model_id, "requested_revision": revision,
            "resolved_commit_hash": getattr(model.config, "_commit_hash", None), "export_provider": export_provider}
    (out / "export_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return out


def _run_sample(cfg: dict[str, Any], path: Path, providers: list[str]) -> tuple[list[Any], list[str]]:
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(onnx_dir(cfg)))
    enc = dict(tok("Who was Jim Henson?", "Jim Henson was a nice puppet", return_tensors="np"))
    sess = ort.InferenceSession(str(path), providers=providers)
    feed = {i.name: enc[i.name] for i in sess.get_inputs() if i.name in enc}
    return sess.run(None, feed), sess.get_providers()


def parity_check(cfg: dict[str, Any], ref: Path, other: Path, providers: list[str]) -> dict[str, Any]:
    """Max abs logit difference of ``other`` vs ``ref`` on one sample, plus NaN/inf detection."""
    import numpy as np

    a, _ = _run_sample(cfg, ref, providers)
    b, used = _run_sample(cfg, other, providers)
    diffs = [float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) for x, y in zip(a, b)]
    finite = all(bool(np.isfinite(y).all()) for y in b)
    return {"reference": ref.name, "candidate": other.name, "max_abs_logit_diff": max(diffs),
            "per_output_max_abs_diff": diffs, "candidate_all_finite": finite, "providers_actual": used}


def optimise(cfg: dict[str, Any]) -> dict[str, Any]:
    """ORT transformer optimiser, then fp16 (GPU) or dynamic int8 quantisation (CPU), with numerical checks.

    Returns ``{"files": {variant: path}, "checks": {...}}``; the CLI writes the checks to ``optimise.json``.
    """
    from onnxruntime.transformers.optimizer import optimize_model

    out = onnx_dir(cfg)
    providers = without_tensorrt(providers_from_cfg(cfg))
    gpu = uses_gpu(providers)
    files = {"onnx": out / VARIANT_FILES["onnx"]}
    checks: dict[str, Any] = {}
    opt = optimize_model(
        input=str(files["onnx"]),
        model_type=get_nested(cfg, "onnx.model_type", "bert"),
        use_gpu=gpu,
    )
    opt_path = out / VARIANT_FILES["onnx_optimized"]
    opt.save_model_to_file(str(opt_path))
    files["onnx_optimized"] = opt_path
    c = parity_check(cfg, files["onnx"], opt_path, providers)
    c["tolerance"] = float(get_nested(cfg, "onnx.parity_tolerance", 1e-3))
    c["ok"] = c["candidate_all_finite"] and c["max_abs_logit_diff"] <= c["tolerance"]
    checks["optimized_vs_onnx"] = c
    if gpu and get_nested(cfg, "onnx.fp16_on_gpu", True):
        opt.convert_float_to_float16(keep_io_types=True)
        fp16_path = out / VARIANT_FILES["onnx_optimized_fp16"]
        opt.save_model_to_file(str(fp16_path))
        files["onnx_optimized_fp16"] = fp16_path
        c = parity_check(cfg, opt_path, fp16_path, providers)
        c["tolerance"] = float(get_nested(cfg, "onnx.fp16_parity_tolerance", 0.1))
        c["ok"] = c["candidate_all_finite"] and c["max_abs_logit_diff"] <= c["tolerance"]
        checks["fp16_vs_optimized"] = c
    elif not gpu and get_nested(cfg, "onnx.quantize_on_cpu", True):
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = out / VARIANT_FILES["onnx_optimized_int8"]
        per_channel = bool(get_nested(cfg, "onnx.int8_per_channel", False))
        quantize_dynamic(str(opt_path), str(q_path), weight_type=QuantType.QInt8, per_channel=per_channel)
        files["onnx_optimized_int8"] = q_path
        c = parity_check(cfg, opt_path, q_path, providers)
        c["per_channel"] = per_channel
        c["note"] = "int8 logit drift is informational; accuracy is judged by `evaluate` (F1 delta)."
        c["ok"] = c["candidate_all_finite"]
        checks["int8_vs_optimized"] = c
    for name, chk in checks.items():
        if chk.get("ok") is False:
            warnings.warn(f"UNVERIFIED: numerical check {name} failed: {chk}", stacklevel=2)
    return {"files": files, "checks": checks}


def existing_variants(cfg: dict[str, Any]) -> dict[str, Path]:
    out = onnx_dir(cfg)
    return {k: out / f for k, f in VARIANT_FILES.items() if (out / f).exists()}


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    """Direct ``session.run`` latency (median / p95) per variant and token count, seeded and warmed up.

    Measures the model call only (no pre/post-processing), unlike the evaluator's per-example latency.
    Sessions are created one at a time and released before the next variant.
    """
    import gc

    import onnxruntime as ort
    from transformers import AutoTokenizer

    b = cfg["benchmark"]
    set_seed(b["seed"])
    providers = providers_from_cfg(cfg)
    tok = AutoTokenizer.from_pretrained(str(onnx_dir(cfg)))
    variants = existing_variants(cfg)
    if not variants:
        raise FileNotFoundError(f"No ONNX files found in {onnx_dir(cfg)}; run export/optimise first")
    max_len = b["max_sequence_length"]
    encodings = {}
    for n in b["token_counts"]:
        enc = dict(tok(b["question"], " ".join(["word"] * n), max_length=max_len, truncation=True,
                       return_tensors="np"))
        shape = list(enc["input_ids"].shape)
        if shape[1] > max_len or shape[1] < min(n, max_len):
            raise AssertionError(f"realised input_ids shape {shape} inconsistent with requested {n} tokens")
        encodings[n] = (enc, shape)
    rows = []
    providers_actual: dict[str, list[str]] = {}
    for name, path in variants.items():
        sess = ort.InferenceSession(str(path), providers=providers)
        providers_actual[name] = sess.get_providers()
        for n, (enc, shape) in encodings.items():
            feed = {i.name: enc[i.name] for i in sess.get_inputs() if i.name in enc}
            samples = time_callable(lambda s=sess, f=feed: s.run(None, f), b["warmup"], b["repeats"])
            rows.append({"variant": name, "tokens": n, "input_ids_shape": shape, "realised_tokens": shape[1],
                         "file_mb": file_size_mb(path), **latency_stats(samples)})
        del sess
        gc.collect()
    return {
        "seed": b["seed"],
        "warmup": b["warmup"],
        "repeats": b["repeats"],
        "providers_requested": get_nested(cfg, "runtime.providers", []),
        "providers_filtered": providers,
        "providers_actual": providers_actual,
        "providers_used": sorted({p for v in providers_actual.values() for p in v}),
        "rows": rows,
    }


def annotate_f1_status(rows: list[dict[str, Any]], max_drop: float) -> None:
    """Annotate int8/fp16 rows with the F1 delta vs fp32 optimized and an UNVERIFIED flag (with a warning)."""
    ref = next((r for r in rows if r["variant"] == "onnx_optimized" and r.get("best_f1") is not None), None)
    for r in rows:
        if r["variant"] not in ("onnx_optimized_int8", "onnx_optimized_fp16"):
            continue
        if r.get("error") or r.get("best_f1") is None or ref is None:
            reason = r.get("error") or "no fp32 reference row to compare against"
        else:
            r["f1_delta_vs_fp32"] = r["best_f1"] - ref["best_f1"]
            if r["f1_delta_vs_fp32"] >= -max_drop:
                r["status"] = "ok"
                continue
            reason = f"F1 dropped {r['f1_delta_vs_fp32']:.3f} (more than the {max_drop} allowed)"
        r["status"] = "UNVERIFIED"
        warnings.warn(f"{r['variant']} is UNVERIFIED: {reason}", stacklevel=2)


def evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    """SQuAD v2 evaluation (as notebook cells 22-28). ``subset_size: null`` evaluates the full split."""
    import gc

    from datasets import load_dataset
    from evaluate import evaluator
    from optimum.onnxruntime import ORTModelForQuestionAnswering
    from transformers import AutoTokenizer, QuestionAnsweringPipeline

    e = cfg["evaluate"]
    providers = providers_from_cfg(cfg)
    ds = load_dataset(e["dataset"], split=e["split"], revision=e.get("dataset_revision"))
    full_size = len(ds)
    subset = e.get("subset_size")
    if subset is not None and subset < full_size:
        ds = ds.shuffle(seed=e["seed"]).select(range(subset))
    else:
        subset = None
    kwargs = {"max_seq_len": e.get("max_seq_len", 384), "doc_stride": e.get("doc_stride", 128)}
    task_eval = evaluator("question-answering")
    tok = AutoTokenizer.from_pretrained(str(onnx_dir(cfg)))
    info_path = onnx_dir(cfg) / "export_info.json"
    export_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None
    rows = []
    for name, path in existing_variants(cfg).items():
        row: dict[str, Any] = {"variant": name}
        try:
            model = ORTModelForQuestionAnswering.from_pretrained(
                str(onnx_dir(cfg)), file_name=path.name, **ort_provider_kwargs(ORTModelForQuestionAnswering, providers)
            )
            row["providers_actual"] = list(model.model.get_providers())
            pipe = QuestionAnsweringPipeline(model, tok, task="question-answering", **kwargs)
            r = task_eval.compute(model_or_pipeline=pipe, tokenizer=tok, data=ds, metric="squad_v2",
                                  squad_v2_format=True)
            row.update({"best_f1": r["best_f1"], "best_exact": r["best_exact"],
                        "HasAns_f1": r.get("HasAns_f1"), "NoAns_f1": r.get("NoAns_f1"),
                        "latency_in_seconds": r["latency_in_seconds"]})
            del model, pipe
        except Exception as exc:  # recorded in the output, not hidden
            row["error"] = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"evaluation of {name} failed: {row['error']}", stacklevel=2)
        gc.collect()
        rows.append(row)
    annotate_f1_status(rows, float(e.get("max_f1_drop", 1.0)))
    return {"dataset": e["dataset"], "split": e["split"], "seed": e["seed"], "subset_size": subset,
            "evaluated_examples": len(ds), "full_split_size": full_size,
            "smoke_setting": subset is not None,
            "dataset_revision_requested": e.get("dataset_revision"),
            "dataset_version": str(getattr(ds.info, "version", None)),
            "pipeline_kwargs": kwargs, "export_info": export_info,
            "provider_used": providers[0], "rows": rows,
            "latency_note": "latency_in_seconds is the evaluator's per-example time including pre/post-processing; "
                            "not comparable to direct model latency in benchmark.json"}


def benchmark_markdown(result: dict[str, Any]) -> str:
    cols = ["variant", "tokens", "realised_tokens", "median_ms", "p95_ms", "mean_ms", "file_mb"]
    head = (
        f"# BERT QA latency (direct session.run, no pre/post-processing)\n\n"
        f"seed={result['seed']} warmup={result['warmup']} repeats={result['repeats']}  \n"
        f"providers used: {', '.join(result['providers_used'])}\n\n"
    )
    return head + markdown_table(result["rows"], cols)


def evaluation_markdown(result: dict[str, Any]) -> str:
    smoke = " (SMOKE SUBSET - results need the full set)" if result.get("smoke_setting") else ""
    head = (
        f"# BERT QA evaluation\n\n{result['dataset']} {result['split']}, seed={result['seed']}, "
        f"subset_size={result['subset_size']}, provider={result['provider_used']}  \n"
        f"examples={result.get('evaluated_examples')}/{result.get('full_split_size')}{smoke}  \n"
        f"pipeline kwargs: {result.get('pipeline_kwargs')}  \n"
        "latency_in_seconds = evaluator per-example time incl. pre/post-processing.\n\n"
    )
    cols = ["variant", "best_f1", "best_exact", "HasAns_f1", "NoAns_f1", "latency_in_seconds",
            "f1_delta_vs_fp32", "status"]
    return head + markdown_table(result["rows"], cols, 4)
