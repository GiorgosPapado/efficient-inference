"""Pipeline steps. Heavy dependencies (torch, optimum, onnxruntime, datasets) are imported lazily."""
from __future__ import annotations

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


def export_onnx(cfg: dict[str, Any]) -> Path:
    """Export the QA model to ONNX via optimum (as notebook cell 9) and save model + tokenizer."""
    from optimum.onnxruntime import ORTModelForQuestionAnswering
    from transformers import AutoTokenizer

    model_id = cfg["model"]["id"]
    out = onnx_dir(cfg)
    model = ORTModelForQuestionAnswering.from_pretrained(model_id, export=True, provider=providers_from_cfg(cfg)[0])
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(out)
    return out


def optimise(cfg: dict[str, Any]) -> dict[str, Path]:
    """ORT transformer optimiser, then fp16 (GPU) or dynamic int8 quantisation (CPU)."""
    from onnxruntime.transformers.optimizer import optimize_model

    out = onnx_dir(cfg)
    gpu = uses_gpu(providers_from_cfg(cfg))
    produced = {"onnx": out / VARIANT_FILES["onnx"]}
    opt = optimize_model(
        input=str(produced["onnx"]),
        model_type=get_nested(cfg, "onnx.model_type", "bert"),
        use_gpu=gpu,
    )
    opt_path = out / VARIANT_FILES["onnx_optimized"]
    opt.save_model_to_file(str(opt_path))
    produced["onnx_optimized"] = opt_path
    if gpu and get_nested(cfg, "onnx.fp16_on_gpu", True):
        opt.convert_float_to_float16()
        fp16_path = out / VARIANT_FILES["onnx_optimized_fp16"]
        opt.save_model_to_file(str(fp16_path))
        produced["onnx_optimized_fp16"] = fp16_path
    elif not gpu and get_nested(cfg, "onnx.quantize_on_cpu", True):
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = out / VARIANT_FILES["onnx_optimized_int8"]
        quantize_dynamic(str(opt_path), str(q_path), weight_type=QuantType.QInt8)
        produced["onnx_optimized_int8"] = q_path
    return produced


def existing_variants(cfg: dict[str, Any]) -> dict[str, Path]:
    out = onnx_dir(cfg)
    return {k: out / f for k, f in VARIANT_FILES.items() if (out / f).exists()}


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    """Latency (median / p95) per variant and token count, seeded and warmed up."""
    import onnxruntime as ort
    from transformers import AutoTokenizer

    b = cfg["benchmark"]
    set_seed(b["seed"])
    providers = providers_from_cfg(cfg)
    tok = AutoTokenizer.from_pretrained(str(onnx_dir(cfg)))
    variants = existing_variants(cfg)
    if not variants:
        raise FileNotFoundError(f"No ONNX files found in {onnx_dir(cfg)}; run export/optimise first")
    sessions = {name: ort.InferenceSession(str(p), providers=providers) for name, p in variants.items()}
    rows = []
    for n in b["token_counts"]:
        text = " ".join(["word"] * n)
        enc = dict(tok(b["question"], text, max_length=b["max_sequence_length"], truncation=True, return_tensors="np"))
        for name, sess in sessions.items():
            feed = {i.name: enc[i.name] for i in sess.get_inputs() if i.name in enc}
            samples = time_callable(lambda s=sess, f=feed: s.run(None, f), b["warmup"], b["repeats"])
            rows.append({"variant": name, "tokens": n, "file_mb": file_size_mb(variants[name]),
                         **latency_stats(samples)})
    return {
        "seed": b["seed"],
        "warmup": b["warmup"],
        "repeats": b["repeats"],
        "providers_requested": get_nested(cfg, "runtime.providers", []),
        "providers_used": providers,
        "rows": rows,
    }


def evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    """SQuAD v2 evaluation on a seeded subset (as notebook cells 22-28)."""
    from datasets import load_dataset
    from evaluate import evaluator
    from optimum.onnxruntime import ORTModelForQuestionAnswering
    from transformers import AutoTokenizer, QuestionAnsweringPipeline

    e = cfg["evaluate"]
    providers = providers_from_cfg(cfg)
    data = load_dataset(e["dataset"], split=e["split"]).shuffle(seed=e["seed"]).select(range(e["subset_size"]))
    task_eval = evaluator("question-answering")
    tok = AutoTokenizer.from_pretrained(str(onnx_dir(cfg)))
    rows = []
    for name, path in existing_variants(cfg).items():
        model = ORTModelForQuestionAnswering.from_pretrained(
            str(onnx_dir(cfg)), file_name=path.name, provider=providers[0]
        )
        pipe = QuestionAnsweringPipeline(model, tok, task="question-answering")
        r = task_eval.compute(model_or_pipeline=pipe, tokenizer=tok, data=data, metric="squad_v2",
                              squad_v2_format=True)
        rows.append({"variant": name, "best_f1": r["best_f1"], "best_exact": r["best_exact"],
                     "latency_in_seconds": r["latency_in_seconds"]})
    return {"dataset": e["dataset"], "split": e["split"], "seed": e["seed"], "subset_size": e["subset_size"],
            "provider_used": providers[0], "rows": rows}


def benchmark_markdown(result: dict[str, Any]) -> str:
    cols = ["variant", "tokens", "median_ms", "p95_ms", "mean_ms", "file_mb"]
    head = (
        f"# BERT QA latency\n\nseed={result['seed']} warmup={result['warmup']} repeats={result['repeats']}  \n"
        f"providers used: {', '.join(result['providers_used'])}\n\n"
    )
    return head + markdown_table(result["rows"], cols)


def evaluation_markdown(result: dict[str, Any]) -> str:
    head = (
        f"# BERT QA evaluation\n\n{result['dataset']} {result['split']}, seed={result['seed']}, "
        f"subset_size={result['subset_size']}, provider={result['provider_used']}\n\n"
    )
    return head + markdown_table(result["rows"], ["variant", "best_f1", "best_exact", "latency_in_seconds"], 4)
