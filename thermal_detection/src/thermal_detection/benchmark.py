"""Batch-1, fixed-shape latency benchmark of ONNX models over execution providers (via ort_common)."""
from __future__ import annotations

import platform
from pathlib import Path

import numpy as np

from ort_common.stats import latency_stats, time_callable


def hardware_string() -> str:
    parts = [platform.processor() or platform.machine(), f"{__import__('os').cpu_count()} logical cores"]
    try:
        import torch

        if torch.cuda.is_available():
            parts.append(torch.cuda.get_device_name(0))
    except ImportError:
        pass
    return "; ".join(parts) + f"; {platform.system()} {platform.release()}"


def benchmark_model(
    path: str | Path,
    input_size: int,
    provider: str,
    warmup: int = 10,
    repeats: int = 100,
    intra_op_threads: int | None = None,
    sample: np.ndarray | None = None,
) -> dict:
    """Median/p95 latency of one session run. The ACTUAL providers of the session are recorded."""
    import onnxruntime as ort

    from ort_common.providers import select_providers

    opts = ort.SessionOptions()
    if intra_op_threads:
        opts.intra_op_num_threads = int(intra_op_threads)
    sess = ort.InferenceSession(str(path), opts, providers=select_providers([provider]))
    name = sess.get_inputs()[0].name
    x = sample if sample is not None else np.random.default_rng(0).random((1, 3, input_size, input_size), np.float32)
    samples = time_callable(lambda: sess.run(None, {name: x}), warmup, repeats)
    return {
        "model": Path(path).name,
        "requested_provider": provider,
        "providers": sess.get_providers(),
        "batch": 1,
        "input_shape": list(x.shape),
        "image_size": input_size,
        "size_mb": Path(path).stat().st_size / 1e6,
        "warmup": warmup,
        "repeats": repeats,
        "intra_op_threads": intra_op_threads,
        "ort_version": ort.__version__,
        "hardware": hardware_string(),
        **latency_stats(samples),
    }


def benchmark_all(models: dict[str, Path], input_size: int, bcfg: dict, sample: np.ndarray | None = None) -> list[dict]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    rows = []
    for provider in bcfg["providers"]:
        if provider not in available:
            continue
        for variant, path in models.items():
            try:
                row = benchmark_model(
                    path, input_size, provider, bcfg["warmup"], bcfg["repeats"], bcfg.get("intra_op_threads"), sample
                )
            except Exception as exc:  # e.g. fp16 / INT8 not supported by this provider
                row = {
                    "model": Path(path).name,
                    "requested_provider": provider,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
            row["variant"] = variant
            rows.append(row)
    return rows
