"""Execution-provider selection driven by config, always ending in a CPU fallback."""
from __future__ import annotations

CPU = "CPUExecutionProvider"
GPU_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider")


def select_providers(requested: list[str] | None, available: list[str] | None = None) -> list[str]:
    """Keep requested providers that are available (order preserved); append CPU as fallback.

    ``available`` defaults to ``onnxruntime.get_available_providers()`` when onnxruntime is installed,
    otherwise only the CPU provider is returned.
    """
    if available is None:
        try:
            import onnxruntime

            available = onnxruntime.get_available_providers()
        except ImportError:
            available = [CPU]
    chosen = [p for p in (requested or []) if p in available and p != CPU]
    chosen.append(CPU)
    return chosen


def uses_gpu(providers: list[str]) -> bool:
    return any(p in GPU_PROVIDERS for p in providers)
