"""Device selection, global seeding and environment info."""
from __future__ import annotations

import platform
import warnings
from typing import Any

import numpy as np
import torch

from ort_common.stats import set_seed


def pick_device(name: str, strict: bool = False) -> torch.device:
    """Resolve the device. Default (``strict=False``): ``cuda`` without CUDA warns and falls back to CPU.
    With ``strict=True`` (config ``device_strict: true``) that case raises RuntimeError instead, so a GPU run can
    never silently become a (much slower, differently-AMP'd) CPU run."""
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda" and strict:
        raise RuntimeError("device=cuda requested with device_strict=true but CUDA is unavailable")
    if name == "cuda":
        warnings.warn("device=cuda requested but CUDA is unavailable; falling back to CPU", stacklevel=2)
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Global python/numpy/torch (+CUDA) seeding (the training loop also uses its own explicit generators).
    Builds on the shared :func:`ort_common.stats.set_seed` (python/numpy/torch) and adds CUDA seeding."""
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def env_info(device: torch.device) -> dict[str, Any]:
    info = {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "device": str(device)}
    if device.type == "cuda":
        info["cuda_device"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    return info
