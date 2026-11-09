"""Config loading for thermal_detection (YAML + ``key=value`` overrides, via ort_common)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ort_common.config import apply_overrides, get_nested, load_yaml

DEFAULT_CONFIG = "archive/thermal_detection/configs/default.yaml"
REQUIRED = ("model.input_size", "train.batch_size", "quantize.calibration_images", "evaluate.conf_thr")


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = apply_overrides(load_yaml(path or DEFAULT_CONFIG), overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    for key in REQUIRED:
        if get_nested(cfg, key) is None:
            raise ValueError(f"config is missing required key {key!r}")
    size = cfg["model"]["input_size"]
    if not isinstance(size, int) or size <= 0 or size % 32:
        raise ValueError(f"model.input_size must be a positive multiple of 32, got {size!r}")
    if cfg.get("subset") not in (None, "full", "short"):
        raise ValueError("subset must be 'full' or 'short'")
    if cfg["train"]["batch_size"] < 1:
        raise ValueError("train.batch_size must be >= 1")
    if "api_key" in str(cfg).lower():
        raise ValueError("do not put API keys in configs; use an environment variable")
