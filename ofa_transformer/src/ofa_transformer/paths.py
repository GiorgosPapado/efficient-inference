"""Locate the bundled default configs independent of the working directory (torch-free)."""
from __future__ import annotations

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
_LEGACY_PREFIX = "ofa_transformer/configs/"


def resolve_config(path) -> Path:
    """Return ``path`` if it exists; else map the legacy ``ofa_transformer/configs/<name>`` default onto the
    bundled configs (works from any cwd and from an installed wheel). Raises a clear FileNotFoundError."""
    p = Path(path)
    if p.exists():
        return p
    s = str(path).replace("\\", "/")
    if s.startswith(_LEGACY_PREFIX):
        bundled = CONFIG_DIR / s[len(_LEGACY_PREFIX):]
        if bundled.exists():
            return bundled
    raise FileNotFoundError(
        f"config not found: {path} (cwd {Path.cwd()}); bundled defaults live in {CONFIG_DIR}; "
        "pass an explicit --config path")
