"""YAML config loading with ``key.sub=value`` command-line overrides and portable path handling."""
from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping at top level")
    return data


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Return a copy of ``cfg`` with ``a.b=value`` overrides applied (value parsed as YAML)."""
    out = yaml.safe_load(yaml.safe_dump(cfg)) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot override into non-mapping key {part!r}")
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def is_absolute_anywhere(path: str) -> bool:
    """True if ``path`` is absolute on POSIX or Windows (configs must stay relative)."""
    return PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute()


def resolve_path(path: str | Path, base: str | Path | None = None) -> Path:
    """Resolve a config path relative to ``base`` (default: current directory)."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (Path(base) if base is not None else Path.cwd()) / p


def get_nested(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
