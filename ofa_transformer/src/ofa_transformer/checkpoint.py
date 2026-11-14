"""Checkpoint IO: ``weights_only=True`` loading (tensors/dicts/lists/primitives only) and content hashes."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # torch is imported lazily so dumps/json_safe work without the ML stack (study.py, no-torch CI)
    import torch

KINDS = ("supernet", "standalone")
_TENSOR_KEYS = ("model", "teacher_model")


def plain(obj: Any) -> Any:
    """Recursively convert to builtin types so the object survives ``weights_only`` loading (numpy scalars -> python,
    tuples -> lists, anything else -> str)."""
    if isinstance(obj, dict):
        return {k if isinstance(k, (int, str)) else str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    import torch

    if isinstance(obj, torch.Tensor) or obj is None:
        return obj
    for t in (bool, int, float, str):  # also turns subclasses (np.float64, TorchVersion) into the builtin type
        if isinstance(obj, t):
            return t(obj)
    if hasattr(obj, "item") and getattr(obj, "shape", None) == ():
        return obj.item()
    return str(obj)


def save_checkpoint(path: str | Path, ck: dict[str, Any]) -> None:
    if ck.get("kind") not in KINDS:
        raise ValueError(f"checkpoint kind must be one of {KINDS}, got {ck.get('kind')!r}")
    import torch

    torch.save({k: (v if k in _TENSOR_KEYS or k == "rng" else plain(v)) for k, v in ck.items()}, path)


def load_checkpoint(path: str | Path, kinds: tuple[str, ...] = KINDS, map_location: str = "cpu") -> dict[str, Any]:
    """``torch.load(weights_only=True)`` + validation of ``ck['kind']``; pickles with arbitrary objects are refused."""
    import torch

    ck = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(ck, dict) or "kind" not in ck:
        raise ValueError(f"{path} is not a checkpoint written by this package (no 'kind')")
    if ck["kind"] not in kinds:
        raise ValueError(f"{path} has kind {ck['kind']!r}, expected one of {kinds}")
    if not isinstance(ck.get("model"), dict):
        raise ValueError(f"{path} has no 'model' state dict")
    return ck


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    """Hash of tensor names, dtypes, shapes and bytes (independent of file metadata / how it was saved)."""
    import torch

    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        if t.numel():
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def json_safe(obj: Any) -> Any:
    """NaN/inf -> None so the JSON is strict."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def dumps(obj: Any) -> str:
    return json.dumps(json_safe(obj), indent=2, default=str, allow_nan=False) + "\n"
