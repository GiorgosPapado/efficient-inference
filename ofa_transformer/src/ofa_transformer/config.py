"""Training config defaults, merging, validation and search-space loading (no torch needed)."""
from __future__ import annotations

import copy
from typing import Any

from .elastic import SearchSpace

UNLOCK_ORDER = ("depth", "ffn", "heads", "d_model")
VARIANTS = ("ce_only", "with_kd", "compute_matched")
MATCH_MODES = ("passes", "flops")
EPOCH_RATIO_WARN = 5.0

DEFAULTS: dict[str, Any] = {
    "seed": 0, "device": "auto", "device_strict": False, "num_workers": 0, "batch_size": 128,
    "grad_clip": 1.0, "weight_decay": 0.01,
    "data": {"dir": "runs/ofa_data"},
    "search_space": "ofa_transformer/configs/search_space.yaml",
    "run": {"out_dir": "runs/ofa_train", "id": None},
    "amp": {"enabled": True, "dtype": "bf16"},
    "stages": [{"name": "max_only", "epochs": 1, "lr": 1e-3, "warmup_epochs": 0, "elastic": []}],
    "reorder": {"enabled": True, "use_activations": True, "n_windows": 256},
    "sandwich": {"k_random": 2},
    "kd": {"alpha": 0.5, "temperature": 4.0, "apply_to_max": False},
    "augment": {"noise_std": 0.05, "amp_scale": 0.1, "max_shift": 4, "gain_jitter": 0.0, "channel_rotation": 0},
    "val": {"n_random_archs": 8, "arch_seed": 1234, "batch_size": 512, "bootstrap": 1000},
    "standalone": {"epochs": None, "lr": None, "warmup_epochs": None, "variant": "ce_only", "teacher": None,
                   "init": "supernet_slice", "match": "passes"},
    "train": {"supernet_eval_archs": []},
    "test": {"ledger": "runs/test_ledger.jsonl", "max_archs": 5},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def resolve_config(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = _merge(DEFAULTS, cfg)
    stages = cfg["stages"]
    if not stages:
        raise ValueError("stages must not be empty")
    for i, st in enumerate(stages):
        st.setdefault("name", f"stage{i}")
        st.setdefault("elastic", [])
        st.setdefault("warmup_epochs", 0)
        unknown = set(st["elastic"]) - set(UNLOCK_ORDER)
        if unknown:
            raise ValueError(f"stage {i}: unknown elastic dims {sorted(unknown)}; choose from {UNLOCK_ORDER}")
        if int(st["epochs"]) < 1:
            raise ValueError(f"stage {i}: epochs must be >= 1")
    if stages[0]["elastic"]:
        raise ValueError("stage 0 must have elastic: [] (it trains the max net that becomes the KD teacher)")
    if cfg["amp"]["dtype"] not in ("bf16", "fp16"):
        raise ValueError("amp.dtype must be bf16 or fp16")
    if cfg["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if not isinstance(cfg["device_strict"], bool):
        raise ValueError("device_strict must be true or false")
    if not isinstance(cfg["train"]["supernet_eval_archs"], list):
        raise ValueError("train.supernet_eval_archs must be a list of arch specs")
    if cfg["standalone"]["variant"] not in VARIANTS:
        raise ValueError(f"standalone.variant must be one of {VARIANTS}")
    if cfg["standalone"]["match"] not in MATCH_MODES:
        raise ValueError(f"standalone.match must be one of {MATCH_MODES}")
    if cfg["standalone"]["init"] not in ("supernet_slice", "default"):
        raise ValueError("standalone.init must be supernet_slice or default")
    if int(cfg["test"]["max_archs"]) < 1:
        raise ValueError("test.max_archs must be >= 1")
    if int(cfg["augment"]["channel_rotation"]) < 0 or int(cfg["augment"]["max_shift"]) < 0:
        raise ValueError("augment.channel_rotation and augment.max_shift must be >= 0")
    return cfg


def load_space(cfg: dict[str, Any]) -> SearchSpace:
    ss = cfg["search_space"]
    return SearchSpace(**ss) if isinstance(ss, dict) else SearchSpace.from_yaml(ss)
