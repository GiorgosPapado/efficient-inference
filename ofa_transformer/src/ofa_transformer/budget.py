"""Compute-budget accounting: sandwich size, supernet training MACs and matched standalone epochs."""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from .archs import sample_sandwich
from .elastic import ArchConfig, SearchSpace


def sandwich_size(stage: dict[str, Any], k_random: int) -> int:
    """Number of forward/backward passes per optimiser step in a stage (max only, or max + min + k random)."""
    return 1 + (1 + k_random if stage["elastic"] else 0)


def supernet_train_macs(cfg: dict[str, Any], space: SearchSpace, steps_per_epoch: int, n_draws: int = 256) -> float:
    """Training MACs of the supernet schedule (student forward only, per sample, summed over all optimiser steps).

    Per stage: steps * (MACs of max + min + k random archs), where the expected MACs of the sampled archs are the mean
    over ``n_draws`` seeded draws of the same sampler the training loop uses. Teacher forwards, reordering and
    validation are excluded (also on the standalone side), so the budget compares student optimisation work only."""
    from .latency import count_macs

    k, rng = int(cfg["sandwich"]["k_random"]), random.Random(int(cfg["seed"]))
    total = 0.0
    for st in cfg["stages"]:
        unlocked = frozenset(st["elastic"])
        per_step = [sum(count_macs(space, a) for a in sample_sandwich(space, unlocked, rng, k))
                    for _ in range(n_draws if unlocked else 1)]
        total += int(st["epochs"]) * steps_per_epoch * float(np.mean(per_step))
    return total


def standalone_epochs(cfg: dict[str, Any], steps_per_epoch: int, space: SearchSpace | None = None,
                      arch: ArchConfig | None = None) -> tuple[int, dict[str, Any]]:
    """Epochs for the variant and the budget accounting.

    ``compute_matched`` equalises the budget with the supernet schedule under ``standalone.match``:
    ``passes`` (default) = forward/backward passes, sum over stages of epochs * steps * sandwich size, rounded up.
    This is
    NOT FLOPs: the supernet's passes include smaller subnets, so a pass-matched standalone gets more FLOPs than the
    supernet's average pass. ``flops`` = analytic training MACs (see
    :func:`supernet_train_macs`; backward = 2x forward, so train MACs = 3x forward MACs, a factor that
    cancels in the ratio): epochs = ceil(supernet MACs / (steps * MACs(arch))). Needs ``space`` and ``arch``."""
    sa, k = cfg["standalone"], int(cfg["sandwich"]["k_random"])
    sup_passes = sum(int(s["epochs"]) * steps_per_epoch * sandwich_size(s, k) for s in cfg["stages"])
    info: dict[str, Any] = {"supernet_passes": sup_passes, "steps_per_epoch": steps_per_epoch,
                            "match": sa["match"] if sa["variant"] == "compute_matched" else None}
    if sa["variant"] == "compute_matched":
        if sa["epochs"]:
            epochs = int(sa["epochs"])
        elif sa["match"] == "flops":
            if space is None or arch is None:
                raise ValueError("standalone.match=flops needs the search space and the arch")
            from .latency import count_macs

            sup = supernet_train_macs(cfg, space, steps_per_epoch)
            epochs = max(1, math.ceil(sup / (steps_per_epoch * count_macs(space, arch))))
            sup_epochs = sum(int(s["epochs"]) for s in cfg["stages"])
            info.update({"epoch_ratio": epochs / sup_epochs, "supernet_epochs": sup_epochs,
                         "supernet_train_macs": 3 * sup,
                         "standalone_train_macs": 3 * epochs * steps_per_epoch * count_macs(space, arch)})
        else:
            epochs = math.ceil(sup_passes / steps_per_epoch)
    else:
        epochs = int(sa["epochs"] or sum(int(s["epochs"]) for s in cfg["stages"]))
    info["standalone_passes"] = epochs * steps_per_epoch
    return epochs, info
