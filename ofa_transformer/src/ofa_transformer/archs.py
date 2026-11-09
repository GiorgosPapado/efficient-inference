"""Architecture sampling (sandwich rule) and arch-spec parsing."""
from __future__ import annotations

import random
from pathlib import Path

import yaml

from .elastic import ArchConfig, SearchSpace


def sample_arch(space: SearchSpace, unlocked, rng: random.Random, mode: str = "random") -> ArchConfig:
    """Arch whose locked dims are at their max; unlocked dims are random or (mode='min') at their min."""
    def pick(name: str, choices: tuple[int, ...]) -> int:
        if name not in unlocked:
            return max(choices)
        return min(choices) if mode == "min" else rng.choice(choices)

    depth = pick("depth", space.depth_choices)
    d_model = pick("d_model", space.d_model_choices)
    heads = tuple(pick("heads", space.heads_choices) for _ in range(depth))
    ffn = tuple(pick("ffn", space.ffn_choices) for _ in range(depth))
    return ArchConfig(depth, d_model, heads, ffn)


def sample_sandwich(space: SearchSpace, unlocked, rng: random.Random, k_random: int) -> list[ArchConfig]:
    """[max, min of the unlocked space, k random]; just [max] when nothing is unlocked."""
    archs = [space.max_arch()]
    if unlocked:
        archs.append(sample_arch(space, unlocked, rng, "min"))
        archs += [sample_arch(space, unlocked, rng) for _ in range(k_random)]
    return archs


def parse_arch(spec: str, space: SearchSpace) -> ArchConfig:
    """'min' | 'max' | 'random:SEED' | path to a json/yaml file holding {depth, d_model, heads, ffn}."""
    if spec == "min":
        return space.min_arch()
    if spec == "max":
        return space.max_arch()
    if spec.startswith("random:"):
        return space.random_arch(int(spec.split(":", 1)[1]))
    p = Path(spec)
    if not p.is_file():
        raise ValueError(f"arch must be min|max|random:SEED or an existing json/yaml file, got {spec!r}")
    arch = ArchConfig.from_dict(yaml.safe_load(p.read_text(encoding="utf-8")))
    space.validate(arch)
    return arch
