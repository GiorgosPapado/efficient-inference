"""Search space and architecture configs for the elastic transformer (torch-free).

Design: depth and d_model are global; heads and ffn_dim are chosen PER LAYER (more flexibility for the search, and
the vector encoding stays fixed-size by padding to max_layers). d_model stays global because it is the residual-stream
width: per-layer widths would need projections between layers, which breaks weight sharing and adds parameters.
The attention inner dim is n_heads * head_dim and does not depend on d_model (q/k/v project d_model -> inner and the
output projection maps inner -> d_model), so heads and d_model are decoupled.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, fields

import yaml

from ofa_transformer.paths import resolve_config


@dataclass(frozen=True)
class ArchConfig:
    """One subnet. heads/ffn have one entry per active layer (len == depth), in execution order."""

    depth: int
    d_model: int
    heads: tuple[int, ...]
    ffn: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "heads", tuple(int(h) for h in self.heads))
        object.__setattr__(self, "ffn", tuple(int(f) for f in self.ffn))

    def to_dict(self) -> dict:
        return {"depth": self.depth, "d_model": self.d_model, "heads": list(self.heads), "ffn": list(self.ffn)}

    @classmethod
    def from_dict(cls, d: dict) -> ArchConfig:
        return cls(int(d["depth"]), int(d["d_model"]), tuple(d["heads"]), tuple(d["ffn"]))


@dataclass(frozen=True)
class SearchSpace:
    max_layers: int = 6
    max_heads: int = 8
    head_dim: int = 16
    max_ffn: int = 512
    max_d_model: int = 128
    depth_choices: tuple[int, ...] = (2, 4, 6)
    heads_choices: tuple[int, ...] = (2, 4, 8)
    ffn_choices: tuple[int, ...] = (128, 256, 512)
    d_model_choices: tuple[int, ...] = (64, 96, 128)
    depth_mode: str = "first"          # "first" (OFA: keep the first k layers) or "evenly" (evenly spaced layers)
    input_len: int = 193
    in_channels: int = 8
    num_classes: int = 6
    stem_kernel: int = 8
    stem_stride: int = 4
    stem_padding: int = 2
    dropout: float = 0.1

    def __post_init__(self):
        for name in ("depth_choices", "heads_choices", "ffn_choices", "d_model_choices"):
            object.__setattr__(self, name, tuple(sorted(int(v) for v in getattr(self, name))))
        if self.depth_mode not in ("first", "evenly"):
            raise ValueError(f"depth_mode must be 'first' or 'evenly', got {self.depth_mode!r}")
        if (max(self.depth_choices) > self.max_layers or max(self.heads_choices) > self.max_heads
                or max(self.ffn_choices) > self.max_ffn or max(self.d_model_choices) > self.max_d_model):
            raise ValueError("a choice exceeds its supernet maximum")
        if self.n_tokens < 1:
            raise ValueError("stem produces no tokens")

    @classmethod
    def from_yaml(cls, path) -> SearchSpace:
        raw = yaml.safe_load(resolve_config(path).read_text(encoding="utf-8")) or {}
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown search-space keys: {sorted(unknown)}")
        return cls(**raw)

    @property
    def n_tokens(self) -> int:
        return (self.input_len + 2 * self.stem_padding - self.stem_kernel) // self.stem_stride + 1

    def layer_indices(self, depth: int) -> tuple[int, ...]:
        """Supernet layer indices used by a depth-`depth` subnet."""
        if depth == 1:
            return (0,)
        if self.depth_mode == "first":
            return tuple(range(depth))
        return tuple(round(i * (self.max_layers - 1) / (depth - 1)) for i in range(depth))

    def validate(self, arch: ArchConfig) -> None:
        if arch.depth not in self.depth_choices:
            raise ValueError(f"depth {arch.depth} not in {self.depth_choices}")
        if arch.d_model not in self.d_model_choices:
            raise ValueError(f"d_model {arch.d_model} not in {self.d_model_choices}")
        if len(arch.heads) != arch.depth or len(arch.ffn) != arch.depth:
            raise ValueError("heads/ffn must have exactly `depth` entries")
        if any(h not in self.heads_choices for h in arch.heads):
            raise ValueError(f"heads {arch.heads} not in {self.heads_choices}")
        if any(f not in self.ffn_choices for f in arch.ffn):
            raise ValueError(f"ffn {arch.ffn} not in {self.ffn_choices}")

    def is_valid(self, arch: ArchConfig) -> bool:
        try:
            self.validate(arch)
        except ValueError:
            return False
        return True

    def max_arch(self) -> ArchConfig:
        d = max(self.depth_choices)
        return ArchConfig(d, max(self.d_model_choices), (max(self.heads_choices),) * d, (max(self.ffn_choices),) * d)

    def min_arch(self) -> ArchConfig:
        d = min(self.depth_choices)
        return ArchConfig(d, min(self.d_model_choices), (min(self.heads_choices),) * d, (min(self.ffn_choices),) * d)

    def random_arch(self, rng: random.Random | int | None = None) -> ArchConfig:
        """Uniform sample. Pass a random.Random (stateful) or an int seed (fresh generator)."""
        if not isinstance(rng, random.Random):
            rng = random.Random(rng)
        d = rng.choice(self.depth_choices)
        return ArchConfig(d, rng.choice(self.d_model_choices),
                          tuple(rng.choice(self.heads_choices) for _ in range(d)),
                          tuple(rng.choice(self.ffn_choices) for _ in range(d)))

    def encode(self, arch: ArchConfig) -> list[float]:
        """Fixed-length feature vector for a latency predictor: [depth, d_model, mean heads, mean ffn] then
        per supernet layer slot [active, heads, ffn] (zeros when unused); all scaled to (0, 1]."""
        self.validate(arch)
        vec = [arch.depth / self.max_layers, arch.d_model / self.max_d_model,
               sum(arch.heads) / arch.depth / self.max_heads, sum(arch.ffn) / arch.depth / self.max_ffn]
        slots = {li: i for i, li in enumerate(self.layer_indices(arch.depth))}
        for li in range(self.max_layers):
            if li in slots:
                vec += [1.0, arch.heads[slots[li]] / self.max_heads, arch.ffn[slots[li]] / self.max_ffn]
            else:
                vec += [0.0, 0.0, 0.0]
        return vec

    def count_parameters(self, arch: ArchConfig) -> int:
        """Analytic parameter count of the standalone subnet (matches extract_subnet exactly)."""
        self.validate(arch)
        d, hd = arch.d_model, self.head_dim
        n = self.in_channels * self.stem_kernel * d + d          # conv stem
        n += self.n_tokens * d                                   # positional embedding
        for h, f in zip(arch.heads, arch.ffn):
            inner = h * hd
            n += 2 * d                                           # ln1
            n += 3 * (d * inner + inner) + inner * d + d         # q, k, v, out projections
            n += 2 * d                                           # ln2
            n += d * f + f + f * d + d                           # ffn
        n += 2 * d                                               # final layer norm
        n += d * self.num_classes + self.num_classes             # classifier
        return n
