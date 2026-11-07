"""Torch-free tests for the search space."""
import random
from pathlib import Path

import pytest

from ofa_transformer.elastic import ArchConfig, SearchSpace

YAML = (
    Path(__file__).resolve().parents[1]
    / "ofa_transformer" / "src" / "ofa_transformer" / "configs" / "search_space.yaml"
)


def test_yaml_matches_defaults():
    assert SearchSpace.from_yaml(YAML) == SearchSpace()
    assert SearchSpace().n_tokens == 48


def test_sampling_seeded_and_valid():
    sp = SearchSpace()
    assert sp.random_arch(3) == sp.random_arch(3)
    rng = random.Random(0)
    for _ in range(50):
        assert sp.is_valid(sp.random_arch(rng))
    assert sp.is_valid(sp.min_arch()) and sp.is_valid(sp.max_arch())


def test_invalid_rejected():
    sp = SearchSpace()
    for bad in (ArchConfig(3, 64, (2,) * 3, (128,) * 3), ArchConfig(2, 70, (2, 2), (128, 128)),
                ArchConfig(2, 64, (2,), (128, 128)), ArchConfig(2, 64, (3, 2), (128, 128)),
                ArchConfig(2, 64, (2, 2), (100, 128))):
        assert not sp.is_valid(bad)
        with pytest.raises(ValueError):
            sp.validate(bad)


def test_encoding_fixed_length_and_layer_indices():
    sp = SearchSpace()
    rng = random.Random(1)
    assert len({len(sp.encode(sp.random_arch(rng))) for _ in range(20)}) == 1
    assert SearchSpace(depth_mode="evenly").layer_indices(2) == (0, 5)
    assert SearchSpace(depth_mode="evenly").layer_indices(4) == (0, 2, 3, 5)
    assert sp.layer_indices(4) == (0, 1, 2, 3)
    with pytest.raises(ValueError):
        SearchSpace(depth_mode="x")
