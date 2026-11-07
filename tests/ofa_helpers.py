"""Shared constants for the ofa_transformer torch tests."""
import numpy as np

from ofa_transformer import data

SPACE = dict(max_layers=3, max_heads=2, head_dim=4, max_ffn=16, max_d_model=16, depth_choices=(1, 2, 3),
             heads_choices=(1, 2), ffn_choices=(8, 16), d_model_choices=(8, 16), input_len=32, in_channels=4,
             num_classes=3, stem_kernel=4, stem_stride=2, stem_padding=1, dropout=0.0)
STAGES = [
    {"name": "max_only", "epochs": 1, "lr": 1e-3, "elastic": []},
    {"name": "depth", "epochs": 2, "lr": 1e-3, "elastic": ["depth"]},
    {"name": "ffn", "epochs": 2, "lr": 1e-3, "elastic": ["depth", "ffn"]},
    {"name": "heads", "epochs": 2, "lr": 1e-3, "elastic": ["depth", "ffn", "heads"]},
    {"name": "d_model", "epochs": 2, "lr": 1e-3, "elastic": ["depth", "ffn", "heads", "d_model"]},
]


def _windows(n, seed, subj_base=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, 32, 4)).astype(np.float32)
    X[:, :, 0] += y[:, None] * 1.5
    return data.WindowDataset(X, y, subj_base + rng.integers(0, 4, n), ["a", "b", "c"])
