"""Standalone subnet extraction (static shapes, no slicing logic) and ONNX export."""
from __future__ import annotations

import inspect
from pathlib import Path

import torch
from torch import nn

from .elastic import ArchConfig, SearchSpace
from .supernet import ElasticSupernet, attention


class StaticBlock(nn.Module):
    def __init__(self, d: int, heads: int, head_dim: int, f: int, p: float):
        super().__init__()
        self.heads, self.head_dim, self.p = heads, head_dim, p
        inner = heads * head_dim
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = (nn.Linear(d, inner) for _ in range(3))
        self.out = nn.Linear(inner, d)
        self.fc1, self.fc2 = nn.Linear(d, f), nn.Linear(f, d)

    def forward(self, x):
        drop = nn.functional.dropout
        h = self.ln1(x)
        a = attention(self.q(h), self.k(h), self.v(h), self.heads, self.head_dim, self.p, self.training)
        x = x + drop(self.out(a), self.p, self.training)
        h = drop(nn.functional.gelu(self.fc1(self.ln2(x))), self.p, self.training)
        return x + drop(self.fc2(h), self.p, self.training)


class StaticSubnet(nn.Module):
    def __init__(self, space: SearchSpace, arch: ArchConfig):
        super().__init__()
        d = arch.d_model
        self.stem = nn.Conv1d(space.in_channels, d, space.stem_kernel, stride=space.stem_stride,
                              padding=space.stem_padding)
        self.pos = nn.Parameter(torch.randn(space.n_tokens, d) * 0.02)  # same init as the supernet
        self.blocks = nn.Sequential(*(StaticBlock(d, h, space.head_dim, f, space.dropout)
                                      for h, f in zip(arch.heads, arch.ffn)))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, space.num_classes)
        self.p = space.dropout
        self.arch = arch

    def forward(self, x):
        h = self.stem(x.transpose(1, 2)).transpose(1, 2) + self.pos
        h = nn.functional.dropout(h, self.p, self.training)
        h = self.blocks(h)
        return self.head(self.norm(h).mean(dim=1))


def _copy(dst: nn.Module, src: nn.Module):
    """Copy the leading slice of src's weight/bias into dst (dst parameters are never larger than src's)."""
    with torch.no_grad():
        dst.weight.copy_(src.weight[tuple(slice(0, n) for n in dst.weight.shape)])
        if dst.bias is not None:
            dst.bias.copy_(src.bias[: dst.bias.shape[0]])


def extract_subnet(supernet: ElasticSupernet, arch: ArchConfig) -> StaticSubnet:
    """Copy the sliced weights of `arch` into an independent static module (same train/eval mode as the supernet)."""
    sp = supernet.space
    sp.validate(arch)
    sub = StaticSubnet(sp, arch).to(supernet.pos.device)
    _copy(sub.stem, supernet.stem)
    with torch.no_grad():
        sub.pos.copy_(supernet.pos[:, : arch.d_model])
    for blk, li in zip(sub.blocks, sp.layer_indices(arch.depth)):
        sb = supernet.blocks[li]
        for name, src in (("ln1", sb.ln1), ("ln2", sb.ln2), ("q", sb.attn.q), ("k", sb.attn.k), ("v", sb.attn.v),
                          ("out", sb.attn.out), ("fc1", sb.ffn.fc1), ("fc2", sb.ffn.fc2)):
            _copy(getattr(blk, name), src)
    _copy(sub.norm, supernet.norm)
    _copy(sub.head, supernet.head)
    return sub.train(supernet.training)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _accepts_kwarg(fn, name: str) -> bool:
    """True if ``fn`` (following ``__wrapped__`` chains) takes ``name`` or **kwargs."""
    try:
        params = inspect.signature(fn, follow_wrapped=True).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def export_onnx(model: StaticSubnet, path, space: SearchSpace, opset: int = 17) -> Path:
    """Export with a fixed sequence length; the batch axis is dynamic."""
    path = Path(path)
    model = model.eval()
    dummy = torch.zeros(1, space.input_len, space.in_channels, device=next(model.parameters()).device)
    kwargs = {"dynamo": False} if _accepts_kwarg(torch.onnx.export, "dynamo") else {}
    torch.onnx.export(model, dummy, str(path), opset_version=opset, input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, **kwargs)
    return path
