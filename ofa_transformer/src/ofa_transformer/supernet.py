"""Weight-sliceable transformer supernet (OFA-style weight sharing; own attention implementation).

Slicing convention: a subnet always uses the leading rows/columns of every weight (first d_model channels, first
n_heads heads, first ffn units). Pre-LN blocks. Depth: with depth_mode "first" a depth-k subnet uses layers 0..k-1,
as in OFA/DynaBERT (early layers are trained by every subnet; shallow subnets are nested in deeper ones). With
"evenly" it uses evenly spaced layers (spreads training load across layers, but nesting is lost). Layer i of a
subnet reads its heads/ffn from arch.heads[i] / arch.ffn[i].
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .elastic import ArchConfig, SearchSpace


def attention(q, k, v, n_heads: int, head_dim: int, dropout_p: float, training: bool):
    """q,k,v: (B, T, n_heads*head_dim) -> same shape. Shared by the supernet and the standalone subnet."""
    t = q.shape[1]
    q, k, v = (z.reshape(-1, t, n_heads, head_dim).transpose(1, 2) for z in (q, k, v))
    att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(head_dim)), dim=-1)
    att = F.dropout(att, dropout_p, training)
    return torch.matmul(att, v).transpose(1, 2).reshape(-1, t, n_heads * head_dim)


class ElasticLinear(nn.Linear):
    def forward(self, x, in_f: int | None = None, out_f: int | None = None):  # type: ignore[override]
        in_f = in_f or self.in_features
        out_f = out_f or self.out_features
        return F.linear(x, self.weight[:out_f, :in_f], None if self.bias is None else self.bias[:out_f])


class ElasticLayerNorm(nn.LayerNorm):
    def forward(self, x, d: int | None = None):  # type: ignore[override]
        d = d or self.normalized_shape[0]
        return F.layer_norm(x, (d,), self.weight[:d], self.bias[:d], self.eps)


class ElasticAttention(nn.Module):
    def __init__(self, d_max: int, heads_max: int, head_dim: int, dropout: float):
        super().__init__()
        self.head_dim, self.dropout = head_dim, dropout
        inner = heads_max * head_dim
        self.q, self.k, self.v = (ElasticLinear(d_max, inner) for _ in range(3))
        self.out = ElasticLinear(inner, d_max)

    def forward(self, x, d: int, n_heads: int):
        inner = n_heads * self.head_dim
        o = attention(self.q(x, d, inner), self.k(x, d, inner), self.v(x, d, inner),
                      n_heads, self.head_dim, self.dropout, self.training)
        return self.out(o, inner, d)


class ElasticFFN(nn.Module):
    def __init__(self, d_max: int, f_max: int):
        super().__init__()
        self.fc1, self.fc2 = ElasticLinear(d_max, f_max), ElasticLinear(f_max, d_max)

    def forward(self, x, d: int, f: int, dropout_p: float = 0.0):
        h = F.dropout(F.gelu(self.fc1(x, d, f)), dropout_p, self.training)
        return self.fc2(h, f, d)


class ElasticBlock(nn.Module):
    def __init__(self, space: SearchSpace):
        super().__init__()
        self.ln1, self.ln2 = ElasticLayerNorm(space.max_d_model), ElasticLayerNorm(space.max_d_model)
        self.attn = ElasticAttention(space.max_d_model, space.max_heads, space.head_dim, space.dropout)
        self.ffn = ElasticFFN(space.max_d_model, space.max_ffn)
        self.p = space.dropout

    def forward(self, x, d: int, n_heads: int, f: int):
        x = x + F.dropout(self.attn(self.ln1(x, d), d, n_heads), self.p, self.training)
        return x + F.dropout(self.ffn(self.ln2(x, d), d, f, self.p), self.p, self.training)


class ElasticSupernet(nn.Module):
    """Input (B, input_len, in_channels) -> logits (B, num_classes)."""

    def __init__(self, space: SearchSpace | None = None):
        super().__init__()
        self.space = space = space or SearchSpace()
        self.stem = nn.Conv1d(space.in_channels, space.max_d_model, space.stem_kernel,
                              stride=space.stem_stride, padding=space.stem_padding)
        self.pos = nn.Parameter(torch.randn(space.n_tokens, space.max_d_model) * 0.02)
        self.blocks = nn.ModuleList(ElasticBlock(space) for _ in range(space.max_layers))
        self.norm = ElasticLayerNorm(space.max_d_model)
        self.head = ElasticLinear(space.max_d_model, space.num_classes)
        self.p = space.dropout

    def forward(self, x, arch: ArchConfig | None = None):
        sp = self.space
        arch = arch or sp.max_arch()
        sp.validate(arch)
        d = arch.d_model
        h = F.conv1d(x.transpose(1, 2), self.stem.weight[:d], self.stem.bias[:d],
                     stride=sp.stem_stride, padding=sp.stem_padding)
        h = h.transpose(1, 2) + self.pos[:, :d]
        h = F.dropout(h, self.p, self.training)
        for li, nh, f in zip(sp.layer_indices(arch.depth), arch.heads, arch.ffn):
            h = self.blocks[li](h, d, nh, f)
        h = self.norm(h, d).mean(dim=1)
        return self.head(h, d, sp.num_classes)
