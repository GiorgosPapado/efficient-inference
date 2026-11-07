"""Importance-based reordering of the supernet (the OFA / HAT "sort by importance" step).

Subnets always take the FIRST n heads / FFN units / residual channels. After stage 0 (only the max net is trained) the
units are sorted by importance so that "first n" keeps the most important ones. The permutation is applied
consistently to every tensor that touches a unit, so the full network computes exactly the same function:

* attention head h of a layer: rows of q/k/v (weight and bias) of its ``head_dim`` block and the matching columns of
  the output projection. Importance: L1 norm of that output-projection column block.
* FFN unit j of a layer: row j of fc1 (weight, bias) and column j of fc2. Importance: L1 of the fc2 column, times the
  mean absolute post-GELU activation of the unit on a batch of training windows when a batch is given.
* residual channel c (shared by all layers because ``d_model`` is global): conv stem output channel (weight, bias),
  positional-embedding column, ln1/ln2/final-norm gain and bias, input columns of q/k/v, fc1 and the classifier head,
  output rows of the attention output projection, fc2 (weight and bias). Importance: L1 over all weights that touch
  the channel. LayerNorm statistics are permutation invariant over channels, so the output does not change.
"""
from __future__ import annotations

import torch
from torch import nn

from .supernet import ElasticSupernet


def _order(importance: torch.Tensor) -> torch.Tensor:
    """Indices sorted by decreasing importance (stable, so ties keep their current order)."""
    return torch.sort(importance, descending=True, stable=True).indices


@torch.no_grad()
def channel_importance(net: ElasticSupernet) -> torch.Tensor:
    d = net.space.max_d_model
    imp = net.stem.weight.abs().sum(dim=(1, 2)) + net.stem.bias.abs()
    imp = imp + net.pos.abs().sum(dim=0)
    for blk in net.blocks:
        for ln in (blk.ln1, blk.ln2):
            imp = imp + ln.weight.abs() + ln.bias.abs()
        a, f = blk.attn, blk.ffn
        for lin in (a.q, a.k, a.v, f.fc1):
            imp = imp + lin.weight.abs().sum(dim=0)
        for lin in (a.out, f.fc2):
            imp = imp + lin.weight.abs().sum(dim=1) + lin.bias.abs()
    imp = imp + net.norm.weight.abs() + net.norm.bias.abs() + net.head.weight.abs().sum(dim=0)
    assert imp.shape == (d,)
    return imp


@torch.no_grad()
def head_importance(net: ElasticSupernet, layer: int) -> torch.Tensor:
    hd, n = net.space.head_dim, net.space.max_heads
    return net.blocks[layer].attn.out.weight.abs().sum(dim=0).reshape(n, hd).sum(dim=1)


@torch.no_grad()
def ffn_activation_means(net: ElasticSupernet, x: torch.Tensor) -> list[torch.Tensor]:
    """Mean |post-GELU activation| per FFN unit and layer for the max arch, in eval mode, on batch ``x``."""
    store: list[torch.Tensor | None] = [None] * len(net.blocks)
    hooks = []
    for i, blk in enumerate(net.blocks):
        def hook(_m, args, i=i):
            store[i] = args[0].abs().mean(dim=tuple(range(args[0].dim() - 1)))
        hooks.append(blk.ffn.fc2.register_forward_pre_hook(hook))
    was = net.training
    net.eval()
    try:
        net(x.to(net.pos.device), net.space.max_arch())
    finally:
        net.train(was)
        for h in hooks:
            h.remove()
    return [s for s in store if s is not None]


@torch.no_grad()
def ffn_importance(net: ElasticSupernet, layer: int, act_mean: torch.Tensor | None = None) -> torch.Tensor:
    imp = net.blocks[layer].ffn.fc2.weight.abs().sum(dim=0)
    return imp if act_mean is None else imp * act_mean


def _permute_rows(lin: nn.Linear, idx: torch.Tensor, bias: bool = True) -> None:
    lin.weight.copy_(lin.weight[idx])
    if bias and lin.bias is not None:
        lin.bias.copy_(lin.bias[idx])


def _permute_cols(lin: nn.Linear, idx: torch.Tensor) -> None:
    lin.weight.copy_(lin.weight[:, idx])


@torch.no_grad()
def reorder_by_importance(net: ElasticSupernet, batch: torch.Tensor | None = None, channels: bool = True,
                          heads: bool = True, ffn: bool = True) -> dict:
    """Permute ``net`` in place so that importance is non-increasing along heads / FFN units / residual channels.

    ``batch`` (B, T, C): optional train windows for the FFN activation term. Returns the permutations used.
    """
    sp = net.space
    hd = sp.head_dim
    # all importances are computed on the un-permuted weights (the three permutations act on different axes)
    ch_order = _order(channel_importance(net)) if channels else None
    act = ffn_activation_means(net, batch) if (batch is not None and ffn) else [None] * len(net.blocks)
    head_orders = [_order(head_importance(net, i)) if heads else None for i in range(len(net.blocks))]
    ffn_orders = [_order(ffn_importance(net, i, act[i])) if ffn else None for i in range(len(net.blocks))]

    for i, blk in enumerate(net.blocks):
        a, f = blk.attn, blk.ffn
        if head_orders[i] is not None:
            idx = (head_orders[i][:, None] * hd + torch.arange(hd, device=head_orders[i].device)).reshape(-1)
            for lin in (a.q, a.k, a.v):
                _permute_rows(lin, idx)
            _permute_cols(a.out, idx)
        if ffn_orders[i] is not None:
            _permute_rows(f.fc1, ffn_orders[i])
            _permute_cols(f.fc2, ffn_orders[i])
    if ch_order is not None:
        o = ch_order
        net.stem.weight.copy_(net.stem.weight[o])
        net.stem.bias.copy_(net.stem.bias[o])
        net.pos.copy_(net.pos[:, o])
        for blk in net.blocks:
            for ln in (blk.ln1, blk.ln2):
                ln.weight.copy_(ln.weight[o])
                ln.bias.copy_(ln.bias[o])
            for lin in (blk.attn.q, blk.attn.k, blk.attn.v, blk.ffn.fc1):
                _permute_cols(lin, o)
            for lin in (blk.attn.out, blk.ffn.fc2):
                _permute_rows(lin, o)
        net.norm.weight.copy_(net.norm.weight[o])
        net.norm.bias.copy_(net.norm.bias[o])
        _permute_cols(net.head, o)
    return {"channels": None if ch_order is None else ch_order.tolist(),
            "heads": [None if h is None else h.tolist() for h in head_orders],
            "ffn": [None if f is None else f.tolist() for f in ffn_orders]}
