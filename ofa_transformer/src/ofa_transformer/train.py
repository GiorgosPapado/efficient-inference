"""Supernet training (progressive shrinking + sandwich + KD), standalone baselines and one-shot test evaluation.

Written from the ideas of OFA (progressive shrinking, sandwich rule, importance reordering), HAT and DynaBERT
(distillation from the max net). Test windows are only ever read by :func:`evaluate_checkpoint`; training and model
selection use train/val only. Every checkpoint carries the identity (sha256, subjects, normaliser) of the data it was
trained on; ``evaluate`` refuses data that does not match and scores a checkpoint at most once (ledger).
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from . import data, provenance
from .archs import parse_arch, sample_arch, sample_sandwich  # noqa: F401  (re-exported)
from .budget import sandwich_size, standalone_epochs, supernet_train_macs  # noqa: F401  (re-exported)
from .checkpoint import dumps, load_checkpoint, save_checkpoint, state_sha256
from .checkpointing import check_resume as _check_resume
from .checkpointing import loader_state as _loader_state
from .checkpointing import make_teacher as _make_teacher
from .checkpointing import py_state as _py_state
from .checkpointing import run_dir as _run_dir
from .checkpointing import set_py_state as _set_py_state
from .checkpointing import write_history as _write_history
from .config import (  # noqa: F401  (re-exported)
    DEFAULTS,
    EPOCH_RATIO_WARN,
    MATCH_MODES,
    UNLOCK_ORDER,
    VARIANTS,
    _merge,
    load_space,
    resolve_config,
)
from .elastic import ArchConfig, SearchSpace
from .evaluation import (  # noqa: F401  (re-exported)
    fixed_eval_archs,
    predict,
    score,
    summarise_val,
    val_confidence_intervals,
    val_predictions,
    validate_supernet,
)
from .export import StaticSubnet, count_parameters, extract_subnet
from .loaders import (  # noqa: F401  (re-exported)
    class_support,
    load_data,
    load_search_val,
    make_train_loader,
)
from .metrics import bootstrap_subject_ci, classification_metrics, per_subject_accuracy
from .reorder import reorder_by_importance
from .reports import SPLIT_USAGE, WINNERS_CURSE, results_markdown, run_report_markdown  # noqa: F401
from .runtime import env_info, pick_device, seed_everything  # noqa: F401  (re-exported)
from .supernet import ElasticSupernet


# --------------------------------------------------------------------------------------------------- loss, aug
def kd_loss(student: torch.Tensor, teacher: torch.Tensor | None, y: torch.Tensor, alpha: float,
            temperature: float) -> torch.Tensor:
    """alpha*CE(hard) + (1-alpha)*T^2*KL(teacher_soft || student_soft) (standard Hinton KD, batch mean)."""
    student = student.float()
    ce = F.cross_entropy(student, y)
    if teacher is None:
        return ce
    t = temperature
    kl = F.kl_div(F.log_softmax(student / t, dim=-1), F.softmax(teacher.float() / t, dim=-1), reduction="batchmean")
    return alpha * ce + (1.0 - alpha) * t * t * kl


def augment(x: torch.Tensor, gen: torch.Generator, noise_std: float = 0.0, amp_scale: float = 0.0,
            max_shift: int = 0, gain_jitter: float = 0.0, channel_rotation: int = 0) -> torch.Tensor:
    """x (B, T, C) on CPU; every random draw is per window and uses ``gen``.

    * ``amp_scale``: per window and channel gain uniform in [1-a, 1+a].
    * ``gain_jitter``: per window and channel log-normal gain exp(N(0, s^2)) (heavier tails than amp_scale).
    * ``channel_rotation``: per window cyclic shift of the electrode axis by an integer in [-r, r] (the armband can
      sit rotated on the forearm; r=1 shifts by at most one electrode).
    * ``max_shift``: time shift by an integer in [-m, m] with zero padding and cropping (no wrap-around: the end of
      the window never reappears at the start; the signal is z-scored so 0 is the mean level).
    * ``noise_std``: additive gaussian noise.
    """
    b, t, c = x.shape
    if amp_scale > 0:
        x = x * (1.0 + (torch.rand(b, 1, c, generator=gen) * 2.0 - 1.0) * amp_scale)
    if gain_jitter > 0:
        x = x * torch.exp(torch.randn(b, 1, c, generator=gen) * gain_jitter)
    if channel_rotation > 0:
        r = torch.randint(-channel_rotation, channel_rotation + 1, (b,), generator=gen)
        idx = (torch.arange(c)[None, :] + r[:, None]) % c
        x = torch.gather(x, 2, idx[:, None, :].expand(b, t, c))
    if max_shift > 0:
        sh = torch.randint(-max_shift, max_shift + 1, (b,), generator=gen)
        src = torch.arange(t)[None, :] - sh[:, None]            # out[t] = in[t - shift]
        valid = ((src >= 0) & (src < t))[:, :, None]
        x = torch.gather(x, 1, src.clamp(0, t - 1)[:, :, None].expand(b, t, c)) * valid
    if noise_std > 0:
        x = x + torch.randn(x.shape, generator=gen) * noise_std
    return x


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """AdamW groups: no weight decay for LayerNorm gains/biases, all biases and the positional embedding."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.split(".")[-1] == "pos" else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _lr_lambda(total: int, warmup: int) -> Callable[[int], float]:
    def fn(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return fn


class _Amp:
    """Autocast + optional GradScaler (fp16 only). Active only on CUDA."""

    def __init__(self, cfg: dict[str, Any], device: torch.device):
        self.on = bool(cfg["amp"]["enabled"]) and device.type == "cuda"
        self.device = device
        self.dtype = torch.bfloat16 if cfg["amp"]["dtype"] == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda") if self.on and self.dtype == torch.float16 else None

    def ctx(self):
        return torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.on)

    def backward(self, loss):
        (self.scaler.scale(loss) if self.scaler else loss).backward()

    def step(self, opt, params, clip: float):
        if self.scaler:
            self.scaler.unscale_(opt)
        if clip and clip > 0:
            nn.utils.clip_grad_norm_(params, clip)
        if self.scaler:
            self.scaler.step(opt)
            self.scaler.update()
        else:
            opt.step()


def _train_epochs(*, model, loader, params, epochs, lr, warmup_epochs, cfg, amp, device, aug_gen,
                  archs_for_batch, loss_for_batch, on_epoch_end, batch_context=None) -> None:
    """Shared epoch loop: AdamW (no decay on norm/bias/pos) + linear warmup/cosine per call, grad clipping,
    augmentation of train batches. ``batch_context(xb, archs)`` runs once per batch (e.g. teacher logits) and its
    result is passed to every ``loss_for_batch(xb, yb, arch, ctx)`` of the sandwich."""
    opt = torch.optim.AdamW(param_groups_of(model, params, float(cfg["weight_decay"])), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(epochs * len(loader), int(round(warmup_epochs * len(loader)))))
    aug = cfg["augment"]
    for ep in range(epochs):
        model.train()
        loss_sum, n, lrs = 0.0, 0, []
        for xb, yb in loader:
            xb = augment(xb, aug_gen, float(aug["noise_std"]), float(aug["amp_scale"]), int(aug["max_shift"]),
                         float(aug["gain_jitter"]), int(aug["channel_rotation"]))
            xb, yb = xb.to(device), yb.to(device)
            archs = archs_for_batch()
            ctx = batch_context(xb, archs) if batch_context else None
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for arch in archs:
                with amp.ctx():
                    loss = loss_for_batch(xb, yb, arch, ctx) / len(archs)
                amp.backward(loss)
                batch_loss += float(loss.detach())
            lrs.append(opt.param_groups[0]["lr"])
            amp.step(opt, params, float(cfg["grad_clip"]))
            sched.step()
            loss_sum, n = loss_sum + batch_loss, n + 1
        on_epoch_end(ep, loss_sum / max(1, n), float(np.mean(lrs)) if lrs else float("nan"))


def param_groups_of(model: nn.Module, params: list[nn.Parameter], wd: float) -> list[dict[str, Any]]:
    """``param_groups`` restricted to ``params`` (identity-based)."""
    keep = {id(p) for p in params}
    groups = param_groups(model, wd)
    return [{**g, "params": [p for p in g["params"] if id(p) in keep]} for g in groups]


def _teacher_logits_fn(teacher: nn.Module, space: SearchSpace, amp: _Amp):
    """Returns f(xb) -> teacher logits under no_grad (teacher in eval mode, max arch)."""
    def fn(xb):
        with torch.no_grad(), amp.ctx():
            return teacher(xb, space.max_arch())
    return fn



class _SandwichSampler:
    """Callable producing the sandwich archs of one batch for the stage's unlocked dims."""

    def __init__(self, space: SearchSpace, unlocked: frozenset, rng: random.Random, k_random: int):
        self.space, self.unlocked, self.rng, self.k_random = space, unlocked, rng, k_random

    def __call__(self) -> list[ArchConfig]:
        return sample_sandwich(self.space, self.unlocked, self.rng, self.k_random)


class _SupernetLoss:
    """Per-stage sandwich loss: CE for archs that need no teacher, KD otherwise. Teacher logits are computed ONCE
    per batch (``batch_context``) and reused by every arch of the sandwich."""

    def __init__(self, net: ElasticSupernet, teacher_fn: Callable | None, max_arch: ArchConfig,
                 apply_to_max: bool, alpha: float, temperature: float):
        self.net, self.teacher_fn, self.max_arch = net, teacher_fn, max_arch
        self.apply_to_max, self.alpha, self.temperature = apply_to_max, alpha, temperature

    def needs_teacher(self, arch: ArchConfig) -> bool:
        return self.teacher_fn is not None and (self.apply_to_max or arch != self.max_arch)

    def batch_context(self, xb: torch.Tensor, archs: list[ArchConfig]):
        if self.teacher_fn is not None and any(self.needs_teacher(a) for a in archs):
            return self.teacher_fn(xb)
        return None

    def __call__(self, xb, yb, arch, ctx):
        return kd_loss(self.net(xb, arch), ctx if self.needs_teacher(arch) else None, yb, self.alpha,
                       self.temperature)


class _EpochRecorder:
    """End-of-epoch hook of one supernet stage: validate, append to history, save ``supernet_best.pt`` on a new best."""

    def __init__(self, *, net, val_ds, eval_archs, device, val_bs, run, stage_idx, stage_name, state, history, best,
                 make_ck):
        self.net, self.val_ds, self.eval_archs, self.device, self.val_bs = net, val_ds, eval_archs, device, val_bs
        self.run, self.stage_idx, self.stage_name = run, stage_idx, stage_name
        self.state, self.history, self.best, self.make_ck = state, history, best, make_ck

    def __call__(self, ep: int, train_loss: float, lr: float) -> None:
        self.state["epoch"] += 1
        row = {"epoch": self.state["epoch"], "stage": self.stage_idx, "stage_name": self.stage_name, "lr": lr,
               "train_loss": train_loss,
               **validate_supernet(self.net, self.val_ds, self.eval_archs, self.device, self.val_bs)}
        self.history.append(row)
        if row["val_acc_mean"] > self.best["val_acc_mean"]:
            self.best.clear()
            self.best.update(row)
            save_checkpoint(self.run / "supernet_best.pt",
                            self.make_ck({}, epoch=row["epoch"], stage=self.stage_idx, val=row))


def train_supernet(cfg: dict[str, Any], resume: str | Path | None = None) -> dict[str, Any]:
    cfg = resolve_config(cfg)
    t0 = time.time()
    space, device = load_space(cfg), pick_device(cfg["device"], bool(cfg["device_strict"]))
    seed = int(cfg["seed"])
    seed_everything(seed)
    train_ds, val_ds, ident = load_data(cfg)
    n_cls = space.num_classes
    rs = None
    if resume:
        rs = load_checkpoint(resume, ("supernet",))
        if "resume" not in rs:
            raise ValueError(f"{resume} is not a resumable supernet_last.pt")
        _check_resume(rs, cfg, ident)
        run = Path(resume).parent
    else:
        run = _run_dir(cfg, "supernet")
    (run / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    net = ElasticSupernet(space).to(device)
    loader, amp = make_train_loader(train_ds, cfg), _Amp(cfg, device)
    aug_gen = torch.Generator().manual_seed(seed + 1)
    arch_rng = random.Random(seed + 3)
    eval_archs = fixed_eval_archs(space, int(cfg["val"]["n_random_archs"]), int(cfg["val"]["arch_seed"]))
    alpha, temp = float(cfg["kd"]["alpha"]), float(cfg["kd"]["temperature"])
    apply_to_max = bool(cfg["kd"]["apply_to_max"])
    k_rand, vbs = int(cfg["sandwich"]["k_random"]), int(cfg["val"]["batch_size"])
    max_arch = space.max_arch()

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"val_acc_mean": -1.0}
    state: dict[str, Any] = {"teacher": None, "epoch": 0, "reorder": None, "teacher_val": None,
                             "teacher_sha_start": None}
    start_stage = 0
    if rs is not None:
        net.load_state_dict(rs["model"])
        history, best = list(rs["history"]), dict(rs["best"])
        state.update(epoch=int(rs["epoch"]), reorder=rs.get("reorder"), teacher_val=rs.get("teacher_val"),
                     teacher_sha_start=rs.get("teacher_sha_start"))
        if "teacher_model" in rs:
            t = ElasticSupernet(space).to(device)
            t.load_state_dict(rs["teacher_model"])
            state["teacher"] = _make_teacher(t)
        r = rs["resume"]
        _set_py_state(arch_rng, r["arch_rng"])
        aug_gen.set_state(r["aug_gen"].to(torch.uint8))
        loader.generator.set_state(r["loader_gen"].to(torch.uint8))
        torch.set_rng_state(r["torch_rng"].to(torch.uint8))
        start_stage = int(rs["stage"]) + 1

    def make_ck(kind_extra: dict[str, Any], **kw) -> dict[str, Any]:
        return {"kind": "supernet", "model": net.state_dict(), "space": asdict(space), "config": cfg,
                "data_identity": ident, "torch_version": torch.__version__, **kind_extra, **kw}

    for si, st in enumerate(cfg["stages"]):
        if si < start_stage:
            continue
        unlocked = frozenset(st["elastic"])
        teacher = state["teacher"]
        t_fn = _teacher_logits_fn(teacher, space, amp) if teacher is not None else None

        loss_fn = _SupernetLoss(net, t_fn, max_arch, apply_to_max, alpha, temp)
        on_end = _EpochRecorder(net=net, val_ds=val_ds, eval_archs=eval_archs, device=device, val_bs=vbs, run=run,
                                stage_idx=si, stage_name=st["name"], state=state, history=history, best=best,
                                make_ck=make_ck)
        _train_epochs(model=net, loader=loader, params=list(net.parameters()), epochs=int(st["epochs"]),
                      lr=float(st["lr"]), warmup_epochs=float(st["warmup_epochs"]), cfg=cfg, amp=amp,
                      device=device, aug_gen=aug_gen,
                      archs_for_batch=_SandwichSampler(space, unlocked, arch_rng, k_rand),
                      loss_for_batch=loss_fn, batch_context=loss_fn.batch_context, on_epoch_end=on_end)
        if si == 0:
            if cfg["reorder"]["enabled"]:
                state["reorder"] = _reorder(net, train_ds, cfg, device, seed)
            else:
                state["reorder"] = {"enabled": False}
            # frozen copy of the trained (and reordered) max net = teacher for all later stages
            state["teacher"] = _make_teacher(net)
            state["teacher_sha_start"] = state_sha256(state["teacher"].state_dict())
            tm = score(state["teacher"], val_ds, max_arch, device, n_cls, vbs)
            state["teacher_val"] = {"accuracy": tm["accuracy"], "macro_f1": tm["macro_f1"]}
            save_checkpoint(run / "teacher.pt", make_ck({"role": "teacher"}, epoch=state["epoch"], stage=0)
                            | {"model": state["teacher"].state_dict()})
        last = make_ck({}, epoch=state["epoch"], stage=si, history=history, best=best, reorder=state["reorder"],
                       teacher_val=state["teacher_val"], teacher_sha_start=state["teacher_sha_start"],
                       resume={"arch_rng": _py_state(arch_rng), "aug_gen": aug_gen.get_state(),
                               "loader_gen": _loader_state(loader), "torch_rng": torch.get_rng_state()})
        if state["teacher"] is not None:
            last["teacher_model"] = state["teacher"].state_dict()
        save_checkpoint(run / "supernet_last.pt", last)

    _write_history(run, history)
    # final validation numbers (with subject-level bootstrap CIs) of the SELECTED checkpoint
    bnet = ElasticSupernet(space).to(device)
    bnet.load_state_dict(load_checkpoint(run / "supernet_best.pt", ("supernet",), str(device))["model"])
    preds = val_predictions(bnet, val_ds, eval_archs, device, vbs)
    teacher = state["teacher"]
    # val accuracy of requested archs inside the SELECTED supernet; select_val only, never test
    at_archs = {str(spec): float(classification_metrics(
        val_ds.y, predict(bnet, val_ds, parse_arch(str(spec), space), device, vbs), n_cls)["accuracy"])
        for spec in cfg["train"]["supernet_eval_archs"]}
    fin = history[-1]
    metrics = {"kind": "supernet", "supernet_val_acc_at_archs": at_archs,
               "final_epoch": {"epoch": fin["epoch"], "val_acc_max": fin["val_acc_max"],
                               "val_acc_min": fin["val_acc_min"], "val_acc_mean": fin["val_acc_mean"]},
               "run_dir": str(run), "device": str(device), "amp": amp.on,
               "env": env_info(device), "seed": seed, "wall_time_s": time.time() - t0, "epochs": len(history),
               "best": best, "final": history[-1],
               "best_val_ci": val_confidence_intervals(preds, val_ds, n_cls, int(cfg["val"]["bootstrap"]), seed),
               "supernet_params": count_parameters(net),
               "max_arch_params": space.count_parameters(max_arch),
               "min_arch_params": space.count_parameters(space.min_arch()),
               "n_train": len(train_ds), "n_val": len(val_ds), "test_split_used": False,
               "class_support": {"train": class_support(train_ds, n_cls), "val": class_support(val_ds, n_cls)},
               "data_identity": ident, "reorder": _reorder_summary(state["reorder"]),
               "teacher": None if teacher is None else {
                   "val": state["teacher_val"], "sha256_start": state["teacher_sha_start"],
                   "sha256_end": state_sha256(teacher.state_dict()), "training": teacher.training,
                   "requires_grad_any": any(p.requires_grad for p in teacher.parameters())},
               "kd": dict(cfg["kd"]), "selection": "best mean-subnet val accuracy (select_val split)",
               "split_usage": SPLIT_USAGE, "caveat": WINNERS_CURSE}
    (run / "metrics.json").write_text(dumps(metrics), encoding="utf-8")
    (run / "report.md").write_text(run_report_markdown(metrics), encoding="utf-8")
    return metrics


def _reorder_summary(info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not info or not info.get("enabled", True) or "channels" not in info:
        return info
    return {k: v for k, v in info.items() if k not in ("channels", "heads", "ffn")}


def _reorder(net: ElasticSupernet, train_ds: data.WindowDataset, cfg: dict[str, Any], device: torch.device,
             seed: int) -> dict[str, Any]:
    rc = cfg["reorder"]
    g = torch.Generator().manual_seed(seed + 4)
    n = min(int(rc["n_windows"]), len(train_ds))
    xb = torch.from_numpy(train_ds.X[torch.randperm(len(train_ds), generator=g)[:n].numpy()]).to(device)
    was = net.training
    net.eval()
    with torch.no_grad():
        before = net(xb, net.space.max_arch())
    perms = reorder_by_importance(net, xb if rc["use_activations"] else None)
    with torch.no_grad():
        after = net(xb, net.space.max_arch())
    net.train(was)
    diff = float((before - after).abs().max())
    if diff > 1e-3:
        raise RuntimeError(f"reordering changed the max net's output by {diff:g}; refusing to continue")
    def moved(p: list[int]) -> int:
        return sum(int(a != b) for a, b in zip(p, range(len(p))))

    return {"enabled": True, "max_abs_output_change": diff, "use_activations": bool(rc["use_activations"]),
            "channels_moved": moved(perms["channels"]), "heads_moved": [moved(p) for p in perms["heads"]],
            "ffn_moved": [moved(p) for p in perms["ffn"]], **perms}



# ---------------------------------------------------------------------------------------------------- seeds
def train_supernet_seeds(cfg: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    """One full run per seed (run ids ``<id>-seed<k>``) plus ``<id>-aggregate/aggregate.json`` with mean/std (sample
    std, ddof=1) of the final (selected-checkpoint) validation metrics across seeds."""
    cfg = resolve_config(cfg)
    base = cfg["run"]["id"] or f"supernet-{datetime.now():%Y%m%d-%H%M%S}"
    runs = []
    for s in seeds:
        c = copy.deepcopy(cfg)
        c["seed"], c["run"]["id"] = int(s), f"{base}-seed{s}"
        runs.append(train_supernet(c))
    keys = [k for k in runs[0]["best"] if k.startswith(("val_acc", "val_f1")) and not k.startswith("val_subj")]
    agg = {"seeds": [int(s) for s in seeds], "runs": [m["run_dir"] for m in runs], "n": len(runs),
           "metrics": {k: {"values": [m["best"][k] for m in runs],
                           "mean": float(np.mean([m["best"][k] for m in runs])),
                           "std": float(np.std([m["best"][k] for m in runs], ddof=1)) if len(runs) > 1 else None}
                       for k in keys},
           "best_epochs": [m["best"]["epoch"] for m in runs], "std_ddof": 1}
    out = Path(cfg["run"]["out_dir"]) / f"{base}-aggregate"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate.json").write_text(dumps(agg), encoding="utf-8")
    agg["dir"] = str(out)
    return agg


# ------------------------------------------------------------------------------------------------- standalone
def load_teacher(path: str | Path, space: SearchSpace, device: torch.device, ident: dict[str, Any]):
    """Teacher checkpoint (supernet_best/last/teacher.pt -> its max arch, or a standalone checkpoint) -> (fn, info).

    The teacher must have been trained on the same train split (hash and subjects), otherwise distilling from it
    would leak information from other subjects' labels."""
    ck = load_checkpoint(path)
    if ck.get("space") and SearchSpace(**ck["space"]) != space:
        raise ValueError("teacher checkpoint was built for a different search space")
    tid = ck.get("data_identity")
    if not tid or tid["npz_sha256"]["train"] != ident["npz_sha256"]["train"] \
            or tid["subjects"]["train"] != ident["subjects"]["train"]:
        raise provenance.DataMismatchError("teacher checkpoint was trained on different train data")
    if ck["kind"] == "supernet":
        m: nn.Module = ElasticSupernet(space)
        m.load_state_dict(ck["model"])
        m.to(device).eval()
        arch = space.max_arch()

        def fn(x):
            return m(x, arch)
    else:
        arch = ArchConfig.from_dict(ck["arch"])
        m = StaticSubnet(space, arch)
        m.load_state_dict(ck["model"])
        m.to(device).eval()

        def fn(x):
            return m(x)
    for p in m.parameters():
        p.requires_grad_(False)
    return fn, m, arch, {"path": str(path), "sha256": data.sha256_file(path),
                         "weights_sha256": state_sha256(ck["model"]), "kind": ck["kind"], "arch": arch.to_dict()}


def train_standalone(cfg: dict[str, Any], arch_spec: str, variant: str | None = None,
                     teacher: str | Path | None = None) -> dict[str, Any]:
    """Train one arch from scratch as a plain static net with the supernet's data/aug/optimiser settings.

    Variants (``standalone.variant``): ``ce_only`` (same epochs as the supernet's total epochs), ``with_kd`` (same KD
    loss as the supernet's later stages, from ``--teacher``) and ``compute_matched`` (epochs scaled so that the number
    of forward/backward passes equals the supernet's sandwich budget). The init is by default the corresponding slice of
    a freshly initialised supernet with the same seed (``standalone.init=supernet_slice``)."""
    cfg = resolve_config(cfg)
    if variant:
        cfg["standalone"]["variant"] = variant
    if teacher:
        cfg["standalone"]["teacher"] = str(teacher)
    variant = cfg["standalone"]["variant"]
    t0 = time.time()
    space, device = load_space(cfg), pick_device(cfg["device"], bool(cfg["device_strict"]))
    arch = parse_arch(arch_spec, space)
    seed, n_cls = int(cfg["seed"]), space.num_classes
    seed_everything(seed)
    train_ds, val_ds, ident = load_data(cfg)
    run = _run_dir(cfg, "standalone")
    (run / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    sa, st0 = cfg["standalone"], cfg["stages"][0]
    loader, amp = make_train_loader(train_ds, cfg), _Amp(cfg, device)
    epochs, passes = standalone_epochs(cfg, len(loader), space, arch)
    lr = float(sa["lr"] or st0["lr"])
    warm = float(st0["warmup_epochs"] if sa["warmup_epochs"] is None else sa["warmup_epochs"])
    if sa["init"] == "supernet_slice":
        model: StaticSubnet = extract_subnet(ElasticSupernet(space), arch).to(device)
    else:
        model = StaticSubnet(space, arch).to(device)
    model.train()
    flops_matched = None
    if "supernet_train_macs" in passes:
        # uncapped by design (formula unchanged): log ratio and both MAC totals; warn when small archs get >5x epochs
        flops_matched = {k: passes[k] for k in ("epoch_ratio", "supernet_epochs", "supernet_train_macs",
                                                "standalone_train_macs")}
        flops_matched["standalone_epochs"] = epochs
        flops_matched["ratio_warn_threshold"] = EPOCH_RATIO_WARN
        flops_matched["ratio_exceeds_threshold"] = passes["epoch_ratio"] > EPOCH_RATIO_WARN
        if flops_matched["ratio_exceeds_threshold"]:
            warnings.warn(f"FLOP-matched standalone gets {passes['epoch_ratio']:.1f}x the supernet's epochs "
                          f"(> {EPOCH_RATIO_WARN:g}x); the comparison is not epoch-matched", stacklevel=2)

    t_fn, t_info, t_val = None, None, None
    if variant == "with_kd":
        if not sa["teacher"]:
            raise ValueError("standalone.variant=with_kd needs a teacher checkpoint (--teacher PATH)")
        t_fn, _tm, t_arch, t_info = load_teacher(sa["teacher"], space, device, ident)
        tp = np.concatenate([t_fn(torch.from_numpy(val_ds.X[i:i + 512]).to(device)).argmax(-1).cpu().numpy()
                             for i in range(0, len(val_ds), 512)])
        t_val = classification_metrics(val_ds.y, tp, n_cls)
        t_val = {"accuracy": t_val["accuracy"], "macro_f1": t_val["macro_f1"]}
    alpha, temp = float(cfg["kd"]["alpha"]), float(cfg["kd"]["temperature"])
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"val_acc": -1.0}
    eval_bs = int(cfg["val"]["batch_size"])

    def on_end(ep, train_loss, lr_now):
        pred = predict(model, val_ds, None, device, eval_bs)
        m = classification_metrics(val_ds.y, pred, n_cls)
        row = {"epoch": ep + 1, "lr": lr_now, "train_loss": train_loss, "val_acc": m["accuracy"],
               "val_f1": m["macro_f1"], "val_subj_acc": per_subject_accuracy(val_ds.y, pred, val_ds.subject)}
        if t_val:
            row["teacher_val_acc"] = t_val["accuracy"]
        history.append(row)
        if row["val_acc"] > best["val_acc"]:
            best.clear()
            best.update(row)
            save_checkpoint(run / "standalone_best.pt",
                            {"kind": "standalone", "model": model.state_dict(), "space": asdict(space),
                             "arch": arch.to_dict(), "config": cfg, "epoch": row["epoch"], "val": row,
                             "variant": variant, "data_identity": ident, "teacher": t_info,
                             "torch_version": torch.__version__})

    def batch_ctx(xb, _archs):
        return t_fn(xb) if t_fn is not None else None

    _train_epochs(model=model, loader=loader, params=list(model.parameters()), epochs=epochs, lr=lr,
                  warmup_epochs=warm, cfg=cfg, amp=amp, device=device,
                  aug_gen=torch.Generator().manual_seed(seed + 1), archs_for_batch=lambda: [arch],
                  loss_for_batch=lambda xb, yb, _a, ctx: kd_loss(model(xb), ctx, yb, alpha, temp),
                  batch_context=batch_ctx, on_epoch_end=on_end)
    _write_history(run, history)
    bm = StaticSubnet(space, arch).to(device)
    bm.load_state_dict(load_checkpoint(run / "standalone_best.pt", ("standalone",), str(device))["model"])
    bpred = predict(bm, val_ds, None, device, eval_bs)
    ci = {}
    if int(cfg["val"]["bootstrap"]) > 0 and val_ds.subject is not None:
        ci = bootstrap_subject_ci(val_ds.y, bpred, val_ds.subject, n_cls, int(cfg["val"]["bootstrap"]), seed)
    metrics = {"kind": "standalone", "variant": variant, "run_dir": str(run), "arch": arch.to_dict(),
               "arch_spec": arch_spec, "device": str(device), "env": env_info(device), "seed": seed,
               "wall_time_s": time.time() - t0, "epochs": epochs, "passes": passes, "best": best,
               "final": history[-1], "flops_matched": flops_matched,
               "final_epoch": {"epoch": history[-1]["epoch"], "val_acc": history[-1]["val_acc"],
                               "val_f1": history[-1]["val_f1"]}, "best_val_ci": ci, "params": count_parameters(model),
               "init": sa["init"], "teacher": t_info, "teacher_val": t_val, "test_split_used": False,
               "class_support": {"train": class_support(train_ds, n_cls), "val": class_support(val_ds, n_cls)},
               "data_identity": ident, "selection": "best val accuracy (select_val split)",
               "split_usage": SPLIT_USAGE, "caveat": WINNERS_CURSE}
    (run / "metrics.json").write_text(dumps(metrics), encoding="utf-8")
    (run / "report.md").write_text(run_report_markdown(metrics), encoding="utf-8")
    return metrics



# --------------------------------------------------------------------------------------------------- evaluate
def evaluate_checkpoint(checkpoint: str | Path, arch_specs: list[str], cfg: dict[str, Any],
                        force: bool = False, ledger: str | Path | None = None,
                        max_archs: int | None = None) -> dict[str, Any]:
    """Score the TEST windows of a checkpoint, at most once.

    Order of the checks (nothing is written before all of them pass, except the ledger entry which precedes scoring):
    checkpoint kind -> data identity equals the one stored in the checkpoint (hashes, subjects, normaliser; test
    subjects disjoint from train) -> arch count cap -> ``test_results.json`` exists? -> ledger (hash chain, checkpoint
    file hash and weights hash not scored before) -> ledger ``start`` entry -> scoring -> ledger ``done`` entry.
    ``force`` overrides the last two refusals and is itself logged.
    """
    cfg = resolve_config(cfg)
    ck_path = Path(checkpoint)
    run = ck_path.parent
    ck = load_checkpoint(ck_path)
    space = SearchSpace(**ck["space"])
    data_dir = Path(cfg["data"]["dir"])
    provenance.check_identity(ck.get("data_identity"), provenance.full_identity(data_dir))

    specs = ["checkpoint"] if ck["kind"] == "standalone" else (list(arch_specs) or ["min", "max"])
    archs: dict[str, str] = {}
    if ck["kind"] == "supernet":
        for spec in specs:
            archs.setdefault(json.dumps(parse_arch(spec, space).to_dict(), sort_keys=True), spec)
    cap = int(max_archs if max_archs is not None else cfg["test"]["max_archs"])
    n_archs = len(archs) if archs else 1
    if n_archs > cap:
        raise provenance.LedgerError(f"{n_archs} distinct archs requested, the cap per evaluate call is {cap} "
                                     "(test.max_archs / --max-archs); choose the archs on val, not on test")
    specs = list(archs.values()) if archs else specs

    out_json = run / "test_results.json"
    if out_json.exists() and not force:
        raise FileExistsError(f"{out_json} exists: the test split was already scored for this run. "
                              "Re-running means peeking at test data; pass --force to override.")
    ledger_path = Path(ledger if ledger is not None else cfg["test"]["ledger"])
    provenance.check_ledger_placement(ledger_path, run)
    ck_sha, w_sha = data.sha256_file(ck_path), state_sha256(ck["model"])
    prior = provenance.find_prior_scoring(provenance.read_ledger(ledger_path), ck_sha, w_sha)
    if prior and not force:
        raise provenance.LedgerError(
            f"this checkpoint (sha256 {ck_sha[:12]}, weights {w_sha[:12]}) was already scored on test at "
            f"{prior['ts']} (ledger {ledger_path}); scoring it again is peeking. Pass --force to override (logged).")
    entry = provenance.append_ledger(ledger_path, {
        "event": "start", "checkpoint": str(ck_path), "checkpoint_sha256": ck_sha, "weights_sha256": w_sha,
        "test_npz_sha256": ck["data_identity"]["npz_sha256"]["test"], "archs": specs, "n_archs": n_archs,
        "max_archs": cap, "force": bool(force), "overrides_prior": None if prior is None else prior["ts"]})

    test = data.load_npz(data_dir / "windows_test.npz")
    bs = int(cfg["val"]["batch_size"])
    results = []
    if ck["kind"] == "supernet":
        net = ElasticSupernet(space).to(pick_device(cfg["device"], bool(cfg["device_strict"])))
        net.load_state_dict(ck["model"])
        device = next(net.parameters()).device
        for spec in specs:
            arch = parse_arch(spec, space)
            m = score(net, test, arch, device, space.num_classes, bs)
            results.append({"arch_spec": spec, "arch": arch.to_dict(), "params": space.count_parameters(arch), **m})
    else:
        device = pick_device(cfg["device"], bool(cfg["device_strict"]))
        arch = ArchConfig.from_dict(ck["arch"])
        model = StaticSubnet(space, arch).to(device)
        model.load_state_dict(ck["model"])
        m = score(model, test, None, device, space.num_classes, bs)
        results.append({"arch_spec": "checkpoint", "arch": arch.to_dict(), "params": count_parameters(model), **m})
    report = {"checkpoint": str(ck_path), "checkpoint_sha256": ck_sha, "kind": ck["kind"],
              "checkpoint_epoch": ck.get("epoch"), "class_names": test.class_names, "n_test": len(test),
              "results": results, "force": bool(force), "ledger": str(ledger_path), "ledger_start_ts": entry["ts"],
              "data_identity": ck["data_identity"]}
    out_json.write_text(dumps(report), encoding="utf-8")
    (run / "test_results.md").write_text(results_markdown(report), encoding="utf-8")
    provenance.append_ledger(ledger_path, {"event": "done", "checkpoint_sha256": ck_sha, "n_scored": len(results)})
    return report
