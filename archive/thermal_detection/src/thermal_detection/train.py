"""Fine-tune the COCO-pretrained SSDLite on the thermal person data (single GPU, AMP, seeded).

Do not run this inside CI: it needs torch, torchvision and the dataset (``THERMAL_DATA_DIR``).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from ort_common.stats import set_seed
from thermal_detection.augment import augment
from thermal_detection.data import list_split, load_image, resolve_data_dir


def lr_at(step: int, steps_per_epoch: int, cfg: dict, total_epochs: int) -> float:
    """Linear warmup then cosine decay to 10% of the base LR (per step)."""
    warm = cfg["warmup_epochs"] * steps_per_epoch
    total = total_epochs * steps_per_epoch
    if step < warm:
        return cfg["lr"] * (0.01 + 0.99 * step / max(warm, 1))
    t = (step - warm) / max(total - warm, 1)
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def make_dataset(samples, size: int, aug_cfg: dict | None, seed: int):
    import torch

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(samples)

        def __getitem__(self, i):
            s = samples[i]
            img = load_image(s.image, size)
            boxes = s.boxes[s.classes == 0]
            if aug_cfg:
                rng = np.random.default_rng([seed, i, int(time.time_ns() % 1_000_000)])
                img, boxes = augment(img, boxes, rng, aug_cfg)
            x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
            b = torch.from_numpy(boxes.astype(np.float32) * size).reshape(-1, 4)
            return x, {"boxes": b, "labels": torch.ones(len(b), dtype=torch.int64)}

    return _DS()


def train(cfg: dict) -> dict:
    import torch

    from thermal_detection.evaluate import evaluate_runner
    from thermal_detection.models import build_ssdlite, make_export_wrapper, torch_forward

    set_seed(cfg["seed"])
    tc, size = cfg["train"], cfg["model"]["input_size"]
    root = resolve_data_dir(cfg.get("data_dir"), cfg.get("subset"))
    train_s, val_s = list_split(root, "train"), list_split(root, "valid", limit=tc.get("val_images"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = bool(tc["amp"]) and device == "cuda"

    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = torch.utils.data.DataLoader(
        make_dataset(train_s, size, tc, cfg["seed"]),
        batch_size=tc["batch_size"], shuffle=True, num_workers=tc["num_workers"], generator=gen,
        collate_fn=lambda b: tuple(zip(*b, strict=True)), drop_last=True,
    )
    model = build_ssdlite(cfg["model"]["num_classes"], pretrained=True).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler(device, enabled=amp)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    best, step, history = -1.0, 0, []
    for epoch in range(tc["epochs"]):
        model.train()
        t0, losses = time.time(), []
        for imgs, targets in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, len(loader), tc, tc["epochs"])
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type=device, enabled=amp):
                loss = sum(model(imgs, targets).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
            step += 1
        model.eval()
        wrapper = make_export_wrapper(model.to("cpu"), size)
        ap = evaluate_runner(lambda x: torch_forward(wrapper, x), val_s, size, **_eval_kwargs(cfg))
        model.to(device)
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "val_AP50": ap["AP50"],
               "val_AP50_95": ap["AP50_95"], "seconds": time.time() - t0}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if ap["AP50"] > best:
            best = ap["AP50"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_AP50": best, "input_size": size},
                       out_dir / "best.pt")
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"best_val_AP50": best, "checkpoint": str(out_dir / "best.pt"), "history": history}


def _eval_kwargs(cfg: dict) -> dict:
    e = cfg["evaluate"]
    return {"conf_thr": e["conf_thr"], "iou_thr": e["iou_thr"], "max_det": e["max_det"]}
