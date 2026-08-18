"""Single train loop, checkpoint/resume every epoch (incl. RNG state), AMP, one-cycle.
Safe to kill and restart at any point -- Kaggle sessions die at 9h (Context/CLAUDE.md).

Does NOT change the frozen CIFAR-10 recipe (AdamW wd=1e-4, OneCycleLR peak_lr=1e-3,
pct_start=0.3) -- new experiments select a different `TrainConfig`, they never mutate
this function's defaults.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn as nn

from src.config import ExperimentConfig
from src.utils.checkpoint import (
    ckpt_path, load_checkpoint, restore_rng_state, save_checkpoint,
)


@dataclass
class TrainResult:
    model: nn.Module
    best_val_acc: float
    history: dict


def _run_epoch_train(model, loader, optimizer, scheduler, scaler, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def _run_epoch_eval(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            out = model(x)
            loss = criterion(out, y)
        running_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    cfg: ExperimentConfig,
    run_name: str | None = None,
    resume: bool = True,
    device: torch.device | None = None,
) -> TrainResult:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = run_name or cfg.run_name
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.peak_lr, weight_decay=cfg.train.weight_decay
    )
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.train.peak_lr, epochs=cfg.train.epochs,
        steps_per_epoch=steps_per_epoch, pct_start=cfg.train.warmup_frac,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    history = defaultdict(list)
    start_epoch = 0
    best_val_acc = 0.0
    best_state = None

    path = ckpt_path(cfg.paths.checkpoint_dir, run_name)
    if resume:
        ckpt = load_checkpoint(path, map_location=device)
        if ckpt is not None:
            saved_epochs = ckpt.get("config", {}).get("train", {}).get("epochs")
            saved_steps_per_epoch = ckpt.get("config", {}).get("_steps_per_epoch")
            if saved_epochs is not None and saved_epochs != cfg.train.epochs:
                raise ValueError(
                    f"[{run_name}] checkpoint was saved with train.epochs={saved_epochs}, "
                    f"but this call uses train.epochs={cfg.train.epochs}. The OneCycleLR "
                    "schedule's total step count is baked in at construction time, so "
                    "resuming with a different epoch count desyncs the scheduler state and "
                    "fails deep inside torch with a confusing error. If you deliberately "
                    "want to change the epoch budget, start a new run_name instead of "
                    "resuming this one."
                )
            if saved_steps_per_epoch is not None and saved_steps_per_epoch != steps_per_epoch:
                raise ValueError(
                    f"[{run_name}] checkpoint was saved with steps_per_epoch="
                    f"{saved_steps_per_epoch}, but this call's train_loader has "
                    f"{steps_per_epoch} steps/epoch (e.g. batch_size or dataset size "
                    "changed). Resuming would desync the OneCycleLR schedule -- start a "
                    "new run_name instead."
                )
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt.get("scheduler") is not None:
                scheduler.load_state_dict(ckpt["scheduler"])
            if ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            restore_rng_state(ckpt["rng_state"])
            start_epoch = ckpt["epoch"] + 1
            best_val_acc = ckpt["best_val_acc"]
            history = defaultdict(list, ckpt["metrics_history"])
            # Recover the actual best-val-accuracy weights, not just the last epoch's
            # -- these are stored separately in the payload precisely so a kill+resume
            # can't silently swap in a worse epoch's weights. See utils/checkpoint.py.
            best_state = ckpt.get("best_model", ckpt["model"])
            print(f"[{run_name}] resumed from epoch {start_epoch}/{cfg.train.epochs}")

    for epoch in range(start_epoch, cfg.train.epochs):
        t0 = time.time()
        train_loss, train_acc = _run_epoch_train(
            model, train_loader, optimizer, scheduler, scaler, criterion, device
        )
        val_loss, val_acc = _run_epoch_eval(model, val_loader, criterion, device)

        history["epoch"].append(epoch)
        history["lr"].append(scheduler.get_last_lr()[0])
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        print(
            f"[{run_name}] epoch {epoch + 1}/{cfg.train.epochs} "
            f"({time.time() - t0:.1f}s) | train_loss {train_loss:.4f} acc {train_acc:.4f} "
            f"| val_loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        cfg_dict = cfg.to_dict()
        cfg_dict["_steps_per_epoch"] = steps_per_epoch
        save_checkpoint(
            path, model, optimizer, scheduler, scaler, epoch, best_val_acc,
            dict(history), cfg_dict, best_model_state=best_state,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model=model, best_val_acc=best_val_acc, history=dict(history))
