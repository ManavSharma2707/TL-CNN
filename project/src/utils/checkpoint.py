"""Per-epoch checkpoint/resume, Kaggle-session-aware. See ARCHITECTURE.md sec "train/trainer.py"."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch


def ckpt_path(checkpoint_dir: str, run_name: str) -> str:
    os.makedirs(checkpoint_dir, exist_ok=True)
    return os.path.join(checkpoint_dir, f"{run_name}.pt")


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_val_acc: float,
    metrics_history: dict,
    config: dict,
    best_model_state: Optional[dict] = None,
) -> None:
    """Saves EVERYTHING needed to resume bit-for-bit, including RNG state.
    Writes to a temp file then renames, so a kill mid-write cannot corrupt the
    previous good checkpoint (atomic on POSIX and on Windows NTFS via os.replace).

    `best_model_state` is the state_dict from the epoch with the highest val_acc SO
    FAR, distinct from `model`'s current (end-of-this-epoch) weights. Without this,
    a run killed and resumed loses track of which on-disk weights were actually the
    best-val-accuracy epoch -- the recipe's checkpoint contract (Context/CLAUDE.md
    sec 4: "checkpoint: best validation accuracy") would silently degrade to
    "whichever epoch happened to be last on disk". Pass None only when the current
    epoch's `model` state IS the new best (the caller can then omit it and this
    function reuses `model.state_dict()`), to avoid a redundant CPU copy."""
    payload = {
        "model": model.state_dict(),
        "best_model": best_model_state if best_model_state is not None else model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "metrics_history": metrics_history,
        "config": config,
    }
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str, map_location=None) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location=map_location, weights_only=False)


def restore_rng_state(rng_state: dict) -> None:
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])
    if rng_state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["cuda"])


def find_latest_checkpoint(checkpoint_dir: str, run_name: str) -> Optional[str]:
    p = ckpt_path(checkpoint_dir, run_name)
    return p if os.path.exists(p) else None
