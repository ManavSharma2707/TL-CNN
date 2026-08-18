"""Shared boilerplate for experiment scripts: loader construction, trained-model
loading from checkpoint, CSV writers with environment headers. Not a public API --
imported by e1..e9, never imported by src/.
"""
from __future__ import annotations

import csv
import logging
import os
import platform

import torch

from src.config import ExperimentConfig
from src.data.datasets import load_cifar10, make_dataloader
from src.models.builder import build_model
from src.train.trainer import train
from src.utils.checkpoint import ckpt_path, load_checkpoint
from src.utils.seeding import seed_everything

log = logging.getLogger(__name__)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def env_header() -> list[str]:
    lines = [f"# generated_by=TL-CNN refactor", f"# torch={torch.__version__}"]
    try:
        import torchvision
        lines.append(f"# torchvision={torchvision.__version__}")
    except Exception:
        pass
    lines.append(f"# cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        lines.append(f"# gpu={torch.cuda.get_device_name(0)}")
        lines.append(f"# cuda_version={torch.version.cuda}")
    lines.append(f"# python={platform.python_version()}")
    return lines


def write_csv(path: str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    """Writes rows as CSV with an environment header (commented lines). If rows have
    heterogeneous keys (common for stats-battery output where some comparisons skip
    fields), the column set is the ordered union across all rows and missing values
    are left blank -- never silently dropped via DictWriter's default extrasaction."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fieldnames is None:
        seen = []
        seen_set = set()
        for row in rows:
            for k in row.keys():
                if k not in seen_set:
                    seen.append(k)
                    seen_set.add(k)
        fieldnames = seen
    with open(path, "w", newline="") as f:
        for line in env_header():
            f.write(line + "\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="", extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    log.info(f"Wrote {path} ({len(rows)} rows)")


def upsert_csv_rows(path: str, new_rows: list[dict], key_fields: list[str],
                     fieldnames: list[str] | None = None) -> None:
    """Merges `new_rows` into whatever's already at `path`, keyed on `key_fields`
    (e.g. arch/regime/seed), then rewrites the whole file via `write_csv`.

    Needed because `write_csv` always overwrites (correct for experiments that
    compute their full result set in one process and write once), but e0_baseline
    is called once PER (arch,regime) combo across 6 separate notebook cells/
    processes -- a plain overwrite would leave only the last cell's single row on
    disk. Re-running a combo (e.g. after a resume) updates that combo's row in place
    rather than duplicating it."""
    existing: dict[tuple, dict] = {}
    if os.path.exists(path):
        with open(path, "r", newline="") as f:
            lines = [ln for ln in f if not ln.startswith("#")]
        if lines:
            reader = csv.DictReader(lines)
            for row in reader:
                key = tuple(row.get(k, "") for k in key_fields)
                existing[key] = row

    for row in new_rows:
        key = tuple(str(row.get(k, "")) for k in key_fields)
        existing[key] = row

    merged_rows = list(existing.values())
    write_csv(path, merged_rows, fieldnames=fieldnames)


def cifar10_loaders(cfg: ExperimentConfig, seed: int):
    data = load_cifar10(cfg.paths.cifar10_root, cfg.train.resolution, cfg.data.val_split, cfg.data.val_split_seed)
    train_loader = make_dataloader(data["train"], cfg.train.batch_size, True, cfg.train.num_workers, seed, drop_last=True)
    val_loader = make_dataloader(data["val"], cfg.train.batch_size, False, cfg.train.num_workers, seed)
    test_loader = make_dataloader(data["test"], cfg.train.batch_size, False, cfg.train.num_workers, seed)
    raw_test_loader = make_dataloader(data["test_raw"], cfg.train.batch_size, False, cfg.train.num_workers, seed)
    return data, train_loader, val_loader, test_loader, raw_test_loader


def get_or_train_model(cfg: ExperimentConfig, arch: str, regime: str, seed: int,
                        train_loader, val_loader, resume: bool = True, device=None):
    """Loads the model from a checkpoint if `base_{arch}_{regime}_{seed}` already
    exists (produced by phase-0 training); otherwise trains it fresh under this
    experiment's own run_name. This lets E2/E5/... reuse the base-trained weights
    without retraining, per the additive-experiment discipline in ARCHITECTURE.md."""
    device = device or get_device()
    base_run_name = f"base_{arch}_{regime}_{seed}"
    base_path = ckpt_path(cfg.paths.checkpoint_dir, base_run_name)
    model = build_model(arch, pretrained=(regime == "pretrained"), num_classes=cfg.num_classes)

    ckpt = load_checkpoint(base_path, map_location=device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        model = model.to(device).eval()
        log.info(f"Loaded pre-trained base checkpoint for {base_run_name}")
        return model

    log.info(f"No base checkpoint for {base_run_name}; training fresh under this experiment's config")
    seed_everything(seed)
    result = train(model, train_loader, val_loader, cfg, run_name=f"{cfg.exp_id}_{arch}_{regime}_{seed}",
                    resume=resume, device=device)
    return result.model.to(device).eval()
