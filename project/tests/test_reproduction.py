"""Phase 0.5 gate: MobileNetV3 seed 42 must reproduce clean accuracy 80.87/93.89
(+/-0.3) and JPEG q=5 accuracy 69.27/46.22 (+/-1.0) -- Context/CLAUDE.md sec 3.

This test requires a GPU, the attached CIFAR-10 + CIFAR-10-C Kaggle datasets, and a
full training run (~tens of minutes) -- it is SKIPPED automatically when those aren't
available (e.g. this repo checked out locally without Kaggle inputs). Run it on Kaggle
via notebooks/kaggle_phase0_audit.ipynb, which calls the same code path.

Do not proceed past Phase 0 until this passes -- see PROGRESS.md.
"""
import os

import pytest
import torch

from src.config import ExperimentConfig, PathConfig, TrainConfig
from src.data.datasets import load_cifar10, make_dataloader, normalize_batch
from src.data.corruptions import jpeg
from src.eval.accuracy import evaluate_clean, evaluate_under_corruption
from src.models.builder import build_model
from src.train.trainer import train
from src.utils.seeding import seed_everything

CIFAR10_ROOT = os.environ.get("CIFAR10_ROOT", "/kaggle/input/datasets/ibrahimalobaid/the-cifar-10-dataset")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.path.isdir(CIFAR10_ROOT)),
    reason="Phase 0.5 reproduction gate requires a GPU and the attached CIFAR-10 dataset; "
           "run on Kaggle via notebooks/kaggle_phase0_audit.ipynb",
)

TARGETS = {
    "clean_scratch": (80.87, 0.3),
    "clean_pretrained": (93.89, 0.3),
    "jpeg5_scratch": (69.27, 1.0),
    "jpeg5_pretrained": (46.22, 1.0),
}


def _run_regime(arch, regime, seed):
    cfg = ExperimentConfig(
        exp_id="phase0_repro", arch=arch, regime=regime, seed=seed,
        train=TrainConfig(), paths=PathConfig(checkpoint_dir="/kaggle/working/ckpt"),
    )
    device = torch.device("cuda")
    seed_everything(seed)
    data = load_cifar10(CIFAR10_ROOT, cfg.train.resolution, cfg.data.val_split, cfg.data.val_split_seed)
    train_loader = make_dataloader(data["train"], cfg.train.batch_size, True, cfg.train.num_workers, seed, drop_last=True)
    val_loader = make_dataloader(data["val"], cfg.train.batch_size, False, cfg.train.num_workers, seed)
    test_loader = make_dataloader(data["test"], cfg.train.batch_size, False, cfg.train.num_workers, seed)
    raw_test_loader = make_dataloader(data["test_raw"], cfg.train.batch_size, False, cfg.train.num_workers, seed)

    model = build_model(arch, pretrained=(regime == "pretrained"))
    result = train(model, train_loader, val_loader, cfg, resume=True, device=device)

    clean = evaluate_clean(result.model, test_loader, device)
    jpeg_acc = evaluate_under_corruption(
        result.model, raw_test_loader, lambda x: jpeg(x, quality=5), device
    )
    return clean["top1_acc"] * 100, jpeg_acc * 100


def test_mobilenetv3_reproduction_gate():
    clean_s, jpeg_s = _run_regime("mobilenetv3", "scratch", 42)
    clean_p, jpeg_p = _run_regime("mobilenetv3", "pretrained", 42)

    measured = {
        "clean_scratch": clean_s, "clean_pretrained": clean_p,
        "jpeg5_scratch": jpeg_s, "jpeg5_pretrained": jpeg_p,
    }
    failures = []
    for key, (target, tol) in TARGETS.items():
        if abs(measured[key] - target) > tol:
            failures.append(f"{key}: measured {measured[key]:.2f}, target {target} +/-{tol}")
    assert not failures, "Reproduction gate FAILED:\n" + "\n".join(failures)
