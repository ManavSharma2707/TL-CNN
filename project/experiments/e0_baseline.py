"""Phase 0 baseline: trains the original 6 (arch x regime) CIFAR-10 models under the
frozen recipe. Every other experiment's `get_or_train_model` looks for THESE
checkpoints first (run_name `base_{arch}_{regime}_{seed}`) before training its own.
This is what notebooks/kaggle_phase0_audit.ipynb calls, and what
tests/test_reproduction.py's gate exercises.
"""
from __future__ import annotations

import logging

from src.config import ARCHS, REGIMES, ExperimentConfig
from src.data.corruptions import jpeg
from src.eval.accuracy import evaluate_clean, evaluate_under_corruption
from src.models.builder import build_model
from src.train.trainer import train
from src.utils.registry import mark_complete, register_experiment
from src.utils.seeding import seed_everything

from experiments._common import cifar10_loaders, get_device, upsert_csv_rows

log = logging.getLogger(__name__)


@register_experiment("e0")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    """By default trains/evaluates exactly the one (cfg.arch, cfg.regime) combo the
    CLI was called with -- this is what makes it safe for
    kaggle_phase0_audit.ipynb to call this once per combo (6 cells, 6 combos) without
    each cell silently re-evaluating all 6 models' full-test-set clean+JPEG accuracy
    again (training is a checkpoint no-op on repeat, but evaluation is NOT cached, so
    sweeping by default here was a real ~6x redundant-eval bug). Pass
    `--sweep_all true` to opt into training/evaluating the full 3x2 grid in one call."""
    device = get_device()
    sweep_all = str(kwargs.get("sweep_all", "")).lower() in ("1", "true", "yes")
    archs = ARCHS if sweep_all else [cfg.arch]
    regimes = REGIMES if sweep_all else [cfg.regime]
    seeds = [cfg.seed]

    rows = []
    for arch in archs:
        for regime in regimes:
            for seed in seeds:
                run_name = f"base_{arch}_{regime}_{seed}"
                log.info(f"=== {run_name} ===")
                seed_everything(seed)
                data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(cfg, seed)

                model = build_model(arch, pretrained=(regime == "pretrained"), num_classes=10)
                result = train(model, train_loader, val_loader, cfg, run_name=run_name, resume=resume, device=device)

                clean = evaluate_clean(result.model, test_loader, device)
                jpeg5 = evaluate_under_corruption(
                    result.model, raw_test_loader, lambda x: jpeg(x, quality=5), device
                )

                rows.append({
                    "arch": arch, "regime": regime, "seed": seed,
                    "clean_top1": clean["top1_acc"] * 100,
                    "clean_top5": clean["top5_acc"] * 100,
                    "jpeg_q5_acc": jpeg5 * 100,
                    "best_val_acc": result.best_val_acc * 100,
                })
                mark_complete(cfg.paths.results_dir, "e0", arch, regime, seed)

    upsert_csv_rows(
        f"{cfg.paths.results_dir}/e0_baseline.csv", rows,
        key_fields=["arch", "regime", "seed"],
        fieldnames=["arch", "regime", "seed", "clean_top1", "clean_top5", "jpeg_q5_acc", "best_val_acc"],
    )
    return rows
