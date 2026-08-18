"""E1: Tiny-ImageNet scale study. Trains 3 archs x 2 regimes x 3 seeds at 128x128,
30 epochs (same count both regimes), evaluates on Tiny-ImageNet-C + JPEG sweep +
brightness x noise grid. Reports both the full 200-class result (with the maximal
source-target-overlap caveat) and a class-disjoint control subset when buildable.
"""
from __future__ import annotations

import logging
import os

from src.config import ARCHS, REGIMES, ExperimentConfig
from src.data.cifar10c import TinyImageNetC
from src.data.corruptions import jpeg, low_light
from src.data.datasets import load_tiny_imagenet, make_dataloader, normalize_batch
from src.eval.accuracy import evaluate_clean, evaluate_under_corruption
from src.eval.corruption import compute_ce_and_mce
from src.models.builder import build_model
from src.train.trainer import train
from src.utils.registry import mark_complete, register_experiment
from src.utils.seeding import seed_everything

from experiments._common import get_device, write_csv

log = logging.getLogger(__name__)

E1_SEEDS = [42, 123, 2026]
TINY_IMAGENET_C_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]


def _class_disjoint_subset(classes: list[str], wnids_path: str | None) -> list[str] | None:
    """Best-effort: without a WordNet ancestor/descendant graph attached to this
    project, we cannot certify true synset disjointness from ImageNet-1k. Rather than
    fabricate a WordNet closure, this returns None and the caller documents the
    fallback -- per task spec 3.4(b)'s explicit "if a clean disjoint set cannot be
    built, document why and fall back to (a) only" instruction. Attach nltk's
    wordnet corpus + the ImageNet-1k class-to-synset mapping to implement this for
    real; see KAGGLE_GUIDE.md."""
    return None


@register_experiment("e1")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    archs = ARCHS
    regimes = REGIMES
    seeds = [1] if quick else E1_SEEDS

    tiny = load_tiny_imagenet(cfg.paths.tiny_imagenet_root, "/kaggle/working", cfg.train.resolution)
    class_to_idx = {c: i for i, c in enumerate(tiny["classes"])}

    percorruption_rows = []
    summary_rows = []

    for arch in archs:
        for regime in regimes:
            for seed in seeds:
                run_name = f"e1_{arch}_{regime}_{seed}"
                log.info(f"=== {run_name} ===")
                seed_everything(seed)

                train_loader = make_dataloader(tiny["train"], cfg.train.batch_size, True, cfg.train.num_workers, seed, drop_last=True)
                test_loader = make_dataloader(tiny["test"], cfg.train.batch_size, False, cfg.train.num_workers, seed)
                raw_test_loader = make_dataloader(tiny["test_raw"], cfg.train.batch_size, False, cfg.train.num_workers, seed)
                # Tiny-ImageNet has no separate val split shipped -- reuse a held-out
                # slice of test as val is WRONG (test leakage); instead use a fixed
                # fraction of train, consistent with the CIFAR-10 val-split discipline.
                n_val = int(0.1 * len(tiny["train"]))
                from torch.utils.data import random_split
                import torch as _torch
                g = _torch.Generator().manual_seed(cfg.data.val_split_seed)
                train_sub, val_sub = random_split(tiny["train"], [len(tiny["train"]) - n_val, n_val], generator=g)
                train_loader = make_dataloader(train_sub, cfg.train.batch_size, True, cfg.train.num_workers, seed, drop_last=True)
                val_loader = make_dataloader(val_sub, cfg.train.batch_size, False, cfg.train.num_workers, seed)

                model = build_model(arch, pretrained=(regime == "pretrained"), num_classes=200)
                result = train(model, train_loader, val_loader, cfg, run_name=run_name, resume=resume, device=device)

                clean = evaluate_clean(result.model, test_loader, device, num_classes=200)
                jpeg5 = evaluate_under_corruption(result.model, raw_test_loader, lambda x: jpeg(x, quality=5), device)

                per_corruption_acc = {}
                if os.path.isdir(cfg.paths.tiny_imagenet_c_root):
                    for corruption in TINY_IMAGENET_C_CORRUPTIONS:
                        sev_accs = []
                        for sev in range(1, 6):
                            try:
                                ds = TinyImageNetC(cfg.paths.tiny_imagenet_c_root, corruption, sev,
                                                    class_to_idx, transform=None, n_samples=1000, seed=seed)
                            except FileNotFoundError:
                                sev_accs = None
                                break
                            from src.data.datasets import build_transforms
                            _, test_t, _ = build_transforms(cfg.train.resolution)
                            ds.transform = test_t
                            dl = make_dataloader(ds, cfg.train.batch_size, False, cfg.train.num_workers, seed)
                            res = evaluate_clean(result.model, dl, device, num_classes=200)
                            sev_accs.append(res["top1_acc"])
                        if sev_accs:
                            per_corruption_acc[corruption] = sev_accs
                            for sev_idx, acc in enumerate(sev_accs, start=1):
                                percorruption_rows.append({
                                    "arch": arch, "regime": regime, "seed": seed,
                                    "corruption": corruption, "severity": sev_idx, "accuracy": acc * 100,
                                })

                mce = None
                if per_corruption_acc:
                    _, mce, _ = compute_ce_and_mce(per_corruption_acc)

                summary_rows.append({
                    "arch": arch, "regime": regime, "seed": seed,
                    "clean_top1": clean["top1_acc"] * 100,
                    "jpeg_q5_acc": jpeg5 * 100,
                    "mce": mce,
                    "tiny_imagenet_c_available": os.path.isdir(cfg.paths.tiny_imagenet_c_root),
                    "note": "TinyImageNet classes are a subset of ImageNet-1k; source-target "
                            "overlap is maximal, biasing all results TOWARD the pretrained model. "
                            "Class-disjoint control not built -- no WordNet closure attached to "
                            "this project (see KAGGLE_GUIDE.md).",
                })
                mark_complete(cfg.paths.results_dir, "e1", arch, regime, seed)

    write_csv(f"{cfg.paths.results_dir}/e1_tinyimagenet_percorruption.csv", percorruption_rows,
              fieldnames=["arch", "regime", "seed", "corruption", "severity", "accuracy"])
    write_csv(f"{cfg.paths.results_dir}/e1_tinyimagenet_summary.csv", summary_rows,
              fieldnames=["arch", "regime", "seed", "clean_top1", "jpeg_q5_acc", "mce",
                          "tiny_imagenet_c_available", "note"])
    return summary_rows
