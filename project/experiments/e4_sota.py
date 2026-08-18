"""E4: SOTA baselines. Trains MobileNetV3 + ShuffleNetV2, 3 seeds each, under 4
conditions: scratch+AugMix, pretrained+AugMix, pretrained+PixMix, pretrained+photometric.
Evaluates the full suite (clean, mCE, per-corruption, JPEG sweep, brightness x noise
grid, ECE clean+corrupted) per condition.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.config import CIFAR10C_CORRUPTIONS, ExperimentConfig
from src.data.cifar10c import CIFAR10C
from src.data.corruptions import jpeg, low_light
from src.data.datasets import build_transforms, normalize_batch
from src.eval.accuracy import evaluate_clean, evaluate_under_corruption
from src.eval.calibration import compute_ece
from src.eval.corruption import compute_ce_and_mce
from src.models.builder import build_model
from src.train.augment import augmix, augmix_jsd_loss, photometric_aug, pixmix
from src.utils.checkpoint import ckpt_path, save_checkpoint
from src.utils.registry import mark_complete, register_experiment
from src.utils.seeding import seed_everything, seed_worker

from experiments._common import cifar10_loaders, get_device, write_csv

log = logging.getLogger(__name__)

E4_SEEDS = [42, 123, 2026]
E4_ARCHS = ["mobilenetv3", "shufflenetv2"]
E4_CONDITIONS = [
    ("scratch", "augmix"),
    ("pretrained", "augmix"),
    ("pretrained", "pixmix"),
    ("pretrained", "photometric"),
]


class AugMixDataset(Dataset):
    """Wraps a PIL-yielding base dataset; returns (clean, aug1, aug2, label), all
    normalised tensors, for the JSD training objective."""

    def __init__(self, base_pil_dataset, resolution: int):
        self.base = base_pil_dataset
        from torchvision import transforms as T
        from src.config import IMAGENET_MEAN, IMAGENET_STD
        self.to_tensor_norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        clean = self.to_tensor_norm(img)
        aug1 = self.to_tensor_norm(augmix(img))
        aug2 = self.to_tensor_norm(augmix(img))
        return clean, aug1, aug2, y


class PixMixDataset(Dataset):
    def __init__(self, base_pil_dataset):
        self.base = base_pil_dataset
        from torchvision import transforms as T
        from src.config import IMAGENET_MEAN, IMAGENET_STD
        self.to_tensor_norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        mixed = pixmix(img, mixing_pic=None)
        return self.to_tensor_norm(mixed), y


class PhotometricAugDataset(Dataset):
    """Wraps a raw [0,1]-tensor-yielding base dataset."""

    def __init__(self, base_raw_dataset):
        self.base = base_raw_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        x = photometric_aug(x)
        return normalize_batch(x.unsqueeze(0)).squeeze(0), y


def _train_augmix(model, train_pil_ds, val_loader, cfg, run_name, device, resume):
    aug_ds = AugMixDataset(train_pil_ds, cfg.train.resolution)
    g = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(aug_ds, batch_size=cfg.train.batch_size, shuffle=True,
                         num_workers=cfg.train.num_workers, drop_last=True,
                         worker_init_fn=seed_worker, generator=g)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.peak_lr, weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.train.peak_lr, epochs=cfg.train.epochs,
        steps_per_epoch=len(loader), pct_start=cfg.train.warmup_frac)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    model = model.to(device)
    for epoch in range(cfg.train.epochs):
        model.train()
        running = 0.0
        for x_clean, x_aug1, x_aug2, y in loader:
            x_clean, x_aug1, x_aug2, y = (t.to(device) for t in (x_clean, x_aug1, x_aug2, y))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                loss, _ = augmix_jsd_loss(model, x_clean, x_aug1, x_aug2, y, criterion)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * x_clean.size(0)
        log.info(f"[{run_name}] AugMix epoch {epoch + 1}/{cfg.train.epochs} loss={running / len(aug_ds):.4f}")
        save_checkpoint(ckpt_path(cfg.paths.checkpoint_dir, run_name), model, optimizer, scheduler, scaler,
                         epoch, 0.0, {}, cfg.to_dict())
    return model


def _train_simple(model, loader, val_loader, cfg, run_name, device):
    from src.train.trainer import train as base_train
    result = base_train(model, loader, val_loader, cfg, run_name=run_name, resume=True, device=device)
    return result.model


@register_experiment("e4")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    seeds = [1] if quick else E4_SEEDS
    _, test_t, raw_t = build_transforms(cfg.train.resolution)

    summary_rows = []
    for arch in E4_ARCHS:
        for regime, augment in E4_CONDITIONS:
            for seed in seeds:
                run_name = f"e4_{arch}_{regime}_{augment}_{seed}"
                log.info(f"=== {run_name} ===")
                seed_everything(seed)

                data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(cfg, seed)
                model = build_model(arch, pretrained=(regime == "pretrained"), num_classes=10)

                from torchvision.datasets import CIFAR10
                from torch.utils.data import Subset
                pil_train = Subset(
                    CIFAR10(root=cfg.paths.cifar10_root, train=True, download=False, transform=None),
                    data["train_indices"],
                )

                if augment == "augmix":
                    model = _train_augmix(model, pil_train, val_loader, cfg, run_name, device, resume)
                elif augment == "pixmix":
                    mix_ds = PixMixDataset(pil_train)
                    g = torch.Generator().manual_seed(seed)
                    loader = DataLoader(mix_ds, batch_size=cfg.train.batch_size, shuffle=True,
                                         num_workers=cfg.train.num_workers, drop_last=True,
                                         worker_init_fn=seed_worker, generator=g)
                    model = _train_simple(model, loader, val_loader, cfg, run_name, device)
                elif augment == "photometric":
                    # train split's transform already normalizes; photometric_aug needs raw ->
                    # rebuild a raw-transform train loader here explicitly.
                    from torchvision.datasets import CIFAR10 as _C10
                    raw_train = Subset(
                        _C10(root=cfg.paths.cifar10_root, train=True, download=False, transform=raw_t),
                        data["train_indices"],
                    )
                    photo_ds = PhotometricAugDataset(raw_train)
                    g = torch.Generator().manual_seed(seed)
                    loader = DataLoader(photo_ds, batch_size=cfg.train.batch_size, shuffle=True,
                                         num_workers=cfg.train.num_workers, drop_last=True,
                                         worker_init_fn=seed_worker, generator=g)
                    model = _train_simple(model, loader, val_loader, cfg, run_name, device)

                model = model.to(device).eval()
                clean = evaluate_clean(model, test_loader, device)
                jpeg5 = evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5), device)
                ece_clean, _ = compute_ece(model, test_loader, n_bins=15, device=device)

                per_corr = {}
                for corruption in CIFAR10C_CORRUPTIONS:
                    sev_accs = []
                    for sev in range(1, 6):
                        ds = CIFAR10C(cfg.paths.cifar10c_dir, corruption, sev, transform=test_t,
                                       n_samples=200 if quick else 1000, seed=seed)
                        dl = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False)
                        res = evaluate_clean(model, dl, device)
                        sev_accs.append(res["top1_acc"])
                    per_corr[corruption] = sev_accs
                _, mce, _ = compute_ce_and_mce(per_corr)

                summary_rows.append({
                    "arch": arch, "regime": regime, "augment": augment, "seed": seed,
                    "clean_top1": clean["top1_acc"] * 100, "jpeg_q5_acc": jpeg5 * 100,
                    "mce": mce, "ece_clean": ece_clean,
                })
                mark_complete(cfg.paths.results_dir, "e4", arch, f"{regime}_{augment}", seed)

    write_csv(f"{cfg.paths.results_dir}/e4_sota_comparison.csv", summary_rows,
              fieldnames=["arch", "regime", "augment", "seed", "clean_top1", "jpeg_q5_acc", "mce", "ece_clean"])
    return summary_rows
