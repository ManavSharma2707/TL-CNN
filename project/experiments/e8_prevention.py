"""E8: photometric-aware pretraining -- the Q1 lever. Pretrains MobileNetV3-Small
from random init on Tiny-ImageNet-200 under two regimes (standard / standard+
photometric_aug), transfers both to CIFAR-10 with the IDENTICAL fine-tuning recipe,
3 seeds each, and evaluates against the random-init and ImageNet-standard controls.
The Tiny-IN-standard row is the essential control (task spec 7.3) -- never omit it.
"""
from __future__ import annotations

import copy
import logging

import torch
from torch.utils.data import DataLoader, Subset

from src.config import ExperimentConfig
from src.data.corruptions import jpeg, low_light
from src.data.datasets import build_transforms, load_tiny_imagenet, make_dataloader, normalize_batch
from src.eval.accuracy import evaluate_clean, evaluate_under_corruption
from src.eval.calibration import compute_ece
from src.eval.corruption import compute_ce_and_mce
from src.eval.representation import extract_embeddings, linear_probe
from src.models.builder import build_model, get_target_layer
from src.train.augment import photometric_aug
from src.train.trainer import train
from src.utils.registry import mark_complete, register_experiment
from src.utils.seeding import seed_everything, seed_worker

from experiments._common import cifar10_loaders, get_device, get_or_train_model, write_csv

log = logging.getLogger(__name__)

E8_SEEDS = [42, 123, 2026]
ARCH = "mobilenetv3"


class PhotometricTinyImageNetDataset(torch.utils.data.Dataset):
    def __init__(self, base_raw_dataset):
        self.base = base_raw_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        x = photometric_aug(x)
        return normalize_batch(x.unsqueeze(0)).squeeze(0), y


def _pretrain_backbone(cfg: ExperimentConfig, augment: str, device, resume: bool, quick: bool):
    """Trains MobileNetV3 from random init on Tiny-ImageNet-200, returns the backbone
    (num_classes=200 head still attached -- transfer stage below replaces it)."""
    run_name = f"e8_pretrain_{augment}"
    tiny = load_tiny_imagenet(cfg.paths.tiny_imagenet_root, "/kaggle/working", cfg.train.resolution)
    model = build_model(ARCH, pretrained=False, num_classes=200)

    train_loader = make_dataloader(tiny["train"], cfg.train.batch_size, True, cfg.train.num_workers, 42, drop_last=True)
    n_val = int(0.1 * len(tiny["train"]))
    from torch.utils.data import random_split
    g = torch.Generator().manual_seed(cfg.data.val_split_seed)
    train_sub, val_sub = random_split(tiny["train"], [len(tiny["train"]) - n_val, n_val], generator=g)
    val_loader = make_dataloader(val_sub, cfg.train.batch_size, False, cfg.train.num_workers, 42)

    if augment == "photometric":
        # Rebuild train with raw [0,1] transform so photometric_aug can operate before normalisation.
        import torchvision
        raw_t = torchvision.transforms.Compose([
            torchvision.transforms.Resize(cfg.train.resolution),
            torchvision.transforms.CenterCrop(cfg.train.resolution),
            torchvision.transforms.ToTensor(),
        ])
        raw_train = torchvision.datasets.ImageFolder(
            f"{cfg.paths.tiny_imagenet_root}/train", transform=raw_t)
        raw_train_sub = Subset(raw_train, train_sub.indices)
        photo_ds = PhotometricTinyImageNetDataset(raw_train_sub)
        g2 = torch.Generator().manual_seed(42)
        train_loader = DataLoader(photo_ds, batch_size=cfg.train.batch_size, shuffle=True,
                                   num_workers=cfg.train.num_workers, drop_last=True,
                                   worker_init_fn=seed_worker, generator=g2)

    seed_everything(42)
    result = train(model, train_loader, val_loader, cfg, run_name=run_name, resume=resume, device=device)
    return result.model


def _transfer_and_evaluate(cfg, backbone_state_dict, source_regime, seed, device, resume, quick):
    """Rebuilds a CIFAR-10-head model from `backbone_state_dict` (a Tiny-ImageNet-
    trained backbone, or None for random-init/ImageNet controls), fine-tunes on
    CIFAR-10 with the IDENTICAL base recipe, evaluates the full suite."""
    from src.config import ExperimentConfig as _EC, TrainConfig as _TC
    cifar_cfg = _EC(exp_id="e8_transfer", arch=ARCH, regime=source_regime, seed=seed,
                    num_classes=10, train=_TC(), paths=cfg.paths)

    seed_everything(seed)
    data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(cifar_cfg, seed)

    if source_regime == "imagenet_standard":
        model = build_model(ARCH, pretrained=True, num_classes=10)
    elif source_regime == "random_init":
        model = build_model(ARCH, pretrained=False, num_classes=10)
    else:
        # tiny_in_standard / tiny_in_photometric: load the Tiny-IN-pretrained backbone,
        # replace its 200-way head with a fresh 10-way head.
        model = build_model(ARCH, pretrained=False, num_classes=200)
        model.load_state_dict(backbone_state_dict)
        import torch.nn as nn
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)

    run_name = f"e8_transfer_{source_regime}_{seed}"
    result = train(model, train_loader, val_loader, cifar_cfg, run_name=run_name, resume=resume, device=device)
    model = result.model.to(device).eval()

    clean = evaluate_clean(model, test_loader, device)
    from src.config import CIFAR10C_CORRUPTIONS
    from src.data.cifar10c import CIFAR10C
    _, test_t, _ = build_transforms(cfg.train.resolution)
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

    jpeg5 = evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5), device)
    lowlight = evaluate_under_corruption(model, raw_test_loader, lambda x: low_light(x, 0.2, 0.1, image_idx=0, seed=seed), device)
    ece_clean, _ = compute_ece(model, test_loader, n_bins=15, device=device)

    from src.eval.calibration import get_logits_labels
    from src.eval.corruption import compute_ce_and_mce as _cm
    corr_logits, corr_labels = [], []
    ds = CIFAR10C(cfg.paths.cifar10c_dir, "jpeg_compression", 3, transform=test_t, n_samples=200 if quick else 500, seed=seed)
    dl = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False)
    c_logits, c_labels = get_logits_labels(model, dl, device)
    ece_corrupted, _ = compute_ece(c_logits, c_labels, n_bins=15)

    # Data efficiency @ 2250 images, 8-epoch budget (matches CLAUDE.md sec 3)
    from src.config import TrainConfig as _TC2
    small_train = Subset(data["train"], list(range(min(2250, len(data["train"])))))
    small_loader = make_dataloader(small_train, min(cfg.train.batch_size, 2250), True, cfg.train.num_workers, seed, drop_last=True)
    de_cfg = _EC(exp_id="e8_de", arch=ARCH, regime=source_regime, seed=seed, num_classes=10,
                 train=_TC2(epochs=8), paths=cfg.paths)
    de_model = build_model(ARCH, pretrained=(source_regime == "imagenet_standard"), num_classes=10)
    if source_regime in ("tiny_in_standard", "tiny_in_photometric") and backbone_state_dict is not None:
        de_model = build_model(ARCH, pretrained=False, num_classes=200)
        de_model.load_state_dict(backbone_state_dict)
        import torch.nn as nn
        de_model.classifier[-1] = nn.Linear(de_model.classifier[-1].in_features, 10)
    de_result = train(de_model, small_loader, val_loader, de_cfg,
                       run_name=f"e8_de_{source_regime}_{seed}", resume=resume, device=device)
    data_eff_2250 = de_result.best_val_acc * 100

    # Linear probe
    probe_model = copy.deepcopy(model)
    for p in probe_model.parameters():
        p.requires_grad = False
    import torch.nn as nn
    probe_model.classifier[-1] = nn.Linear(probe_model.classifier[-1].in_features, 10).to(device)
    for p in probe_model.classifier[-1].parameters():
        p.requires_grad = True
    probe_acc = linear_probe(probe_model, probe_model.classifier[-1].parameters(),
                              train_loader, val_loader, device, epochs=6)

    return {
        "source_regime": source_regime, "seed": seed,
        "clean_acc": clean["top1_acc"] * 100, "mce": mce,
        "jpeg_q5_acc": jpeg5 * 100, "lowlight_acc": lowlight * 100,
        "ece_clean": ece_clean, "ece_corrupted": ece_corrupted,
        "data_eff_2250": data_eff_2250, "linear_probe_acc": probe_acc * 100,
    }


@register_experiment("e8")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    seeds = [42] if quick else E8_SEEDS

    log.info("[E8 7.1] pretraining backbones on Tiny-ImageNet-200 (standard + photometric)")
    backbone_standard = _pretrain_backbone(cfg, "standard", device, resume, quick)
    backbone_photometric = _pretrain_backbone(cfg, "photometric", device, resume, quick)
    sd_standard = {k: v.detach().cpu().clone() for k, v in backbone_standard.state_dict().items()}
    sd_photometric = {k: v.detach().cpu().clone() for k, v in backbone_photometric.state_dict().items()}

    rows = []
    for source_regime, sd in [
        ("random_init", None), ("imagenet_standard", None),
        ("tiny_in_standard", sd_standard), ("tiny_in_photometric", sd_photometric),
    ]:
        for seed in seeds:
            log.info(f"[E8 7.2-7.3] transfer + evaluate: {source_regime} seed={seed}")
            row = _transfer_and_evaluate(cfg, sd, source_regime, seed, device, resume, quick)
            rows.append(row)
            mark_complete(cfg.paths.results_dir, "e8", ARCH, source_regime, seed)

    write_csv(f"{cfg.paths.results_dir}/e8_prevention.csv", rows,
              fieldnames=["source_regime", "seed", "clean_acc", "mce", "jpeg_q5_acc",
                          "lowlight_acc", "ece_clean", "ece_corrupted", "data_eff_2250", "linear_probe_acc"])

    # Verdict: does photometric-aware pretraining retain data-eff/clean-acc benefit
    # while eliminating the JPEG reversal and low-light brittleness?
    import numpy as np
    def _mean(regime, field):
        vals = [r[field] for r in rows if r["source_regime"] == regime]
        return float(np.mean(vals)) if vals else None

    verdict = {
        "jpeg_q5_random": _mean("random_init", "jpeg_q5_acc"),
        "jpeg_q5_imagenet": _mean("imagenet_standard", "jpeg_q5_acc"),
        "jpeg_q5_tiny_standard": _mean("tiny_in_standard", "jpeg_q5_acc"),
        "jpeg_q5_tiny_photometric": _mean("tiny_in_photometric", "jpeg_q5_acc"),
        "clean_acc_tiny_photometric": _mean("tiny_in_photometric", "clean_acc"),
        "clean_acc_imagenet": _mean("imagenet_standard", "clean_acc"),
        "data_eff_tiny_photometric": _mean("tiny_in_photometric", "data_eff_2250"),
        "data_eff_imagenet": _mean("imagenet_standard", "data_eff_2250"),
    }
    write_csv(f"{cfg.paths.results_dir}/e8_verdict.csv", [verdict])
    log.info(f"[E8 verdict] {verdict}")
    return {"rows": rows, "verdict": verdict}
