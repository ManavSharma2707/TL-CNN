"""E6: layer-wise localisation. MobileNetV3 only, 1 seed (stated limitation).
E6a re-init ladder (first k / last k), E6b freeze ladder, E6c per-layer CKA between
the JPEG-fine-tuned model and the original pretrained model.
"""
from __future__ import annotations

import copy
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.config import ExperimentConfig
from src.data.corruptions import jpeg
from src.data.datasets import normalize_batch
from src.eval.accuracy import evaluate_under_corruption
from src.eval.representation import get_layer_reps, linear_cka
from src.models.surgery import freeze_stages, get_stages, reinit_stages, unfreeze_all
from src.utils.registry import register_experiment
from src.utils.seeding import seed_everything, seed_worker

from experiments._common import cifar10_loaders, get_device, get_or_train_model, write_csv

log = logging.getLogger(__name__)

ARCH = "mobilenetv3"
SEED = 42
JPEG_FT_EPOCHS = 3
JPEG_FT_LR = 5e-5


class JPEGAugDataset(torch.utils.data.Dataset):
    """Mirrors the original notebook's JPEG fine-tune dataset (AUDIT.md cell 57):
    with probability p, re-renders the sample at a random low JPEG quality."""

    def __init__(self, base_raw_ds, p=0.5):
        self.base = base_raw_ds
        self.p = p

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        import random
        x, y = self.base[i]
        if random.random() < self.p:
            x = jpeg(x.unsqueeze(0), random.randint(5, 20)).squeeze(0)
        return normalize_batch(x.unsqueeze(0)).squeeze(0), y


def _finetune_jpeg(model, raw_train_loader_dataset, val_loader, device, epochs=JPEG_FT_EPOCHS, lr=JPEG_FT_LR):
    ds = JPEGAugDataset(raw_train_loader_dataset, p=0.5)
    g = torch.Generator().manual_seed(SEED)
    loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=True,
                         worker_init_fn=seed_worker, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        running = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        log.info(f"[E6 JPEG-FT] epoch {ep + 1}/{epochs} loss={running / len(ds):.4f}")
    model.eval()
    return model


@register_experiment("e6")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    seed_everything(SEED)
    data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(cfg, SEED)
    base_model = get_or_train_model(cfg, ARCH, "pretrained", SEED, train_loader, val_loader,
                                     resume=resume, device=device)

    n_stages = len(get_stages(base_model, ARCH))
    ks = range(0, min(6, n_stages) if quick else n_stages)

    def jpeg_q5_acc(model):
        return evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5), device) * 100

    rows = []
    baseline_acc = jpeg_q5_acc(base_model)
    rows.append({"k": 0, "direction": "baseline", "jpeg_q5_acc": baseline_acc})

    # E6a -- re-init ladder (first k / last k), then fine-tune on clean CIFAR-10
    from src.train.trainer import train as base_train
    for direction in ["first", "last"]:
        for k in ks:
            if k == 0:
                continue
            model = copy.deepcopy(base_model)
            indices = list(range(k)) if direction == "first" else list(range(n_stages - k, n_stages))
            reinit_stages(model, ARCH, indices)
            run_name = f"e6_reinit_{direction}_{k}"
            result = base_train(model, train_loader, val_loader, cfg, run_name=run_name, resume=resume, device=device)
            acc = jpeg_q5_acc(result.model)
            rows.append({"k": k, "direction": f"reinit_{direction}", "jpeg_q5_acc": acc})
            log.info(f"[E6a] reinit {direction} k={k}: jpeg_q5={acc:.2f}")

    # E6b -- freeze ladder (freeze first k during fine-tuning on clean CIFAR-10)
    for k in ks:
        if k == 0:
            continue
        model = copy.deepcopy(base_model)
        freeze_stages(model, ARCH, list(range(k)))
        run_name = f"e6_freeze_first_{k}"
        result = base_train(model, train_loader, val_loader, cfg, run_name=run_name, resume=resume, device=device)
        acc = jpeg_q5_acc(result.model)
        rows.append({"k": k, "direction": "freeze_first", "jpeg_q5_acc": acc})
        unfreeze_all(result.model)
        log.info(f"[E6b] freeze first k={k}: jpeg_q5={acc:.2f}")

    write_csv(f"{cfg.paths.results_dir}/e6_layer_localization.csv", rows)

    # E6c -- per-layer CKA between the JPEG-fine-tuned model and the original pretrained model
    # IMPORTANT: fine-tune on a RAW-pixel view of the TRAIN split, not test -- using
    # test images here would leak the evaluation set into fine-tuning.
    from torch.utils.data import Subset as _Subset
    from torchvision.datasets import CIFAR10 as _CIFAR10
    from src.data.datasets import build_transforms as _build_transforms
    _, _, raw_t = _build_transforms(cfg.train.resolution)
    raw_train_full = _CIFAR10(root=cfg.paths.cifar10_root, train=True, download=False, transform=raw_t)
    raw_train_subset = _Subset(raw_train_full, data["train_indices"])

    ft_model = copy.deepcopy(base_model)
    ft_model = _finetune_jpeg(ft_model, raw_train_subset, val_loader, device)

    cka_loader_indices = list(range(min(500, len(data["test"]))))
    cka_loader = DataLoader(Subset(data["test"], cka_loader_indices), batch_size=64, shuffle=False)

    reps_orig = get_layer_reps(base_model, cka_loader, device, max_n=500)
    reps_ft = get_layer_reps(ft_model, cka_loader, device, max_n=500)
    common_layers = [k for k in reps_orig if k in reps_ft and reps_orig[k].shape == reps_ft[k].shape]
    cka_rows = []
    for layer_name in common_layers:
        score = linear_cka(reps_orig[layer_name], reps_ft[layer_name])
        cka_rows.append({"layer": layer_name, "cka": score})
    write_csv(f"{cfg.paths.results_dir}/e6_cka_per_layer.csv", cka_rows)

    lowest_cka_layers = sorted(cka_rows, key=lambda r: r["cka"])[:5]
    log.info(f"[E6c] lowest-CKA layers (most changed by JPEG fine-tuning): {lowest_cka_layers}")

    return {"ladder": rows, "cka": cka_rows}
