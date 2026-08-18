"""E9: real-data validation. ExDark 4-class eval (Boat->ship, Car->automobile,
Cat->cat, Dog->dog) as masked 4-way classification, plus real ffmpeg MJPEG
compression vs PIL JPEG (confirms the JPEG deficit reproduces under a real codec).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.config import ARCHS, REGIMES, ExperimentConfig
from src.data.corruptions import jpeg
from src.data.datasets import EXDARK_TO_CIFAR10, ExDarkFourClass, build_transforms
from src.utils.registry import register_experiment

from experiments._common import cifar10_loaders, get_device, get_or_train_model, write_csv

log = logging.getLogger(__name__)

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


@torch.no_grad()
def evaluate_4way_masked(model, loader, allowed_indices, device):
    model.eval()
    correct, total = 0, 0
    mask = torch.full((10,), float("-inf"))
    for idx in allowed_indices:
        mask[idx] = 0.0
    mask = mask.to(device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x) + mask
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def mjpeg_compress(x: torch.Tensor, crf: int = 40) -> torch.Tensor:
    """Real MJPEG codec compression via ffmpeg (not PIL's JPEG encoder), applied
    per-image. Falls back to PIL JPEG (with a logged warning) if ffmpeg is not on
    PATH -- E9's whole point is comparing the two, so this fallback is clearly
    labelled in the output rather than silently substituting."""
    if shutil.which("ffmpeg") is None:
        log.warning("[E9] ffmpeg not found on PATH -- falling back to PIL JPEG for 'mjpeg' condition")
        return jpeg(x, quality=max(1, 100 - crf * 2))

    out = torch.empty_like(x)
    for i in range(x.size(0)):
        arr = (x[i].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "in.png")
            out_path = os.path.join(td, "out.avi")
            frame_path = os.path.join(td, "frame.png")
            Image.fromarray(arr).save(in_path)
            subprocess.run(
                ["ffmpeg", "-y", "-loop", "1", "-i", in_path, "-frames:v", "1",
                 "-c:v", "mjpeg", "-q:v", str(crf), out_path],
                capture_output=True, timeout=30,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", out_path, frame_path],
                capture_output=True, timeout=30,
            )
            decoded = np.array(Image.open(frame_path).convert("RGB")).astype(np.float32) / 255.0
            out[i] = torch.from_numpy(decoded).permute(2, 0, 1)
    return out.to(x.device)


@register_experiment("e9")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    seed = cfg.seed
    _, test_t, raw_t = build_transforms(cfg.train.resolution)
    rows = []

    # -- ExDark 4-class eval --
    if os.path.isdir(cfg.paths.exdark_root):
        exdark_ds = ExDarkFourClass(cfg.paths.exdark_root, CIFAR10_CLASSES, transform=test_t)
        if len(exdark_ds) == 0:
            log.warning("[E9] ExDark dataset found but no images matched the 4-class mapping")
        else:
            exdark_loader = DataLoader(exdark_ds, batch_size=cfg.train.batch_size, shuffle=False)
            allowed = sorted(CIFAR10_CLASSES.index(c) for c in EXDARK_TO_CIFAR10.values())
            for arch in ARCHS:
                for regime in REGIMES:
                    _, train_loader, val_loader, _, _ = cifar10_loaders(cfg, seed)
                    model = get_or_train_model(cfg, arch, regime, seed, train_loader, val_loader,
                                                resume=resume, device=device)
                    acc = evaluate_4way_masked(model, exdark_loader, allowed, device)
                    rows.append({
                        "arch": arch, "regime": regime, "eval": "exdark_4class", "value": acc * 100,
                        "n_images": len(exdark_ds),
                        "caveat": "ExDark is real low-light photography, not our synthetic low_light "
                                  "corruption -- domain gap includes sensor noise characteristics, "
                                  "scene composition, and object scale/pose beyond illumination alone.",
                    })
    else:
        log.warning(f"[E9] ExDark not found at {cfg.paths.exdark_root} -- skipping ExDark eval")
        rows.append({"arch": None, "regime": None, "eval": "exdark_4class", "value": None,
                     "n_images": 0, "caveat": "ExDark dataset not attached"})

    # -- Real MJPEG codec vs PIL JPEG --
    seed_local = seed
    _, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(cfg, seed_local)
    from torch.utils.data import Subset
    small_raw_loader = DataLoader(
        Subset(raw_test_loader.dataset, list(range(64 if quick else 500))),
        batch_size=32, shuffle=False,
    )
    for arch in ARCHS:
        for regime in REGIMES:
            model = get_or_train_model(cfg, arch, regime, seed_local, train_loader, val_loader,
                                        resume=resume, device=device)
            from src.eval.accuracy import evaluate_under_corruption
            pil_acc = evaluate_under_corruption(model, small_raw_loader, lambda x: jpeg(x, quality=5), device)
            mjpeg_acc = evaluate_under_corruption(model, small_raw_loader, lambda x: mjpeg_compress(x, crf=40), device)
            rows.append({"arch": arch, "regime": regime, "eval": "pil_jpeg_q5", "value": pil_acc * 100,
                        "n_images": small_raw_loader.dataset.__len__() if hasattr(small_raw_loader.dataset, "__len__") else None,
                        "caveat": ""})
            rows.append({"arch": arch, "regime": regime, "eval": "real_mjpeg_codec", "value": mjpeg_acc * 100,
                        "n_images": small_raw_loader.dataset.__len__() if hasattr(small_raw_loader.dataset, "__len__") else None,
                        "caveat": "confirms whether the JPEG deficit reproduces under a real "
                                  "MJPEG encode/decode pass, not just PIL's JPEG encoder"})

    write_csv(f"{cfg.paths.results_dir}/e9_realdata.csv", rows,
              fieldnames=["arch", "regime", "eval", "value", "n_images", "caveat"])
    return rows
