"""Standard / AugMix / PixMix / photometric_aug (E4 SOTA baselines).

IMPORTANT (Context/CLAUDE.md invariant 7): the AugMix op set below deliberately
EXCLUDES brightness/color/contrast/sharpness and JPEG-like ops. Standard AugMix
(Hendrycks et al. 2020) already excludes these because they overlap with the
corruptions used at evaluation time (CIFAR-10-C's `brightness`, `contrast`, and our
own JPEG/low-light evals) -- including them would let the model "see" the test
corruption at train time, making the E4 comparison circular. Do not add them back.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.data.corruptions import jpeg, low_light

# ---------------------------------------------------------------------------
# AugMix
# ---------------------------------------------------------------------------

def _autocontrast(img, _): return ImageOps.autocontrast(img)
def _equalize(img, _): return ImageOps.equalize(img)
def _posterize(img, level): return ImageOps.posterize(img, max(1, int(8 - level * 4)))
def _rotate(img, level): return img.rotate(level * 30 * random.choice([-1, 1]))
def _solarize(img, level): return ImageOps.solarize(img, int(256 - level * 128))
def _shear_x(img, level):
    return img.transform(img.size, Image.AFFINE, (1, level * 0.3 * random.choice([-1, 1]), 0, 0, 1, 0))
def _shear_y(img, level):
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, level * 0.3 * random.choice([-1, 1]), 1, 0))
def _translate_x(img, level):
    px = int(level * img.size[0] / 3) * random.choice([-1, 1])
    return img.transform(img.size, Image.AFFINE, (1, 0, px, 0, 1, 0))
def _translate_y(img, level):
    px = int(level * img.size[1] / 3) * random.choice([-1, 1])
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, px))

# Op set excludes: brightness, color, contrast, sharpness (all photometric) and any
# JPEG-like op -- see module docstring.
AUGMIX_OPS = [_autocontrast, _equalize, _posterize, _rotate, _solarize,
              _shear_x, _shear_y, _translate_x, _translate_y]


def augmix(img: Image.Image, severity: int = 3, width: int = 3, depth: int = -1,
           alpha: float = 1.0) -> Image.Image:
    """Returns a single AugMix-augmented PIL image (the mixed view). Callers wanting
    the JSD consistency loss should call this twice (independently) to get two
    augmented views alongside the clean image -- see `augmix_jsd_loss`."""
    ws = np.float32(np.random.dirichlet([alpha] * width))
    m = np.float32(np.random.beta(alpha, alpha))

    mix = np.zeros((img.size[1], img.size[0], 3), dtype=np.float32)
    for i in range(width):
        img_aug = img.copy()
        d = depth if depth > 0 else np.random.randint(1, 4)
        for _ in range(d):
            op = random.choice(AUGMIX_OPS)
            level = np.random.uniform(0.1, severity / 10 * 3)
            img_aug = op(img_aug, level)
        mix += ws[i] * np.asarray(img_aug, dtype=np.float32)

    mixed = (1 - m) * np.asarray(img, dtype=np.float32) + m * mix
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))


def augmix_jsd_loss(model, x_clean, x_aug1, x_aug2, y, criterion, jsd_weight: float = 12.0):
    """Standard AugMix training objective: CE on the clean view + JSD consistency
    across the three softmax distributions (clean, aug1, aug2)."""
    logits_clean = model(x_clean)
    logits_aug1 = model(x_aug1)
    logits_aug2 = model(x_aug2)

    ce = criterion(logits_clean, y)

    p_clean = F.softmax(logits_clean, dim=1)
    p_aug1 = F.softmax(logits_aug1, dim=1)
    p_aug2 = F.softmax(logits_aug2, dim=1)
    p_mix = ((p_clean + p_aug1 + p_aug2) / 3.0).clamp(1e-7, 1.0)
    log_p_mix = p_mix.log()

    jsd = (
        F.kl_div(log_p_mix, p_clean, reduction="batchmean")
        + F.kl_div(log_p_mix, p_aug1, reduction="batchmean")
        + F.kl_div(log_p_mix, p_aug2, reduction="batchmean")
    ) / 3.0

    return ce + jsd_weight * jsd, logits_clean


# ---------------------------------------------------------------------------
# PixMix (documented DeepAugment-lite fallback -- see class docstring)
# ---------------------------------------------------------------------------

def pixmix(img: Image.Image, mixing_pic: Image.Image | None, severity: int = 3,
           beta: float = 3.0) -> Image.Image:
    """PixMix (Hendrycks et al. 2022) mixes a base image with a "mixing set" of
    fractals / feature visualisations unrelated to any natural-image label.

    FALLBACK NOTE: no fractal/feature-viz mixing-set dataset is attached in this
    project. When `mixing_pic` is None (no mixing-set image available for this call),
    this degrades to a DeepAugment-lite scheme: mix with an AugMix-augmented view of
    the SAME image instead of an unrelated fractal. This is a documented deviation
    from PixMix's original fractal corpus -- see results/README.md and KAGGLE_GUIDE.md
    for how to attach a real mixing set (e.g. the `fractals-and-fvis` release) if you
    want the paper to report canonical PixMix rather than this fallback.
    """
    if mixing_pic is None:
        mixing_pic = augmix(img, severity=severity, width=1, depth=1)
    else:
        mixing_pic = mixing_pic.resize(img.size)

    base = np.asarray(img, dtype=np.float32)
    mixer = np.asarray(mixing_pic, dtype=np.float32)

    op = random.choice(["add", "multiply"])
    if op == "add":
        mixed_np = np.random.beta(beta, beta) * base + (1 - np.random.beta(beta, beta)) * mixer
    else:
        mixed_np = base * (mixer / 255.0) ** np.random.uniform(0.5, 1.5)
    return Image.fromarray(np.clip(mixed_np, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# photometric_aug -- E4/E8: random JPEG + random brightness/noise, applied to raw
# [0,1] tensors. Uses ambient `random`/`np.random`, matching how the original
# notebook's training-time augmentation worked (AUDIT.md sec 3.2) -- this is
# acceptable here because it's TRAINING-time stochasticity, not an evaluation
# corruption whose bit-identity across repeated calls matters.
# ---------------------------------------------------------------------------

def photometric_aug(x: torch.Tensor) -> torch.Tensor:
    """x: raw [0,1] tensor, (C,H,W) or (1,C,H,W). Applies, independently:
    - JPEG at quality ~ U[5,95] with p=0.5
    - brightness ~ U[0.1,1.0] with additive Gaussian noise sigma ~ U[0,0.2], p=0.5
    """
    single = x.dim() == 3
    if single:
        x = x.unsqueeze(0)

    if random.random() < 0.5:
        q = random.randint(5, 95)
        x = jpeg(x, quality=q)

    if random.random() < 0.5:
        b = random.uniform(0.1, 1.0)
        sigma = random.uniform(0.0, 0.2)
        noise = torch.randn_like(x) * sigma
        x = (x * b + noise).clamp(0, 1)

    return x.squeeze(0) if single else x
