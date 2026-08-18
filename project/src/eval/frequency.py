"""E2 frequency-domain mechanism: band-pass accuracy sweep, Fourier heat maps,
JPEG quality crossover. The pure per-image transforms (`fft_filter`, `fourier_basis`,
`fourier_perturb`) live in `src/data/corruptions.py` (deterministic, no model
dependency); this module combines them with model inference across a sweep.
"""
from __future__ import annotations

import numpy as np
import torch

from src.data.corruptions import fft_filter, fourier_basis, fourier_perturb, jpeg
from src.data.datasets import normalize_batch

BANDPASS_RADII = [4, 8, 12, 16, 24, 32, 48, 64]


@torch.no_grad()
def bandpass_accuracy(model, raw_loader, radius: int, mode: str, device) -> tuple[float, int]:
    model.eval()
    correct, total = 0, 0
    for x, y in raw_loader:
        x, y = x.to(device), y.to(device)
        x_f = fft_filter(x, radius=radius, mode=mode)
        out = model(normalize_batch(x_f))
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1), total


@torch.no_grad()
def jpeg_sweep_accuracy(model, raw_loader, quality: int, device) -> tuple[float, int]:
    model.eval()
    correct, total = 0, 0
    for x, y in raw_loader:
        x, y = x.to(device), y.to(device)
        x_j = jpeg(x, quality=quality)
        out = model(normalize_batch(x_j))
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1), total


def find_crossover_quality(qualities: list[int], acc_a: list[float], acc_b: list[float]) -> float | None:
    """Linear-interpolated quality q* where acc_a (e.g. pretrained) first exceeds
    acc_b (e.g. scratch), scanning from low to high quality. Returns None if no
    crossover exists in range."""
    order = sorted(range(len(qualities)), key=lambda i: qualities[i])
    qs = [qualities[i] for i in order]
    a = [acc_a[i] for i in order]
    b = [acc_b[i] for i in order]
    diff_prev = a[0] - b[0]
    for i in range(1, len(qs)):
        diff_curr = a[i] - b[i]
        if diff_prev < 0 <= diff_curr:
            # linear interpolation between (qs[i-1], diff_prev) and (qs[i], diff_curr)
            span = diff_curr - diff_prev
            if abs(span) < 1e-12:
                return float(qs[i])
            frac = -diff_prev / span
            return float(qs[i - 1] + frac * (qs[i] - qs[i - 1]))
        diff_prev = diff_curr
    return None


def bootstrap_crossover_ci(qualities: list[int], acc_a_per_image: np.ndarray,
                            acc_b_per_image: np.ndarray, n_resamples: int = 2000,
                            seed: int = 0) -> tuple[float | None, float | None, float | None]:
    """acc_a_per_image / acc_b_per_image: shape (n_qualities, n_images) boolean
    correctness arrays. Bootstraps over the image axis to get a 95% CI on q*."""
    rng = np.random.default_rng(seed)
    n_images = acc_a_per_image.shape[1]
    point = find_crossover_quality(
        qualities, acc_a_per_image.mean(1).tolist(), acc_b_per_image.mean(1).tolist()
    )
    boot_qstars = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n_images, size=n_images)
        a_acc = acc_a_per_image[:, idx].mean(1).tolist()
        b_acc = acc_b_per_image[:, idx].mean(1).tolist()
        q = find_crossover_quality(qualities, a_acc, b_acc)
        if q is not None:
            boot_qstars.append(q)
    if not boot_qstars:
        return point, None, None
    lo, hi = np.percentile(boot_qstars, [2.5, 97.5])
    return point, float(lo), float(hi)


@torch.no_grad()
def calibrate_fourier_eps(model, raw_loader, u: int, v: int, device, seed: int = 0,
                           target_drop: tuple[float, float] = (0.05, 0.10),
                           eps_grid: list[float] | None = None) -> float:
    """Calibrates eps so clean accuracy drops ~5-10 points at (u,v). Returns the
    smallest eps in eps_grid that achieves at least `target_drop[0]` accuracy drop,
    or the largest grid value if none reach it (documented in the caller's output)."""
    eps_grid = eps_grid or [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
    model.eval()

    xs, ys = [], []
    for x, y in raw_loader:
        xs.append(x)
        ys.append(y)
    x_all, y_all = torch.cat(xs).to(device), torch.cat(ys).to(device)

    with torch.no_grad():
        base_correct = (model(normalize_batch(x_all)).argmax(1) == y_all).float().mean().item()

    for eps in eps_grid:
        perturbed = torch.stack([
            fourier_perturb(x_all[i:i + 1], u, v, eps, image_idx=i, seed=seed).squeeze(0)
            for i in range(x_all.size(0))
        ])
        acc = (model(normalize_batch(perturbed)).argmax(1) == y_all).float().mean().item()
        drop = base_correct - acc
        if target_drop[0] <= drop <= target_drop[1] * 1.5:
            return eps
    return eps_grid[-1]


@torch.no_grad()
def fourier_heatmap(model, raw_loader, eps: float, device, grid: int = 32,
                     img_size: int = 128, seed: int = 0) -> np.ndarray:
    """Error rate per (u,v) on a `grid` x `grid` subsample of the img_size x img_size
    spectrum. Returns (grid, grid) array of error rates in [0,1]."""
    model.eval()
    xs, ys = [], []
    for x, y in raw_loader:
        xs.append(x)
        ys.append(y)
    x_all, y_all = torch.cat(xs).to(device), torch.cat(ys).to(device)

    us = np.linspace(0, img_size - 1, grid).astype(int)
    vs = np.linspace(0, img_size - 1, grid).astype(int)
    err = np.zeros((grid, grid), dtype=np.float32)

    for gi, u in enumerate(us):
        for gj, v in enumerate(vs):
            perturbed = torch.stack([
                fourier_perturb(x_all[i:i + 1], int(u), int(v), eps, image_idx=i, seed=seed).squeeze(0)
                for i in range(x_all.size(0))
            ])
            acc = (model(normalize_batch(perturbed)).argmax(1) == y_all).float().mean().item()
            err[gi, gj] = 1.0 - acc
    return err
