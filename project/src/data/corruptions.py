"""All corruption functions. Every function is a pure function of its explicit
arguments: input float tensor in [0,1], shape (B,3,H,W), pre-normalisation; output
same shape/range; deterministic given identical arguments; NO reliance on ambient
global RNG state. See AUDIT.md sec 3.1 for the bug this replaces (original notebook's
`apply_low_light_corruption` resampled Gaussian noise from global RNG on every call).

tests/test_determinism.py asserts bit-identity for every function here.
"""
from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.utils.seeding import deterministic_rng


def low_light(
    x: torch.Tensor,
    brightness: float,
    sigma: float,
    image_idx: int,
    seed: int = 0,
) -> torch.Tensor:
    """x: (1,3,H,W) or (B,3,H,W) raw [0,1] tensor for a SINGLE logical image (or a
    batch where `image_idx` is the index of x[0] in the dataset -- callers that need
    a full-batch deterministic version should use `low_light_batch`, which keys each
    element by its own dataset index).

    Noise is drawn from a Generator keyed on (image_idx, brightness, sigma, seed) --
    NOT from torch's global RNG -- so repeated calls with identical arguments return
    bit-identical output.
    """
    out = x * brightness
    if sigma > 0:
        rng = deterministic_rng("low_light", image_idx, brightness, sigma, seed)
        noise = rng.normal(0.0, sigma, size=tuple(out.shape)).astype(np.float32)
        out = out + torch.from_numpy(noise).to(out.device, out.dtype)
    return out.clamp(0, 1)


def low_light_batch(
    x: torch.Tensor,
    brightness: float,
    sigma: float,
    image_indices: list[int] | torch.Tensor,
    seed: int = 0,
) -> torch.Tensor:
    """Batched version: each element x[i] is corrupted with noise keyed on
    (image_indices[i], brightness, sigma, seed), so results are independent of batch
    composition/order and identical to calling `low_light` on each element alone."""
    out = x * brightness
    if sigma > 0:
        noise = torch.empty_like(out)
        for i, idx in enumerate(image_indices):
            idx = int(idx)
            rng = deterministic_rng("low_light", idx, brightness, sigma, seed)
            n = rng.normal(0.0, sigma, size=tuple(out[i].shape)).astype(np.float32)
            noise[i] = torch.from_numpy(n).to(out.device, out.dtype)
        out = out + noise
    return out.clamp(0, 1)


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    """PIL JPEG encode/decode at `quality` (1-100), applied per-image on uint8 [0,255].
    Deterministic: PIL's JPEG codec has no RNG involved, so this needs no seeding --
    identical input always produces identical output."""
    out = torch.empty_like(x)
    for i in range(x.size(0)):
        arr = (x[i].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        decoded = np.array(Image.open(buf).convert("RGB")).astype(np.float32) / 255.0
        out[i] = torch.from_numpy(decoded).permute(2, 0, 1)
    return out.to(x.device)


def motion_blur(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    """Horizontal line kernel, depthwise conv. Deterministic (no RNG)."""
    k = torch.zeros(kernel_size, kernel_size, device=x.device, dtype=x.dtype)
    k[kernel_size // 2, :] = 1.0
    k = k / k.sum()
    k = k.view(1, 1, kernel_size, kernel_size).repeat(x.size(1), 1, 1, 1)
    return F.conv2d(x, k, padding=kernel_size // 2, groups=x.size(1))


def fft_filter(x: torch.Tensor, radius: int, mode: str) -> torch.Tensor:
    """E2a band-pass filter. mode in {'low','high'}. fft2 -> fftshift -> ideal
    circular mask -> ifftshift -> ifft2 -> real -> clamp. Deterministic (no RNG)."""
    assert mode in ("low", "high")
    B, C, H, W = x.shape
    freq = torch.fft.fft2(x)
    freq = torch.fft.fftshift(freq, dim=(-2, -1))

    cy, cx = H // 2, W // 2
    yy, xx = torch.meshgrid(
        torch.arange(H, device=x.device) - cy,
        torch.arange(W, device=x.device) - cx,
        indexing="ij",
    )
    dist = torch.sqrt((yy.float() ** 2 + xx.float() ** 2))
    if mode == "low":
        mask = (dist <= radius).float()
    else:
        mask = (dist > radius).float()
    mask = mask.view(1, 1, H, W)

    freq = freq * mask
    freq = torch.fft.ifftshift(freq, dim=(-2, -1))
    out = torch.fft.ifft2(freq).real
    return out.clamp(0, 1)


def fourier_basis(u: int, v: int, size: int) -> torch.Tensor:
    """Real-valued 2D Fourier basis image at frequency coordinate (u,v), unit L2 norm
    (Yin et al. 2019). Deterministic (no RNG)."""
    yy, xx = torch.meshgrid(
        torch.arange(size, dtype=torch.float32),
        torch.arange(size, dtype=torch.float32),
        indexing="ij",
    )
    basis = torch.cos(2 * np.pi * (u * yy + v * xx) / size)
    norm = basis.norm()
    if norm > 1e-10:
        basis = basis / norm
    return basis


def fourier_perturb(x: torch.Tensor, u: int, v: int, eps: float, image_idx: int, seed: int = 0) -> torch.Tensor:
    """Adds eps * U_{u,v} with a per-image random sign, keyed deterministically on
    (image_idx, u, v, eps, seed) -- E2b Fourier heat map perturbation."""
    size = x.shape[-1]
    basis = fourier_basis(u, v, size).to(x.device)
    rng = deterministic_rng("fourier_perturb", image_idx, u, v, eps, seed)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return (x + sign * eps * basis.unsqueeze(0)).clamp(0, 1)
