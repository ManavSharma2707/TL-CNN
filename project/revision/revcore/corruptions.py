"""Photometric / frequency corruptions on raw [0,1] tensors (before normalisation).

jpeg, motion_blur, low_light, low_light_batch are bit-identical to the v1 core block
(cell 4); fft_filter is bit-identical to the v1 E2 notebook. Do not change them.

F1 (resolved): the low-light noise key is
    deterministic_rng('low_light', image_idx, brightness, sigma, seed)
with the function default seed=0. v1 E8 evaluated with seed=<training seed> and
image_idx=0 for the whole batch (E8 cell 17); v1 E10's noise grid used SEED=42 with
image_idx = running position in the test loader.
"""
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .seeding import deterministic_rng


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    """PIL JPEG encode/decode at `quality`, per-image, uint8 [0,255]. Deterministic."""
    out = torch.empty_like(x)
    for i in range(x.size(0)):
        arr = (x[i].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format='JPEG', quality=int(quality))
        buf.seek(0)
        decoded = np.array(Image.open(buf).convert('RGB')).astype(np.float32) / 255.0
        out[i] = torch.from_numpy(decoded).permute(2, 0, 1)
    return out.to(x.device)


def motion_blur(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    k = torch.zeros(kernel_size, kernel_size, device=x.device, dtype=x.dtype)
    k[kernel_size // 2, :] = 1.0
    k = k / k.sum()
    k = k.view(1, 1, kernel_size, kernel_size).repeat(x.size(1), 1, 1, 1)
    return F.conv2d(x, k, padding=kernel_size // 2, groups=x.size(1))


def low_light(x: torch.Tensor, brightness: float, sigma: float, image_idx: int, seed: int = 0) -> torch.Tensor:
    """Noise keyed on (image_idx, brightness, sigma, seed), not global RNG state."""
    out = x * brightness
    if sigma > 0:
        rng = deterministic_rng('low_light', image_idx, brightness, sigma, seed)
        noise = rng.normal(0.0, sigma, size=tuple(out.shape)).astype(np.float32)
        out = out + torch.from_numpy(noise).to(out.device, out.dtype)
    return out.clamp(0, 1)


def low_light_batch(x, brightness, sigma, image_indices, seed=0):
    out = x * brightness
    if sigma > 0:
        noise = torch.empty_like(out)
        for i, idx in enumerate(image_indices):
            rng = deterministic_rng('low_light', int(idx), brightness, sigma, seed)
            n = rng.normal(0.0, sigma, size=tuple(out[i].shape)).astype(np.float32)
            noise[i] = torch.from_numpy(n).to(out.device, out.dtype)
        out = out + noise
    return out.clamp(0, 1)


def fft_filter(x, radius, mode):
    B, C, H, W = x.shape
    freq = torch.fft.fft2(x)
    freq = torch.fft.fftshift(freq, dim=(-2, -1))
    cy, cx = H // 2, W // 2
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device) - cy,
                             torch.arange(W, device=x.device) - cx, indexing='ij')
    dist = torch.sqrt(yy.float()**2 + xx.float()**2)
    mask = (dist <= radius).float() if mode == 'low' else (dist > radius).float()
    freq = freq * mask.view(1, 1, H, W)
    freq = torch.fft.ifftshift(freq, dim=(-2, -1))
    return torch.fft.ifft2(freq).real.clamp(0, 1)
