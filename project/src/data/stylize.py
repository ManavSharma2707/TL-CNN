"""E3: AdaIN style transfer (Huang & Belongie 2017) for cue-conflict generation.

Uses a pretrained VGG19 encoder (torchvision weights, already available offline once
torchvision's model zoo has cached them / been attached as a Kaggle dataset) and a
lightweight decoder trained to invert it. If no pretrained decoder weights are
available, `train_decoder_briefly` trains one for a small number of steps on whatever
image corpus is passed in (E3 uses the attached painting corpus for style images and
CIFAR-10 for content, per KAGGLE_GUIDE.md).

This module is intentionally self-contained (no dependency on a specific painting
dataset path) so it degrades gracefully: if AdaIN can't be trained/loaded, e3_shapebias
records why and reports only the Eq. 4 proxy, per the task's explicit fallback.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def _vgg_encoder(device) -> nn.Module:
    vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
    # relu4_1 is the standard AdaIN encoding depth (Huang & Belongie 2017).
    encoder = nn.Sequential(*list(vgg.features.children())[:21]).to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


class AdaINDecoder(nn.Module):
    """Mirrors the VGG19 relu4_1 encoder architecture, upsample-based (no learned
    strided transpose convs, to avoid checkerboard artifacts)."""

    def __init__(self):
        super().__init__()

        def block(cin, cout, upsample=False):
            layers = [nn.ReflectionPad2d(1), nn.Conv2d(cin, cout, 3), nn.ReLU(inplace=True)]
            if upsample:
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
            return nn.Sequential(*layers)

        self.net = nn.Sequential(
            block(512, 256, upsample=True),
            block(256, 256), block(256, 256), block(256, 256),
            block(256, 128, upsample=True),
            block(128, 128),
            block(128, 64, upsample=True),
            block(64, 64),
            nn.ReflectionPad2d(1), nn.Conv2d(64, 3, 3),
        )

    def forward(self, x):
        return self.net(x)


def adain(content_feat: torch.Tensor, style_feat: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Adaptive Instance Normalisation: rescale content feature stats to style's."""
    c_mean = content_feat.mean(dim=(2, 3), keepdim=True)
    c_std = content_feat.std(dim=(2, 3), keepdim=True) + eps
    s_mean = style_feat.mean(dim=(2, 3), keepdim=True)
    s_std = style_feat.std(dim=(2, 3), keepdim=True) + eps
    return s_std * (content_feat - c_mean) / c_std + s_mean


def train_decoder_briefly(
    style_loader, content_loader, device, steps: int = 500, lr: float = 1e-4,
    style_weight: float = 10.0,
) -> Optional[AdaINDecoder]:
    """Trains an AdaIN decoder for `steps` mini-steps (short, since this is a
    supporting utility for E3's cue-conflict generation, not a headline model).
    Returns None (caller should fall back to reporting Eq. 4 only) if either loader
    is empty or unavailable."""
    if style_loader is None or content_loader is None:
        return None
    try:
        encoder = _vgg_encoder(device)
        decoder = AdaINDecoder().to(device)
        opt = torch.optim.Adam(decoder.parameters(), lr=lr)

        style_iter = iter(style_loader)
        content_iter = iter(content_loader)
        for step in range(steps):
            try:
                style_x, _ = next(style_iter)
            except StopIteration:
                style_iter = iter(style_loader)
                style_x, _ = next(style_iter)
            try:
                content_x, _ = next(content_iter)
            except StopIteration:
                content_iter = iter(content_loader)
                content_x, _ = next(content_iter)

            n = min(style_x.size(0), content_x.size(0))
            style_x, content_x = style_x[:n].to(device), content_x[:n].to(device)

            with torch.no_grad():
                c_feat = encoder(content_x)
                s_feat = encoder(style_x)
            t = adain(c_feat, s_feat)
            out = decoder(t)
            out_feat = encoder(out)

            content_loss = F.mse_loss(out_feat, t)
            style_loss = F.mse_loss(out_feat.mean((2, 3)), s_feat.mean((2, 3))) + \
                F.mse_loss(out_feat.std((2, 3)), s_feat.std((2, 3)))
            loss = content_loss + style_weight * style_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
        return decoder
    except Exception:
        return None


@torch.no_grad()
def stylize(content_x: torch.Tensor, style_x: torch.Tensor, encoder: nn.Module,
            decoder: AdaINDecoder, alpha: float = 1.0) -> torch.Tensor:
    """Cue-conflict image generation: content structure from `content_x`, style
    (texture/colour statistics) from `style_x`. alpha in [0,1] interpolates between
    content (alpha=0) and full style transfer (alpha=1)."""
    c_feat = encoder(content_x)
    s_feat = encoder(style_x)
    t = adain(c_feat, s_feat)
    t = alpha * t + (1 - alpha) * c_feat
    out = decoder(t)
    return out.clamp(0, 1)
