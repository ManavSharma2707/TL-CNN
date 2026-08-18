"""E3: real cue-conflict shape-bias measurement + the Eq. 4 CIFAR-10-C proxy, and
their correlation (Pearson + Spearman) across all 6 models."""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

TEXTURE_DISRUPTING = ("elastic_transform", "pixelate")
SHAPE_DISRUPTING = ("defocus_blur", "motion_blur")


def compute_shape_bias_proxy(per_corruption_acc: dict[str, list[float]],
                              texture_corruptions=TEXTURE_DISRUPTING,
                              shape_corruptions=SHAPE_DISRUPTING) -> float:
    """Eq. 4 proxy: acc(texture-disrupting) / acc(shape-disrupting). >1 = shape-reliant,
    <1 = texture-reliant. See Context/CLAUDE.md sec 3 for the values this must reproduce."""
    acc_texture = float(np.mean([np.mean(per_corruption_acc[c]) for c in texture_corruptions]))
    acc_shape = float(np.mean([np.mean(per_corruption_acc[c]) for c in shape_corruptions]))
    return acc_texture / max(acc_shape, 1e-6)


@torch.no_grad()
def real_shape_bias(model, stylized_loader, device) -> float:
    """`stylized_loader` yields (image, content_label, style_label, alpha) for
    cue-conflict images (content class A, style class B). Returns
    n_shape / (n_shape + n_texture): fraction of decisions that follow content
    (shape) over style (texture), restricted to cases where the model picked one of
    the two conflicting classes (Geirhos et al. 2019 protocol)."""
    model.eval()
    n_shape, n_texture = 0, 0
    for x, content_label, style_label, _alpha in stylized_loader:
        x = x.to(device)
        pred = model(x).argmax(1).cpu()
        for p, c, s in zip(pred.tolist(), content_label.tolist(), style_label.tolist()):
            if p == c:
                n_shape += 1
            elif p == s:
                n_texture += 1
            # else: neither class -- excluded, per standard protocol
    denom = n_shape + n_texture
    return n_shape / denom if denom > 0 else float("nan")


def validate_proxy(proxy_scores: list[float], real_scores: list[float]) -> dict:
    """Pearson + Spearman correlation between the Eq. 4 proxy and real shape-bias
    measurements across all 6 models. r > 0.8 -> report proxy as validated;
    otherwise -> drop Eq. 4 from the paper (per task spec)."""
    pearson_r, pearson_p = pearsonr(proxy_scores, real_scores)
    spearman_r, spearman_p = spearmanr(proxy_scores, real_scores)
    return {
        "pearson_r": float(pearson_r), "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r), "spearman_p": float(spearman_p),
        "proxy_validated": bool(pearson_r > 0.8),
        "n": len(proxy_scores),
    }
