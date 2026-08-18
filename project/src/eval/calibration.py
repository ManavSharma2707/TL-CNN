"""ECE (Eq. 3), temperature scaling, deep ensembles, MC dropout, reliability diagrams."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def get_logits_labels(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def compute_ece(probs_or_model, loader=None, n_bins: int = 15, device=None):
    """Two call styles:
    - compute_ece(model, loader, n_bins, device): runs the model over loader.
    - compute_ece(logits: Tensor, labels: Tensor, n_bins): precomputed logits/labels
      (pass labels via the `loader` argument position as a Tensor).
    Returns (ece: float, bins: list[(bin_center, mean_conf, mean_acc, frac)]).
    """
    if isinstance(probs_or_model, nn.Module):
        model = probs_or_model
        model.eval()
        confs, accs = [], []
        with torch.no_grad():
            for x, y in loader:
                probs = F.softmax(model(x.to(device)), dim=1).cpu()
                conf, pred = probs.max(1)
                confs.extend(conf.numpy())
                accs.extend((pred == y).numpy())
        confs, accs = np.array(confs), np.array(accs)
    else:
        logits, labels = probs_or_model, loader
        probs = F.softmax(logits, dim=1)
        conf, pred = probs.max(1)
        confs = conf.numpy()
        accs = (pred == labels).numpy()

    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() == 0:
            bins.append((float(lo + (hi - lo) / 2), 0.0, 0.0, 0.0))
            continue
        bc, ba, bf = float(confs[mask].mean()), float(accs[mask].mean()), float(mask.sum() / len(confs))
        ece += bf * abs(bc - ba)
        bins.append((float((lo + hi) / 2), bc, ba, bf))
    return float(ece), bins


def nll_and_brier(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    probs = F.softmax(logits, dim=1)
    nll = F.cross_entropy(logits, labels).item()
    onehot = F.one_hot(labels, num_classes=logits.size(1)).float()
    brier = ((probs - onehot) ** 2).sum(1).mean().item()
    return float(nll), float(brier)


def temperature_scale(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 50) -> float:
    """Fits a scalar temperature T minimising NLL via LBFGS (Guo et al. 2017).
    Returns T. Apply as logits / T."""
    temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature.clamp(min=1e-3), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.clamp(min=1e-3).item())


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return logits / max(temperature, 1e-3)


def deep_ensemble_logits(logits_per_seed: list[torch.Tensor]) -> torch.Tensor:
    """Averages softmax probabilities (not raw logits) across seeds, per standard deep
    ensemble practice (Lakshminarayanan et al. 2017), then converts back to log-space
    so downstream code (ECE, NLL) can treat the result like ordinary logits."""
    probs = torch.stack([F.softmax(l, dim=1) for l in logits_per_seed], dim=0).mean(0)
    return probs.clamp(min=1e-8).log()


@torch.no_grad()
def mc_dropout_logits(model, x: torch.Tensor, n_passes: int = 20) -> torch.Tensor:
    """Enables dropout at inference (train() mode for Dropout layers only, eval for
    BatchNorm/etc.), runs `n_passes` stochastic forward passes, returns averaged
    log-probabilities."""
    was_training = model.training
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()

    probs_sum = None
    for _ in range(n_passes):
        logits = model(x)
        p = F.softmax(logits, dim=1)
        probs_sum = p if probs_sum is None else probs_sum + p
    model.train(was_training)
    probs = (probs_sum / n_passes).clamp(min=1e-8)
    return probs.log()
