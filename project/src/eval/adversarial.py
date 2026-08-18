"""FGSM, PGD-20 (torchattacks-backed, with a manual fallback if unavailable)."""
from __future__ import annotations

import torch

try:
    import torchattacks
    TORCHATTACKS_AVAILABLE = True
except ImportError:
    TORCHATTACKS_AVAILABLE = False


@torch.no_grad()
def _accuracy(model, x, y):
    out = model(x)
    return (out.argmax(1) == y).float().mean().item()


def fgsm_manual(model, x, y, eps, criterion):
    x = x.clone().detach().requires_grad_(True)
    with torch.enable_grad():
        loss = criterion(model(x), y)
        grad = torch.autograd.grad(loss, x)[0]
    return (x + eps * grad.sign()).detach().clamp(0, 1)


def pgd_manual(model, x, y, eps, alpha, steps, criterion, random_start=True):
    x_orig = x.clone().detach()
    if random_start:
        x = x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)
        x = x.clamp(0, 1)
    else:
        x = x_orig.clone()
    for _ in range(steps):
        x = x.clone().detach().requires_grad_(True)
        with torch.enable_grad():
            loss = criterion(model(x), y)
            grad = torch.autograd.grad(loss, x)[0]
        x = x.detach() + alpha * grad.sign()
        x = torch.max(torch.min(x, x_orig + eps), x_orig - eps).clamp(0, 1)
    return x.detach()


def evaluate_attack(model, attack_fn, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(x, y)
        with torch.no_grad():
            out = model(x_adv)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def make_fgsm(model, eps: float, criterion=None):
    if TORCHATTACKS_AVAILABLE:
        atk = torchattacks.FGSM(model, eps=eps)
        return lambda x, y: atk(x, y)
    import torch.nn as nn
    crit = criterion or nn.CrossEntropyLoss()
    return lambda x, y: fgsm_manual(model, x, y, eps, crit)


def make_pgd(model, eps: float, steps: int = 20, criterion=None):
    alpha = eps / steps * 2.5  # standard heuristic step size, matches original notebook
    if TORCHATTACKS_AVAILABLE:
        atk = torchattacks.PGD(model, eps=eps, alpha=alpha, steps=steps)
        return lambda x, y: atk(x, y)
    import torch.nn as nn
    crit = criterion or nn.CrossEntropyLoss()
    return lambda x, y: pgd_manual(model, x, y, eps, alpha, steps, crit)
