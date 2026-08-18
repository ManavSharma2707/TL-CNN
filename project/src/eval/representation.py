"""Linear CKA, linear probe, Davies-Bouldin (Eq. 5), embedding extraction."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import davies_bouldin_score


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centred Kernel Alignment (Kornblith et al. 2019). X, Y: (n, d). Returns [0,1].

    Uses the FEATURE-space covariance matrices (X.T @ X, shape d x d), not the
    sample-space Gram matrices (X @ X.T, shape n x n) -- these are NOT
    interchangeable. The linear-kernel HSIC shortcut is
        HSIC(K_X, K_Y) = trace(K_X K_Y) = ||X^T Y||_F^2   (feature covariance, d x d)
    which is a different quantity from ||X Y^T||_F^2 (the n x n cross-Gram matrix's
    squared Frobenius norm) despite the superficially similar shape. Using the
    wrong one silently produces a real number in [0,1] that LOOKS plausible but is
    not CKA -- caught by tests/test_metrics.py::test_linear_cka_orthogonal_random_low,
    which failed at ~0.87 for unrelated random features before this fix (expected
    near 0)."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    XtX, YtY, XtY = X.T @ X, Y.T @ Y, X.T @ Y
    num = np.linalg.norm(XtY, "fro") ** 2
    denom = np.linalg.norm(XtX, "fro") * np.linalg.norm(YtY, "fro")
    return float(num / (denom + 1e-10))


@torch.no_grad()
def get_layer_reps(model: nn.Module, loader, device, max_n: int = 500) -> dict[str, np.ndarray]:
    """Activation after each Conv2d layer, globally average-pooled."""
    reps: dict[str, np.ndarray] = {}
    hooks = []
    seen = [0]

    def make_hook(name):
        def fn(mod, inp, out):
            if seen[0] < max_n:
                pooled = F.adaptive_avg_pool2d(out, 1).flatten(1) if out.dim() == 4 else out
                arr = pooled.detach().cpu().float().numpy()
                reps[name] = arr if name not in reps else np.concatenate([reps[name], arr], axis=0)
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    model.eval()
    for x, _ in loader:
        if seen[0] >= max_n:
            break
        model(x.to(device))
        seen[0] += x.size(0)
    for h in hooks:
        h.remove()
    return {k: v[:max_n] for k, v in reps.items()}


@torch.no_grad()
def extract_embeddings(model: nn.Module, target_layer: nn.Module, loader, device, max_n: int = 2000):
    """Penultimate-layer embeddings (global-avg-pooled activation of `target_layer`)."""
    feats, labels = [], []

    def hook(module, inp, out):
        pooled = F.adaptive_avg_pool2d(out, 1).flatten(1) if out.dim() == 4 else out
        feats.append(pooled.detach().cpu())

    handle = target_layer.register_forward_hook(hook)
    model.eval()
    n_seen = 0
    for x, y in loader:
        if n_seen >= max_n:
            break
        model(x.to(device))
        labels.append(y)
        n_seen += x.size(0)
    handle.remove()
    embeddings = torch.cat(feats, dim=0)[:max_n].numpy()
    labels = torch.cat(labels, dim=0)[:max_n].numpy()
    return embeddings, labels


def davies_bouldin(embeddings: np.ndarray, labels: np.ndarray) -> float:
    return float(davies_bouldin_score(embeddings, labels))


def linear_probe(model: nn.Module, head_params, train_loader, val_loader, device,
                  epochs: int = 6, lr: float = 1e-3) -> float:
    """Freezes everything except `head_params`, trains for `epochs`, returns best
    val accuracy. Caller is responsible for freezing the backbone beforehand and
    passing only the head's parameters here."""
    opt = torch.optim.Adam(head_params, lr=lr)
    crit = nn.CrossEntropyLoss()
    best_acc = 0.0
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.size(0)
        best_acc = max(best_acc, correct / total)
    return best_acc
