"""Clean / corrupted top-1(-5) accuracy, per-class accuracy, confusion matrix."""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def evaluate_clean(model, loader, device, num_classes: int = 10) -> dict:
    model.eval()
    correct1, correct5, total = 0, 0, 0
    per_class_correct = np.zeros(num_classes)
    per_class_total = np.zeros(num_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        top5 = out.topk(min(5, out.size(1)), dim=1).indices
        pred1 = out.argmax(1)
        correct1 += (pred1 == y).sum().item()
        correct5 += sum(y[i].item() in top5[i].tolist() for i in range(len(y)))
        total += y.size(0)
        for yt, yp in zip(y.cpu().numpy(), pred1.cpu().numpy()):
            per_class_total[yt] += 1
            per_class_correct[yt] += int(yt == yp)
            confusion[yt, yp] += 1
    return {
        "top1_acc": correct1 / total,
        "top5_acc": correct5 / total,
        "per_class_acc": (per_class_correct / np.maximum(per_class_total, 1)).tolist(),
        "confusion_matrix": confusion.tolist(),
        "n": total,
    }


@torch.no_grad()
def evaluate_under_corruption(model, raw_loader, corruption_fn, device, n_batches=None) -> float:
    """raw_loader yields un-normalized [0,1] images; corruption_fn operates on raw
    pixels; normalises before the forward pass (mirrors training normalisation)."""
    from src.data.datasets import normalize_batch

    model.eval()
    correct, total = 0, 0
    for bi, (x, y) in enumerate(raw_loader):
        if n_batches is not None and bi >= n_batches:
            break
        x, y = x.to(device), y.to(device)
        x_corrupt = corruption_fn(x)
        x_norm = normalize_batch(x_corrupt)
        out = model(x_norm)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total
