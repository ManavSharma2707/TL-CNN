"""Evaluation helpers. evaluate_clean / evaluate_under_corruption have v1 (cell 9) semantics."""
import torch

from .transforms import normalize_batch


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def evaluate_clean(model, loader, device=None, num_classes=10):
    device = device or get_device()
    model.eval()
    correct1, correct5, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        top5 = out.topk(min(5, out.size(1)), dim=1).indices
        pred1 = out.argmax(1)
        correct1 += (pred1 == y).sum().item()
        correct5 += sum(y[i].item() in top5[i].tolist() for i in range(len(y)))
        total += y.size(0)
    return {'top1_acc': correct1 / total, 'top5_acc': correct5 / total, 'n': total}


@torch.no_grad()
def evaluate_under_corruption(model, raw_loader, corruption_fn, device=None, n_batches=None):
    device = device or get_device()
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
