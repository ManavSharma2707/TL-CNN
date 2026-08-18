"""MSP, energy score, AUROC, FPR95 (Hendrycks & Gimpel 2017; Liu et al. 2020).

NOTE (AUDIT.md sec 2): the FPR95 threshold is fit per-run on the in-distribution set
actually passed in, not a fixed global threshold. FPR95 values are only directly
comparable across models evaluated with the SAME id_loader in the same call.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def compute_ood_scores(model, id_loader, ood_loader, device) -> dict:
    model.eval()
    id_msp, id_energy, ood_msp, ood_energy = [], [], [], []
    for x, _ in id_loader:
        logits = model(x.to(device))
        id_msp.append(F.softmax(logits, dim=1).max(1).values.cpu().numpy())
        id_energy.append(-torch.logsumexp(logits, dim=1).cpu().numpy())
    for x, _ in ood_loader:
        logits = model(x.to(device))
        ood_msp.append(F.softmax(logits, dim=1).max(1).values.cpu().numpy())
        ood_energy.append(-torch.logsumexp(logits, dim=1).cpu().numpy())

    id_msp, ood_msp = np.concatenate(id_msp), np.concatenate(ood_msp)
    id_energy, ood_energy = np.concatenate(id_energy), np.concatenate(ood_energy)

    y_true = np.concatenate([np.ones(len(id_msp)), np.zeros(len(ood_msp))])
    auroc_msp = roc_auc_score(y_true, np.concatenate([id_msp, ood_msp]))
    thresh_msp = np.percentile(id_msp, 5)
    fpr95_msp = float((ood_msp >= thresh_msp).mean())

    auroc_energy = roc_auc_score(y_true, np.concatenate([-id_energy, -ood_energy]))
    thresh_energy = np.percentile(id_energy, 95)
    fpr95_energy = float((ood_energy <= thresh_energy).mean())

    return {
        "auroc_msp": float(auroc_msp), "fpr95_msp": fpr95_msp,
        "auroc_energy": float(auroc_energy), "fpr95_energy": fpr95_energy,
        "n_id": int(len(id_msp)), "n_ood": int(len(ood_msp)),
    }
