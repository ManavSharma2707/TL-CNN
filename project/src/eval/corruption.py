"""CE, mCE, rel-mCE (Eq. 1-2), and the degradation-slope metric (Experiment D)."""
from __future__ import annotations

import numpy as np
from scipy.stats import linregress


def compute_ce_and_mce(per_model_acc: dict[str, list[float]],
                        baseline_acc: dict[str, list[float]] | None = None):
    """per_model_acc: dict[corruption] -> list of accuracies across severities.
    CE_c = 1 - mean_severity(acc). mCE = mean_c(CE_c).
    If baseline_acc given: rel_mCE = mean_c( CE_c / CE_c_baseline ) (Eq. 2)."""
    ce_per_corruption = {c: 1.0 - float(np.mean(accs)) for c, accs in per_model_acc.items()}
    mce = float(np.mean(list(ce_per_corruption.values())))
    rel_mce = None
    if baseline_acc is not None:
        rel_ces = []
        for c in per_model_acc:
            base_ce = 1.0 - float(np.mean(baseline_acc[c]))
            rel_ces.append(ce_per_corruption[c] / max(base_ce, 1e-6))
        rel_mce = float(np.mean(rel_ces))
    return ce_per_corruption, mce, rel_mce


def degradation_slope(accs_by_severity: list[float], severities: list[int] | None = None) -> float:
    """Linear regression slope of accuracy vs severity (Experiment D). Less negative
    = degrades more slowly = more sustained robustness."""
    severities = severities or list(range(1, len(accs_by_severity) + 1))
    slope, *_ = linregress(severities, accs_by_severity)
    return float(slope)
