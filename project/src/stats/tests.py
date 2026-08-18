"""Paired t-test, Wilcoxon signed-rank, Cohen's d + 95% CI, BCa bootstrap 95% CI,
Holm-Bonferroni correction. Every headline comparison in E5 reports the full battery."""
from __future__ import annotations

import numpy as np
from scipy import stats as sstats


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Cohen's d = mean(diff) / std(diff)."""
    diff = np.asarray(b) - np.asarray(a)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 1e-12 else 0.0


def cohens_d_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Bootstrap 95% CI on Cohen's d (paired)."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    rng = np.random.default_rng(seed)
    point = cohens_d_paired(a, b)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = cohens_d_paired(a[idx], b[idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def bca_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_resamples: int = 10000,
                      seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """BCa (bias-corrected and accelerated) bootstrap 95% CI on the mean of (b - a)."""
    a, b = np.asarray(a), np.asarray(b)
    diff = b - a
    res = sstats.bootstrap(
        (diff,), np.mean, n_resamples=n_resamples, confidence_level=1 - alpha,
        method="BCa", random_state=seed,
    )
    return float(diff.mean()), float(res.confidence_interval.low), float(res.confidence_interval.high)


def compare(a: np.ndarray, b: np.ndarray, n_bootstrap: int = 10000, seed: int = 0) -> dict:
    """Full battery for one headline comparison (a=baseline/scratch, b=treatment/pretrained).
    Returns paired t, Wilcoxon, Cohen's d + CI, BCa bootstrap CI on mean diff, n."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    result = {"n": n, "mean_a": float(a.mean()), "mean_b": float(b.mean()),
              "mean_diff": float((b - a).mean())}

    if n < 2:
        result.update({"note": "n<2, statistical tests skipped"})
        return result

    t, p_t = sstats.ttest_rel(b, a)
    result["paired_t"] = float(t)
    result["paired_t_p"] = float(p_t)

    try:
        w, p_w = sstats.wilcoxon(b, a)
        result["wilcoxon_w"] = float(w)
        result["wilcoxon_p"] = float(p_w)
    except ValueError:
        # all-zero differences or n too small
        result["wilcoxon_w"] = None
        result["wilcoxon_p"] = None

    d_point, d_lo, d_hi = cohens_d_ci(a, b, n_boot=min(n_bootstrap, 2000), seed=seed)
    result["cohens_d"] = d_point
    result["cohens_d_ci_low"] = d_lo
    result["cohens_d_ci_high"] = d_hi

    if n >= 2:
        try:
            _, bca_lo, bca_hi = bca_bootstrap_ci(a, b, n_resamples=n_bootstrap, seed=seed)
            result["bca_ci_low"] = bca_lo
            result["bca_ci_high"] = bca_hi
        except Exception as e:
            result["bca_ci_low"] = None
            result["bca_ci_high"] = None
            result["bca_error"] = str(e)

    return result


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down correction. Returns adjusted p-values in the ORIGINAL
    input order (not sorted)."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (n - rank) * pvals[idx]
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted.tolist()
