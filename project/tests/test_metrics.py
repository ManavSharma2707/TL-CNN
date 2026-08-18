"""CE/mCE, ECE, Davies-Bouldin, CKA against small hand-computed cases."""
import numpy as np
import torch

from src.eval.calibration import compute_ece
from src.eval.corruption import compute_ce_and_mce, degradation_slope
from src.eval.representation import davies_bouldin, linear_cka
from src.stats.tests import bca_bootstrap_ci, cohens_d_paired, compare, holm_bonferroni


def test_ce_and_mce_hand_computed():
    per_model = {"a": [0.9, 0.8], "b": [0.6, 0.4]}
    ce, mce, rel = compute_ce_and_mce(per_model)
    assert abs(ce["a"] - (1 - 0.85)) < 1e-9
    assert abs(ce["b"] - (1 - 0.5)) < 1e-9
    assert abs(mce - np.mean([0.15, 0.5])) < 1e-9
    assert rel is None


def test_rel_mce_hand_computed():
    baseline = {"a": [0.5, 0.5], "b": [0.5, 0.5]}  # CE=0.5 each
    model = {"a": [0.75, 0.75], "b": [0.25, 0.25]}  # CE=0.25 and 0.75
    _, _, rel = compute_ce_and_mce(model, baseline_acc=baseline)
    # rel_ce_a = 0.25/0.5=0.5, rel_ce_b = 0.75/0.5=1.5 -> mean = 1.0
    assert abs(rel - 1.0) < 1e-9


def test_degradation_slope_perfect_line():
    accs = [0.9, 0.8, 0.7, 0.6, 0.5]  # slope -0.1 per severity step
    slope = degradation_slope(accs)
    assert abs(slope - (-0.1)) < 1e-9


def test_ece_perfect_calibration():
    torch.manual_seed(0)
    n = 1000
    labels = torch.randint(0, 2, (n,))
    logits = torch.zeros(n, 2)
    logits[torch.arange(n), labels] = 10.0  # near-certain, always correct
    ece, bins = compute_ece(logits, labels, n_bins=10)
    assert ece < 0.05


def test_ece_worst_case_confident_wrong():
    n = 200
    labels = torch.zeros(n, dtype=torch.long)
    logits = torch.zeros(n, 2)
    logits[:, 1] = 10.0  # always confidently predicts class 1, always wrong
    ece, bins = compute_ece(logits, labels, n_bins=10)
    assert ece > 0.9  # confidence ~1.0, accuracy 0.0 -> ECE ~1.0


def test_davies_bouldin_well_separated():
    rng = np.random.default_rng(0)
    cluster_a = rng.normal(loc=[0, 0], scale=0.1, size=(50, 2))
    cluster_b = rng.normal(loc=[10, 10], scale=0.1, size=(50, 2))
    emb = np.concatenate([cluster_a, cluster_b])
    labels = np.array([0] * 50 + [1] * 50)
    db = davies_bouldin(emb, labels)
    assert db < 0.1  # very well separated -> near-zero DB


def test_linear_cka_identical_representations():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 16))
    score = linear_cka(X, X.copy())
    assert abs(score - 1.0) < 1e-6


def test_linear_cka_orthogonal_random_low():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 32))
    Y = rng.normal(size=(200, 32))
    score = linear_cka(X, Y)
    assert 0.0 <= score < 0.3  # unrelated random reps -> low similarity


def test_cohens_d_paired_hand_computed():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 3.0, 4.0])  # diff always +1, sd(diff)=0 -> degenerate handled
    d = cohens_d_paired(a, b)
    assert d == 0.0  # zero-variance diff guarded, returns 0.0 not inf/nan


def test_holm_bonferroni_monotonic_and_bounded():
    pvals = [0.001, 0.01, 0.2, 0.5, 0.8]
    adj = holm_bonferroni(pvals)
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert all(adj[i] >= pvals[i] for i in range(len(pvals)))


def test_compare_battery_returns_all_fields():
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, 0.05, size=10)
    b = a + 0.1  # consistent improvement
    result = compare(a, b, n_bootstrap=200, seed=0)
    for key in ["paired_t", "paired_t_p", "wilcoxon_p", "cohens_d",
                "cohens_d_ci_low", "cohens_d_ci_high", "bca_ci_low", "bca_ci_high"]:
        assert key in result
    assert result["mean_diff"] > 0
