"""S10: the X2 statistics battery against scipy references, known values, simulated data and the crossover estimator."""
import os
import sys

import numpy as np
import pytest
from scipy import stats as sps

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)

from revcore import stats  # noqa: E402


# ------------------------------------------------------------------------------------ paired tests
def test_paired_t_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 10), rng.normal(0.4, 1, 10)
    t, p = stats.paired_t(a - b)
    ref = sps.ttest_rel(a, b)
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)


def test_paired_t_zero_variance():
    assert stats.paired_t(np.full(5, 2.0)) == (float('inf'), 0.0)
    assert stats.paired_t(np.zeros(5)) == (0.0, 1.0)


@pytest.mark.parametrize('n', [3, 5, 8, 10])
def test_wilcoxon_exact_matches_scipy_without_ties(n):
    rng = np.random.default_rng(n)
    d = rng.normal(0.3, 1.0, n)
    ref = sps.wilcoxon(d, method='exact')
    w, p, used = stats.wilcoxon_exact(d)
    assert used == n and p == pytest.approx(ref.pvalue, abs=1e-12)
    assert w == pytest.approx(float(sps.rankdata(np.abs(d))[d > 0].sum()))


def test_wilcoxon_minimum_p_values():
    # all ten differences positive: p = 2 / 2^10 = 0.001953125; three positive: 0.25 (not informative)
    assert stats.wilcoxon_exact(np.arange(1, 11))[1] == pytest.approx(2 / 1024)
    assert stats.wilcoxon_exact(np.array([1.0, 2.0, 3.0]))[1] == pytest.approx(0.25)
    assert stats.min_possible_wilcoxon_p(10) == pytest.approx(0.001953125)


def test_wilcoxon_handles_zeros_and_ties():
    w, p, used = stats.wilcoxon_exact(np.array([0.0, 1.0, 1.0, -2.0, 3.0, 3.0, 4.0]))
    assert used == 6 and 0.0 < p <= 1.0
    assert stats.wilcoxon_exact(np.zeros(4)) == (0.0, 1.0, 0)


def test_wilcoxon_is_symmetric_in_sign():
    d = np.array([0.5, -1.2, 2.2, 3.1, -0.4, 1.7])
    assert stats.wilcoxon_exact(d)[1] == pytest.approx(stats.wilcoxon_exact(-d)[1])


# -------------------------------------------------------------------------------------- effect size
def test_dz_ci_covers_the_truth_and_contains_the_estimate():
    rng = np.random.default_rng(3)
    hits, trials = 0, 400
    for _ in range(trials):
        d = rng.normal(0.8, 1.0, 10)                       # true d_z = 0.8
        dz = d.mean() / d.std(ddof=1)
        lo, hi = stats.dz_ci(dz, 10)
        assert lo < dz < hi
        hits += lo <= 0.8 <= hi
    assert 0.92 <= hits / trials <= 0.98                  # nominal 95 %


def test_dz_ci_inverts_the_noncentral_t():
    lo, hi = stats.dz_ci(1.2, 10)
    t_obs = 1.2 * np.sqrt(10)
    assert sps.nct.cdf(t_obs, 9, lo * np.sqrt(10)) == pytest.approx(0.975, abs=1e-6)
    assert sps.nct.cdf(t_obs, 9, hi * np.sqrt(10)) == pytest.approx(0.025, abs=1e-6)


def test_hedges_g_shrinks_towards_zero():
    assert stats.hedges_g(1.0, 10) == pytest.approx(1.0 * (1 - 3 / (4 * 9 - 1)))
    assert 0 < stats.hedges_g(1.0, 3) < stats.hedges_g(1.0, 30) < 1.0


def test_min_detectable_dz_is_the_power_08_point():
    n = 10
    dz = stats.min_detectable_dz(n)
    tcrit = sps.t.ppf(0.975, n - 1)
    ncp = dz * np.sqrt(n)
    assert sps.nct.sf(tcrit, n - 1, ncp) + sps.nct.cdf(-tcrit, n - 1, ncp) == pytest.approx(0.8, abs=1e-6)
    assert 0.9 < dz < 1.1                                     # the textbook value for n = 10 is about 1.0
    assert stats.min_detectable_dz(3) > stats.min_detectable_dz(10) > stats.min_detectable_dz(40)


def test_paired_summary_columns_and_zero_variance():
    rng = np.random.default_rng(1)
    a, b = rng.normal(10, 1, 10), rng.normal(8, 1, 10)
    r = stats.paired_summary(a, b, B=2000, rng=np.random.default_rng(0))
    assert r['n_seeds'] == 10 and r['mean_diff'] == pytest.approx((a - b).mean()) and r['wilcoxon_informative']
    assert r['bca_lo'] < r['mean_diff'] < r['bca_hi'] and r['dz_ci_lo'] < r['dz'] < r['dz_ci_hi']
    assert len(r['per_seed_diffs']) == 10
    z = stats.paired_summary(np.full(10, 5.0), np.full(10, 4.0), B=100)
    assert z['dz'] == float('inf') and np.isnan(z['dz_ci_lo']) and z['bca_lo'] == z['bca_hi'] == 1.0
    three = stats.paired_summary(np.array([3.0, 4, 5]), np.array([1.0, 2, 2.5]), B=100)
    assert not three['wilcoxon_informative'] and three['p_w'] == pytest.approx(0.25)


def test_bca_ci_is_close_to_the_t_interval_for_normal_data():
    rng = np.random.default_rng(5)
    x = rng.normal(2.0, 1.0, 40)
    lo, hi = stats.bca_ci(x, B=8000, rng=np.random.default_rng(1))
    t_lo, t_hi = sps.t.interval(0.95, 39, loc=x.mean(), scale=sps.sem(x))
    assert lo == pytest.approx(t_lo, abs=0.08) and hi == pytest.approx(t_hi, abs=0.08)


# ---------------------------------------------------------------------------------- multiplicity
def test_holm_known_values_and_monotonicity():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    got = stats.holm(p)
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> running max 0.02, 0.03, 0.06, 0.06
    assert got == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert (got >= p).all() and (got <= 1).all()


def test_holm_matches_statsmodels_and_ignores_nan():
    sm = pytest.importorskip('statsmodels.stats.multitest')
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 0.2, 15)
    assert stats.holm(p) == pytest.approx(sm.multipletests(p, method='holm')[1])
    q = np.array([0.01, np.nan, 0.02])
    out = stats.holm(q)
    assert np.isnan(out[1]) and out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.02)


def test_tost_accepts_a_tiny_difference_and_rejects_a_large_one():
    rng = np.random.default_rng(4)
    small = rng.normal(0.05, 0.2, 10)
    big = rng.normal(1.5, 0.2, 10)
    assert stats.tost_paired(small, 1.0) < 0.05
    assert stats.tost_paired(big, 1.0) > 0.5


# --------------------------------------------------------------------------------------- McNemar
def test_mcnemar_exact_known_values():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(5, 5) == pytest.approx(1.0)
    assert stats.mcnemar_exact(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert stats.mcnemar_exact(3, 9) == pytest.approx(stats.mcnemar_exact(9, 3))


def test_fisher_combine_matches_scipy():
    p = [0.2, 0.03, 0.5, 0.01]
    ref = sps.combine_pvalues(p, method='fisher')[1]
    assert stats.fisher_combine(p) == pytest.approx(ref)
    assert stats.fisher_combine([0.0, 0.5]) < 1e-100
    assert np.isnan(stats.fisher_combine([]))


# ------------------------------------------------------------------ the hierarchical bootstrap
def test_image_counts_and_seed_counts_are_multinomial_draws():
    c = stats.image_counts(np.random.default_rng(0), 50, 200)
    assert c.shape == (200, 50) and (c.sum(1) == 50).all()
    assert c.mean() == pytest.approx(1.0) and c.var(axis=0).mean() == pytest.approx(1 - 1 / 50, abs=0.15)
    s = stats.seed_counts(np.random.default_rng(1), 10, 100)
    assert (s.sum(1) == 10).all()


def test_image_boot_mean_is_the_weighted_mean():
    rng = np.random.default_rng(0)
    v = rng.integers(0, 2, (3, 4, 30)).astype(np.float32)
    c = stats.image_counts(rng, 30, 40)
    got = stats.image_boot_mean(v, c)
    ref = np.einsum('bn,mun->mub', c, v) / 30
    assert got.shape == (3, 4, 40) and got == pytest.approx(ref, abs=1e-5)


def test_seed_combine_with_identity_draw_gives_the_seed_means():
    rng = np.random.default_rng(0)
    pre, scr = rng.normal(size=(5, 7, 3)), rng.normal(size=(5, 7, 3))            # [S, U, B]
    ones = np.ones((3, 5))
    a, b = stats.seed_combine(pre, scr, ones)
    assert a == pytest.approx(pre.mean(0)) and b == pytest.approx(scr.mean(0))


def test_hierarchical_bootstrap_coverage_on_simulated_data():
    """Simulated two-way design: seeds and images both random. The 95 % hierarchical interval of the mean difference of
    accuracies must cover the superpopulation difference about as often as nominal (the one-way image bootstrap alone, which
    ignores the seed variance, must cover clearly less)."""
    n_img, n_seed, B, reps = 400, 6, 400, 120
    truth = 0.10
    rng = np.random.default_rng(7)
    hit_h = hit_img = 0
    for r in range(reps):
        p_img = rng.uniform(0.3, 0.9, n_img)                                      # per-image difficulty (shared by regimes)
        seed_eff = rng.normal(0, 0.05, n_seed)                                    # per-seed shift of the pretrained arm
        pre = rng.random((n_seed, n_img)) < np.clip(p_img + truth + seed_eff[:, None], 0, 1)
        scr = rng.random((n_seed, n_img)) < p_img
        rr = np.random.default_rng(r)
        counts = stats.image_counts(rr, n_img, B)
        sc = stats.seed_counts(rr, n_seed, B)
        s_pre = stats.image_boot_mean(pre[:, None, :].astype(np.float32), counts)[:, 0]          # [S, B]
        s_scr = stats.image_boot_mean(scr[:, None, :].astype(np.float32), counts)[:, 0]
        a, b = stats.seed_combine(s_pre, s_scr, sc)
        lo, hi = stats.percentile_ci(a - b)
        hit_h += lo <= truth <= hi
        d_img = (counts @ (pre.mean(0) - scr.mean(0)).astype(np.float32)) / n_img                # images only
        lo, hi = np.quantile(d_img, [0.025, 0.975])
        hit_img += lo <= truth <= hi
    assert 0.88 <= hit_h / reps <= 0.995
    assert hit_img / reps < hit_h / reps


def test_percentile_ci_shape_and_order():
    lo, hi = stats.percentile_ci(np.random.default_rng(0).normal(size=(3, 1000)))
    assert lo.shape == (3,) and (lo < hi).all()


# -------------------------------------------------------------------------------------- crossover
def test_crossover_linear_interpolation_and_flags():
    x = np.array([1, 2, 3, 5, 8, 10], dtype=float)
    d = np.array([-10, -6, -2, 2, 6, 8], dtype=float)
    q, multi, cens = stats.crossover(x, d)
    assert q == pytest.approx(4.0) and not multi and cens == ''
    q, multi, cens = stats.crossover(x, np.array([-10, -2, 3, -1, 4, 6.0]))
    assert multi and q == pytest.approx(2 + 2 / 5)
    assert stats.crossover(x, np.array([1, 2, 3, 4, 5, 6.0]))[2] == '<min'
    assert stats.crossover(x, -np.ones(6))[2] == '>max'
    with pytest.raises(ValueError):
        stats.crossover(x, d[:3])


def test_crossover_recovers_a_known_crossing_from_noisy_seeds():
    q_true = 12.0
    grid = np.array(list(range(1, 31)) + list(range(35, 101, 5)), dtype=float)
    rng = np.random.default_rng(0)
    est = []
    for _ in range(50):
        d = 0.8 * np.log(grid / q_true) * 10 + rng.normal(0, 1.0, len(grid))
        est.append(stats.crossover(grid, d)[0])
    assert np.nanmedian(est) == pytest.approx(q_true, abs=1.5)


def test_crossover_many_equals_the_loop_version():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 10, 12))
    D = np.cumsum(rng.normal(0, 1, (12, 400)), axis=0) - 1.0
    D[3, :20] = 0.0                                       # exact zeros: sign 0 is not a flip
    D[0, 20:40] = np.abs(D[0, 20:40])                     # starts non-negative -> censored '<min'
    D[:, 40:60] = -np.abs(D[:, 40:60]) - 0.1              # never crosses -> censored '>max'
    star, multi, cens = stats.crossover_many(x, D)
    for r in range(D.shape[1]):
        s, m, c = stats.crossover(x, D[:, r])
        code = {'': 0, '<min': 1, '>max': 2}[c]
        assert cens[r] == code and bool(multi[r]) == m
        assert (np.isnan(star[r]) and np.isnan(s)) or star[r] == pytest.approx(s)
