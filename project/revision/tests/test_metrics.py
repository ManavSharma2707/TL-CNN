"""Unit tests of revcore.metrics on synthetic logits (S03): calibration of a perfectly calibrated
synthetic model, symmetric AUROC, temperature recovery, agreement with scikit-learn references."""
import os
import sys

import numpy as np
import pytest

REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REV)

from revcore import metrics as M  # noqa: E402


def calibrated_problem(n=200_000, c=10, scale=3.0, seed=0):
    """Logits g ~ N(0, scale^2); labels drawn from softmax(g) => the model is perfectly calibrated."""
    rng = np.random.default_rng(seed)
    g = rng.normal(0, scale, size=(n, c))
    p = M.softmax(g)
    u = rng.random(n)[:, None]
    y = (p.cumsum(1) < u).sum(1).clip(0, c - 1)
    return g, y


def test_ece_of_calibrated_model_is_near_zero():
    g, y = calibrated_problem()
    probs = M.softmax(g)
    m = M.cell_metrics(probs=probs, labels=y)
    assert m['ece15'] < 0.006 and m['adaece15'] < 0.006
    assert m['dece_l2'] < 0.01
    # an over-confident model (logits x2) is clearly miscalibrated
    over = M.cell_metrics(logits=2.0 * g, labels=y)
    assert over['ece15'] > 0.05 and over['dece_l2'] > 0.05


def test_ece_known_value_and_v1_compat_quirk():
    conf = np.array([0.95, 0.95, 0.95, 0.95, 1.0])
    hit = np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    # revision binning counts conf == 1.0 (last bin closed); v1 drops that sample
    assert M.ece(conf, hit) == pytest.approx(4 / 5 * abs(0.95 - 0.75) + 1 / 5 * abs(1.0 - 1.0))
    assert M.ece(conf, hit, v1_compat=True) == pytest.approx(4 / 5 * abs(0.95 - 0.75))


def test_debiased_ece_removes_small_sample_bias():
    rng = np.random.default_rng(1)
    n = 300
    biased, debiased = [], []
    for _ in range(300):
        conf = rng.uniform(0.5, 1.0, n)
        hit = (rng.random(n) < conf).astype(float)          # calibrated by construction
        biased.append(M.adaptive_ece(conf, hit, 15))
        debiased.append(M.debiased_l2_ece(conf, hit, 15))
    assert np.mean(biased) > 0.03          # plug-in ECE is biased upwards at n = 300
    assert np.mean(debiased) < np.mean(biased) / 2


def test_auroc_symmetric_and_extremes():
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000)
    b = rng.normal(size=5000)
    assert M.auroc(a, b) == pytest.approx(0.5, abs=0.02)
    assert M.auroc(a, a) == pytest.approx(0.5)                # identical distributions, ties: exactly 1/2
    assert M.auroc(a + 100, a) == 1.0 and M.auroc(a, a + 100) == 0.0
    assert M.auroc(a, b) + M.auroc(b, a) == pytest.approx(1.0)


def test_auroc_and_ap_match_sklearn():
    sk = pytest.importorskip('sklearn.metrics')
    rng = np.random.default_rng(3)
    pos = np.round(rng.normal(1.0, 1.0, 700), 1)               # rounding creates ties
    neg = np.round(rng.normal(0.0, 1.0, 1300), 1)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    assert M.auroc(pos, neg) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-12)
    assert M.average_precision(pos, neg) == pytest.approx(sk.average_precision_score(y, s), abs=1e-12)
    assert M.average_precision(-neg, -pos) == pytest.approx(sk.average_precision_score(1 - y, -s), abs=1e-12)


def test_fpr_at_95_uses_the_id_threshold():
    id_s = np.arange(1000.0)                     # 0..999: 'lower' 5th percentile = 49 => 951 of 1000 (>= 95 %) accepted
    ood = np.array([10.0, 48.0, 49.0, 60.0, 900.0])
    assert M.fpr_at_tpr(id_s, ood) == pytest.approx(3 / 5)
    # identical ID/OOD distributions: FPR ~ 1 - 0.95 ... = 0.95 of OOD accepted
    rng = np.random.default_rng(4)
    x = rng.normal(size=20000)
    assert M.fpr_at_tpr(x, rng.normal(size=20000)) == pytest.approx(0.95, abs=0.01)


def test_ood_metrics_sanity_and_self_comparison():
    g, y = calibrated_problem(n=20000)
    self_cmp = M.ood_metrics(g, g, 'msp')
    assert self_cmp['auroc'] == pytest.approx(0.5)         # a model against itself (ties => 1/2)
    rng = np.random.default_rng(5)
    flat = rng.normal(0, 0.1, size=(20000, 10))               # near-uniform softmax = low confidence
    far = M.ood_metrics(g, flat, 'msp')
    assert far['auroc'] > 0.95 and far['fpr95'] < 0.1
    assert set(M.ood_scores(g)) == {'msp', 'energy', 'maxlogit'}


@pytest.mark.parametrize('T_true', [0.6, 1.0, 2.5])
def test_temperature_scaling_recovers_known_T(T_true):
    g, y = calibrated_problem(n=200_000, scale=2.0, seed=7)
    logits = g * T_true            # model logits are the calibrated ones scaled by T_true
    T = M.fit_temperature(logits, y)
    assert T == pytest.approx(T_true, rel=0.02)
    assert M.nll(logits, y, T) <= M.nll(logits, y, 1.0) + 1e-12


def test_ts_halves_are_disjoint_fixed_and_never_fit_and_eval_on_same_images():
    h1, h2 = M.half_split(10000)
    assert len(h1) == len(h2) == 5000 and not set(h1) & set(h2) and len(set(h1) | set(h2)) == 10000
    h1b, h2b = M.half_split(10000)
    assert (h1 == h1b).all() and (h2 == h2b).all()           # keyed, reproducible
    g, y = calibrated_problem(n=20000, scale=2.0, seed=8)
    t1, t2 = M.ts_oracle_temperatures(g * 1.7, y)
    assert t1 == pytest.approx(1.7, rel=0.05) and t2 == pytest.approx(1.7, rel=0.05)
    scaled = M.apply_half_temperatures(g * 1.7, len(y), t1, t2)
    h1, h2 = M.half_split(len(y))
    assert np.allclose(scaled[h2], g[h2] * 1.7 / t1) and np.allclose(scaled[h1], g[h1] * 1.7 / t2)


def test_ts_loco_uses_other_corruptions_only():
    g, y = calibrated_problem(n=10000, scale=2.0, seed=9)
    cells = {'a': [g * 2.0], 'b': [g * 2.0], 'target': [g * 5.0]}
    t1, t2 = M.ts_loco_temperatures(cells, y, 'target')
    assert t1 == pytest.approx(2.0, rel=0.05) and t2 == pytest.approx(2.0, rel=0.05)   # target excluded from the fit
    with pytest.raises(KeyError):
        M.ts_loco_temperatures(cells, y, 'nope')


def test_cell_metrics_columns_and_values():
    rng = np.random.default_rng(10)
    n, c = 4000, 10
    logits = rng.normal(size=(n, c))
    y = rng.integers(0, c, n)
    logits[np.arange(n), y] += 3.0
    m = M.cell_metrics(logits=logits, labels=y)
    assert set(m) == {'n', 'acc', 'top5', 'ece15', 'adaece15', 'dece_l2', 'nll', 'brier', 'conf_wrong',
                      'conf_right', 'aurc', 'acc_cov80'}
    assert m['acc'] == pytest.approx(100 * (logits.argmax(1) == y).mean())
    assert m['top5'] >= m['acc'] and m['acc_cov80'] >= m['acc'] - 1e-9     # confident samples are more accurate
    assert 0 < m['aurc'] < 1 and m['conf_right'] > m['conf_wrong']
    assert m['nll'] == pytest.approx(-np.log(M.softmax(logits)[np.arange(n), y]).mean())
    # a stored fp32 argmax overrides the (possibly tied) fp16 argmax
    pred = np.zeros(n, dtype=np.int64)
    assert M.cell_metrics(logits=logits, labels=y, pred=pred)['acc'] == pytest.approx(100 * (y == 0).mean())


def test_brier_nll_known_values():
    p = np.array([[0.7, 0.3], [0.2, 0.8]])
    y = np.array([0, 1])
    assert M.brier(p, y) == pytest.approx(((0.3 ** 2 + 0.3 ** 2) + (0.2 ** 2 + 0.2 ** 2)) / 2)
    logits = np.log(p)
    assert M.nll(logits, y) == pytest.approx(-(np.log(0.7) + np.log(0.8)) / 2)


def test_aurc_extremes_and_coverage():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    perfect = np.array([1.0, 1.0, 0.0, 0.0])               # confidence ranks correct first
    worst = np.array([0.0, 0.0, 1.0, 1.0])
    assert M.aurc(conf, perfect) < M.aurc(conf, worst)
    assert M.aurc(conf, perfect) == pytest.approx(np.mean([0, 0, 1 / 3, 2 / 4]))
    assert M.acc_at_coverage(conf, perfect, 0.5) == 100.0


def test_corruption_error_and_relative_mce_definitions():
    ce_pre = {'a': 0.1, 'b': 0.4}
    ce_scr = {'a': 0.2, 'b': 0.5}
    assert M.corruption_error([0.9, 0.7]) == pytest.approx(0.2)
    assert M.mce(ce_pre) == pytest.approx(0.25)
    r = M.relative_mce(ce_pre, ce_scr)
    assert r['meanratio'] == pytest.approx((0.5 + 0.8) / 2) and r['ratiomeans'] == pytest.approx(0.25 / 0.35)


def test_ensemble_and_masked_accuracy():
    a = np.log(np.array([[0.9, 0.1], [0.4, 0.6]]))
    b = np.log(np.array([[0.1, 0.9], [0.4, 0.6]]))
    ens = M.ensemble_probs([a, b])
    assert np.allclose(ens, [[0.5, 0.5], [0.4, 0.6]])
    logits = np.zeros((2, 10))
    logits[0, 0] = 5.0          # airplane would win unmasked, but it is not an ExDark class
    logits[0, 3] = 1.0
    logits[1, 8] = 2.0
    assert M.masked_accuracy(logits, np.array([3, 8])) == 100.0
    assert M.accuracy(logits, np.array([3, 8])) == 50.0
