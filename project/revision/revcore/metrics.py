"""Offline metrics on logits / probabilities (ARCHITECTURE section 2, EXPERIMENTS X1, X3, X11).

Everything here is pure numpy / scipy and works on one (model, condition) cell at a time:
`logits` is [N, C] (any float dtype; computed in float64), `labels` int [N]. Where the bank
stores the argmax of the float32 logits (`pred`), pass it so accuracy is exactly the one the
GPU produced (float16 logits can tie where float32 logits do not).

Units follow RESULTS_SCHEMA: accuracies in percent (0-100); corruption errors, ECE family, NLL,
Brier, confidences, AURC and FPR as fractions.

Definitions that differ from the v1 notebooks (recorded as decisions in MEMORY):
  * ECE-15 uses equal-width bins [lo, hi) with the LAST bin closed, so confidence == 1.0 is
    counted (v1 dropped those samples). `ece(..., v1_compat=True)` reproduces v1 exactly.
  * FPR@95TPR uses ONE threshold per model (the 5th percentile of that model's ID scores, so
    95 % of ID samples are accepted) and applies it to every OOD set.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax as _softmax

from .seeding import deterministic_rng

N_BINS = 15
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
EXDARK_ALLOWED = [CIFAR10_CLASSES.index(c) for c in ('automobile', 'cat', 'dog', 'ship')]   # [1, 3, 5, 8]


# ------------------------------------------------------------------------------ basics
def softmax(logits, T=1.0):
    return _softmax(np.asarray(logits, dtype=np.float64) / float(T), axis=-1)


def predictions(logits, pred=None):
    return np.asarray(pred, dtype=np.int64) if pred is not None else np.asarray(logits).argmax(-1)


def accuracy(logits, labels, pred=None):
    """Top-1 accuracy in percent."""
    return 100.0 * float((predictions(logits, pred) == np.asarray(labels)).mean())


def top5_accuracy(logits, labels):
    z = np.asarray(logits, dtype=np.float64)
    k = min(5, z.shape[-1])
    top = np.argpartition(-z, k - 1, axis=-1)[:, :k]
    return 100.0 * float((top == np.asarray(labels)[:, None]).any(1).mean())


def masked_accuracy(logits, labels, allowed=EXDARK_ALLOWED):
    """Accuracy when only the classes in `allowed` may be predicted (ExDark 4-class masking)."""
    z = np.asarray(logits, dtype=np.float64)[:, allowed]
    return 100.0 * float((np.asarray(allowed)[z.argmax(1)] == np.asarray(labels)).mean())


def nll(logits, labels, T=1.0):
    z = np.asarray(logits, dtype=np.float64) / float(T)
    y = np.asarray(labels)
    return float((logsumexp(z, axis=1) - z[np.arange(len(y)), y]).mean())


def brier(probs, labels):
    p = np.asarray(probs, dtype=np.float64)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(p)), np.asarray(labels)] = 1.0
    return float(((p - onehot) ** 2).sum(1).mean())


# ---------------------------------------------------------------------- calibration family
def _conf_correct(probs, labels, pred=None):
    p = np.asarray(probs, dtype=np.float64)
    conf = p.max(1)
    hit = (predictions(p, pred) == np.asarray(labels)).astype(np.float64)
    return conf, hit


def ece(conf, hit, n_bins=N_BINS, v1_compat=False):
    """Equal-width ECE (top-label). Bins are [lo, hi); the last bin is closed unless v1_compat."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & ((conf < hi) if (v1_compat or b < n_bins - 1) else (conf <= hi))
        if m.any():
            total += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(total)


def _equal_mass_bins(conf, n_bins):
    order = np.argsort(conf, kind='stable')
    return np.array_split(order, n_bins)


def adaptive_ece(conf, hit, n_bins=N_BINS):
    n = len(conf)
    total = 0.0
    for idx in _equal_mass_bins(conf, n_bins):
        if len(idx):
            total += len(idx) / n * abs(conf[idx].mean() - hit[idx].mean())
    return float(total)


def debiased_l2_ece(conf, hit, n_bins=N_BINS):
    """Debiased top-label L2 calibration error (Kumar, Liang & Ma 2019, eq. for the plug-in
    estimator with the variance correction), equal-mass bins: sqrt(max(0, sum_b w_b [(p_b - y_b)^2
    - y_b (1 - y_b) / (n_b - 1)]))."""
    n = len(conf)
    total = 0.0
    for idx in _equal_mass_bins(conf, n_bins):
        nb = len(idx)
        if nb < 2:
            continue
        pb, yb = conf[idx].mean(), hit[idx].mean()
        total += nb / n * ((pb - yb) ** 2 - yb * (1.0 - yb) / (nb - 1))
    return float(np.sqrt(max(0.0, total)))


def reliability_bins(conf, hit, n_bins=N_BINS):
    """Rows (lo, hi, n, mean_conf, acc) of the equal-width reliability diagram (last bin closed)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & ((conf < hi) if b < n_bins - 1 else (conf <= hi))
        rows.append({'bin': b, 'lo': float(lo), 'hi': float(hi), 'n': int(m.sum()),
                     'mean_conf': float(conf[m].mean()) if m.any() else float('nan'),
                     'acc': float(hit[m].mean()) if m.any() else float('nan')})
    return rows


def aurc(conf, hit):
    """Area under the risk-coverage curve: mean over k = 1..N of the error rate among the k most
    confident samples (ties broken by index)."""
    order = np.argsort(-conf, kind='stable')
    err = 1.0 - hit[order]
    return float((np.cumsum(err) / np.arange(1, len(err) + 1)).mean())


def acc_at_coverage(conf, hit, coverage=0.8):
    """Accuracy (percent) among the ceil(coverage * N) most confident samples."""
    k = int(np.ceil(coverage * len(conf)))
    order = np.argsort(-conf, kind='stable')[:k]
    return 100.0 * float(hit[order].mean())


def cell_metrics(logits=None, labels=None, pred=None, probs=None, n_bins=N_BINS):
    """All per-cell metrics of X1 / X11 (accuracies in percent, the rest as fractions).
    Give `logits` (single model) or `probs` (ensembles / MC dropout, no NLL temperature)."""
    if probs is None:
        probs = softmax(logits)
        nll_v = nll(logits, labels)
    else:
        probs = np.asarray(probs, dtype=np.float64)
        nll_v = float(-np.log(np.clip(probs[np.arange(len(probs)), np.asarray(labels)], 1e-12, None)).mean())
    conf, hit = _conf_correct(probs, labels, pred)
    wrong, right = hit == 0, hit == 1
    out = {'n': int(len(conf)),
           'acc': 100.0 * float(hit.mean()),
           'top5': top5_accuracy(np.log(np.clip(probs, 1e-30, None)), labels),
           'ece15': ece(conf, hit, n_bins), 'adaece15': adaptive_ece(conf, hit, n_bins),
           'dece_l2': debiased_l2_ece(conf, hit, n_bins),
           'nll': nll_v, 'brier': brier(probs, labels),
           'conf_wrong': float(conf[wrong].mean()) if wrong.any() else float('nan'),
           'conf_right': float(conf[right].mean()) if right.any() else float('nan'),
           'aurc': aurc(conf, hit), 'acc_cov80': acc_at_coverage(conf, hit, 0.8)}
    return out


# ---------------------------------------------------------------- corruption-error family
def corruption_error(acc_by_severity):
    """CE_c = 1 - mean over severities of the accuracy (given as fractions 0-1)."""
    return 1.0 - float(np.mean(acc_by_severity))


def mce(ce_by_corruption):
    """mCE = mean over corruptions of CE_c (unnormalised, as in v1 E5)."""
    return float(np.mean(list(ce_by_corruption.values()) if isinstance(ce_by_corruption, dict) else ce_by_corruption))


def relative_mce(ce_model, ce_ref):
    """Both relative-mCE definitions between a model and a reference (e.g. pretrained vs scratch),
    each given as a dict corruption -> CE_c: 'meanratio' = mean_c CE_c(model)/CE_c(ref) (v1 definition),
    'ratiomeans' = mean_c CE_c(model) / mean_c CE_c(ref)."""
    keys = sorted(ce_model)
    a = np.array([ce_model[k] for k in keys])
    b = np.array([ce_ref[k] for k in keys])
    return {'meanratio': float((a / b).mean()), 'ratiomeans': float(a.mean() / b.mean())}


# ------------------------------------------------------------------------------- OOD (X3)
def ood_scores(logits):
    """Higher = more in-distribution. msp = max softmax, energy = logsumexp(logits) (T=1),
    maxlogit = max logit."""
    z = np.asarray(logits, dtype=np.float64)
    return {'msp': softmax(z).max(1), 'energy': logsumexp(z, axis=1), 'maxlogit': z.max(1)}


def _average_ranks(x):
    order = np.argsort(x, kind='stable')
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auroc(pos_scores, neg_scores):
    """Probability that a positive scores higher than a negative (ties count 1/2)."""
    pos, neg = np.asarray(pos_scores, dtype=np.float64), np.asarray(neg_scores, dtype=np.float64)
    r = _average_ranks(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def average_precision(pos_scores, neg_scores):
    """Average precision with `pos` as the positive class (sklearn's step-wise definition,
    tied scores form one threshold)."""
    s = np.concatenate([np.asarray(pos_scores, np.float64), np.asarray(neg_scores, np.float64)])
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order = np.argsort(-s, kind='stable')
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]          # last index of every tie group
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def fpr_at_tpr(id_scores, ood_scores_, tpr=0.95):
    """FPR when the threshold accepts `tpr` of the ID samples. The threshold is derived from the
    model's own ID scores (the (1 - tpr) quantile) and then applied unchanged to the OOD scores."""
    thr = np.percentile(np.asarray(id_scores, np.float64), 100.0 * (1.0 - tpr), method='lower')
    return float((np.asarray(ood_scores_) >= thr).mean())


def ood_metrics(id_logits, ood_logits, score='msp'):
    sid, sood = ood_scores(id_logits)[score], ood_scores(ood_logits)[score]
    return {'score': score, 'auroc': auroc(sid, sood), 'aupr_in': average_precision(sid, sood),
            'aupr_out': average_precision(-sood, -sid), 'fpr95': fpr_at_tpr(sid, sood)}


# ------------------------------------------------------------------ temperature scaling (X11)
def fit_temperature(logits, labels, bounds=(-3.0, 3.0)):
    """T minimising the NLL of softmax(logits / T), by L-BFGS-B on log T (1-D, convex in 1/T)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    idx = np.arange(len(y))

    def f(t):
        s = np.exp(-t[0])
        zs = z * s
        lse = logsumexp(zs, axis=1)
        p = np.exp(zs - lse[:, None])
        loss = (lse - zs[idx, y]).mean()
        grad = -((p * z).sum(1) - z[idx, y]).mean() * s            # d loss / d log T
        return loss, np.array([grad])

    res = minimize(f, x0=np.array([0.0]), jac=True, method='L-BFGS-B', bounds=[bounds])
    return float(np.exp(res.x[0]))


def apply_temperature(logits, T):
    return np.asarray(logits, dtype=np.float64) / float(T)


def half_split(n):
    """Fixed split of the test indices into halves H1 / H2: a permutation keyed
    `deterministic_rng('ts_split', 0)` (EXPERIMENTS X11); identical for every cell and model."""
    perm = deterministic_rng('ts_split', 0).permutation(n)
    return np.sort(perm[:n // 2]), np.sort(perm[n // 2:])


def ts_clean(val_logits, val_labels):
    """T fitted on the clean validation logits (5,000)."""
    return fit_temperature(val_logits, val_labels)


def ts_oracle_temperatures(logits, labels):
    """(T fitted on H1, T fitted on H2) of the same cell. Evaluate H2 with the first and H1 with
    the second (`apply_half_temperatures`) so no image is fitted and evaluated at once."""
    h1, h2 = half_split(len(labels))
    return fit_temperature(logits[h1], labels[h1]), fit_temperature(logits[h2], labels[h2])


def ts_loco_temperatures(logits_by_corruption, labels, target):
    """Leave-one-corruption-out: (T fitted on H1 of every OTHER corruption, all severities pooled;
    T fitted on H2 of the same). `logits_by_corruption`: {corruption: [logits per severity]}."""
    if target not in logits_by_corruption:
        raise KeyError(f'{target!r} is not in the corruption set')
    h1, h2 = half_split(len(labels))
    others = [z for c, zs in logits_by_corruption.items() if c != target for z in zs]
    t1 = fit_temperature(np.concatenate([z[h1] for z in others]), np.tile(labels[h1], len(others)))
    t2 = fit_temperature(np.concatenate([z[h2] for z in others]), np.tile(labels[h2], len(others)))
    return t1, t2


def apply_half_temperatures(logits, labels_len, t_for_h2, t_for_h1):
    """Scale H2 rows by `t_for_h2` (fitted on H1) and H1 rows by `t_for_h1` (fitted on H2)."""
    h1, h2 = half_split(labels_len)
    out = np.asarray(logits, dtype=np.float64).copy()
    out[h2] /= t_for_h2
    out[h1] /= t_for_h1
    return out


def ensemble_probs(logits_list, temperatures=None):
    """Mean softmax over members (optionally each member temperature-scaled first)."""
    temps = temperatures if temperatures is not None else [1.0] * len(logits_list)
    return np.mean([softmax(z, T) for z, T in zip(logits_list, temps)], axis=0)
