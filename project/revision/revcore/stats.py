"""The X2 statistics battery (EXPERIMENTS X2), implemented once and used by every analysis.

Everything works on plain numpy arrays. Differences are always `a - b` with `a` the pretrained and `b` the scratch arm,
paired by seed. Accuracies are in percent, errors / ECE as fractions; the functions do not care.

  paired_summary   n, means, SDs, paired t, exact Wilcoxon, d_z with a noncentral-t CI, Hedges g_z, minimum detectable d_z
  bca_ci           BCa bootstrap CI of the mean difference over seeds
  hboot_*          hierarchical (seed x image) bootstrap: images are resampled once per replicate (the same indices for both
                   regimes and all seeds), seeds independently (the same seed draw for both regimes, so the pairing is kept)
  holm             Holm-Bonferroni adjusted p-values
  tost_paired      two one-sided tests against an equivalence margin
  mcnemar_exact / fisher_combine   image-level paired test per seed, combined across seeds
  crossover        sign change of a difference curve, by linear interpolation (X4)
"""
import math

import numpy as np
from scipy import stats as sps
from scipy.optimize import brentq

CI_LEVEL = 0.95
SEED_KEYS = ('n_seeds',)


# ------------------------------------------------------------------------------ paired tests
def _paired(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f'paired samples must be 1-D of equal length, got {a.shape} and {b.shape}')
    return a, b, a - b


def paired_t(d):
    """Two-sided paired t-test on the differences `d` (t, p). Zero variance: t = +-inf, p = 0 (nonzero mean) or p = 1."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n < 2:
        return float('nan'), float('nan')
    sd = d.std(ddof=1)
    if sd < 1e-12:
        return (0.0, 1.0) if abs(d.mean()) < 1e-12 else (math.copysign(float('inf'), d.mean()), 0.0)
    t = d.mean() / (sd / math.sqrt(n))
    return float(t), float(2 * sps.t.sf(abs(t), n - 1))


def wilcoxon_exact(d, max_n=24):
    """Exact two-sided Wilcoxon signed-rank test on the differences `d`: zeros are dropped, tied absolute values get average
    ranks, and the p-value is the share of the 2^n equally likely sign patterns whose statistic |T+ - n(n+1)/4| is at least the
    observed one. Returns (T+, p, n_used). With n = 3 the smallest possible p is 0.25 (not informative) and with n = 10 it is
    2/1024 = 0.00195."""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 0.0, 1.0, 0
    if n > max_n:
        raise ValueError(f'exact Wilcoxon enumerates 2^n sign patterns; n = {n} > {max_n}')
    ranks = sps.rankdata(np.abs(d))
    t_obs = float(ranks[d > 0].sum())
    # distribution of T+ over all sign patterns, by dynamic programming over the (half-integer) rank sums
    scale = 2                                                     # average ranks are multiples of 1/2
    r2 = np.rint(ranks * scale).astype(np.int64)
    total = int(r2.sum())
    counts = np.zeros(total + 1, dtype=np.float64)
    counts[0] = 1.0
    for r in r2:
        shifted = np.zeros_like(counts)
        shifted[r:] = counts[:total + 1 - r]
        counts = counts + shifted
    support = np.arange(total + 1) / scale
    centre = ranks.sum() / 2.0
    p = float(counts[np.abs(support - centre) >= abs(t_obs - centre) - 1e-9].sum() / counts.sum())
    return t_obs, min(1.0, p), n


def min_possible_wilcoxon_p(n):
    return 2.0 / 2 ** n if n > 0 else 1.0


def dz_ci(dz, n, level=CI_LEVEL):
    """CI of the paired effect size d_z = mean / SD from the noncentral t distribution: the noncentrality parameters for which
    the observed t = d_z sqrt(n) is the (1 - alpha/2) and alpha/2 quantile, divided by sqrt(n)."""
    if n < 2 or not np.isfinite(dz):
        return float('nan'), float('nan')
    df = n - 1
    t_obs = dz * math.sqrt(n)
    alpha = 1.0 - level

    def solve(q):
        f = lambda ncp: sps.nct.cdf(t_obs, df, ncp) - q          # decreasing in ncp
        lo, hi = t_obs - 40.0, t_obs + 40.0
        try:
            return brentq(f, lo, hi, xtol=1e-9)
        except ValueError:
            return float('nan')
    lo = solve(1.0 - alpha / 2.0)
    hi = solve(alpha / 2.0)
    return lo / math.sqrt(n), hi / math.sqrt(n)


def hedges_g(dz, n):
    """Small-sample corrected d_z (Hedges): d_z * J(n - 1) with J(df) = 1 - 3 / (4 df - 1)."""
    df = n - 1
    return float(dz * (1.0 - 3.0 / (4.0 * df - 1.0))) if df >= 2 else float('nan')


def min_detectable_dz(n, alpha=0.05, power=0.8):
    """Smallest d_z a two-sided paired t-test detects with the given power at this n."""
    if n < 2:
        return float('nan')
    df = n - 1
    tcrit = sps.t.ppf(1.0 - alpha / 2.0, df)

    def pw(dz):
        ncp = dz * math.sqrt(n)
        lower = sps.nct.cdf(-tcrit, df, ncp)                   # NaN for large ncp, where it is negligible
        return sps.nct.sf(tcrit, df, ncp) + (lower if np.isfinite(lower) else 0.0) - power
    hi = 35.0 / math.sqrt(n)                       # scipy's noncentral t is only reliable for ncp below ~37
    return float(brentq(pw, 1e-6, hi, xtol=1e-9)) if pw(hi) > 0 else float('inf')


def bca_ci(x, B=10000, level=CI_LEVEL, rng=None, stat=np.mean):
    """BCa bootstrap CI of `stat(x)` over the entries of x (seeds). Degenerate samples (all equal) give (mean, mean)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(0) if rng is None else rng
    theta = float(stat(x))
    if n < 2 or np.ptp(x) < 1e-12:
        return theta, theta
    idx = rng.integers(0, n, size=(B, n))
    boots = stat(x[idx], axis=1) if stat is np.mean else np.array([stat(x[i]) for i in idx])
    frac = (boots < theta).mean() + 0.5 * (boots == theta).mean()
    z0 = sps.norm.ppf(min(max(frac, 1.0 / (B + 1)), 1.0 - 1.0 / (B + 1)))
    jack = np.array([stat(np.delete(x, i)) for i in range(n)])
    dj = jack.mean() - jack
    denom = 6.0 * (np.sum(dj ** 2) ** 1.5)
    acc = float(np.sum(dj ** 3) / denom) if denom > 0 else 0.0
    zs = sps.norm.ppf([(1 - level) / 2, 1 - (1 - level) / 2])
    adj = sps.norm.cdf(z0 + (z0 + zs) / (1.0 - acc * (z0 + zs)))
    lo, hi = np.quantile(boots, adj)
    return float(lo), float(hi)


def paired_summary(a, b, B=10000, rng=None):
    """One row of the X2 template (everything but multiplicity and the image-level columns)."""
    a, b, d = _paired(a, b)
    n = len(d)
    sd_d = float(d.std(ddof=1)) if n > 1 else float('nan')
    t, p_t = paired_t(d)
    if n >= 2 and sd_d < 1e-9:
        dz = float('inf') if abs(d.mean()) > 1e-12 else 0.0                # '∞ (zero variance)': not plotted
        dz_lo = dz_hi = gz = float('nan')
    else:
        dz = float(d.mean() / sd_d) if n > 1 else float('nan')
        dz_lo, dz_hi = dz_ci(dz, n)
        gz = hedges_g(dz, n)
    w, p_w, n_w = wilcoxon_exact(d) if n else (float('nan'), float('nan'), 0)
    bl, bh = bca_ci(d, B=B, rng=rng)
    return {'n_seeds': n, 'mean_a': float(a.mean()), 'sd_a': float(a.std(ddof=1)) if n > 1 else float('nan'),
            'mean_b': float(b.mean()), 'sd_b': float(b.std(ddof=1)) if n > 1 else float('nan'),
            'mean_diff': float(d.mean()), 'sd_diff': sd_d, 't': t, 'p_t': p_t, 'w_stat': w, 'p_w': p_w,
            'dz': dz, 'dz_ci_lo': dz_lo, 'dz_ci_hi': dz_hi, 'gz': gz, 'bca_lo': bl, 'bca_hi': bh,
            'min_detectable_dz': min_detectable_dz(n) if n >= 2 else float('nan'),
            'per_seed_diffs': [float(v) for v in d],
            'wilcoxon_informative': bool(n_w >= 6 and min_possible_wilcoxon_p(n_w) < 0.05)}


# ----------------------------------------------------------------------------- multiplicity
def holm(pvals):
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1); NaN entries are ignored and stay NaN."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok], kind='stable')]
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def tost_paired(d, margin):
    """Two one-sided t-tests that the mean difference lies within +-margin; returns the TOST p (max of the two)."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n < 2:
        return float('nan')
    sd = d.std(ddof=1)
    if sd < 1e-12:
        return 0.0 if abs(d.mean()) < margin else 1.0
    se = sd / math.sqrt(n)
    p_lo = sps.t.sf((d.mean() + margin) / se, n - 1)             # H0: mean <= -margin
    p_hi = sps.t.cdf((d.mean() - margin) / se, n - 1)            # H0: mean >= +margin
    return float(max(p_lo, p_hi))


# --------------------------------------------------------------------- image-level paired test
def mcnemar_exact(b, c):
    """Exact two-sided McNemar test from the discordant counts: b = a right & b wrong, c = a wrong & b right."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    return float(sps.binomtest(int(b), n, 0.5, alternative='two-sided').pvalue)


def fisher_combine(pvals):
    """Fisher's method: -2 sum ln p ~ chi2(2k). p-values of 0 are floored at 1e-300."""
    p = np.clip(np.asarray([v for v in pvals if v == v], dtype=np.float64), 1e-300, 1.0)
    if not len(p):
        return float('nan')
    return float(sps.chi2.sf(-2.0 * np.log(p).sum(), 2 * len(p)))


# ------------------------------------------------------------------------ hierarchical bootstrap
def image_counts(rng, n_images, B):
    """Bootstrap replicate image counts [B, n_images] (how often each image is drawn), float32."""
    idx = rng.integers(0, n_images, size=(B, n_images))
    out = np.zeros((B, n_images), dtype=np.float32)
    for b in range(B):
        out[b] = np.bincount(idx[b], minlength=n_images)
    return out


def seed_counts(rng, n_seeds, B):
    """Replicate seed counts [B, n_seeds] (the same draw serves both regimes: the design is paired by seed)."""
    idx = rng.integers(0, n_seeds, size=(B, n_seeds))
    out = np.zeros((B, n_seeds), dtype=np.float64)
    for b in range(B):
        out[b] = np.bincount(idx[b], minlength=n_seeds)
    return out


def image_boot_mean(values, counts):
    """Per-model, per-unit image-bootstrap means. `values` [M, U, N] per-image values (e.g. correctness, 0/1), `counts`
    [B, N] replicate image counts -> [M, U, B] with entry = sum_i counts[b, i] values[m, u, i] / N."""
    m, u, n = values.shape
    flat = np.ascontiguousarray(values.reshape(m * u, n).T, dtype=np.float32)          # [N, M*U]
    out = np.empty((m * u, counts.shape[0]), dtype=np.float32)
    step = 1000
    for lo in range(0, counts.shape[0], step):
        out[:, lo:lo + step] = (counts[lo:lo + step] @ flat).T / n
    return out.reshape(m, u, counts.shape[0])


def seed_combine(stat_pre, stat_scr, scounts):
    """Replicate arm means over the resampled seeds. `stat_*` [S, ..., B] per-seed replicate statistics, `scounts` [B, S] ->
    ([..., B] pre mean, [..., B] scratch mean)."""
    s = stat_pre.shape[0]
    w = scounts.T / s                                                        # [S, B]
    shape = (s,) + (1,) * (stat_pre.ndim - 2) + (scounts.shape[0],)
    pre = (stat_pre.astype(np.float64) * w.reshape(shape)).sum(axis=0)
    scr = (stat_scr.astype(np.float64) * w.reshape(shape)).sum(axis=0)
    return pre, scr


def percentile_ci(reps, level=CI_LEVEL):
    """(lo, hi) percentile interval of replicates along the last axis."""
    a = (1.0 - level) / 2.0
    return np.quantile(reps, [a, 1.0 - a], axis=-1)


# ------------------------------------------------------------------------------- crossover (X4)
def crossover(x, d, require='neg_to_pos'):
    """First sign change of the difference curve d(x) from negative to positive (x ascending), located by linear
    interpolation between the two bracketing grid points. Returns (x_star, multi_cross, censored) with censored in
    {'', '<min', '>max'}: '<min' if d >= 0 already at the first point, '>max' if d stays negative."""
    x, d = np.asarray(x, dtype=np.float64), np.asarray(d, dtype=np.float64)
    if len(x) != len(d) or len(x) < 2:
        raise ValueError('crossover needs two equally long curves of at least two points')
    if d[0] >= 0:
        return float('nan'), False, '<min'
    sign = np.sign(d)
    crossings = [i for i in range(len(d) - 1) if d[i] < 0 and d[i + 1] >= 0]
    flips = [i for i in range(len(d) - 1) if sign[i] != sign[i + 1] and sign[i] != 0 and sign[i + 1] != 0]
    if not crossings:
        return float('nan'), False, '>max'
    i = crossings[0]
    t = (0 - d[i]) / (d[i + 1] - d[i])
    return float(x[i] + t * (x[i + 1] - x[i])), len(flips) > 1, ''


def crossover_many(x, D):
    """`crossover` for many curves at once: `x` [U] ascending, `D` [U, R] (one difference curve per column) -> arrays
    (x_star [R] with NaN where there is none, multi_cross [R] bool, censored [R] in {0: crossing, 1: '<min', 2: '>max'}).
    Row-for-row identical to `crossover(x, D[:, r])`."""
    x, D = np.asarray(x, dtype=np.float64), np.asarray(D, dtype=np.float64)
    u, r = D.shape
    neg = D < 0
    cross = neg[:-1] & ~neg[1:]                                          # d[i] < 0 <= d[i+1]
    has = cross.any(0)
    first = cross.argmax(0)
    cols = np.arange(r)
    d0, d1 = D[first, cols], D[first + 1, cols]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (0 - d0) / (d1 - d0)
    star = x[first] + t * (x[first + 1] - x[first])
    sign = np.sign(D)
    flips = ((sign[:-1] != sign[1:]) & (sign[:-1] != 0) & (sign[1:] != 0)).sum(0)
    below_at_start = D[0] < 0
    censored = np.where(~below_at_start, 1, np.where(has, 0, 2))
    star = np.where(censored == 0, star, np.nan)
    return star, (flips > 1) & (censored == 0), censored
