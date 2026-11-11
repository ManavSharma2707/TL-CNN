"""S12 analysis A03 / X7: accuracy-matched control ("effective robustness").

For every architecture: the scratch trend of JPEG-q5@128 accuracy against clean accuracy on probit axes (Taori et al.), fitted on ALL
scratch checkpoints (every epoch of the 12-epoch runs, the long 60-epoch runs, the imported phase0 seeds at their final epoch), and the
effective robustness ER = observed - predicted of every pretrained checkpoint (every epoch of the new seeds, plus the final checkpoint
of the imported seeds). The same is done for mCE (as 1 - mCE, final checkpoints only: the bank exists for those).

Writes results/merged/A03_effective_robustness.csv (one row per checkpoint), A03_er_summary.csv (mean ER with a seed-cluster bootstrap
CI: scratch seeds and pretrained seeds are resampled independently with all their checkpoints and the trend is refitted, B = 10,000)
and results/figures/A03_fig_effective_robustness.{png,pdf,csv}.

Reading: ER < 0 at MATCHED clean accuracy (pretrained checkpoints inside the scratch clean range) means the deficit is not explained by
the accuracy level; ER of the final pretrained checkpoints is an extrapolation of the scratch trend and is flagged (`extrapolated`).
Run: python analysis/A03_effective_robustness.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import config  # noqa: E402

MERGED = os.path.join(REV, 'results', 'merged')
FIGS = os.path.join(REV, 'results', 'figures')
ARCHS = ['mobilenetv3', 'shufflenetv2', 'mobilevit']
ARCH_LBL = {'mobilenetv3': 'MobileNetV3-S', 'shufflenetv2': 'ShuffleNetV2', 'mobilevit': 'MobileViT-XS'}
SHORT = config.ARCH_SHORT
B = 10000
EPS = 0.005                                           # accuracies are clipped to [0.5 %, 99.5 %] before the probit
TRAJ = ['R02a_trajectory', 'R02b_trajectory', 'R02c_s1_trajectory', 'R02c_s2_trajectory', 'R07a_trajectory', 'R07b_trajectory']


def probit(acc_pct):
    return sps.norm.ppf(np.clip(np.asarray(acc_pct, float) / 100.0, EPS, 1 - EPS))


def inv_probit(z):
    return 100.0 * sps.norm.cdf(z)


def read(name):
    return pd.read_csv(os.path.join(MERGED, f'{name}.csv'))


def checkpoints():
    """one row per checkpoint: arch, regime, seed, variant (base | long60), epoch, clean, jpeg5."""
    t = pd.concat([read(n) for n in TRAJ], ignore_index=True)
    p = t.model_id.str.split('__', expand=True)
    t = t.assign(arch=p[1].map(config.ARCH_LONG), regime=p[2], variant=p[4])
    tr = t.rename(columns={'test_clean_acc': 'clean', 'test_jpeg128_q005_acc': 'jpeg5'})[
        ['arch', 'model_id', 'regime', 'seed', 'variant', 'epoch', 'clean', 'jpeg5']]
    # the imported phase0 seeds have no trajectory: their final checkpoint comes from the bank (A01 cells table)
    core = read('A01_core_metrics')
    c = core[core.cond_id.isin(['clean_test', 'jpeg128_pil420_q005']) & core.seed.isin([42, 123, 2026])]
    c = c.pivot_table(index=['arch', 'model_id', 'regime', 'seed'], columns='cond_id', values='acc').reset_index()
    c = c.rename(columns={'clean_test': 'clean', 'jpeg128_pil420_q005': 'jpeg5'}).assign(variant='base', epoch=12)
    have = set(tr[tr.variant == 'base'].model_id)
    c = c[~c.model_id.isin(have)]
    out = pd.concat([tr, c[tr.columns]], ignore_index=True)
    # the final epoch of the bank models equals the trajectory's last epoch to the bank precision; keep the trajectory
    return out


def fit(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def er_summary(rows, subsets):
    """mean ER and a seed-cluster bootstrap CI for each (arch, subset): refit the scratch trend on resampled scratch seeds."""
    out = []
    rng = np.random.default_rng(2026)
    for arch in ARCHS:
        sc = rows[(rows.arch == arch) & (rows.regime == 'scr')]
        pr = rows[(rows.arch == arch) & (rows.regime == 'pre')]
        s_seeds = sorted(sc.seed.unique())
        p_seeds = sorted(pr.seed.unique())
        sc_by = {s: sc[sc.seed == s] for s in s_seeds}
        x_sc = {s: probit(d.clean) for s, d in sc_by.items()}
        y_sc = {s: probit(d.jpeg5) for s, d in sc_by.items()}
        for name, sel in subsets.items():
            p = sel(pr)
            if not len(p):
                continue
            x_all, y_all = np.concatenate([x_sc[s] for s in s_seeds]), np.concatenate([y_sc[s] for s in s_seeds])
            slope, icpt = fit(x_all, y_all)
            xp, yp = probit(p.clean), probit(p.jpeg5)
            er_pt = float(np.mean(yp - (icpt + slope * xp)))
            er_acc = float(np.mean(p.jpeg5 - inv_probit(icpt + slope * xp)))
            reps_p, reps_a = np.empty(B), np.empty(B)
            p_by = {s: p[p.seed == s] for s in p.seed.unique()}
            ps = sorted(p_by)
            for b in range(B):
                ss = rng.choice(s_seeds, len(s_seeds))
                xs = np.concatenate([x_sc[s] for s in ss])
                ys = np.concatenate([y_sc[s] for s in ss])
                if np.ptp(xs) == 0:
                    reps_p[b] = reps_a[b] = np.nan
                    continue
                sl, ic = fit(xs, ys)
                pp = pd.concat([p_by[s] for s in rng.choice(ps, len(ps))])
                xq, yq = probit(pp.clean), probit(pp.jpeg5)
                reps_p[b] = np.mean(yq - (ic + sl * xq))
                reps_a[b] = np.mean(pp.jpeg5 - inv_probit(ic + sl * xq))
            lo, hi = np.nanquantile(reps_p, [0.025, 0.975])
            lo_a, hi_a = np.nanquantile(reps_a, [0.025, 0.975])
            r2 = float(np.corrcoef(x_all, y_all)[0, 1] ** 2)
            out.append({'arch': arch, 'subset': name, 'n_points': len(p), 'n_pre_seeds': len(ps), 'n_scr_points': len(x_all),
                        'n_scr_seeds': len(s_seeds), 'scr_clean_min': float(sc.clean.min()), 'scr_clean_max': float(sc.clean.max()),
                        'pre_clean_mean': float(p.clean.mean()), 'fit_slope': slope, 'fit_intercept': icpt, 'fit_r2': r2,
                        'er_probit': er_pt, 'er_probit_lo': float(lo), 'er_probit_hi': float(hi),
                        'er_points': er_acc, 'er_points_lo': float(lo_a), 'er_points_hi': float(hi_a),
                        'extrapolated_share': float((p.clean > sc.clean.max()).mean()), 'B': B})
    return pd.DataFrame(out)


def mce_points():
    """final checkpoints: clean accuracy and 1 - mCE (as accuracy) of the base models (A01) and the long60 scratch models (R07c bank)."""
    m = read('A01_mce')
    core = read('A01_core_metrics')
    clean = core[core.cond_id == 'clean_test'].set_index('model_id').acc
    a = pd.DataFrame({'arch': m.arch, 'model_id': m.model_id, 'regime': m.regime, 'seed': m.seed, 'variant': 'base',
                      'clean': m.model_id.map(clean).values, 'mce_acc': 100 * (1 - m.mce)})
    b = read('R07c_metrics')
    b = b[b.cond_id.str.startswith('c10c_') | (b.cond_id == 'clean_test')]
    rows = []
    for (arch, mid, seed), d in b.groupby(['arch', 'model_id', 'seed']):
        acc = d.set_index('cond_id').acc
        ces = [1 - np.mean([acc[f'c10c_{c}_s{s}'] for s in range(1, 6)]) / 100 for c in config.CIFAR10C_CORRUPTIONS]
        rows.append({'arch': arch, 'model_id': mid, 'regime': 'scr', 'seed': seed, 'variant': 'long60', 'clean': acc['clean_test'],
                     'mce_acc': 100 * (1 - np.mean(ces))})
    return pd.concat([a, pd.DataFrame(rows)], ignore_index=True)


B_MCE = 2000                                          # light: laptop runs use B = 2,000 (plain numpy); raise it on a Kaggle CPU notebook if wanted


def mce_er_ci(mp, B_=B_MCE):
    """seed-cluster bootstrap of the mean effective robustness on 1 - mCE: scratch seeds (base finals and the long60 runs of a seed stay together) and pretrained
    seeds are resampled independently, the probit trend is refitted on every resample. Small arrays, plain numpy."""
    rng = np.random.default_rng(2027)
    rows = []
    for arch in ARCHS:
        sc = mp[(mp.arch == arch) & (mp.regime == 'scr')]
        pr = mp[(mp.arch == arch) & (mp.regime == 'pre')]
        s_by = {s: (probit(g.clean.to_numpy()), probit(g.mce_acc.to_numpy())) for s, g in sc.groupby('seed')}
        p_by = {s: (g.clean.to_numpy(float), g.mce_acc.to_numpy(float)) for s, g in pr.groupby('seed')}
        s_seeds, p_seeds = list(s_by), list(p_by)
        rp, ra = np.full(B_, np.nan), np.full(B_, np.nan)
        for b in range(B_):
            ss = rng.integers(0, len(s_seeds), len(s_seeds))
            x = np.concatenate([s_by[s_seeds[i]][0] for i in ss])
            y = np.concatenate([s_by[s_seeds[i]][1] for i in ss])
            if np.ptp(x) == 0:
                continue
            sl, ic = np.polyfit(x, y, 1)
            qs = rng.integers(0, len(p_seeds), len(p_seeds))
            cl = np.concatenate([p_by[p_seeds[i]][0] for i in qs])
            ac = np.concatenate([p_by[p_seeds[i]][1] for i in qs])
            pred = ic + sl * probit(cl)
            rp[b] = np.mean(probit(ac) - pred)
            ra[b] = np.mean(ac - inv_probit(pred))
        rows.append({'arch': arch, 'er_points_lo': float(np.nanquantile(ra, 0.025)), 'er_points_hi': float(np.nanquantile(ra, 0.975)),
                     'er_probit_lo': float(np.nanquantile(rp, 0.025)), 'er_probit_hi': float(np.nanquantile(rp, 0.975)), 'B_mce': B_,
                     'n_pre_seeds': len(p_seeds), 'n_scr_seeds': len(s_seeds)})
    return pd.DataFrame(rows)


def patch_mce_ci():
    """light path (`--mce-only`): recompute only the interval of the mCE rows and write it into the existing A03_er_summary.csv."""
    path = os.path.join(MERGED, 'A03_er_summary.csv')
    summ = pd.read_csv(path)
    ci = mce_er_ci(mce_points())
    keep = summ[summ.subset != 'mce_final_pre']
    old = summ[summ.subset == 'mce_final_pre'].drop(columns=[c for c in ci.columns if c != 'arch' and c in summ.columns])
    new = old.merge(ci, on='arch', how='left')
    out = pd.concat([keep, new], ignore_index=True)
    out.to_csv(path, index=False)
    pd.set_option('display.width', 250)
    print(new[['arch', 'er_points', 'er_points_lo', 'er_points_hi', 'er_probit', 'er_probit_lo', 'er_probit_hi', 'B_mce', 'n_pre_seeds', 'n_scr_seeds']].round(3).to_string(index=False))


def main():
    pts = checkpoints()
    rows = []
    fits = {}
    for arch in ARCHS:
        sc = pts[(pts.arch == arch) & (pts.regime == 'scr')]
        slope, icpt = fit(probit(sc.clean), probit(sc.jpeg5))
        fits[arch] = (slope, icpt, float(sc.clean.min()), float(sc.clean.max()))
    for _, r in pts.iterrows():
        slope, icpt, lo, hi = fits[r.arch]
        pred = icpt + slope * probit(r.clean)
        rows.append({'arch': r.arch, 'model_id': r.model_id, 'regime': r.regime, 'seed': r.seed,
                     'epoch_or_variant': f'{r.variant}:e{int(r.epoch)}', 'clean_acc': r.clean, 'jpeg_q5_acc': r.jpeg5,
                     'predicted_from_scratch_fit': float(inv_probit(pred)), 'er': float(r.jpeg5 - inv_probit(pred)),
                     'er_probit': float(probit(r.jpeg5) - pred), 'fit_slope': slope, 'fit_intercept': icpt, 'axis_transform': 'probit',
                     'metric': 'jpeg_q5', 'extrapolated': bool(r.clean > hi), 'below_range': bool(r.clean < lo)})
    final = lambda d: d[(d.epoch == 12) & (d.variant == 'base')]                                    # noqa: E731
    subsets = {'final_pre': final,
               'early_e1': lambda d: d[(d.epoch == 1) & (d.variant == 'base')],
               'early_e2': lambda d: d[(d.epoch == 2) & (d.variant == 'base')],
               'early_e3': lambda d: d[(d.epoch == 3) & (d.variant == 'base')],
               'early_e4': lambda d: d[(d.epoch == 4) & (d.variant == 'base')]}
    summ = er_summary(pts, subsets)
    # matched-accuracy subset: pretrained checkpoints whose clean accuracy lies inside the scratch clean range
    inrange = []
    for arch in ARCHS:
        _, _, lo, hi = fits[arch]
        sel = pts[(pts.arch == arch) & (pts.regime == 'pre') & (pts.variant == 'base') & (pts.clean >= lo) & (pts.clean <= hi)]
        inrange.append(sel)
    in_pts = pd.concat(inrange)
    summ2 = er_summary(pts, {'in_scratch_range': lambda d, _p=in_pts: d.merge(_p[['model_id', 'epoch']], on=['model_id', 'epoch'])})
    summ = pd.concat([summ, summ2], ignore_index=True)

    # mCE version (final checkpoints; scratch trend from the 10 base seeds and the long60 runs)
    mp = mce_points()
    mrows = []
    for arch in ARCHS:
        sc = mp[(mp.arch == arch) & (mp.regime == 'scr')]
        pr = mp[(mp.arch == arch) & (mp.regime == 'pre')]
        slope, icpt = fit(probit(sc.clean), probit(sc.mce_acc))
        for _, r in pr.iterrows():
            pred = icpt + slope * probit(r.clean)
            mrows.append({'arch': arch, 'model_id': r.model_id, 'regime': 'pre', 'seed': r.seed, 'epoch_or_variant': 'base:final',
                          'clean_acc': r.clean, 'jpeg_q5_acc': np.nan, 'predicted_from_scratch_fit': float(inv_probit(pred)),
                          'er': float(r.mce_acc - inv_probit(pred)), 'er_probit': float(probit(r.mce_acc) - pred), 'fit_slope': slope,
                          'fit_intercept': icpt, 'axis_transform': 'probit', 'metric': 'one_minus_mce', 'extrapolated': bool(r.clean > sc.clean.max()),
                          'below_range': False})
    erdf = pd.concat([pd.DataFrame(rows), pd.DataFrame(mrows)], ignore_index=True)
    erdf.to_csv(os.path.join(MERGED, 'A03_effective_robustness.csv'), index=False)
    m = erdf[erdf.metric == 'one_minus_mce'].groupby('arch').agg(n=('er', 'size'), er_points=('er', 'mean'), er_probit=('er_probit', 'mean'),
                                                                    extrapolated=('extrapolated', 'mean')).reset_index()
    m['subset'] = 'mce_final_pre'
    m = m.merge(mce_er_ci(mp), on='arch', how='left')
    summ = pd.concat([summ, m], ignore_index=True)
    summ.to_csv(os.path.join(MERGED, 'A03_er_summary.csv'), index=False)
    figure(pts, fits, erdf)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(summ[['arch', 'subset', 'n_points', 'fit_slope', 'fit_r2', 'scr_clean_min', 'scr_clean_max', 'pre_clean_mean', 'er_points', 'er_points_lo',
                'er_points_hi', 'er_probit', 'extrapolated_share']].round(3).to_string(index=False))


def figure(pts, fits, erdf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    cols = {'pre': '#0072B2', 'scr': '#D55E00'}
    for ax, arch in zip(axs, ARCHS):
        g = pts[pts.arch == arch]
        for reg in ('scr', 'pre'):
            d = g[g.regime == reg]
            ax.scatter(probit(d.clean), probit(d.jpeg5), s=7, color=cols[reg], alpha=.6, lw=0,
                       label='pretrained checkpoints' if reg == 'pre' else 'scratch checkpoints (incl. 60-epoch runs)')
        slope, icpt, lo, hi = fits[arch]
        xs = np.linspace(probit(5), probit(98), 50)
        ax.plot(xs, icpt + slope * xs, color='k', lw=1, label='scratch trend')
        ticks = [10, 30, 50, 70, 90, 97]
        ax.set_xticks(probit(ticks), ticks)
        ax.set_yticks(probit(ticks), ticks)
        ax.set_xlabel('clean accuracy (%), probit axis')
        ax.set_title(ARCH_LBL[arch])
    axs[0].set_ylabel('JPEG q5 accuracy (%), probit axis')
    axs[0].legend(frameon=False, fontsize=7, loc='upper left')
    os.makedirs(FIGS, exist_ok=True)
    erdf[erdf.metric == 'jpeg_q5'].to_csv(os.path.join(FIGS, 'A03_fig_effective_robustness.csv'), index=False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIGS, f'A03_fig_effective_robustness.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    patch_mce_ci() if '--mce-only' in sys.argv else main()
