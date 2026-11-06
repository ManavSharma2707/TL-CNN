"""S13 analysis A04 / X6: generalisation beyond CIFAR-10 -- class-disjoint targets (GTSRB, Food-disjoint), the controlled Tiny-ImageNet A -> B
transfer, and the Tiny-ImageNet-200 scale study.

For every dataset x architecture the pretrained / scratch (and, for A -> B, the A-pretrained) models are compared on clean accuracy, JPEG q5 at the
native and at the training resolution, mean JPEG q <= 10, MJPEG and WebP, low light, C-style corruptions (mCE), ECE, and the relative retention
acc(JPEG q5) / acc(clean). Every contrast is the X2 battery on per-seed values paired by seed (n = 3 for most blocks: the exact Wilcoxon test and
the BCa interval are then not informative and flagged). The JPEG crossover is estimated per seed on the quality grid (native and training resolution).

Writes results/merged/: A04_generalisation_means.csv, stats_A04_generalisation.csv, A04_crossover_transfer.csv and a figure. Run: python analysis/A04_generalisation.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402
from revcore import stats  # noqa: E402

BLOCKS = [  # (dataset label, prefix, {arch: [metrics tables]}, regimes)
    ('gtsrb', 'gt', {'mnv3': ['R04a_metrics'], 'shuf': ['R04a_metrics'], 'mvit': ['R04a_metrics']}, ['pre', 'scr']),
    ('food_disjoint', 'fd', {'mnv3': ['R04c_metrics'], 'shuf': ['R04d_metrics'], 'mvit': ['R04b_metrics']}, ['pre', 'scr']),
    ('tin_AtoB', 'tb', {'mnv3': ['R05a_metrics'], 'shuf': ['R05c_metrics'], 'mvit': ['R05b_metrics']}, ['pre', 'scr', 'tinA']),
    ('tin200', 'ti', {'mnv3': ['R06a_metrics'], 'shuf': ['R06d_metrics'], 'mvit': ['R06b_metrics', 'R06c_metrics']}, ['pre', 'scr']),
]
HEADLINE = ['clean', 'jpeg5', 'jpeg5_trainres', 'mce', 'lowlight_hi_noise']
EXTRA = ['jpeg_le10', 'mjpeg_mean', 'webp_le10', 'lowlight_noise0', 'ece_clean', 'ece_corr', 'retention']
ARCH_LBL = {'mnv3': 'MobileNetV3-S', 'shuf': 'ShuffleNetV2', 'mvit': 'MobileViT-XS'}
JPEG_LEVELS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 90]
CONTRASTS = {'pre-scr': ('pre', 'scr'), 'tinA-scr': ('tinA', 'scr'), 'pre-tinA': ('pre', 'tinA')}


def per_seed(met, prefix):
    d = C.parse_ids(C.derive(met, prefix))
    d['seed'] = d.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
    return d


def crossover_rows(met, prefix, dlabel, arch):
    rows = []
    for tag, pat in (('native', f'{prefix}jpegN_q'), ('trainres', f'{prefix}jpegR_q')):
        a = met[met.cond_id.str.startswith(pat)].pivot_table(index=['seed', 'cond_id'], columns='regime', values='acc').reset_index()
        if a.empty or 'pre' not in a:
            continue
        a['q'] = a.cond_id.str[-3:].astype(int)
        stars, flags = [], []
        for seed, g in a.groupby('seed'):
            g = g.sort_values('q')
            s, multi, cens = stats.crossover(g.q.to_numpy(float), (g['pre'] - g['scr']).to_numpy())
            stars.append(s)
            flags.append(cens or ('multi' if multi else ''))
        mean_curve = a.groupby('q')[['pre', 'scr']].mean().reset_index().sort_values('q')
        sm, mm, cm = stats.crossover(mean_curve.q.to_numpy(float), (mean_curve['pre'] - mean_curve['scr']).to_numpy())
        rows.append({'dataset': dlabel, 'arch': arch, 'resolution': tag, 'n_seeds': len(stars), 'qstar_meancurve': sm,
                     'qstar_median_seeds': float(np.nanmedian(stars)) if np.isfinite(stars).any() else float('nan'),
                     'qstar_seed_min': float(np.nanmin(stars)) if np.isfinite(stars).any() else float('nan'),
                     'qstar_seed_max': float(np.nanmax(stars)) if np.isfinite(stars).any() else float('nan'),
                     'censor': cm or ('multi' if mm else ''), 'seed_flags': ','.join(flags), 'note': f'n={len(stars)} seeds: seed range, no confidence interval'})
    return rows


def main():
    means, rows, cross = [], [], []
    for dlabel, prefix, tables, regimes in BLOCKS:
        for arch, names in tables.items():
            met = pd.concat([C.read(n) for n in names], ignore_index=True)
            met = C.parse_ids(met)
            met = met[met.arch_short == arch]
            d = per_seed(met, prefix)
            d = d[d.arch_short == arch]
            for reg in regimes:
                x = d[d.regime == reg]
                for m in HEADLINE + EXTRA:
                    means.append({'dataset': dlabel, 'arch': arch, 'regime': reg, 'metric': m, 'mean': x[m].mean(), 'sd': x[m].std(ddof=1),
                                  'n_seeds': x[m].notna().sum()})
            for cname, (a, b) in CONTRASTS.items():
                if a not in regimes or b not in regimes:
                    continue
                for m in HEADLINE + EXTRA:
                    piv = d.pivot_table(index='seed', columns='regime', values=m)
                    r = C.contrast(piv, arch, a, b, m, family=f'{dlabel}_{"headline" if m in HEADLINE else "extra"}', group=dlabel)
                    rows.append(r)
            cm = met[met.regime.isin(['pre', 'scr'])].copy()
            cm['seed'] = cm.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
            cross += crossover_rows(cm, prefix, dlabel, arch)
    pd.DataFrame(means).to_csv(os.path.join(C.MERGED, 'A04_generalisation_means.csv'), index=False)
    st = C.finish(rows)
    st.to_csv(os.path.join(C.MERGED, 'stats_A04_generalisation.csv'), index=False)
    cr = pd.DataFrame(cross)
    cr.to_csv(os.path.join(C.MERGED, 'A04_crossover_transfer.csv'), index=False)
    figure(pd.DataFrame(means))
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    s = st[(st.contrast == 'pre-scr') & st.metric.isin(['clean', 'jpeg5', 'mce'])]
    print(s[['cond_id_or_group', 'arch', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm', 'dz']].round(4).to_string(index=False))
    print(cr.round(2).to_string(index=False))


def figure(means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    cols = {'pre': '#0072B2', 'scr': '#D55E00', 'tinA': '#009E73'}
    ds = [b[0] for b in BLOCKS]
    fig, axs = plt.subplots(2, 4, figsize=(11, 5), sharey='row')
    for j, d in enumerate(ds):
        for i, m in enumerate(('clean', 'jpeg5')):
            ax = axs[i, j]
            g = means[(means.dataset == d) & (means.metric == m)]
            for k, arch in enumerate(('mnv3', 'shuf', 'mvit')):
                for r, off in (('pre', -.25), ('scr', 0.0), ('tinA', .25)):
                    x = g[(g.arch == arch) & (g.regime == r)]
                    if x.empty:
                        continue
                    ax.errorbar(k + off, x['mean'].iloc[0], yerr=x['sd'].iloc[0], fmt='o', color=cols[r], capsize=2, ms=4,
                                label={'pre': 'ImageNet-pretrained', 'scr': 'scratch', 'tinA': 'A-pretrained'}[r] if k == 0 else None)
            ax.set_xticks(range(3), [ARCH_LBL[a].split('-')[0] for a in ('mnv3', 'shuf', 'mvit')], fontsize=7)
            ax.set_title(f'{d}' if i == 0 else '', fontsize=9)
            if j == 0:
                ax.set_ylabel('clean accuracy (%)' if m == 'clean' else 'JPEG q5 accuracy (%)')
    axs[0, 0].legend(frameon=False, fontsize=7)
    C.save_fig(fig, 'A04_fig_generalisation', means[means.metric.isin(['clean', 'jpeg5'])])
    plt.close(fig)


if __name__ == '__main__':
    main()
