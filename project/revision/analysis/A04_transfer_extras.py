"""S13 / X6 extras for the transfer banks (GTSRB, Food-disjoint, Tiny-IN A -> B, Tiny-IN-200) that A04_generalisation.py does not cover:

  calibration   ECE-15, NLL and mean confidence on wrong predictions on clean data, at JPEG q5 (native resolution) and averaged over the C-style / Tiny-IN-C corruption cells
  codecs        MJPEG (native, q:v 2 / 12 / 24 / 31) and WebP (native, q 0 / 10 / 30 / 75): accuracy at each level, the low-quality subsets (MJPEG q:v 24-31, WebP q <= 10), relative retention

Same X2 battery as A04_generalisation (per-seed paired contrasts, Holm within each (dataset, family, arch, contrast), exact Wilcoxon not informative at n < 6).
The C-style / Tiny-IN-C mCE, the JPEG curves and the low-light grid are in A04_generalisation.py and are not repeated.
Writes results/merged/stats_A04_transfer_extras.csv, A04_transfer_extras_means.csv and results/figures/A04_fig_transfer_extras.{png,pdf,csv}.
Run: python analysis/A04_transfer_extras.py
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402
from A04_generalisation import BLOCKS, CONTRASTS  # noqa: E402

CAL = ['ece_clean', 'nll_clean', 'conf_wrong_clean', 'ece_jpeg5', 'nll_jpeg5', 'conf_wrong_jpeg5', 'ece_corr', 'nll_corr', 'conf_wrong_corr']
CODEC = ['mjpeg_qv31', 'mjpeg_qv24', 'mjpeg_lowq', 'mjpeg_mean', 'webp_q000', 'webp_q010', 'webp_le10', 'webp_mean', 'mjpeg_retention_qv31', 'webp_retention_le10']
LOWER_BETTER = {m for m in CAL}
ARCH_LBL = {'mnv3': 'MobileNetV3-S', 'shuf': 'ShuffleNetV2', 'mvit': 'MobileViT-XS'}


def per_model(met, prefix):
    met = met[met.cond_id.notna()]
    met = met[~met.job_id.str.contains('mcdrop')] if 'job_id' in met else met
    acc = met.pivot_table(index='model_id', columns='cond_id', values='acc', aggfunc='first')
    pv = {k: met.pivot_table(index='model_id', columns='cond_id', values=k, aggfunc='first') for k in ('ece15', 'nll', 'conf_wrong')}
    out = pd.DataFrame(index=acc.index)
    clean, j5 = f'{prefix}clean', f'{prefix}jpegN_q005'
    cs = 'cstyle' if any(c.startswith(f'{prefix}cstyle_') for c in acc.columns) else 'tinc'
    corr = [c for c in acc.columns if re.fullmatch(rf'{prefix}{cs}_.+_s\d', c)]
    for k, name in (('ece15', 'ece'), ('nll', 'nll'), ('conf_wrong', 'conf_wrong')):
        out[f'{name}_clean'] = pv[k][clean]
        out[f'{name}_jpeg5'] = pv[k][j5]
        out[f'{name}_corr'] = pv[k][corr].mean(axis=1)
    mj = {l: f'{prefix}mjpegN_qv{l}' for l in ('02', '12', '24', '31')}
    out['mjpeg_qv31'] = acc[mj['31']]
    out['mjpeg_qv24'] = acc[mj['24']]
    out['mjpeg_lowq'] = acc[[mj['24'], mj['31']]].mean(axis=1)
    out['mjpeg_mean'] = acc[list(mj.values())].mean(axis=1)
    wp = {l: f'{prefix}webpN_q{l}' for l in ('000', '010', '030', '075')}
    out['webp_q000'] = acc[wp['000']]
    out['webp_q010'] = acc[wp['010']]
    out['webp_le10'] = acc[[wp['000'], wp['010']]].mean(axis=1)
    out['webp_mean'] = acc[list(wp.values())].mean(axis=1)
    out['mjpeg_retention_qv31'] = out.mjpeg_qv31 / acc[clean]
    out['webp_retention_le10'] = out.webp_le10 / acc[clean]
    return out.reset_index()


def main():
    means, rows = [], []
    for dlabel, prefix, tables, regimes in BLOCKS:
        for arch, names in tables.items():
            met = C.parse_ids(pd.concat([C.read(n) for n in names], ignore_index=True))
            met = met[met.arch_short == arch]
            d = C.parse_ids(per_model(met, prefix))
            d['seed'] = d.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
            d = d[d.arch_short == arch]
            for reg in regimes:
                x = d[d.regime == reg]
                for m in CAL + CODEC:
                    means.append({'dataset': dlabel, 'arch': arch, 'regime': reg, 'metric': m, 'mean': x[m].mean(), 'sd': x[m].std(ddof=1), 'n_seeds': int(x[m].notna().sum())})
            for cname, (a, b) in CONTRASTS.items():
                if a not in regimes or b not in regimes:
                    continue
                for m in CAL + CODEC:
                    piv = d.pivot_table(index='seed', columns='regime', values=m)
                    C.HIGHER_IS_BETTER[m] = m not in LOWER_BETTER
                    C.MARGIN[m] = 0.01 if m in LOWER_BETTER or 'retention' in m else 1.0
                    fam = f'{dlabel}_{"calibration" if m in CAL else "codec"}'
                    rows.append(C.contrast(piv, arch, a, b, m, family=fam, group=dlabel))
    st = C.finish(rows)
    st.to_csv(os.path.join(C.MERGED, 'stats_A04_transfer_extras.csv'), index=False)
    mean_df = pd.DataFrame(means)
    mean_df.to_csv(os.path.join(C.MERGED, 'A04_transfer_extras_means.csv'), index=False)
    figure(mean_df)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    s = st[(st.contrast == 'pre-scr') & st.metric.isin(['ece_clean', 'ece_corr', 'conf_wrong_corr', 'mjpeg_qv31', 'webp_le10'])]
    print(s[['cond_id_or_group', 'arch', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm']].round(4).to_string(index=False))
    t = st[(st.contrast == 'tinA-scr') & st.metric.isin(['ece_corr', 'conf_wrong_corr', 'webp_le10'])]
    print(t[['arch', 'metric', 'mean_diff', 'p_t', 'p_t_holm']].round(4).to_string(index=False))


def figure(means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    cols = {'pre': '#0072B2', 'scr': '#D55E00', 'tinA': '#009E73'}
    ds = [b[0] for b in BLOCKS]
    fig, axs = plt.subplots(2, 4, figsize=(11, 5), sharey='row')
    for j, d in enumerate(ds):
        for i, m in enumerate(('ece_corr', 'conf_wrong_corr')):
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
            ax.set_title(d if i == 0 else '', fontsize=9)
            if j == 0:
                ax.set_ylabel('mean ECE-15 over corruptions' if m == 'ece_corr' else 'mean confidence on wrong predictions')
    axs[0, 0].legend(frameon=False, fontsize=7)
    C.save_fig(fig, 'A04_fig_transfer_extras', means[means.metric.isin(['ece_corr', 'conf_wrong_corr'])])
    plt.close(fig)


if __name__ == '__main__':
    main()
