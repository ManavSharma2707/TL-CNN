"""S14 analysis A05 / X9 and X16: frequency mechanism, shape bias and representation similarity.

  X9a  Fourier-basis sensitivity (error of single-frequency perturbations at eps 4 and 8) per band, pre vs scratch (3 seeds), radial profile
  X9b  normalised band-pass retention rho(R) = acc(low-pass R) / acc(clean) from the bank: AUC over log R, R50; pre vs scratch over 10 seeds, Holm over archs
  X9c  association across the 60 core models between low-pass sensitivity (1 - AUC rho) and the relative JPEG-q5 drop: Spearman overall, within regime,
       and partial (clean accuracy and regime regressed out)
  X9d  causal frequency test: low-pass augmentation only (R09b) -- the JPEG deficit with and without it
  X9e  cue-conflict shape bias (AdaIN stimuli, 9-way masked decisions, decisive predictions), pre vs scratch over 5 seeds, Holm over archs
  X16  CKA between pretrained and scratch models against the pre-pre and scr-scr controls, Davies-Bouldin of the embeddings (raw and t-SNE),
       degradation slopes (accuracy per severity step) of the 15 corruptions

Writes results/merged/: A05_freq_heatmap_stats.csv, A05_freq_radial.csv, A05_bandpass.csv, stats_A05_bandpass.csv, A05_association.csv, A05_lowpass_aug.csv,
A05_shape.csv, stats_A05_shape.csv, A05_repr_cka.csv, A05_repr_db.csv, A05_degradation_slopes.csv, and figures. Run: python analysis/A05_frequency_shape_repr.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402
from revcore import config, stats  # noqa: E402

ARCH_LONG = config.ARCH_LONG
LP_R = [2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64]
ARCHS = ['mobilenetv3', 'shufflenetv2', 'mobilevit']
OI = {'pre': '#0072B2', 'scr': '#D55E00'}


# ------------------------------------------------------------------------------------------------- X9a
def heatmaps():
    s = pd.concat([C.read('R12a_s1_heatmap_summary'), C.read('R12a_s2_heatmap_summary')], ignore_index=True)
    rows = []
    for (arch, eps), g in s.groupby(['arch', 'eps']):
        for m in ('mean_err', 'low_band_err', 'mid_band_err', 'high_band_err'):
            g = g.assign(excess=g[m] - g.clean_err)
            piv = g.pivot_table(index='seed', columns='regime', values='excess')
            r = C.contrast(piv, arch, 'pre', 'scr', m + '_excess', family=f'fourier_eps{eps}', group=f'eps={eps}')
            if r:
                rows.append(r)
    st = C.finish(rows, keys=('family', 'arch'))
    st.to_csv(os.path.join(C.MERGED, 'A05_freq_heatmap_stats.csv'), index=False)
    rad = pd.concat([C.read('R12a_s1_heatmap_radial'), C.read('R12a_s2_heatmap_radial')], ignore_index=True)
    rad = C.parse_ids(rad)
    rad['arch'] = rad.arch_short.map(ARCH_LONG)
    rad = rad.groupby(['arch', 'regime', 'eps', 'r_lo', 'r_hi']).mean_err.agg(['mean', 'std', 'count']).reset_index()
    rad.to_csv(os.path.join(C.MERGED, 'A05_freq_radial.csv'), index=False)
    return st, rad


# ------------------------------------------------------------------------------------------------- X9b / X9c
def auc_r50(rho):
    """AUC of rho over log R (normalised by the log range) and the interpolated first R with rho >= 0.5 (NaN when rho never reaches / always exceeds it)."""
    x = np.log(LP_R)
    auc = np.trapezoid(rho, x) / (x[-1] - x[0])
    r50 = np.nan
    if rho[0] < 0.5 <= rho.max():
        i = int(np.argmax(rho >= 0.5))
        r50 = float(np.exp(x[i - 1] + (0.5 - rho[i - 1]) / (rho[i] - rho[i - 1]) * (x[i] - x[i - 1])))
    return float(auc), r50


def bandpass():
    core = C.read('A01_core_metrics')
    acc = core.pivot_table(index=['arch', 'regime', 'seed', 'model_id'], columns='cond_id', values='acc')
    rows = []
    for (arch, regime, seed, mid), r in acc.iterrows():
        clean = r['clean_test']
        rec = {'arch': arch, 'regime': regime, 'seed': seed, 'model_id': mid, 'clean': clean, 'jpeg5': r['jpeg128_pil420_q005']}
        for kind in ('lp', 'hp'):
            rho = np.array([r[f'{kind}_r{R:02d}'] / clean for R in LP_R])
            rec[f'{kind}_auc'], rec[f'{kind}_r50'] = auc_r50(rho)
            rec[f'{kind}_rho_r8'] = rho[LP_R.index(8)]
        rec['lp_sensitivity'] = 1 - rec['lp_auc']
        rec['hp_sensitivity'] = 1 - rec['hp_auc']
        rec['jpeg_rel_drop'] = 1 - rec['jpeg5'] / clean
        rows.append(rec)
    bp = pd.DataFrame(rows)
    bp.to_csv(os.path.join(C.MERGED, 'A05_bandpass.csv'), index=False)
    srows = []
    for arch in ARCHS:
        g = bp[bp.arch == arch]
        for m in ('lp_auc', 'lp_r50', 'hp_auc', 'hp_r50', 'lp_sensitivity', 'hp_sensitivity'):
            piv = g.pivot_table(index='seed', columns='regime', values=m)
            r = C.contrast(piv, arch, 'pre', 'scr', m, family='bandpass_retention', group=m)
            if r:
                srows.append(r)
    st = C.finish(srows, keys=('family', 'metric'))                              # Holm across the architectures of one metric (X9b)
    st.to_csv(os.path.join(C.MERGED, 'stats_A05_bandpass.csv'), index=False)

    def resid(y, X):
        X = np.column_stack([np.ones(len(y)), X])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return y - X @ beta
    arows = []
    for scope, g in [('all_60_core_models', bp)] + [(f'{arch}', bp[bp.arch == arch]) for arch in ARCHS] + [(f'regime_{reg}', bp[bp.regime == reg]) for reg in ('pre', 'scr')]:
        rho, p = sps.spearmanr(g.lp_sensitivity, g.jpeg_rel_drop)
        row = {'scope': scope, 'n_models': len(g), 'spearman': float(rho), 'p': float(p)}
        if scope in ('all_60_core_models',) or scope in ARCHS:
            ctrl = np.column_stack([g.clean.to_numpy(), (g.regime == 'pre').to_numpy().astype(float)])
            a, b = resid(sps.rankdata(g.lp_sensitivity), ctrl), resid(sps.rankdata(g.jpeg_rel_drop), ctrl)
            pr, pp = sps.pearsonr(a, b)
            row.update({'partial_spearman_clean_regime': float(pr), 'partial_p': float(pp)})
        arows.append(row)
    pd.DataFrame(arows).to_csv(os.path.join(C.MERGED, 'A05_association.csv'), index=False)
    return bp, st, pd.DataFrame(arows)


def lowpass_aug():
    s = C.read('stats_A04_augmentation')
    t = s[s.contrast.isin(['pre_lowpass-pre_base', 'pre_lowpass-scr_lowpass']) & s.metric.isin(['jpeg5', 'jpeg_le10', 'clean'])]
    t = t[['arch', 'contrast', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm', 'dz']]
    t.to_csv(os.path.join(C.MERGED, 'A05_lowpass_aug.csv'), index=False)
    return t


# ------------------------------------------------------------------------------------------------- X9e
def shape():
    d = C.read('R12b_cue_conflict')
    d = d.assign(arch_long=d.arch)
    rows = []
    d['alpha'] = d.alpha.astype(str)
    both = d.groupby(['arch', 'regime', 'seed']).agg(shape_bias=('shape_bias', 'mean'), n_decisive=('n_decisive', 'sum'), clean_content_acc=('clean_content_acc', 'mean')).reset_index().assign(alpha='mean')
    for alpha, g in pd.concat([d[['arch', 'regime', 'seed', 'shape_bias', 'n_decisive', 'clean_content_acc', 'alpha']], both], ignore_index=True).groupby('alpha'):
        for arch, h in g.groupby('arch'):
            piv = h.pivot_table(index='seed', columns='regime', values='shape_bias')
            r = C.contrast(piv, arch, 'pre', 'scr', 'shape_bias', family=f'shape_alpha_{alpha}', group=f'alpha={alpha}')
            if r:
                rows.append(r)
    st = C.finish(rows, keys=('family',))                                        # Holm across the 3 architectures
    st.to_csv(os.path.join(C.MERGED, 'stats_A05_shape.csv'), index=False)
    d.to_csv(os.path.join(C.MERGED, 'A05_shape.csv'), index=False)
    return st


# ------------------------------------------------------------------------------------------------- X16
def representation():
    r = C.read('R12b_repr')
    r['arch_long'] = r.arch
    g = r.groupby(['arch', 'pair_type', 'depth']).cka_debiased.agg(['mean', 'std', 'count']).reset_index()
    g.to_csv(os.path.join(C.MERGED, 'A05_repr_cka.csv'), index=False)
    summ = r.groupby(['arch', 'pair_type', 'model_id']).cka_debiased.mean().reset_index().groupby(['arch', 'pair_type']).cka_debiased.agg(['mean', 'std', 'count']).reset_index()
    db = C.read('R12b_db')
    rows = []
    for (arch, space), h in db.groupby(['arch', 'space']):
        piv = h.pivot_table(index='seed', columns='regime', values='db_index')
        rr = C.contrast(piv, arch, 'pre', 'scr', f'davies_bouldin_{space}', family='db', group=space)
        if rr:
            rows.append(rr)
    dbst = C.finish(rows, keys=('family', 'metric'))
    dbst.to_csv(os.path.join(C.MERGED, 'A05_repr_db.csv'), index=False)
    core = C.read('A01_core_metrics')
    c = core[core.cond_id.str.startswith('c10c_')].copy()
    c['corr'] = c.cond_id.str.extract(r'c10c_(.+)_s\d')[0]
    c['sev'] = c.cond_id.str.extract(r'_s(\d)$')[0].astype(int)
    slopes = c.groupby(['arch', 'regime', 'seed', 'model_id', 'corr']).apply(lambda x: np.polyfit(x.sev, x.acc, 1)[0], include_groups=False).rename('slope').reset_index()
    sl = slopes.groupby(['arch', 'regime', 'seed', 'model_id']).slope.mean().reset_index()
    sl.to_csv(os.path.join(C.MERGED, 'A05_degradation_slopes.csv'), index=False)
    srows = []
    for arch in ARCHS:
        piv = sl[sl.arch == arch].pivot_table(index='seed', columns='regime', values='slope')
        rr = C.contrast(piv, arch, 'pre', 'scr', 'degradation_slope', family='slopes', group='mean over 15 corruptions')
        if rr:
            srows.append(rr)
    slst = C.finish(srows, keys=('family',))
    slst.to_csv(os.path.join(C.MERGED, 'stats_A05_slopes.csv'), index=False)
    return summ, dbst, slst


def figures(rad, bp, g):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    for ax, arch in zip(axs, ARCHS):
        for reg in ('pre', 'scr'):
            x = rad[(rad.arch == arch) & (rad.regime == reg) & (rad.eps == 8)].sort_values('r_lo')
            ax.errorbar((x.r_lo + x.r_hi) / 2, x['mean'], yerr=x['std'], color=OI[reg], capsize=1.5, lw=1, label='pretrained' if reg == 'pre' else 'scratch')
        ax.set_xlabel('radial frequency')
        ax.set_title(arch)
    axs[0].set_ylabel('error under single-frequency perturbation (eps 8)')
    axs[0].legend(frameon=False, fontsize=7)
    C.save_fig(fig, 'A05_fig_fourier_radial', rad[rad.eps == 8])
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(7, 3))
    for ax, kind in zip(axs, ('lp', 'hp')):
        for arch, mk in zip(ARCHS, ('o', 's', '^')):
            for reg in ('pre', 'scr'):
                x = bp[(bp.arch == arch) & (bp.regime == reg)]
                ax.scatter(x[f'{kind}_auc'], x.jpeg_rel_drop, color=OI[reg], marker=mk, s=14, alpha=.7, label=f'{arch} {reg}' if kind == 'lp' else None)
        ax.set_xlabel(f'{kind}-pass retention AUC')
        ax.set_ylabel('relative JPEG q5 drop')
    axs[0].legend(frameon=False, fontsize=6)
    C.save_fig(fig, 'A05_fig_bandpass_vs_jpeg', bp)
    plt.close(fig)


def main():
    hst, rad = heatmaps()
    bp, bst, assoc = bandpass()
    la = lowpass_aug()
    sst = shape()
    cka, dbst, slst = representation()
    figures(rad, bp, None)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(hst[hst.metric.isin(['mean_err_excess', 'high_band_err_excess', 'low_band_err_excess'])][['arch', 'cond_id_or_group', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm']].round(3).to_string(index=False))
    print(bst[['arch', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm']].round(3).to_string(index=False))
    print(assoc.round(3).to_string(index=False))
    print(la.round(3).to_string(index=False))
    print(sst[['arch', 'cond_id_or_group', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm']].round(3).to_string(index=False))
    print(cka.round(3).to_string(index=False))
    print(dbst[['arch', 'cond_id_or_group', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm']].round(3).to_string(index=False))
    print(slst[['arch', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
