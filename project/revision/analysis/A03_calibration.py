"""S12 analysis A03 / X11: calibration remedies on a like-for-like basis, confidence on wrong predictions, reliability bins.

Reads the ingested A03 notebook tables (`results/merged/A03{a,b,c}_a03_{cells,gaps,reliability}.csv`) and writes into results/merged/:
  A03_calibration.csv         arch x regime x method x cell: mean (over seeds; ensembles: the one ensemble) of the X11 metric set, with SD
  A03_gap_cells.csv           per arch x method x cell: the pretrained - scratch gap of ECE-15, paired t over seeds, Holm within (arch, method)
  A03_remedies_summary.csv    Table-15-style summary, strictly like-for-like (the same cells in every row): per arch x method x cell group:
                              mean ECE of both regimes, mean gap with the hierarchical CI, number of cells with gap > 0 and with a
                              Holm-significant gap > 0, per-seed paired test of the group mean, verdict by the X11 rule
  A03_remedies_mcdrop.csv     the same on the 35 cells of the MC-dropout profile (MobileNetV3), seed-level CI
  A03_conf_wrong.csv          confidence on wrong predictions for every group of cells (replaces v1 Table 14)
  A03_reliability.csv         pooled reliability bins with image-bootstrap intervals
and figures A03_fig_gap_by_method / A03_fig_reliability (PNG + PDF + data CSV) in results/figures/.

X11 rule: a remedy 'closes the gap' only if the 95 % CI of the mean gap includes or is below 0 ON THE CORRUPTED CELLS; clean-data results
are a separate block. Light pandas work on small tables. Run: python analysis/A03_calibration.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import config, stats  # noqa: E402

MERGED = os.path.join(REV, 'results', 'merged')
FIGS = os.path.join(REV, 'results', 'figures')
ARCHS = [('mobilenetv3', 'A03a'), ('shufflenetv2', 'A03b'), ('mobilevit', 'A03c')]
ARCH_LBL = {'mobilenetv3': 'MobileNetV3-S', 'shufflenetv2': 'ShuffleNetV2', 'mobilevit': 'MobileViT-XS'}
SEED_METHODS = ['uncal', 'ts_clean', 'ts_oracle', 'ts_loco', 'mcdrop']
ENS_METHODS = ['ens5a', 'ens5b', 'ens10', 'ens5a_ts', 'ens5b_ts']
METHOD_ORDER = ['uncal', 'ts_clean', 'ts_loco', 'ts_oracle', 'mcdrop', 'ens5a', 'ens5b', 'ens10', 'ens5a_ts', 'ens5b_ts']
CM = ['acc', 'ece15', 'adaece15', 'dece_l2', 'nll', 'brier', 'conf_wrong', 'conf_right', 'aurc', 'acc_cov80']
GROUPS = {'corr': lambda c: c.startswith('c10c_'), 'jpeg': lambda c: c.startswith('jpeg128_'), 'lowlight': lambda c: c.startswith('ll_add_'),
          'clean': lambda c: c == 'clean_test'}


def read(name):
    return pd.read_csv(os.path.join(MERGED, name))


def group_of(cid):
    for g, f in GROUPS.items():
        if f(cid):
            return g
    return None


def load():
    cells = pd.concat([read(f'{nb}_a03_cells.csv') for _, nb in ARCHS], ignore_index=True)
    gaps = pd.concat([read(f'{nb}_a03_gaps.csv') for _, nb in ARCHS], ignore_index=True)
    rel = pd.concat([read(f'{nb}_a03_reliability.csv') for _, nb in ARCHS], ignore_index=True)
    cells['group'] = cells.cond_id.map(group_of)
    return cells, gaps, rel


def calibration_table(cells):
    g = cells.groupby(['arch', 'regime', 'method', 'cond_id'])
    mean = g[CM + ['T']].mean()
    sd = g[['acc', 'ece15', 'nll', 'conf_wrong']].std(ddof=1).add_suffix('_sd')
    out = pd.concat([mean, sd, g.n_members.first(), g.size().rename('n_models')], axis=1).reset_index()
    out.to_csv(os.path.join(MERGED, 'A03_calibration.csv'), index=False)
    return out


def per_seed_cells(cells, method, metric='ece15'):
    d = cells[(cells.method == method) & cells.seed.notna()]
    return d.pivot_table(index=['arch', 'cond_id', 'seed'], columns='regime', values=metric).reset_index()


def gap_cells(cells):
    """per cell: gap = pre - scr, paired t over seeds (per-seed methods), Holm within (arch, method); ensembles: the sign only."""
    rows = []
    for arch, _ in ARCHS:
        for method in METHOD_ORDER:
            d = cells[(cells.arch == arch) & (cells.method == method)]
            if d.empty:
                continue
            block = []
            if method in SEED_METHODS:
                pv = d.pivot_table(index=['cond_id', 'seed'], columns='regime', values='ece15').reset_index()
                for cid, g in pv.groupby('cond_id'):
                    t = stats.paired_summary(g['pre'].to_numpy(), g['scr'].to_numpy(), B=2000)
                    block.append({'arch': arch, 'method': method, 'cond_id': cid, 'group': group_of(cid), 'mean_pre': t['mean_a'],
                                  'mean_scr': t['mean_b'], 'gap': t['mean_diff'], 'p_t': t['p_t'], 'n_seeds': t['n_seeds']})
                b = pd.DataFrame(block)
                b['p_t_holm'] = np.nan
                for grp, gi in b.groupby('group'):
                    b.loc[gi.index, 'p_t_holm'] = stats.holm(gi.p_t.values)            # Holm within the family: the cells of one group
            else:
                pv = d.pivot_table(index='cond_id', columns='regime', values='ece15').reset_index()
                b = pd.DataFrame({'arch': arch, 'method': method, 'cond_id': pv.cond_id, 'group': pv.cond_id.map(group_of),
                                  'mean_pre': pv['pre'], 'mean_scr': pv['scr'], 'gap': pv['pre'] - pv['scr'], 'p_t': np.nan, 'n_seeds': np.nan,
                                  'p_t_holm': np.nan})
            rows.append(b)
    df = pd.concat(rows, ignore_index=True)
    df['gap_positive'] = df.gap > 0
    df['holm_significant_positive'] = (df.gap > 0) & (df.p_t_holm < 0.05)
    df.to_csv(os.path.join(MERGED, 'A03_gap_cells.csv'), index=False)
    return df


def remedies_summary(gaps, gcells, cells):
    rows = []
    for arch, _ in ARCHS:
        for method in METHOD_ORDER:
            for group in ('corr', 'jpeg', 'lowlight', 'clean'):
                gs = gaps[(gaps.arch == arch) & (gaps.method == method) & (gaps.metric == 'ece15') & (gaps.group == group)]
                if gs.empty:
                    continue
                r = gs.iloc[0]
                c = gcells[(gcells.arch == arch) & (gcells.method == method) & (gcells.group == group)]
                row = {'arch': arch, 'method': method, 'group': group, 'n_cells': int(r.n_cells), 'ece_pre': r.mean_pre, 'ece_scr': r.mean_scr,
                       'gap': r.mean_diff, 'gap_lo': r.hboot_lo, 'gap_hi': r.hboot_hi, 'ci_kind': 'hierarchical' if method in SEED_METHODS else 'image',
                       'cells_gap_positive': int(c.gap_positive.sum()), 'cells_holm_sig_positive': int(c.holm_significant_positive.sum()) if method in SEED_METHODS else np.nan,
                       'closes_gap': bool(r.hboot_hi <= 0 or (r.hboot_lo <= 0 <= r.hboot_hi))}
                if method in SEED_METHODS:
                    ps = per_seed_cells(cells[cells.arch == arch], method)
                    ps = ps[ps.cond_id.map(group_of) == group].groupby('seed')[['pre', 'scr']].mean()
                    t = stats.paired_summary(ps['pre'].to_numpy(), ps['scr'].to_numpy(), B=10000)
                    row.update({'p_t_seeds': t['p_t'], 'bca_lo': t['bca_lo'], 'bca_hi': t['bca_hi'], 'dz': t['dz'], 'n_seeds': t['n_seeds']})
                for m in ('nll', 'conf_wrong'):
                    q = gaps[(gaps.arch == arch) & (gaps.method == method) & (gaps.metric == m) & (gaps.group == group)]
                    if len(q):
                        row[f'{m}_gap'], row[f'{m}_gap_lo'], row[f'{m}_gap_hi'] = q.iloc[0].mean_diff, q.iloc[0].hboot_lo, q.iloc[0].hboot_hi
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MERGED, 'A03_remedies_summary.csv'), index=False)
    return df


def mcdrop_summary(cells):
    """like-for-like on the 35 MC-dropout cells (MobileNetV3): every method restricted to those cells, seed-level BCa CI."""
    d = cells[cells.arch == 'mobilenetv3']
    cs = set(d[d.method == 'mcdrop'].cond_id)
    rows = []
    for method in ['uncal', 'ts_clean', 'ts_oracle', 'ts_loco', 'mcdrop']:
        x = d[(d.method == method) & d.cond_id.isin(cs)]
        if x.empty:
            continue
        for grp in ('all', 'corr'):
            y = x if grp == 'all' else x[x.cond_id.str.startswith('c10c_')]
            ps = y.pivot_table(index='seed', columns='regime', values='ece15', aggfunc='mean')
            t = stats.paired_summary(ps['pre'].to_numpy(), ps['scr'].to_numpy(), B=10000)
            rows.append({'method': method, 'cells': grp, 'n_cells': y.cond_id.nunique(), 'ece_pre': t['mean_a'], 'ece_scr': t['mean_b'], 'gap': t['mean_diff'],
                         'bca_lo': t['bca_lo'], 'bca_hi': t['bca_hi'], 'p_t': t['p_t'], 'n_seeds': t['n_seeds']})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MERGED, 'A03_remedies_mcdrop.csv'), index=False)
    return df


def conf_wrong_table(gaps, cells):
    """replaces v1 Table 14: mean confidence on wrong predictions, pre vs scr, per group of cells, plus the per-cell count."""
    rows = []
    for arch, _ in ARCHS:
        u = cells[(cells.arch == arch) & (cells.method == 'uncal')]
        pv = u.pivot_table(index=['cond_id', 'seed'], columns='regime', values='conf_wrong').reset_index().dropna()
        per_cell = []
        for cid, g in pv.groupby('cond_id'):
            t = stats.paired_summary(g['pre'].to_numpy(), g['scr'].to_numpy(), B=2000)
            per_cell.append({'cond_id': cid, 'group': group_of(cid), 'gap': t['mean_diff'], 'p_t': t['p_t']})
        pc = pd.DataFrame(per_cell)
        pc['p_holm'] = np.nan
        for grp, gi in pc.groupby('group'):
            pc.loc[gi.index, 'p_holm'] = stats.holm(gi.p_t.values)
        for group in ('corr', 'jpeg', 'lowlight', 'clean'):
            r = gaps[(gaps.arch == arch) & (gaps.method == 'uncal') & (gaps.metric == 'conf_wrong') & (gaps.group == group)].iloc[0]
            c = pc[pc.group == group]
            rows.append({'arch': arch, 'group': group, 'n_cells': len(c), 'conf_wrong_pre': r.mean_pre, 'conf_wrong_scr': r.mean_scr,
                         'gap': r.mean_diff, 'hboot_lo': r.hboot_lo, 'hboot_hi': r.hboot_hi,
                         'cells_pre_more_confident': int((c.gap > 0).sum()), 'cells_holm_sig_pre_more_confident': int(((c.gap > 0) & (c.p_holm < 0.05)).sum()),
                         'cells_scr_more_confident_holm_sig': int(((c.gap < 0) & (c.p_holm < 0.05)).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MERGED, 'A03_conf_wrong.csv'), index=False)
    return df


# ------------------------------------------------------------------------------------------------ figures
OI = {'pre': '#0072B2', 'scr': '#D55E00'}


def save(fig, name, data):
    os.makedirs(FIGS, exist_ok=True)
    data.to_csv(os.path.join(FIGS, f'{name}.csv'), index=False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIGS, f'{name}.{ext}'), dpi=200, bbox_inches='tight')


def figures(summ, rel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    s = summ[summ.group == 'corr']
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharex=False)
    for ax, (arch, _) in zip(axs, ARCHS):
        g = s[s.arch == arch].set_index('method').reindex([m for m in METHOD_ORDER if m in set(s[s.arch == arch].method)])
        y = np.arange(len(g))[::-1]
        ax.errorbar(g.gap, y, xerr=[g.gap - g.gap_lo, g.gap_hi - g.gap], fmt='o', ms=4, capsize=2, lw=1, color=OI['pre'])
        ax.axvline(0, color='k', lw=.8)
        ax.set_yticks(y, g.index)
        ax.set_xlabel('ECE gap pre - scr (corrupted cells)')
        ax.set_title(ARCH_LBL[arch])
    save(fig, 'A03_fig_gap_by_method', s)
    plt.close(fig)

    cells = ['clean_test', 'c10c_gaussian_noise_s3', 'jpeg128_pil420_q005']
    fig, axs = plt.subplots(3, 3, figsize=(8, 8))
    r = rel[(rel.method == 'uncal') & rel.cond_id.isin(cells)]
    for i, (arch, _) in enumerate(ARCHS):
        for j, cid in enumerate(cells):
            ax = axs[i, j]
            ax.plot([0, 1], [0, 1], color='k', lw=.8)
            for reg in ('pre', 'scr'):
                d = r[(r.arch == arch) & (r.cond_id == cid) & (r.regime == reg) & (r.n > 0)]
                ax.errorbar(d.mean_conf, d.acc, yerr=[(d.acc - d.acc_lo).clip(lower=0), (d.acc_hi - d.acc).clip(lower=0)], fmt='o-', ms=3, lw=1,
                            color=OI[reg], label='pretrained' if reg == 'pre' else 'scratch', capsize=1.5)
            ax.set_title(f'{ARCH_LBL[arch]}\n{cid}', fontsize=7)
            if i == 2:
                ax.set_xlabel('confidence')
            if j == 0:
                ax.set_ylabel('accuracy')
    axs[0, 0].legend(frameon=False, fontsize=7)
    save(fig, 'A03_fig_reliability', r)
    plt.close(fig)


def main():
    cells, gaps, rel = load()
    calibration_table(cells)
    gc = gap_cells(cells)
    summ = remedies_summary(gaps, gc, cells)
    mc = mcdrop_summary(cells)
    cw = conf_wrong_table(gaps, cells)
    rel.to_csv(os.path.join(MERGED, 'A03_reliability.csv'), index=False)
    figures(summ, rel)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(summ[summ.group == 'corr'][['arch', 'method', 'ece_pre', 'ece_scr', 'gap', 'gap_lo', 'gap_hi', 'cells_gap_positive', 'cells_holm_sig_positive', 'closes_gap']].round(4).to_string(index=False))
    print(mc.round(4).to_string(index=False))
    print(cw.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
