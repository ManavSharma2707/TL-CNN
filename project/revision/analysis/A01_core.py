"""S10 analysis A01 (X1-X3): core metrics, statistics battery, OOD, claim coverage and figures.

Reads the ingested notebook tables `results/merged/A01{a,b,c}_s{1,2,3}_*.csv` (image level, from the logit bank) and
`R03{a,b,c}_metrics.csv`, writes (all in results/merged/):
  A01_core_metrics.csv   long format, 3 archs x 20 models x 182 core conditions (RESULTS_SCHEMA)
  A01_mce.csv            per model: mCE, both relative mCEs, CE of the 15 corruptions
  stats_A01.csv          the X2 template: one row per (arch, comparison); Holm within the families of X2
  A01_ood.csv            per-model OOD table and the pretrained - scratch contrasts (hierarchical bootstrap)
  A01_claim_coverage.csv headline claims x arch, with the interpretation rule of X1 / X3 applied
and figures (PNG + PDF, each with its data CSV) in results/figures/.

Pure pandas / numpy / scipy on small tables: seconds on a laptop. Run: python analysis/A01_core.py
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
ARCHS = [('mobilenetv3', 'A01a'), ('shufflenetv2', 'A01b'), ('mobilevit', 'A01c')]
CORR = config.CIFAR10C_CORRUPTIONS
SEV = range(1, 6)
JPEG_Q5 = 'jpeg128_pil420_q005'
OOD_SRC = ['c100', 'svhn', 'dtd']
B_BCA = 10000
MARGIN_ACC, MARGIN_CE = 1.0, 0.01        # TOST margins of X2 (accuracy points / corruption error)


def read(name):
    return pd.read_csv(os.path.join(MERGED, name))


# ------------------------------------------------------------------------------------------------ core tables
def core_tables():
    cells = pd.concat([read(f'{nb}_s1_a01_cells.csv') for _, nb in ARCHS], ignore_index=True)
    cols = ['arch', 'regime', 'seed', 'model_id', 'cond_id', 'family', 'n', 'acc', 'top5', 'ece15', 'adaece15', 'dece_l2',
            'nll', 'brier', 'conf_wrong', 'aurc', 'acc_cov80']
    core = cells[cols + ['conf_right']].drop(columns='conf_right').sort_values(['arch', 'regime', 'seed', 'cond_id'])
    core.to_csv(os.path.join(MERGED, 'A01_core_metrics.csv'), index=False)

    acc = cells.pivot_table(index=['arch', 'regime', 'seed', 'model_id'], columns='cond_id', values='acc')
    rows = []
    for (arch, regime, seed, mid), r in acc.iterrows():
        ce = {c: 1.0 - np.mean([r[f'c10c_{c}_s{s}'] for s in SEV]) / 100.0 for c in CORR}
        rows.append({'arch': arch, 'regime': regime, 'seed': seed, 'model_id': mid, 'mce': np.mean(list(ce.values())),
                     **{f'ce_{c}': v for c, v in ce.items()}})
    mce = pd.DataFrame(rows)
    # relative mCE of a model = its CE / the CE of the scratch mean of the same architecture (ratio of means) and the mean of
    # the per-corruption ratios (v1 definition); both are 'relative to the scratch regime of the same arch', so scratch ~ 1
    scr = mce[mce.regime == 'scr'].groupby('arch')[[f'ce_{c}' for c in CORR]].mean()
    out = []
    for _, r in mce.iterrows():
        ref = scr.loc[r.arch]
        ratios = np.array([r[f'ce_{c}'] / ref[f'ce_{c}'] for c in CORR])
        out.append({'rel_mce_meanratio': ratios.mean(),
                    'rel_mce_ratiomeans': np.mean([r[f'ce_{c}'] for c in CORR]) / ref.mean()})
    mce = pd.concat([mce, pd.DataFrame(out)], axis=1)
    lead = ['arch', 'regime', 'seed', 'model_id', 'mce', 'rel_mce_meanratio', 'rel_mce_ratiomeans']
    mce[lead + [f'ce_{c}' for c in CORR]].to_csv(os.path.join(MERGED, 'A01_mce.csv'), index=False)
    return cells, acc


# ------------------------------------------------------------------------------------------------ the X2 battery
def series(cells_arch, col, cond_ids):
    """per-seed value (mean over cond_ids) for every model; returns {regime: Series indexed by seed}."""
    d = cells_arch[cells_arch.cond_id.isin(cond_ids)].groupby(['regime', 'seed'])[col].mean()
    return d['pre'].sort_index(), d['scr'].sort_index()


def add_row(rows, arch, topic_family, metric, group, pre, scr, margin, scale=1.0, higher_is_better=True, rng=None):
    pre, scr = np.asarray(pre, float) * scale, np.asarray(scr, float) * scale
    r = stats.paired_summary(pre, scr, B=B_BCA, rng=rng)
    d = pre - scr
    r['tost_p'] = stats.tost_paired(d, margin * scale if scale != 1.0 else margin)
    rows.append({'topic': 'A01', 'family': topic_family, 'arch': arch, 'contrast': 'pre-scr', 'metric': metric,
                 'cond_id_or_group': group, **r, 'higher_is_better': higher_is_better})


def battery(cells):
    rng = np.random.default_rng(2026)
    hb = {nb: read(f'{nb}_s3_a01_hboot.csv') for _, nb in ARCHS}
    mc = {nb: read(f'{nb}_s3_a01_mcnemar.csv') for _, nb in ARCHS}
    oh = {nb: read(f'{nb}_s2_a01_ood_hboot.csv') for _, nb in ARCHS}
    ood = {nb: read(f'{nb}_s2_a01_ood.csv') for _, nb in ARCHS}
    rows = []
    for arch, nb in ARCHS:
        c = cells[cells.arch == arch]
        # (c) headline family
        for metric, cid in (('acc', 'clean_test'), ('top5', 'clean_test'), ('acc', JPEG_Q5)):
            pre, scr = series(c, metric, [cid])
            fam = 'headline' if metric == 'acc' else 'extra'
            add_row(rows, arch, fam, metric, cid, pre.values, scr.values, MARGIN_ACC)
        ce = {k: (1.0 - series(c, 'acc', [f'c10c_{k}_s{s}' for s in SEV])[0].values / 100.0,
                  1.0 - series(c, 'acc', [f'c10c_{k}_s{s}' for s in SEV])[1].values / 100.0) for k in CORR}
        add_row(rows, arch, 'headline', 'mce', 'all', np.mean([ce[k][0] for k in CORR], 0), np.mean([ce[k][1] for k in CORR], 0),
                MARGIN_CE, higher_is_better=False)
        pre_e, scr_e = series(c, 'ece15', [f'c10c_{k}_s{s}' for k in CORR for s in SEV])
        add_row(rows, arch, 'headline', 'ece15', 'corr_mean', pre_e.values, scr_e.values, 0.01, higher_is_better=False)
        o = ood[nb]
        for score in ('msp', 'energy', 'maxlogit'):
            per = o[o.score == score].groupby(['regime', 'seed']).auroc.mean()
            fam = 'headline' if score == 'msp' else 'extra'
            add_row(rows, arch, fam, f'auroc_{score}', 'avg3', per['pre'].sort_index().values, per['scr'].sort_index().values, 0.01)
        for src in OOD_SRC:
            per = o[(o.score == 'msp') & (o.source == src)].set_index(['regime', 'seed']).auroc
            add_row(rows, arch, 'ood_source', 'auroc_msp', src, per['pre'].sort_index().values, per['scr'].sort_index().values, 0.01)
        # (a) 15 per-corruption CE
        for k in CORR:
            add_row(rows, arch, 'per_corruption', 'ce', k, ce[k][0], ce[k][1], MARGIN_CE, higher_is_better=False)
        # (b) 75 cells
        for k in CORR:
            for s in SEV:
                pre, scr = series(c, 'acc', [f'c10c_{k}_s{s}'])
                add_row(rows, arch, 'cells75', 'acc', f'c10c_{k}_s{s}', pre.values, scr.values, MARGIN_ACC)
    df = pd.DataFrame(rows)
    # Holm within (arch, family) for the families of X2 (headline, per_corruption, cells75); the others are descriptive
    df['p_t_holm'] = np.nan
    df['p_w_holm'] = np.nan
    for (arch, fam), g in df.groupby(['arch', 'family']):
        if fam in ('headline', 'per_corruption', 'cells75', 'ood_source'):
            df.loc[g.index, 'p_t_holm'] = stats.holm(g.p_t.values)
            df.loc[g.index, 'p_w_holm'] = stats.holm(g.p_w.values)
    # image-level columns from the notebook: hierarchical bootstrap CI and McNemar-Fisher
    df['hboot_lo'] = np.nan
    df['hboot_hi'] = np.nan
    df['mcnemar_fisher_p'] = np.nan
    for arch, nb in ARCHS:
        h, m, oo = hb[nb], mc[nb], oh[nb]
        mf = m[m.level == 'fisher'].set_index('cond_id').p
        for i in df.index[df.arch == arch]:
            metric, grp = df.at[i, 'metric'], df.at[i, 'cond_id_or_group']
            key = {'acc': ('acc', grp), 'top5': (None, None), 'mce': ('mce', 'all'), 'ece15': ('ece15', 'corr_mean'),
                   'ce': ('ce', grp)}.get(metric, (None, None))
            sel = h[(h.metric == key[0]) & (h.unit == key[1])] if key[0] else h.iloc[0:0]
            if metric.startswith('auroc_'):
                score = metric.split('_', 1)[1]
                sel = oo[(oo.score == score) & (oo.group == grp)]
            if len(sel):
                df.at[i, 'hboot_lo'], df.at[i, 'hboot_hi'] = float(sel.hboot_lo.iloc[0]), float(sel.hboot_hi.iloc[0])
            if metric == 'acc' and grp in mf.index:
                df.at[i, 'mcnemar_fisher_p'] = float(mf[grp])
    df['per_seed_diffs'] = df.per_seed_diffs.map(json.dumps)
    df.to_csv(os.path.join(MERGED, 'stats_A01.csv'), index=False)
    return df, oh


def claims(df, oh):
    out = []

    def one(arch, name, rule, ok, mean, lo, hi, p, note=''):
        out.append({'claim': name, 'arch': arch, 'rule': rule, 'satisfied': bool(ok), 'mean_diff': mean, 'hboot_lo': lo,
                    'hboot_hi': hi, 'p_t_holm': p, 'note': note})

    for arch, _ in ARCHS:
        d = df[df.arch == arch]
        g = lambda m, grp, fam=None: d[(d.metric == m) & (d.cond_id_or_group == grp) & ((d.family == fam) if fam else True)].iloc[0]
        r = g('mce', 'all')
        one(arch, 'pretraining lowers mCE', 'Holm p<0.05 and hierarchical CI excludes 0', r.p_t_holm < 0.05 and r.hboot_hi < 0,
            r.mean_diff, r.hboot_lo, r.hboot_hi, r.p_t_holm)
        r = g('acc', 'clean_test', 'headline')
        one(arch, 'pretraining raises clean accuracy', 'Holm p<0.05 and hierarchical CI excludes 0', r.p_t_holm < 0.05 and r.hboot_lo > 0,
            r.mean_diff, r.hboot_lo, r.hboot_hi, r.p_t_holm)
        r = g('acc', JPEG_Q5, 'headline')
        one(arch, 'pretrained models are worse at JPEG q5 (deficit)', 'Holm p<0.05 and hierarchical CI excludes 0',
            r.p_t_holm < 0.05 and r.hboot_hi < 0, r.mean_diff, r.hboot_lo, r.hboot_hi, r.p_t_holm)
        r = g('auroc_msp', 'avg3', 'headline')
        one(arch, 'pretraining improves OOD detection (MSP, 3-source AUROC)', 'Holm p<0.05 and hierarchical CI excludes 0',
            r.p_t_holm < 0.05 and r.hboot_lo > 0, r.mean_diff, r.hboot_lo, r.hboot_hi, r.p_t_holm)
        e = g('auroc_energy', 'avg3')
        one(arch, 'pretraining improves OOD detection (energy, 3-source AUROC)', 'raw paired p<0.05 and hierarchical CI excludes 0 (not in the headline family)',
            e.p_t < 0.05 and e.hboot_lo > 0, e.mean_diff, e.hboot_lo, e.hboot_hi, np.nan)
        r = g('ece15', 'corr_mean', 'headline')
        one(arch, 'pretraining lowers mean ECE under corruption', 'Holm p<0.05 and hierarchical CI excludes 0',
            r.p_t_holm < 0.05 and r.hboot_hi < 0, r.mean_diff, r.hboot_lo, r.hboot_hi, r.p_t_holm)
        pc = d[d.family == 'per_corruption']
        rev = pc[(pc.mean_diff > 0) & (pc.p_t_holm < 0.05)]                      # CE higher for pretrained = a reversal
        one(arch, 'significant per-corruption reversal (pretrained worse)', 'Holm p<0.05 across the 15 corruptions of the arch',
            len(rev) > 0, float(rev.mean_diff.mean()) if len(rev) else np.nan, np.nan, np.nan, float(rev.p_t_holm.min()) if len(rev) else np.nan,
            ','.join(rev.cond_id_or_group))
        eq = pc[pc.cond_id_or_group == 'pixelate'].iloc[0]
        one(arch, 'pixelate: no difference (TOST, margin 0.01 CE)', 'TOST p<0.05', eq.tost_p < 0.05, eq.mean_diff, eq.bca_lo, eq.bca_hi, eq.tost_p)
    cov = pd.DataFrame(out)
    cov.to_csv(os.path.join(MERGED, 'A01_claim_coverage.csv'), index=False)
    return cov


# ------------------------------------------------------------------------------------------------ figures
OI = {'pre': '#0072B2', 'scr': '#D55E00', 'k': '#444444'}            # Okabe-Ito, colour-blind safe
ARCH_LBL = {'mobilenetv3': 'MobileNetV3-S', 'shufflenetv2': 'ShuffleNetV2', 'mobilevit': 'MobileViT-XS'}


def save(fig, name, data):
    os.makedirs(FIGS, exist_ok=True)
    data.to_csv(os.path.join(FIGS, f'{name}.csv'), index=False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIGS, f'{name}.{ext}'), dpi=200, bbox_inches='tight')


def figures(cells, mce, df, oh):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    rng = np.random.default_rng(0)

    def bars(name, ylabel, vals, title):
        fig, axs = plt.subplots(1, 3, figsize=(8, 2.8), sharey=False)
        for ax, (arch, _) in zip(axs, ARCHS):
            for j, reg in enumerate(('pre', 'scr')):
                v = vals[(vals.arch == arch) & (vals.regime == reg)].value.values
                ax.bar(j, v.mean(), color=OI[reg], alpha=.45, width=.6)
                ax.errorbar(j, v.mean(), yerr=1.96 * v.std(ddof=1) / np.sqrt(len(v)), color='k', capsize=3, lw=1)
                ax.scatter(j + rng.uniform(-.18, .18, len(v)), v, s=9, color=OI[reg], edgecolor='k', lw=.4, zorder=3)
            ax.set_xticks([0, 1], ['pretrained', 'scratch'])
            ax.set_title(ARCH_LBL[arch])
        axs[0].set_ylabel(ylabel)
        fig.suptitle(title, y=1.03)
        save(fig, name, vals)
        plt.close(fig)

    clean = cells[cells.cond_id == 'clean_test'][['arch', 'regime', 'seed', 'acc']].rename(columns={'acc': 'value'})
    bars('A01_fig_clean', 'clean top-1 (%)', clean, 'Clean accuracy, 10 seeds (points), mean and 95 % t-interval')
    m = mce[['arch', 'regime', 'seed', 'mce']].rename(columns={'mce': 'value'})
    bars('A01_fig_mce', 'mCE (error fraction)', m, 'mCE over the 15 CIFAR-10-C corruptions, 10 seeds')

    # per-corruption forest of CE differences (pre - scr; negative = pretraining helps), Holm marks
    pc = df[df.family == 'per_corruption'].copy()
    fig, axs = plt.subplots(1, 3, figsize=(9, 4.2), sharey=True)
    for ax, (arch, _) in zip(axs, ARCHS):
        g = pc[pc.arch == arch].set_index('cond_id_or_group').loc[CORR]
        y = np.arange(len(CORR))[::-1]
        ax.errorbar(g.mean_diff, y, xerr=[g.mean_diff - g.hboot_lo, g.hboot_hi - g.mean_diff], fmt='o', ms=4, color=OI['pre'], capsize=2, lw=1)
        sig = g.p_t_holm.values < 0.05
        ax.scatter(g.hboot_hi.values[sig] + 0.012, y[sig], marker='*', color='k', s=30, zorder=4)
        ax.axvline(0, color=OI['k'], lw=.8)
        ax.set_yticks(y, [c.replace('_', ' ') for c in CORR])
        ax.set_title(ARCH_LBL[arch])
        ax.set_xlabel('CE(pre) - CE(scr)')
    fig.suptitle('Per-corruption error difference with 95 % hierarchical-bootstrap intervals; * = Holm p < 0.05 (15 corruptions)', y=1.0)
    save(fig, 'A01_fig_per_corruption_forest', pc[['arch', 'cond_id_or_group', 'mean_diff', 'hboot_lo', 'hboot_hi', 'p_t', 'p_t_holm']])
    plt.close(fig)

    # OOD AUROC panels
    fig, axs = plt.subplots(1, 3, figsize=(8.5, 2.9), sharey=True)
    rows = []
    for ax, (arch, nb) in zip(axs, ARCHS):
        h = oh[nb]
        for si, score in enumerate(('msp', 'energy')):
            for gi, grp in enumerate(OOD_SRC + ['avg3']):
                r = h[(h.score == score) & (h.group == grp)].iloc[0]
                for reg, off in (('pre', -.17), ('scr', .17)):
                    x = gi + off + si * 0.0
                    if si == 0:
                        ax.errorbar(x, r[f'mean_{reg}'], yerr=[[r[f'mean_{reg}'] - r[f'{reg}_lo']], [r[f'{reg}_hi'] - r[f'mean_{reg}']]],
                                    fmt='o', color=OI[reg], capsize=2, ms=4, label=('pretrained' if reg == 'pre' else 'scratch') if gi == 0 else None)
                rows.append({'arch': arch, 'score': score, 'group': grp, 'mean_pre': r.mean_pre, 'mean_scr': r.mean_scr,
                             'diff': r.mean_diff, 'hboot_lo': r.hboot_lo, 'hboot_hi': r.hboot_hi})
        ax.set_xticks(range(4), ['CIFAR-100', 'SVHN', 'DTD', 'average'])
        ax.set_title(ARCH_LBL[arch])
    axs[0].set_ylabel('AUROC (MSP)')
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, 'A01_fig_ood_auroc', pd.DataFrame(rows))
    plt.close(fig)

    # effect-size forest: d_z of the headline family
    hd = df[(df.family == 'headline')].copy()
    hd['label'] = hd.metric + ' ' + hd.cond_id_or_group
    labs = list(dict.fromkeys(hd.label))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k, (arch, _) in enumerate(ARCHS):
        g = hd[hd.arch == arch].set_index('label')
        ok = np.isfinite(g.dz.reindex(labs).values)
        y = np.arange(len(labs))[::-1] + (k - 1) * 0.22
        dz = g.dz.reindex(labs).values
        lo, hi = g.dz_ci_lo.reindex(labs).values, g.dz_ci_hi.reindex(labs).values
        ax.errorbar(dz[ok], y[ok], xerr=[(dz - lo)[ok], (hi - dz)[ok]], fmt='o', ms=4, capsize=2, lw=1,
                    color=['#0072B2', '#009E73', '#CC79A7'][k], label=ARCH_LBL[arch])
    ax.axvline(0, color=OI['k'], lw=.8)
    ax.set_yticks(np.arange(len(labs))[::-1], labs)
    ax.set_xlabel('Cohen d_z (pre - scr, paired by seed) with 95 % noncentral-t CI')
    ax.legend(frameon=False, fontsize=8)
    save(fig, 'A01_fig_effect_sizes', hd[['arch', 'label', 'dz', 'dz_ci_lo', 'dz_ci_hi', 'gz', 'n_seeds']])
    plt.close(fig)


def main():
    cells, _ = core_tables()
    mce = pd.read_csv(os.path.join(MERGED, 'A01_mce.csv'))
    df, oh = battery(cells)
    cov = claims(df, oh)
    figures(cells, mce, df, oh)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 70)
    print(cov[['claim', 'arch', 'satisfied', 'mean_diff', 'hboot_lo', 'hboot_hi', 'p_t_holm', 'note']].to_string(index=False))
    print(f'\n{len(df)} statistics rows; {len(cells)} core-metric rows; figures in {FIGS}')


if __name__ == '__main__':
    main()
