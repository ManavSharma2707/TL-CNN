"""S14 analysis A05 / X8: causal layer localisation.

  X8a  cumulative ladders (re-init the first k stages, last k stages, freeze the first k) with the k = 0 re-fine-tuning control
  X8b  single-stage re-initialisation (MobileNetV3, 13 stages)
  X8e  plasticity controls (LR x 10, shrink-and-perturb, transplant of the scratch stages) against re-initialisation
  X8c  model stitching: JPEG robustness follows the front donor?  (pair types 1-5; controls for the stitching penalty)
  X8d  per-layer relative representation change under JPEG, CKA under JPEG, grating response (HFI), band sensitivity: pre vs scratch per layer with
       Holm across layers and the first diverging layer
  X8f  CKA under JPEG fine-tuning (layers with activation variance < 1e-8 are excluded and listed)

Per-seed paired tests (n = 3 seeds for the ladders / stitching, 2 for the single-stage map, 5 for the per-layer probes): the exact Wilcoxon test is not
informative below n = 6 and is flagged. Recovery = (variant - re-fine-tuned control) / (scratch - control) of JPEG-q5 accuracy; `clean_cost` = control - variant.
Writes results/merged/A05_ladder.csv, stats_A05_ladder.csv, A05_stitching.csv, stats_A05_stitching.csv, A05_layer_pre_scr.csv, A05_first_divergence.csv,
A05_cka_ft.csv and figures. Run: python analysis/A05_layerwise.py
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402
from revcore import stats  # noqa: E402

ARCH = {'mnv3': 'mobilenetv3', 'shuf': 'shufflenetv2', 'mvit': 'mobilevit'}
LADDER_TABLES = {'mnv3': ['R08a_s1_metrics', 'R08a_s2_metrics', 'R08b_s1_metrics'], 'shuf': ['R08b_s1_metrics'], 'mvit': ['R08b_s2_metrics']}
BASE_TABLES = {'mnv3': ['R03a_metrics'], 'shuf': ['R03b_metrics'], 'mvit': ['R03c_s1_metrics']}
SEEDS = [42, 123, 2026]
JPEG_GRID = [3, 5, 8, 10]


def ladder_metrics(met):
    """per model: clean, JPEG q5, mean JPEG q in {3,5,8,10}, error at severity 3 over the 15 corruptions, ECE."""
    acc = met.pivot_table(index='model_id', columns='cond_id', values='acc', aggfunc='first')
    ece = met.pivot_table(index='model_id', columns='cond_id', values='ece15', aggfunc='first')
    out = pd.DataFrame(index=acc.index)
    out['clean'] = acc['clean_test']
    out['jpeg5'] = acc['jpeg128_pil420_q005']
    jq = [f'jpeg128_pil420_q{q:03d}' for q in JPEG_GRID if f'jpeg128_pil420_q{q:03d}' in acc.columns]
    out['jpeg_mean'] = acc[jq].mean(axis=1)
    cs = [f'c10c_{c}_s3' for c in C.CORR if f'c10c_{c}_s3' in acc.columns]
    out['ce_s3'] = 1 - acc[cs].mean(axis=1) / 100 if len(cs) == 15 else np.nan
    out['ece_clean'] = ece['clean_test']
    out['retention'] = out.jpeg5 / out.clean
    return out.reset_index()


def parse(df):
    p = df.model_id.str.split('__', expand=True)
    df = df.assign(regime=p[2], variant=p[4])
    df['seed'] = df.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
    return df


# ------------------------------------------------------------------------------------------------ X8a / X8b / X8e
def ladders():
    rows, stat_rows = [], []
    for arch, names in LADDER_TABLES.items():
        met = pd.concat([C.read(n) for n in names], ignore_index=True)
        met = C.parse_ids(met)
        met = met[met.arch_short == arch].drop_duplicates(['model_id', 'cond_id'])
        lm = parse(ladder_metrics(met))
        base = C.parse_ids(pd.concat([C.read(n) for n in BASE_TABLES[arch]], ignore_index=True))
        base = base[(base.arch_short == arch) & (base.variant == 'base')]
        base = base[base.model_id.str.extract(r'__s(\d+)__')[0].astype(int).isin(SEEDS)]
        bm = parse(ladder_metrics(base[base.cond_id.isin(set(met.cond_id))]))
        bm['variant'] = bm.regime + '_base'                                           # pre_base, scr_base
        allm = pd.concat([lm.assign(arch=arch), bm.assign(arch=arch)], ignore_index=True)
        for _, r in allm.iterrows():
            kind = re.match(r'(reinitF|reinitL|freezeF|reinitO)(\d+)$', r.variant)
            rows.append({'arch': arch, 'seed': r.seed, 'intervention': kind.group(1) if kind else r.variant, 'k_or_i': int(kind.group(2)) if kind else np.nan,
                         'model_id': r.model_id, 'clean_acc': r.clean, 'jpeg_q005_acc': r.jpeg5, 'jpeg_mean_q3_10': r.jpeg_mean, 'ce_sev3': r.ce_s3,
                         'ece_clean': r.ece_clean, 'retention': r.retention})
        piv = {m: allm.pivot_table(index='seed', columns='variant', values=m) for m in ('clean', 'jpeg5', 'jpeg_mean', 'ce_s3', 'retention')}
        variants = [v for v in allm.variant.unique() if v not in ('pre_base', 'scr_base')]
        for v in variants:
            fam = ('ladder' if re.match(r'reinitF|reinitL|freezeF', v) else 'single_stage' if v.startswith('reinitO') else 'plasticity')
            for m in ('clean', 'jpeg5', 'jpeg_mean', 'ce_s3', 'retention'):
                for ref in ('reinitF0', 'scr_base'):
                    if ref in piv[m].columns and v != ref:
                        r = C.contrast(piv[m], ARCH[arch], v, ref, m, family=f'{fam}_vs_{ref}', group=fam)
                        if r:
                            stat_rows.append(r)
        # recovery of the JPEG-q5 deficit per variant: (v - F0) / (scr - F0), mean over seeds
        j = piv['jpeg5']
        for v in variants:
            if 'reinitF0' in j.columns and v in j.columns:
                gap = (j['scr_base'] - j['reinitF0'])
                rec = ((j[v] - j['reinitF0']) / gap).dropna()
                cost = (piv['clean']['reinitF0'] - piv['clean'][v]).dropna()
                rows.append({'arch': arch, 'seed': np.nan, 'intervention': v, 'k_or_i': np.nan, 'model_id': 'summary', 'clean_acc': np.nan,
                             'jpeg_q005_acc': np.nan, 'recovery_of_jpeg_deficit': float(rec.mean()), 'recovery_sd': float(rec.std(ddof=1)),
                             'clean_cost': float(cost.mean()), 'n_seeds': int(rec.notna().sum())})
    lad = pd.DataFrame(rows)
    lad.to_csv(os.path.join(C.MERGED, 'A05_ladder.csv'), index=False)
    st = C.finish(stat_rows, keys=('family', 'arch', 'contrast'))
    st.to_csv(os.path.join(C.MERGED, 'stats_A05_ladder.csv'), index=False)
    return lad, st


# ----------------------------------------------------------------------------------------------------- X8c
STITCH = re.compile(r'F(?P<front>pre|scr|raw|imnet[a-z]*)(?P<fs>\d*)B(?P<back>pre|scr)(?P<bs>\d+)c(?P<cut>\d+)$')


def stitching():
    met = pd.concat([C.read('R08c_s2_metrics')], ignore_index=True)
    met = C.parse_ids(met)
    acc = met.pivot_table(index='model_id', columns='cond_id', values='acc', aggfunc='first')
    d = pd.DataFrame({'clean': acc['clean_test'], 'jpeg5': acc['jpeg128_pil420_q005'],
                      'jpeg_mean': acc[[f'jpeg128_pil420_q{q:03d}' for q in JPEG_GRID]].mean(axis=1), 'noise_s3': acc['c10c_gaussian_noise_s3']}).reset_index()
    d['retention'] = d.jpeg5 / d.clean
    d = C.parse_ids(d)
    parts = d.variant.str.extract(STITCH.pattern)
    d = pd.concat([d, parts], axis=1)
    d['cut'] = d.cut.astype(int)
    d['pair'] = d.bs                                      # paired by the back receiver (same back model, different front donor)

    def ptype(r):
        if r.front == 'scr' and r.back == 'pre':
            return '1_scrF_preB' if r.fs == r.bs else 'other'
        if r.front == 'pre' and r.back == 'scr':
            return '2_preF_scrB'
        if r.front == 'pre' and r.back == 'pre':
            return '3_preF_preB_ctrl'
        if r.front == 'scr' and r.back == 'scr':
            return '4_scrF_scrB_ctrl'
        if str(r.front).startswith(('raw', 'imnet')):
            return '5_rawF_scrB'
        return 'other'
    d['ptype'] = d.apply(ptype, axis=1)
    d['arch'] = d.arch_short
    means = d.groupby(['arch', 'cut', 'ptype'])[['clean', 'jpeg5', 'jpeg_mean', 'noise_s3', 'retention']].agg(['mean', 'std']).reset_index()
    means.columns = ['_'.join(c).strip('_') for c in means.columns]
    means['n_models'] = d.groupby(['arch', 'cut', 'ptype']).size().values
    means.to_csv(os.path.join(C.MERGED, 'A05_stitching.csv'), index=False)
    rows = []
    for (arch, cut), g in d.groupby(['arch', 'cut']):
        for metric in ('retention', 'jpeg5', 'clean'):
            piv = g.groupby(['pair', 'ptype'])[metric].mean().unstack('ptype')
            # effect of the FRONT donor holding the back receiver fixed: back = pre: type 1 (scr front) - type 3 (pre front); back = scr: type 4 - type 2
            for a, b, label in (('1_scrF_preB', '3_preF_preB_ctrl', 'front scr vs pre (back pre)'), ('4_scrF_scrB_ctrl', '2_preF_scrB', 'front scr vs pre (back scr)')):
                if a in piv and b in piv:
                    r = C.contrast(piv, arch, a, b, metric, family='stitching_front_effect', group=f'cut {cut}: {label}')
                    if r:
                        r['cut'] = cut
                        rows.append(r)
    st = C.finish(rows, keys=('family', 'arch', 'cut'))
    st.to_csv(os.path.join(C.MERGED, 'stats_A05_stitching.csv'), index=False)
    return means, st


# ----------------------------------------------------------------------------------------------------- X8d
def layers():
    out, first = [], []
    specs = [('R08c_s1_probe_rdelta', 'rdelta_mean', 'variant', 'rdelta'), ('R08c_s1_probe_cka_jpeg', 'cka', 'variant', 'cka_jpeg'),
             ('R08c_s1_probe_hfi', 'hfi', None, 'hfi'), ('R08c_s1_probe_band', 'rdelta_mean', 'variant', 'band')]
    for name, col, var, label in specs:
        df = C.read(name)
        df = df[df.regime.isin(['pre', 'scr'])]
        df['variant'] = df[var] if var else 'hfi'
        for (arch, variant), g in df.groupby(['arch', 'variant']):
            piv = g.pivot_table(index=['layer', 'depth', 'seed'], columns='regime', values=col).reset_index()
            res = []
            for (layer, depth), h in piv.groupby(['layer', 'depth']):
                if len(h) < 3:
                    continue
                t = stats.paired_summary(h['pre'].to_numpy(), h['scr'].to_numpy(), B=2000)
                res.append({'metric': label, 'variant': variant, 'arch': arch, 'layer': layer, 'depth': depth, 'n_seeds': t['n_seeds'], 'pre': t['mean_a'],
                            'scr': t['mean_b'], 'diff': t['mean_diff'], 'p_t': t['p_t'], 'dz': t['dz']})
            r = pd.DataFrame(res).sort_values('depth')
            r['p_t_holm'] = stats.holm(r.p_t.values)
            out.append(r)
            sig = r[(r.p_t_holm < 0.05)]
            first.append({'metric': label, 'variant': variant, 'arch': arch, 'n_layers': len(r), 'n_sig_layers': len(sig),
                          'first_diverging_layer': sig.layer.iloc[0] if len(sig) else '', 'first_diverging_depth': float(sig.depth.iloc[0]) if len(sig) else np.nan,
                          'direction_at_first': float(np.sign(sig['diff'].iloc[0])) if len(sig) else np.nan,
                          'share_sig_in_first_half': float((sig.depth <= 0.5).mean()) if len(sig) else np.nan})
    lay = pd.concat(out, ignore_index=True)
    lay.to_csv(os.path.join(C.MERGED, 'A05_layer_pre_scr.csv'), index=False)
    fd = pd.DataFrame(first)
    fd.to_csv(os.path.join(C.MERGED, 'A05_first_divergence.csv'), index=False)
    return lay, fd


# ----------------------------------------------------------------------------------------------------- X8f
def cka_ft():
    d = C.read('R08c_s1_cka_ft')
    d = d.assign(arch_short=d.model_id.str.split('__').str[1])
    g = d.groupby(['arch', 'layer', 'depth', 'low_variance']).cka.agg(['mean', 'std', 'count']).reset_index().rename(columns={'std': 'sd', 'count': 'n_seeds'})
    g['ci_lo'] = g['mean'] - 4.303 * g.sd / np.sqrt(g.n_seeds)              # t(0.975, df = 2); n = 3 seeds
    g['ci_hi'] = g['mean'] + 4.303 * g.sd / np.sqrt(g.n_seeds)
    g['excluded_low_variance'] = g.low_variance
    g.to_csv(os.path.join(C.MERGED, 'A05_cka_ft.csv'), index=False)
    return g


def figures(lad, lay, cka):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, arch in zip(axs, ARCH):
        g = lad[(lad.arch == arch) & lad.model_id.ne('summary') & (lad.intervention == 'reinitF')].groupby('k_or_i').jpeg_q005_acc.agg(['mean', 'std'])
        ax.errorbar(g.index, g['mean'], yerr=g['std'], fmt='o-', color='#0072B2', capsize=2, ms=4, label='re-init first k')
        for ref, col, lab in (('scr_base', '#D55E00', 'scratch'), ('pre_base', '#444444', 'pretrained')):
            r = lad[(lad.arch == arch) & (lad.intervention == ref)].jpeg_q005_acc
            ax.axhline(r.mean(), color=col, ls='--', lw=1, label=lab)
        ax.set_xlabel('k (stages re-initialised)')
        ax.set_title(arch)
    axs[0].set_ylabel('JPEG q5 accuracy (%)')
    axs[0].legend(frameon=False, fontsize=7)
    C.save_fig(fig, 'A05_fig_ladder', lad[lad.model_id.ne('summary')])
    plt.close(fig)
    r = lay[(lay.metric == 'rdelta') & (lay.variant == 'jpeg_q5')]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, arch in zip(axs, ('mobilenetv3', 'shufflenetv2', 'mobilevit')):
        g = r[r.arch == arch].sort_values('depth')
        ax.plot(g.depth, g.pre, color='#0072B2', label='pretrained')
        ax.plot(g.depth, g.scr, color='#D55E00', label='scratch')
        sig = g[g.p_t_holm < 0.05]
        ax.scatter(sig.depth, np.maximum(sig.pre, sig.scr) * 1.02, marker='*', color='k', s=12)
        ax.set_xlabel('normalised depth')
        ax.set_title(arch)
    axs[0].set_ylabel('relative representation change, JPEG q5')
    axs[0].legend(frameon=False, fontsize=7)
    C.save_fig(fig, 'A05_fig_layer_rdelta', r)
    plt.close(fig)


def main():
    lad, lst = ladders()
    sm, sst = stitching()
    lay, fd = layers()
    cka = cka_ft()
    figures(lad, lay, cka)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    s = lad[lad.model_id == 'summary']
    print(s[['arch', 'intervention', 'recovery_of_jpeg_deficit', 'recovery_sd', 'clean_cost', 'n_seeds']].round(3).to_string(index=False))
    print(sm[sm.cut.isin([2, 3])][['arch', 'cut', 'ptype', 'retention_mean', 'jpeg5_mean', 'clean_mean', 'n_models']].round(3).to_string(index=False))
    print(sst[['arch', 'cut', 'metric', 'cond_id_or_group', 'mean_a', 'mean_b', 'mean_diff', 'p_t']].round(3).to_string(index=False))
    print(fd.round(3).to_string(index=False))
    print(cka[cka.excluded_low_variance].shape[0], 'low-variance layer rows excluded')


if __name__ == '__main__':
    main()
