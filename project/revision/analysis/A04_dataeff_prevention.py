"""S13 analysis A04 / X13 and X14: linear probes, step-matched data efficiency, and prevention at source (Tiny-ImageNet-200 pre-training with and
without the photometric policy).

X13a  frozen-feature linear probes (raw ImageNet / random / CIFAR-fine-tuned pretrained / CIFAR-trained scratch / Tiny-IN backbones): clean probe
      accuracy and the JPEG / low-light probe accuracy, relative retention.
X13b  data-efficiency curve at a fixed 2,112-step budget, n in {500, 2250, 10000} + the v1 protocol (n = 2250, 8 epochs) + 45,000 (X1): pre vs scratch.
X14   MobileNetV3 pretrained on Tiny-ImageNet-200 without (`tinstd`) and with (`tinphoto`, `tinphotoho`) the photometric policy, fine-tuned on CIFAR-10:
      primary contrast tinphoto - tinstd (matched corpus and pipeline); references ImageNet-pretrained (X1 pre) and random init (X1 scr). Pre-training-seed
      variance is shown separately from fine-tuning-seed variance.

Per-seed contrasts with the X2 battery (n = 3 fine-tuning seeds; the exact Wilcoxon test is not informative and flagged).
Writes results/merged/: A04_probe.csv, A04_dataeff.csv, stats_A04_dataeff.csv, A04_prevention_means.csv, stats_A04_prevention.csv, A04_prevention_variance.csv
and figures. Run: python analysis/A04_dataeff_prevention.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402

ARCH = {'mnv3': 'mobilenetv3', 'shuf': 'shufflenetv2', 'mvit': 'mobilevit'}
R10 = {'mnv3': 'R10_s1', 'shuf': 'R10_s2', 'mvit': 'R10_s3'}
SIZES = {'dn500': 500, 'dn2250': 2250, 'dn10000': 10000, 'v1de': -2250}              # -2250 = the v1 protocol (8 epochs)
SEEDS = [42, 123, 2026]
PROBE_CONDS = ['clean_test', 'jpeg128_pil420_q005', 'jpeg128_pil420_q010', 'jpeg128_pil420_q030', 'll_add_b0.08_n0.00', 'll_add_b0.25_n0.06']


# ------------------------------------------------------------------------------------------------------ X13a
def probes():
    l = pd.concat([C.read(f'{r}_linprobe') for r in ('R10_s1', 'R10_s2', 'R10_s3', 'R11_s1', 'R11_s2', 'R11_s3')], ignore_index=True)
    l = l[l.cond_id.isin(PROBE_CONDS)].drop_duplicates(['arch', 'extractor', 'seed', 'source', 'cond_id'])
    l['acc'] = l.acc * 100
    g = l.groupby(['arch', 'extractor', 'cond_id']).acc.agg(['mean', 'std', 'count']).reset_index().rename(columns={'std': 'sd', 'count': 'n_probes'})
    cl = g[g.cond_id == 'clean_test'].set_index(['arch', 'extractor'])['mean']
    g['retention'] = g.apply(lambda r: r['mean'] / cl[(r.arch, r.extractor)] if r.cond_id != 'clean_test' else 1.0, axis=1)
    g.to_csv(os.path.join(C.MERGED, 'A04_probe.csv'), index=False)
    return g


# ------------------------------------------------------------------------------------------------------ X13b
def dataeff():
    rows, stat_rows = [], []
    for arch, nb in R10.items():
        met = C.parse_ids(C.read(f'{nb}_metrics'))
        met = met[met.arch_short == arch]
        acc = met.pivot_table(index='model_id', columns='cond_id', values='acc')
        ece = met.pivot_table(index='model_id', columns='cond_id', values='ece15')
        d = pd.DataFrame({'clean': acc['clean_test'], 'jpeg5': acc['jpeg128_pil420_q005'], 'jpeg10': acc['jpeg128_pil420_q010'],
                          'ece_clean': ece['clean_test']}).reset_index()
        d = C.parse_ids(d)
        d['seed'] = d.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
        d['n'] = d.variant.map(SIZES)
        d['retention'] = d.jpeg5 / d.clean
        # the X1 base models are the 45,000-image point (same seeds)
        base = C.parse_ids(C.read({'mnv3': 'R03a_metrics', 'shuf': 'R03b_metrics', 'mvit': 'R03c_s1_metrics'}[arch]))
        base = base[(base.arch_short == arch) & (base.variant == 'base')]
        bd = C.parse_ids(C.derive(base, ''))
        bd['seed'] = bd.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
        bd = bd[bd.seed.isin(SEEDS)].assign(n=45000, jpeg10=np.nan)
        allp = pd.concat([d, bd[d.columns.intersection(bd.columns)]], ignore_index=True)
        for (n, reg), g in allp.groupby(['n', 'regime']):
            for m in ('clean', 'jpeg5', 'retention', 'ece_clean'):
                rows.append({'arch': arch, 'n': n, 'regime': reg, 'metric': m, 'mean': g[m].mean(), 'sd': g[m].std(ddof=1), 'n_seeds': g[m].notna().sum(),
                             'collapsed_models': int((g.clean <= 10.5).sum())})
        for n, g in allp.groupby('n'):
            for m in ('clean', 'jpeg5', 'retention', 'ece_clean'):
                piv = g.pivot_table(index='seed', columns='regime', values=m)
                stat_rows.append(C.contrast(piv, arch, 'pre', 'scr', m, family=f'dataeff_n{int(n)}', group=f'n={int(n)}'))
    means = pd.DataFrame(rows)
    means.to_csv(os.path.join(C.MERGED, 'A04_dataeff.csv'), index=False)
    st = C.finish(stat_rows)
    st.to_csv(os.path.join(C.MERGED, 'stats_A04_dataeff.csv'), index=False)
    return means, st


# -------------------------------------------------------------------------------------------------------- X14
def prevention():
    met = pd.concat([C.read(f'R11_s{k}_metrics') for k in (1, 2, 3)], ignore_index=True)
    met = C.parse_ids(met)
    met = met[met.dataset == 'c10']
    d = C.parse_ids(C.derive(met, ''))
    d['seed'] = d.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
    d['de'] = d.variant.str.startswith('dn2250')
    d['ps'] = d.variant.str.extract(r'ps(\d+)')[0].astype(int)
    d = d.rename(columns={'regime': 'arm'})
    base = C.parse_ids(pd.concat([C.read('R03a_metrics')], ignore_index=True))
    base = base[(base.arch_short == 'mnv3') & (base.variant == 'base')]
    bd = C.parse_ids(C.derive(base, ''))
    bd['seed'] = bd.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
    bd = bd[bd.seed.isin(SEEDS)]
    bd['arm'] = bd.regime.map({'pre': 'imagenet', 'scr': 'random'})
    bd['de'] = False
    bd['ps'] = 0
    metrics = ['clean', 'jpeg5', 'jpeg_le10', 'webp_le10', 'mce', 'mce_disjoint', 'cbar_mce', 'c101', 'lowlight_hi_noise', 'ece_clean', 'retention']
    full = pd.concat([d[~d.de], bd], ignore_index=True)
    means = []
    for arm, g in full.groupby('arm'):
        for m in metrics:
            per_seed = g.groupby('seed')[m].mean()
            means.append({'protocol': 'full', 'arm': arm, 'metric': m, 'mean': per_seed.mean(), 'sd_finetune_seeds': per_seed.std(ddof=1),
                          'n_models': int(g[m].notna().sum())})
    de = d[d.de]
    # the data-efficiency references (n = 2250) from R10
    r10 = C.parse_ids(C.read('R10_s1_metrics'))
    r10 = r10[(r10.arch_short == 'mnv3') & (r10.variant == 'dn2250')]
    acc = r10.pivot_table(index='model_id', columns='cond_id', values='acc')
    rd = pd.DataFrame({'clean': acc['clean_test'], 'jpeg5': acc['jpeg128_pil420_q005']}).reset_index()
    rd = C.parse_ids(rd)
    rd['seed'] = rd.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
    rd['arm'] = rd.regime.map({'pre': 'imagenet', 'scr': 'random'})
    rd['retention'] = rd.jpeg5 / rd.clean
    de_all = pd.concat([de[['arm', 'seed', 'ps', 'clean', 'jpeg5', 'retention']], rd[['arm', 'seed', 'clean', 'jpeg5', 'retention']].assign(ps=0)], ignore_index=True)
    for arm, g in de_all.groupby('arm'):
        for m in ('clean', 'jpeg5', 'retention'):
            per_seed = g.groupby('seed')[m].mean()
            means.append({'protocol': 'n2250', 'arm': arm, 'metric': m, 'mean': per_seed.mean(), 'sd_finetune_seeds': per_seed.std(ddof=1), 'n_models': int(g[m].notna().sum())})
    pd.DataFrame(means).to_csv(os.path.join(C.MERGED, 'A04_prevention_means.csv'), index=False)

    rows = []
    pairs = [('tinphoto', 'tinstd', 'primary'), ('tinphotoho', 'tinstd', 'secondary'), ('tinphoto', 'tinphotoho', 'secondary'), ('tinphoto', 'imagenet', 'reference'),
             ('tinphoto', 'random', 'reference'), ('tinstd', 'random', 'reference'), ('tinstd', 'imagenet', 'reference')]
    for proto, frame, ms in (('full', full, metrics), ('n2250', de_all, ['clean', 'jpeg5', 'retention'])):
        for m in ms:
            piv = frame.groupby(['seed', 'arm'])[m].mean().unstack('arm')                      # mean over pre-training seeds per fine-tuning seed
            for a, b, role in pairs:
                r = C.contrast(piv, 'mobilenetv3', a, b, m, family=f'{proto}_{role}', group=proto)
                rows.append(r)
        # pair (pre-training seed, fine-tuning seed) for the primary contrast: n = 6, a secondary view
        for m in ms:
            fr = frame[frame.arm.isin(['tinphoto', 'tinstd'])].copy()
            fr['pair'] = fr.ps.astype(str) + '_' + fr.seed.astype(str)
            piv = fr.pivot_table(index='pair', columns='arm', values=m)
            piv.index = range(len(piv))
            r = C.contrast(piv, 'mobilenetv3', 'tinphoto', 'tinstd', m, family=f'{proto}_primary_pairs', group=f'{proto} (ps x seed pairs)')
            if r:
                r['wilcoxon_note'] = r['wilcoxon_note'] + ' pairs share pre-training backbones (not independent)'
                rows.append(r)
    st = C.finish(rows)
    st.to_csv(os.path.join(C.MERGED, 'stats_A04_prevention.csv'), index=False)
    # pre-training-seed variance vs fine-tuning-seed variance
    var = []
    for arm in ('tinstd', 'tinphoto'):
        g = d[(d.arm == arm) & ~d.de]
        for m in ('clean', 'jpeg5', 'retention', 'mce'):
            by_ps = g.groupby('ps')[m].mean()
            by_s = g.groupby('seed')[m].mean()
            var.append({'arm': arm, 'metric': m, 'sd_across_pretraining_seeds': float(by_ps.std(ddof=1)), 'n_ps': len(by_ps),
                        'sd_across_finetuning_seeds': float(by_s.std(ddof=1)), 'n_seeds': len(by_s),
                        'ps_means': ';'.join(f'{k}:{v:.3f}' for k, v in by_ps.items())})
    pd.DataFrame(var).to_csv(os.path.join(C.MERGED, 'A04_prevention_variance.csv'), index=False)
    return pd.DataFrame(means), st


def figures(de_means, prev_means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    col = {'pre': '#0072B2', 'scr': '#D55E00'}
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True)
    for j, arch in enumerate(ARCH):
        for i, m in enumerate(('clean', 'jpeg5')):
            ax = axs[i, j]
            g = de_means[(de_means.arch == arch) & (de_means.metric == m) & (de_means.n > 0)]
            for reg in ('pre', 'scr'):
                x = g[g.regime == reg].sort_values('n')
                ax.errorbar(x.n, x['mean'], yerr=x.sd, fmt='o-', color=col[reg], capsize=2, ms=4, lw=1, label='pretrained' if reg == 'pre' else 'scratch')
            ax.set_xscale('log')
            ax.set_title(arch if i == 0 else '')
            if i == 1:
                ax.set_xlabel('training images n (2,112 steps)')
            if j == 0:
                ax.set_ylabel('clean accuracy (%)' if m == 'clean' else 'JPEG q5 accuracy (%)')
    axs[0, 0].legend(frameon=False, fontsize=8)
    C.save_fig(fig, 'A04_fig_dataeff', de_means[de_means.metric.isin(['clean', 'jpeg5'])])
    plt.close(fig)
    pm = prev_means[(prev_means.protocol == 'full') & prev_means.metric.isin(['clean', 'jpeg5', 'mce_disjoint', 'cbar_mce'])]
    arms = ['random', 'tinstd', 'tinphoto', 'tinphotoho', 'imagenet']
    fig, axs = plt.subplots(1, 4, figsize=(11, 3))
    for ax, m in zip(axs, ('clean', 'jpeg5', 'mce_disjoint', 'cbar_mce')):
        g = pm[pm.metric == m].set_index('arm').reindex([a for a in arms if a in set(pm.arm)])
        ax.bar(range(len(g)), g['mean'], yerr=g.sd_finetune_seeds, color='#0072B2', alpha=.7, capsize=2)
        ax.set_xticks(range(len(g)), g.index, rotation=45, ha='right', fontsize=7)
        ax.set_title(m)
    C.save_fig(fig, 'A04_fig_prevention', pm)
    plt.close(fig)


def main():
    probes()
    de_means, de_stats = dataeff()
    prev_means, prev_stats = prevention()
    figures(de_means, prev_means)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(de_means[(de_means.metric.isin(['clean', 'jpeg5'])) & (de_means.arch == 'mnv3')].round(2).to_string(index=False))
    p = prev_stats[(prev_stats.family.str.startswith('full_primary')) & prev_stats.metric.isin(['clean', 'jpeg5', 'jpeg_le10', 'mce', 'mce_disjoint', 'cbar_mce', 'retention', 'lowlight_hi_noise'])]
    print(p[['family', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm', 'dz']].round(4).to_string(index=False))
    print(pd.read_csv(os.path.join(C.MERGED, 'A04_prevention_variance.csv')).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
