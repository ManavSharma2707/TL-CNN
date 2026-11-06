"""S13 analysis A04 / X10: augmentation comparability (R09a / R09b) against the X1 base models, as two separately tested claims.

Arms are `<regime>_<policy>` (pre = ImageNet-pretrained, scr = scratch; policy base = the X1 models of the same seeds 42, 123, 2026):
  1 targeted mitigation   does a policy that contains the test perturbation fix the JPEG / WebP / low-light deficit?
                          (photo, photo_heldout, webp_only, bright_only, augmix_photo, lowpass vs pre_base; pre vs scratch under the same policy)
  2 general robustness    is `photo` better than AugMix / PixMix on corruptions it did not train on?
                          (mCE-disjoint = the 9 CIFAR-10-C corruptions that no policy op overlaps, C-bar mCE, CIFAR-10.1)
Interpretation rule (X10): `photo` is called a better GENERAL method only if it wins on mCE-disjoint AND C-bar with Holm-adjusted p < 0.05;
otherwise the text says it is a targeted fix. n = 3 seeds per block, so the exact Wilcoxon test is not informative (flagged) and p values come
from the paired t test (Holm within each family). Writes results/merged/A04_augmentation_means.csv, stats_A04_augmentation.csv,
A04_augmentation_claims.csv and a figure. Run: python analysis/A04_augmentation.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402

ARCH_NAMES = {'mnv3': 'mobilenetv3', 'shuf': 'shufflenetv2', 'mvit': 'mobilevit'}
BASE_TABLES = {'mnv3': ['R03a_metrics'], 'shuf': ['R03b_metrics'], 'mvit': ['R03c_s1_metrics', 'R03c_s2_metrics']}
AUG_TABLES = {'mnv3': ['R09a_s1_metrics', 'R09b_s1_metrics', 'R09b_s3_metrics'], 'shuf': ['R09a_s2_metrics', 'R09b_s2_metrics', 'R09b_s4_metrics'],
              'mvit': ['R09a_s3_metrics', 'R09a_s4_metrics', 'R09b_s4_metrics']}
SEEDS = [42, 123, 2026]
TARGET_METRICS = ['jpeg5', 'jpeg_le10', 'webp_le10', 'lowlight_hi_noise', 'clean']
GENERAL_METRICS = ['mce_disjoint', 'cbar_mce', 'c101', 'mce']
POLICIES_PRE = ['photo', 'photo_heldout', 'webp_only', 'bright_only', 'augmix_photo', 'lowpass', 'augmix', 'pixmix']
ARM_LBL = {'pre_base': 'pre + base', 'scr_base': 'scr + base'}


def load_arch(arch):
    base = pd.concat([C.read(n) for n in BASE_TABLES[arch]], ignore_index=True)
    base = C.parse_ids(base)
    base = base[(base.arch_short == arch) & (base.variant == 'base')]
    aug = pd.concat([C.read(n) for n in AUG_TABLES[arch]], ignore_index=True)
    aug = C.parse_ids(aug)
    aug = aug[aug.arch_short == arch]
    met = pd.concat([base, aug], ignore_index=True)
    # the three seeds are the base-model seeds; one model per (regime, policy, seed)
    met = met[met.model_id.str.extract(r'__s(\d+)__')[0].astype(int).isin(SEEDS)]
    d = C.parse_ids(C.derive(met, ''))
    d['seed'] = d.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
    d['arm'] = d.regime + '_' + d.variant
    return d[d.arm.isin(['pre_base', 'scr_base'] + [f'{r}_{p}' for r in ('pre', 'scr') for p in POLICIES_PRE])]


def main():
    means, rows = [], []
    for arch in ARCH_NAMES:
        d = load_arch(arch)
        for arm, g in d.groupby('arm'):
            for m in TARGET_METRICS + GENERAL_METRICS + ['ece_clean', 'ece_corr', 'retention']:
                means.append({'arch': arch, 'arm': arm, 'metric': m, 'mean': g[m].mean(), 'sd': g[m].std(ddof=1), 'n_seeds': g[m].notna().sum()})
        piv = {m: d.pivot_table(index='seed', columns='arm', values=m) for m in TARGET_METRICS + GENERAL_METRICS}
        arms = set(d.arm)
        # claim 1: targeted mitigation
        pairs = [(f'pre_{p}', 'pre_base') for p in POLICIES_PRE] + [(f'pre_{p}', f'scr_{p}') for p in ('photo', 'augmix', 'lowpass', 'pixmix')]
        for a, b in pairs:
            if a in arms and b in arms:
                for m in TARGET_METRICS:
                    rows.append(C.contrast(piv[m], arch, a, b, m, family='targeted', group='X10-claim1'))
        # claim 2: general robustness of photo vs AugMix / PixMix (and the base pretrained model for reference)
        for a, b in (('pre_photo', 'pre_augmix'), ('pre_photo', 'pre_pixmix'), ('pre_photo', 'pre_base'), ('pre_augmix', 'pre_base'), ('pre_pixmix', 'pre_base')):
            if a in arms and b in arms:
                for m in GENERAL_METRICS:
                    rows.append(C.contrast(piv[m], arch, a, b, m, family='general', group='X10-claim2'))
    st = C.finish(rows)
    st.to_csv(os.path.join(C.MERGED, 'stats_A04_augmentation.csv'), index=False)
    mean_df = pd.DataFrame(means)
    mean_df.to_csv(os.path.join(C.MERGED, 'A04_augmentation_means.csv'), index=False)
    claims = interpret(st)
    claims.to_csv(os.path.join(C.MERGED, 'A04_augmentation_claims.csv'), index=False)
    figure(mean_df)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(claims.to_string(index=False))
    s = st[(st.family == 'targeted') & (st.metric == 'jpeg5') & st.contrast.str.endswith('pre_base')]
    print(s[['arch', 'contrast', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm']].round(3).to_string(index=False))


def interpret(st):
    out = []
    for arch in ARCH_NAMES:
        g = st[(st.arch == arch) & (st.family == 'general')]
        for rival in ('pre_augmix', 'pre_pixmix'):
            c = g[g.contrast == f'pre_photo-{rival}']
            if c.empty:
                continue
            wins = {m: bool(c[c.metric == m].p_t_holm.iloc[0] < 0.05 and c[c.metric == m].mean_diff.iloc[0] < 0) for m in ('mce_disjoint', 'cbar_mce')}
            out.append({'arch': arch, 'claim': f'photo is a better general method than {rival[4:]}', 'rule': 'wins on mCE-disjoint AND C-bar, Holm p < 0.05',
                        'mce_disjoint_diff': float(c[c.metric == 'mce_disjoint'].mean_diff.iloc[0]), 'mce_disjoint_p_holm': float(c[c.metric == 'mce_disjoint'].p_t_holm.iloc[0]),
                        'cbar_diff': float(c[c.metric == 'cbar_mce'].mean_diff.iloc[0]), 'cbar_p_holm': float(c[c.metric == 'cbar_mce'].p_t_holm.iloc[0]),
                        'satisfied': bool(all(wins.values())),
                        'photo_worse_holm_sig_mce_disjoint': bool(c[c.metric == 'mce_disjoint'].mean_diff.iloc[0] > 0 and c[c.metric == 'mce_disjoint'].p_t_holm.iloc[0] < 0.05),
                        'photo_worse_holm_sig_cbar': bool(c[c.metric == 'cbar_mce'].mean_diff.iloc[0] > 0 and c[c.metric == 'cbar_mce'].p_t_holm.iloc[0] < 0.05),
                        'verdict': 'general method' if all(wins.values()) else 'targeted fix; not a better general method (higher CE = worse on the held-out corruptions)'})
    return pd.DataFrame(out)


def figure(means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    order = ['pre_base', 'pre_augmix', 'pre_pixmix', 'pre_photo', 'pre_photo_heldout', 'pre_webp_only', 'pre_bright_only', 'pre_augmix_photo', 'pre_lowpass',
             'scr_base', 'scr_photo']
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True)
    for j, arch in enumerate(ARCH_NAMES):
        for i, m in enumerate(('jpeg5', 'mce_disjoint')):
            ax = axs[i, j]
            g = means[(means.arch == arch) & (means.metric == m)].set_index('arm').reindex([a for a in order if a in set(means[means.arch == arch].arm)])
            x = np.arange(len(g))
            ax.bar(x, g['mean'], yerr=g['sd'], color=['#D55E00' if a.startswith('scr') else '#0072B2' for a in g.index], alpha=.8, capsize=2)
            ax.set_xticks(x, [a.replace('_', ' ') for a in g.index], rotation=60, ha='right', fontsize=7)
            ax.set_title(arch if i == 0 else '')
            if j == 0:
                ax.set_ylabel('JPEG q5 accuracy (%)' if m == 'jpeg5' else 'mCE-disjoint')
    C.save_fig(fig, 'A04_fig_augmentation', means[means.metric.isin(['jpeg5', 'mce_disjoint'])])
    plt.close(fig)


if __name__ == '__main__':
    main()
