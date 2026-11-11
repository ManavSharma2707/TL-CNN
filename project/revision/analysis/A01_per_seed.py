"""S10 step 2 (per-seed tables): the per-seed values behind every X2 comparison of A01, in long format, and the paired per-seed differences.

Writes results/merged/:
  A01_per_seed_values.csv    arch, regime, seed, model_id, metric, cond_id_or_group, value  (clean, top-5, mCE, both relative mCEs, the 15 per-corruption CE,
                             JPEG q5, 3-source OOD AUROC for MSP / energy / max-logit, ECE over the 75 cells, mean ECE clean)
  A01_per_seed_diffs.csv     arch, seed, metric, cond_id_or_group, pre, scr, diff (pre - scr, paired by seed)
Source: A01_core_metrics.csv, A01_mce.csv and the ingested A01?_s2_a01_ood.csv. Run: python analysis/A01_per_seed.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import config  # noqa: E402

MERGED = os.path.join(REV, 'results', 'merged')
CORR = config.CIFAR10C_CORRUPTIONS
IDS = ['arch', 'regime', 'seed', 'model_id']


def long(df, metric, group, value):
    return df[IDS].assign(metric=metric, cond_id_or_group=group, value=value.to_numpy() if hasattr(value, 'to_numpy') else value)


def main():
    core = pd.read_csv(os.path.join(MERGED, 'A01_core_metrics.csv'))
    mce = pd.read_csv(os.path.join(MERGED, 'A01_mce.csv'))
    ood = pd.concat([pd.read_csv(os.path.join(MERGED, f'A01{n}_s2_a01_ood.csv')) for n in 'abc'], ignore_index=True)
    parts = []
    for cid, name in (('clean_test', 'acc'), ('jpeg128_pil420_q005', 'acc')):
        d = core[core.cond_id == cid]
        parts.append(long(d, name, cid, d.acc))
    d = core[core.cond_id == 'clean_test']
    parts += [long(d, 'top5', 'clean_test', d.top5), long(d, 'ece15', 'clean_test', d.ece15)]
    cells = core[core.cond_id.str.startswith('c10c_')]
    e = cells.groupby(IDS).ece15.mean().reset_index()
    parts.append(long(e, 'ece15', 'corr_mean', e.ece15))
    for m, label in (('mce', 'mce'), ('rel_mce_meanratio', 'rel_mce_meanratio'), ('rel_mce_ratiomeans', 'rel_mce_ratiomeans')):
        parts.append(long(mce, label, 'all', mce[m]))
    for c in CORR:
        parts.append(long(mce, 'ce', c, mce[f'ce_{c}']))
    for score in ('msp', 'energy', 'maxlogit'):
        o = ood[ood.score == score]
        a = o.groupby(IDS).auroc.mean().reset_index()
        parts.append(long(a, f'auroc_{score}', 'avg3', a.auroc))
        for src in ('c100', 'svhn', 'dtd'):
            x = o[o.source == src]
            parts.append(long(x, f'auroc_{score}', src, x.auroc))
    vals = pd.concat(parts, ignore_index=True)
    vals.to_csv(os.path.join(MERGED, 'A01_per_seed_values.csv'), index=False)
    piv = vals.pivot_table(index=['arch', 'seed', 'metric', 'cond_id_or_group'], columns='regime', values='value').reset_index()
    piv = piv.rename(columns={'pre': 'pre', 'scr': 'scr'})
    piv['diff'] = piv['pre'] - piv['scr']
    piv.to_csv(os.path.join(MERGED, 'A01_per_seed_diffs.csv'), index=False)
    pd.set_option('display.width', 220)
    print(len(vals), 'value rows;', len(piv), 'paired diff rows;', vals.groupby(['arch', 'regime']).seed.nunique().unique(), 'seeds per arch x regime')
    print(piv[(piv.metric == 'mce') & (piv.arch == 'mobilenetv3')].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
