"""Shared helpers of the A04 analyses (S13): derived per-model metrics from the bank `metrics.csv` tables and the X2 paired contrast.

`derive(metrics, prefix)` turns the long metrics table (model x condition) into one row per model with the metrics of X6 / X10 / X14:
clean accuracy, JPEG q5 and mean JPEG q <= 10 accuracy, mCE (15 corruptions) and mCE-disjoint (the 9 corruptions that no policy op overlaps),
C-bar mCE, CIFAR-10.1 accuracy, low-light mean at sigma >= 0.06, ECE. `prefix` is '' for the CIFAR-10 banks and the dataset prefix
('gt', 'fd', 'tb', 'ti') of the transfer banks. `contrast(...)` is the X2 battery on per-seed values paired by seed (n = number of common seeds;
with n = 3 the exact Wilcoxon test is reported as not informative and the BCa interval is of little value: both are flagged in the table).
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import config, stats  # noqa: E402

MERGED = os.path.join(REV, 'results', 'merged')
FIGS = os.path.join(REV, 'results', 'figures')
CORR = config.CIFAR10C_CORRUPTIONS
POLICY_OVERLAP = ['jpeg_compression', 'brightness', 'contrast', 'gaussian_noise', 'shot_noise', 'impulse_noise']
CORR_DISJOINT = [c for c in CORR if c not in POLICY_OVERLAP]                 # 9 corruptions
SEV = range(1, 6)
LL_NOISE_HI = ('0.06', '0.10', '0.15')


def read(name):
    return pd.read_csv(os.path.join(MERGED, f'{name}.csv'))


def parse_ids(df):
    p = df.model_id.str.split('__', expand=True)
    return df.assign(dataset=p[0], arch_short=p[1], regime=p[2], variant=p[4])


def _acc(piv, cid):
    return piv[cid] if cid in piv.columns else pd.Series(np.nan, index=piv.index)


def derive(met, prefix=''):
    """one row per model_id; `met` is a (concatenated) bank metrics table."""
    met = met[~met.job_id.str.contains('mcdrop')] if 'job_id' in met else met
    acc = met.pivot_table(index='model_id', columns='cond_id', values='acc', aggfunc='first')
    ece = met.pivot_table(index='model_id', columns='cond_id', values='ece15', aggfunc='first')
    p = prefix
    out = pd.DataFrame(index=acc.index)
    clean_id = f'{p}clean' if p else 'clean_test'
    out['clean'] = _acc(acc, clean_id)
    out['ece_clean'] = _acc(ece, clean_id)
    if p:
        out['jpeg5'] = _acc(acc, f'{p}jpegN_q005')
        out['jpeg5_trainres'] = _acc(acc, f'{p}jpegR_q005')
        jn = [c for c in acc.columns if re.fullmatch(rf'{p}jpegN_q\d+', c) and int(c[-3:]) <= 10]
        out['jpeg_le10'] = acc[jn].mean(1) if jn else np.nan
        mj = [c for c in acc.columns if c.startswith(f'{p}mjpegN_qv')]
        out['mjpeg_mean'] = acc[mj].mean(1) if mj else np.nan
        wp = [c for c in acc.columns if re.fullmatch(rf'{p}webpN_q\d+', c) and int(c.rsplit("q", 1)[1]) <= 10]
        out['webp_le10'] = acc[wp].mean(1) if wp else np.nan
        cs = 'cstyle' if any(c.startswith(f'{p}cstyle_') for c in acc.columns) else 'tinc'
        corr_ids = lambda names: [f'{p}{cs}_{c}_s{s}' for c in names for s in SEV]                            # noqa: E731
    else:
        out['jpeg5'] = _acc(acc, 'jpeg128_pil420_q005')
        out['jpeg5_trainres'] = np.nan
        jn = [c for c in acc.columns if re.fullmatch(r'jpeg128_pil420_q\d+', c) and int(c[-3:]) <= 10]
        out['jpeg_le10'] = acc[jn].mean(1) if jn else np.nan
        wp = [c for c in acc.columns if re.fullmatch(r'webp128_q\d+', c) and int(c[-3:]) <= 10]
        out['webp_le10'] = acc[wp].mean(1) if wp else np.nan
        out['mjpeg_mean'] = np.nan
        corr_ids = lambda names: [f'c10c_{c}_s{s}' for c in names for s in SEV]                              # noqa: E731

    def ce_of(names):
        ids = corr_ids(names)
        if not all(i in acc.columns for i in ids):
            return pd.Series(np.nan, index=acc.index)
        return pd.concat([1 - acc[corr_ids([c])].mean(1) / 100 for c in names], axis=1).mean(1)
    out['mce'] = ce_of(CORR)
    out['mce_disjoint'] = ce_of(CORR_DISJOINT)
    cb = sorted({re.fullmatch(r'cbar_(.+)_s\d', c).group(1) for c in acc.columns if re.fullmatch(r'cbar_.+_s\d', c)})
    out['cbar_mce'] = (pd.concat([1 - acc[[f'cbar_{c}_s{s}' for s in SEV]].mean(1) / 100 for c in cb], axis=1).mean(1) if len(cb) == 10 else np.nan)
    out['c101'] = _acc(acc, 'c101')
    ll = [c for c in acc.columns if re.search(r'll_add_b[\d.]+_n[\d.]+$', c) and c.rsplit('_n', 1)[1] in LL_NOISE_HI]
    out['lowlight_hi_noise'] = acc[ll].mean(1) if ll else np.nan
    ll0 = [c for c in acc.columns if re.search(r'll_add_b[\d.]+_n0\.00$', c)]
    out['lowlight_noise0'] = acc[ll0].mean(1) if ll0 else np.nan
    corr_all = [i for i in corr_ids(CORR) if i in ece.columns]
    out['ece_corr'] = ece[corr_all].mean(1) if corr_all else np.nan
    out['retention'] = out['jpeg5'] / out['clean']
    return out.reset_index()


HIGHER_IS_BETTER = {'clean': True, 'jpeg5': True, 'jpeg5_trainres': True, 'jpeg_le10': True, 'mjpeg_mean': True, 'webp_le10': True,
                    'mce': False, 'mce_disjoint': False, 'cbar_mce': False, 'c101': True, 'lowlight_hi_noise': True,
                    'lowlight_noise0': True, 'ece_clean': False, 'ece_corr': False, 'retention': True}
MARGIN = {'mce': 0.01, 'mce_disjoint': 0.01, 'cbar_mce': 0.01, 'ece_clean': 0.01, 'ece_corr': 0.01, 'retention': 0.02}


def contrast(values, arch, a, b, metric, family, group='', topic='A04', B=10000, extra=None):
    """X2 row for the contrast a - b (per-seed values, `values`: DataFrame index seed, columns arm names)."""
    if a not in values.columns or b not in values.columns:
        return None
    both = values[[a, b]].dropna()
    if len(both) < 2:
        return None
    r = stats.paired_summary(both[a].to_numpy(), both[b].to_numpy(), B=B)
    r['tost_p'] = stats.tost_paired(both[a].to_numpy() - both[b].to_numpy(), MARGIN.get(metric, 1.0))
    row = {'topic': topic, 'family': family, 'arch': arch, 'contrast': f'{a}-{b}', 'metric': metric, 'cond_id_or_group': group, **r,
           'higher_is_better': HIGHER_IS_BETTER.get(metric, True), 'seeds': json.dumps([int(s) for s in both.index]),
           'wilcoxon_note': 'not informative (n<6)' if not r['wilcoxon_informative'] else ''}
    if extra:
        row.update(extra)
    return row


def finish(rows, keys=('topic', 'family', 'arch', 'contrast')):
    """DataFrame of contrast rows with Holm within the families `keys` (within a family the p values of one metric kind are corrected together)."""
    df = pd.DataFrame([r for r in rows if r])
    df['p_t_holm'] = np.nan
    df['p_w_holm'] = np.nan
    for _, g in df.groupby(list(keys)):
        df.loc[g.index, 'p_t_holm'] = stats.holm(g.p_t.values)
        df.loc[g.index, 'p_w_holm'] = stats.holm(g.p_w.values)
    df['per_seed_diffs'] = df.per_seed_diffs.map(json.dumps)
    return df


def save_fig(fig, name, data):
    os.makedirs(FIGS, exist_ok=True)
    data.to_csv(os.path.join(FIGS, f'{name}.csv'), index=False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIGS, f'{name}.{ext}'), dpi=200, bbox_inches='tight')
