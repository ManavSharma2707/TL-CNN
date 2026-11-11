"""Gap 2: hierarchical (seed x image) intervals for the A04 / A05 contrasts.

Reads the ingested contrast notebooks (`results/merged/C_*_a04_contrast.csv`, `R14*_a04_contrast.csv`: B = 2,000 replicates of the seed x image bootstrap of every
paired contrast, see revcore/a04jobs.py) and the per-seed tables of analysis/A04_*.py and A05_layerwise.py, and writes
  stats_A0405_hier.csv          every contrast with its hierarchical 95 % interval (long format, one row per pair x metric)
  A0405_hier_vs_perseed.csv     the contrasts that exist in the per-seed tables, side by side: paired-t p (Holm) and the hierarchical interval, and whether the two agree
  A0405_hier_summary.csv        per block: contrasts, how many exclude 0 in the hierarchical interval, how many are Holm-significant per seed, how many disagree
The per-seed tests stay the primary significance statement of the n = 3 blocks; the hierarchical interval adds the image-level (test-sample) uncertainty and is
what X2 asks for. Light pandas work. Run: python analysis/A0405_hierarchical.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import config  # noqa: E402

MERGED = os.path.join(REV, 'results', 'merged')
SHORT = config.ARCH_SHORT


def block_of(file):
    n = os.path.basename(file).replace('_a04_contrast.csv', '')
    if n.startswith('C_R04') or n.startswith('C_R05') or n.startswith('C_R06') or n in ('R14d',):
        return 'generalisation'
    if n.startswith('C_aug'):
        return 'augmentation'
    if n.startswith('C_prev') or n == 'R14f':
        return 'prevention'
    if n.startswith('C_dataeff'):
        return 'dataeff'
    if n.startswith('C_ladder') or n in ('R14a', 'R14b', 'R14e'):
        return 'ladder'
    if n.startswith('C_stitch') or n == 'R14c':
        return 'stitching'
    return 'other'


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(MERGED, 'C_*_a04_contrast.csv')) + glob.glob(os.path.join(MERGED, 'R14*_a04_contrast.csv'))):
        d = pd.read_csv(f)
        d['notebook'] = os.path.basename(f).replace('_a04_contrast.csv', '')
        d['block'] = block_of(f)
        d['arch_short'] = d.arch.map(SHORT)
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    # a pair can be produced by two notebooks (e.g. a CPU run and the later re-bank run): keep the latest-named (R14) one
    df['pri'] = df.notebook.str.startswith('R14').astype(int)
    df = df.sort_values('pri').drop_duplicates(['block', 'arch_short', 'pair', 'metric'], keep='last').drop(columns='pri')
    df['excludes_zero'] = (df.hboot_lo > 0) | (df.hboot_hi < 0)
    cols = ['block', 'notebook', 'arch_short', 'family', 'pair', 'a_label', 'b_label', 'metric', 'n_seeds', 'n_images', 'mean_a', 'mean_b', 'mean_diff', 'hboot_lo', 'hboot_hi',
            'excludes_zero', 'a_lo', 'a_hi', 'b_lo', 'b_hi', 'B']
    df = df[cols].sort_values(['block', 'arch_short', 'pair', 'metric'])
    df.to_csv(os.path.join(MERGED, 'stats_A0405_hier.csv'), index=False)
    return df


def perseed_tables():
    """per-seed stats with the key (block, arch_short, pair, metric) of the contrast table."""
    out = []

    def add(block, df, key):
        d = df.copy()
        d['block'] = block
        d['pair'] = d.apply(key, axis=1)
        out.append(d[['block', 'arch', 'pair', 'metric', 'mean_diff', 'p_t', 'p_t_holm', 'n_seeds']].rename(columns={'mean_diff': 'ps_diff', 'p_t': 'ps_p_t', 'p_t_holm': 'ps_p_holm',
                                                                                                                    'n_seeds': 'ps_n'}))
    g = pd.read_csv(os.path.join(MERGED, 'stats_A04_generalisation.csv'))
    add('generalisation', g, lambda r: f'{r.cond_id_or_group}:{r.contrast}')
    a = pd.read_csv(os.path.join(MERGED, 'stats_A04_augmentation.csv'))
    add('augmentation', a, lambda r: r.contrast)
    de = pd.read_csv(os.path.join(MERGED, 'stats_A04_dataeff.csv'))
    add('dataeff', de, lambda r: f'{r.cond_id_or_group}:pre-scr')
    la = pd.read_csv(os.path.join(MERGED, 'stats_A05_ladder.csv'))
    add('ladder', la, lambda r: r.contrast)
    ps = pd.concat(out, ignore_index=True)
    ps['arch_short'] = ps.arch.map(lambda x: x if x in ('mnv3', 'shuf', 'mvit') else SHORT.get(x, x))
    return ps.drop(columns='arch')


def compare(h):
    ps = perseed_tables()
    h2 = h.copy()
    nmap = {'dn500': '500', 'dn2250': '2250', 'dn10000': '10000', 'v1de': '-2250', 'dn45000': '45000'}
    h2['pair'] = h2.pair.map(lambda x: re.sub(r'^n=(\w+):', lambda m: f'n={nmap.get(m.group(1), m.group(1))}:', x))
    m = h2.merge(ps, on=['block', 'arch_short', 'pair', 'metric'], how='inner')
    m['ps_sig_holm'] = m.ps_p_holm < 0.05
    m['ps_sig_raw'] = m.ps_p_t < 0.05
    m['agree_holm'] = m.ps_sig_holm == m.excludes_zero
    m['sign_agrees'] = np.sign(m.ps_diff) == np.sign(m.mean_diff)
    # the per-seed difference of the SAME seeds is the contrast point estimate: compare as a sanity check (scales differ only for ce metrics, none here)
    m['diff_abs_gap'] = (m.ps_diff - m.mean_diff).abs()
    cols = ['block', 'arch_short', 'pair', 'metric', 'n_seeds', 'ps_n', 'mean_diff', 'ps_diff', 'diff_abs_gap', 'hboot_lo', 'hboot_hi', 'excludes_zero', 'ps_p_t', 'ps_p_holm',
            'ps_sig_raw', 'ps_sig_holm', 'agree_holm', 'sign_agrees']
    m[cols].to_csv(os.path.join(MERGED, 'A0405_hier_vs_perseed.csv'), index=False)
    s = h.groupby('block').agg(contrasts=('pair', 'size'), excludes_zero=('excludes_zero', 'sum')).reset_index()
    c = m.groupby('block').agg(matched_with_perseed=('pair', 'size'), perseed_holm_sig=('ps_sig_holm', 'sum'), perseed_raw_sig=('ps_sig_raw', 'sum'),
                               agree_holm=('agree_holm', 'sum'), sign_agrees=('sign_agrees', 'sum'), max_point_gap=('diff_abs_gap', 'max')).reset_index()
    s = s.merge(c, on='block', how='left')
    s.to_csv(os.path.join(MERGED, 'A0405_hier_summary.csv'), index=False)
    return s, m


def main():
    h = load()
    s, m = compare(h)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(s.round(4).to_string(index=False))
    dis = m[~m.agree_holm]
    print(f'{len(dis)} of {len(m)} matched contrasts differ between the per-seed Holm test and the hierarchical interval (excludes 0)')
    print(dis[['block', 'arch_short', 'pair', 'metric', 'mean_diff', 'hboot_lo', 'hboot_hi', 'ps_p_holm']].head(25).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
