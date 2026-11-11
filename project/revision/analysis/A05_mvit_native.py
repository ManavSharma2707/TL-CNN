"""F23: does the MobileViT input normalisation matter? (R13a, R13b)

The timm `mobilevit_xxs.cvnets_in1k` weights were trained on un-normalised [0, 1] input; the frozen recipe normalises every model with the ImageNet
statistics. Fine-tuning absorbs the mismatch, but frozen raw-ImageNet parts do not. Three comparisons:
  1  X8c type 5 (raw ImageNet front -> scratch back): normalised front (R08c) vs native-input front (R13a), cuts 2 and 3, paired by back seed
  2  raw-ImageNet layer probes (RDelta and CKA under JPEG, per layer): normalised vs native input, with the pretrained / scratch values as reference
  3  sensitivity control: pretrained MobileViT fine-tuned on the native input (R13b, seeds 42 / 123 / 2026, core bank) vs the normalised models of the same
     seeds (R03c): clean, JPEG q5, mCE, mCE-disjoint, CIFAR-10.1, low light, ECE, retention; X2 paired contrasts (n = 3) and TOST equivalence
Writes results/merged/A05_mvit_native_{stitching,probes,control}.csv, stats_A05_mvit_native.csv. Run: python analysis/A05_mvit_native.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402

SEEDS = [42, 123, 2026]


def stitching():
    norm = C.parse_ids(C.read('R08c_s2_metrics'))
    nat = C.parse_ids(C.read('R13a_metrics'))
    rows = []
    for tag, met in (('normalised_front', norm), ('native_front', nat)):
        m = met[(met.arch_short == 'mvit') & met.variant.str.match(r'Fraw[n]?B')].copy()
        m = m[m.variant.str.startswith('Frawn' if tag == 'native_front' else 'FrawB')]
        acc = m.pivot_table(index='model_id', columns='cond_id', values='acc')
        d = pd.DataFrame({'clean': acc['clean_test'], 'jpeg5': acc['jpeg128_pil420_q005'], 'noise_s3': acc['c10c_gaussian_noise_s3']}).reset_index()
        d['retention'] = d.jpeg5 / d.clean
        d = C.parse_ids(d)
        d['front'] = tag
        d['cut'] = d.variant.str.extract(r'c(\d+)$')[0].astype(int)
        d['back_seed'] = d.variant.str.extract(r'Bscr(\d+)c')[0].astype(int)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d.drop(columns=['regime']).to_csv(os.path.join(C.MERGED, 'A05_mvit_native_stitching.csv'), index=False)
    st = []
    for cut, g in d.groupby('cut'):
        for m in ('clean', 'jpeg5', 'retention'):
            piv = g.pivot_table(index='back_seed', columns='front', values=m)
            r = C.contrast(piv, 'mobilevit', 'native_front', 'normalised_front', m, family='mvit_native_stitching', group=f'cut {cut}')
            if r:
                st.append(r)
    return d, st


def probes():
    out = []
    for name, col, vcol in (('probe_rdelta', 'rdelta_mean', 'variant'), ('probe_cka_jpeg', 'cka', 'variant')):
        old = C.read(f'R08c_s1_{name}')
        old = old[old.arch == 'mobilevit']
        new = C.read(f'R13a_{name}')
        ref = old.groupby(['regime', 'layer', 'depth', vcol])[col].mean().reset_index()
        raw = ref[ref.regime == 'raw'].rename(columns={col: 'raw_normalised'}).drop(columns='regime')
        nat = new.groupby(['layer', 'depth', vcol])[col].mean().reset_index().rename(columns={col: 'raw_native'})
        pre = ref[ref.regime == 'pre'].rename(columns={col: 'pre_mean'}).drop(columns='regime')
        scr = ref[ref.regime == 'scr'].rename(columns={col: 'scr_mean'}).drop(columns='regime')
        m = raw.merge(nat, on=['layer', 'depth', vcol]).merge(pre, on=['layer', 'depth', vcol]).merge(scr, on=['layer', 'depth', vcol])
        m['metric'] = name.replace('probe_', '')
        m['native_minus_normalised'] = m.raw_native - m.raw_normalised
        out.append(m)
    df = pd.concat(out, ignore_index=True)
    df.to_csv(os.path.join(C.MERGED, 'A05_mvit_native_probes.csv'), index=False)
    return df


def control():
    base = C.parse_ids(C.read('R03c_s1_metrics'))
    base = base[(base.arch_short == 'mvit') & (base.variant == 'base') & (base.regime == 'pre')]
    nat = C.parse_ids(C.read('R13b_metrics'))
    nat = nat[nat.variant == 'native']
    rows = []
    for arm, met in (('normalised', base), ('native', nat)):
        d = C.parse_ids(C.derive(met, ''))
        d['seed'] = d.model_id.str.extract(r'__s(\d+)__')[0].astype(int)
        d = d[d.seed.isin(SEEDS)].assign(arm=arm)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    metrics = ['clean', 'jpeg5', 'jpeg_le10', 'webp_le10', 'mce', 'mce_disjoint', 'c101', 'lowlight_hi_noise', 'lowlight_noise0', 'ece_clean', 'ece_corr', 'retention']
    d[['arm', 'seed', 'model_id'] + metrics].to_csv(os.path.join(C.MERGED, 'A05_mvit_native_control.csv'), index=False)
    st = []
    for m in metrics:
        piv = d.pivot_table(index='seed', columns='arm', values=m)
        r = C.contrast(piv, 'mobilevit', 'native', 'normalised', m, family='mvit_native_control', group='pre, seeds 42/123/2026')
        if r:
            st.append(r)
    return d, st


def main():
    _, s1 = stitching()
    probes()
    _, s3 = control()
    st = C.finish(s1 + s3, keys=('family', 'cond_id_or_group'))
    st.to_csv(os.path.join(C.MERGED, 'stats_A05_mvit_native.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(st[['family', 'cond_id_or_group', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'tost_p', 'dz']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
