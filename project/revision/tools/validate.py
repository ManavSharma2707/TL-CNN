"""Validate an ingested notebook against its manifest (S09 step 2-3).

usage: python tools/validate.py <Rxx> [--manifest jobs/<name>.jsonl ...]

Generic checks (all notebooks): every manifest job has a done.json; NaNs in result CSVs;
revcore_sha values; no unexpected jobs. Notebook-specific sanity checks are registered in
SPECIFIC (R00 implemented here). Exit status != 0 if anything is missing or failed.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs as jobs_mod  # noqa: E402

RES = os.environ.get('REVCORE_RESULTS', os.path.join(REV, 'results'))

# CSV columns that are legitimately empty / NaN
NAN_OK = {'best_val_acc', 'max_abs_weight_diff_vs_repeat0', 'seed', 'best_epoch',
          'mean_bytes', 'median_bytes', 'mean_bpp', 'mean_psnr', 'mean_ssim',
          'start_ckpt', 'train_wall_s'}   # models.csv: empty for from-scratch starts / imports / snapshots   # cache_meta rows of non-codec caches


def manifests_for(nb_id, explicit):
    if explicit:
        return explicit
    return sorted(glob.glob(os.path.join(REV, 'jobs', f'{nb_id}*.jsonl')))


def generic(nb_id, raw, mans):
    problems, info = [], {}
    expected = []
    for m in mans:
        expected += [j['job_id'] for j in jobs_mod.load_manifest(m)]
    expected = list(dict.fromkeys(expected))
    out = os.path.join(raw, 'out')
    present = set(os.listdir(out)) if os.path.isdir(out) else set()
    done, shas = set(), set()
    for jid in sorted(present):
        dj = os.path.join(out, jid, 'done.json')
        if os.path.exists(dj):
            done.add(jid)
            shas.add(json.load(open(dj)).get('revcore_sha'))
    missing = [j for j in expected if j not in done]
    unexpected = sorted(done - set(expected))
    info.update(expected=len(expected), done=len(done & set(expected)), revcore_shas=sorted(map(str, shas)))
    if missing:
        problems.append(f'missing jobs ({len(missing)}): {missing[:10]}{" ..." if len(missing) > 10 else ""}')
    if unexpected:
        problems.append(f'unexpected jobs: {unexpected}')
    if len(shas) > 1:
        problems.append(f'revcore_sha mixture: {sorted(map(str, shas))}')
    for jid in sorted(done):
        for f in glob.glob(os.path.join(out, jid, '*.csv')):
            df = pd.read_csv(f)
            num = df.select_dtypes(include=[np.number])
            bad = [c for c in num.columns if c not in NAN_OK and num[c].isna().any()]
            if bad:
                problems.append(f'{jid}/{os.path.basename(f)}: NaN in {bad}')
            for c in ('job_id', 'model_id', 'revcore_sha'):
                if os.path.basename(f) not in ('import_check.csv',) and c not in df.columns:
                    problems.append(f'{jid}/{os.path.basename(f)}: missing identity column {c}')
    return problems, info


def r00(raw):
    """Gate must pass; determinism and timing tables present (S09 R00 sanity checks)."""
    problems, info = [], {}
    summ = lambda n: os.path.join(raw, 'out')  # noqa: E731
    gates = [pd.read_csv(f) for f in glob.glob(os.path.join(raw, 'out', '*', 'gate.csv'))]
    if not gates:
        return ['no gate.csv found'], info
    g = pd.concat(gates, ignore_index=True)
    ge = g[g.job_id.str.contains('gate_eval')]
    gt = g[g.job_id.str.contains('gate_train')]
    info['gate_eval_rows'] = len(ge)
    info['gate_eval_failed'] = int((~ge['pass'].astype(bool)).sum())
    info['gate_train_failed'] = int((~gt['pass'].astype(bool)).sum())
    if len(ge) != 18 * 3:
        problems.append(f'expected 54 gate_eval rows (18 checkpoints x 3 metrics), found {len(ge)}')
    for _, r in g[~g['pass'].astype(bool)].iterrows():
        problems.append(f"GATE FAIL {r.model_id} {r.metric}: v1={r.v1_value} revcore={r.revcore_value} "
                        f"|d|={r.abs_diff:.4f} tol={r.tolerance}")
    det = [pd.read_csv(f) for f in glob.glob(os.path.join(raw, 'out', '*', 'determinism.csv'))]
    if not det:
        problems.append('determinism.csv missing')
    else:
        d = pd.concat(det, ignore_index=True)
        info['determinism'] = d[['config', 'repeat', 'test_clean_acc', 'test_jpeg_q5_acc',
                                 'max_abs_weight_diff_vs_repeat0']].to_dict('records')
        reeval = d[d.config.str.startswith('reeval_')]
        if len(reeval) == 2 and not (reeval.test_clean_acc.nunique() == 1 and reeval.test_jpeg_q5_acc.nunique() == 1):
            problems.append('re-evaluating the same checkpoint twice gave different accuracies')
    tim = glob.glob(os.path.join(raw, 'out', '*', 'timing.csv'))
    if not tim:
        problems.append('timing.csv missing')
    else:
        t = pd.concat([pd.read_csv(f) for f in tim], ignore_index=True)
        info['timing_rows'] = len(t)
        info['train_epoch_s'] = t[(t.phase == 'train_epoch') & t.regime.notna()][['arch', 'regime', 'img_size', 'seconds', 'images_per_s']].round(2).to_dict('records')
    ic = glob.glob(os.path.join(raw, 'out', '*', 'import_check.csv'))
    if ic:
        c = pd.read_csv(ic[0])
        miss = c[~c.ok.astype(bool)]
        info['missing_libraries'] = miss.item.tolist()
        if len(miss):
            problems.append(f'import_check: missing {miss.item.tolist()} (record; fix in the notebooks that need them)')
    wc = glob.glob(os.path.join(raw, 'out', '*', 'weights_check.csv'))
    if wc:
        w = pd.read_csv(wc[0])
        if not w.file_matches_library_download.astype(bool).all():
            problems.append('weights_check: exported file != library download')
        info['weights'] = w[['arch', 'tag', 'sha256']].to_dict('records')
    return problems, info


def _cache_rows(raw):
    fs = glob.glob(os.path.join(raw, 'out', '*', 'cache_meta.csv'))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def _monotone(df, fam, res, direction, slack):
    """bpp of one codec family at one resolution is monotone in its level (up = rises with level)."""
    sub = df[(df.family == fam) & (df.resolution_encoded == res)].sort_values('level')
    if len(sub) < 2:
        return None
    d = np.diff(sub.mean_bpp.values) / sub.mean_bpp.values[:-1]
    return bool((d >= -slack).all()) if direction == 'up' else bool((d <= slack).all())


def r01a(raw):
    """R01a (cache builder): all registry conditions cached, F2/F3 recorded, bpp ordered."""
    from revcore import conditions as C
    problems, info = [], {}
    rows = _cache_rows(raw)
    if rows.empty:
        return ['no cache_meta.csv found'], info
    fnd = glob.glob(os.path.join(raw, 'out', '*', 'findings.json'))
    if not fnd:
        problems.append('findings.json (F2, F3) missing')
        f2 = x265 = None
    else:
        j = json.load(open(fnd[0]))
        f2, x265 = j['F2']['keeps_falling'], j['F3']['libx265_available']
        info['F2'] = j['F2']
        info['F3'] = j['F3']
        info['ffmpeg_version'] = j['ffmpeg_version']
    expected = {c.cond_id for c in C.cache_conditions('c10')
                if not (c.optional and not f2) and not (c.family == 'x265' and x265 is False)}
    expected.add('fractals_ifs128')
    have = set(rows.cond_id)
    missing = sorted(expected - have)
    if missing:
        problems.append(f'{len(missing)} cache conditions missing, e.g. {missing[:6]}')
    info['conditions_cached'] = len(have)
    codec = rows[rows.family.isin(['jpeg', 'mjpeg', 'webp', 'x264', 'x265'])]
    if len(codec) and not (codec.n == 10000).all():
        problems.append(f'codec caches with n != 10000: {codec[codec.n != 10000].cond_id.tolist()[:5]}')
    jp = rows[(rows.family == 'jpeg')]
    for res, lib_sub in ((128, 'jpeg_pil_420'), (32, 'jpeg_pil_420')):
        sub = jp[(jp.resolution_encoded == res) & (jp.codec == lib_sub)].sort_values('level')
        if len(sub) and not (np.diff(sub.mean_bpp.values) >= 0).all():
            problems.append(f'JPEG bpp not non-decreasing in quality at {res} px')
    for fam, direction in (('mjpeg', 'down'), ('webp', 'up'), ('x264', 'down'), ('x265', 'down')):
        for res in (128, 32):
            ok = _monotone(rows, fam, res, direction, 0.02)
            if ok is False:
                problems.append(f'{fam}{res}: bpp not monotone in level (tolerance 2%)')
    key = {}
    for cid in ('jpeg128_pil420_q005', 'jpeg128_pil420_q010', 'jpeg128_pil420_q050', 'mjpeg128_qv31', 'mjpeg128_qv02',
                'webp128_q000', 'x264128_crf51', 'x265128_crf51'):
        r = rows[rows.cond_id == cid]
        if len(r):
            key[cid] = {'bpp': round(float(r.mean_bpp.iloc[0]), 4), 'psnr': round(float(r.mean_psnr.iloc[0]), 2)}
    info['operating_points'] = key
    return problems, info


def r01b(raw):
    """R01b (external-dataset preparation): counts / disjointness / assets as specified in X6, X9e, X12."""
    problems, info = [], {}
    out = os.path.join(raw, 'out')

    def load(name, loader):
        fs = glob.glob(os.path.join(out, '*', name))
        if not fs:
            problems.append(f'{name} missing')
            return None
        return loader(fs[0])
    sp = load('tin_split.json', lambda f: json.load(open(f)))
    if sp:
        info['tin_split'] = {'d_star': sp['d_star'], 'n_A': len(sp['A']), 'n_B': len(sp['B']),
                             'max_shared_depth': sp['overlap_report']['max_shared_ancestor_depth']}
        if sp['n_classes'] != 200 or abs(len(sp['A']) - len(sp['B'])) > 20 or set(sp['A']) & set(sp['B']):
            problems.append(f"tin_split: bad class counts {len(sp['A'])}/{len(sp['B'])} of {sp['n_classes']}")
        if sp['overlap_report']['max_shared_ancestor_depth'] > sp['d_star'] - 1:
            problems.append('tin_split: A and B share a hypernym below d*')
    fc = load('food_disjoint_classes.json', lambda f: json.load(open(f)))
    if fc:
        info['food'] = {'kept': fc['n_kept'], 'excluded': fc['n_excluded'], 'splits': fc['split_sizes']}
        if fc['n_kept'] + fc['n_excluded'] != 101:
            problems.append('food: kept + excluded != 101')
        if not {'hot_dog', 'pizza', 'ice_cream', 'guacamole'} <= set(fc['excluded']):
            problems.append('food: known ImageNet-overlapping classes are not excluded')
        exp = {'train': 400 * fc['n_kept'], 'val': 50 * fc['n_kept'], 'test': 250 * fc['n_kept']}
        if fc['split_sizes'] != exp:
            problems.append(f"food: split sizes {fc['split_sizes']} != {exp}")
    gi = load('gtsrb_index.csv', pd.read_csv)
    if gi is not None:
        vc = gi.split.value_counts().to_dict()
        info['gtsrb'] = vc
        if vc.get('test') != 12630 or vc.get('train', 0) + vc.get('val', 0) != 39209 or gi.label.nunique() != 43:
            problems.append(f'gtsrb: unexpected sizes {vc} / classes {gi.label.nunique()}')
    ex = load('exdark4_index.csv', pd.read_csv)
    if ex is not None:
        info['exdark'] = {'n': len(ex), 'counts': ex.class_name.value_counts().to_dict(),
                          'sigma_hat_median': round(float(ex.sigma_hat.median()), 5)}
        if len(ex) != 2853 or ex.sigma_hat.isna().any() or (ex.sigma_hat <= 0).any():
            problems.append(f'exdark: n={len(ex)} or invalid sigma_hat')
    ad = load('adain_manifest.json', lambda f: json.load(open(f)))
    if ad is not None:
        info['adain'] = ad
        if not ad.get('check_ok'):
            problems.append('adain: sanity check not ok')
    rows = _cache_rows(raw)
    for p in ('gt', 'fd'):
        n = int(rows.cond_id.str.startswith(f'{p}cstyle_').sum()) if len(rows) else 0
        info[f'{p}cstyle_conditions'] = n
        if n != 75:
            problems.append(f'{p}cstyle: {n} conditions cached, expected 75')
    return problems, info


SPECIFIC = {'R00': r00, 'R01a': r01a, 'R01b': r01b}


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    nb_id = argv[1]
    explicit = argv[argv.index('--manifest') + 1:] if '--manifest' in argv else None
    raw = os.path.join(RES, 'raw', nb_id)
    if not os.path.isdir(raw):
        print(f'{raw} does not exist; run tools/ingest.py first')
        return 2
    mans = manifests_for(nb_id, explicit)
    if not mans:
        print(f'no manifest found for {nb_id}')
        return 2
    problems, info = generic(nb_id, raw, mans)
    if nb_id in SPECIFIC:
        p2, i2 = SPECIFIC[nb_id](raw)
        problems += p2
        info.update(i2)
    print(json.dumps(info, indent=2, default=str))
    for p in problems:
        print('PROBLEM:', p)
    print(f'VALIDATION {nb_id}: ' + ('PASS' if not problems else f'ISSUES ({len(problems)})'))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
