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
          'start_ckpt', 'train_wall_s',
          # bank metrics.csv: label-based columns are empty for the OOD cells and msp/energy/masked4 for the others (r03() checks where)
          'acc', 'top5', 'ece15', 'adaece15', 'nll', 'brier', 'conf_wrong', 'conf_right', 'msp_mean', 'energy_mean',
          'acc_masked4',
          # A03: T is empty for uncalibrated / ensemble rows; empty reliability bins have no mean confidence or interval
          'T', 'mean_conf', 'acc_lo', 'acc_hi',
          # S05 probes: CKA is NaN where a self-HSIC is not positive (squeeze-excite gates of mnv3), HFI where nothing responds above the grey baseline
          'cka', 'hfi', 'cka_debiased', 'shape_bias', 'ci_lo', 'ci_hi',
          # transfer-dataset training: the A pre-training has no test set
          'test_clean_acc', 'test_clean_top1', 'test_clean_top5', 'test_jpeg128_q005_acc',
          # step-matched runs validate every ceil(epochs / 12) epochs (trajectory.csv: NaN on the other epochs)
          'val_acc', 'val_loss'}   # models.csv: empty for from-scratch starts / imports / snapshots   # cache_meta rows of non-codec caches


SHARDS = {'R03c': 2, 'A01a': 3, 'A01b': 3, 'A01c': 3, 'A02a': 4, 'A02b': 4, 'A02c': 4}        # notebooks whose shards share one manifest (jobs are dealt round-robin, as build_notebook --shard)


def manifests_for(nb_id, explicit):
    if explicit:
        return explicit
    return sorted(glob.glob(os.path.join(REV, 'jobs', f'{nb_id}*.jsonl')))


def shard_of(nb_id):
    """('R03c', 1, 2) for 'R03c_s1' when R03c is a sharded single manifest, else None."""
    base, sep, k = nb_id.rpartition('_s')
    if sep and k.isdigit() and base in SHARDS and not glob.glob(os.path.join(REV, 'jobs', f'{nb_id}*.jsonl')):
        return base, int(k), SHARDS[base]
    return None


def generic(nb_id, raw, mans):
    problems, info = [], {}
    expected = []
    for m in mans:
        jl = jobs_mod.load_manifest(m)
        sh = shard_of(nb_id)
        if sh:
            jl = [j for k, j in enumerate(jl) if k % sh[2] == sh[1] - 1]
        expected += [j['job_id'] for j in jl]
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
    if len(shas) > 1 and not os.path.exists(os.path.join(raw, 'sha_note.txt')):
        problems.append(f'revcore_sha mixture: {sorted(map(str, shas))} (a resumed run with fixed code is declared in '
                        f'results/raw/<nb>/sha_note.txt)')
    ff = os.path.join(raw, 'FAILED_JOBS.txt')
    if os.path.exists(ff):
        problems.append('FAILED_JOBS.txt present: ' + open(ff).read().strip()[:300])
    for jid in sorted(done):
        for f in glob.glob(os.path.join(out, jid, '*.csv')):
            df = pd.read_csv(f)
            num = df.select_dtypes(include=[np.number])
            bad = [c for c in num.columns if c not in NAN_OK and num[c].isna().any()]
            if bad:
                problems.append(f'{jid}/{os.path.basename(f)}: NaN in {bad}')
            need = {'bank_index.csv': ('model_id', 'revcore_sha'),          # one row per (arch, cond, model); file sits in the job dir
                    'bank_timing.csv': ('job_id', 'revcore_sha')}.get(os.path.basename(f), ('job_id', 'model_id', 'revcore_sha'))
            for c in need:
                # import_check.csv: a library list; cue_pairs.csv: the 3,600-row stimulus design of X9e (content / style
                # indices, no model) -- neither is a per-model result table
                if os.path.basename(f) not in ('import_check.csv', 'cue_pairs.csv', 'exdark4_index.csv') and c not in df.columns:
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


CIFAR_LABEL_FAMILIES = {'c10c', 'jpeg', 'mjpeg', 'webp', 'x264', 'x265', 'll_add', 'll_pg', 'lp', 'hp', 'mblur', 'cbar'}
LABEL_COLS = ['acc', 'top5', 'ece15', 'adaece15', 'nll', 'brier']


def r03(raw):
    """Bank notebooks (R03a/b/c, R07c; S03 acceptance checks): every (model, condition) cell of the job's
    profile is present once, the K models are exactly the manifest's, labels agree with the canonical CIFAR-10
    test labels, NaNs appear only where defined, and for the three phase0 seeds the bank reproduces the v1
    baseline (clean top-1 and JPEG-q5@128) to 0.01 points."""
    from revcore import conditions as C, evalbank
    problems, info = [], {}
    e0 = pd.read_csv(os.path.join(os.path.dirname(REV), 'results', 'e0_baseline.csv'), comment='#')
    base = {(r.arch, r.regime, int(r.seed)): r for r in e0.itertuples()}
    jobs_seen = 0
    for dj in sorted(glob.glob(os.path.join(raw, 'out', '*', 'done.json'))):
        d = json.load(open(dj))
        if d.get('type') != 'bank':
            continue
        jobs_seen += 1
        jid, spec = d['job_id'], d['spec']
        jd = os.path.dirname(dj)
        met = pd.read_csv(os.path.join(jd, 'metrics.csv'))
        idx = pd.read_csv(os.path.join(jd, 'bank_index.csv'))
        K, models = len(spec['models']), spec['models']
        core_ids = evalbank.profile_conditions(spec['profile'])
        optional = [c for c in evalbank.profile_conditions('extended', True) if C.get(c).optional] \
            if spec['profile'] == 'extended' else []
        present = set(met.cond_id)
        missing = [c for c in core_ids if c not in present]
        if missing:
            problems.append(f'{jid}: {len(missing)} of {len(core_ids)} profile conditions missing, e.g. {missing[:4]}')
        if optional and 0 < len(present & set(optional)) < len(optional):
            problems.append(f'{jid}: only part of the F2-gated MJPEG levels is present')
        extra = sorted(present - set(core_ids) - set(optional))
        if extra:
            problems.append(f'{jid}: conditions outside the profile: {extra[:4]}')
        per = met.groupby('cond_id').model_id.agg(lambda x: sorted(x))
        bad = [c for c, ms in per.items() if ms != sorted(models)]
        if bad:
            problems.append(f'{jid}: model set differs from the manifest in {len(bad)} conditions, e.g. {bad[:3]}')
        if met.duplicated(['model_id', 'cond_id']).any():
            problems.append(f'{jid}: duplicated (model, condition) cells')
        fam = met.cond_id.map(lambda c: C.get(c).family)
        for col in LABEL_COLS:
            if col in met and met.loc[fam != 'ood', col].isna().any():
                problems.append(f'{jid}: NaN in {col} outside the OOD sets')
        # labels: one hash per condition, and CIFAR-10-derived 10,000-image conditions share the test-label hash
        lab = idx.groupby('cond_id').labels_sha256.nunique()
        if (lab > 1).any():
            problems.append(f'{jid}: labels differ between models in {lab[lab > 1].index.tolist()[:3]}')
        if 'clean_test' in set(idx.cond_id):
            ref = idx[idx.cond_id == 'clean_test'].labels_sha256.iloc[0]
            n_of = idx.groupby('cond_id').n.first()
            for c, h in idx.groupby('cond_id').labels_sha256.agg(set).items():
                if C.get(c).family in CIFAR_LABEL_FAMILIES and n_of[c] == 10000 and h != {ref}:
                    problems.append(f'{jid}: labels of {c} differ from the CIFAR-10 test labels')
        tim = pd.read_csv(os.path.join(jd, 'bank_timing.csv'))
        info[jid] = {'models': K, 'conditions': len(present), 'cells': len(met),
                     'compute_h': round(float(tim[~tim.skipped].seconds.sum()) / 3600, 2)}
        # acceptance check 3: phase0 seeds against e0_baseline
        if spec['profile'] == 'core' and spec['models'][0].endswith('__base'):
            checks = 0
            for r in met[met.cond_id.isin(['clean_test', 'jpeg128_pil420_q005'])].itertuples():
                pm = evalbank.parse_model_id(r.model_id)
                key = (pm['arch'], 'pretrained' if pm['regime'] == 'pre' else 'scratch', pm['seed'])
                if key in base and pm['variant'] == 'base':
                    want = base[key].clean_top1 if r.cond_id == 'clean_test' else base[key].jpeg_q5_acc
                    checks += 1
                    if abs(r.acc - want) > 0.01 + 1e-9:
                        problems.append(f'{jid}: {r.model_id} {r.cond_id} bank {r.acc:.4f} vs v1 {want:.4f}')
            info[jid]['v1_baseline_checks'] = checks
            if checks != 12:
                problems.append(f'{jid}: expected 12 v1-baseline comparisons (6 phase0 models x 2 conditions), found {checks}')
    if not jobs_seen:
        problems.append('no bank job found')
    return problems, info



def xfer_nb(raw):
    """S04 notebooks (R04*, R05*, R06*): the bank checks of r03() plus sanity of the trained models: every model with a
    test set must beat twice the chance accuracy, and the pre-training checkpoints (ta) must exist."""
    problems, info = r03(raw)
    low, n = [], 0
    for mp in sorted(glob.glob(os.path.join(raw, 'out', '*', 'models.csv'))):
        m = pd.read_csv(mp)
        for r in m.itertuples():
            n += 1
            if r.dataset != 'ta' and not np.isnan(r.test_clean_acc):
                if r.test_clean_acc < 2 * 100.0 / r.num_classes:
                    low.append(f'{r.model_id}: test {r.test_clean_acc:.1f} % (chance {100.0 / r.num_classes:.1f} %)')
            if r.dataset == 'ta' and not r.best_val_acc > 2 * 100.0 / r.num_classes:
                low.append(f'{r.model_id}: pre-training val {r.best_val_acc:.1f} %')
    info['trained_models'] = n
    if low:
        problems.append(f'{len(low)} model(s) near chance: {low[:4]}')
    return problems, info

LAYERS = {'mobilenetv3': 65, 'shufflenetv2': 5, 'mobilevit': 7}      # probed layers per architecture (probes.layer_modules)


def layerwise_nb(raw):
    """S05 notebooks (R08a/b/c): the bank checks of r03() where the notebook has bank jobs, every trained / stitched model well
    above chance (twice the chance level), and for the probe jobs the expected model and layer counts with finite values."""
    has_bank = bool(glob.glob(os.path.join(raw, 'out', '*', 'bank_index.csv')))
    problems, info = r03(raw) if has_bank else ([], {})
    low, weak, n = [], [], 0
    for mp in sorted(glob.glob(os.path.join(raw, 'out', '*', 'models.csv'))):
        for r in pd.read_csv(mp).itertuples():
            n += 1
            if r.test_clean_acc < 20.0:
                # a stitched network trains one 1x1 conv + BN for 2 epochs (X8c): a weak stitch is a finding to control for
                # (clean accuracy / stitching penalty), not a failed run, so it is reported and not flagged
                (weak if r.model_id.split('__')[2] == 'stch' else low).append(f'{r.model_id}: test {r.test_clean_acc:.1f} %')
    info['trained_models'] = n
    if weak:
        info['weak_stitches_below_20pct'] = len(weak)
    if low:
        problems.append(f'{len(low)} model(s) near chance: {low[:4]}')
    for dj in sorted(glob.glob(os.path.join(raw, 'out', '*', 'done.json'))):
        d = json.load(open(dj))
        jd = os.path.dirname(dj)
        if d.get('type') == 'probe_layers':
            spec = d['spec']
            for f in glob.glob(os.path.join(jd, 'probe_*.csv')):
                df = pd.read_csv(f)
                if os.path.basename(f).startswith('probe_variance'):
                    continue
                if df.model_id.nunique() != len(spec['models']) or df.layer.nunique() != LAYERS[spec['arch']]:
                    problems.append(f"{d['job_id']}/{os.path.basename(f)}: {df.model_id.nunique()} models x "
                                    f"{df.layer.nunique()} layers, expected {len(spec['models'])} x {LAYERS[spec['arch']]}")
                val = [c for c in ('rdelta_mean', 'rdelta_global', 'response', 'baseline') if c in df.columns]
                if not np.isfinite(df[val].to_numpy(dtype=float)).all():
                    problems.append(f"{d['job_id']}/{os.path.basename(f)}: non-finite values")
                if 'cka' in df.columns and not df.cka.dropna().between(-1.05, 1.05).all():
                    problems.append(f"{d['job_id']}/{os.path.basename(f)}: CKA outside [-1, 1]")
        if d.get('type') == 'cka_ft':
            df = pd.read_csv(os.path.join(jd, 'cka_ft.csv'))
            if len(df) != LAYERS[d['spec']['arch']]:
                problems.append(f"{d['job_id']}: {len(df)} layers, expected {LAYERS[d['spec']['arch']]}")
            info[d['job_id']] = {'excluded_low_variance': int(df.low_variance.sum()),
                                 'min_cka': float(df.cka.min()), 'train_acc_test': d['summary']['test_clean_acc']}
    return problems, info


def s07_nb(raw):
    """S07 / S06 notebooks (R09*, R10*, R11*): the bank checks of r03(), every trained model above twice its chance level
    (the step-matched n <= 2,250 runs are the experiment: below-chance ones are counted, not flagged), and for the linear
    probes one finite accuracy in [0, 1] per cell, the selected lambda on the grid and the expected cell count."""
    from revcore import linprobe
    problems, info = r03(raw)
    low, subset_low, n = [], 0, 0
    for mp in sorted(glob.glob(os.path.join(raw, 'out', '*', 'models.csv'))):
        for r in pd.read_csv(mp).itertuples():
            n += 1
            if np.isnan(r.test_clean_acc):
                continue
            chance2 = 2 * 100.0 / r.num_classes
            if r.test_clean_acc < chance2:
                if str(r.variant).startswith(('dn', 'v1de')):
                    subset_low += 1
                else:
                    low.append(f'{r.model_id}: test {r.test_clean_acc:.1f} %')
    info['trained_models'] = n
    if subset_low:
        info['subset_runs_below_2x_chance'] = subset_low
    if low:
        problems.append(f'{len(low)} model(s) near chance: {low[:4]}')
    n_probe = 0
    for dj in sorted(glob.glob(os.path.join(raw, 'out', '*', 'done.json'))):
        d = json.load(open(dj))
        if d.get('type') != 'linprobe':
            continue
        n_probe += 1
        jd = os.path.dirname(dj)
        df, g = pd.read_csv(os.path.join(jd, 'linprobe.csv')), pd.read_csv(os.path.join(jd, 'linprobe_l2.csv'))
        want = {'clean_train', 'clean_val', *linprobe.PROBE_TEST_CONDS}
        if set(df.cond_id) != want or not df.acc.between(0, 1).all() or not np.isfinite(df.acc).all():
            problems.append(f"{d['job_id']}: probe cells {sorted(set(df.cond_id) ^ want)} / accuracy outside [0, 1]")
        if sorted(g.l2) != sorted(linprobe.L2_GRID) or g.selected.sum() != 1:
            problems.append(f"{d['job_id']}: lambda grid / selection is wrong")
    info['linear_probes'] = n_probe
    return problems, info


def s08_nb(raw):
    """S08 notebooks (R12a heat maps, R12b cue-conflict + representation): per job type, the expected number of rows and cells,
    values in their ranges, and the files each row refers to."""
    problems, info = [], {}
    for dj in sorted(glob.glob(os.path.join(raw, 'out', '*', 'done.json'))):
        d = json.load(open(dj))
        jd, spec, jid = os.path.dirname(dj), d['spec'], d['job_id']
        if d['type'] == 'heatmap':
            df = pd.read_csv(os.path.join(jd, 'heatmap_summary.csv'))
            rad = pd.read_csv(os.path.join(jd, 'heatmap_radial.csv'))
            want = len(spec['models']) * len(spec['eps'])
            if len(df) != want:
                problems.append(f'{jid}: {len(df)} map summaries, expected {want}')
            cols = ['mean_err', 'low_band_err', 'mid_band_err', 'high_band_err', 'clean_err']
            if not np.isfinite(df[cols].to_numpy(dtype=float)).all() or not df[cols].to_numpy(dtype=float).min() >= 0 \
                    or not df[cols].to_numpy(dtype=float).max() <= 1:
                problems.append(f'{jid}: heat-map errors outside [0, 1] or not finite')
            missing = [f for f in (f'{r.model_id}_eps{r.eps}.npz' for r in df.itertuples())
                       if not os.path.exists(os.path.join(jd, 'heatmaps', f))]
            if missing:
                problems.append(f'{jid}: {len(missing)} map files missing, e.g. {missing[:2]}')
            else:
                z = np.load(os.path.join(jd, 'heatmaps', f'{df.model_id[0]}_eps{df.eps[0]}.npz'))
                g = 31 if spec['grid'] == 'full' else 7
                if z['err'].shape != (g, g):
                    problems.append(f"{jid}: map shape {z['err'].shape}, expected {(g, g)}")
            info[jid] = {'maps': len(df), 'mean_err_by_eps': df.groupby('eps').mean_err.mean().round(4).to_dict(),
                         'radial_rows': len(rad)}
        elif d['type'] == 'cue_conflict':
            df = pd.read_csv(os.path.join(jd, 'cue_conflict.csv'))
            if len(df) != 3 * len(spec['models']) or set(df.alpha.astype(str)) != {'0.5', '1.0', 'all'}:
                problems.append(f'{jid}: {len(df)} cue-conflict rows for {len(spec["models"])} models')
            a = df[df.alpha.astype(str) == 'all']
            if not a.shape_bias.between(0, 1).all():
                problems.append(f'{jid}: shape bias outside [0, 1] or undefined for {a[~a.shape_bias.between(0, 1)].model_id.tolist()[:3]}')
            if (a.n_shape + a.n_texture != a.n_decisive).any() or (a.n_decisive > a.n_pairs).any():
                problems.append(f'{jid}: inconsistent pair counts')
            info[jid] = {'models': len(a), 'min_decisive': int(a.n_decisive.min()), 'median_decisive': float(a.n_decisive.median()),
                         'mean_shape_bias': float(a.shape_bias.mean())}
        elif d['type'] == 'repr' and spec['what'] == 'cka_pair':
            df = pd.read_csv(os.path.join(jd, 'repr.csv'))
            npairs = df.groupby(['model_a', 'model_b']).ngroups
            want_layers = LAYERS[spec['arch']]
            if df.layer.nunique() != want_layers or len(df) != npairs * want_layers:
                problems.append(f'{jid}: {df.layer.nunique()} layers x {npairs} pairs, expected {want_layers} layers')
            if npairs != 25:
                problems.append(f'{jid}: {npairs} model pairs, expected 25')
            if not df.cka_debiased.dropna().between(-1.05, 1.05).all():
                problems.append(f'{jid}: CKA outside [-1, 1]')
            info[jid] = {'pairs': npairs, 'mean_cka_by_type': df.groupby('pair_type').cka_debiased.mean().round(3).to_dict()}
        elif d['type'] == 'repr':
            df = pd.read_csv(os.path.join(jd, 'db.csv'))
            if len(df) != 2 * len(spec['models']) or set(df.space) != {'raw', 'tsne'}:
                problems.append(f'{jid}: {len(df)} Davies-Bouldin rows for {len(spec["models"])} models')
            if not (np.isfinite(df.db_index).all() and (df.db_index > 0).all()):
                problems.append(f'{jid}: non-positive or non-finite Davies-Bouldin index')
            info[jid] = {'mean_db_by_space': df.groupby('space').db_index.mean().round(3).to_dict()}
    return problems, info


def a01_nb(raw):
    """S10 sanity: the cells table covers 20 models x 182 core conditions without gaps, the OOD table 20 models x 3 sources x 3
    scores with AUROCs in [0, 1], the bootstrap intervals contain their point estimates, the McNemar table has 10 seeds per
    condition plus one Fisher row, and the point estimates agree with the bank notebook's own metrics.csv."""
    problems, info = [], {}
    out = os.path.join(raw, 'out')
    for f in glob.glob(os.path.join(out, '*', 'a01_cells.csv')):
        df = pd.read_csv(f)
        info['cells_rows'] = len(df)
        if df.model_id.nunique() != 20 or df.cond_id.nunique() != 182 or len(df) != 20 * 182:
            problems.append(f'cells: {df.model_id.nunique()} models x {df.cond_id.nunique()} conditions, {len(df)} rows (expected 20 x 182)')
        arch = df.arch.iloc[0]
        nb = {'mobilenetv3': 'R03a', 'shufflenetv2': 'R03b', 'mobilevit': 'R03c_s1'}[arch]
        ref = os.path.join(RES, 'merged', f'{nb}_metrics.csv')
        if os.path.exists(ref):
            bank = pd.read_csv(ref)
            bank = bank[~bank.job_id.str.contains('mcdrop')]   # the MC-dropout job repeats model x condition keys with stochastic passes
            m = bank.merge(df, on=['model_id', 'cond_id'], suffixes=('_bank', '_a01'))
            for c in ('acc', 'ece15', 'nll', 'top5'):
                d = (m[f'{c}_bank'] - m[f'{c}_a01']).abs().max()
                tol = 1e-6 if c != 'acc' else 1e-6
                if d > tol * (100 if c in ('acc', 'top5') else 1):
                    problems.append(f'cells: {c} differs from {nb} metrics.csv by up to {d:.2e}')
            info['cells_vs_bank_rows'] = len(m)
    for f in glob.glob(os.path.join(out, '*', 'a01_ood.csv')):
        df = pd.read_csv(f)
        if len(df) != 20 * 3 * 3 or not df.auroc.between(0, 1).all():
            problems.append(f'ood: {len(df)} rows or AUROC outside [0, 1]')
        info['ood_mean_auroc_msp'] = df[df.score == 'msp'].groupby('regime').auroc.mean().round(4).to_dict()
    for f in glob.glob(os.path.join(out, '*', 'a01_ood_hboot.csv')) + glob.glob(os.path.join(out, '*', 'a01_hboot.csv')):
        df = pd.read_csv(f)
        est = df['estimate'] if 'estimate' in df else df['mean_diff']
        bad = df[(est < df.hboot_lo - 1e-9) | (est > df.hboot_hi + 1e-9)]
        if len(bad) > 0.1 * len(df):
            problems.append(f'{os.path.basename(f)}: {len(bad)} of {len(df)} point estimates outside their own bootstrap interval')
        info[os.path.basename(f)] = len(df)
    for f in glob.glob(os.path.join(out, '*', 'a01_mcnemar.csv')):
        df = pd.read_csv(f)
        if (df.level == 'seed').sum() != 10 * (df.level == 'fisher').sum():
            problems.append('mcnemar: expected 10 seed rows per condition')
        info['mcnemar_rows'] = len(df)
    return problems, info


def a02_nb(raw):
    """S11 sanity: every curve has its replicate matrix, the arm intervals contain the arm means, the point accuracies equal the
    R03 metrics.csv of the bank notebook (core job / extended job), the low-light tables cover 30 + 24 cells and the ExDark set
    has 2,853 images."""
    problems, info = [], {}
    out = os.path.join(raw, 'out')
    for f in glob.glob(os.path.join(out, '*', 'a02_curves.csv')):
        df = pd.read_csv(f)
        job = os.path.dirname(f)
        arch = df.arch.iloc[0]
        nb = {'mobilenetv3': ['R03a'], 'shufflenetv2': ['R03b'], 'mobilevit': ['R03c_s1', 'R03c_s2']}[arch]
        ref = pd.concat([pd.read_csv(os.path.join(RES, 'merged', f'{n}_metrics.csv')) for n in nb if os.path.exists(os.path.join(RES, 'merged', f'{n}_metrics.csv'))])
        ref = ref[~ref.job_id.str.contains('mcdrop')]
        acc = ref.groupby(['regime', 'cond_id']).acc.mean().unstack(0)
        for v, g in df.groupby('variant'):
            npz = os.path.join(job, f'a02_dreps_{v}.npz')
            if not os.path.exists(npz):
                problems.append(f'{v}: no replicate matrix')
                continue
            z = np.load(npz)
            if z['d_reps'].shape != (len(g), int(g.B.iloc[0])):
                problems.append(f'{v}: d_reps shape {z["d_reps"].shape} for {len(g)} levels, B={g.B.iloc[0]}')
            bad = g[(g.mean_pre < g.pre_lo - 1e-6) | (g.mean_pre > g.pre_hi + 1e-6) | (g.mean_scr < g.scr_lo - 1e-6) | (g.mean_scr > g.scr_hi + 1e-6)]
            if len(bad) > 0.1 * len(g):
                problems.append(f'{v}: {len(bad)} of {len(g)} arm means outside their own interval')
            have = g.set_index('cond_id')
            common = [c for c in have.index if c in acc.index]
            if len(common) < len(have):
                problems.append(f'{v}: {len(have) - len(common)} conditions missing from the R03 metrics.csv')
            for reg, col in (('pre', 'mean_pre'), ('scr', 'mean_scr')):
                d = (have.loc[common, col] - acc.loc[common, reg]).abs().max()
                if d > 1e-3:
                    problems.append(f'{v}: {reg} accuracy differs from the R03 metrics.csv by up to {d:.4f}')
            info[v] = {'levels': len(g), 'B': int(g.B.iloc[0]), 'n_seeds': int(g.n_seeds.iloc[0])}
    for f in glob.glob(os.path.join(out, '*', 'a02_lowlight.csv')):
        df = pd.read_csv(f)
        fam = df.family.value_counts().to_dict()
        if fam != {'ll_add': 30, 'll_pg': 24}:
            problems.append(f'lowlight: cells per family {fam}, expected 30 ll_add + 24 ll_pg')
        ex = pd.read_csv(os.path.join(os.path.dirname(f), 'a02_exdark.csv'))
        if ex[ex.group_type == 'all'].n.iloc[0] != 2853:
            problems.append('exdark: the 4-class set does not have 2,853 images')
        mc = pd.read_csv(os.path.join(os.path.dirname(f), 'a02_lowlight_mcnemar.csv'))
        if (mc.level == 'fisher').sum() != 54:
            problems.append('lowlight: McNemar-Fisher rows != 54')
        info['lowlight'] = fam
        info['exdark_strata'] = len(ex)
    return problems, info


def a03_nb(raw):
    """S12 sanity: the calibration table has every method x cell, the uncalibrated rows reproduce the A01 cells table, temperature
    scaling never changes the accuracy, the MC-dropout rows (MobileNetV3) agree with the R03a MC-dropout metrics, and the gap
    intervals contain their point estimates."""
    problems, info = [], {}
    out = os.path.join(raw, 'out')
    for f in glob.glob(os.path.join(out, '*', 'a03_cells.csv')):
        df = pd.read_csv(f)
        arch = df.arch.iloc[0]
        info['methods'] = df.method.value_counts().to_dict()
        want = {'uncal': 20 * 84, 'ts_clean': 20 * 84, 'ts_oracle': 20 * 84, 'ts_loco': 20 * 75, 'ens10': 2 * 84, 'ens5a': 2 * 84,
                'ens5b': 2 * 84, 'ens5a_ts': 2 * 84, 'ens5b_ts': 2 * 84}
        if arch == 'mobilenetv3':
            want['mcdrop'] = 20 * 35
        for m, n in want.items():
            if info['methods'].get(m, 0) != n:
                problems.append(f'{arch}: method {m} has {info["methods"].get(m, 0)} rows, expected {n}')
        ref_path = os.path.join(RES, 'merged', 'A01_core_metrics.csv')
        if os.path.exists(ref_path):
            ref = pd.read_csv(ref_path)
            u = df[df.method == 'uncal'].merge(ref, on=['model_id', 'cond_id'], suffixes=('', '_a01'))
            for c in ('acc', 'ece15', 'nll', 'conf_wrong', 'aurc'):
                d = (u[c] - u[c + '_a01']).abs().max()
                if not d <= 1e-9:
                    problems.append(f'{arch}: uncal {c} differs from A01_core_metrics by up to {d:.2e}')
            info['uncal_rows_checked'] = len(u)
        a = df[df.method == 'uncal'].set_index(['model_id', 'cond_id']).acc
        b = df[df.method == 'ts_clean'].set_index(['model_id', 'cond_id']).acc
        if not (a == b.loc[a.index]).all():
            problems.append(f'{arch}: temperature scaling changed an accuracy')
        if arch == 'mobilenetv3':
            r3 = os.path.join(RES, 'merged', 'R03a_metrics.csv')
            if os.path.exists(r3):
                mc = pd.read_csv(r3)
                mc = mc[mc.job_id.str.contains('mcdrop')]
                m = df[df.method == 'mcdrop'].merge(mc, on=['model_id', 'cond_id'], suffixes=('', '_bank'))
                d = (m.ece15 - m.ece15_bank).abs().max()
                if len(m) != 20 * 35 or not d <= 1e-3:                       # the bank stores the MC-dropout probabilities as float16
                    problems.append(f'mcdrop: {len(m)} rows matched, ECE differs by up to {d:.2e}')
                info['mcdrop_rows_checked'] = len(m)
    for f in glob.glob(os.path.join(out, '*', 'a03_gaps.csv')):
        g = pd.read_csv(f)
        pt = g.mean_diff
        bad = g[(pt < g.hboot_lo - 1e-9) | (pt > g.hboot_hi + 1e-9)]
        if len(bad) > 0.1 * len(g):
            problems.append(f'gaps: {len(bad)} of {len(g)} point gaps outside their own interval')
        info['gap_rows'] = len(g)
    return problems, info


def contrast_nb(raw):
    """Contrast notebooks (C_*): every (pair, metric) row has an interval around its difference, and the point means of both arms equal the values recomputed
    from the already-ingested bank metrics tables (the contrast job reads the stored predictions, so accuracies agree exactly)."""
    problems, info = [], {}
    nb = os.path.basename(raw)
    man = {}
    for l in open(os.path.join(REV, 'jobs', f'{nb}.jsonl'), encoding='utf-8'):
        if l.strip():
            j = json.loads(l)
            man[j['job_id']] = j
    acc = None
    for f in glob.glob(os.path.join(RES, 'merged', 'R*_metrics.csv')):
        if not {'job_id', 'model_id', 'cond_id', 'acc'} <= set(pd.read_csv(f, nrows=0).columns):
            continue
        d = pd.read_csv(f, usecols=['job_id', 'model_id', 'cond_id', 'acc'])
        d = d[~d.job_id.str.contains('mcdrop')].dropna(subset=['cond_id', 'acc']).drop_duplicates(['model_id', 'cond_id'])
        acc = d if acc is None else pd.concat([acc, d[~d.set_index(['model_id', 'cond_id']).index.isin(acc.set_index(['model_id', 'cond_id']).index)]])
    acc = acc.set_index(['model_id', 'cond_id']).acc
    n_rows = 0
    for f in glob.glob(os.path.join(raw, 'out', '*', 'a04_contrast.csv')):
        df = pd.read_csv(f)
        job = man[os.path.basename(os.path.dirname(f))]
        want = sum(len([m for m in job['metrics'] if not p.get('metrics') or m['name'] in p['metrics']]) for p in job['pairs'])
        if len(df) != want:
            problems.append(f'{os.path.basename(os.path.dirname(f))}: {len(df)} rows, the manifest implies {want}')
        bad = df[(df.mean_diff < df.hboot_lo - 1e-9) | (df.mean_diff > df.hboot_hi + 1e-9)]
        if len(bad) > 0.1 * len(df):
            problems.append(f'{len(bad)} of {len(df)} differences outside their own interval')
        mets = {m['name']: m for m in job['metrics']}
        pairs = {p['name']: p for p in job['pairs']}

        def val(mid, m):
            g = lambda cs: float(np.mean([acc[(mid, c)] for c in cs]))                                  # noqa: E731
            if m['kind'] == 'acc':
                return g(m['conds'])
            if m['kind'] == 'ce':
                return float(np.mean([1 - g(gr) / 100 for gr in m['groups']]))
            return g(m['num']) / g(m['den'])
        worst = 0.0
        for _, r in df.iterrows():
            p, m = pairs[r.pair], mets[r.metric]
            for arm, col in (('a', 'mean_a'), ('b', 'mean_b')):
                ref = float(np.mean([val(mid, m) for mid in p[arm]]))
                worst = max(worst, abs(ref - r[col]))
        tol = 0.0101 if nb == 'R14c' else 1e-3 if nb in ('R14d', 'R14f') else 1e-4                                  # float32 means (3e-6 points); re-evaluated stitched models may differ by one image (0.01 points), re-banked GTSRB models by a fraction of an image of the 1,000-image C-style subsets, re-banked prevention models (R14f) by single images (4 of 3,420 comparable cells differ, each by 0.01 points = 1 of 10,000 images; GPU non-determinism)
        if worst > tol:
            problems.append(f'{os.path.basename(os.path.dirname(f))}: arm means differ from the ingested metrics tables by up to {worst:.2e}')
        n_rows += len(df)
        info[os.path.basename(os.path.dirname(f))] = {'rows': len(df), 'max_abs_diff_vs_metrics_tables': worst}
    info['rows'] = n_rows
    return problems, info


SPECIFIC = {'R00': r00, 'R01a': r01a, 'R01b': r01b, 'R03a': r03, 'R03b': r03, 'R03c_s1': r03, 'R03c_s2': r03, 'R07c': r03,
            **{nb: layerwise_nb for nb in ('R08a_s1', 'R08a_s2', 'R08b_s1', 'R08b_s2', 'R08c_s1', 'R08c_s1b', 'R08c_s2')},
            **{f'{nb}_s{k}': s07_nb for nb in ('R09a', 'R09b') for k in (1, 2, 3, 4)},
            **{f'{nb}_s{k}': s07_nb for nb in ('R10', 'R11') for k in (1, 2, 3)},
            **{f'{nb}_s{k}': a01_nb for nb in ('A01a', 'A01b', 'A01c') for k in (1, 2, 3)},
            **{f'{nb}_s{k}': a02_nb for nb in ('A02a', 'A02b', 'A02c') for k in (1, 2, 3, 4)},
            **{nb: a03_nb for nb in ('A03a', 'A03b', 'A03c')},
            'R12a_s1': s08_nb, 'R12a_s2': s08_nb, 'R12b': s08_nb,
            **{nb: xfer_nb for nb in ('R04a', 'R04b', 'R04c', 'R04d', 'R05a', 'R05b', 'R05c', 'R06a', 'R06b', 'R06c', 'R06d')}}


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
    if not mans and shard_of(nb_id):
        mans = [os.path.join(REV, 'jobs', f'{shard_of(nb_id)[0]}.jsonl')]
    if not mans:
        print(f'no manifest found for {nb_id}')
        return 2
    problems, info = generic(nb_id, raw, mans)
    if nb_id in SPECIFIC or nb_id.startswith(('C_', 'R14')):
        p2, i2 = (SPECIFIC[nb_id] if nb_id in SPECIFIC else contrast_nb)(raw)
        problems += p2
        info.update(i2)
    print(json.dumps(info, indent=2, default=str))
    for p in problems:
        print('PROBLEM:', p)
    print(f'VALIDATION {nb_id}: ' + ('PASS' if not problems else f'ISSUES ({len(problems)})'))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
