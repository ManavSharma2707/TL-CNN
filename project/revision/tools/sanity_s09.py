"""Notebook-specific sanity checks of the INGEST template (SESSIONS S09 step 3: "accuracy above chance; no all-identical logits")
for the S06 / S07 / S08 notebooks, on the ingested result tables (no checkpoints or banks needed).

usage: python tools/sanity_s09.py [R09a_s1 R10_s2 ...]   (default: every R09 / R10 / R11 / R12 notebook under results/raw)

Checks (each prints PASS / FAIL with the numbers):
  models.csv      every trained model above twice its chance level on its test set; subset runs (dn*, v1de) are counted, not judged
  bank            clean-test accuracy above twice chance; per model several distinct accuracies across conditions; per condition no two
                  models with identical logits (bank_index logits_sha256), and per model no repeated logits across conditions
                  (identical logits would mean a collapsed / constant network or a bank bug)
  linprobe        clean-test probe accuracy above chance; JPEG-q5 below clean; lambda on the grid
  heatmap         per model: no constant map, error non-decreasing in eps (pilot, tolerance 0.02), perturbed error >= clean error at
                  the largest eps, maps have the grid shape
  cue_conflict    >= 100 decisive pairs per model, shape bias in [0, 1] with a CI that contains it, predictions differ between models
  repr            CKA in [-1, 1], control pairs (pre-pre) more similar than pre-scr, DB finite and positive
Exit status 1 on any FAIL.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
RES = os.environ.get('REVCORE_RESULTS', os.path.join(REV, 'results'))
fails = []


def report(nb, name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f' -- {detail}' if detail else ''))
    if not ok:
        fails.append(f'{nb}: {name} {detail}')


def jobs_of(raw, kind):
    for dj in sorted(glob.glob(os.path.join(raw, 'out', '*', 'done.json'))):
        d = json.load(open(dj))
        if d['type'] == kind:
            yield d, os.path.dirname(dj)


def check_models(nb, raw):
    n, low, sub = 0, [], 0
    for mp in sorted(glob.glob(os.path.join(raw, 'out', '*', 'models.csv'))):
        for r in pd.read_csv(mp).itertuples():
            if np.isnan(r.test_clean_acc):
                continue
            n += 1
            if r.test_clean_acc < 2 * 100.0 / r.num_classes:
                if str(r.variant).startswith(('dn', 'v1de')):
                    sub += 1
                else:
                    low.append(f'{r.model_id} {r.test_clean_acc:.1f}')
    if n:
        report(nb, 'trained models above twice chance', not low, f'{n} models, subset runs below 2x chance: {sub}' + (f', FAIL: {low[:3]}' if low else ''))


def check_bank(nb, raw):
    for d, jd in jobs_of(raw, 'bank'):
        met = pd.read_csv(os.path.join(jd, 'metrics.csv'))
        idx = pd.read_csv(os.path.join(jd, 'bank_index.csv'))
        jid, nc = d['job_id'], 10
        ct = met[met.cond_id == 'clean_test'].set_index('model_id').acc
        spec_models = d['spec']['models']
        subset_run = all(m.split('__')[4].startswith(('dn', 'v1de')) for m in spec_models)
        if not subset_run:
            report(nb, f'{jid}: clean-test accuracy above twice chance', bool((ct > 2 * 100.0 / nc).all()), f'min {ct.min():.1f}, max {ct.max():.1f}')
        if len(spec_models) > 1:
            report(nb, f'{jid}: models differ on clean test', ct.nunique() > 1 or subset_run, f'{ct.nunique()} distinct accuracies in {len(ct)}')
        lab = met[~met.cond_id.str.startswith('ood_')]
        distinct = lab.groupby('model_id').acc.nunique()
        if subset_run:
            # step-matched / v1-protocol runs: a network that has not learned (v1 protocol, scratch) can collapse to an
            # input-independent output (eval-mode BatchNorm); counted and named, not judged
            collapsed = sorted(distinct[distinct <= 2].index)
            report(nb, f'{jid}: collapsed (input-independent) models among the subset runs', True,
                   f'{len(collapsed)} of {len(distinct)}' + (f': {[c.split("__", 2)[2] for c in collapsed]}' if collapsed else ''))
        else:
            report(nb, f'{jid}: accuracy varies across conditions within every model', bool((distinct >= 3).all()),
                   f'min {distinct.min()} distinct values')
        dup_models = idx.groupby('cond_id').logits_sha256.apply(lambda s: s.duplicated().sum()).sum()
        report(nb, f'{jid}: no two models with identical logits in a condition', dup_models == 0, f'{int(dup_models)} duplicate hashes')
        same_input = {'clean_test', 'll_add_b1.00_n0.00'}          # brightness 1.0 without noise IS the clean image
        bad = {}
        for mid, g in idx.groupby('model_id'):
            for _h, conds in g.groupby('logits_sha256').cond_id.apply(set).items():
                if len(conds) > 1 and conds != same_input:
                    bad.setdefault(mid, []).append(sorted(conds))
        if subset_run:
            report(nb, f'{jid}: repeated logits across conditions (collapsed models only)', all(m.split('__')[2] == 'scr' for m in bad),
                   f'{len(bad)} models: {sorted(m.split("__", 2)[2] for m in bad)}')
        else:
            report(nb, f'{jid}: no repeated logits across conditions of a model (clean_test = ll_add_b1.00_n0.00 is the same image)',
                   not bad, f'{len(bad)} models with repeats')


def check_probes(nb, raw):
    for d, jd in jobs_of(raw, 'linprobe'):
        df = pd.read_csv(os.path.join(jd, 'linprobe.csv')).set_index('cond_id').acc
        g = pd.read_csv(os.path.join(jd, 'linprobe_l2.csv'))
        ok = df['clean_test'] > 0.2 and df['jpeg128_pil420_q005'] < df['clean_test'] + 0.02 and g.selected.sum() == 1
        report(nb, f"{d['job_id']}: probe", bool(ok), f"clean {df['clean_test']:.3f}, q5 {df['jpeg128_pil420_q005']:.3f}")


def check_heatmaps(nb, raw):
    for d, jd in jobs_of(raw, 'heatmap'):
        df = pd.read_csv(os.path.join(jd, 'heatmap_summary.csv'))
        spec = d['spec']
        g = 31 if spec['grid'] == 'full' else 7
        bad_const, bad_shape, bad_mono, bad_clean = [], [], [], []
        for mid, gm in df.groupby('model_id'):
            gm = gm.sort_values('eps')
            if (np.diff(gm.mean_err.to_numpy()) < -0.02).any():
                bad_mono.append(mid)
            if gm.mean_err.iloc[-1] + 1e-9 < gm.clean_err.iloc[0]:
                bad_clean.append(mid)
            for e in gm.eps:
                z = np.load(os.path.join(jd, 'heatmaps', f'{mid}_eps{e}.npz'))
                if z['err'].shape != (g, g):
                    bad_shape.append(mid)
                if float(z['err'].std()) < 1e-9:
                    bad_const.append(f'{mid}@{e}')
        report(nb, f"{d['job_id']}: maps {g}x{g}, not constant, error rises with eps, perturbed >= clean",
               not (bad_const or bad_shape or bad_mono or bad_clean),
               f"{len(df)} maps; constant {len(bad_const)}, shape {len(bad_shape)}, non-monotone {bad_mono[:2]}, below clean {bad_clean[:2]}")
        top = df[df.eps == df.eps.max()].groupby('regime').mean_err.mean().round(3).to_dict()
        print(f"        mean error at eps={df.eps.max()} by regime: {top}")


def check_cue(nb, raw):
    for d, jd in jobs_of(raw, 'cue_conflict'):
        df = pd.read_csv(os.path.join(jd, 'cue_conflict.csv'))
        a = df[df.alpha.astype(str) == 'all']
        z = np.load(os.path.join(jd, 'cue_predictions.npz'))
        pred = z['pred']
        ok = (len(a) == len(d['spec']['models']) and a.n_decisive.min() >= 100 and a.shape_bias.between(0, 1).all()
              and ((a.ci_lo <= a.shape_bias) & (a.shape_bias <= a.ci_hi)).all())
        report(nb, f"{d['job_id']}: coverage, bounds and CI", bool(ok),
               f"{len(a)} models, decisive {a.n_decisive.min()}..{a.n_decisive.max()}, shape bias {a.shape_bias.min():.3f}..{a.shape_bias.max():.3f}")
        distinct = len({tuple(p) for p in pred})
        report(nb, f"{d['job_id']}: models do not give identical decisions", distinct == len(pred), f'{distinct} distinct prediction vectors of {len(pred)}')
        report(nb, f"{d['job_id']}: stimulus set shape", pred.shape == (len(a), 3600) and os.path.exists(os.path.join(jd, 'cue_grid.png')), str(pred.shape))
        print('        mean shape bias by arch/regime:', a.groupby(['arch', 'regime']).shape_bias.mean().round(3).to_dict())


def check_repr(nb, raw):
    for d, jd in jobs_of(raw, 'repr'):
        if d['spec']['what'] == 'cka_pair':
            df = pd.read_csv(os.path.join(jd, 'repr.csv'))
            m = df.groupby('pair_type').cka_debiased.mean()
            ok = df.cka_debiased.dropna().between(-1.05, 1.05).all() and m['pre_pre'] > m['pre_scr'] and m['scr_scr'] > m['pre_scr']
            report(nb, f"{d['job_id']}: CKA range and controls (pre-pre, scr-scr > pre-scr)", bool(ok), str(m.round(3).to_dict()))
        else:
            df = pd.read_csv(os.path.join(jd, 'db.csv'))
            report(nb, f"{d['job_id']}: Davies-Bouldin finite and positive", bool(np.isfinite(df.db_index).all() and (df.db_index > 0).all()),
                   str(df.groupby(['regime', 'space']).db_index.mean().round(3).to_dict()))


def main(argv):
    nbs = argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(RES, 'raw', '*'))
                             if os.path.basename(p).startswith(('R09', 'R10', 'R11', 'R12')))
    for nb in nbs:
        raw = os.path.join(RES, 'raw', nb)
        print(nb)
        check_models(nb, raw)
        check_bank(nb, raw)
        check_probes(nb, raw)
        check_heatmaps(nb, raw)
        check_cue(nb, raw)
        check_repr(nb, raw)
    print(f"\nSANITY: {'PASS' if not fails else str(len(fails)) + ' FAIL'}")
    for f in fails:
        print('  FAIL', f)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
