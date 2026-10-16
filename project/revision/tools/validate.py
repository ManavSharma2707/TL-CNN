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
NAN_OK = {'best_val_acc', 'max_abs_weight_diff_vs_repeat0', 'seed', 'best_epoch'}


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


SPECIFIC = {'R00': r00}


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
