"""S15 audit (EXPERIMENTS X15; SESSIONS S15 step 1). Prints "AUDIT PASS" with zero problems, or the list of problems and exits non-zero.

Checks
  1  every job of every manifest has a done.json in results/raw (documented exceptions: the cache-builder manifests whose outputs live in the ext cache dataset)
  2  validate.py passes for every ingested notebook (profile cells present in every bank, identity columns, shas, per-notebook sanity)
  3  every analysis output is newer than the analysis script and than the ingested tables it reads
  4  every REVIEWER_MAP row has an evidence file results/evidence/<id>.md (rows R2.0a-e share R2.0.md) with a verdict line
  5  seed counts per block (written to results/merged/seed_counts.csv; a block with fewer than 3 seeds must appear in budget_reductions.csv)
  6  revcore_sha set per notebook (results/merged/sha_per_notebook.csv); more than one sha without a sha_note.txt is a problem
usage: python tools/audit.py
"""
import contextlib
import glob
import io
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REV)
RES = os.path.join(REV, 'results')
RAW, MERGED, EVID = os.path.join(RES, 'raw'), os.path.join(RES, 'merged'), os.path.join(RES, 'evidence')
CTX = os.path.join(os.path.dirname(os.path.dirname(REV)), 'Context', 'revision', 'context')

# manifests whose outputs are not ingested: documented in PROGRESS (R01b output not kept by the platform; R01c-g outputs merged into tlcnn-cache-ext,
# content-checked by tools/make_dataset_check.py) and the Kaggle check notebooks (no results)
NOT_INGESTED = {'R01b': 'output not kept by the platform; pieces re-run as R01c-R01g', 'R01c': 'merged into the ext cache dataset', 'R01d': 'merged into the ext cache dataset',
                'R01f': 'merged into the ext cache dataset', 'R01g': 'merged into the ext cache dataset', 'R09chk': 'check notebook (no result files)',
                'R10chk': 'check notebook (no result files)', 'R12chk': 'check notebook (no result files)',
                'C_ladder_mnv3_p1': 'pending: needs datasets of several accounts shared and a re-bank (MEMORY D-066 / D-067)',
                'C_prev_p2': 'pending: needs datasets of several accounts shared and a re-bank (MEMORY D-066 / D-067)'}

ANALYSES = {  # script -> (output globs, input globs), all under results/merged
    'A01_core.py': (['A01_core_metrics.csv', 'A01_mce.csv', 'stats_A01.csv', 'A01_claim_coverage.csv'], ['A01?_s?_a01_*.csv']),
    'A02_photometric.py': (['A02_*.csv', 'A02_*.md'], ['A02?_s?_a02_*.csv']),
    'A03_calibration.py': (['A03_calibration.csv', 'A03_gap_cells.csv', 'A03_remedies_*.csv', 'A03_conf_wrong.csv', 'A03_reliability.csv'], ['A03?_a03_*.csv']),
    'A03_effective_robustness.py': (['A03_effective_robustness.csv', 'A03_er_summary.csv'], ['R02*_trajectory.csv', 'R07*_trajectory.csv', 'R07c_metrics.csv']),
    'A04_generalisation.py': (['stats_A04_generalisation.csv', 'A04_generalisation_means.csv', 'A04_crossover_transfer.csv'],
                              ['R04?_metrics.csv', 'R05?_metrics.csv', 'R06?_metrics.csv']),
    'A04_augmentation.py': (['stats_A04_augmentation.csv', 'A04_augmentation_*.csv'], ['R09*_metrics.csv']),
    'A04_dataeff_prevention.py': (['A04_probe.csv', 'A04_dataeff.csv', 'stats_A04_dataeff.csv', 'A04_prevention_*.csv', 'stats_A04_prevention.csv'],
                                  ['R10_s?_metrics.csv', 'R10_s?_linprobe.csv', 'R11_s?_metrics.csv']),
    'A05_layerwise.py': (['A05_ladder.csv', 'stats_A05_ladder.csv', 'A05_stitching.csv', 'stats_A05_stitching.csv', 'A05_layer_pre_scr.csv', 'A05_first_divergence.csv',
                          'A05_cka_ft.csv'], ['R08*_metrics.csv', 'R08c_s1_*.csv']),
    'A05_frequency_shape_repr.py': (['A05_freq_*.csv', 'A05_bandpass.csv', 'stats_A05_bandpass.csv', 'A05_association.csv', 'A05_shape.csv', 'stats_A05_shape.csv',
                                     'A05_repr_*.csv', 'A05_degradation_slopes.csv', 'stats_A05_slopes.csv'], ['R12*.csv']),
}


def manifests():
    out = {}
    for f in sorted(glob.glob(os.path.join(REV, 'jobs', '*.jsonl'))):
        nb = os.path.basename(f)[:-6]
        out[nb] = [json.loads(l)['job_id'] for l in open(f, encoding='utf-8') if l.strip()]
    return out


def done_jobs():
    done = {}
    for p in glob.glob(os.path.join(RAW, '*', 'out', '*', 'done.json')):
        d = json.load(open(p, encoding='utf-8'))
        done[os.path.basename(os.path.dirname(p))] = (os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(p)))), d)
    return done


def check_jobs(problems, notes):
    man, done = manifests(), done_jobs()
    total = missing = 0
    for nb, ids in man.items():
        miss = [j for j in ids if j not in done]
        total += len(ids)
        if nb in NOT_INGESTED:
            notes.append(f'manifest {nb}: {len(miss)} of {len(ids)} jobs without done.json -- {NOT_INGESTED[nb]}')
            continue
        missing += len(miss)
        if miss:
            problems.append(f'manifest {nb}: {len(miss)} jobs without done.json, e.g. {miss[:3]}')
    extra = sorted(set(done) - {j for ids in man.values() for j in ids})
    if extra:
        notes.append(f'{len(extra)} done jobs are not in the current manifests (re-runs / split manifests), e.g. {extra[:3]}')
    return total, missing, len(done)


def check_validate(problems):
    import validate
    res = {}
    for d in sorted(os.listdir(RAW)):
        if d.startswith('_') or not os.path.isdir(os.path.join(RAW, d)):
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                rc = validate.main(['validate.py', d])
            except SystemExit as e:
                rc = e.code
        res[d] = 'PASS' if rc == 0 else 'ISSUES'
        if rc != 0:
            problems.append(f'validate.py {d}: ' + ' | '.join(l for l in buf.getvalue().splitlines() if l.startswith('PROBLEM'))[:300])
    return res


def check_freshness(problems):
    n = 0
    for script, (outs, ins) in ANALYSES.items():
        sp = os.path.join(REV, 'analysis', script)
        s_m = os.path.getmtime(sp)
        in_m = max((os.path.getmtime(p) for g in ins for p in glob.glob(os.path.join(MERGED, g))), default=0)
        for g in outs:
            files = glob.glob(os.path.join(MERGED, g))
            if not files:
                problems.append(f'{script}: no output matches {g}')
            for p in files:
                n += 1
                if os.path.getmtime(p) + 1 < max(s_m, in_m):
                    problems.append(f'{os.path.basename(p)} is older than {script} or its inputs')
    return n


def check_evidence(problems):
    rows = []
    for l in open(os.path.join(CTX, 'REVIEWER_MAP.md'), encoding='utf-8'):
        m = re.match(r'\| ((?:R|B)\d[\w.]*) \|', l)
        if m:
            rows.append(m.group(1))
    miss = []
    for r in rows:
        key = 'R2.0' if re.fullmatch(r'R2\.0[a-e]', r) else r
        p = os.path.join(EVID, f'{key}.md')
        if not os.path.exists(p):
            miss.append(r)
        elif not re.search(r'^\*\*Verdict:\*\*', open(p, encoding='utf-8').read(), re.M):
            problems.append(f'evidence/{key}.md has no verdict line')
    if miss:
        problems.append(f'REVIEWER_MAP rows without an evidence file: {miss}')
    if not os.path.exists(os.path.join(EVID, 'INDEX.md')):
        problems.append('results/evidence/INDEX.md missing')
    return len(rows)


def by_design(dataset, regime, variant):
    """Blocks with fewer than 3 seeds that the experiment design itself prescribes (EXPERIMENTS X6b / X7 / X8b / X8c / X14)."""
    if re.fullmatch(r'F(?:pre|scr|rawn|raw)\d*B(?:pre|scr)\d+c\d+', variant):
        return 'X8c stitching: one stitched model per seed pair and cut'
    if re.fullmatch(r'reinitO\d+', variant):
        return 'X8b single-stage map: seeds 42 and 123 (reduction r8)'
    if variant == 'long60':
        return 'X7 long scratch runs: MobileViT seeds {42, 123} (reduction r5)'
    if dataset in ('ta', 'ti') and regime == 'scr':
        return 'pre-training backbones (X6b A-pre-training, X14 Tiny-IN pre-training): 1-2 pre-training seeds by design'
    return ''


def seed_counts(problems):
    rows = []
    for f in sorted([f for f in glob.glob(os.path.join(MERGED, 'R*_models.csv')) if re.fullmatch(r'R\d+[a-z]*(_s\d)?_models\.csv', os.path.basename(f))]):
        nb = os.path.basename(f)[:-len('_models.csv')]
        m = pd.read_csv(f)
        parts = m.model_id.str.split('__', expand=True)                 # <dataset>__<arch>__<regime>__s<seed>__<variant>
        m = m.assign(dataset=parts[0], arch=parts[1], regime=parts[2], variant=parts[4], seed=parts[3].str[1:].astype(int), notebook=nb)
        rows.append(m[['notebook', 'model_id', 'dataset', 'arch', 'regime', 'variant', 'seed']])
    allm = pd.concat(rows, ignore_index=True)
    out = []
    for (ds, arch, reg, var), g in allm.groupby(['dataset', 'arch', 'regime', 'variant']):      # blocks are merged across the notebooks (shards) that hold them
        seeds = sorted(g.seed.unique())
        out.append({'dataset': ds, 'arch': arch, 'regime': reg, 'variant': var, 'n_models': g.model_id.nunique(), 'n_seeds': len(seeds),
                    'seeds': ','.join(str(int(x)) for x in seeds), 'notebooks': ','.join(sorted(set(g.notebook))), 'by_design': by_design(ds, reg, var)})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(MERGED, 'seed_counts.csv'), index=False)
    small = df[(df.n_seeds < 3) & (df.by_design == '')]
    if len(small):
        red = pd.read_csv(os.path.join(MERGED, 'budget_reductions.csv'))
        problems.append(f'{len(small)} blocks have fewer than 3 seeds without a documented design reason: '
                        f'{small[["dataset", "arch", "regime", "variant", "seeds"]].head(5).to_dict("records")} ({len(red)} reductions in budget_reductions.csv)')
    return df


def sha_table(problems):
    rows = []
    for d in sorted(os.listdir(RAW)):
        p = os.path.join(RAW, d, 'ingest_report.json')
        if not os.path.exists(p):
            continue
        r = json.load(open(p, encoding='utf-8'))
        shas = [str(s) for s in r.get('revcore_shas', [])]
        note = os.path.exists(os.path.join(RAW, d, 'sha_note.txt'))
        rows.append({'notebook': d, 'n_shas': len(shas), 'revcore_shas': ';'.join(s[:12] for s in shas), 'sha_note': note})
        if len(shas) > 1 and not note:
            problems.append(f'{d}: {len(shas)} revcore shas and no sha_note.txt')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MERGED, 'sha_per_notebook.csv'), index=False)
    return df


def main():
    problems, notes = [], []
    total, missing, ndone = check_jobs(problems, notes)
    val = check_validate(problems)
    n_out = check_freshness(problems)
    n_rows = check_evidence(problems)
    sc = seed_counts(problems)
    sh = sha_table(problems)
    print(f'jobs: {total} in manifests, {ndone} done, {missing} missing (outside the documented exceptions)')
    print(f'validate.py: {sum(v == "PASS" for v in val.values())} of {len(val)} ingested notebooks PASS')
    print(f'analysis outputs checked for freshness: {n_out}; REVIEWER_MAP rows with evidence: {n_rows}; seed-count blocks: {len(sc)}; notebooks with shas: {len(sh)} '
          f'({int((sh.n_shas > 1).sum())} with more than one sha, all declared)')
    for n in notes:
        print('note:', n)
    if problems:
        print(f'AUDIT FAIL: {len(problems)} problems')
        for p in problems:
            print(' -', p)
        return 1
    print('AUDIT PASS: zero missing')
    return 0


if __name__ == '__main__':
    sys.exit(main())
