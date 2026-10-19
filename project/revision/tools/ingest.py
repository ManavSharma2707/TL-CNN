"""Ingest a finished notebook's output into results/raw/<Rxx>/ (S09 step 1).

usage: python tools/ingest.py <Rxx> <downloaded_dir_or_zip>

Accepts the Kaggle output folder (containing `out/`, `env.json`, `run_log.txt`, `summary/`,
...) or the `results_bundle.zip` (older notebooks: `summary.zip`). Copies everything except large artefacts (bank/, ckpt/, *.pt,
*.npz > 5 MB -- those stay out of git), verifies every done.json (valid JSON, job id equals
folder name, listed outputs exist), records revcore_sha consistency in
`ingest_report.json`, and merges same-named per-job CSVs into results/merged/<Rxx>_<name>.csv.
"""
import json
import os
import shutil
import sys
import tempfile
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
RES = os.environ.get('REVCORE_RESULTS', os.path.join(REV, 'results'))
BIG = 5 * 1024 * 1024
SKIP_DIRS = {'bank', 'ckpt', 'cache', 'third_party', 'revcore_src', '__pycache__'}   # caches stay on Kaggle (job dirs hold their metadata)


def find_root(path):
    """Directory that contains `out/` (searched up to 3 levels deep)."""
    for root, dirs, _files in os.walk(path):
        if root[len(path):].count(os.sep) > 3:
            dirs[:] = []
            continue
        if 'out' in dirs and os.path.isdir(os.path.join(root, 'out')):
            return root
    return None


def keep(rel, size):
    parts = rel.replace('\\', '/').split('/')
    if any(p in SKIP_DIRS for p in parts):
        return False
    if rel.endswith('.log'):                     # Kaggle's raw kernel log names the attached datasets and their owners (single-voice rule)
        return False
    if rel.endswith('.pt') or (rel.endswith('.npz') and size > BIG):
        return False
    return True


def ingest(nb_id, src):
    tmp = None
    if zipfile.is_zipfile(src):
        tmp = tempfile.mkdtemp(prefix='ingest_')
        zipfile.ZipFile(src).extractall(tmp)
        src = tmp
    root = find_root(src)
    if root is None:
        raise SystemExit(f'no out/ directory found under {src}')
    dest = os.path.join(RES, 'raw', nb_id)
    os.makedirs(dest, exist_ok=True)
    copied, skipped = 0, []
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            full = os.path.join(r, f)
            rel = os.path.relpath(full, root)
            if not keep(rel, os.path.getsize(full)):
                skipped.append(rel)
                continue
            if rel.startswith(('summary.zip', 'results_bundle.zip')):
                continue
            to = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(to), exist_ok=True)
            shutil.copyfile(full, to)
            copied += 1

    report = {'notebook': nb_id, 'source': os.path.basename(os.path.abspath(src)),
              'files_copied': copied, 'files_left_out': len(skipped), 'jobs': {}, 'problems': []}
    shas = set()
    out_dir = os.path.join(dest, 'out')
    for jid in sorted(os.listdir(out_dir)):
        jd = os.path.join(out_dir, jid)
        dj = os.path.join(jd, 'done.json')
        if not os.path.exists(dj):
            report['jobs'][jid] = 'no done.json' + (' (error.txt present)' if os.path.exists(os.path.join(jd, 'error.txt')) else '')
            report['problems'].append(f'{jid}: not finished')
            continue
        try:
            d = json.load(open(dj))
        except ValueError as e:
            report['problems'].append(f'{jid}: unreadable done.json ({e})')
            continue
        if d.get('job_id') != jid:
            report['problems'].append(f'{jid}: done.json job_id mismatch {d.get("job_id")!r}')
        for o in d.get('outputs', []):
            if not os.path.exists(os.path.join(jd, o)) and not o.startswith('..'):
                report['problems'].append(f'{jid}: listed output {o} missing')
        shas.add(d.get('revcore_sha'))
        report['jobs'][jid] = 'done'
    report['revcore_shas'] = sorted(s for s in shas if s)
    if len(shas) > 1:
        report['problems'].append(f'mixed revcore_sha values: {sorted(map(str, shas))}')

    # merged tables
    merged_dir = os.path.join(RES, 'merged')
    os.makedirs(merged_dir, exist_ok=True)
    frames = {}
    for jid in sorted(os.listdir(out_dir)):
        jd = os.path.join(out_dir, jid)
        if not os.path.exists(os.path.join(jd, 'done.json')):
            continue
        for f in os.listdir(jd):
            if f.endswith('.csv'):
                frames.setdefault(f, []).append(pd.read_csv(os.path.join(jd, f)))
    report['merged'] = []
    for name, fs in sorted(frames.items()):
        target = os.path.join(merged_dir, f'{nb_id}_{name}')
        pd.concat(fs, ignore_index=True).to_csv(target, index=False)
        report['merged'].append(os.path.relpath(target, RES).replace(os.sep, '/'))
    with open(os.path.join(dest, 'ingest_report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"ingested {nb_id}: {copied} files copied, {len(skipped)} large/ckpt files left out, "
          f"{sum(v == 'done' for v in report['jobs'].values())}/{len(report['jobs'])} jobs done")
    for p in report['problems']:
        print('  PROBLEM:', p)
    return report


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    rep = ingest(sys.argv[1], sys.argv[2])
    sys.exit(1 if rep['problems'] else 0)
