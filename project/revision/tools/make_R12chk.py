"""Generate the Kaggle CHECK notebook of S08 (rev_R12chk.ipynb): the real R12 job handlers on the real inputs and hardware, at a
reduced size, before R12a / R12b are started.

usage: python tools/make_R12chk.py

It runs, as production code with only the model lists shortened where noted:
  heatmap  `pilot` grid (7 x 7 frequencies, 200 images, eps 1-16), 6 models, for each of the three architectures -> measured
           forward rate and the projected time of the `full` job (39.2 x the pilot: 961/49 points, 1000/200 images, 2/5 of the eps)
  cue_conflict  all 3,600 stimuli stylised with the released AdaIN weights and 6 models scored (the seed-42 pre / scr pair of each
           architecture) -> stimulus count, decisive pairs, shape bias, and the grid PNG
  repr cka_pair  4 models (2 seeds x pre / scr) per architecture, 2,000 images -> time per model, projected 10-model job
  repr db  4 models of ShuffleNetV2 and of MobileNetV3, 5,000 images -> time per model of the embedding + t-SNE step
and checks the outputs. It also proves that the preflight finds the AdaIN weights, the STL-10 style pool and the X1 checkpoints in the
attached datasets. Writes out/R12chk/check.csv and RESULT.txt. The notebook embeds the same revcore as R12a / R12b.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REV)

import build_notebook  # noqa: E402
import make_S08  # noqa: E402
from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, EXT5  # noqa: E402

CHECK_CELL = r'''
run_error = None                       # the cells after this one expect the variable of the runner cell it replaces
import time, traceback
import numpy as np
import pandas as pd
import torch
from revcore import jobtypes, runner

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert dev.type == 'cuda', 'the check must run on a GPU'
print('device:', torch.cuda.get_device_name(0), '| cpus:', os.cpu_count(), flush=True)
config.ensure_dirs()
OUT = os.path.join(config.out_dir(), 'R12chk')
os.makedirs(OUT, exist_ok=True)
SHA = env.revcore_sha()
FULL_OVER_PILOT = (31 * 31 / 49) * (1000 / 200) * (2 / 5)       # forwards of a `full` heat-map job / of a `pilot` one
rows, results, problems = [], {}, []


def need(cond, msg):
    if not cond:
        problems.append(msg)
        print('CHECK PROBLEM:', msg, flush=True)


def run(spec):
    jdir = os.path.join(config.out_dir(), spec['job_id'])
    os.makedirs(jdir, exist_ok=True)
    ctx = runner.Ctx(SHA, time.time() + 3600 * 0.9, dev, jdir, config.ckpt_dir(), print)
    t0 = time.time()
    row = {'job_id': spec['job_id'], 'type': spec['type'], 'arch': spec.get('arch', ''), 'what': spec.get('what', spec.get('grid', '')),
           'models': len(spec['models']), 'error': ''}
    try:
        summary, _outs = jobtypes.HANDLERS[spec['type']](spec, ctx)
        row['wall_s'] = round(time.time() - t0, 1)
        row['summary'] = json.dumps(summary, default=str)[:300]
        results[spec['job_id']] = (spec, summary, jdir)
    except Exception:
        tb = traceback.format_exc()
        print(f'CHECK FAILED {spec["job_id"]}\n{tb}', flush=True)
        row['wall_s'] = round(time.time() - t0, 1)
        row['error'] = tb.strip().splitlines()[-1]
        need(False, f"{spec['job_id']}: {row['error']}")
    rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'check.csv'), index=False)
    print('  ->', {k: v for k, v in row.items() if k != 'summary'}, flush=True)
    torch.cuda.empty_cache()


for j in JOBS:
    run(dict(j))

# ---- checks and projections
proj = {}
for jid, (spec, summary, jdir) in results.items():
    wall = [r['wall_s'] for r in rows if r['job_id'] == jid][0]
    if spec['type'] == 'heatmap':
        df = pd.read_csv(os.path.join(jdir, 'heatmap_summary.csv'))
        cols = ['mean_err', 'low_band_err', 'mid_band_err', 'high_band_err', 'clean_err']
        need(len(df) == len(spec['models']) * 5 and np.isfinite(df[cols].to_numpy(float)).all(), f'{jid}: heat-map summary rows / values')
        need(df[cols].to_numpy(float).min() >= 0 and df[cols].to_numpy(float).max() <= 1, f'{jid}: errors outside [0, 1]')
        z = np.load(os.path.join(jdir, 'heatmaps', f'{df.model_id[0]}_eps{df.eps[0]}.npz'))
        need(z['err'].shape == (7, 7), f'{jid}: map shape {z["err"].shape}')
        eff = df.groupby('eps').apply(lambda g: float((g.mean_err - g.clean_err).mean())).round(4).to_dict()
        print(f'  perturbation effect (mean error minus clean error) by eps, {spec["arch"]}: {eff}', flush=True)
        proj[spec['arch']] = round(wall * FULL_OVER_PILOT / 3600, 2)
        print(f'  projected full heat-map job for {spec["arch"]}: {proj[spec["arch"]]} h', flush=True)
    elif spec['type'] == 'cue_conflict':
        df = pd.read_csv(os.path.join(jdir, 'cue_conflict.csv'))
        a = df[df.alpha.astype(str) == 'all']
        need(len(df) == 3 * len(spec['models']) and a.shape_bias.between(0, 1).all(), f'{jid}: cue-conflict rows / shape bias')
        need((a.n_decisive >= 100).all(), f'{jid}: fewer than 100 decisive pairs for {a[a.n_decisive < 100].model_id.tolist()}')
        need((a.clean_content_acc > 0.4).all(), f'{jid}: clean content accuracy {a.clean_content_acc.round(2).tolist()}')
        need(os.path.exists(os.path.join(jdir, 'cue_grid.png')) and os.path.exists(os.path.join(config.work_dir(), 'cue_cache', 'cue_set.npz')),
             f'{jid}: stimulus files')
        z = np.load(os.path.join(config.work_dir(), 'cue_cache', 'cue_set.npz'))
        need(z['images'].shape == (3600, 128, 128, 3) and z['images'].dtype == np.uint8, f'{jid}: stimulus set {z["images"].shape}')
        print(a[['model_id', 'n_pairs', 'n_decisive', 'shape_bias', 'ci_lo', 'ci_hi']].round(3).to_string(index=False), flush=True)
        print(f'  projected full cue-conflict job (30 models): {round(wall * 1.5 / 3600, 2)} h', flush=True)
    elif spec['type'] == 'repr' and spec['what'] == 'cka_pair':
        df = pd.read_csv(os.path.join(jdir, 'repr.csv'))
        need(df.groupby(['model_a', 'model_b']).ngroups == 4, f'{jid}: pair count')
        need(df.cka_debiased.dropna().between(-1.05, 1.05).all() and df.cka_debiased.notna().mean() > 0.5, f'{jid}: CKA values')
        print(f"  mean CKA by pair type {spec['arch']}: {df.groupby('pair_type').cka_debiased.mean().round(3).to_dict()}", flush=True)
        proj['cka_' + spec['arch']] = round(wall / len(spec['models']) * 10 / 3600, 2)
        print(f"  projected 10-model cka_pair job for {spec['arch']}: {proj['cka_' + spec['arch']]} h", flush=True)
    elif spec['type'] == 'repr':
        df = pd.read_csv(os.path.join(jdir, 'db.csv'))
        need(len(df) == 2 * len(spec['models']) and np.isfinite(df.db_index).all() and (df.db_index > 0).all(), f'{jid}: Davies-Bouldin values')
        print(f"  DB {spec['arch']}: {df.groupby(['regime', 'space']).db_index.mean().round(3).to_dict()}", flush=True)
        proj['db_' + spec['arch']] = round(wall / len(spec['models']) * 10 / 3600, 2)
        print(f"  projected 10-model db job for {spec['arch']}: {proj['db_' + spec['arch']]} h", flush=True)

pd.set_option('display.width', 250)
print(pd.DataFrame(rows).drop(columns=['summary'], errors='ignore').to_string(index=False))
print('PROJECTIONS (h):', proj)
print('CHECK RESULT:', 'FAILED (%d problems)' % len(problems) if problems else 'ALL CHECKS PASSED')
open(os.path.join(OUT, 'RESULT.txt'), 'w').write(('FAILED ' + str(len(problems)) if problems else 'PASSED') + chr(10))
pd.DataFrame([{'key': k, 'hours': v} for k, v in proj.items()]).to_csv(os.path.join(OUT, 'projections.csv'), index=False)
result = None
'''


def check_manifest():
    nb = 'R12chk'
    out = []
    for a in make_S08.ARCHS:
        g = make_S08.heatmap_job(nb, a, 'pilot')
        out.append(g)
    six = [i for a in make_S08.ARCHS for i in make_S08.model_ids(a, [42])]
    out.append({'job_id': f'{nb}__cue_conflict', 'type': 'cue_conflict', 'models': six})
    for a in make_S08.ARCHS:
        out.append({'job_id': f'{nb}__repr__{ARCH_SHORT[a]}__cka_pair', 'type': 'repr', 'arch': a,
                    'models': make_S08.model_ids(a, EXT5[:2]), 'what': 'cka_pair'})
    for a in ('shufflenetv2', 'mobilenetv3'):
        out.append({'job_id': f'{nb}__repr__{ARCH_SHORT[a]}__db', 'type': 'repr', 'arch': a,
                    'models': make_S08.model_ids(a, EXT5[:2]), 'what': 'db'})
    return out


def main():
    jl = check_manifest()
    path = os.path.join(REV, 'jobs', 'R12chk.jsonl')
    with open(path, 'w', newline='\n') as f:
        f.write(jobs.dump_manifest(jl))
    nb_path, sha = build_notebook.build(path)
    nb = json.load(open(nb_path, encoding='utf-8'))
    hit = [i for i, c in enumerate(nb['cells']) if ''.join(c['source']).startswith('run_error = None')]
    assert len(hit) == 1, hit
    nb['cells'][hit[0]]['source'] = CHECK_CELL.strip('\n').splitlines(keepends=True)
    with open(nb_path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(f'wrote {path} ({len(jl)} jobs) and {nb_path}\nembedded revcore_sha {sha}')


if __name__ == '__main__':
    main()
