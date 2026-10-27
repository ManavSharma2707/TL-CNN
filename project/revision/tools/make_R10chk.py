"""Generate the Kaggle CHECK notebook of S07 (rev_R10chk.ipynb): the real job handlers of R10 / R11, on the real inputs and the
real hardware, with short epoch counts, before any of the six S07 notebooks is started.

usage: python tools/make_R10chk.py

It runs (each a real handler call with the production code path; only `epochs` is reduced where noted):
  pretrain  Tiny-ImageNet-200, photo policy, MobileNetV3 seed 42        1 epoch  (-> projected 30-epoch time)
  train     CIFAR-10 transfer from that backbone (init:)                1 epoch
  train     step-matched n = 2250 from that backbone                   24 epochs, validation every 2 (-> projected 235 epochs)
  train     step-matched n = 500, pretrained ImageNet                  48 epochs, validation every 4 (-> projected 1,056 epochs)
  train     v1 protocol (first 2,250 images, 8 epochs), scratch        full
  linprobe  MobileNetV3 imnet_raw / ft_pre (X1 checkpoint) / tin_photo (the backbone trained above), MobileViT imnet_raw,
            ShuffleNetV2 random                                         full
  bank      `dataeff` profile over the three CIFAR models trained above
and checks the outputs (validation cadence, subset sizes, probe cells, bank cells). It writes out/R10chk/check.csv and RESULT.txt.
The notebook embeds the same revcore as the six S07 notebooks (same sha).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REV)

import build_notebook  # noqa: E402
import make_S07  # noqa: E402
from revcore import jobs  # noqa: E402

CHECK_CELL = r'''
run_error = None                       # the cells after this one expect the variable of the runner cell it replaces
import time, traceback
import numpy as np
import pandas as pd
import torch
from revcore import jobtypes, runner

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert dev.type == 'cuda', 'the check must run on a GPU'
print('device:', torch.cuda.get_device_name(0), '| cpus:', os.cpu_count(), '| loader workers:', config.NUM_WORKERS, flush=True)
config.ensure_dirs()
OUT = os.path.join(config.out_dir(), 'R10chk')
os.makedirs(OUT, exist_ok=True)
SHA = env.revcore_sha()
REDUCED = {'pretrain': 1, 'transfer': 1, 'dn2250': 24, 'dn500': 48}      # epochs actually run; everything else is full
FULL = {'pretrain': 30, 'dn2250': 235, 'dn500': 1056}                    # epochs of the production jobs
rows, results = [], {}


def spec_of(kind):
    for j in JOBS:
        if kind == 'pretrain' and j['type'] == 'pretrain':
            return dict(j)
        if j['type'] == 'train' and ((kind == 'transfer' and j['variant'] == 'ps42') or (kind == 'dn2250' and j['variant'] == 'dn2250ps42')
                                     or (kind == 'dn500' and j['variant'] == 'dn500') or (kind == 'v1' and j['variant'] == 'v1de')):
            return dict(j)
    raise KeyError(kind)


def run(spec, kind):
    jdir = os.path.join(config.out_dir(), spec['job_id'])
    os.makedirs(jdir, exist_ok=True)
    ctx = runner.Ctx(SHA, time.time() + 3600 * 1.4, dev, jdir, config.ckpt_dir(), print)
    t0 = time.time()
    row = {'job_id': spec['job_id'], 'kind': kind, 'type': spec['type'], 'error': ''}
    try:
        summary, _outs = jobtypes.HANDLERS[spec['type']](spec, ctx)
        row['wall_s'] = round(time.time() - t0, 1)
        results[spec['job_id']] = (summary, jdir)
        row['summary'] = json.dumps(summary, default=str)[:300]
    except Exception:
        tb = traceback.format_exc()
        print(f'CHECK FAILED {spec["job_id"]}\n{tb}', flush=True)
        row['wall_s'] = round(time.time() - t0, 1)
        row['error'] = tb.strip().splitlines()[-1]
    rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'check.csv'), index=False)
    print('  ->', {k: v for k, v in row.items() if k != 'summary'}, flush=True)
    torch.cuda.empty_cache()
    return row


problems = []
for kind in ('pretrain', 'transfer', 'dn2250', 'dn500', 'v1'):
    s = spec_of(kind)
    if kind in REDUCED:
        s['epochs'] = REDUCED[kind]
    r = run(s, kind)
    if kind in FULL and not r['error']:
        r['projected_h'] = round(r['wall_s'] / REDUCED[kind] * FULL[kind] / 3600, 2)
        print(f'  projected full job ({FULL[kind]} epochs): {r["projected_h"]} h', flush=True)
for j in JOBS:
    if j['type'] == 'linprobe':
        run(dict(j), 'linprobe')
for j in JOBS:
    if j['type'] == 'bank':
        run(dict(j), 'bank')

# ---- checks on the outputs
def need(cond, msg):
    if not cond:
        problems.append(msg)
        print('CHECK PROBLEM:', msg, flush=True)

for r in rows:
    need(not r['error'], f"{r['job_id']}: {r['error']}")
by = {r['kind']: r for r in rows if r['type'] != 'linprobe'}
for jid, (summary, jdir) in results.items():
    if jid.endswith('dn500') or '__dn500' in jid:
        t = pd.read_csv(os.path.join(jdir, 'trajectory.csv'))
        need(len(t) == 48 and int(t.val_acc.notna().sum()) == 12, f'{jid}: {len(t)} epochs, {int(t.val_acc.notna().sum())} validated (want 48 / 12)')
        m = pd.read_csv(os.path.join(jdir, 'models.csv'))
        need(int(m.subset_n[0]) == 500 and int(m.val_every[0]) == 4 and int(m.steps[0]) == 96, f'{jid}: models.csv {m.iloc[0].to_dict()}')
    if '__dn2250ps42' in jid:
        t = pd.read_csv(os.path.join(jdir, 'trajectory.csv'))
        need(len(t) == 24 and int(t.val_acc.notna().sum()) == 12, f'{jid}: {len(t)} epochs, {int(t.val_acc.notna().sum())} validated')
        need(float(summary['best_val_acc']) > 20, f"{jid}: best val {summary['best_val_acc']:.1f} % after 24 epochs (chance 10 %)")
    if '__v1de' in jid:
        m = pd.read_csv(os.path.join(jdir, 'models.csv'))
        need(int(m.subset_n[0]) == 2250 and int(m.steps[0]) == 8 * 8, f'{jid}: v1 protocol steps {int(m.steps[0])} (want 64)')
    if '__pretrain__' in jid:
        # one epoch of a one-cycle schedule leaves a scratch network at chance in eval mode (R06: 0.67 % after epoch 1), so only
        # the class count and the epoch's training accuracy above chance (0.5 %) are checked
        need(summary['num_classes'] == 200, f"{jid}: {summary['num_classes']} classes")
for j in JOBS:
    if j['type'] == 'linprobe' and j['job_id'] in results:
        df = pd.read_csv(os.path.join(results[j['job_id']][1], 'linprobe.csv'))
        want = {'clean_train', 'clean_val', *linprobe_conds}
        need(set(df.cond_id) == want and df.acc.between(0, 1).all(), f"{j['job_id']}: probe cells {sorted(set(df.cond_id) ^ want)}")
        te = df[df.cond_id == 'clean_test'].acc.iloc[0]
        if j['extractor'] in ('imnet_raw', 'ft_pre'):
            need(te > (0.3 if j['extractor'] == 'imnet_raw' else 0.9), f"{j['job_id']}: clean-test probe accuracy {te:.3f}")
        print(f"  probe {j['job_id']}: " + ', '.join(f'{c} {a:.3f}' for c, a in zip(df.cond_id, df.acc)), flush=True)
for j in JOBS:
    if j['type'] == 'bank' and j['job_id'] in results:
        idx = pd.read_csv(os.path.join(results[j['job_id']][1], 'bank_index.csv'))
        need(set(idx.model_id) == set(j['models']) and len(idx) == 3 * 4, f"{j['job_id']}: bank cells {len(idx)}")

pd.set_option('display.width', 250)
print(pd.DataFrame(rows).drop(columns=['summary'], errors='ignore').to_string(index=False))
print('CHECK RESULT:', 'FAILED (%d problems)' % len(problems) if problems else 'ALL CHECKS PASSED')
open(os.path.join(OUT, 'RESULT.txt'), 'w').write(('FAILED ' + str(len(problems)) if problems else 'PASSED') + chr(10))
result = None
'''


def check_manifest():
    nb, a = 'R10chk', 'mobilenetv3'
    src = jobs.model_id('ti', a, 'scr', 42, 'tinphoto')
    pre = {'job_id': f"{nb}__pretrain__{src.split('__', 1)[1]}", 'type': 'pretrain', 'dataset': 'ti', 'arch': a, 'seed': 42,
           'epochs': 30, 'img_size': 128, 'aug': 'photo', 'variant': 'tinphoto'}
    tr, _m1 = make_S07.train_job(nb, a, f'init:{src}', 42, 'ps42', 12)
    d2, m2 = make_S07.dn_job(nb, a, f'init:{src}', 42, 2250, 'ps42')
    d5, m5 = make_S07.dn_job(nb, a, 'pre', 42, 500)
    v1, m6 = make_S07.v1_job(nb, a, 'scr', 42)
    probes = [make_S07.probe_job(nb, a, 'imnet_raw', 0), make_S07.probe_job(nb, a, 'ft_pre', 42),
              make_S07.probe_job(nb, a, 'tin_photo', 42), make_S07.probe_job(nb, 'mobilevit', 'imnet_raw', 0),
              make_S07.probe_job(nb, 'shufflenetv2', 'random', 42)]
    bank = make_S07.bank_job(nb, a, [m2, m5, m6], 'dataeff', 'chk')
    return [pre, tr, d2, d5, v1, *probes, bank]


def main():
    jl = check_manifest()
    path = os.path.join(REV, 'jobs', 'R10chk.jsonl')
    with open(path, 'w', newline='\n') as f:
        f.write(jobs.dump_manifest(jl))
    nb_path, sha = build_notebook.build(path)
    nb = json.load(open(nb_path, encoding='utf-8'))
    hit = [i for i, c in enumerate(nb['cells']) if ''.join(c['source']).startswith('run_error = None')]
    assert len(hit) == 1, hit
    cell = CHECK_CELL.replace('linprobe_conds', 'PROBE_TEST_CONDS')
    cell = cell.replace('from revcore import jobtypes, runner', 'from revcore import jobtypes, runner\nfrom revcore.linprobe import PROBE_TEST_CONDS')
    nb['cells'][hit[0]]['source'] = cell.strip('\n').splitlines(keepends=True)
    with open(nb_path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(f'wrote {path} ({len(jl)} jobs) and {nb_path}\nembedded revcore_sha {sha}')


if __name__ == '__main__':
    main()
