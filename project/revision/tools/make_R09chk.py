"""Generate the Kaggle CHECK notebook of S06 (rev_R09chk.ipynb): a short GPU run that exercises, with the real inputs on the real
hardware, everything the eight R09 notebooks rely on, before any of them is started.

usage: python tools/make_R09chk.py

For every (architecture, policy) pair that the R09 manifests contain it
  * builds the real policy loader (real CIFAR-10, the real R01a fractals for PixMix, the notebook's worker count),
  * builds the real model (ImageNet weights) and runs 3 + 40 optimiser steps of the same epoch functions that `train_model`
    uses (AMP; the JSD loss on the concatenated three views for AugMix), then one validation pass of 4 batches,
  * records steps per second, the projected 12-epoch time, the peak GPU memory and the loss;
for the plain base loader it records the same numbers (so the cost factor of each policy is measured on Kaggle's CPU), and for
MobileNetV3 it repeats base / AugMix / PixMix / photo with 2, 3 and 4 loader workers (does a third / fourth worker help?);
and for every architecture it runs the logit-bank engine on the trained check models over one condition of every family of the
`aug` profile (CIFAR-10-C, C-bar, CIFAR-10.1, JPEG / WebP bitstreams, low-light, low-pass, the three OOD sets).
The notebook embeds the same revcore as the R09 notebooks (same sha); it writes out/R09chk/check.csv, workers.csv and bank.csv.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REV)

import build_notebook  # noqa: E402
import make_S06  # noqa: E402
from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT  # noqa: E402

CHECK_CELL = r'''
run_error = None                       # the cells after this one expect the variable of the runner cell it replaces
import itertools, time, traceback, tempfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from revcore import augment, condsets, data, evalbank, models as rmodels, seeding, train as rtrain

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'NO GPU', '| cpus:', os.cpu_count(),
      '| loader workers:', config.NUM_WORKERS, flush=True)
assert dev.type == 'cuda', 'the check must run on a GPU'
OUT = os.path.join(config.out_dir(), 'R09chk')
os.makedirs(OUT, exist_ok=True)
STEPS, WARM, SPE = 40, 3, 175            # timed steps, warm-up steps, steps per real epoch (45,000 // 256)
ROOT = data.cifar10_root()
SEED = 42
crit = nn.CrossEntropyLoss()
trained = {}


def run_combo(arch, policy, nw, keep=False):
    t_all = time.time()
    seeding.seed_everything(SEED)
    d, base_loader, val_loader, _t, _r = data.cifar10_loaders(SEED, num_workers=nw)
    if policy == 'base':
        loader, jsd = base_loader, None
    else:
        loader = augment.policy_train_loader(policy, SEED, d['train'].indices, ROOT, nw)
        jsd = augment.JSD_WEIGHT if augment.N_VIEWS[policy] == 3 else None
    model = rmodels.build_model(arch, pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=WARM + STEPS + 10)
    scaler = torch.amp.GradScaler('cuda', enabled=True)

    def fn(batches):
        if jsd is None:
            return rtrain._run_epoch_train(model, batches, opt, sched, scaler, crit, dev)
        return rtrain._run_epoch_train_jsd(model, batches, opt, sched, scaler, crit, dev, jsd)
    it = iter(loader)
    first = next(it)                                     # worker start-up is not timed
    n_views = len(first) - 1
    if policy != 'base':
        assert n_views == augment.N_VIEWS[policy], (n_views, policy)
    batches = itertools.chain([first], it)
    fn(itertools.islice(batches, WARM))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    loss, acc = fn(itertools.islice(batches, STEPS))
    torch.cuda.synchronize()
    dt = time.time() - t0
    vloss, vacc = rtrain._run_epoch_eval(model, itertools.islice(val_loader, 4), crit, dev)
    assert np.isfinite(loss) and np.isfinite(vloss), (policy, loss, vloss)
    xs = first[:-1]
    row = {'arch': arch, 'policy': policy, 'workers': nw, 'views': n_views, 'steps_per_s': round(STEPS / dt, 3),
           'img_per_s': round(STEPS * 256 / dt, 1), 'epoch_s_projected': round(SPE * dt / STEPS, 1),
           'run_min_projected': round(12 * SPE * dt / STEPS / 60, 1), 'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
           'loss': round(float(loss), 4), 'train_acc': round(float(acc), 4), 'val_acc_4_batches': round(float(vacc), 4),
           'view_min': round(min(float(x.min()) for x in xs), 3), 'view_max': round(max(float(x.max()) for x in xs), 3),
           'seconds_total': round(time.time() - t_all, 1), 'error': ''}
    if keep:
        trained[(arch, policy)] = model.eval()
    del it, batches, loader, first
    return row


def safe(arch, policy, nw, keep=False):
    try:
        r = run_combo(arch, policy, nw, keep)
    except Exception:
        tb = traceback.format_exc()
        print(f'CHECK FAILED {arch} {policy} workers={nw}\n{tb}', flush=True)
        r = {'arch': arch, 'policy': policy, 'workers': nw, 'error': tb.strip().splitlines()[-1]}
    print('  ->', {k: v for k, v in r.items() if k in ('arch', 'policy', 'workers', 'steps_per_s', 'img_per_s',
                                                         'run_min_projected', 'peak_gpu_gb', 'loss', 'error')}, flush=True)
    torch.cuda.empty_cache()
    return r


PAIRS = sorted({(j['arch'], j['variant']) for j in JOBS if j['type'] == 'train'})
rows = []
for arch in sorted({a for a, _p in PAIRS}):
    rows.append(safe(arch, 'base', config.NUM_WORKERS))
    for a, p in PAIRS:
        if a == arch:
            rows.append(safe(arch, p, config.NUM_WORKERS, keep=True))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'check.csv'), index=False)

wrows = []
for nw in (2, 3, 4):
    for p in ('base', 'augmix', 'pixmix', 'photo'):
        wrows.append(safe('mobilenetv3', p, nw))
    pd.DataFrame(wrows).to_csv(os.path.join(OUT, 'workers.csv'), index=False)

BANK_CONDS = ['clean_test', 'clean_val', 'c10c_gaussian_noise_s3', 'cbar_blue_noise_sample_s3', 'c101', 'jpeg128_pil420_q005',
              'webp128_q030', 'll_add_b0.25_n0.06', 'lp_r08', 'ood_c100', 'ood_svhn', 'ood_dtd']
prof = set(evalbank.profile_conditions('aug'))
assert set(BANK_CONDS) <= prof, sorted(set(BANK_CONDS) - prof)
brows = []
for arch in sorted({a for a, _p in PAIRS}):
    mods = {jobs.model_id('c10', arch, 'pre', SEED, p): m for (a, p), m in trained.items() if a == arch}
    if not mods:
        continue
    t0 = time.time()
    try:
        res = evalbank.run_bank(arch, mods, BANK_CONDS, job_id=f'R09chk__bank__{arch}', sources=condsets.Sources(), batch=256,
                                bank_root=tempfile.mkdtemp(prefix='chkbank_'), stop_check=None, log=print,
                                sha=env.revcore_sha(), device=dev)
        for m in res['metrics']:
            brows.append({'arch': arch, 'cond_id': m.get('cond_id'), 'model_id': m.get('model_id'), 'acc': m.get('acc'),
                          'n': m.get('n_images'), 'error': ''})
        print(f'bank {arch}: {len(mods)} models x {len(BANK_CONDS)} conditions in {time.time() - t0:.0f} s', flush=True)
    except Exception:
        tb = traceback.format_exc()
        print(f'CHECK FAILED bank {arch}\n{tb}', flush=True)
        brows.append({'arch': arch, 'error': tb.strip().splitlines()[-1]})
    pd.DataFrame(brows).to_csv(os.path.join(OUT, 'bank.csv'), index=False)

check = pd.DataFrame(rows)
errs = [r for r in rows + wrows + brows if r.get('error')]
pd.set_option('display.width', 250)
print(check.drop(columns=['error']).to_string(index=False))
print(pd.DataFrame(wrows).drop(columns=['error'], errors='ignore').to_string(index=False))
print('bank cells:', len(brows), ' sample:', brows[:3])
print('CHECK RESULT:', 'FAILED (%d errors)' % len(errs) if errs else 'ALL CHECKS PASSED')
open(os.path.join(OUT, 'RESULT.txt'), 'w').write(('FAILED ' + str(len(errs)) if errs else 'PASSED') + chr(10))
result = None
'''


def check_manifest():
    """One pre-trained run per (architecture, policy) pair of the R09 manifests and one `aug` bank per architecture over them
    (the manifest is only used for the notebook's preflight and header; the check cell does not run these jobs)."""
    pairs = sorted({(j['arch'], j['variant']) for jl in make_S06.build().values() for j in jl if j['type'] == 'train'})
    out = []
    for arch in ('mobilenetv3', 'shufflenetv2', 'mobilevit'):
        runs = [make_S06.run_job('R09chk', a, 'pre', 42, p) for a, p in pairs if a == arch]
        out += runs + [make_S06.bank_job('R09chk', arch, runs, 'chk')]
    return out


def main():
    jl = check_manifest()
    path = os.path.join(REV, 'jobs', 'R09chk.jsonl')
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
