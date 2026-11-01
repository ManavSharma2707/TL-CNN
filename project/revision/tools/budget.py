"""Budget gate (SCHEDULE section 3): projected GPU-hours per notebook from the measured R00 timings.

usage: python tools/budget.py [--available HOURS] [--two-gpu yes|no|unknown] [--out results/merged/budget.csv]

How each row is obtained (column `basis`):
  actual    notebook already finished and ingested: sum of the job wall times in results/raw/<nb>/out/*/done.json
  model     manifest exists in jobs/: per-job model from the R00 numbers (formulas below)
  plan      no manifest yet (S04-S08 not run): SCHEDULE section 1 provisional hours, rescaled by the measured
            per-architecture speed ratio (measured 12-epoch time / provisional time) for the notebook's architecture
            mix. This is an estimate of the order of +-30 %; it is replaced by the `model` basis as soon as the
            session that builds the manifest exists.

Formulas (all seconds on one T4):
  train job   epochs * (epoch_s[arch] + traj_eval_s * log_traj) + final_eval_s        epoch_s from R00 train_epoch rows
  bank job    sum over conditions of max(n / loader_ips, K * n / fwd_ips[arch]) (+ container decode), fp32 forward;
              MC dropout evaluates the trunk once, so a condition costs the same as a deterministic one
  fwd_ips[arch] = synthetic_train_ips_128[arch] * FWD_OVER_TRAIN / FP32_OVER_AMP   (assumption, see constants; the
              first R03 run's bank_timing.csv replaces it)
  loader_ips  = measured eval_10k images/s of R00 (2 DataLoader workers; ~1850 img/s)
The comparison with the available quota is done only when --available is given (SCHEDULE section 3 step 2); without
a number the table is printed and nothing is reduced.
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import evalbank, jobs as jobs_mod  # noqa: E402
from revcore.config import ARCH_SHORT  # noqa: E402
from revcore.conditions import get as get_cond  # noqa: E402

RES = os.environ.get('REVCORE_RESULTS', os.path.join(REV, 'results'))

# --- assumptions that R00 did not measure (documented, refined from bank_timing.csv after the first bank run)
FWD_OVER_TRAIN = 3.0        # a forward pass costs about a third of forward + backward
FP32_OVER_AMP = 1.15        # fp32 inference vs AMP; measured by R03 (was assumed 1.75): mnv3 1.04, shuf 1.1, mvit 1.2
TRAJ_EVAL_S = 11.0          # per-epoch clean + JPEG-q5 test evaluation of the trajectory logger (S02 measurement)
FINAL_EVAL_S = 20.0         # final evaluation + checkpoint writing per train job
CONTAINER_DECODE_S = 4.0    # ffmpeg decode of 10,000 frames into the memmap, per container condition
SERIAL_OVERHEAD = 1.10      # model loading, preflight, imports, zip: +10 % on every notebook
LINPROBE_S = 240.0          # one linear probe: ~110k images of features (loader bound) + five L-BFGS fits

# --- transfer datasets (S04): sizes and throughput assumptions (R00 measured 600 img/s for training with 2 workers on
# CIFAR; the 224 px Food images decode slower; the native-codec conditions open and re-encode each file)
XFER_TRAIN_N = {'gt': 35288, 'fd': 36000, 'ta': 45000, 'tb': 45000, 'ti': 90000}
XFER_TEST_N = {'gt': 12630, 'fd': 22500, 'tb': 5000, 'ti': 10000}
XFER_TRAIN_IPS = {'gt': 600, 'fd': 300, 'ta': 600, 'tb': 600, 'ti': 450}      # ti: R06 measured 373 img/s with 2 workers (241 s per 90k-image epoch)
COLD_TINY_EPOCH_S = 2300.0   # first epoch of a notebook that reads Tiny-ImageNet from the input mount: 2,281 s in the R10chk run (7,030 s in R06a run 2)
XFER_ARRAY_IPS = {'gt': 3000, 'fd': 1500, 'tb': 3000, 'ti': 3000}      # conditions computed from the eval-geometry array
XFER_NATIVE_IPS = {'gt': 500, 'fd': 200, 'tb': 500, 'ti': 500}         # jpegN / webpN conditions from the files
XFER_MJPEG_IPS = 60                                                     # one ffmpeg process per image

# SCHEDULE section 1: notebook -> (provisional hours, {arch: share of the training work} or None, shards, note)
PROBE_S_PER_MODEL = {'rdelta': 60.0, 'cka_jpeg': 150.0, 'gratings': 10.0, 'band': 90.0}      # S05 estimates (2,000 images)

PLAN = {
    'R09a': (16.0, {'mobilenetv3': 0.25, 'shufflenetv2': 0.25, 'mobilevit': 0.5}, 4, 'X10a (4 shards: mnv3 / shuf / mvit x2)'),
    'R09b': (13.0, {'mobilenetv3': 1 / 3, 'shufflenetv2': 1 / 3, 'mobilevit': 1 / 3}, 3, 'X10b,c,e,f'),
}
PROVISIONAL_12EP_MIN = {'mobilenetv3': 10.0, 'shufflenetv2': 8.0, 'mobilevit': 20.0}   # SCHEDULE section 1 header

DONE = {'R00': ['R00'], 'R01a': ['R01a'], 'R02a': ['R02a'], 'R02b': ['R02b'], 'R02c': ['R02c_s1', 'R02c_s2'],
        'R07a': ['R07a'], 'R07b': ['R07b'], 'R03a': ['R03a'], 'R03b': ['R03b'],
        'R03c': ['R03c_s1', 'R03c_s2'], 'R07c': ['R07c'],
        # S04 / S05 notebooks, from their ingested job wall times
        **{nb: [nb] for nb in ('R04a', 'R04b', 'R04c', 'R04d', 'R05a', 'R05b', 'R05c', 'R06a', 'R06b', 'R06c', 'R06d')},
        'R08a': ['R08a_s1', 'R08a_s2'], 'R08b': ['R08b_s1', 'R08b_s2'], 'R08c': ['R08c_s1', 'R08c_s2']}
CPU_ONLY = {'R01a', 'R01b'}
S07_SHARDS = ('R10_s1', 'R10_s2', 'R10_s3', 'R11_s1', 'R11_s2', 'R11_s3', 'R12a_s1', 'R12a_s2', 'R12b')


# ------------------------------------------------------------------------------ timing
def load_timing(path=None):
    path = path or os.path.join(RES, 'merged', 'R00_timing.csv')
    t = pd.read_csv(path)
    out = {'loader_ips': float(t[t.phase == 'eval_10k'].images_per_s.mean()), 'epoch_s': {}, 'train_ips_128': {},
           'train_ips_224': {}, 'bank_cond_s': float(t[t.phase == 'bank_cond'].seconds.mean())}
    for arch, g in t.groupby('arch'):
        full = g[(g.phase == 'train_epoch') & (g.workers > 0)]
        out['epoch_s'][arch] = float(full.seconds.mean())
        syn = g[(g.phase == 'train_epoch') & (g.workers == 0)]
        out['train_ips_128'][arch] = float(syn[syn.img_size == 128].images_per_s.mean())
        out['train_ips_224'][arch] = float(syn[syn.img_size == 224].images_per_s.mean()) if (syn.img_size == 224).any() else float('nan')
    out['gpu'] = str(t.gpu.iloc[0])
    return out


def speed_ratio(timing):
    """measured 12-epoch minutes / provisional minutes, per architecture."""
    return {a: 12 * timing['epoch_s'][a] / 60.0 / PROVISIONAL_12EP_MIN[a] for a in PROVISIONAL_12EP_MIN}


def fwd_ips(timing, arch):
    return timing['train_ips_128'][arch] * FWD_OVER_TRAIN / FP32_OVER_AMP


# -------------------------------------------------------------------------- job models
def train_seconds(j, timing):
    ep = timing['epoch_s'][j['arch']] + (TRAJ_EVAL_S if j.get('log_traj', True) else 0.0)
    return j['epochs'] * ep + FINAL_EVAL_S


def bank_seconds(j, timing, optional_f2=True):
    arch, K = j['arch'], len(j['models'])
    conds = evalbank.profile_conditions(j['profile'], include_optional=optional_f2)
    total = 0.0
    for cid in conds:
        c = get_cond(cid)
        n = c.n_images or 10000
        t = max(n / timing['loader_ips'], K * n / fwd_ips(timing, arch))
        if c.family in ('mjpeg', 'x264', 'x265'):
            t += CONTAINER_DECODE_S
        total += t
    return total


def xfer_train_seconds(j, timing):
    ds = j['dataset']
    return j['epochs'] * XFER_TRAIN_N[ds] / XFER_TRAIN_IPS[ds] * 1.1 + FINAL_EVAL_S


def xfer_bank_seconds(j, timing):
    ds = j['models'][0].split('__')[0]
    arch, K, n = j['arch'], len(j['models']), XFER_TEST_N[ds]
    gpu = K * n / fwd_ips(timing, arch)
    tot = n / XFER_ARRAY_IPS[ds]                                       # one pass to build the eval-geometry array
    for cid in evalbank.profile_conditions(j['profile']):
        c = get_cond(cid)
        fam = c.family
        if fam in ('cstyle', 'tinc'):
            tot += max(1000 * K / fwd_ips(timing, arch), 1000 / 500)
            continue
        ips = XFER_MJPEG_IPS if fam == 'xfer_mjpegN' else XFER_NATIVE_IPS[ds] if fam in ('xfer_jpegN', 'xfer_webpN')             else XFER_ARRAY_IPS[ds]
        tot += max(n / ips, gpu)
    return tot


def manifest_seconds(path, timing):
    parts = {'train': 0.0, 'bank': 0.0, 'import': 0.0}
    cold = False
    for j in jobs_mod.load_manifest(path):
        if j['type'] in ('train', 'pretrain') and j['dataset'] != 'c10':
            parts['train'] += xfer_train_seconds(j, timing)
            if j['dataset'] in ('ta', 'tb', 'ti') and not cold:
                cold = True                                        # the page cache is cold only for the notebook's first Tiny-IN epoch
                parts['train'] += COLD_TINY_EPOCH_S
        elif j['type'] == 'bank' and not j['models'][0].startswith('c10__'):
            parts['bank'] += xfer_bank_seconds(j, timing)
        elif j['type'] == 'train' and j.get('subset_n'):
            # X13b: epochs x ceil(n / 256) optimiser steps, each costing a 175th of a full epoch (loader bound); the
            # 1,056-epoch n = 500 runs add ~1 s per epoch of worker hand-over
            spe = -(-j['subset_n'] // 256)
            parts['train'] += (j['epochs'] * spe / 175.0) * timing['epoch_s'][j['arch']] + FINAL_EVAL_S + j['epochs'] * 0.3
        elif j['type'] == 'linprobe':
            parts['bank'] += LINPROBE_S
        elif j['type'] == 'heatmap':
            # forwards of every model on every perturbed image (GPU-resident data, fp32) + building the perturbed batch
            pts = 31 * 31 if j['grid'] == 'full' else 7 * 7
            fw = len(j['models']) * len(j['eps']) * pts * j['n_images']
            parts['bank'] += fw / fwd_ips(timing, j['arch']) + pts * len(j['eps']) * 0.02
        elif j['type'] == 'cue_conflict':
            arch_of = lambda m: {v: k for k, v in ARCH_SHORT.items()}[m.split('__')[1]]    # noqa: E731
            parts['bank'] += 180.0 + sum(4500.0 / fwd_ips(timing, arch_of(m)) for m in j['models'])   # stylise 3,600 pairs + score
        elif j['type'] == 'repr':
            per_model = {'cka_pair': {'mobilenetv3': 60.0, 'shufflenetv2': 5.0, 'mobilevit': 12.0}[j['arch']], 'db': 70.0}[j['what']]
            parts['bank'] += len(j['models']) * per_model + 60.0
        elif j['type'] == 'train':
            parts['train'] += train_seconds(j, timing)
        elif j['type'] == 'bank':
            parts['bank'] += bank_seconds(j, timing)
        elif j['type'] == 'stitch':
            parts['train'] += j['epochs'] * timing['epoch_s'][j['arch']] + FINAL_EVAL_S
        elif j['type'] == 'probe_layers':
            parts['bank'] += len(j['models']) * PROBE_S_PER_MODEL[j['what']]
        elif j['type'] == 'cka_ft':
            parts['train'] += 12 * timing['epoch_s'][j['arch']] + FINAL_EVAL_S + PROBE_S_PER_MODEL['cka_jpeg']
        elif j['type'] == 'import_ckpt':
            parts['import'] += 30.0
        else:
            raise ValueError(f"{path}: job type {j['type']!r} has no cost model in tools/budget.py")
    return parts


def done_hours(names):
    tot, n = 0.0, 0
    for nb in names:
        for f in glob.glob(os.path.join(RES, 'raw', nb, 'out', '*', 'done.json')):
            tot += json.load(open(f))['wall_s']
            n += 1
    return tot / 3600.0, n


# SCHEDULE section 4 (the provisional savings quoted there; r9 / r10 are recomputed from the bank model because their
# manifests exist). Order matters: reductions are applied in this order until the projection fits.
REDUCTIONS = [
    ('r1', 'X13b optional sizes {1000, 5000} not run (already the default)', 0.0, 'schedule'),
    ('r2', 'X6c mvit: seeds {42,123} only', 3.3, 'schedule'),
    ('r3', 'X10a mvit: seeds {42,123} only', 2.5, 'schedule'),
    ('r4', 'X8b mvit ladder: k in {0,2,4}, freeze {2}', 2.0, 'schedule'),
    ('r5', 'X7 mvit long scratch: seed 42 only', 1.7, 'schedule'),
    ('r6', 'X13b mvit: seeds {42,123}', 1.3, 'schedule'),
    ('r7', 'X6a Food mvit: seeds {42,123}', 1.6, 'schedule'),
    ('r8', 'X8b single-stage (mnv3): seed 123 only for i in 0..6', 1.0, 'schedule'),
    ('r9', '`extended` profile seeds {42,123,2026} instead of ext5', None, 'model'),
    ('r10', 'core grid: 8 seeds (drop 5, 6), never below 5', None, 'model'),
]


def _bank_hours(bank_jobs, timing, keep):
    """Bank hours of the R03 jobs when each job's model list is filtered by keep(job, model_id)."""
    tot = 0.0
    for j in bank_jobs:
        j2 = dict(j, models=[m for m in j['models'] if keep(j, m)])
        tot += bank_seconds(j2, timing) if j2['models'] else 0.0
    return tot * SERIAL_OVERHEAD / 3600.0


def reduction_table(timing):
    jl = [j for nb in ('R03a', 'R03b', 'R03c') for j in jobs_mod.load_manifest(os.path.join(REV, 'jobs', f'{nb}.jsonl'))]
    base = _bank_hours(jl, timing, lambda j, m: True)
    seed = lambda m: int(m.split('__')[3][1:])      # noqa: E731
    r9 = base - _bank_hours(jl, timing, lambda j, m: j['profile'] != 'extended' or seed(m) in (42, 123, 2026))
    r10 = base - _bank_hours(jl, timing, lambda j, m: seed(m) not in (5, 6))
    return pd.DataFrame([{'reduction': rid, 'description': text, 'saves_h': round({'r9': r9, 'r10': r10}.get(rid, h), 2),
                          'basis': src} for rid, text, h, src in REDUCTIONS])


# ------------------------------------------------------------------------------ table
def build_table(timing):
    ratio = speed_ratio(timing)
    rows = []

    def add(nb, basis, hours, status, shards=1, accel='GPU T4', prov=None, note=''):
        rows.append({'notebook': nb, 'status': status, 'basis': basis, 'shards': shards, 'accelerator': accel,
                     'provisional_h': prov, 'projected_h': round(hours, 2), 'note': note})

    for nb, names in DONE.items():
        h, n = done_hours(names)
        cpu = nb in CPU_ONLY
        add(nb, 'actual', h, 'finished', accel='CPU' if cpu else 'GPU T4', note=f'{n} jobs, summed job wall time')
    add('R01b', 'plan', 3.5, 'running', accel='CPU', note='CPU notebook (not GPU quota); re-run of 7 jobs, ~3.5 h expected')

    # bank notebooks from manifests (R03a/b/c, R07c)
    prov = {'R03a': 1.5, 'R03b': 1.5, 'R03c': 3.5, 'R04a': 8.0, 'R04b': 5.5, 'R05a': 7.0, 'R05b': 4.0, 'R06a': 6.5, 'R06b': 5.0, 'R06c': 5.0}.get
    for nb in ('R03a', 'R03b', 'R03c', 'R07c', 'R04a', 'R04b', 'R04c', 'R04d', 'R05a', 'R05b', 'R05c', 'R06a', 'R06b',
               'R06c', 'R06d'):
        if nb in DONE:
            continue                              # finished: the `actual` row above
        p = os.path.join(REV, 'jobs', f'{nb}.jsonl')
        parts = manifest_seconds(p, timing)
        h = sum(parts.values()) * SERIAL_OVERHEAD / 3600.0
        shards = 2 if nb == 'R03c' else 1
        js = jobs_mod.load_manifest(p)
        detail = f"{len(js)} jobs, train {parts['train'] / 3600:.2f} h + bank {parts['bank'] / 3600:.2f} h"             if nb[:3] in ('R04', 'R05', 'R06', 'R08') else             ', '.join(f"{j['job_id'].split('__', 1)[1]} {bank_seconds(j, timing) / 3600:.2f} h" for j in js)
        add(nb, 'model', h, 'todo', shards=shards, prov=prov(nb), note=detail)
    for nb in S07_SHARDS:                         # manifests exist (S07): per-job model
        p = os.path.join(REV, 'jobs', f'{nb}.jsonl')
        if not os.path.exists(p):
            continue
        parts = manifest_seconds(p, timing)
        add(nb, 'model', sum(parts.values()) * SERIAL_OVERHEAD / 3600.0, 'todo',
            note=f"{len(jobs_mod.load_manifest(p))} jobs, train {parts['train'] / 3600:.2f} h + bank / probes {parts['bank'] / 3600:.2f} h")
    for nb, (ph, mix, shards, note) in PLAN.items():
        if mix is None:
            f = 1.0
        else:
            f = sum(share * ratio[a] for a, share in mix.items())
        add(nb, 'plan', ph * f, 'todo', shards=shards, prov=ph, note=f'{note}; x{f:.2f} (measured/provisional epoch time)')
    return pd.DataFrame(rows)


def summarise(df, available=None, two_gpu='unknown'):
    gpu = df[df.accelerator != 'CPU']
    remaining = gpu[gpu.status != 'finished'].projected_h.sum()
    spent = gpu[gpu.status == 'finished'].projected_h.sum()
    lines = [f'GPU notebooks finished (actual job wall time): {spent:.1f} h',
             f'GPU notebooks still to run (projected):        {remaining:.1f} h  (SCHEDULE provisional total was 149 h)']
    verdict = None
    if available is None:
        lines.append('No quota number given: the table is NOT compared with the quota and no reduction is applied.')
    else:
        eff = available * (2 if two_gpu == 'no' else 1)
        lines.append(f'Available: {available:.1f} h; two GPUs per session cost extra quota: {two_gpu} '
                     f'-> effective availability {eff:.1f} h')
        verdict = 'fits' if remaining <= eff else f'short by {remaining - eff:.1f} h: apply SCHEDULE section 4 reductions in order'
        lines.append(f'Projected remaining {remaining:.1f} h vs effective {eff:.1f} h: {verdict}')
    return lines, remaining, verdict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--available', type=float, default=None, help='remaining GPU quota in hours (from the human)')
    ap.add_argument('--two-gpu', choices=('yes', 'no', 'unknown'), default='unknown',
                    help="'yes' = two-GPU sessions cost extra quota")
    ap.add_argument('--timing', default=None)
    ap.add_argument('--out', default=os.path.join(RES, 'merged', 'budget.csv'))
    a = ap.parse_args(argv)
    timing = load_timing(a.timing)
    df = build_table(timing)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out = df.copy()
    out.insert(0, 'basis_timing', f"R00 {timing['gpu']}: epoch_s " +
               ' / '.join(f"{ARCH_SHORT[k]} {v:.1f}" for k, v in sorted(timing['epoch_s'].items())) +
               f"; loader {timing['loader_ips']:.0f} img/s")
    out.to_csv(a.out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 110)
    print(df[['notebook', 'status', 'basis', 'shards', 'accelerator', 'provisional_h', 'projected_h']].to_string(index=False))
    print()
    for _, r in df[df.basis == 'model'].iterrows():
        print(f"  {r.notebook}: {r.note}")
    print()
    print('R00 measurements used:', f"epoch_s {timing['epoch_s']}, loader {timing['loader_ips']:.0f} img/s, "
          f"synthetic 128 px train img/s {timing['train_ips_128']}")
    print(f'assumptions: forward = train/{FWD_OVER_TRAIN}, fp32 = AMP/{FP32_OVER_AMP}, notebook overhead x{SERIAL_OVERHEAD}')
    lines, remaining, verdict = summarise(df, a.available, a.two_gpu)
    print()
    print('\n'.join(lines))
    red = reduction_table(timing)
    red.to_csv(os.path.join(os.path.dirname(a.out), 'budget_reductions.csv'), index=False)
    print()
    print('Pre-declared reductions (SCHEDULE section 4; apply in this order, only if the projection exceeds the quota):')
    print(red.to_string(index=False))
    print(f'wrote {a.out} and budget_reductions.csv')
    return df, remaining, verdict


if __name__ == '__main__':
    main()
