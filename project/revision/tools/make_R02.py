"""Generate the S02 manifests: R02a / R02b / R02c_s1 / R02c_s2 (X1 core grid: seeds 0-6 trained,
phase0 seeds 42/123/2026 imported) and R07a / R07b (X7 long scratch runs, 60 epochs).
usage: python tools/make_R02.py

R02c is two manifests (not one manifest + --shard) so that each shard holds complete
seed pairs: s1 = seeds 0-3 (+ the three phase0 imports), s2 = seeds 4-6.
The `bank` job over all 8 long models that SESSIONS lists for R07b needs the S03 bank engine;
S03 adds it to R07b (decision D-030).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, SEC3  # noqa: E402

NEW_SEEDS = [0, 1, 2, 3, 4, 5, 6]
SNAPSHOTS = [1, 2, 3, 4, 6, 8, 12]


def import_job(nb, arch, seed):
    return {'job_id': f'{nb}__import__{ARCH_SHORT[arch]}__s{seed}', 'type': 'import_ckpt',
            'arch': arch, 'seed': seed,
            'notes': 'phase0 checkpoint pair = core seed of the X1 grid (not retrained)'}


def train_job(nb, arch, regime, seed, epochs=12, variant=None):
    j = {'job_id': f'{nb}__train__{ARCH_SHORT[arch]}__{regime}__s{seed}' + (f'__{variant}' if variant else ''),
         'type': 'train', 'dataset': 'c10', 'arch': arch, 'regime': regime, 'seed': seed,
         'epochs': epochs, 'img_size': 128, 'aug': 'base', 'eval_profile': 'traj', 'log_traj': True}
    if variant:
        j['variant'] = variant
    else:
        j['snapshots'] = SNAPSHOTS
    return j


def x1(nb, arch, seeds, with_imports):
    out = [import_job(nb, arch, s) for s in SEC3] if with_imports else []
    for s in seeds:
        for regime in ('pre', 'scr'):
            out.append(train_job(nb, arch, regime, s))
    return out


def build():
    m = {}
    m['R02a'] = x1('R02a', 'mobilenetv3', NEW_SEEDS, True)
    m['R02b'] = x1('R02b', 'shufflenetv2', NEW_SEEDS, True)
    m['R02c_s1'] = x1('R02c', 'mobilevit', NEW_SEEDS[:4], True)
    m['R02c_s2'] = x1('R02c', 'mobilevit', NEW_SEEDS[4:], False)
    m['R07a'] = [train_job('R07a', a, 'scr', s, epochs=60, variant='long60')
                 for s in SEC3 for a in ('mobilenetv3', 'shufflenetv2')]
    m['R07b'] = [train_job('R07b', 'mobilevit', 'scr', s, epochs=60, variant='long60') for s in (42, 123)]
    return m


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
