"""Generate the S04 manifests (X6, generalisation): R04a / R04b (X6a class-disjoint natural targets), R05a / R05b
(X6b controlled class-disjoint transfer inside Tiny-ImageNet), R06a / R06b / R06c (X6c Tiny-ImageNet scale study).
usage: python tools/make_S04.py

Layout (the SCHEDULE section 1 blocks, grouped by architecture so they run in parallel, D-044):
  R04a  GTSRB x 3 archs x {pre,scr} x sec3 = 18 runs, each arch followed by its `xfer_gt` bank
  R04b / R04c / R04d  Food-disjoint (224 px) for mvit / mnv3 / shuf: 6 runs + `xfer_fd` bank each
  R05a / R05b / R05c  X6b for mnv3 / mvit / shuf: pre-training on Tiny-IN A (mnv3 seeds 42, 123; others seed 42; 30 epochs),
        transfers to B x {A-pretrained, scratch, ImageNet} x seeds (mnv3, shuf: ext5; mvit: sec3) + `xfer_tb` bank
  R06a / R06d  Tiny-IN-200 (30 epochs) for mnv3 / shuf: {pre,scr} x sec3 = 6 runs + `xfer_ti` bank; seed 42 is retrained,
        not imported from the v1 E1 checkpoints (one recipe, no dependency on the v1 files)
  R06b / R06c  mvit seeds 42, 123 (4 runs) / seed 2026 (2 runs) + bank

A-pretrained transfer rule (pre-declared, D-044): mnv3 transfer seeds {123, 1} start from the seed-123 pre-training, the
other mnv3 seeds from seed 42; shuf and mvit have one pre-training (seed 42).
The first `train` job of R05a / R05b is an init-from-A transfer that runs `after` its pre-training, so the SMOKE
subset (first job of each type plus dependants) exercises the pre-train -> transfer chain.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, EXT5, SEC3  # noqa: E402

SIZE = {'gt': 128, 'fd': 224, 'ta': 128, 'tb': 128, 'ti': 128}
EPOCHS = {'gt': 12, 'fd': 12, 'ta': 30, 'tb': 12, 'ti': 30}
A_SEEDS = {'mobilenetv3': (42, 123), 'shufflenetv2': (42,), 'mobilevit': (42,)}


def a_seed(arch, transfer_seed):
    return 123 if (arch == 'mobilenetv3' and transfer_seed in (123, 1)) else 42


def mid(ds, arch, code, seed):
    return jobs.model_id(ds, arch, code, seed, 'base')


def train_job(nb, ds, arch, regime, seed, after=None):
    code = regime if not regime.startswith('init:') else 'tinA'
    j = {'job_id': f'{nb}__train__{ARCH_SHORT[arch]}__{ds}__{code}__s{seed}', 'type': 'train', 'dataset': ds, 'arch': arch,
         'regime': regime, 'seed': seed, 'epochs': EPOCHS[ds], 'img_size': SIZE[ds], 'aug': 'base', 'eval_profile': 'none'}
    if after:
        j['after'] = after
    return j


def pretrain_job(nb, arch, seed):
    return {'job_id': f'{nb}__pretrain__{ARCH_SHORT[arch]}__ta__s{seed}', 'type': 'pretrain', 'dataset': 'ta', 'arch': arch,
            'seed': seed, 'epochs': EPOCHS['ta'], 'img_size': SIZE['ta'], 'aug': 'base'}


def bank_job(nb, arch, ds, models, notes=''):
    return {'job_id': f'{nb}__bank__{ARCH_SHORT[arch]}__{ds}', 'type': 'bank', 'arch': arch, 'models': models,
            'profile': f'xfer_{ds}', 'notes': notes}


def plain(nb, ds, archs, seeds, regimes=('pre', 'scr')):
    """for each arch: its train runs, then the bank over them."""
    out = []
    for arch in archs:
        ids = []
        for seed in seeds:
            for r in regimes:
                out.append(train_job(nb, ds, arch, r, seed))
                ids.append(mid(ds, arch, r, seed))
        out.append(bank_job(nb, arch, ds, ids))
    return out


def tiny_transfer(nb, arch, seeds):
    """pre-trainings of `arch`, then for each transfer seed the three inits on B, then the bank."""
    pre = [pretrain_job(nb, arch, s) for s in A_SEEDS[arch]]
    runs, ids = [], []
    for seed in seeds:
        a = a_seed(arch, seed)
        src = mid('ta', arch, 'scr', a)
        runs.append(train_job(nb, 'tb', arch, f'init:{src}', seed, after=f'{nb}__pretrain__{ARCH_SHORT[arch]}__ta__s{a}'))
        runs.append(train_job(nb, 'tb', arch, 'scr', seed))
        runs.append(train_job(nb, 'tb', arch, 'pre', seed))
        ids += [mid('tb', arch, c, seed) for c in ('tinA', 'scr', 'pre')]
    return pre, runs + [bank_job(nb, arch, 'tb', ids, 'X6b: A-pretrained vs scratch vs ImageNet on the B classes')]


def build():
    """Eleven notebooks (SCHEDULE has seven): the long ones are split by architecture so that they run in parallel on
    different accounts and fit the 8 h guard (D-044). Contents are exactly the SCHEDULE blocks, only grouped differently."""
    m = {}
    m['R04a'] = plain('R04a', 'gt', ['mobilenetv3', 'shufflenetv2', 'mobilevit'], SEC3)
    m['R04b'] = plain('R04b', 'fd', ['mobilevit'], SEC3)
    m['R04c'] = plain('R04c', 'fd', ['mobilenetv3'], SEC3)
    m['R04d'] = plain('R04d', 'fd', ['shufflenetv2'], SEC3)
    for nb, arch, seeds in (('R05a', 'mobilenetv3', EXT5), ('R05b', 'mobilevit', SEC3), ('R05c', 'shufflenetv2', EXT5)):
        pre, rest = tiny_transfer(nb, arch, seeds)
        m[nb] = pre + rest
    m['R06a'] = plain('R06a', 'ti', ['mobilenetv3'], SEC3)
    m['R06b'] = plain('R06b', 'ti', ['mobilevit'], (42, 123))
    m['R06c'] = plain('R06c', 'ti', ['mobilevit'], (2026,))
    m['R06d'] = plain('R06d', 'ti', ['shufflenetv2'], SEC3)
    return m


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        n = {t: sum(j['type'] == t for j in jl) for t in ('pretrain', 'train', 'bank')}
        print(f'wrote {path}: {len(jl)} jobs {n}')
