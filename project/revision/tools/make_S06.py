"""Generate the S06 manifests (X10 augmentation comparability): R09a_s1..s4 (X10a) and R09b_s1..s4 (X10b, c, e, f).
usage: python tools/make_S06.py

Every run is the frozen recipe (c10, 128 px, 12 epochs, best-validation model) plus ONE augmentation policy on top of the base
transform (revcore.augment). Runs do not log the per-epoch trajectory (the `aug` bank measures everything, and the trajectory
logger costs ~11 s per epoch). Each notebook ends with one `aug` bank per architecture over the models it trained.

  X10a  (R09a)  3 archs x sec3 x {pre+augmix, pre+pixmix, pre+photo, scr+augmix}                          36 runs
  X10b  (R09b)  mnv3, shuf x sec3 x pre+{photo_heldout, webp_only, bright_only}                           18 runs
  X10c  (R09b)  mnv3, shuf x sec3 x pre+augmix_photo                                                       6 runs
  X10e  (R09b)  3 archs x sec3 x scr+photo                                                                 9 runs
  X10f  (R09b)  3 archs x sec3 x pre+lowpass, mnv3, shuf x sec3 x scr+lowpass                             15 runs
The 84 runs are split over eight notebooks (the 12 h session limit and one account's two parallel sessions):

  R09a_s1  X10a mnv3 (3 seeds)            R09b_s1  X10b + X10c mnv3 (3 seeds)
  R09a_s2  X10a shuf (3 seeds)            R09b_s2  X10b + X10c shuf (3 seeds)
  R09a_s3  X10a mvit seeds 42, 123        R09b_s3  X10e + X10f mnv3 (3 seeds)
  R09a_s4  X10a mvit seed 2026            R09b_s4  X10e + X10f shuf (3 seeds) and mvit (3 seeds)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, SEC3  # noqa: E402

MNV3, SHUF, MVIT = 'mobilenetv3', 'shufflenetv2', 'mobilevit'

X10A = (('pre', 'augmix'), ('pre', 'pixmix'), ('pre', 'photo'), ('scr', 'augmix'))
X10BC = (('pre', 'photo_heldout'), ('pre', 'webp_only'), ('pre', 'bright_only'), ('pre', 'augmix_photo'))
X10EF_FULL = (('scr', 'photo'), ('pre', 'lowpass'), ('scr', 'lowpass'))          # mnv3, shuf
X10EF_MVIT = (('scr', 'photo'), ('pre', 'lowpass'))                              # mvit has no scr+lowpass run (X10f)


def run_job(nb, arch, regime, seed, policy):
    return {'job_id': f'{nb}__train__{ARCH_SHORT[arch]}__{regime}__s{seed}__{policy}', 'type': 'train', 'dataset': 'c10',
            'arch': arch, 'regime': regime, 'seed': seed, 'epochs': 12, 'img_size': 128, 'aug': policy,
            'eval_profile': 'traj', 'log_traj': False, 'variant': policy}


def bank_job(nb, arch, runs, tag):
    ids = [jobs.model_id('c10', j['arch'], j['regime'], j['seed'], j['variant']) for j in runs]
    return {'job_id': f'{nb}__bank__{ARCH_SHORT[arch]}__{tag}', 'type': 'bank', 'arch': arch, 'models': ids, 'profile': 'aug',
            'notes': 'X10 `aug` profile over the models trained in this notebook'}


def block(nb, arch, seeds, pairs, tag):
    runs = [run_job(nb, arch, r, s, p) for s in seeds for r, p in pairs]
    return runs + [bank_job(nb, arch, runs, tag)]


def build():
    m = {}
    m['R09a_s1'] = block('R09a', MNV3, SEC3, X10A, 'all')
    m['R09a_s2'] = block('R09a', SHUF, SEC3, X10A, 'all')
    m['R09a_s3'] = block('R09a', MVIT, (42, 123), X10A, 's42_123')
    m['R09a_s4'] = block('R09a', MVIT, (2026,), X10A, 's2026')
    m['R09b_s1'] = block('R09b', MNV3, SEC3, X10BC, 'bc')
    m['R09b_s2'] = block('R09b', SHUF, SEC3, X10BC, 'bc')
    m['R09b_s3'] = block('R09b', MNV3, SEC3, X10EF_FULL, 'ef')
    m['R09b_s4'] = block('R09b', SHUF, SEC3, X10EF_FULL, 'ef') + block('R09b', MVIT, SEC3, X10EF_MVIT, 'ef')
    return m


if __name__ == '__main__':
    total = 0
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        n = sum(j['type'] == 'train' for j in jl)
        total += n
        print(f"wrote {path}: {len(jl)} jobs ({n} runs + {len(jl) - n} banks)")
    print(f'{total} training runs in total')
