"""Generate the S07 manifests: R10_s1..s3 (X13a linear probes + X13b step-matched data efficiency, one shard per architecture)
and R11_s1..s3 (X14 prevention at source: Tiny-ImageNet-200 pre-training with matched pipelines, MobileNetV3).
usage: python tools/make_S07.py

R10 (per architecture)
  X13a  10 `linprobe` jobs: raw ImageNet backbone, random init x sec3, CIFAR-trained pretrained x sec3, CIFAR-trained scratch x sec3
  X13b  18 step-matched runs: n in {500, 2250, 10000} x {pre, scr} x sec3 (stratified subset, seed 42, 2,112 optimiser steps;
        epochs = ceil(2112 / ceil(n / 256))) and 6 v1-protocol runs (first 2,250 images, 8 epochs) for continuity
        + one `dataeff` bank over the 24 models. The optional sizes {1000, 5000} are not run (SCHEDULE reduction r1).
R11 (MobileNetV3; a shard per set of pre-training branches so that each notebook fits the session)
  per pre-training (tinstd / tinphoto / tinphotoho, seed ps): `pretrain` on Tiny-ImageNet-200 (30 epochs, base recipe + policy),
  a linear probe of its backbone, 3 CIFAR-10 transfers (12 epochs, seeds sec3) and 3 step-matched n = 2250 runs (seeds sec3);
  then an `aug` bank over the transfers and a `dataeff` bank over the n = 2250 runs.
  R11_s1  tinstd + tinphoto, pre-training seed 42        R11_s2  tinstd + tinphoto, pre-training seed 123
  R11_s3  tinphotoho, pre-training seed 42
Model ids: c10__<arch>__<pre|scr>__s<seed>__dn<n> | v1de (R10), ti__mnv3__scr__s<ps>__<tinstd|tinphoto|tinphotoho> (pre-training),
c10__mnv3__<tin branch>__s<seed>__ps<ps> (transfer) and ...__dn2250ps<ps> (data efficiency).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, SEC3  # noqa: E402

R10_SIZES = (500, 2250, 10000)
MNV3 = 'mobilenetv3'
TIN_AUG = {'tinstd': 'base', 'tinphoto': 'photo', 'tinphotoho': 'photo_heldout'}
TIN_EXTRACTOR = {'tinstd': 'tin_std', 'tinphoto': 'tin_photo', 'tinphotoho': 'tin_photo_heldout'}


def train_job(nb, arch, regime, seed, variant, epochs, **extra):
    code = jobs.model_id('c10', arch, regime.split(':')[1].split('__')[4] if regime.startswith('init:') else regime, seed, variant)
    return {'job_id': f"{nb}__train__{code.split('__', 1)[1]}", 'type': 'train', 'dataset': 'c10', 'arch': arch,
            'regime': regime, 'seed': seed, 'epochs': epochs, 'img_size': 128, 'aug': 'base', 'eval_profile': 'traj',
            'log_traj': False, 'variant': variant, **extra}, code


def dn_job(nb, arch, regime, seed, n, suffix=''):
    return train_job(nb, arch, regime, seed, f'dn{n}{suffix}', jobs.step_matched_epochs(n),
                     subset_n=n, steps=jobs.STEP_BUDGET)


def v1_job(nb, arch, regime, seed):
    return train_job(nb, arch, regime, seed, 'v1de', 8, subset_n=2250, subset_mode='first')


def probe_job(nb, arch, extractor, seed):
    return {'job_id': f'{nb}__linprobe__{ARCH_SHORT[arch]}__{extractor}__s{seed}', 'type': 'linprobe', 'arch': arch,
            'extractor': extractor, 'seed': seed}


def bank_job(nb, arch, ids, profile, tag):
    return {'job_id': f'{nb}__bank__{ARCH_SHORT[arch]}__{tag}', 'type': 'bank', 'arch': arch, 'models': ids, 'profile': profile}


def r10(nb, arch):
    out = [probe_job(nb, arch, 'imnet_raw', 0)]
    if arch == 'mobilevit':       # the timm weights expect [0,1] input; the recipe normalises (see revcore.linprobe)
        out.append(probe_job(nb, arch, 'imnet_raw_native', 0))
    out += [probe_job(nb, arch, ex, s) for ex in ('random', 'ft_pre', 'ft_scr') for s in SEC3]
    ids = []
    for s in SEC3:                                         # complete (pre, scr) pairs per seed, so a time-guard stop loses a seed at most
        for n in R10_SIZES:
            for regime in ('pre', 'scr'):
                j, mid = dn_job(nb, arch, regime, s, n)
                out.append(j)
                ids.append(mid)
        for regime in ('pre', 'scr'):
            j, mid = v1_job(nb, arch, regime, s)
            out.append(j)
            ids.append(mid)
    out.append(bank_job(nb, arch, ids, 'dataeff', 'dataeff'))
    return out


def r11(nb, branches, tag):
    """branches: [(tin branch, pre-training seed)]; tag: shard tag in the bank job ids"""
    out, transfers, dns = [], [], []
    for br, ps in branches:
        src = jobs.model_id('ti', MNV3, 'scr', ps, br)
        out.append({'job_id': f"{nb}__pretrain__{src.split('__', 1)[1]}", 'type': 'pretrain', 'dataset': 'ti', 'arch': MNV3,
                    'seed': ps, 'epochs': 30, 'img_size': 128, 'aug': TIN_AUG[br], 'variant': br})
        out.append(probe_job(nb, MNV3, TIN_EXTRACTOR[br], ps))
        for s in SEC3:
            j, mid = train_job(nb, MNV3, f'init:{src}', s, f'ps{ps}', 12)
            out.append(j)
            transfers.append(mid)
        for s in SEC3:
            j, mid = dn_job(nb, MNV3, f'init:{src}', s, 2250, f'ps{ps}')
            out.append(j)
            dns.append(mid)
    out.append(bank_job(nb, MNV3, transfers, 'aug', f'aug_{tag}'))
    out.append(bank_job(nb, MNV3, dns, 'dataeff', f'dataeff_{tag}'))
    return out


def build():
    m = {'R10_s1': r10('R10', MNV3), 'R10_s2': r10('R10', 'shufflenetv2'), 'R10_s3': r10('R10', 'mobilevit')}
    m['R11_s1'] = r11('R11', [('tinstd', 42), ('tinphoto', 42)], 's1')
    m['R11_s2'] = r11('R11', [('tinstd', 123), ('tinphoto', 123)], 's2')
    m['R11_s3'] = r11('R11', [('tinphotoho', 42)], 's3')
    return m


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        n = {t: sum(j['type'] == t for j in jl) for t in ('pretrain', 'train', 'linprobe', 'bank')}
        print(f'wrote {path}: {len(jl)} jobs { {k: v for k, v in n.items() if v} }')
