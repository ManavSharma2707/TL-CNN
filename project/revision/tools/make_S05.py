"""Generate the S05 manifests (X8 causal layer localisation): R08a_s1 / R08a_s2 (mnv3 ladders, single-stage re-init),
R08b_s1 / R08b_s2 (shuf ladders + plasticity controls, mvit ladders) and R08c (stitching, layer probes, JPEG fine-tuning + CKA).
usage: python tools/make_S05.py

Every intervention run starts from the CIFAR-fine-tuned pretrained core model of the same seed
(`c10__<arch>__pre__s<seed>__base`, an X1 output), applies ONE named intervention (D-007) and fine-tunes with the base recipe
for 12 epochs. The runs of one (arch, seed) are followed by one `ladder` bank over them. Shards are separate manifests (like
R02c) so that each holds complete seed groups.

  R08a_s1  X8a mnv3 x sec3: reinit first k in {0,1,2,3,5,8,12}, reinit last k in {3,8}, freeze first k in {3,5}  (33 runs)
  R08a_s2  X8b mnv3 x {42,123}: re-init ONLY stage i, i = 0..12                                                  (26 runs)
  R08b_s1  X8a shuf x sec3: first k in {0,1,2,3}, freeze first k in {1,2} (18 runs); X8e mnv3 x sec3 plasticity
           on stages 0-4: LR x10, shrink-and-perturb, transplant from the scratch model of the seed (9 runs)
  R08b_s2  X8a mvit x sec3: first k in {0,1,2,3,4}, freeze first k = 2                                          (18 runs)
  R08c_s1  X8d layer probes (4 kinds x 3 archs, 11 models each), X8f JPEG fine-tuning + CKA (3 archs x sec3)
  R08c_s1b the three `cka_jpeg` probes of R08c_s1 only (re-run after a bug fix)
  R08c_s2  X8c stitching (120 stitched models, one `stitch` bank per arch and cut point)
R08c is two manifests because the budget model puts one notebook at ~12.8 h, above the 8 h guard and the session limit (D-055).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, EXT5, SEC3  # noqa: E402

CUTS = {'mobilenetv3': (2, 3, 5, 8), 'shufflenetv2': (1, 2), 'mobilevit': (2, 3)}      # X8c
PLASTICITY_STAGES = 5                                                                  # X8e: stages 0-4


def base_id(arch, regime, seed):
    return jobs.model_id('c10', arch, regime, seed, 'base')


def iv_job(nb, arch, seed, iv):
    variant = jobs.intervention_variant(iv)
    return {'job_id': f'{nb}__train__{ARCH_SHORT[arch]}__s{seed}__{variant}', 'type': 'train', 'dataset': 'c10',
            'arch': arch, 'regime': 'pre', 'seed': seed, 'epochs': 12, 'img_size': 128, 'aug': 'base',
            'eval_profile': 'traj', 'log_traj': False, 'variant': variant, 'start_ckpt': base_id(arch, 'pre', seed),
            'intervention': iv}


def ladder_bank(nb, arch, seed, runs, note=''):
    ids = [jobs.model_id('c10', arch, 'pre', seed, r['variant']) for r in runs]
    return {'job_id': f'{nb}__bank__{ARCH_SHORT[arch]}__s{seed}', 'type': 'bank', 'arch': arch, 'models': ids,
            'profile': 'ladder', 'notes': note}


def grouped(nb, arch, seeds, ivs, note=''):
    out = []
    for s in seeds:
        runs = [iv_job(nb, arch, s, iv) for iv in ivs]
        out += runs + [ladder_bank(nb, arch, s, runs, note)]
    return out


def ladder_ivs(firsts, lasts=(), freezes=()):
    return ([{'reinit_first': k} for k in firsts] + [{'reinit_last': k} for k in lasts]
            + [{'freeze_first': k} for k in freezes])


def plasticity(nb, seeds):
    out = []
    for s in seeds:
        n = PLASTICITY_STAGES
        ivs = [{'lr_mult': {'first': n, 'mult': 10}}, {'shrink_perturb': {'first': n}},
               {'transplant_from': {'first': n, 'model': base_id('mobilenetv3', 'scr', s)}}]
        runs = [iv_job(nb, 'mobilenetv3', s, iv) for iv in ivs]
        out += runs + [ladder_bank(nb, 'mobilenetv3', s, runs, 'X8e plasticity controls on stages 0-4')]
    return out


# ------------------------------------------------------------------------------ R08c
def stitch_job(nb, arch, cut, front, back, seed):
    mid = jobs.stitch_model_id(arch, front, back, cut)
    return {'job_id': f"{nb}__stitch__{mid.split('__', 1)[1]}", 'type': 'stitch', 'arch': arch, 'cut': cut, 'front': front,
            'back': back, 'epochs': 2, 'seed': seed}, mid


def stitch_pairs(arch, s, s2):
    """(front, back) of the five X8c pairs for seed s and its partner seed s2 (cyclic over sec3)."""
    pre, scr = (lambda x: base_id(arch, 'pre', x)), (lambda x: base_id(arch, 'scr', x))
    return [(scr(s), pre(s)), (pre(s), scr(s)), (pre(s), pre(s2)), (scr(s), scr(s2)), ('imagenet', scr(s))]


def r08c_probes_ckaft(nb='R08c'):
    out = []
    for arch in ARCH_SHORT:
        models = ['imagenet'] + [base_id(arch, r, s) for s in EXT5 for r in ('pre', 'scr')]
        for what in ('rdelta', 'cka_jpeg', 'gratings', 'band'):
            out.append({'job_id': f'{nb}__probe__{ARCH_SHORT[arch]}__{what}', 'type': 'probe_layers', 'arch': arch,
                        'models': models, 'n_images': 2000, 'what': what})
    for arch in ARCH_SHORT:
        for s in SEC3:
            out.append({'job_id': f'{nb}__ckaft__{ARCH_SHORT[arch]}__s{s}', 'type': 'cka_ft', 'arch': arch, 'seed': s})
    return out


def r08c_stitching(nb='R08c'):
    out = []
    for arch in ARCH_SHORT:
        for cut in CUTS[arch]:
            ids = []
            for i, s in enumerate(SEC3):
                s2 = SEC3[(i + 1) % len(SEC3)]
                for front, back in stitch_pairs(arch, s, s2):
                    j, mid = stitch_job(nb, arch, cut, front, back, int(back.split('__')[3][1:]))
                    out.append(j)
                    ids.append(mid)
            out.append({'job_id': f'{nb}__bank__{ARCH_SHORT[arch]}__c{cut}', 'type': 'bank', 'arch': arch, 'models': ids,
                        'profile': 'stitch', 'notes': 'X8c stitched networks of one cut point'})
    return out


def build():
    m = {}
    m['R08a_s1'] = grouped('R08a', 'mobilenetv3', SEC3, ladder_ivs((0, 1, 2, 3, 5, 8, 12), (3, 8), (3, 5)),
                           'X8a cumulative ladder with controls')
    m['R08a_s2'] = grouped('R08a', 'mobilenetv3', (42, 123), [{'reinit_only': i} for i in range(13)], 'X8b single-stage re-init')
    m['R08b_s1'] = (grouped('R08b', 'shufflenetv2', SEC3, ladder_ivs((0, 1, 2, 3), (), (1, 2)), 'X8a cumulative ladder')
                    + plasticity('R08b', SEC3))
    m['R08b_s2'] = grouped('R08b', 'mobilevit', SEC3, ladder_ivs((0, 1, 2, 3, 4), (), (2,)), 'X8a cumulative ladder')
    m['R08c_s1'] = r08c_probes_ckaft()
    m['R08c_s2'] = r08c_stitching()
    # re-run of the three cka_jpeg probes that crashed on the first run (layer variances were only kept for the first layer
    # group, D-059); same job ids, so their outputs complete R08c_s1. The 18 finished jobs are not in this manifest.
    m['R08c_s1b'] = [j for j in m['R08c_s1'] if j['type'] == 'probe_layers' and j['what'] == 'cka_jpeg']
    return m


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        n = {t: sum(j['type'] == t for j in jl) for t in ('train', 'stitch', 'probe_layers', 'cka_ft', 'bank')}
        print(f'wrote {path}: {len(jl)} jobs { {k: v for k, v in n.items() if v} }')
