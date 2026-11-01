"""Generate the S08 manifests: R12a_s1 / R12a_s2 (X9a Fourier heat maps) and R12b (X9e cue-conflict shape bias, X16 representation).
usage: python tools/make_S08.py

R12a  18 models = 3 architectures x {pre, scr} x sec3 (the seed 42 / 123 / 2026 models are the imported phase0 pairs of the X1 outputs).
      Per architecture: a `full` map job (31 x 31 frequencies, 1,000 images, eps 4 and 8) and a `pilot` job (7 x 7 frequencies, 200
      images, eps 1, 2, 4, 8, 16: where a perturbation becomes effective).
        R12a_s1  mobilenetv3 + shufflenetv2        R12a_s2  mobilevit
R12b  30 models = 3 architectures x {pre, scr} x ext5 (seeds 42, 123, 2026, 0, 1):
        1 `cue_conflict` job (stylise once, score all 30 models), per architecture a `repr` `cka_pair` job (25 model pairs: 5 pre-scr,
        10 pre-pre, 10 scr-scr) and a `repr` `db` job (Davies-Bouldin of the embeddings, raw and t-SNE).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, EXT5, SEC3  # noqa: E402

ARCHS = ('mobilenetv3', 'shufflenetv2', 'mobilevit')


def model_ids(arch, seeds):
    return [jobs.model_id('c10', arch, r, s, 'base') for s in seeds for r in ('pre', 'scr')]


def heatmap_job(nb, arch, grid):
    g = jobs.HEATMAP_GRIDS[grid]
    return {'job_id': f'{nb}__heatmap__{ARCH_SHORT[arch]}__{grid}', 'type': 'heatmap', 'arch': arch,
            'models': model_ids(arch, SEC3), 'eps': list(g['eps']), 'grid': grid, 'n_images': g['n_images']}


def build():
    m = {}
    m['R12a_s1'] = [heatmap_job('R12a', a, g) for a in ('mobilenetv3', 'shufflenetv2') for g in ('full', 'pilot')]
    m['R12a_s2'] = [heatmap_job('R12a', 'mobilevit', g) for g in ('full', 'pilot')]
    b = [{'job_id': 'R12b__cue_conflict', 'type': 'cue_conflict', 'models': [i for a in ARCHS for i in model_ids(a, EXT5)]}]
    for a in ARCHS:
        for what in ('cka_pair', 'db'):
            b.append({'job_id': f'R12b__repr__{ARCH_SHORT[a]}__{what}', 'type': 'repr', 'arch': a, 'models': model_ids(a, EXT5),
                      'what': what})
    m['R12b'] = b
    return m


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
