"""Generate jobs/R00.jsonl (S00 step 7). Expected v1 values are read from
project/results/e0_baseline.csv and embedded in the job specs.
usage: python tools/make_R00.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(REV))
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCHS, REGIMES, ARCH_SHORT, REGIME_SHORT  # noqa: E402

GATE_SEEDS = [42, 123, 2026]


def build():
    e0 = pd.read_csv(os.path.join(REPO, 'project', 'results', 'e0_baseline.csv'), comment='#')
    out = []
    out.append({'job_id': 'R00__import_check', 'type': 'import_check',
                'libs': ['timm', 'torch', 'torchvision', 'numpy', 'pandas', 'scipy', 'sklearn',
                         'statsmodels', 'skimage', 'cv2', 'nltk', 'PIL', 'matplotlib', 'tqdm'],
                'encoders': ['mjpeg', 'libwebp', 'libx264', 'libx265'],
                'notes': 'Day-1 surfacing of missing libraries / ffmpeg encoders (F3)'})
    out.append({'job_id': 'R00__weights_export', 'type': 'weights_export', 'archs': list(ARCHS),
                'notes': 'D-015: export ImageNet state_dicts + sha256 + tag; verify == library download'})
    first = True
    for arch in ARCHS:
        for regime in REGIMES:
            for seed in GATE_SEEDS:
                r = e0[(e0.arch == arch) & (e0.regime == regime) & (e0.seed == seed)]
                assert len(r) == 1, (arch, regime, seed)
                r = r.iloc[0]
                out.append({
                    'job_id': f'R00__gate_eval__{ARCH_SHORT[arch]}__{REGIME_SHORT[regime]}__s{seed}',
                    'type': 'gate_eval', 'arch': arch, 'regime': regime, 'seed': seed,
                    'ckpt_name': jobs.phase0_ckpt_name(arch, regime, seed),
                    'conditions': ['clean_test', 'jpeg_q5'],
                    'expected': {'clean_top1': round(float(r.clean_top1), 4),
                                 'clean_top5': round(float(r.clean_top5), 4),
                                 'jpeg_q5_acc': round(float(r.jpeg_q5_acc), 4)},
                    'tolerance': 0.01,
                    **({'reeval': True} if first else {}),
                })
                first = False
    s42 = lambda a, g: e0[(e0.arch == a) & (e0.regime == g) & (e0.seed == 42)].iloc[0]  # noqa: E731
    tol = {'clean_top1': 0.3, 'jpeg_q5_acc': 1.5}
    specs = [('mobilenetv3', 'pretrained', 0, None), ('mobilenetv3', 'pretrained', 1, 0),
             ('mobilenetv3', 'scratch', 0, None)]
    for arch, regime, rep, after_rep in specs:
        r = s42(arch, regime)
        j = {'job_id': f'R00__gate_train__{ARCH_SHORT[arch]}__{REGIME_SHORT[regime]}__s42__r{rep}',
             'type': 'gate_train', 'arch': arch, 'regime': regime, 'seed': 42, 'repeat': rep,
             'expected': {'clean_top1': round(float(r.clean_top1), 4),
                          'jpeg_q5_acc': round(float(r.jpeg_q5_acc), 4)},
             'tolerances': tol}
        if after_rep is not None:
            j['after'] = f'R00__gate_train__{ARCH_SHORT[arch]}__{REGIME_SHORT[regime]}__s42__r{after_rep}'
        out.append(j)
    for arch in ARCHS:
        for regime in REGIMES:
            out.append({'job_id': f'R00__timing__{ARCH_SHORT[arch]}__{REGIME_SHORT[regime]}__128',
                        'type': 'timing', 'arch': arch, 'regime': regime, 'epochs': 1, 'img_size': 128})
    for arch in ('mobilenetv3', 'mobilevit'):
        out.append({'job_id': f'R00__timing__{ARCH_SHORT[arch]}__scr__food224', 'type': 'timing',
                    'arch': arch, 'regime': 'scratch', 'epochs': 1, 'img_size': 224,
                    'synthetic': True, 'src_size': 224, 'num_classes': 101, 'n_images': 2048,
                    'notes': 'Food-like 224 px training-step timing (synthetic tensors)'})
    for arch in ARCHS:
        out.append({'job_id': f'R00__timing__{ARCH_SHORT[arch]}__scr__tin64to128', 'type': 'timing',
                    'arch': arch, 'regime': 'scratch', 'epochs': 1, 'img_size': 128,
                    'synthetic': True, 'src_size': 64, 'num_classes': 200, 'n_images': 4096,
                    'notes': 'Tiny-IN 64->128 training-step timing (synthetic tensors)'})
    return out


if __name__ == '__main__':
    jl = build()
    path = os.path.join(REV, 'jobs', 'R00.jsonl')
    with open(path, 'w', newline='\n') as f:
        f.write(jobs.dump_manifest(jl))
    print(f'wrote {path}: {len(jl)} jobs')
