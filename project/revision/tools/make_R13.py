"""Generate the F23 (MobileViT input normalisation) manifests R13a / R13b.
usage: python tools/make_R13.py
R13a  GPU  X8c type 5 (raw ImageNet front -> scratch back) and the raw-ImageNet layer probes of MobileViT with the weights' native
           un-normalised input (front / model `imagenet_native`), cuts 2 and 3, back seeds 42 / 123 / 2026
R13b  GPU  sensitivity control: the pretrained MobileViT of seeds 42 / 123 / 2026 fine-tuned with the base recipe on the native input
           (variant `native`) and evaluated on the core bank profile, to compare with the normalised models of R02c / R03c
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import jobs  # noqa: E402
from revcore.jobs import model_id, stitch_model_id  # noqa: E402

SEEDS = [42, 123, 2026]
CUTS = [2, 3]


def r13a():
    out = []
    for cut in CUTS:
        for s in SEEDS:
            back = model_id('c10', 'mobilevit', 'scr', s, 'base')
            out.append({'job_id': f'R13a__stitch__mvit__{stitch_model_id("mobilevit", "imagenet_native", back, cut).split("__", 3)[3]}', 'type': 'stitch',
                        'arch': 'mobilevit', 'cut': cut, 'front': 'imagenet_native', 'back': back, 'epochs': 2, 'seed': s})
    for cut in CUTS:
        models = [stitch_model_id('mobilevit', 'imagenet_native', model_id('c10', 'mobilevit', 'scr', s, 'base'), cut) for s in SEEDS]
        out.append({'job_id': f'R13a__bank__mvit__c{cut}', 'type': 'bank', 'arch': 'mobilevit', 'profile': 'stitch', 'models': models,
                    'notes': 'X8c type 5 with the native-input raw front (F23)'})
    for what in ('rdelta', 'cka_jpeg', 'gratings', 'band'):
        out.append({'job_id': f'R13a__probe__mvit__{what}', 'type': 'probe_layers', 'arch': 'mobilevit', 'what': what, 'models': ['imagenet_native'], 'n_images': 2000})
    return out


def r13b():
    out, models = [], []
    for s in SEEDS:
        mid = model_id('c10', 'mobilevit', 'pre', s, 'native')
        models.append(mid)
        out.append({'job_id': f'R13b__train__mvit__pre__s{s}__native', 'type': 'train', 'dataset': 'c10', 'arch': 'mobilevit', 'regime': 'pre', 'seed': s,
                    'epochs': 12, 'img_size': 128, 'aug': 'base', 'eval_profile': 'traj', 'log_traj': True, 'variant': 'native'})
    out.append({'job_id': 'R13b__bank__mvit__core', 'type': 'bank', 'arch': 'mobilevit', 'profile': 'core', 'models': models,
                'notes': 'F23 control: pretrained MobileViT fine-tuned on the native (un-normalised) input, core profile'})
    return out


if __name__ == '__main__':
    for name, jl in (('R13a', r13a()), ('R13b', r13b())):
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline=chr(10)) as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
