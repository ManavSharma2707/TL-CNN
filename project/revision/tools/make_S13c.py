"""Generate the re-bank notebooks R14a-f: the logit banks of the R04a (GTSRB), R08a (MobileNetV3 ladder), R08b (ShuffleNetV2 / MobileViT ladders), R08c (stitching) and R11 (prevention) outputs are
incomplete -- the original bank jobs were split per seed / per cut point and all wrote the same `bank/<arch>/<cond>.npz` files, so only the models of the last job survive
(the metrics were ingested at the time). Each R14 notebook re-evaluates ALL models of an architecture and profile in ONE bank job from the checkpoints of the output dataset
and then runs the contrast job(s) of the matching C_* manifest on the fresh banks (same notebook, so the banks never leave the working directory).
usage: python tools/make_S13c.py   (writes jobs/R14*.jsonl and tools/rebank_index.json; datasets are named by folder-name fragment, the account that runs each part is
decided by the person who pushes)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT  # noqa: E402

CIFAR = ['the-cifar-10-dataset', 'cifar-10-c']                    # public inputs (folder-name fragments)
BASE_SOURCES = {
    'R08b_s1': CIFAR + ['tlcnn-cache-c10', 'tlcnn-weights'],
    'R08c_s2': CIFAR + ['tlcnn-cache-c10', 'tlcnn-weights', 'tlcnn-out-r02a', 'tlcnn-out-r02b', 'tlcnn-out-r02c-s1'],
    'R04a': ['tlcnn-weights', 'tlcnn-cache-ext', 'gtsrb-german-traffic-sign'],
    'R11_s1': CIFAR + ['cifar100', 'svhn-dataset', 'dtd-dataset', 'tlcnn-cache-c10'],
}
PLANS = [  # notebook, source manifest(s) of the bank jobs, arch filter, base sources, output dataset fragments holding the checkpoints and base banks, contrast manifest
    ('R14a', ['R08b_s1'], {'shufflenetv2'}, 'R08b_s1', ['tlcnn-out-r08b-s1', 'tlcnn-out-r03b'], ['C_ladder_shuf']),
    ('R14b', ['R08b_s2'], {'mobilevit'}, 'R08b_s1', ['tlcnn-out-r08b-s2', 'tlcnn-out-r02c-s1', 'tlcnn-out-r03c-s1'], ['C_ladder_mvit']),
    ('R14c', ['R08c_s2'], {'mobilenetv3', 'shufflenetv2', 'mobilevit'}, 'R08c_s2', ['tlcnn-out-r08c-s2'], ['C_stitch']),
    ('R14d', ['R04a'], {'mobilenetv3', 'shufflenetv2'}, 'R04a', ['tlcnn-out-r04a-s1'], ['C_R04a']),
    ('R14e', ['R08a_s1', 'R08a_s2', 'R08b_s1'], {'mobilenetv3'}, 'R08b_s1', ['tlcnn-out-r08a-s1', 'tlcnn-out-r08a-s2', 'tlcnn-out-r08b-s1', 'tlcnn-out-r03a'], ['C_ladder_mnv3']),
    # R11: the aug- and dataeff-profile bank jobs share condition files, so all models are re-banked in ONE job on the aug profile (it contains the dataeff conditions)
    ('R14f', ['R11_s1', 'R11_s2', 'R11_s3'], {'mobilenetv3'}, 'R11_s1', ['tlcnn-out-r11-s1', 'tlcnn-out-r11-s2', 'tlcnn-out-r11-s3', 'tlcnn-out-r03a', 'tlcnn-out-r10-s1'],
     ['C_prev_p1', 'C_prev_p2']),
]
PROFILE_MERGE = {'R14f': {'dataeff': 'aug'}}


def load(nb):
    return [json.loads(l) for l in open(os.path.join(REV, 'jobs', f'{nb}.jsonl'), encoding='utf-8') if l.strip()]


def main():
    info = []
    for nb, banks, archs, base, own, contrast in PLANS:
        merged = {}
        pm = PROFILE_MERGE.get(nb, {})
        for src in banks:
            for j in load(src):
                if j['type'] == 'bank' and j['arch'] in archs and not j.get('mcdrop_passes'):
                    merged.setdefault((j['arch'], pm.get(j['profile'], j['profile'])), []).extend(j['models'])
        jl = []
        for (arch, profile), models in sorted(merged.items()):
            models = sorted(set(models))
            jl.append({'job_id': f'{nb}__bank__{ARCH_SHORT[arch]}__{profile}', 'type': 'bank', 'arch': arch, 'profile': profile, 'models': models,
                       'notes': f're-bank of {len(models)} models in one job (the original per-seed / per-cut jobs overwrote each other)'})
        cj, byid = [], {}
        for c in contrast:                                                                 # several contrast manifests: jobs with the same id are merged (their pairs concatenated)
            for j in load(c):
                if j['job_id'] in byid:
                    byid[j['job_id']]['pairs'] += j['pairs']
                else:
                    byid[j['job_id']] = dict(j, pairs=list(j['pairs']))
                    cj.append(byid[j['job_id']])
        jl += cj
        for j in jl:
            jobs.validate_job(j)
        with open(os.path.join(REV, 'jobs', f'{nb}.jsonl'), 'w', newline=chr(10)) as f:
            f.write(jobs.dump_manifest(jl))
        info.append({'notebook': nb, 'datasets': BASE_SOURCES[base] + own, 'bank_jobs': sum(j['type'] == 'bank' for j in jl),
                     'models': sum(len(j['models']) for j in jl if j['type'] == 'bank'), 'contrast_jobs': len(cj), 'pairs': sum(len(j['pairs']) for j in cj)})
    json.dump(info, open(os.path.join(HERE, 'rebank_index.json'), 'w'), indent=1)
    for i in info:
        print(i['notebook'], f"bank_jobs={i['bank_jobs']} models={i['models']} contrast_jobs={i['contrast_jobs']} pairs={i['pairs']}")


if __name__ == '__main__':
    main()
