"""Generate jobs/R01a.jsonl and jobs/R01b.jsonl (S01 step 4).
usage: python tools/make_R01.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402


def r01a():
    j = []

    def add(name, cache, notes, subset=None, after=None):
        d = {'job_id': f'R01a__{name}', 'type': 'build_cache', 'cache': cache, 'notes': notes}
        if subset:
            d['subset'] = subset
        if after:
            d['after'] = after
        j.append(d)

    add('c10_jpeg__pil420_128', 'c10_jpeg', 'jpeg128_pil420 x 44 quality levels (v1 byte pipeline); assert 4:2:0 headers',
        subset='pil420_128')
    add('c10_jpeg__pil420_32', 'c10_jpeg', 'jpeg32_pil420 x 44 quality levels (native 32 px)', subset='pil420_32')
    add('c10_jpeg__variants', 'c10_jpeg', 'jpeg128_pil444 x 11 and jpeg128_cv2 x 11', subset='variants')
    add('c10_codecs', 'c10_codecs', 'ffmpeg mjpeg / x264 / x265 + Pillow WebP at 128 and 32 px; resolves F2 and F3 '
                                    '(findings.json)')
    add('c10_cbar', 'c10_cbar', 'CIFAR-10-C-bar: 10 corruptions x 5 severities from the official code (pinned commit)')
    add('c101', 'c101', 'CIFAR-10.1 v6')
    add('fractals', 'fractals', '10,000 IFS fractal images 128x128 for PixMix (D-011)')
    return j


def r01b():
    j = []

    def add(name, cache, notes, subset=None, after=None):
        d = {'job_id': f'R01b__{name}', 'type': 'build_cache', 'cache': cache, 'notes': notes}
        if subset:
            d['subset'] = subset
        if after:
            d['after'] = after
        j.append(d)

    add('ext_tin_split', 'ext_tin_split', 'WordNet-disjoint A/B split of Tiny-ImageNet-200 + overlap report (X6b)')
    add('ext_food', 'ext_food', 'Food-disjoint class list (WordNet + manual) and stratified 400/50 + official test (X6a)')
    add('ext_gtsrb', 'ext_gtsrb', 'GTSRB index: train/val split seed 42, labelled test (X6a)')
    add('ext_exdark', 'ext_exdark', 'ExDark Boat/Car/Cat/Dog: lighting type and sigma-hat per image (X12)')
    add('ext_style', 'ext_style', 'STL-10 style pool (9 shared classes), AdaIN weights, 4-pair check grid (X9e)')
    add('ext_cstyle__gtsrb', 'ext_cstyle', 'C-style 15 x 5 corruptions of 1,000 stratified GTSRB test images at 128 px',
        subset='gtsrb', after='R01b__ext_gtsrb')
    add('ext_cstyle__food', 'ext_cstyle', 'C-style 15 x 5 corruptions of 1,000 stratified Food-disjoint test images at 224 px',
        subset='food', after='R01b__ext_food')
    return j


if __name__ == '__main__':
    for name, build in (('R01a', r01a), ('R01b', r01b)):
        jl = build()
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
