"""Generate the S11 manifests: A02a / A02b / A02c, the image-level analysis A02 (X4, X5, X12) of the logit banks of one architecture
(CPU notebooks; the banks are the R03 outputs, core and extended). Job type `a01` (bank-level analysis), see revcore/a02jobs.py.
usage: python tools/make_S11.py

Per architecture four jobs, built as four notebooks (shards 1-4 of the manifest, dealt round-robin):
  shard 1  `curves_core`   X4: 44-level JPEG curve at 128 px, 20 core models, hierarchical bootstrap B = 10,000
  shard 2  `curves_ext`    X4: native-32 JPEG (44 levels), 4:4:4 and OpenCV JPEG (11 levels each), 10 ext5 models
  shard 3  `curves_codec`  X5: MJPEG, WebP, H.264, H.265 at 128 and native 32 px, 10 ext5 models
  shard 4  `lowlight`      X12: 30 additive + 24 Poisson-Gaussian low-light cells and ExDark strata, McNemar-Fisher
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT  # noqa: E402

NOTEBOOKS = {'A02a': 'mobilenetv3', 'A02b': 'shufflenetv2', 'A02c': 'mobilevit'}
WHATS = ('curves_core', 'curves_ext', 'curves_codec', 'lowlight')


def build():
    return {nb: [{'job_id': f'{nb}__a01__{ARCH_SHORT[arch]}__{what}', 'type': 'a01', 'arch': arch, 'what': what}
                 for what in WHATS] for nb, arch in NOTEBOOKS.items()}


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline=chr(10)) as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
