"""Generate the S12 manifests: A03a / A03b / A03c, the image-level calibration analysis (X11) of the core logit bank of one architecture
(CPU notebooks; the bank is the R03 output; MobileNetV3 also reads the MC-dropout files). Job type `a01`, kind `calibration`,
see revcore/a03jobs.py.   usage: python tools/make_S12.py
One job per architecture and notebook.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT  # noqa: E402

NOTEBOOKS = {'A03a': 'mobilenetv3', 'A03b': 'shufflenetv2', 'A03c': 'mobilevit'}


def build():
    return {nb: [{'job_id': f'{nb}__a01__{ARCH_SHORT[arch]}__calibration', 'type': 'a01', 'arch': arch, 'what': 'calibration'}]
            for nb, arch in NOTEBOOKS.items()}


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline=chr(10)) as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
