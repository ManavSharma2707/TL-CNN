"""Generate the S10 manifests: A01a / A01b / A01c, the image-level analysis A01 (X1-X3) of the core logit bank of one architecture
(CPU notebooks; the bank is the R03 output).
usage: python tools/make_S10.py

Per architecture three jobs, built as three notebooks (shards 1-3 of the manifest, dealt round-robin):
  shard 1  `cells`   every core condition x 20 models: the full metric set (incl. debiased ECE, AURC, accuracy at 80 % coverage)
  shard 2  `ood`     X3: MSP / energy / max-logit AUROC, AUPR, FPR@95 against CIFAR-100, SVHN, DTD, hierarchical bootstrap (B = 10,000)
  shard 3  `hboot`   X2: hierarchical (seed x image) bootstrap, B = 10,000, of the pretrained - scratch difference of clean accuracy,
                     JPEG-q5 accuracy, the 75 corruption cells, per-corruption error, mCE, both relative mCEs and ECE;
                     exact McNemar per seed + Fisher combination for the same conditions
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT  # noqa: E402

NOTEBOOKS = {'A01a': 'mobilenetv3', 'A01b': 'shufflenetv2', 'A01c': 'mobilevit'}
WHATS = ('cells', 'ood', 'hboot')


def build():
    return {nb: [{'job_id': f'{nb}__a01__{ARCH_SHORT[arch]}__{what}', 'type': 'a01', 'arch': arch, 'what': what}
                 for what in WHATS] for nb, arch in NOTEBOOKS.items()}


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
