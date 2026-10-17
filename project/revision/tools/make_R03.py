"""Generate the S03 manifests: R03a / R03b / R03c (logit banks of the X1 core grid: `core` profile for
all 20 models of an architecture, `extended` for the ext5 seeds, `mcdrop` for MobileNetV3) and R07c
(`core` profile for the X7 long-scratch models, decision D-039: a separate manifest instead of extra jobs in
R07b, so the finished R07b keeps one revcore_sha).
usage: python tools/make_R03.py

Models are the registry ids `c10__<arch>__<pre|scr>__s<seed>__<variant>`; the checkpoints come from the
training notebooks' outputs (attached as inputs), including the three phase0 seeds that R02a/b/c imported.
The model order below fixes the K axis of every bank file.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import jobs  # noqa: E402
from revcore.config import ARCH_SHORT, CORE10, EXT5, SEC3  # noqa: E402

REGIMES = ('pre', 'scr')


def model_ids(arch, seeds, variant='base', regimes=REGIMES):
    return [jobs.model_id('c10', arch, r, s, variant) for s in seeds for r in regimes]


def bank_job(nb, arch, models, profile, tag, passes=0, notes=''):
    j = {'job_id': f'{nb}__bank__{ARCH_SHORT[arch]}__{tag}', 'type': 'bank', 'arch': arch, 'models': models,
         'profile': profile, 'notes': notes}
    if passes:
        j['mcdrop_passes'] = passes
    return j


def build():
    m = {}
    for nb, arch, with_mc in (('R03a', 'mobilenetv3', True), ('R03b', 'shufflenetv2', False),
                              ('R03c', 'mobilevit', False)):
        out = [bank_job(nb, arch, model_ids(arch, CORE10), 'core', 'core',
                        notes='X1/X3/X12 core profile, all 20 models of the architecture'),
               bank_job(nb, arch, model_ids(arch, EXT5), 'extended', 'ext',
                        notes='X4/X5/X12 extended profile, ext5 seeds (10 models)')]
        if with_mc:
            out.append(bank_job(nb, arch, model_ids(arch, CORE10), 'mcdrop', 'mcdrop', passes=20,
                                notes='X11 MC dropout (20 passes), MobileNetV3 only: the other architectures have no Dropout'))
        m[nb] = out
    m['R07c'] = [bank_job('R07c', a, model_ids(a, seeds, 'long60', ('scr',)), 'core', 'long60',
                          notes='X7 long scratch models (60 epochs), full core bank')
                 for a, seeds in (('mobilenetv3', SEC3), ('shufflenetv2', SEC3), ('mobilevit', (42, 123)))]
    return m


if __name__ == '__main__':
    for name, jl in build().items():
        path = os.path.join(REV, 'jobs', f'{name}.jsonl')
        with open(path, 'w', newline='\n') as f:
            f.write(jobs.dump_manifest(jl))
        print(f'wrote {path}: {len(jl)} jobs')
