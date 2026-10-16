"""Build a self-made smoke environment: synthetic CIFAR-10, 18 random phase0-format
checkpoints and the env vars that make revcore run in REVCORE_SMOKE=1 mode.
Used by tests/test_jobs_smoke.py and tools/check_selfcontained.py.

usage (library): env = make_smoke_env(tmp_dir) -> dict of environment variables
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)


def make_smoke_env(base, repo_on_path=True):
    """Creates <base>/input (cifar + phase0 dirs) and <base>/work; returns env vars dict.
    Runs inside a subprocess-free context: imports revcore from the repo only to *create*
    the fake data; the notebook run itself never needs the repo."""
    if repo_on_path and REV not in sys.path:
        sys.path.insert(0, REV)
    from revcore import data, models, config
    ARCHS, REGIMES = config.ARCHS, config.REGIMES

    inp = os.path.join(base, 'input')
    cifar = os.path.join(inp, 'cifar-10-smoke')
    data.make_synthetic_cifar10(cifar, n_train=1024, n_test=256, seed=0)
    ph = os.path.join(inp, 'phase0-smoke')
    os.makedirs(ph, exist_ok=True)
    for arch in ARCHS:
        for regime in REGIMES:
            for seed in (42, 123, 2026):
                torch.manual_seed(seed)
                m = models.build_model(arch, pretrained=False)
                torch.save({'best_model': m.state_dict(), 'model': m.state_dict(), 'epoch': 11},
                           os.path.join(ph, f'base_{arch}_{regime}_{seed}.pt'))
    return {'REVCORE_SMOKE': '1', 'REVCORE_INPUT': inp, 'REVCORE_WORK': os.path.join(base, 'work')}
