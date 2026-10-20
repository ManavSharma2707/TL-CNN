"""The dataset-check notebook script on fake attached datasets: a complete one passes, an incomplete one fails loudly."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(TESTS), 'tools'))
import make_dataset_check as M  # noqa: E402


def run(specs, inp):
    code = M.SCRIPT % {'specs': json.dumps(specs)}
    env = dict(os.environ, CHECK_INPUT=str(inp))
    return subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)


def bank_tree(root, models, conds, drop=None, bad_models=False):
    d = root / 'tlcnn-out-r03x' / 'bank' / 'mobilenetv3'
    d.mkdir(parents=True)
    (root / 'tlcnn-out-r03x' / 'out' / 'JOB').mkdir(parents=True)
    (root / 'tlcnn-out-r03x' / 'out' / 'JOB' / 'done.json').write_text('{}')
    for c in conds:
        if c == drop:
            continue
        ids = models[:-1] if (bad_models and c == conds[0]) else models
        np.savez(d / f'{c}.npz', logits=np.zeros((len(ids), 4, 10), np.float16), labels=np.zeros(4, np.int16),
                 model_ids=np.array(ids))


SPEC = {'tlcnn-out-r03x': {'kind': 'bank', 'banks': [{'job': 'JOB', 'arch': 'mobilenetv3', 'models': ['m1', 'm2'],
                                                      'files': ['a', 'b', 'c'], 'mc': False}]}}


def test_complete_bank_dataset_passes(tmp_path):
    bank_tree(tmp_path, ['m1', 'm2'], ['a', 'b', 'c'])
    p = run(SPEC, tmp_path)
    assert p.returncode == 0 and 'DATASET-CHECK-OK' in p.stdout, p.stdout + p.stderr


def test_missing_file_wrong_model_list_and_missing_dataset_fail(tmp_path):
    bank_tree(tmp_path, ['m1', 'm2'], ['a', 'b', 'c'], drop='b', bad_models=True)
    p = run(SPEC, tmp_path)
    assert p.returncode != 0 and '1 of 3 bank files missing' in p.stderr and 'wrong model list' in p.stderr
    p = run({'tlcnn-out-r03y': SPEC['tlcnn-out-r03x']}, tmp_path)
    assert p.returncode != 0 and 'expected exactly one attached dataset' in p.stderr


def test_weights_kind_requires_loadable_state_dicts(tmp_path):
    d = tmp_path / 'tlcnn-weights'
    d.mkdir()
    for a in ('mobilenetv3', 'shufflenetv2', 'mobilevit'):
        torch.save({f'k{i}': torch.zeros(1) for i in range(12)}, d / f'imagenet__{a}.pt')
    spec = {'tlcnn-weights': M.spec_for('tlcnn-weights')}
    assert run(spec, tmp_path).returncode == 0
    torch.save({'a': torch.zeros(1)}, d / 'imagenet__mobilevit.pt')
    assert run(spec, tmp_path).returncode != 0


@pytest.mark.parametrize('frag', ['tlcnn-weights', 'tlcnn-cache-c10', 'tlcnn-cache-ext', 'tlcnn-out-r02a', 'tlcnn-out-r02b',
                                  'tlcnn-out-r02c-s1', 'tlcnn-out-r02c-s2', 'tlcnn-out-r07a', 'tlcnn-out-r07b',
                                  'tlcnn-out-r03a', 'tlcnn-out-r03b', 'tlcnn-out-r03c-s1', 'tlcnn-out-r03c-s2', 'tlcnn-out-r07c'])
def test_every_dataset_has_a_spec_from_the_manifests(frag):
    s = M.spec_for(frag)
    assert s['kind'] in ('files', 'cache', 'ext', 'train', 'bank')
    if s['kind'] == 'bank':
        assert all(b['files'] and b['models'] for b in s['banks'])
