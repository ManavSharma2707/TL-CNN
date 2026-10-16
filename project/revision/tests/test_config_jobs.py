"""Input discovery (N1/F11 collisions), job spec validation and preflight."""
import json
import os

import pytest

from revcore import config, jobs, preflight


def _mk(root, *parts):
    p = os.path.join(root, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def test_find_input_collisions(tmp_path, monkeypatch):
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    c10 = _mk(str(tmp_path), 'the-cifar-10-dataset', 'cifar-10-batches-py')
    _mk(str(tmp_path), 'cifar-10-c', 'CIFAR-10-C')
    tin = _mk(str(tmp_path), 'tiny-imagenet')
    tinc = _mk(str(tmp_path), 'tiny-imagenet-c')
    got = config.find_input('cifar-10', aliases=('cifar10',), exclude=('cifar-10-c', 'cifar10-c'),
                            must_contain='cifar-10-batches-py')
    assert got == os.path.join(str(tmp_path), 'the-cifar-10-dataset')
    assert config.find_input('tiny-imagenet', exclude=('tiny-imagenet-c',)) == tin
    assert config.find_input('tiny-imagenet-c') == tinc
    with pytest.raises(config.InputNotFound):          # ambiguous without the exclusion rule
        config.find_input('tiny-imagenet')
    with pytest.raises(config.InputNotFound):
        config.find_input('gtsrb')
    assert config.find_input('gtsrb', required=False) is None
    assert c10  # silence


def test_find_input_nested_duplicate(tmp_path, monkeypatch):
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    _mk(str(tmp_path), 'tlcnn-weights', 'tlcnn-weights')
    assert config.find_input('tlcnn-weights') == os.path.join(str(tmp_path), 'tlcnn-weights')


def test_find_files_recursive(tmp_path, monkeypatch):
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    d = _mk(str(tmp_path), 'a', 'b')
    open(os.path.join(d, 'base_x.pt'), 'w').close()
    assert [os.path.basename(f) for f in config.find_files('base_x.pt')] == ['base_x.pt']


def test_job_validation():
    ok = {'job_id': 'a', 'type': 'weights_export', 'archs': ['mobilenetv3']}
    assert jobs.validate_job(ok)
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({**ok, 'bogus': 1})
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({'job_id': 'a', 'type': 'weights_export'})
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({'job_id': 'a', 'type': 'nope'})


def test_r00_manifest_valid():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'jobs', 'R00.jsonl')
    js = jobs.load_manifest(path)
    assert len(js) == len({j['job_id'] for j in js})
    ge = [j for j in js if j['type'] == 'gate_eval']
    assert len(ge) == 18 and sum(bool(j.get('reeval')) for j in ge) == 1
    assert all(j['tolerance'] == 0.01 for j in ge)
    gt = [j for j in js if j['type'] == 'gate_train']
    assert [j['repeat'] for j in gt] == [0, 1, 0] and gt[1]['after'] == gt[0]['job_id']


def test_model_id_convention():
    assert jobs.model_id('c10', 'mobilenetv3', 'pretrained', 42) == 'c10__mnv3__pre__s42__base'
    assert jobs.model_id('c10', 'mobilevit', 'scratch', 0, 'long60') == 'c10__mvit__scr__s0__long60'


def test_preflight_reports_everything_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path / 'empty'))
    js = [{'job_id': 'x', 'type': 'gate_eval', 'ckpt_name': 'base_mobilenetv3_scratch_42.pt'}]
    with pytest.raises(preflight.MissingInputs) as e:
        preflight.check(preflight.requirements_for_jobs(js))
    msg = str(e.value)
    assert 'cifar10' in msg and 'phase0' in msg and 'produced by' in msg
