"""End-to-end SMOKE runs of every S00 job type through the real runner (CPU, synthetic
CIFAR, random phase0-format checkpoints), executed in a subprocess like a notebook would."""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))
from smoke_env import make_smoke_env  # noqa: E402

R00 = os.path.join(REV, 'jobs', 'R00.jsonl')


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('smoke')
    env = make_smoke_env(str(base))
    return str(base), env


def _run(base, env, manifest, extra_env=None, expect_ok=True):
    e = dict(os.environ)
    e.update(env)
    e['PYTHONPATH'] = REV
    e.update(extra_env or {})
    code = f"from revcore import runner; r = runner.run({manifest!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=e, capture_output=True, text=True)
    if expect_ok:
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def _done(env, job_id):
    p = os.path.join(env['REVCORE_WORK'], 'out', job_id, 'done.json')
    return json.load(open(p)) if os.path.exists(p) else None


def test_r00_manifest_smoke_subset(smoke):
    base, env = smoke
    p = _run(base, env, R00)
    ids = ['R00__import_check', 'R00__weights_export', 'R00__gate_eval__mnv3__scr__s42',
           'R00__gate_train__mnv3__pre__s42__r0', 'R00__gate_train__mnv3__pre__s42__r1',
           'R00__timing__mnv3__scr__128']
    for i in ids:
        d = _done(env, i)
        assert d is not None, f'{i} not done\n{p.stdout[-2500:]}'
        assert d['revcore_sha'] and d['spec']['job_id'] == i and d['wall_s'] >= 0
    # gate_eval: rows carry the mandatory identity columns; reeval is exactly identical
    g = _done(env, 'R00__gate_eval__mnv3__scr__s42')
    assert g['summary']['reeval_identical'] is True
    gate = pd.read_csv(os.path.join(env['REVCORE_WORK'], 'out', 'R00__gate_eval__mnv3__scr__s42', 'gate.csv'))
    for col in ('job_id', 'model_id', 'revcore_sha', 'seed', 'n_images', 'metric', 'v1_value',
                'revcore_value', 'abs_diff', 'tolerance', 'pass'):
        assert col in gate.columns
    assert set(gate.metric) >= {'clean_top1', 'jpeg_q5_acc'} and (gate.n_images == 256).all()
    # random weights cannot satisfy the real v1 numbers -> the gate machinery must say so
    assert g['summary']['gate_pass'] is False
    # determinism between repeat 0 and repeat 1 on CPU: bitwise identical
    r1 = _done(env, 'R00__gate_train__mnv3__pre__s42__r1')
    assert r1['summary']['max_abs_weight_diff_vs_repeat0'] == 0.0
    assert r1['summary']['bitwise_identical_to_repeat0'] is True
    # summary tables aggregated
    summ = os.path.join(env['REVCORE_WORK'], 'summary')
    assert {'gate.csv', 'determinism.csv', 'timing.csv', 'import_check.csv'} <= set(os.listdir(summ))
    t = pd.read_csv(os.path.join(summ, 'timing.csv'))
    assert set(t.phase) == {'train_epoch', 'eval_10k', 'bank_cond'}
    assert 'GATE FAILED' in open(os.path.join(env['REVCORE_WORK'], 'run_log.txt')).read()

    # resumability: a second run skips everything that is done
    p2 = _run(base, env, R00)
    log = open(os.path.join(env['REVCORE_WORK'], 'run_log.txt')).read()
    assert log.count('SKIP R00__gate_eval__mnv3__scr__s42') >= 1
    assert "'done': []" in p2.stdout


@pytest.mark.parametrize('job', [
    {'job_id': 'T__food', 'type': 'timing', 'arch': 'mobilenetv3', 'regime': 'scratch', 'epochs': 1,
     'img_size': 224, 'synthetic': True, 'src_size': 224, 'num_classes': 101, 'n_images': 64},
    {'job_id': 'T__tin', 'type': 'timing', 'arch': 'shufflenetv2', 'regime': 'scratch', 'epochs': 1,
     'img_size': 128, 'synthetic': True, 'src_size': 64, 'num_classes': 200, 'n_images': 64}])
def test_synthetic_timing_jobs(smoke, tmp_path, job):
    base, env = smoke
    m = tmp_path / 'm.jsonl'
    m.write_text(json.dumps(job))
    env2 = dict(env, REVCORE_WORK=os.path.join(base, 'work_syn_' + job['job_id']))
    _run(base, env2, str(m))
    assert _done(env2, job['job_id'])['summary']['train_images_per_s'] > 0


def test_time_budget_stops_new_jobs(smoke, tmp_path):
    base, env = smoke
    env2 = dict(env, REVCORE_WORK=os.path.join(base, 'work_budget'))
    p = _run(base, env2, R00, extra_env={'TIME_BUDGET_H': '0.0'})
    assert "'done': []" in p.stdout and 'not_started' in p.stdout
    assert 'TIME BUDGET reached' in open(os.path.join(env2['REVCORE_WORK'], 'run_log.txt')).read()


def test_gate_train_pass_logic(smoke, tmp_path):
    """With loose tolerances the gate machinery reports a pass (mid-job resume itself is
    covered by test_bit_identity.py::test_resume_mechanics)."""
    base, env = smoke
    env2 = dict(env, REVCORE_WORK=os.path.join(base, 'work_mid'))
    job = {'job_id': 'G__r0', 'type': 'gate_train', 'arch': 'shufflenetv2', 'regime': 'scratch',
           'seed': 1, 'repeat': 0, 'expected': {'clean_top1': 10.0, 'jpeg_q5_acc': 10.0},
           'tolerances': {'clean_top1': 100.0, 'jpeg_q5_acc': 100.0}}
    m = tmp_path / 'mid.jsonl'
    m.write_text(json.dumps(job))
    _run(base, env2, str(m))
    assert _done(env2, 'G__r0')['summary']['gate_pass'] is True


def test_failed_job_is_loud(smoke, tmp_path):
    base, env = smoke
    env2 = dict(env, REVCORE_WORK=os.path.join(base, 'work_fail'))
    job = {'job_id': 'F__gate', 'type': 'gate_eval', 'arch': 'mobilenetv3', 'regime': 'scratch',
           'seed': 7, 'ckpt_name': 'base_mobilenetv3_scratch_7.pt', 'conditions': ['clean_test'],
           'expected': {'clean_top1': 1.0}, 'tolerance': 0.01}
    m = tmp_path / 'f.jsonl'
    m.write_text(json.dumps(job))
    p = _run(base, env2, str(m), expect_ok=False)
    assert p.returncode != 0 and 'JobsFailed' in p.stderr
    assert not os.path.exists(os.path.join(env2['REVCORE_WORK'], 'out', 'F__gate', 'done.json'))
    assert os.path.exists(os.path.join(env2['REVCORE_WORK'], 'out', 'F__gate', 'error.txt'))


@pytest.mark.skipif(os.environ.get('REVCORE_TEST_NET', '1') != '1', reason='network test disabled')
def test_weights_export_job(smoke, tmp_path):
    base, env = smoke
    env2 = dict(env, REVCORE_WORK=os.path.join(base, 'work_w'), REVCORE_ALLOW_DOWNLOAD='1')
    job = {'job_id': 'W__export', 'type': 'weights_export', 'archs': ['shufflenetv2']}
    m = tmp_path / 'w.jsonl'
    m.write_text(json.dumps(job))
    try:
        _run(base, env2, str(m))
    except AssertionError as e:
        if 'urlopen' in str(e) or 'Connection' in str(e):
            pytest.skip('network unavailable')
        raise
    wd = os.path.join(env2['REVCORE_WORK'], 'weights')
    assert os.path.exists(os.path.join(wd, 'imagenet__shufflenetv2.pt'))
    man = json.load(open(os.path.join(wd, 'weights_manifest.json')))
    assert man[0]['sha256'] and man[0]['tag'].startswith('torchvision:')
    assert _done(env2, 'W__export')['summary']['archs'] == ['shufflenetv2']
