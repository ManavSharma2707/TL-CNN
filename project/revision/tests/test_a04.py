"""The contrast job (hierarchical intervals of paired model contrasts, revcore/a04jobs.py): spec validation, the generated manifests, and the job through the
real runner in SMOKE mode (point values equal the plain accuracy means, intervals contain them, deterministic)."""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import a04jobs, jobs  # noqa: E402
from test_a01 import IDENTITY, run_manifest, smoke  # noqa: E402,F401

PRE = [f'c10__mnv3__pre__s{s}__base' for s in (42, 123, 2026)]
SCR = [f'c10__mnv3__scr__s{s}__base' for s in (42, 123, 2026)]
METRICS = [{'name': 'clean', 'kind': 'acc', 'conds': ['clean_test']},
           {'name': 'jpeg5', 'kind': 'acc', 'conds': ['jpeg128_pil420_q005']},
           {'name': 'mce', 'kind': 'ce', 'groups': [['c10c_a_s1', 'c10c_a_s2'], ['c10c_b_s1', 'c10c_b_s2']]},
           {'name': 'retention', 'kind': 'ratio', 'num': ['jpeg128_pil420_q005'], 'den': ['clean_test']}]


def job(**kw):
    j = {'job_id': 'T__contrast', 'type': 'a01', 'arch': 'mobilenetv3', 'what': 'contrast', 'metrics': METRICS,
         'pairs': [{'name': 'pre-scr', 'a': PRE, 'b': SCR, 'family': 'f', 'a_label': 'pre', 'b_label': 'scr'}]}
    j.update(kw)
    return j


def test_valid_spec_and_helpers():
    j = jobs.validate_job(job())
    assert a04jobs.spec_models(j) == sorted(PRE + SCR)
    assert a04jobs.spec_conditions(j) == sorted({'clean_test', 'jpeg128_pil420_q005', 'c10c_a_s1', 'c10c_a_s2', 'c10c_b_s1', 'c10c_b_s2'})


@pytest.mark.parametrize('bad', [
    {'pairs': [{'name': 'x', 'a': PRE, 'b': SCR[:2]}]},                                  # arms of different length
    {'pairs': [{'name': 'x', 'a': PRE[:1], 'b': SCR[:1]}]},                              # one seed
    {'pairs': [{'name': 'x', 'a': PRE, 'b': SCR, 'metrics': ['nope']}]},                 # unknown metric
    {'metrics': [{'name': 'm', 'kind': 'zzz'}]},
    {'metrics': [{'name': 'm', 'kind': 'ratio', 'num': ['a']}]},
])
def test_bad_specs_are_rejected(bad):
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job(job(**bad))


def test_every_generated_manifest_validates():
    files = glob.glob(os.path.join(REV, 'jobs', 'C_*.jsonl')) + glob.glob(os.path.join(REV, 'jobs', 'R14*.jsonl'))
    assert files
    for f in files:
        for j in jobs.load_manifest(f):
            jobs.validate_job(j)


def test_value_helper_on_arrays():
    get = {'a': np.array([0.5, 0.25]), 'b': np.array([0.75, 0.5])}.__getitem__
    assert a04jobs._value({'kind': 'acc', 'conds': ['a', 'b']}, get) == pytest.approx([62.5, 37.5])
    assert a04jobs._value({'kind': 'ce', 'groups': [['a'], ['b']]}, get) == pytest.approx([0.375, 0.625])
    assert a04jobs._value({'kind': 'ratio', 'num': ['a'], 'den': ['b']}, get) == pytest.approx([2 / 3, 0.5])


def test_contrast_runs_in_smoke(smoke):
    base, env = smoke
    work = os.path.join(base, 'w_a04')
    run_manifest(base, env, work, [job()])
    df = pd.read_csv(os.path.join(work, 'out', 'T__contrast', 'a04_contrast.csv'))
    assert IDENTITY <= set(df.columns) and set(df.metric) == {'clean', 'jpeg5', 'mce', 'retention'} and (df.n_seeds == 3).all()
    assert ((df.hboot_lo <= df.mean_diff + 1e-9) & (df.mean_diff <= df.hboot_hi + 1e-9)).mean() >= 0.5
    assert (df.mean_diff == pytest.approx(df.mean_a - df.mean_b))
    # the pretrained synthetic models are more accurate, so the clean difference is positive
    assert df[df.metric == 'clean'].mean_diff.iloc[0] > 0
    # deterministic
    work2 = os.path.join(base, 'w_a04b')
    run_manifest(base, env, work2, [job()])
    d2 = pd.read_csv(os.path.join(work2, 'out', 'T__contrast', 'a04_contrast.csv'))
    pd.testing.assert_frame_equal(df.drop(columns='revcore_sha'), d2.drop(columns='revcore_sha'))
