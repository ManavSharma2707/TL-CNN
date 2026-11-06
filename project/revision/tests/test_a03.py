"""S12: the calibration job (X11) of the logit bank, through the real runner in SMOKE mode, and its building blocks."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import a03jobs, config, jobs, metrics, preflight  # noqa: E402
from test_a01 import IDENTITY, run_manifest, smoke  # noqa: E402,F401


def load(nb):
    return jobs.load_manifest(os.path.join(REV, 'jobs', f'{nb}.jsonl'))


def test_manifests_and_preflight():
    for nb, arch in (('A03a', 'mobilenetv3'), ('A03b', 'shufflenetv2'), ('A03c', 'mobilevit')):
        jl = load(nb)
        assert [j['what'] for j in jl] == ['calibration'] and jl[0]['arch'] == arch
    names = [r[0] for r in preflight.requirements_for_jobs(load('A03a'))]
    assert any('logit bank of mobilenetv3' in n for n in names)


def test_cells_of_the_real_run():
    config.SMOKE and pytest.skip('real condition lists only')
    g = a03jobs.cell_groups()
    assert len(g['corr']) == 75 and len(g['jpeg']) == 4 and len(g['lowlight']) == 4 and g['clean'] == ['clean_test']
    assert len(a03jobs.conditions()) == 84 and len(a03jobs.mcdrop_conditions()) == 35


def test_calibration_runs_in_smoke(smoke):
    base, env = smoke
    work = os.path.join(base, 'w_a03')
    jl = [{'job_id': 'T__cal_mobilenetv3', 'type': 'a01', 'arch': 'mobilenetv3', 'what': 'calibration'}]
    run_manifest(base, env, work, jl)
    out = os.path.join(work, 'out')
    cells = pd.read_csv(os.path.join(out, 'T__cal_mobilenetv3', 'a03_cells.csv'))
    assert IDENTITY <= set(cells.columns) and {'uncal', 'ts_clean', 'ts_oracle', 'ts_loco', 'ens10', 'mcdrop'} <= set(cells.method)
    # ts_loco only on the CIFAR-10-C cells; the temperatures are positive; metrics are finite and in range
    assert cells[cells.method == 'ts_loco'].cond_id.str.startswith('c10c_').all()
    ts = cells[cells.method.isin(['ts_clean', 'ts_oracle', 'ts_loco'])]
    assert (ts['T'] > 0).all() and cells.ece15.between(0, 1).all() and cells.nll.gt(0).all()
    # temperature scaling never changes the accuracy
    u = cells[cells.method == 'uncal'].set_index(['model_id', 'cond_id'])
    t = cells[cells.method == 'ts_clean'].set_index(['model_id', 'cond_id'])
    assert (u.acc == t.loc[u.index].acc).all()
    g = pd.read_csv(os.path.join(out, 'T__cal_mobilenetv3', 'a03_gaps.csv'))
    assert {'ece15', 'nll', 'conf_wrong'} == set(g.metric) and {'corr', 'jpeg', 'lowlight', 'clean'} == set(g.group)
    assert (g.hboot_lo <= g.hboot_hi).all() and not g.mean_diff.isna().all()
    # the point estimate of the uncalibrated ECE gap over the corrupted cells equals the cells table
    c = cells[(cells.method == 'uncal') & cells.cond_id.str.startswith('c10c_')].groupby(['regime', 'seed']).ece15.mean().groupby('regime').mean()
    r = g[(g.method == 'uncal') & (g.metric == 'ece15') & (g.group == 'corr')].iloc[0]
    assert r.mean_pre == pytest.approx(c['pre'], abs=1e-5) and r.mean_scr == pytest.approx(c['scr'], abs=1e-5)
    rel = pd.read_csv(os.path.join(out, 'T__cal_mobilenetv3', 'a03_reliability.csv'))
    n_per = rel.groupby(['regime', 'method', 'cond_id']).n.sum()
    assert (n_per == np.where(n_per.index.get_level_values('method') == 'ens10', 160, 3 * 160)).all()   # every image once per member
    work2 = os.path.join(base, 'w_a03b')
    run_manifest(base, env, work2, [{'job_id': 'T__cal_shufflenetv2', 'type': 'a01', 'arch': 'shufflenetv2', 'what': 'calibration'}])
    sh = pd.read_csv(os.path.join(work2, 'out', 'T__cal_shufflenetv2', 'a03_cells.csv'))
    assert 'mcdrop' not in set(sh.method)                                   # only MobileNetV3 has dropout (B4)


def test_ensemble_of_one_member_equals_the_member():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(50, 10))
    assert metrics.ensemble_probs([z]) == pytest.approx(metrics.softmax(z))
