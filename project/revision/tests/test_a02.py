"""S11: the image-level jobs of analysis A02 (`a01` job type, kinds curves_core / curves_ext / curves_codec / lowlight):
condition lists, manifests, preflight, and all four kinds through the real runner in SMOKE mode."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import a02jobs, config, jobs, preflight, stats  # noqa: E402
from test_a01 import IDENTITY, run_manifest, smoke  # noqa: E402,F401  (fixture re-used)


def load(nb):
    return jobs.load_manifest(os.path.join(REV, 'jobs', f'{nb}.jsonl'))


def test_manifests_cover_every_architecture_and_kind():
    for nb, arch in (('A02a', 'mobilenetv3'), ('A02b', 'shufflenetv2'), ('A02c', 'mobilevit')):
        jl = load(nb)
        assert [j['what'] for j in jl] == list(a02jobs.WHATS) and {j['arch'] for j in jl} == {arch}


def test_conditions_of_the_real_run():
    config.SMOKE and pytest.skip('real condition lists only')
    assert len(a02jobs.variant_conditions('jpeg128_pil420')) == 44
    assert len(a02jobs.variant_conditions('jpeg32_pil420')) == 44
    assert len(a02jobs.variant_conditions('jpeg128_pil444')) == len(a02jobs.variant_conditions('jpeg128_cv2')) == 11
    for what, n in (('curves_core', 44), ('curves_ext', 66), ('curves_codec', 60)):
        kind, conds = a02jobs.all_conditions(what)
        assert len(conds) == n and len(set(conds)) == n and kind == ('core' if what == 'curves_core' else 'ext')
    core, ext = a02jobs.lowlight_conditions()
    assert len(core) == 30 and len(ext) == 24
    levels = [a02jobs._level_of(c) for c in a02jobs.variant_conditions('jpeg128_pil420')]
    assert levels == sorted(levels) and levels[:3] == [1, 2, 3] and levels[-1] == 100


def test_preflight_lists_core_and_ext_banks_and_the_exdark_index():
    names = [r[0] for r in preflight.requirements_for_jobs(load('A02c'))]
    assert any('logit bank of mobilevit' in n and 'ext5' in n for n in names)
    assert any('exdark4_index.csv' in n for n in names)


def test_a02_jobs_run_in_smoke(smoke):
    base, env = smoke
    work = os.path.join(base, 'w_a02')
    arch = 'mobilenetv3'
    jl = [{'job_id': f'T__{w}', 'type': 'a01', 'arch': arch, 'what': w} for w in a02jobs.WHATS]
    run_manifest(base, env, work, jl)
    out = os.path.join(work, 'out')
    for j in jl:
        assert os.path.exists(os.path.join(out, j['job_id'], 'done.json')), j['job_id']

    cv = pd.read_csv(os.path.join(out, 'T__curves_core', 'a02_curves.csv'))
    assert IDENTITY <= set(cv.columns) and set(cv.variant) == {'jpeg128_pil420'} and len(cv) == 4
    assert ((cv.hboot_lo <= cv.mean_diff + 1e-9) & (cv.mean_diff <= cv.hboot_hi + 1e-9)).mean() >= 0.5
    z = np.load(os.path.join(out, 'T__curves_core', 'a02_dreps_jpeg128_pil420.npz'))
    assert z['d_reps'].shape == (4, 40) and z['acc_pre'].shape == (3, 4) and list(z['seeds']) == [42, 123, 2026]
    # the point estimate of the table equals the mean over seeds of the per-model accuracies
    assert cv.mean_pre.to_numpy() == pytest.approx(z['acc_pre'].mean(0) * 100)
    assert cv.mean_diff.to_numpy() == pytest.approx((z['acc_pre'].mean(0) - z['acc_scr'].mean(0)) * 100)
    # the replicate matrix is the difference of the arm replicates, to float32
    assert z['d_reps'] == pytest.approx(z['pre_reps'] - z['scr_reps'], abs=1e-6)

    ce = pd.read_csv(os.path.join(out, 'T__curves_ext', 'a02_curves.csv'))
    assert set(ce.variant) == {'jpeg32_pil420', 'jpeg128_pil444', 'jpeg128_cv2'} and (ce.n_seeds == 3).all()
    cc = pd.read_csv(os.path.join(out, 'T__curves_codec', 'a02_curves.csv'))
    assert set(cc.variant) == set(a02jobs.CURVE_VARIANTS['curves_codec']) and cc.mean_pre.between(0, 100).all()

    ll = pd.read_csv(os.path.join(out, 'T__lowlight', 'a02_lowlight.csv'))
    assert set(ll.family) == {'ll_add', 'll_pg'} and len(ll) == 4 + 3 and (ll.hboot_lo <= ll.hboot_hi).all()
    mc = pd.read_csv(os.path.join(out, 'T__lowlight', 'a02_lowlight_mcnemar.csv'))
    assert set(mc.level) == {'seed', 'fisher'} and mc.p.between(0, 1).all() and len(mc[mc.level == 'seed']) == 3 * 7
    one = mc[(mc.cond_id == ll.cond_id[0]) & (mc.level == 'seed')]
    f = mc[(mc.cond_id == ll.cond_id[0]) & (mc.level == 'fisher')].iloc[0]
    assert f.p == pytest.approx(stats.fisher_combine(one.p))
    ex = pd.read_csv(os.path.join(out, 'T__lowlight', 'a02_exdark.csv'))
    assert ex.iloc[0].group_type == 'all' and ex.iloc[0].n == 160 and {'light', 'sigma_quartile'} <= set(ex.group_type)
    pm = pd.read_csv(os.path.join(out, 'T__lowlight', 'a02_exdark_models.csv'))
    assert len(pm) == 6 * len(ex)


def test_a02_is_deterministic(smoke):
    base, env = smoke
    jl = [{'job_id': 'D__c', 'type': 'a01', 'arch': 'mobilevit', 'what': 'curves_codec'}]
    for k in (1, 2):
        run_manifest(base, env, os.path.join(base, f'w_det02_{k}'), jl)
    a, b = (pd.read_csv(os.path.join(base, f'w_det02_{k}', 'out', 'D__c', 'a02_curves.csv')) for k in (1, 2))
    pd.testing.assert_frame_equal(a.drop(columns=['revcore_sha']), b.drop(columns=['revcore_sha']))
