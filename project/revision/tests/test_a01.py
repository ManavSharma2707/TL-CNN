"""S10: the image-level analysis jobs (A01): bootstrap ECE and AUROC against the metrics module, job validation, the manifests,
the preflight list, and all three `a01` job kinds through the real runner in SMOKE mode."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import a01jobs, config, jobs, metrics, preflight, stats  # noqa: E402
from smoke_env import make_smoke_env  # noqa: E402


# ------------------------------------------------------------------ bootstrap ECE and AUROC
def _conf_hit(rng, n, with_boundaries=False):
    conf = rng.uniform(0.1, 1.0, n)
    if with_boundaries:
        conf[:6] = [1.0, 1.0, 0.2, 2 / 15, 14 / 15, 0.5]              # on bin edges / at the closed end
    hit = (rng.random(n) < conf).astype(np.float64)
    return conf, hit


@pytest.mark.parametrize('boundaries', [False, True])
def test_ece_boot_point_and_identity_replicate_equal_metrics_ece(boundaries):
    rng = np.random.default_rng(0)
    conf, hit = _conf_hit(rng, 700, boundaries)
    conf2, hit2 = _conf_hit(rng, 700, boundaries)
    c = np.stack([conf, conf2]).astype(np.float32)
    h = np.stack([hit, hit2]).astype(np.float32)
    ident = np.ones((1, 700), dtype=np.float32)                          # every image drawn once = the real data
    reps, point = a01jobs.ece_boot(c, h, ident)
    for u in range(2):
        ref = metrics.ece(c[u].astype(np.float64), h[u].astype(np.float64))
        assert point[u] == pytest.approx(ref, abs=1e-5) and reps[u, 0] == pytest.approx(ref, abs=1e-5)


def test_ece_boot_replicates_match_a_direct_resample():
    rng = np.random.default_rng(1)
    conf, hit = _conf_hit(rng, 500)
    counts = stats.image_counts(rng, 500, 7)
    reps, _p = a01jobs.ece_boot(conf[None].astype(np.float32), hit[None].astype(np.float32), counts)
    for b in range(7):
        idx = np.repeat(np.arange(500), counts[b].astype(int))
        ref = metrics.ece(conf[idx].astype(np.float32).astype(np.float64), hit[idx])
        assert reps[0, b] == pytest.approx(ref, abs=2e-5)


def test_auroc_boot_identity_equals_metrics_auroc_and_handles_ties():
    rng = np.random.default_rng(2)
    s_id = np.round(rng.normal(1.0, 1.0, 300), 1)                          # rounded: many ties
    s_o = np.round(rng.normal(0.0, 1.0, 420), 1)
    ident = a01jobs.auroc_boot(s_id, s_o, np.arange(300)[None].astype(np.int32), np.arange(420)[None].astype(np.int32))
    assert ident[0] == pytest.approx(metrics.auroc(s_id, s_o), abs=1e-12)
    b = a01jobs.auroc_boot(s_id, s_o, rng.integers(0, 300, (5, 300)).astype(np.int32), rng.integers(0, 420, (5, 420)).astype(np.int32))
    assert b.shape == (5,) and (b > 0.5).all()
    assert a01jobs.auroc_boot(s_id, s_id, np.arange(300)[None].astype(np.int32), np.arange(300)[None].astype(np.int32))[0] == pytest.approx(0.5)


def test_auroc_boot_replicate_matches_a_direct_resample():
    rng = np.random.default_rng(3)
    s_id, s_o = rng.normal(1, 1, 120), rng.normal(0, 1, 90)
    ii, io = rng.integers(0, 120, (3, 120)).astype(np.int32), rng.integers(0, 90, (3, 90)).astype(np.int32)
    got = a01jobs.auroc_boot(s_id, s_o, ii, io)
    for b in range(3):
        assert got[b] == pytest.approx(metrics.auroc(s_id[ii[b]], s_o[io[b]]), abs=1e-12)


# ------------------------------------------------------------------------- spec, manifests
def test_a01_job_validation():
    ok = {'job_id': 'x', 'type': 'a01', 'arch': 'mobilevit', 'what': 'hboot'}
    jobs.validate_job(dict(ok))
    jobs.validate_job({**ok, 'B': 50})
    for bad in ({**ok, 'what': 'nope'}, {**ok, 'arch': 'resnet'}, {**ok, 'B': 0}, {**ok, 'B': 2.5}, {**ok, 'extra': 1}):
        with pytest.raises(jobs.JobSpecError):
            jobs.validate_job(bad)
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({k: v for k, v in ok.items() if k != 'what'})


def load(nb):
    return jobs.load_manifest(os.path.join(REV, 'jobs', f'{nb}.jsonl'))


def test_manifests_cover_every_architecture_and_kind():
    seen = set()
    for nb, arch in (('A01a', 'mobilenetv3'), ('A01b', 'shufflenetv2'), ('A01c', 'mobilevit')):
        jl = load(nb)
        assert [j['what'] for j in jl] == ['cells', 'ood', 'hboot'] and {j['arch'] for j in jl} == {arch}
        seen.add(arch)
    assert len(seen) == 3


def test_conditions_of_the_real_run():
    config.SMOKE and pytest.skip('real condition lists only')
    units = a01jobs.unit_conditions()
    assert len(units) == 2 + 75 and units[:2] == ['clean_test', 'jpeg128_pil420_q005']
    cells = a01jobs.cells_conditions()
    assert len(cells) == 182 and not any(c.startswith('ood_') for c in cells) and set(units) <= set(cells)


def test_preflight_lists_the_bank_of_each_architecture():
    names = [r[0] for r in preflight.requirements_for_jobs(load('A01b'))]
    assert any('logit bank of shufflenetv2' in n for n in names) and not any(n.startswith('cifar10') for n in names)


# ------------------------------------------------------------------------- through the runner
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('a01smoke')
    return str(base), make_smoke_env(str(base))


def run_manifest(base, env, work, jl):
    env2 = dict(os.environ)
    env2.update(env, REVCORE_WORK=work, PYTHONPATH=REV)
    mp = os.path.join(base, os.path.basename(work) + '.jsonl')
    open(mp, 'w', newline='\n').write(jobs.dump_manifest(jl))
    code = f"from revcore import runner; r = runner.run({mp!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=env2, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


IDENTITY = {'job_id', 'model_id', 'revcore_sha', 'seed', 'n_images'}
SMOKE_UNITS, SMOKE_CELLS = 2 + 3 * 5, 2 + 3 * 5 + 1          # SMOKE: clean + JPEG q5 + 3 corruptions x 5 severities (+ clean_val)


def test_a01_jobs_run_in_smoke(smoke):
    base, env = smoke
    work = os.path.join(base, 'w_a01')
    arch = 'mobilevit'
    jl = [{'job_id': f'T__{w}', 'type': 'a01', 'arch': arch, 'what': w} for w in ('cells', 'ood', 'hboot')]
    run_manifest(base, env, work, jl)
    out = os.path.join(work, 'out')
    for j in jl:
        assert os.path.exists(os.path.join(out, j['job_id'], 'done.json')), j['job_id']

    cells = pd.read_csv(os.path.join(out, 'T__cells', 'a01_cells.csv'))
    assert IDENTITY <= set(cells.columns) and len(cells) == 6 * SMOKE_CELLS
    assert {'dece_l2', 'aurc', 'acc_cov80', 'ece15', 'adaece15', 'top5'} <= set(cells.columns) and not cells.isna().any().any()
    assert cells.acc.between(0, 100).all() and cells.aurc.between(0, 1).all()

    ood = pd.read_csv(os.path.join(out, 'T__ood', 'a01_ood.csv'))
    assert len(ood) == 6 * 3 * 3 and IDENTITY <= set(ood.columns)
    assert ood.auroc.between(0, 1).all() and ood.fpr95.between(0, 1).all()
    hb = pd.read_csv(os.path.join(out, 'T__ood', 'a01_ood_hboot.csv'))
    assert set(hb.group) == {'c100', 'svhn', 'dtd', 'avg3', 'near', 'far'} and set(hb.score) == {'msp', 'energy'}
    assert (hb.hboot_lo <= hb.hboot_hi).all() and IDENTITY <= set(hb.columns)
    # the point estimate of the 3-source average is the mean of the per-model AUROCs
    m = ood[(ood.score == 'msp')].groupby(['regime', 'model_id']).auroc.mean().groupby('regime').mean()
    r = hb[(hb.score == 'msp') & (hb.group == 'avg3')].iloc[0]
    assert r.mean_pre == pytest.approx(m['pre']) and r.mean_scr == pytest.approx(m['scr'])

    h = pd.read_csv(os.path.join(out, 'T__hboot', 'a01_hboot.csv'))
    assert IDENTITY <= set(h.columns) and not h.drop(columns=['seed']).isna().any().any()
    assert {'acc', 'ece15', 'ce', 'mce', 'rel_mce_meanratio', 'rel_mce_ratiomeans'} == set(h.metric)
    assert len(h[h.metric == 'acc']) == SMOKE_UNITS and len(h[h.metric == 'ce']) == 3
    assert ((h.hboot_lo <= h.estimate) & (h.estimate <= h.hboot_hi)).mean() > 0.9      # the point sits inside its own interval
    # point estimates equal the cells table
    clean = cells[cells.cond_id == 'clean_test'].groupby('regime').acc.mean()
    a = h[(h.metric == 'acc') & (h.unit == 'clean_test')].iloc[0]
    assert a.mean_pre == pytest.approx(clean['pre']) and a.mean_scr == pytest.approx(clean['scr'])
    assert a.estimate == pytest.approx(clean['pre'] - clean['scr'])
    ce = cells[cells.cond_id.str.startswith('c10c_')].assign(g=lambda d: d.cond_id.str.rsplit('_s', n=1).str[0])
    ce_c = 1 - ce.groupby(['regime', 'seed', 'g']).acc.mean() / 100
    mce = ce_c.groupby(['regime', 'seed']).mean().groupby('regime').mean()
    mrow = h[h.metric == 'mce'].iloc[0]
    assert mrow.mean_pre == pytest.approx(mce['pre']) and mrow.mean_scr == pytest.approx(mce['scr'])
    ece = cells[cells.cond_id == 'clean_test'].groupby('regime').ece15.mean()
    erow = h[(h.metric == 'ece15') & (h.unit == 'clean_test')].iloc[0]
    assert erow.mean_pre == pytest.approx(ece['pre'], abs=1e-5) and erow.mean_scr == pytest.approx(ece['scr'], abs=1e-5)

    mc = pd.read_csv(os.path.join(out, 'T__hboot', 'a01_mcnemar.csv'))
    assert set(mc.level) == {'seed', 'fisher'} and mc.p.between(0, 1).all() and IDENTITY <= set(mc.columns)
    assert len(mc[mc.level == 'seed']) == 3 * SMOKE_UNITS
    one = mc[(mc.cond_id == 'clean_test') & (mc.level == 'seed')]
    f = mc[(mc.cond_id == 'clean_test') & (mc.level == 'fisher')].iloc[0]
    assert f.p == pytest.approx(stats.fisher_combine(one.p)) and f.pre_only == one.pre_only.sum()


def test_a01_is_deterministic(smoke):
    base, env = smoke
    jl = [{'job_id': 'D__hboot', 'type': 'a01', 'arch': 'shufflenetv2', 'what': 'hboot'}]
    for k in (1, 2):
        run_manifest(base, env, os.path.join(base, f'w_det{k}'), jl)
    a, b = (pd.read_csv(os.path.join(base, f'w_det{k}', 'out', 'D__hboot', 'a01_hboot.csv')) for k in (1, 2))
    cols = [c for c in a.columns if c not in ('revcore_sha',)]
    pd.testing.assert_frame_equal(a[cols], b[cols])
