"""S03: the `bank` job type -- schema, the R03 / R07c manifests, the preflight, and real runs of the
runner in SMOKE mode (synthetic CIFAR, random stand-in models, in-process tiny caches), executed in a
subprocess exactly like a notebook."""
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
from smoke_env import make_smoke_env  # noqa: E402

from revcore import codecs, config, evalbank, jobs, preflight  # noqa: E402

JOBS = os.path.join(REV, 'jobs')


def _have_ffmpeg():
    try:
        codecs.find_ffmpeg()
        return True
    except codecs.CodecError:
        return False


def _job(**kw):
    ids = [f'c10__mnv3__{r}__s{s}__base' for s in (1, 2) for r in ('pre', 'scr')]
    base = {'job_id': 'T__bank', 'type': 'bank', 'arch': 'mobilenetv3', 'models': ids, 'profile': 'core'}
    base.update(kw)
    return base


# ------------------------------------------------------------------------------ schema
def test_valid_bank_job_roundtrips_through_the_manifest(tmp_path):
    p = tmp_path / 'm.jsonl'
    p.write_text(jobs.dump_manifest([_job(), _job(job_id='T__mc', profile='mcdrop', mcdrop_passes=20, amp=False)]))
    loaded = jobs.load_manifest(str(p))
    assert [j['type'] for j in loaded] == ['bank', 'bank'] and loaded[1]['mcdrop_passes'] == 20


@pytest.mark.parametrize('bad,msg', [
    (dict(profile='xfer'), 'profile'),
    (dict(profile='nope'), 'profile'),
    (dict(arch='resnet'), 'arch'),
    (dict(models=[]), 'non-empty'),
    (dict(models=['c10__mnv3__pre__s1__base', 'c10__mnv3__pre__s1__base']), 'distinct'),
    (dict(models=['c10__shuf__pre__s1__base']), 'not a mobilenetv3 model id'),
    (dict(models=['c10__mnv3__pre__1__base']), 'model id'),
    (dict(profile='mcdrop'), 'mcdrop_passes'),
    (dict(mcdrop_passes=20), 'mcdrop_passes'),
    (dict(profile='mcdrop', mcdrop_passes=-1), 'non-negative'),
    (dict(bogus=1), 'unknown keys'),
])
def test_invalid_bank_jobs_are_rejected(bad, msg):
    with pytest.raises(jobs.JobSpecError, match=msg):
        jobs.validate_job(_job(**bad))


# --------------------------------------------------------------------------- manifests
def test_r03_manifests_cover_the_x1_grid_exactly():
    from revcore.conditions import PROFILES
    core10, ext5 = config.CORE10, config.EXT5
    for nb, arch in (('R03a', 'mobilenetv3'), ('R03b', 'shufflenetv2'), ('R03c', 'mobilevit')):
        js = jobs.load_manifest(os.path.join(JOBS, f'{nb}.jsonl'))
        short = config.ARCH_SHORT[arch]
        by = {j['job_id'].split('__')[-1]: j for j in js}
        assert set(by) == ({'core', 'ext', 'mcdrop'} if nb == 'R03a' else {'core', 'ext'})
        assert all(j['arch'] == arch and j['type'] == 'bank' for j in js)
        want = {f'c10__{short}__{r}__s{s}__base' for s in core10 for r in ('pre', 'scr')}
        assert len(by['core']['models']) == 20 and set(by['core']['models']) == want and by['core']['profile'] == 'core'
        assert len(by['ext']['models']) == 10 and by['ext']['profile'] == 'extended'
        assert {evalbank.parse_model_id(m)['seed'] for m in by['ext']['models']} == set(ext5)
        if nb == 'R03a':
            assert by['mcdrop']['profile'] == 'mcdrop' and by['mcdrop']['mcdrop_passes'] == 20
            assert by['mcdrop']['models'] == by['core']['models']
    assert len(PROFILES['core']) == 185


def test_r03c_has_two_jobs_for_its_two_shards():
    js = jobs.load_manifest(os.path.join(JOBS, 'R03c.jsonl'))
    assert [j['profile'] for j in js] == ['core', 'extended']          # shard 1 / 2 take one job each


def test_r07c_banks_the_eight_long_models():
    js = jobs.load_manifest(os.path.join(JOBS, 'R07c.jsonl'))
    ids = [m for j in js for m in j['models']]
    assert len(ids) == 8 and all(m.endswith('__long60') and '__scr__' in m for m in ids)
    assert {j['profile'] for j in js} == {'core'} and sorted(j['arch'] for j in js) == \
        ['mobilenetv3', 'mobilevit', 'shufflenetv2']
    assert [len(j['models']) for j in js] == [3, 3, 2]


# -------------------------------------------------------------------------- preflight
def test_preflight_lists_every_missing_bank_input_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    monkeypatch.setattr(config, 'SMOKE', False)
    js = jobs.load_manifest(os.path.join(JOBS, 'R03a.jsonl'))
    reqs = preflight.requirements_for_jobs(js)
    names = ' | '.join(r[0] for r in reqs)
    for frag in ('model checkpoints (20)', 'cifar10', 'cifar-10-c', 'tlcnn-cache-c10', 'cifar-100', 'svhn', 'dtd',
                 'tlcnn-cache-ext', 'exdark'):
        assert frag in names, frag
    with pytest.raises(preflight.MissingInputs) as e:
        preflight.check(reqs)
    text = str(e.value)
    assert text.count('produced by') == len(reqs) and '20 of 20 checkpoints not found' in text


def test_preflight_requires_every_cached_condition_of_the_profile(tmp_path, monkeypatch):
    root = tmp_path / 'tlcnn-cache-c10'
    root.mkdir()
    for ext in ('npz', 'json'):
        (root / f'jpeg128_pil420_q001.{ext}').write_text('x')
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    monkeypatch.setattr(config, 'SMOKE', False)
    reqs = preflight.requirements_for_jobs([_job(models=['c10__mnv3__pre__s1__base'])])
    cache_req = next(r for r in reqs if r[0].startswith('tlcnn-cache-c10'))
    with pytest.raises(config.InputNotFound, match='lacks 44 of 45 cached conditions'):
        cache_req[1]()


def test_a_job_that_produces_its_own_models_needs_no_checkpoint_input(monkeypatch):
    monkeypatch.setattr(config, 'SMOKE', False)
    train = {'job_id': 'T__train', 'type': 'train', 'dataset': 'c10', 'arch': 'mobilevit', 'regime': 'scr', 'seed': 42,
             'epochs': 60, 'img_size': 128, 'aug': 'base', 'eval_profile': 'traj', 'variant': 'long60'}
    bank = _job(arch='mobilevit', models=['c10__mvit__scr__s42__long60'], profile='core')
    reqs = preflight.requirements_for_jobs([train, bank])
    assert not any(r[0].startswith('model checkpoints') for r in reqs)


# ------------------------------------------------------------------- runner, SMOKE mode
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('s03smoke')
    return str(base), make_smoke_env(str(base))


def _run(base, env, manifest, work, expect_ok=True):
    e = dict(os.environ)
    e.update(env)
    e['PYTHONPATH'] = REV
    e['REVCORE_WORK'] = os.path.join(base, work)
    code = f"from revcore import runner; r = runner.run({manifest!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=e, capture_output=True, text=True)
    if expect_ok:
        assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p, e['REVCORE_WORK']


def _done(work, jid):
    p = os.path.join(work, 'out', jid, 'done.json')
    return json.load(open(p)) if os.path.exists(p) else None


def test_r03a_manifest_smoke_runs_the_first_job_and_resumes(smoke):
    base, env = smoke
    p, work = _run(base, env, os.path.join(JOBS, 'R03a.jsonl'), 'work_r03a')
    d = _done(work, 'R03a__bank__mnv3__core')
    assert d is not None, p.stdout[-3000:]
    assert d['revcore_sha'] and d['summary']['models'] == 2 and d['summary']['profile'] == 'core'
    assert d['summary']['computed'] == d['summary']['conditions'] == 7          # SMOKE conditions of `core`
    assert _done(work, 'R03a__bank__mnv3__ext') is None                         # SMOKE runs the first job of each type
    out = os.path.join(work, 'out', 'R03a__bank__mnv3__core')
    for f in ('bank_index.csv', 'metrics.csv', 'bank_timing.csv'):
        assert os.path.exists(os.path.join(out, f)), f
    met = pd.read_csv(os.path.join(out, 'metrics.csv'))
    for col in ('job_id', 'model_id', 'revcore_sha', 'seed', 'n_images', 'cond_id', 'acc', 'ece15', 'nll'):
        assert col in met.columns
    assert set(met.cond_id) == {'clean_test', 'clean_val', 'mblur9', 'jpeg128_pil420_q005', 'll_add_b0.25_n0.06',
                                'lp_r08', 'hp_r08'}
    assert met.groupby('cond_id').n_images.first()['clean_test'] == 256
    assert met.groupby('cond_id').n_images.first()['jpeg128_pil420_q005'] == 64         # the smoke caches hold 64 images
    bank = os.path.join(work, 'bank', 'mobilenetv3')
    assert sorted(f for f in os.listdir(bank) if f.endswith('.npz')) == sorted(f'{c}.npz' for c in set(met.cond_id))
    z = np.load(os.path.join(bank, 'clean_test.npz'))
    assert z['logits'].shape == (2, 256, 10) and list(z['model_ids']) == \
        ['c10__mnv3__pre__s42__base', 'c10__mnv3__scr__s42__base']
    # second run: everything is done
    p2, _ = _run(base, env, os.path.join(JOBS, 'R03a.jsonl'), 'work_r03a')
    assert "'done': []" in p2.stdout


@pytest.mark.skipif(not _have_ffmpeg(), reason='ffmpeg not available (set FFMPEG_BIN)')
def test_extended_mcdrop_and_other_architectures_in_smoke(smoke, tmp_path):
    base, env = smoke
    ext = _job(job_id='T__ext', profile='extended', models=['c10__mnv3__pre__s0__base', 'c10__mnv3__scr__s0__base'])
    mc = _job(job_id='T__mc', profile='mcdrop', mcdrop_passes=4)
    shuf = _job(job_id='T__shuf', arch='shufflenetv2', models=['c10__shuf__pre__s1__base', 'c10__shuf__scr__s1__base',
                                                                 'c10__shuf__pre__s2__base'])
    mvit = _job(job_id='T__mvit', arch='mobilevit', models=['c10__mvit__scr__s1__base'])
    m = tmp_path / 'm.jsonl'
    # the runner's SMOKE subset keeps only the first job of each type, so each job gets its own manifest run
    outs = {}
    for job in (ext, mc, shuf, mvit):
        m.write_text(jobs.dump_manifest([job]))
        _, work = _run(base, env, str(m), 'work_' + job['job_id'])
        outs[job['job_id']] = work
        assert _done(work, job['job_id']) is not None, job['job_id']
    met = pd.read_csv(os.path.join(outs['T__ext'], 'out', 'T__ext', 'metrics.csv'))
    assert set(met.cond_id) == {'jpeg32_pil420_q005', 'webp128_q030', 'mjpeg128_qv12', 'll_pg_b0.25_a300_g1'}
    bank = os.path.join(outs['T__mc'], 'bank', 'mobilenetv3')
    assert sorted(os.listdir(bank)) == sorted(f'mcdrop__{c}.npz' for c in
                                              ('clean_test', 'clean_val', 'jpeg128_pil420_q005', 'll_add_b0.25_n0.06'))
    z = np.load(os.path.join(bank, 'mcdrop__clean_test.npz'))
    assert z['probs'].shape == (2, 256, 10) and np.allclose(z['probs'].astype(float).sum(-1), 1, atol=3e-3)
    idx = pd.read_csv(os.path.join(outs['T__mc'], 'out', 'T__mc', 'bank_index.csv'))
    assert set(idx.mcdrop_passes) == {4}
    # SMOKE evaluates at most the first two models of a job
    assert np.load(os.path.join(outs['T__shuf'], 'bank', 'shufflenetv2', 'clean_test.npz'))['logits'].shape == (2, 256, 10)
    assert np.load(os.path.join(outs['T__mvit'], 'bank', 'mobilevit', 'clean_test.npz'))['logits'].shape == (1, 256, 10)


def test_mcdrop_job_on_an_architecture_without_dropout_fails_loudly(smoke, tmp_path):
    base, env = smoke
    job = _job(job_id='T__badmc', arch='shufflenetv2', profile='mcdrop', mcdrop_passes=3,
               models=['c10__shuf__pre__s1__base'])
    m = tmp_path / 'bad.jsonl'
    m.write_text(jobs.dump_manifest([job]))
    p, work = _run(base, env, str(m), 'work_badmc', expect_ok=False)
    assert p.returncode != 0 and 'JobsFailed' in p.stderr
    assert _done(work, 'T__badmc') is None and os.path.exists(os.path.join(work, 'out', 'T__badmc', 'error.txt'))
    assert 'MC dropout requested' in open(os.path.join(work, 'out', 'T__badmc', 'error.txt')).read()


def test_time_budget_zero_starts_no_bank_job(smoke, tmp_path):
    base, env = smoke
    e = {**os.environ, **env, 'PYTHONPATH': REV, 'REVCORE_WORK': os.path.join(base, 'work_b0'), 'TIME_BUDGET_H': '0.0'}
    code = f"from revcore import runner; print(runner.run({os.path.join(JOBS, 'R03b.jsonl')!r}))"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=e, capture_output=True, text=True)
    assert p.returncode == 0 and "'done': []" in p.stdout and 'not_started' in p.stdout


# ------------------------------------------------------------- validate.py (bank notebooks)
def _fake_bank_output(tmp_path, tweak=None):
    """results/raw-like folder of one finished core bank job of mobilenetv3 with v1-exact phase0 numbers."""
    from revcore import conditions as C
    import validate
    e0 = pd.read_csv(os.path.join(os.path.dirname(REV), 'results', 'e0_baseline.csv'), comment='#')
    base = {(r.arch, r.regime, int(r.seed)): r for r in e0.itertuples()}
    spec = jobs.load_manifest(os.path.join(JOBS, 'R03a.jsonl'))[0]
    jd = tmp_path / 'out' / spec['job_id']
    jd.mkdir(parents=True)
    rows, idx = [], []
    for cid in evalbank.profile_conditions('core'):
        fam = C.get(cid).family
        for m in spec['models']:
            pm = evalbank.parse_model_id(m)
            key = ('mobilenetv3', 'pretrained' if pm['regime'] == 'pre' else 'scratch', pm['seed'])
            acc = 50.0
            if key in base and cid == 'clean_test':
                acc = base[key].clean_top1
            if key in base and cid == 'jpeg128_pil420_q005':
                acc = base[key].jpeg_q5_acc
            r = {'job_id': spec['job_id'], 'model_id': m, 'revcore_sha': 'x', 'seed': pm['seed'], 'n_images': 10000,
                 'cond_id': cid, 'family': fam}
            if fam != 'ood':
                r.update({c: 1.0 for c in validate.LABEL_COLS})
                r['acc'] = acc
            rows.append(r)
            idx.append({'arch': 'mobilenetv3', 'cond_id': cid, 'model_id': m, 'n': 10000, 'file': 'f',
                        'logits_sha256': m + cid, 'labels_sha256': 'L' if fam in validate.CIFAR_LABEL_FAMILIES or cid == 'clean_test' else 'O',
                        'revcore_sha': 'x', 'mcdrop_passes': 0})
    met, ix = pd.DataFrame(rows), pd.DataFrame(idx)
    if tweak:
        met, ix = tweak(met, ix)
    met.to_csv(jd / 'metrics.csv', index=False)
    ix.to_csv(jd / 'bank_index.csv', index=False)
    pd.DataFrame([{'cond_id': c, 'seconds': 1.0, 'skipped': False} for c in set(met.cond_id)]).to_csv(jd / 'bank_timing.csv', index=False)
    (jd / 'done.json').write_text(json.dumps({'job_id': spec['job_id'], 'type': 'bank', 'spec': spec, 'revcore_sha': 'x'}))
    return str(tmp_path)


def test_validate_accepts_a_complete_bank_that_reproduces_v1(tmp_path):
    import validate
    problems, info = validate.r03(_fake_bank_output(tmp_path))
    assert problems == [] and info['R03a__bank__mnv3__core']['v1_baseline_checks'] == 12
    assert info['R03a__bank__mnv3__core']['cells'] == 185 * 20


def test_validate_flags_baseline_drift_missing_cells_and_label_mismatch(tmp_path):
    import validate

    def tweak(met, ix):
        i = met.index[(met.cond_id == 'clean_test') & (met.model_id == 'c10__mnv3__pre__s42__base')][0]
        met.loc[i, 'acc'] += 0.05                                                    # 5 images off the v1 baseline
        met = met[~((met.cond_id == 'c10c_snow_s3') & (met.model_id == 'c10__mnv3__scr__s3__base'))]
        ix.loc[(ix.cond_id == 'c10c_fog_s1') & (ix.model_id == 'c10__mnv3__scr__s0__base'), 'labels_sha256'] = 'BAD'
        return met, ix
    problems, _ = validate.r03(_fake_bank_output(tmp_path, tweak))
    text = '\n'.join(problems)
    assert 'c10__mnv3__pre__s42__base clean_test bank' in text and 'model set differs' in text
    assert 'labels differ between models' in text and 'labels of c10c_fog_s1 differ' in text


def test_validate_knows_the_shards_of_r03c():
    import validate
    assert validate.shard_of('R03c_s2') == ('R03c', 2, 2) and validate.shard_of('R02c_s1') is None


def test_bank_notebooks_do_not_copy_the_checkpoints_of_their_inputs(smoke, tmp_path):
    base, env = smoke
    ck = os.path.join(env['REVCORE_INPUT'], 'tlcnn-out-r02x', 'ckpt')
    os.makedirs(ck, exist_ok=True)
    open(os.path.join(ck, 'foo_checkpoint.pt'), 'wb').write(b'x')
    job = _job(job_id='T__nocopy', arch='shufflenetv2', models=['c10__shuf__pre__s1__base'])
    m = tmp_path / 'm.jsonl'
    m.write_text(jobs.dump_manifest([job]))
    _, work = _run(base, env, str(m), 'work_nocopy')
    assert _done(work, 'T__nocopy') is not None
    assert not os.path.exists(os.path.join(work, 'ckpt', 'foo_checkpoint.pt'))


def test_checkpoint_lookup_uses_one_walk_of_the_inputs(tmp_path, monkeypatch):
    root = tmp_path / 'in'
    (root / 'a' / 'ckpt').mkdir(parents=True)
    (root / 'b' / 'ckpt').mkdir(parents=True)
    (root / 'a' / 'ckpt' / 'c10__mnv3__pre__s1__base.pt').write_bytes(b'1')
    monkeypatch.setenv('REVCORE_INPUT', str(root))
    assert evalbank.find_checkpoint('c10__mnv3__pre__s1__base', str(tmp_path / 'nowhere')).endswith('base.pt')
    assert evalbank.find_checkpoint('c10__mnv3__scr__s1__base', str(tmp_path / 'nowhere')) is None
    (root / 'b' / 'ckpt' / 'c10__mnv3__pre__s9__base.pt').write_bytes(b'1')
    (root / 'a' / 'ckpt' / 'c10__mnv3__pre__s9__base.pt').write_bytes(b'1')
    evalbank._PT_INDEX.clear()
    with pytest.raises(config.InputNotFound, match='ambiguous'):
        evalbank.find_checkpoint('c10__mnv3__pre__s9__base', str(tmp_path / 'nowhere'))


def test_exdark_images_are_not_confused_with_the_cache_folder_that_has_exdark_in_its_name(tmp_path, monkeypatch):
    """R03 failed on Kaggle: tlcnn-cache-ext holds out/R01b__ext_exdark, which matched the fragment 'exdark'."""
    from revcore import data
    (tmp_path / 'tlcnn-cache-ext' / 'out' / 'R01b__ext_exdark').mkdir(parents=True)
    (tmp_path / 'tlcnn-cache-ext' / 'cache' / 'ext').mkdir(parents=True)
    (tmp_path / 'exdark-dataset' / 'ExDark' / 'Cat').mkdir(parents=True)
    (tmp_path / 'exdark-dataset' / 'ExDark' / 'Cat' / 'a.png').write_bytes(b'x')
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    assert 'a.png' in data.exdark_image_index()
    assert os.path.basename(condsets_sources().exdark()) == 'exdark-dataset'


def condsets_sources():
    from revcore import condsets
    return condsets.Sources()


def test_svhn_test_file_with_a_download_suffix_is_found(tmp_path):
    """The re-hosted SVHN copy is named 'test_32x32 (1).mat'."""
    from scipy.io import savemat
    from revcore import data
    savemat(str(tmp_path / 'test_32x32 (1).mat'),
            {'X': np.zeros((32, 32, 3, 5), np.uint8), 'y': np.arange(5).reshape(-1, 1) % 10 + 1})
    x, y = data.load_svhn_test(str(tmp_path))
    assert x.shape == (5, 32, 32, 3) and list(y) == [1, 2, 3, 4, 5]
    savemat(str(tmp_path / 'test_32x32.mat'), {'X': np.zeros((32, 32, 3, 5), np.uint8), 'y': np.ones((5, 1))})
    with pytest.raises(config.InputNotFound, match='exactly one'):
        data.load_svhn_test(str(tmp_path))
