"""S02: stage partitions (F8), epoch-callback invariance, trajectory JPEG-q5 equality with the v1
path, the `train` / `import_ckpt` job types through the real runner (SMOKE), time guard + resume,
and the S02 manifests."""
import glob
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import torch

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import checkpoint, config, data, evaluate, jobs, models, seeding, train, trainjobs  # noqa: E402
from revcore.corruptions import jpeg  # noqa: E402
from smoke_env import make_smoke_env  # noqa: E402

MANIFESTS = {'R02a': 17, 'R02b': 17, 'R02c_s1': 11, 'R02c_s2': 6, 'R07a': 6, 'R07b': 2}


def _no_md5(monkeypatch):
    monkeypatch.setattr(config, 'SMOKE', True)


# ------------------------------------------------------------------------ stages (F8)
@pytest.mark.parametrize('arch', config.ARCHS)
def test_stages_partition_the_model(arch):
    m = models.build_model(arch, pretrained=False)
    st = models.stages(m, arch)
    assert len(st) == len(models.STAGE_NAMES[arch]) == {'mobilenetv3': 13, 'shufflenetv2': 5, 'mobilevit': 7}[arch]
    head = models.head_module(m, arch)
    owner = {}
    for i, mod in enumerate(list(st) + [head]):
        for name, t in list(mod.named_parameters()) + list(mod.named_buffers()):
            assert id(t) not in owner, f'{arch}: tensor in two stages'
            owner[id(t)] = i
    everything = list(m.parameters()) + list(m.buffers())
    assert len(owner) == len({id(t) for t in everything}), f'{arch}: stages + head do not cover the model'
    # the named stages are the modules we say they are (F8: print the names)
    named = dict(m.named_modules())
    for nm, mod in zip(models.STAGE_NAMES[arch], st):
        assert named[nm] is mod, (arch, nm)


# -------------------------------------------------------------- callback + JPEG helpers
def _setup(tmp_path, monkeypatch, n_train=320, n_test=64):
    _no_md5(monkeypatch)
    root = str(tmp_path / 'c10')
    data.make_synthetic_cifar10(root, n_train=n_train, n_test=n_test, seed=2)
    return root


def _run(root, name, ck, callback=None, epochs=2):
    seeding.seed_everything(3)
    d = data.load_cifar10(root, 128, val_split=64)
    tl = data.make_dataloader(d['train'], 64, True, 0, 3, drop_last=True)
    vl = data.make_dataloader(d['val'], 64, False, 0, 3)
    te = data.make_dataloader(d['test'], 64, False, 0, 3)
    m = models.build_model('shufflenetv2', pretrained=False)
    cb = None
    if callback:
        def cb(epoch, mdl, row):
            return {'test_clean_acc': evaluate.evaluate_clean(mdl, te, torch.device('cpu'))['top1_acc']}
    out = train.train_model(m, tl, vl, name, epochs=epochs, resume=True, device=torch.device('cpu'),
                            ckpt_dir=ck, epoch_callback=cb)
    return out, d


def test_epoch_callback_does_not_perturb_training(tmp_path, monkeypatch):
    root = _setup(tmp_path, monkeypatch)
    (m0, bv0, h0), _ = _run(root, 'a', str(tmp_path / 'ck0'))
    (m1, bv1, h1), _ = _run(root, 'a', str(tmp_path / 'ck1'), callback=True)
    for k, v in m0.state_dict().items():
        assert torch.equal(v, m1.state_dict()[k]), k
    assert h0['train_loss'] == h1['train_loss'] and h0['val_acc'] == h1['val_acc'] and bv0 == bv1
    assert len(h1['test_clean_acc']) == 2 and 'test_clean_acc' not in h0
    # the extras are stored in the checkpoint (so they survive a resume)
    ck = checkpoint.load_checkpoint(checkpoint.ckpt_path('a', str(tmp_path / 'ck1')), map_location='cpu')
    assert ck['metrics_history']['test_clean_acc'] == h1['test_clean_acc']


def test_traj_jpeg_matches_v1_evaluation(tmp_path, monkeypatch):
    root = _setup(tmp_path, monkeypatch)
    (m, _bv, _h), d = _run(root, 'b', str(tmp_path / 'ck'), epochs=1)
    raw = data.make_dataloader(d['test_raw'], 64, False, 0, 3)
    dev = torch.device('cpu')
    ref = evaluate.evaluate_under_corruption(m, raw, lambda x: jpeg(x, quality=5), dev)
    jx, jy = trainjobs.jpeg_q5_test_uint8(raw)
    assert jx.dtype == torch.uint8 and jx.shape == (64, 3, 128, 128)
    assert trainjobs.accuracy_on_uint8(m, jx, jy, dev, batch=64) == ref      # exactly equal
    assert trainjobs.jpeg_q5_test_uint8(raw)[0] is jx                      # memoised


# ------------------------------------------------------------------------- manifests
@pytest.mark.parametrize('name,n', MANIFESTS.items())
def test_manifests_validate(name, n):
    jl = jobs.load_manifest(os.path.join(REV, 'jobs', f'{name}.jsonl'))
    assert len(jl) == n
    ids = [j['job_id'] for j in jl]
    assert all(i.startswith(name.split('_')[0]) for i in ids)


def test_manifest_contents():
    def load(n):
        return jobs.load_manifest(os.path.join(REV, 'jobs', f'{n}.jsonl'))
    for n, arch in (('R02a', 'mobilenetv3'), ('R02b', 'shufflenetv2')):
        jl = load(n)
        tr = [j for j in jl if j['type'] == 'train']
        assert sorted({(j['regime'], j['seed']) for j in tr}) == sorted((r, s) for r in ('pre', 'scr') for s in range(7))
        assert all(j['arch'] == arch and j['epochs'] == 12 and j['snapshots'] == [1, 2, 3, 4, 6, 8, 12] for j in tr)
        assert [j['seed'] for j in jl if j['type'] == 'import_ckpt'] == [42, 123, 2026]
    s1, s2 = load('R02c_s1'), load('R02c_s2')
    assert {j['seed'] for j in s1 if j['type'] == 'train'} == {0, 1, 2, 3}
    assert {j['seed'] for j in s2 if j['type'] == 'train'} == {4, 5, 6}
    assert not [j for j in s2 if j['type'] == 'import_ckpt']
    for n in ('R07a', 'R07b'):
        for j in load(n):
            assert j['regime'] == 'scr' and j['epochs'] == 60 and j['variant'] == 'long60'
    assert {(j['arch'], j['seed']) for j in load('R07a')} == {(a, s) for a in ('mobilenetv3', 'shufflenetv2')
                                                              for s in (42, 123, 2026)}
    assert {j['seed'] for j in load('R07b')} == {42, 123}
    allids = [j['job_id'] for n in MANIFESTS for j in load(n)]
    assert len(allids) == len(set(allids))


@pytest.mark.parametrize('patch', [{'epochs': 60}, {'variant': 'long60'}, {'regime': 'init:x'}, {'aug': 'augmix'},
                                   {'dataset': 'tin'}, {'img_size': 224}, {'snapshots': [13]},
                                   {'epochs': 60, 'variant': 'long60', 'snapshots': [1]}, {'bogus': 1}])
def test_train_spec_rejects_deviations(patch):
    j = {'job_id': 'x', 'type': 'train', 'dataset': 'c10', 'arch': 'mobilenetv3', 'regime': 'pre', 'seed': 0,
         'epochs': 12, 'img_size': 128, 'aug': 'base', 'eval_profile': 'traj'}
    jobs.validate_job(dict(j))
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({**j, **patch})


# ------------------------------------------------------------- jobs through the runner
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('s02smoke')
    return str(base), make_smoke_env(str(base))


def _runner(base, env, manifest, extra=None, expect_ok=True):
    e = dict(os.environ)
    e.update(env)
    e['PYTHONPATH'] = REV
    e.update(extra or {})
    code = f"from revcore import runner; r = runner.run({manifest!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=e, capture_output=True, text=True)
    if expect_ok:
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def _done(env, jid):
    p = os.path.join(env['REVCORE_WORK'], 'out', jid, 'done.json')
    return json.load(open(p)) if os.path.exists(p) else None


IDENT = ('job_id', 'model_id', 'revcore_sha', 'seed', 'n_images')


def test_r02a_smoke_runs_train_and_import(smoke):
    base, env = smoke
    env2 = dict(env, REVCORE_WORK=os.path.join(base, 'w_r02a'), REVCORE_SMOKE_EPOCHS='2')
    p = _runner(base, env2, os.path.join(REV, 'jobs', 'R02a.jsonl'), env2)
    work = env2['REVCORE_WORK']
    # import_ckpt
    d = _done(env2, 'R02a__import__mnv3__s42')
    assert d is not None, p.stdout[-2000:]
    m = pd.read_csv(os.path.join(work, 'out', 'R02a__import__mnv3__s42', 'models.csv'))
    assert sorted(m.model_id) == ['c10__mnv3__pre__s42__base', 'c10__mnv3__scr__s42__base']
    assert set(m.source) == {'phase0'} and all(c in m.columns for c in IDENT)
    ck = torch.load(os.path.join(work, 'ckpt', 'c10__mnv3__pre__s42__base.pt'), weights_only=False)
    src = glob.glob(os.path.join(env2['REVCORE_INPUT'], '**', 'base_mobilenetv3_pretrained_42.pt'), recursive=True)[0]
    ref = checkpoint.best_state_of(torch.load(src, weights_only=False))
    assert all(torch.equal(ref[k], ck['best_model'][k]) for k in ref)          # copied, not retrained
    # train
    jid = 'R02a__train__mnv3__pre__s0'
    d = _done(env2, jid)
    assert d is not None and d['summary']['epochs'] == 2
    out = os.path.join(work, 'out', jid)
    t = pd.read_csv(os.path.join(out, 'trajectory.csv'))
    assert list(t.epoch) == [1, 2] and not t.test_clean_acc.isna().any() and not t.test_jpeg128_q005_acc.isna().any()
    assert all(c in t.columns for c in IDENT + ('step', 'lr', 'train_loss', 'train_acc', 'val_acc', 'is_best'))
    assert t.is_best.sum() == 1 and (t.model_id == 'c10__mnv3__pre__s0__base').all()
    mm = pd.read_csv(os.path.join(out, 'models.csv'))
    assert list(mm.model_id) == ['c10__mnv3__pre__s0__base', 'c10__mnv3__pre__s0__ep1', 'c10__mnv3__pre__s0__ep2']
    assert (mm.revcore_sha == d['revcore_sha']).all() and mm.ckpt_sha256.notna().all()
    for r in mm.itertuples():
        assert os.path.exists(os.path.join(work, r.ckpt_relpath))
        assert os.path.basename(r.ckpt_relpath) == r.model_id + '.pt'      # file name == registry id
    snap = torch.load(os.path.join(work, 'ckpt', 'c10__mnv3__pre__s0__ep1.pt'), weights_only=True)
    assert all(v.dtype == torch.float16 for v in snap.values() if v.is_floating_point())
    fin = torch.load(os.path.join(work, 'ckpt', 'c10__mnv3__pre__s0__base.pt'), weights_only=False)
    assert {'best_model', 'model', 'best_val_acc', 'metrics_history'} <= set(fin)
    assert not os.path.exists(os.path.join(work, 'ckpt', 'c10__mnv3__pre__s0__base__run.pt'))   # resume file removed
    met = pd.read_csv(os.path.join(out, 'metrics.csv'))
    assert abs(met.test_clean_top1[0] - mm.test_clean_acc[0]) < 1e-9
    # aggregated tables + the final-epoch test accuracy equals the last trajectory row only if last == best
    summ = os.path.join(work, 'summary')
    assert {'models.csv', 'trajectory.csv', 'metrics.csv'} <= set(os.listdir(summ))


def test_time_guard_stops_and_resume_completes(smoke, tmp_path):
    base, env = smoke
    work = os.path.join(base, 'w_guard')
    env2 = dict(env, REVCORE_WORK=work, REVCORE_SMOKE_EPOCHS='3')
    job = {'job_id': 'G__train', 'type': 'train', 'dataset': 'c10', 'arch': 'shufflenetv2', 'regime': 'scr',
           'seed': 5, 'epochs': 12, 'img_size': 128, 'aug': 'base', 'eval_profile': 'traj', 'log_traj': True,
           'snapshots': [1, 2, 3]}
    m = tmp_path / 'g.jsonl'
    m.write_text(json.dumps(job))
    # tiny budget: the job starts, stops cleanly after epoch 1, leaves a resumable checkpoint
    p = _runner(base, env2, str(m), dict(env2, TIME_BUDGET_H='0.00001'))
    assert 'STOPPED G__train' in open(os.path.join(work, 'run_log.txt')).read()
    assert _done(env2, 'G__train') is None
    run_ckpt = os.path.join(work, 'ckpt', 'c10__shuf__scr__s5__base__run.pt')
    ck = checkpoint.load_checkpoint(run_ckpt, map_location='cpu')
    assert ck['epoch'] == 0 and len(ck['metrics_history']['test_clean_acc']) == 1
    # second run resumes and finishes; epoch-1 extras were restored from the checkpoint
    p2 = _runner(base, env2, str(m), env2)
    assert 'resumed from epoch 1/3' in p2.stdout
    d = _done(env2, 'G__train')
    assert d is not None
    t = pd.read_csv(os.path.join(work, 'out', 'G__train', 'trajectory.csv'))
    assert list(t.epoch) == [1, 2, 3] and not t.test_jpeg128_q005_acc.isna().any()
    assert t.test_clean_acc[0] == ck['metrics_history']['test_clean_acc'][0]
    assert not os.path.exists(run_ckpt)


def test_long_variant_and_unsupported_pretrained_without_weights(smoke):
    base, env = smoke
    env2 = dict(env, REVCORE_WORK=os.path.join(base, 'w_r07'), REVCORE_SMOKE_EPOCHS='1')
    _runner(base, env2, os.path.join(REV, 'jobs', 'R07b.jsonl'), env2)
    d = _done(env2, 'R07b__train__mvit__scr__s42__long60')
    assert d is not None
    mm = pd.read_csv(os.path.join(env2['REVCORE_WORK'], 'out', 'R07b__train__mvit__scr__s42__long60', 'models.csv'))
    assert list(mm.model_id) == ['c10__mvit__scr__s42__long60'] and mm.variant[0] == 'long60'


def test_preflight_lists_weights_and_phase0():
    from revcore import preflight
    jl = jobs.load_manifest(os.path.join(REV, 'jobs', 'R02c_s1.jsonl'))
    names = [r[0] for r in preflight.requirements_for_jobs(jl)]
    assert any(n.startswith('tlcnn-weights') for n in names) and any('phase0' in n for n in names)
    jl7 = jobs.load_manifest(os.path.join(REV, 'jobs', 'R07a.jsonl'))
    assert not any(r[0].startswith('tlcnn-weights') for r in preflight.requirements_for_jobs(jl7))   # scratch only


def test_lane_assignment_uses_lanes_1_to_n():
    from revcore import runner
    jl = jobs.load_manifest(os.path.join(REV, 'jobs', 'R02a.jsonl'))
    for n in (1, 2):
        lanes = runner.assign_lanes(jl, n)
        assert set(lanes.values()) == set(range(1, n + 1))
        # every job is selected by exactly one lane
        picked = [j['job_id'] for k in range(1, n + 1) for j in jl if lanes[j['job_id']] == k]
        assert sorted(picked) == sorted(j['job_id'] for j in jl)
    dep = [{'job_id': 'a'}, {'job_id': 'b'}, {'job_id': 'c', 'after': 'a'}]
    assert runner.assign_lanes(dep, 2) == {'a': 1, 'b': 2, 'c': 1}
