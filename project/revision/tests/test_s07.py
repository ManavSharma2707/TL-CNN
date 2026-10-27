"""S07: step-matched data-efficiency runs (X13b), linear probes (X13a), Tiny-ImageNet-200 pre-training with policies and
CIFAR-10 transfer (X14): job validation, subset selection, the validation cadence of `train_model`, the logistic-regression
head, the feature functions, the manifests, and the new job types through the real runner in SMOKE mode."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import config, data, jobs, linprobe, models, seeding, train, trainjobs  # noqa: E402
from smoke_env import make_smoke_env  # noqa: E402

BASE = {'job_id': 'x', 'type': 'train', 'dataset': 'c10', 'arch': 'mobilenetv3', 'regime': 'pre', 'seed': 42, 'epochs': 235,
        'img_size': 128, 'aug': 'base', 'eval_profile': 'traj', 'log_traj': False, 'variant': 'dn2250', 'subset_n': 2250,
        'steps': 2112}
SRC = 'ti__mnv3__scr__s42__tinphoto'


# ------------------------------------------------------------------------------------------- constants
def test_step_matched_epochs_and_constants_agree():
    assert data.STEP_BUDGET == jobs.STEP_BUDGET == 2112 and data.SUBSET_SIZES == jobs.SUBSET_SIZES
    want = {500: 1056, 1000: 528, 2250: 235, 5000: 106, 10000: 53}
    for n, e in want.items():
        assert data.step_matched_epochs(n) == jobs.step_matched_epochs(n) == e
        assert e * data.steps_per_epoch_of(n) >= 2112 > (e - 1) * data.steps_per_epoch_of(n)
    assert [data.steps_per_epoch_of(n) for n in want] == [2, 4, 9, 20, 40]


# ------------------------------------------------------------------------------------- job validation
def ok(**kw):
    return jobs.validate_job({**BASE, **kw})


def test_valid_step_matched_v1_transfer_and_pretrain_jobs():
    for n in (500, 1000, 2250, 5000, 10000):
        ok(subset_n=n, epochs=jobs.step_matched_epochs(n), variant=f'dn{n}')
    v1 ={k: v for k, v in BASE.items() if k != 'steps'}
    jobs.validate_job({**v1, 'subset_mode': 'first', 'epochs': 8, 'variant': 'v1de'})
    ok(regime=f'init:{SRC}', variant='dn2250ps42')
    t = {k: v for k, v in BASE.items() if k not in ('subset_n', 'steps')}
    jobs.validate_job({**t, 'regime': f'init:{SRC}', 'epochs': 12, 'variant': 'ps42'})
    for aug, var in (('base', 'tinstd'), ('photo', 'tinphoto'), ('photo_heldout', 'tinphotoho')):
        jobs.validate_job({'job_id': 'p', 'type': 'pretrain', 'dataset': 'ti', 'arch': 'mobilenetv3', 'seed': 42, 'epochs': 30,
                           'img_size': 128, 'aug': aug, 'variant': var})
    for ex, seed in (('imnet_raw', 0), ('imnet_raw_native', 0), ('random', 42), ('ft_pre', 2), ('ft_scr', 42), ('tin_std', 123), ('tin_photo', 42),
                     ('tin_photo_heldout', 42)):
        jobs.validate_job({'job_id': 'l', 'type': 'linprobe', 'arch': 'mobilevit', 'extractor': ex, 'seed': seed})


@pytest.mark.parametrize('patch', [
    {'epochs': 236}, {'variant': 'dn500'}, {'steps': 2000}, {'subset_n': 3000, 'variant': 'dn3000'}, {'subset_seed': 7},
    {'aug': 'photo', 'variant': 'photo'}, {'start_ckpt': 'c10__mnv3__pre__s42__base'}, {'dataset': 'gt'},
    {'subset_mode': 'first'},                                   # v1 protocol needs 8 epochs, v1de, no steps
    {'regime': 'init:ta__mnv3__scr__s42__base'},                # a c10 transfer starts from a ti pre-training
    {'regime': f'init:{SRC}'},                                  # ... and its variant carries ps<seed>
    {'regime': 'init:ti__shuf__scr__s42__tinphoto', 'variant': 'dn2250ps42'},
    {'regime': 'init:ti__mnv3__pre__s42__tinphoto', 'variant': 'dn2250ps42'},
    {'regime': 'init:ti__mnv3__scr__s42__base', 'variant': 'dn2250psbase'},
])
def test_invalid_subset_jobs_are_rejected(patch):
    ok()
    with pytest.raises(jobs.JobSpecError):
        ok(**patch)


@pytest.mark.parametrize('patch', [{'steps': 2112}, {'subset_mode': 'first'}, {'subset_seed': 42}])
def test_subset_keys_need_subset_n_and_c10_train(patch):
    base = {k: v for k, v in BASE.items() if k not in ('subset_n', 'steps')}
    jobs.validate_job({**base, 'epochs': 12, 'variant': 'base'})
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({**base, 'epochs': 12, 'variant': 'base', **patch})
    with pytest.raises(jobs.JobSpecError):
        ok(dataset='fd', img_size=224, eval_profile='none')


@pytest.mark.parametrize('patch', [{'aug': 'photo', 'variant': 'tinstd'}, {'aug': 'base', 'variant': 'tinphoto'},
                                   {'aug': 'augmix', 'variant': 'augmix'}, {'epochs': 12}, {'dataset': 'tb'}])
def test_bad_ti_pretrain_jobs_are_rejected(patch):
    p = {'job_id': 'p', 'type': 'pretrain', 'dataset': 'ti', 'arch': 'mobilenetv3', 'seed': 42, 'epochs': 30, 'img_size': 128,
         'aug': 'base', 'variant': 'tinstd'}
    jobs.validate_job(dict(p))
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({**p, **patch})


@pytest.mark.parametrize('patch', [{'extractor': 'imnet'}, {'extractor': 'imnet_raw', 'seed': 42}, {'extractor': 'tin_std', 'seed': 0},
                                   {'extractor': 'random', 'seed': 7}, {'arch': 'resnet'}])
def test_bad_linprobe_jobs_are_rejected(patch):
    with pytest.raises(jobs.JobSpecError):          # the native-input extractor exists for MobileViT only
        jobs.validate_job({'job_id': 'l', 'type': 'linprobe', 'arch': 'mobilenetv3', 'extractor': 'imnet_raw_native', 'seed': 0})
    p = {'job_id': 'l', 'type': 'linprobe', 'arch': 'mobilenetv3', 'extractor': 'random', 'seed': 42}
    jobs.validate_job(dict(p))
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({**p, **patch})


def test_regime_codes_and_bank_ids():
    assert trainjobs.regime_code(f'init:{SRC}') == 'tinphoto'
    assert trainjobs.regime_code('init:ti__mnv3__scr__s42__tinphotoho') == 'tinphotoho'
    assert trainjobs.regime_code('init:ta__mnv3__scr__s42__base') == 'tinA'
    with pytest.raises(ValueError):
        trainjobs.regime_code('init:ti__mnv3__scr__s42__base')
    assert set(trainjobs.TIN_CODES) == set(jobs.TIN_PRETRAIN_VARIANT.values())
    mid = jobs.model_id('c10', 'mobilenetv3', 'tinphoto', 42, 'dn2250ps123')
    jobs.validate_job({'job_id': 'b', 'type': 'bank', 'arch': 'mobilenetv3', 'models': [mid], 'profile': 'dataeff'})


# ------------------------------------------------------------------------------------ subset selection
def _c10(tmp_path, monkeypatch, n_train=2000):
    monkeypatch.setattr(config, 'SMOKE', True)
    root = str(tmp_path / 'c10')
    data.make_synthetic_cifar10(root, n_train=n_train, n_test=64, seed=3)
    return root, data.load_cifar10(root, 128, val_split=200)


def test_stratified_subset_is_balanced_deterministic_and_shared(tmp_path, monkeypatch):
    _root, d = _c10(tmp_path, monkeypatch)
    a = data.subset_positions(d, 500)
    b = data.subset_positions(d, 500)
    assert a == b and len(a) == 500 and len(set(a)) == 500 and min(a) >= 0 and max(a) < len(d['train'])
    labels = np.asarray(d['train'].dataset.targets)[np.asarray(d['train'].indices)][a]
    full = np.asarray(d['train'].dataset.targets)[np.asarray(d['train'].indices)]
    for c in range(10):
        want = (full == c).mean() * 500
        assert abs((labels == c).sum() - want) <= 1.0            # proportional to the class frequencies (largest remainder)
    assert data.subset_positions(d, 500, subset_seed=7) != a      # the seed matters; the pre-declared one is 42
    assert data.subset_positions(d, 2250, mode='first') == list(range(min(2250, len(d['train']))))
    with pytest.raises(ValueError):
        data.subset_positions(d, 10, mode='random')


def test_subset_loaders_batches_steps_and_dropping(tmp_path, monkeypatch):
    _root, d = _c10(tmp_path, monkeypatch)
    for n in (500, 1000):
        ld = data.subset_train_loader(d, 3, n, num_workers=0)
        assert len(ld) == data.steps_per_epoch_of(n) and not ld.drop_last and ld.batch_size == 256
        sizes = [len(y) for _x, y in ld]
        assert sum(sizes) == n and sizes[-1] == n - 256 * (len(sizes) - 1)      # the partial last batch is kept
    v1 = data.subset_train_loader(d, 3, 500, mode='first', num_workers=0)
    assert v1.drop_last and v1.batch_size == 256 and len(v1) == 1               # 500 images -> one full batch of 256
    ld2 = data.subset_train_loader(d, 3, 1000, num_workers=2)
    assert ld2.persistent_workers and sum(len(y) for _x, y in ld2) == 1000
    assert sum(len(y) for _x, y in ld2) == 1000                                  # a second pass over the persistent workers


# ------------------------------------------------------------------------------------ validation cadence
def _tiny(tmp_path, monkeypatch, epochs, val_every, ck='ck', resume=True, stop_after=None):
    root, d = _c10(tmp_path, monkeypatch, 640)
    seeding.seed_everything(5)
    tl = data.subset_train_loader(d, 5, 80, num_workers=0)
    vl = data.make_dataloader(d['val'], 64, False, 0, 5)
    m = models.build_model('shufflenetv2', pretrained=False)
    calls = []
    stop = None
    if stop_after:
        stop = lambda: len(calls) >= stop_after            # noqa: E731
    return train.train_model(m, tl, vl, 'v', epochs=epochs, resume=resume, device=torch.device('cpu'),
                             ckpt_dir=str(tmp_path / ck), val_every=val_every,
                             epoch_callback=lambda e, mdl, row: calls.append(e) or {}, stop_check=stop), calls


def test_val_every_validates_on_the_grid_and_at_the_last_epoch(tmp_path, monkeypatch):
    (m, best_val, h), calls = _tiny(tmp_path, monkeypatch, epochs=5, val_every=2)
    assert calls == [0, 1, 2, 3, 4]
    va = np.array(h['val_acc'])
    assert list(np.isnan(va)) == [True, False, True, False, False]          # epochs 2, 4 and the last one (5)
    assert best_val == np.nanmax(va) and h['best_epoch'] in (1, 3, 4) and va[h['best_epoch']] == best_val
    assert all(np.isfinite(h['train_loss']))


def test_val_every_one_is_the_old_loop(tmp_path, monkeypatch):
    (m1, bv1, h1), _ = _tiny(tmp_path, monkeypatch, epochs=3, val_every=1, ck='a')
    assert np.isfinite(h1['val_acc']).all() and len(h1['val_acc']) == 3


def test_val_every_resume_and_time_guard(tmp_path, monkeypatch):
    # the guard only fires on validated epochs, where the checkpoint is written; the resume continues from there
    with pytest.raises(train.TimeBudgetExceeded):
        _tiny(tmp_path, monkeypatch, epochs=6, val_every=3, ck='g', stop_after=1)
    (m, bv, h), calls = _tiny(tmp_path, monkeypatch, epochs=6, val_every=3, ck='g')
    assert calls == [3, 4, 5]                                              # resumed after epoch 3 (the first validated one)
    assert len(h['val_acc']) == 6 and not np.isnan(h['val_acc'][2]) and np.isnan(h['val_acc'][3]) and not np.isnan(h['val_acc'][5])
    assert np.isfinite(bv) and 0 <= h['best_epoch'] <= 5


# -------------------------------------------------------------------------------------- the head
def test_logreg_separates_separable_data_and_regularisation_shrinks_weights():
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 20, generator=g) * 3
    y = torch.arange(1500) % 10
    x = centers[y] + torch.randn(1500, 20, generator=g)
    w1, b1, l1 = linprobe.fit_logreg(x, y, 1e-6)
    assert linprobe.accuracy(x, y, w1, b1) > 0.99
    w2, _b2, _l2 = linprobe.fit_logreg(x, y, 1e-1)
    assert float((w2 ** 2).sum()) < float((w1 ** 2).sum())
    # a perfectly predictable single feature is found despite 19 noise dimensions
    y2 = (torch.rand(2000, generator=g) > 0.5).long()
    x2 = torch.randn(2000, 20, generator=g)
    x2[:, 3] = (y2 * 2 - 1).float() * 2
    w3, b3, _ = linprobe.fit_logreg(x2, y2, 1e-4, n_classes=2)
    assert linprobe.accuracy(x2, y2, w3, b3) > 0.99 and int(w3[:, 1].abs().argmax()) == 3


def test_select_l2_uses_validation_and_prefers_the_larger_on_ties():
    g = torch.Generator().manual_seed(1)
    centers = torch.randn(10, 12, generator=g) * 2
    ytr, yva = torch.arange(900) % 10, torch.arange(300) % 10
    xtr, xva = centers[ytr] + torch.randn(900, 12, generator=g), centers[yva] + torch.randn(300, 12, generator=g)
    l2, (w, b), rows = linprobe.select_l2(xtr, ytr, xva, yva)
    assert [r['l2'] for r in rows] == list(linprobe.L2_GRID) and l2 in linprobe.L2_GRID
    best = max(r['val_acc'] for r in rows)
    assert abs(linprobe.accuracy(xva, yva, w, b) - best) < 1e-9
    assert l2 == max(r['l2'] for r in rows if r['val_acc'] == best)           # ties -> the larger lambda


def test_standardise_uses_the_training_statistics_only():
    tr = torch.randn(500, 6) * 5 + 3
    te = torch.randn(100, 6) * 5 + 3
    ztr, zte = linprobe.standardise(tr, te)
    assert torch.allclose(ztr.mean(0), torch.zeros(6), atol=1e-4) and torch.allclose(ztr.std(0), torch.ones(6), atol=1e-4)
    assert not torch.allclose(zte.mean(0), torch.zeros(6), atol=1e-4)            # the test set is not re-centred on itself


@pytest.mark.parametrize('arch,d', [('mobilenetv3', 576), ('shufflenetv2', 1024), ('mobilevit', 320)])
def test_probe_features_are_the_input_of_the_last_linear_layer(arch, d):
    torch.manual_seed(0)
    m = models.build_model(arch, pretrained=False).eval()
    x = torch.rand(3, 3, 128, 128)
    with torch.no_grad():
        f = linprobe.feature_fn(m, arch)(x)
        lin = linprobe.last_linear(m, arch)
        if arch == 'mobilenetv3':
            logits = lin(f)                                   # classifier = Linear + Hardswish + Dropout + Linear
        else:
            logits = lin(f)
        assert f.shape == (3, d) and torch.allclose(logits, m(x), atol=1e-4, rtol=1e-4)


def test_native_input_changes_the_mobilevit_features_and_the_extractor_normalisation_is_the_only_difference():
    from revcore.transforms import normalize_batch
    torch.manual_seed(0)
    m = models.build_model('mobilevit', pretrained=False).train()
    with torch.no_grad():
        for _ in range(6):                    # a fresh network collapses to a constant in eval mode: calibrate BatchNorm first
            m(torch.rand(32, 3, 128, 128))
    m.eval()
    fn = linprobe.feature_fn(m, 'mobilevit')
    x = torch.rand(4, 3, 128, 128)
    ds = [(x[i], i) for i in range(4)]
    a = linprobe.extract(fn, ds, torch.device('cpu'))                                    # the recipe: ImageNet-normalised
    b = linprobe.extract(fn, ds, torch.device('cpu'), norm=lambda t: t)                  # native [0,1] input
    with torch.no_grad():
        assert torch.allclose(a, fn(normalize_batch(x)), atol=1e-5) and torch.allclose(b, fn(x), atol=1e-5)
    assert not torch.allclose(a, b, atol=1e-3)


# ------------------------------------------------------------------------------------------ manifests
def load(name):
    p = os.path.join(REV, 'jobs', f'{name}.jsonl')
    if not os.path.exists(p):
        pytest.skip('S07 manifests are generated by tools/make_S07.py')
    return jobs.load_manifest(p)


def ident(j):
    return jobs.model_id(j['dataset'], j['arch'], trainjobs.regime_code(j.get('regime', 'scr')), j['seed'], j.get('variant', 'base'))


@pytest.mark.parametrize('name,arch', [('R10_s1', 'mobilenetv3'), ('R10_s2', 'shufflenetv2'), ('R10_s3', 'mobilevit')])
def test_r10_covers_x13_exactly(name, arch):
    jl = load(name)
    tr = [j for j in jl if j['type'] == 'train']
    step = [j for j in tr if j['variant'].startswith('dn')]
    v1 = [j for j in tr if j['variant'] == 'v1de']
    assert len(step) == 18 and len(v1) == 6 and len(tr) == 24
    assert {(j['regime'], j['seed'], j['subset_n']) for j in step} == {(r, s, n) for r in ('pre', 'scr') for s in config.SEC3
                                                                       for n in (500, 2250, 10000)}
    assert all(j['epochs'] == jobs.step_matched_epochs(j['subset_n']) and j['steps'] == 2112 and j['arch'] == arch for j in step)
    assert all(j['subset_n'] == 2250 and j['epochs'] == 8 and j['subset_mode'] == 'first' for j in v1)
    pr = [j for j in jl if j['type'] == 'linprobe']
    extra = [('imnet_raw_native', 0)] if arch == 'mobilevit' else []
    assert sorted((j['extractor'], j['seed']) for j in pr) == sorted(
        [('imnet_raw', 0)] + extra + [(e, s) for e in ('random', 'ft_pre', 'ft_scr') for s in config.SEC3])
    banks = [j for j in jl if j['type'] == 'bank']
    assert len(banks) == 1 and banks[0]['profile'] == 'dataeff' and sorted(banks[0]['models']) == sorted(ident(j) for j in tr)
    assert jl[-1] is not None and jl[-1]['type'] == 'bank'                      # the bank follows every training
    assert len({j['job_id'] for j in jl}) == len(jl) == 35 + len(extra)


def test_r11_covers_x14_exactly():
    shards = {n: load(n) for n in ('R11_s1', 'R11_s2', 'R11_s3')}
    pre = [(j['variant'], j['seed']) for jl in shards.values() for j in jl if j['type'] == 'pretrain']
    assert sorted(pre) == sorted([('tinstd', 42), ('tinphoto', 42), ('tinstd', 123), ('tinphoto', 123), ('tinphotoho', 42)])
    tr = [j for jl in shards.values() for j in jl if j['type'] == 'train']
    assert len(tr) == 30 and len({ident(j) for j in tr}) == 30
    assert len([j for j in tr if j['variant'].startswith('dn2250')]) == 15 and all(j['arch'] == 'mobilenetv3' for j in tr)
    assert all(j['epochs'] == (12 if j['variant'].startswith('ps') else 235) for j in tr)
    for n, jl in shards.items():
        made = {ident(j) for j in jl if j['type'] in ('pretrain', 'train')}
        seen = set()
        for j in jl:
            if j['type'] in ('pretrain', 'train'):
                if j['type'] == 'train':
                    assert j['regime'][5:] in seen, (n, j['job_id'])               # a transfer follows its pre-training
                seen.add(ident(j))
            elif j['type'] == 'linprobe':
                assert jobs.model_id('ti', 'mobilenetv3', 'scr', j['seed'], linprobe.TIN_EXTRACTORS[j['extractor']]) in seen
            else:
                assert set(j['models']) <= seen
        banks = {j['profile']: j for j in jl if j['type'] == 'bank'}
        assert set(banks) == {'aug', 'dataeff'}
        assert set(banks['aug']['models']) == {m for m in made if m.endswith(tuple(f'__ps{p}' for p in (42, 123)))
                                                and m.startswith('c10')} and set(banks['dataeff']['models']) <= made
    allids = [j['job_id'] for jl in shards.values() for j in jl]
    assert len(allids) == len(set(allids))
    probes = [j for jl in shards.values() for j in jl if j['type'] == 'linprobe']
    assert len(probes) == 5


def test_preflight_lists_the_inputs_of_the_new_job_types():
    from revcore import preflight
    names = [r[0] for r in preflight.requirements_for_jobs(load('R10_s1'))]
    assert any(n.startswith('tlcnn-weights') for n in names)                                    # raw ImageNet probe + pretrained runs
    assert any('JPEG caches of the linear probe' in n for n in names)
    assert any('starting / donor models (6)' in n for n in names)                              # ft_pre / ft_scr x sec3 from X1
    names11 = [r[0] for r in preflight.requirements_for_jobs(load('R11_s1'))]
    assert any(n.startswith('tiny-imagenet') for n in names11) and not any('tlcnn-cache-ext' in n for n in names11)
    assert not any(n.startswith('tlcnn-weights') for n in names11)                              # nothing starts from ImageNet
    need, raw = preflight._layerwise_inputs(load('R11_s1'))
    assert need == [] and raw == []                                                             # all produced inside the notebook


# --------------------------------------------------------------------- the job types through the runner
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('s07smoke')
    return str(base), make_smoke_env(str(base))


def run_manifest(base, env, work, jl):
    env2 = dict(os.environ)
    env2.update(env, REVCORE_WORK=work, REVCORE_SMOKE_EPOCHS='1', PYTHONPATH=REV)
    mp = os.path.join(base, os.path.basename(work) + '.jsonl')
    open(mp, 'w', newline='\n').write(jobs.dump_manifest(jl))
    code = f"from revcore import runner; r = runner.run({mp!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=env2, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def test_x14_chain_and_x13_jobs_run_in_smoke(smoke):
    base, env = smoke
    work = os.path.join(base, 'w_chain')
    pre = {'job_id': 'P', 'type': 'pretrain', 'dataset': 'ti', 'arch': 'shufflenetv2', 'seed': 42, 'epochs': 30, 'img_size': 128,
           'aug': 'photo', 'variant': 'tinphoto'}
    src = 'ti__shuf__scr__s42__tinphoto'
    tr = {**BASE, 'job_id': 'T', 'arch': 'shufflenetv2', 'regime': f'init:{src}', 'epochs': 12, 'variant': 'ps42', 'after': 'P'}
    tr.pop('subset_n'), tr.pop('steps')
    dn = {**BASE, 'job_id': 'D', 'arch': 'shufflenetv2', 'regime': f'init:{src}', 'epochs': 235, 'variant': 'dn2250ps42', 'after': 'P',
          'subset_n': 2250, 'steps': 2112}
    dn2 = {**BASE, 'job_id': 'D2', 'arch': 'shufflenetv2', 'regime': 'scr', 'epochs': 1056, 'variant': 'dn500', 'after': 'P',
           'subset_n': 500, 'steps': 2112}
    v1 = {**BASE, 'job_id': 'V', 'arch': 'shufflenetv2', 'regime': 'scr', 'epochs': 8, 'variant': 'v1de', 'after': 'P',
          'subset_n': 2250, 'subset_mode': 'first'}
    v1.pop('steps')
    pr = [{'job_id': f'L{i}', 'type': 'linprobe', 'arch': 'shufflenetv2', 'extractor': ex, 'seed': s, 'after': 'P'}
          for i, (ex, s) in enumerate([('tin_photo', 42), ('random', 42), ('imnet_raw', 0), ('ft_scr', 42)])]
    pr.append({'job_id': 'LN', 'type': 'linprobe', 'arch': 'mobilevit', 'extractor': 'imnet_raw_native', 'seed': 0, 'after': 'P'})
    bank = {'job_id': 'B', 'type': 'bank', 'arch': 'shufflenetv2', 'profile': 'dataeff', 'after': 'P',
            'models': ['c10__shuf__tinphoto__s42__dn2250ps42', 'c10__shuf__scr__s42__v1de']}
    run_manifest(base, env, work, [pre, tr, dn, dn2, v1, *pr, bank])
    out, ck = os.path.join(work, 'out'), os.path.join(work, 'ckpt')
    for jid in ('P', 'T', 'D', 'D2', 'V', 'L0', 'L1', 'L2', 'L3', 'LN', 'B'):
        assert os.path.exists(os.path.join(out, jid, 'done.json')), jid
    # the pre-training: a Tiny-ImageNet-200 model with the policy variant, 200 -> 24 smoke classes saved with the checkpoint
    m = pd.read_csv(os.path.join(out, 'P', 'models.csv'))
    assert list(m.model_id) == [src] and m.aug[0] == 'photo' and m.dataset[0] == 'ti'
    ckp = torch.load(os.path.join(ck, f'{src}.pt'), weights_only=False)
    assert ckp['num_classes'] == 24 and ckp['spec']['aug'] == 'photo'
    # the transfer: model id carries the branch and the pre-training seed; the head is a fresh 10-class one
    mt = pd.read_csv(os.path.join(out, 'T', 'models.csv'))
    assert list(mt.model_id) == ['c10__shuf__tinphoto__s42__ps42'] and mt.start_ckpt[0] == src and mt.subset_n[0] == 0
    sd = torch.load(os.path.join(ck, 'c10__shuf__tinphoto__s42__ps42.pt'), weights_only=False)['best_model']
    assert sd['fc.weight'].shape[0] == 10
    md = pd.read_csv(os.path.join(out, 'D', 'models.csv'))
    assert list(md.model_id) == ['c10__shuf__tinphoto__s42__dn2250ps42'] and md.subset_n[0] == 2250 and md.val_every[0] == 1
    assert pd.read_csv(os.path.join(out, 'D2', 'models.csv')).subset_n[0] == 500
    assert list(pd.read_csv(os.path.join(out, 'V', 'models.csv')).model_id) == ['c10__shuf__scr__s42__v1de']
    # the probes: one row per cell, the lambda grid, finite accuracies
    for jid in ('L0', 'L1', 'L2', 'L3', 'LN'):
        df = pd.read_csv(os.path.join(out, jid, 'linprobe.csv'))
        g = pd.read_csv(os.path.join(out, jid, 'linprobe_l2.csv'))
        assert {'clean_train', 'clean_val', 'clean_test'} <= set(df.cond_id) and df.acc.between(0, 1).all()
        assert len(g) == 5 and g.selected.sum() == 1
        assert {'job_id', 'model_id', 'revcore_sha', 'seed', 'n_images'} <= set(df.columns)
    assert pd.read_csv(os.path.join(out, 'L0', 'linprobe.csv')).feature_dim[0] == 1024
    idx = pd.read_csv(os.path.join(out, 'B', 'bank_index.csv'))
    assert set(idx.model_id) == set(bank['models']) and 'clean_test' in set(idx.cond_id)
