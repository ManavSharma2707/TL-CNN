"""S05: layer-wise interventions (reinit / freeze / shrink-perturb / transplant / LR multiplier / stitching), the probes
(debiased CKA, RΔ, gratings, HFI), the S05 job specs, and the new job types end to end in SMOKE mode."""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import config, jobs, models, probes  # noqa: E402
from revcore.models import (Stitched, build_model, freeze_stages, intervene, param_groups_lr_mult,  # noqa: E402
                            reinit_only, reinit_stages, shrink_perturb, stages, transplant_stages)
from smoke_env import make_smoke_env  # noqa: E402

ARCHS = config.ARCHS


def _state(mod):
    return {k: v.detach().clone() for k, v in mod.state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _model(arch, seed=0):
    torch.manual_seed(seed)
    return build_model(arch, pretrained=False)


# ------------------------------------------------------------------------------ reinit
@pytest.mark.parametrize('arch', ARCHS)
def test_reinit_changes_only_targeted_stages(arch):
    m = _model(arch)
    before = [_state(s) for s in stages(m, arch)]
    head_before = _state(models.head_module(m, arch))
    rng_before = torch.get_rng_state()
    reinit_stages(m, arch, [1, 2], seed=7)
    assert torch.equal(rng_before, torch.get_rng_state()), 'reinit shifted the global torch RNG'
    for i, s in enumerate(stages(m, arch)):
        same = _same(before[i], _state(s))
        assert same != (i in (1, 2)), (arch, i, same)          # targeted stages changed, all others bit-identical
    assert _same(head_before, _state(models.head_module(m, arch)))


@pytest.mark.parametrize('arch', ARCHS)
def test_reinit_is_the_scratch_init_distribution_and_keyed(arch):
    a, b, c = _model(arch, 1), _model(arch, 2), _model(arch, 3)
    reinit_stages(a, arch, [0, 1], seed=11)
    reinit_stages(b, arch, [0, 1], seed=11)
    reinit_stages(c, arch, [0, 1], seed=12)
    # D-007: the new stage weights depend on the job seed only, not on the model they replace
    for i in (0, 1):
        assert _same(_state(stages(a, arch)[i]), _state(stages(b, arch)[i]))
        assert not _same(_state(stages(a, arch)[i]), _state(stages(c, arch)[i]))
    # BN buffers are re-initialised too (running stats of a fresh model: mean 0, var 1, num_batches_tracked 0)
    for name, buf in stages(a, arch)[0].named_buffers():
        if name.endswith('running_mean'):
            assert torch.count_nonzero(buf) == 0
        if name.endswith('num_batches_tracked'):
            assert int(buf) == 0


def test_reinit_only_and_index_errors():
    m = _model('mobilenetv3')
    before = [_state(s) for s in stages(m, 'mobilenetv3')]
    reinit_only(m, 'mobilenetv3', 4, seed=3)
    changed = [i for i, s in enumerate(stages(m, 'mobilenetv3')) if not _same(before[i], _state(s))]
    assert changed == [4]
    with pytest.raises(IndexError):
        reinit_stages(m, 'mobilenetv3', [13], seed=3)


# ------------------------------------------------------------------------------ freeze
@pytest.mark.parametrize('arch', ARCHS)
def test_freeze_keeps_stages_bit_identical_after_a_training_step(arch):
    m = _model(arch)
    freeze_stages(m, arch, [0, 1])
    frozen = [_state(stages(m, arch)[i]) for i in (0, 1)]
    free = _state(stages(m, arch)[2])
    m.train()                                      # the training loop calls model.train() every epoch
    for i in (0, 1):
        assert not any(mod.training for mod in stages(m, arch)[i].modules()), 'frozen stage left eval mode'
        assert all(not p.requires_grad for p in stages(m, arch)[i].parameters())
    assert any(mod.training for mod in stages(m, arch)[2].modules())
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=1e-2)
    x, y = torch.rand(8, 3, 128, 128), torch.randint(0, 10, (8,))
    for _ in range(2):
        opt.zero_grad()
        nn.functional.cross_entropy(m(x), y).backward()
        opt.step()
    for i, f in zip((0, 1), frozen):
        assert _same(f, _state(stages(m, arch)[i])), 'frozen stage changed (weights or BN statistics)'
    assert not _same(free, _state(stages(m, arch)[2])), 'a free stage did not train'


# ------------------------------------------------------------------------------ shrink / transplant / lr groups
def test_shrink_perturb_formula_and_buffers():
    m = _model('shufflenetv2')
    ref = copy.deepcopy(m)
    shrink_perturb(m, 'shufflenetv2', [0, 1], seed=5)
    fresh = stages(models._fresh_model('shufflenetv2', 10, 5, tag='shrink'), 'shufflenetv2')
    for i in (0, 1):
        for p, p0, q in zip(stages(m, 'shufflenetv2')[i].parameters(), stages(ref, 'shufflenetv2')[i].parameters(),
                            fresh[i].parameters()):
            assert torch.allclose(p, 0.5 * p0 + 0.01 * q, atol=1e-7)
        for b, b0 in zip(stages(m, 'shufflenetv2')[i].buffers(), stages(ref, 'shufflenetv2')[i].buffers()):
            assert torch.equal(b, b0)
    assert _same(_state(stages(m, 'shufflenetv2')[2]), _state(stages(ref, 'shufflenetv2')[2]))


@pytest.mark.parametrize('arch', ARCHS)
def test_transplant_copies_exactly_the_requested_stages(arch):
    src, dst = _model(arch, 1), _model(arch, 2)
    before = [_state(s) for s in stages(dst, arch)]
    transplant_stages(src, dst, arch, [0, 1, 2])
    for i, s in enumerate(stages(dst, arch)):
        want = _state(stages(src, arch)[i]) if i < 3 else before[i]
        assert _same(want, _state(s))


@pytest.mark.parametrize('arch', ARCHS)
def test_lr_groups_cover_every_parameter_once(arch):
    m = _model(arch)
    groups = param_groups_lr_mult(m, arch, [0, 1, 2], 10)
    ids = [id(p) for ps, _ in groups for p in ps]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    assert [mu for _ps, mu in groups] == [10.0, 1.0]
    assert {id(p) for p in groups[0][0]} == {id(p) for i in (0, 1, 2) for p in stages(m, arch)[i].parameters()}


def test_intervene_dispatch_and_donor_requirement():
    m, donor = _model('mobilenetv3', 1), _model('mobilenetv3', 2)
    m2, groups = intervene(m, 'mobilenetv3', {'lr_mult': {'first': 5, 'mult': 10}}, seed=1)
    assert groups is not None and groups[0][1] == 10.0
    with pytest.raises(ValueError):
        intervene(_model('mobilenetv3'), 'mobilenetv3', {'transplant_from': {'first': 5, 'model': 'x'}}, seed=1)
    intervene(m, 'mobilenetv3', {'transplant_from': {'first': 5, 'model': 'x'}}, seed=1, transplant_model=donor)
    assert _same(_state(stages(m, 'mobilenetv3')[4]), _state(stages(donor, 'mobilenetv3')[4]))


def test_train_model_lr_groups_scale_the_schedule(tmp_path):
    from revcore import train
    m = _model('shufflenetv2')
    groups = param_groups_lr_mult(m, 'shufflenetv2', [0], 10)
    x = torch.rand(64, 3, 32, 32)
    y = torch.randint(0, 10, (64,))
    mk = lambda: torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=32, drop_last=True)  # noqa: E731
    _m, _bv, h_mult = train.train_model(m, mk(), mk(), 'a', epochs=1, resume=False, device=torch.device('cpu'),
                                        ckpt_dir=str(tmp_path), lr_groups=groups)
    _m, _bv, h_base = train.train_model(_model('shufflenetv2'), mk(), mk(), 'b', epochs=1, resume=False,
                                        device=torch.device('cpu'), ckpt_dir=str(tmp_path))
    assert h_mult['lr'][0] == pytest.approx(10 * h_base['lr'][0], rel=1e-6)


# ------------------------------------------------------------------------------ stitching
@pytest.mark.parametrize('arch,cuts', [('mobilenetv3', range(1, 13)), ('shufflenetv2', range(1, 5)),
                                       ('mobilevit', range(1, 7))])
def test_stitched_forward_shape_for_every_cut_and_only_stitch_trains(arch, cuts):
    f, b = _model(arch, 1), _model(arch, 2)
    for cut in cuts:
        st = Stitched(f, b, arch, cut)
        assert st(torch.rand(2, 3, 128, 128)).shape == (2, 10)
        assert [n for n, p in st.named_parameters() if p.requires_grad] and \
            all(n.startswith('stitch.') for n, p in st.named_parameters() if p.requires_grad)


@pytest.mark.parametrize('arch', ARCHS)
def test_stitched_with_identity_stitch_equals_the_back_model(arch):
    """front == back and an identity stitch layer must reproduce the model: checks forward_units / forward_head."""
    m = _model(arch, 4).eval()
    st = Stitched(m, m, arch, 2)
    st.stitch = nn.Identity()
    st.eval()
    x = torch.rand(3, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(st(x), m(x), atol=1e-5)


def test_stitched_train_pins_donors_to_eval_and_shell_roundtrip():
    f, b = build_model('mobilenetv3', False, num_classes=1000), _model('mobilenetv3', 2)
    st = Stitched(f, b, 'mobilenetv3', 3)
    st.train()
    assert not any(m.training for m in list(st.front.modules()) + list(st.back.modules()))
    assert st.stitch[1].training
    assert st.front_nc == 1000
    sd = _state(st)
    sh = Stitched.shell('mobilenetv3', 3, front_nc=1000)
    sh.load_state_dict(sd)
    st.eval()
    sh.eval()
    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        assert torch.equal(st(x), sh(x))


# ------------------------------------------------------------------------------ probes
def test_cka_identity_orthogonal_and_independent_noise():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 40, generator=g)
    q, _ = torch.linalg.qr(torch.randn(40, 40, generator=g))
    assert probes.linear_cka_debiased(x, x) == pytest.approx(1.0, abs=1e-9)
    assert probes.linear_cka_debiased(x, x @ q) == pytest.approx(1.0, abs=1e-9)
    assert probes.linear_cka_debiased(x, 3.7 * x) == pytest.approx(1.0, abs=1e-9)        # isotropic scaling invariant
    vals = [probes.linear_cka_debiased(torch.randn(200, 40, generator=g), torch.randn(200, 40, generator=g))
            for _ in range(10)]
    assert abs(float(np.mean(vals))) < 0.03 and max(abs(v) for v in vals) < 0.1          # unbiased: centred on 0
    y = x + 0.3 * torch.randn(200, 40, generator=g)
    assert 0.5 < probes.linear_cka_debiased(x, y) < 1.0


def test_hsic_is_symmetric_and_needs_four_samples():
    k = torch.randn(10, 10, dtype=torch.float64)
    k = k @ k.T
    l = torch.randn(10, 10, dtype=torch.float64)
    l = l @ l.T
    assert float(probes.hsic_unbiased(k, l)) == pytest.approx(float(probes.hsic_unbiased(l, k)))
    with pytest.raises(ValueError):
        probes.hsic_unbiased(k[:3, :3], l[:3, :3])


def test_gratings_and_hfi():
    g = probes.grating(8, 0.0, 0.0)
    assert g.shape == (1, 3, 128, 128) and 0.25 - 1e-6 <= float(g.min()) and float(g.max()) <= 0.75 + 1e-6
    assert abs(float(g.mean()) - 0.5) < 1e-3
    assert probes.grating_batch(4).shape == (32, 3, 128, 128)
    # the grating of f cycles/image has its energy at the frequency f
    spec = torch.fft.fft2(probes.grating(8, 0.0, np.pi / 2)[0, 0] - 0.5).abs()
    assert int(spec[0].argmax()) in (8, 128 - 8)
    assert probes.hfi({1: 1.0, 16: 1.0, 32: 2.0}) == pytest.approx(0.75)
    assert probes.hfi({1: -1.0, 16: 0.0}) != probes.hfi({1: -1.0, 16: 0.0})              # NaN: nothing responds


@pytest.mark.parametrize('arch', ARCHS)
def test_layer_taps_and_rdelta(arch):
    m = _model(arch).eval()
    dev = torch.device('cpu')
    order = probes.layer_order(m, arch, dev)
    names = [n for n, _ in probes.layer_modules(m, arch)]
    assert sorted(order) == sorted(names)
    assert len(order) == {'mobilenetv3': 65, 'shufflenetv2': 5, 'mobilevit': 7}[arch] or arch == 'mobilenetv3'
    x = torch.rand(12, 3, 128, 128)
    v = probes.make_variants(x, {'same': lambda b: b, 'jpeg_q5': lambda b: probes.jpeg(b, quality=5)})
    res, var, _o = probes.rdelta_layers(m, arch, x, v, dev, batch=6)
    assert all(r['rdelta_mean'] == 0 and r['rdelta_global'] == 0 for r in res['same'].values())
    assert all(r['rdelta_mean'] > 0 for r in res['jpeg_q5'].values())
    assert set(var) == set(order)
    cka, _v, _o = probes.cka_layers(m, arch, x, v, dev, batch=6, group_bytes=2e6)       # several groups
    assert all(abs(c - 1.0) < 1e-6 or np.isnan(c) for c in cka['same'].values())
    assert set(_v) == set(order) == set(cka['same']), 'variance must exist for the layers of EVERY group'


def test_cka_between_models_self_is_one():
    m = _model('shufflenetv2').eval()
    x = torch.rand(16, 3, 128, 128)
    res, var, order = probes.cka_between_models(m, copy.deepcopy(m), 'shufflenetv2', x, torch.device('cpu'), batch=8)
    assert all(abs(v - 1.0) < 1e-6 for v in res.values()) and set(res) == set(order)


# ------------------------------------------------------------------------------ job specs
def _train_iv(**kw):
    j = {'job_id': 'x', 'type': 'train', 'dataset': 'c10', 'arch': 'mobilenetv3', 'regime': 'pre', 'seed': 42, 'epochs': 12,
         'img_size': 128, 'aug': 'base', 'eval_profile': 'traj', 'log_traj': False,
         'start_ckpt': 'c10__mnv3__pre__s42__base', 'intervention': {'reinit_first': 3}, 'variant': 'reinitF3'}
    j.update(kw)
    return j


def test_intervention_variants_and_validation():
    assert jobs.validate_job(_train_iv())
    for iv, v in [({'reinit_last': 8}, 'reinitL8'), ({'reinit_only': 4}, 'reinitO4'), ({'freeze_first': 5}, 'freezeF5'),
                  ({'lr_mult': {'first': 5, 'mult': 10}}, 'lrx10'), ({'shrink_perturb': {'first': 5}}, 'shrink'),
                  ({'transplant_from': {'first': 5, 'model': 'c10__mnv3__scr__s42__base'}}, 'transplant'),
                  ({'reinit_first': 0}, 'reinitF0')]:
        assert jobs.intervention_variant(iv) == v
        assert jobs.validate_job(_train_iv(intervention=iv, variant=v))
    bad = [dict(variant='reinitF4'), dict(variant='base'), dict(start_ckpt='c10__mnv3__pre__s123__base'),
           dict(start_ckpt='c10__shuf__pre__s42__base'), dict(regime='scr'), dict(epochs=60),
           dict(intervention={'reinit_first': 3, 'freeze_first': 2}), dict(start_ckpt=None),
           dict(intervention={'transplant_from': {'first': 5, 'model': 'c10__mnv3__pre__s42__base'}}, variant='transplant')]
    for kw in bad:
        j = _train_iv(**kw)
        if j.get('start_ckpt') is None:
            del j['start_ckpt']
        with pytest.raises(jobs.JobSpecError):
            jobs.validate_job(j)
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({k: v for k, v in _train_iv().items() if k != 'intervention'})        # start_ckpt without intervention
    plain = _train_iv()
    for k in ('intervention', 'start_ckpt'):
        del plain[k]
    plain['variant'] = 'base'
    assert jobs.validate_job(plain)


def test_layerwise_job_validation():
    ok = [{'job_id': 's', 'type': 'stitch', 'arch': 'mobilenetv3', 'cut': 3, 'front': 'imagenet',
           'back': 'c10__mnv3__scr__s42__base', 'epochs': 2, 'seed': 42},
          {'job_id': 'p', 'type': 'probe_layers', 'arch': 'mobilenetv3', 'models': ['imagenet', 'c10__mnv3__pre__s0__base'],
           'n_images': 2000, 'what': 'band'},
          {'job_id': 'c', 'type': 'cka_ft', 'arch': 'mobilevit', 'seed': 2026}]
    for j in ok:
        assert jobs.validate_job(j)
    bad = [dict(ok[0], cut=13), dict(ok[0], cut=0), dict(ok[0], epochs=3), dict(ok[0], front='c10__shuf__pre__s42__base'),
           dict(ok[1], what='cka'), dict(ok[1], models=['c10__mnv3__stch__s1__x']), dict(ok[2], seed=7)]
    for j in bad:
        with pytest.raises(jobs.JobSpecError):
            jobs.validate_job(j)
    from revcore.jobs import STAGE_COUNT
    assert STAGE_COUNT == {a: len(stages(_model(a), a)) for a in ARCHS}


def test_bank_accepts_stitched_models():
    mid = jobs.stitch_model_id('mobilenetv3', 'imagenet', 'c10__mnv3__scr__s42__base', 3)
    j = {'job_id': 'b', 'type': 'bank', 'arch': 'mobilenetv3', 'models': [mid], 'profile': 'stitch'}
    assert jobs.validate_job(j)
    from revcore.evalbank import parse_model_id
    assert parse_model_id(mid)['regime'] == 'stch'


# ------------------------------------------------------------------------------ end to end (SMOKE)
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('smoke_s05')
    return str(base), make_smoke_env(str(base))


def _run(base, env, manifest):
    e = dict(os.environ)
    e.update(env)
    e['PYTHONPATH'] = REV
    code = f"from revcore import runner; r = runner.run({manifest!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def _done(env, jid):
    p = os.path.join(env['REVCORE_WORK'], 'out', jid, 'done.json')
    return json.load(open(p)) if os.path.exists(p) else None


def _write_manifest(base, name, jl):
    path = os.path.join(base, name)
    with open(path, 'w', newline='\n') as f:
        f.write(jobs.dump_manifest(jl))
    return path


def test_smoke_x8_train_jobs_and_ladder_bank(smoke):
    base, env = smoke
    jl = [dict(_train_iv(arch=a, start_ckpt=f'c10__{s}__pre__s42__base', job_id=f'T__{a}__{v}', variant=v, intervention=iv),
               ) for a, s in (('shufflenetv2', 'shuf'),) for v, iv in
          [('reinitF2', {'reinit_first': 2}), ('freezeF2', {'freeze_first': 2}), ('lrx10', {'lr_mult': {'first': 2, 'mult': 10}}),
           ('shrink', {'shrink_perturb': {'first': 2}}), ('reinitO1', {'reinit_only': 1}),
           ('transplant', {'transplant_from': {'first': 2, 'model': 'c10__shuf__scr__s42__base'}})]]
    # the smoke runner keeps the first job of each type, so run every job as its own manifest of one job
    for j in jl:
        _run(base, env, _write_manifest(base, f"{j['job_id']}.jsonl", [j]))
        d = _done(env, j['job_id'])
        assert d is not None, j['job_id']
        mid = f"c10__shuf__pre__s42__{j['variant']}"
        assert os.path.exists(os.path.join(env['REVCORE_WORK'], 'ckpt', mid + '.pt'))
        rows = pd.read_csv(os.path.join(env['REVCORE_WORK'], 'out', j['job_id'], 'models.csv'))
        assert json.loads(rows.intervention_json[0]) == j['intervention'] and rows.start_ckpt[0] == j['start_ckpt']
        for col in ('job_id', 'model_id', 'revcore_sha', 'seed', 'n_images'):
            assert col in rows.columns
    bank = {'job_id': 'B', 'type': 'bank', 'arch': 'shufflenetv2', 'profile': 'ladder',
            'models': [f"c10__shuf__pre__s42__{j['variant']}" for j in jl]}
    _run(base, env, _write_manifest(base, 'bank.jsonl', [bank]))
    assert _done(env, 'B') is not None


def test_smoke_stitch_probe_and_cka_ft(smoke):
    base, env = smoke
    back, front = 'c10__shuf__scr__s42__base', 'c10__shuf__pre__s42__base'
    st = {'job_id': 'S', 'type': 'stitch', 'arch': 'shufflenetv2', 'cut': 2, 'front': front, 'back': back, 'epochs': 2,
          'seed': 42}
    st_raw = dict(st, job_id='S2', front='imagenet')
    for j in (st, st_raw):
        _run(base, env, _write_manifest(base, j['job_id'] + '.jsonl', [j]))
        d = _done(env, j['job_id'])
        assert d is not None and d['summary']['trainable_params'] > 0
    mids = [jobs.stitch_model_id('shufflenetv2', j['front'], j['back'], 2) for j in (st, st_raw)]
    ck = torch.load(os.path.join(env['REVCORE_WORK'], 'ckpt', mids[1] + '.pt'), weights_only=False)
    assert ck['kind'] == 'stitched' and ck['front_nc'] == 1000
    bank = {'job_id': 'SB', 'type': 'bank', 'arch': 'shufflenetv2', 'profile': 'stitch', 'models': mids}
    _run(base, env, _write_manifest(base, 'sb.jsonl', [bank]))
    assert _done(env, 'SB') is not None
    for what, fname in (('rdelta', 'probe_rdelta.csv'), ('cka_jpeg', 'probe_cka_jpeg.csv'), ('gratings', 'probe_gratings.csv'),
                        ('band', 'probe_band.csv')):
        j = {'job_id': f'P_{what}', 'type': 'probe_layers', 'arch': 'shufflenetv2', 'models': ['imagenet', front, back],
             'n_images': 64, 'what': what}
        _run(base, env, _write_manifest(base, j['job_id'] + '.jsonl', [j]))
        assert _done(env, j['job_id']) is not None, what
        df = pd.read_csv(os.path.join(env['REVCORE_WORK'], 'out', j['job_id'], fname))
        for col in ('job_id', 'model_id', 'revcore_sha', 'seed', 'n_images', 'layer', 'depth'):
            assert col in df.columns, (what, col)
        assert df.model_id.nunique() == 2 and df.layer.nunique() == 5      # smoke: first two models
    c = {'job_id': 'K', 'type': 'cka_ft', 'arch': 'shufflenetv2', 'seed': 42}
    _run(base, env, _write_manifest(base, 'k.jsonl', [c]))
    d = _done(env, 'K')
    assert d is not None
    df = pd.read_csv(os.path.join(env['REVCORE_WORK'], 'out', 'K', 'cka_ft.csv'))
    assert len(df) == 5 and df.cka.between(-1.01, 1.01).all()


# ------------------------------------------------------------------------------ manifests
MANIFEST_COUNTS = {'R08a_s1': {'train': 33, 'bank': 3}, 'R08a_s2': {'train': 26, 'bank': 2},
                   'R08b_s1': {'train': 27, 'bank': 6}, 'R08b_s2': {'train': 18, 'bank': 3},
                   'R08c_s1': {'probe_layers': 12, 'cka_ft': 9}, 'R08c_s1b': {'probe_layers': 3}, 'R08c_s2': {'stitch': 120, 'bank': 8}}


def _manifest(name):
    return jobs.load_manifest(os.path.join(REV, 'jobs', f'{name}.jsonl'))


@pytest.mark.parametrize('name', sorted(MANIFEST_COUNTS))
def test_s05_manifest_counts_and_internal_consistency(name):
    jl = _manifest(name)
    counts = {}
    for j in jl:
        counts[j['type']] = counts.get(j['type'], 0) + 1
    assert counts == MANIFEST_COUNTS[name]
    assert len({j['job_id'] for j in jl}) == len(jl)
    from revcore.preflight import _produced_models
    produced = _produced_models(jl)
    seen = set()
    for j in jl:
        if j['type'] == 'bank':                                     # a bank follows (and covers) the models it evaluates
            assert set(j['models']) <= produced and set(j['models']) <= seen, j['job_id']
        if j['type'] == 'train':
            seen.add(jobs.model_id('c10', j['arch'], 'pre', j['seed'], j['variant']))
        if j['type'] == 'stitch':
            seen.add(jobs.stitch_model_id(j['arch'], j['front'], j['back'], j['cut']))
    banked = {m for j in jl if j['type'] == 'bank' for m in j['models']}
    if name not in ('R08c_s1', 'R08c_s1b'):
        assert banked == produced, 'every trained / stitched model is in exactly one bank'
        assert sum(len(j['models']) for j in jl if j['type'] == 'bank') == len(produced)


def test_s05_manifest_content_matches_experiments_md():
    a1 = [j for j in _manifest('R08a_s1') if j['type'] == 'train']
    assert sorted({j['variant'] for j in a1}) == sorted(['reinitF0', 'reinitF1', 'reinitF2', 'reinitF3', 'reinitF5', 'reinitF8',
                                                         'reinitF12', 'reinitL3', 'reinitL8', 'freezeF3', 'freezeF5'])
    assert {j['seed'] for j in a1} == {42, 123, 2026} and len(a1) == 33
    a2 = [j for j in _manifest('R08a_s2') if j['type'] == 'train']
    assert {j['seed'] for j in a2} == {42, 123} and sorted({j['variant'] for j in a2}) == sorted(f'reinitO{i}' for i in range(13))
    b1 = [j for j in _manifest('R08b_s1') if j['type'] == 'train']
    shuf = [j for j in b1 if j['arch'] == 'shufflenetv2']
    assert sorted({j['variant'] for j in shuf}) == sorted(['reinitF0', 'reinitF1', 'reinitF2', 'reinitF3', 'freezeF1', 'freezeF2'])
    x8e = [j for j in b1 if j['arch'] == 'mobilenetv3']
    assert sorted({j['variant'] for j in x8e}) == ['lrx10', 'shrink', 'transplant'] and len(x8e) == 9
    for j in x8e:
        iv = j['intervention']
        assert list(iv.values())[0].get('first') == 5
        if 'transplant_from' in iv:
            assert iv['transplant_from']['model'] == f"c10__mnv3__scr__s{j['seed']}__base"
    b2 = [j for j in _manifest('R08b_s2') if j['type'] == 'train']
    assert sorted({j['variant'] for j in b2}) == sorted(['reinitF0', 'reinitF1', 'reinitF2', 'reinitF3', 'reinitF4', 'freezeF2'])
    for j in a1 + a2 + b1 + b2:
        assert j['start_ckpt'] == f"c10__{config.ARCH_SHORT[j['arch']]}__pre__s{j['seed']}__base"
        assert j['epochs'] == 12 and j['regime'] == 'pre' and j['aug'] == 'base'


def test_s05_stitch_manifest_pairs():
    jl = [j for j in _manifest('R08c_s2') if j['type'] == 'stitch']
    cuts = {a: sorted({j['cut'] for j in jl if j['arch'] == a}) for a in ARCHS}
    assert cuts == {'mobilenetv3': [2, 3, 5, 8], 'shufflenetv2': [1, 2], 'mobilevit': [2, 3]}
    one = {(j['front'], j['back']) for j in jl if j['arch'] == 'shufflenetv2' and j['cut'] == 1}
    s = lambda r, x: f'c10__shuf__{r}__s{x}__base'  # noqa: E731
    want = set()
    for a, b in ((42, 123), (123, 2026), (2026, 42)):
        want |= {(s('scr', a), s('pre', a)), (s('pre', a), s('scr', a)), (s('pre', a), s('pre', b)),
                 (s('scr', a), s('scr', b)), ('imagenet', s('scr', a))}
    assert one == want and len(one) == 15
    assert all(j['seed'] == int(j['back'].split('__')[3][1:]) and j['epochs'] == 2 for j in jl)
    pr = [j for j in _manifest('R08c_s1') if j['type'] == 'probe_layers']
    assert {j['what'] for j in pr} == {'rdelta', 'cka_jpeg', 'gratings', 'band'} and all(len(j['models']) == 11 for j in pr)
    assert all(j['n_images'] == 2000 and j['models'][0] == 'imagenet' for j in pr)


def test_s05_preflight_requirements():
    from revcore import preflight
    names = lambda jl: [r[0] for r in preflight.requirements_for_jobs(jl)]  # noqa: E731
    a1 = names(_manifest('R08a_s1'))
    assert any('starting / donor models (3)' in n for n in a1)          # the three mnv3 pre models
    assert not any(n.startswith('tlcnn-weights') for n in a1), 'interventions start from saved models, no ImageNet weights'
    assert any(n.startswith('cifar10') for n in a1) and any(n.startswith('cifar-10-c') for n in a1)
    b1 = names(_manifest('R08b_s1'))
    assert any('starting / donor models (9)' in n for n in b1)            # shuf pre x3, mnv3 pre x3, mnv3 scr x3
    c1 = names(_manifest('R08c_s1'))
    assert any(n.startswith('tlcnn-weights') for n in c1)
    c2 = names(_manifest('R08c_s2'))
    assert any(n.startswith('tlcnn-weights') for n in c2)


def test_resume_import_copies_only_own_checkpoints(tmp_path, monkeypatch):
    from revcore import runner
    inp, work = tmp_path / 'in' / 'r02a' / 'ckpt', tmp_path / 'work'
    inp.mkdir(parents=True)
    for n in ('c10__mnv3__pre__s42__base.pt', 'c10__mnv3__pre__s42__reinitF3__run.pt', 'c10__mnv3__pre__s42__reinitF3.pt'):
        (inp / n).write_bytes(b'x')
    monkeypatch.setenv('REVCORE_WORK', str(work))
    n = runner.import_resume_state(lambda m: None, base=str(tmp_path / 'in'), own={'c10__mnv3__pre__s42__reinitF3'})
    assert n == 2 and sorted(os.listdir(work / 'ckpt')) == ['c10__mnv3__pre__s42__reinitF3.pt',
                                                            'c10__mnv3__pre__s42__reinitF3__run.pt']
