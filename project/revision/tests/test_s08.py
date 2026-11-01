"""S08: Fourier heat maps (X9a), AdaIN cue-conflict shape bias (X9e) and the representation jobs (X16): basis and perturbation
properties, the sweep against a direct computation, stimulus construction and scoring (including the ImageNet re-normalisation
that fixes v1 defect B8), the CKA matrix against the pairwise routine, job validation, the manifests, and all new job types
through the real runner in SMOKE mode."""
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

from revcore import config, evalbank, fourier, jobs, models, probes, reprjobs, shapebias  # noqa: E402
from revcore.transforms import normalize_batch  # noqa: E402
from smoke_env import make_smoke_env  # noqa: E402


# ------------------------------------------------------------------------------------------- the basis
@pytest.mark.parametrize('ij', [(0, 0), (4, 0), (0, -8), (12, 20), (-60, 60), (60, 60), (-48, 16)])
def test_basis_has_unit_l2_norm(ij):
    u = fourier.fourier_basis(*ij)
    assert u.shape == (128, 128) and abs(float(u.double().norm()) - 1.0) < 1e-6
    assert abs(float((8 * u.double()).norm()) - 8.0) < 1e-5            # ||eps * U||_2 = eps


def test_basis_dc_symmetry_and_orthogonality():
    assert torch.allclose(fourier.fourier_basis(0, 0), torch.full((128, 128), 1 / 128), atol=1e-7)
    a, b = fourier.fourier_basis(4, 8), fourier.fourier_basis(-4, -8)
    assert torch.allclose(a, b, atol=1e-6)                              # (i, j) and (-i, -j) are the same image
    others = [(8, 4), (12, 8), (4, -8), (0, 8), (60, 8)]
    for ij in others:
        assert abs(float((a.double() * fourier.fourier_basis(*ij).double()).sum())) < 1e-5, ij
    # the basis oscillates along the stated axis: j varies along x (columns), i along y (rows)
    v = fourier.fourier_basis(0, 8)
    assert torch.allclose(v[0], v[100], atol=1e-6) and not torch.allclose(v[:, 0], v[:, 5], atol=1e-3)


def test_keyed_signs_are_pure_functions_of_their_key():
    s1 = fourier.keyed_signs(4, -8, 50)
    torch.manual_seed(123)
    np.random.seed(5)
    s2 = fourier.keyed_signs(4, -8, 50)
    assert torch.equal(s1, s2) and s1.shape == (50, 3) and set(s1.unique().tolist()) == {-1.0, 1.0}
    assert not torch.equal(s1, fourier.keyed_signs(4, 8, 50)) and not torch.equal(s1, fourier.keyed_signs(4, -8, 50, seed=1))
    assert abs(float(s1.mean())) < 0.4                                   # signs are balanced, not constant


def test_perturbation_amplitude_range_and_clipping():
    x = torch.full((6, 3, 128, 128), 0.5)
    u = fourier.fourier_basis(8, 12)
    s = fourier.keyed_signs(8, 12, 6)
    xp = fourier.perturb(x, u, s, 8)
    d = (xp - x).double()
    assert float(xp.min()) >= 0 and float(xp.max()) <= 1
    for b in range(6):
        for c in range(3):                                               # no clipping on mid-grey: per-channel L2 = eps exactly
            assert abs(float(d[b, c].norm()) - 8.0) < 1e-3
            assert torch.allclose(d[b, c], float(s[b, c]) * 8 * u.double(), atol=1e-5)
    xb = fourier.perturb(torch.ones(2, 3, 128, 128), u, fourier.keyed_signs(8, 12, 2), 64)       # a large eps is clipped
    assert float(xb.max()) <= 1 and float(xb.min()) >= 0 and float((xb < 1).float().mean()) > 0.1


class Tiny(nn.Module):
    """A small deterministic CNN with a real dependence on the input, for sweep tests."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Conv2d(3, 6, 5, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(24, 10))

    def forward(self, x):
        return self.net(x)


def test_sweep_matches_a_direct_computation():
    torch.manual_seed(0)
    x, y = torch.rand(24, 3, 128, 128), torch.randint(0, 10, (24,))
    mods = {'a': Tiny(1).eval(), 'b': Tiny(2).eval()}
    freqs, eps_list = [-32, 0, 32], [4, 8]
    err, clean = fourier.sweep(mods, x, y, freqs, eps_list, chunk=7, log=lambda *_: None)
    for m, mod in mods.items():
        assert abs(clean[m] - (1 - float((mod(normalize_batch(x)).argmax(1) == y).float().mean()))) < 1e-6
        for a, i in enumerate(freqs):
            for b, j in enumerate(freqs):
                for e in eps_list:
                    xp = x + e * fourier.keyed_signs(i, j, 24)[:, :, None, None] * fourier.fourier_basis(i, j)
                    want = 1 - float((mod(normalize_batch(xp.clamp(0, 1))).argmax(1) == y).float().mean())
                    assert abs(err[m][e][a, b] - want) < 1e-6, (m, i, j, e)
    assert err['a'][8].shape == (3, 3) and not np.array_equal(err['a'][8], err['b'][8])


def test_summary_bands_partition_the_grid_and_radial_bins_cover_it():
    freqs = list(fourier.FULL_FREQS)
    assert len(freqs) == 31 and freqs[0] == -60 and freqs[-1] == 60 and 0 in freqs
    err = np.random.RandomState(0).rand(31, 31)
    mean, bands, radial = fourier.summarise(err, freqs)
    ii, jj = np.meshgrid(freqs, freqs, indexing='ij')
    r = np.sqrt(ii ** 2 + jj ** 2)
    assert abs(mean - err.mean()) < 1e-12
    assert abs(bands['low'] - err[r < 16].mean()) < 1e-12 and abs(bands['high'] - err[r >= 40].mean()) < 1e-12
    assert sum(k for *_x, k in radial) == 961 and abs(sum(v * k for _lo, _hi, v, k in radial) / 961 - mean) < 1e-9
    assert len(fourier.PILOT_FREQS) == 7 and fourier.GRIDS['pilot']['eps'] == (1, 2, 4, 8, 16)


# ------------------------------------------------------------------------------- the cue-conflict stimuli
def labels_like_cifar(n=2000, seed=0):
    return np.random.RandomState(seed).randint(0, 10, n)


def test_content_selection_and_pairs():
    y = labels_like_cifar()
    idx = shapebias.select_content(y, 100)
    assert len(idx) == 900 and len(set(idx.tolist())) == 900 and list(idx) == sorted(idx)
    counts = np.bincount(y[idx], minlength=10)
    assert counts[shapebias.FROG] == 0 and all(counts[c] == 100 for c in range(10) if c != shapebias.FROG)
    assert np.array_equal(idx, shapebias.select_content(y, 100))
    style_lab = np.array([c for c in range(10) if c != shapebias.FROG] * 20)
    pairs = shapebias.build_pairs(idx, y[idx], style_lab)
    assert len(pairs['alpha']) == 900 * 2 * 2 == 3600
    assert (pairs['content_label'] != pairs['style_label']).all()                     # always a different class
    assert set(pairs['alpha'].tolist()) == {0.5, 1.0} and (pairs['style_label'] != shapebias.FROG).all()
    a = pairs['style_pos'].reshape(-1, 2, 2)                                           # (content, draw, alpha)
    assert (a[:, :, 0] == a[:, :, 1]).all()                                            # a draw's style image is shared by the alphas
    assert (a[:, 0, 0] != a[:, 1, 0]).mean() > 0.5                                     # the two draws mostly differ
    assert np.array_equal(pairs['style_pos'], shapebias.build_pairs(idx, y[idx], style_lab)['style_pos'])


@pytest.fixture(scope='module')
def adain_random(tmp_path_factory):
    from revcore import adain
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp('adain')
    torch.save(adain.build_vgg().state_dict(), d / 'v.pth')
    torch.save(adain.build_decoder().state_dict(), d / 'd.pth')
    return adain.load_models(str(d / 'v.pth'), str(d / 'd.pth'))


def test_stylise_routes_content_style_and_alpha_correctly():
    """With identity encoder / decoder the AdaIN output is exactly predictable: alpha = 1 gives the style image's channel
    statistics, alpha = 0.5 the midpoint with the content, and the style index picks which style is used."""
    r = np.random.RandomState(0)
    content = r.randint(110, 150, (3, 32, 32, 3)).astype(np.uint8)
    style = np.stack([r.randint(60, 120, (96, 96, 3)), r.randint(140, 200, (96, 96, 3))]).astype(np.uint8)
    ident = nn.Identity()
    pairs = {'content_pos': np.array([0, 0, 1, 1, 2]), 'style_pos': np.array([0, 1, 0, 1, 1]),
             'alpha': np.array([1.0, 1.0, 1.0, 1.0, 0.5])}
    out = shapebias.stylise_pairs(ident, ident, content, style, pairs, torch.device('cpu'), batch=2).astype(float)
    mean = out.mean(axis=(1, 2))                                              # [P, 3] channel means of the stylised images
    assert np.allclose(mean[[0, 2]], style[0].mean((0, 1)), atol=3) and np.allclose(mean[[1, 3]], style[1].mean((0, 1)), atol=3)
    assert mean[0].mean() < 100 < 130 < mean[1].mean()                         # the two styles give different outputs
    mid = 0.5 * style[1].mean((0, 1)) + 0.5 * content[2].astype(float).mean((0, 1))
    assert np.allclose(mean[4], mid, atol=4)
    for k in range(5):
        assert out[k].shape == (128, 128, 3)


def test_stylise_with_the_adain_networks_has_the_right_shape(adain_random):
    enc, dec = adain_random
    r = np.random.RandomState(0)
    content = r.randint(0, 255, (2, 32, 32, 3)).astype(np.uint8)
    style = r.randint(0, 255, (2, 96, 96, 3)).astype(np.uint8)
    pairs = {'content_pos': np.array([0, 1]), 'style_pos': np.array([1, 0]), 'alpha': np.array([0.5, 1.0])}
    a = shapebias.stylise_pairs(enc, dec, content, style, pairs, torch.device('cpu'), batch=1)
    b = shapebias.stylise_pairs(enc, dec, content, style, pairs, torch.device('cpu'), batch=2)
    assert a.shape == (2, 128, 128, 3) and a.dtype == np.uint8 and np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_scoring_applies_the_imagenet_normalisation_and_masks_frog():
    """B8: the stylised output must reach the classifier ImageNet-normalised, exactly like every other evaluation input."""
    seen = []

    class Spy(nn.Module):
        def forward(self, x):
            seen.append(x.clone())
            z = torch.zeros(x.shape[0], 10)
            z[:, shapebias.FROG] = 100.0           # the frog logit would win without the mask
            z[:, 3] = 1.0
            return z
    imgs = np.random.RandomState(0).randint(0, 255, (5, 128, 128, 3)).astype(np.uint8)
    logits = shapebias.predict(Spy(), imgs, torch.device('cpu'))
    want = normalize_batch(torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0)
    assert torch.equal(seen[0], want) and float(seen[0].min()) < -1.0 and float(seen[0].max()) > 1.0     # not [0, 1] input
    raw = shapebias.predict(Spy(), imgs, torch.device('cpu'), normalise=False)
    assert float(seen[1].min()) >= 0 and float(seen[1].max()) <= 1 and raw.shape == (5, 10)
    assert (logits.argmax(1) == shapebias.FROG).all() and (shapebias.masked_decision(logits) == 3).all()


def test_cue_stats_counts_bootstrap_and_filters():
    n = 400
    r = np.random.RandomState(1)
    content, style = r.randint(0, 9, n), r.randint(0, 9, n)
    style = np.where(style == content, (style + 1) % 9, style)
    kind = r.choice(['shape', 'texture', 'other'], size=n, p=[0.6, 0.2, 0.2])
    pred = np.where(kind == 'shape', content, np.where(kind == 'texture', style, 9))
    alpha = np.where(np.arange(n) % 2 == 0, 0.5, 1.0)
    keep = r.rand(n) > 0.25
    row = shapebias.cue_stats(pred, content, style, keep, alpha, None, ('m', 'all'))
    assert row['n_pairs'] == int(keep.sum()) and row['n_shape'] == int(((kind == 'shape') & keep).sum())
    assert row['n_texture'] == int(((kind == 'texture') & keep).sum()) and row['n_decisive'] == row['n_shape'] + row['n_texture']
    assert abs(row['shape_bias'] - row['n_shape'] / row['n_decisive']) < 1e-12 and 0.6 < row['shape_bias'] < 0.85
    assert row['ci_lo'] < row['shape_bias'] < row['ci_hi'] and row['ci_hi'] - row['ci_lo'] < 0.2
    half = shapebias.cue_stats(pred, content, style, keep, alpha, 0.5, ('m', 0.5))
    assert half['n_pairs'] == int((keep & (alpha == 0.5)).sum())
    assert row == shapebias.cue_stats(pred, content, style, keep, alpha, None, ('m', 'all'))       # the bootstrap is keyed
    none = shapebias.cue_stats(np.full(n, 9), content, style, keep, alpha, None, ('m', 'x'))
    assert none['n_decisive'] == 0 and np.isnan(none['shape_bias']) and np.isnan(none['ci_lo'])


def test_eq4_proxy_definition_and_bank_table():
    acc = {'elastic_transform': 0.6, 'pixelate': 0.4, 'defocus_blur': 0.5, 'motion_blur': 0.5}
    assert abs(shapebias.eq4_proxy(acc) - 1.0) < 1e-12
    acc['elastic_transform'], acc['pixelate'] = 0.9, 0.7
    assert abs(shapebias.eq4_proxy(acc) - 0.8 / 0.5) < 1e-12
    rows = [{'model_id': m, 'cond_id': f'c10c_{c}_s{s}', 'acc': base + 0.01 * s + (0.2 if c in shapebias.TEXTURE_DISRUPTING else 0)}
            for m, base in (('m1', 0.4), ('m2', 0.5)) for c in shapebias.TEXTURE_DISRUPTING + shapebias.SHAPE_DISRUPTING
            for s in range(1, 6)]
    p = shapebias.eq4_from_metrics(pd.DataFrame(rows))
    assert p['m1'] > 1 and abs(p['m1'] - (0.43 + 0.2) / 0.43) < 1e-9 and p['m1'] > p['m2']
    with pytest.raises(ValueError):
        shapebias.eq4_from_metrics(pd.DataFrame(rows[:-1]))


# ---------------------------------------------------------------------------------- representation
def calibrated(arch, seed):
    torch.manual_seed(seed)
    m = models.build_model(arch, pretrained=False).train()
    with torch.no_grad():
        for _ in range(6):
            m(torch.rand(32, 3, 128, 128))
    return m.eval()


def test_pair_table_for_ext5():
    ids = [jobs.model_id('c10', 'mobilenetv3', r, s, 'base') for s in config.EXT5 for r in ('pre', 'scr')]
    t = reprjobs.pair_table(ids)
    kinds = [k for *_ab, k in t]
    assert len(t) == 25 and kinds.count('pre_scr') == 5 and kinds.count('pre_pre') == 10 and kinds.count('scr_scr') == 10
    assert all(evalbank.parse_model_id(a)['seed'] == evalbank.parse_model_id(b)['seed'] for a, b, k in t if k == 'pre_scr')
    assert all(evalbank.parse_model_id(a)['seed'] != evalbank.parse_model_id(b)['seed'] for a, b, k in t if k != 'pre_scr')
    assert len({(a, b) for a, b, _k in t}) == 25
    with pytest.raises(ValueError):
        reprjobs.pair_table([jobs.model_id('c10', 'mobilenetv3', 'pre', 42, 'photo')])


def test_cka_matrix_equals_the_pairwise_routine_and_self_cka_is_one():
    mods = {'a': calibrated('shufflenetv2', 0), 'b': calibrated('shufflenetv2', 1), 'c': calibrated('shufflenetv2', 2)}
    x = torch.rand(40, 3, 128, 128)
    dev = torch.device('cpu')
    pairs = [('a', 'b'), ('b', 'c'), ('a', 'c'), ('a', 'a')]
    res, var, order = probes.cka_matrix(mods, 'shufflenetv2', x, pairs, dev, batch=20, max_layers=2)       # several layer groups
    assert len(order) == 5 and set(var) == {'a', 'b', 'c'} and all(set(v) == set(order) for v in var.values())
    for a, b in pairs[:3]:
        ref, _v, _o = probes.cka_between_models(mods[a], mods[b], 'shufflenetv2', x, dev, batch=20)
        for k in order:
            assert abs(res[(a, b)][k] - ref[k]) < 1e-9, (a, b, k)
    assert all(abs(v - 1.0) < 1e-9 for v in res[('a', 'a')].values())                                      # CKA(X, X) = 1
    assert np.isfinite(list(res[('a', 'b')].values())).all() and max(res[('a', 'b')].values()) < 1.0


def test_davies_bouldin_orders_separated_and_mixed_clusters():
    from sklearn.metrics import davies_bouldin_score
    r = np.random.RandomState(0)
    y = np.repeat(np.arange(5), 60)
    good = np.eye(5)[y] * 8 + r.randn(300, 5)
    assert davies_bouldin_score(good, y) < davies_bouldin_score(r.randn(300, 5), y)


# ------------------------------------------------------------------------------------ job validation
def hm(**kw):
    ids = [jobs.model_id('c10', 'mobilenetv3', r, s, 'base') for s in config.SEC3 for r in ('pre', 'scr')]
    return {'job_id': 'h', 'type': 'heatmap', 'arch': 'mobilenetv3', 'models': ids, 'eps': [4, 8], 'grid': 'full', 'n_images': 1000, **kw}


def test_s08_job_validation():
    jobs.validate_job(hm())
    jobs.validate_job(hm(grid='pilot', eps=[1, 2, 4, 8, 16], n_images=200))
    for bad in ({'eps': [4]}, {'n_images': 500}, {'grid': 'small'}, {'arch': 'mobilevit'}, {'models': []},
                {'models': ['c10__mnv3__pre__s42__photo']}, {'models': ['c10__mnv3__pre__s42__base'] * 2},
                {'grid': 'pilot'}):
        with pytest.raises(jobs.JobSpecError):
            jobs.validate_job(hm(**bad))
    ids = [jobs.model_id('c10', 'mobilevit', r, s, 'base') for s in config.EXT5 for r in ('pre', 'scr')]
    jobs.validate_job({'job_id': 'c', 'type': 'cue_conflict', 'models': ids})
    jobs.validate_job({'job_id': 'r', 'type': 'repr', 'arch': 'mobilevit', 'models': ids, 'what': 'cka_pair'})
    jobs.validate_job({'job_id': 'r', 'type': 'repr', 'arch': 'mobilevit', 'models': ids, 'what': 'db'})
    for bad in ({'what': 'tsne'}, {'models': ids[:2]}, {'models': ids[::2]}, {'arch': 'mobilenetv3'}):
        with pytest.raises(jobs.JobSpecError):
            jobs.validate_job({'job_id': 'r', 'type': 'repr', 'arch': 'mobilevit', 'models': ids, 'what': 'cka_pair', **bad})


def load(name):
    p = os.path.join(REV, 'jobs', f'{name}.jsonl')
    if not os.path.exists(p):
        pytest.skip('S08 manifests are generated by tools/make_S08.py')
    return jobs.load_manifest(p)


def test_manifests_cover_x9a_x9e_x16():
    a1, a2, b = load('R12a_s1'), load('R12a_s2'), load('R12b')
    hms = [j for j in a1 + a2 if j['type'] == 'heatmap']
    assert sorted((j['arch'], j['grid']) for j in hms) == sorted((a, g) for a in ('mobilenetv3', 'shufflenetv2', 'mobilevit')
                                                                 for g in ('full', 'pilot'))
    assert {m for j in hms for m in j['models']} == {jobs.model_id('c10', a, r, s, 'base') for a in config.ARCHS
                                                     for r in ('pre', 'scr') for s in config.SEC3}
    assert {j['arch'] for j in a1 if j['type'] == 'heatmap'} == {'mobilenetv3', 'shufflenetv2'} and {j['arch'] for j in a2} == {'mobilevit'}
    cue = [j for j in b if j['type'] == 'cue_conflict']
    assert len(cue) == 1 and len(cue[0]['models']) == 30 and len({m.split('__')[1] for m in cue[0]['models']}) == 3
    reps = [j for j in b if j['type'] == 'repr']
    assert sorted((j['arch'], j['what']) for j in reps) == sorted((a, w) for a in config.ARCHS for w in ('cka_pair', 'db'))
    assert all(len(j['models']) == 10 for j in reps) and len(b) == 7
    ids = [j['job_id'] for j in a1 + a2 + b]
    assert len(ids) == len(set(ids)) == 13


def test_preflight_lists_the_inputs_of_the_s08_jobs():
    from revcore import preflight
    names = [r[0] for r in preflight.requirements_for_jobs(load('R12b'))]
    assert any('style_pool.npz' in n for n in names) and any('starting / donor models (30)' in n for n in names)
    assert any(n.startswith('cifar10') for n in names) and not any(n.startswith('tlcnn-weights') for n in names)
    names = [r[0] for r in preflight.requirements_for_jobs(load('R12a_s1'))]
    assert any('starting / donor models (12)' in n for n in names) and not any('style_pool' in n for n in names)


# --------------------------------------------------------------------- the job types through the runner
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('s08smoke')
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


def test_s08_jobs_run_in_smoke(smoke):
    base, env = smoke
    work = os.path.join(base, 'w_s08')
    arch = 'shufflenetv2'
    ids = [jobs.model_id('c10', arch, r, s, 'base') for s in config.EXT5 for r in ('pre', 'scr')]
    six = ids[:6]
    jl = [{'job_id': 'H', 'type': 'heatmap', 'arch': arch, 'models': six, 'eps': [4, 8], 'grid': 'full', 'n_images': 1000},
          {'job_id': 'HP', 'type': 'heatmap', 'arch': arch, 'models': six, 'eps': [1, 2, 4, 8, 16], 'grid': 'pilot', 'n_images': 200,
           'after': 'H'},
          {'job_id': 'C', 'type': 'cue_conflict', 'models': ids, 'after': 'H'},
          {'job_id': 'K', 'type': 'repr', 'arch': arch, 'models': ids, 'what': 'cka_pair', 'after': 'H'},
          {'job_id': 'D', 'type': 'repr', 'arch': arch, 'models': ids, 'what': 'db', 'after': 'H'}]
    run_manifest(base, env, work, jl)
    out = os.path.join(work, 'out')
    for jid in ('H', 'HP', 'C', 'K', 'D'):
        assert os.path.exists(os.path.join(out, jid, 'done.json')), jid
    h = pd.read_csv(os.path.join(out, 'H', 'heatmap_summary.csv'))
    assert len(h) == 2 * 2 and h.mean_err.between(0, 1).all() and {'low_band_err', 'mid_band_err', 'high_band_err', 'clean_err'} <= set(h)
    npz = np.load(os.path.join(out, 'H', 'heatmaps', f'{h.model_id[0]}_eps{h.eps[0]}.npz'))
    assert npz['err'].shape == (5, 5) and list(npz['freqs']) == list(fourier.SMOKE_FREQS)
    assert {'job_id', 'model_id', 'revcore_sha', 'seed', 'n_images'} <= set(h.columns)
    c = pd.read_csv(os.path.join(out, 'C', 'cue_conflict.csv'))
    assert len(c) == 4 * 3 and set(c.alpha.astype(str)) == {'0.5', '1.0', 'all'} and (c.n_shape + c.n_texture == c.n_decisive).all()
    assert os.path.exists(os.path.join(out, 'C', 'cue_grid.png')) and os.path.exists(os.path.join(out, 'C', 'cue_predictions.npz'))
    assert os.path.exists(os.path.join(work, 'cue_cache', 'cue_set.npz'))
    k = pd.read_csv(os.path.join(out, 'K', 'repr.csv'))
    assert {'pre_scr', 'pre_pre', 'scr_scr'} == set(k.pair_type) and k.layer.nunique() == 5
    assert {'job_id', 'model_id', 'revcore_sha', 'seed', 'n_images', 'cka_debiased'} <= set(k.columns)
    d = pd.read_csv(os.path.join(out, 'D', 'db.csv'))
    assert len(d) == 4 * 2 and set(d.space) == {'raw', 'tsne'} and np.isfinite(d.db_index).all()
