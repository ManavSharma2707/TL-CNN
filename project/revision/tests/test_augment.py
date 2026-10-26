"""S06: the X10 augmentation policies -- valid [0,1] outputs of the right shape, parameter ranges over 10,000 draws, the
photometric operations are the evaluation functions, the AugMix JSD loss, the policy loader, the `train` job type with a
policy (SMOKE, through the real runner) and the R09 manifests."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import augment, config, corruptions, data, fractals, jobs, models, seeding, train  # noqa: E402
from revcore.transforms import build_transforms  # noqa: E402
from smoke_env import make_smoke_env  # noqa: E402

DRAWS = 10_000


def natural_image(seed=0, size=128):
    """A structured RGB test image (smooth gradients + edges + noise): equalize / autocontrast / JPEG all act on it."""
    r = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    base = np.stack([np.sin(6 * xx + seed) * 0.5 + 0.5, np.cos(5 * yy) * 0.5 + 0.5, (xx * yy)], axis=-1)
    base[size // 3:size // 2, :, :] = 1 - base[size // 3:size // 2, :, :]
    img = np.clip(base + r.randn(size, size, 3) * 0.04, 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))


@pytest.fixture(scope='module')
def mixing():
    return fractals.generate(6, seed=0)


def make(name, mixing_set):
    return augment.make_policy(name, mixing_set if name == 'pixmix' else None)


# ------------------------------------------------------------------------------------------------ registry
def test_policy_names_agree_with_the_job_schema():
    assert augment.POLICIES == jobs.AUG_POLICIES
    assert set(augment.N_VIEWS) == set(augment.POLICIES)
    assert [p for p in augment.POLICIES if augment.N_VIEWS[p] == 3] == ['augmix', 'augmix_photo']
    for p in augment.POLICIES:
        assert augment.make_policy(p, np.zeros((2, 128, 128, 3), np.uint8)).n_views == augment.N_VIEWS[p]
    with pytest.raises(ValueError):
        augment.make_policy('cutmix')
    with pytest.raises(ValueError):
        augment.make_policy('pixmix', None)          # PixMix without a mixing set fails loudly


def test_base_transform_is_the_first_part_of_the_base_recipe():
    ref = build_transforms(128)[0].transforms[:4]
    mine = augment.base_pil_transform(128).transforms
    assert [repr(t) for t in ref] == [repr(t) for t in mine]


# ----------------------------------------------------------------------------------------------- outputs
@pytest.mark.parametrize('name', augment.POLICIES)
def test_policy_returns_valid_unit_range_tensors(name, mixing):
    pol = make(name, mixing)
    rng = np.random.RandomState(1)
    for k in range(25):
        views = pol(natural_image(k), rng)
        assert len(views) == pol.n_views
        for v in views:
            assert isinstance(v, torch.Tensor) and v.shape == (3, 128, 128) and v.dtype == torch.float32
            assert torch.isfinite(v).all() and float(v.min()) >= 0.0 and float(v.max()) <= 1.0, (name, k)
            assert v.is_contiguous()


@pytest.mark.parametrize('name', ('augmix', 'augmix_photo'))
def test_augmix_views_are_the_clean_image_and_two_changed_views(name):
    pol = augment.make_policy(name)
    img = natural_image(3)
    clean, a1, a2 = pol(img, np.random.RandomState(5))
    assert torch.equal(clean, T.functional.to_tensor(img))
    assert not torch.equal(a1, a2) and float((a1 - clean).abs().mean()) > 1e-3 and float((a2 - clean).abs().mean()) > 1e-3


def test_policies_change_the_image_but_not_always(mixing):
    img = natural_image(2)
    clean = T.functional.to_tensor(img)
    for name in ('photo', 'photo_heldout', 'webp_only', 'bright_only', 'lowpass', 'pixmix'):
        pol = make(name, mixing)
        rng = np.random.RandomState(11)
        same = sum(torch.equal(pol(img, rng)[0], clean) for _ in range(60))
        if name == 'pixmix':
            assert same < 60
        elif name in ('photo', 'photo_heldout'):
            assert 3 < same < 30, (name, same)           # two independent p = 0.5 operations: unchanged with p = 0.25
        else:
            assert 14 < same < 46, (name, same)          # one p = 0.5 operation (loose binomial bounds)


# ---------------------------------------------------------------------------------------- parameter ranges
def test_augmix_op_parameters_stay_in_the_canonical_ranges():
    rng = np.random.RandomState(0)
    lv = np.array([augment.sample_level(3, rng) for _ in range(DRAWS)])
    assert lv.min() >= 0.1 and lv.max() <= 3.0
    rot = np.array([augment.param_rotate(3, rng) for _ in range(DRAWS)])
    assert np.abs(rot).max() <= 9 and np.abs(rot).max() >= 8 and (rot < 0).any() and (rot > 0).any()
    sh = np.array([augment.param_shear(3, rng) for _ in range(DRAWS)])
    assert np.abs(sh).max() <= 0.09 + 1e-12 and (sh < 0).any() and (sh > 0).any()
    tr = np.array([augment.param_translate(3, 128, rng) for _ in range(DRAWS)])
    assert np.abs(tr).max() <= 12 and np.abs(tr).max() >= 11
    bits = np.array([augment.param_posterize_bits(3, rng) for _ in range(DRAWS)])
    assert set(bits.tolist()) == {3, 4}
    thr = np.array([augment.param_solarize_threshold(3, rng) for _ in range(DRAWS)])
    assert thr.max() <= 256 and thr.min() >= 256 - 76


def test_nearest_translation_equals_the_canonical_bilinear_one():
    rng = np.random.RandomState(0)
    for k in range(6):
        img = natural_image(k)
        for px in list(range(-12, 13)) + [int(v) for v in rng.randint(-40, 41, 10)]:
            for coeffs in ((1, 0, px, 0, 1, 0), (1, 0, 0, 0, 1, px)):
                ref = img.transform(img.size, Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR)
                got = img.transform(img.size, Image.Transform.AFFINE, coeffs, resample=Image.Resampling.NEAREST)
                assert np.array_equal(np.asarray(ref), np.asarray(got)), (k, px, coeffs)


def test_augmix_ops_return_rgb_images_of_the_same_size():
    img = natural_image(4)
    rng = np.random.RandomState(2)
    for op in augment.AUGMIX_OPS + augment.PHOTO_OPS:
        for _ in range(5):
            out = op(img, 3, rng)
            assert out.mode == 'RGB' and out.size == img.size, op.__name__


def test_augmix_op_set_has_no_photometric_ops():
    names = {op.__name__ for op in augment.AUGMIX_OPS}
    assert names == {'op_autocontrast', 'op_equalize', 'op_posterize', 'op_rotate', 'op_solarize', 'op_shear_x',
                     'op_shear_y', 'op_translate_x', 'op_translate_y'}
    assert {op.__name__ for op in augment.AugMix(photo=True).ops} == names | {'op_jpeg', 'op_brightness', 'op_gaussian_noise'}
    assert len(augment.AugMix().ops) == 9 and len(augment.AugMix(photo=True).ops) == 12


def draws(policy, n=DRAWS, seed=0):
    rng = np.random.RandomState(seed)
    return [policy.draw(rng) for _ in range(n)]


def test_photo_ranges():
    ds = draws(augment.Photometric('photo'))
    q = [d['jpeg_q'] for d in ds if d['jpeg_q'] is not None]
    b = [d['brightness'] for d in ds if d['brightness'] is not None]
    s = [d['sigma'] for d in ds if d['brightness'] is not None]
    assert min(q) == 5 and max(q) == 95 and all(isinstance(x, int) for x in q)
    assert 0.1 <= min(b) < 0.11 and 0.99 < max(b) <= 1.0 and 0.0 <= min(s) < 0.002 and 0.198 < max(s) <= 0.2
    assert abs(len(q) / DRAWS - 0.5) < 0.03 and abs(len(b) / DRAWS - 0.5) < 0.03          # p = 0.5 each, independent
    assert all(d['webp_q'] is None for d in ds)


def test_photo_heldout_never_leaves_its_range():
    ds = draws(augment.Photometric('photo_heldout'))
    q = [d['jpeg_q'] for d in ds if d['jpeg_q'] is not None]
    b = [d['brightness'] for d in ds if d['brightness'] is not None]
    s = [d['sigma'] for d in ds if d['brightness'] is not None]
    assert min(q) >= 30 and max(q) == 95          # excludes every test regime q <= 10
    assert min(b) >= 0.3 and max(b) <= 1.0
    assert max(s) <= 0.05 and min(s) >= 0.0        # excludes sigma >= 0.06


def test_webp_only_and_bright_only():
    w = draws(augment.Photometric('webp_only'))
    q = [d['webp_q'] for d in w if d['webp_q'] is not None]
    assert min(q) == 0 and max(q) == 95 and all(d['jpeg_q'] is None and d['brightness'] is None for d in w)
    assert abs(len(q) / DRAWS - 0.5) < 0.03
    b = draws(augment.Photometric('bright_only'))
    vals = [d['brightness'] for d in b if d['brightness'] is not None]
    assert 0.1 <= min(vals) and max(vals) <= 1.0
    assert all(d['sigma'] is None and d['jpeg_q'] is None and d['webp_q'] is None for d in b)       # no noise


def test_lowpass_radius_range():
    rs = draws(augment.LowPass())
    r = [x for x in rs if x is not None]
    assert min(r) == 8 and max(r) == 48 and abs(len(r) / DRAWS - 0.5) < 0.03


# ----------------------------------------------------- the photometric operations are the evaluation functions
def test_photometric_ops_equal_the_evaluation_code():
    from revcore import codecs
    img = natural_image(7)
    x = T.functional.to_tensor(img)
    pol = augment.Photometric('photo')
    assert torch.equal(pol.apply(x, {'jpeg_q': 5, 'webp_q': None, 'brightness': None, 'sigma': None}),
                       corruptions.jpeg(x.unsqueeze(0), quality=5)[0])
    got = augment.Photometric('webp_only').apply(x, {'jpeg_q': None, 'webp_q': 20, 'brightness': None, 'sigma': None})
    ref = codecs.uint8_to_tensor(codecs.decode_image(codecs.encode_webp(codecs.tensor_to_uint8(x), 20, 4)))
    assert torch.equal(got, ref)
    assert torch.equal(augment.lowpass_tensor(x, 16), corruptions.fft_filter(x.unsqueeze(0), 16, 'low')[0])
    b = augment.brightness_noise_tensor(x, 0.25, None)
    assert torch.equal(b, (x * 0.25).clamp(0, 1))
    n = augment.brightness_noise_tensor(x, 0.5, 0.1, np.random.RandomState(0))
    assert not torch.equal(n, (x * 0.5).clamp(0, 1)) and float(n.min()) >= 0 and float(n.max()) <= 1


def test_op_jpeg_is_near_lossless_roundtrip_of_the_tensor_path():
    img = natural_image(8)
    out = augment.op_jpeg(img, 3, np.random.RandomState(4))
    assert out.mode == 'RGB' and out.size == img.size
    d = np.abs(np.asarray(out, np.int16) - np.asarray(img, np.int16))
    assert d.mean() < 25            # JPEG at q in [5, 95]: changed, but still the same picture


# ------------------------------------------------------------------------------------------------ PixMix
def test_pixmix_mixing_functions_are_finite_and_unit_range():
    rng = np.random.RandomState(3)
    for _ in range(2000):
        x1, x2 = rng.rand(8, 8, 3).astype(np.float32), rng.rand(8, 8, 3).astype(np.float32)
        x2[rng.rand(8, 8, 3) < 0.1] = 0.0                      # exact zeros: the multiply branch clips the base of a negative power
        x1[rng.rand(8, 8, 3) < 0.1] = 0.0
        for f in augment.PIXMIX_MIXINGS:
            with np.errstate(all='raise'):
                out = np.clip(f(x1, x2, 3, rng), 0, 1)
            assert np.isfinite(out).all() and out.dtype == np.float32


def test_pixmix_uses_the_mixing_pictures(mixing):
    pol = augment.make_policy('pixmix', mixing)
    img = natural_image(1)
    clean = T.functional.to_tensor(img)
    rng = np.random.RandomState(0)
    outs = [pol(img, rng)[0] for _ in range(200)]
    # mixed pictures differ from the clean image (a mixing round happened) in most draws
    assert sum(float((o - clean).abs().mean()) > 1e-2 for o in outs) > 100
    # a mixing set of a different image size is resized (no crash)
    small = augment.PixMix(np.random.RandomState(0).randint(0, 255, (3, 64, 64, 3)).astype(np.uint8))
    assert small(img, np.random.RandomState(1))[0].shape == (3, 128, 128)


def test_load_mixing_set_standin_only_in_smoke(monkeypatch, tmp_path):
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    monkeypatch.setattr(config, 'SMOKE', False)
    with pytest.raises(config.InputNotFound):
        augment.load_mixing_set()                       # a real run without the fractal cache fails loudly
    monkeypatch.setattr(config, 'SMOKE', True)
    m = augment.load_mixing_set()
    assert m.shape == (8, 128, 128, 3) and m.dtype == np.uint8


def test_load_mixing_set_reads_the_r01a_cache(monkeypatch, tmp_path):
    root = tmp_path / 'tlcnn-cache-c10' / 'cache' / 'c10'
    root.mkdir(parents=True)
    np.savez_compressed(root / 'fractals_ifs128.npz', images=fractals.generate(3, seed=0))
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    monkeypatch.setattr(config, 'SMOKE', True)
    assert augment.load_mixing_set().shape == (3, 128, 128, 3)
    bad = tmp_path / 'tlcnn-cache-c10' / 'cache' / 'c10' / 'fractals_ifs128.npz'
    np.savez_compressed(bad, images=np.zeros((3, 64, 64, 3), np.uint8))
    with pytest.raises(ValueError):
        augment.load_mixing_set()


# ----------------------------------------------------------------------------------------------- JSD loss
def v1_jsd(lc, l1, l2):
    """The AugMix consistency term exactly as written in the v1 E4 notebook."""
    pc, p1, p2 = F.softmax(lc, 1), F.softmax(l1, 1), F.softmax(l2, 1)
    lm = ((pc + p1 + p2) / 3.0).clamp(1e-7, 1.0).log()
    return (F.kl_div(lm, pc, reduction='batchmean') + F.kl_div(lm, p1, reduction='batchmean')
            + F.kl_div(lm, p2, reduction='batchmean')) / 3.0


def test_jsd_matches_v1_and_has_the_right_limits():
    g = torch.Generator().manual_seed(0)
    a, b, c = (torch.randn(32, 10, generator=g) * 3 for _ in range(3))
    assert torch.allclose(train.jsd_consistency(a, b, c), v1_jsd(a, b, c), atol=1e-6)
    assert float(train.jsd_consistency(a, a, a)) < 1e-6                      # identical views: no penalty
    assert float(train.jsd_consistency(a, b, c)) > 0.01
    one_hot = torch.eye(10)[:3] * 50.0                                       # three different, fully confident views
    j = float(train.jsd_consistency(one_hot[0:1], one_hot[1:2], one_hot[2:3]))
    assert abs(j - np.log(3)) < 1e-3                                         # JS of three disjoint point masses = ln 3
    assert torch.allclose(train.jsd_consistency(a.half().float(), b, c), v1_jsd(a.half().float(), b, c), atol=1e-6)


def test_jsd_epoch_trains_and_matches_the_loop_contract():
    torch.manual_seed(0)
    model = models.build_model('shufflenetv2', pretrained=False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    xs = [torch.rand(16, 3, 128, 128) for _ in range(3)]
    y = torch.randint(0, 10, (16,))
    loader = [(*xs, y), (*xs, y)]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=2)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    loss, acc = train._run_epoch_train_jsd(model, loader, opt, sched, scaler, torch.nn.CrossEntropyLoss(),
                                           torch.device('cpu'), augment.JSD_WEIGHT)
    assert np.isfinite(loss) and 0.0 <= acc <= 1.0
    assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items() if v.is_floating_point())


def test_jsd_path_is_only_taken_when_asked(tmp_path, monkeypatch):
    """With jsd_weight=None `train_model` is the v1 loop; with a weight it needs 4-tuples."""
    monkeypatch.setattr(config, 'SMOKE', True)
    root = str(tmp_path / 'c10')
    data.make_synthetic_cifar10(root, n_train=320, n_test=64, seed=2)
    seeding.seed_everything(3)
    d = data.load_cifar10(root, 128, val_split=64)
    vl = data.make_dataloader(d['val'], 64, False, 0, 3)
    tl = augment.policy_train_loader('augmix', 3, d['train'].indices, root, 0)
    xc, xa1, xa2, y = next(iter(tl))
    assert xc.shape == xa1.shape == xa2.shape == (256, 3, 128, 128) and y.shape == (256,)
    m = models.build_model('shufflenetv2', pretrained=False)
    out, best_val, hist = train.train_model(m, tl, vl, 'jsd', epochs=1, resume=False, device=torch.device('cpu'),
                                            ckpt_dir=str(tmp_path / 'ck'), jsd_weight=augment.JSD_WEIGHT)
    assert len(hist['train_loss']) == 1 and np.isfinite(hist['train_loss'][0])


# ---------------------------------------------------------------------------------------------- the loader
def test_policy_loader_keeps_the_base_split_batch_and_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'SMOKE', True)
    root = str(tmp_path / 'c10')
    data.make_synthetic_cifar10(root, n_train=640, n_test=64, seed=2)
    seeding.seed_everything(7)
    d, base_loader, _v, _t, _r = data.cifar10_loaders(7, root=root, num_workers=0)
    for name in augment.POLICIES:
        seeding.seed_everything(7)
        ld = augment.policy_train_loader(name, 7, d['train'].indices, root, 0)
        assert len(ld.dataset) == len(d['train']) and ld.batch_size == config.BATCH_SIZE and ld.drop_last
        assert len(ld) == len(base_loader)
        batch = next(iter(ld))
        assert len(batch) == augment.N_VIEWS[name] + 1 and batch[-1].shape == (config.BATCH_SIZE,)
        for v in batch[:-1]:
            assert v.shape == (config.BATCH_SIZE, 3, 128, 128) and torch.isfinite(v).all()
            assert float(v.min()) >= -2.2 and float(v.max()) <= 2.7          # normalised unit-range images
    # same seed -> same first batch (workers = 0 draws from the globally seeded numpy / torch streams)
    seeding.seed_everything(7)
    a = next(iter(augment.policy_train_loader('photo', 7, d['train'].indices, root, 0)))
    seeding.seed_everything(7)
    b = next(iter(augment.policy_train_loader('photo', 7, d['train'].indices, root, 0)))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_policy_loader_with_worker_processes(tmp_path, monkeypatch):
    """num_workers > 0 pickles the dataset (Windows spawn): policies, the mixing set and the transforms must pickle."""
    monkeypatch.setattr(config, 'SMOKE', True)
    root = str(tmp_path / 'c10')
    data.make_synthetic_cifar10(root, n_train=640, n_test=64, seed=2)
    seeding.seed_everything(7)
    d = data.load_cifar10(root, 128, val_split=64)
    for name in ('pixmix', 'augmix_photo', 'lowpass'):
        ld = augment.policy_train_loader(name, 7, d['train'].indices, root, 2)
        batch = next(iter(ld))
        assert torch.isfinite(batch[0]).all() and len(batch) == augment.N_VIEWS[name] + 1


# ----------------------------------------------------------------------------------------- job validation
JOB = {'job_id': 'x', 'type': 'train', 'dataset': 'c10', 'arch': 'mobilenetv3', 'regime': 'pre', 'seed': 42, 'epochs': 12,
       'img_size': 128, 'aug': 'augmix', 'eval_profile': 'traj', 'variant': 'augmix', 'log_traj': False}


@pytest.mark.parametrize('name', augment.POLICIES)
def test_policy_jobs_validate(name):
    jobs.validate_job({**JOB, 'aug': name, 'variant': name})


@pytest.mark.parametrize('patch', [{'variant': 'base'}, {'variant': 'pixmix'}, {'aug': 'cutmix', 'variant': 'cutmix'},
                                   {'epochs': 60}, {'dataset': 'gt'}, {'start_ckpt': 'c10__mnv3__pre__s42__base'},
                                   {'intervention': {'reinit_first': 1}}, {'snapshots': [1]}, {'img_size': 224}])
def test_policy_jobs_reject_deviations(patch):
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({**JOB, **patch})
    jobs.validate_job(dict(JOB))


def test_pretrain_jobs_stay_base_only():
    j = {'job_id': 'p', 'type': 'pretrain', 'dataset': 'ta', 'arch': 'mobilenetv3', 'seed': 42, 'epochs': 30, 'img_size': 128,
         'aug': 'base'}
    jobs.validate_job(dict(j))
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job({**j, 'aug': 'augmix', 'variant': 'augmix'})


def test_policy_model_ids_are_distinct_registry_ids():
    ids = {jobs.model_id('c10', 'mobilenetv3', r, 42, p) for r in ('pre', 'scr') for p in ('base',) + augment.POLICIES}
    assert len(ids) == 18 and 'c10__mnv3__pre__s42__augmix_photo' in ids
    assert all(len(i.split('__')) == 5 for i in ids)


def test_preflight_asks_for_the_fractals_only_when_pixmix_is_trained():
    from revcore import preflight
    px = {**JOB, 'job_id': 'a', 'aug': 'pixmix', 'variant': 'pixmix'}
    names = [r[0] for r in preflight.requirements_for_jobs([px])]
    assert any('fractal' in n for n in names) and any(n.startswith('tlcnn-weights') for n in names)
    names = [r[0] for r in preflight.requirements_for_jobs([{**JOB, 'job_id': 'b'}])]
    assert not any('fractal' in n for n in names)


# -------------------------------------------------------------------- train jobs through the real runner
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('s06smoke')
    return str(base), make_smoke_env(str(base))


def run_manifest(base, env, work, jl, epochs='1'):
    env2 = dict(os.environ)
    env2.update(env, REVCORE_WORK=work, REVCORE_SMOKE_EPOCHS=epochs, PYTHONPATH=REV)
    mp = os.path.join(base, os.path.basename(work) + '.jsonl')
    open(mp, 'w', newline='\n').write(jobs.dump_manifest(jl))
    code = f"from revcore import runner; r = runner.run({mp!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=env2, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


@pytest.mark.parametrize('name', augment.POLICIES)
def test_every_policy_trains_through_the_runner(smoke, name):
    base, env = smoke
    work = os.path.join(base, f'w_{name}')
    jid = f'T__{name}'
    job = {**JOB, 'job_id': jid, 'arch': 'shufflenetv2', 'regime': 'scr', 'aug': name, 'variant': name}
    run_manifest(base, env, work, [job])
    d = json.load(open(os.path.join(work, 'out', jid, 'done.json')))
    mid = f'c10__shuf__scr__s42__{name}'
    assert d['summary']['model_id'] == mid and d['summary']['epochs'] == 1
    mm = pd.read_csv(os.path.join(work, 'out', jid, 'models.csv'))
    assert list(mm.model_id) == [mid] and mm.aug[0] == name and mm.variant[0] == name and mm.regime[0] == 'scr'
    assert os.path.exists(os.path.join(work, 'ckpt', f'{mid}.pt'))
    assert not os.path.exists(os.path.join(work, 'ckpt', f'{mid}__run.pt'))
    ck = torch.load(os.path.join(work, 'ckpt', f'{mid}.pt'), weights_only=False)
    assert ck['spec']['aug'] == name and np.isfinite(ck['best_val_acc'])
    t = pd.read_csv(os.path.join(work, 'out', jid, 'trajectory.csv'))
    assert len(t) == 1 and np.isfinite(t.train_loss[0]) and t.test_clean_acc.isna().all()          # log_traj False


def test_bank_aug_profile_runs_on_policy_models(smoke):
    """A bank over models that the same notebook trained (the R09 layout): train then bank, `aug` profile in SMOKE."""
    base, env = smoke
    work = os.path.join(base, 'w_bank')
    tj = {**JOB, 'job_id': 'N__train', 'arch': 'shufflenetv2', 'regime': 'pre', 'aug': 'photo', 'variant': 'photo'}
    bj = {'job_id': 'N__bank', 'type': 'bank', 'arch': 'shufflenetv2', 'profile': 'aug', 'models': ['c10__shuf__pre__s42__photo']}
    run_manifest(base, env, work, [tj, bj])
    assert os.path.exists(os.path.join(work, 'out', 'N__bank', 'done.json'))
    idx = pd.read_csv(os.path.join(work, 'out', 'N__bank', 'bank_index.csv'))
    assert len(idx) >= 5 and idx.cond_id.str.startswith('clean').any()


# ------------------------------------------------------------------------------------------- manifests
R09 = ['R09a_s1', 'R09a_s2', 'R09a_s3', 'R09a_s4', 'R09b_s1', 'R09b_s2', 'R09b_s3', 'R09b_s4']


def load_r09():
    out = {}
    for n in R09:
        p = os.path.join(REV, 'jobs', f'{n}.jsonl')
        if not os.path.exists(p):
            pytest.skip('R09 manifests are generated by tools/make_S06.py')
        out[n] = jobs.load_manifest(p)
    return out


def test_r09_manifests_cover_x10_exactly_once():
    m = load_r09()
    runs = [j for jl in m.values() for j in jl if j['type'] == 'train']
    ids = [jobs.model_id('c10', j['arch'], j['regime'], j['seed'], j['variant']) for j in runs]
    assert len(ids) == len(set(ids)) == 84
    want = set()
    sec3 = (42, 123, 2026)
    for arch in config.ARCHS:
        for s in sec3:
            want |= {(arch, r, s, p) for r, p in (('pre', 'augmix'), ('pre', 'pixmix'), ('pre', 'photo'), ('scr', 'augmix'))}   # X10a
            want |= {(arch, 'scr', s, 'photo'), (arch, 'pre', s, 'lowpass')}                                              # X10e, X10f
    for arch in ('mobilenetv3', 'shufflenetv2'):
        for s in sec3:
            want |= {(arch, 'pre', s, p) for p in ('photo_heldout', 'webp_only', 'bright_only', 'augmix_photo')}          # X10b, X10c
            want.add((arch, 'scr', s, 'lowpass'))                                                                         # X10f
    assert {(j['arch'], j['regime'], j['seed'], j['variant']) for j in runs} == want and len(want) == 84
    # R09a = X10a only; every training job is the frozen recipe plus a policy, without trajectory logging
    a_models = {(j['arch'], j['regime'], j['variant']) for n in R09[:4] for j in m[n] if j['type'] == 'train'}
    assert {v for _a, _r, v in a_models} == {'augmix', 'pixmix', 'photo'}
    assert all(j['epochs'] == 12 and j['aug'] == j['variant'] and j['log_traj'] is False for j in runs)


def test_r09_banks_evaluate_only_their_own_models_with_the_aug_profile():
    for n, jl in load_r09().items():
        trained = {jobs.model_id('c10', j['arch'], j['regime'], j['seed'], j['variant']) for j in jl if j['type'] == 'train'}
        banked = []
        for j in jl:
            if j['type'] == 'bank':
                assert j['profile'] == 'aug' and set(j['models']) <= trained
                banked += j['models']
        assert sorted(banked) == sorted(trained), n                       # every trained model is banked, once
        seen = set()
        for j in jl:                                                      # a bank comes after the training of its models
            if j['type'] == 'train':
                seen.add(jobs.model_id('c10', j['arch'], j['regime'], j['seed'], j['variant']))
            else:
                assert set(j['models']) <= seen
        assert len(jl) == len(trained) + len([j for j in jl if j['type'] == 'bank'])


def test_r09_job_ids_are_unique_across_notebooks():
    ids = [j['job_id'] for jl in load_r09().values() for j in jl]
    assert len(ids) == len(set(ids))
