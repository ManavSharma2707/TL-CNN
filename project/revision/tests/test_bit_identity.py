"""revcore vs the verbatim v1 code: outputs must be bit-identical (CLAUDE.md section 2)."""
import os

import numpy as np
import pytest
import torch
from PIL import Image

from revcore import config, corruptions, seeding, transforms, models, data, train, checkpoint


def _rand_batch(n=4, size=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, size, size, generator=g)


# ------------------------------------------------------------------ seeding / rng
def test_deterministic_rng_streams(v1):
    for parts in [('low_light', 0, 0.2, 0.1, 42), ('x', 'y', 3), ('low_light', 17, 0.08, 0.15, 0)]:
        a = v1['deterministic_rng'](*parts).normal(size=100)
        b = seeding.deterministic_rng(*parts).normal(size=100)
        assert np.array_equal(a, b)


def test_seed_everything_streams(v1):
    v1['seed_everything'](123)
    a = (torch.rand(5), np.random.rand(5), __import__('random').random())
    seeding.seed_everything(123)
    b = (torch.rand(5), np.random.rand(5), __import__('random').random())
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


# ------------------------------------------------------------------- corruptions
@pytest.mark.parametrize('q', [1, 5, 50])
def test_jpeg(v1, q):
    x = _rand_batch(6, 128, seed=q)
    assert torch.equal(v1['jpeg'](x, q), corruptions.jpeg(x, q))


def test_motion_blur(v1):
    x = _rand_batch(3, 128)
    for k in (9, 5):
        assert torch.equal(v1['motion_blur'](x, k), corruptions.motion_blur(x, k))


@pytest.mark.parametrize('b,s', [(0.2, 0.1), (1.0, 0.0), (0.08, 0.15), (0.6, 0.03)])
def test_low_light(v1, b, s):
    x = _rand_batch(3, 64, seed=7)
    for seed in (0, 42):
        assert torch.equal(v1['low_light'](x, b, s, 0, seed=seed), corruptions.low_light(x, b, s, 0, seed=seed))
        assert torch.equal(v1['low_light_batch'](x, b, s, [5, 6, 7], seed=seed),
                           corruptions.low_light_batch(x, b, s, [5, 6, 7], seed=seed))


@pytest.mark.parametrize('radius,mode', [(8, 'low'), (16, 'high'), (30, 'low'), (4, 'high')])
def test_fft_filter(v1, radius, mode):
    x = _rand_batch(3, 128, seed=3)
    assert torch.equal(v1['fft_filter'](x, radius, mode), corruptions.fft_filter(x, radius, mode))


# ------------------------------------------------------------------- transforms
def _fixed_pil(size=32):
    rng = np.random.RandomState(0)
    return Image.fromarray(rng.randint(0, 255, (size, size, 3), dtype=np.uint8))


def test_eval_transforms(v1):
    img = _fixed_pil()
    _, t1, r1 = v1['build_transforms'](128)
    _, t2, r2 = transforms.build_transforms(128)
    assert torch.equal(t1(img), t2(img))
    assert torch.equal(r1(img), r2(img))


def test_train_transform_same_rng(v1):
    img = _fixed_pil()
    tr1, _, _ = v1['build_transforms'](128)
    tr2, _, _ = transforms.build_transforms(128)
    for s in range(4):
        torch.manual_seed(s)
        a = tr1(img)
        torch.manual_seed(s)
        b = tr2(img)
        assert torch.equal(a, b)


def test_normalize_batch(v1):
    x = _rand_batch(2, 16)
    assert torch.equal(v1['normalize_batch'](x), transforms.normalize_batch(x))


def _no_md5(monkeypatch):
    """Let torchvision's CIFAR10 read a synthetic dataset (skips md5 checks, test-only)."""
    import torchvision
    import torchvision.datasets.cifar as cifar_mod
    monkeypatch.setattr(torchvision.datasets.CIFAR10, '_check_integrity', lambda self: True)
    monkeypatch.setattr(cifar_mod, 'check_integrity', lambda *a, **k: True)


# --------------------------------------------------------------------- data split
@pytest.fixture(scope='module')
def synth50k(tmp_path_factory):
    root = str(tmp_path_factory.mktemp('c10_50k'))
    data.make_synthetic_cifar10(root, n_train=50000, n_test=500, seed=1)
    return root


def test_split_indices_val5000_seed42(v1, synth50k, monkeypatch):
    _no_md5(monkeypatch)
    d1 = v1['load_cifar10'](synth50k, 128)
    d2 = data.load_cifar10(synth50k, 128, val_split=5000)
    assert len(d1['val']) == len(d2['val']) == 5000 and len(d1['train']) == len(d2['train']) == 45000
    assert d1['val'].indices == d2['val'].indices
    assert d1['train'].indices == d2['train'].indices
    assert config.VAL_SPLIT == 5000 and config.VAL_SPLIT_SEED == 42
    assert d1['classes'] == d2['classes']


# ------------------------------------------------------------------------ models
@pytest.mark.parametrize('arch', ['mobilenetv3', 'shufflenetv2', 'mobilevit'])
def test_build_model_scratch_identical(v1, arch):
    v1['seed_everything'](5)
    m1 = v1['build_model'](arch, pretrained=False)
    seeding.seed_everything(5)
    m2 = models.build_model(arch, pretrained=False)
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert s1.keys() == s2.keys()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    assert sum(p.numel() for p in m2.parameters() if p.requires_grad) == models.EXPECTED_PARAM_COUNTS[arch]


def _net_or_skip(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        if 'urlopen' in repr(e) or 'Connection' in repr(e) or 'Max retries' in repr(e) or 'offline' in repr(e).lower():
            pytest.skip(f'network unavailable: {e}')
        raise


@pytest.mark.parametrize('arch', ['mobilenetv3', 'shufflenetv2', 'mobilevit'])
def test_pretrained_paths_identical_to_v1(v1, arch, tmp_path, monkeypatch):
    """v1 library download == revcore download path == revcore exported-weights-file path."""
    v1['seed_everything'](9)
    m_v1 = _net_or_skip(lambda: v1['build_model'](arch, pretrained=True))
    seeding.seed_everything(9)
    m_dl = models.build_model(arch, pretrained=True, source='download')
    meta = _net_or_skip(lambda: models.export_imagenet_weights(arch, str(tmp_path)))
    monkeypatch.setenv('REVCORE_WEIGHTS', str(tmp_path))
    seeding.seed_everything(9)
    m_file = models.build_model(arch, pretrained=True, source='file')
    assert len(meta['sha256']) == 64 and meta['tag']
    for other in (m_dl, m_file):
        a, b = m_v1.state_dict(), other.state_dict()
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a), arch


def test_pretrained_unavailable_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'SMOKE', False)
    monkeypatch.delenv('REVCORE_ALLOW_DOWNLOAD', raising=False)
    monkeypatch.setenv('REVCORE_WEIGHTS', str(tmp_path / 'none'))
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path / 'none'))
    monkeypatch.setenv('REVCORE_WORK', str(tmp_path / 'work'))
    with pytest.raises(models.WeightsUnavailable):
        models.build_model('mobilenetv3', pretrained=True)


# ----------------------------------------------------------------- training loop
def test_train_model_identical_to_v1(v1, tmp_path, monkeypatch):
    """Two epochs of mnv3-scratch on a tiny synthetic CIFAR: weights bit-identical (CPU)."""
    _no_md5(monkeypatch)
    root = str(tmp_path / 'c10')
    data.make_synthetic_cifar10(root, n_train=320, n_test=64, seed=2)
    v1['CHECKPOINT_DIR'] = str(tmp_path / 'v1ck')
    os.makedirs(v1['CHECKPOINT_DIR'], exist_ok=True)
    dev = torch.device('cpu')

    def loaders(make_loader, load):
        d = load(root, 128, val_split=64)
        return (make_loader(d['train'], 64, True, 0, 11, drop_last=True),
                make_loader(d['val'], 64, False, 0, 11))

    v1['seed_everything'](11)
    tl, vl = loaders(v1['make_dataloader'], v1['load_cifar10'])
    m1 = v1['build_model']('shufflenetv2', pretrained=False)
    m1, bv1, h1 = v1['train_model'](m1, tl, vl, 'a', epochs=2, resume=False, device=dev)

    seeding.seed_everything(11)
    tl, vl = loaders(data.make_dataloader, data.load_cifar10)
    m2 = models.build_model('shufflenetv2', pretrained=False)
    m2, bv2, h2 = train.train_model(m2, tl, vl, 'a', epochs=2, resume=False, device=dev,
                                    ckpt_dir=str(tmp_path / 'rvck'))
    assert bv1 == bv2
    assert h1['val_acc'] == h2['val_acc'] and h1['train_loss'] == h2['train_loss']
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_resume_mechanics(tmp_path, monkeypatch):
    """Stopping after epoch 1 (time guard) and resuming completes the remaining epochs from
    the saved state. NOTE: like v1, resume is NOT bit-identical to an uninterrupted run
    because the DataLoader shuffle generator is re-created from its seed on restart (v1
    behaviour, kept on purpose; recorded in MEMORY). Determinism claims therefore apply to
    uninterrupted jobs only."""
    _no_md5(monkeypatch)
    root = str(tmp_path / 'c10')
    data.make_synthetic_cifar10(root, n_train=320, n_test=64, seed=2)
    dev = torch.device('cpu')

    def run(name, ck, stop_after_first):
        seeding.seed_everything(3)
        d = data.load_cifar10(root, 128, val_split=64)
        tl = data.make_dataloader(d['train'], 64, True, 0, 3, drop_last=True)
        vl = data.make_dataloader(d['val'], 64, False, 0, 3)
        m = models.build_model('shufflenetv2', pretrained=False)
        return train.train_model(m, tl, vl, name, epochs=3, resume=True, device=dev, ckpt_dir=ck,
                                 stop_check=lambda: stop_after_first)

    _m, _bv, h_full = run('r', str(tmp_path / 'full'), False)
    part = str(tmp_path / 'part')
    with pytest.raises(train.TimeBudgetExceeded):
        run('r', part, True)
    ck = checkpoint.load_checkpoint(checkpoint.ckpt_path('r', part), map_location='cpu')
    assert ck['epoch'] == 0 and len(ck['metrics_history']['val_acc']) == 1
    _m2, _bv2, h = run('r', part, False)
    assert h['epoch'] == [0, 1, 2]
    assert h['val_acc'][0] == h_full['val_acc'][0]      # epoch 1 identical before the stop
    assert h['best_epoch'] in (0, 1, 2)


def test_phase0_checkpoint_format_roundtrip(v1, tmp_path):
    """A checkpoint written by the v1 save_checkpoint loads through revcore.checkpoint."""
    m = v1['build_model']('shufflenetv2', pretrained=False)
    opt = torch.optim.AdamW(m.parameters())
    p = str(tmp_path / 'base_shufflenetv2_scratch_42.pt')
    v1['save_checkpoint'](p, m, opt, None, None, 11, 0.5, {'val_acc': [0.5]}, {'epochs': 12})
    ck = checkpoint.load_checkpoint(p, map_location='cpu')
    sd = checkpoint.best_state_of(ck)
    assert all(torch.equal(sd[k], m.state_dict()[k]) for k in sd)
