"""S03: condition datasets (`make_dataset`) and the logit-bank engine on tiny fixtures (64 images).

Every condition kind of CONDITIONS.md is built from synthetic stand-ins and checked against the
reference computation it must reproduce (v1 jpeg(), low_light_batch, fft_filter, the cache decoder,
...). The engine tests use small random models of two architectures and run on the CPU in-process
(`config.SMOKE` is switched on with monkeypatch; no env var needed)."""
import json
import os
import pickle
import shutil
import sys

import numpy as np
import pytest
import torch
from PIL import Image

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)

from revcore import cache as cachelib, codecs, condsets, config, conditions as C, data, evalbank  # noqa: E402
from revcore import metrics  # noqa: E402
from revcore.corruptions import (fft_filter, jpeg, linear_to_srgb, low_light_batch, motion_blur,  # noqa: E402
                                 poisson_gaussian, srgb_to_linear)
from revcore.models import build_model  # noqa: E402
from revcore.train import TimeBudgetExceeded  # noqa: E402
from revcore.transforms import build_transforms, normalize_batch  # noqa: E402

N = 64          # images per cached condition (as in the smoke builders)


def _have_ffmpeg():
    try:
        codecs.find_ffmpeg()
        return True
    except codecs.CodecError:
        return False


needs_ffmpeg = pytest.mark.skipif(not _have_ffmpeg(), reason='ffmpeg not available (set FFMPEG_BIN)')


@pytest.fixture(scope='module')
def fx(tmp_path_factory):
    """Synthetic inputs for every kind: returns a Sources plus handy references."""
    mp = pytest.MonkeyPatch()
    mp.setattr(config, 'SMOKE', True)                         # synthetic CIFAR passes torchvision's checks, val split = 128
    base = tmp_path_factory.mktemp('bankfx')
    rng = np.random.RandomState(0)
    cifar = str(base / 'cifar')
    data.make_synthetic_cifar10(cifar, n_train=1024, n_test=256, seed=0)
    work = str(base / 'work')
    mp.setenv('REVCORE_WORK', work)
    cache_c10 = str(base / 'cache_c10')
    cache_ext = str(base / 'cache_ext')
    os.makedirs(cache_c10)
    os.makedirs(cache_ext)
    src = condsets.Sources(cifar10=cifar, cache_c10=cache_c10, cache_ext=cache_ext, work=work)
    x32, y_test = src.cifar10_arrays(train=False)

    # --- bitstream / container caches (the S01 builders on the first N images)
    from revcore import cachebuild
    mp.setattr(cachebuild, 'n_images', lambda: N)
    mp.setattr(cachebuild, '_SRC', {})
    mp.setattr(cachebuild, 'cifar10_root', lambda: cifar)
    s = cachebuild.sources(N)
    for cid in ('jpeg128_pil420_q005', 'jpeg32_pil420_q020', 'jpeg128_pil444_q010', 'jpeg128_cv2_q010'):
        c = C.get(cid)
        cachebuild.build_jpeg_condition(c, s['128' if c.resolution_encoded == 128 else '32'], cache_c10)
    for cid in ('webp128_q030', 'webp32_q050'):
        c = C.get(cid)
        cachebuild.build_webp_condition(c, s['128' if c.resolution_encoded == 128 else '32'], cache_c10)
    if _have_ffmpeg():
        ver = codecs.assert_ffmpeg(['mjpeg', 'libx264'])
        for cid in ('mjpeg128_qv12', 'mjpeg32_qv08', 'x264128_crf36', 'x26432_crf30'):
            c = C.get(cid)
            cachebuild.build_video_condition(c, s['128' if c.resolution_encoded == 128 else '32'], cache_c10, ver)
        if 'libx265' in codecs.ffmpeg_encoders():
            cachebuild.build_video_condition(C.get('x265128_crf36'), s['128'], cache_c10, ver)
    # --- array caches: C-bar (labels = test labels) and CIFAR-10.1 (own labels)
    cb = (np.clip(x32[:N].astype(np.int32) + rng.randint(-30, 30, x32[:N].shape), 0, 255)).astype(np.uint8)
    cachelib.ArrayCache.write(cache_c10, 'cbar_ripple_s3', cb, {'family': 'cbar'}, labels=y_test[:N].astype(np.int16))
    c101_y = rng.randint(0, 10, 30)
    cachelib.ArrayCache.write(cache_c10, 'c101', rng.randint(0, 255, (30, 32, 32, 3)).astype(np.uint8),
                              {'family': 'c101'}, labels=c101_y.astype(np.int16))
    # --- CIFAR-10-C: 5 severity blocks of 256 images
    c10c = str(base / 'cifar10c')
    os.makedirs(c10c)
    blocks = [np.clip(x32.astype(np.int32) + rng.randint(-40, 40, x32.shape) * (k + 1) // 5, 0, 255).astype(np.uint8)
              for k in range(5)]
    np.save(os.path.join(c10c, 'gaussian_noise.npy'), np.concatenate(blocks))
    np.save(os.path.join(c10c, 'labels.npy'), np.tile(y_test, 5))
    src._o['cifar10c'] = c10c
    # --- OOD sets
    c100 = str(base / 'cifar100')
    os.makedirs(c100)
    pickle.dump({'data': rng.randint(0, 255, (40, 3072)).astype(np.uint8), 'fine_labels': list(range(40))},
                open(os.path.join(c100, 'test'), 'wb'))
    src._o['cifar100'] = c100
    svhn = str(base / 'svhn')
    os.makedirs(svhn)
    from scipy.io import savemat
    savemat(os.path.join(svhn, 'test_32x32.mat'),
            {'X': rng.randint(0, 255, (32, 32, 3, 50)).astype(np.uint8), 'y': np.arange(50).reshape(-1, 1) % 10 + 1})
    src._o['svhn'] = svhn
    dtd = str(base / 'dtd')
    os.makedirs(dtd)
    for k in range(12):
        Image.fromarray(rng.randint(0, 255, (90 + k, 120, 3)).astype(np.uint8)).save(os.path.join(dtd, f'tex_{k}.jpg'))
    src._o['dtd'] = dtd
    # --- ExDark: 9 images + the index csv R01b writes
    ex = str(base / 'exdark' / 'ExDark')
    os.makedirs(ex)
    names = []
    for k in range(9):
        nm = f'img_{k}.png'
        Image.fromarray(rng.randint(0, 255, (50 + 3 * k, 70, 3)).astype(np.uint8)).save(os.path.join(ex, nm))
        names.append(nm)
    import pandas as pd
    pd.DataFrame({'name': names, 'label': [8, 1, 3, 5, 8, 1, 3, 5, 3]}).to_csv(
        os.path.join(cache_ext, 'exdark4_index.csv'), index=False)
    src._o['exdark'] = str(base / 'exdark')
    yield {'src': src, 'x32': x32, 'y': y_test, 'base': base, 'cifar': cifar, 'work': work}
    mp.undo()


def collect(cs, batch=64):
    """All items of a CondSet as one tensor [N,3,128,128]."""
    xs = [cs.dataset[i][0] for i in range(len(cs))]
    return torch.stack(xs)


# ------------------------------------------------------------------------ clean / val
def test_clean_test_equals_the_v1_raw_loader(fx):
    cs = condsets.make_dataset('clean_test', fx['src'])
    d = data.load_cifar10(fx['cifar'], 128)
    ref = torch.stack([d['test_raw'][i][0] for i in range(len(d['test_raw']))])
    assert torch.equal(collect(cs), ref)
    assert (cs.labels == fx['y']).all() and (cs.index == np.arange(256)).all()
    assert cs.cond.cond_id == 'clean_test' and 'family' in cs.meta


def test_clean_val_indices_and_pixels_equal_the_v1_split(fx):
    d = data.load_cifar10(fx['cifar'], 128)
    cs = condsets.make_dataset('clean_val', fx['src'])
    assert list(cs.index) == d['val'].indices and len(cs) == 128
    # v1 val items are normalised by the dataset transform, the bank normalises on the device: same numbers
    ref = torch.stack([d['val'][i][0] for i in range(len(d['val']))])
    assert torch.equal(normalize_batch(collect(cs)), ref)
    assert [int(v) for v in cs.labels] == [d['val'][i][1] for i in range(len(d['val']))]


def test_split_indices_helper_matches_load_cifar10(fx):
    d = data.load_cifar10(fx['cifar'], 128)
    tr, va = data.cifar10_split_indices(1020)   # the synthetic train set has 5 x 204 images
    assert va == d['val'].indices and tr == d['train'].indices


# ------------------------------------------------------------ on the fly and device ops
def test_mblur_and_frequency_filters_are_device_ops_equal_to_the_v1_functions(fx):
    clean = collect(condsets.make_dataset('clean_test', fx['src']))[:32]
    cs = condsets.make_dataset('mblur9', fx['src'])
    assert torch.equal(cs.device_op(clean), motion_blur(clean, 9))
    for cid, mode, r in (('lp_r08', 'low', 8), ('hp_r16', 'high', 16)):
        cs = condsets.make_dataset(cid, fx['src'])
        assert torch.equal(cs.device_op(clean), fft_filter(clean, r, mode))
        assert torch.equal(collect(cs)[:4], clean[:4])             # the dataset itself yields the clean image


@pytest.mark.parametrize('b,s', [(0.25, 0.06), (0.08, 0.0), (1.0, 0.15)])
def test_low_light_dataset_equals_low_light_batch_with_per_image_indices(fx, b, s):
    cs = condsets.make_dataset(C.ll_id(b, s), fx['src'])
    clean = collect(condsets.make_dataset('clean_test', fx['src']))
    got = collect(cs)
    ref = low_light_batch(clean, b, s, list(range(len(clean))), seed=condsets.LL_SEED)
    assert torch.equal(got, ref)
    assert cs.meta['noise_seed'] == condsets.LL_SEED


def test_poisson_gaussian_is_keyed_physical_and_gain_restores_exposure(fx):
    clean = collect(condsets.make_dataset('clean_test', fx['src']))[:16]
    a = poisson_gaussian(clean[0], 0.25, 300, 1, 5)
    assert torch.equal(a, poisson_gaussian(clean[0], 0.25, 300, 1, 5))                     # keyed, no global RNG
    assert not torch.equal(a, poisson_gaussian(clean[0], 0.25, 300, 1, 6))                 # image index changes the noise
    assert not torch.equal(a, poisson_gaussian(clean[0], 0.25, 100, 1, 5))                 # as do photons / gain
    assert a.shape == clean[0].shape and a.dtype == torch.float32 and 0 <= float(a.min()) and float(a.max()) <= 1
    # no shot noise (huge photon count) and no read noise: out == srgb(B * linear(x)) (gain 0) or srgb(linear(x)) (gain 1)
    x = clean[1]
    lin = srgb_to_linear(x.numpy().astype(np.float64))
    no_gain = poisson_gaussian(x, 0.25, 1e9, 0, 3, read_sigma=0.0)
    assert np.allclose(no_gain.numpy(), linear_to_srgb(0.25 * lin), atol=2e-4)
    with_gain = poisson_gaussian(x, 0.25, 1e9, 1, 3, read_sigma=0.0)
    assert np.allclose(with_gain.numpy(), linear_to_srgb(lin), atol=2e-4)
    # fewer photons => more shot noise around the noiseless image
    noisy = [float((poisson_gaussian(x, 0.25, a_, 1, 3, read_sigma=0.0) - with_gain).abs().mean()) for a_ in (100, 1000)]
    assert noisy[0] > noisy[1]
    cs = condsets.make_dataset(C.pg_id(0.25, 300, 1), fx['src'])
    assert torch.equal(cs.dataset[7][0], poisson_gaussian(collect(condsets.make_dataset('clean_test', fx['src']))[7],
                                                          0.25, 300, 1, 7, 0.01, condsets.PG_SEED))


# ----------------------------------------------------------------------- cached kinds
def test_jpeg128_bitstream_equals_the_v1_jpeg_function(fx):
    cs = condsets.make_dataset('jpeg128_pil420_q005', fx['src'])
    raw = collect(condsets.make_dataset('clean_test', fx['src']))[:N]
    assert len(cs) == N and (cs.labels == fx['y'][:N]).all()
    assert torch.equal(collect(cs), jpeg(raw, quality=5))                   # S01's byte-exactness claim, end to end
    assert cs.meta['mean_bpp'] > 0 and cs.meta['codec'].startswith('jpeg')


def test_jpeg32_and_webp_and_variants_decode_then_transform(fx):
    t = build_transforms(128)[2]
    c = cachelib.BitstreamCache(fx['src'].cache('c10'), 'jpeg32_pil420_q020')
    cs = condsets.make_dataset('jpeg32_pil420_q020', fx['src'])
    assert torch.equal(cs.dataset[3][0], t(Image.fromarray(c.decode(3))))   # @32: eval transform AFTER decoding
    for cid in ('webp128_q030', 'webp32_q050', 'jpeg128_pil444_q010', 'jpeg128_cv2_q010'):
        cs = condsets.make_dataset(cid, fx['src'])
        c = cachelib.BitstreamCache(fx['src'].cache('c10'), cid)
        want = codecs.uint8_to_tensor(c.decode(5)) if C.get(cid).resolution_encoded == 128 else t(Image.fromarray(c.decode(5)))
        assert torch.equal(cs.dataset[5][0], want), cid


@needs_ffmpeg
@pytest.mark.parametrize('cid', ['mjpeg128_qv12', 'mjpeg32_qv08', 'x264128_crf36', 'x26432_crf30'])
def test_container_conditions_decode_once_into_a_memmap(fx, cid):
    cs = condsets.make_dataset(cid, fx['src'])
    path = os.path.join(fx['work'], 'tmp_memmap', f'{cid}.u8')
    assert os.path.exists(path) and isinstance(cs.dataset.images, np.memmap)
    ref = cachelib.ContainerCache(fx['src'].cache('c10'), cid).decode_all()
    assert len(cs) == N == len(ref) and np.array_equal(np.asarray(cs.dataset.images), ref)
    t = build_transforms(128)[2]
    want = codecs.uint8_to_tensor(ref[2]) if C.get(cid).resolution_encoded == 128 else t(Image.fromarray(ref[2]))
    assert torch.equal(cs.dataset[2][0], want)
    cs.close()
    assert not os.path.exists(path)


@needs_ffmpeg
def test_x265_container_if_the_encoder_exists(fx):
    if 'libx265' not in codecs.ffmpeg_encoders():
        pytest.skip('libx265 not available in this ffmpeg')
    cs = condsets.make_dataset('x265128_crf36', fx['src'])
    assert len(cs) == N
    cs.close()


def test_array_caches_cbar_and_c101(fx):
    t = build_transforms(128)[2]
    cs = condsets.make_dataset('cbar_ripple_s3', fx['src'])
    c = cachelib.ArrayCache(fx['src'].cache('c10'), 'cbar_ripple_s3')
    assert len(cs) == N and (cs.labels == fx['y'][:N]).all()
    assert torch.equal(cs.dataset[4][0], t(Image.fromarray(c.images[4])))
    cs = condsets.make_dataset('c101', fx['src'])
    assert len(cs) == 30 and cs.labels.dtype == np.int64 and cs.labels.max() <= 9      # CIFAR-10.1 carries its own labels


# --------------------------------------------------------------------- external kinds
def test_cifar10c_slices_the_severity_block_and_checks_labels(fx):
    t = build_transforms(128)[2]
    cs = condsets.make_dataset('c10c_gaussian_noise_s4', fx['src'])
    raw = np.load(os.path.join(fx['src'].cifar10c(), 'gaussian_noise.npy'))
    assert len(cs) == 256 and (cs.labels == fx['y']).all()
    assert torch.equal(cs.dataset[9][0], t(Image.fromarray(raw[3 * 256 + 9])))
    # a label file that disagrees with the CIFAR-10 test labels is a hard error
    bad = fx['base'] / 'cifar10c_bad'
    shutil.copytree(fx['src'].cifar10c(), bad)
    np.save(str(bad / 'labels.npy'), (np.tile(fx['y'], 5) + 1) % 10)
    with pytest.raises(AssertionError, match='labels differ'):
        condsets.make_dataset('c10c_gaussian_noise_s1', condsets.Sources(cifar10=fx['cifar'], cifar10c=str(bad)))


def test_ood_sets_have_minus_one_labels(fx):
    for cid, n in (('ood_c100', 40), ('ood_svhn', 50), ('ood_dtd', 12)):
        cs = condsets.make_dataset(cid, fx['src'])
        assert len(cs) == n and (cs.labels == -1).all() and cs.cond.label_space == 'ood'
        x = cs.dataset[0][0]
        assert x.shape == (3, 128, 128) and 0 <= float(x.min()) and float(x.max()) <= 1


def test_exdark_uses_the_index_order_and_cifar_class_labels(fx):
    cs = condsets.make_dataset('exdark4', fx['src'])
    assert len(cs) == 9 and list(cs.labels) == [8, 1, 3, 5, 8, 1, 3, 5, 3]
    assert cs.cond.label_space == 'c10_masked4' and cs.dataset[0][0].shape == (3, 128, 128)
    assert all(l in metrics.EXDARK_ALLOWED for l in cs.labels)


def test_real_runs_require_the_registry_image_count(fx, monkeypatch):
    monkeypatch.setattr(config, 'SMOKE', False)
    with pytest.raises(AssertionError, match='registry says 10000'):
        condsets.make_dataset('jpeg128_pil420_q005', fx['src'])


# ---------------------------------------------------------------------------- engine
def test_tiny_models_depend_on_their_input():
    for arch in ('mobilenetv3', 'shufflenetv2', 'mobilevit'):
        m = next(iter(tiny_models(arch, 1).values()))
        with torch.no_grad():
            z = m(normalize_batch(torch.rand(8, 3, 128, 128)))
        assert float(z.std(0).mean()) > 1e-3, arch


def tiny_models(arch, k, seed=0):
    """Random-init models whose BatchNorm statistics are calibrated on random images in one pass:
    without it the freshly initialised networks collapse to an input-independent constant output
    (activations ~1e-8) and every comparison in these tests would be trivially true."""
    out = {}
    for j in range(k):
        torch.manual_seed(seed * 100 + j)
        m = build_model(arch, pretrained=False)
        for mod in m.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.reset_running_stats()
                mod.momentum = 1.0
        m.train()
        with torch.no_grad():
            m(normalize_batch(torch.rand(48, 3, 128, 128)))
        for mod in m.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.momentum = 0.1
        out[f'c10__{config.ARCH_SHORT[arch]}__{"pre" if j % 2 == 0 else "scr"}__s{j}__base'] = m.eval()
    return out


KINDS = ['clean_test', 'clean_val', 'mblur9', 'jpeg128_pil420_q005', 'jpeg32_pil420_q020', 'webp128_q030',
         'cbar_ripple_s3', 'c101', 'c10c_gaussian_noise_s2', 'ood_c100', 'ood_svhn', 'ood_dtd', 'exdark4',
         'll_add_b0.25_n0.06', 'll_pg_b0.25_a300_g1', 'lp_r08', 'hp_r08'] + \
    (['mjpeg128_qv12', 'x264128_crf36'] if _have_ffmpeg() else [])


@pytest.fixture(scope='module')
def banked(fx, tmp_path_factory):
    """Two MobileNetV3 and two ShuffleNetV2 models through every condition kind."""
    out = {}
    root = str(tmp_path_factory.mktemp('bank'))
    for arch in ('mobilenetv3', 'shufflenetv2'):
        models = tiny_models(arch, 3)
        res = evalbank.run_bank(arch, models, KINDS, job_id='T__bank', sources=fx['src'], bank_root=root, batch=32,
                                num_workers=0, sha='testsha', device=torch.device('cpu'))
        out[arch] = (models, res)
    return root, out


def test_bank_writes_one_file_per_condition_with_the_documented_arrays(fx, banked):
    root, out = banked
    for arch, (models, res) in out.items():
        assert sorted(res['done']) == sorted(KINDS) and res['skipped'] == []
        for cid in KINDS:
            z = np.load(evalbank.bank_file(arch, cid, root), allow_pickle=False)           # no pickle needed
            K, n = len(models), len(z['labels'])
            assert z['logits'].dtype == np.float16 and z['logits'].shape == (K, n, 10)
            assert z['pred'].dtype == np.int8 and z['pred'].shape == (K, n)
            assert list(z['model_ids']) == list(models) and z['index'].dtype == np.int32 and len(z['index']) == n
            meta = json.loads(str(z['meta']))
            assert meta['cond_id'] == cid and meta['n'] == n and meta['K'] == K and meta['revcore_sha'] == 'testsha'
            assert meta['forward'] == 'fp32' and meta['arch'] == arch
        assert not [f for f in os.listdir(os.path.join(root, arch)) if f.endswith('.tmp.npz')]


def test_bank_logits_equal_independent_single_model_evaluation(fx, banked):
    root, out = banked
    models, _ = out['mobilenetv3']
    for cid in ('clean_test', 'jpeg128_pil420_q005', 'll_add_b0.25_n0.06', 'lp_r08', 'ood_c100', 'exdark4'):
        cs = condsets.make_dataset(cid, fx['src'])
        x = collect(cs)
        if cs.device_op is not None:
            x = cs.device_op(x)
        z = np.load(evalbank.bank_file('mobilenetv3', cid, root))
        for k, (mid, m) in enumerate(models.items()):
            with torch.no_grad():
                ref = torch.cat([m(normalize_batch(x[i:i + 32])) for i in range(0, len(x), 32)]).numpy()
            assert np.array_equal(z['pred'][k], ref.argmax(1)), (cid, mid)                 # the stored argmax is the fp32 one
            assert np.allclose(z['logits'][k].astype(np.float32), ref, atol=2e-2, rtol=2e-3), (cid, mid)
            if (cs.labels >= 0).all():
                assert metrics.accuracy(None, cs.labels, pred=z['pred'][k]) == 100 * float((ref.argmax(1) == cs.labels).mean())


def test_bank_accuracy_matches_the_v1_evaluation_functions(fx, banked):
    """The X1 acceptance check in miniature: bank accuracy == evaluate_clean / evaluate_under_corruption."""
    from revcore.evaluate import evaluate_clean, evaluate_under_corruption
    root, out = banked
    models, _ = out['shufflenetv2']
    d, _tr, _va, test_loader, raw_loader = data.cifar10_loaders(0, root=fx['cifar'], num_workers=0)
    z_clean = np.load(evalbank.bank_file('shufflenetv2', 'clean_test', root))
    z_j5 = np.load(evalbank.bank_file('shufflenetv2', 'jpeg128_pil420_q005', root))
    for k, m in enumerate(models.values()):
        c = evaluate_clean(m, test_loader, torch.device('cpu'))['top1_acc'] * 100
        assert metrics.accuracy(None, z_clean['labels'], pred=z_clean['pred'][k]) == pytest.approx(c, abs=1e-9)
        j = evaluate_under_corruption(m, raw_loader, lambda x: jpeg(x, quality=5), torch.device('cpu'), n_batches=1) * 100
        # v1 JPEG accuracy is over the first batch only here (n_batches=1, 256 images = whole fixture batch)
        got = 100 * float((z_j5['pred'][k][:N] == z_j5['labels'][:N]).mean())
        full = 100 * float((z_j5['pred'][k] == z_j5['labels']).mean())
        assert full == got                                                                   # the cache holds N = 64 images
        ref = evaluate_under_corruption(m, torch.utils.data.DataLoader(
            torch.utils.data.Subset(d['test_raw'], range(N)), batch_size=64), lambda x: jpeg(x, quality=5),
            torch.device('cpu')) * 100
        assert full == pytest.approx(ref, abs=1e-9)


def test_bank_index_metrics_and_timing_rows(fx, banked):
    _root, out = banked
    models, res = out['mobilenetv3']
    idx = res['index']
    assert len(idx) == len(KINDS) * len(models)
    assert set(idx[0]) == {'arch', 'cond_id', 'model_id', 'n', 'file', 'logits_sha256', 'labels_sha256', 'revcore_sha',
                           'mcdrop_passes'}
    assert len({r['logits_sha256'] for r in idx if r['cond_id'] == 'clean_test'}) == len(models)
    m = [r for r in res['metrics'] if r['cond_id'] == 'clean_test']
    assert {'job_id', 'model_id', 'revcore_sha', 'seed', 'n_images'} <= set(m[0])
    assert all(r['n_images'] == 256 and r['seed'] == evalbank.parse_model_id(r['model_id'])['seed'] for r in m)
    ex = [r for r in res['metrics'] if r['cond_id'] == 'exdark4']
    assert all('acc_masked4' in r and r['acc_masked4'] >= 0 for r in ex)
    ood = [r for r in res['metrics'] if r['cond_id'] == 'ood_c100']
    assert all('msp_mean' in r and 'acc' not in r for r in ood)
    assert {r['cond_id'] for r in res['timing']} == set(KINDS) and all(r['K'] == 3 for r in res['timing'])
    # labels are identical across architectures (the canonical vector of the condition)
    la = {r['cond_id']: r['labels_sha256'] for r in idx}
    lb = {r['cond_id']: r['labels_sha256'] for r in out['shufflenetv2'][1]['index']}
    assert la == lb


def test_bank_is_resumable_per_condition_and_model_list_sensitive(fx, banked, tmp_path):
    root, out = banked
    models, _ = out['mobilenetv3']
    p = evalbank.bank_file('mobilenetv3', 'clean_test', root)
    before = (os.path.getmtime(p), open(p, 'rb').read())
    res = evalbank.run_bank('mobilenetv3', models, ['clean_test', 'mblur9'], sources=fx['src'], bank_root=root, num_workers=0,
                            device=torch.device('cpu'), sha='testsha')
    assert res['skipped'] == ['clean_test', 'mblur9'] and res['done'] == []
    assert (os.path.getmtime(p), open(p, 'rb').read()) == before
    # a different model set recomputes (never mixes files of different model lists)
    fewer = dict(list(models.items())[:2])
    res = evalbank.run_bank('mobilenetv3', fewer, ['clean_test'], sources=fx['src'], bank_root=str(tmp_path), num_workers=0,
                            device=torch.device('cpu'), sha='testsha')
    assert res['done'] == ['clean_test']
    # an interrupted write leaves no partial file: remove one file and only that condition is recomputed
    os.remove(evalbank.bank_file('mobilenetv3', 'mblur9', root))
    res = evalbank.run_bank('mobilenetv3', models, ['clean_test', 'mblur9'], sources=fx['src'], bank_root=root, num_workers=0,
                            device=torch.device('cpu'), sha='testsha')
    assert res['skipped'] == ['clean_test'] and res['done'] == ['mblur9']


def test_bank_reuses_complete_files_from_an_attached_input(fx, banked, tmp_path, monkeypatch):
    root, out = banked
    models, _ = out['shufflenetv2']
    inp = tmp_path / 'input' / 'tlcnn-out-r03x' / 'bank' / 'shufflenetv2'
    inp.mkdir(parents=True)
    shutil.copy(evalbank.bank_file('shufflenetv2', 'clean_test', root), inp / 'clean_test.npz')
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path / 'input'))
    new_root = str(tmp_path / 'newbank')
    res = evalbank.run_bank('shufflenetv2', models, ['clean_test'], sources=fx['src'], bank_root=new_root, num_workers=0,
                            device=torch.device('cpu'), sha='x')
    assert res['skipped'] == ['clean_test'] and os.path.exists(evalbank.bank_file('shufflenetv2', 'clean_test', new_root))


def test_time_guard_stops_before_a_new_condition(fx, tmp_path):
    models = tiny_models('shufflenetv2', 1)
    with pytest.raises(TimeBudgetExceeded):
        evalbank.run_bank('shufflenetv2', models, ['clean_test'], sources=fx['src'], bank_root=str(tmp_path), num_workers=0,
                          device=torch.device('cpu'), stop_check=lambda: True)
    assert not os.listdir(tmp_path)


def test_bank_rejects_models_of_the_wrong_architecture(fx):
    models = tiny_models('shufflenetv2', 1)
    mid = next(iter(models))
    with pytest.raises(evalbank.BankError, match='not a mobilenetv3'):
        evalbank.load_models('mobilenetv3', [mid], torch.device('cpu'))


def test_load_models_reports_all_missing_checkpoints_at_once(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'SMOKE', False)
    ids = [f'c10__mnv3__pre__s{s}__base' for s in range(3)]
    with pytest.raises(config.InputNotFound, match='3 checkpoint'):
        evalbank.load_models('mobilenetv3', ids, torch.device('cpu'), str(tmp_path))


def test_load_models_loads_best_val_weights_not_last_epoch(tmp_path):
    a, b = build_model('shufflenetv2', False), build_model('shufflenetv2', False)
    mid = 'c10__shuf__scr__s7__base'
    torch.save({'best_model': a.state_dict(), 'model': b.state_dict()}, tmp_path / f'{mid}.pt')
    m = evalbank.load_models('shufflenetv2', [mid], torch.device('cpu'), str(tmp_path))[mid]
    assert all(torch.equal(m.state_dict()[k], v) for k, v in a.state_dict().items())
    assert not m.training


# ----------------------------------------------------------------------- MC dropout
def test_mc_dropout_probabilities_are_stochastic_seeded_and_normalised(fx, tmp_path):
    models = tiny_models('mobilenetv3', 2)
    for m in models.values():
        m.classifier[-1].weight.data *= 20.0          # make the dropout effect clearly visible
    root = str(tmp_path)
    kw = dict(sources=fx['src'], bank_root=root, num_workers=0, device=torch.device('cpu'), sha='t', mcdrop_passes=20)
    res = evalbank.run_bank('mobilenetv3', models, ['clean_test', 'll_add_b0.25_n0.06'], job_id='T__mc', **kw)
    z = np.load(os.path.join(root, 'mobilenetv3', 'mcdrop__clean_test.npz'), allow_pickle=False)
    assert 'probs' in z.files and 'logits' not in z.files and z['probs'].dtype == np.float16
    assert np.allclose(z['probs'].astype(np.float64).sum(-1), 1.0, atol=2e-3)
    meta = json.loads(str(z['meta']))
    assert meta['mcdrop_passes'] == 20 and meta['mcdrop_seed'] == evalbank._mc_seed('clean_test')
    assert {r['mcdrop_passes'] for r in res['index']} == {20}
    # deterministic seeding: a second run reproduces the file exactly
    root2 = str(tmp_path / 'again')
    evalbank.run_bank('mobilenetv3', models, ['clean_test'], **{**kw, 'bank_root': root2})
    z2 = np.load(os.path.join(root2, 'mobilenetv3', 'mcdrop__clean_test.npz'))
    assert np.array_equal(z['probs'], z2['probs'])
    # it differs from the deterministic softmax (dropout is really active) but not wildly
    det = evalbank.run_bank('mobilenetv3', models, ['clean_test'], sources=fx['src'], bank_root=str(tmp_path / 'det'),
                            num_workers=0, device=torch.device('cpu'), sha='t')
    zd = np.load(os.path.join(str(tmp_path / 'det'), 'mobilenetv3', 'clean_test.npz'))
    p_det = metrics.softmax(zd['logits'].astype(np.float64))
    assert not np.allclose(z['probs'].astype(np.float64), p_det, atol=1e-3)
    assert np.abs(z['probs'].astype(np.float64) - p_det).mean() < 0.1


def test_mc_dropout_trunk_cache_equals_the_full_forward_with_dropout_active(fx):
    m = tiny_models('mobilenetv3', 1)[next(iter(tiny_models('mobilenetv3', 1)))]
    x = normalize_batch(collect(condsets.make_dataset('clean_test', fx['src']))[:16])
    torch.manual_seed(123)
    got = evalbank.mc_dropout_probs(m, 'mobilenetv3', x, 1)
    for d in evalbank.active_dropouts(m):
        d.train()
    torch.manual_seed(123)
    with torch.no_grad():
        want = torch.softmax(m(x), 1)
    for d in evalbank.active_dropouts(m):
        d.eval()
    assert torch.allclose(got, want, atol=1e-6)
    assert not any(d.training for d in evalbank.active_dropouts(m)) and not m.training


@pytest.mark.parametrize('arch', ['shufflenetv2', 'mobilevit'])
def test_mc_dropout_is_not_defined_without_dropout_modules(arch, fx, tmp_path):
    models = tiny_models(arch, 1)
    m = next(iter(models.values()))
    x = normalize_batch(torch.rand(2, 3, 128, 128))
    with pytest.raises(evalbank.BankError, match='no Dropout'):
        evalbank.mc_dropout_probs(m, arch, x, 3)
    with pytest.raises(evalbank.BankError, match='MC dropout requested'):
        evalbank.run_bank(arch, models, ['clean_test'], sources=fx['src'], bank_root=str(tmp_path), num_workers=0,
                          device=torch.device('cpu'), mcdrop_passes=5)


# ----------------------------------------------------------------------- profiles
def test_profiles_resolve_to_registry_conditions_with_optional_mjpeg_levels():
    core = evalbank.profile_conditions('core')
    assert len(core) == 2 + 75 + 1 + 44 + 30 + 14 + 14 + 3 + 1 + 1 and len(set(core)) == len(core)
    ext = evalbank.profile_conditions('extended')
    ext_f2 = evalbank.profile_conditions('extended', include_optional=True)
    assert set(ext) < set(ext_f2) and len(ext_f2) - len(ext) == 8        # 4 optional MJPEG levels at 2 resolutions
    assert len(evalbank.profile_conditions('mcdrop')) == 2 + 15 + 15 + 3
    assert len(evalbank.profile_conditions('xfer_gt')) == 146 and len(evalbank.profile_conditions('xfer_fd')) == 134
    assert len(evalbank.profile_conditions('xfer_tb')) == 146 == len(evalbank.profile_conditions('xfer_ti'))
    for p in ('xfer', 'tin', 'xfer_ta', 'extended_f2', 'nope'):
        with pytest.raises(evalbank.BankError):
            evalbank.profile_conditions(p)
    for pid in core + ext_f2:
        C.get(pid)


def test_f2_confirmed_reads_the_cache_findings(tmp_path):
    src = condsets.Sources(cache_c10=str(tmp_path))
    assert evalbank.f2_confirmed(src) is False
    (tmp_path / 'findings.json').write_text(json.dumps({'F2': {'keeps_falling': True}}))
    assert evalbank.f2_confirmed(src) is True
    (tmp_path / 'findings.json').write_text(json.dumps({'F2': {'keeps_falling': False}}))
    assert evalbank.f2_confirmed(src) is False


def test_model_id_parser():
    assert evalbank.parse_model_id('c10__mnv3__pre__s2026__long60') == {
        'dataset': 'c10', 'arch': 'mobilenetv3', 'regime': 'pre', 'seed': 2026, 'variant': 'long60'}
    for bad in ('c10__mnv3__pre__2026__base', 'x', 'c10__mnv3__pre__s1'):
        with pytest.raises(evalbank.BankError):
            evalbank.parse_model_id(bad)
