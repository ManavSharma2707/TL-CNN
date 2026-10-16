"""Cache round trips: decode(cache) must equal the v1 `jpeg()` output exactly, for 100 images at
q in {1, 5, 50} (S01 step 3), plus the other storage types and the loud-failure paths."""
import os

import numpy as np
import pytest
import torch
from PIL import Image

from revcore import cache, codecs, conditions as C
from revcore.cachebuild import build_jpeg_condition, build_webp_condition, psnr_batch

N = 100


@pytest.fixture(scope='module')
def imgs(v1):
    """100 random-but-structured CIFAR-like 32x32 images and their v1 raw 128 px tensors."""
    rng = np.random.RandomState(7)
    base = rng.randint(0, 255, (N, 8, 8, 3)).astype(np.uint8)
    x32 = np.stack([np.array(Image.fromarray(b).resize((32, 32), Image.BICUBIC)) for b in base])
    raw_t = v1['build_transforms'](128)[2]
    x = torch.stack([raw_t(Image.fromarray(a)) for a in x32])          # v1 raw eval tensors [N,3,128,128]
    return x32, x, codecs.tensor_to_uint8(x)


@pytest.mark.parametrize('q', [1, 5, 50])
def test_pil420_cache_decodes_to_v1_jpeg(v1, imgs, tmp_path, q):
    x32, x, x128 = imgs
    meta = build_jpeg_condition(C.get(f'jpeg128_pil420_q{q:03d}'), x128, str(tmp_path))
    bc = cache.BitstreamCache(str(tmp_path), f'jpeg128_pil420_q{q:03d}')
    assert len(bc) == N and meta['subsampling'] == '4:2:0' and meta['n'] == N
    mine = torch.stack([codecs.uint8_to_tensor(bc.decode(i)) for i in range(N)])
    ref = v1['jpeg'](x, q)                                             # verbatim v1 function
    assert mine.dtype == ref.dtype and torch.equal(mine, ref)


def test_native32_and_444_and_cv2(imgs, tmp_path):
    x32, x, x128 = imgs
    m32 = build_jpeg_condition(C.get('jpeg32_pil420_q020'), x32, str(tmp_path))
    assert m32['resolution_encoded'] == 32 and cache.decode_all(str(tmp_path), 'jpeg32_pil420_q020').shape == (N, 32, 32, 3)
    m444 = build_jpeg_condition(C.get('jpeg128_pil444_q010'), x128, str(tmp_path))
    assert m444['subsampling'] == '4:4:4'
    mcv = build_jpeg_condition(C.get('jpeg128_cv2_q010'), x128, str(tmp_path))
    assert mcv['decoder'] == 'cv2' and cache.decode_all(str(tmp_path), 'jpeg128_cv2_q010').shape == (N, 128, 128, 3)
    # same quality, different subsampling: 4:4:4 keeps more colour detail -> higher PSNR / more bytes
    m420 = build_jpeg_condition(C.get('jpeg128_pil420_q010'), x128, str(tmp_path))
    assert m444['mean_bytes'] > m420['mean_bytes']
    # bpp definition: 8 * bytes / (H * W) at the encoded resolution
    assert m420['mean_bpp'] == pytest.approx(8 * m420['mean_bytes'] / (128 * 128))
    assert m32['mean_bpp'] == pytest.approx(8 * m32['mean_bytes'] / (32 * 32))


def test_wrong_subsampling_is_detected(imgs, tmp_path, monkeypatch):
    """The 4:2:0 assertion reads the real JPEG header: forcing 4:4:4 data into a 4:2:0 condition raises."""
    x32, x, x128 = imgs
    real = codecs.encode_jpeg_pil
    monkeypatch.setattr(codecs, 'encode_jpeg_pil', lambda a, q, s=None: real(a, q, 0))
    with pytest.raises(AssertionError, match='4:2:0'):
        build_jpeg_condition(C.get('jpeg128_pil420_q050'), x128, str(tmp_path))


def test_resolution_mismatch_raises(imgs, tmp_path):
    x32, x, x128 = imgs
    with pytest.raises(ValueError, match='source is 32 px'):
        build_jpeg_condition(C.get('jpeg128_pil420_q050'), x32, str(tmp_path))


def test_webp_and_array_cache(imgs, tmp_path):
    x32, x, x128 = imgs
    m = build_webp_condition(C.get('webp32_q030'), x32, str(tmp_path))
    d = cache.decode_all(str(tmp_path), 'webp32_q030')
    assert d.shape == (N, 32, 32, 3) and m['mean_psnr'] == pytest.approx(psnr_batch(x32, d).mean())
    meta = cache.ArrayCache.write(str(tmp_path), 'arr', x32, {'family': 'test'}, labels=np.arange(N))
    a = cache.ArrayCache(str(tmp_path), 'arr')
    assert np.array_equal(a.images, x32) and np.array_equal(a['labels'], np.arange(N))
    assert meta['sha256_of_cache'] == cache.file_sha256(os.path.join(str(tmp_path), 'arr.npz'))


def test_incomplete_cache_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        cache.BitstreamCache(str(tmp_path), 'jpeg128_pil420_q005')
    with pytest.raises(FileNotFoundError):
        cache.open_cache(str(tmp_path), 'nothing')


def test_psnr_ssim_sanity():
    a = (np.random.RandomState(0).rand(64, 64, 3) * 255).astype(np.uint8)
    assert codecs.psnr_uint8(a, a) == 100.0
    assert codecs.ssim_uint8(a, a) == pytest.approx(1.0)
    b = np.clip(a.astype(int) + 20, 0, 255).astype(np.uint8)
    assert codecs.psnr_uint8(a, b) == pytest.approx(10 * np.log10(255 ** 2 / 400), abs=0.5)
    assert 0 < codecs.ssim_uint8(a, b) < 1
    # agrees with skimage when it is installed
    sk = pytest.importorskip('skimage.metrics')
    ref = sk.structural_similarity(a, b, channel_axis=-1, data_range=255)
    assert codecs.ssim_uint8(a, b) == pytest.approx(ref, abs=1e-6)
