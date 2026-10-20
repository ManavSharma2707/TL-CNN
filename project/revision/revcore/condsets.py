"""`make_dataset`: turn a registry condition (conditions.py, CONDITIONS.md) into evaluable data.

A `CondSet` carries a torch Dataset whose items are `(x, i)` -- `x` a float32 [3,128,128] tensor
in [0,1] (raw, before ImageNet normalisation, CLAUDE.md section 2) and `i` its position -- plus
the canonical label vector, the source-image index, an optional device-side operation and the
metadata stored next to the logits.

How each kind is produced (every step is deterministic):
  clean_test / clean_val   CIFAR-10 test images / the v1 validation split, v1 raw eval transform
                           (Resize146 -> CenterCrop128 -> ToTensor)
  cached_bitstream @128    JPEG / WebP bitstreams decoded one image at a time in the DataLoader workers
  cached_bitstream @32     the same, then the raw eval transform (CONDITIONS: "@32")
  container (ffmpeg)       decoded ONCE per condition through ffmpeg's stdout into a uint8 memmap, workers
                           index the memmap
  cached_array             C-bar / CIFAR-10.1 uint8 arrays @32 -> raw eval transform
  external                 CIFAR-10-C (npy, mmap), CIFAR-100, SVHN, DTD, ExDark -> raw eval transform
  on-the-fly               low-light (additive and Poisson-Gaussian) with keyed per-image RNG in the workers;
                           mblur9 and the low/high-pass filters on the device (fft_filter, motion_blur)

Labels: CIFAR-10-derived conditions carry the CIFAR-10 test labels (CIFAR-10-C's own label file
must agree, asserted); OOD sets carry -1; ExDark carries the CIFAR-10 class index of its 4 classes
(the 4-class masking happens in analysis, the bank stores the full 10-class logits).
Transfer-dataset conditions (X6: gt/fd/tb/ti prefixes) are built by xfer.py.
"""
import os
import shutil
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import cache as cachelib
from . import codecs, config, data
from .conditions import Condition, get as get_condition
from .corruptions import fft_filter, low_light, motion_blur, poisson_gaussian
from .transforms import build_transforms

LL_SEED = 0          # D-038: the additive low-light noise seed recorded in every bank file (F1 default)
PG_SEED = 0          # Poisson-Gaussian key suffix (CONDITIONS section 4: ('pg', idx, B, A, G, 0))


# ------------------------------------------------------------------------------ sources
class Sources:
    """Where the data inputs are. Resolved lazily by folder-name fragment (`find_input`); tests and
    other callers can override any location by keyword."""

    def __init__(self, **override):
        known = {'cifar10', 'cifar10c', 'cache_c10', 'cache_ext', 'cifar100', 'svhn', 'dtd', 'exdark', 'work', 'xfer'}
        bad = set(override) - known
        if bad:
            raise TypeError(f'unknown source override(s) {sorted(bad)}')
        self._o = override
        self._memo = {}
        self._xfer = override.get('xfer')

    def _get(self, key, fn):
        if key in self._o:
            return self._o[key]
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    def cifar10(self):
        return self._get('cifar10', data.cifar10_root)

    def cifar10c(self):
        return self._get('cifar10c', data.cifar10c_dir)

    def cache(self, group):
        return self._get(f'cache_{group}', lambda: config.find_cache(group))

    def cifar100(self):
        return self._get('cifar100', lambda: config.find_input('cifar-100', aliases=('cifar100',)))

    def svhn(self):
        return self._get('svhn', lambda: config.find_input('svhn'))

    def dtd(self):
        return self._get('dtd', lambda: config.find_input('dtd'))

    def exdark(self):
        return self._get('exdark', lambda: config.find_input('exdark', exclude=('tlcnn', 'ext_exdark')))

    def work(self):
        return self._o.get('work') or config.work_dir()

    @property
    def xfer(self):
        """XferSources of the transfer-dataset conditions (X6), created on first use."""
        if self._xfer is None:
            from .xfer import XferSources
            self._xfer = XferSources()
        return self._xfer

    def cifar10_arrays(self, train):
        """uint8 [N,32,32,3] and int64 labels of the CIFAR-10 test (train=False) or train set."""
        def load():
            ds = data.CIFAR10(root=self.cifar10(), train=train, download=False)
            return np.asarray(ds.data), np.asarray(ds.targets, dtype=np.int64)
        return self._get(f'c10_{"train" if train else "test"}', load)


def _raw_transform():
    return build_transforms(config.IMG_SIZE)[2]


# ---------------------------------------------------------------------------- datasets
class ArrayDataset(Dataset):
    """uint8 images [N,H,W,3] (any array-like incl. memmap) -> raw eval transform. H = W = 128 images
    are used as they are (already Resize146/CenterCrop128 output), everything else goes through the
    transform (the "@32" and external sources)."""

    def __init__(self, images, already_128=False):
        self.images, self.already_128 = images, already_128
        self.t = _raw_transform()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        a = np.asarray(self.images[i])
        if self.already_128:
            return codecs.uint8_to_tensor(a), i
        return self.t(Image.fromarray(a)), i


class DecodeDataset(Dataset):
    """Bitstream cache: decode image i in the worker (JPEG/WebP via Pillow or OpenCV as recorded)."""

    def __init__(self, bitstream_cache, already_128):
        self.c, self.already_128 = bitstream_cache, already_128
        self.t = _raw_transform()

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        a = self.c.decode(i)
        if self.already_128:
            return codecs.uint8_to_tensor(a), i
        return self.t(Image.fromarray(a)), i


class FileDataset(Dataset):
    """Images read from files (DTD, ExDark): RGB, raw eval transform."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.t = _raw_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.t(im.convert('RGB')), i


class PerImageOp(Dataset):
    """Apply fn(x, source_index) to every item of a base dataset (keyed noise in the workers)."""

    def __init__(self, base, fn, index):
        self.base, self.fn, self.index = base, fn, np.asarray(index)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, _ = self.base[i]
        return self.fn(x, int(self.index[i])), i


@dataclass
class CondSet:
    cond: Condition
    dataset: Dataset
    labels: np.ndarray                  # int64 [N]
    index: np.ndarray                   # int32 [N]: source image index (joins conditions)
    device_op: object = None            # callable on a [B,3,128,128] device batch, or None
    meta: dict = field(default_factory=dict)
    _cleanup: list = field(default_factory=list, repr=False)

    def __len__(self):
        return len(self.labels)

    def close(self):
        for fn in self._cleanup:
            fn()
        self._cleanup = []


def _remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        print(f'[condsets] could not remove temporary file {path}')


# ---------------------------------------------------------------------------- builders
def _meta_of(cond, **extra):
    return {'cond_id': cond.cond_id, 'family': cond.family, 'kind': cond.kind, 'params': cond.params,
            'source': cond.source, 'label_space': cond.label_space, **extra}


def _clean_test_base(src):
    x, y = src.cifar10_arrays(train=False)
    return ArrayDataset(x), y


def _check_n(cond, n):
    if not config.SMOKE and cond.n_images and n != cond.n_images:
        raise AssertionError(f'{cond.cond_id}: {n} images found, the registry says {cond.n_images}')


def _from_clean(cond, src, fn, device_op=None, **meta):
    base, y = _clean_test_base(src)
    idx = np.arange(len(y), dtype=np.int32)
    ds = PerImageOp(base, fn, idx) if fn is not None else base
    return CondSet(cond, ds, y, idx, device_op, _meta_of(cond, **meta))


def _clean_val(cond, src):
    x_tr, y_tr = src.cifar10_arrays(train=True)
    _train_idx, val_idx = data.cifar10_split_indices(len(y_tr))
    val_idx = np.asarray(val_idx)
    return CondSet(cond, ArrayDataset(x_tr[val_idx]), y_tr[val_idx], val_idx.astype(np.int32),
                   None, _meta_of(cond, split_seed=config.VAL_SPLIT_SEED))


def _cached(cond, src):
    root = src.cache(cond.cache)
    c = cachelib.open_cache(root, cond.cond_id)
    already = cond.resolution_encoded == 128
    n = len(c)
    meta = {k: c.meta.get(k) for k in ('codec', 'level', 'mean_bytes', 'mean_bpp', 'mean_psnr', 'mean_ssim',
                                      'encoder_version', 'sha256_of_cache', 'resolution_encoded')}
    cleanup = []
    if isinstance(c, cachelib.BitstreamCache):
        ds = DecodeDataset(c, already)
    elif isinstance(c, cachelib.ContainerCache):
        m = c.meta
        mm_path = os.path.join(src.work(), 'tmp_memmap', f'{cond.cond_id}.u8')
        arr = codecs.ffmpeg_decode_stream_to_memmap(c.stream, m['stream_format'], m['height'], m['width'], n, mm_path)
        ds = ArrayDataset(arr, already_128=already)

        def release(a=arr, p=mm_path, d=ds):
            d.images = None
            try:
                a._mmap.close()
            except (BufferError, ValueError, AttributeError):
                pass
            _remove_quietly(p)
        cleanup.append(release)
    else:                                                      # array cache (cbar, c101)
        ds = ArrayDataset(c.images)
    y = None
    if isinstance(c, cachelib.ArrayCache) and 'labels' in c._z.files:
        y = np.asarray(c['labels']).astype(np.int64)
    if y is None:
        _x, y_all = src.cifar10_arrays(train=False)
        y = y_all[:n]
    if len(y) != n:
        raise AssertionError(f'{cond.cond_id}: {n} cached images but {len(y)} labels')
    _check_n(cond, n)
    cs = CondSet(cond, ds, y, np.arange(n, dtype=np.int32), None, _meta_of(cond, **meta))
    cs._cleanup = cleanup
    return cs


def _c10c(cond, src):
    corr, sev = cond.params['corruption'], cond.params['severity']
    root = src.cifar10c()
    all_labels = np.load(os.path.join(root, 'labels.npy'))
    blk = len(all_labels) // 5                                  # 10,000 per severity (5 blocks per file)
    lo, hi = (sev - 1) * blk, sev * blk
    images = np.load(os.path.join(root, f'{corr}.npy'), mmap_mode='r')[lo:hi]
    labels = all_labels[lo:hi].astype(np.int64)
    _x, y_test = src.cifar10_arrays(train=False)
    if len(labels) == len(y_test) and not np.array_equal(labels, y_test):
        raise AssertionError(f'{cond.cond_id}: CIFAR-10-C labels differ from the CIFAR-10 test labels')
    _check_n(cond, len(labels))
    return CondSet(cond, ArrayDataset(images), labels, np.arange(len(labels), dtype=np.int32), None, _meta_of(cond))


def _ood(cond, src):
    which = cond.params['set']
    if which == 'cifar100':
        x, _y = data.load_cifar100_test(src.cifar100())
        ds = ArrayDataset(x)
        n = len(x)
    elif which == 'svhn':
        x, _y = data.load_svhn_test(src.svhn())
        ds = ArrayDataset(x)
        n = len(x)
    elif which == 'dtd':
        paths = data.dtd_image_paths(src.dtd()) if not config.SMOKE else \
            data.list_images(src.dtd(), exts=('.jpg', '.jpeg', '.png'))
        ds = FileDataset(paths)
        n = len(paths)
    else:
        raise KeyError(which)
    _check_n(cond, n)
    return CondSet(cond, ds, np.full(n, -1, dtype=np.int64), np.arange(n, dtype=np.int32), None, _meta_of(cond))


def _exdark(cond, src):
    import pandas as pd
    root = src.cache('ext')
    df = pd.read_csv(os.path.join(root, 'exdark4_index.csv'))
    idx = data.exdark_image_index(src.exdark())
    missing = [n for n in df.name if n.lower() not in idx]
    if missing:
        raise FileNotFoundError(f'{len(missing)} ExDark images of exdark4_index.csv are missing, e.g. {missing[:3]}')
    paths = [idx[n.lower()] for n in df.name]
    _check_n(cond, len(paths))
    return CondSet(cond, FileDataset(paths), df.label.to_numpy(np.int64), np.arange(len(df), dtype=np.int32), None,
                   _meta_of(cond, index_rows=int(len(df))))


def make_dataset(cond, sources=None):
    """CondSet of a condition (id or Condition). `sources` defaults to fragment-based discovery."""
    cond = get_condition(cond) if isinstance(cond, str) else cond
    src = sources or Sources()
    fam, p = cond.family, cond.params
    if fam == 'clean':
        return _clean_val(cond, src) if cond.cond_id == 'clean_val' else _from_clean(cond, src, None)
    if fam == 'c10c':
        return _c10c(cond, src)
    if fam == 'mblur':
        return _from_clean(cond, src, None, device_op=lambda x, k=p['kernel']: motion_blur(x, k), kernel=p['kernel'])
    if fam in ('jpeg', 'mjpeg', 'webp', 'x264', 'x265', 'cbar', 'c101'):
        return _cached(cond, src)
    if fam == 'll_add':
        b, s = p['brightness'], p['sigma']
        return _from_clean(cond, src, lambda x, i, b=b, s=s: low_light(x, b, s, i, seed=LL_SEED),
                           noise_seed=LL_SEED, noise_key="deterministic_rng('low_light', idx, B, S, seed)")
    if fam == 'll_pg':
        b, a, g, rs = p['brightness'], p['photons'], p['gain'], p['read_sigma']
        return _from_clean(cond, src, lambda x, i, b=b, a=a, g=g, rs=rs: poisson_gaussian(x, b, a, g, i, rs, PG_SEED),
                           noise_seed=PG_SEED, noise_key="deterministic_rng('pg', idx, B, A, G, 0)")
    if fam in ('lp', 'hp'):
        mode = 'low' if fam == 'lp' else 'high'
        return _from_clean(cond, src, None, device_op=lambda x, r=p['radius'], m=mode: fft_filter(x, r, m),
                           radius=p['radius'])
    if fam == 'ood':
        return _ood(cond, src)
    if fam == 'exdark':
        return _exdark(cond, src)
    if fam.startswith('xfer_') or fam in ('cstyle', 'tinc'):
        from .xfer import make_xfer_condset
        return make_xfer_condset(cond, src)
    raise NotImplementedError(f'{cond.cond_id}: condition family {fam!r} has no dataset builder')
