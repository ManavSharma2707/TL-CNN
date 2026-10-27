"""Transfer datasets of X6 (S04): GTSRB (`gt`), Food-disjoint (`fd`), Tiny-ImageNet A (`ta`, pre-training classes),
B (`tb`, transfer classes) and the full 200 classes (`ti`); their loaders for training and their evaluation
conditions (CONDITIONS section 6).

Inputs (data only): the `tlcnn-cache-ext` dataset (indices written by R01b/R01e/f/g: gtsrb_index.csv,
food_disjoint_index.csv, tin_split.json, cstyle/<ds>/...), GTSRB, Food-101, Tiny-ImageNet, Tiny-ImageNet-C.

Splits (all pre-declared, seed 42): GTSRB and Food use the index files (GTSRB 90/10 train/val of the official train
set, test = official test; Food 400 train + 50 val per class, test = official 250 per class). Tiny-IN sets split their
train images 90/10 at random (RandomState(42) permutation); `ti` and `tb` use the official validation images of their
classes as the test set; `ta` (pre-training only) has no test set. Class labels are the sorted wnids of the set.

Evaluation conditions (a test image is first brought to the eval geometry -- Resize(1.14 x size) -> CenterCrop(size),
size 128 or 224 for Food -- and kept as uint8; "native" conditions start from the file instead):
  {p}clean           eval geometry
  {p}jpegR_q{Q}      Pillow JPEG at quality Q of the eval-geometry image (train resolution), gt/tb/ti
  {p}jpegN_q{Q}      Pillow JPEG at quality Q of the NATIVE image, then eval geometry
  {p}webpN_q{Q}      Pillow WebP (method 4) of the native image
  {p}mjpegN_qv{NN}   ffmpeg MJPEG of the native image (one frame, yuvj420p)
  {p}ll_add_b..n..   additive low-light on the eval-geometry image, noise keyed on the test position
  {p}ll_pg_b..a..g.. Poisson-Gaussian on the eval-geometry image
  {p}cstyle_{c}_s{k} cached C-style PNGs of a 1,000-image stratified subset (gt, fd; R01b/f/g)
  {p}tinc_{c}_s{k}   Tiny-ImageNet-C cell (tb: B classes, ti: all), 1,000 stratified images per cell
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from . import codecs, config, data
from .config import BATCH_SIZE, VAL_SPLIT_SEED
from .condsets import ArrayDataset, CondSet, PerImageOp, LL_SEED, PG_SEED
from .corruptions import low_light, poisson_gaussian
from .seeding import seed_worker
from .transforms import build_transforms

PREFIXES = ('gt', 'fd', 'ta', 'tb', 'ti')
IMG_SIZE = {'c10': 128, 'gt': 128, 'fd': 224, 'ta': 128, 'tb': 128, 'ti': 128}
EPOCHS = {'c10': 12, 'gt': 12, 'fd': 12, 'ta': 30, 'tb': 12, 'ti': 30}
NUM_CLASSES_REAL = {'c10': 10, 'gt': 43, 'fd': 90, 'ta': 100, 'tb': 100, 'ti': 200}
TINC_N = 1000
SMOKE_BATCH = 8
SMOKE_FOOD_EXCLUDED = ('pizza', 'hot_dog', 'ice_cream')


# ----------------------------------------------------------------------------------------------- inputs
class XferSources:
    """Locations of the transfer inputs, resolved lazily by folder-name fragment; override by keyword (tests)."""

    def __init__(self, **override):
        known = {'ext', 'gtsrb', 'food', 'tin', 'tinc', 'work'}
        bad = set(override) - known
        if bad:
            raise TypeError(f'unknown source override(s) {sorted(bad)}')
        self._o, self._memo, self._data, self._eval = override, {}, {}, {}

    def _get(self, key, fn):
        if key in self._o:
            return self._o[key]
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    def ext(self):
        """Folder holding gtsrb_index.csv, tin_split.json, cstyle/ ...: the ext cache (`cache/ext`)."""
        if config.SMOKE and 'ext' not in self._o:
            return config.cache_dir('ext')
        return self._get('ext', lambda: config.find_cache('ext'))

    def gtsrb_root(self):
        return self._get('gtsrb', lambda: data.gtsrb_tables()[0])

    def food_images(self):
        return self._get('food', lambda: data.food101_layout()[0])

    def tin_base(self):
        return self._get('tin', data.tin_layout)

    def tinc_root(self):
        """Folder holding <corruption>/<severity>/<wnid>/*.JPEG. The public copy nests it one level down
        (`<dataset>/Tiny-ImageNet-C/brightness/1/...`), found on Kaggle after R06c's bank failed (D-047), so the
        first folder below the dataset that contains the corruption folders is used."""
        return self._get('tinc', lambda: _find_tinc_root(config.find_input('tiny-imagenet-c')))

    def work(self):
        return self._o.get('work') or config.work_dir()

    # -- datasets ----------------------------------------------------------------------------------
    def info(self, prefix):
        if prefix not in self._data:
            self._data[prefix] = load_xfer(prefix, self)
        return self._data[prefix]


def _find_tinc_root(base, max_depth=3):
    probe = 'brightness'                                    # one of the 15 common corruptions
    for root, dirs, _f in os.walk(base):
        if root[len(base):].count(os.sep) >= max_depth:
            dirs[:] = []
            continue
        if probe in dirs:
            return root
    raise config.InputNotFound(f'Tiny-ImageNet-C: no folder with the corruption folders (e.g. {probe!r}) under {base}')


def check_eval_inputs(prefix, src=None):
    """Fail fast (preflight) when an evaluation input of `prefix` is missing: every test file, the cached C-style cells
    (gt, fd) or all 75 Tiny-ImageNet-C cells for the target classes. Returns a short description. Added after the
    Tiny-ImageNet-C layout problem surfaced six hours into R06c."""
    from .conditions import CSTYLE_CORRUPTIONS
    src = src or XferSources()
    d = src.info(prefix)
    miss = [p for p, _ in d.test if not os.path.exists(p)]
    if miss:
        raise config.InputNotFound(f'{prefix}: {len(miss)} test files missing, e.g. {miss[:2]}')
    if prefix in ('gt', 'fd'):
        root = os.path.join(src.ext(), 'cstyle', 'gtsrb' if prefix == 'gt' else 'food')
        bad = [f'{c}/{s}' for c in CSTYLE_CORRUPTIONS for s in range(1, 6)
               if not os.path.isdir(os.path.join(root, c, str(s)))] +               ([] if os.path.exists(os.path.join(root, 'index.csv')) else ['index.csv'])
        if bad:
            raise config.InputNotFound(f'{prefix}: C-style cache {root} lacks {bad[:4]} ({len(bad)} items)')
        return f'{len(d.test)} test files, 75 C-style cells'
    if prefix in ('tb', 'ti'):
        root = src.tinc_root()
        bad = [f'{c}/{s}/{w}' for c in CSTYLE_CORRUPTIONS for s in range(1, 6) for w in d.extra['wnids']
               if not os.path.isdir(os.path.join(root, c, str(s), w))]
        if bad:
            raise config.InputNotFound(f'{prefix}: Tiny-ImageNet-C under {root} lacks {len(bad)} class folders, e.g. {bad[:3]}')
        return f'{len(d.test)} test files, 75 Tiny-ImageNet-C cells x {len(d.extra["wnids"])} classes'
    return f'{len(d.test)} test files'


@dataclass
class XferData:
    prefix: str
    num_classes: int
    img_size: int
    classes: list
    train: list
    val: list
    test: list
    extra: dict = field(default_factory=dict)


def _holdout(items, seed=VAL_SPLIT_SEED):
    """(train, val) with 10 % of the items (random, RandomState(seed)) as validation."""
    perm = np.random.RandomState(seed).permutation(len(items))
    n_val = max(1, int(round(0.1 * len(items))))
    val_idx = set(perm[:n_val].tolist())
    return [it for i, it in enumerate(items) if i not in val_idx], [items[i] for i in sorted(val_idx)]


def _tin_group(src, which):
    import json
    sp = json.load(open(os.path.join(src.ext(), 'tin_split.json')))
    return sorted(sp[which])


def load_xfer(prefix, src):
    size = IMG_SIZE[prefix]
    if prefix == 'gt':
        df = pd.read_csv(os.path.join(src.ext(), 'gtsrb_index.csv'))
        root = src.gtsrb_root()
        sets = {s: [(os.path.join(root, p), int(l)) for p, l in zip(g.path, g.label)] for s, g in df.groupby('split')}
        classes = sorted(df.label.unique().tolist())
        return XferData('gt', len(classes), size, [str(c) for c in classes], sets['train'], sets['val'], sets['test'])
    if prefix == 'fd':
        df = pd.read_csv(os.path.join(src.ext(), 'food_disjoint_index.csv'))
        root = src.food_images()
        sets = {s: [(os.path.join(root, p), int(l)) for p, l in zip(g.path, g.label)] for s, g in df.groupby('split')}
        names = df.drop_duplicates('label').sort_values('label')['class'].tolist()
        return XferData('fd', len(names), size, names, sets['train'], sets['val'], sets['test'])
    base = src.tin_base()
    all_w = data.tin_wnids(base)
    wnids = _tin_group(src, 'A') if prefix == 'ta' else _tin_group(src, 'B') if prefix == 'tb' else sorted(all_w)
    lab = {w: i for i, w in enumerate(wnids)}
    train_all = [(p, lab[w]) for p, w in data.tin_train_files(base, wnids)]
    train, val = _holdout(sorted(train_all))
    test = [] if prefix == 'ta' else [(p, lab[w]) for p, w in data.tin_val_reorg(base) if w in lab]
    return XferData(prefix, len(wnids), size, wnids, train, val, test, {'wnids': wnids})


def num_classes(prefix, src=None):
    if prefix == 'c10':
        return 10
    return (src or XferSources()).info(prefix).num_classes


# --------------------------------------------------------------------------------------------- training
class PathDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        with Image.open(p) as im:
            return self.transform(im.convert('RGB')), y


def xfer_loaders(prefix, seed, src=None, policy=None):
    """(info, train_loader, val_loader, test_loader or None) with the frozen recipe's transforms at the dataset's size.
    `policy` (X14: photo / photo_heldout, one view) adds a revcore.augment policy on top of the base training transform."""
    src = src or XferSources()
    d = src.info(prefix)
    train_t, test_t, _raw = build_transforms(d.img_size)
    nw = 0 if config.SMOKE else config.NUM_WORKERS
    bs = SMOKE_BATCH if config.SMOKE else BATCH_SIZE            # the synthetic smoke sets have only a few dozen images
    mk = lambda ds, shuffle, drop=False: data.make_dataloader(ds, bs, shuffle, nw, seed, drop_last=drop)  # noqa: E731
    if policy and policy != 'base':
        from . import augment
        pol = augment.make_policy(policy)
        if pol.n_views != 1:
            raise ValueError(f'policy {policy!r} has {pol.n_views} views; transfer-dataset training supports one-view policies')
        train_ds = augment.PolicyDataset(PathDataset(d.train, augment.base_pil_transform(d.img_size)), pol)
    else:
        train_ds = PathDataset(d.train, train_t)
    train = mk(train_ds, True, True)
    val = mk(PathDataset(d.val, test_t), False)
    test = mk(PathDataset(d.test, test_t), False) if d.test else None
    return d, train, val, test


# ------------------------------------------------------------------------------------------- evaluation
class EvalGeometry(Dataset):
    """File -> uint8 HxWx3 after Resize(1.14 x size) -> CenterCrop(size) (the eval geometry, before ToTensor)."""

    def __init__(self, paths, size):
        import torchvision.transforms as T
        self.paths = list(paths)
        self.t = T.Compose([T.Resize(int(size * 256 / 224)), T.CenterCrop(size)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return torch.from_numpy(np.array(self.t(im.convert('RGB'))))


class NativeCodec(Dataset):
    """Native file -> codec round trip at native resolution -> eval geometry -> float tensor in [0,1]."""

    def __init__(self, paths, size, rt):
        self.paths, self.rt = list(paths), rt
        self.raw_t = build_transforms(size)[2]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            arr = np.array(im.convert('RGB'))
        return self.raw_t(Image.fromarray(self.rt(arr))), i


class PngFiles(Dataset):
    """PNG files that are already in the eval geometry -> float tensor in [0,1]."""

    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return codecs.uint8_to_tensor(np.array(im.convert('RGB'))), i


class TincFiles(Dataset):
    """Tiny-ImageNet-C JPEG (64 px) -> eval geometry -> float tensor."""

    def __init__(self, paths, size):
        self.paths = list(paths)
        self.raw_t = build_transforms(size)[2]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.raw_t(im.convert('RGB')), i


def eval_array(prefix, src):
    """(uint8 [N,S,S,3] eval-geometry test images, labels, native paths); built once per prefix and kept."""
    if prefix not in src._eval:
        d = src.info(prefix)
        paths = [p for p, _ in d.test]
        nw = 0 if config.SMOKE else config.NUM_WORKERS
        loader = DataLoader(EvalGeometry(paths, d.img_size), batch_size=256, shuffle=False, num_workers=nw,
                            worker_init_fn=seed_worker)
        arr = torch.cat([b for b in loader]).numpy()
        src._eval[prefix] = (arr, np.array([y for _, y in d.test], dtype=np.int64), paths)
    return src._eval[prefix]


def _roundtrip(kind, level):
    if kind == 'jpeg':
        return lambda a: codecs.jpeg_roundtrip(a, level)
    if kind == 'webp':
        return lambda a: codecs.webp_roundtrip(a, level)
    return lambda a: codecs.mjpeg_roundtrip(a, level)


def _tinc_cell(prefix, corr, sev, src):
    d = src.info(prefix)
    root = src.tinc_root()
    cell = os.path.join(root, corr, str(sev))
    lab = {w: i for i, w in enumerate(d.extra['wnids'])}
    items = []
    for w in d.extra['wnids']:
        wd = os.path.join(cell, w)
        if not os.path.isdir(wd):
            raise FileNotFoundError(f'Tiny-ImageNet-C: {wd} does not exist')
        items += [(os.path.join(wd, f), lab[w]) for f in sorted(os.listdir(wd)) if f.lower().endswith(data.IMG_EXT)]
    labels = np.array([y for _, y in items])
    sub = data.stratified_subset(labels, TINC_N if not config.SMOKE else 16, 42)
    return [items[i][0] for i in sub], labels[sub], sub


def make_xfer_condset(cond, src):
    """CondSet of a transfer-dataset condition (see the module docstring); `src` is a condsets.Sources with an
    `xfer` attribute (XferSources)."""
    from .condsets import _meta_of
    xs = src.xfer
    p, fam, params = cond.params['prefix'], cond.family, cond.params
    d = xs.info(p)
    size = d.img_size
    if fam == 'cstyle':
        ds = 'gtsrb' if p == 'gt' else 'food'
        root = os.path.join(xs.ext(), 'cstyle', ds)
        cell = os.path.join(root, params['corruption'], str(params['severity']))
        files = sorted(f for f in os.listdir(cell) if f.endswith('.png'))
        labels = pd.read_csv(os.path.join(root, 'index.csv')).label.to_numpy(np.int64)
        if len(files) != len(labels):
            raise AssertionError(f'{cond.cond_id}: {len(files)} PNGs but {len(labels)} labels')
        return CondSet(cond, PngFiles([os.path.join(cell, f) for f in files]), labels,
                       np.arange(len(files), dtype=np.int32), None, _meta_of(cond, n_cell=len(files)))
    if fam == 'tinc':
        paths, labels, sub = _tinc_cell(p, params['corruption'], params['severity'], xs)
        return CondSet(cond, TincFiles(paths, size), labels.astype(np.int64), sub.astype(np.int32), None, _meta_of(cond))
    arr, labels, paths = eval_array(p, xs)
    idx = np.arange(len(labels), dtype=np.int32)
    base = ArrayDataset(arr, already_128=True)
    if fam == 'xfer_clean':
        return CondSet(cond, base, labels, idx, None, _meta_of(cond))
    if fam == 'xfer_jpegR':
        rt = _roundtrip('jpeg', params['quality'])
        return CondSet(cond, _ArrayRoundtrip(arr, rt), labels, idx, None, _meta_of(cond, stage='train resolution'))
    if fam in ('xfer_jpegN', 'xfer_webpN', 'xfer_mjpegN'):
        kind = {'xfer_jpegN': 'jpeg', 'xfer_webpN': 'webp', 'xfer_mjpegN': 'mjpeg'}[fam]
        level = params['qscale'] if kind == 'mjpeg' else params['quality']
        return CondSet(cond, NativeCodec(paths, size, _roundtrip(kind, level)), labels, idx, None,
                       _meta_of(cond, stage='native resolution', codec=kind, level=level))
    if fam == 'xfer_ll_add':
        b, s = params['brightness'], params['sigma']
        return CondSet(cond, PerImageOp(base, lambda x, i, b=b, s=s: low_light(x, b, s, i, seed=LL_SEED), idx),
                       labels, idx, None, _meta_of(cond, noise_seed=LL_SEED))
    if fam == 'xfer_ll_pg':
        b, a, g = params['brightness'], params['photons'], params['gain']
        return CondSet(cond, PerImageOp(base, lambda x, i, b=b, a=a, g=g: poisson_gaussian(x, b, a, g, i, 0.01, PG_SEED),
                                        idx), labels, idx, None, _meta_of(cond, noise_seed=PG_SEED))
    raise NotImplementedError(f'{cond.cond_id}: transfer family {fam!r}')


class _ArrayRoundtrip(Dataset):
    def __init__(self, arr, rt):
        self.arr, self.rt = arr, rt

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        return codecs.uint8_to_tensor(self.rt(np.asarray(self.arr[i]))), i


# ----------------------------------------------------------------------------------------------- smoke
def smoke_indices():
    """SMOKE only: write the ext-cache indices (gtsrb_index.csv, food_disjoint_index.csv, tin_split.json) for the
    synthetic datasets without WordNet or network (the real ones come from R01b). Idempotent."""
    assert config.SMOKE
    from . import extbuild
    root = config.cache_dir('ext')
    os.makedirs(root, exist_ok=True)
    if not os.path.exists(os.path.join(root, 'gtsrb_index.csv')):
        gt_root, tr, te = data.gtsrb_tables()
        perm = np.random.RandomState(42).permutation(len(tr))
        split = np.array(['train'] * len(tr), dtype=object)
        split[perm[:max(1, len(tr) // 10)]] = 'val'
        pd.concat([pd.DataFrame({'path': tr.Path, 'label': tr.ClassId.astype(int), 'split': split}),
                   pd.DataFrame({'path': te.Path, 'label': te.ClassId.astype(int), 'split': 'test'})],
                  ignore_index=True).to_csv(os.path.join(root, 'gtsrb_index.csv'), index=False)
    if not os.path.exists(os.path.join(root, 'food_disjoint_index.csv')):
        _images, meta = data.food101_layout()
        classes = [l.strip() for l in open(os.path.join(meta, 'classes.txt')) if l.strip()]
        kept = sorted(c for c in classes if c not in SMOKE_FOOD_EXCLUDED)
        lab = {c: i for i, c in enumerate(kept)}
        rows = []
        for fname, split in (('train.txt', 'train'), ('test.txt', 'test')):
            by_c = {}
            for t in sorted(l.strip() for l in open(os.path.join(meta, fname)) if l.strip()):
                by_c.setdefault(t.split('/')[0], []).append(t)
            for c in kept:
                items = by_c.get(c, [])
                for j, t in enumerate(items):
                    rows.append((t + '.jpg', c, lab[c], 'val' if (split == 'train' and j == len(items) - 1) else split))
        pd.DataFrame(rows, columns=['path', 'class', 'label', 'split']).to_csv(
            os.path.join(root, 'food_disjoint_index.csv'), index=False)
    if not os.path.exists(os.path.join(root, 'tin_split.json')):
        import json
        w = data.tin_wnids(data.tin_layout())
        json.dump({'A': w[:len(w) // 2], 'B': w[len(w) // 2:], 'd_star': 0, 'smoke': True},
                  open(os.path.join(root, 'tin_split.json'), 'w'))
    return root
