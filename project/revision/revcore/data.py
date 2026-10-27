"""CIFAR-10 split and loaders (bit-identical to v1 cell 6) and CIFAR-10-C reader.

Later sessions extend this module with the remaining datasets (ARCHITECTURE section 2).
"""
import os
import pickle

import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from PIL import Image

from . import config
from .config import IMG_SIZE, BATCH_SIZE, NUM_WORKERS, VAL_SPLIT_SEED
from .seeding import seed_worker
from .transforms import build_transforms


class CIFAR10(torchvision.datasets.CIFAR10):
    """torchvision CIFAR-10. Under REVCORE_SMOKE=1 the md5 check is replaced by an
    existence check so a synthetic dataset (make_synthetic_cifar10) can be used; real runs
    keep torchvision's md5 verification."""

    def _check_integrity(self) -> bool:
        if not config.SMOKE:
            return super()._check_integrity()
        for fname, _ in self.train_list + self.test_list:
            if not os.path.isfile(os.path.join(self.root, self.base_folder, fname)):
                return False
        return True

    def _load_meta(self) -> None:
        if not config.SMOKE:
            return super()._load_meta()
        path = os.path.join(self.root, self.base_folder, self.meta['filename'])
        with open(path, 'rb') as f:
            d = pickle.load(f, encoding='latin1')
        self.classes = d[self.meta['key']]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}


def cifar10_root():
    """Directory that contains `cifar-10-batches-py`."""
    if config.SMOKE and os.environ.get('REVCORE_SYNTH_CIFAR'):
        return os.environ['REVCORE_SYNTH_CIFAR']
    return config.find_input('cifar-10', aliases=('cifar10',),
                             exclude=('cifar-10-c', 'cifar10-c'),
                             must_contain='cifar-10-batches-py')


def cifar10c_dir():
    return config.find_input('cifar-10-c', aliases=('cifar10-c',), must_contain='motion_blur.npy')


def make_synthetic_cifar10(root, n_train=1024, n_test=256, seed=0):
    """Write a tiny CIFAR-10-format dataset (pickled batches) for SMOKE tests. Class k
    images are noise around a class-specific colour so a model can fit them."""
    rng = np.random.RandomState(seed)
    folder = os.path.join(root, 'cifar-10-batches-py')
    os.makedirs(folder, exist_ok=True)

    def make(n):
        labels = rng.randint(0, 10, size=n)
        base = rng.randint(30, 225, size=(10, 3))
        imgs = np.clip(base[labels][:, :, None, None] + rng.randn(n, 3, 32, 32) * 25, 0, 255)
        return imgs.astype(np.uint8).reshape(n, 3 * 32 * 32), labels.tolist()

    per = n_train // 5
    for i in range(1, 6):
        data, labels = make(per)
        with open(os.path.join(folder, f'data_batch_{i}'), 'wb') as f:
            pickle.dump({'data': data, 'labels': labels}, f)
    data, labels = make(n_test)
    with open(os.path.join(folder, 'test_batch'), 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)
    names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    with open(os.path.join(folder, 'batches.meta'), 'wb') as f:
        pickle.dump({'label_names': names}, f)
    return root


def load_cifar10(root, img_size, val_split=None, val_split_seed=VAL_SPLIT_SEED):
    if val_split is None:
        val_split = config.val_split()
    train_t, test_t, raw_t = build_transforms(img_size)
    train_full = CIFAR10(root=root, train=True, download=False, transform=train_t)
    test = CIFAR10(root=root, train=False, download=False, transform=test_t)
    test_raw = CIFAR10(root=root, train=False, download=False, transform=raw_t)

    g = torch.Generator().manual_seed(val_split_seed)
    n_val = val_split
    n_train = len(train_full) - n_val
    train_subset, val_idx = random_split(train_full, [n_train, n_val], generator=g)
    train_full_eval = CIFAR10(root=root, train=True, download=False, transform=test_t)
    val_subset = Subset(train_full_eval, val_idx.indices)
    return {'train': train_subset, 'val': val_subset, 'test': test, 'test_raw': test_raw,
            'classes': train_full.classes}


def cifar10_split_indices(n_total, val_split=None, val_split_seed=VAL_SPLIT_SEED):
    """(train_indices, val_indices) of the v1 split without building any dataset: `random_split`
    only uses the length and the generator, so the indices equal those inside `load_cifar10`
    (asserted in tests). Used by the bank to rebuild the validation images as raw [0,1] tensors."""
    n_val = config.val_split() if val_split is None else val_split
    g = torch.Generator().manual_seed(val_split_seed)
    train_part, val_part = random_split(range(n_total), [n_total - n_val, n_val], generator=g)
    return list(train_part.indices), list(val_part.indices)


def make_dataloader(dataset, batch_size, shuffle, num_workers, seed, drop_last=False):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      worker_init_fn=seed_worker, generator=g)


def cifar10_loaders(seed, root=None, num_workers=None):
    root = root or cifar10_root()
    nw = NUM_WORKERS if num_workers is None else num_workers
    data = load_cifar10(root, IMG_SIZE)
    train_loader = make_dataloader(data['train'], BATCH_SIZE, True, nw, seed, drop_last=True)
    val_loader = make_dataloader(data['val'], BATCH_SIZE, False, nw, seed)
    test_loader = make_dataloader(data['test'], BATCH_SIZE, False, nw, seed)
    raw_test_loader = make_dataloader(data['test_raw'], BATCH_SIZE, False, nw, seed)
    return data, train_loader, val_loader, test_loader, raw_test_loader


# ---------------------------------------------------------------- X13b: step-matched data efficiency
STEP_BUDGET = 2112                 # 12 epochs x 176 steps of the full recipe (EXPERIMENTS X13b)
SUBSET_SIZES = (500, 1000, 2250, 5000, 10000)
SUBSET_SEED = 42


def steps_per_epoch_of(n, batch=BATCH_SIZE):
    return -(-n // batch)


def step_matched_epochs(n, steps=STEP_BUDGET, batch=BATCH_SIZE):
    """epochs = ceil(steps / ceil(n / batch)): the number of passes over an n-image subset that brings the optimiser to at
    least `steps` updates (n = 500 -> 1056 epochs of 2 steps, 2250 -> 235 x 9, 10000 -> 53 x 40)."""
    return -(-steps // steps_per_epoch_of(n, batch))


def subset_positions(data, n, subset_seed=SUBSET_SEED, mode='stratified'):
    """Positions (into data['train']) of an n-image training subset. 'stratified': class counts proportional to the
    45,000-image training split, a keyed random draw within each class (`stratified_subset`), the same for every regime and
    seed. 'first': the first n images of the split (the v1 E8 protocol)."""
    if mode == 'first':
        return list(range(min(n, len(data['train']))))
    if mode != 'stratified':
        raise ValueError(f'unknown subset mode {mode!r}')
    tr = data['train']
    labels = np.asarray(tr.dataset.targets)[np.asarray(tr.indices)]
    return stratified_subset(labels, n, subset_seed).tolist()


def subset_train_loader(data, seed, n, subset_seed=SUBSET_SEED, mode='stratified', num_workers=None):
    """Training loader of a subset run. Step-matched (stratified) runs keep the last partial batch (steps per epoch =
    ceil(n/256)) and use persistent workers: a 500-image run has 1,056 two-step epochs, and restarting the workers at every
    epoch would cost more than the training. The v1 protocol ('first') keeps the v1 loader (batch min(256, n), drop_last)."""
    nw = NUM_WORKERS if num_workers is None else num_workers
    sub = Subset(data['train'], subset_positions(data, n, subset_seed, mode))
    g = torch.Generator()
    g.manual_seed(seed)
    v1 = mode == 'first'
    kw = {'persistent_workers': True, 'prefetch_factor': 4} if (nw > 0 and not v1) else {}
    return DataLoader(sub, batch_size=min(BATCH_SIZE, n) if v1 else BATCH_SIZE, shuffle=True, num_workers=nw,
                      pin_memory=torch.cuda.is_available(), drop_last=v1, worker_init_fn=seed_worker, generator=g, **kw)


class CIFAR10C(Dataset):
    """One corruption type at one severity level (1-5); optional seeded subsample."""
    def __init__(self, root, corruption_name, severity, transform=None, n_samples=None, seed=0):
        assert 1 <= severity <= 5
        images = np.load(os.path.join(root, f'{corruption_name}.npy'))
        labels = np.load(os.path.join(root, 'labels.npy'))
        lo, hi = (severity - 1) * 10000, severity * 10000
        self.images, self.labels = images[lo:hi], labels[lo:hi]
        if n_samples is not None and n_samples < len(self.images):
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(self.images), n_samples, replace=False)
            idx.sort()
            self.images, self.labels = self.images[idx], self.labels[idx]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = Image.fromarray(self.images[i])
        if self.transform:
            img = self.transform(img)
        return img, int(self.labels[i])


# ======================================================================================
# S01 additions: raw-array readers for the cache builders and the external datasets.
# These return plain numpy arrays / file tables (the eval transform is applied later);
# every reader fails with a message that lists what it looked for (layouts differ between
# the public copies of the datasets).
# ======================================================================================
IMG_EXT = ('.png', '.jpg', '.jpeg', '.ppm', '.bmp', '.webp')


def _walk_find(root, filename, max_depth=6):
    """Directories below `root` (inclusive) that contain a file called `filename`."""
    hits = []
    for r, dirs, files in os.walk(root):
        if r[len(root):].count(os.sep) >= max_depth:
            dirs[:] = []
        if filename in files:
            hits.append(r)
    return sorted(hits)


def _unique_dir(root, filename, what):
    """The one folder under `root` holding `filename`. A copy nested inside another hit is the
    same dataset zipped twice (Kaggle mirrors do this: tiny-imagenet-200/tiny-imagenet-200), so only
    the outermost hits count; two unrelated hits are still an error."""
    found = _walk_find(root, filename)
    hits = [h for h in found if not any(q != h and h.startswith(q + os.sep) for q in found)]
    if len(hits) != 1:
        raise config.InputNotFound(f'{what}: expected exactly one folder containing {filename!r} under '
                                   f'{root}, found {hits}')
    return hits[0]


def list_images(root, exts=IMG_EXT):
    """Sorted paths of all image files below root (extension match is case-insensitive)."""
    out = []
    for r, _d, files in os.walk(root):
        out += [os.path.join(r, f) for f in files if f.lower().endswith(tuple(exts))]
    return sorted(out)


def cifar10_test_arrays(root=None):
    """CIFAR-10 test set as uint8 [10000,32,32,3] + labels (torchvision's own arrays)."""
    ds = CIFAR10(root=root or cifar10_root(), train=False, download=False)
    return np.asarray(ds.data), np.asarray(ds.targets, dtype=np.int64)


def load_cifar101(directory):
    """CIFAR-10.1 v6 (data + labels npy) -> uint8 [2000,32,32,3], int64 labels."""
    d = _unique_dir(directory, 'cifar10.1_v6_data.npy', 'CIFAR-10.1')
    x = np.load(os.path.join(d, 'cifar10.1_v6_data.npy'))
    y = np.load(os.path.join(d, 'cifar10.1_v6_labels.npy')).astype(np.int64)
    if x.shape != (2000, 32, 32, 3) or y.shape != (2000,):
        raise ValueError(f'unexpected CIFAR-10.1 shapes {x.shape} {y.shape}')
    return x, y


def load_cifar100_test(root=None):
    """CIFAR-100 test images (uint8 [10000,32,32,3]) and fine labels; labels are only used
    for bookkeeping (CIFAR-100 is an OOD set)."""
    root = root or config.find_input('cifar-100', aliases=('cifar100',))
    d = _unique_dir(root, 'test', 'CIFAR-100')
    with open(os.path.join(d, 'test'), 'rb') as f:
        b = pickle.load(f, encoding='latin1')
    x = np.asarray(b['data']).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(x), np.asarray(b['fine_labels'], dtype=np.int64)


def load_svhn_test(root=None):
    """SVHN test split (26,032 images) -> uint8 [N,32,32,3], labels 0-9."""
    from scipy.io import loadmat
    root = root or config.find_input('svhn')
    # the re-hosted copy is called 'test_32x32 (1).mat' (browser download suffix): accept test_32x32*.mat
    hits = sorted(os.path.join(r, f) for r, _d, fs in os.walk(root) for f in fs
                  if f.startswith('test_32x32') and f.endswith('.mat'))
    if len(hits) != 1:
        raise config.InputNotFound(f'SVHN: expected exactly one test_32x32*.mat under {root}, found {hits}')
    m = loadmat(hits[0])
    x = np.ascontiguousarray(m['X'].transpose(3, 0, 1, 2))
    y = m['y'].reshape(-1).astype(np.int64) % 10
    return x, y


def dtd_image_paths(root=None):
    """All DTD images (5,640) sorted by path."""
    root = root or config.find_input('dtd')
    paths = list_images(root, exts=('.jpg', '.jpeg'))
    if len(paths) != 5640:
        raise ValueError(f'DTD: expected 5640 images under {root}, found {len(paths)}')
    return paths


EXDARK_CLASSES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup', 'Dog', 'Motorbike',
                  'People', 'Table']
EXDARK_LIGHT = ['Low', 'Ambient', 'Object', 'Single', 'Weak', 'Strong', 'Screen', 'Window', 'Shadow', 'Twilight']
EXDARK_TO_CIFAR = {'Boat': 'ship', 'Car': 'automobile', 'Cat': 'cat', 'Dog': 'dog'}


def read_imageclasslist(path):
    """Official ExDark list (Name | Class | Light | In/Out | Train/Val/Test) -> DataFrame with
    class / lighting names added."""
    import pandas as pd
    rows = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5 or not parts[0].lower().endswith(IMG_EXT):
                continue                               # header line or blank
            rows.append((parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
    df = pd.DataFrame(rows, columns=['name', 'class_id', 'light_id', 'inout_id', 'split_id'])
    df['class_name'] = [EXDARK_CLASSES[c - 1] for c in df.class_id]
    df['light_name'] = [EXDARK_LIGHT[c - 1] for c in df.light_id]
    df['inout'] = np.where(df.inout_id == 1, 'indoor', 'outdoor')
    df['split'] = df.split_id.map({1: 'train', 2: 'val', 3: 'test'})
    return df


def exdark_image_index(root=None):
    """lower-case file name -> path for every ExDark image (names are unique)."""
    root = root or config.find_input('exdark', exclude=('tlcnn', 'ext_exdark'))
    idx = {}
    for p in list_images(root):
        k = os.path.basename(p).lower()
        if k in idx:
            raise ValueError(f'ExDark: duplicate file name {k} ({idx[k]} and {p})')
        idx[k] = p
    return idx


STL10_CLASSES = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']


def _stl10_flat_png_test(root):
    """Flat PNG layout (`test_images/test_image_png_<n>.png`) with the labels in a separate CSV/TXT
    (a file whose name mentions test and y/label). Fails loudly, listing the folder, if absent."""
    import re
    import pandas as pd
    pngs = [p for p in list_images(root)
            if p.lower().endswith('.png') and 'test' in os.path.basename(os.path.dirname(p)).lower()
            and re.search(r'(\d+)\.png$', p, re.I)]
    lab_files = [os.path.join(r, f) for r, _d, fs in os.walk(root) for f in fs
                 if f.lower().endswith(('.csv', '.txt')) and 'test' in f.lower()
                 and re.search(r'(^|[_\-.])(y|labels?)([_\-.]|$)', f.lower())]
    if not pngs or not lab_files:
        top = sorted(os.listdir(root))[:20]
        raise config.InputNotFound(
            f'STL-10: neither test_X.bin, test*/<class>/ images, nor flat test PNGs with a test label file '
            f'found under {root} (test PNGs: {len(pngs)}, label files: {lab_files}); top level: {top}')
    num = lambda q: int(re.search(r'(\d+)\.png$', q, re.I).group(1))   # noqa: E731
    pngs.sort(key=num)
    df = pd.read_csv(lab_files[0], header=None if open(lab_files[0]).readline().strip().lstrip('-').isdigit() else 'infer')
    y = df.iloc[:, -1].to_numpy().astype(np.int64)
    if len(y) != len(pngs):
        raise config.InputNotFound(f'STL-10: {len(pngs)} test PNGs but {len(y)} labels in {lab_files[0]}')
    if y.min() == 1 and y.max() == len(STL10_CLASSES):
        y = y - 1                                   # official numbering is 1..10
    if y.min() < 0 or y.max() >= len(STL10_CLASSES):
        raise config.InputNotFound(f'STL-10: label values {y.min()}..{y.max()} are not 0-9 / 1-10')
    x = np.stack([np.array(Image.open(p).convert('RGB').resize((96, 96))) for p in pngs])
    return x, y, list(STL10_CLASSES)


def stl10_test(root=None):
    """STL-10 test images -> (uint8 [N,96,96,3], int labels 0-9 in STL class order, class names).
    Supports the binary release (test_X.bin / test_y.bin) and class-folder image layouts
    (a `test*` folder holding one sub-folder per class)."""
    root = root or config.find_input('stl10')
    bins = _walk_find(root, 'test_X.bin')
    if bins:
        d = bins[0]
        x = np.fromfile(os.path.join(d, 'test_X.bin'), dtype=np.uint8).reshape(-1, 3, 96, 96).transpose(0, 3, 2, 1)
        y = np.fromfile(os.path.join(d, 'test_y.bin'), dtype=np.uint8).astype(np.int64) - 1
        return np.ascontiguousarray(x), y, list(STL10_CLASSES)
    imgs, labels = [], []
    for p in list_images(root):
        parts = p[len(root):].replace(os.sep, '/').split('/')[:-1]
        cls = parts[-1].lower() if parts else ''
        if cls in STL10_CLASSES and any(q.lower().startswith('test') for q in parts[:-1]):
            imgs.append(np.array(Image.open(p).convert('RGB').resize((96, 96))))
            labels.append(STL10_CLASSES.index(cls))
    if not imgs:
        return _stl10_flat_png_test(root)
    return np.stack(imgs), np.asarray(labels, dtype=np.int64), list(STL10_CLASSES)


def tin_layout(root=None):
    """Locate the Tiny-ImageNet-200 folder (the one holding wnids.txt)."""
    root = root or config.find_input('tiny-imagenet', exclude=('tiny-imagenet-c',))
    return _unique_dir(root, 'wnids.txt', 'Tiny-ImageNet')


def tin_wnids(base):
    return [l.strip() for l in open(os.path.join(base, 'wnids.txt')) if l.strip()]


def tin_train_files(base, wnids=None):
    """[(path, wnid)] of the train split (`train/<wnid>/images/*.JPEG`)."""
    out = []
    for w in (wnids or tin_wnids(base)):
        d = os.path.join(base, 'train', w, 'images')
        out += [(os.path.join(d, f), w) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXT)]
    return out


def tin_val_reorg(base):
    """Tiny-IN `val` is one flat folder plus val_annotations.txt; returns [(path, wnid)] sorted by
    file name (the official validation set serves as the Tiny-IN test set)."""
    out = []
    for line in open(os.path.join(base, 'val', 'val_annotations.txt')):
        p = line.split()
        if len(p) >= 2:
            out.append((os.path.join(base, 'val', 'images', p[0]), p[1]))
    return sorted(out)


def tinc_index(root=None):
    """Tiny-ImageNet-C file table: dict (corruption, severity) -> sorted image paths."""
    root = root or config.find_input('tiny-imagenet-c')
    idx = {}
    for corr in sorted(os.listdir(root)):
        cdir = os.path.join(root, corr)
        if not os.path.isdir(cdir):
            continue
        for sev in sorted(os.listdir(cdir)):
            if sev.isdigit():
                idx[(corr, int(sev))] = list_images(os.path.join(cdir, sev))
    return idx


def gtsrb_tables(root=None):
    """(root, train DataFrame, test DataFrame) from Train.csv / Test.csv; columns ClassId and
    Path (relative to root)."""
    import pandas as pd
    root = root or config.find_input('gtsrb', must_contain='Train.csv')
    tr, te = pd.read_csv(os.path.join(root, 'Train.csv')), pd.read_csv(os.path.join(root, 'Test.csv'))
    for name, df in (('Train.csv', tr), ('Test.csv', te)):
        if not {'ClassId', 'Path'} <= set(df.columns):
            raise ValueError(f'GTSRB {name}: columns {list(df.columns)} lack ClassId/Path')
    return root, tr, te


def food101_layout(root=None):
    """(images_dir, meta_dir) of Food-101."""
    root = root or config.find_input('food-101', aliases=('food101',))
    meta = _unique_dir(root, 'classes.txt', 'Food-101')
    images = os.path.join(os.path.dirname(meta), 'images')
    if not os.path.isdir(images):
        raise config.InputNotFound(f'Food-101: no images/ folder next to {meta}')
    return images, meta


def stratified_subset(labels, n, seed):
    """Sorted indices of an n-image subset with class counts proportional to the class
    frequencies (largest-remainder rounding); the choice within a class is a keyed random
    draw (`deterministic_rng('subset', class, seed)`), so the subset is reproducible."""
    from .seeding import deterministic_rng
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    n = min(n, len(labels))
    exact = counts * n / counts.sum()
    take = np.floor(exact).astype(int)
    order = np.argsort(-(exact - take), kind='stable')
    take[order[:n - take.sum()]] += 1
    idx = []
    for c, k in zip(classes, take):
        members = np.flatnonzero(labels == c)
        pick = deterministic_rng('subset', int(c), int(seed)).permutation(len(members))[:k]
        idx.extend(members[pick].tolist())
    return np.asarray(sorted(idx), dtype=np.int64)
