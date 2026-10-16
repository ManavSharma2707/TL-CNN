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
