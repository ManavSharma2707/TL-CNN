"""CIFAR-10-C / Tiny-ImageNet-C .npy loaders. Stratified subsampling (when
n_samples < full set) is seeded via np.random.RandomState(seed) at construction time --
deterministic and independent of ambient global RNG state."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.config import CIFAR10C_CORRUPTIONS


class CIFAR10C(Dataset):
    """One corruption type at one severity level (1-5). `.npy` arrays are shape
    (50000, 32, 32, 3) uint8; severity s occupies indices [(s-1)*10000 : s*10000]."""

    def __init__(self, root: str, corruption_name: str, severity: int, transform=None,
                 n_samples: Optional[int] = None, seed: int = 0):
        assert 1 <= severity <= 5
        images = np.load(os.path.join(root, f"{corruption_name}.npy"))
        labels = np.load(os.path.join(root, "labels.npy"))
        lo, hi = (severity - 1) * 10000, severity * 10000
        self.images = images[lo:hi]
        self.labels = labels[lo:hi]
        self.indices = np.arange(lo, hi)
        if n_samples is not None and n_samples < len(self.images):
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(self.images), n_samples, replace=False)
            idx.sort()
            self.images, self.labels = self.images[idx], self.labels[idx]
            self.indices = self.indices[idx]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img = Image.fromarray(self.images[i])
        if self.transform:
            img = self.transform(img)
        return img, int(self.labels[i])


class TinyImageNetC(Dataset):
    """Tiny-ImageNet-C ships as a directory tree: <root>/<corruption>/<severity>/<wnid>/*.JPEG
    (mirrors the ImageFolder layout Hendrycks' release uses), unlike CIFAR-10-C's flat
    .npy arrays. `class_to_idx` should match the Tiny-ImageNet train ImageFolder's
    mapping so labels line up with a model trained on it."""

    def __init__(self, root: str, corruption_name: str, severity: int,
                 class_to_idx: dict[str, int], transform=None,
                 n_samples: Optional[int] = None, seed: int = 0):
        assert 1 <= severity <= 5
        class_dir = os.path.join(root, corruption_name, str(severity))
        self.samples: list[tuple[str, int]] = []
        for wnid in sorted(os.listdir(class_dir)):
            if wnid not in class_to_idx:
                continue
            wnid_dir = os.path.join(class_dir, wnid)
            for fname in sorted(os.listdir(wnid_dir)):
                self.samples.append((os.path.join(wnid_dir, fname), class_to_idx[wnid]))
        if n_samples is not None and n_samples < len(self.samples):
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(self.samples), n_samples, replace=False)
            idx.sort()
            self.samples = [self.samples[i] for i in idx]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
