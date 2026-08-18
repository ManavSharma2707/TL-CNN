"""CIFAR-10, CIFAR-100, Tiny-ImageNet, ExDark, SVHN, DTD loaders.

Deliberately keeps the CIFAR-10 recipe byte-for-byte identical to the original
notebook (Context/CLAUDE.md invariant 3): resize -> RandomResizedCrop(0.8,1.0) ->
hflip -> ColorJitter(0.4,0.4,0.4,0.1) for train; resize(256/224 ratio) -> center crop
for eval. New datasets (Tiny-ImageNet etc.) reuse the SAME transform builders so the
"one variable changes" discipline (invariant 1) holds across experiments.
"""
from __future__ import annotations

import os
import shutil
from typing import Optional

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from PIL import Image

from src.config import IMAGENET_MEAN, IMAGENET_STD
from src.utils.seeding import seed_worker


def build_transforms(img_size: int):
    train_transform = T.Compose([
        T.Resize(img_size),
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_resize = int(img_size * 256 / 224)
    test_transform = T.Compose([
        T.Resize(eval_resize),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    raw_test_transform = T.Compose([
        T.Resize(eval_resize),
        T.CenterCrop(img_size),
        T.ToTensor(),
    ])
    return train_transform, test_transform, raw_test_transform


def normalize_batch(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def make_dataloader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int,
                     seed: int, drop_last: bool = False) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=drop_last,
        worker_init_fn=seed_worker, generator=g,
    )


def load_cifar10(root: str, img_size: int, val_split: int, val_split_seed: int):
    """root: parent directory containing cifar-10-batches-py/."""
    train_t, test_t, raw_t = build_transforms(img_size)
    train_full = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=train_t)
    test = torchvision.datasets.CIFAR10(root=root, train=False, download=False, transform=test_t)
    test_raw = torchvision.datasets.CIFAR10(root=root, train=False, download=False, transform=raw_t)

    g = torch.Generator().manual_seed(val_split_seed)
    n_val = val_split
    n_train = len(train_full) - n_val
    train_subset, val_idx = random_split(train_full, [n_train, n_val], generator=g)

    train_full_eval = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=test_t)
    val_subset = Subset(train_full_eval, val_idx.indices)

    return {
        "train": train_subset,
        "val": val_subset,
        "test": test,
        "test_raw": test_raw,
        "classes": train_full.classes,
        "train_indices": train_subset.indices,
    }


def load_cifar100(root: str, img_size: int):
    _, test_t, _ = build_transforms(img_size)
    test = torchvision.datasets.CIFAR100(root=root, train=False, download=False, transform=test_t)
    return test


def reorganize_svhn(root: str, working_dir: str) -> str:
    """torchvision.datasets.SVHN requires the file literally named `test_32x32.mat`
    (and `train_32x32.mat`) under `root`, checked against a hardcoded MD5. The Kaggle
    upload of this dataset (kaggle_orch, E5 manual dataset) landed with a Kaggle
    duplicate-upload suffix -- `test_32x32 (1).mat` instead of `test_32x32.mat` -- which
    torchvision won't recognise. /kaggle/input is read-only, so this symlinks (falling
    back to a copy) whichever `test_32x32*.mat` / `train_32x32*.mat` file it finds into
    a canonically-named file under `working_dir`, mirroring
    `reorganize_tiny_imagenet_val`'s approach to the same class of Kaggle-mount-layout
    mismatch. Idempotent: a no-op if the canonical names already exist."""
    dst_dir = os.path.join(working_dir, "svhn-reorganized")
    os.makedirs(dst_dir, exist_ok=True)

    for canonical in ("test_32x32.mat", "train_32x32.mat"):
        dst_path = os.path.join(dst_dir, canonical)
        if os.path.exists(dst_path):
            continue
        stem = canonical.replace(".mat", "")
        candidates = sorted(
            f for f in os.listdir(root)
            if f.startswith(stem) and f.endswith(".mat")
        )
        if not candidates:
            continue  # let SVHN's own integrity check raise a clear error downstream
        src_path = os.path.join(root, candidates[0])
        try:
            os.symlink(src_path, dst_path)
        except OSError:
            shutil.copyfile(src_path, dst_path)
    return dst_dir


def load_svhn(root: str, img_size: int, working_dir: str | None = None):
    """`working_dir` (e.g. /kaggle/working) is required if `root`'s SVHN .mat files
    don't already use torchvision's exact expected filenames -- see reorganize_svhn."""
    _, test_t, _ = build_transforms(img_size)
    resolved_root = reorganize_svhn(root, working_dir) if working_dir else root
    return torchvision.datasets.SVHN(root=resolved_root, split="test", download=False, transform=test_t)


def load_dtd(root: str, img_size: int):
    _, test_t, _ = build_transforms(img_size)
    return torchvision.datasets.DTD(root=root, split="test", download=False, transform=test_t)


TINY_IMAGENET_NUM_CLASSES = 200


def reorganize_tiny_imagenet_val(root: str, working_dir: str) -> str:
    """The Tiny-ImageNet `val/` split ships as a flat folder of images plus
    val_annotations.txt. torchvision.ImageFolder needs val/<wnid>/*.JPEG. /kaggle/input
    is read-only, so we build the reorganised copy under `working_dir` (via symlinks,
    not copies, to avoid duplicating ~10k images) and cache it -- re-running this
    function is a no-op if the cache already has the right file count."""
    src_val_dir = os.path.join(root, "val")
    annotations_path = os.path.join(src_val_dir, "val_annotations.txt")
    dst_val_dir = os.path.join(working_dir, "tiny-imagenet-val-reorganized")

    if os.path.isdir(dst_val_dir):
        n_existing = sum(len(files) for _, _, files in os.walk(dst_val_dir))
        n_expected = sum(1 for _ in open(annotations_path)) if os.path.exists(annotations_path) else 0
        if n_existing >= n_expected > 0:
            return dst_val_dir
        shutil.rmtree(dst_val_dir)

    os.makedirs(dst_val_dir, exist_ok=True)
    img_to_wnid = {}
    with open(annotations_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            img_to_wnid[parts[0]] = parts[1]

    images_dir = os.path.join(src_val_dir, "images")
    for img_name, wnid in img_to_wnid.items():
        wnid_dir = os.path.join(dst_val_dir, wnid)
        os.makedirs(wnid_dir, exist_ok=True)
        src_path = os.path.join(images_dir, img_name)
        dst_path = os.path.join(wnid_dir, img_name)
        if not os.path.exists(dst_path):
            try:
                os.symlink(src_path, dst_path)
            except OSError:
                shutil.copyfile(src_path, dst_path)
    return dst_val_dir


def load_tiny_imagenet(root: str, working_dir: str, img_size: int):
    train_t, test_t, raw_t = build_transforms(img_size)
    train = torchvision.datasets.ImageFolder(os.path.join(root, "train"), transform=train_t)
    val_dir = reorganize_tiny_imagenet_val(root, working_dir)
    test = torchvision.datasets.ImageFolder(val_dir, transform=test_t)
    test_raw = torchvision.datasets.ImageFolder(val_dir, transform=raw_t)
    return {"train": train, "test": test, "test_raw": test_raw, "classes": train.classes}


# E9: ExDark -> CIFAR-10 4-class mapping
EXDARK_TO_CIFAR10 = {
    "Boat": "ship",
    "Car": "automobile",
    "Cat": "cat",
    "Dog": "dog",
}


class ExDarkFourClass(Dataset):
    """Restricts ExDark to the 4 classes that map onto CIFAR-10 (E9). Expects the
    standard ExDark layout: <root>/<ClassName>/<image files>."""

    def __init__(self, root: str, cifar10_classes: list[str], transform=None):
        self.transform = transform
        self.cifar10_classes = cifar10_classes
        self.samples: list[tuple[str, int]] = []
        for exdark_name, cifar_name in EXDARK_TO_CIFAR10.items():
            class_dir = os.path.join(root, exdark_name)
            if not os.path.isdir(class_dir):
                continue
            label = cifar10_classes.index(cifar_name)
            for fname in sorted(os.listdir(class_dir)):
                fpath = os.path.join(class_dir, fname)
                if os.path.isfile(fpath):
                    self.samples.append((fpath, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
