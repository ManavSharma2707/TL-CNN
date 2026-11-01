"""Fixed, class-stratified subsets of the CIFAR-10 test set as raw [0,1] tensors in the evaluation geometry
(Resize 146 -> CenterCrop 128, before normalisation), shared by the S08 jobs (heat maps, cue-conflict content, CKA, Davies-Bouldin).

`test_subset(n)` is a pure function of (n, seed): the stratified draw of `data.stratified_subset` (keyed per class), returned in
ascending test-index order. n larger than the test set returns the whole set (SMOKE).
"""
import numpy as np
import torch

from . import condsets, data

SUBSET_SEED = 0


def test_arrays(sources=None):
    """(uint8 [10000,32,32,3], int64 labels) of the CIFAR-10 test set."""
    return (sources or condsets.Sources()).cifar10_arrays(train=False)


def to_raw(images_u8):
    """uint8 [N,32,32,3] -> float32 [N,3,128,128] in [0,1], through the evaluation geometry of the bank (`ArrayDataset`)."""
    ds = condsets.ArrayDataset(images_u8)
    return torch.stack([ds[i][0] for i in range(len(ds))])


def test_subset(n, seed=SUBSET_SEED, sources=None):
    """(x [n,3,128,128] float32, y int64 [n], test indices int64 [n]) of a stratified subset of the test set."""
    x, y = test_arrays(sources)
    idx = np.asarray(data.stratified_subset(y, n, seed), dtype=np.int64)
    return to_raw(x[idx]), torch.as_tensor(y[idx]), idx
