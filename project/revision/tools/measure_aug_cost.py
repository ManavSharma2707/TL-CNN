"""Measure the data-loader cost of every X10 policy on this machine's CPU (S06 step 3).

usage: python tools/measure_aug_cost.py [--n 1536] [--workers 4] [--out results/merged/aug_cost.csv]

Training is loader-bound (R00: ~600 img/s with 2 workers against 3,600+ img/s of GPU work), so the cost of a policy is its
extra CPU time per sample. For the base recipe and every policy this script pushes the same real-sized samples
(CIFAR-10-format synthetic images, resized to 128 px like the training set) through the same DataLoader (`workers` worker
processes, batch 256) and reports images per second. `aug_cost_factor` = base images/s / policy images/s on this machine:
the ratio carries over to the Kaggle CPU, the absolute speed does not. The AugMix views also cost GPU time (three forward
passes); `tools/budget.py` takes the larger of the loader time and the GPU time.
"""
import argparse
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from revcore import augment, config, data, seeding  # noqa: E402


def measure(loader, n_batches):
    it = iter(loader)
    next(it)                                       # worker start-up and the first batch are not timed
    t0, n = time.time(), 0
    for _ in range(n_batches):
        batch = next(it)
        n += batch[-1].shape[0]
    return n / (time.time() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=11264, help='synthetic training images (44 batches of 256)')
    ap.add_argument('--batches', type=int, default=20)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--passes', type=int, default=3, help='interleaved passes over all loaders; the best pass counts')
    ap.add_argument('--out', default=os.path.join(REV, 'results', 'merged', 'aug_cost.csv'))
    a = ap.parse_args(argv)
    config.SMOKE = True                            # synthetic CIFAR-10, stand-in fractals
    base = tempfile.mkdtemp(prefix='augcost_')
    root = data.make_synthetic_cifar10(os.path.join(base, 'c10'), n_train=a.n, n_test=256, seed=0)
    seeding.seed_everything(0)
    d = data.load_cifar10(root, 128, val_split=256)
    idx = d['train'].indices
    rows = []
    loaders = {'base': data.make_dataloader(d['train'], config.BATCH_SIZE, True, a.workers, 0, drop_last=True)}
    for name in augment.POLICIES:
        # the fractal cache is replaced by stand-in fractals in SMOKE; their number does not change the per-sample cost
        loaders[name] = augment.policy_train_loader(name, 0, idx, root, a.workers)
    ips = {k: 0.0 for k in loaders}
    for _ in range(a.passes):                      # interleaved passes: machine load drifts, the best pass is the least disturbed
        for k, ld in loaders.items():
            ips[k] = max(ips[k], measure(ld, a.batches))
    for name, v in ips.items():
        rows.append({'policy': name, 'images_per_s': round(v, 1), 'aug_cost_factor': round(ips['base'] / v, 3),
                     'workers': a.workers, 'cpus': os.cpu_count(), 'torch': torch.__version__,
                     'n_batches': a.batches, 'passes': a.passes})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    print(f'wrote {a.out}')
    return df


if __name__ == '__main__':
    main()
