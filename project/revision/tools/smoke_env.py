"""Build a self-made smoke environment: synthetic CIFAR-10, 18 random phase0-format
checkpoints, tiny synthetic stand-ins for the R01b external datasets, and the env vars that
make revcore run in REVCORE_SMOKE=1 mode.
Used by tests/test_jobs_smoke.py and tools/check_selfcontained.py.

usage (library): env = make_smoke_env(tmp_dir) -> dict of environment variables
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)


def make_smoke_env(base, repo_on_path=True):
    """Creates <base>/input (cifar + phase0 + external dirs) and <base>/work; returns env vars
    dict. Imports revcore from the repo only to *create* the fake data; the notebook run itself
    never needs the repo."""
    if repo_on_path and REV not in sys.path:
        sys.path.insert(0, REV)
    from revcore import data, models, config
    ARCHS, REGIMES = config.ARCHS, config.REGIMES

    inp = os.path.join(base, 'input')
    cifar = os.path.join(inp, 'cifar-10-smoke')
    data.make_synthetic_cifar10(cifar, n_train=1024, n_test=256, seed=0)
    ph = os.path.join(inp, 'phase0-smoke')
    os.makedirs(ph, exist_ok=True)
    for arch in ARCHS:
        for regime in REGIMES:
            for seed in (42, 123, 2026):
                torch.manual_seed(seed)
                m = models.build_model(arch, pretrained=False)
                torch.save({'best_model': m.state_dict(), 'model': m.state_dict(), 'epoch': 11},
                           os.path.join(ph, f'base_{arch}_{regime}_{seed}.pt'))
    make_ext_smoke_datasets(inp)
    return {'REVCORE_SMOKE': '1', 'REVCORE_INPUT': inp, 'REVCORE_WORK': os.path.join(base, 'work')}


def _png(path, h, w, rng):
    import numpy as np
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(rng.randint(0, 255, (h, w, 3)).astype(np.uint8)).save(path)


def make_ext_smoke_datasets(inp):
    """Tiny synthetic stand-ins (public folder layouts) for the R01b external datasets."""
    import numpy as np
    rng = np.random.RandomState(0)
    nl = chr(10)
    # --- Tiny-ImageNet-200 (24 real ImageNet wnids so WordNet can place them)
    import timm.data
    wnids = list(timm.data.ImageNetInfo().label_names())[:24]
    tin = os.path.join(inp, 'tiny-imagenet-smoke', 'tiny-imagenet-200')
    os.makedirs(os.path.join(tin, 'val'), exist_ok=True)
    open(os.path.join(tin, 'wnids.txt'), 'w').write(nl.join(wnids) + nl)
    open(os.path.join(tin, 'words.txt'), 'w').write(nl.join(f'{w}\tclass {w}' for w in wnids) + nl)
    ann = []
    for w in wnids:
        for k in range(3):
            _png(os.path.join(tin, 'train', w, 'images', f'{w}_{k}.JPEG'), 64, 64, rng)
        _png(os.path.join(tin, 'val', 'images', f'val_{w}.JPEG'), 64, 64, rng)
        ann.append(f'val_{w}.JPEG\t{w}\t0\t0\t63\t63')
    open(os.path.join(tin, 'val', 'val_annotations.txt'), 'w').write(nl.join(ann) + nl)
    # --- Food-101
    food = os.path.join(inp, 'food-101-smoke', 'food-101')
    classes = ['apple_pie', 'pizza', 'hot_dog', 'baby_back_ribs', 'caesar_salad', 'ice_cream', 'donuts', 'waffles']
    os.makedirs(os.path.join(food, 'meta'), exist_ok=True)
    tr, te = [], []
    for c in classes:
        for k in range(6):
            _png(os.path.join(food, 'images', c, f'{1000 + k}.jpg'), 120, 140, rng)
            (tr if k < 4 else te).append(f'{c}/{1000 + k}')
    for name, items in (('classes', classes), ('train', tr), ('test', te)):
        open(os.path.join(food, 'meta', f'{name}.txt'), 'w').write(nl.join(items) + nl)
    # --- GTSRB
    gt = os.path.join(inp, 'gtsrb-smoke')
    rows_tr, rows_te = [], []
    for c in range(5):
        for k in range(8):
            rel = f'Train/{c}/{c:05d}_{k // 4:05d}_{k % 4:05d}.png'
            _png(os.path.join(gt, rel), 40, 40, rng)
            rows_tr.append(f'40,40,5,5,35,35,{c},{rel}')
    for k in range(20):
        rel = f'Test/{k:05d}.png'
        _png(os.path.join(gt, rel), 44, 44, rng)
        rows_te.append(f'44,44,5,5,39,39,{k % 5},{rel}')
    head = 'Width,Height,Roi.X1,Roi.Y1,Roi.X2,Roi.Y2,ClassId,Path' + nl
    open(os.path.join(gt, 'Train.csv'), 'w').write(head + nl.join(rows_tr) + nl)
    open(os.path.join(gt, 'Test.csv'), 'w').write(head + nl.join(rows_te) + nl)
    # --- ExDark + annotation list (class ids: Bicycle 1, Boat 2, Car 5, Cat 6, Dog 9)
    ex = os.path.join(inp, 'exdark-smoke', 'ExDark')
    lines = ['Name | Class | Light | In/Out | Train/Val/Test']
    for cid, cname in {2: 'Boat', 5: 'Car', 6: 'Cat', 9: 'Dog', 1: 'Bicycle'}.items():
        for k in range(5):
            nm = f'2015_{cid:02d}{k:03d}.png'
            _png(os.path.join(ex, cname, nm), 60, 80, rng)
            lines.append(f'{nm} {cid} {1 + (k % 10)} {1 + (k % 2)} {1 + (k % 3)}')
    ic = os.path.join(inp, 'imageclasslist-smoke')
    os.makedirs(ic, exist_ok=True)
    open(os.path.join(ic, 'imageclasslist.txt'), 'w').write(nl.join(lines) + nl)
    # --- STL-10 binary release (10 images per class)
    st = os.path.join(inp, 'stl10-smoke', 'stl10_binary')
    os.makedirs(st, exist_ok=True)
    rng.randint(0, 255, (100, 3, 96, 96)).astype(np.uint8).tofile(os.path.join(st, 'test_X.bin'))
    np.repeat(np.arange(1, 11), 10).astype(np.uint8).tofile(os.path.join(st, 'test_y.bin'))
