"""Frozen-feature linear probes (X13a, S07): does a representation already carry the compression weakness before any
adaptation to CIFAR-10? (Fixes v1 defect B1: the v1 probe ran on the CIFAR-fine-tuned backbone.)

Job `linprobe` {arch, extractor, seed}:
  extractor  imnet_raw  the raw ImageNet backbone (seed 0)          random     a freshly initialised backbone (init seed)
             imnet_raw_native  MobileViT only: the same weights on the un-normalised [0,1] input they were trained on
             ft_pre / ft_scr  the CIFAR-trained pretrained / scratch model of that seed (v1 setup, labelled as such)
             tin_std / tin_photo / tin_photo_heldout  the Tiny-ImageNet-200 pre-training of that seed (X14), no CIFAR training
Features are the penultimate pooled features of the eval-mode network (BatchNorm uses its running statistics), fp32, on the
eval-geometry images: the 45,000 training images, the 5,000 validation images, and the 10,000 test images clean and under
JPEG q in {5, 10, 30} (@128) and two low-light cells (the bank's own condition datasets, so the cells are the bank's).
The head is a multinomial logistic regression on standardised features (mean / std of the training features), full-batch
L-BFGS in float32 on the device, with an L2 penalty 0.5 * lambda * ||W||^2 chosen on the validation images from
{1e-6, 1e-5, 1e-4, 1e-3, 1e-2} (ties go to the larger lambda).

Outputs: linprobe.csv (one row per cell: clean_train, clean_val, the test conditions) and linprobe_l2.csv (the lambda grid).
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import condsets, config, data
from .checkpoint import best_state_of, load_checkpoint
from .conditions import get as get_condition, ll_id
from .jobs import model_id
from .models import build_model
from .seeding import seed_everything, seed_worker
from .transforms import normalize_batch

L2_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
PROBE_TEST_CONDS = ['clean_test', 'jpeg128_pil420_q005', 'jpeg128_pil420_q010', 'jpeg128_pil420_q030',
                    ll_id(0.25, 0.06), ll_id(0.08, 0.0)]
TIN_EXTRACTORS = {'tin_std': 'tinstd', 'tin_photo': 'tinphoto', 'tin_photo_heldout': 'tinphotoho'}
LBFGS_ITERS = 500


# ------------------------------------------------------------------------------------------- features
def feature_fn(model, arch):
    """f(x_normalised) -> [B, d] penultimate pooled features of an eval-mode model (the input of its last linear layer)."""
    model.eval()
    if arch == 'mobilenetv3':
        return lambda x: torch.flatten(model.avgpool(model.features(x)), 1)
    if arch == 'shufflenetv2':
        def f(x):
            x = model.maxpool(model.conv1(x))
            x = model.conv5(model.stage4(model.stage3(model.stage2(x))))
            return x.mean([2, 3])
        return f
    if arch == 'mobilevit':
        return lambda x: model.forward_head(model.forward_features(x), pre_logits=True)
    raise KeyError(arch)


def last_linear(model, arch):
    """The final linear layer that maps the probed features to the logits (used by the test that the features are right)."""
    if arch == 'mobilenetv3':
        return model.classifier
    if arch == 'shufflenetv2':
        return model.fc
    return model.head.fc


@torch.no_grad()
def extract(fn, dataset, device, device_op=None, batch=256, num_workers=0, norm=normalize_batch):
    """Features [N, d] float32 (cpu) of a dataset that yields (raw [0,1] image tensor, index), in dataset order; the images
    are ImageNet-normalised (the frozen recipe) unless `norm` says otherwise."""
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == 'cuda', worker_init_fn=seed_worker)
    out = []
    for x, _i in loader:
        x = x.to(device, non_blocking=True)
        if device_op is not None:
            x = device_op(x)
        out.append(fn(norm(x)).float().cpu())
    return torch.cat(out)


# ------------------------------------------------------------------------------------------- the head
def fit_logreg(x, y, l2, n_classes=10, max_iter=LBFGS_ITERS):
    """Multinomial logistic regression, full-batch L-BFGS (strong Wolfe), loss = mean CE + 0.5 * l2 * ||W||^2 (bias
    unpenalised). x [N, d] float32 and y [N] on one device. Returns (W [d, C], b [C], final loss)."""
    d = x.shape[1]
    w = torch.zeros(d, n_classes, device=x.device, requires_grad=True)
    b = torch.zeros(n_classes, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-7, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + 0.5 * l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        final = float(F.cross_entropy(x @ w + b, y) + 0.5 * l2 * (w ** 2).sum())
    return w.detach(), b.detach(), final


def accuracy(x, y, w, b):
    with torch.no_grad():
        return float(((x @ w + b).argmax(1) == y).float().mean())


def select_l2(x_tr, y_tr, x_va, y_va, grid=L2_GRID, n_classes=10):
    """(best lambda, (W, b), rows of the grid) -- best validation accuracy, ties -> the larger lambda."""
    best, rows = None, []
    for l2 in grid:
        w, b, loss = fit_logreg(x_tr, y_tr, l2, n_classes)
        va, tr = accuracy(x_va, y_va, w, b), accuracy(x_tr, y_tr, w, b)
        rows.append({'l2': l2, 'val_acc': va, 'train_acc': tr, 'train_loss': loss})
        if best is None or va >= best[0]:
            best = (va, l2, (w, b))
    return best[1], best[2], rows


def standardise(train, *others):
    mu, sd = train.mean(0, keepdim=True), train.std(0, keepdim=True).clamp_min(1e-6)
    return [(t - mu) / sd for t in (train, *others)]


# ------------------------------------------------------------------------------------------- the job
def load_extractor(spec, ctx):
    """(model, model_id-like name, description) of the extractor named by the spec."""
    arch, ex, seed = spec['arch'], spec['extractor'], spec['seed']
    if ex in ('imnet_raw', 'imnet_raw_native'):
        return build_model(arch, pretrained=True), 'imagenet-raw'
    if ex == 'random':
        seed_everything(seed)
        return build_model(arch, pretrained=False), f'random-init-s{seed}'
    if ex in ('ft_pre', 'ft_scr'):
        mid = model_id('c10', arch, ex[3:], seed, 'base')
    else:
        mid = model_id('ti', arch, 'scr', seed, TIN_EXTRACTORS[ex])
    from .evalbank import find_checkpoint
    path = find_checkpoint(mid, ctx.ckpt_dir)
    if path is None:
        if config.SMOKE:
            print(f'[SMOKE] checkpoint of {mid} replaced by a random initialisation (never valid for real runs)', flush=True)
            return build_model(arch, pretrained=False), mid
        raise config.InputNotFound(f'checkpoint {mid}.pt not found in {ctx.ckpt_dir} or under the inputs')
    ck = load_checkpoint(path, map_location='cpu')
    model = build_model(arch, pretrained=False, num_classes=ck.get('num_classes', 10))
    model.load_state_dict(best_state_of(ck))
    return model, mid


def linprobe(spec, ctx):
    from . import bankjobs
    from .config import ARCH_SHORT
    arch, ex, seed, device = spec['arch'], spec['extractor'], spec['seed'], ctx.device
    nw = 0 if config.SMOKE else config.NUM_WORKERS
    t0 = time.time()
    src = condsets.Sources()
    conds = list(PROBE_TEST_CONDS)
    if config.SMOKE:                                    # D-040: only conditions that need no external data
        root = config.cache_dir('c10')
        available = bankjobs.build_smoke_caches(root)
        src = condsets.Sources(cache_c10=root)
        conds = [c for c in conds if get_condition(c).cache == '' or c in available]
    model, source = load_extractor(spec, ctx)
    seed_everything(0)                                  # cudnn flags only: no randomness is drawn below
    fn = feature_fn(model.to(device).eval(), arch)
    # imnet_raw_native: the MobileViT ImageNet weights were trained on [0,1] input (timm cfg mean 0, std 1), while the frozen
    # recipe normalises every model with the ImageNet statistics; this extractor feeds the weights their native input
    norm = (lambda x: x) if ex == 'imnet_raw_native' else normalize_batch
    x_all, y_all = src.cifar10_arrays(train=True)
    train_idx, _val_idx = data.cifar10_split_indices(len(y_all))
    train_idx = np.asarray(train_idx)
    f_tr = extract(fn, condsets.ArrayDataset(x_all[train_idx]), device, num_workers=nw, norm=norm)
    y_tr = torch.as_tensor(y_all[train_idx])
    val = condsets.make_dataset('clean_val', src)
    f_va, y_va = extract(fn, val.dataset, device, val.device_op, num_workers=nw, norm=norm), torch.as_tensor(val.labels)
    tests = {}
    for c in conds:
        cs = condsets.make_dataset(c, src)
        try:
            tests[c] = (extract(fn, cs.dataset, device, cs.device_op, num_workers=nw, norm=norm), torch.as_tensor(cs.labels))
        finally:
            cs.close()
    t_feat = time.time() - t0
    names = ['train', 'val'] + list(tests)
    z = standardise(f_tr, f_va, *[tests[c][0] for c in tests])
    z = [t.to(device) for t in z]
    ytr_d, yva_d = y_tr.to(device), y_va.to(device)
    l2, (w, b), grid = select_l2(z[0], ytr_d, z[1], yva_d)
    mid = f'probe__{ARCH_SHORT[arch]}__{ex}__s{seed}'
    ident = lambda n: {'job_id': spec['job_id'], 'model_id': mid, 'revcore_sha': ctx.sha, 'seed': seed, 'n_images': n}  # noqa: E731
    base = {'arch': arch, 'extractor': ex, 'source': source, 'l2': l2, 'feature_dim': int(f_tr.shape[1])}
    rows = [{**ident(len(y_tr)), **base, 'cond_id': 'clean_train', 'acc': accuracy(z[0], ytr_d, w, b)},
            {**ident(len(y_va)), **base, 'cond_id': 'clean_val', 'acc': accuracy(z[1], yva_d, w, b)}]
    for k, c in enumerate(tests):
        yc = tests[c][1].to(device)
        rows.append({**ident(len(yc)), **base, 'cond_id': c, 'acc': accuracy(z[2 + k], yc, w, b)})
    grid_rows = [{**ident(len(y_tr)), 'arch': arch, 'extractor': ex, **g, 'selected': g['l2'] == l2} for g in grid]
    pd.DataFrame(rows).to_csv(os.path.join(ctx.job_dir, 'linprobe.csv'), index=False)
    pd.DataFrame(grid_rows).to_csv(os.path.join(ctx.job_dir, 'linprobe_l2.csv'), index=False)
    ctx.log(f'linprobe {mid}: d={f_tr.shape[1]} l2={l2} clean test {rows[2]["acc"]:.4f} '
            f'({t_feat:.0f} s features, {time.time() - t0:.0f} s total)')
    return {'model_id': mid, 'extractor': ex, 'l2': l2, 'feature_dim': int(f_tr.shape[1]), 'conditions': len(tests),
            'clean_test_acc': rows[2]['acc'], 'val_acc': rows[1]['acc']}, ['linprobe.csv', 'linprobe_l2.csv']


HANDLERS = {'linprobe': linprobe}
