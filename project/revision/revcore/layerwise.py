"""Job implementations of the layer-wise experiments (S05; X8c stitching, X8d layer probes, X8f CKA under JPEG fine-tuning).
The interventions of X8a / X8b / X8e are `train` jobs (trainjobs.py) built from models.intervene.

stitch         front stages of one model -> trainable 1x1 conv + BN -> back stages + head of another (models.Stitched). Only the
               stitch layer trains (2 epochs, base recipe, best-validation selection). Saves a checkpoint whose weights are the
               whole Stitched state (kind 'stitched'), so the bank can rebuild it without the donors.
probe_layers   one `what` (rdelta | cka_jpeg | gratings | band) for several models of one architecture, 2,000 fixed test images.
cka_ft         pre_s fine-tuned for 12 epochs with p=0.5 JPEG q~U[5,20] on top of the base recipe, then per-layer debiased CKA
               between the original and the fine-tuned model on 2,000 validation images.

Rows of every CSV carry job_id, model_id, revcore_sha, seed, n_images.
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from torch.utils.data import Subset

from . import config, probes
from .checkpoint import ckpt_path, file_sha256
from .corruptions import jpeg
from .data import CIFAR10, cifar10_loaders, cifar10_root, load_cifar10, make_dataloader, stratified_subset
from .evaluate import evaluate_clean
from .jobs import model_id, stitch_model_id
from .models import Stitched, make_native_input, raw_imagenet_backbone
from .seeding import seed_everything
from .train import train_model
from .trainjobs import _identity, _write_csv, effective_epochs, load_saved_model
from .transforms import build_transforms

PROBE_IMAGES_SEED = 0          # fixed image subset of the probes (keyed stratified draw, seed-independent)


def _nw():
    return 0 if config.SMOKE else config.NUM_WORKERS


def _depths(order):
    """layer -> depth in [0, 1] by hook-firing order."""
    n = max(len(order) - 1, 1)
    return {k: i / n for i, k in enumerate(order)}


def _kind(arch, name):
    from .models import STAGE_NAMES
    return 'stage' if name in STAGE_NAMES[arch] else 'conv'


# ------------------------------------------------------------------------------ stitch
def stitch(spec, ctx):
    arch, cut, seed = spec['arch'], spec['cut'], spec['seed']
    epochs = effective_epochs(spec)
    mid = stitch_model_id(arch, spec['front'], spec['back'], cut)
    run_name = f'{mid}__run'
    device = ctx.device
    seed_everything(seed)
    data, train_loader, val_loader, test_loader, _raw = cifar10_loaders(seed, num_workers=_nw())
    n_test = len(data['test'])
    front = (raw_imagenet_backbone(arch) if spec['front'] in ('imagenet', 'imagenet_native')
             else load_saved_model(arch, spec['front'], ctx.ckpt_dir))
    back = load_saved_model(arch, spec['back'], ctx.ckpt_dir)
    model = Stitched(front, back, arch, cut, front_native=spec['front'] == 'imagenet_native')
    del front, back
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(not n.startswith('stitch.') for n in trainable):
        raise RuntimeError(f'only the stitch layer may train, got {trainable[:5]}')
    t0 = time.time()
    model, best_val, hist = train_model(model, train_loader, val_loader, run_name, epochs=epochs, resume=True,
                                        device=device, ckpt_dir=ctx.ckpt_dir, stop_check=ctx.should_stop)
    wall = time.time() - t0
    clean = evaluate_clean(model, test_loader, device)
    final = ckpt_path(mid, ctx.ckpt_dir)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({'best_model': state, 'kind': 'stitched', 'arch': arch, 'cut': cut, 'front_nc': model.front_nc, 'front_native': model.front_native,
                'front': spec['front'], 'back': spec['back'], 'best_epoch': hist['best_epoch'], 'best_val_acc': best_val,
                'metrics_history': hist, 'model_id': mid, 'spec': spec, 'revcore_sha': ctx.sha}, final + '.tmp')
    os.replace(final + '.tmp', final)
    ident = _identity(ctx, spec, mid, n_test)
    row = {**ident, 'dataset': 'c10', 'arch': arch, 'regime': 'stch', 'variant': mid.split('__')[4], 'source': 'stitched',
           'front': spec['front'], 'back': spec['back'], 'cut': cut, 'epochs': epochs,
           'ckpt_relpath': f'ckpt/{os.path.basename(final)}', 'ckpt_sha256': file_sha256(final),
           'best_val_acc': best_val * 100, 'best_epoch': hist['best_epoch'] + 1,
           'test_clean_acc': clean['top1_acc'] * 100, 'train_wall_s': round(wall, 1)}
    outputs = [_write_csv(ctx, 'models.csv', [row])]
    outputs.append(_write_csv(ctx, 'metrics.csv', [{**ident, 'best_val_acc': best_val * 100,
                                                    'best_epoch': hist['best_epoch'] + 1,
                                                    'test_clean_top1': clean['top1_acc'] * 100,
                                                    'test_clean_top5': clean['top5_acc'] * 100}]))
    try:
        os.remove(ckpt_path(run_name, ctx.ckpt_dir))
    except OSError:
        pass
    return {'model_id': mid, 'best_val_acc': best_val * 100, 'test_clean_acc': clean['top1_acc'] * 100,
            'trainable_params': int(sum(p.numel() for p in model.parameters() if p.requires_grad))}, outputs


# ------------------------------------------------------------------------------ images
def _raw_test_images(n, seed=PROBE_IMAGES_SEED):
    """n fixed raw [0,1] 128-px test images (Resize146 -> CenterCrop128), a keyed stratified subset."""
    data = load_cifar10(cifar10_root(), config.IMG_SIZE)
    ds = data['test_raw']
    idx = stratified_subset(np.asarray(ds.targets), n, seed)
    x = torch.stack([ds[int(i)][0] for i in idx])
    return x, idx


def _raw_val_images(n, seed=PROBE_IMAGES_SEED):
    """n fixed raw validation images of the v1 split (never test images)."""
    root = cifar10_root()
    data = load_cifar10(root, config.IMG_SIZE)
    val_idx = np.asarray(data['val'].indices)
    _t, _e, raw_t = build_transforms(config.IMG_SIZE)
    full = CIFAR10(root=root, train=True, download=False, transform=raw_t)
    labels = np.asarray(full.targets)[val_idx]
    sel = stratified_subset(labels, n, seed)
    x = torch.stack([full[int(val_idx[i])][0] for i in sel])
    return x, val_idx[sel]


# ------------------------------------------------------------------------------ probe_layers
def _load_probe_model(arch, mid, ctx):
    if mid == 'imagenet':
        return raw_imagenet_backbone(arch), f'imagenet__{arch}', -1, 'raw'
    if mid == 'imagenet_native':                      # F23: the same weights on the un-normalised input they were trained on
        return make_native_input(raw_imagenet_backbone(arch), arch), f'imagenet_native__{arch}', -1, 'raw_native'
    p = mid.split('__')
    return load_saved_model(arch, mid, ctx.ckpt_dir), mid, int(p[3][1:]), p[2]


def probe_layers(spec, ctx):
    arch, what, device = spec['arch'], spec['what'], ctx.device
    n_req = 64 if config.SMOKE and spec['n_images'] > 64 else spec['n_images']
    models = spec['models'][:2] if config.SMOKE else spec['models']
    base = {'rdelta': probes.jpeg_specs, 'cka_jpeg': probes.jpeg_specs, 'band': probes.band_specs}
    if what != 'gratings':
        x_raw, _idx = _raw_test_images(n_req)
        variants = probes.make_variants(x_raw, base[what]())
        n_img = len(x_raw)
    else:
        x_raw, variants, n_img = None, None, len(probes.GRATING_FREQS) * probes.GRATING_ORIENTATIONS * probes.GRATING_PHASES
    rows, var_rows, hfi_rows = [], [], []
    for mid in models:
        model, mname, seed, regime = _load_probe_model(arch, mid, ctx)
        model = model.to(device).eval()
        ident = {'job_id': spec['job_id'], 'model_id': mname, 'revcore_sha': ctx.sha, 'seed': seed, 'n_images': n_img,
                 'arch': arch, 'regime': regime}
        if what in ('rdelta', 'band'):
            res, var, order = probes.rdelta_layers(model, arch, x_raw, variants, device)
        elif what == 'cka_jpeg':
            res, var, order = probes.cka_layers(model, arch, x_raw, variants, device)
        else:
            resp, baseline, order = probes.grating_response(model, arch, device)
        depth = _depths(order)
        if what == 'gratings':
            for layer in order:
                for f, r in resp[layer].items():
                    rows.append({**ident, 'layer': layer, 'kind': _kind(arch, layer), 'depth': depth[layer], 'freq': f,
                                 'response': r, 'baseline': baseline[layer]})
                hfi_rows.append({**ident, 'layer': layer, 'kind': _kind(arch, layer), 'depth': depth[layer],
                                 'hfi': probes.hfi(resp[layer]), 'baseline': baseline[layer]})
        else:
            for vname, per_layer in res.items():
                for layer in order:
                    v = per_layer[layer]
                    r = {**ident, 'layer': layer, 'kind': _kind(arch, layer), 'depth': depth[layer], 'variant': vname}
                    r.update(v if isinstance(v, dict) else {'cka': v})
                    rows.append(r)
            for layer in order:
                var_rows.append({**ident, 'layer': layer, 'kind': _kind(arch, layer), 'depth': depth[layer],
                                 'variance': var[layer], 'low_variance': bool(var[layer] < probes.VARIANCE_FLOOR)})
        del model
    names = {'rdelta': 'probe_rdelta.csv', 'cka_jpeg': 'probe_cka_jpeg.csv', 'band': 'probe_band.csv',
             'gratings': 'probe_gratings.csv'}
    outputs = [_write_csv(ctx, names[what], rows)]
    if what == 'gratings':
        outputs.append(_write_csv(ctx, 'probe_hfi.csv', hfi_rows))
    else:
        outputs.append(_write_csv(ctx, f'probe_variance_{what}.csv', var_rows))
    low = sum(r['low_variance'] for r in var_rows)
    return {'what': what, 'models': len(models), 'rows': len(rows), 'n_images': n_img, 'low_variance_layers': int(low)}, outputs


# ------------------------------------------------------------------------------ cka_ft
class RandomJPEG:
    """With probability p, JPEG-compress a raw [3,H,W] tensor at an integer quality drawn from U[lo, hi] (applied before
    normalisation, on top of the base recipe). Uses the (per-worker seeded) torch RNG."""

    def __init__(self, p=0.5, lo=5, hi=20):
        self.p, self.lo, self.hi = p, lo, hi

    def __call__(self, x):
        if float(torch.rand(1)) < self.p:
            q = int(torch.randint(self.lo, self.hi + 1, (1,)))
            return jpeg(x.unsqueeze(0), quality=q)[0]
        return x


def jpeg_train_transform(img_size, p=0.5, lo=5, hi=20):
    from .config import IMAGENET_MEAN, IMAGENET_STD
    return T.Compose([T.Resize(img_size), T.RandomResizedCrop(img_size, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1), T.ToTensor(),
                      RandomJPEG(p, lo, hi), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def cka_ft(spec, ctx):
    arch, seed, device = spec['arch'], spec['seed'], ctx.device
    epochs = effective_epochs({'epochs': spec.get('epochs', 12)})
    start_id = model_id('c10', arch, 'pre', seed, 'base')
    mid = model_id('c10', arch, 'pre', seed, 'jpegft')
    run_name = f'{mid}__run'
    seed_everything(seed)
    data, _tr, val_loader, test_loader, _raw = cifar10_loaders(seed, num_workers=_nw())
    n_test = len(data['test'])
    root = cifar10_root()
    full = CIFAR10(root=root, train=True, download=False, transform=jpeg_train_transform(config.IMG_SIZE))
    train_loader = make_dataloader(Subset(full, data['train'].indices), config.BATCH_SIZE, True, _nw(), seed, drop_last=True)
    orig = load_saved_model(arch, start_id, ctx.ckpt_dir)
    model = load_saved_model(arch, start_id, ctx.ckpt_dir)
    t0 = time.time()
    model, best_val, hist = train_model(model, train_loader, val_loader, run_name, epochs=epochs, resume=True,
                                        device=device, ckpt_dir=ctx.ckpt_dir, stop_check=ctx.should_stop)
    wall = time.time() - t0
    clean = evaluate_clean(model, test_loader, device)
    final = ckpt_path(mid, ctx.ckpt_dir)
    torch.save({'best_model': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'best_epoch': hist['best_epoch'],
                'best_val_acc': best_val, 'metrics_history': hist, 'model_id': mid, 'spec': spec,
                'revcore_sha': ctx.sha}, final + '.tmp')
    os.replace(final + '.tmp', final)
    n_req = 64 if config.SMOKE else 2000
    x_val, _vidx = _raw_val_images(n_req)
    orig, model = orig.to(device), model.to(device)
    cka, var, order = probes.cka_between_models(orig, model, arch, x_val, device)
    depth = _depths(order)
    ident = _identity(ctx, spec, mid, len(x_val))
    rows = []
    for layer in order:
        low = bool(min(var[layer]) < probes.VARIANCE_FLOOR)
        rows.append({**ident, 'arch': arch, 'layer': layer, 'kind': _kind(arch, layer), 'depth': depth[layer],
                     'cka': cka[layer], 'var_original': var[layer][0], 'var_finetuned': var[layer][1], 'low_variance': low})
    outputs = [_write_csv(ctx, 'cka_ft.csv', rows)]
    mrow = {**_identity(ctx, spec, mid, n_test), 'dataset': 'c10', 'arch': arch, 'regime': 'pre', 'variant': 'jpegft',
            'source': 'trained', 'start_ckpt': start_id, 'epochs': epochs, 'aug': 'base+jpeg(p=0.5,q~U[5,20])',
            'ckpt_relpath': f'ckpt/{os.path.basename(final)}', 'ckpt_sha256': file_sha256(final),
            'best_val_acc': best_val * 100, 'best_epoch': hist['best_epoch'] + 1,
            'test_clean_acc': clean['top1_acc'] * 100, 'train_wall_s': round(wall, 1)}
    outputs.append(_write_csv(ctx, 'models.csv', [mrow]))
    try:
        os.remove(ckpt_path(run_name, ctx.ckpt_dir))
    except OSError:
        pass
    valid = [r for r in rows if not r['low_variance'] and np.isfinite(r['cka'])]
    most = sorted(valid, key=lambda r: r['cka'])[:3]
    return {'model_id': mid, 'best_val_acc': best_val * 100, 'test_clean_acc': clean['top1_acc'] * 100,
            'layers': len(rows), 'excluded_low_variance': sum(r['low_variance'] for r in rows),
            'most_changed': [(r['layer'], round(r['cka'], 4)) for r in most]}, outputs


HANDLERS = {'stitch': stitch, 'probe_layers': probe_layers, 'cka_ft': cka_ft}
