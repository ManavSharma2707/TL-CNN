"""Job implementations for `train` and `import_ckpt` (S02; X1 core grid, X7 long runs).

train       base-recipe CIFAR-10 training (v1 `train_model` semantics, same call order as the
            R00 gate_train job that reproduced phase0 bit for bit) plus logging that never
            influences selection: every epoch the clean test accuracy and the JPEG-q5@128 test
            accuracy go to trajectory.csv; fp16 epoch snapshots for the epochs in `snapshots`.
import_ckpt  phase0 checkpoints (pre + scr of one arch and seed) -> registry rows, no training.

Outputs of a train job (all rows carry job_id, model_id, revcore_sha, seed, n_images):
  <job dir>/models.csv  trajectory.csv  metrics.csv
  <ckpt dir>/<model_id>.pt            slim final file {best_model, model, history, spec, ...}
  <ckpt dir>/<ds>__<arch>__<regime>__s<seed>__ep<e>.pt   fp16 state dict of the epoch-e weights
The per-epoch resume checkpoint (<model_id>__run.pt) is deleted once the job is complete.
"""
import json
import os
import time

import pandas as pd
import torch

from . import config
from .checkpoint import best_state_of, ckpt_path, file_sha256, load_checkpoint
from .corruptions import jpeg
from .data import cifar10_loaders, cifar10_root, subset_train_loader
from .evaluate import evaluate_clean
from .jobs import model_id, phase0_ckpt_name
from .models import build_model, intervene, make_native_input
from .seeding import seed_everything
from .train import train_model
from .transforms import normalize_batch

TRAJ_JPEG_QUALITY = 5
_JPEG_MEMO = {}


def effective_epochs(spec):
    """SMOKE runs 1 epoch (D-020); REVCORE_SMOKE_EPOCHS lets the tests ask for more."""
    if config.SMOKE:
        return int(os.environ.get('REVCORE_SMOKE_EPOCHS', '1'))
    return spec['epochs']


def _identity(ctx, spec, mid, n_images):
    return {'job_id': spec['job_id'], 'model_id': mid, 'revcore_sha': ctx.sha,
            'seed': spec.get('seed'), 'n_images': n_images}


def _write_csv(ctx, name, rows):
    pd.DataFrame(rows).to_csv(os.path.join(ctx.job_dir, name), index=False)
    return name


# ------------------------------------------------------------------ JPEG-q5 test set
def jpeg_q5_test_uint8(raw_loader, quality=TRAJ_JPEG_QUALITY):
    """The JPEG-q5@128 test set as uint8 [N,3,128,128]: the v1 `jpeg()` applied once to the raw
    (Resize146 -> CenterCrop128, [0,1]) test images. It is the same for every epoch and every
    model, so it is computed once per process. The v1 output is exactly k/255 in float32, which
    makes the uint8 round trip lossless; this is asserted batch by batch. (The R01a cache of
    this condition holds the same decoded pixels -- tests/test_cache_roundtrip.py -- so using
    it would give the same numbers; computing it here removes the dependency.)"""
    key = (id(raw_loader.dataset), quality)
    if key in _JPEG_MEMO:
        return _JPEG_MEMO[key]
    xs, ys = [], []
    for x, y in raw_loader:
        xj = jpeg(x, quality=quality)
        u8 = (xj * 255).round().clamp(0, 255).to(torch.uint8)
        if not torch.equal(u8.float() / 255.0, xj):
            raise RuntimeError('jpeg() output is not on the k/255 grid; uint8 storage would change the data')
        xs.append(u8)
        ys.append(y)
    out = (torch.cat(xs), torch.cat(ys))
    _JPEG_MEMO.clear()
    _JPEG_MEMO[key] = out
    return out


@torch.no_grad()
def accuracy_on_uint8(model, images_u8, labels, device, batch=256):
    """Top-1 of `model` on uint8 images (same arithmetic as evaluate_under_corruption)."""
    model.eval()
    correct = 0
    for i in range(0, len(images_u8), batch):
        x = images_u8[i:i + batch].to(device).float() / 255.0
        y = labels[i:i + batch].to(device)
        correct += (model(normalize_batch(x)).argmax(1) == y).sum().item()
    return correct / len(images_u8)


# ------------------------------------------------------------------------------ train
def load_saved_model(arch, model_id_, ckpt_dir, num_classes=10):
    """Best-validation weights of a saved c10 model (this run's ckpt dir or exactly one attached input)."""
    from .evalbank import find_checkpoint
    path = find_checkpoint(model_id_, ckpt_dir)
    if path is None:
        if config.SMOKE:
            print(f'[SMOKE] checkpoint of {model_id_} replaced by a random initialisation (never valid for real runs)', flush=True)
            return build_model(arch, pretrained=False, num_classes=num_classes)
        raise config.InputNotFound(f'checkpoint {model_id_}.pt not found in {ckpt_dir} or under the inputs')
    model = build_model(arch, pretrained=False, num_classes=num_classes)
    if model_id_.split('__')[-1] == 'native':          # F23: native-input control models keep their input convention
        make_native_input(model, arch)
    model.load_state_dict(best_state_of(load_checkpoint(path, map_location='cpu')))
    return model


def _fp16_state(model):
    return {k: (v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu())
            for k, v in model.state_dict().items()}


def train(spec, ctx):
    if spec['dataset'] != 'c10':
        return train_xfer(spec, ctx)
    arch, regime, seed = spec['arch'], spec['regime'], spec['seed']
    variant = spec.get('variant', 'base')
    epochs = effective_epochs(spec)
    mid = model_id(spec['dataset'], arch, regime_code(regime), seed, variant)
    run_name = f'{mid}__run'
    device = ctx.device
    nw = 0 if config.SMOKE else config.NUM_WORKERS

    # same order as gate_train (bit-identical to phase0): seed, loaders, model
    seed_everything(seed)
    data, train_loader, val_loader, test_loader, raw_loader = cifar10_loaders(seed, num_workers=nw)
    n_test = len(data['test'])
    policy = spec['aug']
    jsd_weight = None
    if policy != 'base':
        # X10: the base recipe plus ONE augmentation policy on top (revcore.augment); the loader keeps the 45,000 training
        # indices, batch size, shuffling generator and drop_last, and AugMix runs add the JSD consistency loss
        from . import augment
        train_loader = augment.policy_train_loader(policy, seed, data['train'].indices, cifar10_root(), nw)
        jsd_weight = augment.JSD_WEIGHT if augment.N_VIEWS[policy] == 3 else None
    sub_n, val_every = spec.get('subset_n'), 1
    if sub_n:
        # X13b: a stratified (or, for the v1 protocol, first-n) subset of the training split; the step-matched runs
        # (`steps` in the spec) have many short epochs, so they validate every ceil(epochs / 12) epochs (about every 176 steps,
        # the cadence of the full recipe)
        train_loader = subset_train_loader(data, seed, sub_n, spec.get('subset_seed', 42),
                                           spec.get('subset_mode', 'stratified'), nw)
        if 'steps' in spec:
            val_every = -(-epochs // 12)
    iv = spec.get('intervention')
    lr_groups = None
    if spec.get('start_ckpt'):
        # X8: start from a saved CIFAR-fine-tuned model (best-validation weights), then apply the named intervention (D-007)
        model = load_saved_model(arch, spec['start_ckpt'], ctx.ckpt_dir)
        donor = None
        if iv and 'transplant_from' in iv:
            donor = load_saved_model(arch, iv['transplant_from']['model'], ctx.ckpt_dir)
        model, lr_groups = intervene(model, arch, iv, seed, transplant_model=donor)
    elif regime.startswith('init:'):
        # X14: the backbone of a Tiny-ImageNet-200 pre-training (best-validation weights) with a fresh 10-class head
        from . import xfer
        try:
            model = build_start_model(arch, regime, 10, xfer.XferSources(), ctx.ckpt_dir)
        except config.InputNotFound:
            if not config.SMOKE:
                raise
            print(f'[SMOKE] pre-training checkpoint {regime[5:]} replaced by a random initialisation (never valid for real runs)',
                  flush=True)
            model = build_model(arch, pretrained=False)
    else:
        model = build_model(arch, pretrained=(regime == 'pre'))
        if variant == 'native':                       # F23 control: the pretrained weights see their native [0, 1] input
            make_native_input(model, arch)
    spe = len(train_loader)
    log_traj = spec.get('log_traj', True)
    snap_id = lambda e: model_id(spec['dataset'], arch, regime, seed, f'ep{e}')  # noqa: E731
    snap_epochs = sorted(e for e in spec.get('snapshots', []) if e <= epochs)

    if log_traj:
        jx, jy = jpeg_q5_test_uint8(raw_loader)

    def on_epoch(epoch, mdl, row):
        # logging only: no RNG use, no influence on selection (CLAUDE.md section 2)
        e = epoch + 1
        out = {}
        if log_traj:
            out['test_clean_acc'] = evaluate_clean(mdl, test_loader, device)['top1_acc'] * 100
            out['test_jpeg128_q005_acc'] = accuracy_on_uint8(mdl, jx, jy, device) * 100
        if e in snap_epochs:
            p = ckpt_path(snap_id(e), ctx.ckpt_dir)
            os.makedirs(ctx.ckpt_dir, exist_ok=True)
            torch.save(_fp16_state(mdl), p + '.tmp')
            os.replace(p + '.tmp', p)
        return out

    t0 = time.time()
    model, best_val, hist = train_model(model, train_loader, val_loader, run_name, epochs=epochs, resume=True,
                                        device=device, ckpt_dir=ctx.ckpt_dir, epoch_callback=on_epoch,
                                        stop_check=ctx.should_stop, lr_groups=lr_groups, jsd_weight=jsd_weight,
                                        val_every=val_every)
    train_wall = time.time() - t0

    clean = evaluate_clean(model, test_loader, device)
    if log_traj:
        j5 = accuracy_on_uint8(model, jx, jy, device)
    else:
        j5 = float('nan')
    last_state = {k: v.detach().cpu() for k, v in torch.load(ckpt_path(run_name, ctx.ckpt_dir),
                                                           map_location='cpu', weights_only=False)['model'].items()}
    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}   # model holds best-val weights
    final = ckpt_path(mid, ctx.ckpt_dir)
    torch.save({'best_model': best_state, 'model': last_state, 'epoch': epochs - 1,
                'best_epoch': hist['best_epoch'], 'best_val_acc': best_val, 'metrics_history': hist,
                'model_id': mid, 'spec': spec, 'revcore_sha': ctx.sha}, final + '.tmp')
    os.replace(final + '.tmp', final)
    sha = file_sha256(final)

    ident = lambda: _identity(ctx, spec, mid, n_test)  # noqa: E731
    rows = []
    for k in range(len(hist['epoch'])):
        rows.append({**ident(), 'epoch': k + 1, 'step': (k + 1) * spe, 'lr': hist['lr'][k],
                     'train_loss': hist['train_loss'][k], 'train_acc': hist['train_acc'][k] * 100,
                     'val_acc': hist['val_acc'][k] * 100,
                     'test_clean_acc': hist['test_clean_acc'][k] if log_traj else float('nan'),
                     'test_jpeg128_q005_acc': hist['test_jpeg128_q005_acc'][k] if log_traj else float('nan'),
                     'is_best': k == hist['best_epoch']})
    outputs = [_write_csv(ctx, 'trajectory.csv', rows)]

    base_models = {'dataset': spec['dataset'], 'arch': arch, 'regime': regime, 'seed': seed,
                   'num_classes': 10, 'img_size': spec['img_size'], 'epochs': epochs, 'steps': epochs * spe,
                   'aug': spec['aug'], 'intervention_json': json.dumps(iv or {}, sort_keys=True),
                   'start_ckpt': spec.get('start_ckpt', '') or (regime.split(':', 1)[1] if regime.startswith('init:') else ''),
                   'subset_n': sub_n or 0, 'val_every': val_every}
    mrows = [{**ident(), **base_models, 'variant': variant, 'source': 'trained',
              'ckpt_relpath': os.path.join('ckpt', os.path.basename(final)).replace(os.sep, '/'),
              'ckpt_sha256': sha, 'best_val_acc': best_val * 100, 'best_epoch': hist['best_epoch'] + 1,
              'test_clean_acc': clean['top1_acc'] * 100, 'train_wall_s': round(train_wall, 1)}]
    for e in snap_epochs:
        sp = ckpt_path(snap_id(e), ctx.ckpt_dir)
        mrows.append({**ident(), **base_models, 'model_id': snap_id(e),
                      'variant': f'ep{e}', 'source': 'snapshot',
                      'ckpt_relpath': os.path.join('ckpt', os.path.basename(sp)).replace(os.sep, '/'),
                      'ckpt_sha256': file_sha256(sp), 'best_val_acc': hist['val_acc'][e - 1] * 100,
                      'best_epoch': e, 'epochs': e,
                      'test_clean_acc': hist['test_clean_acc'][e - 1] if log_traj else float('nan'),
                      'train_wall_s': float('nan')})
    outputs.append(_write_csv(ctx, 'models.csv', mrows))
    outputs.append(_write_csv(ctx, 'metrics.csv', [{**ident(), 'best_val_acc': best_val * 100,
                                                    'best_epoch': hist['best_epoch'] + 1,
                                                    'test_clean_top1': clean['top1_acc'] * 100,
                                                    'test_clean_top5': clean['top5_acc'] * 100,
                                                    'test_jpeg128_q005_acc': j5 * 100}]))
    try:
        os.remove(ckpt_path(run_name, ctx.ckpt_dir))        # job complete: the resume file is not needed
    except OSError:
        pass
    summary = {'model_id': mid, 'best_val_acc': best_val * 100, 'best_epoch': hist['best_epoch'] + 1,
               'test_clean_acc': clean['top1_acc'] * 100, 'test_jpeg128_q005_acc': j5 * 100,
               'epochs': epochs, 'ckpt_sha256': sha}
    return summary, outputs


# ------------------------------------------------------------------------ import_ckpt
def import_ckpt(spec, ctx):
    """Phase0 checkpoint pair -> `ckpt/<model_id>.pt` (slim: best_model + model + history) and
    models.csv rows; the clean test accuracy is re-measured here (the full gate is R00)."""
    arch, seed = spec['arch'], spec['seed']
    device = ctx.device
    nw = 0 if config.SMOKE else config.NUM_WORKERS
    data, _tr, _va, test_loader, _raw = cifar10_loaders(seed, num_workers=nw)
    n_test = len(data['test'])
    rows, outputs, summary = [], [], {}
    for regime in ('pretrained', 'scratch'):
        name = phase0_ckpt_name(arch, regime, seed)
        hits = config.find_files(name)
        if len(hits) != 1:
            raise config.InputNotFound(f'expected exactly one {name!r} under inputs, found {hits}')
        src = hits[0]
        ck = load_checkpoint(src, map_location='cpu')
        hist = ck.get('metrics_history')
        if hist and hist.get('val_acc'):
            vals = hist['val_acc']
            best_epoch = int(max(range(len(vals)), key=lambda i: (vals[i], -i)))
            best_val = vals[best_epoch] * 100
        elif config.SMOKE:
            best_epoch, best_val = -1, float('nan')      # smoke stand-ins have no history
        else:
            raise RuntimeError(f'{name}: no metrics_history in the phase0 checkpoint -- not a v1 phase0 file?')
        best = {k: v.detach().cpu() for k, v in best_state_of(ck).items()}
        mdl = build_model(arch, pretrained=False)
        mdl.load_state_dict(best)
        clean = evaluate_clean(mdl.to(device), test_loader, device)
        r = model_id('c10', arch, regime, seed, 'base')
        dst = ckpt_path(r, ctx.ckpt_dir)
        os.makedirs(ctx.ckpt_dir, exist_ok=True)
        torch.save({'best_model': best, 'model': {k: v.detach().cpu() for k, v in ck['model'].items()},
                    'epoch': ck.get('epoch'), 'best_epoch': best_epoch, 'best_val_acc': best_val / 100,
                    'metrics_history': hist, 'model_id': r, 'source_file': name,
                    'source_sha256': file_sha256(src), 'revcore_sha': ctx.sha}, dst + '.tmp')
        os.replace(dst + '.tmp', dst)
        rows.append({**_identity(ctx, spec, r, n_test), 'dataset': 'c10', 'arch': arch,
                     'regime': config.REGIME_SHORT[regime], 'variant': 'base', 'source': 'phase0',
                     'ckpt_relpath': f'ckpt/{os.path.basename(dst)}', 'ckpt_sha256': file_sha256(dst),
                     'num_classes': 10, 'img_size': config.IMG_SIZE, 'epochs': config.EPOCHS,
                     'steps': config.EPOCHS * ((45000 // config.BATCH_SIZE) if not config.SMOKE else 3),
                     'aug': 'base', 'intervention_json': '{}', 'start_ckpt': name,
                     'best_val_acc': best_val, 'best_epoch': best_epoch + 1,
                     'test_clean_acc': clean['top1_acc'] * 100, 'train_wall_s': float('nan'),
                     'source_sha256': file_sha256(src)})
        summary[r] = {'test_clean_acc': clean['top1_acc'] * 100, 'best_val_acc': best_val}
    outputs.append(_write_csv(ctx, 'models.csv', rows))
    return {'imported': summary}, outputs


# ------------------------------------------------------------------ transfer datasets (S04; X6)
TIN_CODES = ('tinstd', 'tinphoto', 'tinphotoho')           # X14 pre-training branches = the variant of the ti pre-training


def regime_code(regime):
    """Model-id code of a training regime: pre / scr, `tinA` for a backbone pre-trained on the Tiny-IN A classes, or
    `tinstd` / `tinphoto` / `tinphotoho` for a Tiny-ImageNet-200 pre-training of X14 (the policy it was trained with)."""
    if regime in ('pre', 'scr'):
        return regime
    src = regime.split(':', 1)[1].split('__')
    if src[0] == 'ta':
        return 'tinA'
    if src[0] == 'ti' and len(src) == 5 and src[4] in TIN_CODES:
        return src[4]
    raise ValueError(f'init regime {regime!r}: the source model must be a Tiny-ImageNet A model (ta__...) or a '
                     f'Tiny-ImageNet-200 pre-training (ti__<arch>__scr__s<seed>__{"|".join(TIN_CODES)})')


def build_start_model(arch, regime, nc, src_sources, ckpt_dir):
    """Model for a transfer run: ImageNet weights (pre), random (scr) or the backbone of a saved pre-training
    (`init:<model_id>`: load its best-validation weights, then swap in a fresh head for `nc` classes)."""
    from . import xfer
    from .evalbank import find_checkpoint
    from .models import replace_head
    if regime == 'pre':
        return build_model(arch, pretrained=True, num_classes=nc)
    if regime == 'scr':
        return build_model(arch, pretrained=False, num_classes=nc)
    src_id = regime.split(':', 1)[1]
    path = find_checkpoint(src_id, ckpt_dir)
    if path is None:
        raise config.InputNotFound(f'pre-training checkpoint {src_id}.pt not found in {ckpt_dir} or under the inputs')
    ck = load_checkpoint(path, map_location='cpu')
    nc_src = ck.get('num_classes') or xfer.num_classes(src_id.split('__')[0], src_sources)
    model = build_model(arch, pretrained=False, num_classes=nc_src)
    model.load_state_dict(best_state_of(ck))
    return replace_head(model, arch, nc)


def train_xfer(spec, ctx):
    """`train` on gt / fd / tb / ti and `pretrain` on ta: the frozen recipe (12 epochs; 30 for the Tiny-IN sets, a
    dataset definition) at the dataset's image size, best-validation selection, test accuracy of the final model where
    the dataset has a test set. Rows carry job_id, model_id, revcore_sha, seed, n_images."""
    from . import xfer
    ds, arch, seed = spec['dataset'], spec['arch'], spec['seed']
    regime = spec.get('regime', 'scr')
    variant = spec.get('variant', 'base')
    epochs = effective_epochs(spec)
    code = regime_code(regime)
    mid = model_id(ds, arch, code, seed, variant)
    run_name = f'{mid}__run'
    device = ctx.device
    xs = xfer.XferSources()
    if config.SMOKE:
        xfer.smoke_indices()
    seed_everything(seed)
    d, train_loader, val_loader, test_loader = xfer.xfer_loaders(ds, seed, xs, policy=spec['aug'])
    model = build_start_model(arch, regime, d.num_classes, xs, ctx.ckpt_dir)
    spe = len(train_loader)
    t0 = time.time()
    model, best_val, hist = train_model(model, train_loader, val_loader, run_name, epochs=epochs, resume=True,
                                        device=device, ckpt_dir=ctx.ckpt_dir, stop_check=ctx.should_stop)
    train_wall = time.time() - t0
    n_test = len(d.test)
    clean = evaluate_clean(model, test_loader, device) if test_loader is not None else None
    last_state = {k: v.detach().cpu() for k, v in torch.load(ckpt_path(run_name, ctx.ckpt_dir), map_location='cpu',
                                                           weights_only=False)['model'].items()}
    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    final = ckpt_path(mid, ctx.ckpt_dir)
    torch.save({'best_model': best_state, 'model': last_state, 'epoch': epochs - 1, 'best_epoch': hist['best_epoch'],
                'best_val_acc': best_val, 'metrics_history': hist, 'model_id': mid, 'spec': spec,
                'num_classes': d.num_classes, 'revcore_sha': ctx.sha}, final + '.tmp')
    os.replace(final + '.tmp', final)
    sha = file_sha256(final)
    ident = lambda: _identity(ctx, spec, mid, n_test)  # noqa: E731
    nan = float('nan')
    rows = [{**ident(), 'epoch': k + 1, 'step': (k + 1) * spe, 'lr': hist['lr'][k], 'train_loss': hist['train_loss'][k],
             'train_acc': hist['train_acc'][k] * 100, 'val_acc': hist['val_acc'][k] * 100, 'test_clean_acc': nan,
             'test_jpeg128_q005_acc': nan, 'is_best': k == hist['best_epoch']} for k in range(len(hist['epoch']))]
    outputs = [_write_csv(ctx, 'trajectory.csv', rows)]
    start = regime.split(':', 1)[1] if regime.startswith('init:') else ''
    test_acc = clean['top1_acc'] * 100 if clean else nan
    mrow = {**ident(), 'dataset': ds, 'arch': arch, 'regime': code, 'seed': seed, 'variant': variant, 'source': 'trained',
            'ckpt_relpath': os.path.join('ckpt', os.path.basename(final)).replace(os.sep, '/'), 'ckpt_sha256': sha,
            'num_classes': d.num_classes, 'img_size': spec['img_size'], 'epochs': epochs, 'steps': epochs * spe,
            'aug': spec['aug'], 'intervention_json': '{}', 'start_ckpt': start, 'best_val_acc': best_val * 100,
            'best_epoch': hist['best_epoch'] + 1, 'test_clean_acc': test_acc, 'train_wall_s': round(train_wall, 1)}
    outputs.append(_write_csv(ctx, 'models.csv', [mrow]))
    outputs.append(_write_csv(ctx, 'metrics.csv', [{**ident(), 'best_val_acc': best_val * 100,
                                                    'best_epoch': hist['best_epoch'] + 1, 'test_clean_top1': test_acc,
                                                    'test_clean_top5': clean['top5_acc'] * 100 if clean else nan,
                                                    'test_jpeg128_q005_acc': nan}]))
    try:
        os.remove(ckpt_path(run_name, ctx.ckpt_dir))
    except OSError:
        pass
    return {'model_id': mid, 'best_val_acc': best_val * 100, 'best_epoch': hist['best_epoch'] + 1,
            'test_clean_acc': None if clean is None else test_acc, 'epochs': epochs, 'ckpt_sha256': sha,
            'num_classes': d.num_classes}, outputs


HANDLERS = {'train': train, 'pretrain': train_xfer, 'import_ckpt': import_ckpt}
