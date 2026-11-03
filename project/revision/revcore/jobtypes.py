"""Job implementations for the S00 job types. Each function takes (spec, ctx) and returns
(summary: dict, outputs: list[str]); outputs are paths relative to the job's output dir.
Rows written to CSVs always carry job_id, model_id, revcore_sha, seed, n_images."""
import json
import os
import shutil
import subprocess
import time

import pandas as pd
import torch
import torch.nn as nn

from . import config
from .checkpoint import load_checkpoint, best_state_of, file_sha256, ckpt_path
from .corruptions import jpeg
from .data import cifar10_loaders
from .evaluate import evaluate_clean, evaluate_under_corruption, get_device
from .jobs import model_id
from .models import build_model, export_imagenet_weights
from .seeding import seed_everything
from .train import train_model, TimeBudgetExceeded


def _write_csv(ctx, name, rows):
    path = os.path.join(ctx.job_dir, name)
    pd.DataFrame(rows).to_csv(path, index=False)
    return name


def _base_row(ctx, spec, mid, n_images):
    return {'job_id': spec['job_id'], 'model_id': mid, 'revcore_sha': ctx.sha,
            'seed': spec.get('seed'), 'n_images': n_images}


def _gate_row(base, metric, v1, new, tol):
    diff = abs(new - v1)
    return {**base, 'metric': metric, 'v1_value': v1, 'revcore_value': new, 'abs_diff': diff,
            'tolerance': tol, 'pass': bool(diff <= tol + 1e-9)}


def _find_unique(name):
    hits = config.find_files(name)
    if len(hits) != 1:
        raise config.InputNotFound(f'expected exactly one {name!r} under inputs, found {hits}')
    return hits[0]


def _dev_loaders(ctx, seed):
    nw = 0 if config.SMOKE else config.NUM_WORKERS
    return cifar10_loaders(seed, num_workers=nw)


# ----------------------------------------------------------------------- gate_eval
def gate_eval(spec, ctx):
    """Re-evaluate one phase0 checkpoint with revcore and compare to e0_baseline (v1)."""
    device = ctx.device
    path = _find_unique(spec['ckpt_name'])
    ck = load_checkpoint(path, map_location='cpu')
    model = build_model(spec['arch'], pretrained=False)
    model.load_state_dict(best_state_of(ck))
    model = model.to(device)
    data, _tr, _va, test_loader, raw_loader = _dev_loaders(ctx, spec['seed'])
    n = len(data['test'])
    mid = model_id('c10', spec['arch'], spec['regime'], spec['seed'], 'base')

    def run_once():
        out = {}
        if 'clean_test' in spec['conditions']:
            c = evaluate_clean(model, test_loader, device)
            out['clean_top1'] = c['top1_acc'] * 100
            out['clean_top5'] = c['top5_acc'] * 100
        if 'jpeg_q5' in spec['conditions']:
            out['jpeg_q5_acc'] = evaluate_under_corruption(model, raw_loader, lambda x: jpeg(x, quality=5), device) * 100
        return out

    got = run_once()
    base = _base_row(ctx, spec, mid, n)
    rows = [_gate_row(base, m, spec['expected'][m], got[m], spec['tolerance'])
            for m in got if m in spec['expected']]
    outputs = [_write_csv(ctx, 'gate.csv', rows)]
    summary = {'gate_pass': all(r['pass'] for r in rows), 'checkpoint_sha256': file_sha256(path),
               'clean_top1': got.get('clean_top1'), 'jpeg_q5_acc': got.get('jpeg_q5_acc')}
    if spec.get('reeval'):
        again = run_once()
        eq = all(again[k] == got[k] for k in got)
        drow = [{**base, 'config': f"reeval_{mid}", 'repeat': r, 'best_val_acc': float('nan'),
                 'test_clean_acc': v['clean_top1'], 'test_jpeg_q5_acc': v['jpeg_q5_acc'],
                 'max_abs_weight_diff_vs_repeat0': 0.0} for r, v in enumerate([got, again])]
        outputs.append(_write_csv(ctx, 'determinism.csv', drow))
        summary['reeval_identical'] = eq
        if not eq:
            summary['gate_pass'] = False
    return summary, outputs


# ---------------------------------------------------------------------- gate_train
def _flat_weights(state):
    return torch.cat([v.detach().float().flatten().cpu() for k, v in state.items()
                      if torch.is_floating_point(v)])


def gate_train(spec, ctx):
    """Train one 12-epoch phase0-recipe model and compare with the phase0 seed value; for
    repeat >= 1 also compare final weights with repeat 0 (determinism)."""
    arch, regime, seed, rep = spec['arch'], spec['regime'], spec['seed'], spec['repeat']
    device = ctx.device
    name = f"gate__{arch}__{regime}__s{seed}__r{rep}"
    seed_everything(seed)
    data, train_loader, val_loader, test_loader, raw_loader = _dev_loaders(ctx, seed)
    model = build_model(arch, pretrained=(regime == 'pretrained'))
    epochs = 1 if config.SMOKE else config.EPOCHS
    model, best_val, hist = train_model(model, train_loader, val_loader, name, epochs=epochs,
                                        resume=True, device=device, ckpt_dir=ctx.ckpt_dir,
                                        stop_check=ctx.should_stop)
    clean = evaluate_clean(model, test_loader, device)
    j5 = evaluate_under_corruption(model, raw_loader, lambda x: jpeg(x, quality=5), device)
    n = len(data['test'])
    mid = model_id('c10', arch, regime, seed, f'gate_r{rep}')
    wpath = os.path.join(ctx.ckpt_dir, f'{name}__best.pt')
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, wpath)

    diff = float('nan')
    if rep == 0:
        diff = 0.0
    else:
        ref = os.path.join(ctx.ckpt_dir, f"gate__{arch}__{regime}__s{seed}__r0__best.pt")
        if not os.path.exists(ref):
            hits = config.find_files(os.path.basename(ref))
            ref = hits[0] if hits else None
        if ref is None:
            raise FileNotFoundError('repeat-0 weights not found; run the repeat-0 job first')
        a = torch.load(ref, map_location='cpu', weights_only=True)
        diff = float((_flat_weights(a) - _flat_weights(model.state_dict())).abs().max())

    base = _base_row(ctx, spec, mid, n)
    drow = [{**base, 'config': f'{arch}_{regime}_s{seed}', 'repeat': rep, 'best_val_acc': best_val * 100,
             'best_epoch': hist['best_epoch'], 'test_clean_acc': clean['top1_acc'] * 100,
             'test_jpeg_q5_acc': j5 * 100, 'max_abs_weight_diff_vs_repeat0': diff}]
    outputs = [_write_csv(ctx, 'determinism.csv', drow)]
    tol = spec['tolerances']
    grows = [_gate_row(base, 'clean_top1', spec['expected']['clean_top1'], clean['top1_acc'] * 100, tol['clean_top1']),
             _gate_row(base, 'jpeg_q5_acc', spec['expected']['jpeg_q5_acc'], j5 * 100, tol['jpeg_q5_acc'])]
    outputs.append(_write_csv(ctx, 'gate.csv', grows))
    summary = {'best_val_acc': best_val * 100, 'best_epoch': hist['best_epoch'],
               'test_clean_acc': clean['top1_acc'] * 100, 'test_jpeg_q5_acc': j5 * 100,
               'max_abs_weight_diff_vs_repeat0': diff,
               'gate_pass': all(r['pass'] for r in grows)}
    if rep >= 1:
        summary['bitwise_identical_to_repeat0'] = (diff == 0.0)
    return summary, outputs


# ------------------------------------------------------------------------- timing
def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def _timed_synthetic_epoch(model, device, n_images, src_size, img_size, num_classes, batch=None):
    """fwd+bwd over `n_images` synthetic images (GPU-resident, no loader), AMP like training."""
    batch = batch or (32 if config.SMOKE else config.BATCH_SIZE)
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))
    crit = nn.CrossEntropyLoss()
    steps = max(1, n_images // batch)
    x = torch.rand(batch, 3, src_size, src_size, device=device)
    y = torch.randint(0, num_classes, (batch,), device=device)
    _sync(device)
    t0 = time.time()
    for _ in range(steps):
        xi = x if src_size == img_size else torch.nn.functional.interpolate(
            x, size=(img_size, img_size), mode='bilinear', align_corners=False)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
            loss = crit(model(xi), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    _sync(device)
    return time.time() - t0, steps * batch


def timing(spec, ctx):
    arch, regime = spec['arch'], spec['regime']
    device = ctx.device
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    img = spec.get('img_size', config.IMG_SIZE)
    rows = []

    def row(phase, seconds, images, workers):
        r = _base_row(ctx, spec, model_id('c10', arch, regime, spec.get('seed', 0), 'timing'), images)
        r.update({'arch': arch, 'regime': regime, 'img_size': img, 'phase': phase,
                  'seconds': seconds, 'images': images, 'images_per_s': images / max(seconds, 1e-9),
                  'gpu': gpu, 'workers': workers})
        rows.append(r)

    if spec.get('synthetic'):
        nc = spec.get('num_classes', 10)
        n_img = spec.get('n_images', 4096 if not config.SMOKE else 256)
        src = spec.get('src_size', img)
        model = build_model(arch, pretrained=False) if nc == 10 else _fresh_model(arch, nc)
        _timed_synthetic_epoch(model, device, min(n_img, 512), src, img, nc)  # warm-up
        s, n = _timed_synthetic_epoch(model, device, n_img, src, img, nc)
        row('train_epoch', s, n, 0)
    else:
        seed_everything(0)
        nw = 0 if config.SMOKE else config.NUM_WORKERS
        data, tr, va, te, raw = cifar10_loaders(0, num_workers=nw)
        model = build_model(arch, pretrained=(regime == 'pretrained'))
        name = f"timing__{arch}__{regime}"
        _sync(device)
        t0 = time.time()
        model, _bv, _h = train_model(model, tr, va, name, epochs=spec['epochs'], resume=False,
                                     device=device, ckpt_dir=ctx.ckpt_dir)
        _sync(device)
        row('train_epoch', time.time() - t0, len(tr) * config.BATCH_SIZE * spec['epochs'], nw)
        _sync(device)
        t0 = time.time()
        evaluate_clean(model, te, device)
        _sync(device)
        row('eval_10k', time.time() - t0, len(data['test']), nw)
        t0 = time.time()
        evaluate_under_corruption(model, raw, lambda x: jpeg(x, quality=5), device)
        _sync(device)
        row('bank_cond', time.time() - t0, len(data['test']), nw)
        try:
            os.remove(ckpt_path(name, ctx.ckpt_dir))
        except OSError:
            pass
    outputs = [_write_csv(ctx, 'timing.csv', rows)]
    return {'rows': len(rows), 'train_images_per_s': next(r['images_per_s'] for r in rows if r['phase'] == 'train_epoch')}, outputs


def _fresh_model(arch, num_classes):
    """Randomly-initialised model with a non-CIFAR head (timing only)."""
    from torchvision.models import mobilenet_v3_small, shufflenet_v2_x0_5
    import timm
    if arch == 'mobilenetv3':
        m = mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif arch == 'shufflenetv2':
        m = shufflenet_v2_x0_5(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        m = timm.create_model('mobilevit_xxs', pretrained=False, num_classes=num_classes)
    return m


# ------------------------------------------------------------------- import_check
def import_check(spec, ctx):
    import importlib
    rows, missing = [], []
    for lib in spec['libs']:
        mod, _, feat = lib.partition(':')
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, '__version__', '')
            ok, detail = True, ver
            if mod == 'PIL':
                from PIL import features
                for f in ('jpg', 'webp', 'libjpeg_turbo'):
                    detail += f' {f}={features.check_feature(f) if f=="libjpeg_turbo" else features.version(f)}'
            if mod == 'nltk':
                try:
                    from nltk.corpus import wordnet
                    wordnet.synsets('dog')
                    detail += ' wordnet=available'
                except Exception as e:  # noqa: BLE001
                    detail += f' wordnet=NOT-AVAILABLE ({type(e).__name__}; R01b downloads it)'
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f'{type(e).__name__}: {e}'
            missing.append(lib)
        rows.append({'item': lib, 'ok': ok, 'detail': detail})
    ff = shutil.which('ffmpeg')
    rows.append({'item': 'ffmpeg', 'ok': bool(ff), 'detail': ff or 'not on PATH'})
    if not ff:
        missing.append('ffmpeg')
    else:
        enc = subprocess.run([ff, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
        for e in spec.get('encoders', []):
            present = any(l.split()[1:2] == [e] for l in enc.splitlines() if l.startswith(' V'))
            rows.append({'item': f'ffmpeg encoder {e}', 'ok': present, 'detail': ''})
            if not present:
                missing.append(f'ffmpeg encoder {e}')
    df = pd.DataFrame(rows)
    df.insert(0, 'job_id', spec['job_id'])
    df['revcore_sha'] = ctx.sha
    print(df.to_string(index=False))
    path = os.path.join(ctx.job_dir, 'import_check.csv')
    df.to_csv(path, index=False)
    return {'missing': missing, 'all_present': not missing}, ['import_check.csv']


# ----------------------------------------------------------------- weights_export
def weights_export(spec, ctx):
    """Download the ImageNet weights (internet notebook), write state_dicts + sha256 + tag,
    and prove the exported files rebuild the exact v1 library-download model."""
    if config.SMOKE and os.environ.get('REVCORE_ALLOW_DOWNLOAD') != '1':
        print('[SMOKE] weights_export skipped: needs internet (REVCORE_ALLOW_DOWNLOAD=1)')
        return {'smoke_skipped': 'weights_export needs internet'}, []
    wdir = config.weights_dir()
    os.makedirs(wdir, exist_ok=True)
    manifest, checks = [], []
    for arch in spec['archs']:
        meta = export_imagenet_weights(arch, wdir)
        manifest.append(meta)
        seed_everything(0)
        m_dl = build_model(arch, pretrained=True, source='download')
        seed_everything(0)
        m_fi = build_model(arch, pretrained=True, source='file')
        sd_a, sd_b = m_dl.state_dict(), m_fi.state_dict()
        same = (sd_a.keys() == sd_b.keys()) and all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
        checks.append({'job_id': spec['job_id'], 'model_id': f'imagenet__{arch}', 'revcore_sha': ctx.sha,
                       'seed': 0, 'n_images': 0, 'arch': arch, 'file_matches_library_download': same,
                       'sha256': meta['sha256'], 'tag': meta['tag']})
        if not same:
            raise RuntimeError(f'exported weights for {arch} do not reproduce the library download')
    with open(os.path.join(wdir, 'weights_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    shutil.copy(os.path.join(wdir, 'weights_manifest.json'), os.path.join(ctx.job_dir, 'weights_manifest.json'))
    return {'archs': spec['archs'], 'tags': {m['arch']: m['tag'] for m in manifest}}, \
        [_write_csv(ctx, 'weights_check.csv', checks), 'weights_manifest.json']


def build_cache(spec, ctx):
    """Dispatch a build_cache job to its builder (R01a: cachebuild, R01b: extbuild)."""
    from . import cachebuild, extbuild
    table = {**cachebuild.HANDLERS, **extbuild.HANDLERS}
    return table[spec['cache']](spec, ctx)


HANDLERS = {
    'gate_eval': gate_eval,
    'gate_train': gate_train,
    'timing': timing,
    'import_check': import_check,
    'weights_export': weights_export,
    'build_cache': build_cache,
}


def _register_train_handlers():
    from . import trainjobs
    HANDLERS.update(trainjobs.HANDLERS)


def _register_bank_handlers():
    from . import bankjobs
    HANDLERS.update(bankjobs.HANDLERS)


def _register_layerwise_handlers():
    from . import layerwise
    HANDLERS.update(layerwise.HANDLERS)


def _register_linprobe_handlers():
    from . import linprobe
    HANDLERS.update(linprobe.HANDLERS)


def _register_s08_handlers():
    from . import fourier, reprjobs, shapebias
    for m in (fourier, shapebias, reprjobs):
        HANDLERS.update(m.HANDLERS)


def _register_a01_handlers():
    from . import a01jobs
    HANDLERS.update(a01jobs.HANDLERS)


_register_train_handlers()
_register_bank_handlers()
_register_a01_handlers()
_register_layerwise_handlers()
_register_linprobe_handlers()
_register_s08_handlers()
