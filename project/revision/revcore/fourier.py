"""Fourier sensitivity heat maps (X9a, S08; fixes v1 defect B3: v1's epsilon calibration hit its cap and the maps were flat).

Basis. U_{i,j}(y, x) = cos(2 pi (i y + j x) / 128), scaled to unit L2 norm over the 128 x 128 image (Yin et al. 2019: the real Fourier
basis element of the spatial frequency (i, j)); (i, j) and (-i, -j) give the same image. A perturbed image is

    x' = clip(x + eps * r_c * U_{i,j}, 0, 1)        x raw [0,1] before normalisation, r_c = +-1 per image and channel,

so eps is the L2 norm of the perturbation of one channel in pixel space ([0,1]); eps = 8 is an amplitude of 8 / 90.5 = 0.088 per
pixel. The signs r are keyed on (i, j, n_images): the same for every model and every eps (paired comparison), independent of any
global RNG state. Images: a fixed class-stratified subset of the test set (`rawsets.test_subset`).

Grids. `full`: (i, j) in {-60, -56, ..., 60}^2 = 961 points, 1,000 images, eps in {4, 8}. `pilot`: {-48, -32, ..., 48}^2 = 49 points,
200 images, eps in {1, 2, 4, 8, 16} (where perturbations become effective). All models of one job (one architecture) see the same
perturbed batch. Forward passes are fp32 under no_grad (no AMP: the maps are accuracy-only, but the bank's numerics are kept).

Outputs per job: heatmaps/<model_id>_eps<e>.npz (err [G,G] error rate, freqs [G]), heatmap_summary.csv (mean error and the error in a
low / mid / high radial band, r = sqrt(i^2 + j^2): low < 16, mid 16..40, high >= 40 cycles per image; clean error on the same images)
and heatmap_radial.csv (mean error in radial bins of width 8).
"""
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from . import config, evalbank, rawsets
from .seeding import deterministic_rng
from .transforms import normalize_batch

SIZE = 128
FULL_FREQS = tuple(range(-60, 61, 4))
PILOT_FREQS = tuple(range(-48, 49, 16))
GRIDS = {'full': {'freqs': FULL_FREQS, 'n_images': 1000, 'eps': (4, 8)},
         'pilot': {'freqs': PILOT_FREQS, 'n_images': 200, 'eps': (1, 2, 4, 8, 16)}}
BANDS = (('low', 0.0, 16.0), ('mid', 16.0, 40.0), ('high', 40.0, float('inf')))
RADIAL_WIDTH = 8.0
SMOKE_FREQS = (-48, -16, 0, 16, 48)           # 25 points that still cover the low, mid and high bands


def fourier_basis(i, j, size=SIZE, dtype=torch.float32):
    """Unit-L2 real Fourier basis image of the frequency (i, j) [size, size]."""
    ax = torch.arange(size, dtype=torch.float64)
    yy, xx = torch.meshgrid(ax, ax, indexing='ij')
    u = torch.cos(2 * math.pi * (i * yy + j * xx) / size)
    return (u / u.norm()).to(dtype)


def keyed_signs(i, j, n, seed=0):
    """+-1 float32 [n, 3]: one sign per image and channel, a pure function of (i, j, n, seed)."""
    rng = deterministic_rng('fourier', int(i), int(j), int(n), int(seed))
    return torch.from_numpy(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n, 3)))


def perturb(x, u, signs, eps):
    """clip(x + eps * r_c * U, 0, 1) for raw x [N,3,H,W], basis u [H,W], signs [N,3]."""
    return (x + float(eps) * signs[:, :, None, None].to(x.device, x.dtype) * u.to(x.device, x.dtype)).clamp(0, 1)


def band_of(r):
    for name, lo, hi in BANDS:
        if lo <= r < hi:
            return name
    raise ValueError(r)


@torch.no_grad()
def n_correct(model, x_norm, y, chunk):
    c = 0
    for k in range(0, len(x_norm), chunk):
        c += int((model(x_norm[k:k + chunk]).argmax(1) == y[k:k + chunk]).sum())
    return c


def sweep(models, x, y, freqs, eps_list, chunk=250, seed=0, log=print):
    """{model_id: {eps: err [G,G] float64}} and {model_id: clean error}. Row index = i (vertical frequency), column = j."""
    dev = x.device
    n, g = len(x), len(freqs)
    err = {m: {e: np.zeros((g, g)) for e in eps_list} for m in models}
    clean = {m: 1.0 - n_correct(mod, normalize_batch(x), y, chunk) / n for m, mod in models.items()}
    t0 = time.time()
    for a, i in enumerate(freqs):
        for b, j in enumerate(freqs):
            u, s = fourier_basis(i, j).to(dev), keyed_signs(i, j, n, seed)
            for e in eps_list:
                xn = normalize_batch(perturb(x, u, s, e))
                for m, mod in models.items():
                    err[m][e][a, b] = 1.0 - n_correct(mod, xn, y, chunk) / n
        if a % 5 == 0 or a == g - 1:
            log(f'  heat map row {a + 1}/{g} ({time.time() - t0:.0f} s)')
    return err, clean


def summarise(err, freqs):
    """(mean error, {band: mean error}, radial profile [(r_lo, r_hi, mean, n_points)]) of one map."""
    ii, jj = np.meshgrid(freqs, freqs, indexing='ij')
    r = np.sqrt(ii.astype(float) ** 2 + jj.astype(float) ** 2)
    bands = {name: float(err[(r >= lo) & (r < hi)].mean()) if ((r >= lo) & (r < hi)).any() else float('nan')
             for name, lo, hi in BANDS}
    edges = np.arange(0.0, r.max() + RADIAL_WIDTH, RADIAL_WIDTH)
    radial = []
    for lo in edges:
        sel = (r >= lo) & (r < lo + RADIAL_WIDTH)
        if sel.any():
            radial.append((float(lo), float(lo + RADIAL_WIDTH), float(err[sel].mean()), int(sel.sum())))
    return float(err.mean()), bands, radial


def heatmap(spec, ctx):
    grid = spec['grid']
    cfg = GRIDS[grid]
    freqs, eps_list = list(cfg['freqs']), list(spec['eps'])
    n_images = spec['n_images']
    if config.SMOKE:
        freqs, n_images = list(SMOKE_FREQS), 32
    x, y, _idx = rawsets.test_subset(n_images)
    model_ids = list(spec['models'])
    if config.SMOKE:
        model_ids = model_ids[:2]
    models = evalbank.load_models(spec['arch'], model_ids, ctx.device, ctx.ckpt_dir)
    x, y = x.to(ctx.device), y.to(ctx.device)
    chunk = 100 if spec['arch'] == 'mobilevit' else 250
    ctx.log(f"heatmap {spec['job_id']}: {spec['arch']} K={len(models)} grid={grid} ({len(freqs)}^2 points) eps={eps_list} "
            f"images={len(x)}")
    err, clean = sweep(models, x, y, freqs, eps_list, chunk=chunk, log=ctx.log)
    os.makedirs(os.path.join(ctx.job_dir, 'heatmaps'), exist_ok=True)
    rows, radial_rows = [], []
    for mid in models:
        info = evalbank.parse_model_id(mid)
        ident = {'job_id': spec['job_id'], 'model_id': mid, 'revcore_sha': ctx.sha, 'seed': info['seed'], 'n_images': len(x)}
        for e in eps_list:
            m, bands, radial = summarise(err[mid][e], freqs)
            np.savez(os.path.join(ctx.job_dir, 'heatmaps', f'{mid}_eps{e}.npz'), err=err[mid][e], freqs=np.array(freqs),
                     eps=e, n_images=len(x), clean_err=clean[mid])
            rows.append({**ident, 'arch': spec['arch'], 'regime': info['regime'], 'grid': grid, 'eps': e, 'mean_err': m,
                         'low_band_err': bands['low'], 'mid_band_err': bands['mid'], 'high_band_err': bands['high'],
                         'clean_err': clean[mid]})
            radial_rows += [{**ident, 'grid': grid, 'eps': e, 'r_lo': lo, 'r_hi': hi, 'mean_err': v, 'n_points': k}
                            for lo, hi, v, k in radial]
    pd.DataFrame(rows).to_csv(os.path.join(ctx.job_dir, 'heatmap_summary.csv'), index=False)
    pd.DataFrame(radial_rows).to_csv(os.path.join(ctx.job_dir, 'heatmap_radial.csv'), index=False)
    outs = ['heatmap_summary.csv', 'heatmap_radial.csv']
    return {'arch': spec['arch'], 'grid': grid, 'models': len(models), 'eps': eps_list, 'points': len(freqs) ** 2,
            'images': len(x), 'mean_err_max_eps': float(np.mean([r['mean_err'] for r in rows if r['eps'] == max(eps_list)]))}, outs


HANDLERS = {'heatmap': heatmap}
