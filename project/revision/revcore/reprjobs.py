"""Representation re-measurement of X16 (S08): the `repr` job.

what = 'cka_pair'  debiased linear CKA (unbiased HSIC, float64 Gram matrices) between the layers of model pairs of one
                   architecture on 2,000 test images (the same fixed class-stratified subset for every job): the contrast pairs
                   (pre_s, scr_s) for every seed s and the controls (pre_s, pre_s') and (scr_s, scr_s') for every pair of seeds,
                   which calibrate what a "low" CKA means. Layers = the stage outputs (+ every Conv2d of MobileNetV3), as in X8.
                   Outputs repr.csv (arch, pair_type, model_a, model_b, layer, depth, cka_debiased) and repr_variance.csv.
what = 'db'        Davies-Bouldin index of the penultimate embeddings of each model for 5,000 test images, on the raw embeddings
                   and on their 2-D t-SNE (PCA to 50 dimensions first, perplexity 30, fixed seed, Barnes-Hut). The t-SNE value is
                   secondary (it depends on the embedding procedure). Outputs db.csv (model_id, space, db_index, n).
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config, evalbank, linprobe, probes, rawsets
from .layerwise import _depths, _kind
from .trainjobs import _identity, _write_csv

CKA_IMAGES = 2000
DB_IMAGES = 5000
TSNE_SEED = 0
PCA_DIMS = 50
SMOKE_IMAGES = 40


class _Raw(Dataset):
    """(raw image, index) pairs over a tensor, the form `linprobe.extract` expects."""

    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i


def pair_table(model_ids):
    """[(model_a, model_b, pair_type)]: (pre_s, scr_s) for every seed present in both regimes, then (pre_s, pre_s') and
    (scr_s, scr_s') for every pair of seeds s < s' (in the order of the model list)."""
    by = {'pre': {}, 'scr': {}}
    for m in model_ids:
        info = evalbank.parse_model_id(m)
        if info['regime'] not in by or info['variant'] != 'base':
            raise ValueError(f'{m}: cka_pair compares base pre / scr models')
        by[info['regime']][info['seed']] = m
    seeds = [s for s in by['pre'] if s in by['scr']]
    out = [(by['pre'][s], by['scr'][s], 'pre_scr') for s in seeds]
    for reg in ('pre', 'scr'):
        ss = list(by[reg])
        out += [(by[reg][a], by[reg][b], f'{reg}_{reg}') for i, a in enumerate(ss) for b in ss[i + 1:]]
    return out


def repr_job(spec, ctx):
    arch, what, device = spec['arch'], spec['what'], ctx.device
    ids = list(spec['models'])
    if config.SMOKE:
        ids = ids[:4]
    n = SMOKE_IMAGES if config.SMOKE else (CKA_IMAGES if what == 'cka_pair' else DB_IMAGES)
    x, y, _idx = rawsets.test_subset(n)
    models = evalbank.load_models(arch, ids, device, ctx.ckpt_dir)
    t0 = time.time()
    if what == 'cka_pair':
        table = pair_table(ids)
        res, var, order = probes.cka_matrix(models, arch, x, [(a, b) for a, b, _t in table], device)
        depth = _depths(order)
        rows = []
        for a, b, ptype in table:
            ident = {'job_id': spec['job_id'], 'model_id': f'{a}~{b}', 'revcore_sha': ctx.sha,
                     'seed': evalbank.parse_model_id(a)['seed'], 'n_images': len(x)}
            rows += [{**ident, 'arch': arch, 'pair_type': ptype, 'model_a': a, 'model_b': b, 'layer': k,
                      'kind': _kind(arch, k), 'depth': depth[k], 'cka_debiased': res[(a, b)][k]} for k in order]
        vrows = []
        for m in ids:
            ident = _identity(ctx, spec, m, len(x)) | {'seed': evalbank.parse_model_id(m)['seed']}
            vrows += [{**ident, 'arch': arch, 'layer': k, 'depth': depth[k], 'variance': var[m][k],
                       'low_variance': bool(var[m][k] < probes.VARIANCE_FLOOR)} for k in order]
        outs = [_write_csv(ctx, 'repr.csv', rows), _write_csv(ctx, 'repr_variance.csv', vrows)]
        ctx.log(f"repr {spec['job_id']}: {len(table)} pairs x {len(order)} layers on {len(x)} images ({time.time() - t0:.0f} s)")
        valid = [r['cka_debiased'] for r in rows if np.isfinite(r['cka_debiased'])]
        return {'what': what, 'pairs': len(table), 'layers': len(order), 'cka_cells': len(rows),
                'mean_cka': float(np.mean(valid)) if valid else float('nan')}, outs
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import davies_bouldin_score
    labels = y.numpy()
    rows = []
    for mid, model in models.items():
        info = evalbank.parse_model_id(mid)
        f = linprobe.extract(linprobe.feature_fn(model, arch), _Raw(x), device, num_workers=0).numpy().astype(np.float64)
        db_raw = float(davies_bouldin_score(f, labels))
        k = min(PCA_DIMS, f.shape[1], len(f) - 1)
        z = PCA(n_components=k, random_state=TSNE_SEED).fit_transform(f)
        perplexity = float(min(30, max(2, (len(f) - 1) // 3)))
        emb = TSNE(n_components=2, perplexity=perplexity, init='pca', random_state=TSNE_SEED, n_jobs=-1).fit_transform(z)
        db_tsne = float(davies_bouldin_score(emb, labels))
        ident = {'job_id': spec['job_id'], 'model_id': mid, 'revcore_sha': ctx.sha, 'seed': info['seed'], 'n_images': len(x)}
        rows += [{**ident, 'arch': arch, 'regime': info['regime'], 'space': 'raw', 'db_index': db_raw, 'n': len(x),
                  'feature_dim': int(f.shape[1])},
                 {**ident, 'arch': arch, 'regime': info['regime'], 'space': 'tsne', 'db_index': db_tsne, 'n': len(x),
                  'feature_dim': int(f.shape[1])}]
        ctx.log(f'  db {mid}: raw {db_raw:.3f} tsne {db_tsne:.3f} ({time.time() - t0:.0f} s)')
    out = _write_csv(ctx, 'db.csv', rows)
    return {'what': what, 'models': len(models), 'images': len(x),
            'mean_db_raw': float(np.mean([r['db_index'] for r in rows if r['space'] == 'raw']))}, [out]


HANDLERS = {'repr': repr_job}
