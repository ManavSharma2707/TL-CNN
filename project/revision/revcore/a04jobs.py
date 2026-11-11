"""Image-level part of analyses A04 / A05 (S13 / S14 follow-up): hierarchical (seed x image) bootstrap of arbitrary paired model contrasts, from the logit
banks of any number of attached datasets (CPU only). Job type `a01`, `what = contrast`.

A job lists
  metrics  [{name, kind, ...}]   kind `acc`: mean accuracy (percent) over `conds`; kind `ce`: mean over `groups` (one list of conditions per corruption) of
                                 1 - mean accuracy (fractions: mCE); kind `ratio`: mean accuracy over `num` / mean accuracy over `den` (relative retention)
  pairs    [{name, a, b, family, metrics?}]  `a`, `b`: lists of model ids of equal length, paired by position (same fine-tuning seed); `metrics`: names to compute
                                 (default all)
Every model is located in whichever attached bank dataset holds it (`<dataset>/bank/<arch>/<cond>.npz`, several datasets may hold files of the same
condition: the model lists decide). Accuracy comes from the stored argmax `pred`. One seed resample and one image resample (same indices for every model,
condition and arm of an image set) serve every metric and pair: B = 2,000 replicates (the secondary families of X2.5); percentile 95 % intervals of both
arms and of the difference a - b. Output `a04_contrast.csv`: job_id, model_id (`agg__contrast`), revcore_sha, seed, n_images, arch, pair, family, a_label, b_label,
metric, mean_a, mean_b, mean_diff, hboot_lo, hboot_hi, a_lo, a_hi, b_lo, b_hi, B, n_seeds.
SMOKE: synthetic banks (160 images) for the models and conditions of the job, written to the working bank dir.
"""
import os

import numpy as np
import pandas as pd

from . import config, evalbank, stats
from .a01jobs import _arms, _write
from .seeding import deterministic_rng

WHATS = ('contrast',)
B_CONTRAST = 2000
SMOKE_N = 160


# ---------------------------------------------------------------------------------------------- spec helpers
def spec_conditions(spec):
    conds = []
    for m in spec['metrics']:
        if m['kind'] == 'acc':
            conds += m['conds']
        elif m['kind'] == 'ce':
            conds += [c for g in m['groups'] for c in g]
        elif m['kind'] == 'ratio':
            conds += m['num'] + m['den']
    return sorted(set(conds))


def spec_models(spec):
    return sorted({m for p in spec['pairs'] for m in p['a'] + p['b']})


def validate_spec(job):
    """raises ValueError for a malformed contrast job (used by jobs.validate_job)."""
    names = set()
    for m in job.get('metrics', []):
        if m.get('kind') not in ('acc', 'ce', 'ratio') or 'name' not in m:
            raise ValueError(f"job {job.get('job_id')!r}: bad metric {m!r}")
        if m['kind'] == 'acc' and not m.get('conds'):
            raise ValueError(f"job {job.get('job_id')!r}: metric {m['name']!r} has no conds")
        if m['kind'] == 'ce' and not m.get('groups'):
            raise ValueError(f"job {job.get('job_id')!r}: metric {m['name']!r} has no groups")
        if m['kind'] == 'ratio' and not (m.get('num') and m.get('den')):
            raise ValueError(f"job {job.get('job_id')!r}: metric {m['name']!r} needs num and den")
        names.add(m['name'])
    if not job.get('metrics') or not job.get('pairs'):
        raise ValueError(f"job {job.get('job_id')!r}: a contrast job needs metrics and pairs")
    for p in job['pairs']:
        if len(p.get('a', [])) != len(p.get('b', [])) or len(p['a']) < 2:
            raise ValueError(f"job {job.get('job_id')!r}: pair {p.get('name')!r}: arms must have the same length >= 2")
        bad = set(p.get('metrics') or []) - names
        if bad:
            raise ValueError(f"job {job.get('job_id')!r}: pair {p.get('name')!r} names unknown metrics {sorted(bad)}")


# ------------------------------------------------------------------------------------------------- the banks
_MODELS = {}


def _models_of(path):
    if path not in _MODELS:
        z = np.load(path, allow_pickle=False)
        _MODELS[path] = [str(m) for m in z['model_ids']]
    return _MODELS[path]


def bank_index(arch):
    """{cond: [paths]} of every bank file of `arch` in the working dir and in every attached input (several datasets may hold the same condition)."""
    idx = {}
    roots = [config.bank_dir()]
    base = config.input_root()
    if os.path.isdir(base):
        for root, dirs, files in os.walk(base):
            if root[len(base):].count(os.sep) >= 7:
                dirs[:] = []
                continue
            if os.path.basename(root) == arch and os.path.basename(os.path.dirname(root)) == 'bank':
                roots.append(os.path.dirname(root))
    seen = set()
    for r in roots:
        d = os.path.join(r, arch)
        if not os.path.isdir(d) or d in seen:
            continue
        seen.add(d)
        for f in os.listdir(d):
            if f.endswith('.npz') and not f.endswith('.tmp.npz') and not f.startswith(evalbank.MCDROP_PREFIX):
                idx.setdefault(f[:-4], []).append(os.path.join(d, f))
    return idx


def load_pred(index, cond, model_ids):
    """(pred [M, N] int64 in the order of `model_ids`, labels [N]) of one condition; models are taken from whichever files hold them."""
    if cond not in index:
        raise config.InputNotFound(f'no bank file for condition {cond!r} in the working dir or the attached inputs')
    pred = np.empty((len(model_ids), 0), dtype=np.int64)
    out, labels, remaining = {}, None, list(model_ids)
    for path in index[cond]:
        mids = _models_of(path)
        take = [m for m in remaining if m in mids]
        if not take:
            continue
        z = np.load(path, allow_pickle=False)
        p, lab = z['pred'].astype(np.int64), z['labels'].astype(np.int64)
        if labels is None:
            labels = lab
        elif not np.array_equal(labels, lab):
            raise evalbank.BankError(f'{cond}: labels differ between the bank files that hold the models')
        for m in take:
            out[m] = p[mids.index(m)]
        remaining = [m for m in remaining if m not in out]
        if not remaining:
            break
    if remaining:
        raise config.InputNotFound(f'condition {cond!r}: {len(remaining)} models not found in any attached bank, e.g. {remaining[:3]}')
    return np.stack([out[m] for m in model_ids]), labels


def check_inputs(spec):
    """preflight: every condition of the job exists and every model is found in some file of it; returns a short summary."""
    arch = spec['arch']
    index = bank_index(arch)
    models = spec_models(spec)
    for cond in spec_conditions(spec):
        if cond not in index:
            raise config.InputNotFound(f'{arch}: no bank file for condition {cond!r}')
        have = set()
        for p in index[cond]:
            have |= set(_models_of(p))
        miss = [m for m in models if m not in have]
        if miss:
            raise config.InputNotFound(f'{arch}/{cond}: {len(miss)} of {len(models)} models missing, e.g. {miss[:3]}')
    return f'{arch}: {len(spec_conditions(spec))} conditions, {len(models)} models'


# --------------------------------------------------------------------------------------------------- the job
def _value(metric, get):
    """metric value from `get(cond)` (arrays with a leading model axis, optional trailing replicate axis); accuracy in percent, CE as fractions."""
    if metric['kind'] == 'acc':
        return np.mean([get(c) for c in metric['conds']], axis=0) * 100.0
    if metric['kind'] == 'ce':
        return np.mean([1.0 - np.mean([get(c) for c in g], axis=0) for g in metric['groups']], axis=0)
    return np.mean([get(c) for c in metric['num']], axis=0) / np.mean([get(c) for c in metric['den']], axis=0)


def job_contrast(spec, ctx):
    arch = spec['arch']
    B = int(spec.get('B', B_CONTRAST if not config.SMOKE else 40))
    index = bank_index(arch)
    models = spec_models(spec)
    mi = {m: i for i, m in enumerate(models)}
    conds = spec_conditions(spec)
    preds, labels_of = {}, {}
    for c in conds:
        p, lab = load_pred(index, c, models)
        preds[c], labels_of[c] = p, lab
    ctx.log(f'  contrast {spec["job_id"]}: {len(models)} models x {len(conds)} conditions, {len(spec["pairs"])} pairs, B={B}')
    by_n = {}
    for c in conds:
        by_n.setdefault(len(labels_of[c]), []).append(c)
    point, reps = {}, {}
    for n, cs in sorted(by_n.items()):
        correct = np.stack([(preds[c] == labels_of[c][None]).astype(np.float32) for c in cs], axis=1)           # [M, U, N]
        rng = deterministic_rng('a04_contrast', arch, spec['job_id'], n, B)
        counts = stats.image_counts(rng, n, B)
        rep = stats.image_boot_mean(correct, counts)                                                          # [M, U, B]
        for u, c in enumerate(cs):
            point[c], reps[c] = correct[:, u].mean(-1), rep[:, u]
        ctx.log(f'  image bootstrap done for {len(cs)} conditions with {n} images')
    for m in spec['metrics']:                                                                                   # a metric must not mix image sets
        if len({len(labels_of[c]) for c in spec_conditions({'metrics': [m]})}) > 1:
            raise evalbank.BankError(f'metric {m["name"]!r} mixes conditions with different image counts')
    pt_metric = {m['name']: _value(m, point.__getitem__) for m in spec['metrics']}                              # [M]
    rep_metric = {m['name']: _value(m, reps.__getitem__) for m in spec['metrics']}                              # [M, B]
    scache, rows = {}, []
    for p in spec['pairs']:
        S = len(p['a'])
        if S not in scache:
            scache[S] = stats.seed_counts(deterministic_rng('a04_contrast_seeds', arch, spec['job_id'], S, B), S, B)
        ia, ib = [mi[m] for m in p['a']], [mi[m] for m in p['b']]
        for m in spec['metrics']:
            if p.get('metrics') and m['name'] not in p['metrics']:
                continue
            nm = m['name']
            r = _arms(pt_metric[nm][ia], pt_metric[nm][ib], rep_metric[nm][ia], rep_metric[nm][ib], scache[S])
            n_img = len(labels_of[spec_conditions({'metrics': [m]})[0]])
            rows.append({'job_id': spec['job_id'], 'model_id': 'agg__contrast', 'revcore_sha': ctx.sha, 'seed': float('nan'), 'n_images': n_img, 'arch': arch,
                         'pair': p['name'], 'family': p.get('family', ''), 'a_label': p.get('a_label', ''), 'b_label': p.get('b_label', ''), 'metric': nm,
                         'mean_a': r['mean_pre'], 'mean_b': r['mean_scr'], 'mean_diff': r['mean_diff'], 'hboot_lo': r['hboot_lo'], 'hboot_hi': r['hboot_hi'],
                         'a_lo': r['pre_lo'], 'a_hi': r['pre_hi'], 'b_lo': r['scr_lo'], 'b_hi': r['scr_hi'], 'B': B, 'n_seeds': S})
    return {'arch': arch, 'models': len(models), 'conditions': len(conds), 'pairs': len(spec['pairs']), 'rows': len(rows), 'B': B}, [_write(ctx, 'a04_contrast.csv', rows)]


# ------------------------------------------------------------------------------------------------------ smoke
def smoke_bank(spec):
    arch = spec['arch']
    models = spec_models(spec)
    rng = np.random.default_rng(23)
    labels = rng.integers(0, 10, SMOKE_N)
    for cond in spec_conditions(spec):
        logits = np.empty((len(models), SMOKE_N, 10), dtype=np.float32)
        for k, m in enumerate(models):
            margin = 3.0 if '__pre__' in m else 2.0
            logits[k] = rng.normal(0, 1.0, (SMOKE_N, 10)) + margin * np.eye(10)[labels]
        evalbank.write_bank_file(evalbank.bank_file(arch, cond), logits.astype(np.float16), logits.argmax(-1), models, labels, np.arange(SMOKE_N),
                                 {'cond_id': cond, 'smoke': True})


def run(spec, ctx):
    if config.SMOKE:
        smoke_bank(spec)
    return job_contrast(spec, ctx)
