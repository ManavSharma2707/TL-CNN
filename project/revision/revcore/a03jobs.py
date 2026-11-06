"""Image-level part of analysis A03 / X11 (S12): calibration remedies on a like-for-like basis, from the core logit bank of ONE
architecture (CPU only). Job type `a01`, `what = calibration`.

Cells (EXPERIMENTS X11): clean test, the 75 CIFAR-10-C cells, JPEG@128 q in {3, 5, 10, 20}, four low-light cells. Every method is
evaluated on the SAME images of each cell:
  uncal       raw softmax
  ts_clean    T fitted by L-BFGS on the NLL of the 5,000 clean validation logits of the model
  ts_loco     leave-one-corruption-out: T fitted on one half of the OTHER 14 corruptions (all severities pooled), evaluated on the other
              half of the target corruption, halves swapped (`metrics.ts_loco_temperatures`); the 75 CIFAR-10-C cells only
  ts_oracle   T fitted on one half of the same cell, evaluated on the other half, halves swapped (never fitted and evaluated on the same images)
  ens5a / ens5b / ens10, ens5a_ts / ens5b_ts   mean softmax over the 5 / 5 / 10 seeds of the same architecture x regime (the two
              disjoint 5-seed ensembles {42, 123, 2026, 0, 1} and {2..6}); `_ts`: each member scaled with its own ts_clean temperature
  mcdrop      MobileNetV3 only: the stored MC-dropout mean probabilities (35 cells of the `mcdrop` bank profile)
Outputs: a03_cells.csv (long: model or ensemble x method x cell, the X11 metric set and the temperatures), a03_gaps.csv (mean pre - scr
gap of ECE-15, NLL and conf-on-wrong over groups of cells with 95 % intervals: hierarchical seed x image bootstrap for the per-seed methods,
image bootstrap for ensembles), a03_reliability.csv (reliability bins of clean, gaussian_noise s3 and JPEG q5, pooled over seeds, with
image-bootstrap intervals).
SMOKE: a synthetic bank (3 seeds, 160 images, 3 corruptions), same code.
"""
import os

import numpy as np
import pandas as pd

from . import a01jobs, config, evalbank, metrics, stats
from .a01jobs import Bank, SMOKE_N, _agg_base, _arms, _row_base, _write, ece_boot, agg_id
from .conditions import get as get_condition
from .jobs import model_id as make_model_id
from .seeding import deterministic_rng

WHATS = ('calibration',)
B_CAL = 2000                                               # EXPERIMENTS X2.5: 2,000 for the secondary families
JPEG_LEVELS = [3, 5, 10, 20]
LOWLIGHT_CELLS = ['ll_add_b0.25_n0.00', 'll_add_b0.25_n0.06', 'll_add_b0.08_n0.00', 'll_add_b0.08_n0.06']
SEED_METHODS = ['uncal', 'ts_clean', 'ts_oracle', 'ts_loco']
ENS_SEEDS = {'ens5a': [42, 123, 2026, 0, 1], 'ens5b': [2, 3, 4, 5, 6], 'ens10': None}
ENS_METHODS = ['ens5a', 'ens5b', 'ens10', 'ens5a_ts', 'ens5b_ts']
GAP_METRICS = ['ece15', 'nll', 'conf_wrong']
REL_CELLS = ['clean_test', 'c10c_gaussian_noise_s3', 'jpeg128_pil420_q005']
CM_KEYS = ('acc', 'top5', 'ece15', 'adaece15', 'dece_l2', 'nll', 'brier', 'conf_wrong', 'conf_right', 'aurc', 'acc_cov80')


def cell_groups():
    corr = [a01jobs.cell_id(c, s) for c in a01jobs.corruptions() for s in a01jobs.SEVERITIES]
    jpeg = [f'jpeg128_pil420_q{q:03d}' for q in (JPEG_LEVELS if not config.SMOKE else [5])]
    low = LOWLIGHT_CELLS if not config.SMOKE else LOWLIGHT_CELLS[:2]
    return {'corr': corr, 'jpeg': jpeg, 'lowlight': low, 'clean': ['clean_test']}


def conditions():
    return [c for g in cell_groups().values() for c in g]


def mcdrop_conditions():
    return ([c for c in evalbank.profile_conditions('mcdrop')] if not config.SMOKE else
            ['clean_test'] + cell_groups()['corr'][:5] + cell_groups()['jpeg'] + cell_groups()['lowlight'])


def _ids_of(cid):
    return cid[len('c10c_'):].rsplit('_s', 1)[0] if cid.startswith('c10c_') else None


# ------------------------------------------------------------------------------------------------- helpers
def _stats_arrays(logits_or_probs, labels, pred, probs=False):
    """(conf, hit, per-image NLL) of one set of scores."""
    p = np.asarray(logits_or_probs, dtype=np.float64) if probs else metrics.softmax(np.asarray(logits_or_probs, dtype=np.float64))
    conf = p.max(1)
    hit = (pred == labels).astype(np.float64)
    nll = -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None))
    return conf.astype(np.float32), hit.astype(np.float32), nll.astype(np.float32)


def _row(spec, ctx, bank, k, method, cid, cm, T=float('nan')):
    return {**_row_base(spec, ctx, bank, k, cm['n']), 'method': method, 'cond_id': cid,
            'family': get_condition(cid).family, **{c: cm[c] for c in CM_KEYS}, 'T': T, 'n_members': 1}


def _ens_row(spec, ctx, bank, name, regime, cid, cm, members):
    return {'job_id': spec['job_id'], 'model_id': f'{name}__{a01jobs.short(bank.arch)}__{regime}', 'revcore_sha': ctx.sha, 'seed': float('nan'),
            'n_images': cm['n'], 'arch': bank.arch, 'regime': regime, 'method': name, 'cond_id': cid,
            'family': get_condition(cid).family, **{c: cm[c] for c in CM_KEYS}, 'T': float('nan'), 'n_members': members}


class Store:
    """Per-image statistics [units, N] of every (method, model-or-ensemble) for the bootstrap, kept as float32."""

    def __init__(self, conds, n):
        self.conds, self.n = conds, n
        self.d = {}

    def put(self, key, u, conf, hit, nll):
        if key not in self.d:
            self.d[key] = tuple(np.zeros((len(self.conds), self.n), dtype=np.float32) for _ in range(3))
        for arr, v in zip(self.d[key], (conf, hit, nll)):
            arr[u] = v


# ------------------------------------------------------------------------------------------------- the job
def job_calibration(spec, ctx):
    arch = spec['arch']
    B = int(spec.get('B', B_CAL if not config.SMOKE else 40))
    bank = Bank(arch)
    M, S = len(bank.model_ids), bank.S
    conds = conditions()
    val = bank.load('clean_val')
    T_clean = np.array([metrics.ts_clean(val['logits'][k].astype(np.float64), val['labels']) for k in range(M)])
    ctx.log(f'  ts_clean temperatures: pre mean {T_clean[:S].mean():.3f}, scr mean {T_clean[S:].mean():.3f}')
    data = {c: bank.load(c) for c in conds}
    labels = data[conds[0]]['labels']
    n = len(labels)
    for c in conds:
        if not np.array_equal(data[c]['labels'], labels):
            raise evalbank.BankError(f'{arch}/{c}: labels differ from {conds[0]}')
    ctx.log(f'  loaded {len(conds)} cells x {M} models x {n} images')
    corr_names = a01jobs.corruptions()
    rows, store = [], Store(conds, n)

    # leave-one-corruption-out temperatures per model and corruption (T of the target is shared by its severities)
    loco = {}
    for k in range(M):
        by_c = {c: [data[a01jobs.cell_id(c, s)]['logits'][k].astype(np.float64) for s in a01jobs.SEVERITIES] for c in corr_names}
        for c in corr_names:
            loco[(k, c)] = metrics.ts_loco_temperatures(by_c, labels, c)
    ctx.log('  ts_loco temperatures done')

    for u, cid in enumerate(conds):
        d = data[cid]
        for k in range(M):
            z = d['logits'][k].astype(np.float64)
            pred = d['pred'][k]
            variants = [('uncal', z, float('nan')), ('ts_clean', z / T_clean[k], float(T_clean[k]))]
            t1, t2 = metrics.ts_oracle_temperatures(z, labels)
            variants.append(('ts_oracle', metrics.apply_half_temperatures(z, n, t1, t2), float((t1 + t2) / 2)))
            c = _ids_of(cid)
            if c is not None:
                l1, l2 = loco[(k, c)]
                variants.append(('ts_loco', metrics.apply_half_temperatures(z, n, l1, l2), float((l1 + l2) / 2)))
            for method, zz, T in variants:
                cm = metrics.cell_metrics(logits=zz, labels=labels, pred=pred)
                rows.append(_row(spec, ctx, bank, k, method, cid, cm, T))
                store.put((method, k), u, *_stats_arrays(zz, labels, pred))
        # ensembles of the same architecture x regime
        for regime, off in (('pre', 0), ('scr', S)):
            for name, seeds in ENS_SEEDS.items():
                ks = [off + bank.seeds.index(s) for s in (seeds or bank.seeds) if s in bank.seeds]
                if len(ks) != len(seeds or bank.seeds):
                    continue                                                              # SMOKE bank has only 3 seeds
                zs = [d['logits'][k].astype(np.float64) for k in ks]
                for tag, temps in ((name, None), (name + '_ts', [T_clean[k] for k in ks])):
                    if tag not in ENS_METHODS:
                        continue
                    pr = metrics.ensemble_probs(zs, temps)
                    pred = pr.argmax(1)
                    cm = metrics.cell_metrics(probs=pr, labels=labels, pred=pred)
                    rows.append(_ens_row(spec, ctx, bank, tag, regime, cid, cm, len(ks)))
                    store.put((tag, regime), u, *_stats_arrays(pr, labels, pred, probs=True))
        if (u + 1) % 10 == 0 or u + 1 == len(conds):
            ctx.log(f'  cells [{u + 1}/{len(conds)}] {cid}')
    out_files = []
    if arch == 'mobilenetv3':
        mc_rows = _mcdrop_rows(spec, ctx, bank)
        rows += mc_rows
    out_files.append(_write(ctx, 'a03_cells.csv', rows))
    gaps, rel = _bootstrap(spec, ctx, bank, store, conds, labels, B)
    out_files += [_write(ctx, 'a03_gaps.csv', gaps), _write(ctx, 'a03_reliability.csv', rel)]
    return {'arch': arch, 'cells': len(conds), 'rows': len(rows), 'B': B}, out_files


def _mcdrop_rows(spec, ctx, bank):
    rows = []
    for cid in mcdrop_conditions():
        path = a01jobs._bank_path(bank.arch, f'{evalbank.MCDROP_PREFIX}{cid}')
        z = evalbank.read_bank_file(path)
        if 'probs' not in z:
            raise evalbank.BankError(f'{path}: no MC-dropout probabilities')
        key = {m: i for i, m in enumerate(z['model_ids'])}
        labels = z['labels'].astype(np.int64)
        for k, mid in enumerate(bank.model_ids):
            p = z['probs'][key[mid]].astype(np.float64)
            p = p / p.sum(1, keepdims=True)
            pred = p.argmax(1)
            rows.append(_row(spec, ctx, bank, k, 'mcdrop', cid, metrics.cell_metrics(probs=p, labels=labels, pred=pred)))
        ctx.log(f'  mcdrop {cid}')
    return rows


def _group_mean(arr, idx):
    return arr[..., idx, :].mean(-2)


def _bootstrap(spec, ctx, bank, store, conds, labels, B):
    n, M, S = len(labels), len(bank.model_ids), bank.S
    groups = cell_groups()
    gidx = {g: [conds.index(c) for c in cs] for g, cs in groups.items()}
    rng = deterministic_rng('a03_gaps', bank.arch, B)
    counts = stats.image_counts(rng, n, B)
    scounts = stats.seed_counts(rng, S, B)

    def reps_of(conf, hit, nll):
        """replicate ECE / NLL / conf-on-wrong [U, B] and their points [U] of one model or ensemble."""
        ece_r, ece_p = ece_boot(conf, hit, counts)
        nll_r = stats.image_boot_mean(nll[None], counts)[0]
        wrong = 1.0 - hit
        cw_r = stats.image_boot_mean((conf * wrong)[None], counts)[0] / np.maximum(stats.image_boot_mean(wrong[None], counts)[0], 1e-9)
        w = wrong.sum(1)
        return {'ece15': (ece_r, ece_p), 'nll': (nll_r, nll.mean(1)),
                'conf_wrong': (cw_r, np.where(w > 0, (conf * wrong).sum(1) / np.maximum(w, 1e-9), np.nan))}

    gaps, rel = [], []
    base = {'job_id': spec['job_id'], 'revcore_sha': ctx.sha, 'n_images': n, 'arch': bank.arch}
    # per-seed methods: hierarchical seed x image
    for method in SEED_METHODS:
        if (method, 0) not in store.d:
            continue
        per_model = [reps_of(*store.d[(method, k)]) for k in range(M)]
        for g, idx in gidx.items():
            if method == 'ts_loco' and g != 'corr':
                continue
            for metric in GAP_METRICS:
                pt = np.array([np.nanmean(per_model[k][metric][1][idx]) for k in range(M)])
                reps = np.stack([per_model[k][metric][0][idx].mean(0) for k in range(M)])           # [M, B]
                r = _arms(pt[:S], pt[S:], reps[:S], reps[S:], scounts)
                gaps.append({**base, 'model_id': agg_id(bank.arch), 'seed': float('nan'), 'method': method, 'metric': metric, 'group': g,
                             'n_cells': len(idx), **r, 'B': B, 'n_seeds': S})
        ctx.log(f'  gaps {method}')
    # ensembles: image bootstrap, one ensemble per regime
    for method in ENS_METHODS:
        if (method, 'pre') not in store.d:
            continue
        per = {reg: reps_of(*store.d[(method, reg)]) for reg in ('pre', 'scr')}
        for g, idx in gidx.items():
            for metric in GAP_METRICS:
                rp, rs = per['pre'][metric][0][idx].mean(0), per['scr'][metric][0][idx].mean(0)
                pp, ps = np.nanmean(per['pre'][metric][1][idx]), np.nanmean(per['scr'][metric][1][idx])
                lo, hi = stats.percentile_ci(rp - rs)
                gaps.append({**base, 'model_id': f'{method}__{a01jobs.short(bank.arch)}__pre-scr', 'seed': float('nan'), 'method': method,
                             'metric': metric, 'group': g, 'n_cells': len(idx), 'mean_pre': float(pp), 'mean_scr': float(ps),
                             'mean_diff': float(pp - ps), 'hboot_lo': float(lo), 'hboot_hi': float(hi), 'pre_lo': float(np.quantile(rp, .025)),
                             'pre_hi': float(np.quantile(rp, .975)), 'scr_lo': float(np.quantile(rs, .025)), 'scr_hi': float(np.quantile(rs, .975)),
                             'B': B, 'n_seeds': 5 if '5' in method else S})
        ctx.log(f'  gaps {method}')
    # reliability bins pooled over the seeds of a regime (and the single ensemble), image-bootstrap intervals
    edges = np.linspace(0.0, 1.0, metrics.N_BINS + 1)
    for cid in REL_CELLS:
        if cid not in conds:
            continue
        u = conds.index(cid)
        for method in ('uncal', 'ts_clean', 'ens10'):
            for regime, off in (('pre', 0), ('scr', S)):
                members = ([(method, off + j) for j in range(S)] if method in SEED_METHODS else [(method, regime)])
                if members[0] not in store.d:
                    continue
                zn = np.zeros((n, metrics.N_BINS), dtype=np.float32)
                zh = np.zeros_like(zn)
                zc = np.zeros_like(zn)
                for key in members:
                    conf, hit, _ = store.d[key]
                    b = np.clip(np.searchsorted(edges, conf[u], side='right') - 1, 0, metrics.N_BINS - 1)
                    rows_i = np.arange(n)
                    zn[rows_i, b] += 1
                    zh[rows_i, b] += hit[u]
                    zc[rows_i, b] += conf[u]
                rn, rh, rc = counts @ zn, counts @ zh, counts @ zc
                with np.errstate(invalid='ignore', divide='ignore'):
                    acc_r, conf_r = rh / rn, rc / rn
                for bi in range(metrics.N_BINS):
                    tot = zn[:, bi].sum()
                    rel.append({**base, 'model_id': agg_id(bank.arch), 'seed': float('nan'), 'regime': regime, 'method': method, 'cond_id': cid,
                                'bin': bi, 'lo': float(edges[bi]), 'hi': float(edges[bi + 1]), 'n': int(tot),
                                'mean_conf': float(zc[:, bi].sum() / tot) if tot else float('nan'),
                                'acc': float(zh[:, bi].sum() / tot) if tot else float('nan'),
                                'acc_lo': float(np.nanquantile(acc_r[:, bi], .025)) if tot else float('nan'),
                                'acc_hi': float(np.nanquantile(acc_r[:, bi], .975)) if tot else float('nan'), 'B': B})
    return gaps, rel


# ------------------------------------------------------------------------------------------------------ smoke
def smoke_bank(arch):
    """Synthetic bank for this job (3 seeds x {pre, scr}, 160 images): core conditions, clean_val and the MC-dropout files (MobileNetV3)."""
    seeds = [42, 123, 2026]
    mids = [make_model_id('c10', arch, r, s, 'base') for s in seeds for r in ('pretrained', 'scratch')]
    rng = np.random.default_rng(17)
    labels = rng.integers(0, 10, SMOKE_N)
    for cid in sorted(set(conditions()) | {'clean_val'}):
        sev = int(cid.rsplit('_s', 1)[1]) if cid.startswith('c10c_') else 0
        logits = np.empty((len(mids), SMOKE_N, 10), dtype=np.float32)
        for k, m in enumerate(mids):
            margin = (3.5 if '__pre__' in m else 2.0) - 0.4 * sev
            logits[k] = (rng.normal(0, 1.0, (SMOKE_N, 10)) + margin * np.eye(10)[labels]) * (2.0 if '__pre__' in m else 1.0)
        evalbank.write_bank_file(evalbank.bank_file(arch, cid), logits.astype(np.float16), logits.argmax(-1), mids, labels,
                                 np.arange(SMOKE_N), {'cond_id': cid, 'smoke': True})
    if arch == 'mobilenetv3':
        for cid in mcdrop_conditions():
            lg = np.load(evalbank.bank_file(arch, cid))['logits'].astype(np.float64)
            pr = metrics.softmax(lg)
            evalbank.write_bank_file(evalbank.bank_file(arch, f'{evalbank.MCDROP_PREFIX}{cid}'), pr.astype(np.float16), pr.argmax(-1), mids,
                                     labels, np.arange(SMOKE_N), {'cond_id': cid, 'smoke': True}, mc=True)


def run(spec, ctx):
    if config.SMOKE:
        smoke_bank(spec['arch'])
    ctx.log(f'a03 {spec["job_id"]}: {spec["arch"]} what={spec["what"]}')
    return job_calibration(spec, ctx)
