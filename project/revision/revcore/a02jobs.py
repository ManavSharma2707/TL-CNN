"""Image-level part of analysis A02 (S11; EXPERIMENTS X4, X5, X12) on the logit bank of ONE architecture (CPU only). The jobs are
of type `a01` (bank-level analysis); `what` selects the part:

  curves_core   X4: the 44-level `jpeg128_pil420` curve on the 20 core models
  curves_ext    X4: `jpeg32_pil420` (44 levels), `jpeg128_pil444` and `jpeg128_cv2` (11 levels each) on the 10 ext5 models
  curves_codec  X5: MJPEG, WebP, H.264 and H.265 at 128 and at native 32 px on the 10 ext5 models

    For every variant: per-level accuracy of both regimes and of the pretrained - scratch difference with 95 % hierarchical
    (seed x image) bootstrap intervals, B = 10,000, and `a02_dreps_<variant>.npz` holding the [levels, B] replicate matrix of the
    difference. The crossover estimator (X4: sign change of d(Q), on the quality, bpp and PSNR axes), the matched-bpp deficits
    and their intervals are computed offline from those replicates (analysis/A02_photometric.py): the per-level bpp / PSNR are
    properties of the encoded images, so they enter after the bootstrap.
  lowlight      X12: the 30 additive low-light cells (core bank), the 24 Poisson-Gaussian cells (ext bank) and the ExDark 4-class
                set by lighting type and by sigma-hat quartile: accuracy of both regimes, the difference with a hierarchical CI
                (B = 2,000, X2.5), exact McNemar per seed combined by Fisher, per-model accuracy per ExDark stratum (offline trend test)

Rows carry job_id, model_id, revcore_sha, seed and n_images; rows that summarise a pair of regimes carry model_id
`agg__<arch>__pre-scr` (as the other a01 jobs). SMOKE: a synthetic bank of 3 seeds x {pre, scr}, 160 images, 4 levels per variant.
"""
import os
import re

import numpy as np
import pandas as pd

from . import config, evalbank, metrics, stats
from .a01jobs import Bank, SMOKE_N, _agg_base, _arms, _row_base, _write, agg_id
from .conditions import get as get_condition
from .jobs import model_id as make_model_id
from .seeding import deterministic_rng

B_CURVES = 10000            # headline numbers of A02 (EXPERIMENTS X2.5)
B_LOWLIGHT = 2000           # secondary family
WHATS = ('curves_core', 'curves_ext', 'curves_codec', 'lowlight')
CURVE_VARIANTS = {
    'curves_core': ['jpeg128_pil420'],
    'curves_ext': ['jpeg32_pil420', 'jpeg128_pil444', 'jpeg128_cv2'],
    'curves_codec': ['mjpeg128', 'mjpeg32', 'webp128', 'webp32', 'x264128', 'x26432', 'x265128', 'x26532'],
}
EXT_FAMILIES = ('jpeg', 'mjpeg', 'webp', 'x264', 'x265')


def _variant_of(cid):
    return cid.rsplit('_', 1)[0]


def _level_of(cid):
    return int(re.search(r'(\d+)$', cid).group(1))


def variant_conditions(variant):
    """Condition ids of one curve variant, ordered by level (quality / qscale / crf); SMOKE keeps 4 spread-out levels."""
    pool = set(evalbank.profile_conditions('core')) | set(evalbank.profile_conditions('extended'))
    conds = sorted((c for c in pool if get_condition(c).family in EXT_FAMILIES and _variant_of(c) == variant), key=_level_of)
    if not conds:
        raise KeyError(f'no conditions for the variant {variant!r}')
    if config.SMOKE and len(conds) > 4:
        conds = [conds[i] for i in sorted({0, len(conds) // 3, 2 * len(conds) // 3, len(conds) - 1})]
    return conds


def lowlight_conditions():
    core = [c for c in evalbank.profile_conditions('core') if get_condition(c).family == 'll_add']
    ext = [c for c in evalbank.profile_conditions('extended') if get_condition(c).family == 'll_pg']
    if config.SMOKE:
        core, ext = core[:4], ext[:3]
    return core, ext


def exdark_condition():
    return 'exdark4'


def all_conditions(what):
    """(bank kind, condition ids) read by one job: used by the preflight and the SMOKE bank."""
    if what in CURVE_VARIANTS:
        conds = [c for v in CURVE_VARIANTS[what] for c in variant_conditions(v)]
        return ('core' if what == 'curves_core' else 'ext'), conds
    core, ext = lowlight_conditions()
    return 'both', core + ext + [exdark_condition()]


def _bank(arch, ref, kind):
    return Bank(arch, ref=ref, seeds=(config.CORE10 if kind == 'core' else config.EXT5))


def _correct(bank, conds, ctx):
    first = bank.load(conds[0])
    n = len(first['labels'])
    correct = np.empty((len(bank.model_ids), len(conds), n), dtype=np.float32)
    for u, cid in enumerate(conds):
        d = first if u == 0 else bank.load(cid)
        if len(d['labels']) != n or not np.array_equal(d['labels'], first['labels']):
            raise evalbank.BankError(f'{bank.arch}/{cid}: labels differ from {conds[0]}')
        correct[:, u] = d['pred'] == d['labels']
    ctx.log(f'  loaded {len(bank.model_ids)} models x {len(conds)} conditions x {n} images')
    return correct


def _mcnemar(spec, ctx, bank, correct, conds, n):
    rows = []
    S = bank.S
    for u, cid in enumerate(conds):
        ps = []
        for s_i in range(S):
            a, b = correct[s_i, u] > 0.5, correct[S + s_i, u] > 0.5
            po, so = int((a & ~b).sum()), int((~a & b).sum())
            p = stats.mcnemar_exact(po, so)
            ps.append(p)
            rows.append({**_row_base(spec, ctx, bank, s_i, n), 'model_id_scr': bank.model_ids[S + s_i], 'regime': 'pre-scr',
                         'cond_id': cid, 'level': 'seed', 'pre_only': po, 'scr_only': so, 'p': p})
        rows.append({**_agg_base(spec, ctx, bank, n), 'model_id_scr': agg_id(bank.arch), 'regime': 'pre-scr', 'cond_id': cid,
                     'level': 'fisher', 'pre_only': sum(r['pre_only'] for r in rows[-S:]),
                     'scr_only': sum(r['scr_only'] for r in rows[-S:]), 'p': stats.fisher_combine(ps)})
    return rows


# --------------------------------------------------------------------------------------------------- curves
def job_curves(spec, ctx):
    what, arch = spec['what'], spec['arch']
    B = int(spec.get('B', B_CURVES if not config.SMOKE else 40))
    kind = 'core' if what == 'curves_core' else 'ext'
    rows, files = [], []
    for variant in CURVE_VARIANTS[what]:
        conds = variant_conditions(variant)
        bank = _bank(arch, conds[0], kind)
        correct = _correct(bank, conds, ctx)
        n, S = correct.shape[2], bank.S
        rng = deterministic_rng('a02_curves', arch, variant, B)
        counts = stats.image_counts(rng, n, B)
        scounts = stats.seed_counts(rng, S, B)
        s_acc = stats.image_boot_mean(correct, counts)                                   # [M, U, B]
        pre_b, scr_b = stats.seed_combine(s_acc[:S], s_acc[S:], scounts)                 # [U, B]
        d_b = pre_b - scr_b
        pt = correct.mean(-1)                                                            # [M, U]
        for u, cid in enumerate(conds):
            lo, hi = stats.percentile_ci(d_b[u])
            pl, ph = stats.percentile_ci(pre_b[u])
            sl, sh = stats.percentile_ci(scr_b[u])
            rows.append({**_agg_base(spec, ctx, bank, n), 'variant': variant, 'cond_id': cid, 'level': _level_of(cid),
                         'mean_pre': float(pt[:S, u].mean() * 100), 'mean_scr': float(pt[S:, u].mean() * 100),
                         'mean_diff': float((pt[:S, u].mean() - pt[S:, u].mean()) * 100),
                         'hboot_lo': float(lo * 100), 'hboot_hi': float(hi * 100), 'pre_lo': float(pl * 100),
                         'pre_hi': float(ph * 100), 'scr_lo': float(sl * 100), 'scr_hi': float(sh * 100), 'B': B, 'n_seeds': S})
        name = f'a02_dreps_{variant}.npz'
        np.savez_compressed(os.path.join(ctx.job_dir, name), cond_ids=np.array(conds), levels=np.array([_level_of(c) for c in conds]),
                            d_reps=d_b.astype(np.float32), pre_reps=pre_b.astype(np.float32), scr_reps=scr_b.astype(np.float32),
                            acc_pre=pt[:S], acc_scr=pt[S:], seeds=np.array(bank.seeds))
        files.append(name)
        ctx.log(f'  curves {variant}: {len(conds)} levels, {len(bank.model_ids)} models, B={B}')
    files.append(_write(ctx, 'a02_curves.csv', rows))
    return {'arch': arch, 'what': what, 'variants': CURVE_VARIANTS[what], 'rows': len(rows), 'B': B}, files


# ------------------------------------------------------------------------------------------------- lowlight
def _exdark_strata(n):
    """(lighting-type name, sigma-hat quartile) of the 2,853 ExDark 4-class images, in the order of the bank file."""
    if config.SMOKE:
        rng = np.random.default_rng(5)
        return rng.choice(['Low', 'Ambient', 'Object', 'Single'], n), rng.integers(1, 5, n)
    path = os.path.join(config.find_cache('ext'), 'exdark4_index.csv')
    df = pd.read_csv(path)
    if len(df) != n:
        raise evalbank.BankError(f'exdark4_index.csv has {len(df)} rows, the bank file {n} images')
    return df.light_name.to_numpy(), df.sigma_quartile.to_numpy()


def _cells(spec, ctx, bank, conds, B, rng_tag):
    """per-condition accuracy of both regimes + hierarchical CI of the difference + McNemar-Fisher; returns (rows, mcnemar rows)."""
    correct = _correct(bank, conds, ctx)
    n, S = correct.shape[2], bank.S
    rng = deterministic_rng('a02_lowlight', bank.arch, rng_tag, B)
    counts = stats.image_counts(rng, n, B)
    scounts = stats.seed_counts(rng, S, B)
    s_acc = stats.image_boot_mean(correct, counts)
    pt = correct.mean(-1)
    rows = []
    for u, cid in enumerate(conds):
        r = _arms(pt[:S, u] * 100, pt[S:, u] * 100, s_acc[:S, u] * 100, s_acc[S:, u] * 100, scounts)
        rows.append({**_agg_base(spec, ctx, bank, n), 'cond_id': cid, 'family': get_condition(cid).family, **r, 'B': B, 'n_seeds': S})
    return rows, _mcnemar(spec, ctx, bank, correct, conds, n), correct


def job_lowlight(spec, ctx):
    arch = spec['arch']
    B = int(spec.get('B', B_LOWLIGHT if not config.SMOKE else 40))
    core_c, ext_c = lowlight_conditions()
    rows, mc = [], []
    for kind, conds in (('core', core_c), ('ext', ext_c)):
        bank = _bank(arch, conds[0], kind)
        r, m, _ = _cells(spec, ctx, bank, conds, B, kind)
        rows += r
        mc += m
        ctx.log(f'  lowlight {kind}: {len(conds)} cells')
    # ExDark 4-class: strata by lighting type and sigma-hat quartile, hierarchical CI inside each stratum
    bank = _bank(arch, exdark_condition(), 'core')
    correct = _correct(bank, [exdark_condition()], ctx)[:, 0]                                  # [M, N]
    n, S = correct.shape[1], bank.S
    light, quart = _exdark_strata(n)
    strata = [('all', 'all', np.arange(n))]
    strata += [('light', str(v), np.where(light == v)[0]) for v in sorted(set(light.tolist()))]
    strata += [('sigma_quartile', str(q), np.where(quart == q)[0]) for q in sorted(set(quart.tolist()))]
    ex_rows, per_model = [], []
    for ti, (gtype, g, idx) in enumerate(strata):
        if len(idx) < 20:
            continue
        rng = deterministic_rng('a02_exdark', arch, gtype, g, B)
        counts = stats.image_counts(rng, len(idx), B)
        scounts = stats.seed_counts(rng, S, B)
        s_acc = stats.image_boot_mean(correct[:, None, idx], counts)[:, 0]                      # [M, B]
        pt = correct[:, idx].mean(-1)
        r = _arms(pt[:S] * 100, pt[S:] * 100, s_acc[:S] * 100, s_acc[S:] * 100, scounts)
        ex_rows.append({**_agg_base(spec, ctx, bank, len(idx)), 'group_type': gtype, 'group': g, 'n': int(len(idx)), **r,
                        'B': B, 'n_seeds': S})
        for k in range(len(bank.model_ids)):
            per_model.append({**_row_base(spec, ctx, bank, k, len(idx)), 'group_type': gtype, 'group': g, 'n': int(len(idx)),
                              'acc': float(pt[k] * 100)})
    ctx.log(f'  exdark: {len(strata)} strata')
    files = [_write(ctx, 'a02_lowlight.csv', rows), _write(ctx, 'a02_lowlight_mcnemar.csv', mc),
             _write(ctx, 'a02_exdark.csv', ex_rows), _write(ctx, 'a02_exdark_models.csv', per_model)]
    return {'arch': arch, 'cells': len(rows), 'exdark_strata': len(ex_rows), 'B': B}, files


# ---------------------------------------------------------------------------------------------------- smoke
def smoke_bank(arch, what):
    """Synthetic bank for the conditions of this job (3 seeds x {pre, scr}, 160 images): a pretrained model that is better on clean
    data and loses to the scratch model at low quality, same file layout as the real bank."""
    seeds = [42, 123, 2026]
    mids = [make_model_id('c10', arch, r, s, 'base') for s in seeds for r in ('pretrained', 'scratch')]
    rng = np.random.default_rng(13)
    labels = rng.integers(0, 10, SMOKE_N)
    _, conds = all_conditions(what)
    for cid in sorted(set(conds)):
        lvl = _level_of(cid) if re.search(r'\d+$', cid) else 50
        harsh = 1.0 / (1.0 + lvl / 30.0)
        logits = np.empty((len(mids), SMOKE_N, 10), dtype=np.float32)
        for k, m in enumerate(mids):
            pre = '__pre__' in m
            margin = (3.0 if pre else 2.0) - (2.5 * harsh if pre else 1.0 * harsh)
            logits[k] = rng.normal(0, 1.0, (SMOKE_N, 10)) + margin * np.eye(10)[labels]
        evalbank.write_bank_file(evalbank.bank_file(arch, cid), logits.astype(np.float16), logits.argmax(-1), mids, labels,
                                 np.arange(SMOKE_N), {'cond_id': cid, 'smoke': True})


def run(spec, ctx):
    if config.SMOKE:
        smoke_bank(spec['arch'], spec['what'])
    ctx.log(f'a02 {spec["job_id"]}: {spec["arch"]} what={spec["what"]}')
    return job_lowlight(spec, ctx) if spec['what'] == 'lowlight' else job_curves(spec, ctx)
