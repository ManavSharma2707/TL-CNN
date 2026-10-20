"""`bank` job (S03; X1 / X3 / X4 / X5 / X11 / X12 / X16 evaluation): K models of one architecture through
a condition profile with the logit-bank engine (evalbank.py).

Outputs of a job (all rows carry job_id, model_id, revcore_sha, seed, n_images):
  <job dir>/bank_index.csv    one row per (arch, cond_id, model_id): file, logits_sha256, labels_sha256, ...
  <job dir>/metrics.csv       compact per-cell metrics (acc, top5, ece15, adaece15, nll, brier, ...) so the
                              X1 acceptance checks can be done without downloading the bank
  <job dir>/bank_timing.csv   seconds per condition (feeds tools/budget.py)
  <work>/bank/<arch>/<cond_id>.npz   the logit files (not copied into the job dir; they are large)

SMOKE (D-020, extended): the first two models (random initialisation when their checkpoints are
absent, announced loudly), the conditions of the profile that need no external data, with the
bitstream / container caches built in-process from the synthetic CIFAR (64 images).
"""
import os

import pandas as pd

from . import cache as cachelib
from . import codecs, config, evalbank, condsets
from .conditions import get as get_condition
from .seeding import seed_everything

SMOKE_CONDITIONS = ['clean_test', 'clean_val', 'mblur9', 'jpeg128_pil420_q005', 'jpeg32_pil420_q005',
                    'webp128_q030', 'mjpeg128_qv12', 'll_add_b0.25_n0.06', 'll_pg_b0.25_a300_g1',
                    'lp_r08', 'hp_r08']


def build_smoke_caches(root):
    """Tiny caches (64 images) of the cached kinds the smoke bank uses. The ffmpeg kind is built only
    when ffmpeg is present; otherwise it is left out and said so (the real notebooks never skip it)."""
    from . import cachebuild
    src = cachebuild.sources()
    made = []
    for cid in ('jpeg128_pil420_q005', 'jpeg32_pil420_q005'):
        if not cachelib.exists(root, cid):
            c = get_condition(cid)
            cachebuild.build_jpeg_condition(c, src['128' if c.resolution_encoded == 128 else '32'], root)
        made.append(cid)
    if not cachelib.exists(root, 'webp128_q030'):
        cachebuild.build_webp_condition(get_condition('webp128_q030'), src['128'], root)
    made.append('webp128_q030')
    try:
        ver = codecs.assert_ffmpeg(['mjpeg'])
    except codecs.CodecError as e:
        print(f'[SMOKE] container kind (mjpeg128_qv12) left out: {e}', flush=True)
    else:
        if not cachelib.exists(root, 'mjpeg128_qv12'):
            cachebuild.build_video_condition(get_condition('mjpeg128_qv12'), src['128'], root, ver)
        made.append('mjpeg128_qv12')
    return made


def smoke_conditions(profile, available):
    ids = evalbank.profile_conditions(profile)
    return [c for c in ids if c in SMOKE_CONDITIONS and (get_condition(c).cache == '' or c in available)]


SMOKE_XFER = ['clean', 'll_add_b0.25_n0.06', 'jpegR_q005', 'jpegN_q005', 'webpN_q030', 'mjpegN_qv12']


def smoke_xfer_conditions(profile, prefix):
    ids = set(evalbank.profile_conditions(profile))
    out = [prefix + c for c in SMOKE_XFER if prefix + c in ids]
    try:
        codecs.assert_ffmpeg(['mjpeg'])
    except codecs.CodecError as e:
        print(f'[SMOKE] {prefix}mjpegN_qv12 left out: {e}', flush=True)
        out = [c for c in out if 'mjpeg' not in c]
    return out


def bank(spec, ctx):
    arch, profile = spec['arch'], spec['profile']
    passes = int(spec.get('mcdrop_passes', 0))
    model_ids = list(spec['models'])
    ds = model_ids[0].split('__')[0]
    seed_everything(0)                       # cudnn flags like the gate evaluation; no randomness is drawn
    src = condsets.Sources()
    nc = 10
    if ds != 'c10':                          # transfer datasets (X6): class count comes from the dataset
        from . import xfer
        if config.SMOKE:
            xfer.smoke_indices()
        nc = xfer.num_classes(ds, src.xfer)
        if config.SMOKE:
            model_ids = model_ids[:2]
            cond_ids = smoke_xfer_conditions(profile, ds)
        else:
            cond_ids = evalbank.profile_conditions(profile)
    elif config.SMOKE:
        model_ids = model_ids[:2]
        root = config.cache_dir('c10')
        available = build_smoke_caches(root)
        src = condsets.Sources(cache_c10=root)
        cond_ids = smoke_conditions(profile, available)
    else:
        cond_ids = evalbank.profile_conditions(profile, include_optional=evalbank.f2_confirmed(src))
    ctx.log(f'bank {spec["job_id"]}: {arch} K={len(model_ids)} profile={profile} conditions={len(cond_ids)} '
            f'mcdrop_passes={passes} amp={bool(spec.get("amp", False))}')
    models = evalbank.load_models(arch, model_ids, ctx.device, ctx.ckpt_dir, num_classes=nc)
    res = evalbank.run_bank(arch, models, cond_ids, job_id=spec['job_id'], sources=src, batch=config.BATCH_SIZE,
                            amp=bool(spec.get('amp', False)), mcdrop_passes=passes, stop_check=ctx.should_stop,
                            log=ctx.log, sha=ctx.sha, device=ctx.device)
    outputs = []
    for name, rows in (('bank_index.csv', res['index']), ('metrics.csv', res['metrics']),
                       ('bank_timing.csv', res['timing'])):
        pd.DataFrame(rows).to_csv(os.path.join(ctx.job_dir, name), index=False)
        outputs.append(name)
    t = pd.DataFrame(res['timing'])
    summary = {'arch': arch, 'profile': profile, 'models': len(model_ids), 'conditions': len(cond_ids),
               'computed': len(res['done']), 'skipped_complete': len(res['skipped']),
               'compute_seconds': float(t.loc[~t.skipped, 'seconds'].sum()) if len(t) else 0.0,
               'mcdrop_passes': passes}
    return summary, outputs


HANDLERS = {'bank': bank}
