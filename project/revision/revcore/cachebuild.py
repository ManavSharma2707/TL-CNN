"""`build_cache` jobs of R01a: the CIFAR-10 caches (S01).

  c10_jpeg    subset pil420_128 | pil420_32 | variants   (Pillow 4:2:0 at 128 and 32 px; Pillow
              4:4:4 and OpenCV at 128 px) -> bitstream caches + metadata
  c10_codecs  ffmpeg MJPEG / x264 / x265 and Pillow WebP at 128 and 32 px; resolves F2 / F3
  c10_cbar    CIFAR-10-C-bar from the official corruption code at a pinned commit
  c101        CIFAR-10.1 v6
  fractals    10,000 IFS fractal images for PixMix (D-011)

Handlers take (spec, ctx) and return (summary, outputs). Caches go to
`config.cache_dir('c10')`; the per-job `cache_meta.csv` (RESULTS_SCHEMA) goes to the job dir.
Under REVCORE_SMOKE=1 every sub-type runs on the first 64 test images; jobs that need the
network are skipped loudly unless REVCORE_ALLOW_DOWNLOAD=1 (D-020).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from . import cache as cachelib
from . import codecs, conditions, config, thirdparty
from .data import cifar10_root, cifar10_test_arrays
from .seeding import deterministic_rng  # noqa: F401  (re-exported for tests)

SSIM_N = 1000                 # SSIM is averaged over the first SSIM_N images (cost control)
FRACTAL_N = 10000


def n_images():
    return 64 if config.SMOKE else 10000


def smoke_skipped(reason):
    print(f'[SMOKE] skipped: {reason}')
    return {'smoke_skipped': reason}, []


# ----------------------------------------------------------------------------- sources
_SRC = {}


def sources(n=None):
    """First n CIFAR-10 test images: uint8 @32 (original) and @128 (v1 raw eval transform
    Resize146 -> CenterCrop128 -> ToTensor -> truncating uint8 conversion), plus labels."""
    n = n or n_images()
    if n in _SRC:
        return _SRC[n]
    import torch  # noqa: F401
    from PIL import Image
    from .transforms import build_transforms
    x32, y = cifar10_test_arrays(cifar10_root())
    x32, y = x32[:n], y[:n]
    raw_t = build_transforms(128)[2]
    x128 = np.stack([codecs.tensor_to_uint8(raw_t(Image.fromarray(a))) for a in x32])
    _SRC[n] = {'32': np.ascontiguousarray(x32), '128': x128, 'labels': y}
    return _SRC[n]


def psnr_batch(a, b, chunk=500):
    """Per-image PSNR (dB, capped at 100) between uint8 arrays [N,H,W,3]."""
    out = []
    for i in range(0, len(a), chunk):
        d = a[i:i + chunk].astype(np.float32) - b[i:i + chunk].astype(np.float32)
        mse = (d * d).mean(axis=(1, 2, 3))
        out.append(np.where(mse <= 1e-10, 100.0, np.minimum(100.0, 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10)))))
    return np.concatenate(out)


def versions():
    import PIL
    from PIL import features
    v = {'pillow': PIL.__version__, 'libjpeg': features.version('jpg'), 'libwebp': features.version('webp')}
    try:
        import cv2
        v['opencv'] = cv2.__version__
    except ImportError:
        pass
    return v


def _stats(sizes, decoded, source, res):
    sizes = np.asarray(sizes, dtype=np.float64)
    m = min(SSIM_N, len(source))
    ssim = float(np.mean([codecs.ssim_uint8(source[i], decoded[i]) for i in range(m)]))
    return {'mean_bytes': float(sizes.mean()), 'median_bytes': float(np.median(sizes)),
            'mean_bpp': codecs.bpp(sizes.mean(), res, res),
            'mean_psnr': float(psnr_batch(source, decoded).mean()), 'mean_ssim': ssim, 'n_ssim': m}


def _row(spec, ctx, cond, meta, codec, level):
    return {'job_id': spec['job_id'], 'model_id': 'cache', 'revcore_sha': ctx.sha, 'seed': None,
            'n_images': meta['n'], 'cond_id': cond.cond_id, 'family': cond.family, 'codec': codec,
            'level': level, 'resolution_encoded': cond.resolution_encoded, 'n': meta['n'],
            'mean_bytes': meta.get('mean_bytes'), 'median_bytes': meta.get('median_bytes'),
            'mean_bpp': meta.get('mean_bpp'), 'mean_psnr': meta.get('mean_psnr'),
            'mean_ssim': meta.get('mean_ssim'), 'encoder_version': meta.get('encoder_version'),
            'command': meta.get('command'), 'sha256_of_cache': meta.get('sha256_of_cache')}


def _finish_job(spec, ctx, rows, root, extra_summary=None):
    df = pd.DataFrame(rows)
    path = os.path.join(ctx.job_dir, 'cache_meta.csv')
    df.to_csv(path, index=False)
    cachelib.append_cache_meta(os.path.join(root, 'cache_meta.csv'), rows)
    summary = {'conditions': len(rows), 'cache_root': root,
               'cache_gb': round(sum(os.path.getsize(os.path.join(root, f)) for f in os.listdir(root)
                                     if f.endswith('.npz')) / 1e9, 3)}
    summary.update(extra_summary or {})
    return summary, ['cache_meta.csv']


def _meta_from_existing(root, cond_id):
    return json.load(open(os.path.join(root, f'{cond_id}.json')))


# ------------------------------------------------------------------------------ c10_jpeg
JPEG_SUBSETS = {
    'pil420_128': lambda c: c.family == 'jpeg' and c.params['lib'] == 'pil' and c.params['subsampling'] == '420'
    and c.resolution_encoded == 128,
    'pil420_32': lambda c: c.family == 'jpeg' and c.params['lib'] == 'pil' and c.params['subsampling'] == '420'
    and c.resolution_encoded == 32,
    'variants': lambda c: c.family == 'jpeg' and (c.params['lib'] == 'cv2' or c.params['subsampling'] == '444'),
}


def build_jpeg_condition(cond, src, root):
    """Encode all images of `src` ([N,H,W,3] uint8) for one JPEG condition and write the cache.
    Asserts the chroma subsampling from every JPEG header."""
    p = cond.params
    q, lib, sub = p['quality'], p['lib'], p['subsampling']
    res = cond.resolution_encoded
    if src.shape[1] != res:
        raise ValueError(f'{cond.cond_id}: source is {src.shape[1]} px, condition encodes {res} px')
    if lib == 'cv2':
        blobs = [codecs.encode_jpeg_cv2(a, q) for a in src]
        decoder, ver = 'cv2', f"opencv {versions().get('opencv')}"
        cmd = f"cv2.imencode('.jpg', BGR, [IMWRITE_JPEG_QUALITY, {q}])"
        dec = np.stack([codecs.decode_cv2(b) for b in blobs])
    else:
        sampling_arg = 0 if sub == '444' else None
        blobs = [codecs.encode_jpeg_pil(a, q, sampling_arg) for a in src]
        decoder, v = 'pil', versions()
        ver = f"Pillow {v['pillow']} libjpeg {v['libjpeg']}"
        cmd = f"PIL.Image.save(format='JPEG', quality={q}" + (', subsampling=0)' if sub == '444' else ')')
        dec = np.stack([codecs.decode_image(b) for b in blobs])
    want = {'420': 2, '444': 0}[sub]
    bad = [i for i, b in enumerate(blobs) if codecs.jpeg_sampling(b) != want]
    if bad:
        raise AssertionError(f'{cond.cond_id}: {len(bad)} images are not {codecs.SAMPLING_NAME[want]} '
                             f'(first: {bad[0]} is {codecs.SAMPLING_NAME.get(codecs.jpeg_sampling(blobs[bad[0]]))})')
    meta = {'family': 'jpeg', 'codec': f'jpeg_{lib}_{sub}', 'level': q, 'resolution_encoded': res,
            'decoder': decoder, 'encoder_version': ver, 'command': cmd, 'subsampling': codecs.SAMPLING_NAME[want],
            'params': p, 'versions': versions(),
            'source': 'CIFAR-10 test; @128 = v1 raw eval transform with truncating uint8 conversion'}
    meta.update(_stats([len(b) for b in blobs], dec, src, res))
    return cachelib.BitstreamCache.write(root, cond.cond_id, blobs, meta)


def c10_jpeg(spec, ctx):
    subset = spec.get('subset')
    if subset not in JPEG_SUBSETS:
        raise ValueError(f'c10_jpeg needs subset in {sorted(JPEG_SUBSETS)}, got {subset!r}')
    root = config.cache_dir('c10')
    src = sources()
    conds = [c for c in conditions.cache_conditions('c10', 'jpeg') if JPEG_SUBSETS[subset](c)]
    rows = []
    for k, c in enumerate(conds):
        t0 = time.time()
        if cachelib.exists(root, c.cond_id):
            meta = _meta_from_existing(root, c.cond_id)
        else:
            meta = build_jpeg_condition(c, src['128' if c.resolution_encoded == 128 else '32'], root)
        rows.append(_row(spec, ctx, c, meta, meta['codec'], c.params['quality']))
        ctx.log(f'  {c.cond_id} [{k + 1}/{len(conds)}] bpp={meta["mean_bpp"]:.3f} psnr={meta["mean_psnr"]:.2f} '
                f'({time.time() - t0:.1f}s)')
    return _finish_job(spec, ctx, rows, root, {'subset': subset})


# ---------------------------------------------------------------------------- c10_codecs
def f2_probe(src128, n=200):
    """F2: does MJPEG bpp keep falling above qscale 31 when -qmax is raised? Measures mean
    bpp on `n` frames for qscale 31 (default limits) and for 31/40/60/90/120 with
    -qmin 1 -qmax 255."""
    frames = src128[:n]
    res = {}
    for qv, label, wide in [(31, '31_default', False), (31, '31_qmax255', True), (40, '40', False),
                            (60, '60', False), (90, '90', False), (120, '120', False)]:
        _s, sizes, _cmd = codecs.ffmpeg_encode_stream(frames, 'mjpeg', qv, wide_qlimits=wide)
        res[label] = float(codecs.bpp(sizes.mean(), frames.shape[1], frames.shape[2]))
    seq = [res['31_default'], res['40'], res['60'], res['90'], res['120']]
    falling = all(b < a * 0.98 for a, b in zip(seq, seq[1:]))
    return {'bpp': res, 'n_frames': int(len(frames)), 'keeps_falling': bool(falling),
            'rule': 'each of qscale 40 < 60 < 90 < 120 has >2% lower mean bpp than the previous level'}


def build_video_condition(cond, src, root, ffver):
    codec, res = cond.family, cond.resolution_encoded
    level = cond.params['qscale'] if codec == 'mjpeg' else cond.params['crf']
    stream, sizes, cmd = codecs.ffmpeg_encode_stream(src, codec, level)
    fmt = codecs.codec_args(codec, level)[1]
    dec = codecs.ffmpeg_decode_stream(stream, fmt, res, res, len(src))
    meta = {'family': codec, 'codec': codec, 'level': level, 'resolution_encoded': res, 'stream_format': fmt,
            'height': res, 'width': res, 'encoder_version': ffver, 'command': cmd, 'params': cond.params,
            'decoder': 'ffmpeg', 'versions': versions(),
            'source': 'CIFAR-10 test; @128 = v1 raw eval transform with truncating uint8 conversion'}
    meta.update(_stats(sizes, dec, src, res))
    return cachelib.ContainerCache.write(root, cond.cond_id, stream, sizes, meta)


def build_webp_condition(cond, src, root):
    res, q = cond.resolution_encoded, cond.params['quality']
    blobs = [codecs.encode_webp(a, q, cond.params['method']) for a in src]
    dec = np.stack([codecs.decode_image(b) for b in blobs])
    v = versions()
    meta = {'family': 'webp', 'codec': 'webp', 'level': q, 'resolution_encoded': res, 'decoder': 'pil',
            'encoder_version': f"Pillow {v['pillow']} libwebp {v['libwebp']}",
            'command': f"PIL.Image.save(format='WEBP', quality={q}, method={cond.params['method']})",
            'params': cond.params, 'versions': v,
            'source': 'CIFAR-10 test; @128 = v1 raw eval transform with truncating uint8 conversion'}
    meta.update(_stats([len(b) for b in blobs], dec, src, res))
    return cachelib.BitstreamCache.write(root, cond.cond_id, blobs, meta)


def c10_codecs(spec, ctx):
    root = config.cache_dir('c10')
    os.makedirs(root, exist_ok=True)
    ffver = codecs.assert_ffmpeg(['mjpeg', 'libx264'])          # no fallback: raises
    have = codecs.ffmpeg_encoders()
    x265 = 'libx265' in have
    src = sources()
    findings = {'ffmpeg_version': ffver, 'F3': {'libx265_available': x265}}
    if not x265:
        print('F3: libx265 is NOT available in this ffmpeg: x265 conditions are not built (record a D-entry).')
    probe = f2_probe(src['128'], n=min(200, len(src['128'])))
    findings['F2'] = probe
    ctx.log(f'F2 probe: {probe["bpp"]} -> keeps_falling={probe["keeps_falling"]}')
    json.dump(findings, open(os.path.join(ctx.job_dir, 'findings.json'), 'w'), indent=2)
    json.dump(findings, open(os.path.join(root, 'findings.json'), 'w'), indent=2)

    conds = []
    for c in conditions.cache_conditions('c10'):
        if c.family == 'mjpeg' and (not c.optional or probe['keeps_falling']):
            conds.append(c)
        elif c.family in ('webp', 'x264'):
            conds.append(c)
        elif c.family == 'x265' and x265:
            conds.append(c)
    rows = []
    for k, c in enumerate(conds):
        t0 = time.time()
        arr = src['128' if c.resolution_encoded == 128 else '32']
        if cachelib.exists(root, c.cond_id):
            meta = _meta_from_existing(root, c.cond_id)
        elif c.family == 'webp':
            meta = build_webp_condition(c, arr, root)
        else:
            meta = build_video_condition(c, arr, root, ffver)
        rows.append(_row(spec, ctx, c, meta, meta['codec'], meta['level']))
        ctx.log(f'  {c.cond_id} [{k + 1}/{len(conds)}] bpp={meta["mean_bpp"]:.3f} psnr={meta["mean_psnr"]:.2f} '
                f'({time.time() - t0:.1f}s)')
    return _finish_job(spec, ctx, rows, root, {'F2_keeps_falling': probe['keeps_falling'],
                                               'libx265_available': x265, 'ffmpeg': ffver})


# ------------------------------------------------------------------------------ c10_cbar
_CBAR = {}


def _numpy_compat():
    """The official C-bar code predates numpy 1.24: restore the removed aliases np.int / np.float /
    np.bool (as the builtins they were) and make `np.random.randint` draw int64 by default.
    The latter is what the legacy RandomState does on Linux (C long = 64 bit), so the draws are
    the same on every platform (on Windows C long is 32 bit and `high=2**32` would raise).
    The pinned source files are not touched."""
    for name, typ in (('int', int), ('float', float), ('bool', bool)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    if not getattr(np.random.randint, '_revcore_int64', False):
        orig = np.random.randint

        def randint(low, high=None, size=None, dtype=None):
            return orig(low, high, size, np.int64 if dtype is None else dtype)
        randint._revcore_int64 = True
        np.random.randint = randint


def load_cbar(code_dir):
    """Import the official C-bar modules from `code_dir` (pinned, hash-verified files)."""
    _numpy_compat()
    for name in ('corrupt', 'base', 'transform_finder', 'utils', 'utils.converters', 'utils.image',
                 'utils.perlin_noise'):
        sys.modules.pop(name, None)
    sys.path.insert(0, code_dir)
    try:
        import transform_finder
        table = {}
        for line in open(os.path.join(code_dir, 'cifar10_c_bar.csv')):
            v = line.strip().split(',')
            if v and v[0]:
                table[v[0]] = [float(x) for x in v[1:]]
    finally:
        sys.path.remove(code_dir)
    return transform_finder, table


def seed32(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()[:4], 'big')


def _cbar_worker_init(code_dir):
    _CBAR['tf'], _CBAR['table'] = load_cbar(code_dir)


def _cbar_chunk(task):
    """Corrupt a chunk of images. Per image the numpy global RNG (the only randomness source of
    the official code) is re-seeded from sha256(cbar|name|severity|index): deterministic and
    independent of worker count, unlike the official script whose --seed flag is never used."""
    name, sev, idxs, imgs = task
    tf = _CBAR['tf']
    t = tf.build_transform(name=name, severity=sev, dataset_type='cifar')
    out = np.empty((len(idxs), 32, 32, 3), dtype=np.uint8)
    for k, (i, im) in enumerate(zip(idxs, imgs)):
        np.random.seed(seed32('cbar', name, sev, i))
        out[k] = np.asarray(t(im)).astype(np.uint8)            # official script: .astype(np.uint8)
    return out


def c10_cbar(spec, ctx):
    if not config.allow_download():
        return smoke_skipped('c10_cbar fetches the official corruption code (needs internet)')
    import multiprocessing as mp
    root = config.cache_dir('c10')
    code_dir = os.path.join(config.work_dir(), 'third_party', 'cbar')
    thirdparty.fetch_cbar(code_dir)
    tf, table = load_cbar(code_dir)
    src = sources()
    x32, y = src['32'], src['labels']
    n = len(x32)
    nproc = 1 if config.SMOKE else min(4, os.cpu_count() or 1)
    pool = None
    if nproc > 1:
        pool = mp.get_context().Pool(nproc, initializer=_cbar_worker_init, initargs=(code_dir,))
    else:
        _cbar_worker_init(code_dir)
    rows = []
    try:
        for name in conditions.CBAR_CORRUPTIONS:
            sevs = table[name]
            for s, sev in enumerate(sevs, start=1):
                cond = conditions.get(f'cbar_{name}_s{s}')
                t0 = time.time()
                if cachelib.exists(root, cond.cond_id):
                    meta = _meta_from_existing(root, cond.cond_id)
                else:
                    step = max(1, n // (nproc * 4))
                    tasks = [(name, sev, list(range(i, min(n, i + step))), x32[i:i + step]) for i in range(0, n, step)]
                    parts = pool.map(_cbar_chunk, tasks) if pool else [_cbar_chunk(t) for t in tasks]
                    arr = np.concatenate(parts)
                    meta = cachelib.ArrayCache.write(
                        root, cond.cond_id, arr,
                        {'family': 'cbar', 'codec': 'none', 'level': s, 'resolution_encoded': 0,
                         'corruption': name, 'severity_index': s, 'severity_value': sev,
                         'encoder_version': f'augmentation-corruption {thirdparty.CBAR_COMMIT[:12]}',
                         'command': 'transform_finder.build_transform(name, severity, "cifar"); '
                                    'np.random.seed(sha256(cbar|name|severity|i))',
                         'source': 'CIFAR-10 test (uint8 32x32), official severity table',
                         'versions': versions()}, labels=y.astype(np.int16))
                rows.append(_row(spec, ctx, cond, meta, 'none', s))
                ctx.log(f'  {cond.cond_id} severity={sev} ({time.time() - t0:.1f}s)')
    finally:
        if pool:
            pool.close()
            pool.join()
    return _finish_job(spec, ctx, rows, root, {'commit': thirdparty.CBAR_COMMIT})


# --------------------------------------------------------------------------------- c101
def c101(spec, ctx):
    if not config.allow_download():
        return smoke_skipped('c101 downloads CIFAR-10.1 v6 (needs internet)')
    from .data import load_cifar101
    root = config.cache_dir('c10')
    d = os.path.join(config.work_dir(), 'third_party', 'c101')
    thirdparty.fetch_c101(d)
    x, y = load_cifar101(d)
    cond = conditions.get('c101')
    meta = cachelib.ArrayCache.write(root, 'c101', x, {
        'family': 'c101', 'codec': 'none', 'level': 0, 'resolution_encoded': 0,
        'encoder_version': f'CIFAR-10.1 v6 @ {thirdparty.C101_COMMIT[:12]}', 'command': 'download',
        'source': 'modestyachts/CIFAR-10.1 datasets/cifar10.1_v6_*.npy (sha256-verified)',
        'class_counts': np.bincount(y).tolist()}, labels=y.astype(np.int16))
    return _finish_job(spec, ctx, [_row(spec, ctx, cond, meta, 'none', 0)], root)


# ------------------------------------------------------------------------------ fractals
def fractals(spec, ctx):
    from . import fractals as fr
    root = config.cache_dir('c10')
    n = 64 if config.SMOKE else FRACTAL_N
    imgs = fr.generate(n, seed=0)
    os.makedirs(root, exist_ok=True)
    npz = os.path.join(root, 'fractals_ifs128.npz')
    np.savez_compressed(npz, images=imgs)
    meta = {'cond_id': 'fractals_ifs128', 'family': 'fractals', 'storage': 'array', 'n': int(n),
            'generator': 'revcore.fractals.ifs_image (random 2-4 map IFS, chaos game, keyed RNG)', 'seed': 0,
            'sha256_of_cache': cachelib.file_sha256(npz)}
    json.dump(meta, open(os.path.join(root, 'fractals_ifs128.json'), 'w'), indent=1)
    row = {'job_id': spec['job_id'], 'model_id': 'cache', 'revcore_sha': ctx.sha, 'seed': 0, 'n_images': n,
           'cond_id': 'fractals_ifs128', 'family': 'fractals', 'codec': 'none', 'level': 0,
           'resolution_encoded': 0, 'n': n, 'sha256_of_cache': meta['sha256_of_cache'],
           'encoder_version': 'revcore.fractals', 'command': 'ifs_image(idx, seed=0)'}
    return _finish_job(spec, ctx, [row], root)


HANDLERS = {'c10_jpeg': c10_jpeg, 'c10_codecs': c10_codecs, 'c10_cbar': c10_cbar, 'c101': c101,
            'fractals': fractals}
