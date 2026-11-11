"""Logit-bank engine (D-003, D-005; ARCHITECTURE sections 2 and 7).

`run_bank` evaluates K resident models of ONE architecture on a list of conditions. For each
condition the decoded batches are produced once and pushed through every model, so the data
pipeline is paid once for K models. Per condition one file is written, atomically and resumably:

    bank/<arch>/<cond_id>.npz           logits  float16 [K,N,C]   (raw logits, fp32 forward, no AMP by default)
                                        pred    int8    [K,N]     argmax of the fp32 logits (float16 can tie)
                                        model_ids str [K]  labels int16 [N]  index int32 [N]  meta (JSON str)
    bank/<arch>/mcdrop__<cond_id>.npz   probs   float16 [K,N,C]   mean softmax over the MC-dropout passes
                                        (+ pred of the mean probabilities, same other arrays)

`pred` is an addition to ARCHITECTURE section 7 (decision D-037): accuracy computed from the
float16 logits can differ by a few images from the GPU's float32 argmax, and the X1 acceptance
check compares bank accuracies with the v1 baseline to 0.01 points (one image).

Resumable per condition: a condition is skipped when a complete file with the same model list
exists in the working bank or in any attached input (`<...>/bank/<arch>/<name>.npz`); a file found
in an input is copied so that the new output is complete.
"""
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import condsets, config, metrics
from .checkpoint import best_state_of, load_checkpoint
from .conditions import PROFILES, get as get_condition
from .models import Stitched, build_model, make_native_input
from .seeding import deterministic_rng, seed_worker
from .train import TimeBudgetExceeded
from .transforms import normalize_batch

MCDROP_PREFIX = 'mcdrop__'


class BankError(RuntimeError):
    pass


# ------------------------------------------------------------------------------ models
def parse_model_id(mid):
    """c10__<arch short>__<pre|scr>__s<seed>__<variant> -> dict."""
    p = mid.split('__')
    if len(p) != 5 or not p[3].startswith('s') or not p[3][1:].isdigit():
        raise BankError(f'malformed model id {mid!r}')
    return {'dataset': p[0], 'arch': config.ARCH_LONG.get(p[1], p[1]), 'regime': p[2], 'seed': int(p[3][1:]),
            'variant': p[4]}


_PT_INDEX = {}


def _input_pt_index(base=None):
    """{file name: [paths]} of every `.pt` below the input root, from ONE walk (a recursive glob per
    model would walk the whole input tree 20-40 times; the cache-ext dataset alone holds >100k files)."""
    base = base or config.input_root()
    if base not in _PT_INDEX:
        idx = {}
        for root, _dirs, files in os.walk(base):
            for f in files:
                if f.endswith('.pt'):
                    idx.setdefault(f, []).append(os.path.join(root, f))
        _PT_INDEX[base] = idx
    return _PT_INDEX[base]


def find_checkpoint(model_id, ckpt_dir=None):
    """`<model_id>.pt` in this run's ckpt dir or exactly once among the attached inputs."""
    local = os.path.join(ckpt_dir or config.ckpt_dir(), f'{model_id}.pt')
    if os.path.exists(local):
        return local
    hits = sorted(_input_pt_index().get(f'{model_id}.pt', []))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        return None
    raise config.InputNotFound(f'ambiguous checkpoint {model_id}.pt: {hits}')


def missing_checkpoints(model_ids, ckpt_dir=None):
    return [m for m in model_ids if find_checkpoint(m, ckpt_dir) is None]


def load_models(arch, model_ids, device, ckpt_dir=None, allow_random_in_smoke=True, num_classes=10):
    """Ordered {model_id: eval-mode module on device} with each model's best-validation weights.
    All missing checkpoints are reported at once. SMOKE only: a missing checkpoint becomes a loudly
    announced random initialisation (never valid for real runs)."""
    missing = missing_checkpoints(model_ids, ckpt_dir)
    if missing and not (config.SMOKE and allow_random_in_smoke):
        raise config.InputNotFound(f'{len(missing)} checkpoint(s) not found under the inputs or {ckpt_dir or config.ckpt_dir()}: '
                                   f'{missing[:5]}{" ..." if len(missing) > 5 else ""}')
    out = {}
    for mid in model_ids:
        info = parse_model_id(mid)
        if info['arch'] != arch:
            raise BankError(f'model {mid} is not a {arch} model')
        model = build_model(arch, pretrained=False, num_classes=num_classes)
        path = find_checkpoint(mid, ckpt_dir)
        if path is None:
            torch.manual_seed(deterministic_rng('smoke_model', mid).integers(2 ** 31))
            model = _smoke_stand_in(arch, mid, num_classes)
            print(f'[SMOKE] checkpoint of {mid} replaced by a random initialisation (never valid for real runs)', flush=True)
        else:
            ck = load_checkpoint(path, map_location='cpu')
            if ck.get('kind') == 'stitched':          # X8c: the whole Stitched state (front + stitch layer + back) is stored
                model = Stitched.shell(arch, ck['cut'], ck['front_nc'], front_native=ck.get('front_native', False))
            elif info['variant'] == 'native':         # F23: control models trained on the weights' native input
                make_native_input(model, arch)
            model.load_state_dict(best_state_of(ck))
        out[mid] = model.to(device).eval()
    return out


def _smoke_stand_in(arch, mid, num_classes):
    """SMOKE only: random model for a missing checkpoint; a stitched id gets a Stitched shell (cut from the id)."""
    info = parse_model_id(mid)
    if info['regime'] == 'stch':
        cut = int(info['variant'].rsplit('c', 1)[1])
        return Stitched.shell(arch, cut)
    return build_model(arch, pretrained=False, num_classes=num_classes)


# ---------------------------------------------------------------------------- profiles
def f2_confirmed(sources=None):
    """True when R01a recorded that MJPEG qscale above 31 keeps lowering the bitrate (F2), i.e. the
    optional MJPEG levels exist in the cache. Reads cache findings.json; absent file => False."""
    try:
        root = (sources or condsets.Sources()).cache('c10')
    except (config.InputNotFound, KeyError):
        return False
    p = os.path.join(root, 'findings.json')
    if not os.path.exists(p):
        return False
    return bool(json.load(open(p)).get('F2', {}).get('keeps_falling'))


def profile_conditions(profile, include_optional=False):
    """cond_ids of a bank profile (xfer/tin profiles belong to S04 and are rejected here)."""
    ok_xfer = profile in ('xfer_gt', 'xfer_fd', 'xfer_tb', 'xfer_ti')
    if profile not in PROFILES or (profile.startswith(('xfer', 'tin')) and not ok_xfer) or profile == 'extended_f2':
        raise BankError(f'profile {profile!r} cannot be run by the bank engine (use one of core, extended, mcdrop, aug, '
                        f'ladder, stitch, dataeff, xfer_gt, xfer_fd, xfer_tb, xfer_ti)')
    ids = list(PROFILES[profile])
    if profile == 'extended' and include_optional:
        ids += PROFILES['extended_f2']
    return ids


# ------------------------------------------------------------------------------ files
def bank_file(arch, name, root=None):
    return os.path.join(root or config.bank_dir(), arch, f'{name}.npz')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_bank_file(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['meta'] = json.loads(str(d['meta']))
    d['model_ids'] = [str(m) for m in d['model_ids']]
    return d


def _model_list_of(path):
    try:
        z = np.load(path, allow_pickle=False)
        return [str(m) for m in z['model_ids']]
    except Exception:  # noqa: BLE001 - a truncated file counts as absent
        return None


def input_bank_files(base=None, max_depth=7):
    """{(arch, name): path} of every complete bank file under attached inputs (`<..>/bank/<arch>/*.npz`)."""
    base = base or config.input_root()
    found = {}
    if not os.path.isdir(base):
        return found
    for root, dirs, files in os.walk(base):
        depth = root[len(base):].count(os.sep)
        if depth >= max_depth:
            dirs[:] = []
            continue
        if os.path.basename(os.path.dirname(root)) == 'bank':
            for f in files:
                if f.endswith('.npz'):
                    found[(os.path.basename(root), f[:-4])] = os.path.join(root, f)
    return found


def write_bank_file(path, logits_or_probs, pred, model_ids, labels, index, meta, mc=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {('probs' if mc else 'logits'): logits_or_probs,
              'pred': pred.astype(np.int8 if logits_or_probs.shape[-1] <= 127 else np.int16),
              'model_ids': np.array(model_ids), 'labels': labels.astype(np.int16),
              'index': index.astype(np.int32), 'meta': np.array(json.dumps(meta, default=str))}
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# -------------------------------------------------------------------------- MC dropout
def active_dropouts(model):
    return [m for m in model.modules() if isinstance(m, nn.Dropout) and m.p > 0]


def mc_dropout_probs(model, arch, xn, passes):
    """Mean softmax over `passes` stochastic passes with only the Dropout modules in train mode.
    MobileNetV3 has its only dropout in the classifier, so the deterministic trunk (features +
    avgpool, BatchNorm in eval mode) is computed once and just the classifier is repeated; this is
    exactly torchvision's forward. Other architectures have no active Dropout (v1 defect B4) and
    raise: the caller reports N/A."""
    drops = active_dropouts(model)
    if not drops:
        raise BankError(f'{arch}: no Dropout module with p > 0, MC dropout is not defined (report N/A)')
    if arch != 'mobilenetv3':
        raise BankError(f'{arch}: MC dropout trunk caching is only implemented for mobilenetv3')
    model.eval()
    for d in drops:
        d.train()
    try:
        feats = torch.flatten(model.avgpool(model.features(xn)), 1)
        acc = 0
        for _ in range(passes):
            acc = acc + torch.softmax(model.classifier(feats).float(), dim=1)
    finally:
        for d in drops:
            d.eval()
    return acc / passes


# ---------------------------------------------------------------------------- the engine
def _summarise(arch, name, arrays, sha, job_id, rel_file):
    """index rows + metric rows of one condition file (fresh or loaded)."""
    mc = 'probs' in arrays
    model_ids = arrays['model_ids']
    meta = arrays['meta']
    arr = arrays['probs'] if mc else arrays['logits']
    labels = arrays['labels'].astype(np.int64)
    cond = get_condition(meta['cond_id'])
    lab_sha = sha256_bytes(arrays['labels'].astype(np.int16).tobytes())
    idx_rows, met_rows = [], []
    n = len(labels)
    for k, mid in enumerate(model_ids):
        info = parse_model_id(mid)
        idx_rows.append({'arch': arch, 'cond_id': meta['cond_id'], 'model_id': mid, 'n': n, 'file': rel_file,
                         'logits_sha256': sha256_bytes(np.ascontiguousarray(arr[k]).tobytes()),
                         'labels_sha256': lab_sha, 'revcore_sha': sha, 'mcdrop_passes': meta.get('mcdrop_passes', 0)})
        z = arr[k].astype(np.float64)
        row = {'job_id': job_id, 'model_id': mid, 'revcore_sha': sha, 'seed': info['seed'], 'n_images': n,
               'arch': arch, 'regime': info['regime'], 'variant': info['variant'], 'cond_id': meta['cond_id'],
               'family': cond.family, 'mcdrop_passes': meta.get('mcdrop_passes', 0)}
        if cond.label_space == 'ood':
            sc = metrics.ood_scores(np.log(np.clip(z, 1e-30, None)) if mc else z)
            row.update({'msp_mean': float(sc['msp'].mean()), 'energy_mean': float(sc['energy'].mean())})
        else:
            pred = arrays['pred'][k].astype(np.int64)
            if mc:
                cm = metrics.cell_metrics(probs=z, labels=labels, pred=pred)
            else:
                cm = metrics.cell_metrics(logits=z, labels=labels, pred=pred)
            row.update({c: cm[c] for c in ('acc', 'top5', 'ece15', 'adaece15', 'nll', 'brier', 'conf_wrong', 'conf_right')})
            if cond.label_space == 'c10_masked4':
                row['acc_masked4'] = metrics.masked_accuracy(z if not mc else np.log(np.clip(z, 1e-30, None)), labels)
        met_rows.append(row)
    return idx_rows, met_rows


def run_bank(arch, models, cond_ids, job_id='bank', sources=None, bank_root=None, batch=256, num_workers=None,
             amp=False, mcdrop_passes=0, stop_check=None, log=print, sha='', device=None):
    """Evaluate `models` ({model_id: module}, one architecture) on `cond_ids`; returns
    {'index': [...], 'metrics': [...], 'timing': [...], 'done': [...], 'skipped': [...]}."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    src = sources or condsets.Sources()
    root = bank_root or config.bank_dir()
    nw = (0 if config.SMOKE else config.NUM_WORKERS) if num_workers is None else num_workers
    model_ids = list(models)
    mc = mcdrop_passes > 0
    prefix = MCDROP_PREFIX if mc else ''
    if mc and not all(active_dropouts(m) for m in models.values()):
        raise BankError(f'{arch}: MC dropout requested but a model has no Dropout with p > 0')
    inputs = input_bank_files()
    out = {'index': [], 'metrics': [], 'timing': [], 'done': [], 'skipped': []}

    def finish(name, arrays, seconds, skipped):
        rel = f'bank/{arch}/{name}.npz'
        i_rows, m_rows = _summarise(arch, name, arrays, sha, job_id, rel)
        out['index'] += i_rows
        out['metrics'] += m_rows
        out['timing'].append({'job_id': job_id, 'arch': arch, 'cond_id': arrays['meta']['cond_id'], 'K': len(model_ids),
                              'n': len(arrays['labels']), 'seconds': round(seconds, 2), 'skipped': skipped,
                              'mcdrop_passes': mcdrop_passes, 'amp': bool(amp), 'revcore_sha': sha})
        (out['skipped'] if skipped else out['done']).append(arrays['meta']['cond_id'])

    for ci, cond_id in enumerate(cond_ids):
        name = prefix + cond_id
        path = bank_file(arch, name, root)
        t0 = time.time()
        for cand in (path, inputs.get((arch, name))):
            if cand and os.path.exists(cand) and _model_list_of(cand) == model_ids:
                if cand != path:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    shutil.copyfile(cand, path)
                finish(name, read_bank_file(path), time.time() - t0, True)
                log(f'  [{ci + 1}/{len(cond_ids)}] SKIP {name} (complete, same model list)')
                break
        else:
            if stop_check and stop_check():
                raise TimeBudgetExceeded(f'time budget reached before bank condition {name} '
                                         f'({len(out["done"])} done, {len(out["skipped"])} skipped)')
            cs = condsets.make_dataset(cond_id, src)
            try:
                arrays = _evaluate(cs, models, device, batch, nw, amp, mcdrop_passes, arch)
            finally:
                cs.close()
            meta = {**cs.meta, 'n': len(cs), 'K': len(model_ids), 'revcore_sha': sha, 'arch': arch,
                    'amp': bool(amp), 'forward': 'fp32' if not amp else 'amp-fp16',
                    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'mcdrop_passes': mcdrop_passes,
                    'device': str(device)}
            if mc:
                meta['mcdrop_seed'] = _mc_seed(cond_id)
            write_bank_file(path, arrays['values'], arrays['pred'], model_ids, cs.labels, cs.index, meta, mc=mc)
            full = read_bank_file(path)
            finish(name, full, time.time() - t0, False)
            log(f'  [{ci + 1}/{len(cond_ids)}] {name}: K={len(model_ids)} n={len(cs)} {time.time() - t0:.1f}s '
                f'mean acc={np.mean([r["acc"] for r in out["metrics"][-len(model_ids):] if "acc" in r] or [float("nan")]):.2f}')
    return out


def _mc_seed(cond_id):
    return int(deterministic_rng('mcdrop', cond_id).integers(2 ** 31))


@torch.no_grad()
def _evaluate(cs, models, device, batch, num_workers, amp, mcdrop_passes, arch):
    loader = DataLoader(cs.dataset, batch_size=batch, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == 'cuda', worker_init_fn=seed_worker)
    mods = list(models.values())
    for m in mods:
        m.eval()
    chunks = [[] for _ in mods]
    if mcdrop_passes:
        torch.manual_seed(_mc_seed(cs.cond.cond_id))
    for x, _i in loader:
        x = x.to(device, non_blocking=True)
        if cs.device_op is not None:
            x = cs.device_op(x)
        xn = normalize_batch(x)
        for k, m in enumerate(mods):
            if mcdrop_passes:
                z = mc_dropout_probs(m, arch, xn, mcdrop_passes)
            else:
                with torch.autocast(device_type=device.type, enabled=bool(amp) and device.type == 'cuda'):
                    z = m(xn)
                z = z.float()
            chunks[k].append(z.cpu())
    full = torch.stack([torch.cat(c) for c in chunks]).numpy()           # [K,N,C] float32
    if full.shape[1] != len(cs):
        raise BankError(f'{cs.cond.cond_id}: {full.shape[1]} predictions for {len(cs)} images')
    if not np.isfinite(full).all():
        raise BankError(f'{cs.cond.cond_id}: non-finite outputs')
    pred = full.argmax(-1)
    return {'values': full.astype(np.float16), 'pred': pred}
