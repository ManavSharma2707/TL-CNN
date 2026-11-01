"""Cue-conflict shape bias, redone (X9e, S08; fixes v1 defect B8: a 400-step decoder trained on CIFAR-10 styles, the stylised
output fed to the classifier WITHOUT the ImageNet normalisation, ~41-74 decisive pairs per model, n = 6 for the correlation).

Stimuli. Content: 100 CIFAR-10 test images per class of the 9 classes shared with STL-10 (frog excluded), a keyed draw, upsampled
32 -> 256 (bicubic). Style ("texture") sources: STL-10 test images (96 px -> 256) of the 9 shared classes, 2 draws per content
image, always of a DIFFERENT class. Stylisation: canonical AdaIN (Huang & Belongie 2017, the released `vgg_normalised.pth` and
`decoder.pth`) with alpha in {0.5, 1.0}: 100 x 9 x 2 x 2 = 3,600 pairs. Each (content, style, alpha) is stylised ONCE; the output
is clamped to [0,1], downsampled 256 -> 128 (antialiased) and stored as uint8 -- one stimulus set shared by every model.

Scoring. The stored image is converted to [0,1], **normalised with the ImageNet statistics** (`transforms.normalize_batch`, the
frozen recipe: this is the fix of B8), and classified; the decision is the arg max over the 9 shared classes (the frog logit is
masked). A pair counts only if the model classifies the CLEAN content image correctly (standard 10-way decision, evaluation
geometry; Geirhos et al.). decisive = prediction equals the content class (shape) or the style class (texture);
shape bias = n_shape / (n_shape + n_texture), with a bootstrap CI over the kept pairs (2,000 resamples, keyed).

Eq. 4 proxy (v1 E3): mean accuracy on the texture-disrupting CIFAR-10-C corruptions (elastic_transform, pixelate) divided by the
mean accuracy on the shape-disrupting ones (defocus_blur, motion_blur), averaged over the 5 severities -- computed offline from
the bank (`eq4_from_metrics`) and correlated with the shape bias across the 30 models by the analysis.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from . import adain, config, evalbank, rawsets
from .seeding import deterministic_rng
from .transforms import normalize_batch

CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
FROG = CIFAR_CLASSES.index('frog')
CONTENT_PER_CLASS = 100
STYLE_DRAWS = 2
ALPHAS = (0.5, 1.0)
STYLIZE_SIZE = 256
OUT_SIZE = 128
BOOTSTRAP = 2000
TEXTURE_DISRUPTING = ('elastic_transform', 'pixelate')
SHAPE_DISRUPTING = ('defocus_blur', 'motion_blur')


# ------------------------------------------------------------------------------------------- stimuli
def select_content(y_test, per_class=CONTENT_PER_CLASS, seed=0):
    """Sorted test indices: `per_class` images of each of the 9 shared classes (a keyed draw per class)."""
    idx = []
    for c in range(10):
        if c == FROG:
            continue
        members = np.flatnonzero(np.asarray(y_test) == c)
        pick = deterministic_rng('cue_content', c, seed).permutation(len(members))[:per_class]
        idx.extend(members[pick].tolist())
    return np.asarray(sorted(idx), dtype=np.int64)


def build_pairs(content_idx, content_labels, style_labels, draws=STYLE_DRAWS, alphas=ALPHAS, seed=0):
    """Pair table, ordered (content, draw, alpha): content_pos / style_pos index the content list / the style pool; the style
    image of a draw is shared by the alphas. The style class always differs from the content class."""
    rows = []
    sl = np.asarray(style_labels)
    for k, (ci, cl) in enumerate(zip(content_idx, content_labels)):
        cand = np.flatnonzero(sl != cl)
        for d in range(draws):
            sp = int(deterministic_rng('cue_style', int(ci), d, seed).choice(cand))
            for a in alphas:
                rows.append((k, sp, float(a), int(cl), int(sl[sp])))
    t = np.asarray(rows, dtype=np.float64)
    return {'content_pos': t[:, 0].astype(np.int64), 'style_pos': t[:, 1].astype(np.int64), 'alpha': t[:, 2],
            'content_label': t[:, 3].astype(np.int64), 'style_label': t[:, 4].astype(np.int64)}


def _up(u8, size=STYLIZE_SIZE):
    x = torch.from_numpy(np.ascontiguousarray(u8)).permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(x, size=(size, size), mode='bicubic', align_corners=False).clamp(0, 1)


@torch.no_grad()
def stylise_pairs(encoder, decoder, content_u8, style_u8, pairs, device, batch=50):
    """uint8 [P,128,128,3]: every pair stylised once at 256 px and brought to the 128 px evaluation size."""
    out = np.zeros((len(pairs['alpha']), OUT_SIZE, OUT_SIZE, 3), dtype=np.uint8)
    for alpha in sorted(set(pairs['alpha'].tolist())):
        sel = np.flatnonzero(pairs['alpha'] == alpha)
        for k in range(0, len(sel), batch):
            s = sel[k:k + batch]
            c = _up(content_u8[pairs['content_pos'][s]]).to(device)
            st = _up(style_u8[pairs['style_pos'][s]]).to(device)
            y = adain.stylize(encoder, decoder, c, st, alpha=float(alpha))
            y = F.interpolate(y, size=(OUT_SIZE, OUT_SIZE), mode='bilinear', antialias=True, align_corners=False).clamp(0, 1)
            out[s] = (y * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return out


def grid_png(images_u8, path, rows=6, cols=6):
    n = rows * cols
    h, w = images_u8.shape[1:3]
    canvas = np.zeros((h * rows, w * cols, 3), np.uint8)
    for k in range(min(n, len(images_u8))):
        canvas[(k // cols) * h:(k // cols + 1) * h, (k % cols) * w:(k % cols + 1) * w] = images_u8[k]
    Image.fromarray(canvas).save(path)


# ------------------------------------------------------------------------------------------ scoring
@torch.no_grad()
def predict(model, images_u8, device, chunk=250, normalise=True):
    """Logits [N,10] (float32, cpu) of uint8 images [N,H,W,3] converted to [0,1] and ImageNet-normalised."""
    out = []
    model.eval()
    for k in range(0, len(images_u8), chunk):
        x = torch.from_numpy(np.ascontiguousarray(images_u8[k:k + chunk])).permute(0, 3, 1, 2).float().div(255.0).to(device)
        out.append(model(normalize_batch(x) if normalise else x).float().cpu())
    return torch.cat(out)


def masked_decision(logits):
    """9-way decision: arg max over the classes shared with STL-10 (the frog logit cannot win)."""
    z = logits.clone()
    z[:, FROG] = float('-inf')
    return z.argmax(1).numpy()


def cue_stats(pred, content_label, style_label, keep, alpha_arr, alpha, boot_key, n_boot=BOOTSTRAP):
    """One row of cue_conflict.csv for the pairs with the given alpha (None = all) that the model's clean decision allows."""
    m = keep & (np.ones_like(keep) if alpha is None else np.isclose(alpha_arr, alpha))
    sh = (pred[m] == content_label[m]).astype(np.float64)
    tx = (pred[m] == style_label[m]).astype(np.float64)
    n_shape, n_texture = int(sh.sum()), int(tx.sum())
    bias = n_shape / (n_shape + n_texture) if n_shape + n_texture else float('nan')
    lo = hi = float('nan')
    if m.sum() and n_shape + n_texture:
        idx = deterministic_rng('cue_boot', *boot_key).integers(0, int(m.sum()), size=(n_boot, int(m.sum())))
        s, t = sh[idx].sum(1), tx[idx].sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            b = s / (s + t)
        if np.isfinite(b).any():
            lo, hi = (float(v) for v in np.nanpercentile(b, [2.5, 97.5]))
    return {'n_pairs': int(m.sum()), 'n_decisive': n_shape + n_texture, 'n_shape': n_shape, 'n_texture': n_texture,
            'shape_bias': bias, 'ci_lo': lo, 'ci_hi': hi}


# ---------------------------------------------------------------------------------------- Eq. 4 proxy
def eq4_proxy(acc_by_corruption):
    """Mean accuracy on the texture-disrupting corruptions / mean accuracy on the shape-disrupting ones; the values are the
    accuracy of each corruption averaged over its severities (v1 E3 definition)."""
    tex = float(np.mean([acc_by_corruption[c] for c in TEXTURE_DISRUPTING]))
    shp = float(np.mean([acc_by_corruption[c] for c in SHAPE_DISRUPTING]))
    return tex / max(shp, 1e-6)


def eq4_from_metrics(metrics):
    """{model_id: proxy} from a bank metrics table (columns model_id, cond_id, acc) that holds c10c_<corruption>_s<1..5>."""
    out = {}
    for mid, g in metrics.groupby('model_id'):
        acc = {}
        for c in TEXTURE_DISRUPTING + SHAPE_DISRUPTING:
            cells = g[g.cond_id.isin([f'c10c_{c}_s{s}' for s in range(1, 6)])]
            if len(cells) != 5:
                raise ValueError(f'{mid}: {len(cells)} severities of {c} in the bank metrics, expected 5')
            acc[c] = float(cells.acc.mean())
        out[mid] = eq4_proxy(acc)
    return out


# ------------------------------------------------------------------------------------------- inputs
def load_adain(device):
    """(encoder, decoder) from the ext cache; SMOKE without the files uses random weights, announced."""
    root = config.cache_dir('ext') if config.SMOKE else config.find_cache('ext')
    vgg, dec = os.path.join(root, 'adain', 'vgg_normalised.pth'), os.path.join(root, 'adain', 'decoder.pth')
    if not (os.path.exists(vgg) and os.path.exists(dec)):
        if not config.SMOKE:
            raise config.InputNotFound(f'AdaIN weights not found under {root}/adain (R01c output, tlcnn-cache-ext)')
        print('[SMOKE] AdaIN weights absent: random weights (never valid for real runs)', flush=True)
        os.makedirs(os.path.join(root, 'adain'), exist_ok=True)
        torch.manual_seed(0)
        torch.save(adain.build_vgg().state_dict(), vgg)
        torch.save(adain.build_decoder().state_dict(), dec)
    return adain.load_models(vgg, dec, device)


def load_style_pool():
    """(uint8 [M,96,96,3], CIFAR-class labels int64 [M]) of the STL-10 style pool (9 shared classes)."""
    root = config.cache_dir('ext') if config.SMOKE else config.find_cache('ext')
    path = os.path.join(root, 'style_pool.npz')
    if not os.path.exists(path):
        if not config.SMOKE:
            raise config.InputNotFound(f'{path} not found (R01c output, tlcnn-cache-ext)')
        print('[SMOKE] style pool absent: synthetic images (never valid for real runs)', flush=True)
        r = np.random.RandomState(0)
        shared = [c for c in range(10) if c != FROG]
        return r.randint(0, 255, (36, 96, 96, 3)).astype(np.uint8), np.array([shared[i % 9] for i in range(36)], dtype=np.int64)
    z = np.load(path)
    return z['images'], z['cifar_label'].astype(np.int64)


# ---------------------------------------------------------------------------------------------- the job
def cue_conflict(spec, ctx):
    device = ctx.device
    x_u8, y_test = rawsets.test_arrays()
    style_u8, style_labels = load_style_pool()
    per_class = 2 if config.SMOKE else CONTENT_PER_CLASS
    content_idx = select_content(y_test, per_class)
    content_labels = np.asarray(y_test)[content_idx]
    pairs = build_pairs(content_idx, content_labels, style_labels)
    enc, dec = load_adain(device)
    stim = stylise_pairs(enc, dec, x_u8[content_idx], style_u8, pairs, device)
    del enc, dec
    os.makedirs(os.path.join(config.work_dir(), 'cue_cache'), exist_ok=True)
    np.savez(os.path.join(config.work_dir(), 'cue_cache', 'cue_set.npz'), images=stim, content_idx=content_idx[pairs['content_pos']],
             style_pos=pairs['style_pos'], alpha=pairs['alpha'], content_label=pairs['content_label'],
             style_label=pairs['style_label'])
    pd.DataFrame({'content_test_index': content_idx[pairs['content_pos']], 'style_pool_index': pairs['style_pos'],
                  'alpha': pairs['alpha'], 'content_label': pairs['content_label'],
                  'style_label': pairs['style_label']}).to_csv(os.path.join(ctx.job_dir, 'cue_pairs.csv'), index=False)
    grid_png(stim[::max(1, len(stim) // 36)], os.path.join(ctx.job_dir, 'cue_grid.png'))
    clean_raw = [x_u8[content_idx]]                                        # clean content images, evaluation geometry
    by_arch = {}
    model_ids = list(spec['models'])
    if config.SMOKE:
        model_ids = model_ids[:4]
    for m in model_ids:
        by_arch.setdefault(evalbank.parse_model_id(m)['arch'], []).append(m)
    rows, preds = [], {}
    for arch, ids in by_arch.items():
        models = evalbank.load_models(arch, ids, device, ctx.ckpt_dir)
        content_eval = (rawsets.to_raw(clean_raw[0]) * 255.0).round().byte().permute(0, 2, 3, 1).numpy()
        for mid, model in models.items():
            info = evalbank.parse_model_id(mid)
            clean_ok = (predict(model, content_eval, device).argmax(1).numpy() == content_labels)[pairs['content_pos']]
            pred = masked_decision(predict(model, stim, device))
            preds[mid] = pred.astype(np.int8)
            ident = {'job_id': spec['job_id'], 'model_id': mid, 'revcore_sha': ctx.sha, 'seed': info['seed']}
            for alpha in (*ALPHAS, None):
                st = cue_stats(pred, pairs['content_label'], pairs['style_label'], clean_ok, pairs['alpha'], alpha,
                               (mid, 'all' if alpha is None else alpha))
                rows.append({**ident, 'n_images': st['n_pairs'], 'arch': arch, 'regime': info['regime'],
                             'alpha': 'all' if alpha is None else alpha, **st, 'clean_content_acc': float(clean_ok.mean())})
        del models
    pd.DataFrame(rows).to_csv(os.path.join(ctx.job_dir, 'cue_conflict.csv'), index=False)
    np.savez(os.path.join(ctx.job_dir, 'cue_predictions.npz'), model_ids=np.array(list(preds)),
             pred=np.stack(list(preds.values())), content_label=pairs['content_label'].astype(np.int8),
             style_label=pairs['style_label'].astype(np.int8), alpha=pairs['alpha'])
    allr = [r for r in rows if r['alpha'] == 'all']
    return {'models': len(preds), 'pairs': int(len(stim)), 'mean_shape_bias': float(np.nanmean([r['shape_bias'] for r in allr])),
            'min_decisive': int(min(r['n_decisive'] for r in allr))}, ['cue_conflict.csv', 'cue_pairs.csv', 'cue_predictions.npz',
                                                                       'cue_grid.png']


HANDLERS = {'cue_conflict': cue_conflict}
