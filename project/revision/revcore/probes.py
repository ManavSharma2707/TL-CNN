"""Per-layer representation probes (X8d, X8f, X16): forward hooks on the stage outputs (and on every Conv2d of
MobileNetV3), relative representation change RΔ, debiased linear CKA (unbiased HSIC), grating response with the
high-frequency preference index, band sensitivity and the per-layer activation-variance check.

All functions take RAW [0,1] image tensors [N,3,128,128] and apply the ImageNet normalisation themselves, so a corruption
is always applied before normalisation (CLAUDE.md section 2). Models are used in eval mode under no_grad, fp32.

Layers. `layer_modules(model, arch)` lists (name, module): the stage modules of `models.stages` for every architecture
and, for MobileNetV3, additionally every Conv2d below `features`. The depth of a layer is its position in the order in
which the hooks fire in a forward pass (a stage output comes after the convolutions inside it), normalised to [0, 1].
"""
import contextlib

import numpy as np
import torch
import torch.nn as nn

from .corruptions import fft_filter, jpeg
from .models import STAGE_NAMES, stages
from .transforms import normalize_batch

JPEG_QUALITIES = (5, 10, 30)                       # X8d
GRATING_FREQS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)     # cycles per image
GRATING_ORIENTATIONS = 8
GRATING_PHASES = 4
GRATING_CONTRAST = 0.5
HFI_CUTOFF = 16                                    # HFI_l = sum_{f >= 16} R / sum_f R
BAND_VARIANTS = (('low', 8), ('low', 16), ('high', 16), ('high', 32))
VARIANCE_FLOOR = 1e-8                              # layers with a smaller activation variance are excluded from CKA (X8f)
GROUP_BYTES = 1.5e9                                # feature storage per pass of the CKA collector


# ------------------------------------------------------------------------------ layers
def layer_modules(model, arch):
    """[(name, module)] of the probed layers (unordered by depth; see FeatureTap.order)."""
    named = dict(model.named_modules())
    out = [(n, named[n]) for n in STAGE_NAMES[arch]]
    if arch == 'mobilenetv3':
        stage_names = set(STAGE_NAMES[arch])
        for n, m in model.named_modules():
            if isinstance(m, nn.Conv2d) and n.startswith('features.') and n not in stage_names:
                out.append((n, m))
    return out


class FeatureTap:
    """Forward hooks on `layers`; `out[name]` holds the last output of every ACTIVE layer. `order` is filled by the first
    forward pass (the order in which the hooks fired)."""

    def __init__(self, model, arch, layers=None):
        self.model, self.out, self.order, self._seen = model, {}, [], set()
        self.mods = dict(layer_modules(model, arch))
        self.active = set(self.mods if layers is None else layers)
        self._handles = []

    def __enter__(self):
        for n, m in self.mods.items():
            self._handles.append(m.register_forward_hook(self._hook(n)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _hook(self, name):
        def hook(_m, _i, o):
            if name not in self._seen:
                self._seen.add(name)
                self.order.append(name)
            if name in self.active:
                self.out[name] = o
        return hook

    def forward(self, x_raw):
        """normalise -> model -> {layer: output} (the outputs stay on the model's device)."""
        self.out = {}
        with torch.no_grad():
            self.model(normalize_batch(x_raw))
        return self.out


def layer_order(model, arch, device):
    """Layer names in hook-firing order, from one forward pass."""
    model.eval()
    with FeatureTap(model, arch) as tap:
        tap.forward(torch.rand(1, 3, 128, 128, device=device))
        return list(tap.order)


# ------------------------------------------------------------------------------ RΔ and variance
class DeltaStats:
    """Streaming RΔ = ||h(x) - h(x')||_F / ||h(x)||_F per layer: the mean of the per-image ratios and the ratio over the
    whole set. Also the activation variance of the clean features."""

    def __init__(self):
        self.n = 0
        self.ratio_sum, self.d2, self.h2 = {}, {}, {}
        self.s1, self.s2, self.cnt = {}, {}, {}

    def add_clean(self, feats):
        for k, h in feats.items():
            h = h.double()
            self.s1[k] = self.s1.get(k, 0.0) + float(h.sum())
            self.s2[k] = self.s2.get(k, 0.0) + float((h * h).sum())
            self.cnt[k] = self.cnt.get(k, 0) + h.numel()

    def add_pair(self, feats, feats2):
        for k, h in feats.items():
            h, h2 = h.double().flatten(1), feats2[k].double().flatten(1)
            num = (h - h2).norm(dim=1)
            den = h.norm(dim=1)
            self.ratio_sum[k] = self.ratio_sum.get(k, 0.0) + float((num / den.clamp_min(1e-30)).sum())
            self.d2[k] = self.d2.get(k, 0.0) + float((num ** 2).sum())
            self.h2[k] = self.h2.get(k, 0.0) + float((den ** 2).sum())
        self.n += next(iter(feats.values())).shape[0]

    def result(self):
        return {k: {'rdelta_mean': self.ratio_sum[k] / self.n,
                    'rdelta_global': float(np.sqrt(self.d2[k] / max(self.h2[k], 1e-30)))} for k in self.ratio_sum}

    def variance(self):
        return {k: self.s2[k] / self.cnt[k] - (self.s1[k] / self.cnt[k]) ** 2 for k in self.s1}


def rdelta_layers(model, arch, x_raw, variants, device, batch=100):
    """variants: {name: raw tensor [N,3,H,W] of the transformed images, aligned with x_raw (see `make_variants`)}. Returns ({variant: {layer: {rdelta_mean, rdelta_global}}},
    {layer: clean activation variance}, [layer names in depth order])."""
    model.eval()
    stats = {v: DeltaStats() for v in variants}
    var_stats = DeltaStats()
    with FeatureTap(model, arch) as tap:
        for i in range(0, len(x_raw), batch):
            xb = x_raw[i:i + batch].to(device)
            clean = {k: v for k, v in tap.forward(xb).items()}
            var_stats.add_clean(clean)
            for name, vx in variants.items():
                other = tap.forward(vx[i:i + batch].to(device))
                stats[name].add_pair(clean, other)
        order = list(tap.order)
    return {v: s.result() for v, s in stats.items()}, var_stats.variance(), order


# ------------------------------------------------------------------------------ debiased linear CKA
def gram(x, device=None, chunk=8192):
    """Linear Gram matrix X X^T in float64 ([N,d] -> [N,N]), accumulated over column chunks (on `device` when given)."""
    x = x.flatten(1)
    k = None
    for j in range(0, x.shape[1], chunk):
        c = x[:, j:j + chunk]
        if device is not None:
            c = c.to(device)
        c = c.double()
        k = c @ c.T if k is None else k + c @ c.T
    return k


def hsic_unbiased(k, l):
    """Unbiased HSIC estimator (Song et al. 2012) from two Gram matrices [n,n], n >= 4."""
    n = k.shape[0]
    if n < 4:
        raise ValueError('the unbiased HSIC estimator needs at least 4 samples')
    k, l = k.clone(), l.clone()
    k.fill_diagonal_(0)
    l.fill_diagonal_(0)
    t1 = (k * l).sum()
    t2 = k.sum() * l.sum() / ((n - 1) * (n - 2))
    t3 = 2.0 / (n - 2) * (k.sum(0) @ l.sum(0))
    return (t1 + t2 - t3) / (n * (n - 3))


def cka_from_grams(k, l):
    """Debiased linear CKA of two Gram matrices; NaN when either self-HSIC is not positive."""
    hkl, hkk, hll = hsic_unbiased(k, l), hsic_unbiased(k, k), hsic_unbiased(l, l)
    if hkk <= 0 or hll <= 0:
        return float('nan')
    return float(hkl / torch.sqrt(hkk * hll))


def linear_cka_debiased(x, y, device=None):
    """Debiased linear CKA between feature matrices x [n,...] and y [n,...] (same n)."""
    return cka_from_grams(gram(x, device), gram(y, device))


def _layer_dims(model, arch, device, size=128):
    with FeatureTap(model, arch) as tap:
        out = tap.forward(torch.rand(1, 3, size, size, device=device))
        return {k: int(v[0].numel()) for k, v in out.items()}


def cka_layers(model, arch, x_raw, variants, device, batch=100, group_bytes=GROUP_BYTES):
    """Debiased linear CKA between the clean features and the features of every variant, per layer. Features are
    collected on the CPU in groups of layers (a group's storage stays under `group_bytes`), the Gram matrices are
    computed on `device` in float64. Returns ({variant: {layer: cka}}, {layer: clean activation variance}, order)."""
    model.eval()
    dims = _layer_dims(model, arch, device)
    n = len(x_raw)
    per_layer = {k: d * n * 4 * (1 + len(variants)) for k, d in dims.items()}
    groups, cur, size = [], [], 0
    for k in sorted(dims, key=lambda k: per_layer[k]):          # greedy packing, small layers together
        if cur and size + per_layer[k] > group_bytes:
            groups.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += per_layer[k]
    if cur:
        groups.append(cur)
    res = {v: {} for v in variants}
    var_stats = DeltaStats()
    order = None
    for gi, group in enumerate(groups):
        store = {k: {v: [] for v in ['clean', *variants]} for k in group}
        with FeatureTap(model, arch, layers=group) as tap:
            for i in range(0, n, batch):
                xb = x_raw[i:i + batch].to(device)
                feats = tap.forward(xb)
                for k in group:
                    store[k]['clean'].append(feats[k].flatten(1).float().cpu())
                var_stats.add_clean(feats)                 # every group's own layers (feats holds only the group)
                for name, vx in variants.items():
                    feats = tap.forward(vx[i:i + batch].to(device))
                    for k in group:
                        store[k][name].append(feats[k].flatten(1).float().cpu())
        for k in group:
            kx = gram(torch.cat(store[k]['clean']), device)
            for name in variants:
                res[name][k] = cka_from_grams(kx, gram(torch.cat(store[k][name]), device))
            del store[k]
    order = layer_order(model, arch, device)
    return res, var_stats.variance(), order


def cka_between_models(model_a, model_b, arch, x_raw, device, batch=100, group_bytes=GROUP_BYTES):
    """Debiased linear CKA between the layers of two models of one architecture on the same images (X16 / X8f).
    Returns ({layer: cka}, {layer: (var_a, var_b)}, order)."""
    model_a.eval()
    model_b.eval()
    dims = _layer_dims(model_a, arch, device)
    n = len(x_raw)
    groups, cur, size = [], [], 0
    for k in sorted(dims, key=lambda k: dims[k]):
        need = dims[k] * n * 4 * 2
        if cur and size + need > group_bytes:
            groups.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += need
    if cur:
        groups.append(cur)
    res, var = {}, {}
    sa, sb = DeltaStats(), DeltaStats()
    for gi, group in enumerate(groups):
        store = {k: ([], []) for k in group}
        with FeatureTap(model_a, arch, layers=group) as ta, FeatureTap(model_b, arch, layers=group) as tb:
            for i in range(0, n, batch):
                xb = x_raw[i:i + batch].to(device)
                fa, fb = ta.forward(xb), tb.forward(xb)
                for k in group:
                    store[k][0].append(fa[k].flatten(1).float().cpu())
                    store[k][1].append(fb[k].flatten(1).float().cpu())
                sa.add_clean(fa)
                sb.add_clean(fb)
        for k in group:
            res[k] = cka_from_grams(gram(torch.cat(store[k][0]), device), gram(torch.cat(store[k][1]), device))
            del store[k]
    va, vb = sa.variance(), sb.variance()
    var = {k: (va[k], vb[k]) for k in va}
    return res, var, layer_order(model_a, arch, device)


def cka_matrix(models, arch, x_raw, pairs, device, batch=100, group_bytes=GROUP_BYTES, max_layers=8):
    """Debiased linear CKA of many model pairs of one architecture on the same images (X16). `models` {id: model}, `pairs`
    [(id_a, id_b)]. Per group of layers (bounded by the feature bytes of one model and by `max_layers`, the Gram storage) the
    features of every model are collected once, each model's float64 Gram matrix is computed once, and all pairs are scored from
    the stored Grams -- the activations are not recomputed per pair. Same numbers as `cka_between_models` (tested).
    Returns ({(a, b): {layer: cka}}, {model_id: {layer: clean activation variance}}, layer order)."""
    ids = list(models)
    for m in models.values():
        m.eval()
    dims = _layer_dims(models[ids[0]], arch, device)
    n = len(x_raw)
    groups, cur, size = [], [], 0
    for k in sorted(dims, key=lambda k: dims[k]):
        need = dims[k] * n * 4
        if cur and (size + need > group_bytes or len(cur) >= max_layers):
            groups.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += need
    if cur:
        groups.append(cur)
    res = {p: {} for p in pairs}
    var_stats = {m: DeltaStats() for m in ids}
    for group in groups:
        grams = {}
        for mid in ids:
            store = {k: [] for k in group}
            with FeatureTap(models[mid], arch, layers=group) as tap:
                for i in range(0, n, batch):
                    feats = tap.forward(x_raw[i:i + batch].to(device))
                    for k in group:
                        store[k].append(feats[k].flatten(1).float().cpu())
                    var_stats[mid].add_clean(feats)             # this group's layers only; keys differ between groups
            for k in group:
                grams[(mid, k)] = gram(torch.cat(store[k]), device).cpu()
                del store[k]
        for k in group:
            gk = {mid: grams[(mid, k)].to(device) for mid in ids}
            selfh = {mid: hsic_unbiased(gk[mid], gk[mid]) for mid in ids}
            for a, b in pairs:
                if selfh[a] <= 0 or selfh[b] <= 0:
                    res[(a, b)][k] = float('nan')
                else:
                    res[(a, b)][k] = float(hsic_unbiased(gk[a], gk[b]) / torch.sqrt(selfh[a] * selfh[b]))
            del gk
        del grams
    return res, {m: s.variance() for m, s in var_stats.items()}, layer_order(models[ids[0]], arch, device)


# ------------------------------------------------------------------------------ gratings
def grating(freq, theta, phase, size=128, contrast=GRATING_CONTRAST):
    """Sinusoidal grating on mid-grey, [1,3,size,size] in [0,1]: 0.5 + 0.5 * contrast * sin(2 pi f (x cos t + y sin t) / size
    + phase) with x, y the pixel coordinates; `freq` is the radial frequency in cycles per image."""
    ax = torch.arange(size, dtype=torch.float64)
    yy, xx = torch.meshgrid(ax, ax, indexing='ij')
    arg = 2 * np.pi * freq * (xx * np.cos(theta) + yy * np.sin(theta)) / size + phase
    g = (0.5 + 0.5 * contrast * torch.sin(arg)).float()
    return g.expand(3, size, size).unsqueeze(0).contiguous()


def grating_batch(freq, size=128):
    """The 8 orientations x 4 phases of one frequency, [32,3,size,size]."""
    thetas = [np.pi * k / GRATING_ORIENTATIONS for k in range(GRATING_ORIENTATIONS)]
    phases = [2 * np.pi * k / GRATING_PHASES for k in range(GRATING_PHASES)]
    return torch.cat([grating(freq, t, p, size) for t in thetas for p in phases])


def grating_response(model, arch, device, freqs=GRATING_FREQS, size=128):
    """{layer: {freq: R}} with R = mean |activation| over images, channels and space for the gratings of that frequency minus
    the same quantity for the mid-grey image; plus {layer: baseline}."""
    model.eval()
    with FeatureTap(model, arch) as tap:
        base = {k: float(v.abs().mean()) for k, v in tap.forward(torch.full((1, 3, size, size), 0.5, device=device)).items()}
        resp = {k: {} for k in base}
        for f in freqs:
            feats = tap.forward(grating_batch(f, size).to(device))
            for k, v in feats.items():
                resp[k][f] = float(v.abs().mean()) - base[k]
        order = list(tap.order)
    return resp, base, order


def hfi(resp_by_freq, cutoff=HFI_CUTOFF):
    """High-frequency preference index sum_{f >= cutoff} R / sum_f R, with R clipped at 0 (a response below the mid-grey
    baseline carries no preference). NaN when no frequency responds."""
    r = {f: max(v, 0.0) for f, v in resp_by_freq.items()}
    tot = sum(r.values())
    return float(sum(v for f, v in r.items() if f >= cutoff) / tot) if tot > 0 else float('nan')


# ------------------------------------------------------------------------------ variants
def make_variants(x_raw, specs, batch=250):
    """{name: transformed copy of x_raw}: specs = {name: callable raw batch -> raw batch}. Computed once per job (the JPEG
    encoder is the slow part) and shared by every model and every layer group."""
    out = {}
    for name, fn in specs.items():
        out[name] = torch.cat([fn(x_raw[i:i + batch]) for i in range(0, len(x_raw), batch)])
    return out


def jpeg_specs(qualities=JPEG_QUALITIES):
    return {f'jpeg_q{q}': (lambda x, q=q: jpeg(x, quality=q)) for q in qualities}


def band_specs(bands=BAND_VARIANTS):
    return {f'{mode}_r{r}': (lambda x, mode=mode, r=r: fft_filter(x, r, mode)) for mode, r in bands}


@contextlib.contextmanager
def eval_mode(*models):
    """Put models in eval mode for the block (probes never change training state of a caller's model)."""
    states = [m.training for m in models]
    for m in models:
        m.eval()
    try:
        yield
    finally:
        for m, s in zip(models, states):
            m.train(s)
