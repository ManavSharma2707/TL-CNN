"""`build_cache` jobs of R01b: preparation of the external datasets (S01).

  ext_tin_split  WordNet-disjoint A/B split of Tiny-ImageNet-200 (X6b) + overlap report
  ext_food       Food-disjoint class list (X6a) + stratified 400/50 train/val + official test
  ext_gtsrb      GTSRB index files (train/val split seed 42, labelled test)
  ext_exdark     the 2,853 ExDark images of Boat/Car/Cat/Dog with lighting type and sigma-hat
  ext_style      STL-10 style pool (9 classes shared with CIFAR-10) + AdaIN weights + check grid
  ext_cstyle     C-style corruptions (15 types x 5 severities) of a stratified 1,000-image subset

Outputs go to `config.cache_dir('ext')` (published as `tlcnn-cache-ext`). Under REVCORE_SMOKE=1
the jobs run on tiny synthetic datasets and skip what needs the network.
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd
from PIL import Image

from . import cache as cachelib
from . import conditions, config, data, thirdparty
from .cachebuild import _row, _finish_job, seed32, smoke_skipped  # noqa: F401
from .seeding import deterministic_rng

CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
# STL-10 classes shared with CIFAR-10 (frog is missing from STL-10; monkey from CIFAR-10); 'car' = automobile
SHARED9 = {'airplane': 'airplane', 'bird': 'bird', 'car': 'automobile', 'cat': 'cat', 'deer': 'deer',
           'dog': 'dog', 'horse': 'horse', 'ship': 'ship', 'truck': 'truck'}

# Food-101 classes excluded on a conservative manual basis (X6a starting set; see MANUAL_REASON)
FOOD_MANUAL = ['hot_dog', 'pizza', 'hamburger', 'ice_cream', 'frozen_yogurt', 'guacamole',
               'spaghetti_carbonara', 'breakfast_burrito', 'chocolate_mousse', 'bread_pudding', 'french_toast']
MANUAL_REASON = {
    'hot_dog': 'ImageNet-1k class hotdog', 'pizza': 'ImageNet-1k class pizza',
    'hamburger': 'ImageNet-1k class cheeseburger (same food family)', 'ice_cream': 'ImageNet-1k class ice cream',
    'frozen_yogurt': 'frozen dairy dessert; visually/semantically ice cream (ImageNet-1k class)',
    'guacamole': 'ImageNet-1k class guacamole', 'spaghetti_carbonara': 'ImageNet-1k class carbonara',
    'breakfast_burrito': 'ImageNet-1k class burrito',
    'chocolate_mousse': 'conservative: ImageNet-1k has chocolate sauce / trifle (dessert family)',
    'bread_pudding': 'conservative: ImageNet-1k has trifle (dessert family)',
    'french_toast': 'conservative: bread-based breakfast dish near ImageNet-1k bread classes',
}


# ----------------------------------------------------------------------------- helpers
def smoke_or_real(real, smoke):
    return smoke if config.SMOKE else real


def ensure_wordnet():
    """Return nltk's wordnet corpus reader, downloading the corpus when the run may use the
    network. Raises (never silently degrades) if it cannot be had."""
    import nltk
    from nltk.corpus import wordnet as wn
    try:
        wn.synsets('dog')
        return wn
    except LookupError:
        if not config.allow_download():
            raise RuntimeError('WordNet corpus is not installed and the network is not allowed (SMOKE)')
        nltk.download('wordnet', quiet=True)
        wn.synsets('dog')
        return wn


def _write_json(ctx, root, name, obj):
    os.makedirs(root, exist_ok=True)
    for d in (root, ctx.job_dir):
        with open(os.path.join(d, name), 'w') as f:
            json.dump(obj, f, indent=1, default=str)


def _file_row(spec, ctx, cond_id, family, n, path, extra=None):
    r = {'job_id': spec['job_id'], 'model_id': 'cache', 'revcore_sha': ctx.sha, 'seed': None, 'n_images': n,
         'cond_id': cond_id, 'family': family, 'codec': 'none', 'level': 0, 'resolution_encoded': 0, 'n': n,
         'sha256_of_cache': cachelib.file_sha256(path) if os.path.isfile(path) else '',
         'encoder_version': 'revcore.extbuild', 'command': spec['job_id']}
    r.update(extra or {})
    return r


def _finish_ext(spec, ctx, rows, extra):
    root = config.cache_dir('ext')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ctx.job_dir, 'cache_meta.csv'), index=False)
    cachelib.append_cache_meta(os.path.join(root, 'cache_meta.csv'), rows)
    return dict(extra), ['cache_meta.csv']


# -------------------------------------------------------------------------- ext_tin_split
def _synset(wn, wnid):
    return wn.synset_from_pos_and_offset('n', int(wnid[1:]))


def _chosen_path(syn):
    """Deepest hypernym path root->synset (ties: lexicographic) as a list of synset names."""
    paths = [[s.name() for s in p] for p in syn.hypernym_paths()]
    return sorted(paths, key=lambda p: (-len(p), p))[0]


def tin_clusters(paths, depth):
    """cluster id of every wnid: the hypernym at index `depth` of its path, or the synset
    itself when its path is shorter."""
    out = {}
    for w, p in paths.items():
        out.setdefault(p[depth] if len(p) > depth else p[-1], []).append(w)
    return out


def greedy_balance(clusters):
    """Assign whole clusters, largest first, always to the currently smaller group."""
    a, b, assign = [], [], {}
    for name, members in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        tgt = a if len(a) <= len(b) else b
        tgt.extend(members)
        assign[name] = 'A' if tgt is a else 'B'
    return sorted(a), sorted(b), assign


def ext_tin_split(spec, ctx):
    wn = ensure_wordnet()
    base = data.tin_layout()
    wnids = data.tin_wnids(base)
    min_clusters = smoke_or_real(20, 4)
    paths = {w: _chosen_path(_synset(wn, w)) for w in wnids}
    table, chosen = [], None
    for d in range(1, max(len(p) for p in paths.values())):
        cl = tin_clusters(paths, d)
        a, b, assign = greedy_balance(cl)
        imb = abs(len(a) - len(b))
        table.append({'depth': d, 'n_clusters': len(cl), 'imbalance': imb})
        if chosen is None and len(cl) >= min_clusters and imb <= max(2, round(0.1 * len(wnids))):
            chosen = (d, cl, a, b, assign)
    if chosen is None:
        raise RuntimeError(f'no depth gives >= {min_clusters} clusters and a balanced split: {table}')
    d, cl, A, B, assign = chosen
    shared = []
    for wa in A:
        for wb in B:
            pa, pb = paths[wa], paths[wb]
            k = 0
            while k < min(len(pa), len(pb)) and pa[k] == pb[k]:
                k += 1
            shared.append(k - 1)              # index of the deepest shared node (root = 0)
    words = {}
    wfile = os.path.join(base, 'words.txt')
    if os.path.exists(wfile):
        for line in open(wfile, encoding='utf-8'):
            p = line.rstrip('\n').split('\t')
            if len(p) == 2:
                words[p[0]] = p[1]
    out = {
        'method': 'cluster by the hypernym at path index d* (deepest hypernym path of each synset); d* = the '
                  'shallowest depth with >= min_clusters clusters and |A|-|B| <= 10 percent of the classes; whole '
                  'clusters assigned greedily (largest first) to the smaller group',
        'd_star': d, 'min_clusters': min_clusters, 'n_classes': len(wnids), 'A': A, 'B': B,
        'cluster_assignment': assign, 'clusters': {k: sorted(v) for k, v in cl.items()},
        'depth_table': table,
        'overlap_report': {
            'max_shared_ancestor_depth': int(max(shared)), 'bound_d_star_minus_1': d - 1,
            'n_cross_pairs': len(shared), 'shared_depth_histogram': {str(k): int(v) for k, v in
                                                                      zip(*np.unique(shared, return_counts=True))},
            'cluster_sizes': sorted((len(v) for v in cl.values()), reverse=True),
            'n_A': len(A), 'n_B': len(B)},
        'names': {w: words.get(w, '') for w in wnids},
        'wordnet': 'nltk wordnet 3.0 (ImageNet synset offsets)'}
    assert out['overlap_report']['max_shared_ancestor_depth'] <= d - 1, 'A/B share a hypernym below d*'
    root = config.cache_dir('ext')
    _write_json(ctx, root, 'tin_split.json', out)
    row = _file_row(spec, ctx, 'tin_split', 'tin_split', len(wnids), os.path.join(root, 'tin_split.json'))
    return _finish_ext(spec, ctx, [row], {'d_star': d, 'n_A': len(A), 'n_B': len(B),
                                          'max_shared_depth': out['overlap_report']['max_shared_ancestor_depth'],
                                          'n_clusters': len(cl)})


# ------------------------------------------------------------------------------ ext_food
def imagenet_wnids():
    import timm.data
    return list(timm.data.ImageNetInfo().label_names())


def _closure(syn, fn):
    seen, stack = set(), [syn]
    while stack:
        s = stack.pop()
        for t in fn(s):
            if t not in seen:
                seen.add(t)
                stack.append(t)
    return seen


def food_overlap(wn, name, in_synsets):
    """Auto-detected overlap of a Food-101 class with ImageNet-1k: reason string or ''.
    A class overlaps when one of its WordNet noun synsets equals, is an ancestor of, or is a
    descendant of an ImageNet-1k synset."""
    for f in wn.synsets(name, pos='n'):
        if f in in_synsets:
            return f'WordNet synset {f.name()} is an ImageNet-1k class'
        desc = _closure(f, lambda s: s.hyponyms())
        hit = desc & in_synsets
        if hit:
            return f'{f.name()} is an ancestor of ImageNet-1k class {sorted(h.name() for h in hit)[0]}'
        anc = _closure(f, lambda s: s.hypernyms())
        hit = anc & in_synsets
        if hit:
            return f'{f.name()} is a descendant of ImageNet-1k class {sorted(h.name() for h in hit)[0]}'
    return ''


def ext_food(spec, ctx):
    wn = ensure_wordnet()
    images, meta = data.food101_layout()
    classes = [l.strip() for l in open(os.path.join(meta, 'classes.txt')) if l.strip()]
    train = [l.strip() for l in open(os.path.join(meta, 'train.txt')) if l.strip()]
    test = [l.strip() for l in open(os.path.join(meta, 'test.txt')) if l.strip()]
    in_syn = {_synset(wn, w) for w in imagenet_wnids()}
    excluded, kept = {}, []
    for c in classes:
        auto = food_overlap(wn, c, in_syn)
        if c in FOOD_MANUAL:
            excluded[c] = {'reason': MANUAL_REASON[c], 'source': 'manual' + ('+wordnet' if auto else ''),
                           'wordnet': auto}
        elif auto:
            excluded[c] = {'reason': auto, 'source': 'wordnet', 'wordnet': auto}
        else:
            kept.append(c)
    n_tr, n_va = smoke_or_real((400, 50), (3, 1))
    label = {c: i for i, c in enumerate(sorted(kept))}
    by_class = {}
    for t in train:
        by_class.setdefault(t.split('/')[0], []).append(t)
    rows = []
    for c in sorted(kept):
        items = sorted(by_class[c])
        perm = deterministic_rng('food_subset', c, 42).permutation(len(items))
        for j, k in enumerate(perm[:n_tr + n_va]):
            rows.append((items[k], c, label[c], 'train' if j < n_tr else 'val'))
    for t in sorted(test):
        c = t.split('/')[0]
        if c in label:
            rows.append((t, c, label[c], 'test'))
    df = pd.DataFrame(rows, columns=['path', 'class', 'label', 'split'])
    df['path'] = df['path'] + '.jpg'
    root = config.cache_dir('ext')
    os.makedirs(root, exist_ok=True)
    df.to_csv(os.path.join(root, 'food_disjoint_index.csv'), index=False)
    df.to_csv(os.path.join(ctx.job_dir, 'food_disjoint_index.csv'), index=False)
    cls_json = {'kept': sorted(kept), 'excluded': excluded, 'n_kept': len(kept), 'n_excluded': len(excluded),
                'label': label, 'split_sizes': df.split.value_counts().to_dict(), 'subset_seed': 42,
                'train_per_class': n_tr, 'val_per_class': n_va, 'manual_list': FOOD_MANUAL,
                'imagenet_synsets': len(in_syn)}
    _write_json(ctx, root, 'food_disjoint_classes.json', cls_json)
    for c, v in sorted(excluded.items()):
        ctx.log(f'  excluded {c}: {v["reason"]}')
    rows_meta = [_file_row(spec, ctx, 'food_disjoint_classes', 'food', len(kept),
                           os.path.join(root, 'food_disjoint_classes.json')),
                 _file_row(spec, ctx, 'food_disjoint_index', 'food', len(df),
                           os.path.join(root, 'food_disjoint_index.csv'))]
    return _finish_ext(spec, ctx, rows_meta, {'n_kept': len(kept), 'n_excluded': len(excluded),
                                              'split_sizes': cls_json['split_sizes']})


# ----------------------------------------------------------------------------- ext_gtsrb
def ext_gtsrb(spec, ctx):
    root_in, tr, te = data.gtsrb_tables()
    perm = np.random.RandomState(42).permutation(len(tr))
    n_val = max(1, int(round(0.1 * len(tr))))
    split = np.array(['train'] * len(tr), dtype=object)
    split[perm[:n_val]] = 'val'
    df = pd.concat([pd.DataFrame({'path': tr.Path, 'label': tr.ClassId.astype(int), 'split': split}),
                    pd.DataFrame({'path': te.Path, 'label': te.ClassId.astype(int), 'split': 'test'})],
                   ignore_index=True)
    if not config.SMOKE:
        if len(tr) != 39209 or len(te) != 12630:
            raise AssertionError(f'GTSRB sizes {len(tr)}/{len(te)} differ from the official 39209/12630')
    if df.label.nunique() > 43:
        raise AssertionError('more than 43 GTSRB classes')
    root = config.cache_dir('ext')
    os.makedirs(root, exist_ok=True)
    df.to_csv(os.path.join(root, 'gtsrb_index.csv'), index=False)
    df.to_csv(os.path.join(ctx.job_dir, 'gtsrb_index.csv'), index=False)
    row = _file_row(spec, ctx, 'gtsrb_index', 'gtsrb', len(df), os.path.join(root, 'gtsrb_index.csv'))
    return _finish_ext(spec, ctx, [row], {'sizes': df.split.value_counts().to_dict(), 'classes': int(df.label.nunique()),
                                          'split_seed': 42})


# ---------------------------------------------------------------------------- ext_exdark
def _sigma_hat(path):
    from skimage.restoration import estimate_sigma
    with Image.open(path) as im:
        w, h = im.size
        arr = np.asarray(im.convert('RGB'), dtype=np.float64) / 255.0
    return w, h, float(estimate_sigma(arr, channel_axis=-1, average_sigmas=True))


def ext_exdark(spec, ctx):
    ann_root = config.find_input('imageclasslist')
    ann = os.path.join(data._unique_dir(ann_root, 'imageclasslist.txt', 'ExDark annotation list'), 'imageclasslist.txt')
    df_all = data.read_imageclasslist(ann)
    sel = df_all[df_all.class_name.isin(list(data.EXDARK_TO_CIFAR))].reset_index(drop=True)
    if not config.SMOKE and len(sel) != 2853:
        raise AssertionError(f'expected 2853 ExDark images of Boat/Car/Cat/Dog, found {len(sel)}')
    idx = data.exdark_image_index()
    missing = [n for n in sel.name if n.lower() not in idx]
    if missing:
        raise FileNotFoundError(f'{len(missing)} listed ExDark images are not in the attached dataset, e.g. {missing[:3]}')
    paths = [idx[n.lower()] for n in sel.name]
    nproc = 1 if config.SMOKE else min(4, os.cpu_count() or 1)
    if nproc > 1:
        import multiprocessing as mp
        with mp.get_context().Pool(nproc) as pool:
            res = pool.map(_sigma_hat, paths, chunksize=32)
    else:
        res = [_sigma_hat(p) for p in paths]
    sel['width'], sel['height'], sel['sigma_hat'] = zip(*res)
    sel['cifar_class'] = sel.class_name.map(data.EXDARK_TO_CIFAR)
    sel['label'] = sel.cifar_class.map({c: i for i, c in enumerate(CIFAR_CLASSES)})
    sel['sigma_quartile'] = (pd.qcut(sel.sigma_hat.rank(method='first'), 4, labels=False) + 1) if len(sel) >= 4 else 1
    root = config.cache_dir('ext')
    os.makedirs(root, exist_ok=True)
    out = sel[['name', 'class_name', 'cifar_class', 'label', 'light_id', 'light_name', 'inout', 'split',
               'width', 'height', 'sigma_hat', 'sigma_quartile']]
    out.to_csv(os.path.join(root, 'exdark4_index.csv'), index=False)
    out.to_csv(os.path.join(ctx.job_dir, 'exdark4_index.csv'), index=False)
    row = _file_row(spec, ctx, 'exdark4', 'exdark', len(out), os.path.join(root, 'exdark4_index.csv'),
                    {'mean_psnr': None})
    return _finish_ext(spec, ctx, [row], {
        'n': len(out), 'class_counts': out.class_name.value_counts().to_dict(),
        'sigma_hat_quartile_edges': [float(v) for v in out.sigma_hat.quantile([.25, .5, .75])],
        'light_counts': out.light_name.value_counts().to_dict()})


# ----------------------------------------------------------------------------- ext_style
def _grid_png(rows, path):
    """rows: list of list of uint8 HxWx3 images (same size) -> one PNG."""
    h, w = rows[0][0].shape[:2]
    canvas = np.zeros((h * len(rows), w * len(rows[0]), 3), np.uint8)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            canvas[i * h:(i + 1) * h, j * w:(j + 1) * w] = im
    Image.fromarray(canvas).save(path)


def ext_style(spec, ctx):
    import torch
    from . import adain
    x, y, names = data.stl10_test()
    keep = [i for i, c in enumerate(y) if names[c] in SHARED9]
    x, y = x[keep], y[keep]
    root = config.cache_dir('ext')
    os.makedirs(root, exist_ok=True)
    npz = os.path.join(root, 'style_pool.npz')
    cmap = np.array([CIFAR_CLASSES.index(SHARED9[names[c]]) for c in y], dtype=np.int16)
    np.savez(npz, images=x, stl_label=y.astype(np.int16), cifar_label=cmap,
             stl_class_names=np.array(names), shared9=np.array(sorted(SHARED9.values())))
    summary = {'style_pool_n': int(len(x)), 'per_class': {SHARED9[names[c]]: int((y == c).sum())
                                                          for c in np.unique(y)}}
    rows = [_file_row(spec, ctx, 'style_pool', 'stl10', len(x), npz)]
    if not config.allow_download():
        summary['adain'] = 'smoke_skipped (needs internet)'
        print('[SMOKE] AdaIN weights not fetched (needs internet)')
        return _finish_ext(spec, ctx, rows, summary)
    try:
        files = thirdparty.fetch_adain(os.path.join(root, 'adain'))
    except Exception as e:  # noqa: BLE001 - recorded loudly: R12b must train the decoder (D-entry)
        info = {'adain_available': False, 'error': f'{type(e).__name__}: {e}',
                'plan': 'train the AdaIN decoder inside R12b (record a D-entry)'}
        _write_json(ctx, root, 'adain_unavailable.json', info)
        print('AdaIN weights could not be fetched:', info['error'])
        summary.update(info)
        return _finish_ext(spec, ctx, rows, summary)
    enc, dec = adain.load_models(files['vgg_normalised.pth'], files['decoder.pth'])
    # four sample pairs: content of class a, style of a different class b; STL 96 px -> 256
    pairs = []
    cls = np.unique(y)
    for k in range(4):
        a, b = cls[k % len(cls)], cls[(k + 3) % len(cls)]
        ia = np.flatnonzero(y == a)[k]
        ib = np.flatnonzero(y == b)[k + 1]
        pairs.append((ia, ib))

    def up(a):
        return torch.from_numpy(np.array(Image.fromarray(a).resize((256, 256), Image.BICUBIC))).permute(2, 0, 1).float() / 255
    c = torch.stack([up(x[i]) for i, _ in pairs])
    s = torch.stack([up(x[j]) for _, j in pairs])
    out = adain.stylize(enc, dec, c, s, alpha=1.0)
    d_content = float((out - c).abs().mean())
    ok = bool(torch.isfinite(out).all() and d_content > 0.02 and float(out.std()) > 0.05)
    to8 = lambda t: (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)  # noqa: E731
    _grid_png([[to8(t) for t in c], [to8(t) for t in s], [to8(t) for t in out]], os.path.join(root, 'adain_check.png'))
    _grid_png([[to8(t) for t in c], [to8(t) for t in s], [to8(t) for t in out]], os.path.join(ctx.job_dir, 'adain_check.png'))
    info = {'adain_available': True, 'sha256': {n: thirdparty.ADAIN_FILES[n][1] for n in files},
            'check_mean_abs_diff_from_content': d_content, 'check_ok': ok}
    _write_json(ctx, root, 'adain_manifest.json', info)
    summary.update(info)
    if not ok:
        raise AssertionError(f'AdaIN sanity check failed: {info}')
    return _finish_ext(spec, ctx, rows, summary)


# ---------------------------------------------------------------------------- ext_cstyle
def _cstyle_subset(dataset):
    """(list of (PIL-loadable path), labels, base transform) for the C-style subset."""
    import torchvision.transforms as T
    root = config.cache_dir('ext')
    if dataset == 'gtsrb':
        gt_root, _tr, _te = data.gtsrb_tables()
        df = pd.read_csv(os.path.join(root, 'gtsrb_index.csv'))
        df = df[df.split == 'test'].reset_index(drop=True)
        paths = [os.path.join(gt_root, p) for p in df.path]
        geom = T.Compose([T.Resize(146), T.CenterCrop(128)])
        prefix = 'gt'
    elif dataset == 'food':
        images, _meta = data.food101_layout()
        df = pd.read_csv(os.path.join(root, 'food_disjoint_index.csv'))
        df = df[df.split == 'test'].reset_index(drop=True)
        paths = [os.path.join(images, p) for p in df.path]
        geom = T.Compose([T.Resize(256), T.CenterCrop(224)])
        prefix = 'fd'
    else:
        raise ValueError(f'ext_cstyle dataset must be gtsrb or food, got {dataset!r}')
    n = smoke_or_real(1000, 8)
    sub = data.stratified_subset(df.label.values, n, 42)
    return prefix, [paths[i] for i in sub], df.label.values[sub], geom, sub


def patch_imagecorruptions():
    """Compatibility shims for imagecorruptions 1.1.2 on current numpy / scikit-image (D-033). Same
    semantics, only the removed spellings: `np.float_` (numpy 2, used by fog) and
    `gaussian(..., multichannel=True)` (scikit-image >= 0.21, used by glass_blur) which is
    `channel_axis=-1`. Idempotent; applied in every worker process."""
    import imagecorruptions.corruptions as ic
    if not hasattr(np, 'float_'):
        np.float_ = np.float64
    if not getattr(ic.gaussian, '_revcore_shim', False):
        orig = ic.gaussian

        def gaussian(image, *args, **kw):
            if kw.pop('multichannel', False):
                kw.setdefault('channel_axis', -1)
            return orig(image, *args, **kw)
        gaussian._revcore_shim = True
        ic.gaussian = gaussian


def _cstyle_task(task):
    """One (corruption, severity) of one dataset: corrupt every subset image and write PNGs."""
    patch_imagecorruptions()
    from imagecorruptions import corrupt
    out_dir, corr, sev, base_paths, prefix = task
    os.makedirs(out_dir, exist_ok=True)
    marker = os.path.join(out_dir, '_done')
    if os.path.exists(marker):
        return out_dir, len(base_paths)
    for i, p in enumerate(base_paths):
        arr = np.array(Image.open(p).convert('RGB'))
        np.random.seed(seed32('cstyle', prefix, corr, sev, i))
        res = np.asarray(corrupt(arr, corruption_name=corr, severity=sev))
        res = np.clip(res, 0, 255).astype(np.uint8)
        Image.fromarray(res).save(os.path.join(out_dir, f'{i:04d}.png'))
    open(marker, 'w').write('ok')
    return out_dir, len(base_paths)


def ext_cstyle(spec, ctx):
    from imagecorruptions import get_corruption_names
    names = list(get_corruption_names('common'))
    if names != conditions.CSTYLE_CORRUPTIONS:
        raise AssertionError(f'imagecorruptions common set {names} differs from the registry')
    ds = spec['subset']
    prefix, src_paths, labels, geom, sub = _cstyle_subset(ds)
    root = os.path.join(config.cache_dir('ext'), 'cstyle', ds)
    os.makedirs(root, exist_ok=True)
    clean_dir = os.path.join(root, 'clean')
    os.makedirs(clean_dir, exist_ok=True)
    base_dir = os.path.join(root, '_base')          # geometry-applied uint8 base images (inputs of the corruptions)
    os.makedirs(base_dir, exist_ok=True)
    base_paths = []
    for i, p in enumerate(src_paths):
        bp = os.path.join(base_dir, f'{i:04d}.png')
        if not os.path.exists(bp):
            Image.fromarray(np.array(geom(Image.open(p).convert('RGB')))).save(bp)
            Image.open(bp).save(os.path.join(clean_dir, f'{i:04d}.png'))
        base_paths.append(bp)
    pd.DataFrame({'index': range(len(src_paths)), 'subset_position': sub, 'label': labels,
                  'source': [os.path.relpath(p, os.path.dirname(os.path.dirname(p))) for p in src_paths]}) \
        .to_csv(os.path.join(root, 'index.csv'), index=False)
    corrs = smoke_or_real(names, names[:2])
    sevs = smoke_or_real(range(1, 6), range(1, 3))
    tasks = [(os.path.join(root, c, str(s)), c, s, base_paths, prefix) for c in corrs for s in sevs]
    nproc = 1 if config.SMOKE else min(4, os.cpu_count() or 1)
    t0 = time.time()
    if nproc > 1:
        import multiprocessing as mp
        with mp.get_context().Pool(nproc) as pool:
            done = list(pool.imap_unordered(_cstyle_task, tasks))
    else:
        done = [_cstyle_task(t) for t in tasks]
    ctx.log(f'  {len(done)} (corruption, severity) folders for {ds} in {time.time() - t0:.0f}s')
    rows = []
    for c in corrs:
        for s in sevs:
            cid = f'{prefix}cstyle_{c}_s{s}'
            rows.append({'job_id': spec['job_id'], 'model_id': 'cache', 'revcore_sha': ctx.sha, 'seed': None,
                         'n_images': len(base_paths), 'cond_id': cid, 'family': 'cstyle', 'codec': 'none',
                         'level': s, 'resolution_encoded': 0, 'n': len(base_paths),
                         'encoder_version': f'imagecorruptions {_ic_version()}',
                         'command': f'corrupt(img, corruption_name={c!r}, severity={s}); '
                                    f'np.random.seed(sha256(cstyle|{prefix}|{c}|{s}|i))',
                         'sha256_of_cache': ''})
    return _finish_ext(spec, ctx, rows, {'dataset': ds, 'n_subset': len(base_paths), 'folders': len(done)})


def _ic_version():
    try:
        import importlib.metadata as md
        return md.version('imagecorruptions')
    except Exception:  # noqa: BLE001
        return 'unknown'


HANDLERS = {'ext_tin_split': ext_tin_split, 'ext_food': ext_food, 'ext_gtsrb': ext_gtsrb,
            'ext_exdark': ext_exdark, 'ext_style': ext_style, 'ext_cstyle': ext_cstyle}
