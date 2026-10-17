"""Preflight: resolve every required data input (and sentinel files) in one pass and fail
within a minute with a plain list of everything missing and which notebook/dataset
produces it (CLAUDE.md section 3)."""
import os

from . import config


class MissingInputs(RuntimeError):
    pass


def _cifar10():
    from .data import cifar10_root
    return cifar10_root()


def _phase0(names):
    def resolve():
        missing, ambiguous = [], []
        for n in names:
            hits = config.find_files(n)
            (missing if not hits else ambiguous if len(hits) > 1 else []).append(n)
        if missing:
            raise config.InputNotFound(f"{len(missing)} phase0 checkpoint(s) not found, e.g. {missing[:3]}")
        if ambiguous:
            raise config.InputNotFound(f"ambiguous phase0 checkpoint(s): {ambiguous[:3]}")
        return f'{len(names)} files'
    return resolve


def _tin():
    from .data import tin_layout
    return tin_layout()


def _food():
    from .data import food101_layout
    return food101_layout()[0]


def _gtsrb():
    from .data import gtsrb_tables
    return gtsrb_tables()[0]


def _exdark():
    from .data import exdark_image_index
    return f'{len(exdark_image_index())} images'


def _imageclasslist():
    from .data import _unique_dir
    return _unique_dir(config.find_input('imageclasslist'), 'imageclasslist.txt', 'ExDark annotation list')


def _stl10():
    """STL-10 with class labels: the binary release (test_X.bin + test_y.bin) is the expected copy; the
    loader also accepts class folders / flat PNGs with a label file, but a copy without any labels
    (e.g. images only) fails here, in the first minute, instead of after the earlier jobs."""
    from .data import _walk_find
    root = config.find_input('stl10')
    bins = _walk_find(root, 'test_X.bin')
    if bins and os.path.exists(os.path.join(bins[0], 'test_y.bin')):
        return f'{root} (binary release with labels)'
    if any(r for r, _d, fs in os.walk(root) if any(q.lower().startswith('test') for q in r.split(os.sep))
           and os.path.basename(r).lower() in ('airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey',
                                               'ship', 'truck')):
        return f'{root} (class folders)'
    raise config.InputNotFound(f'STL-10 under {root} has no test labels (need test_X.bin + test_y.bin, or test*/<class>/ '
                               f'folders); top level: {sorted(os.listdir(root))[:10]}')


def _weights(archs):
    def resolve():
        if config.SMOKE:
            return 'SMOKE: random stand-in weights'
        from .models import find_weights_file, weights_filename
        missing = [weights_filename(a) for a in archs if not find_weights_file(a)]
        if missing:
            raise config.InputNotFound(f'missing {missing}')
        return f'{len(archs)} files'
    return resolve


def _cache_requirements(jobs):
    """Data inputs of build_cache jobs (R01a / R01b)."""
    reqs = []
    caches = {j['cache'] for j in jobs if j['type'] == 'build_cache'}
    subsets = {j.get('subset') for j in jobs if j['type'] == 'build_cache' and j['cache'] == 'ext_cstyle'}
    if caches & {'c10_jpeg', 'c10_codecs', 'c10_cbar'}:
        reqs.append(('cifar10 (folder name contains cifar-10 / cifar10, holds cifar-10-batches-py)', _cifar10,
                     'public CIFAR-10 dataset'))
    if 'ext_tin_split' in caches:
        reqs.append(('tiny-imagenet (holds wnids.txt)', _tin, 'public Tiny-ImageNet dataset'))
    if 'ext_food' in caches or 'food' in subsets:
        reqs.append(('food-101 (holds meta/classes.txt and images/)', _food, 'public Food-101 dataset'))
    if 'ext_gtsrb' in caches or 'gtsrb' in subsets:
        reqs.append(('gtsrb (holds Train.csv, Test.csv)', _gtsrb, 'public GTSRB dataset'))
    if 'ext_exdark' in caches:
        reqs.append(('exdark images', _exdark, 'public ExDark dataset'))
        reqs.append(('imageclasslist (holds imageclasslist.txt)', _imageclasslist,
                     'small annotation dataset (official ExDark list)'))
    if 'ext_style' in caches:
        reqs.append(('stl10', _stl10, 'public STL-10 dataset'))
    return reqs


def requirements_for_jobs(jobs):
    """List of (name, resolver, producer) needed by a job list."""
    reqs = []
    types = {j['type'] for j in jobs}
    if types & {'gate_eval', 'gate_train', 'timing', 'train', 'import_ckpt'}:
        reqs.append(('cifar10 (folder name contains cifar-10 / cifar10, holds cifar-10-batches-py)',
                     _cifar10, 'public CIFAR-10 dataset'))
    reqs += _cache_requirements(jobs)
    pre_archs = sorted({j['arch'] for j in jobs if j['type'] == 'train' and j['regime'] == 'pre'})
    if pre_archs:
        reqs.append(('tlcnn-weights (holds imagenet__<arch>.pt)', _weights(pre_archs),
                     'R00 output (weights/), published as a dataset'))
    from .jobs import phase0_ckpt_name
    ck = sorted({j['ckpt_name'] for j in jobs if j['type'] == 'gate_eval'} |
                {phase0_ckpt_name(j['arch'], r, j['seed']) for j in jobs if j['type'] == 'import_ckpt'
                 for r in ('pretrained', 'scratch')})
    if ck:
        reqs.append(('phase0 checkpoints base_*.pt', _phase0(ck),
                     'dataset published from the phase0 audit run (v1)'))
    return reqs


def check(requirements, smoke_ok=True):
    """`requirements`: list of (name, resolver, producer). Prints a table; raises
    MissingInputs listing every problem at once."""
    rows, problems = [], []
    for name, resolver, producer in requirements:
        try:
            where = resolver()
            rows.append((name, 'OK', str(where)))
        except Exception as e:  # noqa: BLE001
            rows.append((name, 'MISSING', str(e)))
            problems.append(f'  - {name}: {e}\n      produced by: {producer}')
    w = max([len(r[0]) for r in rows] + [10])
    print('PREFLIGHT')
    for n, st, wh in rows:
        print(f'  {n.ljust(w)}  {st:8s} {wh}')
    if problems:
        raise MissingInputs('Missing data inputs:\n' + '\n'.join(problems))
    print('preflight OK')
    return rows
