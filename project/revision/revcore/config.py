"""Frozen recipe constants, seed lists, paths and input discovery.

Constants are copied from the v1 core block (cell 2). Any deviation from the recipe must be
an explicit, named experimental factor in the job spec (CLAUDE.md section 2).
"""
import os
import glob

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_SIZE = 128
BATCH_SIZE = 256
# loader workers: 2 on Kaggle (4 vCPU). A launch setting of other compute targets (AWS, ARCHITECTURE section 8); it changes
# the augmentation random stream, not the recipe (MEMORY D-051). The default is the value of every run so far.
NUM_WORKERS = int(os.environ.get('REVCORE_NUM_WORKERS', '2'))
EPOCHS = 12
WEIGHT_DECAY = 1e-4
PEAK_LR = 1e-3
WARMUP_FRAC = 0.30
VAL_SPLIT = 5000
VAL_SPLIT_SEED = 42

CORE10 = [42, 123, 2026, 0, 1, 2, 3, 4, 5, 6]
EXT5 = [42, 123, 2026, 0, 1]
SEC3 = [42, 123, 2026]

ARCHS = ['mobilenetv3', 'shufflenetv2', 'mobilevit']
REGIMES = ['scratch', 'pretrained']
ARCH_SHORT = {'mobilenetv3': 'mnv3', 'shufflenetv2': 'shuf', 'mobilevit': 'mvit'}
ARCH_LONG = {v: k for k, v in ARCH_SHORT.items()}
REGIME_SHORT = {'pretrained': 'pre', 'scratch': 'scr'}
REGIME_LONG = {v: k for k, v in REGIME_SHORT.items()}

CIFAR10C_CORRUPTIONS = [
    'gaussian_noise', 'shot_noise', 'impulse_noise',
    'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
    'snow', 'frost', 'fog', 'brightness',
    'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression',
]

SMOKE = os.environ.get('REVCORE_SMOKE', '0') == '1'


def allow_download():
    """Network use (weights, third-party code, corpora) is permitted in real runs; in SMOKE
    mode only when REVCORE_ALLOW_DOWNLOAD=1 (the self-containment check blocks the network)."""
    return (not SMOKE) or os.environ.get('REVCORE_ALLOW_DOWNLOAD') == '1'

TIME_BUDGET_H = float(os.environ.get('TIME_BUDGET_H', '8.0'))

# In SMOKE mode the validation split shrinks with the synthetic dataset; the real value
# is VAL_SPLIT.
SMOKE_VAL_SPLIT = 128


def val_split():
    return SMOKE_VAL_SPLIT if SMOKE else VAL_SPLIT


# --------------------------------------------------------------------------- paths
def input_root():
    return os.environ.get('REVCORE_INPUT', '/kaggle/input')


def work_dir():
    """Working directory: /kaggle/working on Kaggle, ./work (or REVCORE_WORK) elsewhere."""
    w = os.environ.get('REVCORE_WORK')
    if w:
        return w
    if os.path.isdir('/kaggle/working'):
        return '/kaggle/working'
    return os.path.abspath('work')


def out_dir():
    return os.path.join(work_dir(), 'out')


def ckpt_dir():
    return os.path.join(work_dir(), 'ckpt')


def bank_dir():
    return os.path.join(work_dir(), 'bank')


def weights_dir():
    return os.path.join(work_dir(), 'weights')


def cache_dir(group):
    """Where a cache-building notebook writes its output: <work>/cache/<group> (group is
    `c10` for R01a, `ext` for R01b). The notebook output is later published as a dataset
    whose folder name contains `tlcnn-cache-<group>`; consumers read it with
    `find_cache(group)`."""
    return os.path.join(work_dir(), 'cache', group)


def find_cache(group, must_contain=None):
    """Root of an attached cache dataset (`tlcnn-cache-<group>`): its `cache/<group>` folder
    when the dataset holds a notebook output, else the dataset folder itself."""
    base = find_input(f'tlcnn-cache-{group}')
    nested = os.path.join(base, 'cache', group)
    root = nested if os.path.isdir(nested) else base
    if must_contain and not os.path.exists(os.path.join(root, must_contain)):
        raise InputNotFound(f'{root} does not contain {must_contain}')
    return root


class InputNotFound(RuntimeError):
    pass


def _walk_dirs(base, max_depth=5):
    for root, dirs, _files in os.walk(base):
        depth = root[len(base):].count(os.sep)
        if depth >= max_depth:
            dirs[:] = []
        for d in dirs:
            yield os.path.join(root, d)


def find_input(fragment, aliases=(), exclude=(), must_contain=None, required=True):
    """Resolve an attached data input by folder-name fragment.

    A directory matches if its (lower-cased) name contains `fragment` or any alias, and
    contains none of the `exclude` substrings. `must_contain` is a child name that must
    exist (lets nested duplicate folders resolve to the usable level). Candidates nested
    inside another valid candidate are dropped. Zero or several remaining matches raise
    InputNotFound (when required) so the problem is visible on Day 1.
    """
    base = input_root()
    names = [fragment.lower()] + [a.lower() for a in aliases]
    excl = [e.lower() for e in exclude]
    found = []
    if os.path.isdir(base):
        for p in _walk_dirs(base):
            n = os.path.basename(p).lower()
            if not any(a in n for a in names):
                continue
            if any(e in n for e in excl):
                continue
            if must_contain is not None and not os.path.exists(os.path.join(p, must_contain)):
                continue
            found.append(p)
    pruned = [p for p in found
              if not any(q != p and p.startswith(q + os.sep) for q in found)]
    if len(pruned) == 1:
        return pruned[0]
    if not required and not pruned:
        return None
    if not pruned:
        raise InputNotFound(f"no input directory matching {names} (exclude={excl}, "
                            f"must_contain={must_contain}) under {base}")
    raise InputNotFound(f"ambiguous input {names}: {sorted(pruned)}")


def find_files(pattern, root=None):
    """Recursive glob under the input root (used for phase0 `base_*.pt`)."""
    root = root or input_root()
    return sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))


def ensure_dirs():
    for d in (out_dir(), ckpt_dir(), bank_dir()):
        os.makedirs(d, exist_ok=True)
