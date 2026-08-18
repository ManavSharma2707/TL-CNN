"""Reusable source-code blocks for building fully self-contained Kaggle notebooks.

Every notebook built from these blocks needs NOTHING beyond the notebook file itself
plus its declared dataset_sources -- no `src/`, `experiments/`, or `tests/` package,
no subprocess calls to local .py files. This mirrors the local, tested src/ package
logic (ported here, not reinvented) so behaviour matches what tests/ already verified
locally -- but every block is plain, standalone Python with no `from src...` imports,
since Kaggle's kernel filesystem never has that package available.

Each block is a plain string of notebook-cell source. `build.py` assembles them per
experiment into an .ipynb.
"""

MOUNT_CHECK = '''\
import os
for root, dirs, files in os.walk('/kaggle/input'):
    print(root, dirs[:5], files[:5])
    if root.count('/') > 4:
        dirs.clear()
'''

IMPORTS_AND_CONFIG = '''\
import os, io, json, time, random, math, copy, gc, hashlib, warnings, shutil, tempfile, subprocess
from collections import defaultdict
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, random_split
import torchvision
import torchvision.transforms as T
from torchvision.models import (mobilenet_v3_small, MobileNet_V3_Small_Weights,
                                 shufflenet_v2_x0_5, ShuffleNet_V2_X0_5_Weights)
import timm
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMG_SIZE     = 128
BATCH_SIZE   = 256
NUM_WORKERS  = 2
EPOCHS       = 12          # frozen recipe -- Context/CLAUDE.md sec 4, never change
WEIGHT_DECAY = 1e-4
PEAK_LR      = 1e-3
WARMUP_FRAC  = 0.30
VAL_SPLIT    = 5000
VAL_SPLIT_SEED = 42        # always 42 regardless of training seed -- keeps the val
                            # split identical across seeds so comparisons are apples-to-apples

CHECKPOINT_DIR = '/kaggle/working/ckpt'
RESULTS_DIR    = '/kaggle/working/results'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def resolve_dataset_root(*candidates, search_hint=None, required=True, must_contain=None):
    """Returns a valid dataset root, searching robustly rather than trusting a single
    hardcoded guess -- Kaggle's actual mount layout has been observed to differ PER
    ACCOUNT: some mount under /kaggle/input/datasets/<owner>/<title>/, others flat as
    /kaggle/input/<title>/ with no 'datasets' or owner level at all. A path that's
    correct on one account's kernel can be simply absent on another's.

    `must_contain`: a filename/dirname that must exist as a direct child for a
    candidate to count as valid (e.g. 'train' for an ImageFolder root) -- lets this
    skip past redundant nested duplicate folders (observed: Tiny-ImageNet mounted
    with an extra self-nested 'tiny-imagenet-200/tiny-imagenet-200/' level) and land
    on the level that's actually usable, rather than the first name match.

    Search order: exact `candidates` first, then a bounded-depth walk of the ENTIRE
    /kaggle/input tree (not assuming any particular nesting) for a directory whose
    name contains `search_hint`, preferring the SHALLOWEST valid match. Raises
    FileNotFoundError with the actual directory tree if `required` and nothing
    matches; returns '' (os.path.isdir('') is safely False) if not required."""
    def valid(path):
        if not os.path.isdir(path):
            return False
        return must_contain is None or os.path.exists(os.path.join(path, must_contain))

    for c in candidates:
        if valid(c):
            return c

    found = []
    if search_hint and os.path.isdir('/kaggle/input'):
        base = '/kaggle/input'
        for root, dirs, _files in os.walk(base):
            depth = root[len(base):].count(os.sep)
            if depth >= 5:
                dirs[:] = []
                continue
            for d in list(dirs):
                if search_hint.lower() in d.lower():
                    candidate_path = os.path.join(root, d)
                    if valid(candidate_path):
                        found.append(candidate_path)
    if found:
        found.sort(key=lambda p: p.count(os.sep))
        return found[0]

    if not required:
        print(f"[dataset resolve] optional dataset not attached (tried {list(candidates)}, "
              f"hint='{search_hint}'); downstream code that gates on os.path.isdir(...) will skip it.")
        return ''

    tree = {}
    if os.path.isdir('/kaggle/input'):
        for root, dirs, files in os.walk('/kaggle/input'):
            if root[len('/kaggle/input'):].count(os.sep) >= 3:
                dirs[:] = []
                continue
            tree[root] = {'dirs': dirs[:5], 'files': files[:5]}
    raise FileNotFoundError(
        f"Could not resolve dataset (tried {list(candidates)}, hint='{search_hint}', "
        f"must_contain='{must_contain}'). /kaggle/input tree: {tree}"
    )


CIFAR10_ROOT  = resolve_dataset_root(
    '/kaggle/input/datasets/ibrahimalobaid/the-cifar-10-dataset', '/kaggle/input/the-cifar-10-dataset',
    search_hint='cifar-10-dataset', must_contain='cifar-10-batches-py')
CIFAR10C_DIR  = resolve_dataset_root(
    '/kaggle/input/datasets/harshadakhatu/cifar-10-c/CIFAR-10-C', '/kaggle/input/cifar-10-c/CIFAR-10-C',
    search_hint='cifar-10-c', must_contain='motion_blur.npy')
CIFAR100_ROOT = resolve_dataset_root(
    '/kaggle/input/datasets/fedesoriano/cifar100', '/kaggle/input/cifar100',
    search_hint='cifar100', must_contain='meta', required=False)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))

CIFAR10C_CORRUPTIONS = [
    'gaussian_noise', 'shot_noise', 'impulse_noise',
    'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
    'snow', 'frost', 'fog', 'brightness',
    'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression',
]
'''

SEEDING = '''\
def seed_everything(seed: int):
    """Full determinism -- seeds python/numpy/torch/cuda, deterministic cudnn."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def deterministic_rng(*parts) -> np.random.Generator:
    """A numpy Generator whose stream is a pure function of `parts` -- NOT Python's
    builtin hash() (randomised per-process by PYTHONHASHSEED), a fixed sha256 digest
    instead, so repeated calls with identical args are bit-identical across processes
    too, not just within one."""
    key = "|".join(str(p) for p in parts).encode('utf-8')
    digest = hashlib.sha256(key).digest()
    seed = int.from_bytes(digest[:4], 'big')
    return np.random.default_rng(seed)
'''

CORRUPTIONS = '''\
def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    """PIL JPEG encode/decode at `quality`, per-image, uint8 [0,255]. Deterministic --
    no RNG involved, identical input always produces identical output."""
    out = torch.empty_like(x)
    for i in range(x.size(0)):
        arr = (x[i].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format='JPEG', quality=int(quality))
        buf.seek(0)
        decoded = np.array(Image.open(buf).convert('RGB')).astype(np.float32) / 255.0
        out[i] = torch.from_numpy(decoded).permute(2, 0, 1)
    return out.to(x.device)


def motion_blur(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    k = torch.zeros(kernel_size, kernel_size, device=x.device, dtype=x.dtype)
    k[kernel_size // 2, :] = 1.0
    k = k / k.sum()
    k = k.view(1, 1, kernel_size, kernel_size).repeat(x.size(1), 1, 1, 1)
    return F.conv2d(x, k, padding=kernel_size // 2, groups=x.size(1))


def low_light(x: torch.Tensor, brightness: float, sigma: float, image_idx: int, seed: int = 0) -> torch.Tensor:
    """Noise keyed on (image_idx, brightness, sigma, seed) -- NOT global RNG state --
    so repeated calls with identical args are bit-identical (fixes the original
    notebook's per-call-resampled-noise bug)."""
    out = x * brightness
    if sigma > 0:
        rng = deterministic_rng('low_light', image_idx, brightness, sigma, seed)
        noise = rng.normal(0.0, sigma, size=tuple(out.shape)).astype(np.float32)
        out = out + torch.from_numpy(noise).to(out.device, out.dtype)
    return out.clamp(0, 1)


def low_light_batch(x, brightness, sigma, image_indices, seed=0):
    out = x * brightness
    if sigma > 0:
        noise = torch.empty_like(out)
        for i, idx in enumerate(image_indices):
            rng = deterministic_rng('low_light', int(idx), brightness, sigma, seed)
            n = rng.normal(0.0, sigma, size=tuple(out[i].shape)).astype(np.float32)
            noise[i] = torch.from_numpy(n).to(out.device, out.dtype)
        out = out + noise
    return out.clamp(0, 1)


# Quick inline sanity checks -- replaces the old "shell out to pytest tests/" cell,
# which depended on external test files never present on Kaggle's side. Cheap, no GPU
# needed, catches the single highest-priority bug class (AUDIT.md sec 3.1: low-light
# noise resampling) before any training starts.
_x = torch.rand(2, 3, 16, 16)
_a = low_light(_x, 0.2, 0.1, image_idx=0, seed=42)
_b = low_light(_x, 0.2, 0.1, image_idx=0, seed=42)
assert torch.equal(_a, _b), "low_light is not deterministic -- FIX BEFORE TRAINING"
_j1 = jpeg(_x, quality=5)
_j2 = jpeg(_x, quality=5)
assert torch.equal(_j1, _j2), "jpeg is not deterministic -- FIX BEFORE TRAINING"
print("Determinism sanity checks passed.")
'''

MODELS = '''\
EXPECTED_PARAM_COUNTS = {
    'mobilenetv3': 1_528_106,
    'shufflenetv2': 352_042,
    'mobilevit': 954_234,
}

def build_model(arch: str, pretrained: bool, num_classes: int = 10) -> nn.Module:
    if arch == 'mobilenetv3':
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == 'shufflenetv2':
        model = shufflenet_v2_x0_5(weights=ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == 'mobilevit':
        model = timm.create_model('mobilevit_xxs', pretrained=pretrained, num_classes=num_classes)
    else:
        raise KeyError(f"Unknown arch '{arch}'")

    if num_classes == 10 and arch in EXPECTED_PARAM_COUNTS:
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        expected = EXPECTED_PARAM_COUNTS[arch]
        assert n == expected, (
            f"{arch}: param count {n:,} != expected {expected:,} -- torchvision/timm "
            "version drift. This model is not the one the paper's ground-truth numbers "
            "were measured on."
        )
    return model

ARCHS = ['mobilenetv3', 'shufflenetv2', 'mobilevit']
REGIMES = ['scratch', 'pretrained']

for _arch in ARCHS:
    _m = build_model(_arch, pretrained=False)
    _n = sum(p.numel() for p in _m.parameters() if p.requires_grad)
    print(f'{_arch}: {_n:,} params (expected {EXPECTED_PARAM_COUNTS[_arch]:,}) OK')
    del _m
gc.collect()
'''

DATA = '''\
def build_transforms(img_size):
    train_transform = T.Compose([
        T.Resize(img_size),
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_resize = int(img_size * 256 / 224)
    test_transform = T.Compose([
        T.Resize(eval_resize), T.CenterCrop(img_size),
        T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    raw_test_transform = T.Compose([T.Resize(eval_resize), T.CenterCrop(img_size), T.ToTensor()])
    return train_transform, test_transform, raw_test_transform


def normalize_batch(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_cifar10(root, img_size, val_split=VAL_SPLIT, val_split_seed=VAL_SPLIT_SEED):
    train_t, test_t, raw_t = build_transforms(img_size)
    train_full = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=train_t)
    test = torchvision.datasets.CIFAR10(root=root, train=False, download=False, transform=test_t)
    test_raw = torchvision.datasets.CIFAR10(root=root, train=False, download=False, transform=raw_t)

    g = torch.Generator().manual_seed(val_split_seed)
    n_val = val_split
    n_train = len(train_full) - n_val
    train_subset, val_idx = random_split(train_full, [n_train, n_val], generator=g)
    train_full_eval = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=test_t)
    val_subset = Subset(train_full_eval, val_idx.indices)
    return {'train': train_subset, 'val': val_subset, 'test': test, 'test_raw': test_raw,
            'classes': train_full.classes}


def make_dataloader(dataset, batch_size, shuffle, num_workers, seed, drop_last=False):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                       pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                       worker_init_fn=seed_worker, generator=g)


def cifar10_loaders(seed):
    data = load_cifar10(CIFAR10_ROOT, IMG_SIZE)
    train_loader = make_dataloader(data['train'], BATCH_SIZE, True, NUM_WORKERS, seed, drop_last=True)
    val_loader   = make_dataloader(data['val'], BATCH_SIZE, False, NUM_WORKERS, seed)
    test_loader  = make_dataloader(data['test'], BATCH_SIZE, False, NUM_WORKERS, seed)
    raw_test_loader = make_dataloader(data['test_raw'], BATCH_SIZE, False, NUM_WORKERS, seed)
    return data, train_loader, val_loader, test_loader, raw_test_loader


class CIFAR10C(Dataset):
    """One corruption type at one severity level (1-5). Stratified subsample is seeded
    via np.random.RandomState(seed) at construction -- deterministic, independent of
    ambient global RNG state."""
    def __init__(self, root, corruption_name, severity, transform=None, n_samples=None, seed=0):
        assert 1 <= severity <= 5
        images = np.load(os.path.join(root, f'{corruption_name}.npy'))
        labels = np.load(os.path.join(root, 'labels.npy'))
        lo, hi = (severity - 1) * 10000, severity * 10000
        self.images, self.labels = images[lo:hi], labels[lo:hi]
        if n_samples is not None and n_samples < len(self.images):
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(self.images), n_samples, replace=False)
            idx.sort()
            self.images, self.labels = self.images[idx], self.labels[idx]
        self.transform = transform

    def __len__(self): return len(self.images)

    def __getitem__(self, i):
        img = Image.fromarray(self.images[i])
        if self.transform: img = self.transform(img)
        return img, int(self.labels[i])
'''

CHECKPOINT_AND_TRAINER = '''\
def ckpt_path(run_name):
    return os.path.join(CHECKPOINT_DIR, f'{run_name}.pt')


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_acc,
                     metrics_history, config, best_model_state=None):
    """Saves EVERYTHING needed to resume bit-for-bit, including RNG state AND the
    actual best-val-accuracy weights (not just the current epoch's) -- without the
    latter, a kill-and-resume can silently lose track of which on-disk weights were
    the best epoch. Atomic write via temp-file + os.replace."""
    payload = {
        'model': model.state_dict(),
        'best_model': best_model_state if best_model_state is not None else model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'epoch': epoch, 'best_val_acc': best_val_acc,
        'rng_state': {
            'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        'metrics_history': metrics_history, 'config': config,
    }
    tmp = path + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, map_location=None):
    return torch.load(path, map_location=map_location, weights_only=False) if os.path.exists(path) else None


def restore_rng_state(rng_state):
    """torch.set_rng_state() requires a CPU ByteTensor specifically -- but
    load_checkpoint() calls torch.load(path, map_location=device), which remaps EVERY
    tensor in the checkpoint (including the saved RNG state) onto `device`. On a GPU
    kernel this silently produces a CUDA tensor here, and torch.set_rng_state() raises
    "RNG state must be a torch.ByteTensor". Never caught locally because local testing
    only had a CPU device available (map_location='cpu' is a no-op for this). Force
    back to CPU explicitly regardless of what device the rest of the checkpoint loaded
    onto."""
    random.setstate(rng_state['python'])
    np.random.set_state(rng_state['numpy'])
    torch_state = rng_state['torch']
    if hasattr(torch_state, 'cpu'):
        torch_state = torch_state.cpu()
    torch.set_rng_state(torch_state)
    if rng_state.get('cuda') is not None and torch.cuda.is_available():
        cuda_states = [s.cpu() if hasattr(s, 'cpu') else s for s in rng_state['cuda']]
        torch.cuda.set_rng_state_all(cuda_states)


def _run_epoch_train(model, loader, optimizer, scheduler, scaler, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def _run_epoch_eval(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
            out = model(x)
            loss = criterion(out, y)
        running_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


def train_model(model, train_loader, val_loader, run_name, epochs=EPOCHS, resume=True, device=DEVICE):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=PEAK_LR, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=WARMUP_FRAC)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))

    history = defaultdict(list)
    start_epoch, best_val_acc, best_state = 0, 0.0, None

    path = ckpt_path(run_name)
    if resume:
        ckpt = load_checkpoint(path, map_location=device)
        if ckpt is not None:
            saved_epochs = ckpt.get('config', {}).get('epochs')
            saved_spe = ckpt.get('config', {}).get('_steps_per_epoch')
            if saved_epochs is not None and saved_epochs != epochs:
                raise ValueError(f"[{run_name}] checkpoint epochs={saved_epochs} != requested {epochs} -- "
                                  "would desync OneCycleLR. Use a new run_name instead.")
            if saved_spe is not None and saved_spe != steps_per_epoch:
                raise ValueError(f"[{run_name}] checkpoint steps_per_epoch={saved_spe} != {steps_per_epoch} -- "
                                  "would desync OneCycleLR. Use a new run_name instead.")
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            if ckpt.get('scheduler') is not None: scheduler.load_state_dict(ckpt['scheduler'])
            if ckpt.get('scaler') is not None: scaler.load_state_dict(ckpt['scaler'])
            restore_rng_state(ckpt['rng_state'])
            start_epoch = ckpt['epoch'] + 1
            best_val_acc = ckpt['best_val_acc']
            history = defaultdict(list, ckpt['metrics_history'])
            best_state = ckpt.get('best_model', ckpt['model'])
            print(f'[{run_name}] resumed from epoch {start_epoch}/{epochs}')

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_loss, train_acc = _run_epoch_train(model, train_loader, optimizer, scheduler, scaler, criterion, device)
        val_loss, val_acc = _run_epoch_eval(model, val_loader, criterion, device)
        history['epoch'].append(epoch); history['lr'].append(scheduler.get_last_lr()[0])
        history['train_loss'].append(train_loss); history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc); history['val_acc'].append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'[{run_name}] epoch {epoch+1}/{epochs} ({time.time()-t0:.1f}s) | '
              f'train_loss {train_loss:.4f} acc {train_acc:.4f} | val_loss {val_loss:.4f} acc {val_acc:.4f}')
        cfg = {'epochs': epochs, '_steps_per_epoch': steps_per_epoch}
        save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_acc,
                         dict(history), cfg, best_model_state=best_state)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_acc, dict(history)
'''

EVAL = '''\
@torch.no_grad()
def evaluate_clean(model, loader, device=DEVICE, num_classes=10):
    model.eval()
    correct1, correct5, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        top5 = out.topk(min(5, out.size(1)), dim=1).indices
        pred1 = out.argmax(1)
        correct1 += (pred1 == y).sum().item()
        correct5 += sum(y[i].item() in top5[i].tolist() for i in range(len(y)))
        total += y.size(0)
    return {'top1_acc': correct1/total, 'top5_acc': correct5/total, 'n': total}


@torch.no_grad()
def evaluate_under_corruption(model, raw_loader, corruption_fn, device=DEVICE, n_batches=None):
    model.eval()
    correct, total = 0, 0
    for bi, (x, y) in enumerate(raw_loader):
        if n_batches is not None and bi >= n_batches: break
        x, y = x.to(device), y.to(device)
        x_corrupt = corruption_fn(x)
        x_norm = normalize_batch(x_corrupt)
        out = model(x_norm)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total
'''


IMPORT_UPSTREAM_CHECKPOINTS = '''\
def import_upstream_checkpoints(dataset_name_fragment):
    """Copies any *.pt checkpoint AND *.csv partial-results file from an attached
    upstream dataset (e.g. "...-phase0-checkpoints", "...-e5-checkpoints", or a
    notebook's own self-checkpoint dataset for cross-session resumption) into
    CHECKPOINT_DIR / RESULTS_DIR respectively. train_model()'s resume=True then finds
    checkpoints exactly as if this kernel had trained them itself, and a notebook's
    own MAIN loop can load a prior partial-results CSV to skip (arch,regime,seed)
    combos that are already done -- not just resume mid-training, but skip the
    (often much more expensive) re-evaluation of an already-finished combo too.

    Searches the ENTIRE /kaggle/input tree (bounded depth), not just direct children
    -- Kaggle's mount layout differs per account (some nest under
    /kaggle/input/datasets/<owner>/<title>/, some are flat), and an earlier version of
    this function only checked direct children of /kaggle/input, so it silently found
    nothing and fell back to "train fresh" on any account using the nested layout,
    defeating the whole point of the phase0->e2/e6 and e5->e7 checkpoint chain without
    ever raising an error. No-op (prints a note) if no matching dataset is attached --
    the caller's own train_model() falls back to training fresh, which is correct,
    just slower."""
    found_any = False
    base = '/kaggle/input'
    if not os.path.isdir(base):
        return False
    for root, dirs, files in os.walk(base):
        depth = root[len(base):].count(os.sep)
        if depth >= 5:
            dirs[:] = []
            continue
        if dataset_name_fragment.lower() not in os.path.basename(root).lower():
            continue
        for fname in files:
            if fname.endswith('.pt'):
                dst = os.path.join(CHECKPOINT_DIR, fname)
                if not os.path.exists(dst):
                    shutil.copyfile(os.path.join(root, fname), dst)
                    print(f'[checkpoint import] {fname} <- {root}')
                found_any = True
            elif fname.endswith('.csv'):
                dst = os.path.join(RESULTS_DIR, fname)
                if not os.path.exists(dst):
                    shutil.copyfile(os.path.join(root, fname), dst)
                    print(f'[results import] {fname} <- {root}')
                found_any = True
    if not found_any:
        print(f"[checkpoint import] no attached dataset matching '{dataset_name_fragment}' found -- "
              "will train fresh instead (correct fallback, just slower).")
    return found_any
'''
