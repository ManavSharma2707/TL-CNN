"""Additional self-contained blocks for E1-E9 (beyond the phase0 core in
notebook_blocks.py). Same rule: no external .py imports, everything plain and
standalone."""

FREQUENCY = '''\
def fft_filter(x, radius, mode):
    B, C, H, W = x.shape
    freq = torch.fft.fft2(x)
    freq = torch.fft.fftshift(freq, dim=(-2, -1))
    cy, cx = H // 2, W // 2
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device) - cy,
                             torch.arange(W, device=x.device) - cx, indexing='ij')
    dist = torch.sqrt(yy.float()**2 + xx.float()**2)
    mask = (dist <= radius).float() if mode == 'low' else (dist > radius).float()
    freq = freq * mask.view(1, 1, H, W)
    freq = torch.fft.ifftshift(freq, dim=(-2, -1))
    return torch.fft.ifft2(freq).real.clamp(0, 1)


def fourier_basis(u, v, size):
    yy, xx = torch.meshgrid(torch.arange(size, dtype=torch.float32),
                             torch.arange(size, dtype=torch.float32), indexing='ij')
    basis = torch.cos(2 * np.pi * (u * yy + v * xx) / size)
    norm = basis.norm()
    return basis / norm if norm > 1e-10 else basis


def fourier_perturb(x, u, v, eps, image_idx, seed=0):
    size = x.shape[-1]
    basis = fourier_basis(u, v, size).to(x.device)
    rng = deterministic_rng('fourier_perturb', image_idx, u, v, eps, seed)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return (x + sign * eps * basis.unsqueeze(0)).clamp(0, 1)


@torch.no_grad()
def bandpass_accuracy(model, raw_loader, radius, mode, device=DEVICE):
    model.eval()
    correct, total = 0, 0
    for x, y in raw_loader:
        x, y = x.to(device), y.to(device)
        out = model(normalize_batch(fft_filter(x, radius, mode)))
        correct += (out.argmax(1) == y).sum().item(); total += y.size(0)
    return correct / max(total, 1), total


@torch.no_grad()
def jpeg_sweep_accuracy(model, raw_loader, quality, device=DEVICE):
    model.eval()
    correct, total = 0, 0
    for x, y in raw_loader:
        x, y = x.to(device), y.to(device)
        out = model(normalize_batch(jpeg(x, quality)))
        correct += (out.argmax(1) == y).sum().item(); total += y.size(0)
    return correct / max(total, 1), total


def find_crossover_quality(qualities, acc_a, acc_b):
    order = sorted(range(len(qualities)), key=lambda i: qualities[i])
    qs = [qualities[i] for i in order]; a = [acc_a[i] for i in order]; b = [acc_b[i] for i in order]
    diff_prev = a[0] - b[0]
    for i in range(1, len(qs)):
        diff_curr = a[i] - b[i]
        if diff_prev < 0 <= diff_curr:
            span = diff_curr - diff_prev
            if abs(span) < 1e-12: return float(qs[i])
            return float(qs[i-1] + (-diff_prev/span) * (qs[i]-qs[i-1]))
        diff_prev = diff_curr
    return None


BANDPASS_RADII = [4, 8, 12, 16, 24, 32, 48, 64]
JPEG_QUALITIES = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 70, 90, 100]
'''

STATS = '''\
from scipy import stats as sstats

def cohens_d_paired(a, b):
    diff = np.asarray(b) - np.asarray(a)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 1e-12 else 0.0

def cohens_d_ci(a, b, n_boot=2000, seed=0, alpha=0.05):
    a, b = np.asarray(a), np.asarray(b); n = len(a)
    rng = np.random.default_rng(seed)
    point = cohens_d_paired(a, b)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = cohens_d_paired(a[idx], b[idx])
    lo, hi = np.percentile(boots, [100*alpha/2, 100*(1-alpha/2)])
    return point, float(lo), float(hi)

def bca_bootstrap_ci(a, b, n_resamples=10000, seed=0, alpha=0.05):
    a, b = np.asarray(a), np.asarray(b)
    diff = b - a
    res = sstats.bootstrap((diff,), np.mean, n_resamples=n_resamples,
                            confidence_level=1-alpha, method='BCa', random_state=seed)
    return float(diff.mean()), float(res.confidence_interval.low), float(res.confidence_interval.high)

def compare(a, b, n_bootstrap=10000, seed=0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    result = {'n': n, 'mean_a': float(a.mean()), 'mean_b': float(b.mean()), 'mean_diff': float((b-a).mean())}
    if n < 2:
        result['note'] = 'n<2, statistical tests skipped'
        return result
    t, p_t = sstats.ttest_rel(b, a)
    result['paired_t'] = float(t); result['paired_t_p'] = float(p_t)
    try:
        w, p_w = sstats.wilcoxon(b, a)
        result['wilcoxon_w'] = float(w); result['wilcoxon_p'] = float(p_w)
    except ValueError:
        result['wilcoxon_w'] = None; result['wilcoxon_p'] = None
    d_point, d_lo, d_hi = cohens_d_ci(a, b, n_boot=min(n_bootstrap, 2000), seed=seed)
    result['cohens_d'] = d_point; result['cohens_d_ci_low'] = d_lo; result['cohens_d_ci_high'] = d_hi
    try:
        _, bca_lo, bca_hi = bca_bootstrap_ci(a, b, n_resamples=n_bootstrap, seed=seed)
        result['bca_ci_low'] = bca_lo; result['bca_ci_high'] = bca_hi
    except Exception as e:
        result['bca_ci_low'] = None; result['bca_ci_high'] = None; result['bca_error'] = str(e)
    return result

def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=float); n = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(n); running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (n - rank) * pvals[idx]
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted.tolist()
'''

OOD = '''\
from sklearn.metrics import roc_auc_score

@torch.no_grad()
def compute_ood_scores(model, id_loader, ood_loader, device=DEVICE):
    model.eval()
    id_msp, id_energy, ood_msp, ood_energy = [], [], [], []
    for x, _ in id_loader:
        logits = model(x.to(device))
        id_msp.append(F.softmax(logits, dim=1).max(1).values.cpu().numpy())
        id_energy.append(-torch.logsumexp(logits, dim=1).cpu().numpy())
    for x, _ in ood_loader:
        logits = model(x.to(device))
        ood_msp.append(F.softmax(logits, dim=1).max(1).values.cpu().numpy())
        ood_energy.append(-torch.logsumexp(logits, dim=1).cpu().numpy())
    id_msp, ood_msp = np.concatenate(id_msp), np.concatenate(ood_msp)
    id_energy, ood_energy = np.concatenate(id_energy), np.concatenate(ood_energy)
    y_true = np.concatenate([np.ones(len(id_msp)), np.zeros(len(ood_msp))])
    auroc_msp = roc_auc_score(y_true, np.concatenate([id_msp, ood_msp]))
    thresh_msp = np.percentile(id_msp, 5)
    fpr95_msp = float((ood_msp >= thresh_msp).mean())
    auroc_energy = roc_auc_score(y_true, np.concatenate([-id_energy, -ood_energy]))
    thresh_energy = np.percentile(id_energy, 95)
    fpr95_energy = float((ood_energy <= thresh_energy).mean())
    return {'auroc_msp': float(auroc_msp), 'fpr95_msp': fpr95_msp,
            'auroc_energy': float(auroc_energy), 'fpr95_energy': fpr95_energy,
            'n_id': int(len(id_msp)), 'n_ood': int(len(ood_msp))}
'''

CALIBRATION = '''\
@torch.no_grad()
def get_logits_labels(model, loader, device=DEVICE):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu()); labels.append(y)
    return torch.cat(logits), torch.cat(labels)

def compute_ece(logits, labels, n_bins=15):
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(1)
    confs, accs = conf.numpy(), (pred == labels).numpy()
    edges = np.linspace(0, 1, n_bins+1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() == 0: continue
        bc, ba, bf = confs[mask].mean(), accs[mask].mean(), mask.sum()/len(confs)
        ece += bf * abs(bc - ba)
    return float(ece)

def nll_and_brier(logits, labels):
    probs = F.softmax(logits, dim=1)
    nll = F.cross_entropy(logits, labels).item()
    onehot = F.one_hot(labels, num_classes=logits.size(1)).float()
    brier = ((probs - onehot) ** 2).sum(1).mean().item()
    return float(nll), float(brier)

def temperature_scale(logits, labels, max_iter=50):
    temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=max_iter)
    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature.clamp(min=1e-3), labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(temperature.clamp(min=1e-3).item())

def apply_temperature(logits, temperature):
    return logits / max(temperature, 1e-3)

def deep_ensemble_logits(logits_per_seed):
    probs = torch.stack([F.softmax(l, dim=1) for l in logits_per_seed], dim=0).mean(0)
    return probs.clamp(min=1e-8).log()

@torch.no_grad()
def mc_dropout_logits(model, x, n_passes=20):
    was_training = model.training
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()
    probs_sum = None
    for _ in range(n_passes):
        p = F.softmax(model(x), dim=1)
        probs_sum = p if probs_sum is None else probs_sum + p
    model.train(was_training)
    return (probs_sum / n_passes).clamp(min=1e-8).log()
'''

SURGERY = '''\
def get_stages(model, arch):
    if arch == 'mobilenetv3':
        return list(model.features.children())
    if arch == 'shufflenetv2':
        return [model.conv1, model.maxpool, model.stage2, model.stage3, model.stage4, model.conv5]
    raise KeyError(arch)

def _reinit_module(module):
    for m in module.modules():
        if hasattr(m, 'reset_parameters'):
            m.reset_parameters()

def reinit_stages(model, arch, indices):
    stages = get_stages(model, arch)
    for i in indices: _reinit_module(stages[i])
    return model

def freeze_stages(model, arch, indices):
    stages = get_stages(model, arch)
    for i in indices:
        for p in stages[i].parameters(): p.requires_grad = False
    return model

def unfreeze_all(model):
    for p in model.parameters(): p.requires_grad = True
    return model

def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True); Y = Y - Y.mean(0, keepdims=True)
    XtX, YtY, XtY = X.T @ X, Y.T @ Y, X.T @ Y
    num = np.linalg.norm(XtY, 'fro') ** 2
    denom = np.linalg.norm(XtX, 'fro') * np.linalg.norm(YtY, 'fro')
    return float(num / (denom + 1e-10))

@torch.no_grad()
def get_layer_reps(model, loader, device=DEVICE, max_n=500):
    reps = {}; hooks = []; seen = [0]
    def make_hook(name):
        def fn(mod, inp, out):
            if seen[0] < max_n:
                pooled = F.adaptive_avg_pool2d(out, 1).flatten(1) if out.dim() == 4 else out
                arr = pooled.detach().cpu().float().numpy()
                reps[name] = arr if name not in reps else np.concatenate([reps[name], arr], axis=0)
        return fn
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    model.eval()
    for x, _ in loader:
        if seen[0] >= max_n: break
        model(x.to(device)); seen[0] += x.size(0)
    for h in hooks: h.remove()
    return {k: v[:max_n] for k, v in reps.items()}

def linear_probe(model, head_params, train_loader, val_loader, device=DEVICE, epochs=6, lr=1e-3):
    opt = torch.optim.Adam(head_params, lr=lr)
    crit = nn.CrossEntropyLoss()
    best_acc = 0.0
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); crit(model(x), y).backward(); opt.step()
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item(); total += y.size(0)
        best_acc = max(best_acc, correct/total)
    return best_acc
'''

AUGMENT = '''\
from PIL import ImageOps

def _autocontrast(img, _): return ImageOps.autocontrast(img)
def _equalize(img, _): return ImageOps.equalize(img)
def _posterize(img, level): return ImageOps.posterize(img, max(1, int(8 - level * 4)))
def _rotate(img, level): return img.rotate(level * 30 * random.choice([-1, 1]))
def _solarize(img, level): return ImageOps.solarize(img, int(256 - level * 128))
def _shear_x(img, level): return img.transform(img.size, Image.AFFINE, (1, level*0.3*random.choice([-1,1]), 0, 0, 1, 0))
def _shear_y(img, level): return img.transform(img.size, Image.AFFINE, (1, 0, 0, level*0.3*random.choice([-1,1]), 1, 0))
def _translate_x(img, level):
    px = int(level * img.size[0] / 3) * random.choice([-1, 1])
    return img.transform(img.size, Image.AFFINE, (1, 0, px, 0, 1, 0))
def _translate_y(img, level):
    px = int(level * img.size[1] / 3) * random.choice([-1, 1])
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, px))

# Deliberately EXCLUDES brightness/color/contrast/sharpness and JPEG-like ops -- these
# overlap the eval-time corruptions (CIFAR-10-C brightness/contrast, our JPEG/low-light
# evals); including them would let the model "see" the test corruption at train time.
AUGMIX_OPS = [_autocontrast, _equalize, _posterize, _rotate, _solarize,
              _shear_x, _shear_y, _translate_x, _translate_y]

def augmix(img, severity=3, width=3, depth=-1, alpha=1.0):
    ws = np.float32(np.random.dirichlet([alpha] * width))
    m = np.float32(np.random.beta(alpha, alpha))
    mix = np.zeros((img.size[1], img.size[0], 3), dtype=np.float32)
    for i in range(width):
        img_aug = img.copy()
        d = depth if depth > 0 else np.random.randint(1, 4)
        for _ in range(d):
            op = random.choice(AUGMIX_OPS)
            level = np.random.uniform(0.1, severity/10*3)
            img_aug = op(img_aug, level)
        mix += ws[i] * np.asarray(img_aug, dtype=np.float32)
    mixed = (1 - m) * np.asarray(img, dtype=np.float32) + m * mix
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))

def augmix_jsd_loss(model, x_clean, x_aug1, x_aug2, y, criterion, jsd_weight=12.0):
    logits_clean = model(x_clean); logits_aug1 = model(x_aug1); logits_aug2 = model(x_aug2)
    ce = criterion(logits_clean, y)
    p_clean = F.softmax(logits_clean, dim=1); p_aug1 = F.softmax(logits_aug1, dim=1); p_aug2 = F.softmax(logits_aug2, dim=1)
    p_mix = ((p_clean + p_aug1 + p_aug2) / 3.0).clamp(1e-7, 1.0)
    log_p_mix = p_mix.log()
    jsd = (F.kl_div(log_p_mix, p_clean, reduction='batchmean') +
           F.kl_div(log_p_mix, p_aug1, reduction='batchmean') +
           F.kl_div(log_p_mix, p_aug2, reduction='batchmean')) / 3.0
    return ce + jsd_weight * jsd, logits_clean

def pixmix(img, mixing_pic=None, severity=3, beta=3.0):
    if mixing_pic is None:
        mixing_pic = augmix(img, severity=severity, width=1, depth=1)
    else:
        mixing_pic = mixing_pic.resize(img.size)
    base = np.asarray(img, dtype=np.float32); mixer = np.asarray(mixing_pic, dtype=np.float32)
    op = random.choice(['add', 'multiply'])
    if op == 'add':
        mixed_np = np.random.beta(beta, beta) * base + (1 - np.random.beta(beta, beta)) * mixer
    else:
        mixed_np = base * (mixer / 255.0) ** np.random.uniform(0.5, 1.5)
    return Image.fromarray(np.clip(mixed_np, 0, 255).astype(np.uint8))

def photometric_aug(x):
    single = x.dim() == 3
    if single: x = x.unsqueeze(0)
    if random.random() < 0.5:
        x = jpeg(x, quality=random.randint(5, 95))
    if random.random() < 0.5:
        b = random.uniform(0.1, 1.0); sigma = random.uniform(0.0, 0.2)
        x = (x * b + torch.randn_like(x) * sigma).clamp(0, 1)
    return x.squeeze(0) if single else x
'''

TINY_IMAGENET_DATA = '''\
def reorganize_tiny_imagenet_val(root, working_dir):
    src_val_dir = os.path.join(root, 'val')
    annotations_path = os.path.join(src_val_dir, 'val_annotations.txt')
    dst_val_dir = os.path.join(working_dir, 'tiny-imagenet-val-reorganized')
    if os.path.isdir(dst_val_dir):
        n_existing = sum(len(files) for _, _, files in os.walk(dst_val_dir))
        n_expected = sum(1 for _ in open(annotations_path)) if os.path.exists(annotations_path) else 0
        if n_existing >= n_expected > 0:
            return dst_val_dir
        import shutil as _sh; _sh.rmtree(dst_val_dir)
    os.makedirs(dst_val_dir, exist_ok=True)
    img_to_wnid = {}
    with open(annotations_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\\t')
            img_to_wnid[parts[0]] = parts[1]
    images_dir = os.path.join(src_val_dir, 'images')
    for img_name, wnid in img_to_wnid.items():
        wnid_dir = os.path.join(dst_val_dir, wnid)
        os.makedirs(wnid_dir, exist_ok=True)
        src_path = os.path.join(images_dir, img_name)
        dst_path = os.path.join(wnid_dir, img_name)
        if not os.path.exists(dst_path):
            try: os.symlink(src_path, dst_path)
            except OSError:
                import shutil as _sh; _sh.copyfile(src_path, dst_path)
    return dst_val_dir


def load_tiny_imagenet(root, working_dir, img_size):
    train_t, test_t, raw_t = build_transforms(img_size)
    train = torchvision.datasets.ImageFolder(os.path.join(root, 'train'), transform=train_t)
    val_dir = reorganize_tiny_imagenet_val(root, working_dir)
    test = torchvision.datasets.ImageFolder(val_dir, transform=test_t)
    test_raw = torchvision.datasets.ImageFolder(val_dir, transform=raw_t)
    return {'train': train, 'test': test, 'test_raw': test_raw, 'classes': train.classes}


class TinyImageNetC(Dataset):
    def __init__(self, root, corruption_name, severity, class_to_idx, transform=None, n_samples=None, seed=0):
        assert 1 <= severity <= 5
        class_dir = os.path.join(root, corruption_name, str(severity))
        self.samples = []
        for wnid in sorted(os.listdir(class_dir)):
            if wnid not in class_to_idx: continue
            wnid_dir = os.path.join(class_dir, wnid)
            for fname in sorted(os.listdir(wnid_dir)):
                self.samples.append((os.path.join(wnid_dir, fname), class_to_idx[wnid]))
        if n_samples is not None and n_samples < len(self.samples):
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(self.samples), n_samples, replace=False); idx.sort()
            self.samples = [self.samples[i] for i in idx]
        self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, label


TINY_IMAGENET_ROOT = resolve_dataset_root(
    '/kaggle/input/datasets/akash2sharma/tiny-imagenet/tiny-imagenet-200',
    '/kaggle/input/tiny-imagenet/tiny-imagenet-200',
    search_hint='tiny-imagenet', must_contain='train')

TINY_IMAGENET_C_ROOT = resolve_dataset_root(
    '/kaggle/input/datasets/manavsharma2707/tiny-image/Tiny-ImageNet-C',
    '/kaggle/input/tiny-image/Tiny-ImageNet-C',
    search_hint='tiny', must_contain='jpeg_compression', required=False)
'''

EXDARK_DATA = '''\
EXDARK_TO_CIFAR10 = {'Boat': 'ship', 'Car': 'automobile', 'Cat': 'cat', 'Dog': 'dog'}
EXDARK_ROOT = resolve_dataset_root(
    '/kaggle/input/datasets/washingtongold/exdark-dataset', '/kaggle/input/exdark-dataset',
    search_hint='exdark', must_contain='Cat', required=False)

class ExDarkFourClass(Dataset):
    def __init__(self, root, cifar10_classes, transform=None):
        self.transform = transform
        self.samples = []
        for exdark_name, cifar_name in EXDARK_TO_CIFAR10.items():
            class_dir = os.path.join(root, exdark_name)
            if not os.path.isdir(class_dir): continue
            label = cifar10_classes.index(cifar_name)
            for fname in sorted(os.listdir(class_dir)):
                fpath = os.path.join(class_dir, fname)
                if os.path.isfile(fpath): self.samples.append((fpath, label))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, label
'''

SVHN_DTD_DATA = '''\
def reorganize_svhn(root, working_dir):
    dst_dir = os.path.join(working_dir, 'svhn-reorganized')
    os.makedirs(dst_dir, exist_ok=True)
    for canonical in ('test_32x32.mat', 'train_32x32.mat'):
        dst_path = os.path.join(dst_dir, canonical)
        if os.path.exists(dst_path): continue
        stem = canonical.replace('.mat', '')
        candidates = sorted(f for f in os.listdir(root) if f.startswith(stem) and f.endswith('.mat'))
        if not candidates: continue
        src_path = os.path.join(root, candidates[0])
        try: os.symlink(src_path, dst_path)
        except OSError:
            import shutil as _sh; _sh.copyfile(src_path, dst_path)
    return dst_dir

def load_svhn(root, img_size, working_dir=None):
    _, test_t, _ = build_transforms(img_size)
    resolved_root = reorganize_svhn(root, working_dir) if working_dir else root
    return torchvision.datasets.SVHN(root=resolved_root, split='test', download=False, transform=test_t)

def load_dtd(root, img_size):
    _, test_t, _ = build_transforms(img_size)
    return torchvision.datasets.ImageFolder(os.path.join(root, 'dtd', 'images'), transform=test_t)

def load_cifar100(root, img_size, working_dir='/kaggle/working'):
    """torchvision.datasets.CIFAR100 requires <root>/cifar-100-python/{train,test,meta},
    but this dataset's files (train/test/meta) sit directly in `root` with no
    'cifar-100-python' subfolder -- symlink into a working-dir layout that satisfies
    torchvision's expectation, without copying the data (matches the original
    notebook's own workaround for the same mount layout)."""
    _, test_t, _ = build_transforms(img_size)
    if not os.path.isdir(os.path.join(root, 'cifar-100-python')):
        link_root = os.path.join(working_dir, 'cifar100-linked')
        os.makedirs(link_root, exist_ok=True)
        link_path = os.path.join(link_root, 'cifar-100-python')
        if not os.path.exists(link_path):
            try:
                os.symlink(root, link_path)
            except OSError:
                import shutil as _sh; _sh.copytree(root, link_path)
        root = link_root
    return torchvision.datasets.CIFAR100(root=root, train=False, download=False, transform=test_t)

SVHN_ROOT = resolve_dataset_root(
    '/kaggle/input/datasets/manavsharma2707/svhn-dataset', '/kaggle/input/svhn-dataset',
    search_hint='svhn', required=False)
DTD_ROOT = resolve_dataset_root(
    '/kaggle/input/datasets/manavsharma2707/dtd-dataset', '/kaggle/input/dtd-dataset',
    search_hint='dtd', must_contain='dtd', required=False)
'''

CIFAR10C_DATASET = '''\
CIFAR10C_CORRUPTIONS_LIST = list(CIFAR10C_CORRUPTIONS)

def compute_ce_and_mce(per_model_acc, baseline_acc=None):
    ce_per_corruption = {c: 1.0 - np.mean(accs) for c, accs in per_model_acc.items()}
    mce = float(np.mean(list(ce_per_corruption.values())))
    rel_mce = None
    if baseline_acc is not None:
        rel_ces = []
        for c in per_model_acc:
            base_ce = 1.0 - np.mean(baseline_acc[c])
            rel_ces.append(ce_per_corruption[c] / max(base_ce, 1e-6))
        rel_mce = float(np.mean(rel_ces))
    return ce_per_corruption, mce, rel_mce
'''
