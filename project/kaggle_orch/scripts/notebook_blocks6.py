"""E10 -- recovery pass for figures that were skippable from CSVs alone but are
derivable from existing checkpoints + eval code that was already written (in
src/eval/adversarial.py, representation.py) but never actually run to a CSV, plus a
few small additions (reliability-diagram bins, confidence-on-wrong, Davies-Bouldin/
t-SNE, a random-init frozen-probe baseline) that reuse the same infrastructure.

CPU-ONLY BUDGET (deliberate, documented -- not silent, matching E5's own precedent for
scope reduction under a real compute budget): this notebook is pushed with
accelerator=none because the account's GPU quota is exhausted. Every sample count
below was chosen to keep total wall-clock time on a Kaggle CPU session (9h cap)
reasonable for 3 architectures x 2 regimes x 7 analysis blocks -- smaller than what a
GPU run would use, and reported as such in each output CSV's rows (an `n_images` /
`n_per_severity` column, not hidden).

Reuses phase0's checkpoints (already CIFAR-10 fine-tuned, both regimes, all 3 archs)
via import_upstream_checkpoints('phase0-checkpoints') + train_model(..., resume=True),
exactly like E2/E6 already do -- no retraining of the base models happens here.
"""

REPRESENTATION_EXTRA = '''\
def get_classifier_module(model, arch):
    if arch == 'mobilenetv3':
        return model.classifier[-1]
    if arch == 'shufflenetv2':
        return model.fc
    if arch == 'mobilevit':
        return model.get_classifier()
    raise KeyError(arch)


@torch.no_grad()
def extract_penultimate(model, arch, loader, device=DEVICE, max_n=1000):
    """Penultimate-layer features via a forward-PRE-hook on the classifier module
    (captures its input, i.e. the pooled feature the paper calls the "embedding") --
    generic across all 3 architectures despite their different classifier attribute
    names (classifier[-1] / fc / get_classifier())."""
    feats, labels = [], []
    def hook(mod, inp):
        feats.append(inp[0].detach().cpu().numpy())
    h = get_classifier_module(model, arch).register_forward_pre_hook(hook)
    model.eval()
    seen = 0
    for x, y in loader:
        if seen >= max_n:
            break
        model(x.to(device))
        labels.append(y.numpy())
        seen += x.size(0)
    h.remove()
    X = np.concatenate(feats, axis=0)[:max_n]
    Y = np.concatenate(labels, axis=0)[:max_n]
    return X, Y


def davies_bouldin(embeddings, labels):
    from sklearn.metrics import davies_bouldin_score
    return float(davies_bouldin_score(embeddings, labels))


def tsne_2d(embeddings, seed=42):
    from sklearn.manifold import TSNE
    n = embeddings.shape[0]
    perplexity = min(30, max(5, n // 4))
    return TSNE(n_components=2, perplexity=perplexity, random_state=seed, init='pca').fit_transform(embeddings)


def cka_by_layer(model_a, model_b, loader, device=DEVICE, max_n=500):
    """Linear CKA per named Conv2d layer between two models sharing the same
    architecture (here: scratch vs pretrained checkpoints of the same arch). Returns
    rows sorted by first-seen layer order (== depth order for a feedforward backbone)."""
    reps_a = get_layer_reps(model_a, loader, device=device, max_n=max_n)
    reps_b = get_layer_reps(model_b, loader, device=device, max_n=max_n)
    common = [k for k in reps_a if k in reps_b]
    return [{'layer': k, 'layer_order': i, 'cka': linear_cka(reps_a[k], reps_b[k])}
            for i, k in enumerate(common)]


def frozen_linear_probe_acc(model, arch, train_loader, val_loader, device=DEVICE, epochs=6):
    """Freezes everything, replaces the classifier with a FRESH randomly-initialized
    Linear head, trains only that head. Matches this project's own linear_probe_acc
    convention (see e8_prevention.csv / notebook_blocks5.py E8_MAIN) rather than the
    more common "probe an un-finetuned backbone" convention -- kept consistent with
    existing data so the two are directly comparable."""
    probe_model = copy.deepcopy(model).to(device)
    for p in probe_model.parameters():
        p.requires_grad = False
    old_head = get_classifier_module(probe_model, arch)
    new_head = nn.Linear(old_head.in_features, old_head.out_features).to(device)
    if arch == 'mobilenetv3':
        probe_model.classifier[-1] = new_head
    elif arch == 'shufflenetv2':
        probe_model.fc = new_head
    elif arch == 'mobilevit':
        probe_model.head.fc = new_head
    for p in new_head.parameters():
        p.requires_grad = True
    acc = linear_probe(probe_model, new_head.parameters(), train_loader, val_loader, device=device, epochs=epochs)
    del probe_model
    gc.collect()
    return acc
'''

ADVERSARIAL_EXTRA = '''\
# Ported from src/eval/adversarial.py (written but never actually run to a CSV in the
# original pipeline) -- logic unchanged, just inlined for the self-contained-notebook
# convention every other block here follows.
def fgsm_attack(model, x, y, eps, criterion):
    x = x.clone().detach().requires_grad_(True)
    loss = criterion(model(x), y)
    grad = torch.autograd.grad(loss, x)[0]
    return (x + eps * grad.sign()).detach().clamp(0, 1)


def pgd_attack(model, x, y, eps, alpha, steps, criterion, random_start=True):
    x_orig = x.clone().detach()
    x_adv = x_orig.clone()
    if random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = x_adv.clamp(0, 1)
    for _ in range(steps):
        x_adv = x_adv.clone().detach().requires_grad_(True)
        loss = criterion(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x_orig - eps), x_orig + eps).clamp(0, 1)
    return x_adv.detach()


class _NormalizedWrap(nn.Module):
    """Wraps a model that expects normalized input so attacks can operate in raw
    [0,1] pixel space (standard adversarial-robustness convention) while still calling
    through to the model's own forward pass correctly."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, inp):
        return self.m(normalize_batch(inp))


def evaluate_attack(model, attack_fn, raw_loader, device=DEVICE, n_images=500):
    """Operates on RAW [0,1] images (raw_test_loader) -- attacks are defined in pixel
    space, not normalized space."""
    model.eval()
    wrapped = _NormalizedWrap(model)
    criterion = nn.CrossEntropyLoss()
    correct, total = 0, 0
    for x, y in raw_loader:
        if total >= n_images:
            break
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(wrapped, x, y, criterion)
        with torch.no_grad():
            out = wrapped(x_adv)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total
'''

CALIB_EXTRA = '''\
def compute_ece_with_bins(logits, labels, n_bins=15):
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(1)
    confs, accs = conf.numpy(), (pred == labels).numpy()
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() == 0:
            bins.append((float((lo + hi) / 2), None, None, 0.0))
            continue
        bc, ba, bf = float(confs[mask].mean()), float(accs[mask].mean()), float(mask.sum() / len(confs))
        ece += bf * abs(bc - ba)
        bins.append((float((lo + hi) / 2), bc, ba, bf))
    return float(ece), bins


def mean_confidence_on_wrong(logits, labels):
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(1)
    wrong = (pred != labels)
    if wrong.sum().item() == 0:
        return None, 0
    return float(conf[wrong].mean().item()), int(wrong.sum().item())
'''

E10_MAIN = '''\
import_upstream_checkpoints('phase0-checkpoints')

SEED = 42
seed_everything(SEED)
data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(SEED)

# Reduced-N budget for this CPU-only push (see module docstring). Every count below is
# written into its output CSV's n_* column, not hidden.
N_REPR = 500          # CKA / Davies-Bouldin / t-SNE probe set size
N_PROBE_EPOCHS = 6    # matches E8's own linear_probe_acc convention (notebook_blocks5.py)
N_ADV_IMAGES = 500     # FGSM/PGD subset size (CPU-feasible; documented, not hidden)
PGD_STEPS = 20
PGD_EPS = 8 / 255
PGD_ALPHA = 2 / 255
N_SEVERITY = 300       # per (corruption, severity) subsample for the severity sweep
SEVERITY_CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'jpeg_compression']
N_RELIABILITY = 1000   # clean/corrupted eval-set size for reliability bins + conf-on-wrong

def get_base_model(arch, regime):
    run_name = f'base_{arch}_{regime}_{SEED}'
    model = build_model(arch, pretrained=(regime == 'pretrained'))
    model, _, _ = train_model(model, train_loader, val_loader, run_name, resume=True)
    model.eval()
    return model

base_models = {}
for arch in ARCHS:
    for regime in REGIMES:
        base_models[(arch, regime)] = get_base_model(arch, regime)
        print(f'[E10] loaded {arch}-{regime} from phase0 checkpoint')

# ---------------------------------------------------------------------------- Fig 16: CKA
CKA_PATH = f'{RESULTS_DIR}/e10_cka_multiarch.csv'
cka_rows = []
if os.path.exists(CKA_PATH):
    cka_rows = pd.read_csv(CKA_PATH).to_dict('records')
done_cka = {r['arch'] for r in cka_rows}
for arch in ARCHS:
    if arch in done_cka:
        print(f'[E10 CKA] {arch}: already done, skipping'); continue
    rows = cka_by_layer(base_models[(arch, 'scratch')], base_models[(arch, 'pretrained')],
                         raw_test_loader, max_n=N_REPR)
    for r in rows:
        r['arch'] = arch; r['n_probe'] = N_REPR
    cka_rows.extend(rows)
    pd.DataFrame(cka_rows).to_csv(CKA_PATH, index=False)
    print(f'[E10 CKA] {arch}: {len(rows)} layers, mean CKA={np.mean([r["cka"] for r in rows]):.3f}')

# ------------------------------------------------------------- Fig 17: Davies-Bouldin/t-SNE
DB_PATH = f'{RESULTS_DIR}/e10_davies_bouldin.csv'
db_rows = []
if os.path.exists(DB_PATH):
    db_rows = pd.read_csv(DB_PATH).to_dict('records')
done_db = {(r['arch'], r['regime']) for r in db_rows}
for arch in ARCHS:
    for regime in REGIMES:
        if (arch, regime) in done_db:
            print(f'[E10 DB] {arch}-{regime}: already done, skipping'); continue
        X, Y = extract_penultimate(base_models[(arch, regime)], arch, test_loader, max_n=N_REPR)
        db_raw = davies_bouldin(X, Y)
        X2 = tsne_2d(X, seed=SEED)
        db_tsne = davies_bouldin(X2, Y)
        db_rows.append({'arch': arch, 'regime': regime, 'db_raw': db_raw, 'db_tsne': db_tsne, 'n_probe': N_REPR})
        pd.DataFrame(db_rows).to_csv(DB_PATH, index=False)
        print(f'[E10 DB] {arch}-{regime}: raw={db_raw:.3f} tsne={db_tsne:.3f}')

# ------------------------------------------------------------------ Fig 15: linear probe
PROBE_PATH = f'{RESULTS_DIR}/e10_linear_probe.csv'
probe_rows = []
if os.path.exists(PROBE_PATH):
    probe_rows = pd.read_csv(PROBE_PATH).to_dict('records')
done_probe = {(r['arch'], r['probe_source']) for r in probe_rows}
for arch in ARCHS:
    if (arch, 'pretrained_frozen') not in done_probe:
        acc = frozen_linear_probe_acc(base_models[(arch, 'pretrained')], arch, train_loader, val_loader,
                                       epochs=N_PROBE_EPOCHS)
        probe_rows.append({'arch': arch, 'probe_source': 'pretrained_frozen', 'probe_acc': acc * 100,
                            'epochs': N_PROBE_EPOCHS})
        pd.DataFrame(probe_rows).to_csv(PROBE_PATH, index=False)
        print(f'[E10 probe] {arch} pretrained_frozen: {acc*100:.2f}')
    if (arch, 'random_frozen') not in done_probe:
        fresh = build_model(arch, pretrained=False).to(DEVICE)
        acc = frozen_linear_probe_acc(fresh, arch, train_loader, val_loader, epochs=N_PROBE_EPOCHS)
        probe_rows.append({'arch': arch, 'probe_source': 'random_frozen', 'probe_acc': acc * 100,
                            'epochs': N_PROBE_EPOCHS})
        pd.DataFrame(probe_rows).to_csv(PROBE_PATH, index=False)
        print(f'[E10 probe] {arch} random_frozen: {acc*100:.2f}')
        del fresh; gc.collect()

# --------------------------------------------------------------------- Fig 4: FGSM / PGD
ADV_PATH = f'{RESULTS_DIR}/e10_adversarial.csv'
adv_rows = []
if os.path.exists(ADV_PATH):
    adv_rows = pd.read_csv(ADV_PATH).to_dict('records')
done_adv = {(r['arch'], r['regime'], r['attack']) for r in adv_rows}
for arch in ARCHS:
    for regime in REGIMES:
        model = base_models[(arch, regime)]
        if (arch, regime, 'fgsm') not in done_adv:
            acc = evaluate_attack(model, lambda m, x, y, c: fgsm_attack(m, x, y, PGD_EPS, c),
                                   raw_test_loader, n_images=N_ADV_IMAGES)
            adv_rows.append({'arch': arch, 'regime': regime, 'attack': 'fgsm', 'eps': PGD_EPS,
                              'accuracy': acc * 100, 'n_images': N_ADV_IMAGES})
            pd.DataFrame(adv_rows).to_csv(ADV_PATH, index=False)
            print(f'[E10 adv] {arch}-{regime} FGSM: {acc*100:.2f}')
        if (arch, regime, 'pgd20') not in done_adv:
            acc = evaluate_attack(
                model,
                lambda m, x, y, c: pgd_attack(m, x, y, PGD_EPS, PGD_ALPHA, PGD_STEPS, c),
                raw_test_loader, n_images=N_ADV_IMAGES)
            adv_rows.append({'arch': arch, 'regime': regime, 'attack': 'pgd20', 'eps': PGD_EPS,
                              'accuracy': acc * 100, 'n_images': N_ADV_IMAGES})
            pd.DataFrame(adv_rows).to_csv(ADV_PATH, index=False)
            print(f'[E10 adv] {arch}-{regime} PGD-20: {acc*100:.2f}')

# --------------------------------------------------------------- Fig 18: severity sweep
SEV_PATH = f'{RESULTS_DIR}/e10_severity_sweep.csv'
sev_rows = []
if os.path.exists(SEV_PATH):
    sev_rows = pd.read_csv(SEV_PATH).to_dict('records')
done_sev = {(r['arch'], r['regime'], r['corruption'], int(r['severity'])) for r in sev_rows}
_, test_t, _ = build_transforms(IMG_SIZE)
for arch in ARCHS:
    for regime in REGIMES:
        model = base_models[(arch, regime)]
        for corruption in SEVERITY_CORRUPTIONS:
            for sev in range(1, 6):
                if (arch, regime, corruption, sev) in done_sev:
                    continue
                ds = CIFAR10C(CIFAR10C_DIR, corruption, sev, transform=test_t, n_samples=N_SEVERITY, seed=SEED)
                dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
                acc = evaluate_clean(model, dl)['top1_acc']
                sev_rows.append({'arch': arch, 'regime': regime, 'corruption': corruption, 'severity': sev,
                                  'accuracy': acc * 100, 'n_images': N_SEVERITY})
                pd.DataFrame(sev_rows).to_csv(SEV_PATH, index=False)
        print(f'[E10 severity] {arch}-{regime}: done')

# ------------------------------------------------------ Fig 7: low-light x noise grid
LLN_PATH = f'{RESULTS_DIR}/e10_lowlight_noise_grid.csv'
lln_rows = []
if os.path.exists(LLN_PATH):
    lln_rows = pd.read_csv(LLN_PATH).to_dict('records')
done_lln = {(r['regime'], round(float(r['brightness']), 3), round(float(r['sigma']), 3)) for r in lln_rows}
BRIGHTNESS_LEVELS = [1.0, 0.6, 0.4, 0.25, 0.15, 0.08]
SIGMA_LEVELS = [0.0, 0.03, 0.06, 0.10, 0.15]
LLN_ARCH = 'mobilenetv3'
for regime in REGIMES:
    model = base_models[(LLN_ARCH, regime)]
    for b in BRIGHTNESS_LEVELS:
        for s in SIGMA_LEVELS:
            key = (regime, round(b, 3), round(s, 3))
            if key in done_lln:
                continue
            correct, total = 0, 0
            for bi, (x, y) in enumerate(raw_test_loader):
                if total >= 500:
                    break
                x, y = x.to(DEVICE), y.to(DEVICE)
                idx = list(range(total, total + x.size(0)))
                x_c = low_light_batch(x, b, s, idx, seed=SEED)
                with torch.no_grad():
                    out = model(normalize_batch(x_c))
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
            lln_rows.append({'arch': LLN_ARCH, 'regime': regime, 'brightness': b, 'sigma': s,
                              'accuracy': 100 * correct / total, 'n_images': total})
            pd.DataFrame(lln_rows).to_csv(LLN_PATH, index=False)
    print(f'[E10 lowlight x noise] {regime}: done')

# ---------------------------------------------------- Fig 12/13: reliability + conf-wrong
REL_PATH = f'{RESULTS_DIR}/e10_reliability_bins.csv'
CW_PATH = f'{RESULTS_DIR}/e10_confidence_on_wrong.csv'
rel_rows = pd.read_csv(REL_PATH).to_dict('records') if os.path.exists(REL_PATH) else []
cw_rows = pd.read_csv(CW_PATH).to_dict('records') if os.path.exists(CW_PATH) else []
done_rel = {(r['arch'], r['regime'], r['condition']) for r in rel_rows}
done_cw = {(r['arch'], r['regime'], r['corruption']) for r in cw_rows}
CW_CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'jpeg_compression']

for arch in ARCHS:
    for regime in REGIMES:
        model = base_models[(arch, regime)]

        if (arch, regime, 'clean') not in done_rel:
            logits, labels = get_logits_labels(model, test_loader)
            ece, bins = compute_ece_with_bins(logits, labels)
            for bc, mc, ma, bf in bins:
                rel_rows.append({'arch': arch, 'regime': regime, 'condition': 'clean',
                                  'bin_center': bc, 'mean_conf': mc, 'mean_acc': ma, 'frac': bf, 'ece': ece})
            pd.DataFrame(rel_rows).to_csv(REL_PATH, index=False)

        cond = 'gaussian_noise_sev3'
        if (arch, regime, cond) not in done_rel:
            ds = CIFAR10C(CIFAR10C_DIR, 'gaussian_noise', 3, transform=test_t, n_samples=N_RELIABILITY, seed=SEED)
            dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
            logits, labels = get_logits_labels(model, dl)
            ece, bins = compute_ece_with_bins(logits, labels)
            for bc, mc, ma, bf in bins:
                rel_rows.append({'arch': arch, 'regime': regime, 'condition': cond,
                                  'bin_center': bc, 'mean_conf': mc, 'mean_acc': ma, 'frac': bf, 'ece': ece})
            pd.DataFrame(rel_rows).to_csv(REL_PATH, index=False)

        for corruption in CW_CORRUPTIONS:
            if (arch, regime, corruption) in done_cw:
                continue
            ds = CIFAR10C(CIFAR10C_DIR, corruption, 3, transform=test_t, n_samples=N_RELIABILITY, seed=SEED)
            dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
            logits, labels = get_logits_labels(model, dl)
            mean_conf_wrong, n_wrong = mean_confidence_on_wrong(logits, labels)
            cw_rows.append({'arch': arch, 'regime': regime, 'corruption': corruption,
                             'mean_conf_on_wrong': mean_conf_wrong, 'n_wrong': n_wrong, 'n_images': N_RELIABILITY})
            pd.DataFrame(cw_rows).to_csv(CW_PATH, index=False)
        print(f'[E10 reliability/conf-wrong] {arch}-{regime}: done')

print('[E10] all blocks complete.')
'''
