"""Per-experiment MAIN cells (E1-E9) -- the actual experiment loops, ported from
experiments/e*.py into standalone notebook-cell source. No `from src...` imports."""

STYLIZE = '''\
class AdaINDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout, upsample=False):
            layers = [nn.ReflectionPad2d(1), nn.Conv2d(cin, cout, 3), nn.ReLU(inplace=True)]
            if upsample: layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
            return nn.Sequential(*layers)
        self.net = nn.Sequential(
            block(512, 256, upsample=True), block(256,256), block(256,256), block(256,256),
            block(256, 128, upsample=True), block(128,128),
            block(128, 64, upsample=True), block(64,64),
            nn.ReflectionPad2d(1), nn.Conv2d(64, 3, 3))
    def forward(self, x): return self.net(x)

def vgg_encoder(device):
    vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
    encoder = nn.Sequential(*list(vgg.features.children())[:21]).to(device).eval()
    for p in encoder.parameters(): p.requires_grad = False
    return encoder

def adain(content_feat, style_feat, eps=1e-5):
    c_mean = content_feat.mean(dim=(2,3), keepdim=True); c_std = content_feat.std(dim=(2,3), keepdim=True) + eps
    s_mean = style_feat.mean(dim=(2,3), keepdim=True); s_std = style_feat.std(dim=(2,3), keepdim=True) + eps
    return s_std * (content_feat - c_mean) / c_std + s_mean

def train_decoder_briefly(loader, device, steps=300, lr=1e-4, style_weight=10.0):
    try:
        encoder = vgg_encoder(device)
        decoder = AdaINDecoder().to(device)
        opt = torch.optim.Adam(decoder.parameters(), lr=lr)
        it = iter(loader)
        for step in range(steps):
            try:
                style_x, _ = next(it)
            except StopIteration:
                it = iter(loader); style_x, _ = next(it)
            try:
                content_x, _ = next(it)
            except StopIteration:
                it = iter(loader); content_x, _ = next(it)
            n = min(style_x.size(0), content_x.size(0))
            style_x, content_x = style_x[:n].to(device), content_x[:n].to(device)
            with torch.no_grad():
                c_feat = encoder(content_x); s_feat = encoder(style_x)
            t = adain(c_feat, s_feat)
            out = decoder(t)
            out_feat = encoder(out)
            content_loss = F.mse_loss(out_feat, t)
            style_loss = (F.mse_loss(out_feat.mean((2,3)), s_feat.mean((2,3))) +
                          F.mse_loss(out_feat.std((2,3)), s_feat.std((2,3))))
            loss = content_loss + style_weight * style_loss
            opt.zero_grad(); loss.backward(); opt.step()
        return encoder, decoder
    except Exception as e:
        print('AdaIN training failed, falling back to proxy-only:', e)
        return None, None

@torch.no_grad()
def stylize(content_x, style_x, encoder, decoder, alpha=1.0):
    c_feat = encoder(content_x); s_feat = encoder(style_x)
    t = adain(c_feat, s_feat)
    t = alpha * t + (1 - alpha) * c_feat
    return decoder(t).clamp(0, 1)

TEXTURE_DISRUPTING = ('elastic_transform', 'pixelate')
SHAPE_DISRUPTING = ('defocus_blur', 'motion_blur')

def compute_shape_bias_proxy(per_corruption_acc):
    acc_texture = float(np.mean([np.mean(per_corruption_acc[c]) for c in TEXTURE_DISRUPTING]))
    acc_shape = float(np.mean([np.mean(per_corruption_acc[c]) for c in SHAPE_DISRUPTING]))
    return acc_texture / max(acc_shape, 1e-6)

@torch.no_grad()
def real_shape_bias(model, stylized_pairs, encoder, decoder, device):
    model.eval()
    n_shape, n_texture = 0, 0
    for content_x, content_y, style_x, style_y, alpha in stylized_pairs:
        out = stylize(content_x.unsqueeze(0).to(device), style_x.unsqueeze(0).to(device), encoder, decoder, alpha)
        pred = model(out).argmax(1).item()
        if pred == content_y: n_shape += 1
        elif pred == style_y: n_texture += 1
    denom = n_shape + n_texture
    return n_shape / denom if denom > 0 else float('nan')

def validate_proxy(proxy_scores, real_scores):
    from scipy.stats import pearsonr, spearmanr
    pearson_r, pearson_p = pearsonr(proxy_scores, real_scores)
    spearman_r, spearman_p = spearmanr(proxy_scores, real_scores)
    return {'pearson_r': float(pearson_r), 'pearson_p': float(pearson_p),
            'spearman_r': float(spearman_r), 'spearman_p': float(spearman_p),
            'proxy_validated': bool(pearson_r > 0.8), 'n': len(proxy_scores)}
'''

E1_MAIN = '''\
# SCOPE REDUCTION (deliberate, documented -- not silent): the original design called
# for 3 archs x 3 seeds (18 runs, ~50-60 GPU-h at 30 epochs/run on Tiny-ImageNet).
# Cut to fit real compute budget: 1 seed, and MobileViT dropped (consistent with E5
# already deprioritizing it under the same constraint). 30 epochs is KEPT -- that's
# the part actually testing whether the finding holds at scale, not worth cutting.
# This loses seed-variance reporting for the scale experiment specifically; report
# that as a limitation rather than silently running fewer seeds without saying so.
E1_ARCHS = ['mobilenetv3', 'shufflenetv2']
E1_SEEDS = [42]
TINY_ROOT = TINY_IMAGENET_ROOT

# --- Cross-session resumability (see E5_MAIN for the same pattern, same rationale) --
import_upstream_checkpoints('e1-checkpoints')

PERCORR_CSV = f'{RESULTS_DIR}/e1_tinyimagenet_percorruption.csv'
SUMMARY_CSV = f'{RESULTS_DIR}/e1_tinyimagenet_summary.csv'
percorruption_rows = pd.read_csv(PERCORR_CSV).to_dict('records') if os.path.exists(PERCORR_CSV) else []
summary_rows = pd.read_csv(SUMMARY_CSV).to_dict('records') if os.path.exists(SUMMARY_CSV) else []
if summary_rows:
    print(f'[E1 resume] loaded {len(summary_rows)} already-completed (arch,regime,seed) rows from prior run')
done_combos = {(r['arch'], r['regime'], r['seed']) for r in summary_rows}

def save_rows():
    pd.DataFrame(percorruption_rows).to_csv(PERCORR_CSV, index=False)
    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)

tiny = load_tiny_imagenet(TINY_ROOT, '/kaggle/working', IMG_SIZE)
class_to_idx = {c: i for i, c in enumerate(tiny['classes'])}
tiny_c_available = os.path.isdir(TINY_IMAGENET_C_ROOT)

for arch in E1_ARCHS:
    for regime in REGIMES:
        for seed in E1_SEEDS:
            if (arch, regime, seed) in done_combos:
                print(f'=== e1_{arch}_{regime}_{seed}: already done, skipping (resumed from prior run) ===')
                continue
            run_name = f'e1_{arch}_{regime}_{seed}'
            print(f'=== {run_name} ===')
            seed_everything(seed)
            n_val = int(0.1 * len(tiny['train']))
            g = torch.Generator().manual_seed(VAL_SPLIT_SEED)
            train_sub, val_sub = random_split(tiny['train'], [len(tiny['train'])-n_val, n_val], generator=g)
            train_loader = make_dataloader(train_sub, BATCH_SIZE, True, NUM_WORKERS, seed, drop_last=True)
            val_loader = make_dataloader(val_sub, BATCH_SIZE, False, NUM_WORKERS, seed)
            test_loader = make_dataloader(tiny['test'], BATCH_SIZE, False, NUM_WORKERS, seed)
            raw_test_loader = make_dataloader(tiny['test_raw'], BATCH_SIZE, False, NUM_WORKERS, seed)

            model = build_model(arch, pretrained=(regime=='pretrained'), num_classes=200)
            model, best_val_acc, hist = train_model(model, train_loader, val_loader, run_name, epochs=30, resume=True)

            clean = evaluate_clean(model, test_loader, num_classes=200)
            jpeg5 = evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5))

            per_corr = {}
            if tiny_c_available:
                for corruption in CIFAR10C_CORRUPTIONS:
                    sev_accs = []
                    for sev in range(1, 6):
                        try:
                            ds = TinyImageNetC(TINY_IMAGENET_C_ROOT, corruption, sev, class_to_idx, n_samples=1000, seed=seed)
                        except FileNotFoundError:
                            sev_accs = None; break
                        _, test_t, _ = build_transforms(IMG_SIZE)
                        ds.transform = test_t
                        dl = make_dataloader(ds, BATCH_SIZE, False, NUM_WORKERS, seed)
                        res = evaluate_clean(model, dl, num_classes=200)
                        sev_accs.append(res['top1_acc'])
                    if sev_accs:
                        per_corr[corruption] = sev_accs
                        for si, acc in enumerate(sev_accs, start=1):
                            percorruption_rows.append({'arch':arch,'regime':regime,'seed':seed,
                                                        'corruption':corruption,'severity':si,'accuracy':acc*100})
            mce = None
            if per_corr:
                _, mce, _ = compute_ce_and_mce(per_corr)

            summary_rows.append({'arch':arch,'regime':regime,'seed':seed,
                'clean_top1': clean['top1_acc']*100, 'jpeg_q5_acc': jpeg5*100, 'mce': mce,
                'tiny_imagenet_c_available': tiny_c_available,
                'note': 'TinyImageNet classes subset of ImageNet-1k -- overlap biases toward pretrained; no class-disjoint control built (no WordNet closure attached)'})
            save_rows()  # persist after EVERY combo, not just at the end -- see E5_MAIN
            del model; gc.collect(); torch.cuda.empty_cache()

print(pd.DataFrame(summary_rows).to_string(index=False))
'''

E2_MAIN = '''\
bandpass_rows, jpeg_rows, fourier_summaries, crossover_rows = [], [], [], []
seed = 42
_, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(seed)

for arch in ARCHS:
    models = {}
    for regime in REGIMES:
        run_name = f'base_{arch}_{regime}_{seed}'
        m = build_model(arch, pretrained=(regime=='pretrained'))
        m, _, _ = train_model(m, train_loader, val_loader, run_name, resume=True)
        models[regime] = m.eval()

    for regime in REGIMES:
        model = models[regime]
        for mode in ['low', 'high']:
            for radius in BANDPASS_RADII:
                acc, n = bandpass_accuracy(model, raw_test_loader, radius, mode)
                bandpass_rows.append({'arch':arch,'regime':regime,'seed':seed,'mode':mode,'radius':radius,'accuracy':acc*100,'n_images':n})
        print(f'[E2a] {arch}-{regime} band-pass sweep done')

    per_image_correct = {}
    for regime in REGIMES:
        model = models[regime]
        correct_by_q = []
        for q in JPEG_QUALITIES:
            acc, n = jpeg_sweep_accuracy(model, raw_test_loader, q)
            jpeg_rows.append({'arch':arch,'regime':regime,'seed':seed,'quality':q,'accuracy':acc*100})
            correct_by_q.append(acc)
        per_image_correct[regime] = correct_by_q
    q_star = find_crossover_quality(JPEG_QUALITIES, per_image_correct['pretrained'], per_image_correct['scratch'])
    crossover_rows.append({'arch':arch,'q_star':q_star,'ci_low':None,'ci_high':None})
    print(f'[E2c] {arch} crossover q*={q_star}')

    # E2b Fourier heatmap. FIXED (was a real bug): every forward pass here now runs
    # under torch.no_grad() -- without it, each of the ~1000+ forward passes across
    # the eps-calibration + 32x32 grid built and RETAINED a full autograd graph
    # (model.eval() only changes BatchNorm/Dropout behaviour, not autograd tracking),
    # which OOM'd a 14.56GB T4 partway through E2's very first arch. Also restored
    # the task spec's actual scope -- 2,000 images per (u,v) point, not the full
    # 10,000 (which was itself part of what made the leak so large per-iteration) --
    # and batches the forward pass instead of doing all images in one unbatched call.
    FOURIER_EVAL_N = 2000
    with torch.no_grad():
        for regime in REGIMES:
            model = models[regime]
            eps_grid = [0.01,0.02,0.05,0.1,0.15,0.2,0.3]
            xs, ys = [], []
            n_collected = 0
            for x,y in raw_test_loader:
                xs.append(x); ys.append(y); n_collected += x.size(0)
                if n_collected >= FOURIER_EVAL_N: break
            x_all = torch.cat(xs)[:FOURIER_EVAL_N].to(DEVICE)
            y_all = torch.cat(ys)[:FOURIER_EVAL_N].to(DEVICE)

            def batched_acc(x_pert):
                correct = 0
                for bi in range(0, x_pert.size(0), BATCH_SIZE):
                    xb = x_pert[bi:bi+BATCH_SIZE]
                    yb = y_all[bi:bi+BATCH_SIZE]
                    correct += (model(normalize_batch(xb)).argmax(1) == yb).sum().item()
                return correct / x_pert.size(0)

            base_correct = batched_acc(x_all)
            eps = eps_grid[-1]
            for e in eps_grid:
                perturbed = torch.stack([fourier_perturb(x_all[i:i+1],8,8,e,image_idx=i,seed=seed).squeeze(0) for i in range(x_all.size(0))])
                acc = batched_acc(perturbed)
                del perturbed
                if 0.05 <= (base_correct-acc) <= 0.15:
                    eps = e; break
            grid = 32
            us = np.linspace(0, IMG_SIZE-1, grid).astype(int); vs = np.linspace(0, IMG_SIZE-1, grid).astype(int)
            err = np.zeros((grid,grid), dtype=np.float32)
            for gi,u in enumerate(us):
                for gj,v in enumerate(vs):
                    perturbed = torch.stack([fourier_perturb(x_all[i:i+1],int(u),int(v),eps,image_idx=i,seed=seed).squeeze(0) for i in range(x_all.size(0))])
                    acc = batched_acc(perturbed)
                    err[gi,gj] = 1.0 - acc
                    del perturbed
            del x_all, y_all
            gc.collect(); torch.cuda.empty_cache()
            out_path = f'{RESULTS_DIR}/e2b_fourier_heatmap_{arch}_{regime}.npz'
            np.savez(out_path, heatmap=err, eps=eps, grid=grid)
            fourier_summaries.append({'arch':arch,'regime':regime,'eps':eps,'grid':grid,'mean_error_rate':float(err.mean()),'max_error_rate':float(err.max()),'file':out_path})
            print(f'[E2b] {arch}-{regime} fourier heatmap eps={eps} saved')
    del models; gc.collect(); torch.cuda.empty_cache()

pd.DataFrame(bandpass_rows).to_csv(f'{RESULTS_DIR}/e2a_bandpass.csv', index=False)
pd.DataFrame(jpeg_rows).to_csv(f'{RESULTS_DIR}/e2c_jpeg_sweep.csv', index=False)
pd.DataFrame(crossover_rows).to_csv(f'{RESULTS_DIR}/e2c_crossover.csv', index=False)
pd.DataFrame(fourier_summaries).to_csv(f'{RESULTS_DIR}/e2b_fourier_summary.csv', index=False)

verdict_rows = []
for arch in ARCHS:
    pt = sorted([r for r in bandpass_rows if r['arch']==arch and r['regime']=='pretrained' and r['mode']=='low'], key=lambda r: r['radius'])
    sc = sorted([r for r in bandpass_rows if r['arch']==arch and r['regime']=='scratch' and r['mode']=='low'], key=lambda r: r['radius'])
    if pt and sc:
        pt_drop = pt[-1]['accuracy'] - pt[0]['accuracy']; sc_drop = sc[-1]['accuracy'] - sc[0]['accuracy']
        verdict_rows.append({'arch':arch,'pretrained_acc_drop_low_to_high_radius':pt_drop,
                              'scratch_acc_drop_low_to_high_radius':sc_drop,'pretrained_degrades_faster':pt_drop>sc_drop})
pd.DataFrame(verdict_rows).to_csv(f'{RESULTS_DIR}/e2_decision_point.csv', index=False)
print('DECISION POINT:', verdict_rows)
'''

E3_MAIN = '''\
seed = 42
_, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(seed)
data, _, _, _, _ = cifar10_loaders(seed)
_, test_t, _ = build_transforms(IMG_SIZE)

proxy_rows, arch_regime_keys, proxy_scores = [], [], []
models_cache = {}
for arch in ARCHS:
    for regime in REGIMES:
        run_name = f'base_{arch}_{regime}_{seed}'
        m = build_model(arch, pretrained=(regime=='pretrained'))
        m, _, _ = train_model(m, train_loader, val_loader, run_name, resume=True)
        m.eval()
        models_cache[(arch,regime)] = m
        per_corr = {}
        for corruption in ['elastic_transform','pixelate','defocus_blur','motion_blur']:
            sev_accs = []
            for sev in range(1,6):
                ds = CIFAR10C(CIFAR10C_DIR, corruption, sev, transform=test_t, n_samples=1000, seed=seed)
                dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
                res = evaluate_clean(m, dl)
                sev_accs.append(res['top1_acc'])
            per_corr[corruption] = sev_accs
        proxy = compute_shape_bias_proxy(per_corr)
        proxy_rows.append({'arch':arch,'regime':regime,'shape_bias_proxy':proxy})
        proxy_scores.append(proxy); arch_regime_keys.append((arch,regime))
        print(f'[E3 proxy] {arch}-{regime}: {proxy:.3f}')

style_loader = DataLoader(data['train'], batch_size=16, shuffle=True)
encoder, decoder = train_decoder_briefly(style_loader, DEVICE, steps=400)
real_available = decoder is not None

real_rows, real_scores = [], []
if real_available:
    rng = np.random.default_rng(seed)
    targets = [data['test'][i][1] for i in range(min(2000, len(data['test'])))]
    for arch, regime in arch_regime_keys:
        m = models_cache[(arch,regime)]
        pairs = []
        for _ in range(200):
            i, j = rng.integers(0, len(targets), size=2)
            if targets[i] == targets[j]: continue
            cx, cy = data['test'][int(i)]; sx, sy = data['test'][int(j)]
            alpha = [0.5, 1.0][rng.integers(0,2)]
            pairs.append((cx, cy, sx, sy, alpha))
        score = real_shape_bias(m, pairs, encoder, decoder, DEVICE)
        real_rows.append({'arch':arch,'regime':regime,'real_shape_bias':score})
        real_scores.append(score)
        print(f'[E3 real] {arch}-{regime}: {score:.3f}')

correlation = None
if real_available and len(real_scores) == len(proxy_scores):
    correlation = validate_proxy(proxy_scores, real_scores)
    print('[E3] correlation:', correlation)

rows = []
for i, (arch, regime) in enumerate(arch_regime_keys):
    rows.append({'arch':arch,'regime':regime,'shape_bias_proxy':proxy_rows[i]['shape_bias_proxy'],
                 'real_shape_bias': real_rows[i]['real_shape_bias'] if real_rows else None,
                 'pearson_r': correlation['pearson_r'] if correlation else None,
                 'spearman_r': correlation['spearman_r'] if correlation else None,
                 'proxy_validated': correlation['proxy_validated'] if correlation else None,
                 'adain_available': real_available})
pd.DataFrame(rows).to_csv(f'{RESULTS_DIR}/e3_shapebias.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
'''

E4_MAIN = '''\
E4_SEEDS = [42, 123, 2026]
E4_ARCHS = ['mobilenetv3', 'shufflenetv2']
E4_CONDITIONS = [('scratch','augmix'), ('pretrained','augmix'), ('pretrained','pixmix'), ('pretrained','photometric')]
summary_rows = []
_, test_t, raw_t = build_transforms(IMG_SIZE)

for arch in E4_ARCHS:
    for regime, augment in E4_CONDITIONS:
        for seed in E4_SEEDS:
            run_name = f'e4_{arch}_{regime}_{augment}_{seed}'
            print(f'=== {run_name} ===')
            seed_everything(seed)
            data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(seed)
            model = build_model(arch, pretrained=(regime=='pretrained'))

            # transform=Resize(IMG_SIZE) -- NOT None. Every other training path (train_model
            # via cifar10_loaders/build_transforms) resizes CIFAR-10's native 32x32 images to
            # IMG_SIZE=128 before anything else; AugMix/PixMix's shear/translate ops use
            # pixel offsets scaled for 128px, and the model architecture's stride-2 stages
            # assume 128px input. Training at raw 32x32 was a real bug -- caught because
            # every augmix/pixmix run collapsed to ~10% (chance-level) clean accuracy while
            # the photometric condition (which does resize) trained normally.
            resize_only = T.Resize(IMG_SIZE)
            pil_train = torchvision.datasets.CIFAR10(root=CIFAR10_ROOT, train=True, download=False, transform=resize_only)
            train_idx = data['train'].indices if hasattr(data['train'], 'indices') else list(range(len(pil_train)))
            pil_train_sub = Subset(pil_train, train_idx)

            if augment == 'augmix':
                to_tn = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
                class AugMixDS(Dataset):
                    def __len__(self_): return len(pil_train_sub)
                    def __getitem__(self_, i):
                        img, y = pil_train_sub[i]
                        return to_tn(img), to_tn(augmix(img)), to_tn(augmix(img)), y
                loader = DataLoader(AugMixDS(), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                                     drop_last=True, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
                optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=WEIGHT_DECAY)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=PEAK_LR, epochs=EPOCHS, steps_per_epoch=len(loader), pct_start=WARMUP_FRAC)
                criterion = nn.CrossEntropyLoss()
                scaler = torch.amp.GradScaler(DEVICE.type, enabled=(DEVICE.type=='cuda'))
                model = model.to(DEVICE)
                for epoch in range(EPOCHS):
                    model.train(); running=0.0
                    for xc,xa1,xa2,y in loader:
                        xc,xa1,xa2,y = xc.to(DEVICE),xa1.to(DEVICE),xa2.to(DEVICE),y.to(DEVICE)
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type=='cuda')):
                            loss, _ = augmix_jsd_loss(model, xc, xa1, xa2, y, criterion)
                        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()
                        running += loss.item()*xc.size(0)
                    print(f'[{run_name}] epoch {epoch+1}/{EPOCHS} loss={running/len(AugMixDS()):.4f}')
            elif augment == 'pixmix':
                to_tn = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
                class PixMixDS(Dataset):
                    def __len__(self_): return len(pil_train_sub)
                    def __getitem__(self_, i):
                        img, y = pil_train_sub[i]
                        return to_tn(pixmix(img, None)), y
                loader = DataLoader(PixMixDS(), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                                     drop_last=True, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
                model, _, _ = train_model(model, loader, val_loader, run_name, resume=True)
            elif augment == 'photometric':
                raw_train = torchvision.datasets.CIFAR10(root=CIFAR10_ROOT, train=True, download=False, transform=raw_t)
                raw_train_sub = Subset(raw_train, train_idx)
                class PhotoDS(Dataset):
                    def __len__(self_): return len(raw_train_sub)
                    def __getitem__(self_, i):
                        x, y = raw_train_sub[i]
                        x = photometric_aug(x)
                        return normalize_batch(x.unsqueeze(0)).squeeze(0), y
                loader = DataLoader(PhotoDS(), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                                     drop_last=True, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
                model, _, _ = train_model(model, loader, val_loader, run_name, resume=True)

            model = model.to(DEVICE).eval()
            clean = evaluate_clean(model, test_loader)
            jpeg5 = evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5))
            test_logits, test_labels = get_logits_labels(model, test_loader)
            ece_clean = compute_ece(test_logits, test_labels)

            per_corr = {}
            for corruption in CIFAR10C_CORRUPTIONS:
                sev_accs = []
                for sev in range(1,6):
                    ds = CIFAR10C(CIFAR10C_DIR, corruption, sev, transform=test_t, n_samples=1000, seed=seed)
                    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
                    res = evaluate_clean(model, dl)
                    sev_accs.append(res['top1_acc'])
                per_corr[corruption] = sev_accs
            _, mce, _ = compute_ce_and_mce(per_corr)

            summary_rows.append({'arch':arch,'regime':regime,'augment':augment,'seed':seed,
                'clean_top1':clean['top1_acc']*100,'jpeg_q5_acc':jpeg5*100,'mce':mce,'ece_clean':ece_clean})
            del model; gc.collect(); torch.cuda.empty_cache()

pd.DataFrame(summary_rows).to_csv(f'{RESULTS_DIR}/e4_sota_comparison.csv', index=False)
print(pd.DataFrame(summary_rows).to_string(index=False))
'''
