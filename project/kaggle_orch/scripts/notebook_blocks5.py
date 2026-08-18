"""Per-experiment MAIN cells, part 3 (E8, E9)."""

E8_MAIN = '''\
ARCH = 'mobilenetv3'
E8_SEEDS = [42, 123, 2026]

def pretrain_backbone(augment):
    run_name = f'e8_pretrain_{augment}'
    tiny = load_tiny_imagenet(TINY_IMAGENET_ROOT, '/kaggle/working', IMG_SIZE)
    model = build_model(ARCH, pretrained=False, num_classes=200)
    n_val = int(0.1 * len(tiny['train']))
    g = torch.Generator().manual_seed(VAL_SPLIT_SEED)
    train_sub, val_sub = random_split(tiny['train'], [len(tiny['train'])-n_val, n_val], generator=g)
    val_loader = make_dataloader(val_sub, BATCH_SIZE, False, NUM_WORKERS, 42)

    if augment == 'photometric':
        raw_t = T.Compose([T.Resize(IMG_SIZE), T.CenterCrop(IMG_SIZE), T.ToTensor()])
        raw_train = torchvision.datasets.ImageFolder(f'{TINY_IMAGENET_ROOT}/train', transform=raw_t)
        raw_train_sub = Subset(raw_train, train_sub.indices)
        class PhotoTinyDS(Dataset):
            def __len__(self_): return len(raw_train_sub)
            def __getitem__(self_, i):
                x, y = raw_train_sub[i]
                x = photometric_aug(x)
                return normalize_batch(x.unsqueeze(0)).squeeze(0), y
        g2 = torch.Generator().manual_seed(42)
        train_loader = DataLoader(PhotoTinyDS(), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                                   drop_last=True, worker_init_fn=seed_worker, generator=g2)
    else:
        train_loader = make_dataloader(train_sub, BATCH_SIZE, True, NUM_WORKERS, 42, drop_last=True)

    seed_everything(42)
    model, _, _ = train_model(model, train_loader, val_loader, run_name, epochs=30, resume=True)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

print('[E8 7.1] pretraining backbones on Tiny-ImageNet-200')
sd_standard = pretrain_backbone('standard')
sd_photometric = pretrain_backbone('photometric')

def transfer_and_evaluate(source_regime, sd, seed):
    seed_everything(seed)
    _, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(seed)

    if source_regime == 'imagenet_standard':
        model = build_model(ARCH, pretrained=True)
    elif source_regime == 'random_init':
        model = build_model(ARCH, pretrained=False)
    else:
        model = build_model(ARCH, pretrained=False, num_classes=200)
        model.load_state_dict(sd)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)

    run_name = f'e8_transfer_{source_regime}_{seed}'
    model, best_val_acc, _ = train_model(model, train_loader, val_loader, run_name, resume=True)
    model = model.to(DEVICE).eval()

    clean = evaluate_clean(model, test_loader)
    _, test_t, _ = build_transforms(IMG_SIZE)
    per_corr = {}
    for corruption in CIFAR10C_CORRUPTIONS:
        sev_accs = []
        for sev in range(1, 6):
            ds = CIFAR10C(CIFAR10C_DIR, corruption, sev, transform=test_t, n_samples=1000, seed=seed)
            dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
            sev_accs.append(evaluate_clean(model, dl)['top1_acc'])
        per_corr[corruption] = sev_accs
    _, mce, _ = compute_ce_and_mce(per_corr)

    jpeg5 = evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5))
    lowlight = evaluate_under_corruption(model, raw_test_loader, lambda x: low_light(x, 0.2, 0.1, image_idx=0, seed=seed))
    test_logits, test_labels = get_logits_labels(model, test_loader)
    ece_clean = compute_ece(test_logits, test_labels)

    ds = CIFAR10C(CIFAR10C_DIR, 'jpeg_compression', 3, transform=test_t, n_samples=500, seed=seed)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    c_logits, c_labels = get_logits_labels(model, dl)
    ece_corrupted = compute_ece(c_logits, c_labels)

    data, _, _, _, _ = cifar10_loaders(seed)
    small_train = Subset(data['train'], list(range(min(2250, len(data['train'])))))
    small_loader = make_dataloader(small_train, min(BATCH_SIZE, 2250), True, NUM_WORKERS, seed, drop_last=True)
    if source_regime in ('tiny_in_standard', 'tiny_in_photometric'):
        de_model = build_model(ARCH, pretrained=False, num_classes=200)
        de_model.load_state_dict(sd)
        de_model.classifier[-1] = nn.Linear(de_model.classifier[-1].in_features, 10)
    else:
        de_model = build_model(ARCH, pretrained=(source_regime=='imagenet_standard'))
    de_model, de_best_val_acc, _ = train_model(de_model, small_loader, val_loader, f'e8_de_{source_regime}_{seed}', epochs=8, resume=True)
    data_eff_2250 = de_best_val_acc * 100

    probe_model = copy.deepcopy(model)
    for p in probe_model.parameters(): p.requires_grad = False
    probe_model.classifier[-1] = nn.Linear(probe_model.classifier[-1].in_features, 10).to(DEVICE)
    for p in probe_model.classifier[-1].parameters(): p.requires_grad = True
    probe_acc = linear_probe(probe_model, probe_model.classifier[-1].parameters(), train_loader, val_loader, epochs=6)

    return {'source_regime': source_regime, 'seed': seed, 'clean_acc': clean['top1_acc']*100, 'mce': mce,
            'jpeg_q5_acc': jpeg5*100, 'lowlight_acc': lowlight*100, 'ece_clean': ece_clean,
            'ece_corrupted': ece_corrupted, 'data_eff_2250': data_eff_2250, 'linear_probe_acc': probe_acc*100}

rows = []
for source_regime, sd in [('random_init', None), ('imagenet_standard', None),
                           ('tiny_in_standard', sd_standard), ('tiny_in_photometric', sd_photometric)]:
    for seed in E8_SEEDS:
        print(f'[E8] transfer + evaluate: {source_regime} seed={seed}')
        rows.append(transfer_and_evaluate(source_regime, sd, seed))
        gc.collect(); torch.cuda.empty_cache()

pd.DataFrame(rows).to_csv(f'{RESULTS_DIR}/e8_prevention.csv', index=False)

def mean_field(regime, field):
    vals = [r[field] for r in rows if r['source_regime']==regime]
    return float(np.mean(vals)) if vals else None

verdict = {'jpeg_q5_random': mean_field('random_init','jpeg_q5_acc'),
           'jpeg_q5_imagenet': mean_field('imagenet_standard','jpeg_q5_acc'),
           'jpeg_q5_tiny_standard': mean_field('tiny_in_standard','jpeg_q5_acc'),
           'jpeg_q5_tiny_photometric': mean_field('tiny_in_photometric','jpeg_q5_acc'),
           'clean_acc_tiny_photometric': mean_field('tiny_in_photometric','clean_acc'),
           'clean_acc_imagenet': mean_field('imagenet_standard','clean_acc'),
           'data_eff_tiny_photometric': mean_field('tiny_in_photometric','data_eff_2250'),
           'data_eff_imagenet': mean_field('imagenet_standard','data_eff_2250')}
pd.DataFrame([verdict]).to_csv(f'{RESULTS_DIR}/e8_verdict.csv', index=False)
print('[E8 verdict]', verdict)
'''

E9_MAIN = '''\
CIFAR10_CLASSES_E9 = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
seed = 42
_, test_t, raw_t = build_transforms(IMG_SIZE)
rows = []

@torch.no_grad()
def evaluate_4way_masked(model, loader, allowed_indices):
    model.eval()
    correct, total = 0, 0
    mask = torch.full((10,), float('-inf'))
    for idx in allowed_indices: mask[idx] = 0.0
    mask = mask.to(DEVICE)
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = (model(x) + mask).argmax(1)
        correct += (pred == y).sum().item(); total += y.size(0)
    return correct / max(total, 1)

def mjpeg_compress(x, crf=40):
    if shutil.which('ffmpeg') is None:
        print('[E9] ffmpeg not on PATH -- falling back to PIL JPEG for mjpeg condition')
        return jpeg(x, quality=max(1, 100 - crf*2))
    out = torch.empty_like(x)
    for i in range(x.size(0)):
        arr = (x[i].permute(1,2,0).cpu().numpy()*255).clip(0,255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as td:
            in_path, out_path, frame_path = (os.path.join(td,'in.png'), os.path.join(td,'out.avi'), os.path.join(td,'frame.png'))
            Image.fromarray(arr).save(in_path)
            subprocess.run(['ffmpeg','-y','-loop','1','-i',in_path,'-frames:v','1','-c:v','mjpeg','-q:v',str(crf),out_path], capture_output=True, timeout=30)
            subprocess.run(['ffmpeg','-y','-i',out_path,frame_path], capture_output=True, timeout=30)
            decoded = np.array(Image.open(frame_path).convert('RGB')).astype(np.float32)/255.0
            out[i] = torch.from_numpy(decoded).permute(2,0,1)
    return out.to(x.device)

if os.path.isdir(EXDARK_ROOT):
    exdark_ds = ExDarkFourClass(EXDARK_ROOT, CIFAR10_CLASSES_E9, transform=test_t)
    if len(exdark_ds) > 0:
        exdark_loader = DataLoader(exdark_ds, batch_size=BATCH_SIZE, shuffle=False)
        allowed = sorted(CIFAR10_CLASSES_E9.index(c) for c in EXDARK_TO_CIFAR10.values())
        for arch in ARCHS:
            for regime in REGIMES:
                seed_everything(seed)
                _, train_loader, val_loader, _, _ = cifar10_loaders(seed)
                run_name = f'base_{arch}_{regime}_{seed}'
                model = build_model(arch, pretrained=(regime=='pretrained'))
                model, _, _ = train_model(model, train_loader, val_loader, run_name, resume=True)
                model.eval()
                acc = evaluate_4way_masked(model, exdark_loader, allowed)
                rows.append({'arch':arch,'regime':regime,'eval':'exdark_4class','value':acc*100,'n_images':len(exdark_ds),
                    'caveat':'ExDark is real low-light photography, not our synthetic low_light corruption -- domain gap includes sensor noise, scene composition, object scale/pose beyond illumination alone.'})
                del model; gc.collect(); torch.cuda.empty_cache()
else:
    print(f'[E9] ExDark not found at {EXDARK_ROOT} -- skipping')
    rows.append({'arch':None,'regime':None,'eval':'exdark_4class','value':None,'n_images':0,'caveat':'ExDark dataset not attached'})

_, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(seed)
small_raw_loader = DataLoader(Subset(raw_test_loader.dataset, list(range(500))), batch_size=32, shuffle=False)
for arch in ARCHS:
    for regime in REGIMES:
        run_name = f'base_{arch}_{regime}_{seed}'
        model = build_model(arch, pretrained=(regime=='pretrained'))
        model, _, _ = train_model(model, train_loader, val_loader, run_name, resume=True)
        model.eval()
        pil_acc = evaluate_under_corruption(model, small_raw_loader, lambda x: jpeg(x, quality=5))
        mjpeg_acc = evaluate_under_corruption(model, small_raw_loader, lambda x: mjpeg_compress(x, crf=40))
        rows.append({'arch':arch,'regime':regime,'eval':'pil_jpeg_q5','value':pil_acc*100,'n_images':500,'caveat':''})
        rows.append({'arch':arch,'regime':regime,'eval':'real_mjpeg_codec','value':mjpeg_acc*100,'n_images':500,
                     'caveat':'confirms whether the JPEG deficit reproduces under a real MJPEG encode/decode pass, not just PIL JPEG'})
        del model; gc.collect(); torch.cuda.empty_cache()

pd.DataFrame(rows).to_csv(f'{RESULTS_DIR}/e9_realdata.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
'''
