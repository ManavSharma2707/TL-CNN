"""Per-experiment MAIN cells, part 2 (E5-E9)."""

E5_MAIN = '''\
# SCOPE REDUCTION (deliberate, documented -- not silent): the original design called
# for 10 seeds x full-10,000-image-per-severity evaluation, but empirically that is
# ~400 GPU-hours (1 model took ~10h for training+eval alone; 40 models needed). Cut to
# fit real compute budget: 3 seeds (matches the ORIGINAL conference-level seed count --
# still a real number, not a toy) and 1,000 images/severity (still 1.3-5x more than
# the original study's 200-768-image subsamples). This is a real loss of statistical
# power vs the ~10-seed Q1/Q2 target and should be reported as a limitation, not hidden.
E5_SEEDS_REDUCED = [42, 123, 2026]
E5_PRIORITY_ARCHS = ['mobilenetv3', 'shufflenetv2']
E5_EVAL_N_PER_SEVERITY = 1000
_, test_t, _ = build_transforms(IMG_SIZE)

# --- Cross-session resumability -----------------------------------------------------
# e1/e5 routinely exceed one 9h Kaggle session. Without this, a session cutoff means
# re-pushing retrains AND re-evaluates every model from zero -- the expensive part
# (mCE eval) would be repeated even for already-finished models. Instead: import any
# prior partial-results CSV this notebook itself published (kernel_meta.py attaches
# "{username}/e5-checkpoints" automatically once one exists), load already-completed
# (arch,regime,seed) combos from it, and skip them in the loop below.
import_upstream_checkpoints('e5-checkpoints')

RAW_CSV_PATH = f'{RESULTS_DIR}/e5_raw_per_seed.csv'
CE_COLS = [f'ce_{c}' for c in CIFAR10C_CORRUPTIONS]
raw_rows = []
if os.path.exists(RAW_CSV_PATH):
    raw_rows = pd.read_csv(RAW_CSV_PATH).to_dict('records')
    print(f'[E5 resume] loaded {len(raw_rows)} already-completed (arch,regime,seed) rows from prior run')
done_combos = {(r['arch'], r['regime'], r['seed']) for r in raw_rows}

def save_raw_rows():
    pd.DataFrame(raw_rows).to_csv(RAW_CSV_PATH, index=False)

def mce_per_seed(model, seed, n_per_severity):
    per_corr = {}
    for corruption in CIFAR10C_CORRUPTIONS:
        sev_accs = []
        for sev in range(1, 6):
            ds = CIFAR10C(CIFAR10C_DIR, corruption, sev, transform=test_t, n_samples=n_per_severity, seed=seed)
            dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
            res = evaluate_clean(model, dl)
            sev_accs.append(res['top1_acc'])
        per_corr[corruption] = sev_accs
    return per_corr

for arch in E5_PRIORITY_ARCHS:
    for seed in E5_SEEDS_REDUCED:
        seed_everything(seed)
        _, train_loader, val_loader, test_loader, _ = cifar10_loaders(seed)
        for regime in ['scratch', 'pretrained']:
            if (arch, regime, seed) in done_combos:
                print(f'[E5] {arch}-{regime} seed={seed}: already done, skipping (resumed from prior run)')
                continue
            run_name = f'base_{arch}_{regime}_{seed}'
            model = build_model(arch, pretrained=(regime=='pretrained'))
            model, _, _ = train_model(model, train_loader, val_loader, run_name, resume=True)
            model.eval()
            clean = evaluate_clean(model, test_loader)
            per_corr = mce_per_seed(model, seed, n_per_severity=E5_EVAL_N_PER_SEVERITY)
            _, mce, _ = compute_ce_and_mce(per_corr)
            row = {'arch': arch, 'regime': regime, 'seed': seed,
                   'clean_top1': clean['top1_acc'], 'mce': mce}
            for c in CIFAR10C_CORRUPTIONS:
                row[f'ce_{c}'] = 1.0 - float(np.mean(per_corr[c]))
            raw_rows.append(row)
            save_raw_rows()  # persist after EVERY combo, not just at the end
            print(f'[E5] {arch}-{regime} seed={seed}: clean={clean["top1_acc"]*100:.2f} mce={mce:.4f}')
            del model; gc.collect(); torch.cuda.empty_cache()

# Reconstruct the per-seed dicts the stats battery needs, from raw_rows (works
# identically whether those rows came from this session or were resumed from a prior one).
clean_by_seed = {arch: {'scratch': [], 'pretrained': []} for arch in E5_PRIORITY_ARCHS}
mce_by_seed = {arch: {'scratch': [], 'pretrained': []} for arch in E5_PRIORITY_ARCHS}
per_corruption_ce_by_seed = {arch: {'scratch': {c: [] for c in CIFAR10C_CORRUPTIONS},
                                     'pretrained': {c: [] for c in CIFAR10C_CORRUPTIONS}} for arch in E5_PRIORITY_ARCHS}
for r in sorted(raw_rows, key=lambda r: (r['arch'], r['regime'], r['seed'])):
    arch, regime = r['arch'], r['regime']
    if arch not in clean_by_seed:
        continue
    clean_by_seed[arch][regime].append(r['clean_top1'])
    mce_by_seed[arch][regime].append(r['mce'])
    for c in CIFAR10C_CORRUPTIONS:
        per_corruption_ce_by_seed[arch][regime][c].append(r[f'ce_{c}'])

stats_rows = []
for arch in E5_PRIORITY_ARCHS:
    s_clean, p_clean = np.array(clean_by_seed[arch]['scratch']), np.array(clean_by_seed[arch]['pretrained'])
    r = compare(s_clean, p_clean, n_bootstrap=10000, seed=0); r.update({'arch':arch,'comparison':'clean_accuracy'})
    stats_rows.append(r)
    s_mce, p_mce = np.array(mce_by_seed[arch]['scratch']), np.array(mce_by_seed[arch]['pretrained'])
    r = compare(s_mce, p_mce, n_bootstrap=10000, seed=0); r.update({'arch':arch,'comparison':'mce'})
    stats_rows.append(r)
    per_corr_results = []
    for c in CIFAR10C_CORRUPTIONS:
        s = np.array(per_corruption_ce_by_seed[arch]['scratch'][c]); p = np.array(per_corruption_ce_by_seed[arch]['pretrained'][c])
        rr = compare(s, p, n_bootstrap=2000, seed=0); rr.update({'arch':arch,'comparison':f'ce_{c}'})
        per_corr_results.append(rr)
    pvals = [rr.get('paired_t_p', 1.0) or 1.0 for rr in per_corr_results]
    adj = holm_bonferroni(pvals)
    for rr, a in zip(per_corr_results, adj): rr['holm_bonferroni_p'] = a
    stats_rows.extend(per_corr_results)
pd.DataFrame(stats_rows).to_csv(f'{RESULTS_DIR}/e5_statistics.csv', index=False)

ood_rows = []
cifar100_test = load_cifar100(CIFAR100_ROOT, IMG_SIZE) if os.path.isdir(CIFAR100_ROOT) else None
svhn_test = load_svhn(SVHN_ROOT, IMG_SIZE, '/kaggle/working') if os.path.isdir(SVHN_ROOT) else None
dtd_test = load_dtd(DTD_ROOT, IMG_SIZE) if os.path.isdir(DTD_ROOT) else None

for arch in E5_PRIORITY_ARCHS:
    seed = E5_SEEDS_REDUCED[0]
    _, train_loader, val_loader, test_loader, _ = cifar10_loaders(seed)
    id_loader = DataLoader(Subset(test_loader.dataset, list(range(min(2000, len(test_loader.dataset))))), batch_size=BATCH_SIZE, shuffle=False)
    for regime in ['scratch', 'pretrained']:
        run_name = f'base_{arch}_{regime}_{seed}'
        model = build_model(arch, pretrained=(regime=='pretrained'))
        model, _, _ = train_model(model, train_loader, val_loader, run_name, resume=True)
        model.eval()
        for name, ds in [('cifar100_near', cifar100_test), ('svhn_far', svhn_test), ('dtd_far', dtd_test)]:
            if ds is None: continue
            idx = np.random.RandomState(seed).choice(len(ds), min(2000, len(ds)), replace=False)
            far_loader = DataLoader(Subset(ds, idx.tolist()), batch_size=BATCH_SIZE, shuffle=False)
            scores = compute_ood_scores(model, id_loader, far_loader)
            ood_rows.append({'arch':arch,'regime':regime,'ood_set':name, **scores})
        del model; gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(ood_rows).to_csv(f'{RESULTS_DIR}/e5_ood.csv', index=False)
print('E5 done.', len(stats_rows), 'stats rows,', len(ood_rows), 'ood rows')
'''

E6_MAIN = '''\
ARCH = 'mobilenetv3'; SEED = 42
seed_everything(SEED)
data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(SEED)
run_name = f'base_{ARCH}_pretrained_{SEED}'

# --- Cross-session resumability -----------------------------------------------------
# Unlike e1/e5, this notebook originally had NO resumability: no checkpoint import, no
# incremental CSV writes (results were only written once, after ALL 36 combos). A
# session that got cancelled after finishing all 36 training combos still lost every
# result, because the single pd.DataFrame(rows).to_csv() call never ran. Fixed the same
# way as e1/e5: import any self-published checkpoint dataset (train_model()'s
# resume=True then no-ops training for any combo whose checkpoint already reached its
# final epoch -- see notebook_blocks.py's train_model), and persist results after EVERY
# combo instead of once at the end.
import_upstream_checkpoints('e6-checkpoints')

base_model = build_model(ARCH, pretrained=True)
base_model, _, _ = train_model(base_model, train_loader, val_loader, run_name, resume=True)
base_model.eval()

n_stages = len(get_stages(base_model, ARCH))

def jpeg_q5_acc(model):
    return evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5)) * 100

RESULTS_CSV_PATH = f'{RESULTS_DIR}/e6_layer_localization.csv'
rows = []
if os.path.exists(RESULTS_CSV_PATH):
    rows = pd.read_csv(RESULTS_CSV_PATH).to_dict('records')
    print(f'[E6 resume] loaded {len(rows)} already-completed rows from prior run')
done_keys = {(int(r['k']), r['direction']) for r in rows}

def save_rows():
    pd.DataFrame(rows).to_csv(RESULTS_CSV_PATH, index=False)

if (0, 'baseline') not in done_keys:
    rows.append({'k':0,'direction':'baseline','jpeg_q5_acc': jpeg_q5_acc(base_model)})
    save_rows()

for direction in ['first', 'last']:
    for k in range(1, n_stages):
        if (k, f'reinit_{direction}') in done_keys:
            print(f'[E6a] reinit {direction} k={k}: already done, skipping')
            continue
        model = copy.deepcopy(base_model)
        indices = list(range(k)) if direction=='first' else list(range(n_stages-k, n_stages))
        reinit_stages(model, ARCH, indices)
        rn = f'e6_reinit_{direction}_{k}'
        model, _, _ = train_model(model, train_loader, val_loader, rn, resume=True)
        acc = jpeg_q5_acc(model)
        rows.append({'k':k,'direction':f'reinit_{direction}','jpeg_q5_acc':acc})
        save_rows()
        print(f'[E6a] reinit {direction} k={k}: jpeg_q5={acc:.2f}')
        del model; gc.collect(); torch.cuda.empty_cache()

for k in range(1, n_stages):
    if (k, 'freeze_first') in done_keys:
        print(f'[E6b] freeze first k={k}: already done, skipping')
        continue
    model = copy.deepcopy(base_model)
    freeze_stages(model, ARCH, list(range(k)))
    rn = f'e6_freeze_first_{k}'
    model, _, _ = train_model(model, train_loader, val_loader, rn, resume=True)
    acc = jpeg_q5_acc(model)
    rows.append({'k':k,'direction':'freeze_first','jpeg_q5_acc':acc})
    save_rows()
    print(f'[E6b] freeze first k={k}: jpeg_q5={acc:.2f}')
    del model; gc.collect(); torch.cuda.empty_cache()

CKA_CSV_PATH = f'{RESULTS_DIR}/e6_cka_per_layer.csv'
if os.path.exists(CKA_CSV_PATH):
    print('[E6c] JPEG-FT + CKA analysis already complete, skipping')
else:
    class JPEGAugDataset(Dataset):
        def __init__(self, base_raw_ds, p=0.5):
            self.base = base_raw_ds; self.p = p
        def __len__(self): return len(self.base)
        def __getitem__(self, i):
            x, y = self.base[i]
            if random.random() < self.p:
                x = jpeg(x.unsqueeze(0), random.randint(5, 20)).squeeze(0)
            return normalize_batch(x.unsqueeze(0)).squeeze(0), y

    _, _, raw_t = build_transforms(IMG_SIZE)
    raw_train_full = torchvision.datasets.CIFAR10(root=CIFAR10_ROOT, train=True, download=False, transform=raw_t)
    raw_train_subset = Subset(raw_train_full, data['train'].indices if hasattr(data['train'],'indices') else list(range(len(raw_train_full))))

    ft_model = copy.deepcopy(base_model)
    ft_ds = JPEGAugDataset(raw_train_subset, p=0.5)
    g = torch.Generator().manual_seed(SEED)
    ft_loader = DataLoader(ft_ds, batch_size=256, shuffle=True, drop_last=True, worker_init_fn=seed_worker, generator=g)
    opt = torch.optim.AdamW(ft_model.parameters(), lr=5e-5, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    ft_model.train()
    for ep in range(3):
        running = 0.0
        for x, y in ft_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss = crit(ft_model(x), y); loss.backward(); opt.step()
            running += loss.item() * x.size(0)
        print(f'[E6 JPEG-FT] epoch {ep+1}/3 loss={running/len(ft_ds):.4f}')
    ft_model.eval()

    cka_loader = DataLoader(Subset(data['test'], list(range(min(500, len(data['test']))))), batch_size=64, shuffle=False)
    reps_orig = get_layer_reps(base_model, cka_loader, max_n=500)
    reps_ft = get_layer_reps(ft_model, cka_loader, max_n=500)
    common_layers = [k for k in reps_orig if k in reps_ft and reps_orig[k].shape == reps_ft[k].shape]
    cka_rows = [{'layer': l, 'cka': linear_cka(reps_orig[l], reps_ft[l])} for l in common_layers]
    pd.DataFrame(cka_rows).to_csv(CKA_CSV_PATH, index=False)
    print('[E6c] lowest-CKA layers:', sorted(cka_rows, key=lambda r: r['cka'])[:5])
'''

E7_MAIN = '''\
E7_SEEDS = [42, 123, 2026]
CALIB_CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression']
CALIB_SEVERITIES = [2, 4]
_, test_t, _ = build_transforms(IMG_SIZE)
rows = []

for arch in ARCHS:
    for regime in REGIMES:
        all_seed_logits = []
        test_labels = None
        for seed in E7_SEEDS:
            seed_everything(seed)
            _, train_loader, val_loader, test_loader, _ = cifar10_loaders(seed)
            run_name = f'base_{arch}_{regime}_{seed}'
            model = build_model(arch, pretrained=(regime=='pretrained'))
            model, _, _ = train_model(model, train_loader, val_loader, run_name, resume=True)
            model.eval()

            val_logits, val_labels = get_logits_labels(model, val_loader)
            test_logits, test_labels = get_logits_labels(model, test_loader)
            all_seed_logits.append(test_logits)

            ece_raw = compute_ece(test_logits, test_labels)
            nll_raw, brier_raw = nll_and_brier(test_logits, test_labels)
            rows.append({'arch':arch,'regime':regime,'seed':seed,'method':'uncalibrated','corruption':'clean','severity':0,'ece':ece_raw,'nll':nll_raw,'brier':brier_raw})

            T_clean = temperature_scale(val_logits, val_labels)
            scaled_clean = apply_temperature(test_logits, T_clean)
            ece_ts = compute_ece(scaled_clean, test_labels)
            nll_ts, brier_ts = nll_and_brier(scaled_clean, test_labels)
            rows.append({'arch':arch,'regime':regime,'seed':seed,'method':'temp_scale_clean_fit','corruption':'clean','severity':0,'ece':ece_ts,'nll':nll_ts,'brier':brier_ts,'temperature':T_clean})

            mc_logits_full, mc_labels_full = [], []
            for x, y in test_loader:
                mc_logits_full.append(mc_dropout_logits(model, x.to(DEVICE), n_passes=20).cpu())
                mc_labels_full.append(y)
            mc_logits, mc_labels = torch.cat(mc_logits_full), torch.cat(mc_labels_full)
            ece_mc = compute_ece(mc_logits, mc_labels)
            nll_mc, brier_mc = nll_and_brier(mc_logits, mc_labels)
            rows.append({'arch':arch,'regime':regime,'seed':seed,'method':'mc_dropout','corruption':'clean','severity':0,'ece':ece_mc,'nll':nll_mc,'brier':brier_mc})

            for corruption in CALIB_CORRUPTIONS:
                for sev in CALIB_SEVERITIES:
                    ds = CIFAR10C(CIFAR10C_DIR, corruption, sev, transform=test_t, n_samples=500, seed=seed)
                    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
                    c_logits, c_labels = get_logits_labels(model, dl)
                    ece_c = compute_ece(c_logits, c_labels); nll_c, brier_c = nll_and_brier(c_logits, c_labels)
                    rows.append({'arch':arch,'regime':regime,'seed':seed,'method':'uncalibrated','corruption':corruption,'severity':sev,'ece':ece_c,'nll':nll_c,'brier':brier_c})
                    scaled_c = apply_temperature(c_logits, T_clean)
                    ece_cts = compute_ece(scaled_c, c_labels); nll_cts, brier_cts = nll_and_brier(scaled_c, c_labels)
                    rows.append({'arch':arch,'regime':regime,'seed':seed,'method':'temp_scale_clean_fit','corruption':corruption,'severity':sev,'ece':ece_cts,'nll':nll_cts,'brier':brier_cts,'temperature':T_clean})
                    T_oracle = temperature_scale(c_logits, c_labels)
                    scaled_oracle = apply_temperature(c_logits, T_oracle)
                    ece_oracle = compute_ece(scaled_oracle, c_labels); nll_oracle, brier_oracle = nll_and_brier(scaled_oracle, c_labels)
                    rows.append({'arch':arch,'regime':regime,'seed':seed,'method':'temp_scale_oracle_fit','corruption':corruption,'severity':sev,'ece':ece_oracle,'nll':nll_oracle,'brier':brier_oracle,'temperature':T_oracle})
            del model; gc.collect(); torch.cuda.empty_cache()

        if len(all_seed_logits) >= 2:
            ens_logits = deep_ensemble_logits(all_seed_logits)
            ece_ens = compute_ece(ens_logits, test_labels); nll_ens, brier_ens = nll_and_brier(ens_logits, test_labels)
            rows.append({'arch':arch,'regime':regime,'seed':'ensemble','method':'deep_ensemble','corruption':'clean','severity':0,'ece':ece_ens,'nll':nll_ens,'brier':brier_ens})

pd.DataFrame(rows).to_csv(f'{RESULTS_DIR}/e7_calibration_remedies.csv', index=False)

verdict_rows = []
for arch in ARCHS:
    for corruption, sev in [('clean',0)] + [(c,s) for c in CALIB_CORRUPTIONS for s in CALIB_SEVERITIES]:
        def mean_ece(regime, method):
            vals = [r['ece'] for r in rows if r['arch']==arch and r['regime']==regime and r['method']==method
                    and r['corruption']==corruption and r['severity']==sev and isinstance(r['seed'], int)]
            return sum(vals)/len(vals) if vals else None
        raw_s, raw_p = mean_ece('scratch','uncalibrated'), mean_ece('pretrained','uncalibrated')
        ts_s, ts_p = mean_ece('scratch','temp_scale_clean_fit'), mean_ece('pretrained','temp_scale_clean_fit')
        if None not in (raw_s, raw_p, ts_s, ts_p):
            verdict_rows.append({'arch':arch,'corruption':corruption,'severity':sev,
                'ece_gap_uncalibrated': raw_p-raw_s, 'ece_gap_after_temp_scale': ts_p-ts_s, 'gap_survives': (ts_p-ts_s) > 0})
pd.DataFrame(verdict_rows).to_csv(f'{RESULTS_DIR}/e7_gap_survival_verdict.csv', index=False)
print('[E7 verdict]', verdict_rows[:5], '...')
'''
