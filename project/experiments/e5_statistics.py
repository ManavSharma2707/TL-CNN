"""E5: statistical power repair. 10 seeds (MobileNetV3 + ShuffleNetV2 prioritised),
significance over ALL 15 corruptions, parametric evals -> full 10k images, OOD
50 -> >=2000 images (near: CIFAR-100; far: SVHN + DTD), full stats battery,
Holm-Bonferroni correction, tables regenerated with CIs as CSV + LaTeX.
"""
from __future__ import annotations

import logging
import os

import numpy as np
from torch.utils.data import DataLoader, Subset

from src.config import CIFAR10C_CORRUPTIONS, ExperimentConfig
from src.data.cifar10c import CIFAR10C
from src.data.datasets import build_transforms, load_cifar100, load_dtd, load_svhn
from src.eval.accuracy import evaluate_clean
from src.eval.corruption import compute_ce_and_mce
from src.eval.ood import compute_ood_scores
from src.stats.tests import compare, holm_bonferroni
from src.utils.registry import register_experiment

from experiments._common import cifar10_loaders, get_device, get_or_train_model, write_csv

log = logging.getLogger(__name__)

E5_SEEDS_FULL = [42, 123, 2026, 7, 1337, 2718, 31415, 8, 99, 555]
E5_PRIORITY_ARCHS = ["mobilenetv3", "shufflenetv2"]  # MobileViT gets 3 seeds unless quota allows more


def _mce_per_seed(model, cfg, seed, test_t, n_per_severity, device):
    per_corr = {}
    for corruption in CIFAR10C_CORRUPTIONS:
        sev_accs = []
        for sev in range(1, 6):
            ds = CIFAR10C(cfg.paths.cifar10c_dir, corruption, sev, transform=test_t,
                           n_samples=n_per_severity, seed=seed)
            dl = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False)
            res = evaluate_clean(model, dl, device)
            sev_accs.append(res["top1_acc"])
        per_corr[corruption] = sev_accs
    return per_corr


@register_experiment("e5")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    _, test_t, _ = build_transforms(cfg.train.resolution)
    n_per_severity = 50 if quick else 10_000  # full test set per task spec 2.3
    seeds = [42, 123] if quick else E5_SEEDS_FULL
    archs = ["mobilenetv3"] if quick else E5_PRIORITY_ARCHS

    clean_by_seed = {arch: {"scratch": [], "pretrained": []} for arch in archs}
    mce_by_seed = {arch: {"scratch": [], "pretrained": []} for arch in archs}
    per_corruption_ce_by_seed = {arch: {"scratch": {c: [] for c in CIFAR10C_CORRUPTIONS},
                                         "pretrained": {c: [] for c in CIFAR10C_CORRUPTIONS}} for arch in archs}

    for arch in archs:
        for seed in seeds:
            _, train_loader, val_loader, test_loader, _ = cifar10_loaders(cfg, seed)
            for regime in ["scratch", "pretrained"]:
                model = get_or_train_model(cfg, arch, regime, seed, train_loader, val_loader,
                                            resume=resume, device=device)
                clean = evaluate_clean(model, test_loader, device)
                clean_by_seed[arch][regime].append(clean["top1_acc"])

                per_corr = _mce_per_seed(model, cfg, seed, test_t, n_per_severity, device)
                _, mce, _ = compute_ce_and_mce(per_corr)
                mce_by_seed[arch][regime].append(mce)
                for c in CIFAR10C_CORRUPTIONS:
                    ce_c = 1.0 - float(np.mean(per_corr[c]))
                    per_corruption_ce_by_seed[arch][regime][c].append(ce_c)
                log.info(f"[E5] {arch}-{regime} seed={seed}: clean={clean['top1_acc']*100:.2f} mce={mce:.4f}")

    # -- Full statistics battery per headline comparison --
    stats_rows = []
    for arch in archs:
        s_clean = np.array(clean_by_seed[arch]["scratch"])
        p_clean = np.array(clean_by_seed[arch]["pretrained"])
        result = compare(s_clean, p_clean, n_bootstrap=10_000, seed=0)
        result.update({"arch": arch, "comparison": "clean_accuracy"})
        stats_rows.append(result)

        s_mce = np.array(mce_by_seed[arch]["scratch"])
        p_mce = np.array(mce_by_seed[arch]["pretrained"])
        result = compare(s_mce, p_mce, n_bootstrap=10_000, seed=0)
        result.update({"arch": arch, "comparison": "mce"})
        stats_rows.append(result)

        # Per-corruption CE comparisons -> Holm-Bonferroni across the 15
        per_corr_results = []
        for c in CIFAR10C_CORRUPTIONS:
            s = np.array(per_corruption_ce_by_seed[arch]["scratch"][c])
            p = np.array(per_corruption_ce_by_seed[arch]["pretrained"][c])
            r = compare(s, p, n_bootstrap=2000, seed=0)
            r.update({"arch": arch, "comparison": f"ce_{c}"})
            per_corr_results.append(r)
        pvals = [r.get("paired_t_p", 1.0) or 1.0 for r in per_corr_results]
        adj = holm_bonferroni(pvals)
        for r, a in zip(per_corr_results, adj):
            r["holm_bonferroni_p"] = a
        stats_rows.extend(per_corr_results)

    write_csv(f"{cfg.paths.results_dir}/e5_statistics.csv", stats_rows)

    # -- OOD: near (CIFAR-100, all classes 20/class) + far (SVHN, DTD) --
    ood_rows = []
    cifar100_test = None
    if os.path.isdir(cfg.paths.cifar100_root):
        cifar100_test = load_cifar100(cfg.paths.cifar100_root, cfg.train.resolution)
    svhn_test = load_svhn(cfg.paths.svhn_root, cfg.train.resolution, "/kaggle/working") if os.path.isdir(cfg.paths.svhn_root) else None
    dtd_test = load_dtd(cfg.paths.dtd_root, cfg.train.resolution) if os.path.isdir(cfg.paths.dtd_root) else None

    for arch in archs:
        seed = seeds[0]
        _, train_loader, val_loader, test_loader, _ = cifar10_loaders(cfg, seed)
        id_loader = DataLoader(Subset(test_loader.dataset, list(range(min(2000, len(test_loader.dataset))))),
                                batch_size=cfg.train.batch_size, shuffle=False)
        for regime in ["scratch", "pretrained"]:
            model = get_or_train_model(cfg, arch, regime, seed, train_loader, val_loader,
                                        resume=resume, device=device)
            if cifar100_test is not None:
                idx = np.random.RandomState(seed).choice(len(cifar100_test), min(2000, len(cifar100_test)), replace=False)
                near_loader = DataLoader(Subset(cifar100_test, idx.tolist()), batch_size=cfg.train.batch_size, shuffle=False)
                scores = compute_ood_scores(model, id_loader, near_loader, device)
                ood_rows.append({"arch": arch, "regime": regime, "ood_set": "cifar100_near", **scores})
            if svhn_test is not None:
                idx = np.random.RandomState(seed).choice(len(svhn_test), min(2000, len(svhn_test)), replace=False)
                far_loader = DataLoader(Subset(svhn_test, idx.tolist()), batch_size=cfg.train.batch_size, shuffle=False)
                scores = compute_ood_scores(model, id_loader, far_loader, device)
                ood_rows.append({"arch": arch, "regime": regime, "ood_set": "svhn_far", **scores})
            if dtd_test is not None:
                idx = np.random.RandomState(seed).choice(len(dtd_test), min(2000, len(dtd_test)), replace=False)
                far_loader = DataLoader(Subset(dtd_test, idx.tolist()), batch_size=cfg.train.batch_size, shuffle=False)
                scores = compute_ood_scores(model, id_loader, far_loader, device)
                ood_rows.append({"arch": arch, "regime": regime, "ood_set": "dtd_far", **scores})

    write_csv(f"{cfg.paths.results_dir}/e5_ood.csv", ood_rows)
    return {"stats": stats_rows, "ood": ood_rows}
