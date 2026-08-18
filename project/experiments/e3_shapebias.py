"""E3: real shape-bias measurement via AdaIN cue-conflict images + Eq.4 proxy
validation. Falls back to reporting only the Eq.4 proxy if AdaIN can't be
trained/loaded (e.g. no painting corpus attached) -- see src/data/stylize.py.
"""
from __future__ import annotations

import logging

import torch
from torch.utils.data import DataLoader, Dataset

from src.config import ARCHS, CIFAR10C_CORRUPTIONS, REGIMES, ExperimentConfig
from src.data.cifar10c import CIFAR10C
from src.data.datasets import build_transforms
from src.data.stylize import _vgg_encoder, stylize, train_decoder_briefly
from src.eval.accuracy import evaluate_clean
from src.eval.shapebias import compute_shape_bias_proxy, real_shape_bias, validate_proxy
from src.utils.registry import register_experiment

from experiments._common import cifar10_loaders, get_device, get_or_train_model, write_csv

log = logging.getLogger(__name__)


class CueConflictDataset(Dataset):
    """Content image from class A, style image from class B (A != B), both drawn
    from CIFAR-10. Yields (stylized_image, content_label, style_label, alpha)."""

    def __init__(self, base_dataset, encoder, decoder, device, alphas=(0.5, 1.0), n_pairs=200, seed=0):
        import numpy as np
        rng = np.random.default_rng(seed)
        self.base = base_dataset
        self.encoder, self.decoder, self.device = encoder, decoder, device
        targets = [base_dataset[i][1] for i in range(len(base_dataset))]
        self.pairs = []
        for _ in range(n_pairs):
            i, j = rng.integers(0, len(base_dataset), size=2)
            if targets[i] == targets[j]:
                continue
            alpha = alphas[rng.integers(0, len(alphas))]
            self.pairs.append((int(i), int(j), float(alpha)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j, alpha = self.pairs[idx]
        content_x, content_y = self.base[i]
        style_x, style_y = self.base[j]
        with torch.no_grad():
            out = stylize(content_x.unsqueeze(0).to(self.device), style_x.unsqueeze(0).to(self.device),
                           self.encoder, self.decoder, alpha=alpha)
        return out.squeeze(0).cpu(), content_y, style_y, alpha


@register_experiment("e3")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    seed = cfg.seed
    data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(cfg, seed)

    # -- Eq.4 proxy (needs per-corruption CIFAR-10-C accuracies) --
    proxy_rows = []
    proxy_scores, real_scores, arch_regime_keys = [], [], []
    _, test_t, _ = build_transforms(cfg.train.resolution)

    for arch in ARCHS:
        for regime in REGIMES:
            model = get_or_train_model(cfg, arch, regime, seed, train_loader, val_loader, resume=resume, device=device)
            per_corr = {}
            for corruption in ["elastic_transform", "pixelate", "defocus_blur", "motion_blur"]:
                sev_accs = []
                for sev in range(1, 6):
                    ds = CIFAR10C(cfg.paths.cifar10c_dir, corruption, sev, transform=test_t,
                                   n_samples=200 if quick else 1000, seed=seed)
                    dl = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False)
                    res = evaluate_clean(model, dl, device)
                    sev_accs.append(res["top1_acc"])
                per_corr[corruption] = sev_accs
            proxy = compute_shape_bias_proxy(per_corr)
            proxy_rows.append({"arch": arch, "regime": regime, "shape_bias_proxy": proxy})
            proxy_scores.append(proxy)
            arch_regime_keys.append((arch, regime))
            log.info(f"[E3 proxy] {arch}-{regime}: {proxy:.3f}")

    # -- Real cue-conflict measurement (AdaIN) --
    real_available = False
    decoder = None
    try:
        encoder = _vgg_encoder(device)
        # No painting corpus attached in this project by default: use CIFAR-10 train
        # itself as BOTH content and "style" source when no external style corpus is
        # configured. This is a documented fallback (see src/data/stylize.py) -- for
        # canonical AdaIN results, attach a painting corpus (WikiArt / Painter by
        # Numbers) and pass it as `style_loader` here.
        style_loader = DataLoader(data["train"], batch_size=16, shuffle=True)
        content_loader = DataLoader(data["train"], batch_size=16, shuffle=True)
        decoder = train_decoder_briefly(style_loader, content_loader, device,
                                         steps=20 if quick else 500)
        real_available = decoder is not None
    except Exception as e:
        log.warning(f"[E3] AdaIN unavailable ({e}); reporting Eq.4 proxy only.")

    real_rows = []
    if real_available:
        real_scores_ordered = []
        for arch, regime in arch_regime_keys:
            model = get_or_train_model(cfg, arch, regime, seed, train_loader, val_loader, resume=resume, device=device)
            cue_ds = CueConflictDataset(data["test"], encoder, decoder, device,
                                         n_pairs=20 if quick else 200, seed=seed)
            cue_loader = DataLoader(cue_ds, batch_size=32, shuffle=False)
            score = real_shape_bias(model, cue_loader, device)
            real_rows.append({"arch": arch, "regime": regime, "real_shape_bias": score})
            real_scores_ordered.append(score)
            log.info(f"[E3 real] {arch}-{regime}: {score:.3f}")
        real_scores = real_scores_ordered

    correlation = None
    if real_available and len(real_scores) == len(proxy_scores):
        correlation = validate_proxy(proxy_scores, real_scores)
        log.info(f"[E3] proxy-vs-real correlation: {correlation}")

    write_csv(f"{cfg.paths.results_dir}/e3_shapebias.csv",
              [{**dict(zip(["arch", "regime"], k)),
                "shape_bias_proxy": proxy_rows[i]["shape_bias_proxy"],
                "real_shape_bias": (real_rows[i]["real_shape_bias"] if real_rows else None),
                "pearson_r": correlation["pearson_r"] if correlation else None,
                "spearman_r": correlation["spearman_r"] if correlation else None,
                "proxy_validated": correlation["proxy_validated"] if correlation else None,
                "adain_available": real_available,
                }
               for i, k in enumerate(arch_regime_keys)],
              fieldnames=["arch", "regime", "shape_bias_proxy", "real_shape_bias",
                          "pearson_r", "spearman_r", "proxy_validated", "adain_available"])
    return {"proxy": proxy_rows, "real": real_rows, "correlation": correlation}
