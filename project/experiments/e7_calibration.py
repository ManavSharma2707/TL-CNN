"""E7: calibration remedies. Temperature scaling (fit-on-clean = realistic, fit-on-
corrupted = oracle upper bound), deep ensemble (free, reuses E5's seeds), MC dropout,
reliability diagrams. Central question: does the pretrained-vs-scratch ECE gap
survive temperature scaling fit on clean validation data?
"""
from __future__ import annotations

import logging

import torch
from torch.utils.data import DataLoader

from src.config import ARCHS, REGIMES, ExperimentConfig
from src.data.cifar10c import CIFAR10C
from src.data.datasets import build_transforms
from src.eval.calibration import (
    apply_temperature, compute_ece, deep_ensemble_logits, get_logits_labels,
    mc_dropout_logits, nll_and_brier, temperature_scale,
)
from src.utils.registry import register_experiment

from experiments._common import cifar10_loaders, get_device, get_or_train_model, write_csv

log = logging.getLogger(__name__)

E7_SEEDS = [42, 123, 2026]
CALIB_CORRUPTIONS = ["gaussian_noise", "motion_blur", "fog", "jpeg_compression"]
CALIB_SEVERITIES = [2, 4]


@register_experiment("e7")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    _, test_t, _ = build_transforms(cfg.train.resolution)
    seeds = [42] if quick else E7_SEEDS

    rows = []
    for arch in ARCHS:
        for regime in REGIMES:
            all_seed_logits = []
            val_logits_by_seed, val_labels_by_seed = None, None
            for seed in seeds:
                _, train_loader, val_loader, test_loader, _ = cifar10_loaders(cfg, seed)
                model = get_or_train_model(cfg, arch, regime, seed, train_loader, val_loader,
                                            resume=resume, device=device)

                val_logits, val_labels = get_logits_labels(model, val_loader, device)
                test_logits, test_labels = get_logits_labels(model, test_loader, device)
                all_seed_logits.append(test_logits)

                # -- Uncalibrated --
                ece_raw, _ = compute_ece(test_logits, test_labels, n_bins=15)
                nll_raw, brier_raw = nll_and_brier(test_logits, test_labels)
                rows.append({"arch": arch, "regime": regime, "seed": seed, "method": "uncalibrated",
                             "corruption": "clean", "severity": 0, "ece": ece_raw,
                             "nll": nll_raw, "brier": brier_raw})

                # -- Temperature scaling fit on CLEAN val, applied to clean + corrupted --
                T_clean = temperature_scale(val_logits, val_labels)
                scaled_clean = apply_temperature(test_logits, T_clean)
                ece_ts, _ = compute_ece(scaled_clean, test_labels, n_bins=15)
                nll_ts, brier_ts = nll_and_brier(scaled_clean, test_labels)
                rows.append({"arch": arch, "regime": regime, "seed": seed, "method": "temp_scale_clean_fit",
                             "corruption": "clean", "severity": 0, "ece": ece_ts,
                             "nll": nll_ts, "brier": brier_ts, "temperature": T_clean})

                # -- MC dropout --
                sample_x, _ = next(iter(test_loader))
                mc_logits_full = []
                mc_labels_full = []
                for x, y in test_loader:
                    mc_logits_full.append(mc_dropout_logits(model, x.to(device), n_passes=20).cpu())
                    mc_labels_full.append(y)
                mc_logits = torch.cat(mc_logits_full)
                mc_labels = torch.cat(mc_labels_full)
                ece_mc, _ = compute_ece(mc_logits, mc_labels, n_bins=15)
                nll_mc, brier_mc = nll_and_brier(mc_logits, mc_labels)
                rows.append({"arch": arch, "regime": regime, "seed": seed, "method": "mc_dropout",
                             "corruption": "clean", "severity": 0, "ece": ece_mc,
                             "nll": nll_mc, "brier": brier_mc})

                # -- Corrupted: uncalibrated + temp-scale (clean-fit, realistic) + oracle (corrupted-fit) --
                for corruption in CALIB_CORRUPTIONS:
                    for sev in CALIB_SEVERITIES:
                        ds = CIFAR10C(cfg.paths.cifar10c_dir, corruption, sev, transform=test_t,
                                      n_samples=100 if quick else 500, seed=seed)
                        dl = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False)
                        c_logits, c_labels = get_logits_labels(model, dl, device)

                        ece_c, _ = compute_ece(c_logits, c_labels, n_bins=15)
                        nll_c, brier_c = nll_and_brier(c_logits, c_labels)
                        rows.append({"arch": arch, "regime": regime, "seed": seed, "method": "uncalibrated",
                                     "corruption": corruption, "severity": sev, "ece": ece_c,
                                     "nll": nll_c, "brier": brier_c})

                        scaled_c = apply_temperature(c_logits, T_clean)
                        ece_cts, _ = compute_ece(scaled_c, c_labels, n_bins=15)
                        nll_cts, brier_cts = nll_and_brier(scaled_c, c_labels)
                        rows.append({"arch": arch, "regime": regime, "seed": seed, "method": "temp_scale_clean_fit",
                                     "corruption": corruption, "severity": sev, "ece": ece_cts,
                                     "nll": nll_cts, "brier": brier_cts, "temperature": T_clean})

                        T_oracle = temperature_scale(c_logits, c_labels)
                        scaled_oracle = apply_temperature(c_logits, T_oracle)
                        ece_oracle, _ = compute_ece(scaled_oracle, c_labels, n_bins=15)
                        nll_oracle, brier_oracle = nll_and_brier(scaled_oracle, c_labels)
                        rows.append({"arch": arch, "regime": regime, "seed": seed, "method": "temp_scale_oracle_fit",
                                     "corruption": corruption, "severity": sev, "ece": ece_oracle,
                                     "nll": nll_oracle, "brier": brier_oracle, "temperature": T_oracle})

            # -- Deep ensemble across seeds (free) --
            if len(all_seed_logits) >= 2:
                ens_logits = deep_ensemble_logits(all_seed_logits)
                ece_ens, _ = compute_ece(ens_logits, test_labels, n_bins=15)
                nll_ens, brier_ens = nll_and_brier(ens_logits, test_labels)
                rows.append({"arch": arch, "regime": regime, "seed": "ensemble", "method": "deep_ensemble",
                             "corruption": "clean", "severity": 0, "ece": ece_ens,
                             "nll": nll_ens, "brier": brier_ens})

    write_csv(f"{cfg.paths.results_dir}/e7_calibration_remedies.csv", rows)

    # -- Central question: does the ECE gap survive clean-fit temp scaling? --
    verdict_rows = []
    for arch in ARCHS:
        for corruption, sev in [("clean", 0)] + [(c, s) for c in CALIB_CORRUPTIONS for s in CALIB_SEVERITIES]:
            def _mean_ece(regime, method):
                vals = [r["ece"] for r in rows if r["arch"] == arch and r["regime"] == regime
                        and r["method"] == method and r["corruption"] == corruption
                        and r["severity"] == sev and isinstance(r["seed"], int)]
                return sum(vals) / len(vals) if vals else None

            raw_s, raw_p = _mean_ece("scratch", "uncalibrated"), _mean_ece("pretrained", "uncalibrated")
            ts_s, ts_p = _mean_ece("scratch", "temp_scale_clean_fit"), _mean_ece("pretrained", "temp_scale_clean_fit")
            if None not in (raw_s, raw_p, ts_s, ts_p):
                verdict_rows.append({
                    "arch": arch, "corruption": corruption, "severity": sev,
                    "ece_gap_uncalibrated": raw_p - raw_s,
                    "ece_gap_after_temp_scale": ts_p - ts_s,
                    "gap_survives": (ts_p - ts_s) > 0,
                })
    write_csv(f"{cfg.paths.results_dir}/e7_gap_survival_verdict.csv", verdict_rows)
    log.info(f"[E7 verdict] {verdict_rows}")
    return {"rows": rows, "verdict": verdict_rows}
