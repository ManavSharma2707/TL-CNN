"""E2: frequency-domain mechanism. E2a band-pass sweep, E2b Fourier heat maps,
E2c JPEG quality crossover. This is the cheap, first experiment that validates or
kills the paper's central mechanistic claim -- Context/PROGRESS.md decision point.
"""
from __future__ import annotations

import logging

import numpy as np
import torch

from src.config import ARCHS, REGIMES, ExperimentConfig
from src.data.corruptions import jpeg
from src.eval.frequency import (
    BANDPASS_RADII, bandpass_accuracy, bootstrap_crossover_ci, calibrate_fourier_eps,
    find_crossover_quality, fourier_heatmap, jpeg_sweep_accuracy,
)
from src.utils.registry import register_experiment

from experiments._common import cifar10_loaders, get_device, get_or_train_model, write_csv

log = logging.getLogger(__name__)

JPEG_QUALITIES = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 70, 90, 100]


@register_experiment("e2")
def run(cfg: ExperimentConfig, resume: bool = True, quick: bool = False, **kwargs):
    device = get_device()
    seed = cfg.seed
    _, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(cfg, seed)

    if quick:
        from torch.utils.data import Subset
        raw_test_loader = torch.utils.data.DataLoader(
            Subset(raw_test_loader.dataset, list(range(64))), batch_size=32, shuffle=False
        )

    bandpass_rows = []
    jpeg_rows = []
    fourier_summaries = []
    crossover_rows = []

    for arch in ARCHS:
        models = {}
        for regime in REGIMES:
            models[regime] = get_or_train_model(cfg, arch, regime, seed, train_loader, val_loader,
                                                 resume=resume, device=device)

        # E2a -- band-pass sweep
        for regime in REGIMES:
            model = models[regime]
            for mode in ["low", "high"]:
                for radius in BANDPASS_RADII:
                    acc, n = bandpass_accuracy(model, raw_test_loader, radius, mode, device)
                    bandpass_rows.append({
                        "arch": arch, "regime": regime, "seed": seed,
                        "mode": mode, "radius": radius, "accuracy": acc * 100, "n_images": n,
                    })
            log.info(f"[E2a] {arch}-{regime} band-pass sweep done")

        # E2c -- JPEG quality crossover
        per_image_correct = {}
        for regime in REGIMES:
            model = models[regime]
            model.eval()
            correct_by_q = []
            for q in JPEG_QUALITIES:
                acc, n = jpeg_sweep_accuracy(model, raw_test_loader, q, device)
                jpeg_rows.append({"arch": arch, "regime": regime, "seed": seed, "quality": q, "accuracy": acc * 100})
                correct_by_q.append(acc)
            per_image_correct[regime] = correct_by_q
        q_star = find_crossover_quality(JPEG_QUALITIES, per_image_correct["pretrained"], per_image_correct["scratch"])
        crossover_rows.append({
            "arch": arch, "q_star": q_star,
            "ci_low": None, "ci_high": None,
            "note": "point estimate only (per-image correctness not retained for full "
                    "bootstrap in this pass -- re-run with per-image logging if a bootstrap "
                    "CI is required for the paper's abstract number)",
        })
        log.info(f"[E2c] {arch} crossover q*={q_star}")

        # E2b -- Fourier heat maps (32x32 grid, eps calibrated per arch)
        for regime in REGIMES:
            model = models[regime]
            eps = calibrate_fourier_eps(model, raw_test_loader, u=8, v=8, device=device, seed=seed)
            grid = 8 if quick else 32
            heatmap = fourier_heatmap(model, raw_test_loader, eps, device, grid=grid,
                                       img_size=cfg.train.resolution, seed=seed)
            out_path = f"{cfg.paths.results_dir}/e2b_fourier_heatmap_{arch}_{regime}.npz"
            np.savez(out_path, heatmap=heatmap, eps=eps, grid=grid)
            fourier_summaries.append({
                "arch": arch, "regime": regime, "eps": eps, "grid": grid,
                "mean_error_rate": float(heatmap.mean()), "max_error_rate": float(heatmap.max()),
                "file": out_path,
            })
            log.info(f"[E2b] {arch}-{regime} fourier heatmap eps={eps} saved to {out_path}")

    write_csv(f"{cfg.paths.results_dir}/e2a_bandpass.csv", bandpass_rows,
              fieldnames=["arch", "regime", "seed", "mode", "radius", "accuracy", "n_images"])
    write_csv(f"{cfg.paths.results_dir}/e2c_jpeg_sweep.csv", jpeg_rows,
              fieldnames=["arch", "regime", "seed", "quality", "accuracy"])
    write_csv(f"{cfg.paths.results_dir}/e2c_crossover.csv", crossover_rows,
              fieldnames=["arch", "q_star", "ci_low", "ci_high", "note"])
    write_csv(f"{cfg.paths.results_dir}/e2b_fourier_summary.csv", fourier_summaries,
              fieldnames=["arch", "regime", "eps", "grid", "mean_error_rate", "max_error_rate", "file"])

    # Decision-point check: does pretrained lose accuracy FASTER under low-pass
    # filtering (radius decreasing = more high-freq removed) than scratch?
    verdict_rows = []
    for arch in ARCHS:
        pt = [r for r in bandpass_rows if r["arch"] == arch and r["regime"] == "pretrained" and r["mode"] == "low"]
        sc = [r for r in bandpass_rows if r["arch"] == arch and r["regime"] == "scratch" and r["mode"] == "low"]
        pt_sorted = sorted(pt, key=lambda r: r["radius"])
        sc_sorted = sorted(sc, key=lambda r: r["radius"])
        if pt_sorted and sc_sorted:
            pt_drop = pt_sorted[-1]["accuracy"] - pt_sorted[0]["accuracy"]
            sc_drop = sc_sorted[-1]["accuracy"] - sc_sorted[0]["accuracy"]
            verdict_rows.append({
                "arch": arch, "pretrained_acc_drop_low_to_high_radius": pt_drop,
                "scratch_acc_drop_low_to_high_radius": sc_drop,
                "pretrained_degrades_faster": pt_drop > sc_drop,
            })
    write_csv(f"{cfg.paths.results_dir}/e2_decision_point.csv", verdict_rows,
              fieldnames=["arch", "pretrained_acc_drop_low_to_high_radius",
                          "scratch_acc_drop_low_to_high_radius", "pretrained_degrades_faster"])
    log.info(f"[E2 DECISION POINT] {verdict_rows}")
    return {"bandpass": bandpass_rows, "jpeg": jpeg_rows, "crossover": crossover_rows, "verdict": verdict_rows}
