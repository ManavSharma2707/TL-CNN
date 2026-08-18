"""Generates results/README.md: an index mapping every output file in results/ to
the paper table/figure it supports. Run after any experiment finishes:
    python -c "from src.utils.readme_gen import generate; generate('./results')"
"""
from __future__ import annotations

import glob
import os

# file-stem-prefix -> (paper element, source experiment)
FILE_MAP = {
    "e0_baseline": ("Phase 0 baseline: clean top-1, JPEG q=5 -- reproduction gate inputs", "Phase 0"),
    "e1_tinyimagenet_percorruption": ("Tiny-ImageNet-C per-corruption accuracy (scale study)", "E1"),
    "e1_tinyimagenet_summary": ("Tiny-ImageNet clean/mCE/JPEG summary + overlap caveat", "E1"),
    "e2a_bandpass": ("Band-pass accuracy sweep -- central mechanism figure", "E2a"),
    "e2b_fourier_heatmap": ("Fourier sensitivity heat maps (per model .npz)", "E2b"),
    "e2b_fourier_summary": ("Fourier heat map eps calibration + summary stats", "E2b"),
    "e2c_jpeg_sweep": ("JPEG quality sweep, full 10k test set", "E2c"),
    "e2c_crossover": ("JPEG crossover quality q* + bootstrap CI", "E2c"),
    "e2_decision_point": ("E2 decision point: does pretrained degrade faster under low-pass?", "E2"),
    "e3_shapebias": ("Real shape-bias vs Eq.4 proxy + correlation", "E3"),
    "e4_sota_comparison": ("SOTA baselines: AugMix/PixMix/photometric vs pretraining alone", "E4"),
    "e5_statistics": ("Full statistics battery: paired t, Wilcoxon, Cohen's d, BCa CI, Holm-Bonferroni", "E5"),
    "e5_ood": ("Expanded OOD: near (CIFAR-100) + far (SVHN, DTD), >=2000 images", "E5"),
    "e6_layer_localization": ("Re-init / freeze ladders, JPEG q=5 accuracy vs depth k", "E6a/E6b"),
    "e6_cka_per_layer": ("Per-layer CKA, JPEG-fine-tuned vs original pretrained", "E6c"),
    "e7_calibration_remedies": ("Temperature scaling / deep ensemble / MC dropout, full ECE/NLL/Brier", "E7"),
    "e7_gap_survival_verdict": ("Does the ECE gap survive clean-fit temperature scaling?", "E7"),
    "e8_prevention": ("Photometric-aware pretraining: the 4-source-regime centrepiece table", "E8"),
    "e8_verdict": ("E8 headline verdict numbers", "E8"),
    "e9_realdata": ("ExDark 4-class + real MJPEG codec vs PIL JPEG", "E9"),
    "manifest": ("Completed (exp, arch, regime, seed) tuples -- re-run bookkeeping, not a paper table", "all"),
}


def generate(results_dir: str) -> str:
    lines = [
        "# results/README.md (auto-generated -- do not hand-edit)",
        "",
        "Maps every file in this directory to the paper table/figure it supports.",
        "Regenerate with `python -c \"from src.utils.readme_gen import generate; generate('./results')\"`.",
        "",
        "| File | Supports | Experiment |",
        "|---|---|---|",
    ]
    seen_prefixes = set()
    all_files = sorted(glob.glob(os.path.join(results_dir, "*")))
    for path in all_files:
        base = os.path.basename(path)
        if os.path.isdir(path) or base == "README.md":
            continue
        stem = base.rsplit(".", 1)[0]
        matched = None
        for prefix, (desc, exp) in FILE_MAP.items():
            if stem.startswith(prefix):
                matched = (desc, exp)
                seen_prefixes.add(prefix)
                break
        if matched:
            lines.append(f"| `{base}` | {matched[0]} | {matched[1]} |")
        else:
            lines.append(f"| `{base}` | (undocumented -- add an entry to FILE_MAP in src/utils/readme_gen.py) | ? |")

    out_path = os.path.join(results_dir, "README.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


if __name__ == "__main__":
    import sys
    print(generate(sys.argv[1] if len(sys.argv) > 1 else "./results"))
