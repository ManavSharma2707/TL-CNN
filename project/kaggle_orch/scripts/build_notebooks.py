"""Builds fully self-contained .ipynb files (no external .py dependency) directly into
notebooks/. Run this locally after editing notebook_blocks.py or this file, then push
via orchestrate.py -- kernel_meta.py bundles nothing but the notebook itself now.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notebook_blocks as B  # noqa: E402
import notebook_blocks2 as B2  # noqa: E402
import notebook_blocks3 as B3  # noqa: E402
import notebook_blocks4 as B4  # noqa: E402
import notebook_blocks5 as B5  # noqa: E402
import notebook_blocks6 as B6  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def write_notebook(filename: str, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = NOTEBOOKS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"wrote {path} ({len(cells)} cells)")


CORE_CELLS = [
    (code, B.MOUNT_CHECK),
    (code, B.IMPORTS_AND_CONFIG),
    (code, B.SEEDING),
    (code, B.CORRUPTIONS),
    (code, B.MODELS),
    (code, B.DATA),
    (code, B.CHECKPOINT_AND_TRAINER),
    (code, B.IMPORT_UPSTREAM_CHECKPOINTS),
    (code, B.EVAL),
]


def core_cells() -> list[dict]:
    return [fn(src) for fn, src in CORE_CELLS]


PHASE0_MAIN = '''\
# 3 seeds, matching how Context/CLAUDE.md's ground-truth targets were themselves
# computed (mean over seeds 42, 123, 2026) -- comparing a SINGLE seed against a
# 3-seed mean with a tight tolerance is statistically mismatched (a metric with
# seed-to-seed std of 0.71, like MobileNetV3-scratch clean accuracy in the original
# study, will routinely miss a +/-0.3 band on any one seed by chance). Gating on the
# 3-seed mean here is the correct comparison.
GATE_SEEDS = [42, 123, 2026]
results_rows = []

for arch in ARCHS:
    for regime in REGIMES:
        for seed in GATE_SEEDS:
            run_name = f"base_{arch}_{regime}_{seed}"
            print(f"=== {run_name} ===")
            seed_everything(seed)
            data, train_loader, val_loader, test_loader, raw_test_loader = cifar10_loaders(seed)
            model = build_model(arch, pretrained=(regime == 'pretrained'))
            model, best_val_acc, history = train_model(model, train_loader, val_loader, run_name, resume=True)

            clean = evaluate_clean(model, test_loader)
            jpeg5 = evaluate_under_corruption(model, raw_test_loader, lambda x: jpeg(x, quality=5))

            results_rows.append({
                'arch': arch, 'regime': regime, 'seed': seed,
                'clean_top1': clean['top1_acc'] * 100, 'clean_top5': clean['top5_acc'] * 100,
                'jpeg_q5_acc': jpeg5 * 100, 'best_val_acc': best_val_acc * 100,
            })
            del model
            gc.collect(); torch.cuda.empty_cache()

df = pd.DataFrame(results_rows)
df.to_csv(f'{RESULTS_DIR}/e0_baseline.csv', index=False)
print(df.to_string(index=False))
'''

PHASE0_GATE = '''\
# AUDIT.md's own finding: the original notebook computed its ground-truth numbers with
# TWO DIFFERENT seed methodologies, not one -- clean accuracy is explicitly a 3-seed
# mean (Context/CLAUDE.md's table says so), but the JPEG q=5 numbers came from the
# corruption-eval loop, which calls get_trained_model(arch, regime) with NO seed loop
# (defaults to PRIMARY_SEED=42 only). Gating JPEG against a 3-seed mean is therefore
# comparing against a target that was never itself averaged -- the correct comparison
# uses seed 42 alone for JPEG, matching how that specific ground-truth number was
# actually produced.
TARGETS_3SEED_MEAN = {
    'clean_scratch':      ('mobilenetv3', 'scratch',    'clean_top1', 80.87, 0.3),
    'clean_pretrained':   ('mobilenetv3', 'pretrained', 'clean_top1', 93.89, 0.3),
}
TARGETS_SEED42_ONLY = {
    'jpeg5_scratch':      ('mobilenetv3', 'scratch',    'jpeg_q5_acc', 69.27, 1.0),
    'jpeg5_pretrained':   ('mobilenetv3', 'pretrained', 'jpeg_q5_acc', 46.22, 1.0),
}

gate_rows = []
all_pass = True
for key, (arch, regime, col, target, tol) in TARGETS_3SEED_MEAN.items():
    rows = df[(df.arch == arch) & (df.regime == regime)]
    measured_mean = float(rows[col].mean()) if len(rows) else float('nan')
    measured_std = float(rows[col].std()) if len(rows) > 1 else 0.0
    passed = abs(measured_mean - target) <= tol
    all_pass = all_pass and passed
    gate_rows.append({'metric': key, 'basis': '3seed_mean', 'target': target, 'tolerance': tol,
                       'measured': measured_mean, 'measured_std': measured_std,
                       'n_seeds': len(rows), 'pass': passed})
    print(f"{key}: measured {measured_mean:.2f} +/-{measured_std:.2f} (3-seed mean), "
          f"target {target} +/-{tol}  ->  {'PASS' if passed else 'FAIL'}")

for key, (arch, regime, col, target, tol) in TARGETS_SEED42_ONLY.items():
    rows = df[(df.arch == arch) & (df.regime == regime) & (df.seed == 42)]
    measured = float(rows[col].iloc[0]) if len(rows) else float('nan')
    passed = abs(measured - target) <= tol
    all_pass = all_pass and passed
    gate_rows.append({'metric': key, 'basis': 'seed42_only', 'target': target, 'tolerance': tol,
                       'measured': measured, 'measured_std': None,
                       'n_seeds': 1, 'pass': passed})
    print(f"{key}: measured {measured:.2f} (seed 42 only, matching original methodology), "
          f"target {target} +/-{tol}  ->  {'PASS' if passed else 'FAIL'}")

pd.DataFrame(gate_rows).to_csv(f'{RESULTS_DIR}/phase0_reproduction_gate.csv', index=False)
print()
print('REPRODUCTION GATE:', 'PASS -- safe to proceed to E2/E5/etc.' if all_pass else
      'FAIL -- do NOT trust downstream experiments until this is resolved.')
'''


def build_phase0():
    header = md(
        "# Phase 0 -- Audit, refactor verification, reproduction gate\\n\\n"
        "**Fully self-contained** -- every cell below is standalone; nothing outside "
        "this notebook is required beyond the datasets listed here.\\n\\n"
        "**Datasets to attach:** CIFAR-10 (`ibrahimalobaid/the-cifar-10-dataset`), "
        "CIFAR-10-C (`harshadakhatu/cifar-10-c`), CIFAR-100 (`fedesoriano/cifar100`)\\n\\n"
        "**Runs:** trains all 3 archs x 2 regimes x 3 seeds (42, 123, 2026), evaluates "
        "clean + JPEG q=5 accuracy, gates on the 3-seed MEAN against Context/CLAUDE.md's "
        "ground-truth numbers (which are themselves 3-seed means -- gating a single seed "
        "against them is a statistically mismatched comparison)."
    )
    cells = [header] + core_cells() + [
        md("## Train all 18 (arch x regime x seed) baseline models"),
        code(PHASE0_MAIN),
        md("## Phase 0.5 reproduction gate\\nMust pass before trusting any downstream experiment."),
        code(PHASE0_GATE),
        md("## Save outputs as a Kaggle Dataset\\nCommit this notebook, then this "
           "checkpoint gets auto-published as `{account}/phase0-checkpoints` by "
           "`kaggle_orch/scripts/pull.py` -- every downstream eN notebook that needs "
           "it (E2, E6) attaches it as an input automatically."),
    ]
    write_notebook("kaggle_phase0_audit.ipynb", cells)


def build_e1():
    header = md(
        "# E1 -- Tiny-ImageNet scale study\\n\\n**Fully self-contained.**\\n\\n"
        "**Datasets to attach:** Tiny ImageNet (`akash2sharma/tiny-imagenet`), "
        "Tiny-ImageNet-C (manual upload, collaborator-shared -- see KAGGLE_GUIDE.md).\\n\\n"
        "**Runs:** 3 archs x 2 regimes x 3 seeds, 30 epochs at 128x128, Tiny-ImageNet-C eval "
        "(if attached), JPEG q=5. No checkpoint dependency -- runs standalone."
    )
    cells = [header] + core_cells() + [
        md("## Tiny-ImageNet loader + mCE helper"), code(B2.TINY_IMAGENET_DATA), code(B2.CIFAR10C_DATASET),
        md("## Train + evaluate all (arch, regime, seed) combos"), code(B3.E1_MAIN),
    ]
    write_notebook("kaggle_e1.ipynb", cells)


def build_e2():
    header = md(
        "# E2 -- Frequency-domain mechanism (band-pass, Fourier heatmaps, JPEG crossover)\\n\\n"
        "**Fully self-contained.** **Needs phase0's checkpoint dataset attached** "
        "(`{account}/phase0-checkpoints`) for cheap reuse -- falls back to training "
        "fresh (slower, still correct) if not attached.\\n\\n"
        "**Datasets to attach:** CIFAR-10, CIFAR-10-C, CIFAR-100, `{account}/phase0-checkpoints`."
    )
    cells = [header] + core_cells() + [
        md("## Frequency-domain utilities"), code(B2.FREQUENCY),
        md("## Import phase0 checkpoints if attached"),
        code("import_upstream_checkpoints('phase0-checkpoints')\n"),
        md("## Band-pass sweep, JPEG crossover, Fourier heatmaps, decision point"),
        code(B3.E2_MAIN),
    ]
    write_notebook("kaggle_e2.ipynb", cells)


def build_e3():
    header = md(
        "# E3 -- Real shape-bias measurement (AdaIN cue-conflict) + Eq.4 proxy validation\\n\\n"
        "**Fully self-contained.** No painting corpus attached by default -- AdaIN "
        "trains its style-transfer decoder using CIFAR-10 itself as the style source "
        "(a documented fallback, not canonical AdaIN); if `train_decoder_briefly` "
        "fails for any reason, only the Eq.4 proxy is reported.\\n\\n"
        "**Datasets to attach:** CIFAR-10, CIFAR-10-C."
    )
    cells = [header] + core_cells() + [
        md("## AdaIN style transfer + shape-bias scoring"), code(B3.STYLIZE),
        md("## Eq.4 proxy for all 6 models + real cue-conflict measurement + correlation"),
        code(B3.E3_MAIN),
    ]
    write_notebook("kaggle_e3.ipynb", cells)


def build_e4():
    header = md(
        "# E4 -- SOTA baselines (AugMix / PixMix / photometric_aug)\\n\\n"
        "**Fully self-contained.** AugMix op set deliberately EXCLUDES brightness/"
        "color/contrast/sharpness/JPEG-like ops (would make the eval-time comparison "
        "circular). PixMix falls back to a documented DeepAugment-lite scheme (mixes "
        "with an AugMix view of the same image) since no fractal/feature-viz mixing "
        "set is attached.\\n\\n"
        "**Datasets to attach:** CIFAR-10, CIFAR-10-C. No checkpoint dependency."
    )
    cells = [header] + core_cells() + [
        md("## AugMix / PixMix / photometric_aug"), code(B2.AUGMENT),
        md("## Calibration (ECE) + mCE helper"), code(B2.CALIBRATION), code(B2.CIFAR10C_DATASET),
        md("## Train MobileNetV3 + ShuffleNetV2, 3 seeds, 4 augmentation conditions"),
        code(B3.E4_MAIN),
    ]
    write_notebook("kaggle_e4.ipynb", cells)


def build_e5():
    header = md(
        "# E5 -- Statistical power repair (10 seeds, full corruption set, expanded OOD)\\n\\n"
        "**Fully self-contained. This is the most expensive notebook (~18-20 GPU-h) "
        "-- expect it to span multiple 9-hour Kaggle sessions.** Every training call "
        "checkpoints per-epoch and auto-resumes -- just re-run the push after a "
        "session restart, `--resume` (the default) picks up where it left off.\\n\\n"
        "**Datasets to attach:** CIFAR-10, CIFAR-10-C, CIFAR-100, "
        "`{owner}/svhn-dataset`, `{owner}/dtd-dataset` (collaborator-shared)."
    )
    cells = [header] + core_cells() + [
        md("## Stats battery + OOD scoring + SVHN/DTD/CIFAR-100 loaders + mCE helper"),
        code(B2.STATS), code(B2.OOD), code(B2.SVHN_DTD_DATA), code(B2.CIFAR10C_DATASET),
        md("## 10-seed sweep: clean, mCE over all 15 corruptions (full 10k), stats battery, OOD"),
        code(B4.E5_MAIN),
    ]
    write_notebook("kaggle_e5.ipynb", cells)


def build_e6():
    header = md(
        "# E6 -- Layer-wise localisation (re-init/freeze ladders, per-layer CKA)\\n\\n"
        "**Fully self-contained. MobileNetV3 only, seed 42 only** (stated limitation). "
        "**Needs phase0's checkpoint dataset attached** for cheap reuse (falls back to "
        "training fresh otherwise).\\n\\n"
        "**Datasets to attach:** CIFAR-10, `{account}/phase0-checkpoints`."
    )
    cells = [header] + core_cells() + [
        md("## Surgery utilities (re-init/freeze stages) + linear CKA"), code(B2.SURGERY),
        md("## Import phase0 checkpoint if attached"),
        code("import_upstream_checkpoints('phase0-checkpoints')\n"),
        md("## E6a re-init ladder, E6b freeze ladder, E6c JPEG-fine-tune CKA"),
        code(B4.E6_MAIN),
    ]
    write_notebook("kaggle_e6.ipynb", cells)


def build_e7():
    header = md(
        "# E7 -- Calibration remedies (temperature scaling, deep ensemble, MC dropout)\\n\\n"
        "**Fully self-contained. Needs E5's checkpoint dataset attached** "
        "(`{account}/e5-checkpoints`) for the deep-ensemble-across-seeds step to be "
        "meaningful; falls back to its own 3-seed sweep otherwise.\\n\\n"
        "**Datasets to attach:** CIFAR-10, CIFAR-10-C, `{account}/e5-checkpoints`."
    )
    cells = [header] + core_cells() + [
        md("## Calibration utilities (ECE, temperature scaling, MC dropout, deep ensemble)"),
        code(B2.CALIBRATION),
        md("## Import E5 checkpoints if attached"),
        code("import_upstream_checkpoints('e5-checkpoints')\n"),
        md("## Temp scaling (clean-fit realistic + oracle corrupted-fit), MC dropout, deep ensemble"),
        code(B4.E7_MAIN),
    ]
    write_notebook("kaggle_e7.ipynb", cells)


def build_e8():
    header = md(
        "# E8 -- Photometric-aware pretraining (the Q1 lever)\\n\\n"
        "**Fully self-contained.** Pretrains MobileNetV3 from random init on "
        "Tiny-ImageNet-200 under standard vs. standard+photometric_aug, transfers "
        "both to CIFAR-10, evaluates against random-init and ImageNet-standard "
        "controls -- 4 source conditions total, the essential comparison for this "
        "experiment.\\n\\n"
        "**Datasets to attach:** Tiny ImageNet, CIFAR-10, CIFAR-10-C. No checkpoint dependency."
    )
    cells = [header] + core_cells() + [
        md("## Tiny-ImageNet loader + photometric_aug + calibration + linear probe (via surgery block) + mCE helper"),
        code(B2.TINY_IMAGENET_DATA), code(B2.AUGMENT), code(B2.CALIBRATION), code(B2.SURGERY), code(B2.CIFAR10C_DATASET),
        md("## Pretrain 2 backbones on Tiny-ImageNet, transfer to CIFAR-10, evaluate 4 source conditions"),
        code(B5.E8_MAIN),
    ]
    write_notebook("kaggle_e8.ipynb", cells)


def build_e9():
    header = md(
        "# E9 -- Real-data validation (ExDark, real MJPEG codec)\\n\\n"
        "**Fully self-contained.** ExDark restricted to the 4 classes mapping onto "
        "CIFAR-10 (Boat->ship, Car->automobile, Cat->cat, Dog->dog), evaluated as "
        "masked 4-way classification. Also compares PIL JPEG q=5 vs. a real ffmpeg "
        "MJPEG encode/decode pass (falls back to PIL JPEG, logged, if ffmpeg isn't on "
        "PATH).\\n\\n"
        "**Datasets to attach:** ExDark (`washingtongold/exdark-dataset`), CIFAR-10. "
        "No checkpoint dependency."
    )
    cells = [header] + core_cells() + [
        md("## ExDark loader"), code(B2.EXDARK_DATA),
        md("## 4-class masked eval + real MJPEG vs PIL JPEG comparison"),
        code(B5.E9_MAIN),
    ]
    write_notebook("kaggle_e9.ipynb", cells)


def build_e10():
    header = md(
        "# E10 -- Recovery pass (reliability diagrams, confidence-on-wrong, CKA "
        "multi-arch, Davies-Bouldin/t-SNE, linear probe multi-arch, FGSM/PGD-20, "
        "severity sweep, low-light x noise grid)\\n\\n"
        "**Fully self-contained. CPU-only push (`accelerator=none`) -- the account's "
        "GPU quota was exhausted, so every sample count in this notebook is reduced "
        "for CPU feasibility and recorded explicitly in each output CSV's `n_*` "
        "column (not hidden). Needs phase0's checkpoint dataset attached** "
        "(`{account}/phase0-checkpoints`) -- reuses the already-trained scratch/"
        "pretrained checkpoints for all 3 architectures, no retraining happens here.\\n\\n"
        "**Datasets to attach:** CIFAR-10, CIFAR-10-C, `{account}/phase0-checkpoints`."
    )
    cells = [header] + core_cells() + [
        md("## Surgery utilities (linear CKA, get_layer_reps, linear_probe) -- reused from E6"),
        code(B2.SURGERY),
        md("## Calibration utilities (get_logits_labels, compute_ece, temp scaling) -- reused from E7"),
        code(B2.CALIBRATION),
        md("## Import phase0 checkpoints + this notebook's own prior partial progress if any"),
        code("import_upstream_checkpoints('phase0-checkpoints')\n"
             "import_upstream_checkpoints('e10-checkpoints')\n"),
        md("## Representation extras: Davies-Bouldin/t-SNE, per-arch CKA, frozen linear probe"),
        code(B6.REPRESENTATION_EXTRA),
        md("## FGSM / PGD-20 (ported from src/eval/adversarial.py, never previously run to a CSV)"),
        code(B6.ADVERSARIAL_EXTRA),
        md("## Reliability-diagram bins + confidence-on-wrong-answers"),
        code(B6.CALIB_EXTRA),
        md("## Run all 7 recovery blocks (CIFAR10C dataset class already in core DATA block)"),
        code(B6.E10_MAIN),
    ]
    write_notebook("kaggle_e10.ipynb", cells)


if __name__ == "__main__":
    build_phase0()
    build_e1()
    build_e2()
    build_e3()
    build_e4()
    build_e5()
    build_e6()
    build_e7()
    build_e8()
    build_e9()
    build_e10()
