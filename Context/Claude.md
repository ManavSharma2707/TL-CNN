# CLAUDE.md — Project Memory

> Read this file first, every session. It is the single source of truth for project
> context, hard invariants, and the ground-truth numbers any refactor must reproduce.
> `ARCHITECTURE.md` describes the codebase. `PROGRESS.md` tracks what is done.

---

## 1. What this project is

A controlled empirical study of **photometric distribution bias and calibration
degradation in ImageNet-pretrained lightweight vision models**.

The paper is being upgraded from conference level (ICVGIP submission) to a
**Q1/Q2 journal submission**. Target: Pattern Recognition Letters (Elsevier, Q2),
with a Q1 reach if the Tier 2 experiments land.

**The core scientific claim:** ImageNet pretraining lowers mean corruption error by
~35% relative, but that aggregate hides two specific failure modes — a large deficit
under heavy JPEG compression, and a brittle low-light advantage that vanishes when
sensor noise co-occurs. Both are *learned*, not architectural, and (we hypothesise)
both are *preventable* at the pretraining stage.

**What is being added:** nine experiments (E1–E9) that scale the finding beyond
CIFAR-10, measure the mechanism directly in the frequency domain, localise it to
specific layers, compare against SOTA robustness methods, and test whether the bias
can be prevented rather than merely repaired.

---

## 2. Hard invariants — never violate these

These are not preferences. Breaking any one of them invalidates the study.

1. **One variable changes.** The original design varies *only* weight initialisation.
   Same code path, data pipeline, augmentation, optimiser, schedule, epoch count,
   batch size, evaluation protocol. Any new experiment must preserve this discipline
   within its own comparison.

2. **ImageNet channel statistics normalise BOTH regimes.** This is deliberate.
   Normalising scratch models differently would make the robustness gap partly a
   preprocessing artefact. Do not "fix" this.

3. **Do not change the existing CIFAR-10 training recipe.** New experiments are
   additive. The original results must stay reproducible and comparable.

4. **Corruption evaluation must be deterministic.** Repeated evaluation of the same
   configuration must give bit-identical results. The original low-light corruption
   resampled Gaussian noise per call (~0.2–0.3 point drift); this is fixed and must
   stay fixed.

5. **Report contradicting results prominently.** The paper already reports a
   loss-landscape sharpness correlation (r = −0.891) that runs *opposite* to the
   flat-minima prediction, and a non-significant MobileViT mCE result. That standard
   of honesty is a load-bearing part of the paper's credibility. Never quietly drop a
   result that undercuts a hypothesis.

6. **Raw per-seed values always go to CSV**, never only aggregates. Re-analysis must
   be possible without re-running.

7. **AugMix op set must exclude JPEG and brightness ops** (E4). Including them makes
   the comparison circular.

---

## 3. Ground-truth numbers — reproduction check

Any refactor must reproduce these before new work begins. Tolerances in brackets.

### Clean top-1 accuracy (mean over seeds 42, 123, 2026)

| Architecture | Scratch | Pretrained | Params |
|---|---|---|---|
| MobileNetV3-Small | 80.87 ± 0.71 | 93.89 ± 0.07 | 1,528,106 |
| ShuffleNetV2 x0.5 | 62.30 ± 0.18 | 89.16 ± 0.05 | 352,042 |
| MobileViT-XXS | 80.25 ± 0.46 | 94.86 ± 0.10 | 954,234 |

*Tolerance: ±0.3 points*

### mCE (15 CIFAR-10-C corruptions × 5 severities)

| Architecture | Scratch | Pretrained | rel-mCE |
|---|---|---|---|
| MobileNetV3-Small | 0.3417 | 0.2259 | 0.640 |
| ShuffleNetV2 x0.5 | 0.4566 | 0.3007 | 0.659 |
| MobileViT-XXS | 0.3739 | 0.2487 | 0.625 |

*Tolerance: ±0.005*

### The headline failure — JPEG quality 5 (768 images in original; now full 10k)

| Architecture | Scratch | Pretrained | Deficit |
|---|---|---|---|
| MobileNetV3 | 69.27 | **46.22** | −23.05 |
| ShuffleNetV2 | 58.33 | **18.36** | −39.97 |
| MobileViT | 64.45 | **34.90** | −29.55 |

*Tolerance: ±1.0 points (original used 768 images; expect drift when moving to 10k)*

### Motion blur (pretraining helps — the contrast case)

| Architecture | Scratch | Pretrained |
|---|---|---|
| MobileNetV3 | 74.87 | 89.19 |
| ShuffleNetV2 | 60.81 | 82.94 |
| MobileViT | 71.88 | 89.19 |

### Low-light grid, MobileNetV3 (brightness × Gaussian noise σ)

- **No noise (σ=0):** pretrained leads by **+48.7** at brightness 0.1, **+36.2** at 0.2,
  **+21.7** at 0.3, **+14.7** at 0.5
- **σ=0.1:** pretrained is **behind** by 1.6–3.3 points at every brightness; both models
  near the 10% chance floor
- **σ=0.2:** pretrained behind by 1.8–4.9 points at four of five brightness levels

**This sign flip is the finding.** It must survive any refactor.

### Recovery via fine-tuning (MobileNetV3, 3 epochs, corruption on half the samples)

| Condition | Pretrained | Scratch |
|---|---|---|
| Low light (b=0.2, σ=0.1) original | 8.46 | 11.85 |
| + CLAHE at inference | 10.03 | 11.46 |
| + Low-light fine-tuning (LR 1e-4) | **64.45** | — |
| + Both | 50.91 | — |
| JPEG q=5 original | 46.22 | 69.27 |
| + JPEG fine-tuning (LR 5e-5) | **78.13** | — |

Note: CLAHE *on top of* fine-tuning is harmful (64.45 → 50.91). Preserve this result.

### ECE (15 bins, severities 2 and 4 averaged, 500 images each)

| Architecture | Regime | Clean | Corrupted mean |
|---|---|---|---|
| MobileNetV3-Small | scratch | 0.0161 | 0.1172 ± 0.1139 |
| | pretrained | 0.0312 | 0.1546 ± 0.1277 |
| ShuffleNetV2 x0.5 | scratch | 0.0147 | 0.0622 ± 0.0215 |
| | pretrained | 0.0195 | 0.1391 ± 0.1011 |
| MobileViT-XXS | scratch | 0.0101 | 0.1404 ± 0.1595 |
| | pretrained | 0.0194 | 0.1691 ± 0.1433 |

Penalty widening factors: **2.5× / 16× / 3.1×**. Pretrained worse in 11 of 12
architecture×category pairs; the exceptions are both fog.

### Confidence on WRONG predictions (MobileNetV3, severity 3)

| Corruption | Pretrained | Scratch |
|---|---|---|
| Gaussian noise | 0.777 | 0.651 |
| Motion blur | 0.775 | 0.595 |
| JPEG | 0.759 | 0.595 |

### Data efficiency (MobileNetV3, 8-epoch budget)

- Pretrained @ 2,250 images (5%): **75.32%**
- Scratch @ 2,250 / 4,500 / 9,000: **10.00%** (chance) — does not learn
- Scratch @ 18,000: 38.96%
- Scratch @ 45,000: 78.54%

### Representation analysis

- **Linear probe (frozen backbone):** ImageNet 74.94 / 72.80 / 73.28 vs random
  24.58 / 18.44 / 23.08. Probe-to-finetune gap: 18.95 / 16.36 / 21.58 (ImageNet)
  vs 56.29 / 43.86 / 57.17 (random).
- **Linear CKA pretrained vs scratch:** 0.076 (52 layers) / 0.096 (56) / 0.096 (35).
  Never converge at any depth.
- **Davies-Bouldin on 2D t-SNE:** 0.849 vs 1.387 / 0.955 vs 4.474 / 0.516 vs 1.567.
  On raw high-dim embeddings the picture is **mixed** — pretraining worsens
  MobileNetV3 (2.361 vs 1.531). Keep reporting the inconsistency.
- **Shape-bias proxy (Eq. 4):** pretrained 0.943 / 0.958 / 0.878 vs scratch
  1.058 / 1.027 / 1.053. Every pretrained model more texture-reliant.
- **Per-severity degradation slope:** pretrained degrades at least as fast
  (0.0549 vs 0.0541 / 0.0595 vs 0.0274 / 0.0585 vs 0.0548). The advantage comes from
  starting higher, not falling slower.

### OOD (near-OOD CIFAR-100, only 50 images — being expanded in E5)

| Architecture | Regime | MSP AUROC | Energy AUROC |
|---|---|---|---|
| MobileNetV3 | scratch | 0.724 | 0.666 |
| | pretrained | 0.804 | 0.796 |
| ShuffleNetV2 | scratch | 0.630 | 0.585 |
| | pretrained | 0.789 | 0.786 |
| MobileViT | scratch | 0.721 | 0.672 |
| | pretrained | 0.887 | 0.886 |

---

## 4. Original training recipe (do not modify)

```
epochs         12
resolution     128 × 128
batch size     256
optimiser      AdamW, weight decay 1e-4
schedule       one-cycle, peak LR 1e-3, warmup fraction 0.30
precision      mixed (AMP)
train aug      resize 128 → RandomResizedCrop scale [0.8, 1.0] → hflip
               → ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
eval           resize 146 → center crop 128
checkpoint     best validation accuracy
normalisation  ImageNet channel statistics (BOTH regimes)
seeds          42, 123, 2026  (expanding to 10 in E5)
hardware       single NVIDIA T4 (original); Kaggle P100/T4 now
data split     CIFAR-10: 45,000 train / 5,000 val / 10,000 test
```

**Parametric corruption defaults:**
- Motion blur: horizontal line kernel, size 9
- Low light: `pixel * brightness + N(0, σ²)`; default brightness 0.2, σ 0.1
  (Table 3 uses brightness 0.3)
- JPEG: encode/decode at quality factor; default q=5
- Applied to **raw test tensors** before normalisation

---

## 5. The nine new experiments

| ID | Name | Tier | Answers | Est. GPU-h |
|---|---|---|---|---|
| E1 | Tiny-ImageNet scale study | 1 | "Only CIFAR-10?" | 10 |
| E2 | Frequency-domain mechanism | 1 | "Mechanism asserted, not measured" | 3 |
| E3 | Real shape-bias measurement | 1 | "Eq. 4 is an unvalidated proxy" | 1 |
| E4 | SOTA baselines (AugMix/PixMix) | 1 | "No SOTA comparison" (PRL reject reason) | 10 |
| E5 | Statistical power repair | 1 | "3 seeds, 768 images, 50 OOD" | 18 |
| E6 | Layer-wise localisation | 2 | "Where does it live?" | 4 |
| E7 | Calibration remedies | 2 | "Descriptive only — can it be fixed?" | 2 |
| E8 | Photometric-aware pretraining | 2 | "Can it be prevented?" ← **Q1 lever** | 6 |
| E9 | Real-data validation (ExDark) | 2 | "All corruptions are synthetic" | 1 |

**Run order:** Phase 0 (refactor) → E2 → E5 → E1 → E4 → E7 → E6 → E8 → E3+E9

**Decision point after E2.** If the low-pass sweep does *not* show pretrained models
degrading faster than scratch, the central mechanism is wrong. Stop and rethink before
spending the remaining ~50 GPU-hours defending it.

---

## 6. Environment constraints

**Kaggle:**
- 9-hour session cap (12 for some accelerators) — **everything must checkpoint/resume**
- ~30 GPU-hours per week quota
- 20 GB output cap in `/kaggle/working/`
- `/kaggle/input/` is **read-only** — never write there
- To pass artifacts between notebooks, save output as a Kaggle Dataset and re-attach

**Attached datasets and mount paths:**
| Dataset | Slug | Mount |
|---|---|---|
| Tiny ImageNet | `akash2sharma/tiny-imagenet` | `/kaggle/input/tiny-imagenet/tiny-imagenet-200/` |
| ExDark | `washingtongold/exdark-dataset` | `/kaggle/input/exdark-dataset/` |
| Low-light enhancement | `zara2099/low-light-image-enhancement-dataset` | `/kaggle/input/low-light-image-enhancement-dataset/` |
| CIFAR-10-C | (existing) | verify at session start |
| Tiny-ImageNet-C | private upload from `github.com/hendrycks/robustness` | verify at session start |

**Always verify mount paths at session start** — Kaggle derives the directory name from
the dataset *title*, not the slug:
```python
import os
for root, dirs, files in os.walk('/kaggle/input'):
    print(root, dirs[:5], files[:5])
    if root.count('/') > 4: dirs.clear()
```

**Known dataset gotcha:** Tiny-ImageNet's `val/` split is a flat image folder plus
`val_annotations.txt`. It must be reorganised into `val/<wnid>/` subfolders (written to
`/kaggle/working/`, since input is read-only) before `ImageFolder` works.

**Libraries:** torch, torchvision, timm, numpy, scipy, sklearn, matplotlib, PIL.
Ask before adding anything else.

---

## 7. Output conventions

- All results → `results/` as CSV with **raw per-seed values**
- Figures → `results/figs/` as vector PDF + 300dpi PNG, matplotlib only (no seaborn),
  colourblind-safe palette, legible at ~3.5in journal column width
- LaTeX booktabs fragments → `results/latex/`
- Logs → `results/logs/{exp}_{timestamp}.log`
- `results/README.md` — auto-generated index mapping each output file to the paper
  table/figure it supports
- Every results file header records: torch/torchvision/cuda versions, GPU model

**CLI entry point:**
```bash
python experiments/run.py --exp e2 --arch mobilenetv3 --regime pretrained --seed 42 --resume
```

---

## 8. Session start checklist

1. Read this file, then `PROGRESS.md` for current state
2. Verify `/kaggle/input` mount paths (see snippet above)
3. Check `results/manifest.json` for completed (exp, arch, regime, seed) tuples
4. Confirm GPU quota remaining before starting a long phase
5. If resuming a training run, confirm the checkpoint loads and RNG state restores

## 9. Session end checklist

1. Update `PROGRESS.md` — status, findings, blockers
2. Commit `/kaggle/working/` outputs if the session produced artifacts
3. Record any numbers that contradict a hypothesis, prominently
4. Note remaining GPU quota and what the next session should start with