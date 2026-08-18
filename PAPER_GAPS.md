# PAPER_GAPS.md

Every statement that was wanted in the paper but could not be supported from the
permitted sources, together with what was done instead.

**Permitted sources:** `project/` (results CSVs, configs, source definitions),
`paper/figures/`, and the literature file plus the actual papers read on the web.

**Deliberately excluded:** `paper/paper.docx`, `paper/paper.pdf`, `paper/paper.tex`,
`paper/refs.bib`, `paper/figs/*.jpg` (older conference draft), `RESEARCH_EXPLAINED.md`
(explainer document), and `Context/*.md` (sits outside `project/`, and its numbers are
the earlier conference-round measurements taken at smaller sample sizes).

---

## 1. Findings omitted entirely (no support in `project/`)

### 1.1 The fine-tuning repair table
**Wanted:** a table reporting low-light accuracy under Original / +CLAHE / +fine-tuning /
+both, and JPEG accuracy under Original / +fine-tuning, with the result that CLAHE
stacked on top of fine-tuning is harmful.

**Why omitted:** no CLAHE data exists anywhere in `project/`. A case-insensitive search
across all 29 result CSVs, all configs and all source files returns zero matches for
"clahe". No low-light or JPEG fine-tuning condition exists as a distinct measured
condition either.

**What was written instead:** Section 4.3 establishes the same contribution (that the
failure is learned and correctable) from three measurements that *are* in `project/`:
the layer re-initialisation ladder (`e6_layer_localization.csv`), the photometric
augmentation condition (`e4_sota_comparison.csv`), and prevention at source
(`e8_prevention.csv`). Figures 9 and 10 of the original figure plan were skipped for the
same reason and are recorded in `paper/figures/MANIFEST.md`.

### 1.2 The loss-landscape sharpness result
**Wanted:** a scatter plot of sharpness against mCE across the six architecture and
regime combinations, with the correlation r = -0.891 reported as a surprise that runs
opposite to the flat-minima prediction, and a corresponding limitation noting that the
measurement is direction- and batch-dependent.

**Why omitted:** no sharpness measurement exists in `project/`. There is no sharpness
column in any CSV and no sharpness, Hessian, curvature or SAM-style code anywhere in
`project/src/` or `project/experiments/`, not even an unused function. Producing this
figure would have required inventing both the metric and its values.

**What was written instead:** nothing. The claim is absent from the paper. Section 2.6
still cites the sharpness-aware minimisation literature as background, but makes no
claim about sharpness in our own models. Figure 19 of the original plan was skipped.

### 1.3 The full data-efficiency curve
**Wanted:** accuracy against number of training images on a logarithmic axis, with
pretrained at 75.32% on 2,250 images, and scratch at chance for 2,250 / 4,500 / 9,000
images, 38.96% at 18,000 and 78.54% at 45,000.

**Why omitted:** `project/results/` contains only a single point on this curve. Both
`e8_prevention.csv` and `e8_verdict.csv` record `data_eff_2250` only; there is no sweep
across training-set sizes.

**What was written instead:** the single supported point is used in Sections 4.5, 5.5 and
5.7, reported as 77.92% for the pretrained model against 10.14% for the randomly
initialised one at 2,250 images. The multi-point curve (Figure 14 of the original plan)
was skipped.

### 1.4 Motion-blur raw accuracy
**Wanted:** motion-blur accuracy per architecture and regime, as the contrast case where
pretraining clearly helps.

**Why omitted:** `project/results/` records motion blur only as a severity-averaged
normalised corruption error (`ce_motion_blur` in `e5_raw_per_seed.csv`), not as a raw
accuracy, and only for two of the three architectures.

**What was written instead:** Section 4.2 reports the contrast case as a corruption
error, explicitly stating that it is reported in that form because that is how the
benchmark records it. The three-panel figure combining motion blur, low light and JPEG
was reduced to the JPEG panel for the same reason.

---

## 2. Conflicts found between sources

In each case the results CSV was treated as authoritative, per the rule that results
files override prose descriptions.

| Quantity | Value in `Context/*.md` (excluded) | Value in `project/results/` (used) | Reason for the difference |
|---|---|---|---|
| JPEG q=5 deficit | -23.05 / -39.97 / -29.55 | **-17.85 / -37.51 / -31.32** | Earlier figure measured on 768 images; the CSV covers the full 10,000-image test set across three seeds |
| Linear probe accuracy | 74.94 / 72.80 / 73.28 vs random 24.58 / 18.44 / 23.08 | **93.90 / 89.64 / 94.74 vs 15.56 / 19.12 / 23.12** | Different probing protocol; the CSV probes a backbone already fine-tuned on the target task |
| CKA, scratch vs pretrained | 0.076 / 0.096 / 0.096 | **0.493 / 0.362 / 0.479** (per-layer mean) | Different aggregation; the CSV reports the mean over all convolutional layers |
| Davies-Bouldin, 2D projection | 0.849 vs 1.387 / 0.955 vs 4.474 / 0.516 vs 1.567 | **0.676 vs 1.350 / 0.833 vs 6.200 / 0.396 vs 1.745** | Recomputed on a 500-image probe set with a fresh projection |
| Low-light grid points | brightness 0.1 / 0.2 / 0.3 / 0.5 | **brightness 0.08 / 0.15 / 0.25 / 0.40 / 0.60 / 1.00** | The measured grid uses different sampling points, so the specific quoted gains are not reproducible from it; the qualitative sign reversal is, and is what the paper reports |

**Definitional conflict, resolved in favour of the code.** Relative mCE was initially
plotted as the ratio of the two aggregate mCE values. The project defines it in
`src/eval/corruption.py` as the mean over corruptions of the per-corruption ratio, which
is a different quantity. The figure was regenerated to match the code's definition, and
Section 3.5.1 states the distinction explicitly. For MobileNetV3-Small the two differ by
0.023 (0.620 against 0.644).

---

## 3. Corrections made to the literature review

- **Inline citation numbers in the literature file do not match its own reference list.**
  For example the text attributes Tent to reference 7, which is Lee et al. on surgical
  fine-tuning, and attributes feature distortion to reference 4, which is Guo et al. on
  calibration. All attributions in the paper were rebuilt from the actual papers rather
  than carried over.
- **Texture bias was attributed to the wrong Geirhos paper.** The literature file cites
  Geirhos et al. 2021, "Partial success in closing the gap between human and machine
  vision", for the texture-bias finding. That paper concerns human-machine consistency.
  The texture-bias result is Geirhos et al. 2019, "ImageNet-trained CNNs are biased
  towards texture". Both are cited in the paper, each for its actual contribution.
- **Reference count reduced from the literature file's 50 plus additions to 57 total.**
  Twelve papers cited only in passing were dropped to stay within the 50 to 60 range, and
  eleven dataset, architecture and method papers actually used by the study were added
  (CIFAR-10, SVHN, DTD, Tiny-ImageNet, ExDark, ImageNet, AugMix, the energy score, the
  maximum softmax probability baseline, AdamW, the one-cycle schedule, the JPEG standard,
  the Davies-Bouldin index and t-SNE).

---

## 4. Measurements reported as unmeasured rather than estimated

- **MobileViT-XXS mCE and relative mCE.** The expanded statistical protocol covers
  MobileNetV3-Small and ShuffleNetV2 only. Table 4 records "not measured" for MobileViT
  rather than substituting a value from a different experiment.
- **MobileViT-XXS out-of-distribution detection.** Same reason; Table 5 records "not
  measured".
- **Crossover confidence intervals.** `e2c_crossover.csv` has empty `ci_low` and
  `ci_high` columns, so Figure 11 draws the crossover points without error bars and the
  caption says so.
- **Tiny-ImageNet scale study is single-seed** and covers two architectures, so no
  standard deviations are given in Table 16.

---

## 5. Items present in the results folder but not plotted

- `phase0_reproduction_gate.csv` is a pass/fail quality gate rather than a result. It
  appears as Table 1 in the methodology to evidence pipeline correctness, not as a
  finding.
- `e2b_fourier_summary.csv` references `.npz` heatmap arrays that are not present on
  disk; only the scalar summary values it contains are used, in Section 4.2.
