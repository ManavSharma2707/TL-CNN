# EXPERIMENTS.md — full specification of every revision experiment

Notation: arch ∈ {mnv3, shuf, mvit}; regime ∈ {scr, pre}; `core10` = seeds
{42,123,2026,0,1,2,3,4,5,6}; `ext5` = {42,123,2026,0,1}; `sec3` = {42,123,2026}.
"Base recipe" = the frozen recipe in CLAUDE.md §2. "Bank" = logit bank (D-003).
Condition IDs are defined in `CONDITIONS.md`. Output columns are in `RESULTS_SCHEMA.md`.

Each block lists: **Why** (reviewer comment / v1 defect) · **Design** · **Runs** ·
**Evaluation** · **Notebook(s)** · **Outputs** · **Acceptance checks** ·
**Analysis** · **Interpretation rules** (pre-registered: how each outcome will be read,
written BEFORE seeing data — do not edit after results arrive except to add notes).

Master table:

| Block | Topic | Reviewer | Notebook(s) | New trainings | Analysis |
|---|---|---|---|---|---|
| X1 | Core grid, 10 seeds, 3 archs | R1.1, R2.1, R2.2 | R02a/b/c, R03a/b/c | 42 | A01 |
| X2 | Unified statistics battery | R1.1, R2.1, R2.10 | — (offline) | 0 | A01 |
| X3 | MobileViT OOD (+ full OOD for all) | R2.6 | R03c | 0 | A01 |
| X4 | JPEG crossover q* with CIs, sensitivity | R2.3, R1.2 | R01a, R03 | 0 | A02 |
| X5 | Real-codec × bitrate study | R1.3 | R01a, R03 | 0 | A02 |
| X6 | Generalisation: class-disjoint, high-res, Tiny-IN | R1.2, R2.4 | R01b, R04, R05, R06 | ~110 | A04 |
| X7 | Accuracy-matched / effective-robustness control | R2 (learned vs arch.) | R02 (trajectories), R07 | 8 | A03 |
| X8 | Causal layer localisation | R1.5, R2 | R08a/b/c | ~110 | A05 |
| X9 | Frequency mechanism vs texture | R1.4, R2.5 | R03 (lp/hp), R09b, R12a/b | (in X10) | A05 |
| X10 | Augmentation comparability | R1.6 | R01a (fractals), R09a/b | 84 | A04 |
| X11 | Calibration remedies, like-for-like | B4, R2.10 | R03 (+MC-dropout) | 0 | A03 |
| X12 | Low-light × noise at scale, real data | B9 | R01b, R03 | 0 | A02 |
| X13 | Linear probe + step-matched data efficiency | B1, B10 | R10 | ~72 | A04 |
| X14 | Prevention at source, matched pipelines | B5 | R11 | ~35 | A04 |
| X15 | Reproducibility & determinism | R2.8, R2.9 | R00, S15 | 2 | S15 |
| X16 | Representation re-measurement (CKA, DB, slopes) | B16 | R12b, bank | 0 | A05 |

---

## X1 — Core grid at 10 seeds, all three architectures

**Why.** R1.1, R2.1 (≥5, preferably 5–10 seeds; per-seed results + CIs; same protocol for
all archs), R2.2 (MobileViT mCE/statistics missing), B11, B14, B16.

**Design.** 3 archs × 2 regimes × `core10`. Seeds 42/123/2026 = v1 phase0 checkpoints
(imported, not retrained, verified in R00). New: seeds {0,…,6} = 7 × 6 = **42 runs**,
base recipe, 12 epochs.

**Extra logging (for X7).** After every epoch, log to `trajectory.csv`: train loss, val
acc, test clean acc (10k), test JPEG-q5@128 acc (10k, from cache). Logging only — never
used for selection. Also save the epoch-end weights for epochs {1,2,3,4,6,8,12}
(`ckpt_epoch{e}.pt`, fp16 state dict) for X7/X16 (small models; ≈ 7×4 MB × 42).

**Evaluation (R03).** All 60 models through the bank:
- `core` profile for all 60 models.
- `extended` profile for the `ext5` models (30 models).
- `mcdrop` profile for mnv3 models only (X11).

**Notebooks.** R02a (mnv3 ×14 runs), R02b (shuf ×14), R02c (mvit ×14). R03a/b/c = bank
for each arch (all 20 models of that arch resident at once, D-005).

**Outputs.** `models.csv`, `trajectory.csv`, checkpoints `c10__{arch}__{regime}__s{seed}__base.pt`,
bank `bank/{arch}/{cond_id}.npz`, `bank_index.csv`.

**Acceptance checks.**
1. All 42 `done.json` present; best-val acc within 3 SD of the phase0 mean for that
   arch×regime (flag, don't drop, outliers — record in MEMORY).
2. Bank has every (model, condition) cell declared by the profiles (validate.py).
3. Seeds 42/123/2026 clean and JPEG-q5@128 from the bank equal `e0_baseline.csv` to
   ≤ 0.01 points.
4. Labels in each bank file match the canonical label vector for that condition.

**Analysis (A01).** Clean top-1/top-5; mCE (full 10k ×75 cells; CE_c = 1 − mean_s acc);
relative mCE (mean of per-corruption ratios, v1 definition) **and** ratio of means;
per-corruption CE; OOD; per-seed tables; X2 statistics.

**Interpretation rules.**
- "Pretraining lowers mCE for arch A" is claimed only if the paired-t Holm-adjusted
  p < 0.05 AND the 95 % hierarchical-bootstrap CI of Δ excludes 0.
- MobileViT is described in the same terms as the others only if it satisfies the same
  rule; otherwise text says "direction consistent, not significant" with numbers.
- A per-corruption reversal (pretrained worse) is called "significant" only after Holm
  across the 15 corruptions of that arch.

---

## X2 — Unified statistics battery (offline, every comparison)

**Why.** R1.1, R2.1 (consistent protocol), R2.10 (consistent reporting), B14.

**Procedure (implemented once in `revcore/stats.py`, used by every analysis).**
For each comparison (paired by seed, Δ = pre − scr per seed):
1. n, mean Δ, SD Δ, per-seed values.
2. Paired t-test (two-sided); Wilcoxon signed-rank exact (two-sided; with n=10 min
   p = 0.00195; with n=3 the test is reported as "not informative").
3. Cohen's d_z = mean/SD with 95 % CI from the noncentral t distribution (invert
   `scipy.stats.nct`); also Hedges-corrected g_z. When SD Δ < 1e-9 report d_z = "∞
   (zero variance)" and do not plot.
4. BCa bootstrap 95 % CI of mean Δ (10,000 resamples over seeds).
5. **Hierarchical (two-way) bootstrap** 95 % CI: resample seeds with replacement and,
   independently, test-image indices with replacement (same image indices for both
   regimes and all seeds in a resample); recompute the statistic from the bank;
   B = 2,000 (10,000 for headline numbers in A01/A02). This captures both training and
   test-sample variability.
6. Multiplicity: Holm–Bonferroni within families. Families: (a) 15 per-corruption CE
   comparisons per arch; (b) 75 corruption×severity cells per arch (reported
   secondarily); (c) the headline family {clean, mCE, JPEG-q5, OOD-avg AUROC, ECE-corr}
   per arch; (d) for X12, the 30 low-light cells per arch.
7. Equivalence (TOST, margin ±1.0 accuracy point or ±0.01 CE) for any claim of "no
   difference" (e.g. pixelate).
8. Image-level McNemar test per seed for single-condition headline contrasts (JPEG q5,
   selected low-light cells), combined across seeds by Fisher's method (reported as
   supporting evidence).
9. Optional (if time): linear mixed model `acc ~ regime * corruption + (1|seed)`
   (statsmodels MixedLM) per arch; report regime main effect and interaction.
10. Power note: minimum detectable d_z at α=0.05, power 0.8 for the achieved n.

**Output.** Every analysis writes `stats_<topic>.csv` with the columns in
RESULTS_SCHEMA §stats. One table template is used everywhere (R2.10).

---

## X3 — OOD detection for all architectures (MobileViT included)

**Why.** R2.6 (MobileViT "not measured"), B16.

**Design.** Bank conditions `ood_c100` (CIFAR-100 test, 10,000), `ood_svhn` (SVHN test,
26,032), `ood_dtd` (DTD all images, 5,640), all resized with the eval transform. ID =
`clean_test` (10,000). All 60 core models.

**Metrics.** Scores: MSP, energy (T=1), plus max-logit (cheap extra). AUROC (ID
positive), AUPR-In, AUPR-Out, FPR@95TPR with threshold set at the 95th percentile of the
ID score of **that model** (global, not per call — fixes v1 caveat). Near (C100) vs far
(SVHN, DTD) averages.

**Acceptance.** Score arrays shape-check; AUROC of a model vs itself = 0.5 sanity test.

**Interpretation.** Claim "pretraining improves OOD detection for arch A" only if
Holm-adjusted paired p < 0.05 for the 3-source average AUROC (MSP and energy reported).

---

## X4 — JPEG crossover q* with uncertainty and sensitivity

**Why.** R2.3 (how computed, grid, interpolation, CIs, not universal), R1.2/B18
(resolution realism), B13.

**Design.** Conditions (CONDITIONS.md §2):
- `jpeg128_pil420_q{Q}`, Q ∈ {1..30} ∪ {35,40,…,100} (44 levels) — v1-continuous
  (compress the 128 px eval image). `core` profile → all 60 models.
- `jpeg32_pil420_q{Q}` same 44 levels — compress at native 32×32, then eval transform.
  `extended` profile.
- `jpeg128_pil444_q{Q}` and `jpeg128_cv2_q{Q}`, Q ∈ {1,2,3,5,8,10,15,20,30,50,90}.
  `extended` profile.
- Each condition carries mean bytes, mean bpp (bits / (H·W) at the encoded resolution),
  mean PSNR (vs the uint8 source at the encoded resolution), mean SSIM (optional).

**Crossover estimator (pre-registered).**
1. For each seed s, d_s(Q) = acc_pre,s(Q) − acc_scr,s(Q) on the 44-level grid.
2. q*_s = the smallest Q at which d_s changes sign from negative to positive, located by
   linear interpolation between the two bracketing grid points; if multiple sign
   changes exist, report the first and flag `multi_cross=True`; if no change, report
   censored (`<1` or `>100`).
3. Point estimate: q* of the seed-mean curve d̄(Q) (same interpolation) AND median of
   q*_s. CI: hierarchical bootstrap (X2.5) re-estimating q* from d̄(Q) per resample,
   10,000 resamples, percentile 95 % CI.
4. Repeat on the bpp axis (q*_bpp) and the PSNR axis (q*_psnr) using per-condition mean
   bpp/PSNR, for the 128 and 32 variants and for 4:4:4 / cv2.
5. Also report the deficit at Q=5 with hierarchical CI and relative retention
   acc(Q)/acc(clean).

**Outputs.** `A02_jpeg_curves.csv`, `A02_crossover.csv` (arch, variant, axis, q*_mean_curve,
q*_median_seeds, ci_lo, ci_hi, n_seeds, multi_cross_frac, censored_frac).

**Interpretation.** q* is described as "the crossover for this dataset, resolution,
encoder and subsampling", never as a universal deployment threshold. If native-32 and
128 variants give q* CIs that do not overlap, the text must say the threshold depends on
where compression happens.

---

## X5 — Real-codec × bitrate study

**Why.** R1.3 (real MJPEG contradicts synthetic), B7.

**Key framing (for later writing).** Pillow JPEG *is* a real libjpeg(-turbo) codec. The
v1 difference was the operating point (bitrate), not "synthetic vs real". X5 measures
accuracy as a function of **bits per pixel** across codecs.

**Design (CONDITIONS.md §3).** Encoded in R01a (CPU), decoded at eval; `extended`
profile (ext5 models, 30 models), plus `core` for the 128 px MJPEG/WebP subsets used in
the headline figure if time permits (flag `codec_core` in the profile).
- ffmpeg MJPEG (`-c:v mjpeg -pix_fmt yuvj420p -q:v {2,4,8,12,16,20,24,31}`), plus
  extended qscale {40,60,90,120} with `-qmin 1 -qmax 255` **only if** achieved bpp keeps
  decreasing (F2); every setting records achieved bpp/PSNR.
- WebP via Pillow (libwebp) quality {0,5,10,20,30,50,75,90}, method 4.
- H.264 all-intra (`libx264 -preset medium -x264-params keyint=1:scenecut=0 -pix_fmt
  yuv420p -crf {18,24,30,36,42,48,51}`).
- H.265 all-intra (`libx265 -x265-params keyint=1 -crf {same}`) if available (F3).
- Each at 128 (eval image) and at native 32×32 (then eval transform).
- ffmpeg version string, encoder names and full command lines are stored in each
  condition's metadata. **No fallback**: missing encoder → R01a raises.

**Analysis (A02).** Accuracy vs bpp per codec, both regimes, mean ± hierarchical CI.
Crossover bpp per codec (X4 estimator on the bpp axis). Deficit at matched bpp (interpolate
each codec curve at bpp ∈ {0.1, 0.2, 0.3, 0.5, 1.0}). Compare PIL-JPEG q5 bpp to MJPEG
q31 bpp (explains v1 E9).

**Interpretation rules.**
- If every codec shows pretrained < scratch below some bpp → "the deficit is a
  low-bitrate phenomenon common to block-transform codecs"; report crossover bpp per
  codec.
- If MJPEG never reaches the low-bpp regime even at max qscale → say so explicitly; the
  v1 MJPEG row is then "a milder operating point", not a contradiction.
- If at matched bpp some codec shows no deficit → narrow the claim to the codecs/bpp
  where it holds.

---

## X6 — Generalisation: class-disjoint targets, higher resolution, Tiny-ImageNet

**Why.** R1.2, R2.4, B17.

### X6a — Class-disjoint natural targets (R04)
- **GTSRB** (43 classes, 39,209 train / 12,630 test; 90/10 train/val split with
  split-seed 42; resized to 128; ImageNet has only a generic "street sign").
- **Food-disjoint**: Food-101 minus classes overlapping ImageNet-1k (list produced in
  R01b by WordNet + name matching + conservative manual list; starting exclusion set:
  hot_dog, pizza, hamburger, ice_cream, frozen_yogurt, guacamole, spaghetti_carbonara,
  breakfast_burrito, chocolate_mousse, bread_pudding?, french_toast?, … — the final list
  with reasons is saved to `food_disjoint_classes.json`). From the 750 official train
  images/class take a stratified 400/class for training and 50/class for validation
  (subset-seed 42; keeps the training-set size ≈ CIFAR-10 so only class-disjointness and
  resolution change — state this in the job notes); test = official 250/class.
  **Native high resolution, trained at 224**
  (eval: Resize 256 → CenterCrop 224; train: RandomResizedCrop(224, 0.8–1) + flip +
  jitter). All other recipe elements frozen.
- Runs: 2 datasets × 3 archs × 2 regimes × `sec3` = **36 runs**.
- Evaluation (in the same notebook, bank profile `xfer`): clean; JPEG at native
  resolution BEFORE resize, Q ∈ {1,2,3,5,8,10,15,20,30,50,75,90}; WebP and MJPEG at native
  resolution (4 levels each); low-light additive grid (6×5); PG low-light subset (8);
  C-style corruptions (`imagecorruptions` 15 types × 5 sev on a fixed 1,000-image
  stratified subset, cached in R01b); calibration from logits.
- Analysis: same as X1/X4 on these datasets; crossover with CI (n=3 → bootstrap over
  images + seeds; report n).

### X6b — Controlled class-disjoint transfer inside Tiny-ImageNet (R05)
- Split the 200 Tiny-IN classes into A and B (≈100/100) such that no WordNet hypernym
  below depth `d*` is shared across A and B (R01b computes clusters by the hypernym at
  depth d*, chooses d* as the deepest level giving ≥ 20 clusters, then greedily assigns
  whole clusters to balance counts; saves `tin_split.json` with the overlap report).
- Pretrain from random init on **A** (all 500 train images/class of A, 30 epochs, base
  recipe at 128, 64→128 upsample) for each arch: mnv3 (pretrain seeds 42, 123), shuf
  (42), mvit (42) → 4 pretrainings.
- Transfer to **B** (B train split 90/10, test = Tiny-IN val images of B) with the base
  recipe (12 epochs): `A-pretrained` vs `scratch`, plus reference `ImageNet-pretrained`
  (overlapping, for context): mnv3 and shuf × 3 inits × `ext5` seeds; mvit × 3 inits ×
  `sec3`. ≈ 39 transfer runs.
- Evaluation profile `tin`: clean; JPEG Q grid (12 levels) at 128 and at native 64;
  low-light 6×5; Tiny-IN-C restricted to B classes (if the Tiny-IN-C dataset is
  attached; 15×5); calibration.
- Interpretation: if `A-pretrained` shows a JPEG deficit vs scratch on class-disjoint
  B, the deficit does not require class overlap. If it does not, the paper must state
  that the deficit is specific to ImageNet-scale pretraining and say what that implies.

### X6c — Tiny-ImageNet scale study, extended (R06)
- Repeat v1 E1 (30 epochs, 200 classes, 128 px) with `sec3` seeds for mnv3 and shuf
  (2 new seeds each × 2 regimes = 8 runs; seed 42 v1 runs re-evaluated if checkpoints
  exist, else retrained → note) and mvit × 2 regimes × `sec3` (6 runs). ≈ 14 runs.
- Evaluation: clean; JPEG Q grid (12 levels) at 128 and native 64; Tiny-IN-C full
  (15×5; 1,000 images/cell as v1 unless time allows 10k); low-light 6×5; calibration.
- Report **relative retention** (acc_JPEG / acc_clean) alongside absolute deficits.

---

## X7 — Accuracy-matched control ("effective robustness")

**Why.** R2 summary ("learned rather than architectural") and the obvious objection
that 12-epoch scratch models (~81 %) are simply less accurate.

**Design.**
- (a) Trajectories from X1 (per-epoch clean & JPEG-q5) for all 42 new models.
- (b) Long scratch training (R07): base recipe with `epochs=60` (one-cycle stretched),
  mnv3 and shuf × `sec3`, mvit × {42, 123} → 8 runs; log trajectories every epoch; save
  best-val model; full `core` bank evaluation.
- (c) Early-stopped pretrained checkpoints (epochs 1–4 from X1) give low-accuracy
  pretrained points.

**Analysis (A03).** Scatter JPEG-q5 acc vs clean acc for all checkpoints (logit or
probit-transformed axes as in Taori et al.). Fit the scratch trend (all scratch
checkpoints incl. long runs) with a linear fit on probit axes; compute **effective
robustness** ER = observed − predicted for every pretrained checkpoint; mean ER with
hierarchical CI per arch. Repeat with mCE (using bank where available) and low-light
cells.

**Interpretation.** ER significantly < 0 at matched clean accuracy ⇒ the deficit is not
explained by accuracy level ⇒ supports "learned from initialisation". ER ≈ 0 ⇒ the
paper must reframe the deficit as accuracy-linked.

---

## X8 — Causal layer localisation

**Why.** R1.5 (re-init changes downstream optimisation; need controlled interventions or
per-layer frequency response), R2 ("learned vs architectural"), B2, B15.

Stage partitions (`revcore/models.py: stages(model, arch)`):
- mnv3: `features[0..12]` (13 stages; v1 E6 used k = 1..12).
- shuf: `conv1(+maxpool)`, `stage2`, `stage3`, `stage4`, `conv5` (5 stages).
- mvit (timm): `stem`, `stages.0` … `stages.4`, `final_conv` (7 units; confirm names, F8).

Start point for interventions = the CIFAR-fine-tuned **pretrained** core model of the
same seed (as v1 E6). Re-init per D-007. After intervention, fine-tune with the base
recipe (12 epochs) unless stated.

### X8a — Cumulative ladders with controls (R08a for mnv3, R08b for shuf/mvit)
- mnv3 × `sec3`: re-init first k, k ∈ {0,1,2,3,5,8,12} (k=0 = re-fine-tune with no
  re-init = the missing control); re-init last k ∈ {3,8}; freeze first k ∈ {3,5}.
  Seed 42 entries for k ∈ {1,2,3,5,8,12}/{3,8}/{3,5} exist from v1 but lack clean acc →
  re-run all for consistency. 11 × 3 = **33 runs**.
- shuf × `sec3`: first k ∈ {0,1,2,3}; freeze {1,2}. 6 × 3 = 18 runs.
- mvit × `sec3`: first k ∈ {0,1,2,3,4}; freeze {2}. 6 × 3 = 18 runs.
- Record per run: clean, JPEG q ∈ {3,5,8,10,20,50} @128, JPEG q5 @32, CIFAR-10-C at
  severity 3 (15 corruptions, full 10k), two low-light cells, ECE — via bank profile
  `ladder`.

### X8b — Single-stage re-initialisation (R08a)
- mnv3 × {42,123}: re-init ONLY stage i, i ∈ {0..12} → 13 × 2 = **26 runs**; same
  evaluation as X8a. Separates "which stage" from "how many stages".

### X8c — Model stitching / transplant without full retraining (R08c)
- Cut points c ∈ {2,3,5,8} for mnv3; {1,2} shuf; {2,3} mvit.
- Pairs (front donor → back receiver), each with a trainable 1×1 conv + BN "stitch"
  layer at the cut (Bansal et al. 2021); ONLY the stitch layer is trained (2 epochs,
  AdamW 1e-3, base aug), everything else frozen, BN in eval mode for frozen parts:
  1. front = scr_s, back = pre_s (does robustness follow the scratch front?)
  2. front = pre_s, back = scr_s
  3. front = pre_s, back = pre_s' (s ≠ s'; stitching-penalty control)
  4. front = scr_s, back = scr_s' (control)
  5. front = raw ImageNet backbone (NOT CIFAR-fine-tuned), back = scr_s (inheritance test)
- seed pairs (42,123), (123,2026), (2026,42).
- Measure clean and JPEG q ∈ {3,5,8,10}, gaussian-noise s3, one low-light cell.
- Interpretation: if JPEG accuracy tracks the **front** donor's regime (1 ≈ scratch-like,
  2 ≈ pretrained-like), controlling for clean accuracy and stitching penalty, the early
  representation is causally sufficient for the deficit. If 5 also shows the deficit, it
  is inherited from ImageNet features.

### X8d — Per-layer JPEG and frequency response (R08c)
- Models: raw ImageNet backbone, pre_s, scr_s, s ∈ `ext5` (3 archs).
- For every stage output (and every Conv2d for mnv3): on 2,000 fixed test images,
  - relative representation change RΔ_l = ‖h_l(x) − h_l(JPEG_q(x))‖_F / ‖h_l(x)‖_F for
    q ∈ {5, 10, 30};
  - linear CKA(h_l(x), h_l(JPEG_q x)) (debiased, Song et al. / unbiased HSIC);
  - grating response: sinusoidal gratings at radial frequency f ∈ {1,2,4,8,12,16,24,32,
    48,64} cycles/image × 8 orientations × 4 phases at contrast 0.5 on mid-grey;
    response = mean |activation| over channels and space minus mid-grey baseline;
    high-frequency preference index HFI_l = Σ_{f≥16} R / Σ_f R;
  - band sensitivity: RΔ_l for low-pass r ∈ {8, 16} and high-pass r ∈ {16, 32} filtered
    inputs.
- Analysis: plot vs normalised depth; find the first layer where pre and scr differ
  (two-sided paired test over seeds, Holm across layers).
- Interpretation: frequency response divergence concentrated in the stages whose
  replacement (X8a/b) and transplant (X8c) move JPEG accuracy ⇒ converging evidence for
  localisation. Divergence elsewhere ⇒ report as non-converging.

### X8e — Plasticity controls (R08b)
- mnv3 × `sec3`, no re-init, three conditions on stages 0–4:
  (i) LR × 10 for stages 0–4 (others ×1); (ii) shrink-and-perturb (Ash & Adams 2020):
  θ ← 0.5·θ + 0.01·θ_fresh on stages 0–4; (iii) transplant stages 0–4 from the scratch
  model of the same seed then fine-tune. 9 runs.
- Interpretation: if (i)/(ii) recover as much as re-init, the effect is about plasticity
  of early stages rather than their content; (iii) ≥ re-init supports content.

### X8f — CKA under JPEG fine-tuning, redone (R08c)
- Fine-tune pre_s (s ∈ `sec3`) with the base recipe + p=0.5 JPEG q∈U[5,20] for the full 12
  epochs (stronger than v1's 3-epoch LR 5e-5), then per-layer debiased CKA vs the original
  on 2,000 **validation** images. Exclude layers with activation variance < 1e-8 (log
  them). Report most-changed layers with seed CIs.

---

## X9 — Frequency mechanism vs texture explanation

**Why.** R1.4, R2.5, B3, B8, B12.

### X9a — Fourier sensitivity heat maps, fixed (R12a)
- Fourier basis U_{i,j} (Yin et al. 2019), unit L2 norm over 128×128, added per channel
  with independent random sign (keyed RNG), x' = clip(x + ε·r_c·U_{i,j}).
- Grid: (i,j) ∈ {−60,−56,…,60}² (31×31 = 961 points; symmetric halves can be mirrored
  but compute both for checking), 1,000 fixed test images.
- ε ∈ {4, 8} (L2, pixel space [0,1]), identical for all models; plus a pilot ε ∈
  {1,2,4,8,16} on 200 images × 49 points to report where perturbations become effective.
- Models: 3 archs × 2 regimes × `sec3` = 18 models.
- Output: error-rate maps (npz) + radial profile (error vs √(i²+j²)) + summary (mean
  error in low/mid/high bands) per model.

### X9b — Normalised band-pass retention (bank, all 60 models)
- `lp_r{R}` and `hp_r{R}` conditions, R ∈ {2,4,6,8,10,12,16,20,24,32,40,48,56,64}.
- Retention ρ(R) = acc(lp_R)/acc(clean); AUC of ρ over log R; R50 = smallest R where ρ ≥
  0.5 (interpolated). Compare pre vs scr with X2 (paired, Holm over archs).
- Replaces v1's absolute-drop "decision point".

### X9c — Association across models (offline)
- Over all 60 core models + X10 models: Spearman and partial correlation (controlling for
  clean accuracy and regime) between low-pass sensitivity (1 − AUC ρ) and JPEG-q5
  relative drop; also within-regime correlations.

### X9d — Causal frequency test (training: in R09b)
- Fine-tune with low-pass augmentation only (p=0.5, radius ∈ U{8,…,48}; no compression,
  no brightness ops beyond base jitter) — see X10f. If JPEG deficit shrinks, high-frequency
  reliance is causally implicated without exposing the model to JPEG.

### X9e — Cue-conflict shape bias, redone properly (R12b)
- Stylisation: canonical AdaIN (Huang & Belongie 2017) with released `vgg_normalised.pth`
  + `decoder.pth` (pytorch-AdaIN release; fetched in R01b; if unavailable, train the
  decoder ≥ 20k steps on COCO-like content = Tiny-IN images and WikiArt/painting styles,
  record D-entry).
- Content: CIFAR-10 test images of the 9 classes shared with STL-10 (exclude frog),
  upsampled to 256 for stylisation. Style ("texture") sources: STL-10 images (96 px,
  same 9 classes) of a DIFFERENT class; α ∈ {0.5, 1.0}. Output downsampled to 128,
  then **ImageNet-normalised** (fixes B8).
- Pairs: 100 content images/class × 2 style draws × 2 α = 3,600 pairs; keep only
  content images that the model classifies correctly on the clean image (Geirhos).
- Shape bias = #shape / (#shape + #texture) among decisive predictions; 9-way masked
  decision (logits of non-shared classes masked). Bootstrap CI over pairs.
- Models: 3 archs × 2 regimes × `ext5` = 30 models; correlate with the Eq. 4 proxy
  (computed from the bank) across 30 models.
- Save a 6×6 grid PNG of stylised examples for visual sanity.

---

## X10 — Augmentation comparability

**Why.** R1.6 (photometric policy contains test perturbation; AugMix/PixMix don't), B6.

All conditions = base recipe + policy (policy applied after base geometric/jitter ops,
before normalisation), best-val selection, 12 epochs. Policies are defined in
`revcore/augment.py`:

| Policy | Definition |
|---|---|
| `augmix` | AugMix (width 3, depth 1–3, severity 3, Dirichlet(1)/Beta(1)), ops = autocontrast, equalize, posterize, rotate, solarize, shear_x/y, translate_x/y (v1 op set; no colour/brightness/contrast/sharpness/JPEG); JSD loss λ=12 with 3 views |
| `pixmix` | PixMix (k=4, β=3) mixing with IFS fractals generated in R01a (D-011) |
| `photo` | p=0.5 JPEG q∈U{5..95}; p=0.5 brightness b∈U[0.1,1] + Gaussian σ∈U[0,0.2] (v1 definition) |
| `photo_heldout` | p=0.5 JPEG q∈U{30..95}; p=0.5 b∈U[0.3,1] + σ∈U[0,0.05] (excludes all test regimes q≤10, σ≥0.06 at low b) |
| `webp_only` | p=0.5 WebP q∈U{0..95} (no JPEG) |
| `bright_only` | p=0.5 b∈U[0.1,1], no noise |
| `augmix_photo` | AugMix with op pool + {jpeg(q∈U{5..95}), brightness, gaussian_noise} |
| `lowpass` | p=0.5 low-pass FFT radius ∈ U{8..48} |

### X10a — Main comparison (R09a): `sec3` × 3 archs × {pre+augmix, pre+pixmix, pre+photo, scr+augmix} = **36 runs** (pre+base / scr+base come from X1).
### X10b — Held-out / cross-perturbation (R09b): mnv3, shuf × `sec3` × {pre+photo_heldout, pre+webp_only, pre+bright_only} = 18 runs.
### X10c — Matched-ops AugMix (R09b): mnv3, shuf × `sec3` × {pre+augmix_photo} = 6 runs.
### X10e — Scratch + photometric (R09b): 3 archs × `sec3` × {scr+photo} = 9 runs.
### X10f — Low-pass aug (= X9d) (R09b): 3 archs × `sec3` × {pre+lowpass} + mnv3, shuf × `sec3` × {scr+lowpass} = 15 runs.

**Evaluation (bank profile `aug`).** clean; JPEG@128 44 levels; CIFAR-10-C full;
**CIFAR-10-C̄** full (10 corruptions × 5 sev; generated in R01a); **CIFAR-10.1** (v6,
2,000); low-light additive 6×5; OOD 3 sources; WebP 128 subset (to test `webp_only`).

**Analysis (A04).** For each condition vs pre+base and vs scr+same-policy:
- JPEG q5 and q≤10 mean; mCE (all 15); **mCE-disjoint** = mean CE over CIFAR-10-C
  corruptions NOT overlapping any policy op (exclude jpeg_compression, brightness,
  contrast, gaussian_noise, shot_noise, impulse_noise → 9 corruptions); C̄ mCE;
  CIFAR-10.1 acc; ECE/NLL; low-light mean over σ≥0.06.
- Two claims, tested separately (R1.6):
  1. **Targeted mitigation**: does including the perturbation fix the deficit? (photo,
     photo_heldout, webp_only, augmix_photo, lowpass on JPEG metrics.)
  2. **General robustness**: is `photo` better than AugMix/PixMix on corruptions it did
     not train on? (mCE-disjoint, C̄, CIFAR-10.1.)

**Interpretation.** `photo` may be called a better *general* method only if it wins on
mCE-disjoint AND C̄ with Holm-adjusted significance. Otherwise the text says it is a
targeted fix. `photo_heldout` recovering most of the JPEG deficit ⇒ generalisation
beyond the trained quality range; `webp_only` recovering it ⇒ cross-codec transfer.

---

## X11 — Calibration remedies on a like-for-like basis (offline + MC dropout in R03a)

**Why.** B4, R2.10.

**Conditions.** All 75 CIFAR-10-C cells + JPEG@128 {3,5,10,20} + low-light 4 cells +
clean, for all 60 core models (from bank).

**Methods (all evaluated on the SAME images):**
- `uncal`.
- `ts_clean`: T fit by LBFGS on NLL of `clean_val` logits (5,000).
- `ts_loco`: leave-one-corruption-out. Fixed split of test indices into halves H1/H2
  (permutation keyed `('ts_split',0)`). For target corruption c: fit T on H1 logits of
  the other 14 CIFAR-10-C corruptions (all severities), evaluate on H2 of c; swap halves;
  average.
- `ts_oracle`: fit on H1 of the same cell, evaluate on H2 (and swap) — never fit and
  evaluate on the same images.
- `ens5`, `ens10`: average softmax over 5 (ext5) / 10 (core10) seeds of the same
  arch×regime (each ensemble = one "model"; inference cost ×K reported). Also `ens5+ts_clean`.
- `mcdrop` (mnv3 only; others have no dropout ⇒ reported N/A): 20 stochastic passes with
  only `nn.Dropout` modules in train mode; conditions = clean + 15 CIFAR-10-C at
  severities 2 and 4 + JPEG q5 + 2 low-light cells (bank profile `mcdrop`).

**Metrics.** ECE-15, AdaECE-15, debiased L2-ECE, NLL, Brier, mean conf on wrong / right,
AURC (risk–coverage), accuracy at 80 % coverage. Reliability-bin tables (15 bins).

**Analysis (A03).** Gap = pre − scr per metric per cell; count of cells with gap > 0 and
Holm-significant gap > 0 for each method; mean over cells with hierarchical CI. Rebuild
v1 Table 15 strictly like-for-like (same cells for every row).

**Interpretation.** "Remedy R closes the gap" only if the mean gap's 95 % CI includes or
is below 0 **on the corrupted cells**. Clean-data results are reported separately.

---

## X12 — Low-light × noise at scale, physical noise model, real low-light data

**Why.** B9, B16; strengthens §5.3 reconciliation with ExDark.

**Synthetic (bank).**
- Additive (v1 continuity): `ll_add_b{B}_n{S}`, B ∈ {1.0,0.6,0.4,0.25,0.15,0.08},
  S ∈ {0,0.03,0.06,0.10,0.15}; `core` profile (all 60 models, 10k).
- Poisson–Gaussian with optional gain (`extended` profile):
  x_lin = srgb→linear(x); λ = a·B·x_lin; y = Poisson(λ)/a + N(0, 0.01²);
  if gain: y ← y/B; y = clip(y,0,1); out = linear→srgb(y).
  B ∈ {0.4,0.25,0.15,0.08}, a ∈ {1000, 300, 100} (photons at full-scale white),
  gain ∈ {0,1} → 24 cells.

**Real (bank, `extended` + all 60 cheap).**
- ExDark 4-class masked (Boat→ship, Car→automobile, Cat→cat, Dog→dog; 2,853 images).
- Stratify by ExDark lighting-type label (from the official annotation list) and by
  estimated noise σ̂ (skimage `estimate_sigma` on the native image, channel-averaged,
  computed in R01b) in quartiles.

**Analysis (A02).** Per cell Δ acc with hierarchical CI and McNemar-Fisher; Holm over 30
cells per arch; count of significant reversals; near-chance flag (both accs < 15 %).
ExDark: Δ acc per lighting type and per σ̂ quartile with seed CIs; test whether Δ
decreases with σ̂ (Spearman over quartile bins; permutation test).

**Interpretation.** "Reversal" is stated only for cells with Holm-significant negative
Δ AND at least one model above 15 % accuracy. Otherwise: "the advantage vanishes; both
near chance". If ExDark Δ shrinks monotonically with σ̂, it is real-data support for the
noise-conditional advantage.

---

## X13 — Linear probe and step-matched data efficiency (R10)

**Why.** B1, B10.

### X13a — Probes
- Feature extractors (frozen, eval mode, BN eval): (1) raw ImageNet backbone; (2) random
  init backbone (seeds `sec3`); (3) CIFAR-fine-tuned pretrained backbone (v1 setup,
  labelled as such); (4) CIFAR-trained scratch backbone.
- Features = penultimate pooled features on eval-transformed images (train 45k, val 5k,
  test 10k) + JPEG q ∈ {5,10,30} and two low-light cells on test.
- Linear head: multinomial logistic regression (torch, full-batch LBFGS, L2 λ chosen on
  val from {1e-6,1e-5,1e-4,1e-3,1e-2}), 3 arch × 4 extractors (× 3 seeds where
  stochastic).
- Report clean probe acc AND probe JPEG/low-light accuracy (does the raw ImageNet
  representation already carry the compression weakness?).

### X13b — Data-efficiency curve, step-matched
- Subset sizes n ∈ {500, 2250, 10000} **primary** + {1000, 5000} **optional** (run only
  if the budget gate allows; recorded in MEMORY D) (stratified, subset-seed 42; same
  subset for both regimes and all seeds), plus 45,000 from X1.
- Step budget fixed at 2,112 optimiser steps (= 12 epochs × 176 steps of the full
  recipe); epochs = ceil(2112 / ceil(n/256)); one-cycle over the total steps; best-val.
- Runs: 3 primary sizes × 3 archs × 2 regimes × `sec3` = **54 runs** (+36 optional).
- Also the v1 protocol (n=2250, 8 epochs) × 3 archs × 2 × `sec3` = 18 short runs, for
  continuity.
- Evaluation: clean, JPEG q5@128, ECE.
- Interpretation: claims about "scratch does not learn" are made only from the
  step-matched curve.

---

## X14 — Prevention at source with matched pipelines (R11)

**Why.** B5.

**Pretraining on Tiny-IN-200 (all classes, 90/10 split, 30 epochs, 128 px, mnv3).**
All branches use the base recipe aug (RRC+flip+jitter) and differ only by the added
policy:
- `tin_std` (no policy) — pretrain seeds {42, 123}
- `tin_photo` (`photo` policy) — pretrain seeds {42, 123}
- `tin_photo_heldout` (`photo_heldout`) — pretrain seed {42}
→ 5 pretrainings.

**Transfer to CIFAR-10** (base recipe, 12 epochs) × `sec3` for each pretrained backbone
(5 × 3 = 15 runs). References from X1: `random` (scr) and `imagenet` (pre).
Step-matched data efficiency at n=2,250 (X13b protocol) for each source × `sec3` (15
runs). Linear probe (X13a protocol) on each Tiny-IN backbone.

**Evaluation.** Bank profile `aug` (includes C̄, CIFAR-10.1, JPEG grid, low-light, OOD).

**Analysis (A04).** Primary contrast: `tin_photo` vs `tin_std` (matched corpus and
pipeline). Secondary: vs `imagenet`, vs `random`. Report JPEG q5, crossover, mCE,
mCE-disjoint, C̄, clean, data-eff, probe, ECE. Pretraining-seed variance shown separately
from fine-tuning-seed variance.

**Interpretation.** The prevention effect attributed to photometric pretraining is the
`tin_photo − tin_std` difference only. Costs are quoted vs `tin_std`.

---

## X15 — Reproducibility & determinism (R00 + S15)

**Why.** R2.8, R2.9.

- `env.json` in every notebook output: python, torch, torchvision, timm, numpy, Pillow
  (+ `PIL.features.version('libjpeg_turbo')`, `PIL.features.version('webp')`), opencv,
  scipy, scikit-learn, ffmpeg -version (first line + configuration), CUDA, cuDNN,
  GPU name(s)/driver, OS/platform, CPU count, revcore_sha, kaggle docker image tag if
  exposed (`/etc/os-release`, env var `KAGGLE_DOCKER_IMAGE` if present).
- Determinism test (R00): train mnv3-pre-s42 twice in the same session and mnv3-scr-s42
  once more; report max |Δ| in final weights, Δ best-val acc, Δ test clean, Δ JPEG q5.
  Also re-evaluate one checkpoint twice → must be exactly equal.
- Settings to document (S15 writes `REPRODUCIBILITY.md`): seeding (python, numpy, torch,
  cuda; worker seeding), `cudnn.deterministic=True`, `cudnn.benchmark=False`,
  `torch.use_deterministic_algorithms` status, AMP (fp16 autocast + GradScaler), BN in
  train mode during training and eval mode at evaluation, best-val selection, data split
  seed, corruption RNG keys, checkpoints and their sha256.
- Release bundle prepared by S15: code (`revcore`, jobs, notebooks, analysis), configs,
  seed lists, all CSVs, bank index; instructions for obtaining each dataset (URL +
  checksum) and exact preprocessing.

---

## X16 — Representation re-measurement (R12b + bank)

**Why.** B16 (v1 E10 CPU-only small-n analyses still cited).

- CKA scratch vs pretrained per stage/Conv2d layer, debiased linear CKA, 2,000 test
  images, pairs (pre_s, scr_s) for s ∈ `ext5`, 3 archs; also (pre_s, pre_s') and
  (scr_s, scr_s') controls to calibrate what "low" means.
- Davies–Bouldin on penultimate embeddings (raw) and on t-SNE 2-D (perplexity 30, fixed
  seed) for 5,000 test images, `ext5`; report both; t-SNE result explicitly secondary.
- Degradation slopes from the bank (all 15 corruptions, 10k, all seeds) with CIs.
- Confidence-on-wrong for all 15 corruptions × 5 severities (from bank) — replaces v1's
  3-corruption, seed-42 Table 14.
- Adversarial: none (D-008).
