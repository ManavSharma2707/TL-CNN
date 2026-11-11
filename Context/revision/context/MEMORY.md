# MEMORY.md — persistent project memory

Sections: A facts · B v1 defects to fix · C claims ledger · D decisions · E session log ·
F open questions · G reference numbers (v1, for reproduction gates).
Sessions APPEND to E, add to D/F, update C. Never rewrite history in E.

---

## A. Stable facts about the project

- Study: ImageNet-pretrained vs scratch, single-variable design (only initialisation
  differs). Archs: `mobilenetv3` (torchvision mobilenet_v3_small, 1,528,106 trainable
  params @10 classes), `shufflenetv2` (torchvision shufflenet_v2_x0_5, 352,042),
  `mobilevit` (timm `mobilevit_xxs`, 954,234). Param-count asserts exist in v1
  `build_model` — keep them.
- Pretrained weights: torchvision `MobileNet_V3_Small_Weights.IMAGENET1K_V1`,
  `ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1`; timm `mobilevit_xxs` default pretrained
  tag (record the exact tag string from `timm.models.get_pretrained_cfg` in env.json).
- v1 notebooks: 11 self-contained notebooks in `project/notebooks/`; cells 2–10 are an
  identical ~20 KB "core block" (recipe, seeding, corruptions, models, transforms,
  loaders, checkpointing, train loop, eval). **No stored outputs**; all v1 numbers are in
  `project/results/*.csv` (first line is a `# merged_by=...` comment → `comment='#'`).
- v1 phase0 trained 18 models (3 archs × 2 regimes × seeds 42/123/2026) saved as
  `base_{arch}_{regime}_{seed}.pt` (contain best-val weights + RNG state). They live in a
  Kaggle dataset whose folder name contains `base` / the phase0 fragment; reuse them
  (they ARE seeds 42/123/2026 of the core grid).
- v1 E5 checkpoints for seeds 42/123/2026 (MNv3, ShuffleNet) duplicate phase0 configs.
  Use phase0 as canonical; E5 checkpoints are not needed.
- CIFAR-10 split: 45,000 train / 5,000 val (split-seed 42, identical for every training
  seed) / 10,000 test.
- CIFAR-10-C: 15 corruptions × 5 severities, 10,000 each (npy, 32×32). v1 used 1,000
  per cell; revision uses the full 10,000.
- Corruption functions operate on raw eval tensors (Resize146→CenterCrop128, [0,1]),
  BEFORE normalisation.
- v1 JPEG implementation: per-image PIL encode/decode at quality q (default subsampling,
  which is 4:2:0 in Pillow), from a tensor converted via ToPILImage (mul(255) → byte,
  i.e. truncation, not rounding). The cache must reproduce this byte-for-byte.
- v1 low-light: `x*b + N(0,σ²)` clamped, noise keyed by sha256 of
  (image_idx, b, σ, seed). **Resolved in S00 (F1):** the key is
  `deterministic_rng('low_light', image_idx, brightness, sigma, seed)` (parts joined with
  `|` via `str()`, so floats print like `0.2`); the function default is `seed=0`. v1 E8
  evaluated with `seed=<training seed>` and `image_idx=0` for every batch (so the noise
  tensor depends only on the batch shape, and is identical for every batch of that shape);
  v1 E10's noise grid used `SEED=42` with `image_idx` = the
  running image position in the test loader, so per-image noise differs there. The revision
  bank must use per-image indices (`low_light_batch`) and record the seed in the condition id.
- `revcore` ports (S00): `seeding`, `corruptions` (jpeg, motion_blur, low_light(_batch),
  fft_filter), `transforms`, `data` (CIFAR-10 split, loaders, CIFAR-10-C reader), `models.build_model`,
  `checkpoint`, `train.train_model`, `evaluate` -- all bit-identical to v1 (tests/test_bit_identity.py).
  Phase0 checkpoints hold the best-val weights under key `best_model` (read with
  `checkpoint.best_state_of`).
- Pretrained weights path: `build_model(pretrained=True)` loads `imagenet__{arch}.pt`
  (1000-class state_dicts exported by R00) with a freshly built model and then replaces the head,
  which consumes the init RNG exactly like the v1 library path; mobilevit loads with the
  classifier keys filtered (fresh head). Equality with the v1 library download is asserted by
  the tests and again inside R00's `weights_export` job.
- Kaggle: notebooks must be resumable (session wall limit); inputs are mounted under
  `/kaggle/input/<slug>/` and the slug contains a stable fragment we search for.

## B. Defects in v1 that the revision must fix (cross-check of manuscript vs results)

| ID | Where in v1 | Defect | Fixed by |
|---|---|---|---|
| B1 | §4.5/§5.5 linear probe | Probe was run on the CIFAR-**fine-tuned** backbone (≈ fine-tune acc), random case = untrained backbone. Paper claims "before any adaptation". | X13a |
| B2 | §4.3/§5.6 E6c CKA | `features.1.block.1.fc2` CKA=0.0 is a numerical degeneracy (constant activations); real most-changed layers are mid-network (features.7/4/9). Paper says CKA localises early & "agrees". | X8f |
| B3 | §4.2 Fourier heat maps | ε calibration hit its 0.3 cap for all models (likely L2 norm on a unit-norm basis over 128×128 → per-pixel amplitude ~0.002) → flat maps ≈ baseline error. Uninformative. | X9a |
| B4 | Table 15 calibration remedies | Mixes corrupted (None/TS) with clean-only (MC dropout, ensemble) rows. On clean data TS also flips the gap. MC dropout is a no-op for ShuffleNetV2/MobileViT (no Dropout modules). Oracle TS fit and evaluated on same images. | X11 |
| B5 | E8 prevention (Table 12, abstract) | Costs quoted vs ImageNet; matched control is Tiny-IN standard (−2.62 clean, −8.08 data-eff, +4.30 JPEG). Photometric branch used resize+centre-crop only (no RRC/flip/jitter). Single pretraining seed. JPEG q5 inside aug range. | X14 |
| B6 | E4 augmentation (Table 11) | AugMix/PixMix/photometric conditions trained on resize-only pipeline (not base recipe); AugMix kept last-epoch weights; PixMix used "DeepAugment-lite" fallback (no fractals). | X10a |
| B7 | E9 real codec (Table 18) | `ffmpeg -q:v 40` outside the usual MJPEG qscale range; silent fallback to PIL q=20 if ffmpeg missing; no proof which ran; 500 images, seed 42. | X5 |
| B8 | E3 cue-conflict (Table 9) | AdaIN decoder trained 400 steps with CIFAR-10 styles; `stylize()` output (clamp 0–1) likely fed to classifier without ImageNet re-normalisation; ~41–74 decisive pairs/model; n=6 correlation. | X9e |
| B9 | Low-light reversal (Table 8, abstract) | σ=0.15 "reversal at every brightness" = gaps −0.8…−3.5 at 8–12 % (chance), n=500, SE≈1.3, single seed, MNv3 only. | X12 |
| B10 | Data efficiency (§4.5, §5.7) | 2,250 images × 8 epochs at batch 256 ≈ 72 optimiser steps → scratch at chance is a budget artefact. | X13b |
| B11 | Table 7 vs Table 18 | Same deficit reported as −17.85/−37.51/−31.32 (3-seed, 10k) and −21.20/−34.00/−30.00 (seed 42, 500 img). | X1/X4 (single source of truth) |
| B12 | E2 decision metric | "pretrained degrades faster" uses absolute drop → confounded by higher starting accuracy. | X9b |
| B13 | E2c crossover | No CI; computed from seed-42 sweep while deficits are 3-seed means; grid {1,2,3,5,8,10,15,20,30,50,70,90,100}; linear interpolation. | X4 |
| B14 | E5 stats | n=3 → Wilcoxon min p=0.25; bootstrap CI of Cohen's d degenerate; MobileViT absent; 1,000 img/cell. | X1+X2 |
| B15 | E6 layer ladder | Seed 42 only, MNv3 only, no clean accuracy recorded, no k=0 (re-fine-tune) control, cumulative only. | X8a/b |
| B16 | E10 analyses | CPU-only, 300–1,000 images, seed 42 only (conf-on-wrong 9/9, reliability, slopes, CKA, DB, low-light grid). | X1 bank + X12 + R12b |
| B17 | E1 scale | 1 seed, 2 archs, Tiny-IN classes ⊂ ImageNet. | X6b/X6c |
| B18 | JPEG resolution | JPEG applied to an upsampled 128 px image, not at native resolution as a camera/codec would. | X4/X5 native-32 variants |

## C. Claims ledger (v1 claim → status after revision; filled by analysis sessions)

| Claim (v1) | v1 evidence | Revision evidence file | New status | Note |
|---|---|---|---|---|
| Pretraining lowers mCE by ~⅓ (all archs) | E5, 2 archs, n=3 | A01 (`stats_A01.csv`, `A01_claim_coverage.csv`) | **supported, all 3 archs, 10 seeds** | mCE pre / scr: mnv3 0.216 / 0.336 (Δ −0.120, hier. CI −0.125 … −0.115), shuf 0.291 / 0.449 (−0.158, −0.165 … −0.152), mvit 0.245 / 0.342 (−0.097, −0.104 … −0.090); Holm p < 1e-9, Wilcoxon exact p = 0.002 (n = 10). Relative mCE (scratch = 1, mean of ratios) 0.62 / 0.65 / 0.67 (about −⅓): the 'about a third' wording holds. Per-corruption (15, Holm): mnv3 13 better / 0 worse, shuf 13 / 2, mvit 10 / 3 (reversals: shuf gaussian noise, glass blur; mvit gaussian noise, shot noise, pixelate). |
| JPEG q5 deficit −17.85/−37.51/−31.32 | phase0 n=3 | A01/A02 | **supported (q5 in A01; q* and codecs in A02)** | JPEG-q5@128 pre − scr, 10 seeds: mnv3 −18.7 (hier. CI −20.8 … −16.7), shuf −38.0 (−39.4 … −36.7), mvit −34.4 (−37.4 … −31.1); Holm p < 1e-7; McNemar-Fisher per seed also significant. |
| q* = 8.25/16.62/12.16 | E2c seed 42 | A02 (`A02_crossover.csv`) | **reproduced at 128 px; NOT universal** | q* (JPEG quality, PIL 4:2:0 at 128 px, 10 seeds, hier. 95 % CI): mnv3 7.65 (7.35 … 7.91), shuf 16.87 (16.33 … 17.42), mvit 12.04 (11.55 … 12.54); 4:4:4 and OpenCV give the same within the intervals. Compressing at the native 32 px moves it to 32.2 (28.9 … 35.0) / 15.8 (15.0 … 16.6) / 42.5 (39.4 … 45.7): the CIs do not overlap for mnv3 and mvit, so the text must say the threshold depends on where compression happens. On the bpp axis (128 px): 0.53 / 0.63 / 0.58 bpp. |
| Deficit under real codecs | E9 (invalid, B7) | A02 (`A02_crossover.csv`, `A02_matched_bpp.csv`, `A02_v1_e9_explained.md`) | **narrowed: holds below each codec's crossover, depends on arch and encoder** | PIL q5 = 0.50 bpp / 26.3 dB; MJPEG q:v 31 = 0.35 bpp / 32.1 dB (lower bpp, 5.9 dB higher PSNR), so v1 compared different distortions. MJPEG 128 px crossover (PSNR): mnv3 none in range (pretrained better throughout), shuf 35.3 dB, mvit 33.2 dB, i.e. q:v 31 is below the crossover for shuf and mvit (deficit) but not for mnv3. H.264 / H.265 (128 px) cross at 26.8 … 29.7 dB for all archs; native-32 codecs cross at 0.8 … 3.2 bpp. At matched bpp pretraining is better at 0.5 and 1.0 bpp for MJPEG (+12 … +27) although the PIL JPEG crossover is 0.53-0.63 bpp: bit rate alone does not decide the sign. |
| Low-light advantage reverses with noise | E10 MNv3 n=500 | A02 (`A02_lowlight.csv`) | **supported (all 3 archs), 10 seeds / 10,000 images** | Additive grid (30 cells, Holm over McNemar-Fisher): pretrained significantly better in 10 / 6 / 7 cells and significantly worse (reversal) in 6 / 20 / 13 (mnv3 / shuf / mvit); at sigma = 0 pretraining wins by 27 / 35 / 24 points on average; 17 / 10 / 15 cells are near chance for at least one arm (flagged). Poisson-Gaussian cells (24): reversal in 16 / 24 / 15 cells. ExDark (real low light, 2,853 images): pretrained better in every lighting type for mnv3 and mvit; the advantage shrinks with the estimated noise quartile (mean per-seed Spearman rho = −0.78, p < 1e-5 for mnv3; −0.90, p < 1e-8 for mvit; shuf −0.10, p = 0.61 not significant). |
| Pretrained more confidently wrong (9/9) | E10 seed 42 | A03 (`A03_conf_wrong.csv`) | **supported on 75 CIFAR-10-C cells, JPEG and clean (all 3 archs); NOT on low light** | Mean confidence on wrong predictions pre − scr over the 75 corrupted cells: +0.173 (hier. CI 0.167 … 0.179) mnv3, +0.192 (0.186 … 0.197) shuf, +0.163 (0.158 … 0.168) mvit; pretrained is more confidently wrong in 75 / 75 cells in every arch (all Holm-significant); JPEG q3-q20 4 / 4 cells; clean +0.19 / +0.20 / +0.17. Low light (4 cells): mnv3 −0.08 (−0.16 … 0.00) and shuf −0.03 (−0.09 … 0.04) point the other way (CIs include 0), mvit +0.18 (0.13 … 0.23). |
| Calibration gap survives TS 12/27 | E7 | A03 (`A03_remedies_summary.csv`, `A03_gap_cells.csv`) | **depends on the architecture** | Mean ECE gap pre − scr over the 75 corrupted cells (hier. 95 % CI): uncalibrated +0.038 / +0.079 / +0.059 (mnv3 / shuf / mvit). After ts_clean −0.008 (−0.013 … −0.005) / +0.048 (0.042 … 0.052) / +0.021 (0.015 … 0.027); ts_loco −0.014 / +0.023 / +0.016; ts_oracle −0.004 / +0.003 (−0.001 … 0.003) / +0.007 (0.003 … 0.007). Cells with a Holm-significant positive gap (of 75): uncal 63 / 68 / 53, ts_clean 10 / 50 / 25, ts_loco 4 / 42 / 22, ts_oracle 6 / 13 / 27. By the X11 rule temperature scaling closes the gap for mnv3, ts_oracle for shuf, nothing closes it for mvit. |
| Only ensembles close the gap | E7 (invalid, B4) | A03 | **not supported** | Like-for-like on the same cells: 10-seed ensemble gap +0.007 (0.002 … 0.011) mnv3, −0.008 (−0.014 … −0.001) shuf, +0.025 (0.021 … 0.029) mvit; 5-seed ensembles + ts_clean −0.024 / +0.001 (−0.004 … 0.006) / +0.010 (0.007 … 0.013). Temperature scaling alone closes the gap for mnv3, so ensembles are neither necessary nor sufficient; MC dropout (mnv3 only, 30 corrupted cells of its profile) does not close it (+0.034, BCa 0.033 … 0.036 vs uncalibrated +0.038). Ensemble inference cost is x5 / x10. |
| Deficit localised to early layers | E6a/b/c | A05 (`A05_ladder.csv`, `stats_A05_ladder.csv`, `A05_stitching.csv`, `A05_first_divergence.csv`) | **early stages are sufficient to remove it, but the pre / scratch representations differ at every depth** | JPEG q5 after re-initialising the first k stages and re-fine-tuning (3 seeds), against the k = 0 control (re-fine-tuning without re-init: no change, 49.1 vs 48.8 pre base): MobileNetV3 k = 1 / 2 / 3 / 5: 58.4 / 63.9 / 78.7 / 77.3 (Holm 0.016 / 0.019 / 0.011 / 0.003; scratch 66.6; clean cost 0.8 / 2.0 / 3.5 / 6.2 points); ShuffleNetV2 k = 1 / 2: 55.9 / 70.4 vs control 21.0 (Holm 0.007 / 0.002); MobileViT k = 1 / 2 / 3 / 4: 54.7 / 59.8 / 66.1 / 73.2 vs 35.5 (Holm 0.09 / 0.025 / 0.020 / 0.005). Freezing the first k stages does nothing; re-initialising the LAST k stages hurts (mnv3 L8 31.9). Single stages (mnv3, 2 seeds): stage 2 alone 73.2 (+23.8, p = 0.047 unadjusted), stages 0-1 +9 / +14; stages >= 5 bring no benefit (0 … −12). Stitching (frozen back, trained 1x1 stitch): JPEG retention follows the front donor: scratch front vs pre front +0.07 … +0.33 at cuts >= 2 (positive in 14 of 14 comparisons, 7 with unadjusted p < 0.05) (e.g. mvit cut 3 +0.15, p = 0.003; mnv3 cut 8 +0.31, p = 0.025; shuf cut 2 back scr +0.30, p = 0.027). Per layer (5-seed paired tests, Holm across layers) pre and scratch already differ at the FIRST layer in every architecture and for 44 of 65 MobileNetV3 layers (RDelta, JPEG q5): the deficit is not confined to early layers. |
| Failure is learned, not architectural | E6 | A05 + A03(X7) | **supported by the controls (X7 accuracy-matched, X8 interventions); not by plasticity alone** | Effective robustness (JPEG q5 on probit axes, scratch trend fitted on all scratch checkpoints incl. 60-epoch runs, R² 0.94 / 0.99 / 0.86): at MATCHED clean accuracy (pretrained checkpoints inside the scratch clean range) ER = −11.6 / −47.7 / −36.9 accuracy points (mnv3 / shuf / mvit), seed-cluster CIs exclude 0 (e.g. −16.3 … −9.2 mnv3); final pretrained checkpoints extrapolate beyond the scratch range (ER −31.7 / −64.4 / −46.1, flagged). On mCE the accuracy-matched ER (1−mCE, 10 seeds, seed-cluster bootstrap B = 2,000) is small: −1.3 (−3.5 … +0.7, includes 0) mnv3, −6.5 (−7.3 … −0.4) shuf, −5.5 (−12.3 … −4.9) mvit. X8 adds: re-initialising the first 1-3 stages removes the JPEG deficit (see the localisation row); plasticity controls on the first 5 stages of MobileNetV3 recover less than re-initialisation: LR x 10 61.8 (74 % of the gap to scratch, +12.7, Holm 0.125 ns), shrink-and-perturb 55.9 (41 %), transplant of the scratch stages 71.0 (+21.9, Holm 0.007) vs re-init 77.3. Content of the early stages matters; plasticity is part of it. |
| Photometric pretraining prevents it (−8.92 clean, −22.63 data-eff) | E8 (B5) | A04 (`stats_A04_prevention.csv`) | **partly supported; the clean-accuracy cost is NOT reproduced** | MobileNetV3, Tiny-IN-200 pre-training then CIFAR-10 fine-tuning (3 fine-tuning seeds, 2 pre-training seeds), primary contrast tinphoto − tinstd (matched corpus and pipeline): clean −0.2 (Holm p = 0.38, no cost), JPEG q5 +5.3 (68.0 vs 62.7, Holm p = 0.038), relative retention +0.062, mCE −0.046, mCE-disjoint −0.019, C-bar −0.007 (all Holm < 0.05), low light (sigma >= 0.06) +16.6. Step-matched n = 2,250: JPEG q5 +7.4 (61.6 vs 54.2, Holm 0.009), clean −0.6 ns. The held-out policy (tinphotoho) does not transfer: JPEG q5 +1.6 ns. Pre-training-seed SD of JPEG q5 for tinphoto is 3.0 (2 seeds) vs fine-tuning-seed SD 0.36: the effect depends on the pre-training run. References: ImageNet-pretrained 48.8, random init 66.6. |
| AugMix/PixMix don't fix; photometric does | E4 (B6) | A04 (`stats_A04_augmentation.csv`, `A04_augmentation_claims.csv`) | **partly refuted: AugMix and PixMix help substantially but do not close the deficit; `photo` is a targeted fix, not a better general method** | JPEG q5 of pretrained models (3 seeds): base 48.8 / 19.1 / 33.1 (mnv3 / shuf / mvit); +photo 84.6 / 76.6 / 83.7; +AugMix 67.6 (+18.8, Holm 0.035) / 42.9 (+23.7) / 53.3 (+20.2); +PixMix 60.1 / 39.4 / 45.3 (+11 … +20). Under the same policy pretrained still LOSES to scratch with AugMix (−6.4 / −15.8 / −20.8) but wins with `photo` (+12.2 / +22.8 / +11.2). Held-out (`photo_heldout`) recovers +14.3 / +24.1 of the deficit, WebP-only +24.7 / +10.7 (cross-codec transfer, partial); brightness-only and low-pass do nothing for JPEG. General robustness: `photo` has HIGHER mCE-disjoint and C-bar than AugMix (C-bar +0.021 / +0.027 / +0.032, Holm 0.024 / 0.006 / 0.010; mCE-disjoint +0.018 ns / +0.021 / +0.011 Holm 0.027 / 0.013), so by the X10 rule it is a targeted fix. |
| Pretrained relies more on high frequencies | E2 (B12, B3) | A05 (`A05_freq_heatmap_stats.csv`, `stats_A05_bandpass.csv`, `A05_association.csv`, `A05_lowpass_aug.csv`) | **supported as a correlate; the causal test (low-pass augmentation) does NOT remove the deficit** | Fourier-basis sensitivity (3 seeds, eps 8, excess error over clean): high-band +0.120 (mnv3, Holm 0.017), +0.343 (shuf, 0.015), +0.032 (mvit, 0.15 ns); low band no difference or the other way. Normalised low-pass retention AUC pre vs scr (10 seeds, Holm over archs): 0.722 vs 0.763 (mnv3), 0.687 vs 0.879 (shuf), 0.694 vs 0.757 (mvit), all p < 0.001: pretrained models are MORE low-pass sensitive. Across the 60 core models low-pass sensitivity and the relative JPEG q5 drop correlate (Spearman 0.94, within architecture 0.73 … 0.80) but the partial correlation controlling for clean accuracy and regime is ~0 within every architecture (−0.10 / 0.24 / 0.09, p > 0.3): the association is carried by the regime. Low-pass augmentation only (X9d): JPEG q5 +3.6 ns (mnv3), +4.6 (shuf, Holm 0.009), +2.7 ns (mvit) against deficits of −18 … −38: high-frequency reliance is not shown to be the cause. |
| Texture proxy invalid; pretrained more shape-biased | E3 (B8) | A05 (`stats_A05_shape.csv`, `A05_repr_cka.csv`) | **shape bias: supported with the corrected protocol; Eq. 4 proxy not validated** | AdaIN cue-conflict (ImageNet-normalised, 9-way masked decisions, 5 seeds): shape bias pre vs scr 0.886 vs 0.848 (mnv3), 0.890 vs 0.843 (mvit), 0.851 vs 0.807 (shuf); mean over the two alpha values +0.040 / +0.049 / +0.042, Holm p <= 0.007. The v1 Eq. 4 texture proxy (accuracy under elastic + pixelate divided by accuracy under defocus + motion blur; NOTEBOOK_REPORT section 5) was recomputed for the 30 ext5 models: it is NOT validated (Pearson r = −0.70 with shape bias over 30 models, p < 0.001; −0.91 / −0.94 / −0.97 within mnv3 / mvit / shuf; the sign flips to +0.66 within the scratch regime), so it stays out of the paper (`A05_proxy_correlation.csv`). Representation: debiased CKA pre-vs-scr 0.57 / 0.65 / 0.65 (mnv3 / mvit / shuf) against pre-vs-pre 0.94 / 0.95 / 0.98 and scr-vs-scr 0.76 / 0.89 / 0.83: the two regimes learn systematically different representations, beyond seed variation. Davies-Bouldin (lower = better separated): no consistent direction (mnv3 raw pre 2.39 vs 1.63 scr, shuf / mvit pre better). Degradation slope per severity step: pretrained steeper in all archs (−5.37 vs −5.19, −6.05 vs −2.78, −5.92 vs −5.14; Holm < 0.05). |
| Pretrained features linearly separable before adaptation | E10 (B1) | A04 (`A04_probe.csv`) | **supported, and the raw features already carry the weakness** | Frozen raw ImageNet backbone, linear probe: clean 85.2 / 84.0 / 84.0 (mnv3 / shuf / mvit at native resolution) vs random-init 33.0 / 35.1 / 30.6. JPEG q5 probe accuracy / clean: raw ImageNet 0.41 / 0.32 / 0.35, random 0.95 / 0.95 / 0.94, CIFAR-trained scratch 0.81 / 0.90 / 0.79, fine-tuned pretrained 0.52 / 0.22 / 0.38. (MobileViT raw features at the 128 px training resolution give only 41.6 clean: the native-resolution row is the right one.) |
| Scratch can't learn at 2,250 images | E8 (B10) | A04 (`A04_dataeff.csv`) | **refuted; the v1 result is an eval-mode collapse** | v1 protocol (n = 2,250, 8 epochs): 3 / 3 MobileNetV3 scratch models collapsed to 10.00 %. Step-matched (2,112 steps): scratch reaches 45.5 % at n = 500, 61.8 % at 2,250, 75.0 % at 10,000, 80.9 % at 45,000 (pretrained 75.9 / 85.4 / 90.2 / 94.0). The JPEG q5 deficit exists at n >= 2,250 for all archs (−10.9 / −23.6 / −20.3 at 2,250; growing with n to −17.8 / −37.5 / −31.3 at 45,000) and is not significant at n = 500 for mnv3 (+4.8) and mvit (−4.3). |
| Deficit persists at Tiny-IN scale (smaller) | E1 | A04 (`stats_A04_generalisation.csv`) | **supported in relative terms; the absolute q5 gap is much smaller and not significant everywhere** | Tiny-ImageNet-200 (30 epochs, 3 seeds): clean +20.8 / +18.6 / +22.5, JPEG q5 −1.9 (Holm 0.054) / −5.1 / −4.1; relative retention (JPEG q5 / clean) pre − scr −0.12 / −0.21 / −0.15 (p < 0.01). Class-disjoint targets: GTSRB JPEG q5 −10.0 (Holm 0.023) / −5.5 ns / −7.0 (Holm 0.079), retention −0.11 / −0.10 / −0.08; Food-disjoint (native resolution) JPEG q5 +7.2 / +2.6 / −8.8, retention −0.30 / −0.53 / −0.54; Tiny-IN A -> B with A-pretrained backbones JPEG q5 −2.1 ns / +0.3 / −4.3, retention −0.16 / −0.23 / −0.23. The deficit does not need class overlap with ImageNet, but in absolute accuracy it is reproduced only on GTSRB and (mvit) Food and Tiny-IN. |
| OOD: pretrained better (MNv3, ShuffleNet) | E5 | A01 | **supported, all 3 archs incl. MobileViT** | 3-source mean AUROC pre − scr (MSP): mnv3 +0.174 (0.165 … 0.183), shuf +0.263 (0.239 … 0.289), mvit +0.177 (0.166 … 0.188); energy +0.193 / +0.290 / +0.215; Holm p < 1e-8 (all). Not claimed: that pretraining lowers ECE under corruption — it RAISES it in all 3 archs (mean ECE over the 75 cells pre − scr = +0.038 / +0.079 / +0.059, CIs exclude 0). |
| Eq. 4 shape-bias proxy valid | E3: r = −0.76 (wrong sign), not validated | A05 (`A05_proxy_correlation.csv`) | **not validated (confirmed on 30 models)** | Pearson r = −0.70 over the 30 ext5 models, Spearman −0.57; per architecture −0.91 / −0.94 / −0.97; +0.66 within scratch, −0.60 within pretrained: it tracks the regime, not shape bias. Pre-registered rule (r > 0.8) fails. |
| Calibration and codecs on the transfer targets | not in v1 | A04 (`stats_A04_transfer_extras.csv`) | **pretrained models are more confidently wrong; ECE worse in most blocks; the low-bit-rate deficit depends on the dataset** | Pre − scr over the C-style corruptions (12 dataset x arch blocks): ECE higher in 9 (6 Holm-significant, up to +0.148 on Tiny-IN A -> B mnv3, both Tiny-IN blocks all three archs), lower in 3 (GTSRB mnv3 −0.073, GTSRB shuf, Food shuf); confidence on wrong predictions higher in 11 (9 Holm-significant), lower in 1 (GTSRB mnv3 −0.081). Codecs: on Food pretrained is far BETTER at MJPEG q:v 31 and WebP q <= 10 (+24 … +32, Holm < 0.02); on GTSRB it is WORSE at MJPEG q:v 31 (−9.7 mnv3, Holm 0.002; −6.1 and −8.5 not significant after Holm). |
| Image-level (hierarchical) intervals for the A04 / A05 contrasts | per-seed tests only (n = 3) | A0405 (`stats_A0405_hier.csv`, `A0405_hier_vs_perseed.csv`) | **added for every contrast block (1,153 contrasts: generalisation 195, augmentation 374, data efficiency 45, ladders 375, prevention 98, stitching 66); nothing pending** | Seed x image bootstrap (B = 2,000) of every paired contrast. Of 797 contrasts that exist in the per-seed tables (generalisation 177, augmentation 200, data efficiency 45, ladders 375), 576 agree on significance (hierarchical interval excludes 0 vs per-seed Holm p < 0.05); 219 are significant only in the interval (171 of them in the 3-seed ladders; a bootstrap over 3 seeds is optimistic: the per-seed test stays the primary statement), 2 only per seed; the sign of the difference agrees in all 797. The 98 prevention and 66 stitching contrasts have no per-seed counterpart in the A04 tables and are reported with their intervals only. The stitching front-donor effect on JPEG retention is positive in 13 of 14 hierarchical intervals at cuts >= 2 (mnv3 cut 3 back-pre includes 0); a raw-ImageNet front is MORE JPEG-fragile than a scratch front at mnv3 cuts 5 / 8 (−0.30 / −0.39) and shuf cuts 1 / 2 (−0.06 / −0.18). Point estimates are identical to the per-seed differences. |
| MobileViT input normalisation changes the MobileViT results | F23 (open) | A05 (`stats_A05_mvit_native.csv`) | **no for the headline results; yes for the raw-ImageNet reference rows** | Control, 3 pretrained seeds fine-tuned on native [0,1] input vs the normalised models: clean +0.08, mCE +0.001, ECE equivalent (TOST p = 0.003 / 0.050 / 0.006); JPEG q5 −3.6 (p = 0.14); low light and CIFAR-10.1 no difference. Raw-ImageNet front (stitching type 5, cuts 2 / 3) on native input: JPEG retention 0.51 / 0.49 vs 0.72 / 0.88 normalised (p = 0.033 / 0.006): the raw front is as JPEG-fragile as the pretrained models, so the deficit is inherited from the ImageNet features. Raw layer probes: RDelta (JPEG q5) 0.68 native vs 0.25 normalised (pretrained 0.77, scratch 0.53). |

## D. Decisions (append-only; D-### numbering)

- **D-001** Seeds: core {42,123,2026,0,1,2,3,4,5,6}; extended-condition subset
  {42,123,2026,0,1}; secondary blocks {42,123,2026}. Phase0 checkpoints are seeds
  42/123/2026 of the core grid (not retrained).
- **D-002** (revised) All logic in a package `revcore`; notebooks are runners over JSONL
  job manifests. **Each notebook is self-contained: it embeds the full `revcore` source,
  its manifest and the sha** (see CLAUDE.md §3); no code dataset exists. Only *data* is
  attached as input. Every row records `revcore_sha`. (Supersedes the earlier plan of
  shipping `revcore` as a Kaggle dataset.)
- **D-003** Evaluate by writing a **logit bank** (float16 logits per model × condition);
  all metrics, TS variants, ensembles, stats are computed offline on CPU.
- **D-004** Corrupted test sets are cached once as **bitstreams** (JPEG/WebP bytes,
  ffmpeg containers) + metadata (bytes, bpp, PSNR) in a CPU notebook (R01a), decoded at
  eval time. Low-light, low/high-pass and Fourier perturbations are computed on the fly
  (deterministic).
- **D-005** Multi-model evaluation: for each condition, each decoded batch is passed
  through all K resident models of one architecture (loads data once).
- **D-006** Two condition profiles: `core` (all 10 seeds) and `extended` (5-seed subset).
  See CONDITIONS.md.
- **D-007** Layer re-initialisation = copy the stage's weights (and BN buffers) from a
  freshly constructed `pretrained=False` model built under
  `deterministic_rng('reinit', job_seed)`-derived torch seed — i.e. exactly the scratch
  init distribution.
- **D-008** Adversarial evaluation: no new runs. v1 numbers move to Supplementary.
  (Reviewer 2.7.)
- **D-009** Budget gate after R00 timing; reductions only from the pre-declared list in
  SCHEDULE.md §4, applied in order, recorded here.
- **D-010** Class-disjoint targets: GTSRB (128 px) and Food-101 minus ImageNet-overlapping
  classes ("Food-disjoint", 224 px); plus a WordNet-disjoint 100/100 split of Tiny-IN.
- **D-011** PixMix uses procedurally generated IFS fractals (generated in R01a), following
  the PixMix mixing protocol; documented as such.
- **D-012** ECE family reported: ECE-15 equal-width (v1 continuity), adaptive ECE-15
  (equal-mass), debiased L2-ECE (Kumar et al. 2019); plus NLL, Brier, conf-on-wrong,
  AURC.

- **D-013** Self-containment gate: `tools/check_selfcontained.py` must pass before a
  notebook counts as built (CLAUDE.md §3). Preflight cell fails early if data inputs are
  missing.
- **D-014** Git policy: Claude commits at logical milestones using Conventional Commits
  (CLAUDE.md §4), 3–8 commits per session, and **never pushes**; the human pushes after
  reading the "READY TO PUSH" block.
- **D-015** ImageNet weights: R00 runs with internet ON, downloads the three ImageNet
  state_dicts (torchvision/timm), records their sha256 and tag strings, and writes them to
  `weights/`. The output is published as dataset `tlcnn-weights` and attached to every
  training notebook (internet off). If the S-DS audit finds that v1 already has a weights
  dataset, reuse it instead and mark R00's download job optional (D-entry).
- **D-016** Dataset logistics are handled first by session S-DS (prompt P00): it audits
  which required datasets exist and are accessible, and which must be uploaded new. Every
  dataset created by us (cache-c10, cache-ext, weights, R02/R07 outputs used as inputs) is
  published as a dataset and made available to the consuming notebooks as listed in the
  private notes. Public Kaggle datasets need no action.
- **D-017** Kaggle CLI auth: use the `KAGGLE_API_TOKEN` environment variable (set by the
  helpers in `_private/tools/`); CLI 2.x ignores `KAGGLE_CONFIG_DIR` when
  `~/.kaggle/access_token` exists. Check that an audit result reflects the intended identity.
- **D-018** Tiny-ImageNet-C input = the public mirror (byte-size identical to the v1 private
  upload and publicly readable) — the v1 copy is not needed. If a content check at R01b
  time shows a difference, fall back to the v1 copy.
- **D-019** ExDark: the public copy has images only; the official per-image lighting-type list
  (`imageclasslist.txt`, 7,363 rows) is published as a small extra dataset (fragment
  `imageclasslist`, deliberately not containing `exdark` to avoid a `find_input` collision).

- **D-020** Smoke semantics: `REVCORE_SMOKE=1` runs the first job of each type (plus jobs that
  depend on it), on a synthetic CIFAR-10 (1,024 train / 256 test, val split 128) with 1 epoch;
  `pretrained` weights become a loudly announced random init and `weights_export` is skipped.
  Smoke never applies to real runs and gate results are not enforced in it. All other failures
  (any failed job) still raise at the end of the notebook.
- **D-021** Notebook cell order follows CLAUDE.md section 3: embedded code, sha check, manifest,
  env capture, preflight, run, summary (ARCHITECTURE section 4 updated). A failed job does not stop
  the remaining jobs; the run cell records it and the last cell raises after `summary.zip` is written.
  A failed R00 gate also raises (outside smoke) so the run is visibly red.
- **D-022** R00 job set: 1 import_check + 1 weights_export + 18 gate_eval (clean top-1/top-5 and
  JPEG q5 at tolerance 0.01 against `e0_baseline.csv`; the first one evaluates twice and must be
  identical) + 3 gate_train (mnv3 pre s42 r0, r1 `after` r0, mnv3 scr s42 r0; tolerances clean 0.3,
  JPEG 1.5) + 11 timing (6 CIFAR at 128 px, 2 synthetic 224 px, 3 synthetic Tiny-IN 64 to 128).
  34 jobs total (the 27 in the earlier plan did not count import / export / the extra timing runs).
- **D-023** Source hash definition (`revcore.env.compute_sha`, `tools/bundle_sha.py`): sha256 over
  `relpath NUL bytes NUL` for every `*.py` in the package, sorted, CRLF to LF, exactly one trailing LF.

- **D-024** (revised) Any session may use the Kaggle CLI via `_private/tools/` helpers only to push/start
  its built runner notebooks, check their status and download their outputs for INGEST; credentials for
  that purpose only (CLAUDE.md 4.3). Build sessions push at the end, INGEST sessions fetch first and, after
  validation, publish the planned output dataset (private; sharing by the human).
  `git push` remains the human's job.

- **D-025** Pinned third-party assets in the internet-on cache notebooks (R01a/R01b). Fetched at run time
  and verified against sha256 constants embedded in `revcore/thirdparty.py`: the official CIFAR-10-C-bar code
  (7 files at a fixed commit), CIFAR-10.1 v6 arrays (fixed commit), the AdaIN weights (release files).
  `imagecorruptions` and `PyWavelets` are installed with `--no-deps`. `tools/check_selfcontained.py` allows the
  one import of the fetched C-bar module (`transform_finder`) only when those pins are in the notebook's own
  sources; its pip rule now also catches `'pip', 'install'` argument lists. The official C-bar script's `--seed`
  flag is never used (it draws from the unseeded numpy global RNG), so the released arrays cannot be
  reproduced bit for bit. R01a re-seeds numpy per image from sha256(`cbar|name|severity|index`) (deterministic,
  independent of the worker count) and shims the numpy aliases the 2020 code needs (`np.int`, ... and an int64
  default for `np.random.randint`, the Linux behaviour).
- **D-026** x265 is encoded with `-x265-params keyint=1:log-level=error:no-info=1` (CONDITIONS says
  `keyint=1`). Without `no-info=1` libx265 repeats its ~2.3 KB version/options SEI in every all-intra frame,
  which would be 70-90 % of the bytes of a 32x32 frame and falsifies bpp. x264 / MJPEG are as specified.
  Per-frame sizes of ffmpeg streams are read with `ffmpeg -c copy -f framecrc` (no ffprobe needed); they must
  sum to the stream size and equal the frame count.
- **D-027** Cache layout and statistics: `cache/<group>/<cond_id>.npz` + `.json` (JSON written last = complete),
  `cache_meta.csv` and `findings.json` next to them; bpp = 8 x mean bytes / (H x W) at the *encoded* resolution
  (headers included); PSNR vs the uint8 source at the encoded resolution (capped at 100 dB); SSIM averaged over
  the first 1,000 images only (cost control); the 4:2:0 / 4:4:4 chroma subsampling is asserted from every JPEG
  header; OpenCV conditions are decoded with OpenCV. Optional MJPEG levels (qscale 40/60/90/120) are built only if
  the F2 probe finds each level >2 % lower in bpp than the previous (rule recorded in `findings.json`).
- **D-028** Tiny-IN A/B split (X6b): every synset takes its deepest hypernym path; classes are clustered by the
  hypernym at path index d; **d\* = the shallowest d with >= 20 clusters and |A|-|B| <= 10 % of the classes**
  (the spec's "deepest level" is ambiguous; the shallowest such depth gives the strongest disjointness); whole
  clusters go greedily (largest first) to the smaller side. A and B then share no ancestor deeper than index
  d\*-1 (asserted and reported in `tin_split.json`).
- **D-029** Food-disjoint: a Food-101 class is excluded if one of its WordNet noun synsets equals, is an
  ancestor of or a descendant of an ImageNet-1k synset, or is on the conservative manual list (hot_dog, pizza,
  hamburger, ice_cream, frozen_yogurt, guacamole, spaghetti_carbonara, breakfast_burrito, chocolate_mousse,
  bread_pudding, french_toast); every exclusion and its reason is stored. On the 101 real class names this
  excludes 11 and keeps 90 (36,000 train / 4,500 val / 22,500 test images). C-style geometry: GTSRB test images
  go through Resize146 -> CenterCrop128 (the frozen eval geometry), Food-disjoint test images through
  Resize256 -> CenterCrop224, then `imagecorruptions` with numpy re-seeded per image from sha256(`cstyle|set|
  corruption|severity|index`); the clean subset is stored next to the corrupted PNGs.

- **D-030** Trajectory JPEG-q5@128 (X1/X7) is computed once per process with the v1 `jpeg()` on the raw test
  images and kept as uint8 (lossless: v1 output is exactly k/255, asserted per batch); accuracy from it equals
  `evaluate_under_corruption` exactly (tested). The R01a cache holds the same pixels, so R02*/R07* do not need
  `tlcnn-cache-c10` attached (SESSIONS allowed this fallback). Per-epoch test logging is logging only: a test
  proves the callback leaves weights bit-identical. Extras returned by the epoch callback are stored in the
  checkpoint history, so trajectories survive resume.
- **D-031** S02 scope calls. (1) The `bank` job over the 8 long models listed under R07b needs the S03 bank
  engine, so R07a/R07b hold only train jobs now; S03 adds the bank job. (2) R02c is two manifests
  (`R02c_s1` seeds 0-3 + the 3 phase0 imports, `R02c_s2` seeds 4-6) instead of one manifest with `--shard`, so each
  shard holds complete seed pairs; their outputs are published as `tlcnn-out-R02c-s1` / `-s2`. (3) `train`
  jobs accept only dataset c10, regime pre/scr, aug base, 128 px, eval_profile traj; anything else is a
  `JobSpecError` at manifest load (later sessions widen it). `epochs != 12` requires a named variant (`long60`).
  (4) Final model files are slim (`best_model`, `model` = last epoch, history, spec); the optimiser-carrying
  resume file is deleted when a job completes. Snapshots are `c10__<arch>__<regime>__s<seed>__ep<e>.pt` (fp16)
  with their own `models.csv` rows (source `snapshot`). `REVCORE_SMOKE_EPOCHS` (default 1) lets tests run more
  than one smoke epoch.
- **D-032** Stage partitions (F8): shuf = conv1, stage2, stage3, stage4, conv5 (maxpool has no parameters; head
  `fc`); mvit = stem, stages.0-4, final_conv (head `head`); mnv3 = features.0-12 (head avgpool + classifier). A
  test asserts that stages + head cover every parameter and buffer exactly once.

- **D-033** First real R01b run (2026-10-17) exposed three input / library problems, all fixed in `revcore`:
  (1) the Tiny-ImageNet mirror nests `tiny-imagenet-200/tiny-imagenet-200`; `_unique_dir` now keeps the
  outermost hit when one hit lies inside another (unrelated duplicates still raise); (2) imagecorruptions 1.1.2
  needs two compatibility shims on numpy 2 / scikit-image 0.25 (`np.float_` for fog, `gaussian(multichannel=True)`
  = `channel_axis=-1` for glass_blur), applied in every worker (`extbuild.patch_imagecorruptions`, tested over
  all 15 common corruptions); (3) the public STL-10 copy is PNG folders (`train_images`, `test_images`,
  `unlabeled_images`), not the binary release, so `stl10_test` accepts flat test PNGs plus a test-label CSV and
  otherwise fails with the folder listing. Whether this copy ships a test-label file is unknown (F15).
- **D-034** Output handling. Kaggle output datasets (`tlcnn-out-*`, `tlcnn-cache-*`) are created from the
  notebook Output page in the web UI (New Dataset), because the CLI has no server-side notebook-output to dataset
  path and downloading checkpoints over the local link keeps failing. INGEST fetches only the small result files
  with `kaggle kernels output --file-pattern '\.(csv|json|txt|log)$'` (resumable: files already up to date are
  skipped); the checkpoints never need to be local. Set `PYTHONUTF8=1` for the CLI on Windows (log files contain
  non-cp1252 characters). Creating a dataset from a notebook output failed with "Directory already exists:
  summary": Kaggle unpacks zips, and `summary.zip` collided with the `summary/` folder. For notebooks built before
  2026-10-17 deselect `summary.zip` (and `revcore_src/`) in the file picker; the build template now writes
  `results_bundle.zip` instead. Datasets are therefore made from small "publisher" notebooks
  (`tools/make_publisher.py`): each attaches a finished notebook's output, copies only `ckpt/` + `out/` (`cache/` +
  `out/` for the cache notebooks) and the small result files, and the dataset is created from the publisher's
  Output tab. Pushed for R01a, R02a, R02b, R02c_s1, R02c_s2, R07a, R07b (all ran to COMPLETE); push metadata only
  in the private folder.

- **D-035** STL-10 source and notebook-source rule. (1) F15 answered: the image-only public STL-10 copy has no
  labels; R01b uses the labelled binary release (303 MB, `test_X.bin` / `test_y.bin`), and the preflight now rejects a
  copy without labels in the first minute. R01c re-ran only the style-pool job with that copy as a proof on real
  data (7,200 images, 800 per shared class, AdaIN weights fetched). (2) Kaggle accepts another notebook's output as
  an input (`kernel_sources`) only if that notebook's **latest run completed**; a run that ended in ERROR is rejected
  with "not valid kernel sources". So R01b is re-run in full (7 jobs, ~3.5 h CPU) rather than merged with R01c, and the
  cache-ext publisher takes R01b only.
- **D-036** Working tree hygiene: another session was editing `revcore` (S03) while this one built notebooks. Notebooks
  must be built from committed sources only; when the tree is dirty, build from a `git archive HEAD` export and check
  the embedded sha equals the committed `bundle_sha`.

- **D-037** Bank numerics. The bank forward pass is **fp32** (AMP only if a bank job sets `amp`), logits are stored as
  float16 and the argmax of the fp32 logits is stored next to them as `pred` (int8 [K,N]); accuracies are computed from
  `pred`. Reason: X1 acceptance check 3 compares the bank with the v1 baseline to 0.01 points = one test image, and an
  fp16 round trip can tie or flip near-equal top-2 logits by a few images; AMP would flip some more. Cost: AMP would
  save roughly 40 % of the bank GPU time (R03 + R07c projection 13.3 h -> 8.0 h); switch with `amp: true` in the manifest only
  with a D-entry that drops the exactness check. Normalisation stays on the device (`normalize_batch`), the same
  arithmetic R00's JPEG gate already matched bit for bit.
- **D-038** Noise keys. Additive low-light uses the v1 key `deterministic_rng('low_light', image_idx, B, S, seed)` with
  per-image indices = CIFAR-10 test index and **seed 0** (the F1 default; recorded in every file's meta, so the
  condition ids stay as in CONDITIONS). Poisson-Gaussian (X12) is `corruptions.poisson_gaussian`: sRGB -> linear,
  `Poisson(a*B*x_lin)/a + N(0, 0.01^2)`, optional gain `/B`, clip, linear -> sRGB, in float64; key
  `deterministic_rng('pg', idx, B, a, gain, 0)` with B a float and a, gain ints.
- **D-039** The bank of the eight X7 long scratch models is its own notebook **R07c** (3 bank jobs, core profile)
  instead of extra jobs in the finished R07b (amends D-031 (1)): re-running R07b with a new revcore would have mixed two
  `revcore_sha` values in one notebook and validate/ingest flag that. Inputs are `tlcnn-final-r07a` and `tlcnn-out-R07b`.
- **D-040** Bank SMOKE semantics (extends D-020): the first two models of a job (a missing checkpoint becomes a loudly
  announced random initialisation), only those conditions of the profile that need no external data (clean, val,
  motion blur, one JPEG@128, one JPEG@32, one WebP, one MJPEG container when ffmpeg exists, one low-light, one
  Poisson-Gaussian, one low-pass, one high-pass), with their bitstream caches built in-process from the 64-image
  synthetic CIFAR; the preflight in SMOKE asks only for CIFAR-10 and the (stand-in) checkpoints. The external kinds
  (CIFAR-10-C, OOD sets, ExDark, C-bar, CIFAR-10.1) are exercised by `tests/test_evalbank.py` on synthetic fixtures.
- **D-041** Metric definitions (differences from v1 in bold): ECE-15 equal-width with the **last bin closed** (v1 dropped
  confidence exactly 1.0; `v1_compat=True` reproduces v1); adaptive ECE-15 with equal-mass bins; debiased L2-ECE = sqrt of
  the clipped Kumar-Liang-Ma estimator on 15 equal-mass bins; AURC = mean over k of the error rate among the k most
  confident; **FPR@95TPR threshold = the 5th percentile ('lower') of that model's own ID scores, applied to every OOD set**
  (the spec text says "95th percentile of the ID score" for a 95 % TPR, i.e. 95 % of ID accepted); temperature = L-BFGS-B
  on log T; ts_oracle / ts_loco use the fixed halves `deterministic_rng('ts_split', 0)` and evaluate H2 with the T fitted on
  H1 and vice versa; mCE = mean over corruptions of (1 - mean accuracy over severities); both relative-mCE definitions are
  returned.
- **D-042** MC dropout (X11): only the Dropout modules are stochastic (BatchNorm stays in eval mode). MobileNetV3 has its
  only dropout in the classifier, so the trunk (features + avgpool) is computed once per batch and only the classifier is
  repeated 20 times (exactly torchvision's forward; a test compares it with the full forward under the same seed). Other
  architectures have no active Dropout (defect B4): the engine raises instead of returning a copy of the deterministic
  output. The seed is a function of the condition id.
- **D-043** Budget gate method. `tools/budget.py` takes finished notebooks from their job wall times, the bank notebooks
  from a per-condition model (max of loader time at the measured 1.78k img/s and K x n / forward throughput, forward
  throughput = R00 synthetic 128 px training rate x 3 / 1.75 for fp32), and the notebooks without a manifest from
  SCHEDULE rescaled by the measured/provisional epoch time of their architecture mix (R00: 75 s per epoch for mnv3 and
  shuf, 80 s for mvit, versus the provisional 50 / 40 / 100 s). The two bank assumptions (forward = train/3, fp32 =
  AMP/1.75) are not measured by R00; the first R03 run's `bank_timing.csv` replaces them.

- **D-044** S04 layout. The X6 blocks of SCHEDULE are grouped by architecture into eleven notebooks instead of seven so they run in
  parallel on different accounts and fit the time guard: R04a GTSRB (3 archs), R04b/c/d Food-disjoint (mvit / mnv3 / shuf), R05a/b/c
  Tiny-IN A->B (mnv3 / mvit / shuf), R06a/d Tiny-IN-200 (mnv3 / shuf), R06b (mvit seeds 42, 123), R06c (mvit seed 2026). R05b is
  independent of R05a (it pre-trains its own MobileViT on A). The Tiny-IN-200 notebooks run with a 10.5 h time guard (projected 9.5 h).
- **D-045** X6 protocol choices made by S04. (1) A-pretrained transfer: mnv3 transfer seeds {123, 1} start from the seed-123
  pre-training on A, {42, 2026, 0} from seed 42; shuf and mvit have one pre-training (seed 42). (2) X6c seed 42 is retrained, not imported
  from the v1 E1 checkpoints (one recipe; no dependency on the v1 files). (3) Tiny-IN sets (30 epochs, 200 / 100 classes) hold out a random
  10 % of the train images for validation (RandomState(42)); `tb` / `ti` are tested on the official validation images of their classes;
  `ta` has no test set. (4) `base` means 12 epochs for gt / fd / tb and 30 for ta / ti (dataset definition; the schema enforces it).
  (5) Food-disjoint is trained and evaluated at 224 px (Resize 256 -> CenterCrop 224), everything else at 128 px.
- **D-046** X6 evaluation. "Native" conditions (jpegN, webpN, mjpegN) start from the image FILE at its native size, round-trip it through
  the codec and then apply the eval geometry; "jpegR" applies Pillow JPEG to the eval-geometry (train-resolution) image; low-light and
  Poisson-Gaussian use the keyed per-image noise on the eval-geometry image (position = test index). The MJPEG round trip is one ffmpeg
  process per image (about 60 img/s); the 224 px Food conditions are loader-bound. C-style conditions read the cached PNG subsets of
  R01b/f/g (gt, fd; 1,000 stratified test images); Tiny-IN-C cells are restricted to the target classes with a stratified subset of 1,000.
  Models of one bank job share one dataset; the stored argmax is int16 when there are more than 127 classes.

- **D-047** Failure handling after R06c (2026-10-21). (1) The public Tiny-ImageNet-C copy nests its corruption folders one level
  down; `XferSources.tinc_root` finds the folder holding them. (2) The preflight of every bank notebook now checks all evaluation
  inputs (every test file, the cached C-style cells, all 75 Tiny-ImageNet-C cells for each target class) before any training, so
  a layout problem fails in the first minute. (3) Generated notebooks end COMPLETE even when a job failed: the failure goes to
  `FAILED_JOBS.txt`, the run log and the job's `error.txt`; only an R00 gate failure still fails the run. Reason: an errored
  run cannot be attached as an input of another notebook (its trained models were stuck behind a failed bank job). `validate.py`
  reports `FAILED_JOBS.txt`; a resumed run built from fixed sources declares its second `revcore_sha` in `results/raw/<nb>/sha_note.txt`.
  Resuming a stopped or partly failed notebook = re-push with its own earlier output as `kernel_sources` (runner skips done jobs).
- **D-048** AWS is an additional compute source (EC2 spot, g4dn T4), described in CLAUDE.md section 7 and ARCHITECTURE section 8.
  Facts from the read-only discovery (private): region us-east-1; G/VT spot quota 4 vCPU (one g4dn.xlarge), On-Demand G/VT quota 0
  (spot only), Standard spot quota 32 vCPU; spot g4dn.xlarge 0.29-0.35 USD/h, g4dn.2xlarge 0.27-0.35 USD/h, on-demand 0.526 USD/h;
  DLAMI "Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.11 (Ubuntu 24.04)" matches Kaggle's torch 2.11.
- **D-049** Instance choice. Default g4dn.xlarge spot; g4dn.2xlarge costs about the same per hour and gives 8 vCPU for the loader-bound
  pipeline, so it is chosen if the measured R00 images/s ratio is >= 1.25 (SCHEDULE section 6). Concurrency is the vCPU quota divided
  by the instance vCPUs (now 1); a quota increase is requested in the console before any parallel AWS plan.
- **D-050** Spot handling and teardown. Interruptions are acceptable because the runner resumes: a watchdog polls IMDSv2 for the
  interruption notice, syncs `out/`, `ckpt/`, `bank/` to S3 every 5 minutes and immediately on a notice; instances terminate on
  shutdown and after the final sync, with a hard max-runtime guard; every resource is tagged `Project=tlcnn-revision` and
  `teardown.sh --check` runs at the end of each AWS session and in S15.
- **D-051** Environment parity. The same `.ipynb` runs headless on the instance with the Kaggle directory layout mirrored; a venv pins
  the Kaggle library versions where the AMI differs; result rows carry `compute_env`, `instance_type`, `env_id`. The R00 gate and the
  determinism check must pass on AWS before an AWS training result counts. The loader worker count is a launch setting and changes the
  augmentation random stream (seed_worker), so numbers across environments are comparable statistically, not bit for bit.
  Pairing rule: pretrained and scratch runs of one arch and seed are never split across environments.
- **D-052** Cost control. Cap = 80 % of the credit; AWS Budgets alerts at 50/80/95 %; every launch prints its estimated cost and
  needs an explicit "go"; `_private/aws/cost_log.csv` (date, notebook, instance type, hours, spot price, estimated USD, actual USD
  after the Cost Explorer lag) and a remaining-credit line in PROGRESS section 7. The discovery user cannot read Cost Explorer.
- **D-053** Storage and data. One private bucket (public access blocked, encrypted, lifecycle expiry) with prefixes data/, weights/,
  caches/, out/<Rxx>/, ckpt/, bank/, logs/; gp3 root volume per notebook, deleted on termination; inputs reach instances through S3
  and a bucket-limited instance profile, never through Kaggle credentials. Allocation rule: AWS for long shards at risk of the
  session limit, notebooks that consume many large upstream outputs (R08c, R10, R12b, banks) and anything blocked by quota;
  Kaggle where the free quota suffices.

- **D-054** S05 interventions are `train` jobs (c10, regime `pre`, 12 epochs, base recipe) with `start_ckpt` = the CIFAR-fine-tuned
  pretrained model of the same arch and seed and ONE `intervention` key (reinit_first/last/only, freeze_first, lr_mult {first, mult},
  shrink_perturb {first}, transplant_from {first, model}); the model-id variant is derived (reinitF{k}, reinitL{k}, reinitO{i},
  freezeF{k}, lrx{m}, shrink, transplant) and validated. Shrink-perturb uses tag 'shrink' of the D-007 fresh model, lambda 0.5,
  scale 0.01, parameters only (BN statistics stay and are re-estimated). Frozen stages are pinned to eval mode by an instance-level
  `train` override; the optimiser sees trainable parameters only. LR multipliers scale each group's one-cycle peak. The per-epoch
  trajectory is not logged for these runs (the `ladder` bank measures them). One `ladder` bank follows each (arch, seed) group.
- **D-055** R08c is two manifests (D-044 style): `R08c_s1` probes + JPEG fine-tuning/CKA, `R08c_s2` stitching, because the budget model put
  one notebook at ~12.8 h. S05 builds 6 notebooks, not 5. Projected T4 hours: R08a_s1 9.5 (guard 10.5), R08a_s2 7.5, R08b_s1 7.9
  (guard 10.5), R08b_s2 5.7, R08c_s1 6.1, R08c_s2 6.7 (total ~43 h).
- **D-056** Stitching (X8c): `Stitched` keeps deep copies of both donors, trains only 1x1 conv + BN (2 epochs, base recipe, best-val),
  and its checkpoint stores the whole state (`kind: stitched`, `cut`, `front_nc`) so the bank rebuilds it without the donors. Model id
  `c10__<arch>__stch__s<back seed>__F<front><back>c<cut>` (donor tag = regime+seed, `raw` = raw ImageNet backbone). Pairs per seed s
  (partner s' = next seed cyclically in 42,123,2026): F scr_s/B pre_s; F pre_s/B scr_s; F pre_s/B pre_s'; F scr_s/B scr_s'; F raw/B scr_s.
  120 models, one `stitch` bank per (arch, cut).
- **D-057** Probe definitions (X8d/X8f). Layers = stage outputs (+ every Conv2d of mnv3, 65 layers; shuf 5; mvit 7), depth = hook-firing
  order normalised to [0,1]. RΔ reported as the mean of per-image ratios and as the set-level ratio. CKA = debiased linear CKA (unbiased
  HSIC), Gram matrices in float64 on the GPU, layers processed in storage groups of <= 1.5 GB. Gratings: 0.5 + 0.25 sin(2 pi f (x cos t +
  y sin t)/128 + phase), 8 orientations x 4 phases; response = mean |activation| minus the mid-grey value; HFI uses responses clipped at 0
  (f >= 16 over all f). Probe images: keyed stratified 2,000 test images (seed 0); X8f uses 2,000 validation images. Layers with
  activation variance < 1e-8 are flagged `low_variance` and excluded from the summary.
- **D-058** Hygiene found while verifying S05: (1) `best_state_of` evaluated `ckpt['model']` eagerly and failed on slim/stitched files; now lazy.
  (2) The resume import copied every checkpoint of every attached input into the output; with X1 outputs attached that would duplicate
  the X1 models in each R08 output and make `find_checkpoint` ambiguous for later consumers. It now copies only checkpoints of models
  the notebook's own jobs produce (final, `__run`, `__ep<N>`, gate files), which preserves the earlier resume behaviour.

- **D-059** R08c shard 1 first run: the three `cka_jpeg` probe jobs failed after their first model. `probes.cka_layers` kept the activation variance only for
  the first group of layers (`if gi == 0`), and the SMOKE inputs always fit one group, so no test saw it. Fixed (variance of every group; test
  with several groups; `dry_check` asserts it). The 18 other jobs of that run do not touch this code. The three jobs are re-run as
  manifest `R08c_s1b` (same job ids, own output attached so nothing else runs), embedded sha 2eee11628784; the other five R08 notebooks keep sha
  da3cbdb7f4e1, whose code paths do not include `cka_layers`. Declare the mixture in `results/raw/R08c_s1/sha_note.txt` when the re-run is ingested.
- **D-060** Stitching result (X8c, 120 models): a freshly initialised 1x1 conv + BN trained for 2 epochs does not always bridge the two
  representations. Mean test accuracy 50-70 % against ~90 % for the full models; 11 networks fall below 20 % (all cut points and architectures, almost all with an
  ImageNet-pretrained back half; scratch backs and raw-ImageNet fronts stitch to 47-72 %). This is the design (spec fixes the stitch layer and 2 epochs), so
  nothing is re-run; the analysis must control for stitched clean accuracy / stitching penalty as X8c says and report the weak cells. `validate.py`
  lists them as information (`weak_stitches_below_20pct`). NaN CKA (squeeze-excite gates of mnv3: self-HSIC <= 0) and NaN HFI (no response above
  the grey baseline) are defined results and allowed.

- **D-061** S06 augmentation (X10). (1) Policies live in `revcore/augment.py`, applied to the PIL image after Resize / RandomResizedCrop / HFlip / ColorJitter and before normalisation (on top of the base recipe); AugMix and PixMix follow the official magnitudes and mixing procedure; photometric policies call the evaluation functions (`corruptions.jpeg`, `fft_filter`, the cache's WebP encoder). (2) AugMix / augmix_photo train with one forward pass over the concatenated [clean, aug1, aug2] batch and loss CE(clean) + 12 x JSD (`train._run_epoch_train_jsd`); selection stays best validation accuracy. (3) A policy run is a `train` job with `aug` = the policy and `variant` = the policy name; model id `c10__<arch>__<pre|scr>__s<seed>__<policy>`; no trajectory logging, each notebook ends with `aug` banks over its own models. (4) X10 = 84 runs in eight notebooks (R09a 4 shards, R09b 4 shards; SESSIONS said 7). (5) Whole-pixel translations use nearest sampling (equal to bilinear for integer offsets, tested) and brightness noise comes from torch's generator (as in v1) for loader speed. (6) The R09 notebooks use 4 loader workers (measured ~20 % faster than 2-3 on the 4-vCPU Kaggle machine); the worker count changes the augmentation random stream, not the distribution (D-051), so these runs are comparable to X1 statistically. (7) Measured on a T4 (check run, 4 workers): AugMix epoch ~175 s, augmix_photo ~230 s, PixMix ~80 s, photo ~75 s, base ~60 s; peak GPU memory <= 6 GB (MobileViT AugMix). Loader cost factors measured locally are in `results/merged/aug_cost_w2.csv`.

- **D-062** S07 (X13, X14). (1) Step-matched data efficiency: `train` jobs take `subset_n`, `steps` (2,112) and `subset_mode`; the subset is the stratified draw of `data.stratified_subset` (subset seed 42, from the 45,000-image training split, the same for both regimes and every seed); epochs = ceil(2112 / ceil(n/256)) (500 -> 1,056, 2,250 -> 235, 10,000 -> 53); one-cycle over the total steps; the last partial batch is kept (no drop_last). Variants `dn<n>` (plus `ps<pre-training seed>` for a transfer source) and `v1de` (the v1 protocol: first 2,250 images, 8 epochs, drop_last). (2) **Deviation, for speed:** these runs validate and checkpoint every ceil(epochs/12) epochs (about every 176 steps, the cadence of the full recipe) and at the last epoch, not after each of up to 1,056 short epochs (validation alone would cost ~48 min for n = 500); best-validation selection therefore runs over ~12 validation points; skipped epochs store NaN in `trajectory.csv`. Persistent loader workers avoid a worker restart per epoch. (3) The optional sizes {1000, 5000} are not run (SCHEDULE r1). (4) Linear probe (X13a): penultimate pooled features (mnv3 576, shuf 1024, mvit 320) of the eval-mode network, fp32; standardised with the training features; full-batch L-BFGS multinomial logistic regression, 0.5 * lambda * ||W||^2 with lambda chosen on the 5,000 validation images from {1e-6 .. 1e-2} (ties to the larger); cells: clean train / val / test, JPEG q 5 / 10 / 30 (@128, the bank's caches) and two low-light cells. (5) X14 pre-training is a `pretrain` job on dataset `ti` (all 200 classes, 90/10 split, 30 epochs) with aug base / photo / photo_heldout and variant tinstd / tinphoto / tinphotoho (model id `ti__mnv3__scr__s<ps>__<variant>`); the CIFAR-10 transfer is a `train` job with `regime = init:<that id>` (regime code = the branch, variant `ps<ps>`; data efficiency `dn2250ps<ps>`), so the pre-training seed is in the model id. (6) R10 = three architecture shards, R11 = three shards (SESSIONS said two) so that each notebook stays near 7 h. (7) The all-class `ti` pre-training does not need the ext cache dataset (preflight no longer asks for it).

- **D-063** S08 (X9a, X9e, X16). (1) Heat maps: `fourier.py`; basis U_{i,j} = cos(2 pi (i y + j x) / 128) scaled to unit L2 (Yin et al.), x' = clip(x + eps r_c U), r_c = +-1 per image and channel keyed on (i, j, n_images) so every model and eps sees the same signs; images = the fixed class-stratified subset of the test set (`rawsets.test_subset`); fp32, all models of an architecture share each perturbed batch; `full` grid 31 x 31 (1,000 images, eps 4 / 8), `pilot` grid 7 x 7 (200 images, eps 1-16); bands low < 16, mid 16-40, high >= 40 cycles per image. R12a in two shards (mnv3 + shuf, mvit) instead of SCHEDULE's arch split because the measured cost is ~0.9 h per shard, not 5.5 h. (2) Cue-conflict: 100 content images per class of the 9 shared classes, 2 style draws (different class) from the STL-10 pool, alpha 0.5 and 1.0 = 3,600 stimuli stylised once at 256 px with the released AdaIN weights, downsampled to 128 (antialiased) and stored as uint8; scoring ImageNet-normalises the stimulus (fixes B8), 9-way decision with the frog logit masked, a pair counts only if the model gets the clean content image right (10-way), shape bias = shape / (shape + texture) with a keyed bootstrap CI (2,000 resamples) over kept pairs; the Eq. 4 proxy (mean acc of elastic + pixelate over mean acc of defocus + motion blur, 5 severities) is computed offline from the bank (`shapebias.eq4_from_metrics`). (3) Representation: `probes.cka_matrix` scores all model pairs from one Gram matrix per model and layer (same numbers as `cka_between_models`, tested); pairs per architecture = 5 pre-scr + 10 pre-pre + 10 scr-scr over ext5 on 2,000 test images; Davies-Bouldin of the penultimate embeddings on 5,000 test images, raw and on a 2-D t-SNE (PCA to 50, perplexity 30, seed 0). (4) Check run (Kaggle, 2026-11-01): perturbations become effective from eps 2-4 (mean error minus clean error at eps 1 / 2 / 4 / 8 / 16: mnv3 0.01 / 0.07 / 0.21 / 0.38 / 0.56); CKA of pre vs scr is clearly below the controls (mnv3 0.56 vs 0.94 pre-pre and 0.76 scr-scr); projected full jobs 0.56 / 0.29 / 0.95 h for the three architectures' heat maps.

- **D-064** (2026-11-11) Analysis jobs share the job type `a01` (bank-level image analysis): kinds `cells / ood / hboot` (A01), `curves_core / curves_ext / curves_codec / lowlight` (A02), `calibration` (A03) and `contrast` (A04 / A05 hierarchical intervals); only `what` and the optional `metrics` / `pairs` keys differ. Notebooks embed the revcore of their build, so the shas differ between the A01, A02, A03, contrast and re-bank notebooks (documented in REPRODUCIBILITY.md).
- **D-065** (2026-11-11) Hierarchical intervals for A04 / A05 (`revcore/a04jobs.py`, kind `contrast`): arms are lists of model ids paired by position (same fine-tuning seed), models are located per bank file across all attached datasets, accuracy comes from the stored argmax, one seed resample and one image resample per image set serve every metric and pair, B = 2,000 (secondary families, X2.5), percentile 95 % intervals of both arms and of the difference. For blocks with n = 3 seeds the per-seed paired test stays the primary significance statement, because a bootstrap over 3 seeds is optimistic (219 of 797 matched contrasts are significant only in the interval, 171 of them in the 3-seed ladders; 2 only per seed).
- **D-066** (2026-11-11) Bank collision: bank jobs of one architecture that are split per seed, per cut point or per profile write the same `bank/<arch>/<cond>.npz` files, so only the models of the last job survive in the output datasets (affects R04a MobileNetV3 / ShuffleNetV2, the R08a / R08b ladders, R08c stitching and R11; the metrics tables were ingested at the time and are unaffected). Repair: one bank job per architecture and profile, re-evaluated from the checkpoints (notebooks R14a-d, with the contrast job in the same notebook). R14a reproduces the ingested accuracies to 7e-6 points; re-evaluated stitched models differ by at most one image (0.01 points). Rule for any future bank: one job per architecture and profile.
- **D-067** (2026-11-11) Dataset visibility: an output dataset is private to its owner and the Kaggle CLI cannot share it (F10), so a notebook can attach only the datasets of its own account plus the ones shared with it. The contrast and re-bank notebooks therefore run per owner (`tools/make_S13b.py`, `tools/contrast_shares.json`); pairs whose models live in several accounts are listed in `tools/contrast_blocked.json` and wait for the human to share the listed datasets (done 2026-11-11: ten datasets shared, 0 pairs blocked afterwards). A model can live in several datasets (core and extended banks of one architecture): the generator attaches all of them.
- **D-068** (2026-11-11) F23 resolution: option `imagenet_native` (MobileViT raw ImageNet front and raw layer probes on un-normalised input) and the train variant `native`; no retraining of the MobileViT pipeline (fine-tuning absorbs the mismatch; the 3-seed control shows the headline results are insensitive).
- **D-069** (2026-11-11) Contrast planning after the dataset sharing and the validator tolerance for re-banks: (1) `make_S13b.py` takes owners and shares from files given on the command line (kept outside the repository) and places each pair in a part that sees every dataset holding its models; a model may live in several datasets (core and extended banks), all of which are attached; (2) a re-banked model evaluated again on a GPU can differ from its first evaluation by single images (4 of 3,420 cells, 0.01 points each in R14f), so `validate.py` allows 1e-3 for R14d and R14f (R14c: 0.0101) when comparing contrast arm means with the first-ingested metrics tables; (3) `audit.py` no longer lists contrast manifests as pending, because every contrast job now runs (alone or inside an R14 notebook); (4) for 3-seed blocks the per-seed paired test stays the primary significance statement, the hierarchical interval is reported beside it.

## E. Session log (append below; newest last)

<!-- template:
### YYYY-MM-DD — Sxx — <title>
- Done: ...
- Decisions: D-0xx ...
- Surprises / numbers: ...
- Blockers: ...
-->

### 2026-10-16 — S-DS — Dataset audit
- Done: audited dataset availability; `DATASETS_REQUIRED.md` (tracked); private notes and
  `_private/DATASET_ACTIONS.md`; upload metadata templates; verification script.
- Decisions: D-017, D-018, D-019.
- Surprises / numbers: (1) the CLI ignored `KAGGLE_CONFIG_DIR` (see D-017); (2) fragment
  hazards for S00's `find_input`: `tiny-imagenet` ⊂ `tiny-imagenet-c`; the v1 CIFAR-10 mount
  name lacks `cifar10` (`the-cifar-10-dataset`); the CIFAR-100 folder is `cifar100`;
  (3) phase0 = 18 `.pt` files confirmed; v1 Tiny-IN `e1-checkpoints` = 4 files, seed 42,
  MNv3+Shuffle only (no MobileViT); v1 e5/e6 checkpoint datasets were not found.
- Blockers: none. Remaining human work is in the private actions file.

### 2026-10-16 — S00 — Bootstrap: revcore, v1 port, tests, R00
- Done: `project/revision/` tree; `revcore` (config/find_input with aliases + exclusions, seeding,
  transforms, data, corruptions, models, checkpoint, train, evaluate, env, jobs, preflight, runner,
  jobtypes); tools (build_notebook, check_selfcontained, bundle_sha, ingest, validate, make_R00,
  extract_v1, smoke_env); 50 pytest tests green; `jobs/R00.jsonl` (34 jobs) and
  `notebooks/rev_R00.ipynb` built, `check_selfcontained` PASS; embedded sha
  `59601ef7787ae2e197b2d544d7e2cdb49f59fc2eaed8f2b052460d499ff90389`.
- Decisions: D-020 (smoke semantics), D-021 (cell order, failure handling), D-022 (R00 job set),
  D-023 (sha definition). F1 resolved (section A).
- Verified bit-identical to v1: seeding / `deterministic_rng`, jpeg q 1/5/50, motion_blur,
  low_light + low_light_batch (seeds 0, 42), fft_filter, eval + train transforms (same torch seed),
  split indices (5,000 / seed 42 on 50,000), scratch weights for all 3 archs under one seed, pretrained
  weights for all 3 archs via (v1 library download) == (revcore download path) == (exported-file path),
  and a 2-epoch ShuffleNetV2 training run (weights, losses, val acc) on CPU. Local versions:
  torch 2.13.0, torchvision 0.28.0, timm 1.0.28 (the param-count asserts fail loudly on drift).
- Surprises: (1) **resume is not bit-identical in v1 either**: the DataLoader shuffle generator is
  re-created from its seed on restart, so a run interrupted and resumed follows a different batch order
  than an uninterrupted run (state, optimiser, scheduler and global RNG are restored correctly). Kept
  as is (v1 semantics); determinism claims (X15) apply to uninterrupted jobs, and R00's determinism
  jobs are uninterrupted by design. (2) The v1 core block's dataset-mount resolver names dataset owners,
  so `tests/_v1_core_block.py` is generated without it (and without `import_upstream_checkpoints`).
  (3) The v1 notebooks have no stored outputs and phase0's `train_model` returns the best-val weights
  but the on-disk checkpoint keeps them under `best_model` (last-epoch weights under `model`).
- Numbers worth remembering: smoke run of the R00 notebook (CPU, 6 jobs) takes about 1 minute;
  CPU mnv3 fwd+bwd at 224 px batch 256 takes about 30 s (why smoke timing uses batch 32).
- Blockers: none. R00 pushed via the CLI at the end of S00 (GPU T4, internet ON, inputs CIFAR-10 +
  phase0 checkpoints attached) and was running at wrap-up; next: fetch its output, publish `weights/` as
  `tlcnn-weights`, INGEST R00 (P04). S02 must wait for the R00 gate.

### 2026-10-16 — S01 — Cache builders R01a / R01b
- Done: `revcore` codecs, cache, conditions (965 ids, all CONDITIONS profiles), thirdparty, adain, fractals,
  loaders for every external dataset, `build_cache` job type with 11 builders; manifests `R01a.jsonl` (7 jobs)
  and `R01b.jsonl` (7 jobs); both notebooks built, `check_selfcontained` PASS (sha `228623f60c6e...`); full
  pytest green (disk filled once mid-run; the affected tests were re-run and passed). Both notebooks pushed
  via the CLI at the end of the session (CPU, internet ON) and running.
- Decisions: D-025 to D-029.
- Surprises / numbers: (1) Pillow quality 1 and 2 give identical bitstreams (quantisation tables saturate), so the
  44-level JPEG grid has a duplicated first point; (2) libx265 repeats a ~2.3 KB SEI per all-intra frame unless
  `no-info=1` (D-026); (3) the official C-bar script never uses its seed and its code needs numpy < 1.24 aliases
  (D-025); (4) C-bar generation costs ~0.23 s/image for `sparkles`, ~6.6 CPU-h in total, ~1.7 h with 4 workers;
  (5) real Food-101 names give 11 excluded / 90 kept classes; a 200-class stand-in for Tiny-IN splits at d*=6
  (35 clusters); (6) AdaIN weights load strictly and stylise correctly (checked on natural images);
  (7) imagecorruptions / skimage `estimate_sigma` need PyWavelets (installed with `--no-deps` in R01b).
- Blockers: none. R01a / R01b outputs must be fetched, published as `tlcnn-cache-c10` / `tlcnn-cache-ext` and
  ingested (S09) before S02-S04 use the caches.

### 2026-10-16 — INGEST R00
- Done: fetched the R00 output with the CLI helper, `tools/ingest.py R00` (34/34 jobs, one revcore_sha
  `59601ef7...`), `tools/validate.py R00` -> PASS; small CSVs in `results/merged/R00_*.csv`.
- Gate: all 18 phase0 checkpoints reproduce `e0_baseline.csv` clean top-1, top-5 and JPEG-q5 with
  max |diff| = 1.4e-14 (bit-exact, GPU eval, tolerance was 0.01). The double evaluation is identical.
  Retraining mnv3 on the T4: pre s42 repeat 0 and 1 are bitwise identical (max weight diff 0.0) and
  both equal phase0 (clean 93.88, JPEG q5 46.04, best val 93.92); scr s42 repeat 0 equals phase0
  (clean 81.56, JPEG q5 68.99, best val 81.18). So uninterrupted training is fully reproducible on this stack.
- Environment (Kaggle, T4): torch 2.11.0+cu128, torchvision 0.26.0, timm 1.0.29, numpy 2.1.3, scipy 1.16.3,
  sklearn 1.6.1, Pillow 12.3.0 (libjpeg-turbo 6.2, webp 1.6.0), cv2 4.14.0, skimage 0.25.2, nltk 3.9.1 (wordnet
  present), ffmpeg 6.1.1 with mjpeg, libwebp, libx264 and libx265 encoders; 2 x T4 visible, driver 580.178.04.
  The param-count asserts passed, so these library versions give the v1 models. Local dev versions differ
  (torch 2.13, timm 1.0.28); numerical equality on CPU vs T4 is not needed, only the Kaggle runs count.
- Weights exported: mnv3 `torchvision:MobileNet_V3_Small_Weights.IMAGENET1K_V1`, shuf
  `torchvision:ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1`, mvit `timm:mobilevit_xxs.cvnets_in1k`; each exported
  file rebuilt the library-download model exactly (weights_check.csv). sha256 in `weights_manifest.json`.
- Timing: ~75 s per training epoch for all three archs (~15 min per 12-epoch run, versus the provisional
  10 / 8 / 20 min for mnv3 / shuf / mvit; the loader is the bottleneck at ~600 img/s with
  2 workers; synthetic 224 px mnv3 1574 img/s, mvit 496 img/s; Tiny-IN 64 to 128 mnv3 3615, shuf 5024, mvit
  1518 img/s. Whole R00 took 1.08 h of job time. The budget gate (S03) must use these.
- Blockers: none. Human step pending: publish `weights/` as the `tlcnn-weights` dataset.

### 2026-10-16 — S02 — Training engine, X1 / X7 manifests, notebooks
- Done: `revcore/trainjobs.py` (`train`, `import_ckpt`), epoch-callback extras in `train_model`, `stages()` /
  `head_module()` for all archs, preflight for weights and phase0, `tools/make_R02.py`; manifests R02a (17 jobs),
  R02b (17), R02c_s1 (11), R02c_s2 (6), R07a (6), R07b (2); 12 notebooks (6 + `_x2`), all `check_selfcontained`
  PASS, embedded sha `8a7cd5daf56abb485a1d7b6867ea2f8ff3e9dcad39fb7f4242e08a936493d2ff`. 25 new tests; full suite
  before the lane fix: 99 passed, 8 skipped; after: the runner/engine/build/config subset (50) passed.
- Decisions: D-030, D-031, D-032. F8 resolved.
- Surprises / numbers: (1) **S00 bug**: `assign_lanes` numbered lanes from 0 while lanes are selected 1..n, so
  `--gpus 2` ran only half the jobs on lane 1 and none on lane 2; caught by the `_x2` self-contained check and
  fixed (R00/R01 were single-lane, unaffected). (2) Projected times from R00 epoch times plus ~11 s/epoch of
  trajectory evaluation: R02a/b ~4.3 h, R02c ~2.6 + 1.9 h, R07a ~8.6 h (over the 8 h guard on one GPU), R07b
  ~3.1 h; S03's budget gate should look at R07a. (3) The local disk was 100 % full during the session (pytest and
  self-contained temp dirs run to ~1 GB); one check run crashed for that reason and was repeated.
- Blockers: none. After `tlcnn-weights` was published the six single-GPU notebooks (R02a, R02b, R02c_s1, R02c_s2,
  R07a, R07b) were pushed via the CLI and were running at wrap-up; the `_x2` variants are built but not pushed (F6
  quota question open). Next: fetch outputs, publish `tlcnn-out-R02a`, `-R02b`, `-R02c-s1`, `-R02c-s2`, `-R07a`,
  `-R07b`, INGEST each (S09).

### 2026-10-17 — INGEST R01a, R02a/b/c, R07a/b and R01b failure analysis
- Done: all seven finished outputs fetched (small files only) and ingested; `validate.py` PASS for R01a, R02a,
  R02b, R02c_s1, R02c_s2, R07b; R07a 5/6 (see below). Merged tables in `results/merged/` (models, trajectory,
  metrics). `validate.py` now accepts empty `start_ckpt` / `train_wall_s`.
- X1 acceptance (so far): 42 new base models all done; 18 imported phase0 models reproduce the v1 clean
  accuracy exactly (max |diff| 0.0); every new seed's best-val accuracy is within 2 SD of the phase0 mean (max |z|
  1.9, no outliers). New-seed clean test accuracy (mean over 7 seeds): mnv3 pre 93.92 / scr 80.67, shuf pre 89.33 /
  scr 62.68, mvit pre 94.69 / scr 80.03. JPEG-q5@128 (trajectory logger, final model): mnv3 50.5 / 69.6, shuf 18.0 /
  56.2, mvit 31.0 / 66.7 (pre / scr). Training wall time per 12-epoch run on a T4: ~950 s mnv3, ~1150 s mvit.
- X7 long runs (60 epochs, best-val model): mnv3 scr clean 86.0-86.7 (s42/123/2026), shuf scr 81.0-81.1 (s42/123),
  mvit scr 87.2-87.5 (s42/123). 5 of 6 R07a jobs finished; `shuf scr s2026 long60` stopped after epoch 48/60 at
  the 8 h guard (~4.9 ks per mnv3/shuf run, ~6 ks per mvit run). It needs a resume run with the R07a output attached.
- R01a: 7/7 jobs, F2 answered (MJPEG qscale 40/60/90/120 each lower the mean bpp by more than 2 %; bpp 0.346 /
  0.323 / 0.297 / 0.281 / 0.275 for q 31 / 40 / 60 / 90 / 120).
- R01b: version 1 failed in preflight (nested Tiny-IN folder, D-033). Version 3 ran 4 of 7 jobs (Tiny-IN split
  d*=6 with 38 clusters and 100/100 classes, Food-disjoint 90 classes, GTSRB 35,288/3,921/12,630, ExDark 2,853
  images) and failed 3: `ext_style` (STL-10 layout) and both `ext_cstyle` jobs (glass_blur / fog library
  incompatibilities). All fixed in code; R01b must be rebuilt, re-pushed and re-run.
- Blockers: R01b re-run (version 5 pushed 2026-10-17, labelled STL-10 attached, expected ~3.5 h) and then its publisher.
- R07a resume (2026-10-17): re-pushed with its own earlier output attached (same embedded sha as its first five jobs on
  purpose); `import_resume_state` carried the five finished checkpoints and the interrupted run's resume file into the
  new output, the sixth job resumed from epoch 48 and finished. Final long-run results (best-val model; clean test
  accuracy): mnv3 scr 86.15 / 86.04 / 86.68 (s123 / s2026 / s42), shuf scr 81.01 / 81.27 / 81.13 (s123 / s2026 /
  s42), best-val 52-60 epochs of 60. Note `train_wall_s` of the resumed job (994 s) covers only the epochs after the
  resume. A resumed run is not bit-identical to an uninterrupted one (S00 finding); X7 trajectories for that one
  model should be read with that in mind. Dataset naming (decision): the complete R07a checkpoints are published as
  `tlcnn-final-r07a`; the earlier `tlcnn-out-r07a` lacks the sixth model and must not be attached together with it
  (the new name avoids the substring `tlcnn-out-r07a`, so `find_input` cannot match both).

### 2026-10-17 — S03 — Logit-bank engine, metrics, R03 manifests, budget gate
- Done: `metrics.py` (full metric set), `condsets.py` (`make_dataset` for every condition kind except the X6 transfer
  sets, which S04 adds), `evalbank.py` (multi-model, resumable per condition, fp16 logits + fp32 argmax, MC dropout),
  `bankjobs.py` (`bank` job type), schema + preflight for it, `corruptions.poisson_gaussian`, `tools/make_R03.py`
  (R03a 3 jobs, R03b 2, R03c 2, R07c 3), `tools/budget.py`, bank validator in `tools/validate.py`. 7 notebooks built and
  `check_selfcontained` PASS (R03a, R03a_x2, R03b, R03b_x2, R03c_s1, R03c_s2, R07c; embedded sha 955451e925bb). 83 new
  tests (metrics 17, evalbank 39, bank jobs 27 incl. the validator and SMOKE runs through the runner) plus one build-tool
  regression test; the 114 earlier tests all pass.
- Decisions: D-037 to D-043.
- Surprises / numbers: (1) **build_notebook bug**: the embedded manifest of a shard was sharded a second time by the
  runner, so the single job of shard 2 of R03c was dropped (caught by the self-containment run, fixed, regression test).
  (2) Freshly initialised networks collapse to an input-independent constant output (activations ~1e-8), so the bank tests
  calibrate BatchNorm statistics on random images first; otherwise every comparison is trivially true. (3) The runner used
  to copy every `ckpt/*.pt` of the attached inputs into the working dir of any notebook; it now does so only for notebooks
  with training jobs (a bank notebook would have copied the inputs' checkpoints for nothing and put them into its output). (4) The R00 timing
  shows that evaluation is loader-bound (5.4 s per 10k images for every architecture, ~1.8k img/s with 2 workers), so a
  bank condition costs max(5.4 s, K x 10k / forward rate); with 20 models the GPU term dominates. Projection: R03a 3.25 h,
  R03b 2.1 h, R03c 6.8 h (shards 3.9 h + 2.3 h), R07c 1.1 h; all remaining work 173 h versus 149 h in SCHEDULE.
  (5) The F2 levels (MJPEG qscale 40-120) belong to the extended profile (R01a confirmed them): 208 conditions, 24 of them
  MJPEG (8 of those are the optional levels at two resolutions); the core profile has 185. (6) A concurrent session was changing the same branch (R01b rebuild,
  D-035/D-036); the S03 commits touch no file of theirs.
- Budget gate: **not resolved.** No quota number and no answer on the two-GPU cost were given. `results/merged/budget.csv`
  and `budget_reductions.csv` are written; nothing was reduced and the R03 notebooks were not pushed (r9 and r10 would change
  their manifests).
- Blockers: quota number (F16). Before the first R03 push the R02 output datasets must exist and the cache-ext dataset must
  hold the ExDark index (`exdark4_index.csv`, R01b).

### 2026-10-18 — S03 follow-up — pushes, R01b output loss, first bank result
- R01b (v5) finished 7/7 jobs (7.4 GB) but Kaggle kept no output files for it (`kernels files` lists one empty `_output_.zip`;
  the run wrote ~150k PNGs), so `tlcnn-cache-ext` held only the R01c style pool and the first R03 pushes failed in the
  preflight (`exdark4_index.csv` missing; the rest of their preflight was OK). Fix: R01d (the ExDark job alone, 3 min CPU)
  and the publisher re-pointed at R01c + R01d. **The Tiny-IN split, Food-disjoint, GTSRB and C-style caches of R01b are lost
  and must be rebuilt (in pieces) before S04.** Output-size/file-count limit suspected, not proven.
- R03c_s2 (MobileViT extended, 10 models x 208 conditions) ingested, `validate.py` PASS (sha 955451e925bb): 1.86 h wall on a
  T4 against 2.28 h projected; 29 s per condition (median) for K = 10, i.e. ~3.45k img/s per model fp32, ~25 % faster than the
  budget model assumed (so fp32 = AMP/1.32 for MobileViT; other archs untested, F17 stays open). Slowest conditions are
  x264/x265 (42 s, container decode) and low-light (39 s, keyed noise in two workers).
- validate.py: `bank_index.csv` and `bank_timing.csv` need only the identity columns they carry (no model_id / job_id).
- Gateway facts: a GPU account can hold two batch sessions at once ("Maximum batch GPU session count of 2"); re-pushing a
  notebook that is queued or running can cancel or duplicate the run.

### 2026-10-19 — S03 follow-up — second round of failures, R03c_s1 and R07c ingested
- Two more input problems found only on Kaggle and fixed in `revcore`: (1) `find_input('exdark')` also matched the folder
  `out/R01b__ext_exdark` inside `tlcnn-cache-ext` (ambiguous); (2) the re-hosted SVHN test file is named `test_32x32 (1).mat`
  (R03b died at condition 181 of 185 after 1.5 h). Both have regression tests. Notebooks R03a/b/c_s1/R07c were rebuilt
  (sha e3d6bd3eed7a); R03c_s2 keeps sha 955451e925bb (it evaluates neither dataset).
- R03c_s1 (MobileViT core, 20 models x 185 conditions, 2.81 h) and R07c (3 bank jobs, 0.9 h) ingested, `validate.py` PASS.
  Acceptance check 3 passed: the bank reproduces the v1 clean and JPEG-q5 accuracy of the six phase0 models to 0.01 points.
  Mean over the 10 seeds, clean / JPEG-q5@128: mvit pre 94.74 / 31.59, scr 80.08 / 65.98.
- validate.py: the label-based bank columns are allowed to be empty in the generic NaN check (OOD cells), r03() checks where.
- Process: a CLAUDE.md rule now requires pushing notebooks one at a time with a status check in between.

### 2026-10-19 — S03 closing — R03a and R03b ingested
- R03a (mnv3: core 20 x 185, extended 10 x 208, MC dropout 20 x 35; 2.07 h) and R03b (shuf: core and extended; 1.55 h) ingested,
  `validate.py` PASS, v1 baseline reproduced to 0.01 points for the phase0 models (acceptance check 3). All five R03/R07c bank
  notebooks are done: 28 jobs-worth of banks (3 archs x core + extended, MNv3 MC dropout, 8 long models).
- Means over the 10 seeds (clean / JPEG-q5@128, pretrained vs scratch): mnv3 93.94 / 50.01 vs 80.73 / 68.74; shuf 89.34 / 18.31 vs
  62.55 / 56.34; mvit 94.74 / 31.59 vs 80.08 / 65.98. MC dropout (mnv3, 35 corrupted/clean cells): mean acc 76.5 pre vs 64.7 scr,
  ECE-15 0.126 vs 0.104.
- Timing (answers F17): the bank is faster than projected: fp32 forward ~ AMP/1.04 (mnv3), /1.1 (shuf), /1.2 (mvit), so
  R03 + R07c took 9.0 h wall against 13.3 h projected. `tools/budget.py` now uses FP32_OVER_AMP = 1.15 and the measured rows;
  remaining projection 160 h (R04-R12, SCHEDULE rescaled). The quota gate (F16) is still open.

### 2026-10-26 — S05 — Layer-wise notebooks (R08a/b/c)
- Built: models.py interventions + Stitched, probes.py, layerwise.py (stitch, probe_layers, cka_ft), train/trainjobs wiring, manifests
  (make_S05.py), 6 notebooks, validator/budget/notebook metadata, tools/dry_check.py. Decisions D-054 to D-058.
- Verification (user rule: no GPU time to waste): (1) full test suite 291 passed / 15 skipped, 48 new tests in tests/test_layerwise.py;
  (2) check_selfcontained PASS on all six; (3) dry_check PASS on all six (every job shape run on its architecture, every
  (type, arch, kind) through the runner in SMOKE). The SMOKE run caught a real crash (bank could not load stitched checkpoints).
- Pushed 2026-10-26 after the user's explicit go (the standing rule for S05 is to ask first): all six, one at a time, each RUNNING after
  its push. Before pushing, inputs were checked on every account: each dataset readable by the account that runs the notebook
  (the one gap, a dataset one account cannot read, was avoided by assignment; the user can also grant access by hand or a dataset
  can be published), every needed checkpoint present in the attached datasets (3 / 2 / 9 / 3 / 30 / 18 for the six notebooks), and each
  notebook's own preflight run against a mount rebuilt from the real file listings (all pass; dropping a dataset makes it fail). No new
  datasets were needed: the starting models are the existing X1 outputs, so nothing is retrained. Account assignment and quota notes live in the private ledger.
- Open: the remaining weekly GPU quota cannot be read from the CLI (F16 stays open); the two long shards (~9.5 h, ~7.9 h) run with a 10.5 h
  guard and resume from their own output if stopped. Next human steps: watch the six runs; when each finishes download its output
  for INGEST (`tools/ingest.py R08a_s1 <dir>` etc., then `tools/validate.py`), publish the outputs through the publisher notebooks as
  `tlcnn-out-R08a-s1` ... `-R08c-s2`, verify each dataset once (dataset check), then S14 can use them.
- Needs: R08a/R08b attach the X1 outputs (R02a/b/c) for the starting models (and the scratch models for X8e); R08c_s1 and _s2 also
  attach tlcnn-weights (raw ImageNet) and R08c_s2 the c10 caches + CIFAR-10-C for the stitch banks.

### 2026-10-26 — INGEST R08a/b/c
- Outputs fetched from `results_bundle.zip` only (seconds; fetching the files one by one through the CLI was very slow; the user does not want
  checkpoints downloaded). R08a s1/s2, R08b s1/s2 and R08c s2 ingested + validated (PASS); R08c s1 18/21 (D-059), re-run pushed as R08c_s1b.
- Actual job wall time: R08a 17.1 h, R08b 12.2 h, R08c 8.4 h (projected 17.0 / 13.6 / 12.8). Banks are fast (0.1-0.3 h per seed group).
- Numbers worth keeping: JPEG fine-tuning (X8f) final clean test accuracy 94.1-94.8 % (mvit), ~90 % (shuf); minimum per-layer CKA to the original
  0.93-0.95 (mvit) and 0.96 (shuf), i.e. the 12-epoch JPEG fine-tune moves every layer only slightly (mnv3 not looked at). Stitching results need the penalty control (D-060).
- R08c_s1b (3 jobs, own output attached) completed and was ingested into R08c_s1: 21/21, validation PASS with the declared sha mixture. All six R08 notebooks are now ingested+validated.
- Nothing analysed here (S14 does the analysis). Budget table fixed: it now counts the finished S04/S05 notebooks (209.5 h used, 77.5 h projected remaining).

### 2026-10-26 — S06 — Augmentation notebooks (R09a/b)
- Built: `augment.py`, JSD loss, policy `train` jobs and validation, preflight for the fractal cache, `tools/make_S06.py` (8 manifests, 84 runs), `tools/make_R09chk.py`, `tools/measure_aug_cost.py`, `dry_check` support for policies, 63 tests in `tests/test_augment.py`. Decision D-061.
- Verification (user rule: nothing extra on the local machine, no GPU time to waste): unit and SMOKE tests (every policy through the runner), a static parse of every notebook cell, then a Kaggle check run (R09chk: 40 real optimiser steps per architecture and policy on real inputs, worker scaling, one condition of every `aug` family through the bank engine on all three architectures) which passed. The eight R09 notebooks share the same embedded sources (sha 254497b64f43) as that check. `check_selfcontained` was not run locally on these notebooks (the check run replaced it, at the user's request).
- Pushed 2026-10-26 on the user's instruction, one at a time; all eight running. Projected 40 T4-hours in total (AugMix is 3x more expensive than the plan assumed).
- Next: when each finishes, fetch `results_bundle.zip`, ingest as `R09a_s1` .. `R09b_s4`, publish outputs, S13 analyses X10.

### 2026-10-27 — S07 — Data efficiency, probes, prevention (R10, R11)
- Built: `data.subset_*`, `train_model(val_every)`, `linprobe.py` + job, `ti` pre-training with policies, c10 transfer from it, validator / budget / preflight support, `tools/make_S07.py` (6 manifests: R10 3 x 35 jobs, R11 18 + 18 + 10 jobs), `tools/make_R10chk.py` (Kaggle check), `tests/test_s07.py` (47 tests). Decision D-062. Projected T4 hours: R10 6.7 / 6.7 / 7.1, R11 7.1 / 7.1 / 3.7 (total ~38.4; SCHEDULE plan 32).
- Verification (no local notebook runs): unit tests and the whole pretrain -> transfer -> step-matched -> probes -> bank chain through the runner in SMOKE mode, a static parse of every notebook cell, then the Kaggle check run (the real handlers on real data with short epoch counts, also measuring the speed of the 1,056-epoch n = 500 run and of the 30-epoch pre-training).
- Found: a SMOKE-only fallback in `build_start_model` made an old test fail (moved to the c10 transfer path); `tests/test_train_engine.py::test_time_guard_stops_and_resume_completes` fails on the unchanged baseline too (its 36 ms budget is shorter than the runner start-up on this machine) -- not a regression, not fixed.
- Not pushed: the six S07 notebooks wait for the user's go (about 38 T4-hours).

### 2026-11-01 — S08 — Frequency, shape and representation notebooks (R12a/b)
- Built: `rawsets.py`, `fourier.py`, `shapebias.py`, `reprjobs.py`, `probes.cka_matrix`, job types `heatmap` / `cue_conflict` / `repr`, preflight / validate / budget support, `tools/make_S08.py` (R12a_s1 4 jobs, R12a_s2 2, R12b 7), `tools/make_R12chk.py`, `tests/test_s08.py` (25 tests). Decision D-063.
- Verification (no local notebook runs): unit tests (basis orthonormality, sweep vs a direct computation, normalisation path, CKA matrix vs pairwise, bootstrap), the five new job types through the runner in SMOKE mode, 170 existing tests of the touched modules, a static parse of every cell, then the Kaggle check run (real handlers on real data: preflight found the AdaIN weights, style pool and 18 X1 checkpoints; all jobs ran; all checks passed).
- Pushed 2026-11-01 on the user's go: R12a_s1, R12b, R12a_s2, all RUNNING. Projected ~2.5 h on a T4 in total (plan: 7.5 h).
- Next: ingest the three outputs (`tools/ingest.py R12a_s1 <dir>` ...), then the analysis sessions S10-S15 (CPU only).

### 2026-11-07 — S10 — Analysis A01 (X1, X2, X3)
- Done: `revcore/stats.py` + 27 tests, the `a01` job (cells / ood / hboot) and nine CPU notebooks (A01a/b/c x 3 shards, one per Kaggle account) pushed 2026-11-03, all `COMPLETE` with failed=0 and ingested; `validate.py` PASS x 9 (one sha 749d290cb501). `analysis/A01_core.py` writes `A01_core_metrics.csv` (10,920 rows), `A01_mce.csv`, `stats_A01.csv` (303 rows, X2 template with Holm per family, hier. CI, McNemar-Fisher, TOST, min detectable d_z), `A01_claim_coverage.csv` and five figures (PNG + PDF + data CSV in `results/figures/`).
- Surprises: (1) the cells check initially failed for mnv3 only because R03a's `metrics.csv` also holds the MC-dropout job (same model x condition keys); against the core job all 3,640 keys agree to 0.0 (validator fixed). (2) Pretraining RAISES mean ECE under corruption in every arch (see section C). (3) Pixelate: no equivalence claim is possible: mvit pretrained is significantly worse (+0.09 CE), mnv3 / shuf differences are not within the TOST margin.
- Blockers: none. Max-logit OOD scores are in the per-model table only (the hierarchical bootstrap covers MSP and energy).

### 2026-11-07 — S11 — Analysis A02 (X4, X5, X12)
- Done: new `a01` job kinds `curves_core / curves_ext / curves_codec / lowlight` (`revcore/a02jobs.py`; `Bank` takes a reference condition and the expected seeds), 12 CPU notebooks (A02a/b/c x 4 shards) pushed one account per architecture, all finished in under an hour with failed=0; ingested, `validate.py` PASS x 12 (point accuracies equal the R03 `metrics.csv`, replicate matrices present). `analysis/A02_photometric.py` writes `A02_jpeg_curves.csv`, `A02_crossover.csv` (+ method note), `A02_codec_curves.csv`, `A02_matched_bpp.csv`, `A02_v1_e9_explained.md`, `A02_lowlight.csv`, `A02_exdark_trend.csv` and four figures. New `stats.crossover_many` (vectorised, tested against the loop version).
- Surprises: (1) the v1 MJPEG 'contradiction' is an operating-point effect measured in distortion, not bit rate: q:v 31 has a LOWER bpp than PIL q5 but 5.9 dB higher PSNR; for shuf and mvit it still lies below the MJPEG crossover, for mnv3 it does not. (2) native-32 compression moves q* by a factor of 2-4 (mnv3 and mvit). (3) q* of 4:4:4 and OpenCV JPEG match the PIL 4:2:0 value.
- Note: `stats.py` gained `crossover_many` after the A02 notebooks were built, so the A02 embedded revcore_sha differs from the sha of the tree (the function is not used on Kaggle).

### 2026-11-07 — S12 — Analysis A03 (X7, X11)
- Done: `a01` kind `calibration` (`revcore/a03jobs.py`), notebooks A03a/b/c (one per architecture, one account each), finished in about 50 min with failed=0, ingested, `validate.py` PASS x 3 (uncalibrated rows equal `A01_core_metrics.csv` exactly; MC-dropout rows agree with the R03a bank to 2.5e-4 because the bank stores float16 probabilities). `analysis/A03_calibration.py` (`A03_calibration.csv`, `A03_gap_cells.csv`, `A03_remedies_summary.csv`, `A03_remedies_mcdrop.csv`, `A03_conf_wrong.csv`, `A03_reliability.csv`, 2 figures) and `analysis/A03_effective_robustness.py` (`A03_effective_robustness.csv`, `A03_er_summary.csv`, figure).
- Surprises: (1) the smoke test found a real bug (corruption names kept their `c10c_` prefix, so the leave-one-corruption-out lookup failed) before anything was pushed. (2) Calibration conclusions differ by architecture (section C). (3) Effective robustness is strongly negative at matched clean accuracy.
- Not done / caveats: the ER confidence intervals are seed-cluster bootstraps (trajectories carry accuracies only, no images); the mCE-based ER has no CI yet; the ensemble 'Holm-significant cells' count is not defined (one ensemble per regime).

### 2026-11-07 — S13 — Analysis A04 (X6, X10, X13, X14)
- Done: `analysis/_a04common.py` (derived per-model metrics for CIFAR-style and transfer-style banks, X2 paired contrast), `A04_generalisation.py` (GTSRB, Food-disjoint, Tiny-IN A -> B and Tiny-IN-200), `A04_augmentation.py` (X10 two-claim analysis), `A04_dataeff_prevention.py` (probes, step-matched data efficiency, prevention at source). Tables `stats_A04_*.csv`, `A04_*_means.csv`, `A04_crossover_transfer.csv`, `A04_probe.csv`, `A04_dataeff.csv`, `A04_prevention_variance.csv`; figures `A04_fig_*`.
- Surprises: (1) the claimed clean-accuracy cost of photometric pre-training is absent (−0.2 points, ns); (2) `photo` is worse than AugMix on the corruptions it did not train on; (3) the raw ImageNet probe already shows the low JPEG retention; (4) Food-disjoint at native resolution does not reproduce the absolute deficit for mnv3 / shuf.
- Limits: every block here has 3 fine-tuning seeds (5 for the Tiny-IN A -> B mnv3 / shuf blocks): the exact Wilcoxon test is not informative and the BCa interval is of little value (flagged in the tables); the tests are paired t on per-seed values, not the hierarchical image-level bootstrap (no image-level job was run for the transfer / augmentation banks). The prevention result rests on 2 pre-training seeds.

### 2026-11-11 — Gap closure: hierarchical intervals, offline gaps, MobileViT normalisation, cache builders
- Done: R01c and R01d ingested (R01f / R01g kept only `cache_meta.csv` on Kaggle: nothing more to ingest). Offline gaps: `A01_per_seed_*.csv` (S10 step 2), transfer-bank calibration and codec subsets (`stats_A04_transfer_extras.csv`), the Eq. 4 proxy check and the convergence-verdict table (`A05_proxy_correlation.csv`, `A05_convergence_verdict.csv`: verdict 'partly' for all three architectures), the mCE effective-robustness intervals. Hierarchical intervals: `revcore/a04jobs.py` + 19 CPU contrast notebooks (C_*) + 4 GPU re-bank notebooks (R14a-d); the contrast outputs reproduce the ingested metrics tables (CPU runs to 1e-5, R14 to 7e-6 points, stitching within one image). F23: R13a (raw front stitching + raw probes on native input) and R13b (3-seed control) ingested.
- Findings: (1) the R08 / R04a / R11 logit banks were incomplete because per-seed bank jobs overwrote each other (D-066); (2) output datasets are private per account, which blocks the cross-owner pairs (D-067); (3) MobileViT's raw ImageNet front is as JPEG-fragile as the pretrained models once the input is native, so the deficit is inherited from the ImageNet features; (4) the v1 texture proxy is not valid.
- Continuation (same day, after the human shared ten datasets): `tools/make_S13b.py` re-planned all 178 contrast pairs with the shares (0 blocked; a model can live in several datasets, so the generator attaches all of them); the prevention block was split into a full-protocol job and an n = 2,250 job. Ran and ingested C_aug_mnv3 (13 pairs), C_aug_shuf_p2 (12), C_aug_mvit (8; a first run failed its preflight because the core and extended banks of one model sit in two datasets), then the re-banks R14e (MobileNetV3 ladder, 68 models, 53 pairs) and R14f (prevention, 30 models, 14 pairs, about 3.5 h on the GPU). All validate; the hierarchical merge now holds 1,153 contrasts (generalisation 195, augmentation 374, data efficiency 45, ladders 375, prevention 98, stitching 66), 797 matched to per-seed tests: 576 agree on significance, 219 only in the interval (171 in the 3-seed ladders), 2 only per seed, sign agrees in all 797. Audit PASS (99 of 99 notebooks validate, 895 manifest jobs, 0 missing); evidence digests, `REPRODUCIBILITY.md` and the release manifest regenerated; identifier scan clean.
- Surprise: R14f's arm means differ from the first-ingested tables in 4 of 3,420 comparable cells, each by 0.01 points (one image of 10,000): GPU non-determinism of a re-bank, not a data error (validator tolerance 1e-3 for R14d and R14f, D-069).
- Pending: nothing on the compute side. Open items are the human's: dataset URLs / licences / checksums, sizes and checksums of the Kaggle-hosted archives, Zenodo archives, the push to the remote, the manuscript; the AWS sessions stay optional (nothing left to run).

### 2026-11-07 — S15 — Final audit, reproducibility pack, evidence digests (X15)
- Done: `tools/audit.py` (AUDIT PASS: 829 manifest jobs, 768 with done.json, 0 missing outside the documented exceptions R01b-R01g and the three check notebooks; `validate.py` PASS for 72 / 72 ingested notebooks; 50 analysis outputs newer than their scripts and inputs; 40 REVIEWER_MAP rows with an evidence file; `seed_counts.csv` (308 blocks, every block below 3 seeds has a design reason); `sha_per_notebook.csv` (9 notebooks with more than one sha, all declared)). `REPRODUCIBILITY.md` and `checkpoint_identities.csv` (`tools/make_reproducibility.py`), `results/evidence/<ID>.md` for all 36 digests + `INDEX.md` (`tools/make_evidence.py`, backing CSV rows read at generation time), `release/MANIFEST.md` + `files.sha256` (`tools/make_release_manifest.py`).
- Findings of the audit worth keeping: (1) the notebooks ran in four different Kaggle environments (Pillow 12.3.0 in 24 notebooks, 13.0.0 in 48; timm 1.0.29 / 1.0.30; two Python patch versions); the JPEG / codec test conditions come from the R01a caches, so evaluation does not depend on it, but the training-time `photo` augmentation of R09 / R11 used the Pillow of its own notebook and no encoder-difference check was made (flagged in REPRODUCIBILITY.md). (2) Training runs under mixed precision (autocast + GradScaler); bank evaluation is fp32. (3) 883 model records (451 trained, 294 epoch snapshots, 120 stitched, 18 imported phase0), every one with a recorded checkpoint sha256. (4) The R01b-R01g cache builders have no ingested output (published as the ext cache dataset and content-checked earlier).
- Not done: official URL / licence / checksum of every external dataset (not recorded in the repository; flagged in REPRODUCIBILITY.md for the human); sizes and checksums of the large Kaggle-hosted archives (the human records them at publication); the manuscript text (writing phase).

### 2026-11-07 — S14 — Analysis A05 (X8, X9, X16)
- Done: `analysis/A05_layerwise.py` (ladders with the k = 0 control, single-stage map, plasticity controls, stitching, per-layer pre vs scratch probes with Holm across layers, CKA under JPEG fine-tuning) and `analysis/A05_frequency_shape_repr.py` (Fourier sensitivity, band-pass retention, association, low-pass augmentation, cue-conflict shape bias, CKA / Davies-Bouldin / degradation slopes). Tables `A05_*.csv`, `stats_A05_*.csv`; figures `A05_fig_*`.
- Surprises: (1) re-initialising only the first 1-3 stages recovers (and for MobileNetV3 k = 3 exceeds) the scratch JPEG accuracy at a small clean-accuracy cost, but the per-layer divergence starts at the first layer and runs through the network; (2) low-pass augmentation does not remove the deficit although pretrained models are more low-pass sensitive; (3) the pooled correlation between low-pass sensitivity and JPEG drop disappears once clean accuracy and regime are partialled out.
- Not done / limits: the Eq. 4 texture proxy correlation (definition unavailable); per-layer and ladder tests use 2-5 seeds (Wilcoxon not informative, flagged); the CKA-under-JPEG-fine-tuning layers are all above the low-variance threshold (0 excluded rows); X8d band-sensitivity is reported with the same per-layer machinery. The convergence verdict table across X8a/b, X8c and X8d is in this entry: ladders (stages 1-3) and stitching (cuts >= 2 follow the front donor) point at the early-to-middle stages, the per-layer probes at every stage: they converge on 'early stages are sufficient', not on 'early stages are the only place'.

### 2026-11-03 — INGEST R11_s2, R11_s3, R12a, R12b + S09 sanity checks (S06-S08)
- R11 shards 2 / 3 (6.6 h, 3.8 h), R12a shards 1 / 2 and R12b ingested, `validate.py` PASS for all five. New `tools/sanity_s09.py` runs the template's step-3 checks (accuracy above chance, no all-identical logits, plus the S08 checks) over every R09-R12 notebook: PASS. Findings of the sanity run: (1) the only repeated logits in any `aug` bank are `clean_test` = `ll_add_b1.00_n0.00` (brightness 1.0 without noise IS the clean image), by design. (2) **Under the v1 data-efficiency protocol (first 2,250 images, 8 epochs = 64 steps) the three MobileNetV3 scratch models are collapsed input-independent predictors** (identical logits for clean, JPEG-q5 and JPEG-q10 images, 10.00 % accuracy), although their training accuracy was ~33 %: the "scratch at chance" result of v1 is an eval-mode collapse after too few steps (B10), not an inability to learn; the step-matched scratch runs reach 45.5 % at n = 500 and 61.8 % at n = 2,250 (MobileNetV3).
- `results_bundle.zip` contains CSV / JSON only: the 126 heat-map `.npz` files of R12a and the cue-conflict `cue_predictions.npz` / `cue_grid.png` were fetched separately with `--file-pattern` (small; no checkpoints) and ingested on top. `cue_pairs.csv` is a stimulus-design table without a model column; `validate.py` exempts it from the identity-column rule (like `import_check.csv`).
- Numbers worth keeping (means over the seeds, clean / JPEG-q5@128 test accuracy): X14 prevention, MobileNetV3 after Tiny-ImageNet-200 pre-training: tinstd 87.4 / 62.7 (ps42 63.1, ps123 62.2), tinphoto 87.3 / 68.0 (ps42 65.9, ps123 70.1), tinphotoho 88.0 / 64.3; step-matched n = 2,250 clean: tinstd 74.9, tinphoto 74.3, tinphotoho 75.3. X9a heat maps, mean error at eps 8 (pre / scr): mnv3 0.578 / 0.665, shuf 0.632 / 0.555, mvit 0.477 / 0.602. X9e shape bias (pre / scr): mnv3 0.886 / 0.848, mvit 0.890 / 0.843, shuf 0.851 / 0.807 (every pretrained arch above its scratch). X16 mean CKA over layers (pre-pre / scr-scr / pre-scr): mnv3 0.937 / 0.760 / 0.570, shuf 0.975 / 0.832 / 0.649, mvit 0.949 / 0.894 / 0.648.
- Nothing was analysed here (S10-S14 do the analysis).
- Publishers: all 23 not-yet-published outputs (R08a/b/c shards, R09a/b shards, R10, R11, R12a/b) were re-packaged by publisher notebooks on 2026-11-03 (kind `full` = ckpt + bank + out, kind `out` for R08c_s1, R12a, R12b; new kind `out` added to `make_publisher.py`); the R04-R06 publishers had run on 2026-10-26. Each publisher's log was read: PUBLISHER-OK, 9-537 files, 0.00-1.23 GB. The datasets are created by the human from the publishers' Output tabs.

## F. Open questions (resolve and strike through)

- ~~F13~~ **Answered (INGEST R00): yes, bit-exact (max diff 1.4e-14).** First real R00: does re-evaluating on a T4 reproduce `e0_baseline.csv` to 0.01 points? (the
  v1 values were produced on GPU; tolerance is exactly one test image). If not, S-FIX R00 decides
  between a tolerance change (documented) and investigating the device difference.
- ~~F14~~ **Answered:** `timm:mobilevit_xxs.cvnets_in1k` (timm 1.0.29). `weights_export` records the timm tag for mobilevit_xxs in `weights_manifest.json` (this is
  also F7); copy it into section A after R00 is ingested.

- F16 S03 budget gate: remaining GPU quota in hours and whether a two-GPU session costs extra quota (also F6). Needed for `python tools/budget.py --available <h> --two-gpu yes|no|unknown`; until then nothing is reduced and R03 is not pushed.
- ~~F17~~ **Answered (R03 runs, 2026-10-19):** fp32 is within 4-20 % of AMP speed; the assumption was too pessimistic. Earlier text: the bank's forward-throughput assumptions (forward = train/3, fp32 = AMP/1.75) are untested; the first R03a run's `bank_timing.csv` gives the real seconds per condition. If it is >30 % slower than the projection, re-run `tools/budget.py`.
- F18 AWS: remaining credit, its expiry and which services it covers (spot EC2, EBS, S3, data transfer) are visible only in the Billing
  console: the human fills PROGRESS section 7. F19 AWS: the CLI user lacks `ec2:RunInstances` (dry-run UnauthorizedOperation), Cost
  Explorer and quota-request history; S-AWS needs a setup identity with create rights and Cost Explorer enabled by the account owner.
  F20 AWS: file the G/VT spot quota increase (4 -> 16 vCPU suggested). F21 AWS: read the AMI's driver / CUDA version on the first
  instance and compare with Kaggle's cu128; pin the pip versions in the venv. F22 region: us-east-1 (cheapest zone in the last 7 days: 1f).
- ~~F23~~ **Resolved 2026-11-11 (R13a / R13b):** the raw-ImageNet MobileViT parts (type-5 stitching front, raw layer probes) were re-run on the weights' native [0,1] input (`imagenet_native`), and a 3-seed control fine-tuned the pretrained model on native input: clean / mCE / ECE equivalent to the normalised models, JPEG q5 −3.6 (p = 0.14); the rest of the MobileViT results are unchanged (see section C). Earlier note: F23 MobileViT normalisation: the timm `mobilevit_xxs.cvnets_in1k` weights were trained on un-normalised [0,1] input (pretrained cfg mean 0, std 1), while the frozen recipe normalises every model with the ImageNet statistics. Fine-tuning absorbs the mismatch, but a FROZEN raw-ImageNet MobileViT probe is hurt by it (linear probe 41.6 % clean test vs 85.2 % for MobileNetV3). R10_s3 therefore also runs `imnet_raw_native` (the same weights on [0,1] input); the analysis must report both and say which one is the "raw representation" for MobileViT. The layer-wise probes of R08c (raw `imagenet` model) used the normalised input as well.
- F24 (S07 check run) Tiny-ImageNet read speed: the first epoch over the Tiny-ImageNet files on a fresh Kaggle machine took 2,281 s (R06a run 2: 7,030 s), the warm epochs ~241 s (2 workers, 373 img/s). Budget model now adds a one-off 2,300 s per Tiny-IN notebook and uses 450 img/s with 4 workers; R11 shards are projected at 8.9 / 8.9 / 5.0 h (up to ~10 h if the cold epoch is as slow as in R06a).
- F11 S00: `find_input` must support exclusion/alias lists (see DATASETS_REQUIRED N1).
- ~~F15~~ **Answered (2026-10-17):** the image-only copy has no labels; use the labelled binary release (D-035). Earlier note: the public STL-10 copy is flat PNG folders (`train_images` 5,000, `test_images` 8,000, `unlabeled_images`)
  and the file listing showed no label file in its first 205 pages. The class labels needed for the shared-9 style
  pool must come from somewhere: check whether this copy ships a test-label CSV (the loader now looks for one and
  fails with a listing otherwise), else pick another STL-10 copy with labels (binary release) and update
  DATASETS_REQUIRED.
- F12 R01b (partly answered 2026-10-17: Tiny-IN has a nested duplicate folder, Food-101 is `food-101/food-101/`, GTSRB, ExDark, Tiny-IN split and Food loaders worked on the real data; Tiny-IN-C is not used by R01b): confirm Tiny-IN-C public mirror == v1 upload (file count per corruption/severity)
  and GTSRB/Food-101 internal layouts before writing loaders.

- ~~F1 Exact v1 low-light RNG key tuple and default eval seed?~~ **Answered (S00):** see section A.
- ~~F2~~ **Answered (R01a):** yes, each of qscale 40/60/90/120 lowers the mean bpp by more than 2 % (0.323 / 0.297 / 0.281 / 0.275 vs 0.346 at q 31). Does the Kaggle ffmpeg MJPEG encoder accept qscale > 31 with `-qmax` raised, and does
  bpp keep dropping? Record achieved bpp per setting. (S01/R01a)
- ~~F3~~ **Answered (R00 import check): libx265, libx264, libwebp, mjpeg all present in ffmpeg 6.1.1; R01a records its own check.** Is libx265 available in Kaggle's ffmpeg? (R01a) If not, x265 conditions are dropped
  with a D-entry (not silently).
- F4 (R00: Kaggle Pillow 12.3.0 uses libjpeg-turbo 6.2, same Pillow version as local) Pillow libjpeg-turbo version on Kaggle vs locally (affects byte-identity of cache).
- ~~F5~~ **Answered (R00): ~75-80 s per epoch for every arch.** Per-epoch wall time per arch on Kaggle T4 (R00 timing.csv) → budget gate.
- F6 How the Kaggle GPU quota is charged for "GPU T4 x2" sessions (same rate as single
  GPU?). If same rate, run two shards per session (runner supports `--gpus 2`).
- ~~F7~~ **Answered for the R00 environment:** `cvnets_in1k` (v1's timm version unknown). Exact timm pretrained tag for mobilevit_xxs used in v1.
- ~~F9 How did v1 supply pretrained weights offline (a dataset, or internet-on runs)?~~
  **Answered (S-DS, 2026-10-16):** v1 notebooks ran with internet ON (orchestrator default
  `enable_internet=True`) and called torchvision `weights=...IMAGENET1K_V1` / timm
  `mobilevit_xxs` directly; no weights dataset exists. D-015 stands: R00
  exports the weights and publishes `tlcnn-weights`.
- ~~F10 Does the installed Kaggle CLI support managing dataset access?~~
  **Answered (S-DS):** No. Kaggle CLI 2.2.4 `datasets` subcommands: list, files, download,
  create, version, init, metadata, status, delete, topics — no access-management command.
  Access changes are done in the web UI (checklist in the private actions file).
- ~~F8~~ **Answered (S02):** mvit = stem, stages.0-4, final_conv (7 units); see D-032.

## G. v1 reference numbers (for gates; from project/results)

- Phase0 3-seed clean (mean±sd): MNv3 scr 80.88±0.60 / pre 93.96±0.09; Shuffle scr
  62.26±1.09 / pre 89.36±0.09; MobileViT scr 80.20±0.12 / pre 94.84±0.16.
- Phase0 JPEG q5 (10k, 3-seed): MNv3 66.64 / 48.80; Shuffle 56.65 / 19.14; MobileViT
  64.39 / 33.07 (scr / pre). Seed 42: MNv3 scr 68.99, pre 46.04.
- Per-seed JPEG q5 MNv3 pre 46.0/47.0/53.3, scr 69.0/63.4/67.5; MobileViT scr
  64.8/58.3/70.1.
- E5 mCE (1k/cell): MNv3 0.3356→0.2160; Shuffle 0.4503→0.2981.
- E2c crossover q*: 8.25 / 16.62 / 12.16.
- E6: re-init first k=3 → 78.28, k=5 → 78.52; freeze 43.8–48.7; last k=8 → 33.04.
- E8: tiny-IN std JPEG 62.49, photometric 66.79; clean 87.66 / 85.04; data-eff 63.37 /
  55.29.
- R00 gate rule: re-evaluating the 18 phase0 checkpoints with revcore must reproduce
  `e0_baseline.csv` clean and JPEG-q5 accuracies to |Δ| ≤ 0.01 points (deterministic eval).
