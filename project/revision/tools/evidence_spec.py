"""Verdicts, key numbers and row queries of the evidence digests (consumed by make_evidence.py). Numbers in the prose were taken from the tables named in
the `rows` entries; the `rows` tables themselves are regenerated from the CSVs, so they are the authoritative values."""

OOD_FILES = ['A01a_s2_a01_ood_hboot.csv', 'A01b_s2_a01_ood_hboot.csv', 'A01c_s2_a01_ood_hboot.csv']
STAT = ['arch', 'metric', 'cond_id_or_group', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm', 'dz']
STAT01 = ['arch', 'metric', 'cond_id_or_group', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'hboot_lo', 'hboot_hi', 'p_t', 'p_t_holm', 'p_w', 'dz', 'min_detectable_dz']
FIG = 'results/figures/'

SPEC = {}


def add(key, **kw):
    SPEC[key] = kw


# ------------------------------------------------------------------------------------------------------------- reviewer 1
add('R1.1', title='Ten seeds, per-seed statistics and MobileViT in the same battery',
    verdict='supported — pretraining lowers mCE, raises clean accuracy and OOD AUROC and deepens the JPEG-q5 deficit in all three architectures at 10 seeds',
    numbers=['10 seeds x 2 regimes x 3 architectures (seeds 42/123/2026 imported from v1, seeds 0-6 new); the X2 battery (paired t, exact Wilcoxon, d_z with noncentral-t CI, BCa, 10,000-resample hierarchical CI, Holm, TOST, McNemar-Fisher, minimum detectable d_z) is run on every comparison with one template.',
             'mCE pre / scr: 0.216 / 0.336 (MobileNetV3), 0.291 / 0.449 (ShuffleNetV2), 0.245 / 0.342 (MobileViT); Holm p < 1e-9; exact Wilcoxon p = 0.002 = the minimum possible at n = 10.',
             'Holm over the 15 per-corruption comparisons: 13 / 15 / 13 corruptions significant (13 / 13 / 10 in favour of pretraining); over the 75 cells: 68 / 72 / 65 significant. The minimum detectable d_z at n = 10 is about 1.0 (80 % power, alpha 0.05).'],
    rows=[('stats_A01.csv', "family=='headline'", STAT01, 'Headline family (Holm within the family, per architecture)'),
          ('A01_claim_coverage.csv', "claim=='pretraining lowers mCE'", ['claim', 'arch', 'satisfied', 'mean_diff', 'hboot_lo', 'hboot_hi', 'p_t_holm'], 'Interpretation rule for the mCE claim')],
    files=['results/merged/stats_A01.csv', 'results/merged/A01_core_metrics.csv', 'results/merged/A01_mce.csv', FIG + 'A01_fig_clean.png', FIG + 'A01_fig_mce.png', FIG + 'A01_fig_effect_sizes.png'],
    caveats=['d_z values are very large (10-35) because the seed-to-seed SD is small; they are reported as computed, the hierarchical intervals are the better scale of uncertainty.',
             'Hierarchical bootstrap intervals exist for the clean, JPEG-q5, mCE, ECE and OOD rows; the 15 per-corruption and 75 cell rows have them from the notebook (hboot columns) as well.'])

add('R1.2', title='Beyond CIFAR-10@128: class-disjoint targets, native resolution and Tiny-ImageNet scale',
    verdict='partially supported — the deficit does not need class overlap with ImageNet, but the absolute JPEG-q5 deficit is reproduced only on GTSRB and (MobileViT) Food / Tiny-ImageNet; the relative retention is lower for pretrained models everywhere',
    numbers=['GTSRB (43 classes, native-resolution JPEG): JPEG q5 pre - scr = -10.0 (Holm 0.023) / -5.5 ns / -7.0 (Holm 0.079); relative retention (q5 / clean) -0.114 / -0.101 / -0.084.',
             'Food-disjoint (native 224 px): JPEG q5 +7.2 / +2.6 / -8.8; retention -0.30 / -0.53 / -0.54 (all p < 0.01). Tiny-ImageNet A -> B (A-pretrained, disjoint classes): JPEG q5 -2.1 ns / +0.3 / -4.3; retention -0.16 / -0.23 / -0.23.',
             'Tiny-ImageNet-200 (30 epochs): clean +20.8 / +18.6 / +22.5, JPEG q5 -1.9 (Holm 0.054) / -5.1 / -4.1, retention -0.12 / -0.21 / -0.15. The absolute deficit is much smaller than on CIFAR-10 (-18 / -38 / -31).',
             'Native-32 JPEG compression moves the CIFAR-10 crossover from q* = 7.6 / 16.9 / 12.0 to 32.2 / 15.8 / 42.5 (see R2.3).'],
    rows=[('stats_A04_generalisation.csv', "contrast=='pre-scr' and metric in ['clean','jpeg5','retention']", ['cond_id_or_group'] + STAT[:2] + STAT[3:], 'ImageNet-pretrained vs scratch per dataset'),
          ('stats_A04_generalisation.csv', "contrast=='tinA-scr' and metric in ['clean','jpeg5','retention']", ['cond_id_or_group'] + STAT[:2] + STAT[3:], 'A-pretrained (class-disjoint) vs scratch')],
    files=['results/merged/stats_A04_generalisation.csv', 'results/merged/A04_generalisation_means.csv', 'results/merged/A04_crossover_transfer.csv', FIG + 'A04_fig_generalisation.png'],
    caveats=['3 seeds per block (5 for the Tiny-IN A -> B MobileNetV3 / ShuffleNetV2 blocks): the exact Wilcoxon test is not informative and BCa intervals are of little value; p values are paired t. No image-level hierarchical bootstrap was run for these banks.',
             'The Food-disjoint and GTSRB crossovers are seed ranges (n = 3), not confidence intervals.'])

SPEC['R2.4'] = dict(SPEC['R1.2'], title='Tiny-ImageNet overlaps ImageNet: moderate or class-disjoint evaluation (same evidence as R1.2)',
                    numbers=['Same experiments and tables as R1.2 (X6a / X6b / X6c). The class-disjoint results are the GTSRB, Food-disjoint and Tiny-IN A -> B blocks; Tiny-ImageNet-200 (classes inside ImageNet) is reported as the scale study, not as a disjoint test.'] + SPEC['R1.2']['numbers'])

add('R1.3', title='Real codecs versus the synthetic JPEG conclusion',
    verdict='reframed — Pillow JPEG is a real codec; the v1 contradiction is an operating-point effect (MJPEG q:v 31 has a lower bit rate than PIL q5 but 5.9 dB higher PSNR); the deficit holds below each codec and architecture\'s crossover and nowhere else',
    numbers=['PIL JPEG q5 at 128 px: 0.496 bpp / 26.3 dB; MJPEG q:v 31: 0.346 bpp / 32.1 dB.',
             'MJPEG 128-px crossover (PSNR): MobileNetV3 none (pretrained better over the whole range), ShuffleNetV2 35.3 dB, MobileViT 33.2 dB: q:v 31 lies below it for the last two (deficit) and above it for MobileNetV3 (no deficit).',
             'H.264 / H.265 (128 px) cross at 26.8-29.7 dB for all architectures; native-32 codecs cross at 0.8-3.2 bpp.'],
    rows=[('A02_crossover.csv', "axis=='psnr' and variant in ['jpeg128_pil420','mjpeg128','webp128','x264128','x265128']", ['arch', 'variant', 'axis', 'qstar_meancurve', 'ci_lo', 'ci_hi', 'censor_point', 'censored_frac'], 'Crossover on the PSNR axis, 128 px'),
          ('A02_matched_bpp.csv', "variant=='mjpeg128' and in_range", ['arch', 'variant', 'bpp', 'diff', 'hb_lo', 'hb_hi', 'deficit_significant'], 'MJPEG deficit at matched bit rates')],
    files=['results/merged/A02_crossover.csv', 'results/merged/A02_codec_curves.csv', 'results/merged/A02_matched_bpp.csv', 'results/merged/A02_v1_e9_explained.md', FIG + 'A02_fig_acc_vs_bpp.png'],
    caveats=['Codec levels (qscale, CRF) are not comparable across codecs, so codecs are compared on the bpp and PSNR axes only; PSNR is against the uint8 source at the encoded resolution.',
             'MJPEG qscale levels beyond 31 were encoded (R01a) but only the 16 v1-compatible levels are in the extended bank.'])

add('R1.4', title='Frequency sensitivity versus the unvalidated texture mechanism',
    verdict='partially supported — pretrained models are more sensitive to high-frequency perturbations and more low-pass sensitive (association), but the causal test (low-pass augmentation) does not remove the deficit and the v1 texture proxy, recomputed for 30 models, is not validated (r = -0.70 with shape bias against the pre-declared +0.8)',
    numbers=['Fourier-basis sensitivity (corrected: eps 4 and 8 in pixel space): high-band excess error pre - scr +0.120 (MobileNetV3, Holm 0.017), +0.343 (ShuffleNetV2, Holm 0.015), +0.032 (MobileViT, Holm 0.15, not significant); low-band no difference.',
             'Normalised low-pass retention AUC pre vs scr: 0.722 vs 0.763, 0.687 vs 0.879, 0.694 vs 0.757 (all p < 0.001): pretrained models lose more under low-pass filtering.',
             'Across the 60 core models low-pass sensitivity and the relative JPEG-q5 drop correlate (Spearman 0.94) but the partial correlation controlling for clean accuracy and regime is ~0 within every architecture (-0.10 / 0.24 / 0.09).',
             'Low-pass augmentation only: JPEG q5 +3.6 ns / +4.6 (Holm 0.009) / +2.7 ns against deficits of -18 / -38 / -31: high-frequency reliance is not shown to be the cause.',
             'Cue-conflict shape bias (corrected AdaIN protocol) is higher for pretrained models: +0.040 / +0.049 / +0.042 (Holm <= 0.007).'],
    rows=[('A05_freq_heatmap_stats.csv', "cond_id_or_group=='eps=8' and metric=='high_band_err_excess'", STAT, 'Fourier high-band excess error'),
          ('stats_A05_bandpass.csv', "metric=='lp_auc'", STAT, 'Low-pass retention AUC'),
          ('A05_association.csv', None, ['scope', 'n_models', 'spearman', 'p', 'partial_spearman_clean_regime', 'partial_p'], 'Association across models'),
          ('A05_lowpass_aug.csv', "contrast=='pre_lowpass-pre_base' and metric=='jpeg5'", ['arch', 'contrast', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm'], 'Low-pass augmentation (causal test)'),
          ('stats_A05_shape.csv', "cond_id_or_group=='alpha=mean'", STAT, 'Shape bias'),
          ('A05_proxy_correlation.csv', None, ['scope', 'n_models', 'pearson_r', 'pearson_p', 'spearman_rho', 'spearman_p'], 'Eq. 4 proxy vs shape bias')],
    files=['results/merged/A05_proxy_correlation.csv', 'results/merged/A05_freq_heatmap_stats.csv', 'results/merged/stats_A05_bandpass.csv', 'results/merged/A05_association.csv', 'results/merged/A05_lowpass_aug.csv', 'results/merged/stats_A05_shape.csv',
           FIG + 'A05_fig_fourier_radial.png', FIG + 'A05_fig_bandpass_vs_jpeg.png'],
    caveats=['The v1 Eq. 4 texture proxy was recomputed for the 30 ext5 models and is not validated (r = -0.70 with shape bias; -0.91 / -0.94 / -0.97 within architectures; +0.66 within scratch): it tracks the regime, not shape bias.',
             'Heat-map and low-pass-augmentation blocks have 3 seeds; the frequency association is across models and is observational.'])

add('R1.5', title='Controlled interventions and per-layer frequency response instead of re-initialisation alone',
    verdict='supported — with the k = 0 control, re-initialising the first 1-3 stages removes the deficit; plasticity controls recover less; stitching follows the front donor; the per-layer divergence starts at the first layer and runs through the network',
    numbers=['k = 0 control (re-fine-tune, no re-init): JPEG q5 unchanged (49.1 vs 48.8, MobileNetV3). Re-init first k = 1 / 2 / 3 / 5: 58.4 / 63.9 / 78.7 / 77.3 (Holm 0.016 / 0.019 / 0.011 / 0.003; scratch 66.6) at a clean cost of 0.8 / 2.0 / 3.5 / 6.2 points.',
             'ShuffleNetV2 k = 1 / 2: 55.9 / 70.4 vs 21.0; MobileViT k = 1-4: 54.7 / 59.8 / 66.1 / 73.2 vs 35.5. Freezing the first k stages does nothing; re-initialising the last k hurts.',
             'Plasticity (first 5 stages, MobileNetV3): LR x 10 recovers 74 % of the gap to scratch (Holm 0.125, ns), shrink-and-perturb 41 %, transplant of scratch stages 71.0 (Holm 0.007) vs re-init 77.3.',
             'Stitching: JPEG retention is higher when the front donor is a scratch model in 14 of 14 comparisons at cuts >= 2 (7 with unadjusted p < 0.05; +0.07 ... +0.33).',
             'Per layer, pre and scratch differ at the first layer in every architecture and in 44 of 65 MobileNetV3 layers (RDelta, JPEG q5; Holm across layers).'],
    rows=[('A05_ladder.csv', "model_id=='summary' and arch=='mnv3' and intervention in ['reinitF0','reinitF1','reinitF2','reinitF3','reinitF5','lrx10','shrink','transplant']",
           ['arch', 'intervention', 'recovery_of_jpeg_deficit', 'recovery_sd', 'clean_cost', 'n_seeds'], 'Recovery of the JPEG deficit (MobileNetV3)'),
          ('stats_A05_ladder.csv', "metric=='jpeg5' and contrast.str.endswith('reinitF0') and contrast.str.startswith('reinitF')", ['arch', 'contrast', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm'], 'Ladder vs the k = 0 control'),
          ('stats_A05_stitching.csv', "metric=='retention' and cut>=2", ['arch', 'cut', 'cond_id_or_group', 'mean_a', 'mean_b', 'mean_diff', 'p_t'], 'Stitching front-donor effect (retention)'),
          ('A05_first_divergence.csv', "variant=='jpeg_q5' and metric=='rdelta'", ['metric', 'variant', 'arch', 'n_layers', 'n_sig_layers', 'first_diverging_layer'], 'Per-layer divergence'),
          ('A05_convergence_verdict.csv', None, ['arch', 'method', 'verdict'], 'Convergence verdict across X8a / b / c / d'),
          ('stats_A05_mvit_native.csv', "contrast=='native_front-normalised_front' and metric=='retention'", ['arch', 'contrast', 'metric', 'mean_a', 'mean_b', 'mean_diff', 'p_t'], 'MobileViT raw front on native vs normalised input (F23)')],
    files=['results/merged/A05_convergence_verdict.csv', 'results/merged/stats_A0405_hier.csv', 'results/merged/stats_A05_mvit_native.csv', 'results/merged/A05_ladder.csv', 'results/merged/stats_A05_ladder.csv', 'results/merged/A05_stitching.csv', 'results/merged/A05_layer_pre_scr.csv', 'results/merged/A05_first_divergence.csv', 'results/merged/A05_cka_ft.csv',
           FIG + 'A05_fig_ladder.png', FIG + 'A05_fig_layer_rdelta.png'],
    caveats=['Ladders and stitching have 3 seeds (single-stage map 2): the paired t test is the primary statement (the exact Wilcoxon test is not informative below n = 6); hierarchical seed x image intervals are in stats_A0405_hier.csv and are optimistic with 3 seeds.',
             'Stitching pairs are matched by the back receiver; the stitching penalty is the clean accuracy of the type 3 / 4 controls (see A05_stitching.csv).',
             'Divergence from the first layer means localisation to early layers is not exclusive: early stages are sufficient, not the only place.'])

add('R1.6', title='Photometric augmentation versus AugMix / PixMix on equal terms',
    verdict='partially supported — AugMix and PixMix help but do not close the deficit; `photo` fixes it but is a targeted fix: worse than AugMix on the corruptions it did not train on',
    numbers=['JPEG q5 of pretrained models: base 48.8 / 19.1 / 33.1; +photo 84.6 / 76.6 / 83.7; +AugMix 67.6 / 42.9 / 53.3; +PixMix 60.1 / 39.4 / 45.3 (3 seeds each). Held-out `photo_heldout` +14.3 / +24.1; WebP-only +24.7 / +10.7; brightness-only and low-pass do not help.',
             'Same policy, pretrained vs scratch: with `photo` pretrained wins (+12.2 / +22.8 / +11.2); with AugMix it still loses (-6.4 / -15.8 / -20.8).',
             'General robustness: `photo` has higher C-bar mCE than AugMix (+0.021 / +0.027 / +0.032, Holm 0.024 / 0.006 / 0.010) and higher mCE-disjoint (+0.018 ns / +0.021 / +0.011): by the X10 rule it is a targeted fix.'],
    rows=[('A04_augmentation_claims.csv', None, ['arch', 'claim', 'mce_disjoint_diff', 'mce_disjoint_p_holm', 'cbar_diff', 'cbar_p_holm', 'satisfied', 'verdict'], 'X10 interpretation rule'),
          ('stats_A04_augmentation.csv', "family=='targeted' and metric=='jpeg5' and contrast.str.endswith('pre_base')", ['arch', 'contrast', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm'], 'JPEG q5 against pre + base')],
    files=['results/merged/stats_A04_augmentation.csv', 'results/merged/A04_augmentation_means.csv', 'results/merged/A04_augmentation_claims.csv', FIG + 'A04_fig_augmentation.png'],
    caveats=['3 seeds (seeds 42, 123, 2026; MobileViT policies are split over two notebooks and merged by seed); paired t, Holm within the family; no image-level bootstrap.'])

# ------------------------------------------------------------------------------------------------------------- reviewer 2
add('R2.0', ids=['R2.0a', 'R2.0b', 'R2.0c', 'R2.0d', 'R2.0e'], title='Summary comments (power, q* uncertainty, learned vs architectural, frequency vs texture, reproducibility)',
    verdict='supported — see the individual digests: power and seeds (R2.1), q* (R2.3), effective robustness and interventions (below, R1.5), frequency vs texture (R2.5), reproducibility (R2.8 / R2.9)',
    numbers=['a Statistical power: 10 seeds per arm, minimum detectable d_z about 1.0; all headline contrasts are detected with Holm p < 1e-6 (R1.1).',
             'b q* has a hierarchical 95 % interval on three axes: 7.65 (7.35-7.91) / 16.87 (16.33-17.42) / 12.04 (11.55-12.54) JPEG qualities at 128 px; native-32 compression moves it (R2.3).',
             'c Learned rather than architectural: at matched clean accuracy (pretrained checkpoints inside the scratch clean range) the effective robustness is -11.6 / -47.7 / -36.9 points; re-initialising the first 1-3 stages removes the deficit; the raw ImageNet backbone already carries the low JPEG retention (probe retention 0.41 / 0.32 / 0.35 vs 0.95 for a random backbone).',
             'd Frequency sensitivity is an association, not shown to be causal (low-pass augmentation does not fix the deficit); the texture proxy was recomputed and is not validated, r = -0.70 (R1.4 / R2.5).',
             'e Reproducibility: REPRODUCIBILITY.md, results/merged/sha_per_notebook.csv, release/MANIFEST.md (R2.8 / R2.9).'],
    rows=[('A03_er_summary.csv', "subset in ['final_pre','in_scratch_range']", ['arch', 'subset', 'n_points', 'fit_r2', 'er_points', 'er_points_lo', 'er_points_hi', 'extrapolated_share'], 'Effective robustness (JPEG q5)'),
          ('A04_probe.csv', "extractor in ['imnet_raw','imnet_raw_native','random','ft_scr','ft_pre'] and cond_id=='jpeg128_pil420_q005'", ['arch', 'extractor', 'cond_id', 'mean', 'retention'], 'Probe retention under JPEG q5')],
    files=['results/merged/A03_er_summary.csv', 'results/merged/A03_effective_robustness.csv', FIG + 'A03_fig_effective_robustness.png', 'results/merged/A04_probe.csv'],
    caveats=['Final pretrained checkpoints lie beyond the scratch clean-accuracy range, so their effective robustness is an extrapolation (flagged); the accuracy-matched subset is the interpretable one. Its intervals are seed-cluster bootstraps (trajectories carry accuracies only).'])

add('R2.1', title='At least five seeds, per-seed results and the same protocol for all architectures',
    verdict='supported — 10 seeds for the core grid in all three architectures; every other block lists its seeds in seed_counts.csv',
    numbers=['Core grid (X1): 10 seeds x {pretrained, scratch} x 3 architectures, identical recipe, evaluated through the same bank. Per-seed values: A01_core_metrics.csv (long format) and the per_seed_diffs column of stats_A01.csv.',
             'Secondary blocks (generalisation, augmentation, layer-wise, probes) use 3 seeds (5 for the extended MobileNetV3 / ShuffleNetV2 blocks); blocks below 3 seeds are the ones the design prescribes (stitching pairs, the 2-seed single-stage map, pre-training backbones, MobileViT long runs) and carry a reason in seed_counts.csv; the reductions are in budget_reductions.csv.'],
    rows=[('seed_counts.csv', "by_design.isna() and dataset=='c10' and regime in ['pre','scr'] and variant=='base'", ['dataset', 'arch', 'regime', 'variant', 'n_models', 'n_seeds', 'seeds'], 'Seeds of the core grid (the full table, all blocks, is the CSV)'),
          ('seed_counts.csv', "n_seeds<3", ['dataset', 'arch', 'regime', 'variant', 'n_seeds', 'by_design'], 'Blocks with fewer than 3 seeds and the design reason (first 40 rows)'),
          ('budget_reductions.csv', None, ['reduction', 'description', 'saves_h', 'basis'], 'Documented reductions')],
    files=['results/merged/seed_counts.csv', 'results/merged/budget_reductions.csv', 'results/merged/A01_core_metrics.csv', 'results/merged/stats_A01.csv'],
    caveats=['Blocks with 3 seeds cannot support the exact Wilcoxon test (minimum p = 0.25) and their BCa intervals are not informative; they are flagged in the tables (wilcoxon_note).'])

add('R2.2', title='Which claims hold for which architecture (MobileViT included)',
    verdict='reframed — the headline claims hold in all three architectures; two sub-claims differ by architecture or fail (ECE under corruption goes the other way; per-corruption reversals differ)',
    numbers=['Pretraining lowers mCE, raises clean accuracy, raises 3-source OOD AUROC (MSP +0.174 / +0.263 / +0.177; energy +0.193 / +0.290 / +0.215) and deepens the JPEG-q5 deficit (-18.7 / -38.0 / -34.4) in all three architectures (Holm p < 1e-7 each).',
             'It RAISES the mean ECE under corruption in all three (+0.038 / +0.079 / +0.059), so "pretraining lowers ECE" is not claimed.',
             'Significant per-corruption reversals (pretrained worse): none for MobileNetV3, 2 for ShuffleNetV2 (gaussian noise, glass blur), 3 for MobileViT (gaussian noise, shot noise, pixelate).'],
    rows=[('A01_claim_coverage.csv', None, ['claim', 'arch', 'satisfied', 'mean_diff', 'hboot_lo', 'hboot_hi', 'p_t_holm', 'note'], 'Claims x architecture coverage matrix')],
    files=['results/merged/A01_claim_coverage.csv', 'results/merged/stats_A01.csv', FIG + 'A01_fig_per_corruption_forest.png'],
    caveats=['Calibration and prevention claims have their own architecture dependence (R2.0 / B4 / B5).'])

add('R2.3', title='The crossover: method, grid, interpolation, intervals and universality',
    verdict='supported — q* has a pre-registered estimator and 10,000-resample hierarchical intervals on three axes; it is described as a property of dataset, resolution, encoder and subsampling, not a universal threshold',
    numbers=['q* (JPEG quality, PIL 4:2:0, 128 px): 7.65 (7.35-7.91) / 16.87 (16.33-17.42) / 12.04 (11.55-12.54); 4:4:4 and OpenCV JPEG agree within the intervals. Bit-rate axis: 0.53 / 0.63 / 0.58 bpp.',
             'Native-32 compression: 32.2 (28.9-35.0) / 15.8 (15.0-16.6) / 42.5 (39.4-45.7): intervals do not overlap for MobileNetV3 and MobileViT, so the threshold depends on where compression happens.',
             'Censoring and multiple crossings are reported (censored_frac, multi_cross_frac); A02_crossover_method.md has the copy-ready methods facts (grid, interpolation, estimator, resamples).'],
    rows=[('A02_crossover.csv', "axis=='quality' and variant.str.startswith('jpeg')", ['arch', 'variant', 'axis', 'qstar_meancurve', 'qstar_median_seeds', 'ci_lo', 'ci_hi', 'multi_cross_frac', 'censored_frac'], 'q* per architecture and JPEG variant')],
    files=['results/merged/A02_crossover.csv', 'results/merged/A02_crossover_method.md', 'results/merged/A02_jpeg_curves.csv', FIG + 'A02_fig_acc_vs_quality.png'],
    caveats=['The crossover on the bit-rate and PSNR axes uses per-condition mean bpp / PSNR, which are properties of the encoded images and enter after the bootstrap.'])

add('R2.5', title='Measured frequency sensitivity versus hypothesised texture mechanism',
    verdict='supported — the digest separates what is measured from what is hypothesised',
    numbers=['MEASURED: pretrained models have larger high-band Fourier error and larger low-pass sensitivity; their cue-conflict shape bias is higher; pre and scratch representations differ (debiased CKA 0.57 / 0.65 / 0.65 between regimes vs 0.94-0.98 pre-pre).',
             'MEASURED, negative: low-pass augmentation does not remove the JPEG deficit; the pooled sensitivity-JPEG association vanishes after controlling for clean accuracy and regime.',
             'HYPOTHESISED, not tested here: that the deficit is caused by reliance on high-frequency / texture cues; the v1 texture proxy was recomputed for 30 models and fails its pre-declared validation (r = -0.70, rule r > 0.8). The text should say "associated with", not "caused by".'],
    rows=[('A05_repr_db.csv', None, ['arch', 'cond_id_or_group', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm'], 'Davies-Bouldin (lower = better separated), pre vs scr'),
          ('stats_A05_slopes.csv', None, ['arch', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm'], 'Degradation slope per severity step')],
    files=['results/merged/A05_repr_cka.csv', 'results/merged/A05_repr_db.csv', 'results/merged/stats_A05_slopes.csv', 'results/merged/A05_association.csv'],
    caveats=['Davies-Bouldin has no consistent direction across architectures (MobileNetV3 raw features: pretrained worse separated).'])

add('R2.6', title='Out-of-distribution detection for MobileViT',
    verdict='supported — measured with the same protocol for all three architectures: three OOD sources, MSP and energy scores, 10 seeds, hierarchical intervals',
    numbers=['3-source mean AUROC pre - scr (MSP): +0.174 (0.165-0.183) MobileNetV3, +0.263 (0.239-0.289) ShuffleNetV2, +0.177 (0.166-0.188) MobileViT; energy +0.193 / +0.290 / +0.215. Per-source rows below; FPR@95 uses the 95th percentile of the model\'s own ID score.'],
    rows=[('@ood', "score=='msp' and group in ['c100','svhn','dtd','avg3']", ['arch', 'score', 'group', 'mean_pre', 'mean_scr', 'mean_diff', 'hboot_lo', 'hboot_hi', 'B', 'n_seeds'], 'OOD AUROC, pretrained vs scratch (hierarchical CI, B = 10,000)')],
    files=['results/merged/A01a_s2_a01_ood.csv', 'results/merged/A01b_s2_a01_ood.csv', 'results/merged/A01c_s2_a01_ood.csv', 'results/merged/stats_A01.csv', FIG + 'A01_fig_ood_auroc.png'],
    caveats=['Max-logit scores are in the per-model OOD tables only; the hierarchical bootstrap covers MSP and energy.'])

add('R2.7', title='Adversarial-robustness section',
    verdict='not applicable — no new experiment (decision D-008): the v1 table moves to the supplement with a scope sentence',
    numbers=['No run was made for this comment; nothing in results/ backs it. The manuscript change is a writing-phase edit.'],
    rows=[], files=['Context/revision/context/MEMORY.md (D-008)'], caveats=['Placeholder digest so that every REVIEWER_MAP row has an evidence file.'])

add('R2.8', title='Data and code availability',
    verdict='supported — release manifest and dataset table exist; the public release itself is a human step',
    numbers=['release/MANIFEST.md lists what goes to GitHub (code, manifests, result CSVs, figures, evidence) and to Zenodo (bank archives, checkpoints) with sizes and sha256 for the small files.',
             'Datasets with source, licence class, version and preprocessing: REPRODUCIBILITY.md (dataset table) and Context/revision/context/DATASETS_REQUIRED.md.'],
    rows=[('sha_per_notebook.csv', None, ['notebook', 'n_shas', 'revcore_shas', 'sha_note'], 'revcore sha per notebook')],
    files=['release/MANIFEST.md', 'REPRODUCIBILITY.md', 'results/merged/sha_per_notebook.csv'],
    caveats=['Large objects (logit banks, checkpoints) stay on the Kaggle datasets and are listed, not copied, in the release manifest; the human publishes and shares them.'])

add('R2.9', title='Reproducibility subsection (versions, hardware, determinism, BN, AMP)',
    verdict='supported — REPRODUCIBILITY.md is generated from the env.json of every notebook and the R00 determinism / gate results',
    numbers=['Software and hardware per notebook (Python, torch, torchvision, timm, CUDA, GPU, libjpeg-turbo, ffmpeg) with the differences flagged; determinism: the R00 gate reproduces all 18 phase0 checkpoints bit-exactly and two retrainings of the same seed are bitwise identical.'],
    rows=[],
    files=['REPRODUCIBILITY.md', 'results/merged/R00_determinism.csv', 'results/merged/R00_gate.csv'],
    caveats=['AMP is off for the bank evaluations; BatchNorm is in eval mode for every evaluation and frozen part (see the table in REPRODUCIBILITY.md).'])

add('R2.10', title='Consistent statistics reporting and a proposed main / supplementary figure list',
    verdict='partially supported — the statistics side is done (one X2 template, `stats_*.csv`, used by every analysis); the length and typo parts of the comment belong to the writing phase',
    numbers=['Every analysis writes the same X2 columns (n, means, t, exact Wilcoxon, d_z with CI, Hedges g, BCa, hierarchical CI where run, Holm, TOST, minimum detectable d_z, per-seed differences).',
             'Proposed MAIN figures (from the new outputs): A01_fig_mce, A01_fig_per_corruption_forest, A02_fig_acc_vs_quality, A02_fig_acc_vs_bpp, A03_fig_effective_robustness, A04_fig_augmentation, A05_fig_ladder. Everything else is a supplement.'],
    rows=[], files=['results/merged/stats_A01.csv', 'results/merged/stats_A04_generalisation.csv', 'results/merged/stats_A05_ladder.csv', FIG + 'A02_fig_acc_vs_quality.png', FIG + 'A05_fig_ladder.png'],
    caveats=['The main / supplement split is a proposal for the writing phase; no manuscript text was changed.'])

add('R2.11', title='Replace preprints with peer-reviewed references',
    verdict='not applicable — a writing-phase task; no experiment',
    numbers=['No run or analysis backs this comment.'], rows=[], files=['Context/revision/context/REVIEWER_MAP.md'], caveats=['Placeholder digest so that every REVIEWER_MAP row has an evidence file.'])

# ----------------------------------------------------------------------------------------------------------- v1 defects B1-B18
add('B1', title='Linear probe on the raw (not fine-tuned) backbone', verdict='supported — redone on frozen raw ImageNet, random and fine-tuned backbones; the raw features already carry the low JPEG retention',
    numbers=['Raw ImageNet probe: clean 85.2 / 84.0 / 84.0 (native resolution) vs random 33.0 / 35.1 / 30.6; JPEG q5 / clean retention 0.41 / 0.32 / 0.35 vs 0.95 / 0.95 / 0.94 (random) and 0.81 / 0.90 / 0.79 (CIFAR-trained scratch).'],
    rows=[('A04_probe.csv', "cond_id in ['clean_test','jpeg128_pil420_q005']", ['arch', 'extractor', 'cond_id', 'mean', 'sd', 'n_probes', 'retention'], 'Probe accuracy and retention')],
    files=['results/merged/A04_probe.csv'], caveats=['MobileViT raw features at the 128 px training resolution give only 41.6 % clean: use the native-resolution row.'])
add('B2', title='CKA degeneracy and the real most-changed layers', verdict='supported — CKA under JPEG fine-tuning recomputed with a variance filter; no layer was excluded and the changes are spread over the network',
    numbers=['0 layer rows fall below the 1e-8 variance threshold, so the v1 CKA = 0.0 degeneracy (a constant-activation layer) does not occur in the redone measurement. The least-similar layers are listed below.'],
    rows=[('A05_cka_ft.csv', "mean < 0.97", ['arch', 'layer', 'depth', 'mean', 'sd', 'n_seeds', 'excluded_low_variance'], 'Layers with the lowest CKA after JPEG fine-tuning')],
    files=['results/merged/A05_cka_ft.csv'], caveats=['3 seeds; per-layer intervals are t intervals with 2 degrees of freedom.'])
add('B3', title='Fixed Fourier heat maps', verdict='supported — eps calibrated in pixel space (4 and 8) gives informative maps instead of the capped flat maps of v1',
    numbers=['Mean error at eps 8 is well above clean error and differs by band between regimes (see rows).'],
    rows=[('A05_freq_heatmap_stats.csv', "cond_id_or_group=='eps=8'", STAT, 'Fourier sensitivity, eps 8')], files=['results/merged/A05_freq_heatmap_stats.csv', 'results/merged/A05_freq_radial.csv', FIG + 'A05_fig_fourier_radial.png'],
    caveats=['1,000 fixed test images, 3 seeds per regime.'])
add('B4', title='Like-for-like calibration remedies', verdict='supported — every method on the same cells; the v1 conclusions change by architecture and "only ensembles close the gap" is not supported',
    numbers=['Mean ECE gap pre - scr over the 75 corrupted cells: uncalibrated +0.038 / +0.079 / +0.059; ts_clean -0.008 / +0.048 / +0.021; ts_oracle -0.004 / +0.003 / +0.007; 10-seed ensemble +0.007 / -0.008 / +0.025; MC dropout (MobileNetV3 only) +0.034 vs +0.038 uncalibrated.'],
    rows=[('A03_remedies_summary.csv', "group=='corr'", ['arch', 'method', 'ece_pre', 'ece_scr', 'gap', 'gap_lo', 'gap_hi', 'cells_gap_positive', 'cells_holm_sig_positive', 'closes_gap'], 'Remedies on the corrupted cells'),
          ('A03_conf_wrong.csv', None, ['arch', 'group', 'n_cells', 'conf_wrong_pre', 'conf_wrong_scr', 'gap', 'hboot_lo', 'hboot_hi', 'cells_pre_more_confident'], 'Confidence on wrong predictions')],
    files=['results/merged/A03_remedies_summary.csv', 'results/merged/A03_gap_cells.csv', 'results/merged/A03_calibration.csv', FIG + 'A03_fig_gap_by_method.png', FIG + 'A03_fig_reliability.png'],
    caveats=['Ensemble gaps have image-bootstrap intervals only (one ensemble per regime); MC dropout exists for MobileNetV3 only (the others have no Dropout modules).'])
add('B5', title='Prevention at source with matched controls', verdict='partially supported — the effect is real against the matched control but the claimed clean-accuracy cost is not reproduced and it depends on the pre-training run',
    numbers=['tinphoto - tinstd: clean -0.2 (Holm 0.38), JPEG q5 +5.3 (Holm 0.038), retention +0.062, mCE -0.046, mCE-disjoint -0.019, C-bar -0.007 (Holm < 0.05). Pre-training-seed SD of JPEG q5 3.0 (2 seeds) vs fine-tuning-seed SD 0.36.'],
    rows=[('stats_A04_prevention.csv', "family=='full_primary'", ['family', 'metric', 'n_seeds', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm', 'dz'], 'tinphoto - tinstd (primary)'),
          ('A04_prevention_variance.csv', None, ['arm', 'metric', 'sd_across_pretraining_seeds', 'n_ps', 'sd_across_finetuning_seeds', 'n_seeds'], 'Pre-training vs fine-tuning seed variance')],
    files=['results/merged/stats_A04_prevention.csv', 'results/merged/A04_prevention_means.csv', FIG + 'A04_fig_prevention.png'], caveats=['MobileNetV3 only; 2 pre-training seeds; the held-out policy (tinphotoho) does not transfer.'])
add('B6', title='Augmentation comparison on one pipeline', verdict='partially supported — see R1.6', numbers=['All policies share the base recipe (RRC, flip, jitter) and best-val selection; see the R1.6 digest for the numbers.'],
    rows=[('stats_A04_augmentation.csv', "family=='targeted' and metric=='jpeg5' and contrast in ['pre_photo-pre_base','pre_augmix-pre_base','pre_pixmix-pre_base']", ['arch', 'contrast', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm'], 'JPEG q5 by policy')],
    files=['results/merged/stats_A04_augmentation.csv'], caveats=['3 seeds.'])
add('B7', title='Real-codec study with proven encoders and operating points', verdict='supported — encoders and command lines are recorded per condition (cache metadata); achieved bpp and PSNR are the x axes',
    numbers=['MJPEG q:v 2-31 (+ extended), WebP, H.264, H.265 at 128 and 32 px; bpp and PSNR per condition in R01a_cache_meta.csv; no silent fallback (a missing encoder raises).'],
    rows=[('A02_matched_bpp.csv', "in_range and variant in ['mjpeg128','webp128','x264128','x265128']", ['arch', 'variant', 'bpp', 'diff', 'hb_lo', 'hb_hi', 'deficit_significant'], 'Deficit at matched bit rates')],
    files=['results/merged/R01a_cache_meta.csv', 'results/merged/A02_codec_curves.csv', 'results/merged/A02_matched_bpp.csv'], caveats=['10,000 images and 5-10 seeds replace the 500 images / seed 42 of v1.'])
add('B8', title='Cue-conflict with ImageNet-normalised stimuli and enough decisive pairs', verdict='supported — redone with 3,600 pairs, 9-way masked decisions, ImageNet normalisation; pretrained models are more shape-biased',
    numbers=['Shape bias pre vs scr (5 seeds, mean over alpha): +0.040 / +0.049 / +0.042 (Holm <= 0.007); about 1,400 decisive pairs per model-alpha instead of 41-74.'],
    rows=[('stats_A05_shape.csv', "cond_id_or_group=='alpha=mean'", STAT, 'Shape bias'), ('A05_shape.csv', "alpha=='0.5' and seed==42", ['model_id', 'alpha', 'n_pairs', 'n_decisive', 'shape_bias', 'ci_lo', 'ci_hi'], 'Per-model rows (seed 42)')],
    files=['results/merged/A05_shape.csv', 'results/merged/stats_A05_shape.csv', 'results/merged/R12b_cue_conflict.csv'], caveats=['The Eq. 4 proxy was recomputed (see A05_proxy_correlation.csv): not validated, so it is not used.'])
add('B9', title='Low-light reversal at scale', verdict='supported — with chance-level cells flagged, the reversal with noise is real in all three architectures',
    numbers=['Additive grid (30 cells, McNemar-Fisher + Holm): pretrained significantly worse in 6 / 20 / 13 cells and better in 10 / 6 / 7; 17 / 10 / 15 cells are near chance for at least one arm. ExDark: pretrained better in every lighting type for MobileNetV3 and MobileViT, advantage shrinking with estimated noise (Spearman -0.78 / -0.90, ShuffleNetV2 n.s.).'],
    rows=[('A02_lowlight.csv', "family=='add' and cell.str.endswith('_n0.06')", ['arch', 'cell', 'acc_pre', 'acc_scr', 'diff', 'hb_lo', 'hb_hi', 'p_holm', 'near_chance', 'reversal_significant'], 'Additive grid, sigma = 0.06 column')],
    files=['results/merged/A02_lowlight.csv', 'results/merged/A02_exdark_trend.csv', FIG + 'A02_fig_lowlight_heatmaps.png', FIG + 'A02_fig_exdark_sigma.png'], caveats=['Near-chance cells carry little information; the flag is in the table.'])
add('B10', title='Data efficiency at a matched step budget', verdict='supported — the v1 "scratch at chance" is an eval-mode collapse of an under-trained model, not an inability to learn',
    numbers=['v1 protocol (2,250 images, 8 epochs): 3 / 3 MobileNetV3 scratch models at exactly 10.00 %. Step-matched: scratch 45.5 / 61.8 / 75.0 / 80.9 % at n = 500 / 2,250 / 10,000 / 45,000 (pretrained 75.9 / 85.4 / 90.2 / 94.0).'],
    rows=[('A04_dataeff.csv', "arch=='mnv3' and metric=='clean'", ['arch', 'n', 'regime', 'metric', 'mean', 'sd', 'n_seeds', 'collapsed_models'], 'Clean accuracy by n (n = -2250 is the v1 protocol)')],
    files=['results/merged/A04_dataeff.csv', 'results/merged/stats_A04_dataeff.csv', FIG + 'A04_fig_dataeff.png'], caveats=['3 seeds; n = 1,000 / 5,000 were not run (budget reduction r1).'])
add('B11', title='One source of truth for the headline deficit', verdict='supported — all JPEG-q5 numbers now come from the 10-seed, 10,000-image bank',
    numbers=['JPEG q5@128 pre - scr: -18.7 / -38.0 / -34.4 (10 seeds, 10,000 images, hierarchical CIs).'],
    rows=[('stats_A01.csv', "metric=='acc' and cond_id_or_group=='jpeg128_pil420_q005'", STAT01, 'JPEG q5 deficit')], files=['results/merged/stats_A01.csv', 'results/merged/A01_core_metrics.csv'], caveats=['The v1 tables (3-seed and seed-42 / 500-image) are superseded, not corrected.'])
add('B12', title='Normalised band-pass retention instead of absolute drops', verdict='supported — retention rho(R) = acc(low-pass R) / acc(clean) with AUC over log R and R50',
    numbers=['Low-pass AUC pre vs scr: 0.722 vs 0.763, 0.687 vs 0.879, 0.694 vs 0.757 (p < 0.001); the absolute-drop decision point of v1 is not used.'],
    rows=[('stats_A05_bandpass.csv', "metric in ['lp_auc','hp_auc']", STAT, 'Band-pass retention')], files=['results/merged/A05_bandpass.csv', 'results/merged/stats_A05_bandpass.csv'], caveats=['Holm across the three architectures per metric.'])
add('B13', title='Crossover with uncertainty, the same seeds as the deficits, and a finer grid', verdict='supported — see R2.3',
    numbers=['44 quality levels, linear interpolation, 10,000-resample hierarchical CI; q* 7.65 / 16.87 / 12.04.'],
    rows=[('A02_crossover.csv', "axis=='quality' and variant=='jpeg128_pil420'", ['arch', 'variant', 'qstar_meancurve', 'ci_lo', 'ci_hi', 'n_seeds', 'B'], 'q* at 128 px')], files=['results/merged/A02_crossover.csv', 'results/merged/A02_crossover_method.md'], caveats=['See R2.3.'])
add('B14', title='Statistics that can detect effects at n > 3', verdict='supported — n = 10 for the core grid (minimum exact Wilcoxon p = 0.002), MobileViT included, full 10,000-image cells',
    numbers=['Wilcoxon exact p = 0.0020 for every consistent contrast at n = 10; BCa and hierarchical intervals are non-degenerate; 10,000 images per cell.'],
    rows=[('stats_A01.csv', "family=='headline' and metric in ['mce','acc']", ['arch', 'metric', 'cond_id_or_group', 'n_seeds', 'p_t', 'p_w', 'bca_lo', 'bca_hi', 'hboot_lo', 'hboot_hi', 'min_detectable_dz'], 'Headline statistics')],
    files=['results/merged/stats_A01.csv', 'results/merged/A01_per_seed_values.csv', 'results/merged/A01_per_seed_diffs.csv'], caveats=['Secondary blocks (3 seeds) are flagged.'])
add('B15', title='Layer ladder with the k = 0 control, clean accuracy, three architectures and single-stage maps', verdict='supported — see R1.5',
    numbers=['k = 0 control leaves JPEG q5 unchanged; ladders in all three architectures; single-stage map for MobileNetV3 (stage 2 alone +23.8).'],
    rows=[('A05_ladder.csv', "model_id=='summary' and intervention.str.startswith('reinitO')", ['arch', 'intervention', 'recovery_of_jpeg_deficit', 'clean_cost', 'n_seeds'], 'Single-stage re-initialisation')],
    files=['results/merged/A05_ladder.csv', 'results/merged/stats_A05_ladder.csv', FIG + 'A05_fig_ladder.png'], caveats=['2 seeds for the single-stage map.'])
add('B16', title='Analyses at scale (confidence on wrong, reliability, slopes, CKA, DB, low light)', verdict='supported — each moved to the 10-seed, 10,000-image bank or to the new R12b jobs',
    numbers=['Confidence on wrong predictions pre - scr over 75 corrupted cells +0.173 / +0.192 / +0.163; degradation slopes steeper for pretrained; CKA and DB from 2,000 images and 5 seeds; low-light and ExDark in R2.6 / B9.'],
    rows=[('A03_conf_wrong.csv', None, ['arch', 'group', 'n_cells', 'conf_wrong_pre', 'conf_wrong_scr', 'gap', 'hboot_lo', 'hboot_hi'], 'Confidence on wrong'), ('stats_A05_slopes.csv', None, ['arch', 'mean_a', 'mean_b', 'mean_diff', 'p_t', 'p_t_holm'], 'Degradation slopes')],
    files=['results/merged/A03_conf_wrong.csv', 'results/merged/stats_A05_slopes.csv', 'results/merged/A05_repr_cka.csv'], caveats=['See the individual digests for caveats.'])
add('B17', title='Scale study with seeds, three architectures and class-disjoint classes', verdict='supported — Tiny-ImageNet-200 at 3 seeds in three architectures plus the class-disjoint A -> B transfer',
    numbers=['Tiny-IN-200: clean +20.8 / +18.6 / +22.5, JPEG q5 -1.9 / -5.1 / -4.1; A -> B (disjoint classes): clean +9.9 / +14.4 / +10.0, retention -0.16 / -0.23 / -0.23.'],
    rows=[('stats_A04_generalisation.csv', "cond_id_or_group in ['tin200','tin_AtoB'] and contrast in ['pre-scr','tinA-scr'] and metric in ['clean','jpeg5','retention']", ['cond_id_or_group', 'contrast', 'arch', 'metric', 'mean_diff', 'p_t', 'p_t_holm'], 'Scale and disjoint transfer')],
    files=['results/merged/stats_A04_generalisation.csv', FIG + 'A04_fig_generalisation.png'], caveats=['See R1.2.'])
add('B18', title='JPEG at the native resolution', verdict='supported — native-32 JPEG, 4:4:4 and OpenCV variants in the crossover study; the crossover depends on where compression happens',
    numbers=['q* native-32 vs 128 px: 32.2 vs 7.65 (MobileNetV3), 15.8 vs 16.9 (ShuffleNetV2), 42.5 vs 12.0 (MobileViT).'],
    rows=[('A02_crossover.csv', "axis=='quality' and variant in ['jpeg128_pil420','jpeg32_pil420']", ['arch', 'variant', 'qstar_meancurve', 'ci_lo', 'ci_hi'], 'q* by compression resolution')],
    files=['results/merged/A02_crossover.csv', FIG + 'A02_fig_acc_vs_quality.png'], caveats=['The transfer datasets use native-resolution compression by construction (GTSRB, Food).'])
