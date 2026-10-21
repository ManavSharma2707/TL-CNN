# RESULTS_SCHEMA.md — column contracts

All CSVs: UTF-8, header row, no comment lines (unlike v1), `.` decimal, accuracies in
**percent** (0–100) with 4 decimals, CE/ECE/NLL/Brier as fractions, p-values raw float.
Every per-job CSV includes `job_id, model_id, revcore_sha`.

## Per-job outputs (Kaggle → results/raw/<Rxx>/out/<job_id>/)

### done.json
```json
{"job_id": "...", "type": "...", "spec": {...full job...}, "revcore_sha": "...",
 "compute_env": "kaggle|aws", "instance_type": "", "env_id": "<hash of the version table>",
 "started": "ISO8601", "finished": "ISO8601", "wall_s": 0, "gpu": "Tesla T4",
 "outputs": ["metrics.csv", "trajectory.csv", "../../ckpt/<model_id>.pt"],
 "summary": {"best_val_acc": 0, "best_epoch": 0, "test_clean_acc": 0}}
```

### models.csv (one row per trained/imported model)
`model_id, dataset, arch, regime, seed, variant, job_id, source (trained|phase0|v1),
compute_env (kaggle|aws), instance_type, env_id,
ckpt_relpath, ckpt_sha256, num_classes, img_size, epochs, steps, aug, intervention_json,
start_ckpt, best_val_acc, best_epoch, test_clean_acc, train_wall_s, revcore_sha`

### trajectory.csv
`model_id, epoch, step, lr, train_loss, train_acc, val_acc, test_clean_acc,
test_jpeg128_q005_acc, is_best, revcore_sha`

### timing.csv (R00)
`arch, regime, img_size, phase (train_epoch|eval_10k|bank_cond), seconds, images,
images_per_s, gpu, workers, compute_env, instance_type, env_id`

### determinism.csv (R00)
`config, repeat, best_val_acc, test_clean_acc, test_jpeg_q5_acc, max_abs_weight_diff_vs_repeat0`

### gate.csv (R00)
`model_id, metric, v1_value, revcore_value, abs_diff, tolerance, pass`

### cache_meta.csv (R01a/R01b)
`cond_id, family, codec, level, resolution_encoded, n, mean_bytes, median_bytes, mean_bpp,
mean_psnr, mean_ssim, encoder_version, command, sha256_of_cache`

### bank_index.csv
`arch, cond_id, model_id, n, file, logits_sha256, labels_sha256, revcore_sha, mcdrop_passes`

### metrics.csv of a bank job (R03a/b/c, R07c)
`job_id, model_id, revcore_sha, seed, n_images, arch, regime, variant, cond_id, family, mcdrop_passes, acc, top5,
ece15, adaece15, nll, brier, conf_wrong, conf_right` (+ `acc_masked4` for `exdark4`; OOD cells carry `msp_mean`,
`energy_mean` instead of the label-based columns)

### bank_timing.csv
`job_id, arch, cond_id, K, n, seconds, skipped, mcdrop_passes, amp, revcore_sha`

### budget.csv (results/merged, tools/budget.py)
`basis_timing, notebook, status (finished|running|todo), basis (actual|model|plan), shards, accelerator,
provisional_h, projected_h, note`

### stitch.csv (R08c)
`arch, cut, front_model, back_model, pair_type (scr→pre|pre→scr|pre→pre|scr→scr|imnet→scr),
cond_id, acc, stitch_train_acc, revcore_sha`

### layer_probe.csv (R08c, R12b)
`arch, model_id, regime, seed, layer_name, layer_index, depth_norm, metric
(rdelta_q005|rdelta_q010|rdelta_q030|cka_q005|...|hfi|grating_f{f}|band_lp08|...),
value, n_images`

### cka_ft.csv (R08c)
`arch, seed, layer_name, depth_norm, cka_debiased, act_var_min, excluded (bool)`

### heatmap_summary.csv (R12a) + `heatmaps/<model_id>_eps{e}.npz` (`err[31,31]`, `freqs`)
`model_id, eps, mean_err, low_band_err, mid_band_err, high_band_err, clean_err`

### cue_conflict.csv (R12b)
`model_id, n_pairs, n_decisive, n_shape, n_texture, shape_bias, ci_lo, ci_hi, alpha`

### repr.csv (R12b)
`arch, pair_type, model_a, model_b, layer_name, depth_norm, cka_debiased` and
`db.csv`: `model_id, space (raw|tsne), db_index, n`

### linprobe.csv (R10)
`arch, extractor (imnet_raw|random|ft_pre|ft_scr|tin_std|tin_photo|...), seed, l2,
cond_id, acc`

## Merged / analysis tables (results/merged/)

### A01_core_metrics.csv (long format; produced from bank)
`arch, regime, seed, model_id, cond_id, family, n, acc, top5, ece15, adaece15, dece_l2,
nll, brier, conf_wrong, conf_right, aurc, acc_cov80`

### A01_mce.csv
`arch, regime, seed, mce, rel_mce_meanratio, rel_mce_ratiomeans, ce_<corr> ×15`

### stats_<topic>.csv (one template for every comparison — R2.10)
`topic, family, arch, contrast (e.g. pre-scr), metric, cond_id_or_group, n_seeds,
mean_a, sd_a, mean_b, sd_b, mean_diff, sd_diff, t, p_t, p_t_holm, w_stat, p_w, p_w_holm,
dz, dz_ci_lo, dz_ci_hi, gz, bca_lo, bca_hi, hboot_lo, hboot_hi, tost_p (if applicable),
mcnemar_fisher_p (if applicable), min_detectable_dz, per_seed_diffs (JSON list)`

### A02_crossover.csv
`arch, variant (jpeg128_pil420|jpeg32_pil420|jpeg128_pil444|jpeg128_cv2|mjpeg128|...),
axis (quality|bpp|psnr), qstar_meancurve, qstar_median_seeds, ci_lo, ci_hi, n_seeds,
multi_cross_frac, censored_frac, grid (JSON)`

### A02_codec_curves.csv
`arch, regime, codec, resolution, level, mean_bpp, mean_psnr, acc_mean, acc_sd, hb_lo, hb_hi, n_seeds`

### A02_lowlight.csv
`arch, family (add|pg|exdark_light|exdark_sigma), cell, acc_pre, acc_scr, diff, hb_lo, hb_hi,
p_holm, near_chance, reversal_significant`

### A03_calibration.csv
`arch, regime, method (uncal|ts_clean|ts_loco|ts_oracle|ens5|ens10|ens5_ts|mcdrop), cond_id,
ece15, adaece15, dece_l2, nll, brier, conf_wrong, aurc, T (if TS), n_members`

### A03_effective_robustness.csv
`arch, model_id, regime, epoch_or_variant, clean_acc, jpeg_q5_acc, predicted_from_scratch_fit,
er, fit_slope, fit_intercept, axis_transform`

### A04_* (generalisation, augmentation, prevention, data-eff, probes) — same long format
as A01 plus `dataset`, `policy`, `source` columns.

### A05_* (layer-wise, frequency, shape, repr) — from per-job CSVs above, plus
`A05_ladder.csv`: `arch, seed, intervention, k_or_i, clean_acc, jpeg_q005_acc, ...`.

## Evidence digests (results/evidence/<comment_id>.md) — written by S15
Header: comment text (verbatim), verdict (supported / partially / not supported /
reframed), key numbers with CIs, figure/table file paths, caveats, and the exact CSV rows
backing each number.
