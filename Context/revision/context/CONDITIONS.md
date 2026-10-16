# CONDITIONS.md — evaluation-condition registry

Every evaluation input is a **condition** with a stable `cond_id`. The registry lives in
`revcore/conditions.py` as a list of dataclasses; this file is its specification. The
registry is the only place conditions are defined; profiles are named lists of cond_ids.

Common fields: `cond_id`, `family`, `params` (dict), `source` (dataset), `n_images`,
`resolution_encoded` (for codecs), `label_space` (`c10`, `c10_masked4`, `c10_masked9`,
`ood`, …), `kind` (`cached_bitstream`, `cached_array`, `on_the_fly`, `external`).

Raw eval image = CIFAR-10 test image → Resize(146) → CenterCrop(128) → ToTensor
([0,1] float). "@128" conditions transform this tensor. "@32" conditions transform the
original 32×32 PIL image and then apply the eval transform. Normalisation (ImageNet) is
always applied last, inside the model wrapper.

---

## 1. Clean and standard sets

| cond_id | Definition | n |
|---|---|---|
| `clean_test` | CIFAR-10 test, eval transform | 10,000 |
| `clean_val` | CIFAR-10 validation split (split-seed 42) | 5,000 |
| `c10c_{corr}_s{1..5}` | CIFAR-10-C, 15 corruptions × 5 severities, full | 10,000 each (75 conds) |
| `mblur9` | v1 motion blur, horizontal 9-px line kernel on raw 128 | 10,000 |
| `c101` | CIFAR-10.1 v6 (fetched in R01a) | 2,000 |
| `cbar_{corr}_s{1..5}` | CIFAR-10-C̄ (Mintun et al. 2021; generated in R01a with the official code; 10 corruptions: blue_noise_sample, brownish_noise, checkerboard_cutout, circular_motion_blur, inverse_sparkles, lines, pinch_and_twirl, ripple, sparkles, transverse_chromatic_abberation) | 10,000 each (50 conds) |
| `ood_c100` | CIFAR-100 test | 10,000 |
| `ood_svhn` | SVHN test | 26,032 |
| `ood_dtd` | DTD, all images, Resize146/CenterCrop128 | 5,640 |
| `exdark4` | ExDark Boat/Car/Cat/Dog → ship/automobile/cat/dog; logits masked to 4 classes | 2,853 |

CIFAR-10-C corruption names: gaussian_noise, shot_noise, impulse_noise, defocus_blur,
glass_blur, motion_blur, zoom_blur, snow, frost, fog, brightness, contrast,
elastic_transform, pixelate, jpeg_compression.

## 2. JPEG (Pillow / OpenCV), bitstream-cached in R01a

Quality grid `QFULL` = {1,2,…,30} ∪ {35,40,…,100} (44 levels).
Quality grid `QSUB` = {1,2,3,5,8,10,15,20,30,50,90} (11 levels).

| cond_id pattern | Definition |
|---|---|
| `jpeg128_pil420_q{QQQ}` (QFULL) | v1 `jpeg()` exactly: raw 128 tensor → ToPILImage (truncation) → Pillow JPEG quality q, default subsampling (assert 4:2:0 from header) → decode → tensor. **Must be byte-identical to v1.** |
| `jpeg32_pil420_q{QQQ}` (QFULL) | original 32×32 PIL → Pillow JPEG q (4:2:0) → decode → eval transform |
| `jpeg128_pil444_q{QQQ}` (QSUB) | as v1 but `subsampling=0` (4:4:4) |
| `jpeg128_cv2_q{QQQ}` (QSUB) | raw 128 uint8 (same truncation) → `cv2.imencode('.jpg', BGR, [IMWRITE_JPEG_QUALITY, q])` → decode |

Quality is zero-padded to 3 digits in IDs (`q005`). Metadata per condition: mean/median
bytes, mean bpp (8·bytes/(H·W) at encoded resolution), mean PSNR and SSIM vs the uint8
source at encoded resolution, library versions.

## 3. Other codecs (bitstream/container cached in R01a; ffmpeg must exist — no fallback)

| cond_id pattern | Levels | Encoding |
|---|---|---|
| `mjpeg{128,32}_qv{NN}` | qv ∈ {2,4,8,12,16,20,24,31} (+ {40,60,90,120} if F2 confirms bpp keeps falling) | ffmpeg rawvideo rgb24 in → `-c:v mjpeg -pix_fmt yuvj420p -q:v NN [-qmin 1 -qmax 255]` → decode rawvideo rgb24 |
| `webp{128,32}_q{QQQ}` | {0,5,10,20,30,50,75,90} | Pillow `save(format='WEBP', quality=q, method=4)` |
| `x264{128,32}_crf{NN}` | {18,24,30,36,42,48,51} | ffmpeg `-c:v libx264 -preset medium -x264-params keyint=1:scenecut=0 -pix_fmt yuv420p -crf NN` |
| `x265{128,32}_crf{NN}` | same | `-c:v libx265 -x265-params keyint=1 -crf NN` (only if available; else D-entry) |

All 10,000 frames of one condition are encoded as ONE all-intra stream (frame order =
test index); per-frame bytes from `ffprobe -show_packets`. For 32×32 frames x264/x265
need even dims (OK). Decoded frames must equal 10,000 (assert).

## 4. Low-light (on the fly, deterministic)

| cond_id pattern | Definition |
|---|---|
| `ll_add_b{B}_n{S}` | v1 `low_light`: clip(x·B + N(0,S²)), keyed RNG per v1 (F1). B ∈ {1.00,0.60,0.40,0.25,0.15,0.08}, S ∈ {0.00,0.03,0.06,0.10,0.15} → 30 conds |
| `ll_pg_b{B}_a{A}_g{G}` | Poisson–Gaussian (EXPERIMENTS X12): B ∈ {0.40,0.25,0.15,0.08}, A ∈ {1000,300,100}, G ∈ {0,1}; read σ 0.01; keyed RNG sha256(('pg', idx, B, A, G, 0)) → 24 conds |

## 5. Frequency probes (on the fly)

| cond_id pattern | Definition |
|---|---|
| `lp_r{RR}` | v1 `fft_filter` low-pass: keep frequencies with radius ≤ R (centred 2-D FFT on raw 128, per channel), real part, clip. R ∈ {2,4,6,8,10,12,16,20,24,32,40,48,56,64} |
| `hp_r{RR}` | high-pass counterpart (keep radius > R), same R set |

(Fourier heat maps are not bank conditions; they are produced by R12a directly.)

## 6. Transfer-dataset conditions (X6)

For GTSRB (`gt_`), Food-disjoint (`fd_`), Tiny-IN-B (`tb_`), Tiny-IN-200 (`ti_`):
`{p}clean`, `{p}jpegN_q{QQQ}` (native-resolution JPEG before resize; Q ∈
{1,2,3,5,8,10,15,20,30,50,75,90}), `{p}jpegR_q{QQQ}` (JPEG at train resolution, same Q;
Tiny-IN and GTSRB only), `{p}webpN_q{QQQ}` and `{p}mjpegN_qv{NN}` (4 levels each:
webp {0,10,30,75}; mjpeg {2,12,24,31}), `{p}ll_add_b{B}_n{S}` (6×5),
`{p}ll_pg_*` (8 cells: B ∈ {0.25,0.08} × A ∈ {300,100} × G ∈ {0,1}),
`{p}cstyle_{corr}_s{k}` (`imagecorruptions` 15×5 on a fixed stratified 1,000-image
subset; GTSRB/Food only; cached PNG in R01b), `{p}tinc_{corr}_s{k}` (Tiny-IN-C;
Tiny-IN only).

## 7. Profiles

| Profile | Members | Used for |
|---|---|---|
| `core` | clean_test, clean_val, c10c_* (75), mblur9, jpeg128_pil420_* (44), ll_add_* (30), lp_* (14), hp_* (14), ood_c100, ood_svhn, ood_dtd, c101, exdark4 | all 60 core models |
| `extended` | jpeg32_pil420_* (44), jpeg128_pil444_* (11), jpeg128_cv2_* (11), mjpeg*, webp*, x264*, x265*, ll_pg_* (24), cbar_* (50) | ext5 core models |
| `mcdrop` | clean_test, clean_val, c10c_*_s2, c10c_*_s4, jpeg128_pil420_q005, ll_add_b0.25_n0.06, ll_add_b0.08_n0.00 — each with 20 MC-dropout passes (mean softmax stored) | mnv3 core models |
| `aug` | clean_test, clean_val, c10c_* (75), cbar_* (50), c101, jpeg128_pil420_* (44), webp128_* (8), ll_add_* (30), lp_* (14), ood_* (3) | X10, X14 models |
| `ladder` | clean_test, clean_val, jpeg128_pil420_q{003,005,008,010,020,050}, jpeg32_pil420_q005, c10c_*_s3 (15), ll_add_b0.25_n0.06, ll_add_b0.08_n0.00 | X8a/b/e models |
| `stitch` | clean_test, jpeg128_pil420_q{003,005,008,010}, c10c_gaussian_noise_s3, ll_add_b0.25_n0.06 | X8c |
| `traj` | clean_test, jpeg128_pil420_q005 (accuracy only, logged per epoch) | X1, X7 |
| `dataeff` | clean_test, clean_val, jpeg128_pil420_q005, jpeg128_pil420_q010 | X13b |
| `xfer` | §6 conditions for the dataset | X6a |
| `tin` | §6 conditions for Tiny-IN-B / Tiny-IN-200 | X6b, X6c |
