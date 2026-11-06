# A02 crossover estimator (facts for the methods text)

- Curves: `jpeg128_pil420` (44 qualities Q = 1..30, 35, 40, ..., 100; the 128-px evaluation image is compressed), `jpeg32_pil420`
  (the same grid, compression at the native 32 x 32 pixels, then the evaluation transform), `jpeg128_pil444` and `jpeg128_cv2`
  (11 qualities: 1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 90). Codec study: MJPEG, WebP, H.264 and H.265 all-intra at 128 and at 32 px.
- d(x) = accuracy of the pretrained models minus accuracy of the scratch models (mean over seeds), x ascending on the axis
  (JPEG quality, mean bits per pixel of the encoded image, or mean PSNR against the uint8 source at the encoded resolution).
- q* is the first x at which d changes sign from negative to non-negative, located by linear interpolation between the two bracketing
  grid points. `multi_cross_frac` is the share of resamples with more than one sign change (the first is reported); a curve that is
  non-negative at the first point is censored `<min`, one that never becomes non-negative `>max`; `censored_frac` is their share.
- Point estimates: q* of the seed-mean curve (`qstar_meancurve`) and the median of the per-seed q*_s (`qstar_median_seeds`, seeds without a
  crossing are left out and counted in `seed_censored`).
- Interval: hierarchical bootstrap, B = 10,000 resamples of seeds (with replacement) and, independently, of test-image indices (the same
  indices for both regimes, all seeds and all levels of a resample); the difference curve is recomputed per resample and q* re-estimated;
  95 % percentile interval over the resamples that have a crossing. Intervals are NaN where fewer than 20 resamples have one.
- Bit rates and PSNR are properties of the encoded images (`R01a_cache_meta.csv`), identical for all models, so they are applied after the
  bootstrap: the quality, bpp and PSNR axes use the same replicate curves.
- q* is a property of this dataset (CIFAR-10 test), resolution, encoder and subsampling; it is not a universal deployment threshold.
