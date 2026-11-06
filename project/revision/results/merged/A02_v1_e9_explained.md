# Why the v1 JPEG and MJPEG results looked contradictory (E9)

Pillow JPEG is a real libjpeg(-turbo) codec; the v1 difference was the operating point, not synthetic versus real compression.

- PIL JPEG q5 at 128 px (the v1 headline condition): 0.496 bits per pixel, PSNR 26.26 dB.
- ffmpeg MJPEG q:v 31 (the coarsest v1 setting) at 128 px: 0.346 bits per pixel, PSNR 32.12 dB, i.e. a lower bit rate
  than PIL q5 but 5.9 dB higher PSNR: the two encoders spend their bits differently, so the bit rate alone does not
  match the operating points (statement per architecture below).
- ffmpeg MJPEG at 128 px, achieved operating points:

| condition | bpp | PSNR (dB) |
|---|---|---|
| mjpeg128_qv02 | 1.151 | 43.19 |
| mjpeg128_qv04 | 0.790 | 40.88 |
| mjpeg128_qv08 | 0.570 | 38.03 |
| mjpeg128_qv12 | 0.481 | 36.26 |
| mjpeg128_qv16 | 0.430 | 34.98 |
| mjpeg128_qv20 | 0.397 | 33.98 |
| mjpeg128_qv24 | 0.373 | 33.18 |
| mjpeg128_qv31 | 0.346 | 32.12 |
| mjpeg128_qv40 | 0.323 | 31.02 |
| mjpeg128_qv60 | 0.297 | 29.43 |
| mjpeg128_qv90 | 0.282 | 27.96 |
| mjpeg128_qv120 | 0.275 | 27.02 |

Crossover on the PSNR axis (pretrained = scratch), 128 px, hierarchical 95 % intervals:

| arch | codec (128 px) | crossover PSNR (dB) | 95 % CI | note |
|---|---|---|---|---|
| mobilenetv3 | jpeg128_pil420 | 28.79 | 28.56 - 29.00 |  |
| mobilenetv3 | mjpeg128 | nan | nan - nan | pretrained better already at the coarsest level measured |
| mobilenetv3 | webp128 | nan | 29.44 - 29.59 | pretrained better already at the coarsest level measured |
| mobilenetv3 | x264128 | 28.89 | 28.73 - 29.04 |  |
| mobilenetv3 | x265128 | 28.18 | 27.89 - 28.48 |  |
| mobilevit | jpeg128_pil420 | 31.41 | 31.17 - 31.68 |  |
| mobilevit | mjpeg128 | 33.16 | 32.93 - 33.41 |  |
| mobilevit | webp128 | 30.96 | 30.77 - 31.13 |  |
| mobilevit | x264128 | 30.03 | 29.93 - 30.14 |  |
| mobilevit | x265128 | 29.65 | 29.36 - 29.92 |  |
| shufflenetv2 | jpeg128_pil420 | 33.37 | 33.18 - 33.55 |  |
| shufflenetv2 | mjpeg128 | 35.31 | 35.16 - 35.48 |  |
| shufflenetv2 | webp128 | nan | nan - nan | pretrained better already at the coarsest level measured |
| shufflenetv2 | x264128 | 27.66 | 27.43 - 27.87 |  |
| shufflenetv2 | x265128 | 26.75 | 26.53 - 26.96 |  |

Position of MJPEG q:v 31 (PSNR 32.1 dB) relative to each architecture's MJPEG crossover:

- mobilenetv3: pretrained is better than scratch over the whole measured MJPEG range (no crossover): the v1 MJPEG row shows no deficit.
- shufflenetv2: the MJPEG crossover is at 35.3 dB (CI 35.2 - 35.5); q:v 31 lies below it, i.e. pretrained is worse than scratch there.
- mobilevit: the MJPEG crossover is at 33.2 dB (CI 32.9 - 33.4); q:v 31 lies below it, i.e. pretrained is worse than scratch there.

The claim 'pretrained models lose to scratch at aggressive compression' therefore holds below the crossover of each codec and architecture and
nowhere else; `A02_matched_bpp.csv` gives the deficit at matched bit rates, which differs between encoders.
