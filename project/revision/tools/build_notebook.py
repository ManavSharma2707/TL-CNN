"""Generate a self-contained runner notebook from a job manifest (CLAUDE.md section 3).

usage: python tools/build_notebook.py jobs/R00.jsonl [--shard i/n] [--gpus 2] [--internet]
                                      [--accelerator "GPU T4 x1"] [--hours 1.5]

The notebook embeds every revcore module (one `%%writefile` cell per module), the job
manifest, and the sha256 of the embedded sources, which it re-verifies when it runs.
Nothing is imported from outside the notebook; only data is attached as input. Outputs are
cleared and the notebook contains no account / dataset-owner identifiers.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REV)

from bundle_sha import bundle_sha  # noqa: E402

SRC_ROOT = '/kaggle/working/revcore_src'
WORK = '/kaggle/working'

# The re-bank notebooks (tools/make_S13c.py): re-evaluate every model of an architecture and profile in one bank job from the checkpoints, then run the contrast job on them.
REBANK_META = {'title': 'Re-bank of logit banks that were overwritten by per-seed / per-cut bank jobs (all models of an architecture and profile in one job, from the checkpoints of '
                        'the attached output dataset), followed by the hierarchical bootstrap of the A04 / A05 contrasts on the fresh banks',
               'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '0.5-1.5', 'time_budget_h': 6, 'num_workers': 4, 'publish': ''}

# The contrast notebooks (hierarchical seed x image bootstrap of the A04 / A05 contrasts, tools/make_S13b.py) share one header.
CONTRAST_META = {'title': 'Hierarchical (seed x image) bootstrap of paired model contrasts of the A04 / A05 analyses (generalisation, augmentation, prevention, data efficiency, '
                          'layer ladders, stitching), image level on the logit banks of the attached output datasets',
                 'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '0.2-0.8, CPU only', 'time_budget_h': 6, 'publish': ''}

# Notebook-level metadata shown in the header (neutral text only).
META = {
    'R00': {'title': 'Gate, environment capture, timing, determinism, library check, ImageNet weights export',
            'accelerator': 'GPU T4 x1', 'internet': True, 'hours': 1.5,
            'publish': 'the `weights/` folder of the output as a dataset whose name contains `tlcnn-weights`'},
    'R01a': {'title': 'CIFAR-10 caches: JPEG / WebP / MJPEG / H.264 / H.265 bitstreams, CIFAR-10-C-bar, CIFAR-10.1, fractals',
             'accelerator': 'CPU (no GPU)', 'internet': True, 'hours': 5, 'pip': [],
             'publish': 'the output as a dataset whose name contains `tlcnn-cache-c10`'},
    'R01b': {'title': 'External-dataset preparation: Tiny-IN A/B split, Food-disjoint, GTSRB index, ExDark sigma-hat, '
                      'STL-10 style pool + AdaIN weights, C-style corruption caches',
             'accelerator': 'CPU (no GPU)', 'internet': True, 'hours': 4, 'pip': ['imagecorruptions', 'PyWavelets'],
             'publish': 'the output as a dataset whose name contains `tlcnn-cache-ext`'},
    'R01c': {'title': 'STL-10 style pool + AdaIN weights (the R01b job that needs a labelled STL-10 copy)',
             'accelerator': 'CPU (no GPU)', 'internet': True, 'hours': 0.3, 'pip': [],
             'publish': 'merged with the R01b output into the dataset `tlcnn-cache-ext` by the publisher notebook'},
    'R01d': {'title': 'ExDark index (R01b job ext_exdark re-run alone): exdark4_index.csv with lighting type and noise sigma-hat',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': 0.2, 'pip': [],
             'publish': 'merged with the R01c output into the dataset `tlcnn-cache-ext` by the publisher notebook'},
    'R01e': {'title': 'Tiny-ImageNet WordNet-disjoint A/B split (R01b job ext_tin_split re-run alone)',
             'accelerator': 'CPU (no GPU)', 'internet': True, 'hours': 0.3, 'pip': [],
             'publish': 'merged into the dataset `tlcnn-cache-ext` by the publisher notebook'},
    'R01f': {'title': 'GTSRB index and its C-style corruption caches (R01b jobs ext_gtsrb + ext_cstyle__gtsrb re-run alone)',
             'accelerator': 'CPU (no GPU)', 'internet': True, 'hours': 0.7, 'pip': ['imagecorruptions', 'PyWavelets'],
             'publish': 'merged into the dataset `tlcnn-cache-ext` by the publisher notebook'},
    'R01g': {'title': 'Food-disjoint index and its C-style corruption caches (R01b jobs ext_food + ext_cstyle__food re-run alone)',
             'accelerator': 'CPU (no GPU)', 'internet': True, 'hours': 1.8, 'pip': ['imagecorruptions', 'PyWavelets'],
             'publish': 'merged into the dataset `tlcnn-cache-ext` by the publisher notebook'},
    'R04a': {'title': 'X6a GTSRB (43 classes, 128 px): MobileNetV3 / ShuffleNetV2 / MobileViT x {ImageNet, scratch} x 3 seeds, with the xfer_gt condition bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 6.2,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R04a`'},
    'R04b': {'title': 'X6a Food-disjoint (90 classes, 224 px), MobileViT x {ImageNet, scratch} x 3 seeds, with the xfer_fd condition bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 4.4,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R04b`'},
    'R04c': {'title': 'X6a Food-disjoint (90 classes, 224 px), MobileNetV3 x {ImageNet, scratch} x 3 seeds, with the xfer_fd condition bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 4.2,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R04c`'},
    'R04d': {'title': 'X6a Food-disjoint (90 classes, 224 px), ShuffleNetV2 x {ImageNet, scratch} x 3 seeds, with the xfer_fd condition bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 4.2,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R04d`'},
    'R05a': {'title': 'X6b MobileNetV3: pre-training on Tiny-ImageNet classes A (seeds 42, 123), transfer to classes B from {A-pretrained, scratch, ImageNet} x 5 seeds, with the xfer_tb bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 6.5,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R05a`'},
    'R05b': {'title': 'X6b MobileViT: pre-training on Tiny-ImageNet classes A (seed 42), transfer to classes B from {A-pretrained, scratch, ImageNet} x 3 seeds, with the xfer_tb bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 3.9,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R05b`'},
    'R05c': {'title': 'X6b ShuffleNetV2: pre-training on Tiny-ImageNet classes A (seed 42), transfer to classes B from {A-pretrained, scratch, ImageNet} x 5 seeds, with the xfer_tb bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 5.7,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R05c`'},
    'R06a': {'title': 'X6c Tiny-ImageNet-200 (30 epochs), MobileNetV3 x {ImageNet, scratch} x 3 seeds, with the xfer_ti bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 9.6,
             'time_budget_h': 10.5,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R06a`'},
    'R06b': {'title': 'X6c Tiny-ImageNet-200 (30 epochs), MobileViT seeds 42, 123 x {ImageNet, scratch}, with the xfer_ti bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 6.6,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R06b`'},
    'R06c': {'title': 'X6c Tiny-ImageNet-200 (30 epochs), MobileViT seed 2026 x {ImageNet, scratch}, with the xfer_ti bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 3.5,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R06c`'},
    'R06d': {'title': 'X6c Tiny-ImageNet-200 (30 epochs), ShuffleNetV2 x {ImageNet, scratch} x 3 seeds, with the xfer_ti bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 9.5,
             'time_budget_h': 10.5,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R06d`'},
    'R02a': {'title': 'X1 core grid, MobileNetV3-Small: seeds 0-6 trained (pretrained + scratch) with trajectories and epoch snapshots; phase0 seeds 42/123/2026 imported',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 4.3,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R02a`'},
    'R02b': {'title': 'X1 core grid, ShuffleNetV2 x0.5: seeds 0-6 trained (pretrained + scratch) with trajectories and epoch snapshots; phase0 seeds 42/123/2026 imported',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 4.3,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R02b`'},
    'R02c': {'title': 'X1 core grid, MobileViT-XXS: trained (pretrained + scratch) with trajectories and epoch snapshots (shard 1: seeds 0-3 + phase0 import; shard 2: seeds 4-6)',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '2.6 (shard 1) / 1.9 (shard 2)',
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R02c-s1` (shard 1) or `tlcnn-out-R02c-s2` (shard 2)'},
    'R07a': {'title': 'X7 long scratch runs (60 epochs), MobileNetV3-Small and ShuffleNetV2 x 3 seeds',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 8.6,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R07a`'},
    'R07b': {'title': 'X7 long scratch runs (60 epochs), MobileViT-XXS x seeds 42, 123',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 3.1,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R07b`'},
    'R08a': {'title': 'X8 MobileNetV3-Small layer localisation: shard 1 = cumulative re-init / freeze ladders (X8a, 33 runs x seeds 42/123/2026), shard 2 = single-stage re-init (X8b, 26 runs); each seed group is followed by a `ladder` bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '9.5 (shard 1) / 7.5 (shard 2)', 'time_budget_h': 10.5,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R08a-s1` (shard 1) or `tlcnn-out-R08a-s2` (shard 2)'},
    'R08b': {'title': 'X8 layer localisation: shard 1 = ShuffleNetV2 ladders (X8a) + MobileNetV3 plasticity controls (X8e), shard 2 = MobileViT ladders (X8a); each seed group is followed by a `ladder` bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '7.9 (shard 1) / 5.7 (shard 2)', 'time_budget_h': 10.5,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R08b-s1` (shard 1) or `tlcnn-out-R08b-s2` (shard 2)'},
    'R08c': {'title': 'X8 representation experiments: shard 1 = per-layer probes of raw-ImageNet / pretrained / scratch models (X8d) + JPEG fine-tuning with CKA (X8f), shard 2 = model stitching (X8c, 120 stitched networks) with `stitch` banks',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '6.1 (shard 1) / 6.7 (shard 2)',
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R08c-s1` (shard 1) or `tlcnn-out-R08c-s2` (shard 2)'},
    'R09a': {'title': 'X10a augmentation comparability: the base recipe plus one policy (AugMix with JSD loss, PixMix with fractals, photometric, scratch + AugMix) x 3 seeds, with the `aug` condition bank; shard 1 = MobileNetV3, 2 = ShuffleNetV2, 3 = MobileViT seeds 42 / 123, 4 = MobileViT seed 2026',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '6.2 (shard 1) / 6.4 (shard 2) / 4.8 (shard 3) / 2.5 (shard 4), measured on a T4 with 4 loader workers', 'time_budget_h': 10.5, 'num_workers': 4,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R09a-s1` ... `-s4` (shard number)'},
    'R09b': {'title': 'X10b/c/e/f augmentation comparability: held-out photometric, WebP-only, brightness-only, matched-ops AugMix (shards 1-2: MobileNetV3, ShuffleNetV2), scratch + photometric and low-pass augmentation (shard 3: MobileNetV3; shard 4: ShuffleNetV2 and MobileViT), with the `aug` condition bank',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '5.7 (shard 1) / 5.9 (shard 2) / 3.1 (shard 3) / 5.8 (shard 4), measured on a T4 with 4 loader workers', 'time_budget_h': 10.5, 'num_workers': 4,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R09b-s1` ... `-s4` (shard number)'},
    'R10': {'title': 'X13 linear probes and step-matched data efficiency, one architecture per shard (1 = MobileNetV3, 2 = ShuffleNetV2, 3 = MobileViT): 10 frozen-feature probes (raw ImageNet, random, CIFAR-trained pretrained / scratch), 18 step-matched runs (n = 500 / 2250 / 10000 x pretrained / scratch x 3 seeds, 2,112 optimiser steps) and 6 runs of the v1 protocol, with a `dataeff` condition bank',
            'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '6.7 (shard 1) / 6.7 (shard 2) / 7.1 (shard 3)', 'time_budget_h': 10.5, 'num_workers': 4,
            'publish': 'the output as a dataset whose name contains `tlcnn-out-R10-s1` (MobileNetV3), `-s2` (ShuffleNetV2) or `-s3` (MobileViT)'},
    'R11': {'title': 'X14 prevention at source, MobileNetV3: pre-training on Tiny-ImageNet-200 (30 epochs; branches tinstd, tinphoto, tinphotoho = base recipe without / with the photo / held-out photo policy), a linear probe of each backbone, CIFAR-10 transfer (3 seeds) and step-matched n = 2250 runs (3 seeds), with `aug` and `dataeff` condition banks; shard 1 = pre-training seed 42 (tinstd, tinphoto), 2 = seed 123 (tinstd, tinphoto), 3 = seed 42 tinphotoho',
            'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '8.9 (shard 1) / 8.9 (shard 2) / 5.0 (shard 3); up to ~10 if the first Tiny-ImageNet epoch is as slow as in R06a', 'time_budget_h': 10.5, 'num_workers': 4,
            'publish': 'the output as a dataset whose name contains `tlcnn-out-R11-s1`, `-s2` or `-s3` (shard number)'},
    'R12a': {'title': 'X9a Fourier sensitivity heat maps, fixed (unit-L2 real Fourier basis, eps 4 and 8, 1,000 test images, 31 x 31 frequencies) and a pilot sweep of eps (7 x 7 frequencies, 200 images): 18 models = 3 architectures x {pretrained, scratch} x 3 seeds; shard 1 = MobileNetV3 + ShuffleNetV2, shard 2 = MobileViT',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '0.9 (shard 1) / 1.1 (shard 2), measured on a T4', 'num_workers': 4,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R12a-s1` or `-s2`'},
    'R12b': {'title': 'X9e cue-conflict shape bias (AdaIN, 3,600 stimuli stylised once, ImageNet-normalised, 9-way masked decisions, 30 models) and X16 representation re-measurement (debiased CKA of 25 model pairs per architecture, Davies-Bouldin of the embeddings raw and t-SNE)',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 0.6, 'num_workers': 4,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R12b`'},
    'A01a': {'title': 'S10 analysis A01 (X1-X3), MobileNetV3-Small, image level on the core logit bank: shard 1 = every core condition x 20 models with the full metric set (debiased ECE, AURC, accuracy at 80 % coverage), shard 2 = OOD detection (MSP / energy / max-logit; CIFAR-100, SVHN, DTD) with a hierarchical bootstrap, shard 3 = hierarchical (seed x image) bootstrap of the pretrained - scratch differences (clean, JPEG q5, 75 corruption cells, per-corruption error, mCE, relative mCE, ECE) and McNemar tests',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '0.2 (shard 1) / 0.4 (shard 2) / 0.2 (shard 3), CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A01b': {'title': 'S10 analysis A01 (X1-X3), ShuffleNetV2 x0.5, image level on the core logit bank (shard 1 = metric set, shard 2 = OOD, shard 3 = hierarchical bootstrap and McNemar)',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '0.2 (shard 1) / 0.4 (shard 2) / 0.2 (shard 3), CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A01c': {'title': 'S10 analysis A01 (X1-X3), MobileViT-XXS, image level on the core logit bank (shard 1 = metric set, shard 2 = OOD, shard 3 = hierarchical bootstrap and McNemar)',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '0.2 (shard 1) / 0.4 (shard 2) / 0.2 (shard 3), CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A02a': {'title': 'S11 analysis A02 (X4, X5, X12), MobileNetV3-Small, image level on the core and extended logit banks: shard 1 = 44-level JPEG curve at 128 px (20 models), shard 2 = native-32 JPEG, 4:4:4 and OpenCV JPEG (10 models), shard 3 = MJPEG / WebP / H.264 / H.265 at 128 and 32 px (10 models), shard 4 = low-light grids (additive, Poisson-Gaussian) and ExDark strata; hierarchical bootstrap and McNemar',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '0.5 (shard 1) / 0.5 (shard 2) / 0.4 (shard 3) / 0.3 (shard 4), CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A02b': {'title': 'S11 analysis A02 (X4, X5, X12), ShuffleNetV2 x0.5, image level on the core and extended logit banks: shard 1 = 44-level JPEG curve at 128 px (20 models), shard 2 = native-32 JPEG, 4:4:4 and OpenCV JPEG (10 models), shard 3 = MJPEG / WebP / H.264 / H.265 at 128 and 32 px (10 models), shard 4 = low-light grids (additive, Poisson-Gaussian) and ExDark strata; hierarchical bootstrap and McNemar',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '0.5 (shard 1) / 0.5 (shard 2) / 0.4 (shard 3) / 0.3 (shard 4), CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A02c': {'title': 'S11 analysis A02 (X4, X5, X12), MobileViT-XXS, image level on the core and extended logit banks: shard 1 = 44-level JPEG curve at 128 px (20 models), shard 2 = native-32 JPEG, 4:4:4 and OpenCV JPEG (10 models), shard 3 = MJPEG / WebP / H.264 / H.265 at 128 and 32 px (10 models), shard 4 = low-light grids (additive, Poisson-Gaussian) and ExDark strata; hierarchical bootstrap and McNemar',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '0.5 (shard 1) / 0.5 (shard 2) / 0.4 (shard 3) / 0.3 (shard 4), CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A03a': {'title': 'S12 analysis A03 (X11), MobileNetV3-Small, calibration remedies on a like-for-like basis from the core logit bank: uncalibrated, temperature scaling (clean validation, leave-one-corruption-out, oracle halves), seed ensembles (5 / 10, with and without temperature scaling) and MC dropout (MobileNetV3), on clean, 75 CIFAR-10-C cells, JPEG q3-q20 and four low-light cells, with hierarchical bootstrap of the pretrained - scratch gaps and reliability bins',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '1.0, CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A03b': {'title': 'S12 analysis A03 (X11), ShuffleNetV2 x0.5, calibration remedies on a like-for-like basis from the core logit bank: uncalibrated, temperature scaling (clean validation, leave-one-corruption-out, oracle halves), seed ensembles (5 / 10, with and without temperature scaling) and MC dropout (MobileNetV3), on clean, 75 CIFAR-10-C cells, JPEG q3-q20 and four low-light cells, with hierarchical bootstrap of the pretrained - scratch gaps and reliability bins',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '1.0, CPU only', 'time_budget_h': 6,
             'publish': ''},
    'A03c': {'title': 'S12 analysis A03 (X11), MobileViT-XXS, calibration remedies on a like-for-like basis from the core logit bank: uncalibrated, temperature scaling (clean validation, leave-one-corruption-out, oracle halves), seed ensembles (5 / 10, with and without temperature scaling) and MC dropout (MobileNetV3), on clean, 75 CIFAR-10-C cells, JPEG q3-q20 and four low-light cells, with hierarchical bootstrap of the pretrained - scratch gaps and reliability bins',
             'accelerator': 'CPU (no GPU)', 'internet': False, 'hours': '1.0, CPU only', 'time_budget_h': 6,
             'publish': ''},
    'R13a': {'title': 'F23 MobileViT input normalisation, part 1: X8c type 5 (raw ImageNet front -> scratch back, cuts 2 and 3, 3 seeds) and the raw-ImageNet layer probes with the native un-normalised [0,1] input',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 0.8, 'num_workers': 4,
             'publish': ''},
    'R13b': {'title': 'F23 MobileViT input normalisation, part 2 (control): the pretrained MobileViT of seeds 42 / 123 / 2026 fine-tuned with the base recipe on the native un-normalised input, core bank profile',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 1.6, 'num_workers': 4,
             'publish': ''},
    'R12chk': {'title': 'Check run for the R12 notebooks: the real S08 job handlers on the real inputs at reduced size (timing of the heat-map sweep per architecture, the full cue-conflict stimulus set and scoring, CKA and Davies-Bouldin on a few models), and the projected full-job times',
               'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 0.4, 'time_budget_h': 1.0, 'num_workers': 4,
               'publish': ''},
    'R10chk': {'title': 'Check run for the R10 / R11 notebooks: the real job handlers (Tiny-ImageNet-200 pre-training with a policy, CIFAR-10 transfer, step-matched and v1-protocol runs, linear probes, a `dataeff` bank) with short epoch counts on the real inputs, and the projected full-job times',
               'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 0.6, 'time_budget_h': 1.5, 'num_workers': 4,
               'publish': ''},
    'R09chk': {'title': 'Check run for the R09 notebooks: 40 real optimiser steps per architecture and augmentation policy on the real inputs, loader-worker scaling, GPU memory, and one evaluation condition of every family of the `aug` profile',
               'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 0.7, 'time_budget_h': 1.5, 'num_workers': 3,
               'publish': ''},
    'R03a': {'title': 'Logit bank, MobileNetV3-Small: core profile (20 models), extended profile (ext5 seeds, 10 models), MC dropout (20 passes)',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 3.3,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R03a`'},
    'R03b': {'title': 'Logit bank, ShuffleNetV2 x0.5: core profile (20 models), extended profile (ext5 seeds, 10 models)',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 2.1,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R03b`'},
    'R03c': {'title': 'Logit bank, MobileViT-XXS (shard 1: core profile, 20 models; shard 2: extended profile, ext5 seeds, 10 models)',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': '3.9 (shard 1) / 2.3 (shard 2)',
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R03c-s1` (shard 1) or `tlcnn-out-R03c-s2` (shard 2)'},
    'R07c': {'title': 'Logit bank of the eight X7 long scratch models (60 epochs): core profile',
             'accelerator': 'GPU T4 x1', 'internet': False, 'hours': 1.1,
             'publish': 'the output as a dataset whose name contains `tlcnn-out-R07c`'},
}


def module_files():
    d = os.path.join(REV, 'revcore')
    return sorted(f for f in os.listdir(d) if f.endswith('.py'))


def code_cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': src.splitlines(keepends=True)}


def md_cell(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src.splitlines(keepends=True)}


def build(manifest_path, shard=None, gpus=1, internet=None, accelerator=None, hours=None, out_dir=None):
    from revcore import jobs as jobs_mod, preflight

    stem = os.path.splitext(os.path.basename(manifest_path))[0]
    nb_id = stem.split('_')[0]
    meta = META.get(nb_id) or (CONTRAST_META if nb_id.startswith('C_') else REBANK_META if nb_id.startswith('R14') else {})
    internet = meta.get('internet', False) if internet is None else internet
    accelerator = accelerator or meta.get('accelerator', 'GPU T4 x1')
    hours = hours or meta.get('hours', '?')
    job_list = jobs_mod.load_manifest(manifest_path)
    if shard:
        i, n = (int(v) for v in shard.split('/'))
        job_list = [j for k, j in enumerate(job_list) if k % n == i - 1]
    manifest_text = jobs_mod.dump_manifest(job_list)
    sha = bundle_sha(os.path.join(REV, 'revcore'))

    reqs = preflight.requirements_for_jobs(job_list)
    req_lines = '\n'.join(f'- {name} -- {producer}' for name, _r, producer in reqs) or '- (none)'
    header = f"""# {nb_id}{'' if not shard else ' (shard ' + shard + ')'} -- {meta.get('title', stem)}

Self-contained runner notebook generated from `jobs/{os.path.basename(manifest_path)}`.
**Do not edit** -- regenerate with `tools/build_notebook.py`. It embeds the complete `revcore`
source, the job manifest and the source hash below; no code is imported from anywhere else.

| | |
|---|---|
| jobs in this notebook | {len(job_list)} |
| accelerator | {accelerator}{' (two lanes, one per GPU)' if gpus == 2 else ''} |
| internet | {'**ON**' if internet else 'off'} |
| expected runtime | ~{hours} h (time guard: no new job after {meta.get('time_budget_h', 8)} h, resumable) |
| embedded revcore_sha | `{sha}` |

**Required data inputs** (attached as input data; located by folder-name fragment):
{req_lines}

**After the run:** {('publish ' + meta['publish'] + '. ') if meta.get('publish') else ''}Download the output
(`results_bundle.zip` has the small result files) for ingestion.
"""
    cells = [md_cell(header)]
    pip_libs = meta.get('pip') or []
    if pip_libs:
        # third-party library only (no code of ours); --no-deps keeps the preinstalled numpy / opencv stack
        cells.append(code_cell(
            "import os, subprocess, sys\n"
            "if os.environ.get('REVCORE_SMOKE') != '1':\n"
            f"    for lib in {pip_libs!r}:\n"
            "        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', lib], check=True)\n"))
    cells.append(code_cell(
        "import os, sys, json, hashlib\n"
        f"SRC_ROOT = '{SRC_ROOT}'\n"
        f"WORK = '{WORK}'\n"
        "os.makedirs(SRC_ROOT + '/revcore', exist_ok=True)\n"
        "os.makedirs(WORK, exist_ok=True)\n"
        "os.environ.setdefault('REVCORE_WORK', WORK)\n"
        + (f"os.environ.setdefault('TIME_BUDGET_H', '{meta['time_budget_h']}')\n" if meta.get('time_budget_h') else '')
        + (f"os.environ.setdefault('REVCORE_NUM_WORKERS', str(max(2, min({meta['num_workers']}, os.cpu_count() or 4))))\n" if meta.get('num_workers') else '')
        + "print('writing embedded revcore sources to', SRC_ROOT)\n"))
    for fn in module_files():
        text = open(os.path.join(REV, 'revcore', fn), encoding='utf-8').read().replace('\r\n', '\n')
        text = text.rstrip('\n') + '\n'
        cells.append(code_cell(f'%%writefile {SRC_ROOT}/revcore/{fn}\n{text}'))
    cells.append(code_cell(
        f"EMBEDDED_SHA = '{sha}'\n"
        "sys.path.insert(0, SRC_ROOT)\n"
        "import revcore.env as _env\n"
        "assert os.path.abspath(_env.__file__).startswith(os.path.abspath(SRC_ROOT)), "
        "('revcore imported from outside the notebook', _env.__file__)\n"
        "_sha = _env.revcore_sha()\n"
        "print('revcore_sha (recomputed over the written files):', _sha)\n"
        "assert _sha == EMBEDDED_SHA, 'embedded sources were truncated or edited: sha mismatch'\n"))
    cells.append(code_cell(f"%%writefile {WORK}/manifest.jsonl\n{manifest_text}"))
    setup = ["import os", f"os.chdir(WORK)"]
    if internet:
        setup.append("if os.environ.get('REVCORE_SMOKE') != '1':   # internet-on notebook: library weight download permitted\n"
                     "    os.environ['REVCORE_ALLOW_DOWNLOAD'] = '1'")
    setup += ["from revcore import env, config, jobs, preflight, runner",
              "env_info = env.write_env_json(os.path.join(config.work_dir(), 'env.json'))",
              "print(json.dumps(env_info, indent=2, default=str))"]
    cells.append(code_cell('\n'.join(setup) + '\n'))
    cells.append(code_cell(
        "MANIFEST = os.path.join(config.work_dir(), 'manifest.jsonl')\n"
        "JOBS = jobs.load_manifest(MANIFEST)\n"
        "preflight.check(preflight.requirements_for_jobs(JOBS))\n"))
    shard_arg = 'None'     # the shard's jobs are already the embedded manifest; sharding again would drop jobs (S03 fix)
    cells.append(code_cell(
        "run_error = None\n"
        "try:\n"
        f"    result = runner.run(MANIFEST, shard={shard_arg}, gpus={gpus})\n"
        "except runner.JobsFailed as e:\n"
        "    run_error, result = e, None\n"
        "    print('JOBS FAILED:', e)\n"))
    cells.append(code_cell(
        "import glob, shutil, zipfile\n"
        "out = config.out_dir()\n"
        "done = sorted(glob.glob(os.path.join(out, '*', 'done.json')))\n"
        "failed = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(out, '*', 'error.txt')))\n"
        "print(f'done jobs: {len(done)} / {len(JOBS)}; failed: {len(failed)}')\n"
        "total = sum(os.path.getsize(os.path.join(r, f)) for r, _d, fs in os.walk(config.work_dir()) for f in fs)\n"
        "print(f'disk usage of working dir: {total/1e9:.2f} GB')\n"
        "with zipfile.ZipFile(os.path.join(config.work_dir(), 'results_bundle.zip'), 'w', zipfile.ZIP_DEFLATED) as z:\n"
        "    for pat in ('out/*/*.csv', 'out/*/done.json', 'out/*/error.txt', 'out/*/*.json', 'summary/*.csv',\n"
        "                'env.json', 'run_log*.txt', 'manifest.jsonl', 'weights/weights_manifest.json'):\n"
        "        for p in glob.glob(os.path.join(config.work_dir(), pat)):\n"
        "            z.write(p, os.path.relpath(p, config.work_dir()))\n"
        "print('wrote results_bundle.zip')\n"))
    cells.append(code_cell(
        "gate_failed = [os.path.basename(os.path.dirname(p)) for p in done\n"
        "               if json.load(open(p)).get('summary', {}).get('gate_pass') is False]\n"
        "if gate_failed:\n"
        "    print('GATE FAILED:', gate_failed)\n"
        "if run_error is not None:\n"
        "    # D-047: a failed job must not turn the whole run red -- the trained checkpoints of the other jobs would\n"
        "    # then be unusable as inputs of the next notebook (R06c: 6 h of training behind a failed bank job).\n"
        "    # The failure is recorded in FAILED_JOBS.txt, the run log and the job's error.txt; ingest / validate\n"
        "    # report every manifest job without done.json.\n"
        "    open(os.path.join(config.work_dir(), 'FAILED_JOBS.txt'), 'w').write(str(run_error) + chr(10))\n"
        "    print('#' * 72)\n"
        "    print('JOBS FAILED (the notebook still completes so that its output can be reused):', run_error)\n"
        "    print('#' * 72)\n"
        "if config.SMOKE:\n"
        "    print('SMOKE mode: gate results are not enforced (random stand-in weights)')\n"
        "elif gate_failed:\n"
        "    raise RuntimeError(f'gate failures: {gate_failed}')\n"
        "print('ALL DONE' if run_error is None else 'DONE WITH FAILED JOBS')\n"))

    nb = {'cells': cells,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    # nbformat 4.5 requires cell ids
    for k, c in enumerate(nb['cells']):
        c['id'] = f'cell{k:03d}'
    suffix = ''
    if shard:
        suffix += '_s' + shard.split('/')[0]
    if gpus == 2:
        suffix += '_x2'
    out = os.path.join(out_dir or os.path.join(REV, 'notebooks'), f'rev_{stem}{suffix}.ipynb')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    return out, sha


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('--shard')
    ap.add_argument('--gpus', type=int, default=1, choices=(1, 2))
    ap.add_argument('--internet', action='store_true', default=None)
    ap.add_argument('--accelerator')
    ap.add_argument('--hours')
    ap.add_argument('--out-dir')
    a = ap.parse_args()
    path, sha = build(a.manifest, a.shard, a.gpus, a.internet, a.accelerator, a.hours, a.out_dir)
    print(f'built {path}\nembedded revcore_sha {sha}')
