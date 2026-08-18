# NOTEBOOKS.md — What's in each notebook, and how they're meant to run

This is the per-notebook reference. For dataset-attach instructions, GPU-hour budgets,
and the Kaggle-Dataset-chaining mechanics, see `KAGGLE_GUIDE.md` — this file focuses on
**what each notebook actually contains, cell by cell, and what it produces.**

All 10 notebooks live in `notebooks/` and are deliberately "thin": every cell either
(a) does environment/mount verification, (b) shells out to `experiments/run.py`, or
(c) summarizes `results/`. **No experiment logic is written inside any notebook cell**
— that all lives in `experiments/e*.py` and `src/`, so it's testable and resumable
outside the notebook runtime. If you want to know exactly what a run does, read the
`experiments/eN_*.py` file it calls, not the notebook.

---

## Run order

```
kaggle_phase0_audit.ipynb   (gate — must pass before trusting anything downstream)
        │
        ▼
kaggle_e2.ipynb             (cheap; decision point on the central mechanism claim)
        │
        ▼
kaggle_e5.ipynb             (expensive, ~18 GPU-h; produces the 10-seed checkpoints E7 reuses)
        │
        ├──▶ kaggle_e1.ipynb
        ├──▶ kaggle_e4.ipynb
        └──▶ kaggle_e7.ipynb   (reuses E5's seeds — run E5 first or this is more expensive)
                │
                ▼
        kaggle_e6.ipynb        (needs phase0's MobileNetV3-pretrained checkpoint)
                │
                ▼
        kaggle_e8.ipynb        (needs Tiny-ImageNet, same as E1)
                │
                ▼
        kaggle_e3.ipynb + kaggle_e9.ipynb   (either order; both are closing arguments)
```

Full rationale for this order is in `Context/CLAUDE.md` §5 and `Context/PROGRESS.md`.
Every notebook after phase0 will still run standalone if you skip ahead — `get_or_train_model`
(`experiments/_common.py`) trains its own copy of a model on the spot if it can't find a
matching checkpoint. Skipping ahead just costs more GPU-time, it doesn't produce wrong
results.

---

## `kaggle_phase0_audit.ipynb` — 17 cells

**Purpose:** train the 6 original (arch × regime) baseline models and run the
reproduction gate. This is the notebook that decides whether the refactor is trustworthy.

| # | Cell | What it does |
|---|---|---|
| 1 | markdown | Datasets-to-attach list + "do not proceed" warning |
| 2 | code | Mount verification: walks `/kaggle/input`, prints the tree 4 levels deep |
| 3 | code | `sys.path` setup, `os.chdir` to the project root |
| 4 | markdown | Section header: unit tests |
| 5 | code | Runs `pytest tests/test_determinism.py tests/test_metrics.py -v`; **asserts exit code 0** — the notebook stops here if determinism/metrics are broken, before spending any GPU time |
| 6 | markdown | Section header: baseline training |
| 7–12 | code ×6 | `python experiments/run.py --exp e0 --arch {arch} --regime {regime} --seed 42 --resume`, once per (mobilenetv3/shufflenetv2/mobilevit) × (scratch/pretrained) — each trains one model, evaluates clean + JPEG q=5, writes a row to `results/e0_baseline.csv`, and checkpoints to `/kaggle/working/ckpt/base_{arch}_{regime}_42.pt` |
| 13 | markdown | Section header: reproduction gate |
| 14 | code | Runs `pytest tests/test_reproduction.py -v -s` — retrains MobileNetV3 scratch+pretrained under the test's own config (independent of cells 7–12) and checks clean/JPEG accuracy against `Context/CLAUDE.md` §3 targets, ±0.3/±1.0 points |
| 15 | code | Prints `results/manifest.json`'s completed tuples |
| 16 | code | Lists every CSV in `results/` |
| 17 | markdown | Instructions: commit, save `/kaggle/working/` as a Kaggle Dataset for downstream notebooks |

**Produces:** `results/e0_baseline.csv`, 6 checkpoints under `/kaggle/working/ckpt/base_*`, `results/manifest.json` entries for `e0`.

**Depends on:** nothing — this is the root of the chain.

---

## `kaggle_e1.ipynb` — E1, Tiny-ImageNet scale study — 8 cells

| # | Cell | What it does |
|---|---|---|
| 1 | markdown | Purpose + dataset list (CIFAR-10, Tiny-ImageNet, Tiny-ImageNet-C) |
| 2 | code | Mount check |
| 3 | code | `sys.path` / `chdir` setup |
| 4 | code | Prints already-completed `(exp,arch,regime,seed)` tuples from the manifest |
| 5 | markdown | "Run E1" header |
| 6 | code | `python experiments/run.py --exp e1 --arch mobilenetv3 --regime pretrained --seed 42 --resume` |
| 7 | markdown | "Results" header |
| 8 | code | Lists `results/*.csv` |

**What cell 6 actually runs** (`experiments/e1_scale.py`): trains **all 3 archs × 2
regimes × 3 seeds** (`[42, 123, 2026]`) on Tiny-ImageNet-200 at 128×128, 30 epochs
(same count both regimes, per the frozen-recipe discipline). The `--arch`/`--regime`
flags on the notebook's CLI call are accepted by `run.py` but E1's `run()` ignores
per-call arch/regime and always sweeps the full grid internally — the flags exist so
`run.py`'s interface stays uniform across experiments, not because E1 is
single-model. Evaluates on Tiny-ImageNet-C (15 corruptions × 5 severities, if attached)
and JPEG q=5. Reports the full 200-class result with an explicit ImageNet-overlap
caveat; the class-disjoint control subset is **not built** (no WordNet closure
attached — see `AUDIT.md` / `Context/PROGRESS.md`).

**Produces:** `results/e1_tinyimagenet_percorruption.csv` (per-corruption, per-severity accuracy), `results/e1_tinyimagenet_summary.csv` (clean/JPEG/mCE + overlap caveat text).

**Depends on:** phase0 not strictly required (E1 trains its own Tiny-ImageNet models from scratch/pretrained-ImageNet-init, independent of phase0's CIFAR-10 checkpoints).

---

## `kaggle_e2.ipynb` — E2, frequency-domain mechanism — 8 cells

Same 8-cell skeleton as E1 (mount check → path setup → manifest → run → results).
Cell 6: `python experiments/run.py --exp e2 --arch mobilenetv3 --regime pretrained --seed 42 --resume`.

**What it actually runs** (`experiments/e2_frequency.py`): for **all 3 archs**, loads
or trains both regimes via `get_or_train_model` (reuses phase0's checkpoints if
attached), then:
- **E2a** band-pass sweep: `fft_filter` at radii `[4,8,12,16,24,32,48,64]`, low- and
  high-pass, on the full CIFAR-10 test set.
- **E2c** JPEG crossover: accuracy at qualities `[1,2,3,5,8,10,15,20,30,50,70,90,100]`,
  finds the interpolated crossover quality q\* per arch.
- **E2b** Fourier heat maps: per-arch eps calibration (targets a 5–10pt clean-accuracy
  drop), then a 32×32 grid of (u,v) frequency-coordinate perturbations, 2× (one per
  regime) `.npz` files per arch.
- A decision-point check: does the pretrained model's accuracy drop faster than
  scratch's under increasing low-pass filtering? Written to `e2_decision_point.csv`
  and logged prominently — **this is the central mechanistic claim of the paper.**

**Produces:** `e2a_bandpass.csv`, `e2c_jpeg_sweep.csv`, `e2c_crossover.csv`,
`e2b_fourier_summary.csv`, `e2b_fourier_heatmap_{arch}_{regime}.npz` (6 files),
`e2_decision_point.csv`.

**Depends on:** phase0's checkpoints (optional but recommended — otherwise trains 6 models from scratch first, which is most of phase0's cost again).

---

## `kaggle_e3.ipynb` — E3, real shape-bias + Eq.4 proxy validation — 8 cells

Cell 6: `--exp e3`. Runs `experiments/e3_shapebias.py` for all 3 archs × 2 regimes:
computes the Eq.4 CIFAR-10-C proxy (texture-disrupting vs shape-disrupting corruption
accuracy ratio) for all 6 models, then attempts AdaIN cue-conflict generation (trains a
short-lived decoder if none is cached) and measures real shape-bias by classifying
cue-conflict images. Falls back to proxy-only if AdaIN training fails or no painting
corpus is attached (default: falls back to using CIFAR-10 itself as the "style"
source — logged, not silent). Correlates proxy vs. real scores (Pearson + Spearman)
across all 6 models; validates the proxy if r > 0.8.

**Produces:** `results/e3_shapebias.csv` (per-arch/regime proxy + real score + correlation columns).

**Depends on:** phase0's checkpoints (for the 6 models); CIFAR-10-C.

---

## `kaggle_e4.ipynb` — E4, SOTA baselines — 8 cells

Cell 6: `--exp e4`. Runs `experiments/e4_sota.py`: trains MobileNetV3 + ShuffleNetV2,
3 seeds each, under 4 conditions — scratch+AugMix, pretrained+AugMix,
pretrained+PixMix, pretrained+photometric_aug — 12 training runs total. AugMix uses
the JSD consistency loss; its op set deliberately excludes brightness/JPEG-like ops
(`src/train/augment.py` docstring — otherwise this experiment would be circular).
PixMix falls back to a documented "DeepAugment-lite" scheme without a fractal mixing
set attached. Evaluates full suite per condition: clean, JPEG q=5, mCE (15
corruptions), ECE.

**Produces:** `results/e4_sota_comparison.csv`.

**Depends on:** phase0 not required (trains its own models under each augmentation condition from scratch/pretrained init).

---

## `kaggle_e5.ipynb` — E5, statistical power repair — 8 cells

Cell 6: `--exp e5`. Runs `experiments/e5_statistics.py`: for MobileNetV3 +
ShuffleNetV2 (MobileViT deprioritized per quota), sweeps **10 seeds**
(`[42,123,2026,7,1337,2718,31415,8,99,555]`), evaluates clean accuracy and mCE over
**all 15** CIFAR-10-C corruptions on the **full 10,000-image** test set (not the
original's 1,000/severity subsample). Runs the full statistics battery (paired t,
Wilcoxon, Cohen's d + CI, BCa bootstrap, Holm-Bonferroni across the 15 per-corruption
tests) on every headline comparison. Separately evaluates OOD with ≥2,000 images:
near-OOD (CIFAR-100, all classes) and far-OOD (SVHN, DTD).

**This is the most expensive notebook (~18 GPU-h) — expect to span multiple 9-hour
sessions.** Every training call inside checkpoints per-epoch and auto-resumes, so
just re-run the cell after a session restart.

**Produces:** `results/e5_statistics.csv` (one row per comparison, every statistic), `results/e5_ood.csv`.

**Depends on:** phase0 not required (trains its own 10-seed sweep), but running phase0 first lets seed-42 reuse phase0's checkpoint instead of retraining it.

---

## `kaggle_e6.ipynb` — E6, layer-wise localisation — 8 cells

Cell 6: `--exp e6`. Runs `experiments/e6_localization.py`: **MobileNetV3 only, seed 42
only** (stated limitation, matches `Context/CLAUDE.md` phase 6). Loads the
phase0 pretrained checkpoint via `get_or_train_model`. Three sub-experiments:
- **E6a** re-init ladder: for k=1..N, re-initializes the first k (then last k) stages,
  fine-tunes on clean CIFAR-10, measures JPEG q=5 accuracy.
- **E6b** freeze ladder: for k=1..N, freezes the first k stages during fine-tuning,
  measures JPEG q=5 accuracy.
- **E6c** per-layer CKA: fine-tunes a copy of the pretrained model on JPEG-augmented
  data (mirrors the original notebook's cell 57 recipe — LR 5e-5, 3 epochs), then
  computes linear CKA per conv layer between the fine-tuned and original model on the
  **train** split's raw images (not test — avoids evaluation leakage).

**Produces:** `results/e6_layer_localization.csv` (k, direction, JPEG accuracy), `results/e6_cka_per_layer.csv`.

**Depends on:** phase0's MobileNetV3-pretrained checkpoint (will train one on the spot if missing).

---

## `kaggle_e7.ipynb` — E7, calibration remedies — 8 cells

Cell 6: `--exp e7`. Runs `experiments/e7_calibration.py`: for all 3 archs × 2 regimes
× 3 seeds (or E5's 10 seeds if you point it there), computes: uncalibrated ECE/NLL/
Brier, temperature scaling fit on clean val (realistic case) applied to clean AND
corrupted sets, temperature scaling fit on the matching corrupted set (oracle upper
bound), MC dropout (20 stochastic passes), and a deep ensemble across seeds (free —
reuses already-trained logits, no extra training). Answers explicitly: does the
pretrained-vs-scratch ECE gap survive clean-fit temperature scaling?

**Produces:** `results/e7_calibration_remedies.csv` (arch, regime, method, corruption, severity, ece, nll, brier), `results/e7_gap_survival_verdict.csv`.

**Depends on:** E5's checkpoints for the full 10-seed ensemble to be meaningful; falls back to its own 3-seed sweep otherwise.

---

## `kaggle_e8.ipynb` — E8, photometric-aware pretraining (the Q1 lever) — 8 cells

Cell 6: `--exp e8`. Runs `experiments/e8_prevention.py`: pretrains MobileNetV3 from
**random init** on Tiny-ImageNet-200 under two regimes — (A) standard augmentation,
(B) standard + `photometric_aug` — 30 epochs each. Transfers **both** backbones to
CIFAR-10 with the identical base fine-tuning recipe, 3 seeds each. Evaluates all
**four** source conditions: random-init, ImageNet-standard, Tiny-IN-standard (the
essential control), Tiny-IN-photometric. Full suite per condition: clean, mCE, JPEG
q=5, low-light, ECE clean/corrupted, data efficiency @ 2,250 images, linear probe.

**Produces:** `results/e8_prevention.csv` (the centrepiece table), `results/e8_verdict.csv` (headline numbers: does photometric pretraining eliminate the JPEG reversal while keeping the data-efficiency benefit?).

**Depends on:** Tiny-ImageNet (same as E1); phase0 not required.

---

## `kaggle_e9.ipynb` — E9, real-data validation — 8 cells

Cell 6: `--exp e9`. Runs `experiments/e9_realdata.py`: for all 3 archs × 2 regimes,
evaluates ExDark restricted to the 4 classes that map onto CIFAR-10
(Boat→ship, Car→automobile, Cat→cat, Dog→dog) as masked 4-way classification (logits
outside the 4 allowed classes are masked to -inf before argmax). Separately compares
PIL JPEG q=5 vs. a real ffmpeg MJPEG encode/decode pass, to confirm the JPEG deficit
isn't an artifact of PIL's specific encoder. Falls back to PIL JPEG (logged) if
ffmpeg isn't on PATH.

**Produces:** `results/e9_realdata.csv` (arch, regime, eval type, value, n_images, caveat column noting the domain gap beyond illumination).

**Depends on:** phase0's checkpoints (optional); ExDark dataset attached.

---

## Common structure every `kaggle_eN.ipynb` shares (E1–E9)

All nine follow the identical 8-cell skeleton generated from one template
(`experiments/run.py` is the single dispatch point, so the notebooks never diverge in
structure — only in which `--exp` flag and which datasets are attached):

1. Markdown: purpose + datasets to attach + prerequisite note
2. Code: mount verification (`os.walk('/kaggle/input')`)
3. Code: `sys.path`/`chdir` setup
4. Code: print `results/manifest.json`'s completed tuples
5. Markdown: "Run {EXP}" header, notes `--resume` is safe to re-run
6. Code: `subprocess.run([... "experiments/run.py", "--exp", "{exp}", "--arch", "mobilenetv3", "--regime", "pretrained", "--seed", "42", "--resume"])`
7. Markdown: "Results" header
8. Code: lists every CSV under `results/`

The `--arch`/`--regime`/`--seed` flags on cell 6 are there for CLI uniformity; most
experiment `run()` functions (E1, E4, E5, E8) ignore them and sweep their own
hardcoded grids/seed lists internally — check the corresponding `experiments/eN_*.py`
if you need to know exactly which combinations a given `--exp` call actually produces.
