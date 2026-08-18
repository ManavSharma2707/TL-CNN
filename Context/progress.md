# PROGRESS.md — Experiment Tracker

> **Update this at the end of every session.** It is the handoff between sessions and
> the record of what has actually been established.

**Last updated:** 2026-08-08 (follow-up verification pass, same day)
**Current phase:** Phase 0 COMPLETE (code + local static/synthetic verification) — awaiting your Kaggle run of the reproduction gate
**GPU quota used this week:** 0 / ~30 h (all Phase 0 work done off-Kaggle; no GPU/data available in this environment)

**Follow-up verification pass (this entry):** re-audited the codebase written in the
prior session cell by cell rather than trusting it as-is. Found and fixed 2 more real
bugs (items 4-5 below) via synthetic smoke tests exercising the actual checkpoint/
resume cycle and the actual notebook CLI invocation pattern, not just import checks.
Also confirmed: all 3 architectures build with param counts matching
Context/CLAUDE.md sec 3 exactly against the currently-installed torch 2.13/torchvision
0.28/timm 1.0.28; full eval pipeline (accuracy/corruption/OOD/adversarial/augment)
runs end-to-end on synthetic tensors without error; all 10 experiments
(e0-e9) register and dispatch correctly through `experiments/run.py`; all 10
`configs/*.yaml` load with the expected frozen-recipe values (12 epochs / 128px for
the CIFAR-10 experiments, 30 epochs for the two Tiny-ImageNet ones, augmix flagged
correctly on e4). Still true: nothing here proves the actual reported NUMBERS are
correct -- only that the code that will produce them is free of the bug classes a
local CPU-only environment can catch. The Kaggle reproduction gate is still the only
thing that validates the numbers themselves.

### What actually happened this session

All package code for Phase 0 AND all nine experiments (E1–E9) was written, per your
instruction to complete every phase before reporting. This environment has no GPU and
no attached CIFAR-10/CIFAR-10-C/etc. datasets, so nothing here was validated against
real numbers — validation was: (1) full `py_compile` syntax pass, (2) every `src/`
module and all 10 `experiments/e*.py` modules import cleanly with real
torch/torchvision/timm installed locally, (3) `build_model` param counts verified
against the CURRENTLY installed torchvision 0.28/timm 1.0.28 (all three match the
frozen `EXPECTED_PARAM_COUNTS`), (4) the full `tests/` suite (23 tests) passes,
(5) a synthetic-tensor smoke test exercised the actual trainer/checkpoint/resume loop,
every eval module, and augment functions end-to-end — this is where two real bugs
were caught and fixed (see below). `tests/test_reproduction.py` is the one thing that
could NOT be run here (needs GPU + real CIFAR-10) — it auto-skips locally and must be
run via `notebooks/kaggle_phase0_audit.ipynb` on your end. **Nothing downstream should
be trusted as numerically correct until that gate passes on Kaggle.**

### Bugs found and fixed during verification

1. **`linear_cka` (src/eval/representation.py) computed the wrong quantity.** Used
   sample-space Gram matrices (`X @ X.T`, n×n) instead of feature-space covariance
   matrices (`X.T @ X`, d×d) in the CKA formula. These are NOT mathematically
   equivalent despite the superficially similar code. Caught by a unit test asserting
   near-zero CKA for two unrelated random matrices — the buggy version returned 0.87.
   This would have silently corrupted every CKA number in the paper (the "never
   converge at any depth" finding, and E6c's per-layer localization). Fixed.
2. **`deterministic_rng` (src/utils/seeding.py) originally used Python's builtin
   `hash()`** to derive a seed from `(image_idx, brightness, sigma, seed)`. Builtin
   `hash()` of strings is randomized per-process by default (`PYTHONHASHSEED`), so the
   exact bug this function exists to fix (AUDIT.md sec 3.1) would have persisted
   across process restarts even though it "worked" within one process. Fixed to use
   `hashlib.sha256` before any test caught it in production — caught during writing,
   confirmed by `test_deterministic_rng_hash_stable_across_process_semantics`.
3. **Trainer resume had no config-consistency guard.** Resuming a checkpoint with a
   different `epochs` or `steps_per_epoch` than the one it was saved under corrupts
   the OneCycleLR schedule and fails deep inside torch with a cryptic error
   (`"Tried to step 9 times..."`), caught by the smoke test. Added an explicit
   `ValueError` at resume time naming the mismatch, so a Kaggle session that
   accidentally reruns with a changed config fails loudly and immediately instead of
   silently training with a broken LR schedule.
4. **`save_checkpoint` only persisted the CURRENT epoch's weights, not the
   best-val-accuracy weights** (`src/utils/checkpoint.py`). `trainer.py` tracked
   `best_state` in memory only; on a kill-and-resume, the recovered "best" model
   silently became whichever epoch was last on disk, not the actual best epoch —
   violating the recipe's own "checkpoint = best validation accuracy" contract
   (Context/CLAUDE.md sec 4). Fixed by adding a `best_model` field to the checkpoint
   payload, threaded through `trainer.py`'s save/resume. Verified with a synthetic
   kill-and-resume test: resumed weights now match an uninterrupted run's best
   weights bit-for-bit (`torch.equal`), and best_val_acc matches to full precision.
5. **`e0_baseline.run()` ignored `--arch`/`--regime` and swept all 6 combos on every
   call** (`experiments/e0_baseline.py`), while `kaggle_phase0_audit.ipynb`'s 6 cells
   each call it once per combo expecting ONE model trained/evaluated per cell.
   Training was a cheap no-op on repeat (checkpoint already complete), but full-test-
   set clean+JPEG evaluation is NOT cached, so this was a real ~6x redundant-eval cost
   at gate time, and it silently contradicted `NOTEBOOKS.md`'s documented per-cell
   behaviour. Fixed: `--arch`/`--regime` now restrict to one combo by default
   (matching the notebook), with an explicit `--sweep_all true` opt-in for the old
   behaviour. This surfaced a second bug: `write_csv` always overwrites, so once e0
   writes one row per call instead of six, six sequential calls would leave only the
   last cell's row on disk. Added `upsert_csv_rows` (merges by arch/regime/seed key,
   rewrites the file) and switched e0 to use it. Verified with a synthetic test:
   3 sequential single-row calls accumulate to 3 rows, and re-running an existing
   combo updates its row in place rather than duplicating it.

### Known limitations of what shipped (read before running)

- **E3 (AdaIN)**: no painting corpus is attached to this project. Falls back to using
  CIFAR-10 itself as the "style" source, clearly logged/recorded in the output — not
  a silent substitution, but not canonical AdaIN either. Attach WikiArt/Painter-by-
  Numbers for the real thing (see KAGGLE_GUIDE.md §4).
- **E4 PixMix**: no fractal/feature-viz mixing set attached; falls back to a
  documented "DeepAugment-lite" (mixes with an AugMix view of the same image). Same
  caveat as above.
- **E1 3.4(b) class-disjoint control**: NOT implemented for real — building a true
  WordNet ancestor/descendant closure against ImageNet-1k's synsets needs `nltk`'s
  wordnet corpus and a class-to-synset mapping, neither of which is attached. The code
  returns `None` and documents why rather than fabricating a "disjoint" subset; only
  path (a), the full 200-class result with the overlap caveat, is currently produced.
- **E9 ffmpeg fallback**: if ffmpeg isn't on PATH, `mjpeg_compress` falls back to PIL
  JPEG with a logged warning — defeats the point of that specific comparison, watch
  the logs.
- **E2c bootstrap CI on q\***: the crossover-quality point estimate is computed, but
  the per-image correctness arrays needed for the full 2,000-resample bootstrap CI
  aren't retained in the current pass (memory/simplicity tradeoff) — `e2c_crossover.csv`
  ships `ci_low`/`ci_high` as `None` with a note. `bootstrap_crossover_ci` exists and
  is unit-testable; wiring it through the E2 script to retain per-image arrays is a
  ~20-line follow-up if the paper needs the CI for the abstract number.
- None of E1/E4/E5/E6/E7/E8's actual TRAINED numbers exist yet — only the code that
  produces them. Every number currently in this file under "headline numbers" below is
  still a placeholder from the ORIGINAL notebook (Context/CLAUDE.md §3), not a new run.

---

## Status legend

`⬜ not started` · `🟡 in progress` · `✅ complete` · `❌ failed / blocked` · `⚠️ complete, result contradicts hypothesis`

---

## Phase summary

| Phase | Experiments | Est. GPU-h | Status | Notes |
|---|---|---|---|---|
| 0 | Audit + refactor + reproduction gate | ~1 | ⬜ | Blocks everything |
| 1 | E2 frequency analysis | ~3 | ⬜ | **Decision point** |
| 2 | E5 statistical power | ~18 | ⬜ | Long — run in background |
| 3 | E1 Tiny-ImageNet scale | ~10 | ⬜ | Biggest reviewer objection |
| 4 | E4 SOTA baselines | ~10 | ⬜ | PRL desk-reject risk |
| 5 | E7 calibration remedies | ~2 | ⬜ | Mostly post-hoc |
| 6 | E6 layer localisation | ~4 | ⬜ | Q1 differentiator |
| 7 | E8 photometric pretraining | ~6 | ⬜ | **Q1 lever** |
| 8 | E3 + E9 shape bias, real data | ~2 | ⬜ | Closes soft objections |
| | **Total** | **~56** | | ~2–3 Kaggle weeks |

---

## Phase 0 — Audit and Refactor 🟡 (code complete, gate not yet run)

**Gate: nothing else's NUMBERS can be trusted until 0.5 passes on Kaggle.**
(The code for phases 1-8 was written this session per an explicit "do all phases"
instruction, but is UNVALIDATED against real data/GPU — see session note above.)

- [x] 0.1 Read original notebook end to end; produce `AUDIT.md`
  - [x] every hyperparameter + where set
  - [x] every hardcoded path, magic number, eval sample count
  - [x] every source of nondeterminism (esp. low-light noise resampling)
  - [x] map existing results → paper table/figure
- [x] 0.2 Refactor into package per `ARCHITECTURE.md` (`project/src/...`)
- [x] 0.3 Determinism: `seeding.py`, deterministic corruptions, `test_determinism.py` (12 tests, all pass locally)
- [x] 0.4 Checkpointing: every epoch, RNG state, auto-resume, `manifest.json` (smoke-tested: kill-mid-training resume verified end-to-end)
- [ ] 0.5 **Reproduction gate** — MobileNetV3 seed 42 — **NOT YET RUN, needs your Kaggle GPU+data**:

| Metric | Target | Tolerance | Measured | Pass |
|---|---|---|---|---|
| Clean, scratch | 80.87 | ±0.3 | — | ⬜ |
| Clean, pretrained | 93.89 | ±0.3 | — | ⬜ |
| JPEG q=5, scratch | 69.27 | ±1.0 | — | ⬜ |
| JPEG q=5, pretrained | 46.22 | ±1.0 | — | ⬜ |

Run via `project/notebooks/kaggle_phase0_audit.ipynb`, or directly:
`pytest project/tests/test_reproduction.py -v -s`

**Blockers:** none for the code; the gate itself is blocked on you running it on Kaggle.

---

## Phase 1 — E2 Frequency Analysis ⬜

**Why first:** cheapest experiment, and it validates or kills the paper's central
mechanistic claim before ~50 more GPU-hours are spent defending it.

- [ ] **E2a** Band-pass sweep — radii [4,8,12,16,24,32,48,64], low + high, full 10k test
  - [ ] `results/e2a_bandpass.csv`
  - [ ] figure: accuracy vs radius, 2 panels, ±1 SD bands
- [ ] **E2b** Fourier heat maps — 32×32 grid, 2,000 images/point, eps calibrated per arch
  - [ ] `results/e2b_fourier_heatmap.npz` per model
  - [ ] figure: 2×3 grid, shared colour scale
- [ ] **E2c** JPEG crossover — q ∈ [1..100], full 10k, bootstrap CI on q*
  - [ ] `results/e2c_jpeg_sweep.csv`, `results/e2c_crossover.csv`

### 🔴 DECISION POINT

**Question:** do pretrained models lose accuracy *faster* than scratch under low-pass
filtering (high frequencies progressively removed)?

| Arch | Regime | Acc @ r=64 | @ r=32 | @ r=16 | @ r=8 | Slope |
|---|---|---|---|---|---|---|
| MobileNetV3 | scratch | — | — | — | — | — |
| MobileNetV3 | pretrained | — | — | — | — | — |
| ShuffleNetV2 | scratch | — | — | — | — | — |
| ShuffleNetV2 | pretrained | — | — | — | — | — |
| MobileViT | scratch | — | — | — | — | — |
| MobileViT | pretrained | — | — | — | — | — |

**Verdict:** ⬜ confirmed / ⬜ refuted / ⬜ mixed

**If refuted:** STOP. The high-frequency-texture mechanism is wrong. Do not proceed to
Phases 2–8 on the current framing. Reconsider the explanation first — this is cheaper to
discover now than in review.

**JPEG crossover quality q\*** (deployment-actionable number for the abstract):

| Arch | q* | 95% CI |
|---|---|---|
| MobileNetV3 | — | — |
| ShuffleNetV2 | — | — |
| MobileViT | — | — |

---

## Phase 2 — E5 Statistical Power ⬜

- [ ] 2.1 Seeds 3 → 10: `[42, 123, 2026, 7, 1337, 2718, 31415, 8, 99, 555]`
  - [ ] MobileNetV3 scratch (10 seeds)
  - [ ] MobileNetV3 pretrained (10 seeds)
  - [ ] ShuffleNetV2 scratch (10 seeds)
  - [ ] ShuffleNetV2 pretrained (10 seeds)
  - [ ] MobileViT ×2 (if quota allows — lowest priority)
- [ ] 2.2 Significance over **all 15** corruptions, not the 5-corruption subset
- [ ] 2.3 Parametric evals 768 → full 10,000 images
- [ ] 2.4 OOD 50 → ≥2,000 images (CIFAR-100 near + SVHN/DTD far)
- [ ] 2.5 Full stats battery: paired t, Wilcoxon, Cohen's d, BCa bootstrap, Holm
- [ ] 2.6 Regenerate all tables with CIs → CSV + LaTeX

### Key resolution to record

MobileViT mCE was non-significant at p = 0.1294 with 3 seeds — suspected power problem,
not absence of effect.

| Comparison | p (3 seeds) | p (10 seeds) | Cohen's d | Resolved? |
|---|---|---|---|---|
| MobileViT mCE | 0.1294 | — | — | ⬜ |
| MobileNetV3 mCE | 0.0077 | — | — | ⬜ |
| ShuffleNetV2 mCE | 0.0213 | — | — | ⬜ |

**Headline numbers with CIs (for the abstract):**

| Claim | Point estimate | 95% CI |
|---|---|---|
| JPEG deficit, MobileNetV3 | −23.05 | — |
| JPEG deficit, ShuffleNetV2 | −39.97 | — |
| JPEG deficit, MobileViT | −29.55 | — |
| Low-light advantage (no noise), max | +48.7 | — |
| ECE widening factor, range | 2.5–16× | — |

---

## Phase 3 — E1 Tiny-ImageNet Scale ⬜

- [ ] 3.1 `TinyImageNet` loader + `val/` reorganiser (flat → `val/<wnid>/`)
- [ ] 3.2 Train 3 arch × 2 regimes × 3 seeds, 30 epochs, 128×128
- [ ] 3.3 Evaluate on Tiny-ImageNet-C (15 × 5); JPEG sweep; brightness×noise grid
- [ ] 3.4a Report full 200-class result + explicit overlap caveat
- [ ] 3.4b Class-disjoint control subset (or document why not buildable)
- [ ] 3.5 `results/e1_tinyimagenet_percorruption.csv` + CIFAR-vs-TinyIN comparison figure

### Does the JPEG deficit replicate at scale?

| Arch | CIFAR-10 deficit | Tiny-IN deficit | Same sign? |
|---|---|---|---|
| MobileNetV3 | −23.05 | — | ⬜ |
| ShuffleNetV2 | −39.97 | — | ⬜ |
| MobileViT | −29.55 | — | ⬜ |

**Success criterion:** same sign on ≥2 of 3 architectures.

**Note on the confound:** Tiny-ImageNet classes ⊂ ImageNet-1k, so source–target overlap
is maximal and biases everything *toward* the pretrained model. A deficit that survives
this is a conservative estimate. Frame it that way in the paper.

**If the effect vanishes:** that is publishable too — it means the effect is
resolution- or scale-bound. Reframe the claims honestly rather than burying it.

---

## Phase 4 — E4 SOTA Baselines ⬜

- [ ] 4.1 Implement AugMix (JSD loss; **op set excludes JPEG + brightness**), PixMix,
      `photometric_aug`
- [ ] 4.2 Train MobileNetV3 + ShuffleNetV2 × 3 seeds:
  - [ ] scratch + AugMix
  - [ ] pretrained + AugMix
  - [ ] pretrained + PixMix
  - [ ] pretrained + photometric
- [ ] 4.3 Full evaluation suite per condition
- [ ] 4.4 `results/e4_sota_comparison.csv` + summary markdown

### Two questions to answer explicitly

| Question | Answer |
|---|---|
| Does AugMix eliminate the JPEG deficit for pretrained models? | ⬜ |
| Does AugMix improve accuracy **and** calibration together, while pretraining improves accuracy but degrades calibration — in one controlled setting? | ⬜ |

The second is currently a cross-paper claim in Related Work. Settling it in one pipeline
makes it defensible and probably abstract-worthy.

---

## Phase 5 — E7 Calibration Remedies ⬜

- [ ] Temperature scaling, T fit on **clean** val (realistic case)
- [ ] Temperature scaling, T fit on **corrupted** val (oracle bound)
- [ ] Deep ensemble over existing seeds (**free** — models already trained)
- [ ] MC dropout, 20 passes
- [ ] Label smoothing ε=0.1 (optional, needs retraining)
- [ ] Reliability diagrams, 15 bins, clean + each corruption category
- [ ] `results/e7_calibration_remedies.csv`

### Central question

**Does the pretrained-vs-scratch ECE gap survive temperature scaling fit on clean
validation data?** (Ovadia et al. predict yes.)

| Arch | ECE gap, uncalibrated | After clean-fit temp scaling | Survives? |
|---|---|---|---|
| MobileNetV3 | 0.0374 | — | ⬜ |
| ShuffleNetV2 | 0.0769 | — | ⬜ |
| MobileViT | 0.0287 | — | ⬜ |

**Does deep ensembling close it?** ⬜ — if yes, that is a concrete practitioner
recommendation for the Discussion.

---

## Phase 6 — E6 Layer Localisation ⬜

MobileNetV3 only, 1 seed (state as a limitation).

- [ ] `surgery.py`: `get_stages`, `reinit_stages`, `freeze_stages`
- [ ] **E6a** re-init ladder — first k stages, and mirror with last k
- [ ] **E6b** freeze ladder — freeze first k during fine-tuning
- [ ] **E6c** per-layer CKA between JPEG-fine-tuned and original pretrained model
- [ ] `results/e6_layer_localization.csv` + twin-axis figure

### Re-init ladder — JPEG q=5 accuracy

| k | Re-init FIRST k | Re-init LAST k |
|---|---|---|
| 0 (baseline) | 46.22 | 46.22 |
| 1 | — | — |
| 2 | — | — |
| 3 | — | — |
| 4 | — | — |
| 5 | — | — |

**Is there a sharp knee?** ⬜ — at depth: ___

**Do E6a and E6c point at the same layers?** ⬜ — if yes, triangulated and convincing.

---

## Phase 7 — E8 Photometric-Aware Pretraining ⬜

**The Q1 lever.** Your own Future Work names this as the most interesting open question.

- [ ] 7.1 Pretrain MobileNetV3 from random init on Tiny-ImageNet, 30 epochs:
  - [ ] (A) standard augmentation
  - [ ] (B) standard + photometric (JPEG q∈[5,95] p=0.5; brightness∈[0.1,1.0] + σ∈[0,0.2] p=0.5)
- [ ] 7.2 Transfer both to CIFAR-10, 3 seeds each
- [ ] 7.3 Full evaluation, four source conditions
- [ ] 7.4 `results/e8_prevention.csv`

### The centrepiece table

| Source regime | Clean | mCE | JPEG q5 | Low-light+noise | ECE corrupt | Data eff @2250 |
|---|---|---|---|---|---|---|
| Random init (scratch) | 80.87 | 0.3417 | 69.27 | 11.85 | 0.1172 | 10.00 |
| ImageNet standard | 93.89 | 0.2259 | 46.22 | 8.46 | 0.1546 | 75.32 |
| Tiny-IN standard | — | — | — | — | — | — |
| **Tiny-IN photometric** | — | — | — | — | — | — |

**The Tiny-IN-standard row is the essential control** — without it you cannot separate
"smaller corpus" from "photometrically diverse corpus." Do not omit it.

### Verdict

**Does photometric-aware pretraining retain the data-efficiency and clean-accuracy
benefit while eliminating the JPEG reversal and low-light brittleness?**

⬜ yes / ⬜ no / ⬜ partial

**If yes:** retitle the paper around *prevention*. The contribution shifts from
"here is a hidden flaw" to "here is a flaw, here is where it lives, and here is how to
prevent it." Lead the abstract with this.

---

## Phase 8 — E3 Shape Bias + E9 Real Data ⬜

- [ ] **E3** AdaIN stylization, cue-conflict generation, shape-bias scoring
- [ ] **E3** correlate real measurement vs Eq. 4 proxy across all 6 models
- [ ] **E9** ExDark 4-class eval (Boat→ship, Car→automobile, Cat→cat, Dog→dog)
- [ ] **E9** real codec compression (ffmpeg MJPEG) vs PIL JPEG
- [ ] `results/e3_shapebias.csv`, `results/e9_realdata.csv`

### Proxy validation

| Arch | Regime | Eq. 4 proxy | Real shape bias |
|---|---|---|---|
| MobileNetV3 | scratch | 1.058 | — |
| MobileNetV3 | pretrained | 0.943 | — |
| ShuffleNetV2 | scratch | 1.027 | — |
| ShuffleNetV2 | pretrained | 0.958 | — |
| MobileViT | scratch | 1.053 | — |
| MobileViT | pretrained | 0.878 | — |

**Pearson r:** ___ · **Spearman ρ:** ___

**Decision:** r > 0.8 → report Eq. 4 as a validated cheap proxy (small methodological
contribution). Otherwise → drop Eq. 4 from the paper entirely.

---

## Findings log

Append every substantive result here, **especially ones that contradict a hypothesis**.
The paper's credibility rests partly on already reporting a loss-landscape correlation
that ran opposite to prediction. Maintain that standard.

| Date | Exp | Finding | Supports / contradicts | Action |
|---|---|---|---|---|
| — | — | — | — | — |

### Carried-over contradicting results (from the original study — keep reporting)

| Finding | Why it contradicts | Status |
|---|---|---|
| Sharpness–mCE Pearson r = −0.891: sharper pretrained models are *more* corruption-robust | Opposite to the flat-minima hypothesis | Reported as exploratory; 2D filter-normalised slices are direction- and batch-dependent, sharpness capped for numerical stability |
| Davies-Bouldin on **raw** high-dim embeddings is mixed — pretraining *worsens* MobileNetV3 (2.361 vs 1.531) | t-SNE/UMAP projections favour pretraining in all three | Reported; do not select the projection that agrees |
| Pretrained models degrade *at least as fast* per severity step (ShuffleNetV2: 0.0595 vs 0.0274, >2×) | Advantage comes from starting higher, not falling slower | Reported; matters at high severity where curves converge |
| CLAHE stacked on fine-tuning *lowers* accuracy (64.45 → 50.91) | Naive expectation is that fixes compose | Reported; fine-tuned model learned to read genuinely dark input |

---

## Budget tracker

| Week | Phases run | GPU-h used | Remaining | Notes |
|---|---|---|---|---|
| 1 | — | 0 / 30 | 30 | — |
| 2 | — | 0 / 30 | 30 | — |
| 3 | — | 0 / 30 | 30 | — |

---

## Blockers and open questions

| # | Item | Impact | Status |
|---|---|---|---|
| 1 | Tiny-ImageNet-C not reliably mirrored on Kaggle — download from `github.com/hendrycks/robustness` and upload as a private Kaggle Dataset | Blocks E1 | ⬜ |
| 2 | Verify CIFAR-10-C mirror has all 19 `.npy` files + `labels.npy` | Blocks E5 recompute | ⬜ |
| 3 | Source a painting corpus for E3 stylization (WikiArt / Painter by Numbers) | Blocks E3 | ⬜ |
| 4 | Confirm SVHN + DTD Kaggle mirrors for far-OOD | Blocks E5 §2.4 | ⬜ |
| 5 | Decide whether MobileViT gets 10 seeds or stays at 3 (quota) | Affects E5 completeness | ⬜ |
| 6 | Confirm AdaIN decoder weights available, else train briefly | Blocks E3 | ⬜ |

---

## Next session should start with

1. Read `CLAUDE.md` §2 (invariants) and §3 (ground-truth numbers)
2. **Run `project/notebooks/kaggle_phase0_audit.ipynb` on Kaggle.** This is the actual
   next step — all Phase 0 code exists and passed every check possible without a GPU
   (syntax, imports, param-count assertions, unit tests, synthetic-data smoke tests of
   the full train/checkpoint/resume/eval pipeline). It has NOT been run against real
   data. Do not trust any number from E1-E9 until the reproduction gate in that
   notebook passes.
3. Verify `/kaggle/input` mount paths match `configs/base.yaml` / `src/config.py::PathConfig`
   — rename paths there if your attached datasets mount under different names.
4. Check `results/manifest.json` for completed tuples
5. If the gate fails outside tolerance: the most likely causes, in order, are (a) a
   torchvision/timm version drift on Kaggle vs. the versions pinned in
   `requirements.txt` (the `build_model` assertion will fail loudly with a param-count
   mismatch if so), (b) a mismatched CIFAR-10 dataset attach path, (c) an actual
   behavioral regression from the refactor — in that case, diff against the original
   notebook cell-by-cell using `AUDIT.md` §1 as the hyperparameter checklist.