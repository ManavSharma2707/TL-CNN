# SESSIONS.md — step-by-step instructions for every Claude session

Every session starts with the protocol in `CLAUDE.md §1` and ends with its exit
checklist. Paths are relative to `project/revision/` unless they start with `<repo>/`.
"Build" sessions produce code + manifests + notebooks; Kaggle runs are done by the human.

**Standing rules that apply to every session below (so they are not repeated):**
- Commit at logical milestones in Conventional-Commit form, never push, print the
  "READY TO PUSH" block at the end (CLAUDE.md §4). Typical: 3–8 commits per build session,
  1–3 per analysis/ingest session.
- Every notebook you build must be self-contained and pass `tools/check_selfcontained.py`
  (CLAUDE.md §3); record "Self-contained ✔" in PROGRESS.
- Whenever the "Human next" steps create a **new Kaggle dataset** (from a notebook output
  or an upload), the human makes it available to the consuming notebooks as described in
  the private notes; Claude lists the exact dataset at the end of the session.
- **Single-voice rule (CLAUDE.md §5):** nothing tracked, and no commit message, may mention
  usernames, labels, tokens, owner slugs or any cross-account logistics.
- Notebook files are uploaded to Kaggle **as-is**; no auxiliary code upload exists.
- **Every build session ends by pushing its notebooks** with the Kaggle CLI (CLAUDE.md §4.3, S-PUSH
  steps 1-4) once they are "Self-contained ✔", unless the prompt says "build only" or a prerequisite
  output is not yet available (then list them as blocked). Mark pushed notebooks `running` in PROGRESS.
- **INGEST sessions also publish the notebook's planned output dataset** (the fragments named in
  DATASETS_REQUIRED.md section 2) via the CLI after validation passes, using the metadata prepared in the
  private upload folder; sharing stays with the human.
- **Every INGEST session first fetches the output** of the notebook with the CLI (status must be
  complete; download into a fresh directory) unless the prompt gives a local path, then runs S09.

Index: S-DS dataset audit (first) · S00 bootstrap · S01 caches · S02 training engine · S03 bank engine + budget ·
S04 generalisation · S05 layer-wise · S06 augmentation · S07 data-eff + prevention ·
S08 frequency/shape/repr · S09 INGEST (template) · S10 A01 · S11 A02 · S12 A03 ·
S13 A04 · S14 A05 · S15 audit + reproducibility · S-FIX · S-PUSH · S-STATUS.

---

## S-DS — Dataset audit: what exists, what is accessible, what to publish

**Goal.** Produce the data-logistics plan before anything is built. All logistics output
lives in `_private/` only (git-ignored); the only tracked output is the neutral
`context/DATASETS_REQUIRED.md` (list of required data fragments).

**Prereqs.** None. Credentials are in `_private/creds/`. If credentials or network access
to Kaggle are unavailable in this session, do steps 1 and 5 and produce the manual
checklist (step 4) instead of steps 2–3.

**Steps.**
1. Create `context/DATASETS_REQUIRED.md` (tracked, neutral) listing every *data* fragment
   the notebooks need: fragment string, content, public or private, size, produced-by
   (public source / notebook), consumed-by notebooks. Derive from ARCHITECTURE §5,
   CONDITIONS, EXPERIMENTS and SCHEDULE §1. Must include at least: `cifar10`,
   `cifar-10-c`, `cifar-100`, `svhn`, `dtd`, `tiny-imagenet` (+`-c`), `exdark`, `gtsrb`,
   `food-101`, `stl10`, phase0 checkpoints (`base_*.pt`, 18 files), v1 Tiny-IN E1
   checkpoints (if any), `tlcnn-weights`, `tlcnn-cache-c10`, `tlcnn-cache-ext`, and the
   per-notebook output datasets that later notebooks consume (`tlcnn-out-R02a/b/c`,
   `tlcnn-out-R03*` if needed by analyses).
2. Using the Kaggle CLI (supported flags only; run `--help` first), list the datasets that
   exist, test accessibility of each required dataset (`kaggle datasets files …`), and
   search for the v1 private uploads (phase0 checkpoints, Tiny-IN-C, v1 result/checkpoint
   datasets), including slugs recorded by the v1 orchestrator state. Record the Kaggle CLI
   version and whether dataset-access management is supported (F10). Never print credentials.
3. Classify every required fragment into exactly one status and write the matrix into the
   private notes: `PUBLIC-OK`, `OWNED`, `SHARED-OK`, `NEEDS-SHARE`, `NEEDS-UPLOAD`
   (exists nowhere we control, or is built by a notebook later), `UNKNOWN` (say what to
   check).
4. Write `_private/DATASET_ACTIONS.md`: a numbered, executable checklist for the human —
   access actions, upload actions with ready-made `dataset-metadata.json` generated into
   `_private/upload/<fragment>/`, and a verification step (`kaggle datasets files`).
5. Verify `git status` shows only `context/DATASETS_REQUIRED.md` as a new tracked file of
   the audit (everything else under `_private/`); run `_private/tools/hygiene.sh`. Update
   PROGRESS, MEMORY (F9, F10 answers; D-entries for any dataset reused), commit
   (`docs(context): list required data inputs for the revision notebooks`).

**Exit checklist.** matrix complete (no UNKNOWN, or each UNKNOWN has a stated check) ·
`DATASET_ACTIONS.md` written · tracked file contains no Kaggle identifiers · F9/F10
answered or re-stated · hygiene script clean · commit made, nothing pushed.

**Human next.** Work through `_private/DATASET_ACTIONS.md` top to bottom, then start P01.
Uploads can proceed in parallel with S00/S01.

---

## S00 — Bootstrap: package skeleton, v1 port, tests, R00 notebook

**Goal.** Create `revcore` with bit-identical v1 functions, the runner, tools, tests, and
the R00 gate notebook. Nothing else.

**Prereqs.** None. Read: CLAUDE.md, MEMORY.md, PROGRESS.md, ARCHITECTURE.md §2–§5,
RESULTS_SCHEMA.md (done.json, models.csv, timing.csv, determinism.csv, gate.csv),
EXPERIMENTS.md X15.

**Steps.**
1. Create the directory tree from `00_README.md`. Add `<repo>/.gitignore` entries:
   `_private/`, `project/revision/results/raw/**/bank/`, `project/revision/results/raw/**/ckpt/`,
   `project/revision/dist/`, `*.pt`, `*.npz` (except `results/merged/*.npz` if any),
   `kernel-metadata.json`. Verify `_private/` is ignored with `git check-ignore`.
2. Open `<repo>/project/notebooks/kaggle_phase0_audit.ipynb`, extract cells 2–10 source to
   `tests/_v1_core_block.py` (verbatim, with Kaggle-only lines guarded — do not alter
   logic). Extract `fft_filter` (and helpers) from `kaggle_e2.ipynb` into
   `tests/_v1_e2_fft.py`.
3. Port into `revcore/` modules: config, seeding, transforms, data (CIFAR-10 parts),
   corruptions (jpeg, motion_blur, low_light, low_light_batch, fft_filter), models
   (build_model + asserts + `stages()` for mnv3 only for now), checkpoint utils, train loop
   (v1 `train_model` semantics), eval (clean, under corruption). Keep function signatures
   v1-compatible; add new args only with v1 defaults.
4. Resolve F1: record the exact low-light RNG key tuple and default seed in MEMORY §A.
5. Write `revcore/env.py`, `revcore/jobs.py`, `revcore/runner.py` (types: `gate_eval`,
   `gate_train`, `timing`; time guard; skip-if-done; `--gpus 2` subprocess mode),
   `revcore/preflight.py`, `tools/build_notebook.py` (embeds all code + manifest + sha, see
   ARCHITECTURE §4), `tools/bundle_sha.py`, `tools/check_selfcontained.py`,
   `tools/ingest.py`, `tools/validate.py` (generic skeletons OK, must work for R00).
6. Tests: `tests/test_bit_identity.py` (all items in ARCHITECTURE §2 tests list that exist
   so far), `tests/test_jobs_smoke.py` for gate/timing types in SMOKE mode. Run pytest.
   All must pass.
7. Manifest `jobs/R00.jsonl`:
   - 18 `gate_eval` jobs: each phase0 checkpoint → clean_test + JPEG q5@128 (on-the-fly
     v1 jpeg) → compare with `<repo>/project/results/e0_baseline.csv` (embed the expected
     values in the job spec; tolerance 0.01).
   - `gate_train`: mnv3 pre s42 repeat 0, repeat 1; mnv3 scr s42 repeat 0 (12 epochs) →
     determinism.csv + compare with phase0 seed-42 values (tol: clean ±0.3, JPEG ±1.5).
   - `timing`: 1 epoch for each arch × regime at 128 + one eval pass of 10k; also
     Food-like 224 px timing for mnv3 and mvit (synthetic tensors OK) and a 64→128
     Tiny-IN timing (synthetic) → timing.csv.
8. `python tools/build_notebook.py jobs/R00.jsonl` → `notebooks/rev_R00.ipynb` (GPU T4,
   **internet ON** — R00 downloads the three ImageNet weight files, writes them with sha256
   and tag strings to `weights/` (D-015) unless S-DS found an existing weights dataset).
   Then `python tools/check_selfcontained.py notebooks/rev_R00.ipynb` — must pass.
   R00 also contains a `import_check` job that tries importing every third-party library
   any notebook needs (timm, scipy, sklearn, statsmodels, skimage, cv2, nltk, PIL
   features, ffmpeg binary) and prints a table → surfaces missing libraries on Day 1.
9. Commit in logical units per CLAUDE.md §4 (suggested: `feat(core)` v1 port + bit-identity
   tests; `feat(tools)` build/self-containment tooling; `build(notebooks)` R00; then
   `docs(context)` for PROGRESS/MEMORY). Update PROGRESS (S00 done; R00 built and
   Self-contained ✔), MEMORY log.

**Exit checklist.** pytest all green · R00 notebook exists and passes
`check_selfcontained` · embedded sha printed · F1 resolved · .gitignore verified ·
commits made, "READY TO PUSH" block printed.

**Human next.** Push when satisfied. Create a Kaggle notebook by uploading
`project/revision/notebooks/rev_R00.ipynb` as-is (no other code upload exists or is
needed); attach the data inputs listed in its header (CIFAR-10, phase0 checkpoints);
GPU T4, **internet ON**; Save & Run All. When finished, publish its `weights/` output as a
new dataset whose name contains `tlcnn-weights`; download the output → P04 (INGEST R00).

---

## S01 — Cache builders (R01a, R01b) — CPU notebooks

**Prereqs.** S00 done. Read: CONDITIONS.md §1–§6, ARCHITECTURE §2 (`codecs`, `cache`,
`conditions`, `data`), EXPERIMENTS X4, X5, X6a/b, X9e, X10 (fractals), X12.

**Steps.**
1. Implement `revcore/codecs.py`, `revcore/cache.py`, `revcore/conditions.py` (full
   registry + profiles from CONDITIONS.md), and extend `data.py` loaders for CIFAR-10.1,
   C̄, CIFAR-100, SVHN, DTD, ExDark (+annotation parsing incl. lighting type), STL-10,
   Tiny-IN (+ val reorg), Tiny-IN-C, GTSRB, Food-101.
2. Job type `build_cache` with caches:
   - `c10_jpeg`: all jpeg128_pil420 (44), jpeg32_pil420 (44), jpeg128_pil444 (11),
     jpeg128_cv2 (11) for the 10k test set → bitstream caches + meta (bytes, bpp, PSNR,
     SSIM). Assert Pillow subsampling from the JPEG header for 420/444.
   - `c10_codecs`: mjpeg/webp/x264/x265 at 128 and 32. First run `assert_ffmpeg`. Resolve
     F2 (probe qscale >31 on 200 frames: does bpp keep falling with `-qmax 255`?) and F3
     (libx265 present?) and write findings into `cache_meta.csv` + a `findings.json`.
     Container caches with per-frame bytes via ffprobe.
   - `c10_cbar`: clone Mintun et al. augmentation-corruption repo (internet), generate
     CIFAR-10-C̄ for the 10 corruptions × 5 severities on the CIFAR-10 test set with the
     official parameters/seed; store uint8 npy (32×32) like CIFAR-10-C.
   - `c101`: download CIFAR-10.1 v6 npy (data + labels).
   - `fractals`: generate 10,000 IFS fractal images (128×128 RGB, random affine IFS
     systems, keyed RNG) for PixMix (D-011); save uint8 npz.
   - `ext_tin_split`: WordNet-disjoint A/B split of Tiny-IN-200 (nltk wordnet; algorithm in
     EXPERIMENTS X6b); write `tin_split.json` + overlap report (max shared-ancestor depth,
     cluster sizes). Also copy into the repo at `jobs/data/tin_split.json` after ingest.
   - `ext_food`: build `food_disjoint_classes.json` (WordNet lemma + hypernym matching of
     Food-101 class names against ImageNet-1k synsets + the conservative manual list in
     X6a; log every excluded class with its reason); stratified 400/50 train/val indices.
   - `ext_gtsrb`: index files (train/val split seed 42, test with labels from the CSV).
   - `ext_cstyle`: `pip install imagecorruptions`; generate 15×5 C-style corruptions for a
     stratified 1,000-image subset of GTSRB-test (at 128) and Food-disjoint-test (at 224,
     after Resize256/CenterCrop224); PNG dirs + index; multiprocessing over 4 cores.
   - `ext_exdark`: list of the 2,853 ExDark images for the 4 classes, lighting-type labels,
     σ̂ via `skimage.restoration.estimate_sigma(channel_axis=-1, average_sigmas=True)` on
     native images.
   - `ext_style`: STL-10 test images for the 9 shared classes (style pool); download
     AdaIN `vgg_normalised.pth` and `decoder.pth` (pytorch-AdaIN GitHub release); verify
     by stylising 4 sample pairs and saving a PNG grid; if download fails, record and plan
     decoder training inside R12b (D-entry).
3. Tests: `test_cache_roundtrip.py` (decode(cache) == v1 `jpeg()` for 100 images at q ∈
   {1,5,50}), `test_conditions.py`, smoke for every build_cache sub-type on 64 images.
4. Manifests `jobs/R01a.jsonl` (c10_*), `jobs/R01b.jsonl` (ext_*). Build notebooks
   (CPU, internet ON). Each is a self-contained notebook (CLAUDE.md §3); run
   `check_selfcontained` on both.
5. PROGRESS/MEMORY/commit.

**Exit checklist.** registry has all CONDITIONS ids · roundtrip test passes · both
notebooks built and self-contained ✔ · commits made, READY TO PUSH printed.

**Human next.** Push. Upload each notebook file as-is; run R01a and R01b (CPU, internet
on); publish each output as a dataset whose folder name contains `tlcnn-cache-c10` (R01a)
/ `tlcnn-cache-ext` (R01b); then INGEST each
(metadata only; caches stay on Kaggle).

---

## S02 — Training engine + core training manifests (R02a/b/c, R07a/b)

**Prereqs.** S00 done; R00 gate passed (PROGRESS). R01a may still be running (trajectory
JPEG uses on-the-fly v1 jpeg if the cache is absent — identical result).
Read: EXPERIMENTS X1, X7; ARCHITECTURE §2 (`train`, `models`), §3; CONDITIONS §7 (`traj`).

**Steps.**
1. Extend `train.py`: trajectory logging (`traj` profile), epoch snapshots (fp16) for
   epochs {1,2,3,4,6,8,12}, `epochs` override with one-cycle stretched, model registry
   rows (models.csv), import of phase0 checkpoints as core seeds 42/123/2026 (job type
   `import_ckpt` that copies + renames + writes models.csv rows; no training).
2. `stages()` for shuf and mvit (resolve F8 by printing module names; record).
3. Manifests: `R02a.jsonl` (mnv3 pre/scr × seeds 0–6, plus import jobs for phase0 mnv3),
   `R02b.jsonl` (shuf), `R02c.jsonl` (mvit; shards 1/2 = seeds 0–3 both regimes, 2/2 =
   seeds 4–6), `R07a.jsonl` (long60 mnv3, shuf × sec3, eval profile `core`+traj),
   `R07b.jsonl` (long60 mvit × {42,123} + `bank` job over all 8 long models, profile `core`).
4. Smoke tests for `train` (1 epoch, 256 images) incl. resume-from-checkpoint and the
   time guard (simulate with TIME_BUDGET_H=0.0001).
5. Build self-contained notebooks (GPU T4; `--gpus 2` variant as well, file suffix `_x2`);
   run `check_selfcontained` on each.
6. PROGRESS/MEMORY/commit.

**Exit checklist.** smoke train + resume pass · manifests validated · 5–7 notebooks built.

**Human next.** Push; upload notebook files as-is. Run R02a, R02b, R02c (2 shards), R07a, R07b
(attach `tlcnn-weights`, CIFAR-10, `tlcnn-cache-c10`). After each finishes: publish its
output as a dataset (`tlcnn-out-R02a`, …).
INGEST each on completion.

---

## S03 — Logit-bank engine, R03 manifests, budget gate

**Prereqs.** S01 done (registry), S02 done. R00 ingested (timing.csv). Read: ARCHITECTURE
§2 (`evalbank`, `metrics`), §7; CONDITIONS all; EXPERIMENTS X1, X3, X11 (mcdrop), X12;
SCHEDULE §3–§4.

**Steps.**
1. Implement `evalbank.py` (multi-model, resumable per condition, float16 logits, label
   check, bank_index.csv), MC-dropout mode, and `make_dataset` for every condition kind
   (bitstream decode in DataLoader workers; ffmpeg container decode via pipe to a uint8
   memmap once per condition; on-the-fly low-light/PG/lp/hp in workers with keyed RNG;
   external sets with eval transform; ExDark 4-class masking happens in analysis, store
   full 10-class logits).
2. Implement `metrics.py` fully (all metrics in ARCHITECTURE §2) + unit tests on synthetic
   logits (ECE of perfectly calibrated synthetic ≈ 0; AUROC symmetric case 0.5; TS
   recovers known T within 2 %).
3. Manifests: `R03a.jsonl` (bank mnv3: job1 profile core over 20 models; job2 profile
   extended over ext5 models; job3 profile mcdrop over 20 models), `R03b.jsonl` (shuf:
   core + extended), `R03c.jsonl` (mvit: shard 1 core, shard 2 extended). Inputs:
   phase0 ckpts + R02x outputs.
4. Budget gate: implement `tools/budget.py`, run it with R00 timing, write
   `results/merged/budget.csv`; compare with the available quota the human pastes into the
   session (if not given, print the table and ask the human for the number — do not
   apply reductions without a number). If reductions are needed, apply SCHEDULE §4 in order
   to the manifests of not-yet-launched notebooks and record D-entries.
5. Smoke: bank on 2 tiny models × 4 conditions of each kind (64 images).
6. Build notebooks (self-contained, checked), PROGRESS/MEMORY, commits per CLAUDE.md §4.

**Exit checklist.** metrics tests pass · bank smoke passes for every condition kind ·
budget.csv written · R03 notebooks built.

**Human next.** Run R03a/b/c once the matching R02 output exists. INGEST each.

---

## S04 — Generalisation notebooks (R04a/b, R05a/b, R06a/b/c)

**Prereqs.** S02, S03 done; R01b ingested (split/class lists exist). Read: EXPERIMENTS X6;
CONDITIONS §6–§7 (`xfer`, `tin`).

**Steps.**
1. `data.py`: GTSRB, Food-disjoint (224 transforms), Tiny-IN-200, Tiny-IN-A/B (from
   tin_split.json), Tiny-IN-C (restricted to class subsets). `num_classes` handling in
   `build_model` (param asserts only for 10 classes; for others assert head shape).
2. Job type `pretrain` (Tiny-IN, 30 epochs, base recipe; saves backbone) and `train` with
   `regime=init:<model_id>` (head replaced, backbone from pretrain output).
3. Conditions for §6 prefixes (gt_, fd_, tb_, ti_) incl. native-resolution JPEG before
   resize; cstyle and tinc readers.
4. Manifests per SCHEDULE §1 (R04a, R04b, R05a, R05b, R06a, R06b, R06c), each ending with
   a bank job over its models with the right profile. Check whether v1 E1 seed-42 Tiny-IN
   checkpoints exist in the phase0/E1 datasets; if yes add `import_ckpt` jobs, else
   include retraining jobs (note in MEMORY).
5. Smoke tests with synthetic 64-px datasets. Build notebooks (self-contained, checked); commits per CLAUDE.md §4.

**Exit checklist.** all 7 notebooks built · smoke passes for pretrain→transfer chain.

**Human next.** Run R04a, R04b, R05a, R05b, R06a, R06b, R06c. INGEST each.

---

## S05 — Layer-wise notebooks (R08a/b/c)

**Prereqs.** S02, S03 done. Read: EXPERIMENTS X8 (all), X16 (CKA parts); ARCHITECTURE
`models`, `probes`.

**Steps.**
1. `models.py`: `reinit_stages` (D-007), `reinit_only`, `freeze_stages` (requires_grad
   False AND BN eval for frozen stages — document), `param_groups_lr_mult`,
   `shrink_perturb(λ=0.5, fresh scale 0.01)`, `transplant_stages`, `Stitched`.
   Unit tests: reinit actually changes only the targeted parameters/buffers; freeze keeps
   them bit-identical after a training step; stitched forward shapes for all cut points.
2. `probes.py`: hooks, RΔ, debiased linear CKA (unbiased HSIC estimator), gratings +
   HFI, band sensitivity, variance check. Unit test: CKA(X, X)=1, CKA(X, XQ) for
   orthogonal Q = 1, CKA of independent noise ≈ 0.
3. Job types `stitch`, `probe_layers`, `cka_ft`; `train` interventions wired.
4. Manifests: R08a (shard 1: cumulative ladders mnv3 × sec3; shard 2: single-stage mnv3 ×
   {42,123}), R08b (shard 1: shuf ladders + plasticity; shard 2: mvit ladders), R08c
   (stitching pairs, layer probes over raw-ImageNet + pre/scr ext5, cka_ft × sec3). Every
   training job ends with `ladder` profile evaluation (bank).
5. Smoke tests, build (self-contained, checked), commits per CLAUDE.md §4.

**Exit checklist.** unit tests for interventions and CKA pass · 5 notebooks built.

**Human next.** Run R08a (2 shards), R08b (2 shards); run R08c after R02 outputs are
ingested and attached. INGEST each.

**Done as built (S05, 2026-10-26).** Six notebooks: R08c is two shards (probes + CKA-ft; stitching), D-055. Interventions are `train`
jobs with `start_ckpt` + `intervention` (D-054); verification = tests + `check_selfcontained` + `tools/dry_check.py` (all six pass); all
six pushed on the user's go; INGEST each as `R08a_s1`, `R08a_s2`, `R08b_s1`, `R08b_s2`, `R08c_s1`, `R08c_s2`.

---

## S06 — Augmentation notebooks (R09a/b)

**Prereqs.** S02, S03 done; R01a ingested (fractals, C̄, C10.1 present). Read: EXPERIMENTS
X10, X9d; ARCHITECTURE `augment`.

**Steps.**
1. `augment.py`: all policies in the X10 table, applied after base ops, before
   normalisation; AugMix with JSD (3 views) integrated in `train.py` (loss path) while
   keeping best-val selection; PixMix with fractal set; photometric policies reuse
   `revcore.corruptions.jpeg` and the WebP encoder. Unit tests: each policy returns valid
   [0,1] tensors of the right shape; parameter ranges respected (sample 10k draws, check
   min/max); photo_heldout never produces q < 30 or σ > 0.05.
2. Manifests: R09a shards (mnv3 / shuf / mvit seeds 42,123 / mvit seed 2026) with X10a
   jobs + bank `aug` profile at the end of each shard; R09b shards (mnv3 / shuf / mvit
   items of X10b,c,e,f) + bank `aug`.
3. Measure aug_cost_factor on CPU locally for each policy (images/s through the
   DataLoader with 4 workers) → update SCHEDULE §3 factors + rerun budget.py.
4. Smoke, build (self-contained, checked), commits per CLAUDE.md §4.

**Exit checklist.** policy tests pass · cost factors measured · 7 notebooks built.

**Human next.** Run R09a (4 shards), R09b (3 shards). INGEST each.

---

## S07 — Data-efficiency, probes, prevention (R10, R11)

**Prereqs.** S02–S04 done (pretrain job type exists). Read: EXPERIMENTS X13, X14;
ARCHITECTURE `linprobe`.

**Steps.**
1. `linprobe.py`: extractor modes (imnet_raw, random, ft_pre, ft_scr, tin_*), feature
   caching to npz, LBFGS multinomial logistic regression with val-selected L2, evaluation
   on clean/JPEG/low-light feature sets. Test on synthetic separable data.
2. `train.py`: `subset_n`, `subset_seed`, `steps` (step-matched schedule) — verify epochs =
   ceil(2112 / ceil(n/256)) and one-cycle over total steps.
3. Manifests: R10 shards by arch (probes + 3 primary sizes × 2 regimes × sec3 + v1-protocol
   runs + optional sizes flagged `optional: true` that the runner skips unless
   `RUN_OPTIONAL=1`), R11 shards (shard 1: pretrain tin_std s42, tin_photo s42,
   tin_photo_heldout s42 → transfers × sec3 → data-eff n=2250 × sec3 → probes → bank aug;
   shard 2: tin_std s123, tin_photo s123 → same).
4. Smoke, build (self-contained, checked), commits per CLAUDE.md §4.

**Exit checklist.** step-matched schedule test passes · R10 (3) + R11 (2) notebooks built.

**Human next.** Run R10 ×3, R11 ×2. INGEST each.

---

## S08 — Frequency, shape and representation notebooks (R12a/b)

**Prereqs.** S03 done; R01b ingested (AdaIN weights + STL pool, or D-entry for training).
Read: EXPERIMENTS X9a, X9e, X16; ARCHITECTURE `fourier`, `shapebias`, `probes`.

**Steps.**
1. `fourier.py`: basis generation (unit L2 over 128×128), keyed random signs per image
   and channel, GPU-batched perturbation + forward under `no_grad`, chunking to avoid OOM,
   pilot ε sweep, outputs per RESULTS_SCHEMA. Test: basis orthonormality on a few (i,j);
   ‖ε·U‖₂ = ε.
2. `shapebias.py`: AdaIN load or train fallback; stylise once per (content, style, α) and
   cache the stylised set (npz, uint8 128 px) — shared by all models; **apply ImageNet
   normalisation before the classifier**; 9-way masked decisions; Eq. 4 proxy from bank.
   Test: re-normalisation path asserted; grid PNG produced.
3. `repr` job: debiased CKA pairs (pre_s vs scr_s, pre_s vs pre_s', scr_s vs scr_s') and DB
   (raw + t-SNE).
4. Manifests R12a (2 shards: archs split), R12b (stylise → score 30 models → repr). Build,
   commits per CLAUDE.md §4.

**Exit checklist.** fourier/shapebias tests pass · 3 notebooks built.

**Human next.** Run R12a ×2; run R12b after R02 outputs are attached. INGEST each.

---

## S09 — INGEST (template; run once per finished notebook)

**Input from prompt:** notebook id `<Rxx>` and the local path of its downloaded output.

**Steps.**
0. If no local path was given: check the notebook's run status via the CLI helper; if not complete, report
   status and STOP; otherwise download its output into a new empty directory (untrusted data) and use it as <path>.
1. `python tools/ingest.py <Rxx> <path>` → `results/raw/<Rxx>/` (bank/ckpt stay out of git;
   CSV/JSON in git).
2. `python tools/validate.py <Rxx>` → compare against manifest + profiles: missing jobs,
   missing (model, condition) cells, label mismatches, NaNs, revcore_sha mixtures.
3. Run notebook-specific sanity checks:
   - R00: gate.csv all pass? determinism.csv diffs? timing.csv present? If gate fails →
     mark R00 FAILED in PROGRESS and stop; tell the human to run S-FIX R00.
   - R02*: best-val acc vs v1 mean ± 3 SD; trajectories monotone-ish; 14 models.
   - R03*: seeds 42/123/2026 clean & JPEG-q5 equal e0_baseline (≤0.01).
   - R01a: findings.json (F2/F3) → record in MEMORY F; cache_meta bpp ordering monotone in
     quality.
   - others: counts per manifest; accuracy above chance; no all-identical logits.
4. Update PROGRESS row (status `ingested+validated` or `ingested+issues`), list missing
   items, and if anything is missing produce the exact re-run instruction (same kernel,
   attach own output to resume).
5. MEMORY log entry (key numbers: e.g. per-arch mean clean acc of new seeds), commit.

---

## S10 — Analysis A01: core metrics, statistics, OOD (X1, X2, X3)

**Prereqs.** R03a/b/c ingested+validated. Read: EXPERIMENTS X1–X3; RESULTS_SCHEMA merged
tables; MEMORY §C.

**Steps.**
1. `revcore/stats.py` full implementation + `tests/test_stats.py` (compare with scipy;
   synthetic crossover; hierarchical bootstrap coverage sanity on simulated data).
2. `analysis/A01_core.py`: bank → `A01_core_metrics.csv`, `A01_mce.csv`; X2 battery for:
   clean, top-5, mCE, rel-mCE (both defs), 15 per-corruption CE (Holm), 75 cells
   (secondary Holm), JPEG q5, OOD (3 sources × 2 scores + averages), ECE-corr summary.
   Per-seed tables to `results/merged/A01_per_seed_*.csv`.
3. Claims × arch coverage matrix (`A01_claim_coverage.csv`): for each headline claim,
   which archs satisfy the interpretation rule.
4. Figures: clean bars (10 seeds, points overlaid), mCE, per-corruption ΔCE forest plot
   with Holm marks, OOD AUROC panels (3 archs), effect-size forest plot. PNG+PDF, colour-
   blind safe, no figure without its data CSV.
5. Update MEMORY §C rows (pretraining lowers mCE; OOD; JPEG deficit) with new numbers +
   CIs; REVIEWER_MAP statuses for R1.1, R2.1, R2.2, R2.6 → 🟦/✅.
6. Commit.

**Exit checklist.** stats tests pass · all A01 tables + figures exist · claims ledger
updated.

---

## S11 — Analysis A02: JPEG crossover, codecs, low-light (X4, X5, X12)

**Prereqs.** R03 (core+extended) ingested; R01a cache_meta ingested; R01b ExDark metadata.
Read: EXPERIMENTS X4, X5, X12.

**Steps.** `analysis/A02_photometric.py`:
1. JPEG curves (44 levels × variants) with hierarchical CIs; deficit at q5; relative
   retention.
2. Crossover estimator per arch × variant × axis (quality, bpp, PSNR) with 10,000-resample
   hierarchical CIs → `A02_crossover.csv`; a methods facts file
   `A02_crossover_method.md` (grid, interpolation, estimator, resamples — copy-ready facts).
3. Codec curves vs bpp (both resolutions), crossover bpp per codec, deficit at matched
   bpp {0.1,0.2,0.3,0.5,1.0}; explain v1 E9 (bpp of mjpeg q:v 31/40 vs PIL q5) →
   `A02_codec_curves.csv`, `A02_v1_e9_explained.md`.
4. Low-light additive grid (3 archs, 10 seeds) with McNemar-Fisher + Holm, near-chance
   flags; PG grid; ExDark by lighting type and σ̂ quartile, trend test →
   `A02_lowlight.csv`.
5. Figures: accuracy-vs-quality with CI bands + q* CI markers; accuracy-vs-bpp per codec;
   low-light Δ heat maps with significance hatching (3 archs); ExDark Δ vs σ̂.
6. MEMORY §C, REVIEWER_MAP (R1.3, R2.3, B7, B9, B13, B18), commit.

---

## S12 — Analysis A03: calibration, effective robustness (X11, X7)

**Prereqs.** R03 (incl. mcdrop) and R07a/b ingested; R02 trajectories. Read: EXPERIMENTS
X7, X11.

**Steps.** `analysis/A03_calibration.py` and `A03_effective_robustness.py`:
1. All calibration methods on identical cells (X11) → `A03_calibration.csv`; gap counts,
   Holm-significant gap counts, mean gap CIs per method per arch; rebuilt Table-15-style
   summary (`A03_remedies_summary.csv`) with clean results in a separate block.
2. Conf-on-wrong for all 75 cells + JPEG + low-light (10 seeds) → replaces v1 Table 14.
3. Reliability bins (clean, gaussian_noise s3, jpeg q5) pooled over seeds with CIs.
4. Effective robustness: scatter all checkpoints (snapshots, final, long60) clean vs JPEG
   q5 on probit axes; scratch-trend fit; ER per pretrained checkpoint with CI; same for
   mCE where available → `A03_effective_robustness.csv` + figure.
5. MEMORY §C (calibration claims, "only ensembles", learned-vs-accuracy), REVIEWER_MAP
   (R2.0c partial, B4), commit.

---

## S13 — Analysis A04: generalisation, augmentation, prevention, data-eff, probes

**Prereqs.** R04–R06, R09, R10, R11 ingested. Read: EXPERIMENTS X6, X10, X13, X14.

**Steps.** `analysis/A04_*.py`:
1. X6a/b/c tables: clean, JPEG curves + crossover (native + train-res), codec subsets,
   low-light grid, C-style / Tiny-IN-C mCE, calibration; relative retention; per arch with
   CIs and n.
2. X10: two-claim analysis (targeted mitigation vs general robustness) with mCE-disjoint,
   C̄, CIFAR-10.1; held-out/cross-codec results; matched-ops AugMix; scratch+photo;
   low-pass aug (also exported for A05).
3. X13: probe table (incl. probe JPEG/low-light accuracy of raw ImageNet features);
   step-matched data-efficiency curves with CIs; v1-protocol row for continuity.
4. X14: tin_photo vs tin_std primary contrast; all metrics; pretraining-seed vs
   fine-tune-seed variance.
5. Figures for each; MEMORY §C; REVIEWER_MAP (R1.2, R1.6, R2.4, B1, B5, B6, B10, B17);
   commit.

---

## S14 — Analysis A05: layer-wise, frequency, shape, representation

**Prereqs.** R08a/b/c, R12a/b, R03 (lp/hp), R09b (lowpass) ingested. Read: EXPERIMENTS
X8, X9, X16.

**Steps.** `analysis/A05_*.py`:
1. Ladders (3 archs, k=0 control, clean + JPEG + mCE-s3 trade-off), single-stage map,
   plasticity controls, stitching table (pair types, controlling for stitching penalty),
   per-layer RΔ/CKA/HFI vs depth with seed CIs and first-divergence layer (Holm),
   CKA-ft (excluded layers listed). Convergence verdict table: do X8a/b, X8c, X8d point
   at the same stages?
2. Frequency: heat maps (figure grid), radial profiles, band summaries; normalised
   retention stats (X9b); cross-model association (X9c); low-pass-aug causal result (X9d).
3. Shape: corrected cue-conflict with CIs, proxy correlation over 30 models, verdict.
4. Representation: CKA pre-vs-scr with pre-vs-pre / scr-vs-scr controls; DB raw vs t-SNE;
   degradation slopes (15 corruptions, 10 seeds).
5. MEMORY §C; REVIEWER_MAP (R1.4, R1.5, R2.5, R2.0c, B2, B3, B8, B12, B15, B16); commit.

---

## S15 — Final audit, reproducibility pack, evidence digests (X15)

**Prereqs.** S10–S14 done. Read: everything briefly; REVIEWER_MAP fully.

**Steps.**
1. Audit script `tools/audit.py`: every manifest job has done.json; every profile cell is
   in a bank; every analysis output newer than its inputs; every REVIEWER_MAP row has an
   evidence file; seed counts per block match SCHEDULE (after reductions); revcore_sha set
   per notebook listed. Print zero-missing or the list (then STOP and give re-run
   instructions).
2. `REPRODUCIBILITY.md` (repo root of revision): versions table from all env.json (flag
   differences between notebooks), hardware, determinism.csv results, seeding/determinism
   settings, AMP/BN behaviour, checkpoint identities, dataset table (name, URL, licence,
   version/checksum, preprocessing, which notebooks use it), how to re-run any notebook
   from manifests.
3. Evidence digests `results/evidence/<ID>.md` for every REVIEWER_MAP row (format in
   RESULTS_SCHEMA), plus `results/evidence/INDEX.md`.
4. Release bundle manifest `release/MANIFEST.md` listing what goes to GitHub vs Zenodo
   (CSVs, bank archives, checkpoints) with sizes and sha256.
5. Final PROGRESS/MEMORY/REVIEWER_MAP update; commit.

---

## S-PUSH — upload built notebooks with the Kaggle CLI (template)

**Goal.** Put the already-built runner notebooks on Kaggle, start them, and later report their status / fetch their outputs. Nothing else.

**Input from prompt:** the notebook file name(s), e.g. `rev_R00.ipynb`; optionally "start" (run) or "upload only".

**Rules.** Use only the helper scripts in `_private/tools/` (credentials stay in `_private/creds/`,
never printed). Allowed CLI actions: push the named notebook(s), check their run status, download
their outputs ("status"/"fetch" prompts). Forbidden: creating or changing datasets, changing
sharing/access, deleting anything, downloading anything else, any other use of the credentials. Never modify notebooks (rebuild them via a build session instead).

**Steps.**
1. Confirm each named notebook exists under `project/revision/notebooks/` and that `PROGRESS.md` shows
   "Self-contained ✔" and that its embedded sha equals `python tools/bundle_sha.py`; otherwise STOP.
2. Read the notebook header for accelerator, internet setting and required data inputs; generate the
   push metadata into `_private/push/<notebook>/` (git-ignored) with those settings and the inputs attached
   by dataset reference as listed in the private notes.
3. Push with the helper; report the resulting status. Do not wait for completion unless asked.
4. Update `PROGRESS.md` notebook row (status `running`, date, neutral notes) and add a MEMORY §E line.
   Commit (`docs(context): ...`); no Kaggle identifiers in tracked text; run `_private/tools/hygiene.sh`.

**Status/fetch variant.** For a prompt "S-PUSH status" report each pushed notebook's state (running / complete / error with the log tail); "S-PUSH fetch" downloads completed outputs to a new directory and prints the INGEST command. Update PROGRESS (`finished` / `failed`).

**Exit checklist.** each named notebook pushed or reported blocked (with reason) · no other CLI
action taken · hygiene clean · PROGRESS updated · nothing pushed to git.

**Human next.** Watch the run; when finished, download the output and run the INGEST prompt.

---

## S-FIX — repair a failed notebook/job (template)

Input: notebook id, failing job id(s), log excerpt (or path to `run_log.txt`).
Steps: reproduce locally in SMOKE mode if possible → minimal fix in `revcore` (never in
the frozen recipe or v1-identical functions unless a test proves v1 had the same
behaviour) → add a regression test → rebuild only affected notebooks (new embedded sha; re-run
`check_selfcontained`) →
record in MEMORY (D-entry if behaviour changed) → tell the human to re-run the same kernel
with its previous output attached (resume). If the fix changes results of completed jobs,
list which jobs must be invalidated and moved to `_superseded/`.

## S-STATUS — where are we (template)

Read PROGRESS, SCHEDULE; the private notes are NOT read. Output: done / running / blocked
table, critical-path item, GPU-hours remaining vs projected (from budget.csv), the next 3
actions for the human, any reductions that must be decided now.

---

## S-AWS-DOC — document the AWS compute source (read-only discovery)

Done once (this pack): the AWS CLI is used read-only to collect facts into `_private/aws/FACTS.md`; the decisions are
MEMORY D-048..D-053 and the policy is CLAUDE.md section 7. No resource was created.

## S-AWS — AWS setup (billable; needs the human's explicit "go")

**Prereqs.** `_private/aws/config.env` (profile, region, bucket name, credit and cap), an IAM identity allowed to create the
project resources (the discovery user is read-only), the G/VT spot quota raised if parallel runs are wanted.

**Steps.**
1. Print the plan and the cost of the smoke test (one spot instance for ~10 minutes, <= 0.1 USD); wait for "go".
2. Build `tools/aws/*` (tests with a mocked CLI: no real call in unit tests).
3. Create, all tagged `Project=tlcnn-revision`: the S3 bucket (public access blocked, encryption, lifecycle), an instance role
   limited to that bucket, a security group with no inbound rules (SSM Session Manager), a launch template (DLAMI PyTorch 2.11
   Ubuntu 24.04, IMDSv2 required, gp3 root volume, terminate-on-shutdown), AWS Budgets alerts at 50/80/95 % of the cap.
4. `stage_data.sh` for the fragments of DATASETS_REQUIRED (public sources or a download from the human's machine).
5. Smoke launch: one spot instance, the R00 gate (18 phase0 checkpoints, tolerance 0.01 points) and the determinism check, R00
   timing on both xlarge and 2xlarge (separate 10-minute launches). Record the choice by the rule of SCHEDULE section 6.
6. Teardown and `teardown.sh --check`; cost log entry; PROGRESS / MEMORY; commits.
**Exit checklist.** gate passes on AWS (or the difference is recorded) · no tagged resource besides the bucket · cost logged.

## S-AWS-RUN <Rxx> — run one notebook (or shard) on AWS

**Prereqs.** S-AWS done and its gate passed; the notebook built and self-contained; inputs staged.
**Steps.** (1) print instance type, expected hours and the estimated USD, wait for "go"; (2) `launch.sh <Rxx>`; (3) monitor
(status, spot notices, cost so far) until the final sync; (4) `collect.sh` into `results/raw/<Rxx>/`, then the INGEST steps
(S09) incl. the environment columns; (5) confirm the instance is terminated, run `teardown.sh --check`; (6) cost log row
(estimate; the actual follows after the Cost Explorer lag), PROGRESS budget line, commit.

## S-AWS-TEARDOWN — delete everything and prove it

`teardown.sh` lists, then (after "go") deletes all resources tagged `Project=tlcnn-revision` except the bucket unless told
otherwise; ends with the check output (zero instances, volumes, snapshots, security groups, launch templates, key pairs) and the
cost log summary.

### Other sessions, AWS additions
- **S-DS**: for every required fragment also list how it reaches S3 (public download source, or download from the human's
  machine and `aws s3 sync`), in `_private/` only.
- **S00**: notebooks must read inputs only through `find_input` fragments under `/kaggle/input` and write only under `/kaggle/working`
  (already true); add a `NUM_WORKERS` environment override that does not change any default.
- **S03**: the budget gate uses the combined budget of SCHEDULE section 6 (Kaggle quota hours + AWS T4-hours).
- **S09**: INGEST can read an output from S3 (`collect.sh`) instead of Kaggle; the environment columns are validated.
- **S15**: cost report from `cost_log.csv`, REPRODUCIBILITY lists `compute_env` / `env_id` differences, and the zero-leftover check
  (`teardown.sh --check`).
