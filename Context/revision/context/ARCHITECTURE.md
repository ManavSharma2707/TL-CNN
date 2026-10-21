# ARCHITECTURE.md — code, data flow and conventions for the revision

## 1. Design in one picture

```
            v1 notebooks (core block cells 2–10)  ──port, bit-identical──►  revcore/  (python package)
                                                                              │
   revcore/ + jobs/Rxx*.jsonl ──build_notebook.py──► notebooks/rev_Rxx*.ipynb  (SELF-CONTAINED:
        embeds every revcore module + the manifest + sha)  ──► Kaggle
                                                                              │
     Kaggle inputs = DATA ONLY (found by folder fragment):                    ▼
       tlcnn-weights  (ImageNet state_dicts, from R00)    /kaggle/working/out/<job_id>/{done.json, metrics.csv, ...}
       tlcnn-cache-c10 (R01a output)                      /kaggle/working/bank/<arch>/<cond_id>.npz
       tlcnn-cache-ext (R01b output)                      /kaggle/working/ckpt/<model_id>.pt
       phase0 checkpoints (fragment `base`)               /kaggle/working/env.json, run_log.txt
       upstream outputs (R02→R03 etc.)                                        │
                                                                              ▼
                                   tools/ingest.py  ──►  results/raw/<Rxx>/ ──► tools/validate.py ──► results/merged/
                                                                              │
                                   analysis/A01..A05 (CPU) ──► results/merged/*.csv, results/figures/*, results/evidence/*
```

## 2. Package `revcore/` (all logic; importable locally and on Kaggle)

| Module | Contents | Notes |
|---|---|---|
| `config.py` | Frozen recipe constants; seed lists (`CORE10`, `EXT5`, `SEC3`); `TIME_BUDGET_H`; path resolution (`find_input(fragment)`, `WORK`, `OUT`, `BANK`, `CKPT`); `SMOKE` flag from `REVCORE_SMOKE` | constants copied from v1 cell 3 |
| `env.py` | `capture_env() -> dict`, writes `env.json`; `revcore_sha()` | X15 |
| `seeding.py` | `seed_everything`, `seed_worker`, `deterministic_rng(*parts)` | **bit-identical to v1** |
| `data.py` | CIFAR-10 split/loaders (v1), CIFAR-10-C (full or subsample), CIFAR-10.1, C̄, CIFAR-100/SVHN/DTD, ExDark (+ metadata), Tiny-IN (+ val reorg, A/B split), Tiny-IN-C, GTSRB, Food-disjoint, STL-10 (style), subset samplers (`stratified_subset(n, seed)`) | v1 parts bit-identical |
| `transforms.py` | v1 train/eval/raw transforms; 224-px variants for Food | v1 parts bit-identical |
| `models.py` | `build_model(arch, pretrained, num_classes)` with v1 param asserts; `raw_imagenet_backbone(arch)`; `stages(model, arch)` partitions; `reinit_stages`, `freeze_stages`, `param_groups_lr_mult`, `shrink_perturb`, `transplant_stages(src, dst, idx)`; `Stitched(front, back, cut)`; `NormalizedWrapper` (applies ImageNet normalisation) | D-007 |
| `corruptions.py` | v1 `jpeg`, `motion_blur`, `low_light(_batch)`, `fft_filter`; new `poisson_gaussian`, `fourier_basis(i,j,size)`, `gratings(f,theta,phase)` | v1 parts bit-identical |
| `codecs.py` | `encode_jpeg_pil(img,q,subsampling)`, `encode_jpeg_cv2`, `encode_webp`, `ffmpeg_encode_stream(frames, codec, params) -> bytes, per_frame_sizes`, `ffmpeg_decode_stream(...) -> uint8[N,H,W,3]`, `psnr`, `ssim`; `assert_ffmpeg(encoders=[...])` | no fallbacks |
| `cache.py` | Writer/reader for bitstream caches: `BitstreamCache(cond_id)` with `bytes` object array + `meta.json`; `ContainerCache` for ffmpeg streams; `ArrayCache` (uint8 npz/PNG dirs) for C̄, cstyle | D-004 |
| `conditions.py` | Registry (`CONDITIONS: dict[cond_id, Condition]`) and profiles; `make_dataset` lives in `condsets.py` | CONDITIONS.md |
| `condsets.py` | `make_dataset(cond_id, Sources)` -> `CondSet` (torch Dataset of raw [0,1] 128 px tensors, labels, source index, optional device op, metadata) for every condition kind: bitstream decode in the DataLoader workers, ffmpeg containers decoded once into a uint8 memmap, cached arrays, CIFAR-10-C / OOD / ExDark, keyed low-light / Poisson-Gaussian noise in the workers, motion blur and low/high-pass filters as device ops. Transfer-dataset conditions (X6) come with S04 | S03, CONDITIONS.md |
| `augment.py` | base aug + policies: `augmix` (+JSD), `pixmix` (fractal set), `photo`, `photo_heldout`, `webp_only`, `bright_only`, `augmix_photo`, `lowpass`; GPU-free, PIL/tensor ops | X10 |
| `train.py` | `train_model(job)` = v1 train loop (AMP, one-cycle, best-val, checkpoint+RNG, resume) + hooks: epochs/steps override, param-group LR mults, frozen stages, trajectory logging (`traj` profile), epoch snapshots, JSD loss path for AugMix, time guard | v1 semantics |
| `evalbank.py` | `run_bank(arch, models, cond_ids, ...)`: for each condition iterate the decoded batches once, forward through every resident model (fp32, eval mode; AMP only if `amp`), store float16 logits `[K,N,C]` plus the fp32 argmax `pred`; MC-dropout mode (trunk computed once, only the Dropout modules stochastic, mean softmax stored); resumable per condition (a complete file with the same model list in the working dir or any attached input is skipped / copied); `load_models`, `profile_conditions`, `read_bank_file` | D-003, D-005, D-037 |
| `bankjobs.py` | the `bank` job: loads the manifest's checkpoints (best-val weights), runs `run_bank`, writes `bank_index.csv`, `metrics.csv`, `bank_timing.csv`; SMOKE variant with in-process tiny caches | S03 |
| `metrics.py` | accuracy/top-5 (from logits or the stored `pred`), CE/mCE/relative mCE (both definitions), ECE-15 (equal width, last bin closed; `v1_compat` reproduces v1), adaptive ECE-15, debiased L2-ECE, NLL, Brier, confidence on wrong/right, AURC, accuracy at 80 % coverage, reliability bins, OOD (MSP, energy, max-logit; AUROC, AUPR-in/out, FPR@95TPR with the model's own ID threshold), temperature fitting (L-BFGS-B on log T) with `ts_clean` / `ts_loco` / `ts_oracle` (fixed halves keyed `('ts_split',0)`), ensembles, ExDark 4-class masking | X11, X3 |
| `stats.py` | X2 battery: paired t, Wilcoxon exact, d_z + noncentral-t CI, Hedges g_z, BCa, hierarchical bootstrap (seed × image), Holm, TOST, McNemar + Fisher, power, crossover estimator (`crossover(x, d, axis)`), probit-fit ER | X2, X4, X7 |
| `probes.py` | forward hooks per stage/Conv2d; RΔ; debiased linear CKA (unbiased HSIC); grating response + HFI; band sensitivity; per-layer variance check | X8d, X8f, X16 |
| `fourier.py` | heat-map runner (grid, ε, chunked batched forward under `no_grad`) | X9a |
| `shapebias.py` | AdaIN (VGG encoder + decoder loader), stylise, cue-conflict scorer, Eq. 4 proxy from bank | X9e |
| `linprobe.py` | feature extraction + LBFGS logistic regression with val-selected L2 | X13a |
| `preflight.py` | `check(required: list[Requirement])` → resolves fragments + sentinel files, prints a table, raises `MissingInputs` with all problems and their producers | CLAUDE.md §3 |
| `runner.py` | `run(manifest_path, shard=None, gpus=1)`: reads JSONL jobs, filters by shard, skips done jobs (looks in OUT and all inputs), dispatches by `type`, enforces time guard, writes `run_log.txt`; with `gpus=2` launches two subprocesses pinned to cuda:0/cuda:1 over interleaved job lists | |
| `jobs.py` | job dataclasses + validation (unknown keys → error) + `model_id()` builder | |

`tests/` (pytest, CPU):
- `test_bit_identity.py`: extract v1 functions from `project/notebooks/kaggle_phase0_audit.ipynb`
  (cells 3–10 source, exec into a namespace) and compare with revcore on fixed inputs:
  `deterministic_rng` streams, `jpeg` outputs (q ∈ {1,5,50}), `low_light` (several b,σ),
  `motion_blur`, `fft_filter` (from E2 notebook), transform outputs, split indices,
  `build_model` param counts.
- `test_cache_roundtrip.py`: cache-decoded JPEG == v1 `jpeg()` for 100 images.
- `test_conditions.py`: every registry entry builds; profiles reference existing ids.
- `test_jobs_smoke.py`: one job of every type runs end-to-end in SMOKE mode.
- `test_stats.py`: stats functions vs known values (scipy references), crossover on
  synthetic curves (known zero), hierarchical bootstrap shapes.

`tools/`:
- `build_notebook.py <manifest> [--shard i/n] [--gpus 2] [--internet]` → generates
  `notebooks/rev_<manifest-stem>[_s{i}].ipynb` from the template (§4). The notebook
  **embeds** all of `revcore/` (one `%%writefile` cell per module), the manifest, the
  required-input list for the preflight cell, and the sha. Output has cleared outputs and
  contains no Kaggle identifiers.
- `check_selfcontained.py <notebook>` → the self-containment gate (CLAUDE.md §3):
  static scan + execution in an empty temp dir, repo off `PYTHONPATH`, network blocked,
  `REVCORE_SMOKE=1`; prints ✔/✘ per rule; non-zero exit on any ✘.
- `bundle_sha.py` → prints the sha256 over `revcore/**/*.py` (sorted, newline-normalised);
  used by `build_notebook.py` and by `check_selfcontained.py`.
- `ingest.py <Rxx> <downloaded_dir>` → copies into `results/raw/<Rxx>/`, verifies every
  `done.json`, records revcore_sha consistency, extracts small CSVs to `results/merged/`.
- `validate.py <Rxx>` → checks expected jobs/conditions vs manifest + profile; prints
  missing cells; exit code ≠ 0 if anything missing.
- `budget.py` → reads `results/raw/R00/timing.csv` and manifests → projected GPU-hours per
  notebook (SCHEDULE §3).
- `env_capture.py` (standalone copy of `revcore.env`).

## 3. Job manifest format (`jobs/Rxx*.jsonl`, one JSON object per line)

Common keys: `job_id` (unique, prefix = notebook id), `type`, `arch`, `seed`,
`notes`, `after` (job_id that must run first; the 2-GPU runner keeps both in one lane).
Unknown keys are an error. Job types as implemented are defined in `revcore/jobs.py`
(`SCHEMA`) -- that file is authoritative.

| type | Required keys | Optional keys |
|---|---|---|
| `gate_eval` | `arch`, `regime`, `seed`, `ckpt_name`, `conditions`, `expected`, `tolerance` | `reeval` (evaluate twice, must be identical) |
| `gate_train` | `arch`, `regime`, `seed`, `repeat`, `expected`, `tolerances` | |
| `timing` | `arch`, `regime`, `epochs`(=1) | `img_size`, `synthetic`, `src_size`, `num_classes`, `n_images` |
| `import_check` | `libs` | `encoders` (ffmpeg encoders to look for) |
| `weights_export` | `archs` | |
| `build_cache` | `cache` (`c10_jpeg`, `c10_codecs`, `c10_cbar`, `c101`, `fractals`, `ext_*`) | `subset` |
| `train` | `dataset`, `arch`, `regime` (`pre`/`scr`/`init:<model_id or path>`), `seed`, `epochs`, `img_size`, `aug` (`base` or policy), `eval_profile` | `steps`, `subset_n`, `subset_seed`, `intervention` {`reinit_first`,`reinit_last`,`reinit_only`,`freeze_first`,`lr_mult`,`shrink_perturb`,`transplant_from`}, `start_ckpt`, `log_traj`, `snapshots`, `num_classes`, `class_subset` |
| `pretrain` | `dataset` (`tin200`, `tinA`), `arch`, `seed`, `epochs`(30), `aug` | |
| `bank` | `arch`, `models` (list of model ids), `profile` (`core`, `extended`, `mcdrop`, `aug`, `ladder`, `stitch`, `dataeff`) | `mcdrop_passes` (required for, and only with, `mcdrop`), `amp` (default false) |
| `stitch` | `arch`, `cut`, `front`, `back`, `epochs`(2) | |
| `probe_layers` | `arch`, `models`, `n_images`(2000), `what` (`rdelta`,`cka_jpeg`,`gratings`,`band`) | |
| `cka_ft` | `arch`, `seed` | |
| `heatmap` | `arch`, `models`, `eps`, `grid`, `n_images` | |
| `cue_conflict` | `models` | |
| `repr` | `arch`, `models`, `what` (`cka_pair`,`db`) | |
| `linprobe` | `arch`, `extractor`, `seed` | |

Model ID convention: `{ds}__{arch}__{regime}__s{seed}__{variant}`
- ds ∈ {c10, gt, fd, tb, ti}; regime ∈ {pre, scr, tinA, tinstd, tinphoto, tinphotoho};
  variant = `base`, `long60`, policy name, `reinitF{k}`, `reinitL{k}`, `reinitO{i}`,
  `freezeF{k}`, `lrx10`, `shrink`, `transplant`, `dn{n}` (data-eff size), `v1de` (v1
  data-eff protocol), `ep{e}` (snapshot).
- Phase0 mapping: `base_{arch}_{regime}_{seed}.pt` → `c10__{arch}__{pre|scr}__s{seed}__base`
  (arch long names → short: mobilenetv3→mnv3, shufflenetv2→shuf, mobilevit→mvit).

## 4. Runner notebook template (generated; never hand-edit)

1. Markdown header: notebook id, purpose, manifest name, **required data inputs
   (fragments → which notebook/dataset produces each)**, expected runtime, accelerator
   (GPU T4 ×1 or ×2, or CPU), internet on/off, embedded `revcore_sha`.
2. (R01a/R01b only) `!pip install` of the listed third-party libraries (e.g.
   `imagecorruptions`, `nltk` data). All other notebooks have no pip cell.
3. **Embedded code cells:** `%%writefile /kaggle/working/revcore_src/revcore/<module>.py`
   for every module (auto-generated; header comment says "do not edit — regenerate").
   Then a cell that `sys.path.insert(0, '/kaggle/working/revcore_src')`, imports
   `revcore`, recomputes the sha over the written files and **asserts** it equals the
   `EMBEDDED_SHA` constant (guards against a truncated/edited notebook), prints it.
4. **Embedded manifest cell:** writes `/kaggle/working/manifest.jsonl` from a Python
   string (the exact JSONL for this notebook/shard).
5. **Env capture then preflight cell** (CLAUDE.md section 3 order): `revcore.preflight.check(REQUIRED_INPUTS)` — resolves each fragment,
   verifies the sentinel files inside (e.g. `base_mobilenetv3_pretrained_42.pt` count ==
   6 per arch), prints a table, and raises `MissingInputs` listing every problem at once
   with the producer notebook for each. Runs in < 1 min, before any compute.
6. `revcore.env.capture_env()` → `env.json` (prints it); runs before the preflight cell.
7. `revcore.runner.run("/kaggle/working/manifest.jsonl", shard=..., gpus=...)`.
8. Final cell: summary — list jobs done/skipped/failed, disk usage, and zip small outputs
   (`out/**/*.csv`, `done.json`, `env.json`, `run_log.txt`) into `results_bundle.zip` (not `summary.zip`: Kaggle unpacks zips when a dataset is created from the output, and `summary.zip` collides with the `summary/` folder) for quick
   download.

## 5. Kaggle I/O conventions

- Inputs are **data only**; code is never an input (CLAUDE.md §3). Inputs are located only
  via `revcore.config.find_input(fragment)` which walks `/kaggle/input` and returns the
  unique directory whose name contains the fragment (error if 0 or >1). Fragments:
  `tlcnn-weights` (ImageNet state_dicts written by R00), `tlcnn-cache-c10`, `tlcnn-cache-ext`,
  `cifar-10-c`/`cifar10-c`, `cifar10`, phase0 checkpoints (`base_` files searched
  recursively), `tiny-imagenet`, `tiny-imagenet-c`, `exdark`, `gtsrb`, `food-101`,
  `svhn`, `dtd`, `cifar-100`, `stl10`, plus `tlcnn-out-R02` etc. for chained outputs.
  The exact dataset each fragment maps to is recorded only in `_private/`.
- Outputs: `/kaggle/working/out/<job_id>/`, `/kaggle/working/bank/`, `/kaggle/working/ckpt/`.
  Keep total < 18 GB. Checkpoints stored fp32 state_dict + best-val epoch; snapshots fp16.
- Chaining: a downstream notebook attaches the upstream notebook's output (or a dataset
  version made from it) and the runner treats any `done.json` found under inputs as done.
- Time guard: no new job starts after `TIME_BUDGET_H` hours; a running job checkpoints
  every epoch so a re-run resumes mid-job.

## 6. Data flow / dependency DAG

```
R00 (gate, env, timing, determinism) ─┬─► budget gate (S03 reads timing)
                                      │
R01a (CPU: C10 caches, C̄, C10.1, fractals) ──┬──► R02a/b/c (traj needs jpeg q5 cache; can fall back to on-the-fly v1 jpeg — allowed because identical)
R01b (CPU: ext datasets, splits, cstyle, ExDark σ̂, STL styles, AdaIN weights)
                                              │
R02a/b/c (core training) ──► R03a/b/c (banks) ──► A01, A02, A03
         └──► R07 (independent of R02; needs only R01a) ──► A03
phase0 ckpts ──► R08a/b (ladders) ; R08c needs phase0 + R02 (ext5 seeds 0,1) ──► A05
R01a ──► R09a/b (augmentation) ──► A04
R01b ──► R04 (X6a), R05 (X6b), R06 (X6c) ──► A04
R10 (probe + data-eff; needs R02 for scratch/pre fine-tuned extractors of sec3 = phase0 → independent) ──► A04
R11 (prevention; needs R01a) ──► A04
R12a (heat maps; sec3 = phase0 → independent) ; R12b (cue-conflict + repr; needs R02 for seeds 0,1 and R01b for AdaIN/STL) ──► A05
All ──► S15 audit
```

## 7. Logit bank format

`bank/<arch>/<cond_id>.npz` (uncompressed; written to a temp name and renamed):
- `logits`: float16 `[K, N, C]` (C = 10; raw logits of an fp32 forward)
- `pred`: int8 `[K, N]` -- argmax of the **float32** logits (float16 logits can tie, so accuracies are computed
  from `pred`; D-037)
- `model_ids`: str `[K]` (the K axis; a file is reused only if this list equals the job's list)
- `labels`: int16 `[N]` (CIFAR-10 class; -1 for the OOD sets; ExDark carries the CIFAR-10 index of its 4 classes and the
  full 10-class logits, the 4-class masking happens in analysis)
- `index`: int32 `[N]` (source image indices; lets analyses join across conditions)
- `meta`: JSON string (cond_id, family, params, n, K, arch, revcore_sha, timestamp, forward `fp32`/`amp-fp16`,
  device, noise seed and key for the keyed conditions, bitstream statistics `mean_bpp` / `mean_psnr` /
  `sha256_of_cache` for cached ones, `mcdrop_passes`)
- MC-dropout files `bank/<arch>/mcdrop__<cond_id>.npz` hold `probs` (float16 `[K,N,C]`, mean softmax over the passes)
  instead of `logits`, `pred` = argmax of the mean probabilities, and `mcdrop_seed` in `meta`.

Per bank job (small files, go to git after ingest): `bank_index.csv` (one row per arch, cond_id, model_id: file,
`logits_sha256`, `labels_sha256`, `revcore_sha`, `mcdrop_passes`), `metrics.csv` (per-cell acc, top5, ece15, adaece15, nll, brier,
conf_wrong, conf_right; OOD cells: msp_mean, energy_mean; ExDark: acc_masked4) and `bank_timing.csv` (seconds per
condition, feeds `tools/budget.py`). The large `.npz` files stay in the notebook output / dataset.

## 8. Compute targets (Kaggle, AWS)

Notebooks are generated once (`tools/build_notebook.py`) and run unchanged on either target; only the launcher differs.

| | Kaggle | AWS (EC2 spot, g4dn) |
|---|---|---|
| launch | CLI push of the `.ipynb` | `tools/aws/launch.sh <Rxx>` -> instance runs the same `.ipynb` headless (nbclient / papermill in tmux or systemd) |
| inputs | datasets mounted under `/kaggle/input/<slug>/` | S3 prefixes synced to `/kaggle/input/<slug>/` before the run (same layout, found by the same fragments) |
| outputs | `/kaggle/working`, then a publisher notebook | `/kaggle/working` synced to `s3://<bucket>/out/<Rxx>/`, collected into `results/raw/<Rxx>/` by `collect.sh` |
| resume | re-run with the own output attached | relaunch: `sync` restores `out/`, `ckpt/`, `bank/` from S3, the runner skips jobs with `done.json` |
| limit | session length, weekly quota | spot interruptions, vCPU quota, credit cap |

**Layout mirroring.** The bootstrap creates `/kaggle/input` and `/kaggle/working` on the instance (symlinks into the data volume), so
no notebook changes. A venv pins the library versions of the Kaggle environment (torch / torchvision / timm / numpy / Pillow / scipy /
scikit-learn / OpenCV / scikit-image from the R00 `env.json`) where the AMI differs. Every result row carries `compute_env`
(`kaggle`|`aws`), `instance_type` and `env_id` (hash of the version table); see RESULTS_SCHEMA.

**S3 layout** (one private bucket, block public access, default encryption, lifecycle expiry on `logs/` and `tmp/`):
`data/<fragment>/` (public datasets staged once), `weights/`, `caches/<group>/`, `out/<Rxx>/`, `ckpt/`, `bank/<arch>/`,
`logs/<Rxx>/`, `meta/` (job manifests, instance config, cost log copy).

**Spot handling.** The runner is resumable, so an interruption costs at most one epoch. The watchdog (a small systemd service
started by the bootstrap) polls IMDSv2 for the spot-interruption notice and for the max-runtime deadline, runs `sync.sh up` every
5 minutes and immediately on a notice, and shuts the instance down (terminate) after the final sync. A relaunch re-runs the same
manifest and resumes from S3.

**`tools/aws/`** (account-free; every setting is read from `_private/aws/config.env`):
`bootstrap.sh` (user-data: mounts volume, venv, mirrors the Kaggle layout, starts the watchdog), `stage_data.sh` (public datasets and
caches -> S3 once, from the human's machine or a documented download step), `launch.sh` (spot request from the launch template,
prints the cost estimate first, needs `--go`), `watchdog.sh`, `run_notebook.sh` (headless execution, writes `run_log.txt`),
`sync.sh up|down`, `collect.sh` (S3 -> `results/raw/<Rxx>/` through `tools/ingest.py`), `teardown.sh [--check]` (deletes or lists everything
tagged `Project=tlcnn-revision`), `cost_report.sh` (estimate, log, Cost Explorer reconciliation).

**Data-flow (extension of section 1).**
```
 tools/build_notebook.py -> rev_Rxx.ipynb --+--> Kaggle (CLI push) --> output dataset ------+
                                            |                                              +--> tools/ingest.py -> results/raw/<Rxx>
                                            +--> AWS: launch.sh -> EC2 spot (venv, /kaggle layout) --> S3 out/<Rxx> -> collect.sh --+
 inputs: public datasets / R01 caches / upstream outputs -> Kaggle datasets  OR  S3 (stage_data.sh)
```
**Pairing rule.** Pretrained and scratch runs of one architecture and seed are never split across environments (whole arch-by-seed
pairs, preferably whole architecture blocks, run in one environment); S15 reports any environment difference.
