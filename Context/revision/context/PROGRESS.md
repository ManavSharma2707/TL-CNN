# PROGRESS.md — status board

Status vocabulary — sessions: `todo · doing · done · blocked`.
Notebooks: `todo · built · running · finished · ingested+validated · ingested+issues · failed`.
Build sessions set `running` after pushing via the CLI; INGEST sessions fetch the output first (SESSIONS standing rules).
Always update the "Updated" column with the date and session ID.

## 1. Claude sessions

| Session | Purpose | Prereqs | Status | Updated | Output / notes |
|---|---|---|---|---|---|
| S-DS | Dataset audit, upload plan (private) | – | done | 2026-10-16 S-DS | tracked: DATASETS_REQUIRED.md (+ context pack docs); logistics in private notes only |
| S00 | Bootstrap, v1 port, tests, R00 | S-DS (recommended) | done | 2026-10-16 S00 | revcore (v1 port, runner, 5 job types), tools, 50 tests green, R00 built + self-contained |
| S01 | Cache builders R01a/R01b | S00 | done | 2026-10-16 S01 | revcore codecs/cache/conditions (965 ids, 12 profiles), 11 cache builders, R01a/R01b built + self-contained |
| S02 | Training engine, R02a/b/c, R07a/b | S00, R00 gate (passed) | done | 2026-10-16 S02 | `train` + `import_ckpt` job types, stages() for shuf/mvit, 6 manifests, 12 notebooks (6 single-GPU + 6 `_x2`) self-contained; found and fixed a 2-GPU lane bug; pushed at wrap-up (single-GPU versions), all running |
| S03 | Bank engine, metrics, R03, budget gate | S01, S02, R00 ingested | done | 2026-10-17 S03 | `condsets`, `evalbank`, `bankjobs`, `metrics`, bank job type, `tools/budget.py`; R03a/b/c (+ R07c) manifests and 7 notebooks built + self-contained; 83 new tests (+1 build-tool regression test), 114 earlier tests still green. **Open: the budget gate needs the quota number (section 5); R03 notebooks are built but not pushed** |
| S04 | Generalisation R04–R06 | S02, S03, R01b ingested | done | 2026-10-21 S04 | `xfer.py` (GTSRB, Food-disjoint, Tiny-IN A/B/200 data, native-resolution codec conditions), `pretrain` job and `init:<model>` transfers, bank for 43/90/100/200 classes, 11 notebooks (8 pushed 2026-10-21, 3 waiting for a free GPU slot); 15 new tests |
| S05 | Layer-wise R08a/b/c | S02, S03 | done | 2026-10-26 S05 | interventions, Stitched, probes, 3 job types, 6 manifests / notebooks (R08c split in two, D-055), all self-contained and dry-checked; all six pushed 2026-10-26 after the user's go (see MEMORY section E) |
| S06 | Augmentation R09a/b | S02, S03, R01a ingested | done | 2026-10-26 S06 | `augment.py` (8 policies), AugMix JSD loss in `train_model`, policy `train` jobs, 8 manifests / notebooks (R09a and R09b in four shards each, D-061), a Kaggle check run (R09chk) passed before the push; all eight pushed 2026-10-26 on the user's instruction (MEMORY section E) |
| S07 | Data-eff/probe/prevention R10, R11 | S02–S04 | done | 2026-11-03 S07 | step-matched subset training (`train_model val_every`), `linprobe` job, Tiny-ImageNet-200 pre-training with policies, CIFAR-10 transfer from it, 6 manifests / notebooks (R10 and R11 in three shards each, D-062), Kaggle check notebook; all six pushed and ingested+validated |
| S08 | Frequency/shape/repr R12a/b | S03, R01b ingested | done | 2026-11-03 S08 | `fourier.py`, `shapebias.py`, `probes.cka_matrix`, `reprjobs.py`, jobs `heatmap` / `cue_conflict` / `repr`, 3 manifests / notebooks (R12a in two shards, R12b), Kaggle check passed; pushed 2026-11-01 on the user's go, all three ingested+validated (D-063) |
| S10 | A01 core stats + OOD | R03a/b/c ingested | done | 2026-11-07 S10 | `analysis/A01_core.py`; 9 CPU notebooks ingested+validated; `stats_A01.csv`, `A01_core_metrics.csv`, `A01_mce.csv`, claim coverage, 5 figures; REVIEWER_MAP R1.1 / R2.2 / R2.6 ✅, R2.1 🟦 (seed-count table of every block pending) |
| S11 | A02 crossover, codecs, low-light | R03 ext ingested | done | 2026-11-07 S11 | `a02jobs.py`, 12 CPU notebooks ingested+validated, `analysis/A02_photometric.py`, crossover / codec / matched-bpp / low-light / ExDark tables + 4 figures; REVIEWER_MAP R1.3, R2.3, B7, B9, B13, B18 ✅ |
| S12 | A03 calibration + effective robustness | R03, R07 ingested | done | 2026-11-07 S12 | `a03jobs.py`, 3 CPU notebooks ingested+validated, `A03_calibration.py`, `A03_effective_robustness.py`; tables + 3 figures; REVIEWER_MAP B4 ✅, R2.0c 🟦 (A05 part pending) |
| S13 | A04 generalisation, aug, prevention, data-eff | R04–R06, R09–R11 ingested | done | 2026-11-07 S13 | four analysis scripts + shared helper; stats / means tables and 5 figures; per-seed paired tests (n = 3, no image-level bootstrap); REVIEWER_MAP R1.2, R1.6, R2.4, B1, B5, B6, B10, B17 ✅ |
| S14 | A05 layer-wise, frequency, shape, repr | R08, R12, R09b ingested | done | 2026-11-07 S14 | `A05_layerwise.py`, `A05_frequency_shape_repr.py`; ladder / stitching / per-layer / frequency / shape / representation tables + figures; Eq. 4 proxy correlation not done; REVIEWER_MAP R1.4, R1.5, R2.5, R2.0c, B2, B3, B8, B12, B15, B16 ✅ |
| S15 | Audit + reproducibility + evidence | S10–S14 | done | 2026-11-07 S15 | `tools/audit.py` PASS (0 missing), `REPRODUCIBILITY.md`, 36 evidence digests + INDEX, `release/MANIFEST.md`; every REVIEWER_MAP row ✅; open items for the human: dataset URLs / licences / checksums, Zenodo archive sizes, the writing phase |
| S-AWS-DOC | AWS compute policy, read-only discovery | – | done | 2026-10-21 | CLAUDE.md section 7, ARCHITECTURE section 8, SCHEDULE section 6, SESSIONS S-AWS*, MEMORY D-048..D-053; facts private |
| S-AWS | AWS setup (tools/aws, bucket, role, launch template, R00 gate on AWS) | credit figure, IAM rights to create, quota | todo | | billable, needs the human's go |
| S-AWS-RUN | one notebook on AWS | S-AWS | todo | | per notebook |
| S-AWS-TEARDOWN | delete everything, prove it | – | todo | | |

INGEST runs (S09) are logged in the notebook table below, not here.

## 2. Kaggle notebooks

Columns: Built = session that generated it · Self-contained ✔ = `check_selfcontained.py` passed (CLAUDE.md §3) ·
Status per vocabulary above. Run logistics live only in the private notes.

| Notebook | Shards | Blocks | Built (session) | Self-contained ✔ | Status | Jobs done / total | Validation | Updated | Notes |
|---|---|---|---|---|---|---|---|---|---|
| R00 | 1 | gate, env, timing, determinism, import check, weights export | S00 | ✔ (2026-10-16) | ingested+validated | 34 / 34 | PASS (validate.py) | 2026-10-16 INGEST | gate must pass before any other GPU run; internet ON; 34 = 1 import_check + 1 weights_export + 18 gate_eval + 3 gate_train + 11 timing |
| R01a | 1 (CPU) | C10 caches, C̄, C10.1, fractals | S01 | ✔ (2026-10-16) | ingested+validated | 7 / 7 | PASS (validate.py) | 2026-10-17 INGEST | internet ON; output -> `tlcnn-cache-c10` (publish from the notebook Output page); F2 answered (MJPEG qscale 40/60/90/120 each >2 % lower bpp, so the optional levels were built) |
| R01b | 1 (CPU) | ext prep | S01 | ✔ (2026-10-16) | finished (output not kept) | 7 / 7 jobs ran | | 2026-11-01 S07 | Kaggle kept none of the output files (D-034 follow-up); its pieces were re-run as R01c-R01g and merged into `tlcnn-cache-ext` (checked, section 6) |
| R01d | 1 (CPU) | ExDark index (R01b job `ext_exdark` alone) | S03 | ✔ (2026-10-18) | finished | 1 / 1 |  | 2026-10-18 S03 | R01b ran 7/7 but Kaggle kept none of its output files; R01d + R01c outputs are merged into `tlcnn-cache-ext` by the publisher |
| R02a | 1 | X1 mnv3 | S02 | ✔ (2026-10-16) | ingested+validated | 17 / 17 | PASS; 3 imports exact vs v1; new seeds within 2 SD of phase0 | 2026-10-17 INGEST | output -> `tlcnn-out-R02a` (publish from the notebook Output page); sha 8a7cd5daf56a |
| R02b | 1 | X1 shuf | S02 | ✔ (2026-10-16) | ingested+validated | 17 / 17 | PASS; 3 imports exact vs v1; new seeds within 2 SD of phase0 | 2026-10-17 INGEST | output -> `tlcnn-out-R02b` |
| R02c | 2 | X1 mvit | S02 | ✔ (2026-10-16) | ingested+validated | 17 / 17 | PASS (both shards); imports exact; no outliers | 2026-10-17 INGEST | `R02c_s1` 11/11 and `R02c_s2` 6/6; outputs -> `tlcnn-out-R02c-s1` / `-s2` |
| R03a | 1 | bank mnv3 core/ext/mcdrop | S03 | ✔ (2026-10-17) | ingested+validated | 3 / 3 | PASS (core 20 x 185, ext 10 x 208, mcdrop 20 x 35); v1 baseline reproduced (12 checks) | 2026-10-19 INGEST | 2.07 h wall; output -> `tlcnn-out-R03a` still to be published as a dataset (bank files) |
| R03b | 1 | bank shuf | S03 | ✔ (2026-10-17) | ingested+validated | 2 / 2 | PASS (core 20 x 185, ext 10 x 208); v1 baseline reproduced (12 checks) | 2026-10-19 INGEST | 1.55 h wall; output -> `tlcnn-out-R03b` still to be published |
| R03c | 2 | bank mvit | S03 | ✔ (2026-10-17) | ingested+validated | 2 / 2 | PASS both shards; shard 1: 20 models x 185 conditions, bank reproduces the v1 baseline of the 6 phase0 models (clean and JPEG-q5, 12 comparisons) to 0.01 | 2026-10-19 INGEST | shard 1 2.81 h, shard 2 1.86 h wall; outputs -> `tlcnn-out-R03c-s1` / `-s2` still to be published as datasets (bank files); ingest as `R03c_s1` / `R03c_s2`. Mean clean / JPEG-q5@128 (pre / scr): 94.74 / 80.08 and 31.59 / 65.98 |
| R04a | 1 | X6a GTSRB, 3 archs | S04 | ✔ (2026-10-21) | ingested+validated | 21 / 21 | PASS (3 banks, 6 models x 146 conditions each) | 2026-10-21 INGEST | two runs (8 h guard), sha_note.txt declares the second sha; output -> `tlcnn-out-R04a` still to be published |
| R04b | 1 | X6a Food-disjoint, mvit | S04 | ✔ (2026-10-21) | ingested+validated | 7 / 7 | PASS (xfer_fd bank 134 conditions x 6 models, 804 cells) | 2026-10-25 INGEST | trainings done; bank continues in run 2; two runs (second run: the mvit bank, 6.4 h), sha_note.txt declares the second sha; output -> `tlcnn-out-R04b` still to be published |
| R04c | 1 | X6a Food-disjoint, mnv3 | S04 | ✔ (2026-10-21) | ingested+validated | 7 / 7 | PASS (xfer_fd bank 134 conditions x 6 models, 804 cells) | 2026-10-25 INGEST | pushed with the fixed sources; run 1 stopped at the time guard in the bank (18 of 134 conditions); run 2 resumes the bank; run 2 completed the bank (3.2 h compute); output -> `tlcnn-out-R04c` still to be published |
| R04d | 1 | X6a Food-disjoint, shuf | S04 | ✔ (2026-10-21) | ingested+validated | 7 / 7 | PASS (xfer_fd bank 134 conditions x 6 models, 804 cells) | 2026-10-25 INGEST | added by S04 (D-044); ~4.2 h; pushed after another account hit its weekly GPU quota; output -> `tlcnn-out-R04d`; run 1 stopped at the time guard in the bank (18 of 134 conditions); run 2 resumes the bank; run 2 completed the bank (3.5 h compute); output -> `tlcnn-out-R04d` still to be published |
| R05a | 1 | X6b mnv3: pre-training A (seeds 42, 123) + 15 transfers | S04 | ✔ (2026-10-21) | ingested+validated | 18 / 18 | PASS (xfer_tb bank 146 conditions x 15 models, 2,190 cells) | 2026-10-21 INGEST | two runs (8 h guard), sha_note.txt declares the second sha; output -> `tlcnn-out-R05a` still to be published |
| R05b | 1 | X6b mvit: pre-training A + 9 transfers | S04 | ✔ (2026-10-21) | ingested+validated | 11 / 11 | PASS (xfer_tb bank 146 conditions x 9 models, 1,314 cells) | 2026-10-21 INGEST | two runs (time guard after the 9th job), same sha_note; output -> `tlcnn-out-R05b` still to be published |
| R05c | 1 | X6b shuf: pre-training A + 15 transfers | S04 | ✔ (2026-10-21) | ingested+validated | 17 / 17 | PASS (xfer_tb bank 146 conditions x 15 models, 2,190 cells) | 2026-10-25 INGEST | pushed with the fixed sources; run 1 stopped at the time guard in the 15th training job; run 2 resumes it; run 2 resumed the 15th training and finished the bank (1.5 h compute); output -> `tlcnn-out-R05c` still to be published |
| R06a | 1 | X6c Tiny-IN-200, mnv3 | S04 | ✔ (2026-10-21) | ingested+validated | 7 / 7 | PASS (xfer_ti bank 146 conditions, 4 trained models) | 2026-10-25 INGEST | run 1 stopped at the 10.5 h guard (4 of 6 trainings); run 2 pushed with its own output attached and the fixed sources; two runs (10.5 h guard), sha_note.txt declares the second sha; output -> `tlcnn-out-R06a` still to be published |
| R06b | 1 | X6c Tiny-IN-200, mvit seeds 42, 123 | S04 | ✔ (2026-10-21) | ingested+validated | 5 / 5 | PASS (xfer_ti bank 146 conditions x 4 models) | 2026-10-25 INGEST | run 1: one 6.7 h training, stopped at the 8 h guard; run 2 pushed; three runs: the bank was recomputed in full in run 3 on another account from a small rescue dataset (checkpoints + training records); sha_note.txt declares the mixture; output -> `tlcnn-out-R06b` still to be published |
| R06c | 1 | X6c Tiny-IN-200, mvit seed 2026 | S04 | ✔ (2026-10-21) | ingested+validated | 3 / 3 | PASS (146 conditions x 2 models); mvit seed 2026 on Tiny-IN-200: pre 62.4 / scr 40.0 test acc | 2026-10-21 INGEST | training run 1 (sha 02e5980f5557), bank re-run after the Tiny-IN-C layout fix from a rescue dataset (sha 6d10b66d8a86); `sha_note.txt` declares the mixture; output -> `tlcnn-out-R06c` still to be published |
| R06d | 1 | X6c Tiny-IN-200, shuf | S04 | ✔ (2026-10-21) | ingested+validated | 7 / 7 | PASS (xfer_ti bank 146 conditions, 4 trained models) | 2026-10-25 INGEST | same as R06a; two runs (10.5 h guard), sha_note.txt declares the second sha; output -> `tlcnn-out-R06d` still to be published |
| R07a | 1 | X7 long scratch mnv3/shuf | S02 | ✔ (2026-10-16) | ingested+validated | 6 / 6 | PASS (5 jobs + resume run) | 2026-10-17 INGEST | resume run finished `shuf scr s2026 long60` (resumed from epoch 48, full 60-epoch trajectory); all six final checkpoints are in the resume output, publish that output as the dataset `tlcnn-final-r07a` (the earlier `tlcnn-out-r07a` lacks the sixth model and is superseded; run the R07a publisher again, then New Dataset). Embedded sha 8a7cd5daf56a for all six jobs |
| R07b | 1 | X7 long scratch mvit | S02 | ✔ (2026-10-16) | ingested+validated | 2 / 2 | PASS | 2026-10-17 INGEST | output -> `tlcnn-out-R07b`; the bank of the long models is the separate notebook R07c (D-039) |
| R07c | 1 | X7 bank of the 8 long scratch models (core profile) | S03 | ✔ (2026-10-17) | ingested+validated | 3 / 3 | PASS (3 jobs x 185 conditions) | 2026-10-19 INGEST | 0.9 h wall for the three jobs; ran with the R07a dataset under its old name (all 8 checkpoints were found); output -> `tlcnn-out-R07c` still to be published |
| R08a | 2 | X8a mnv3 ladders (s1), X8b single-stage (s2) | S05 | ✔ (2026-10-26) | ingested+validated | 64 / 64 | PASS both shards (33 + 26 trained models, 5 ladder banks of 11 models x 26 conditions) | 2026-10-26 INGEST | actual 17.1 h job wall time (projected 17.0); output -> `tlcnn-out-R08a-s1` / `-s2` still to be published |
| R08b | 2 | X8a shuf (s1) + X8e plasticity (s1), X8a mvit (s2) | S05 | ✔ (2026-10-26) | ingested+validated | 54 / 54 | PASS both shards (27 + 18 trained models, 9 banks) | 2026-10-26 INGEST | actual 12.2 h (projected 13.6); output -> `tlcnn-out-R08b-s1` / `-s2` still to be published |
| R08c | 2 | X8d probes + X8f (s1), X8c stitching (s2) | S05 | ✔ (2026-10-26) | ingested+validated | 149 / 149 | PASS both shards (s2: 120 stitched, 8 banks, 11 weak stitches < 20 % reported, D-060; s1: 18 jobs + the 3 `cka_jpeg` probes re-run as `R08c_s1b`, D-059) | 2026-10-26 INGEST | two code shas in s1, declared in `sha_note.txt`; first-run failure records in `results/raw/_superseded/`; actual 8.4 h + 0.1 h; output -> `tlcnn-out-R08c-s1` / `-s2` still to be published |
| R09a | 4 | X10a: s1 mnv3, s2 shuf, s3 mvit seeds 42/123, s4 mvit seed 2026 | S06 | check run on Kaggle (2026-10-26, sha 254497b64f43); static parse of every cell | ingested+validated | 36 / 36 (+4 bank) | PASS all four shards | 2026-10-27 INGEST | actual job wall time 6.6 / 6.3 / 5.4 / 2.5 h (projected 6.2 / 6.4 / 4.8 / 2.5); ingest as `R09a_s1` .. `_s4`; outputs -> `tlcnn-out-R09a-s1` .. `-s4` |
| R09b | 4 | X10b,c,e,f: s1 mnv3 b+c, s2 shuf b+c, s3 mnv3 e+f, s4 shuf + mvit e+f | S06 | check run on Kaggle (2026-10-26); static parse of every cell | ingested+validated | 48 / 48 (+4 bank) | PASS all four shards | 2026-11-01 INGEST | actual job wall time 6.3 (s1, re-run after a first attempt that ended with no output) / 5.7 / 2.8 / 5.8 h; ingest names `R09b_s1` .. `_s4` |
| R10 | 3 | X13a probes + X13b data-efficiency: s1 mnv3, s2 shuf, s3 mvit | S07 | check run on Kaggle (2026-10-27, passed); static parse of every cell | ingested+validated | 35 / 35, 35 / 35, 36 / 36 | PASS all three shards (24 trainings, 10-11 probes, 1 bank each) | 2026-11-01 INGEST | actual job wall time 4.6 / 4.3 / 5.1 h (projected 6.7 / 6.7 / 7.1); outputs -> `tlcnn-out-R10-s1` .. `-s3` still to be published; shard 3 also has the `imnet_raw_native` probe (F23) |
| R11 | 3 | X14 prevention (mnv3): s1 tinstd + tinphoto seed 42, s2 the same with seed 123, s3 tinphotoho seed 42 | S07 | check run on Kaggle (2026-10-27, passed); static parse of every cell | ingested+validated | 18 / 18, 18 / 18, 10 / 10 | PASS all three shards; sanity (S09 step 3) PASS | 2026-11-03 INGEST | actual job wall time 6.6 / 6.6 / 3.8 h (projected 8.9 / 8.9 / 5.0); the first attempt of shard 2 ended with no output (suspected weekly-quota kill) and was re-run; outputs -> `tlcnn-out-R11-s1` .. `-s3` |
| R12a | 2 | X9a heat maps: s1 mnv3 + shuf, s2 mvit (18 models, full + pilot grids) | S08 | check run on Kaggle (2026-11-01, passed, sha 9e748da09284); static parse of every cell | ingested+validated | 4 / 4, 2 / 2 | PASS both shards (84 + 42 map files); sanity PASS | 2026-11-03 INGEST | the 126 `heatmaps/*.npz` files are not in `results_bundle.zip` and were fetched separately; outputs -> `tlcnn-out-R12a-s1` / `-s2` |
| R12b | 1 | X9e cue-conflict (30 models) + X16 CKA / Davies-Bouldin | S08 | as R12a | ingested+validated | 7 / 7 | PASS; sanity PASS (30 models, 1,232-2,583 decisive pairs each; 25 CKA pairs per architecture) | 2026-11-03 INGEST | `cue_predictions.npz` and `cue_grid.png` fetched separately; `cue_set.npz` (3,600 stimuli, 177 MB) stays on Kaggle; output -> `tlcnn-out-R12b` |
| A01a / A01b / A01c | 3 shards each (CPU) | image-level A01: cells, OOD, hierarchical bootstrap | S10 | ✔ (2026-11-03) | ingested+validated | 3 / 3 each | PASS x 9 | 2026-11-07 INGEST | one account per architecture; sha 749d290cb501 |
| A02a / A02b / A02c | 4 shards each (CPU) | image-level A02: JPEG / codec curves, low light, ExDark | S11 | ✔ (2026-11-07) | ingested+validated | 4 / 4 each | PASS x 12 | 2026-11-07 INGEST | point accuracies equal the R03 metrics |
| A03a / A03b / A03c | 1 each (CPU) | calibration remedies (X11) | S12 | ✔ (2026-11-07) | ingested+validated | 1 / 1 each | PASS x 3 | 2026-11-07 INGEST | MC dropout MobileNetV3 only |
| C_* (17 CPU notebooks + 7 contrast manifests inside R14a-f) | CPU | hierarchical seed x image intervals of the A04 / A05 contrasts (`tools/make_S13b.py`, 24 manifests, 178 pairs, 0 blocked) | 2026-11-11 | ✔ | ingested+validated (all 17; the other 7 manifests C_R04a, C_stitch, C_ladder_shuf / _mvit / _mnv3, C_prev_p1 / _p2 ran inside R14d, R14c, R14a, R14b, R14e, R14f) | per notebook | PASS (point values equal the metrics tables) | 2026-11-11 INGEST | run per dataset owner (D-067); the three that errored on incomplete banks were closed by the re-banks R14a-f (D-066, D-069) |
| R13a / R13b | GPU | F23 MobileViT native-input stitching + raw probes / 3-seed control | 2026-11-11 | ✔ | ingested+validated | 12 / 12, 4 / 4 | PASS | 2026-11-11 INGEST | see MEMORY section C and D-068 |
| R14a / R14b / R14c / R14d | GPU | re-bank of the overwritten banks (D-066) + contrast jobs: shuf ladder / mvit ladder / stitching / GTSRB mnv3+shuf | 2026-11-11 | ✔ | R14a-d ingested+validated | 2/2, 2/2, 6/6, 5/5 | PASS | 2026-11-11 INGEST | R14d (113 conditions x 2 architectures) was the slowest |
| C_aug_mnv3 / C_aug_shuf_p2 / C_aug_mvit | CPU | augmentation contrasts after the dataset sharing (13 / 12 / 8 pairs) | 2026-11-11 | ✔ | ingested+validated | 1 / 1 each | PASS | 2026-11-11 INGEST | C_aug_mnv3 supersedes the earlier partial run (9 pairs) |
| R14e / R14f | GPU | re-bank + contrast: MobileNetV3 ladder (68 models, 53 pairs) / prevention (30 models, aug profile, 14 pairs) | 2026-11-11 | ✔ | ingested+validated | 2/2, 3/3 | PASS (R14f arm means differ from the first-ingested tables in 4 of 3,420 cells by 1 image of 10,000: GPU non-determinism, tolerance 1e-3 like R14d) | 2026-11-11 INGEST | R14f ran about 3.5 h |
| R01c / R01d | CPU | ExDark index, style pool | S01 | ✔ | ingested+validated | 1 / 1 each | PASS | 2026-11-11 INGEST | R01f / R01g: only `cache_meta.csv` kept on Kaggle |

## 3. Experiment blocks

| Block | Notebooks | Data complete | Analysis | Evidence |
|---|---|---|---|---|
| X1 | R02, R03 | ✅ | A01 ✅ | ✅ |
| X2 | – | – | A01 ✅ | ✅ |
| X3 | R03 | ✅ | A01 ✅ | ✅ |
| X4 | R01a, R03 | ✅ | A02 ✅ | ✅ |
| X5 | R01a, R03 | ✅ | A02 ✅ | ✅ |
| X6 | R01b, R04–R06 | ✅ | A04 ✅ | ✅ |
| X7 | R02, R07 | ✅ | A03 ✅ | ✅ |
| X8 | R08a/b/c | ✅ | A05 ✅ | ✅ |
| X9 | R03, R09b, R12a/b | ✅ | A05 ✅ | ✅ |
| X10 | R09a/b | ✅ | A04 ✅ | ✅ |
| X11 | R03 | ✅ | A03 ✅ | ✅ |
| X12 | R01b, R03 | ✅ | A02 ✅ | ✅ |
| X13 | R10 | ✅ | A04 ✅ | ✅ |
| X14 | R11 | ✅ | A04 ✅ | ✅ |
| X15 | R00, all env.json | ✅ | S15 ✅ | ✅ |
| X16 | R12b, R03 | ✅ | A05 ✅ | ✅ |

Hierarchical image-level intervals (X2.5) exist for X1-X5, X7, X11, X12 (A01-A03) and, since 2026-11-11, for all contrasts of X6, X10, X13 and X8a (A04 / A05): 1,153 contrasts, 797 matched to per-seed tests (576 agree on significance, 219 interval-only, mostly the 3-seed ladders, 2 per-seed-only, sign always agrees; MEMORY D-065 to D-067).

## 4. Budget

| Item | Value | Updated |
|---|---|---|
| Projected GPU-h (budget.csv) | **Nothing is left to run**: every GPU notebook of the plan (R00-R12) and of the later gap closure (R13a/b, R14a-f) has finished and is ingested. Everything after this (S10-S15 analyses, audit) is CPU only. SCHEDULE provisional total was 149 h | 2026-11-03 INGEST |
| Projected S02 runtime (T4, R00 epoch times + ~11 s/epoch trajectory eval) | R02a ~4.3 h, R02b ~4.3 h, R02c ~4.5 h (2 shards), R07a ~8.6 h, R07b ~3.1 h; total ~25 h single-GPU | 2026-10-16 S02 |
| Measured epoch times (R00) | T4, 12-epoch run ~15 min for every arch: ~75 s mnv3 / ~75 s shuf / ~80 s mvit per epoch (loader bound, 2 workers); eval 10k ~5.5 s; JPEG-q5 condition pass ~15 s | 2026-10-16 INGEST |
| Reductions applied | none (no quota number was given to S03; `results/merged/budget_reductions.csv` lists r1-r10 with savings) | 2026-10-17 S03 |
| GPU-h consumed so far | ~284 h by finished GPU notebooks (job wall time: R02-R08 209.5, R09 41.4, R10 14.0, R11 17.0, R12 ~2.5) + the short check runs (~2 h); R13a/b and R14a-f (2026-11-11 re-banks; R14f about 3.5 h) are not included in the figure; failed attempts that left no output (R09b_s1 and R11_s2 first runs) are not in the figure. Breakdown in the private notes | 2026-11-03 INGEST |

## 5. Blockers / issues

| Date | Item | Description | Owner | Resolved |
|---|---|---|---|---|
| 2026-10-17 | Budget gate (S03 step 4) | Kaggle shows a **weekly GPU quota of 30 h** (found 2026-10-27 from a rejected push); the remaining hours cannot be read from the CLI. The projection was never compared with a pooled number and no SCHEDULE section 4 reduction was applied; with ~7.5 h still to launch the remaining work fits one week of quota, so the gate is moot unless failures force re-runs | human | moot |
| 2026-11-01 | Silent run failures | Two runs ended in ERROR with no output and an empty log (R09b_s1 first attempt, R11_s2 first attempt). Both started late in the week and are consistent with the weekly quota running out mid-run (session killed, nothing saved); both were pushed again and the R09b_s1 re-run succeeded. Rule: start long notebooks soon after the weekly reset, and treat an ERROR with no log as a quota kill | Claude | yes (both re-runs succeeded) |
| 2026-11-03 | Output datasets not yet created | The publisher notebooks of every finished notebook have run (R03-R12; the R08-R12 ones on 2026-11-03: 23 notebooks, 0.00-1.23 GB each, all printed PUBLISHER-OK), but a dataset exists only for the earlier outputs (X1, R03, R04 partly, R07). Creating a dataset is the human step: open the finished publisher and use New Dataset on its Output tab (list in the private notes), then verify it once with `tools/make_dataset_check.py`. No notebook still to be built consumes these datasets (the analyses read `results/`), so this only matters if the checkpoints or banks are wanted on Kaggle | human | no |
| 2026-11-11 | Datasets of several accounts | Output datasets are private to their owner and cannot be shared by the CLI (F10); ten named datasets were shared in the web UI by the human and `tools/make_S13b.py --shares` re-planned all 178 contrast pairs (0 blocked); the three augmentation notebooks (C_aug_mnv3, C_aug_shuf_p2, C_aug_mvit) ran and are ingested; the MobileNetV3 ladder and the prevention models were re-banked (R14e, R14f, ingested) | human | yes |
| 2026-11-11 | Remaining work (human) | Compute and analysis are finished: every REVIEWER_MAP row has evidence, the audit passes (0 missing, 99 of 99 notebooks validate). Left: official URL / licence / checksum of each external dataset (R2.8), sizes and checksums of the Kaggle-hosted archives, the Zenodo archives, the push to the remote, the manuscript (R2.11 and all text). Optional: dataset creation from the finished publisher notebooks (2026-11-03 item), the AWS sessions S-AWS* (nothing left to run) | human | no |
| 2026-11-01 | F23 MobileViT normalisation | The MobileViT ImageNet weights expect un-normalised input; the frozen recipe normalises every model. Frozen raw-weights probes of MobileViT are hurt (probe 41.6 % clean vs 84.0 % on native input, R10_s3). Analyses must report both; the R08c raw-`imagenet` layer probes of MobileViT used the normalised input | analysis (S13/S14) | **resolved 2026-11-11 (R13a / R13b, MEMORY D-068):** raw parts re-run on native input; the control shows the headline MobileViT results are insensitive |

## 6. Datasets (verification log)

A dataset is verified once with `tools/make_dataset_check.py` (CLAUDE.md section 4.3) and marked here; marked datasets are
not checked again unless a new version is published. Neutral names only (fragments).

| Dataset | Content | Checked ✔ | Notes |
|---|---|---|---|
| `tlcnn-weights` | ImageNet state_dicts | ✔ 2026-10-20 | 3/3 files |
| `tlcnn-cache-c10` | R01a caches | ✔ 2026-10-20 | 230/230 conditions |
| `tlcnn-cache-ext` | style pool, ExDark index, Tiny-IN split, Food / GTSRB indices, C-style caches | ✔ 2026-10-20 | merged from R01c, R01d, R01e, R01f, R01g by the publisher; C-style 75/75 for GTSRB and Food |
| `tlcnn-out-r02a`, `-r02b`, `-r02c-s1`, `-r02c-s2` | X1 training outputs | ✔ 2026-10-20 | 17/17, 17/17, 11/11, 6/6 jobs; all checkpoints present |
| `tlcnn-out-r07b` | X7 mvit long runs | ✔ 2026-10-20 | 2/2 jobs |
| `tlcnn-out-r07a` | X7 mnv3 / shuf long runs (resume output, holds all 6 checkpoints) | ✔ 2026-10-21 | checkpoints 6/6 and the done.json of the resumed job |
| `tlcnn-out-r03b`, `tlcnn-out-r03c-s1`, `tlcnn-out-r03c-s2`, `tlcnn-out-r07c` | logit banks | ✔ 2026-10-20 | all bank files present with the right model lists, 0 bad |
| `tlcnn-out-r03a` | logit bank mnv3 | ✔ 2026-10-21 | 185/185 + 208/208 + 35/35 bank files, 0 bad |

## 7. AWS budget (numbers only)

| Item | Value | Updated |
|---|---|---|
| Credit at start | to be filled by the human (Billing console) | |
| Cap (80 %) | to be filled | |
| Spent (estimate / actual) | 0 / 0 USD | 2026-10-21 |
| Remaining credit | to be filled | |
| Quota: G/VT spot vCPU | 4 (one g4dn.xlarge); increase not yet requested | 2026-10-21 |
| Instance choice | pending the R00 timing on AWS (rule: SCHEDULE section 6) | |
