# SCHEDULE.md — 7-day plan, notebook inventory, GPU budget, budget gate

Window: Day 1 = the day S00 runs; Day 7 = experiments complete and audited.
Writing starts after Day 7 (out of scope).

## 1. Notebook inventory (each row = one Kaggle kernel run; shards are separate kernels)

All notebooks embed their own code (CLAUDE.md §3); the "Needs" column lists **data inputs only**.
R00 (internet on) produces `tlcnn-weights` which every training notebook attaches.

Provisional GPU-hours assume per 12-epoch CIFAR run at 128 px: mnv3 ≈ 10 min, shuf ≈ 8 min,
mvit ≈ 20 min on one T4 (data-loader bound). **R00 measures the real values**; then
`tools/budget.py` recomputes this table (S03 does it).

| Notebook | Shard | Blocks | Accel. | Internet | Needs (inputs) | Jobs | Prov. h |
|---|---|---|---|---|---|---|---|
| R00 | – | gate, env, timing, determinism, import-check, ImageNet weights export (X15) | T4 | **on** | cifar10, phase0 ckpts | 18 gate-evals, 3 trains, 6 timing | 1.5 |
| R01a | – | C10 caches: JPEG/codecs, C̄, C10.1, fractals | CPU | **on** | cifar10 | 6 build_cache | (CPU) 5 |
| R01b | – | ext prep: Tiny-IN split, Food-disjoint, GTSRB, cstyle caches, ExDark σ̂, STL-10, AdaIN weights | CPU | **on** | tiny-imagenet, food-101, gtsrb, exdark | 8 build_cache | (CPU) 5 |
| R02a | – | X1 mnv3 seeds 0–6 (+traj, snapshots) | T4 | off | tlcnn-weights, cifar10, cache-c10 | 14 | 2.3 |
| R02b | – | X1 shuf | T4 | off | same | 14 | 1.9 |
| R02c | 1/2, 2/2 | X1 mvit | T4 | off | same | 7 + 7 | 4.7 |
| R03a | – | bank mnv3 (core 20, ext 10, mcdrop) | T4 | off | tlcnn-weights, cifar10(-C), cache-c10, phase0, R02a out, ood sets, exdark | 3 bank jobs | 1.5 |
| R03b | – | bank shuf | T4 | off | same w/ R02b | 2 | 1.5 |
| R03c | 1/2, 2/2 | bank mvit (core / extended) | T4 | off | same w/ R02c | 2 | 3.5 |
| R04a | – | X6a GTSRB (3 archs) + Food mnv3/shuf | T4 | off | tlcnn-weights, cache-ext, gtsrb, food | 30 + eval | 8 |
| R04b | – | X6a Food mvit | T4 | off | same | 6 + eval | 5.5 |
| R05a | – | X6b pretrain A (mnv3×2, shuf) + transfers mnv3/shuf | T4 | off | tlcnn-weights, cache-ext, tiny-imagenet(-C) | 3 + 30 | 7 |
| R05b | – | X6b mvit pretrain A + transfers | T4 | off | same | 1 + 9 | 4 |
| R06a | – | X6c mnv3/shuf seeds 123, 2026 (+ seed 42 if v1 ckpt missing) | T4 | off | tlcnn-weights, tiny-imagenet(-C) | 8 (+4) | 6.5 |
| R06b / R06c | – | X6c mvit (seeds 42,123 / 2026 + eval) | T4 | off | same | 4 / 2 | 5 / 5 |
| R07a | – | X7 long scratch mnv3, shuf | T4 | off | tlcnn-weights, cifar10, cache-c10 | 6 | 4.5 |
| R07b | – | X7 long scratch mvit + bank for all 8 | T4 | off | same | 2 + bank | 4 |
| R08a | 1/2, 2/2 | X8a mnv3 ladders + X8b single-stage | T4 | off | tlcnn-weights, cifar10(-C), cache-c10, phase0 | 59 | 11 |
| R08b | 1/2, 2/2 | X8a shuf/mvit ladders + X8e plasticity | T4 | off | same | 45 | 10 |
| R08c | – | X8c stitching, X8d layer probes, X8f CKA-ft | T4 | off | phase0, R02a/b/c out (seeds 0,1) | ~45 | 3 |
| R09a | 1/4 … 4/4 | X10a (mnv3 / shuf / mvit-1 / mvit-2) | T4 | off | tlcnn-weights, cifar10(-C), cache-c10 (fractals, C̄, C10.1) | 36 + eval | 16 |
| R09b | 1/3 … 3/3 | X10b, c, e, f (=X9d) | T4 | off | same | 48 + eval | 13 |
| R10 | 1/3 … 3/3 | X13a probes + X13b data-eff (by arch) | T4 | off | tlcnn-weights, cifar10, cache-c10, phase0 | 54 (+36 opt.) + 18 + probes | 12.5 |
| R11 | 1/2, 2/2 | X14 prevention (pretrain seed 42 branches / seed 123 branches) | T4 | off | tlcnn-weights, tiny-imagenet, cifar10(-C), cache-c10 | 5 pretrain + 30 | 10.5 |
| R12a | 1/2, 2/2 | X9a heat maps | T4 | off | tlcnn-weights, cifar10, phase0 | 36 heatmaps + pilot | 5.5 |
| R12b | – | X9e cue-conflict, X16 CKA/DB | T4 | off | cache-ext (AdaIN, STL), phase0, R02 outs | 30 + repr | 2 |
| **Total** | | | | | | | **≈ 149 GPU-h** (+10 CPU-h) |

## 2. Day plan (critical path in bold)

| Day | Claude sessions | Kaggle launches | Ingest/analysis |
|---|---|---|---|
| 1 | **S-DS** → **S00** → **S01** → **S02** | **R00** (after S00); **R01a**, **R01b** (CPU, after S01); **R02a/b/c** (after R00 gate passes + S02) ; R07a/b (after S02) | INGEST R00 |
| 2 | **S03**, S04, S05 | **R03a/b/c** as each R02 finishes; R04a/b, R05a/b, R06a/b/c (after S04 + R01b); R08a/b (after S05) | INGEST R01a/b, R02* |
| 3 | S06, S07, S08 | R09a/b (after S06), R10, R11 (after S07), R12a (after S08), R08c + R12b (after R02 ingested) | INGEST as they finish |
| 4 | **S10 (A01)**, S11 (A02) | re-runs of any failed/timeout shards (resume) | INGEST |
| 5 | S12 (A03), S13 (A04) | remaining shards | INGEST |
| 6 | S14 (A05) | last re-runs | INGEST |
| 7 | **S15** audit + reproducibility pack | — | — |

Rule: as soon as a notebook finishes, run the INGEST prompt for it (S09 template).
Analyses may start on partial data but must be re-run at the end (S15 checks timestamps).

## 3. Budget gate (run in S03 with R00 timing)

1. `python tools/budget.py` → projected GPU-h per notebook from measured per-epoch and
   per-image times (formula: Σ_jobs epochs × epoch_time(arch, img_size, dataset_size,
   aug_cost_factor) + Σ_bank conds × n × K / throughput(arch)). aug_cost_factor: base 1.0,
   augmix 2.6, pixmix 1.3, photo 1.25, photo_heldout 1.25, webp_only 1.3, lowpass 1.15,
   augmix_photo 2.8 (refine after the first R09 jobs).
2. Available = remaining GPU quota recorded in the private notes (human fills).
   If two GPUs per session do not cost extra quota (F6), effective availability doubles
   (runner `--gpus 2`).
3. If projected ≤ available: run everything as specified.
4. If projected > available: apply reductions from §4 **in order** until projected ≤
   available; record each applied reduction as a D-entry with the numbers.

## 4. Pre-declared reductions (apply in this order only; never touch items not listed)

| # | Reduction | Saves (prov.) |
|---|---|---|
| r1 | X13b optional sizes {1000, 5000} not run (already default) | — |
| r2 | X6c mvit: seeds {42,123} only | 3.3 h |
| r3 | X10a mvit: seeds {42,123} only | 2.5 h |
| r4 | X8b mvit ladder: k ∈ {0,2,4}, freeze {2} | 2 h |
| r5 | X7 mvit long scratch: seed 42 only | 1.7 h |
| r6 | X13b mvit: seeds {42,123} | 1.3 h |
| r7 | X6a Food mvit: seeds {42,123} | 1.6 h |
| r8 | X8b single-stage (mnv3): seed 123 only for i ∈ {0..6} (seed 42 full) | 1.0 h |
| r9 | `extended` profile seeds: {42,123,2026} instead of ext5 | 1.5 h |
| r10 | core grid: 8 seeds (drop 5, 6) — never below 5 | 2.6 h |

Never reduce: R00 gate, X1 below 5 seeds, MobileViT in X1/X3, X4, X5, X8a k=0 control,
X8c/X8d, X10a for mnv3/shuf, X10d evaluations, X11, X12 additive grid on all 3 archs,
X14 matched control.

## 5. Failure handling

- Timeout: just re-run the same kernel with its own previous output attached (runner
  resumes). Record the re-run in the private notes.
- Crash in a job: runner logs traceback to `run_log.txt` and continues with the next job;
  after the run use the S-FIX prompt with the log.
- Wrong numbers in gate (R00): STOP everything; S-FIX R00 before any other GPU run.
