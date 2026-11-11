# REVIEWER_MAP.md — every comment → experiments → evidence → acceptance

Status values: ⬜ not started · 🟨 running · 🟦 data in, analysis pending · ✅ evidence written.
S15 fills the "Evidence file" column; analysis sessions update status.

All experiments and analyses behind every row are complete (2026-11-11; audit PASS, 99 of 99 notebooks validate). Parts that only the human can finish: R2.8 (official URL, licence and checksum of every external dataset; archive sizes and checksums; Zenodo archives; the push to the remote) and R2.11 and the text of every row (writing phase).

## Reviewer 1

| ID | Comment (short) | Experiments | Analysis | Evidence file | Acceptance (what must exist) | Status |
|---|---|---|---|---|---|---|
| R1.1 | n=3 seeds; only 7/15 survive Holm; MobileViT not in stats | X1, X2 | A01 | `evidence/R1.1.md` | 10-seed per-seed tables for 3 archs; stats_core.csv incl. mvit; Holm counts per arch; power note | ✅ |
| R1.2 | CIFAR-10@128 only; Tiny-IN overlaps ImageNet; effect smaller at scale; high-res edge realism unclear | X6a, X6b, X6c, X4 (native-32), X5 (native-32) | A04, A02 | `evidence/R1.2.md` | GTSRB + Food-disjoint results w/ CIs; Tiny-IN A→B disjoint transfer result; E1 at 3 seeds + mvit + relative retention; q* native vs 128 | ✅ |
| R1.3 | Real MJPEG contradicts synthetic for 2 archs | X5, X4 | A02 | `evidence/R1.3.md` | Accuracy-vs-bpp curves for MJPEG/WebP/x264(/x265)/PIL at 128 & 32; crossover bpp per codec with CI; explanation of v1 E9 (bpp of q:v 40 / fallback) | ✅ |
| R1.4 | Texture proxy fails; association only, no causal mechanism | X9a–e | A05 | `evidence/R1.4.md` | fixed heat maps; normalised retention stats; cross-model association; low-pass-aug causal test; corrected cue-conflict (n=30 models) and proxy correlation | ✅ |
| R1.5 | Re-init ≠ localisation; need controlled interventions / per-layer frequency response | X8a–f | A05 | `evidence/R1.5.md` | ladders w/ k=0 control + clean acc (3 seeds, 3 archs); single-stage map; stitching/transplant table; per-layer RΔ/CKA/HFI curves; plasticity controls; corrected CKA-ft | ✅ |
| R1.6 | Photometric aug includes test perturbation; AugMix/PixMix excluded | X10a–f, X14 | A04 | `evidence/R1.6.md` | same-recipe comparison; held-out & cross-codec policies; matched-ops AugMix; mCE-disjoint, C̄, CIFAR-10.1; two-claim verdict | ✅ |

## Reviewer 2

| ID | Comment (short) | Experiments | Analysis | Evidence file | Acceptance | Status |
|---|---|---|---|---|---|---|
| R2.0a | Summary: statistical power | X1, X2 | A01 | `evidence/R2.0.md` | as R2.1 | ✅ |
| R2.0b | Summary: q* uncertainty & derivation | X4 | A02 | `evidence/R2.0.md` | as R2.3 | ✅ |
| R2.0c | Summary: learned vs architectural not established | X7, X8c, X8d, X6b, X14 | A03, A05, A04 | `evidence/R2.0.md` | effective-robustness at matched accuracy; transplant results; raw-ImageNet front/probe results | ✅ |
| R2.0d | Summary: frequency sensitivity vs texture | X9 | A05 | `evidence/R2.0.md` | as R2.5 | ✅ |
| R2.0e | Summary: reproducibility | X15 | S15 | `evidence/R2.0.md` | as R2.8/2.9 | ✅ |
| R2.1 | ≥5 (5–10) seeds; per-seed + CIs; same protocol all archs | X1, X2 (+ seed counts in every block) | A01 | `evidence/R2.1.md` | seed-count table for EVERY block; per-seed CSVs; CIs everywhere | ✅ |
| R2.2 | Abstract/conclusions claim all 3 archs; MobileViT untested | X1, X2, X3 | A01 | `evidence/R2.2.md` | mvit mCE + stats + OOD; "claims × arch" coverage matrix (which claims hold for which arch) | ✅ |
| R2.3 | Crossover: method, grid, interpolation, CIs, not universal | X4, X5 | A02 | `evidence/R2.3.md` | methods paragraph facts (grid, estimator), q* with CI per arch & variant & axis; sensitivity table | ✅ |
| R2.4 | Tiny-IN overlap; moderate or class-disjoint eval | X6a, X6b, X6c | A04 | `evidence/R2.4.md` | as R1.2 | ✅ |
| R2.5 | Distinguish frequency sensitivity from unvalidated texture mechanism | X9 | A05 | `evidence/R2.5.md` | as R1.4 + explicit "measured vs hypothesised" table | ✅ |
| R2.6 | MobileViT OOD missing | X3 | A01 | `evidence/R2.6.md` | OOD table 3 archs × 3 sources × 2 scores, 10 seeds, CIs | ✅ |
| R2.7 | Adversarial: remove or move to SI | — (D-008) | — | `evidence/R2.7.md` | note: no new runs; v1 table moved to SI with scope sentence | ✅ |
| R2.8 | Data/code availability | X15 | S15 | `evidence/R2.8.md` | release bundle manifest; dataset source table (URL, licence, checksum, preprocessing) | ✅ |
| R2.9 | Reproducibility subsection (versions, hardware, determinism, BN, AMP) | X15 | S15 | `evidence/R2.9.md` | `REPRODUCIBILITY.md` filled from env.json of every notebook + determinism.csv | ✅ |
| R2.10 | Intro/RW length, 28 figures, consistent stats, typo | X2 (stats template) | S15 | `evidence/R2.10.md` | single stats table template used everywhere; proposed main vs SI figure list from new outputs (writing later) | ✅ |
| R2.11 | Preprints → peer-reviewed refs | — (writing phase) | — | `evidence/R2.11.md` | placeholder: handled during writing | ✅ |

## Internal defects (MEMORY §B) — must also be closed

| ID | Experiments | Analysis | Status |
|---|---|---|---|
| B1 | X13a | A04 | ✅ |
| B2 | X8f | A05 | ✅ |
| B3 | X9a | A05 | ✅ |
| B4 | X11 | A03 | ✅ |
| B5 | X14 | A04 | ✅ |
| B6 | X10a | A04 | ✅ |
| B7 | X5 | A02 | ✅ |
| B8 | X9e | A05 | ✅ |
| B9 | X12 | A02 | ✅ |
| B10 | X13b | A04 | ✅ |
| B11 | X1, X4 | A01/A02 | ✅ |
| B12 | X9b | A05 | ✅ |
| B13 | X4 | A02 | ✅ |
| B14 | X1, X2 | A01 | ✅ |
| B15 | X8a/b | A05 | ✅ |
| B16 | X1 bank, X12, X16 | A01–A05 | ✅ |
| B17 | X6b, X6c | A04 | ✅ |
| B18 | X4, X5 | A02 | ✅ |
