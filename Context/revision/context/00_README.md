# Revision Experiment Pack — TL-CNN (PONE-D-26-41109, major revision)

This folder is the single source of truth for the **experimental** part of the major
revision. Paper writing is out of scope here and happens afterwards from the evidence
this pack produces.

## Files and read order

| # | File | What it is | Who reads it |
|---|---|---|---|
| 1 | `CLAUDE.md` | Rules, invariants, session protocol. **Read first, every session.** | every session |
| 2 | `MEMORY.md` | Known facts, bugs found in the v1 study, decisions log, open questions. | every session |
| 3 | `PROGRESS.md` | Status board for every notebook, job block, analysis and session. | every session |
| 4 | `SESSIONS.md` | Exact step-by-step instructions for every Claude session (S00–S15 + templates). | the session named in the prompt |
| 5 | `EXPERIMENTS.md` | Full specification of every experiment block X1–X15 (design, grids, seeds, outputs, acceptance checks, interpretation rules). | build + analysis sessions |
| 6 | `CONDITIONS.md` | The evaluation-condition registry (every corruption/codec/shift, exact parameters and IDs). | S01, S03, analysis sessions |
| 7 | `ARCHITECTURE.md` | Code layout (`revcore` package), job-manifest runner, data flow, naming conventions, Kaggle I/O. | build sessions |
| 8 | `RESULTS_SCHEMA.md` | Exact column contracts for every CSV / NPZ produced. | build + analysis sessions |
| 9 | `REVIEWER_MAP.md` | Every reviewer comment → experiment(s) → output file(s) → acceptance check. | S15, and any time scope is questioned |
| 10 | `SCHEDULE.md` | 7-day plan, GPU-hour budget, budget gate, pre-declared reductions. | human + S-STATUS |
| 11 | `PROMPT_BOOKLET.md` | One minimal prompt per Claude session (P00 = dataset audit first), plus the human steps around it. | human |
| 12 | `DATASETS_REQUIRED.md` | (created by S-DS) list of every data input the notebooks need. | S-DS, human |

`_private/` at the repository root is local-only bookkeeping (private notes, credentials). It is git-ignored and must never be
committed or referenced from code. Claude **commits** regularly and formally but **never
pushes** (CLAUDE.md §4); pushing is the human's job.

## One-paragraph summary of what we are doing

The submitted study compared ImageNet-pretrained vs from-scratch MobileNetV3-Small,
ShuffleNetV2 x0.5 and MobileViT-XXS on CIFAR-10(-C) at 128 px. Reviewers asked for:
≥5 (ideally 10) seeds with one statistics protocol across **all three** architectures;
MobileViT mCE and OOD; a rigorous JPEG crossover with CIs; a proper real-codec study;
class-disjoint / higher-resolution generalisation; a separation of frequency sensitivity
from the failed texture explanation; causal (not just interventional) layer
localisation; fair augmentation comparisons; and full reproducibility. Cross-checking
the v1 manuscript against v1 results also exposed several invalid statements (see
`MEMORY.md §B`) that need re-measurement. This pack specifies 15 experiment blocks
(X1–X16) executed as Kaggle notebooks (R00–R12) generated from one shared package
(`revcore`) and one generic job runner — **each notebook embeds its own copy of the code and
needs only data inputs** — followed by 5 CPU analysis sessions (A01–A05)
and a final audit (S15).

## Directory this pack expects

```
<repo>/
  _private/                      # git-ignored (private notes)
  project/
    notebooks/                   # v1 notebooks (read-only reference; source of the v1 core block)
    results/                     # v1 CSVs (read-only; comment line on top → read with comment='#')
    revision/
      context/                   # THIS PACK
      revcore/                   # shared python package (built in S00+)
      jobs/                      # job manifests (*.jsonl), one per notebook shard
      notebooks/                 # generated runner notebooks rev_Rxx*.ipynb
      analysis/                  # CPU analysis scripts A01..A05
      results/                   # ingested outputs (CSVs; large banks stay out of git)
        raw/<Rxx>/               # as pulled from Kaggle
        merged/                  # merged tables used by analysis
        figures/                 # analysis figures (png + pdf)
        evidence/                # per-reviewer-comment evidence digests (S15)
      tests/                     # pytest (bit-identity vs v1, smoke tests)
      tools/                     # build_notebook.py, ingest.py, validate.py, env_capture.py
```
