# PROMPT BOOKLET — one prompt per Claude session

How it works: every Claude session gets **one short prompt** from this booklet. All the
detail lives in the context files, so the prompts stay minimal and identical in form.
Start a fresh Claude Code session at the repository root for each prompt. Do not add
extra instructions unless the booklet asks you to fill a `<placeholder>`.

**Three standing rules (apply to every prompt below):**
1. **Claude commits, you push.** Each session ends with a "READY TO PUSH" block (branch,
   commit list, checks). Read it, then run the `git push` line yourself. Claude never pushes.
2. **Notebooks are self-contained.** Upload the generated `.ipynb` to Kaggle as-is — no code
   dataset, no extra files. Only *data* is attached (datasets/caches/weights/checkpoints).
   Each notebook's first cell tells you exactly which data to attach and fails fast if
   something is missing.
3. **Every new Kaggle dataset you create → make it available to the notebooks that
   consume it** (details in the private notes). Claude lists the exact datasets at the end
   of each session.

Kaggle notebook settings (all notebooks): Persistence = Files only; keep the same
Environment image as R00's `env.json` records; Accelerator and Internet as listed in each
notebook's header. Where each notebook runs is in the private notes.

---

## Day 1

### ☐ P00 — S-DS Dataset audit (do this first)
Put the Kaggle credentials in `_private/creds/` first.
```
Session S-DS. Read project/revision/context/CLAUDE.md and follow it; do S-DS from SESSIONS.md exactly. Credentials are in _private/creds/.
```
**You do next:** `git push` (only `context/DATASETS_REQUIRED.md` is tracked). Work through
`_private/DATASET_ACTIONS.md` top to bottom. Tick the private notes. This can run
in parallel with P01/P02.

### ☐ P01 — S00 Bootstrap
```
Session S00. Read project/revision/context/CLAUDE.md and follow it; do S00 from SESSIONS.md exactly.
```
**You do next:**
1. `git push`.
2. Create a Kaggle notebook from `project/revision/notebooks/rev_R00.ipynb` (upload the
   file as-is). Attach the data listed in its header (CIFAR-10, phase0 checkpoints).
   GPU T4, **internet ON** (R00 downloads the ImageNet weights). Save & Run All.
3. When finished, publish its `weights/` output as a dataset whose name contains
   `tlcnn-weights` download the output → P04.

### ☐ P02 — S01 Cache builders
**When:** right after P01 (does not wait for R00).
```
Session S01. Read project/revision/context/CLAUDE.md and follow it; do S01 from SESSIONS.md exactly.
```
**You do next:** `git push`; upload `rev_R01a.ipynb` and `rev_R01b.ipynb` as-is; run as
**CPU** notebooks with **internet ON**. Publish each output as a dataset whose name contains
`tlcnn-cache-c10` (R01a) / `tlcnn-cache-ext` (R01b) ; then INGEST each (P05 form).

### ☐ P03 — S02 Training engine + core manifests
**When:** after P01; may start before R00 finishes, but do **not launch** R02/R07 until R00
is validated (P04).
```
Session S02. Read project/revision/context/CLAUDE.md and follow it; do S02 from SESSIONS.md exactly.
```
**You do next:** `git push`; after P04 says the gate passed, run R02a, R02b, R02c (shard 1
and 2), R07a, R07b (attach `tlcnn-weights`, CIFAR-10, `tlcnn-cache-c10`). Use the `_x2`
notebook variants on "GPU T4 x2" if two-GPU sessions cost no extra quota.
Publish each output as `tlcnn-out-R02a` etc.

### ☐ P04 — INGEST R00
```
Session S09 INGEST R00. Output is at <local path to downloaded R00 output>.
```
**You do next:** `git push`. If the gate FAILED → run P-FIX for R00 and stop all GPU work.
If it passed → launch the R02/R07 notebooks (see P03).

---

## Day 2

### ☐ P05 — INGEST (repeat for every finished notebook, any day)
```
Session S09 INGEST <Rxx[_shard]>. Output is at <local path>.
```
Order of priority: R01a, R01b, R02a/b/c (then launch R03), everything else as it lands.
If the ingested output is an input for another notebook, make sure it is published as a
dataset.

### ☐ P06 — S03 Bank engine + budget gate
**When:** after S01 + S02 done and R00 ingested.
```
Session S03. Read project/revision/context/CLAUDE.md and follow it; do S03 from SESSIONS.md exactly. Available GPU-hours remaining: <N>. Two-GPU sessions cost extra quota: <yes/no/unknown>.
```
**You do next:** `git push`; run R03a after R02a is ingested, R03b after R02b, R03c (2
shards) after R02c. Attach the matching R02 output dataset, `tlcnn-weights`, phase0
checkpoints, CIFAR-10, CIFAR-10-C, `tlcnn-cache-c10`, CIFAR-100, SVHN, DTD, ExDark.

### ☐ P07 — S04 Generalisation notebooks
**When:** after S03 done and R01b ingested.
```
Session S04. Read project/revision/context/CLAUDE.md and follow it; do S04 from SESSIONS.md exactly.
```
**You do next:** `git push`; run R04a, R04b, R05a, R05b, R06a, R06b, R06c.

### ☐ P08 — S05 Layer-wise notebooks
**When:** after S03 done (can run in parallel with P07 in a second session window).
```
Session S05. Read project/revision/context/CLAUDE.md and follow it; do S05 from SESSIONS.md exactly.
```
**You do next:** `git push`; run R08a (2 shards), R08b (2 shards) immediately; run R08c once
R02a/b/c are ingested (attach their output datasets).

---

## Day 3

### ☐ P09 — S06 Augmentation notebooks
**When:** after S03 and R01a ingested.
```
Session S06. Read project/revision/context/CLAUDE.md and follow it; do S06 from SESSIONS.md exactly.
```
**You do next:** `git push`; run R09a (4 shards), R09b (3 shards).

### ☐ P10 — S07 Data-efficiency, probes, prevention
**When:** after S04 (needs the pretrain job type).
```
Session S07. Read project/revision/context/CLAUDE.md and follow it; do S07 from SESSIONS.md exactly.
```
**You do next:** `git push`; run R10 (3 shards), R11 (2 shards).

### ☐ P11 — S08 Frequency, shape, representation
**When:** after S03 and R01b ingested.
```
Session S08. Read project/revision/context/CLAUDE.md and follow it; do S08 from SESSIONS.md exactly.
```
**You do next:** `git push`; run R12a (2 shards); run R12b after R02 outputs exist.

### ☐ P12 — Status check (use any time you are unsure what to do next)
```
Session S-STATUS. Read project/revision/context/CLAUDE.md and follow it; do S-STATUS from SESSIONS.md.
```

---

## Day 4–6 — analyses (CPU only; start each as soon as its inputs are ingested)

### ☐ P13 — S10 / A01 core statistics + OOD
```
Session S10. Read project/revision/context/CLAUDE.md and follow it; do S10 from SESSIONS.md exactly.
```

### ☐ P14 — S11 / A02 crossover, codecs, low-light
```
Session S11. Read project/revision/context/CLAUDE.md and follow it; do S11 from SESSIONS.md exactly.
```

### ☐ P15 — S12 / A03 calibration + effective robustness
```
Session S12. Read project/revision/context/CLAUDE.md and follow it; do S12 from SESSIONS.md exactly.
```

### ☐ P16 — S13 / A04 generalisation, augmentation, prevention, data-efficiency
```
Session S13. Read project/revision/context/CLAUDE.md and follow it; do S13 from SESSIONS.md exactly.
```

### ☐ P17 — S14 / A05 layer-wise, frequency, shape, representation
```
Session S14. Read project/revision/context/CLAUDE.md and follow it; do S14 from SESSIONS.md exactly.
```

Note: bank files are large and stay out of git. For analysis sessions the banks must be
available locally under `project/revision/results/raw/<Rxx>/bank/` (INGEST puts them there
from your download). If you analyse on a Kaggle CPU notebook instead, append
`Banks are at <path>.` to the prompt. After each analysis session: `git push` the
"READY TO PUSH" commits.

---

## Day 7

### ☐ P18 — S15 Audit + reproducibility + evidence
```
Session S15. Read project/revision/context/CLAUDE.md and follow it; do S15 from SESSIONS.md exactly.
```
**You do next:** `git push`. If the audit lists missing items, re-run exactly what it lists
(same kernels, previous outputs attached), INGEST, then run P18 again. Done = zero missing.

---

## Repair template (any time)

### P-FIX
```
Session S-FIX <Rxx[_shard]>. Failing job(s): <job ids or "see log">. Log is at <path to run_log.txt>.
```
**You do next:** `git push`; upload the **regenerated** notebook (new embedded sha), re-run the
same kernel with its previous output attached (it resumes), INGEST.

---

### P-PUSH — upload built notebooks with the Kaggle CLI (instead of uploading by hand)
```
Session S-PUSH. Read project/revision/context/CLAUDE.md and follow it; do S-PUSH from SESSIONS.md
exactly. Notebooks: rev_R00.ipynb. Upload and start.
```
Claude uses the CLI helpers only to upload/start those notebooks and does nothing else with the
credentials. Also usable as `S-PUSH status` and `S-PUSH fetch` (download completed outputs, then run INGEST). Build prompts push their own notebooks at the end; INGEST prompts fetch first. **You do next:** attach/verify inputs if it reports any blocked, then INGEST when finished.

---

## Quick reference — which prompt unlocks which notebook

| Prompt | Builds (all self-contained) | Launch when |
|---|---|---|
| P00 S-DS | – (data plan, private) | immediately |
| P01 S00 | R00 | immediately |
| P02 S01 | R01a, R01b (CPU) | immediately |
| P03 S02 | R02a/b/c, R07a/b | after R00 gate passes |
| P06 S03 | R03a/b/c | after matching R02 ingested |
| P07 S04 | R04a/b, R05a/b, R06a/b/c | after R01b ingested |
| P08 S05 | R08a/b (now), R08c (after R02) | |
| P09 S06 | R09a (4), R09b (3) | after R01a ingested |
| P10 S07 | R10 (3), R11 (2) | immediately after build |
| P11 S08 | R12a (2), R12b (after R02) | after R01b ingested |

---

## AWS prompts

### ☐ P00b — S-AWS setup (after P00; billable, replies "go" only after the cost is printed)
Put the AWS profile in `~/.aws` yourself (never paste keys) and fill `_private/aws/config.env`.
```
Session S-AWS. Read project/revision/context/CLAUDE.md (section 7) and follow it; do S-AWS from SESSIONS.md exactly.
Profile and region are in _private/aws/config.env. Print the cost of the smoke test and wait for my "go".
```
**You do next:** answer "go" after reading the cost; check the Billing console (credit scope and expiry); file the vCPU quota
increase for G/VT spot if you want parallel runs; `git push`.

### P-RUN-AWS <Rxx> — run a notebook on AWS
```
Session S-AWS-RUN <Rxx>. Read project/revision/context/CLAUDE.md (section 7) and follow it; do S-AWS-RUN from SESSIONS.md exactly.
Print the instance type, hours and estimated USD first and wait for my "go".
```
**You do next:** `git push`. If the notebook consumed a Kaggle dataset that exists only there, publish/share it as usual (collaborator
rule of the private notes) or let S-DS stage it to S3 first. Then run P05 (INGEST) if the session did not.
