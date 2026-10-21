# CLAUDE.md — rules for every revision session

You are working on the **experimental revision** of a controlled study:
ImageNet-pretrained vs from-scratch lightweight vision models (MobileNetV3-Small,
ShuffleNetV2 x0.5, MobileViT-XXS) under photometric shift. Paper writing is NOT part of
these sessions. Your job is to build, run-prepare, ingest, verify and analyse experiments
so that every reviewer comment has hard evidence behind it.

## 1. Session protocol (follow exactly)

1. Read, in order: `CLAUDE.md` (this), `MEMORY.md`, `PROGRESS.md`, then the section of
   `SESSIONS.md` for the session ID in the prompt. Read `EXPERIMENTS.md`,
   `CONDITIONS.md`, `ARCHITECTURE.md`, `RESULTS_SCHEMA.md` sections that the session
   section points to. Do not read files you do not need.
2. Before writing code, write a 5–15 line plan into the task list (if available) and
   check `PROGRESS.md` that prerequisites are marked done. If a prerequisite is not done,
   STOP and report which one.
3. Do the work. Run every test/smoke check the session section lists. Never claim a
   check passed without running it.
4. At the end:
   - Update `PROGRESS.md` (status, date, what was produced, blocking issues).
   - Append to `MEMORY.md §E Session log` (date, session ID, decisions, surprises,
     numbers worth remembering). Add new decisions to `MEMORY.md §D` with the next
     `D-###` number. Resolve or add open questions in `§F`.
   - Make the final commit of the session (see §4). **Never push** — see §4.3.
   - If the session built notebooks: push them with the Kaggle CLI (§4.3) and report the status.
   - Print the session's "exit checklist" (from `SESSIONS.md`) with ✅/❌ per line, then
     the "Ready to push" block (§4.4), then the exact human next steps (which notebook
     files to upload/run, which outputs to bring back, which datasets to share).
5. One session = one prompt. If something blocks you, finish everything else, record the
   blocker in `PROGRESS.md` + `MEMORY.md §F`, and stop. Do not improvise scope changes.

## 2. Invariants (never violate)

- **Frozen recipe.** IMG_SIZE=128, BATCH=256, EPOCHS=12, AdamW wd=1e-4, one-cycle
  peak LR 1e-3, warm-up 0.30, AMP on CUDA, best-val checkpoint, val split 5,000 drawn
  with split-seed 42, ImageNet normalisation for BOTH regimes, train aug =
  Resize128 → RandomResizedCrop(128, scale 0.8–1.0) → HFlip → ColorJitter(.4,.4,.4,.1)
  → normalise; eval = Resize146 → CenterCrop128 → normalise. Any deviation must be an
  explicit, named experimental factor (e.g. `epochs=60` in X7) recorded in the job spec.
- **Bit-identity with v1.** `revcore` versions of `seed_everything`, `deterministic_rng`,
  `jpeg`, `low_light`/`low_light_batch`, `motion_blur`, `fft_filter`, transforms, data
  split and `build_model` must reproduce v1 outputs exactly (tested in `tests/`). If you
  change any of them, the v1 results stop being comparable — do not.
- **Corruptions on raw [0,1] tensors before normalisation**, deterministic, keyed RNG.
- **Same pipeline for every condition in a comparison.** If a policy adds augmentation,
  it is added ON TOP of the base recipe (fixes v1 E4/E8 confound, see MEMORY §B).
- **Model selection = best validation accuracy for every run** (fixes v1 AugMix).
- **Test set is never used for selection or tuning.** Per-epoch test logging is allowed
  (X7 trajectories) but must never feed a decision.
- **Seeds:** core = {42,123,2026,0,1,2,3,4,5,6}; extended-condition subset =
  {42,123,2026,0,1}; secondary blocks = {42,123,2026} unless the spec says otherwise.
  Seeds are pre-declared; never add/drop seeds after seeing results (only via the
  pre-declared reduction list in `SCHEDULE.md`).
- **Every result row carries:** `job_id`, `model_id`, `revcore_sha`, `seed`, `n_images`.
  No anonymous numbers.
- **Save logits, not just accuracies.** Every evaluation writes logits to the bank so all
  metrics can be recomputed offline.
- **Fail loudly.** No silent fallbacks (v1 E9 silently fell back from ffmpeg to PIL —
  forbidden). Missing dependency → raise with a clear message.
- **Resumability.** Every job writes `done.json` only after its outputs are complete;
  runners skip jobs whose `done.json` exists in working dir or in any attached input.
  Runners stop launching new jobs after `TIME_BUDGET_H` (default 8.0 h) of wall time.

## 3. Self-sufficient notebooks (hard rule)

Every notebook that ends up on Kaggle must run with **no code coming from outside the
notebook file**:

- **Code is embedded.** `tools/build_notebook.py` writes the complete `revcore` source
  (every module, as one `%%writefile` cell per module), the job manifest (as a cell that
  writes the JSONL), and a cell that records and verifies `revcore_sha` (sha256 over the
  embedded sources) into the notebook itself. Nothing is imported from a code dataset,
  a GitHub clone, a pip package we authored, or a utility script. `sys.path` only points
  at the directory the notebook itself just wrote.
- **No network for code.** `pip install` is allowed only in R01a/R01b and the R01b pieces R01f/R01g (internet-on
  notebooks) and only for third-party libraries listed in their header. All other
  notebooks run with internet off and rely only on the Kaggle image's preinstalled
  libraries; R00 import-checks every library any notebook needs, so a missing library is
  found on Day 1.
- **Data is the only external input.** Datasets, caches, pretrained weights and upstream
  checkpoints are *data*; they are attached as inputs and located by folder-name fragment.
  The first code cell after env capture is a **preflight cell** that resolves every
  required fragment (and the presence of the expected files inside it) and fails within a
  minute with a plain list of what is missing and which notebook/dataset produces it.
- **Verified before hand-off.** `tools/check_selfcontained.py <notebook>` must pass for
  every notebook you build: (a) JSON parses; (b) no cell references `revcore` dataset
  paths, `git clone`, `import` of anything not in stdlib/Kaggle image/the written
  modules; (c) copying the notebook alone into an empty temp directory and executing it
  in `REVCORE_SMOKE=1` mode with the repository off `PYTHONPATH` and the network blocked
  completes the first jobs; (d) embedded sha equals the sha of the repo sources at build
  time. Record the pass in `PROGRESS.md` (column "Self-contained ✔"). A notebook that has
  not passed this check is not "built".
- Regenerating a notebook after a code change updates the embedded sources and sha; old
  notebooks with an older sha must not be run for new jobs.

## 4. Git: commit regularly and formally, never push

### 4.1 When to commit
Commit at **logical milestones**, not at every edit, and not only at the end:
1. After a coherent unit is complete *and its tests pass* (e.g. "port v1 corruptions and
   bit-identity tests", "add bank engine", "add stats battery").
2. After generating a deliverable set (e.g. "generate R02 notebooks", "add job manifests").
3. After a documentation/state update (PROGRESS + MEMORY) at the end of the session.
A typical session produces **3–8 commits**. If you have uncommitted work older than
roughly an hour of work that is already in a passing state, commit it. Never commit code
that fails its own tests, except a commit explicitly titled as a work-in-progress
checkpoint **and** only if the session is about to end for a blocker; mark it
`wip:` and say what fails in the body.

Do not create noise: no commits for whitespace, typo-fixups of your own previous commit
(use `git commit --amend` before moving on, as long as the commit has not been pushed —
you never push, so amend freely within the same session), no "update", "fix", "changes"
messages, no empty commits, no commits of generated artefacts (see §4.5).

### 4.2 Commit message format (Conventional Commits)
```
<type>(<scope>): <imperative summary, ≤ 72 chars, no trailing period>

<body: what changed and why, wrapped at 80 columns. Mention the experiment
block (X#), the notebook (R##) or the defect (B##) it relates to. State how it
was verified (tests run, results).>

Refs: S<session-id>[, X#, R##, B##]
```
- `type` ∈ `feat` (new capability), `fix`, `test`, `refactor`, `docs`, `chore`
  (tooling/ignore files), `data` (small data files such as splits/class lists),
  `analysis` (analysis scripts/tables), `build` (generated notebooks/manifests),
  `wip` (see above).
- `scope` ∈ `core`, `data`, `codecs`, `train`, `bank`, `metrics`, `stats`, `probes`,
  `augment`, `tools`, `jobs`, `notebooks`, `analysis`, `context`, `tests`.
- Examples:
  - `feat(core): port v1 corruptions with bit-identity tests`
  - `feat(bank): add multi-model logit-bank evaluator with resumable conditions`
  - `build(notebooks): generate self-contained R02a-c training notebooks`
  - `analysis(stats): add hierarchical bootstrap and crossover estimator`
  - `docs(context): record S03 budget gate outcome and session log`
- Append, exactly as given by the harness reminder in the conversation (if one is
  present), its attribution trailer lines at the end of the message. Do not invent
  other trailers or sign-offs. Never put the words "claude", "AI-generated" or
  emoji in the summary line.

### 4.3 Never push (git)
- **Do not run `git push`** (or `git push --force`, `gh pr create`, `gh repo …`,
  or anything that publishes code). Pushing to git is the human's job.
- **Kaggle CLI exception (any session).** A session may use the Kaggle CLI through the helper
  scripts in `_private/tools/`, and only for: (1) pushing/starting the runner notebooks that
  session built (or that the prompt names) from `project/revision/notebooks/`; (2) checking the run
  status of notebooks it pushed; (3) downloading the outputs of those notebooks for INGEST; (4) publishing the planned output datasets
  (`tlcnn-weights`, `tlcnn-cache-*`, `tlcnn-out-*`, see DATASETS_REQUIRED.md) from verified, ingested
  outputs, as private datasets, creating a new version when one exists. Credentials are used for these
  purposes only: no sharing/collaborator or access changes (done by the human in the web UI), no
  deleting, no other downloads, no publishing of anything not listed, no other use. A notebook is pushed only after it passed
  `check_selfcontained` and is marked "Self-contained ✔". Push metadata is generated into
  `_private/push/` (git-ignored), never tracked. S-PUSH (SESSIONS.md) is the stand-alone form.
- **Datasets are made from publisher notebooks, never straight from a runner notebook's Output page.** Creating a
  dataset directly from a runner output failed repeatedly (an unpacked archive colliding with an existing folder,
  oversized or file-heavy outputs). `tools/make_publisher.py <id> train|cache|bank|meta` generates a CPU notebook that
  attaches the finished run(s) and copies only the data folders; the human creates the dataset from the publisher's
  Output tab. Several outputs of one dataset are merged by one publisher, so all of them must be readable by the
  account that owns that publisher.
- **Every dataset is verified after it is created.** `tools/make_dataset_check.py <out_dir> <fragment> ...` generates a CPU
  notebook that attaches the dataset(s) and checks their content against the registry and the job manifests (expected
  files, job `done.json`, checkpoints, every bank file's model list and shape, the C-style folders of the ext cache);
  it fails (red run) if anything is missing. A dataset counts as published only when its check run is COMPLETE; record
  that in PROGRESS. Check the datasets before any consumer notebook is pushed.
  **Check only what is new.** Verify a dataset once, when it is created or when a new version of it is created; record
  `checked ✔ <date>` for it in PROGRESS (section "Datasets") and never re-check a dataset that is already marked, unless
  a new version of it was published or a consumer notebook reports a problem with it. Datasets of one account go into
  one check notebook; do not re-run checks for datasets that already passed.
- **Push notebooks one at a time.** One `kernels push` per call, then check that notebook's status before the next
  push (never a loop or batch over several notebooks). A push of a notebook that is already queued or running
  cancels or duplicates that run and a batch of pushes leaves several notebooks queued instead of running;
  re-push only a notebook that is not currently queued or running (status COMPLETE, ERROR or cancelled), unless the
  human asks for it explicitly. Never push while another session is at the limit of parallel GPU sessions.
- Do not configure remotes, do not change branches the human is on without being asked.
  Work on the current branch; if the current branch is `main`/`master`, create and switch
  to `revision/<session-id>-<short-topic>` before the first commit and tell the human.
- Do not rewrite history that existed before the session started (no rebase of earlier
  commits, no `reset --hard` of committed work). Amending your own commits made in this
  session is fine.

### 4.4 "Ready to push" block (print at the end of every session)
```
READY TO PUSH
branch:  <branch>
commits: <N> new commits since <short sha of session start>
  <sha7> <subject>
  ...
checks:  git status clean ✔ | tests passed ✔ | no secrets or Kaggle identifiers in tracked files ✔
push cmd (yours to run): git push origin <branch>
```
Run `git status --porcelain`, `git log --oneline <start>..HEAD` and the hygiene grep in
§5 before printing. If any check fails, say so instead of printing the block as ready.

### 4.5 What never gets committed
`_private/`, Kaggle credentials, `kernel-metadata.json`, `dist/`, bank files (`*.npz`
over 5 MB), checkpoints (`*.pt`), downloaded datasets, notebook outputs/cached figures
that can be regenerated, and any file containing a Kaggle identifier (username, label, owner slug, token). Generated runner notebooks (`project/revision/notebooks/*.ipynb`)
**are** committed (they are source of the experiment) — but only with outputs cleared and
no Kaggle identifiers inside.

## 5. Hygiene

- **Single-voice rule.** No tracked file, commit message (subject or body), notebook or PR
  text may mention Kaggle usernames, labels, tokens/keys, dataset owner slugs, or anything
  that describes or implies more than one account, person or machine sharing the work
  (no per-account assignments, quotas, collaborator/sharing steps, "other accounts").
  Such logistics live only in `_private/` and the git-ignored private notes. In tracked
  text say neutral things: "attach the dataset", "publish the output as a dataset".
  Applies to every future edit and commit, and to anything already tracked.
  Never write `kernel-metadata.json` or dataset metadata into tracked files. Kaggle inputs
  are found by folder-name fragment (`find_input("tlcnn-cache-c10")`). Push metadata is generated at push time
  into `_private/push/` (git-ignored). Before the "Ready to push" block run
  `_private/tools/hygiene.sh` (scans tracked files and the commit messages of the session)
  and fix every hit; the context files must produce none.
- AWS identifiers (account ids, ARNs, keys, instance / volume / security-group / snapshot / AMI-private ids, bucket names, IP
  addresses) are as private as Kaggle account details: `_private/aws/` and the private ledger only (section 7).
- Do not modify anything under `project/notebooks/` or `project/results/` (v1, read-only).
- Do not delete results. Superseded results are moved to `results/raw/_superseded/`.
- Keep notebooks thin: a runner notebook = embedded code + preflight + env capture +
  `revcore.runner.run(manifest)`. All logic lives in `revcore` (testable locally).
- Local smoke tests run on CPU with `REVCORE_SMOKE=1` (tiny synthetic or 256-image
  subsets, 1 epoch, 2 conditions). Every new job type must have a smoke test.
- Prefer numpy/pandas/scipy/statsmodels; no new heavy dependencies without a decision
  entry in MEMORY §D.
- When a number in the v1 manuscript is contradicted by new data, record it in
  `MEMORY.md §C` (claims ledger) — the writing phase depends on it.
- Never print or log credentials. If a session needs the Kaggle CLI, credentials live in
  `_private/creds/` and are used only through the helper scripts in `_private/tools/`.

## 7. Cloud compute (AWS)

AWS EC2 GPU spot instances are an additional compute source next to the Kaggle sessions. The same generated,
self-contained notebooks run on both (ARCHITECTURE section 8).

- **Who may touch AWS.** The AWS CLI is used only in sessions named `S-AWS*` (SESSIONS.md), through the profile and region
  recorded in `_private/aws/config.env`. No other session calls it. Never print, log, commit or ask for credentials.
- **Read-only by default.** `describe` / `get` / `list` calls and `--dry-run` only. A session may create, start, tag, stop or
  delete resources only if its section in SESSIONS.md says so AND the human has given an explicit "go" after you printed the
  estimated cost of that launch (instance type, hours, spot price, USD). No "go" in the prompt = no billable action.
- **Cost rules.** Total spend is capped at 80 % of the credit (the remainder is for EBS, S3, transfer and mistakes). Spot only
  (the On-Demand G/VT quota is 0 unless SESSIONS records otherwise). Every launch appends to `_private/aws/cost_log.csv`; PROGRESS
  section 4 carries the remaining-credit line (numbers only). Stop and ask before any launch that would take the projected
  spend above the cap.
- **Tags and teardown.** Every resource is tagged `Project=tlcnn-revision`. Instances use
  `instance-initiated-shutdown-behavior=terminate`, a hard max-runtime guard and the watchdog of ARCHITECTURE section 8. Nothing
  is left running: each AWS session ends with `tools/aws/teardown.sh --check` (finds everything by tag) and reports the result
  in its final message; S15 repeats the check (zero tagged resources outside the project bucket).
- **Data and credentials.** No Kaggle credentials on an instance. Inputs reach the instance through S3 and its instance profile,
  which is limited to the project bucket.
- **Hygiene.** The grep of section 5 also covers 12-digit account ids, `arn:aws`, `AKIA`, `ASIA`, `i-0`, `vol-0`, `sg-0`,
  `snap-0`, `ami-0`, bucket names and IPv4 addresses. AWS facts live in `_private/aws/FACTS.md` and the private run ledger only.

## 6. Definition of done for the whole pack

Every row of `REVIEWER_MAP.md` has status ✅ with a path to an evidence file under
`results/evidence/`, every notebook in `PROGRESS.md` is `ingested+validated`, every built
notebook has "Self-contained ✔", and S15's audit prints zero missing items.
