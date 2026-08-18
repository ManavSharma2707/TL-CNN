# kaggle_orch — day-to-day operating loop

Everything here exists so the ~56 GPU-hour, nine-experiment workload can run across
three Kaggle accounts while your laptop is closed for long stretches. Kaggle does the
actual computing on its own servers regardless of your connectivity; your laptop's only
job is to occasionally show up, collect whatever's finished, and queue up whatever's
next.

## The whole operating model, in four commands

```bash
# before closing your laptop
python kaggle_orch/scripts/orchestrate.py push-next

# whenever you reopen it -- an hour, a day, whenever
python kaggle_orch/scripts/orchestrate.py status
python kaggle_orch/scripts/orchestrate.py pull-ready
python kaggle_orch/scripts/orchestrate.py push-next
```

`status` polls every in-flight kernel and prints the account/quota dashboard.
`pull-ready` downloads outputs for anything that finished (or errored), merges result
CSVs into the project's top-level `results/`, and auto-publishes phase0's and e5's
checkpoints as private Kaggle Datasets so same-account downstream notebooks (e2, e6,
e7) can attach them. `push-next` looks at `state/assignments.json` and
`state/run_state.json`, and pushes the next unblocked notebook per account -- it
refuses (loudly, not silently) to push anything whose checkpoint dependency hasn't
been pulled yet on the same account.

Nothing is lost by staying offline. Re-running `status`/`pull-ready`/`push-next` is
always safe -- they're idempotent against whatever's already in `state/run_state.json`.

## What's actually in this directory

```
kaggle_orch/
  accounts/{you,friend1,friend2}/kaggle.json   # credentials -- gitignored, never commit
  kernel_meta/{exp_id}/                        # generated kernel-metadata.json + notebook copy + pulled output, per exp
  state/
    assignments.json     # which notebook -> which account, + checkpoint_group deps
    run_state.json        # push time, kernel id, current status, per exp_id
    pull_log.txt           # timestamped log of every successful/errored pull
  scripts/
    kaggle_auth.py    # per-account credential switching (see note below)
    kernel_meta.py    # dataset_sources + CHECKPOINT_DEPS + manual-dataset access checks
    push.py           # push_notebook() -- enforces checkpoint_group dependency
    poll.py            # check_status() / poll_all() -- single-shot, never a daemon
    pull.py             # pull_outputs() -- merges CSVs, publishes checkpoint datasets
    status.py           # account/quota dashboard + manual-dataset scan
    orchestrate.py       # the CLI you actually run (see above)
    run_state.py         # shared JSON read/write helpers
```

## The dependency graph this enforces

```
phase0 --checkpoint--> e2
phase0 --checkpoint--> e6
e5     --checkpoint--> e7   (10-seed ensemble, made free by reuse)

e1, e3, e4, e5, e8, e9  ->  no checkpoint dependency, independently pushable any time
```

Encoded in `state/assignments.json`'s `checkpoint_group` field per notebook (`null`, or
the `exp_id` it depends on). `push.py` refuses a push if the dependency isn't satisfied
on the SAME account -- checkpoints don't cross accounts automatically (a dataset
published under account A is not visible to account B unless made public or shared as
a collaborator).

## Current account assignment (approved)

| Account | Notebooks (in order) | Est. GPU-h |
|---|---|---|
| you (`manavsharma2707`) | phase0 → e2 → e6 → e4 | 18h |
| friend1 (`manav0607`) | e5 → e7 | 20h |
| friend2 (`human2706`) | e1, e3, e8, e9 | 18h |

Manual datasets (Tiny-ImageNet-C, SVHN, DTD) are centrally owned by `manavsharma2707`
with `friend1`/`friend2` added as Kaggle collaborators -- all three accounts can attach
them regardless of which account runs the notebook that needs them.

## Credential mechanism note

The `kaggle` CLI installed for this project is v2.2.4, which authenticates via a
`KAGGLE_API_TOKEN` bearer token, not the legacy `kaggle.json` + `KAGGLE_CONFIG_DIR`
mechanism the original credentials guide assumed. `kaggle_auth.kaggle_env()` sets BOTH
simultaneously so this works regardless of which CLI version ends up running these
scripts. Never print or log a `key` value -- usernames are fine to log, keys are not.

## If a kernel errors out

`pull-ready` will still pull it (status `error`), print the last 50 lines of its log
directly in your terminal, and mark it `error_seen: true` in `run_state.json` -- it
does NOT auto-retry. Fix the underlying issue, then `orchestrate.py push <exp_id>
--force` to re-push deliberately.

## Optional: GitHub Actions auto-poller

Not built yet. Per the original plan: run this manual loop for the first week; only add
a scheduled poller if checking in once or twice a day turns out to be genuinely
annoying, and by then you'll have real GPU-hour numbers to set its safety cap
correctly instead of guessing.
