"""Pushes a notebook to Kaggle as a kernel, enforcing the checkpoint_group dependency
graph from assignments.json (Kaggle_Orchestration_v2_Dependency_Fix.md sec 2.3): a
notebook with a non-null checkpoint_group may only be pushed once the notebook it
depends on has reached "pulled" status on the SAME account.
"""
from __future__ import annotations

import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_auth import get_username, kaggle_env  # noqa: E402
from kernel_meta import MissingManualDatasetError, generate_metadata  # noqa: E402
from run_state import load_assignments, load_run_state, update_entry  # noqa: E402


class DependencyNotSatisfiedError(RuntimeError):
    pass


class AlreadyPushedError(RuntimeError):
    pass


class ConcurrencyLimitError(RuntimeError):
    pass


# Kaggle allows roughly 2 concurrently-running GPU kernels per account (observed
# empirically: pushing a 3rd and 4th kernel to the same account within seconds of the
# first two silently failed -- `kernels push` reported success, but the kernel never
# actually got created, discovered only because `kernels status` 404'd afterward and
# the kernel was absent from `kernels list --mine`). Enforcing this here so a future
# push-next / manual push loop can't repeat that silent failure.
MAX_CONCURRENT_PER_ACCOUNT = 2


def count_active(account: str, run_state: dict) -> int:
    return sum(
        1 for entry in run_state.values()
        if entry.get("account") == account and entry.get("status") in ("queued", "running")
    )


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def check_dependency(exp_id: str, account: str, assignments: dict, run_state: dict) -> None:
    group = assignments[exp_id].get("checkpoint_group")
    if not group:
        return
    prereq_entry = run_state.get(group)
    if prereq_entry is None:
        raise DependencyNotSatisfiedError(
            f"'{exp_id}' needs '{group}''s checkpoint but '{group}' has not been pushed yet."
        )
    if prereq_entry.get("account") != account:
        raise DependencyNotSatisfiedError(
            f"'{exp_id}' needs '{group}''s checkpoint, but '{group}' ran on account "
            f"'{prereq_entry.get('account')}', not '{account}'. Cross-account checkpoint "
            f"dependencies are not supported -- reassign '{exp_id}' to '{prereq_entry.get('account')}' "
            f"in assignments.json instead of forcing this push."
        )
    if prereq_entry.get("status") != "pulled":
        raise DependencyNotSatisfiedError(
            f"'{exp_id}' needs '{group}''s checkpoint, but '{group}' is currently "
            f"'{prereq_entry.get('status')}', not 'pulled'. Run pull-ready once '{group}' "
            f"completes, then try pushing '{exp_id}' again."
        )


DEFAULT_ACCELERATOR = "NvidiaTeslaT4"


def push_notebook(exp_id: str, account: str, force: bool = False,
                   accelerator: str = DEFAULT_ACCELERATOR) -> dict:
    assignments = load_assignments()
    if exp_id not in assignments:
        raise KeyError(f"'{exp_id}' is not in assignments.json.")
    run_state = load_run_state()

    existing = run_state.get(exp_id)
    if existing and existing.get("status") in ("queued", "running", "complete", "pulled") and not force:
        raise AlreadyPushedError(
            f"'{exp_id}' already has status '{existing.get('status')}' on account "
            f"'{existing.get('account')}' (pushed {existing.get('pushed_at')}). "
            f"Pass force=True to re-push and burn additional GPU quota deliberately."
        )

    check_dependency(exp_id, account, assignments, run_state)

    active = count_active(account, run_state)
    if active >= MAX_CONCURRENT_PER_ACCOUNT:
        raise ConcurrencyLimitError(
            f"Account '{account}' already has {active} kernel(s) queued/running "
            f"(limit {MAX_CONCURRENT_PER_ACCOUNT}). Pushing another risks a SILENT "
            f"failure -- kaggle kernels push can report success while the kernel never "
            f"actually gets created. Wait for one to finish (orchestrate.py pull-ready) "
            f"or poll status before pushing '{exp_id}'."
        )

    try:
        run_dir = generate_metadata(exp_id, account, accelerator=accelerator)
    except MissingManualDatasetError:
        raise

    username = get_username(account)
    with kaggle_env(account):
        import subprocess
        # --accelerator is a `kernels push` CLI flag, NOT a kernel-metadata.json field
        # -- an "accelerator" key in the metadata file is silently ignored by the API,
        # which is why an earlier version of this defaulted to P100 despite the
        # metadata saying otherwise. P100's PyTorch build on Kaggle has no compiled
        # Pascal-architecture kernels ("no kernel image is available for execution on
        # the device") -- T4 is the one that actually works.
        proc = subprocess.run(
            [sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(run_dir),
             "--accelerator", accelerator],
            capture_output=True, text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle kernels push failed for '{exp_id}' on '{account}':\n{proc.stderr or proc.stdout}")

    import json
    kernel_id = json.load(open(run_dir / "kernel-metadata.json"))["id"]

    entry = update_entry(
        exp_id,
        account=account,
        kernel_id=kernel_id,
        status="queued",
        pushed_at=_now_iso(),
        pulled_at=None,
        error_seen=False,
    )
    print(f"[push] {exp_id} -> {kernel_id} on account '{account}' (username={username})")
    return entry


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("exp_id")
    p.add_argument("--account", required=True, choices=["you", "friend1", "friend2", "friend3"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    push_notebook(args.exp_id, args.account, force=args.force)
