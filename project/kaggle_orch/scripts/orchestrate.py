"""The single command you actually run day to day:

    python orchestrate.py status        # see what finished
    python orchestrate.py push <exp_id> # push one notebook explicitly
    python orchestrate.py pull-ready    # pull everything complete, auto-chain datasets
    python orchestrate.py push-next     # push whatever's now unblocked, on all 3 accounts
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_auth import ACCOUNT_NAMES  # noqa: E402
from kernel_meta import MissingManualDatasetError  # noqa: E402
from poll import poll_all  # noqa: E402
from pull import pull_outputs  # noqa: E402
from push import (  # noqa: E402
    AlreadyPushedError, ConcurrencyLimitError, DependencyNotSatisfiedError, push_notebook,
)
from run_state import load_assignments, load_run_state  # noqa: E402
from status import print_dashboard  # noqa: E402


def cmd_status():
    print("=== live poll ===")
    poll_all()
    print()
    print("=== account dashboard ===")
    print_dashboard()


def cmd_push(exp_id: str, force: bool = False, accelerator: str = "NvidiaTeslaT4"):
    assignments = load_assignments()
    if exp_id not in assignments:
        print(f"Unknown exp_id '{exp_id}'. Known: {sorted(assignments)}")
        return
    account = assignments[exp_id]["account"]
    try:
        push_notebook(exp_id, account, force=force, accelerator=accelerator)
    except (DependencyNotSatisfiedError, AlreadyPushedError, ConcurrencyLimitError, MissingManualDatasetError) as e:
        print(f"[push] REFUSED for '{exp_id}': {e}")


def cmd_pull_ready():
    print("Polling all active kernels first...")
    statuses = poll_all()
    ready = [exp for exp, s in statuses.items() if s in ("complete", "error")]
    if not ready:
        print("Nothing ready to pull yet.")
        return
    newly_pulled = []
    for exp_id in ready:
        result = pull_outputs(exp_id)
        if result == "pulled":
            newly_pulled.append(exp_id)

    if newly_pulled:
        assignments = load_assignments()
        run_state = load_run_state()
        unblocked = []
        for exp_id, info in assignments.items():
            group = info.get("checkpoint_group")
            if group in newly_pulled and exp_id not in run_state:
                unblocked.append(exp_id)
        if unblocked:
            print(f"Unblocked and ready to push next: {unblocked}")


def cmd_push_next():
    """For each account, push the first not-yet-pushed assigned notebook whose
    checkpoint_group dependency (if any) is already 'pulled' on that same account."""
    assignments = load_assignments()
    run_state = load_run_state()

    for account in ACCOUNT_NAMES:
        account_exps = [exp for exp, info in assignments.items() if info["account"] == account]
        for exp_id in account_exps:
            if exp_id in run_state and run_state[exp_id].get("status") in (
                "queued", "running", "complete", "pulled",
            ):
                continue  # already pushed / in flight / done
            group = assignments[exp_id].get("checkpoint_group")
            if group:
                prereq = run_state.get(group)
                if not prereq or prereq.get("status") != "pulled" or prereq.get("account") != account:
                    continue  # not unblocked yet -- try the next account
            try:
                push_notebook(exp_id, account)
            except (DependencyNotSatisfiedError, AlreadyPushedError, ConcurrencyLimitError, MissingManualDatasetError) as e:
                print(f"[push-next] skipped '{exp_id}' on '{account}': {e}")
            break  # only push ONE per account per invocation


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    push_p = sub.add_parser("push")
    push_p.add_argument("exp_id")
    push_p.add_argument("--force", action="store_true")
    push_p.add_argument("--accelerator", default="NvidiaTeslaT4")
    sub.add_parser("pull-ready")
    sub.add_parser("push-next")
    args = p.parse_args()

    if args.command == "status":
        cmd_status()
    elif args.command == "push":
        cmd_push(args.exp_id, force=args.force, accelerator=args.accelerator)
    elif args.command == "pull-ready":
        cmd_pull_ready()
    elif args.command == "push-next":
        cmd_push_next()
