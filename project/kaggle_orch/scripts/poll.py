"""Single-shot status check -- NOT a daemon. Meant to be re-invoked manually or by a
scheduler; Kaggle kernels and this project's own checkpointing are already the
resumable pieces, so poll.py never loops or sleeps internally.
"""
from __future__ import annotations

import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_auth import run_kaggle  # noqa: E402
from run_state import TERMINAL_STATUSES, load_run_state, update_entry  # noqa: E402


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


# Kaggle's `kernels status` prints a short phrase; normalise it to our vocabulary.
# Matched against the lowercased raw string via substring test, so keys must match
# Kaggle's ACTUAL text -- e.g. "KernelWorkerStatus.CANCEL_ACKNOWLEDGED" (confirmed from
# a real 9h-session-timeout cancellation), not a guessed no-underscore variant. A wrong
# guess here doesn't error, it just silently falls through to "unknown", which is how
# this specific bug went unnoticed until a real timeout actually happened.
_STATUS_MAP = {
    "complete": "complete",
    "error": "error",
    "running": "running",
    "queued": "queued",
    "cancel_acknowledged": "cancelled",
    "cancelacknowledged": "cancelled",
    "cancelled": "cancelled",
    "canceled": "cancelled",
}


def check_status(exp_id: str) -> str:
    state = load_run_state()
    entry = state.get(exp_id)
    if entry is None:
        raise KeyError(f"'{exp_id}' has not been pushed yet (no run_state entry).")
    if entry.get("status") == "pulled":
        return "pulled"  # terminal, already collected -- nothing to poll

    account, kernel_id = entry["account"], entry["kernel_id"]
    proc = run_kaggle(account, ["kernels", "status", kernel_id])
    raw = (proc.stdout or proc.stderr or "").strip().lower()
    normalized = "unknown"
    for key, val in _STATUS_MAP.items():
        if key in raw:
            normalized = val
            break
    if normalized == "unknown":
        print(f"[poll] WARNING: '{exp_id}' status did not match any known pattern -- "
              f"raw response: {raw!r}. Treating as 'unknown'; add this pattern to "
              f"_STATUS_MAP if it recurs.")

    update_entry(exp_id, status=normalized, last_polled_at=_now_iso())
    return normalized


def poll_all() -> dict:
    state = load_run_state()
    results = {}
    print(f"{'exp_id':<10}{'account':<10}{'status':<14}{'pushed_at':<28}")
    for exp_id, entry in state.items():
        if entry.get("status") == "pulled":
            results[exp_id] = "pulled"
            print(f"{exp_id:<10}{entry.get('account',''):<10}{'pulled':<14}{entry.get('pushed_at',''):<28}")
            continue
        try:
            status = check_status(exp_id)
        except Exception as e:
            status = f"poll_error: {e}"
        results[exp_id] = status
        print(f"{exp_id:<10}{entry.get('account',''):<10}{status:<14}{entry.get('pushed_at',''):<28}")
    return results


if __name__ == "__main__":
    poll_all()
