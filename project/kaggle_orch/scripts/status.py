"""Phase 0.3/0.4: per-account auth verification + quota/usage dashboard.

Deviation from the original spec worth noting: Kaggle_Orchestration_Setup.md assumed
"kaggle's API doesn't expose remaining GPU-hours directly" and specified tracking OUR
OWN usage by summing wall-clock kernel duration instead. On the CLI version actually
installed here (2.2.4), `kaggle quota` DOES return live remaining GPU/TPU hours -- so
this script reports BOTH: the real quota (authoritative, live) and our own
run_state.json-derived per-notebook attribution (useful for "which notebook used how
much", which the live quota number can't tell you). If quota ever isn't available
(older CLI), it falls back to the self-tracked estimate only, exactly as specified.
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_auth import ACCOUNT_NAMES, get_username, run_kaggle, verify_account  # noqa: E402
from kernel_meta import check_manual_datasets  # noqa: E402

STATE_DIR = Path(__file__).resolve().parent.parent / "state"
RUN_STATE_PATH = STATE_DIR / "run_state.json"
ASSIGNMENTS_PATH = STATE_DIR / "assignments.json"


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r") as f:
        return json.load(f)


def now_utc() -> datetime.datetime:
    """Single source of truth for 'the current time' across kaggle_orch -- always
    timezone-aware UTC. Every timestamp written to run_state.json must go through this
    (via .isoformat()), so fromisoformat() round-trips consistently; mixing naive and
    aware datetimes raises TypeError on comparison."""
    return datetime.datetime.now(datetime.timezone.utc)


def _week_start(now: datetime.datetime | None = None) -> datetime.datetime:
    """Monday 00:00 UTC of the current week, matching the weekly quota reset cadence."""
    now = now or now_utc()
    monday = now - datetime.timedelta(days=now.weekday())
    return monday.replace(hour=0, minute=0, second=0, microsecond=0)


def self_tracked_gpu_hours(account: str, run_state: dict) -> float:
    """Sums wall-clock duration (pushed_at -> pulled_at, or pushed_at -> now if still
    running) for every kernel pushed under `account` since the current week started."""
    cutoff = _week_start()
    total_seconds = 0.0
    for exp_id, entry in run_state.items():
        if entry.get("account") != account:
            continue
        pushed_at = entry.get("pushed_at")
        if not pushed_at:
            continue
        pushed_dt = datetime.datetime.fromisoformat(pushed_at)
        if pushed_dt < cutoff:
            continue
        end_str = entry.get("pulled_at") or entry.get("last_polled_at")
        end_dt = datetime.datetime.fromisoformat(end_str) if end_str else now_utc()
        total_seconds += max(0.0, (end_dt - pushed_dt).total_seconds())
    return total_seconds / 3600.0


def kernels_run_this_week(account: str, run_state: dict) -> int:
    cutoff = _week_start()
    n = 0
    for entry in run_state.values():
        if entry.get("account") != account:
            continue
        pushed_at = entry.get("pushed_at")
        if pushed_at and datetime.datetime.fromisoformat(pushed_at) >= cutoff:
            n += 1
    return n


def live_quota(account: str) -> dict | None:
    proc = run_kaggle(account, ["quota"])
    if proc.returncode != 0:
        return None
    # `kaggle quota` prints a plain-text table; parse the GPU row.
    result = {}
    for line in (proc.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] in ("GPU", "TPU"):
            result[parts[0]] = {"used": parts[1], "remaining": parts[2], "total": parts[3]}
    return result or None


def notebooks_assigned(account: str, assignments: dict) -> list[str]:
    return [exp for exp, a in assignments.get("assignments", {}).items() if a.get("account") == account]


def verify_manual_datasets(account: str, assigned_exps: list[str]) -> list[str]:
    """Returns a list of missing manual-dataset names required by any notebook assigned
    to this account (Kaggle_Orchestration_v2_Dependency_Fix.md sec 1.5). Delegates to
    kernel_meta.check_manual_datasets, which checks ACCESS (works whether the account
    owns the dataset or was added as a collaborator on it), not ownership."""
    missing = set()
    for exp in assigned_exps:
        missing.update(check_manual_datasets(exp, account))
    return sorted(missing)


def print_dashboard():
    run_state = load_json(RUN_STATE_PATH, {})
    assignments = load_json(ASSIGNMENTS_PATH, {"assignments": {}})

    print(f"{'account':<10}{'username':<20}{'auth':<10}{'GPU remaining':<16}{'kernels/wk':<12}{'self-tracked h/wk':<18}")
    for account in ACCOUNT_NAMES:
        try:
            username = get_username(account)
        except Exception as e:
            print(f"{account:<10}{'<missing creds>':<20}{'—':<10}{'—':<16}{'—':<12}{'—':<18}  ({e})")
            continue
        ok, msg = verify_account(account)
        quota = live_quota(account) if ok else None
        gpu_remaining = f"{quota['GPU']['remaining']}" if quota and "GPU" in quota else "n/a (fallback)"
        n_kernels = kernels_run_this_week(account, run_state)
        est_hours = self_tracked_gpu_hours(account, run_state)
        print(f"{account:<10}{username:<20}{'OK' if ok else 'FAIL':<10}{gpu_remaining:<16}{n_kernels:<12}{est_hours:<18.2f}")
        if not ok:
            print(f"    -> {msg}")

        assigned = notebooks_assigned(account, assignments)
        if assigned:
            print(f"    assigned notebooks: {', '.join(assigned)}")
            missing = verify_manual_datasets(account, assigned)
            if missing:
                print(f"    OUTSTANDING MANUAL UPLOADS NEEDED: {', '.join(missing)} "
                      f"(see Kaggle_Orchestration_v2_Dependency_Fix.md sec 2)")
        else:
            print("    assigned notebooks: none yet (assignments.json not written)")


if __name__ == "__main__":
    print_dashboard()
