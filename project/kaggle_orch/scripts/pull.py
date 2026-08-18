"""Pulls completed kernel outputs, merges result CSVs into the project's top-level
results/ directory (never clobbers), publishes checkpoint datasets for phase0/e5 so
downstream same-account notebooks can attach them, and surfaces error logs directly
rather than requiring a trip to the Kaggle website.
"""
from __future__ import annotations

import csv
import datetime
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_auth import get_username, run_kaggle  # noqa: E402
from kernel_meta import KAGGLE_ORCH_DIR, PROJECT_ROOT  # noqa: E402
from run_state import append_pull_log, load_run_state, update_entry  # noqa: E402

# Real uploads/downloads (checkpoint datasets can be 100s of MB) must not hang forever
# on a stalled connection -- fail cleanly after this many seconds instead. Discovered
# the hard way: an earlier version had no timeout and a stuck call blocked for 8+ min
# with no way to tell "slow" from "hung".
KAGGLE_IO_TIMEOUT_S = 600

PROJECT_RESULTS_DIR = PROJECT_ROOT / "results"

# phase0 and e5 publish for a DOWNSTREAM notebook (e2/e6, e7 respectively). e1 also
# publishes now, but for a different reason: SELF-resumption across sessions -- e1
# routinely exceeds one Kaggle session, and kernel_meta.py's dataset_sources_for()
# conditionally re-attaches "{username}/e1-checkpoints" on the next push if it exists.
# e5 already gets published for e7's sake, which doubles as its own self-resume
# dataset for free -- no separate entry needed there.
PUBLISHES_CHECKPOINT_DATASET = {
    "phase0": "phase0-checkpoints",
    "e5": "e5-checkpoints",
    "e1": "e1-checkpoints",
    "e6": "e6-checkpoints",
    # e10 doesn't train anything new, but its output/ckpt dir still contains the
    # phase0 checkpoints it imported (Kaggle includes CHECKPOINT_DIR in kernel
    # output) -- those get bundled into e10-checkpoints too, redundant with
    # phase0-checkpoints but harmless. The real point of self-resuming here is e10's
    # own multi-hour, multi-block CPU run exceeding one session, same as e1/e5.
    "e10": "e10-checkpoints",
}


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Skips '#' comment header lines (written by experiments/_common.py::write_csv).
    Returns (fieldnames, rows)."""
    with open(path, "r", newline="") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    if not lines:
        return [], []
    reader = csv.DictReader(lines)
    return reader.fieldnames or [], list(reader)


def _merge_csv_into_project(pulled_csv: Path) -> None:
    """Concatenates `pulled_csv`'s rows into results/<same filename> at the project
    root, de-duplicating on full-row equality (schemas vary per experiment file, so a
    single natural key can't be assumed generically -- full-row dedup still prevents
    re-pulling the same run from duplicating data, which is the actual risk here).

    Fieldnames are the UNION of old and new (existing columns first, then any new ones
    appended), never just "whichever file happened to be read first" -- a notebook
    revision that adds/renames a column (e.g. phase0's gate CSV going from `measured`
    to `measured_mean`+`measured_std`+`n_seeds`) previously caused the new columns to
    be silently dropped via DictWriter's extrasaction='ignore', discarding real
    measurement data with no error. Caught by inspecting a real merged file and
    finding blank values where numbers should have been."""
    dst = PROJECT_RESULTS_DIR / pulled_csv.name
    new_fields, new_rows = _read_csv_rows(pulled_csv)
    if not new_rows:
        return

    if dst.exists():
        existing_fields, existing_rows = _read_csv_rows(dst)
        fieldnames = list(existing_fields)
        for f in new_fields:
            if f not in fieldnames:
                fieldnames.append(f)
    else:
        existing_rows = []
        fieldnames = new_fields

    seen = {tuple(sorted(r.items())) for r in existing_rows}
    merged = list(existing_rows)
    for row in new_rows:
        key = tuple(sorted(row.items()))
        if key not in seen:
            merged.append(row)
            seen.add(key)

    PROJECT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = str(dst) + ".tmp"
    with open(tmp, "w", newline="") as f:
        f.write(f"# merged_by=kaggle_orch/pull.py at {_now_iso()}\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="", extrasaction="ignore")
        writer.writeheader()
        for row in merged:
            writer.writerow(row)
    import os
    os.replace(tmp, str(dst))
    print(f"[pull] merged {pulled_csv.name}: {len(new_rows)} pulled rows, "
          f"{len(merged)} total after dedup (was {len(existing_rows)})")


def publish_as_dataset(account: str, local_ckpt_dir: Path, dataset_slug: str, version_notes: str) -> None:
    """Publishes/updates a PRIVATE dataset under `account` from the checkpoint files in
    `local_ckpt_dir`. First publish uses `datasets create`; subsequent publishes use
    `datasets version`.

    `local_ckpt_dir` is resolved to an ABSOLUTE path before being handed to the
    `kaggle` CLI -- a relative path here triggers a real bug in the CLI's own upload
    temp-file handling on Windows (it concatenates the relative path's `/` separators
    directly into a temp filename instead of joining paths properly, producing
    something like `...\\.kaggle/uploads\\kaggle_orch/kernel_meta/...` and failing
    with "No such file or directory" partway through the upload)."""
    local_ckpt_dir = local_ckpt_dir.resolve()
    username = get_username(account)
    full_slug = f"{username}/{dataset_slug}"

    status_proc = run_kaggle(account, ["datasets", "status", full_slug], timeout=60)
    exists = status_proc.returncode == 0

    metadata = {"title": dataset_slug, "id": full_slug, "licenses": [{"name": "unknown"}]}
    with open(local_ckpt_dir / "dataset-metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    verb = "version" if exists else "create"
    extra = ["-m", version_notes] if exists else []
    proc = run_kaggle(
        account,
        ["datasets", verb, "-p", str(local_ckpt_dir), *extra, "--dir-mode", "zip"],
        timeout=KAGGLE_IO_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to publish dataset '{full_slug}': {proc.stderr or proc.stdout}")
    print(f"[publish] {full_slug} <- {local_ckpt_dir} ({'versioned' if exists else 'created'})")


def pull_outputs(exp_id: str) -> str:
    """Returns the new status ('pulled', 'partial-pulled', or 'error-logged'). Raises
    if `exp_id` isn't complete, cancelled, or errored yet.

    'cancelled' is treated as a PARTIAL success, not a failure -- this is Kaggle's
    session-timeout outcome (e1/e5 routinely exceed one 9h session by design; see
    Context/PROGRESS.md budget notes), and whatever checkpoints/results the run
    produced before being cut off are real, useful progress worth keeping and
    publishing for the next push to resume from -- NOT logged as an error and NOT
    marked 'pulled' (which would block a resuming re-push via push.py's
    AlreadyPushedError check)."""
    state = load_run_state()
    entry = state.get(exp_id)
    if entry is None:
        raise KeyError(f"'{exp_id}' has not been pushed yet.")
    status = entry.get("status")
    if status not in ("complete", "error", "cancelled"):
        raise RuntimeError(f"'{exp_id}' is '{status}', not yet complete/cancelled/errored -- nothing to pull.")

    account, kernel_id = entry["account"], entry["kernel_id"]
    output_dir = (KAGGLE_ORCH_DIR / "kernel_meta" / exp_id / "output").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dl_proc = run_kaggle(account, ["kernels", "output", kernel_id, "-p", str(output_dir)],
                          timeout=KAGGLE_IO_TIMEOUT_S)
    if dl_proc.returncode != 0 and not any(output_dir.rglob("*")):
        raise RuntimeError(
            f"'kaggle kernels output' failed for '{exp_id}' and no files were downloaded: "
            f"{dl_proc.stderr or dl_proc.stdout}"
        )

    if status == "error":
        log_files = list(output_dir.glob("*.log"))
        if log_files:
            lines = log_files[0].read_text(errors="replace").splitlines()
            print(f"[pull] '{exp_id}' ERRORED. Last 50 log lines ({log_files[0].name}):")
            print("\n".join(lines[-50:]))
        else:
            print(f"[pull] '{exp_id}' ERRORED and no log file was found in the pulled output.")
        update_entry(exp_id, error_seen=True, last_polled_at=_now_iso())
        append_pull_log(f"{_now_iso()} {exp_id} ERROR (not retried automatically, see log above)")
        return "error-logged"

    if status == "cancelled":
        print(f"[pull] '{exp_id}' was CANCELLED (likely a Kaggle session timeout, not a code error) -- "
              f"pulling whatever partial progress exists and publishing it so the next push resumes "
              f"instead of restarting from zero.")

    for csv_path in output_dir.rglob("*.csv"):
        _merge_csv_into_project(csv_path)

    if exp_id in PUBLISHES_CHECKPOINT_DATASET:
        ckpt_files = list(output_dir.rglob("*.pt"))
        if ckpt_files:
            staging = KAGGLE_ORCH_DIR / "kernel_meta" / exp_id / "ckpt_staging"
            staging.mkdir(parents=True, exist_ok=True)
            for f in ckpt_files:
                shutil.copyfile(f, staging / f.name)
            publish_as_dataset(account, staging, PUBLISHES_CHECKPOINT_DATASET[exp_id],
                                version_notes=f"{exp_id} pulled {_now_iso()}")
        else:
            print(f"[pull] WARNING: '{exp_id}' completed but no .pt checkpoint files were found "
                  f"in its output -- downstream notebooks depending on it will fail to attach a dataset.")

    update_entry(exp_id, status="pulled", pulled_at=_now_iso())
    append_pull_log(f"{_now_iso()} {exp_id} pulled successfully from account '{account}'")
    print(f"[pull] '{exp_id}' pulled and merged.")
    return "pulled"


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("exp_id")
    args = p.parse_args()
    pull_outputs(args.exp_id)
