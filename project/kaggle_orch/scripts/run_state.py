"""Shared run_state.json read/write helpers. All of push/poll/pull/orchestrate go
through here so state always lives on disk, never only in memory (cross-cutting
requirement: a new Claude Code session must be able to run `orchestrate.py status`
and pick up exactly where things stood)."""
from __future__ import annotations

import json
import os
from pathlib import Path

STATE_DIR = Path(__file__).resolve().parent.parent / "state"
RUN_STATE_PATH = STATE_DIR / "run_state.json"
ASSIGNMENTS_PATH = STATE_DIR / "assignments.json"
PULL_LOG_PATH = STATE_DIR / "pull_log.txt"

TERMINAL_STATUSES = {"complete", "error", "cancelled"}


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: Path, data) -> None:
    os.makedirs(path.parent, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, str(path))


def load_run_state() -> dict:
    return load_json(RUN_STATE_PATH, {})


def save_run_state(state: dict) -> None:
    save_json(RUN_STATE_PATH, state)


def load_assignments() -> dict:
    assignments = load_json(ASSIGNMENTS_PATH, None)
    if assignments is None:
        raise FileNotFoundError(
            f"{ASSIGNMENTS_PATH} does not exist -- run Block 4 (account assignment) first."
        )
    return assignments["assignments"]


def update_entry(exp_id: str, **fields) -> dict:
    state = load_run_state()
    entry = state.get(exp_id, {})
    entry.update(fields)
    state[exp_id] = entry
    save_run_state(state)
    return entry


def append_pull_log(line: str) -> None:
    os.makedirs(PULL_LOG_PATH.parent, exist_ok=True)
    with open(PULL_LOG_PATH, "a") as f:
        f.write(line.rstrip("\n") + "\n")
