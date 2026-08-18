"""Experiment registry + results manifest. `manifest.json` records which
(exp, arch, regime, seed) tuples are COMPLETE so a re-run skips finished work."""
from __future__ import annotations

import json
import os
import threading
from typing import Callable

_EXPERIMENT_REGISTRY: dict[str, Callable] = {}
_manifest_lock = threading.Lock()


def register_experiment(exp_id: str):
    def deco(fn: Callable):
        _EXPERIMENT_REGISTRY[exp_id] = fn
        return fn
    return deco


def get_experiment(exp_id: str) -> Callable:
    if exp_id not in _EXPERIMENT_REGISTRY:
        raise KeyError(
            f"Unknown experiment '{exp_id}'. Registered: {sorted(_EXPERIMENT_REGISTRY)}"
        )
    return _EXPERIMENT_REGISTRY[exp_id]


def _manifest_path(results_dir: str) -> str:
    return os.path.join(results_dir, "manifest.json")


def load_manifest(results_dir: str) -> dict:
    path = _manifest_path(results_dir)
    if not os.path.exists(path):
        return {"completed": []}
    with open(path, "r") as f:
        return json.load(f)


def is_complete(results_dir: str, exp: str, arch: str, regime: str, seed: int) -> bool:
    manifest = load_manifest(results_dir)
    key = f"{exp}_{arch}_{regime}_{seed}"
    return key in manifest.get("completed", [])


def mark_complete(results_dir: str, exp: str, arch: str, regime: str, seed: int) -> None:
    os.makedirs(results_dir, exist_ok=True)
    key = f"{exp}_{arch}_{regime}_{seed}"
    with _manifest_lock:
        manifest = load_manifest(results_dir)
        completed = set(manifest.get("completed", []))
        completed.add(key)
        manifest["completed"] = sorted(completed)
        tmp_path = _manifest_path(results_dir) + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp_path, _manifest_path(results_dir))
