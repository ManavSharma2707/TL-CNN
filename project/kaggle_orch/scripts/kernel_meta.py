"""Generates kernel-metadata.json per (notebook, account), never mutating the
canonical notebook in notebooks/ -- writes into a per-run copy under
kaggle_orch/kernel_meta/{exp_id}/.

Encodes the REAL dependency graph (Kaggle_Orchestration_v2_Dependency_Fix.md), not a
straight chain: only e2/e6 (need phase0's checkpoint) and e7 (needs e5's checkpoint)
have a hard same-account requirement. Everything else is independently assignable.

Dataset slugs are the exact ones verified in Kaggle_Orchestration_v2_Dependency_Fix.md
sec 2 -- do not substitute placeholders for anything marked "manual".
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_auth import get_username, run_kaggle  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
KAGGLE_ORCH_DIR = SCRIPTS_DIR.parent
PROJECT_ROOT = KAGGLE_ORCH_DIR.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
KERNEL_META_DIR = KAGGLE_ORCH_DIR / "kernel_meta"

EXP_IDS = ["phase0"] + [f"e{n}" for n in range(1, 11)]

NOTEBOOK_FILENAME = {
    "phase0": "kaggle_phase0_audit.ipynb",
    **{f"e{n}": f"kaggle_e{n}.ipynb" for n in range(1, 11)},
}

KERNEL_SLUG = {
    "phase0": "tlcnn-phase0-audit",
    **{f"e{n}": f"tlcnn-e{n}" for n in range(1, 11)},
}

# Hard checkpoint dependencies -- only these notebooks need same-account placement.
# Anything not listed here (e1, e3, e4, e5, e8, e9, phase0) is independently assignable.
# e10 needs phase0's checkpoint the same way e2/e6 do (reuses the already-trained
# scratch/pretrained checkpoints rather than retraining -- see notebook_blocks6.py).
CHECKPOINT_DEPS = {
    "e2": {"needs": "phase0", "dataset_name": "phase0-checkpoints"},
    "e6": {"needs": "phase0", "dataset_name": "phase0-checkpoints"},
    "e7": {"needs": "e5", "dataset_name": "e5-checkpoints"},
    "e10": {"needs": "phase0", "dataset_name": "phase0-checkpoints"},
}

# publish_as_dataset() (pull.py) is only ever called for these -- nothing downstream
# needs e1/e3/e4/e8/e9's outputs as a dataset_source (v2 sec 1.4). e6 was added after a
# manual recovery: it originally had no self-resume dataset at all (unlike e1/e5), which
# meant a cancelled run lost everything since results were only written once at the end.
PUBLISHES_CHECKPOINT_DATASET = {"phase0": "phase0-checkpoints", "e5": "e5-checkpoints", "e6": "e6-checkpoints"}

CIFAR10_SET = ["ibrahimalobaid/the-cifar-10-dataset", "harshadakhatu/cifar-10-c"]
CIFAR100_SLUG = "fedesoriano/cifar100"
TINY_IMAGENET_SLUG = "akash2sharma/tiny-imagenet"
EXDARK_SLUG = "washingtongold/exdark-dataset"

# Manual datasets are uploaded ONCE, centrally, under this account, and the other two
# accounts were added as Kaggle collaborators -- confirmed working via `kaggle datasets
# files <slug>` under each of the three accounts' own credentials. This means every
# notebook references the SAME fully-qualified slug regardless of which of the three
# accounts actually runs it -- no per-account namespacing needed (that was the original
# assumption when each account was going to upload its own copy; superseded once the
# owner+collaborator model was chosen instead).
MANUAL_DATASET_OWNER = "manavsharma2707"

# name -> (actual slug as uploaded, which exp_ids require it). Slugs are the REAL ones
# the owner used, not the names originally suggested -- verified via `kaggle datasets
# files` against real content (Tiny-ImageNet-C/<corruption>/<severity>/<wnid>/*.JPEG,
# {train,test}_32x32.mat, dtd/images/<class>/*.jpg respectively).
MANUAL_DATASETS = {
    "tiny_imagenet_c": {"slug": "tiny-image", "needed_by": ["e1", "e8"]},
    "svhn": {"slug": "svhn-dataset", "needed_by": ["e5"]},
    "dtd": {"slug": "dtd-dataset", "needed_by": ["e5"]},
}


class MissingManualDatasetError(RuntimeError):
    pass


# e1 and e5 are long enough to routinely exceed one Kaggle session -- unlike e2/e6/e7
# (which depend on ANOTHER notebook's finished checkpoint, gated by push.py's
# checkpoint_group check), these depend on their OWN prior run. There's no
# "prerequisite pulled" signal to gate on, so dataset_sources_for() checks existence
# directly: attach the self-checkpoint dataset if a prior push already published one,
# omit it on the very first push (nothing to resume yet, and referencing a
# non-existent dataset would fail the push outright).
#
# e6 was added here after a manual recovery on 2026-08-12: its original design had NO
# resumability at all (see E6_MAIN in notebook_blocks4.py) and a cancelled run lost
# everything, since results were only ever written once, after all 36 combos finished.
# The cancelled "you"-account run's checkpoints (all 36 combos, fully trained) were
# recovered from the kernel's output and manually bundled -- together with the phase0
# base checkpoint it also needs -- into a single "e6-checkpoints" dataset published
# under whichever account resumes it, so e6 no longer has a hard same-account
# dependency on wherever phase0 happened to run (see dataset_sources_for()'s e6 branch).
SELF_RESUME_DATASETS = {"e1": "e1-checkpoints", "e5": "e5-checkpoints", "e6": "e6-checkpoints",
                         "e10": "e10-checkpoints"}


def dataset_sources_for(exp_id: str, account: str) -> list[str]:
    """Exact slugs per Kaggle_Orchestration_v2_Dependency_Fix.md sec 1.2, updated for
    the owner+collaborator manual-dataset model actually used (see MANUAL_DATASET_OWNER
    above) instead of the originally-planned per-account namespacing."""
    username = get_username(account)
    tiny_c = f"{MANUAL_DATASET_OWNER}/{MANUAL_DATASETS['tiny_imagenet_c']['slug']}"
    svhn = f"{MANUAL_DATASET_OWNER}/{MANUAL_DATASETS['svhn']['slug']}"
    dtd = f"{MANUAL_DATASET_OWNER}/{MANUAL_DATASETS['dtd']['slug']}"

    if exp_id == "phase0":
        sources = CIFAR10_SET + [CIFAR100_SLUG]
    elif exp_id == "e1":
        sources = CIFAR10_SET + [TINY_IMAGENET_SLUG, tiny_c]
    elif exp_id == "e2":
        sources = CIFAR10_SET + [f"{username}/phase0-checkpoints"]
    elif exp_id == "e3":
        sources = CIFAR10_SET  # optional painting corpus not attached -> documented fallback
    elif exp_id == "e4":
        sources = CIFAR10_SET
    elif exp_id == "e5":
        sources = CIFAR10_SET + [CIFAR100_SLUG, svhn, dtd]
    elif exp_id == "e6":
        # Soft-attach, not hard-required: e6 originally needed phase0's checkpoint
        # unconditionally (same-account only), but after the 2026-08-12 manual recovery
        # its own self-resume dataset (see SELF_RESUME_DATASETS) already bundles a copy
        # of the phase0 base checkpoint it needs, so it no longer has to run on
        # whichever account phase0 happened to run on. Still attach phase0-checkpoints
        # when it's actually available (e.g. still on "you") since that's harmless and
        # slightly more direct than going through the bundled copy.
        phase0_ckpt = f"{username}/phase0-checkpoints"
        sources = CIFAR10_SET + ([phase0_ckpt] if _has_dataset_access(account, phase0_ckpt) else [])
    elif exp_id == "e7":
        sources = CIFAR10_SET + [f"{username}/e5-checkpoints"]
    elif exp_id == "e8":
        sources = [TINY_IMAGENET_SLUG] + CIFAR10_SET + [tiny_c]
    elif exp_id == "e9":
        sources = [EXDARK_SLUG] + CIFAR10_SET
    elif exp_id == "e10":
        sources = CIFAR10_SET + [f"{username}/phase0-checkpoints"]
    else:
        raise KeyError(f"Unknown exp_id '{exp_id}'")

    if exp_id in SELF_RESUME_DATASETS:
        self_slug = f"{username}/{SELF_RESUME_DATASETS[exp_id]}"
        if _has_dataset_access(account, self_slug):
            sources = sources + [self_slug]
            print(f"[kernel_meta] '{exp_id}' will resume from prior partial progress: {self_slug}")
        else:
            print(f"[kernel_meta] '{exp_id}': no prior '{self_slug}' found -- first run, starting fresh.")

    return sources


_dataset_access_cache: dict[tuple[str, str], bool] = {}


def _has_dataset_access(account: str, full_slug: str) -> bool:
    """`kaggle datasets status <slug>` is a lightweight existence+access check (~5s) --
    much faster than `datasets files`, which pages through every individual file and
    took multiple minutes on Tiny-ImageNet-C's tens of thousands of small JPEGs.
    Process-local cached since the same (account, slug) pair gets re-checked across
    every exp_id x account combination in a single run."""
    key = (account, full_slug)
    if key not in _dataset_access_cache:
        proc = run_kaggle(account, ["datasets", "status", full_slug])
        _dataset_access_cache[key] = (proc.returncode == 0 and "ready" in (proc.stdout or "").lower())
    return _dataset_access_cache[key]


def check_manual_datasets(exp_id: str, account: str) -> list[str]:
    """Returns names of manual datasets `exp_id` needs that `account` cannot actually
    access. Checks ACCESS, not ownership (`datasets list --mine` only shows datasets
    the account itself owns -- it would incorrectly report a collaborator-shared
    dataset as missing). Empty list means clear to proceed."""
    required = [(name, info["slug"]) for name, info in MANUAL_DATASETS.items()
                if exp_id in info["needed_by"]]
    return [name for name, slug in required
            if not _has_dataset_access(account, f"{MANUAL_DATASET_OWNER}/{slug}")]


# Every notebook in notebooks/ is now built by kaggle_orch/scripts/build_notebooks.py
# to be FULLY SELF-CONTAINED -- all logic inlined directly into cells, no
# `subprocess.run([..., "pytest", "tests/..."])`, no `python experiments/run.py`, no
# `from src.x import y`. Kaggle kernels only see files that were in the PUSH directory
# (plus attached datasets under /kaggle/input, which are separate and read-only); an
# earlier version of this project pushed the notebook alone while the notebook still
# shelled out to local .py files, which failed immediately with "file or directory not
# found" -- caught by the phase0 end-to-end test. The fix was making the notebooks
# self-contained (build_notebooks.py), not bundling the package alongside them -- so
# generate_metadata() below pushes ONLY the notebook file, deliberately.


def generate_metadata(exp_id: str, account: str, accelerator: str = "NvidiaTeslaT4",
                       internet: bool = True, private: bool = True) -> Path:
    """Writes kernel-metadata.json + a COPY of the notebook (self-contained, built by
    build_notebooks.py -- no other files needed) into kaggle_orch/kernel_meta/{exp_id}/.
    Refuses (raises MissingManualDatasetError) rather than generating metadata that
    references a dataset that doesn't exist yet -- per MASTER_PLAN.md sec 6, a
    notebook pushed against a missing mount fails at runtime, which wastes GPU quota
    discovering something checkable in advance."""
    missing = check_manual_datasets(exp_id, account)
    if missing:
        raise MissingManualDatasetError(
            f"'{exp_id}' needs manual dataset upload(s) {missing} on account '{account}' "
            f"before its kernel-metadata can be generated. Upload steps: MASTER_PLAN.md "
            f"sec 3b. Not generating a kernel-metadata.json that references a dataset "
            f"that doesn't exist -- that would fail at runtime, not at push time."
        )

    username = get_username(account)
    notebook_filename = NOTEBOOK_FILENAME[exp_id]
    src_notebook = NOTEBOOKS_DIR / notebook_filename
    if not src_notebook.exists():
        raise FileNotFoundError(f"Canonical notebook not found: {src_notebook}")

    run_dir = KERNEL_META_DIR / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_notebook, run_dir / notebook_filename)  # never mutate the canonical notebook

    # accelerator="none" means this push is CPU-only (e.g. GPU quota exhausted) --
    # enable_gpu must reflect that or Kaggle may still try to allocate a GPU session
    # regardless of the `--accelerator` CLI flag passed to `kernels push` (push.py).
    metadata = {
        "id": f"{username}/{KERNEL_SLUG[exp_id]}",
        "title": KERNEL_SLUG[exp_id],
        "code_file": notebook_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": private,
        "enable_gpu": accelerator.lower() != "none",
        "enable_tpu": False,
        "enable_internet": internet,
        "accelerator": accelerator,
        "dataset_sources": dataset_sources_for(exp_id, account),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(run_dir / "kernel-metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    return run_dir


def scan_all_accounts_for_manual_datasets(account_names: list[str]) -> dict:
    """Diagnostic report (not gating): for every account, which manual datasets it can
    actually ACCESS (owned or collaborator-shared) vs. still missing. Since all three
    manual datasets are now centrally owned by MANUAL_DATASET_OWNER with the other two
    accounts added as collaborators, this now checks access, not per-account ownership
    -- with the owner+collaborator model, account assignment for e1/e5/e8 no longer
    needs to worry about which account did the manual upload (that constraint from
    Kaggle_Orchestration_v2_Dependency_Fix.md sec 3 is now moot)."""
    report = {}
    for account in account_names:
        username = get_username(account)
        has, missing = [], []
        for name, info in MANUAL_DATASETS.items():
            full_slug = f"{MANUAL_DATASET_OWNER}/{info['slug']}"
            (has if _has_dataset_access(account, full_slug) else missing).append(name)
        report[account] = {"username": username, "has": has, "missing": missing}
    return report


if __name__ == "__main__":
    from kaggle_auth import ACCOUNT_NAMES

    print("=== Manual dataset scan, all accounts ===")
    report = scan_all_accounts_for_manual_datasets(ACCOUNT_NAMES)
    for account, info in report.items():
        print(f"{account} ({info['username']}): has={info['has'] or 'none'} missing={info['missing'] or 'none'}")
