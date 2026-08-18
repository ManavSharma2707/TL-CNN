"""Shared per-account credential switching for every kaggle_orch script.

Cross-cutting requirement (Kaggle_Orchestration_Setup.md): every script works with
credentials set PER-ACCOUNT, never a single global ~/.kaggle/kaggle.json -- there is
no single "the" credential across three accounts. Never print or log a key value;
usernames are fine to log.

Implementation note: the `kaggle` CLI installed in this environment is v2.2.4, which
authenticates via a KAGGLE_API_TOKEN bearer token, NOT the legacy KAGGLE_CONFIG_DIR +
kaggle.json mechanism the original credentials guide assumed (verified during Block 2 --
`KAGGLE_CONFIG_DIR` alone produced an OAuth prompt, not an authenticated session). This
module sets BOTH mechanisms simultaneously so the same code works whether the CLI in use
is old (<2.x, reads KAGGLE_CONFIG_DIR/kaggle.json) or new (>=2.x, reads KAGGLE_API_TOKEN).
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
KAGGLE_ORCH_DIR = SCRIPTS_DIR.parent
ACCOUNTS_DIR = KAGGLE_ORCH_DIR / "accounts"

ACCOUNT_NAMES = ["you", "friend1", "friend2", "friend3"]

_ENV_KEYS = ["KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR", "KAGGLE_USERNAME", "KAGGLE_KEY"]


class CredentialError(RuntimeError):
    pass


def _load_credentials(account: str) -> dict:
    path = ACCOUNTS_DIR / account / "kaggle.json"
    if not path.exists():
        raise CredentialError(
            f"No credentials file for account '{account}' at {path}. "
            f"Expected {{'username': ..., 'key': ...}} -- see Kaggle_Orchestration_Setup.md Part 1."
        )
    with open(path, "r") as f:
        creds = json.load(f)
    if "username" not in creds or "key" not in creds:
        raise CredentialError(f"{path} is missing 'username' or 'key'.")
    return creds


def get_username(account: str) -> str:
    """Safe to log -- this is the only credential field that is not a secret."""
    return _load_credentials(account)["username"]


@contextlib.contextmanager
def kaggle_env(account: str):
    """Sets environment variables for the duration of the `with` block so any `kaggle`
    subprocess call authenticates as `account`. Restores the prior environment on exit,
    success or failure. Yields the account's username (safe to log)."""
    if account not in ACCOUNT_NAMES:
        raise CredentialError(f"Unknown account '{account}'. Expected one of {ACCOUNT_NAMES}.")
    creds = _load_credentials(account)
    account_dir = str((ACCOUNTS_DIR / account).resolve())

    saved = {k: os.environ.get(k) for k in _ENV_KEYS}
    try:
        os.environ["KAGGLE_API_TOKEN"] = creds["key"]
        os.environ["KAGGLE_CONFIG_DIR"] = account_dir
        os.environ["KAGGLE_USERNAME"] = creds["username"]
        os.environ["KAGGLE_KEY"] = creds["key"]
        yield creds["username"]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_kaggle(account: str, args: list[str], **subprocess_kwargs) -> subprocess.CompletedProcess:
    """Runs `python -m kaggle <args>` authenticated as `account`. Returns the completed
    process (stdout/stderr captured as text unless overridden). Never logs `args` if it
    might contain a credential -- callers should only pass non-secret CLI args here.

    Forces UTF-8 stdio on the child process (PYTHONIOENCODING) -- on Windows, the
    default console codepage (cp1252/'charmap') can't encode some characters the
    `kaggle` CLI prints (e.g. in `kernels output` progress lines), which crashes the
    CHILD process with a UnicodeEncodeError and a nonzero exit code even after it has
    already successfully done the actual work (files downloaded, etc.) -- discovered
    when `kernels output` reported failure but the files were on disk regardless."""
    subprocess_kwargs.setdefault("capture_output", True)
    subprocess_kwargs.setdefault("text", True)
    subprocess_kwargs.setdefault("encoding", "utf-8")
    subprocess_kwargs.setdefault("errors", "replace")
    with kaggle_env(account):
        # Built INSIDE the kaggle_env context, after it has set KAGGLE_API_TOKEN etc.
        # -- building this before entering the context would snapshot os.environ
        # without the credentials just set, silently breaking auth for the subprocess.
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        subprocess_kwargs.setdefault("env", env)
        return subprocess.run([sys.executable, "-m", "kaggle", *args], **subprocess_kwargs)


def verify_account(account: str) -> tuple[bool, str]:
    """Returns (ok, message). Runs a lightweight authenticated call and classifies the
    likely failure cause (expired token vs. not phone-verified vs. other) per
    Kaggle_Orchestration_Setup.md sec 0.4 / MASTER_PLAN.md sec 6's troubleshooting table."""
    try:
        proc = run_kaggle(account, ["kernels", "list", "--mine"])
    except CredentialError as e:
        return False, str(e)
    if proc.returncode == 0:
        return True, "authenticated OK"
    combined = (proc.stdout or "") + (proc.stderr or "")
    if "403" in combined or "Forbidden" in combined:
        return False, "403 Forbidden -- token likely expired or revoked; regenerate at Settings -> API"
    if "401" in combined or "Unauthorized" in combined:
        return False, "401 Unauthorized -- token invalid; regenerate at Settings -> API"
    return False, f"auth check failed (exit {proc.returncode}): {combined[-300:]}"
