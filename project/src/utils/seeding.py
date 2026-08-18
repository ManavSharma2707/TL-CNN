"""Full determinism. See AUDIT.md sec 3 for the nondeterminism sources this closes."""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> torch.Generator:
    """Seeds python/numpy/torch/cuda and configures deterministic cudnn/algorithm
    behaviour. Returns a torch.Generator seeded the same way, for use as
    DataLoader(..., generator=..., worker_init_fn=seed_worker)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=True: some ops (e.g. certain interpolation modes) have no deterministic
    # CUDA kernel -- fail soft rather than crash the whole run over a non-headline op.
    torch.use_deterministic_algorithms(True, warn_only=True)

    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn. Each worker gets a seed derived from torch's
    per-worker initial seed (itself derived from the base generator), so shuffle order
    and any in-`__getitem__` randomness (e.g. augmentation) is reproducible AND
    decorrelated across workers -- fixes AUDIT.md sec 3.2/3.3."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def deterministic_rng(*parts: object) -> np.random.Generator:
    """A numpy Generator whose stream is a pure function of `parts`. Used by
    corruptions.py so repeated calls with identical arguments are bit-identical,
    independent of ambient global RNG state AND independent of the interpreter's
    per-process hash-randomization salt (PYTHONHASHSEED) -- Python's builtin hash()
    is NOT safe here since it is randomized by default at process start; a fixed,
    cryptographic hash of the string representation is used instead so the same
    `parts` always produce the same seed, in this process or any other.
    See AUDIT.md sec 3.1."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    seed = int.from_bytes(digest[:4], "big")
    return np.random.default_rng(seed)
