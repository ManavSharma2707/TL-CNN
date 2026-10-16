"""Seeding utilities. Bit-identical to the v1 core block (cell 3)."""
import os
import random
import hashlib

import numpy as np
import torch


def seed_everything(seed: int):
    """Full determinism -- seeds python/numpy/torch/cuda, deterministic cudnn."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def deterministic_rng(*parts) -> np.random.Generator:
    """A numpy Generator whose stream is a pure function of `parts` (sha256, not hash())."""
    key = "|".join(str(p) for p in parts).encode('utf-8')
    digest = hashlib.sha256(key).digest()
    seed = int.from_bytes(digest[:4], 'big')
    return np.random.default_rng(seed)
