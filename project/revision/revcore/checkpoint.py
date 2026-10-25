"""Checkpoint save / load / RNG restore. Bit-identical to the v1 core block (cell 7)."""
import hashlib
import os
import random

import numpy as np
import torch

from . import config


def ckpt_path(run_name, ckpt_dir=None):
    return os.path.join(ckpt_dir or config.ckpt_dir(), f'{run_name}.pt')


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_acc,
                    metrics_history, config_dict, best_model_state=None):
    """Saves everything needed to resume bit-for-bit, incl. RNG state and the best-val
    weights. Atomic write via temp file + os.replace."""
    payload = {
        'model': model.state_dict(),
        'best_model': best_model_state if best_model_state is not None else model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'epoch': epoch, 'best_val_acc': best_val_acc,
        'rng_state': {
            'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        'metrics_history': metrics_history, 'config': config_dict,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, map_location=None):
    return torch.load(path, map_location=map_location, weights_only=False) if os.path.exists(path) else None


def restore_rng_state(rng_state):
    """torch.set_rng_state() needs a CPU ByteTensor; force the saved states back to CPU."""
    random.setstate(rng_state['python'])
    np.random.set_state(rng_state['numpy'])
    torch_state = rng_state['torch']
    if hasattr(torch_state, 'cpu'):
        torch_state = torch_state.cpu()
    torch.set_rng_state(torch_state)
    if rng_state.get('cuda') is not None and torch.cuda.is_available():
        cuda_states = [s.cpu() if hasattr(s, 'cpu') else s for s in rng_state['cuda']]
        torch.cuda.set_rng_state_all(cuda_states)


def best_state_of(ckpt):
    """The best-validation weights stored in a v1 / revcore checkpoint."""
    return ckpt['best_model'] if 'best_model' in ckpt else ckpt['model']      # lazy: slim checkpoints have no 'model'


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()
