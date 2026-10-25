"""Training loop with v1 `train_model` semantics (cell 7): AdamW, one-cycle, AMP on CUDA,
best-val selection, per-epoch atomic checkpoint with RNG state, resume.

New in revcore (defaults reproduce v1): `ckpt_dir`; `epoch_callback(epoch, model, row)`
(logging only -- must never influence selection or touch the global RNG; it may return a dict
of extra per-epoch values that is stored in the history / checkpoint); `stop_check()` (True -> stop cleanly
after the current epoch by raising TimeBudgetExceeded; the checkpoint written for that
epoch makes the job resumable).
"""
import time
from collections import defaultdict

import torch
import torch.nn as nn

from .config import EPOCHS, PEAK_LR, WEIGHT_DECAY, WARMUP_FRAC
from .checkpoint import ckpt_path, save_checkpoint, load_checkpoint, restore_rng_state
from .evaluate import get_device


class TimeBudgetExceeded(RuntimeError):
    """Raised by train_model when stop_check() fires; the per-epoch checkpoint is intact."""


def _run_epoch_train(model, loader, optimizer, scheduler, scaler, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def _run_epoch_eval(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
            out = model(x)
            loss = criterion(out, y)
        running_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


def train_model(model, train_loader, val_loader, run_name, epochs=EPOCHS, resume=True,
                device=None, ckpt_dir=None, epoch_callback=None, stop_check=None, lr_groups=None):
    device = device or get_device()
    model = model.to(device)
    if lr_groups is None:
        # only trainable parameters: identical to model.parameters() when nothing is frozen (v1 behaviour)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=PEAK_LR,
                                      weight_decay=WEIGHT_DECAY)
        max_lr = PEAK_LR
    else:
        # X8 interventions: [(params, lr multiplier)]; each group follows the one-cycle schedule scaled by its multiplier
        groups = [(ps, m) for ps, m in lr_groups if any(p.requires_grad for p in ps)]
        optimizer = torch.optim.AdamW([{'params': [p for p in ps if p.requires_grad], 'lr': PEAK_LR * m} for ps, m in groups],
                                      lr=PEAK_LR, weight_decay=WEIGHT_DECAY)
        max_lr = [PEAK_LR * m for _ps, m in groups]
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=WARMUP_FRAC)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))

    history = defaultdict(list)
    start_epoch, best_val_acc, best_state, best_epoch = 0, 0.0, None, -1

    path = ckpt_path(run_name, ckpt_dir)
    if resume:
        ckpt = load_checkpoint(path, map_location=device)
        if ckpt is not None:
            saved_epochs = ckpt.get('config', {}).get('epochs')
            saved_spe = ckpt.get('config', {}).get('_steps_per_epoch')
            if saved_epochs is not None and saved_epochs != epochs:
                raise ValueError(f"[{run_name}] checkpoint epochs={saved_epochs} != requested {epochs} -- "
                                 "would desync OneCycleLR. Use a new run_name instead.")
            if saved_spe is not None and saved_spe != steps_per_epoch:
                raise ValueError(f"[{run_name}] checkpoint steps_per_epoch={saved_spe} != {steps_per_epoch} -- "
                                 "would desync OneCycleLR. Use a new run_name instead.")
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            if ckpt.get('scheduler') is not None:
                scheduler.load_state_dict(ckpt['scheduler'])
            if ckpt.get('scaler') is not None:
                scaler.load_state_dict(ckpt['scaler'])
            restore_rng_state(ckpt['rng_state'])
            start_epoch = ckpt['epoch'] + 1
            best_val_acc = ckpt['best_val_acc']
            history = defaultdict(list, ckpt['metrics_history'])
            best_state = ckpt.get('best_model', ckpt['model'])
            vals = history.get('val_acc', [])
            best_epoch = int(max(range(len(vals)), key=lambda i: (vals[i], -i))) if vals else -1
            print(f'[{run_name}] resumed from epoch {start_epoch}/{epochs}', flush=True)

    stopped_early = False
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_loss, train_acc = _run_epoch_train(model, train_loader, optimizer, scheduler, scaler, criterion, device)
        val_loss, val_acc = _run_epoch_eval(model, val_loader, criterion, device)
        history['epoch'].append(epoch)
        history['lr'].append(scheduler.get_last_lr()[0])
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'[{run_name}] epoch {epoch+1}/{epochs} ({time.time()-t0:.1f}s) | '
              f'train_loss {train_loss:.4f} acc {train_acc:.4f} | val_loss {val_loss:.4f} acc {val_acc:.4f}',
              flush=True)
        if epoch_callback is not None:
            # logging only. Whatever dict it returns is appended to the history (one value per
            # epoch), so it is stored in the checkpoint below and survives a resume.
            extra = epoch_callback(epoch, model, {'train_loss': train_loss, 'train_acc': train_acc,
                                                  'val_acc': val_acc, 'is_best': best_epoch == epoch})
            for k, v in (extra or {}).items():
                history[k].append(v)
        cfg = {'epochs': epochs, '_steps_per_epoch': steps_per_epoch}
        save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_acc,
                        dict(history), cfg, best_model_state=best_state)
        if stop_check is not None and epoch + 1 < epochs and stop_check():
            stopped_early = True
            break

    if stopped_early:
        raise TimeBudgetExceeded(f'[{run_name}] stopped after epoch {epoch+1}/{epochs}; re-run to resume')
    if best_state is not None:
        model.load_state_dict(best_state)
    hist = dict(history)
    hist['best_epoch'] = best_epoch
    return model, best_val_acc, hist
