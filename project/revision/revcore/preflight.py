"""Preflight: resolve every required data input (and sentinel files) in one pass and fail
within a minute with a plain list of everything missing and which notebook/dataset
produces it (CLAUDE.md section 3)."""
import os

from . import config


class MissingInputs(RuntimeError):
    pass


def _cifar10():
    from .data import cifar10_root
    return cifar10_root()


def _phase0(names):
    def resolve():
        missing, ambiguous = [], []
        for n in names:
            hits = config.find_files(n)
            (missing if not hits else ambiguous if len(hits) > 1 else []).append(n)
        if missing:
            raise config.InputNotFound(f"{len(missing)} phase0 checkpoint(s) not found, e.g. {missing[:3]}")
        if ambiguous:
            raise config.InputNotFound(f"ambiguous phase0 checkpoint(s): {ambiguous[:3]}")
        return f'{len(names)} files'
    return resolve


def requirements_for_jobs(jobs):
    """List of (name, resolver, producer) needed by a job list."""
    reqs = []
    types = {j['type'] for j in jobs}
    if types & {'gate_eval', 'gate_train', 'timing'}:
        reqs.append(('cifar10 (folder name contains cifar-10 / cifar10, holds cifar-10-batches-py)',
                     _cifar10, 'public CIFAR-10 dataset'))
    ck = sorted({j['ckpt_name'] for j in jobs if j['type'] == 'gate_eval'})
    if ck:
        reqs.append(('phase0 checkpoints base_*.pt', _phase0(ck),
                     'dataset published from the phase0 audit run (v1)'))
    return reqs


def check(requirements, smoke_ok=True):
    """`requirements`: list of (name, resolver, producer). Prints a table; raises
    MissingInputs listing every problem at once."""
    rows, problems = [], []
    for name, resolver, producer in requirements:
        try:
            where = resolver()
            rows.append((name, 'OK', str(where)))
        except Exception as e:  # noqa: BLE001
            rows.append((name, 'MISSING', str(e)))
            problems.append(f'  - {name}: {e}\n      produced by: {producer}')
    w = max([len(r[0]) for r in rows] + [10])
    print('PREFLIGHT')
    for n, st, wh in rows:
        print(f'  {n.ljust(w)}  {st:8s} {wh}')
    if problems:
        raise MissingInputs('Missing data inputs:\n' + '\n'.join(problems))
    print('preflight OK')
    return rows
