"""Generic job runner.

run(manifest_path, shard=None, gpus=1): reads the JSONL manifest, validates every job
first, skips jobs whose done.json exists (in the working dir or in any attached input),
dispatches by `type`, stops launching new jobs after TIME_BUDGET_H, and writes
run_log.txt. With gpus=2 it launches two subprocesses (one lane per GPU) over interleaved
job lists; a job with `after` is always placed in the lane of the job it depends on.

CLI (used for the 2-GPU lanes):
    python -m revcore.runner --manifest M [--shard i/n] [--lane k/n --gpu k]
"""
import argparse
import datetime
import json
import os
import shutil
import re
import subprocess
import sys
import time
import traceback

import pandas as pd
import torch

from . import config, env, jobs as jobs_mod
from .evaluate import get_device
from .jobtypes import HANDLERS
from .preflight import _produced_models
from .train import TimeBudgetExceeded


RESUMABLE_TYPES = {'train', 'gate_train', 'stitch', 'cka_ft'}      # jobs that keep a per-epoch checkpoint to resume from


class JobsFailed(RuntimeError):
    pass


def _env_id():
    return env.env_id(env.software_table())


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


class Ctx:
    def __init__(self, sha, deadline, device, job_dir, ckpt_dir, log):
        self.sha, self.deadline, self.device = sha, deadline, device
        self.job_dir, self.ckpt_dir, self.log = job_dir, ckpt_dir, log

    def should_stop(self):
        return time.time() >= self.deadline


def _logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(msg):
        line = f'[{_now()}] {msg}'
        print(line, flush=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    return log


def scan_inputs_done(base=None, max_depth=6):
    """job_ids with a done.json under any `<...>/out/<job_id>/` found in attached inputs."""
    base = base or config.input_root()
    done = set()
    if not os.path.isdir(base):
        return done
    for root, dirs, _files in os.walk(base):
        depth = root[len(base):].count(os.sep)
        if depth >= max_depth:
            dirs[:] = []
            continue
        if os.path.basename(root) == 'out':
            for d in dirs:
                if os.path.exists(os.path.join(root, d, 'done.json')):
                    done.add(d)
            dirs[:] = []
    return done


def _own_checkpoint(name, own):
    """True when checkpoint file `name` belongs to a model that one of this notebook's jobs produces (`own`: model ids):
    the final file, its per-epoch resume file (`__run`) or an epoch snapshot (`__ep<N>`); gate_train files by prefix."""
    stem = re.sub(r'(__run|__best)$', '', name[:-3])
    stem = re.sub(r'__ep\d+$', '', stem)
    return stem in own or name.startswith('gate__')


def import_resume_state(log, base=None, max_depth=6, own=None):
    """Copy partial per-epoch checkpoints (`ckpt/*.pt`) from an attached earlier output so an
    interrupted job resumes mid-training. With `own` (the model ids this notebook's jobs produce) only the files of those
    models are copied: the checkpoints of OTHER notebooks that are attached as inputs (X8 starts from the X1 models) stay
    where they are, so the output holds no second copy of them (two datasets holding the same file name make
    `find_checkpoint` ambiguous for every later consumer)."""
    base = base or config.input_root()
    if not os.path.isdir(base):
        return 0
    n = 0
    dst_dir = config.ckpt_dir()
    os.makedirs(dst_dir, exist_ok=True)
    for root, dirs, files in os.walk(base):
        depth = root[len(base):].count(os.sep)
        if depth >= max_depth:
            dirs[:] = []
            continue
        if os.path.basename(root) == 'ckpt':
            for f in files:
                dst = os.path.join(dst_dir, f)
                if f.endswith('.pt') and not os.path.exists(dst) and (own is None or _own_checkpoint(f, own)):
                    shutil.copyfile(os.path.join(root, f), dst)
                    n += 1
            dirs[:] = []
    if n:
        log(f'resume: imported {n} checkpoint file(s) from attached inputs')
    return n


def assign_lanes(job_list, n_lanes):
    """job_id -> lane number in 1..n_lanes (round robin; a job with `after` joins its lane)."""
    lane = {}
    for i, j in enumerate(job_list):
        lane[j['job_id']] = lane[j['after']] if j.get('after') else i % n_lanes + 1
    return lane


def smoke_subset(job_list):
    """SMOKE mode runs the first job of every type (for build_cache: of every cache kind and
    subset) plus the jobs that depend on them."""
    first = {}
    for j in job_list:
        key = ((j['type'], j.get('cache'), j.get('subset')) if j['type'] == 'build_cache'
               else (j['type'], j['what']) if j['type'] == 'a01' else j['type'])
        first.setdefault(key, j['job_id'])
    keep = set(first.values())
    keep |= {j['job_id'] for j in job_list if j.get('after') in keep}
    return [j for j in job_list if j['job_id'] in keep]


def _select(job_list, shard=None, lane=None):
    out = job_list
    if config.SMOKE:
        out = smoke_subset(out)
    if shard:
        i, n = (int(v) for v in shard.split('/'))
        out = [j for k, j in enumerate(out) if k % n == i - 1]
    if lane:
        k, n = (int(v) for v in lane.split('/'))
        lanes = assign_lanes(out, n)
        out = [j for j in out if lanes[j['job_id']] == k]
    return out


def _run_jobs(job_list, log, time_budget_h):
    sha = env.revcore_sha()
    ENV_ID = _env_id()
    out_root, ckpt_dir = config.out_dir(), config.ckpt_dir()
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    device = get_device()
    deadline = time.time() + time_budget_h * 3600
    in_done = scan_inputs_done()
    result = {'done': [], 'skipped': [], 'failed': [], 'not_started': [], 'stopped': []}
    for j in job_list:
        jid = j['job_id']
        jdir = os.path.join(out_root, jid)
        if os.path.exists(os.path.join(jdir, 'done.json')) or jid in in_done:
            log(f'SKIP {jid} (done.json exists)')
            result['skipped'].append(jid)
            continue
        if time.time() >= deadline:
            log(f'TIME BUDGET reached ({time_budget_h} h): not starting {jid}')
            result['not_started'].append(jid)
            continue
        os.makedirs(jdir, exist_ok=True)
        ctx = Ctx(sha, deadline, device, jdir, ckpt_dir, log)
        log(f'START {jid} ({j["type"]})')
        t0, started = time.time(), _now()
        try:
            summary, outputs = HANDLERS[j['type']](j, ctx)
        except TimeBudgetExceeded as e:
            log(f'STOPPED {jid}: {e}')
            result['stopped'].append(jid)
            continue
        except Exception:  # noqa: BLE001 - recorded, run continues, raised at the end
            tb = traceback.format_exc()
            log(f'FAILED {jid}\n{tb}')
            with open(os.path.join(jdir, 'error.txt'), 'w') as f:
                f.write(tb)
            result['failed'].append(jid)
            continue
        done = {'job_id': jid, 'type': j['type'], 'spec': j, 'revcore_sha': sha,
                'started': started, 'finished': _now(), 'wall_s': round(time.time() - t0, 2),
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                'outputs': outputs, 'summary': summary,
                'compute_env': os.environ.get('REVCORE_COMPUTE_ENV', 'kaggle'),
                'instance_type': os.environ.get('REVCORE_INSTANCE_TYPE', ''), 'env_id': ENV_ID}
        tmp = os.path.join(jdir, 'done.json.tmp')
        with open(tmp, 'w') as f:
            json.dump(done, f, indent=2, default=str)
        os.replace(tmp, os.path.join(jdir, 'done.json'))
        log(f'DONE {jid} in {done["wall_s"]} s: {json.dumps(summary, default=str)[:300]}')
        result['done'].append(jid)
    return result


def aggregate(dest=None):
    """Concatenate same-named per-job CSVs (gate.csv, timing.csv, ...) under out/ into
    one table each in `dest` (default: <work>/summary)."""
    dest = dest or os.path.join(config.work_dir(), 'summary')
    os.makedirs(dest, exist_ok=True)
    frames = {}
    out_root = config.out_dir()
    if os.path.isdir(out_root):
        for jid in sorted(os.listdir(out_root)):
            d = os.path.join(out_root, jid)
            if not os.path.exists(os.path.join(d, 'done.json')):
                continue
            for f in os.listdir(d):
                if f.endswith('.csv'):
                    frames.setdefault(f, []).append(pd.read_csv(os.path.join(d, f)))
    for name, fs in frames.items():
        pd.concat(fs, ignore_index=True).to_csv(os.path.join(dest, name), index=False)
    return sorted(frames)


def summary_report(manifest_jobs, result, log):
    ids = [j['job_id'] for j in manifest_jobs]
    log(f"SUMMARY jobs={len(ids)} done={len(result['done'])} skipped={len(result['skipped'])} "
        f"failed={len(result['failed'])} stopped={len(result['stopped'])} "
        f"not_started={len(result['not_started'])}")
    gate_failed = []
    for jid in ids:
        p = os.path.join(config.out_dir(), jid, 'done.json')
        if os.path.exists(p):
            s = json.load(open(p)).get('summary', {})
            if s.get('gate_pass') is False:
                gate_failed.append(jid)
    if gate_failed:
        log(f'GATE FAILED for {len(gate_failed)} job(s): {gate_failed}')
    return gate_failed


def run(manifest_path, shard=None, gpus=1, time_budget_h=None):
    time_budget_h = config.TIME_BUDGET_H if time_budget_h is None else time_budget_h
    log = _logger(os.path.join(config.work_dir(), 'run_log.txt'))
    all_jobs = jobs_mod.load_manifest(manifest_path)
    selected = _select(all_jobs, shard=shard)
    log(f'revcore_sha={env.revcore_sha()} jobs={len(selected)}/{len(all_jobs)} shard={shard} '
        f'gpus={gpus} budget={time_budget_h} h smoke={config.SMOKE}')
    if any(j['type'] in RESUMABLE_TYPES for j in selected):
        import_resume_state(log, own=_produced_models(selected))       # bank / cache notebooks have no mid-job state and must not copy the inputs' checkpoints
    if gpus == 1:
        result = _run_jobs(selected, log, time_budget_h)
    elif gpus == 2:
        result = _run_two_lanes(manifest_path, shard, time_budget_h, log, selected)
    else:
        raise ValueError('gpus must be 1 or 2')
    aggregate()
    gate_failed = summary_report(selected, result, log)
    if result['failed']:
        raise JobsFailed(f"{len(result['failed'])} job(s) failed: {result['failed']} (see run_log.txt)")
    result['gate_failed'] = gate_failed
    return result


def _run_two_lanes(manifest_path, shard, budget_h, log, selected):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    procs = []
    for k in (1, 2):
        e = dict(os.environ)
        e['CUDA_VISIBLE_DEVICES'] = str(k - 1)
        e['PYTHONPATH'] = root + os.pathsep + e.get('PYTHONPATH', '')
        cmd = [sys.executable, '-m', 'revcore.runner', '--manifest', manifest_path,
               '--lane', f'{k}/2', '--time-budget-h', str(budget_h)]
        if shard:
            cmd += ['--shard', shard]
        log(f'launching lane {k}/2 on GPU {k-1}')
        procs.append(subprocess.Popen(cmd, env=e))
    codes = [p.wait() for p in procs]
    ids = [j['job_id'] for j in selected]
    out = config.out_dir()
    done = [i for i in ids if os.path.exists(os.path.join(out, i, 'done.json'))]
    failed = [i for i in ids if os.path.exists(os.path.join(out, i, 'error.txt')) and i not in done]
    log(f'lanes finished with exit codes {codes}')
    return {'done': done, 'skipped': [], 'failed': failed, 'not_started': [], 'stopped': []}


def _lane_main(args):
    log = _logger(os.path.join(config.work_dir(), f'run_log_lane{args.lane.replace("/", "of")}.txt'))
    selected = _select(jobs_mod.load_manifest(args.manifest), shard=args.shard, lane=args.lane)
    res = _run_jobs(selected, log, args.time_budget_h)
    return 1 if res['failed'] else 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--shard')
    ap.add_argument('--lane', required=True)
    ap.add_argument('--time-budget-h', type=float, default=config.TIME_BUDGET_H)
    sys.exit(_lane_main(ap.parse_args()))
