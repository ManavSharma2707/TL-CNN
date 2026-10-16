"""Job specs: validation (unknown keys are an error), manifest I/O and model ids.

Job types defined in S00: gate_eval, gate_train, timing, import_check, weights_export.
S01 adds build_cache (R01a / R01b).
Later sessions add their types here and in jobtypes.py (ARCHITECTURE section 3).
"""
import json

COMMON_KEYS = {'job_id', 'type', 'arch', 'seed', 'notes', 'after'}

# type -> (required keys, optional keys), beyond COMMON_KEYS
SCHEMA = {
    'gate_eval': ({'arch', 'regime', 'seed', 'ckpt_name', 'conditions', 'expected', 'tolerance'},
                  {'reeval'}),
    'gate_train': ({'arch', 'regime', 'seed', 'repeat', 'expected', 'tolerances'}, set()),
    'timing': ({'arch', 'regime', 'epochs'},
               {'img_size', 'synthetic', 'src_size', 'num_classes', 'n_images'}),
    'import_check': ({'libs'}, {'encoders'}),
    'weights_export': ({'archs'}, set()),
    'build_cache': ({'cache'}, {'subset'}),
}

CACHE_KINDS = {'c10_jpeg', 'c10_codecs', 'c10_cbar', 'c101', 'fractals',
               'ext_tin_split', 'ext_food', 'ext_gtsrb', 'ext_exdark', 'ext_style', 'ext_cstyle'}


class JobSpecError(ValueError):
    pass


def validate_job(job):
    t = job.get('type')
    if t not in SCHEMA:
        raise JobSpecError(f"job {job.get('job_id')!r}: unknown type {t!r}")
    req, opt = SCHEMA[t]
    allowed = COMMON_KEYS | req | opt
    unknown = set(job) - allowed
    if unknown:
        raise JobSpecError(f"job {job.get('job_id')!r} ({t}): unknown keys {sorted(unknown)}")
    missing = ({'job_id', 'type'} | req) - set(job)
    if missing:
        raise JobSpecError(f"job {job.get('job_id')!r} ({t}): missing keys {sorted(missing)}")
    if t == 'build_cache' and job['cache'] not in CACHE_KINDS:
        raise JobSpecError(f"job {job.get('job_id')!r}: unknown cache {job['cache']!r}")
    return job


def load_manifest(path):
    jobs, seen = [], set()
    with open(path, encoding='utf-8') as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            job = validate_job(json.loads(line))
            if job['job_id'] in seen:
                raise JobSpecError(f"{path}:{ln}: duplicate job_id {job['job_id']!r}")
            seen.add(job['job_id'])
            jobs.append(job)
    ids = {j['job_id'] for j in jobs}
    for j in jobs:
        if j.get('after') and j['after'] not in ids:
            raise JobSpecError(f"job {j['job_id']!r}: after={j['after']!r} is not in the manifest")
    return jobs


def dump_manifest(jobs):
    return ''.join(json.dumps(validate_job(j), sort_keys=True) + '\n' for j in jobs)


def model_id(ds, arch, regime, seed, variant='base'):
    """{ds}__{arch}__{regime}__s{seed}__{variant} with short arch / regime names."""
    from .config import ARCH_SHORT, REGIME_SHORT
    a = ARCH_SHORT.get(arch, arch)
    r = REGIME_SHORT.get(regime, regime)
    return f'{ds}__{a}__{r}__s{seed}__{variant}'


def phase0_ckpt_name(arch, regime, seed):
    return f'base_{arch}_{regime}_{seed}.pt'
