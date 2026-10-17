"""Job specs: validation (unknown keys are an error), manifest I/O and model ids.

Job types defined in S00: gate_eval, gate_train, timing, import_check, weights_export.
S01 adds build_cache (R01a / R01b). S02 adds train and import_ckpt (R02*, R07*).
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
    # S02: base-recipe CIFAR-10 training; later sessions widen the allowed values (see validate_job)
    'train': ({'dataset', 'arch', 'regime', 'seed', 'epochs', 'img_size', 'aug', 'eval_profile'},
              {'variant', 'log_traj', 'snapshots'}),
    # S02: copy a v1 phase0 checkpoint pair (pre + scr) of one arch/seed into the revision registry
    'import_ckpt': ({'arch', 'seed'}, set()),
    # S03: K models of one architecture through a condition profile (logit bank); `amp` defaults to fp32
    'bank': ({'arch', 'models', 'profile'}, {'mcdrop_passes', 'amp'}),
}

ARCH_NAMES = {'mobilenetv3', 'shufflenetv2', 'mobilevit'}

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
    if t == 'train':
        _validate_train(job)
    if t == 'bank':
        _validate_bank(job)
    if t == 'import_ckpt':
        if job['arch'] not in ARCH_NAMES or job['seed'] not in (42, 123, 2026):
            raise JobSpecError(f"job {job.get('job_id')!r}: import_ckpt needs a long arch name and a "
                               f"phase0 seed (42/123/2026), got {job['arch']!r}/{job['seed']!r}")
    return job


def _validate_train(job):
    jid = job.get('job_id')

    def bad(msg):
        raise JobSpecError(f'job {jid!r} (train): {msg}')
    if job['dataset'] != 'c10':
        bad(f"dataset {job['dataset']!r} is not implemented yet (only 'c10')")
    if job['arch'] not in ARCH_NAMES:
        bad(f"arch {job['arch']!r} must be one of {sorted(ARCH_NAMES)}")
    if job['regime'] not in ('pre', 'scr'):
        bad(f"regime {job['regime']!r} is not implemented yet (only 'pre' / 'scr')")
    if job['aug'] != 'base':
        bad(f"aug {job['aug']!r} is not implemented yet (only 'base')")
    if job['img_size'] != 128:
        bad('img_size must be 128 (frozen recipe)')
    if job['eval_profile'] != 'traj':
        bad("eval_profile must be 'traj' (the core / extended banks are separate bank jobs)")
    if not isinstance(job['epochs'], int) or job['epochs'] < 1:
        bad('epochs must be a positive integer')
    variant = job.get('variant', 'base')
    if (job['epochs'] != 12) == (variant == 'base'):
        bad(f"epochs={job['epochs']} needs a named variant (e.g. 'long60'); 'base' means exactly 12 epochs")
    snaps = job.get('snapshots', [])
    if snaps and variant != 'base':
        bad('snapshots are only defined for the base variant')
    if any((not isinstance(e, int)) or e < 1 or e > job['epochs'] for e in snaps):
        bad(f"snapshots {snaps} must be epochs within 1..{job['epochs']}")


BANK_PROFILES = {'core', 'extended', 'mcdrop', 'aug', 'ladder', 'stitch', 'dataeff'}


def _validate_bank(job):
    jid = job.get('job_id')

    def bad(msg):
        raise JobSpecError(f'job {jid!r} (bank): {msg}')
    if job['arch'] not in ARCH_NAMES:
        bad(f"arch {job['arch']!r} must be one of {sorted(ARCH_NAMES)}")
    if job['profile'] not in BANK_PROFILES:
        bad(f"profile {job['profile']!r} must be one of {sorted(BANK_PROFILES)}")
    models = job['models']
    if not isinstance(models, list) or not models or len(set(models)) != len(models):
        bad('models must be a non-empty list of distinct model ids')
    from .config import ARCH_SHORT
    for m in models:
        parts = m.split('__') if isinstance(m, str) else []
        if (len(parts) != 5 or parts[1] != ARCH_SHORT[job['arch']] or parts[2] not in ('pre', 'scr')
                or not (parts[3].startswith('s') and parts[3][1:].isdigit())):
            bad(f'model id {m!r} is not a {job["arch"]} model id (ds__arch__regime__s<seed>__variant)')
    passes = job.get('mcdrop_passes', 0)
    if not isinstance(passes, int) or isinstance(passes, bool) or passes < 0:
        bad('mcdrop_passes must be a non-negative integer')
    if (job['profile'] == 'mcdrop') != (passes > 0):
        bad("mcdrop_passes > 0 is required for, and only allowed with, the 'mcdrop' profile")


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
