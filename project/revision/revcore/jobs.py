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
    # S04: training from random init on the Tiny-ImageNet A classes (the pre-training of X6b); saves the whole model
    'pretrain': ({'dataset', 'arch', 'seed', 'epochs', 'img_size', 'aug'}, {'variant'}),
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
    if t in ('train', 'pretrain'):
        _validate_train(job)
    if t == 'bank':
        _validate_bank(job)
    if t == 'import_ckpt':
        if job['arch'] not in ARCH_NAMES or job['seed'] not in (42, 123, 2026):
            raise JobSpecError(f"job {job.get('job_id')!r}: import_ckpt needs a long arch name and a "
                               f"phase0 seed (42/123/2026), got {job['arch']!r}/{job['seed']!r}")
    return job


TRAIN_IMG_SIZE = {'c10': 128, 'gt': 128, 'fd': 224, 'ta': 128, 'tb': 128, 'ti': 128}     # = xfer.IMG_SIZE (tested)
TRAIN_EPOCHS = {'c10': 12, 'gt': 12, 'fd': 12, 'ta': 30, 'tb': 12, 'ti': 30}              # = xfer.EPOCHS (tested)


def _validate_train(job):
    jid = job.get('job_id')
    t = job['type']

    def bad(msg):
        raise JobSpecError(f'job {jid!r} ({t}): {msg}')
    ds = job['dataset']
    if ds not in TRAIN_IMG_SIZE or (t == 'train' and ds == 'ta') or (t == 'pretrain' and ds != 'ta'):
        bad(f"dataset {ds!r} is not valid for a {t} job ({'ta' if t == 'pretrain' else 'c10, gt, fd, tb, ti'})")
    if job['arch'] not in ARCH_NAMES:
        bad(f"arch {job['arch']!r} must be one of {sorted(ARCH_NAMES)}")
    regime = job.get('regime', 'scr')
    if not (regime in ('pre', 'scr') or (isinstance(regime, str) and regime.startswith('init:') and len(regime) > 5)):
        bad(f"regime {regime!r} must be 'pre', 'scr' or 'init:<model_id>'")
    if regime.startswith('init:') and ds not in ('tb',):
        bad('init:<model_id> transfer is defined for the Tiny-ImageNet B target (tb) only')
    if job['aug'] != 'base':
        bad(f"aug {job['aug']!r} is not implemented yet (only 'base')")
    if job['img_size'] != TRAIN_IMG_SIZE[ds]:
        bad(f'img_size must be {TRAIN_IMG_SIZE[ds]} for {ds} (frozen recipe / dataset definition)')
    want_eval = 'traj' if ds == 'c10' else 'none'
    if t == 'train' and job['eval_profile'] != want_eval:
        bad(f"eval_profile must be {want_eval!r} for {ds} (banks are separate bank jobs)")
    if not isinstance(job['epochs'], int) or job['epochs'] < 1:
        bad('epochs must be a positive integer')
    variant = job.get('variant', 'base')
    if (job['epochs'] != TRAIN_EPOCHS[ds]) == (variant == 'base'):
        bad(f"epochs={job['epochs']} needs a named variant (e.g. 'long60'); 'base' means exactly {TRAIN_EPOCHS[ds]} epochs for {ds}")
    snaps = job.get('snapshots', [])
    if snaps and (variant != 'base' or ds != 'c10'):
        bad('snapshots are only defined for the base variant of c10')
    if any((not isinstance(e, int)) or e < 1 or e > job['epochs'] for e in snaps):
        bad(f"snapshots {snaps} must be epochs within 1..{job['epochs']}")
    if job.get('log_traj') and ds != 'c10':
        bad('log_traj (clean / JPEG-q5 trajectory) is defined for c10 only')


BANK_PROFILES = {'core', 'extended', 'mcdrop', 'aug', 'ladder', 'stitch', 'dataeff', 'xfer_gt', 'xfer_fd', 'xfer_tb', 'xfer_ti'}
DATASET_CODES = ('c10', 'gt', 'fd', 'ta', 'tb', 'ti')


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
        if (len(parts) != 5 or parts[0] not in DATASET_CODES or parts[1] != ARCH_SHORT[job['arch']]
                or parts[2] not in ('pre', 'scr', 'tinA') or not (parts[3].startswith('s') and parts[3][1:].isdigit())):
            bad(f'model id {m!r} is not a {job["arch"]} model id (ds__arch__regime__s<seed>__variant)')
    ds = {m.split('__')[0] for m in models}
    if len(ds) != 1:
        bad(f'the models of one bank job must share one dataset, got {sorted(ds)}')
    ds = ds.pop()
    prof = job['profile']
    if prof.startswith('xfer_') != (ds != 'c10') or (ds != 'c10' and prof != f'xfer_{ds}'):
        bad(f"profile {prof!r} does not fit the models' dataset {ds!r} (c10 -> core/extended/...; gt -> xfer_gt; ...)")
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
