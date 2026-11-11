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
              {'variant', 'log_traj', 'snapshots', 'intervention', 'start_ckpt', 'subset_n', 'subset_seed', 'subset_mode',
               'steps'}),
    # S04: training from random init on the Tiny-ImageNet A classes (the pre-training of X6b); saves the whole model
    'pretrain': ({'dataset', 'arch', 'seed', 'epochs', 'img_size', 'aug'}, {'variant'}),
    # S02: copy a v1 phase0 checkpoint pair (pre + scr) of one arch/seed into the revision registry
    'import_ckpt': ({'arch', 'seed'}, set()),
    # S05 (X8): a 1x1-conv + BN stitch layer between the frozen front of one model and the frozen back of another
    'stitch': ({'arch', 'cut', 'front', 'back', 'epochs'}, set()),
    # S05 (X8d): per-layer representation probes of several models of one architecture
    'probe_layers': ({'arch', 'models', 'n_images', 'what'}, set()),
    # S05 (X8f): JPEG fine-tuning of a CIFAR-fine-tuned pretrained model, then per-layer CKA against the original
    'cka_ft': ({'arch', 'seed'}, {'epochs'}),
    # S03: K models of one architecture through a condition profile (logit bank); `amp` defaults to fp32
    'bank': ({'arch', 'models', 'profile'}, {'mcdrop_passes', 'amp'}),
    # S07 (X13a): frozen-feature linear probe of one extractor (`seed` = the seed of the extractor's model / init)
    'linprobe': ({'arch', 'extractor', 'seed'}, set()),
    # S08 (X9a): Fourier-basis error maps of K models of one architecture (grid 'full' = 31 x 31 points, 'pilot' = 7 x 7)
    'heatmap': ({'arch', 'models', 'eps', 'grid', 'n_images'}, set()),
    # S08 (X9e): AdaIN cue-conflict shape bias of models of any architecture (one stimulus set for all)
    'cue_conflict': ({'models'}, set()),
    # S08 (X16): debiased CKA of model pairs ('cka_pair') or Davies-Bouldin indices ('db') of one architecture
    'repr': ({'arch', 'models', 'what'}, set()),
    # S10 (X1-X3): image-level analysis A01 of one architecture's core logit bank (CPU only); `B` = bootstrap replicates
    'a01': ({'arch', 'what'}, {'B', 'metrics', 'pairs'}),
}

A01_KINDS = ('cells', 'ood', 'hboot', 'curves_core', 'curves_ext', 'curves_codec', 'lowlight', 'calibration', 'contrast')   # curves_* / lowlight: S11 (A02); calibration: S12 (A03); contrast: A04 / A05 hierarchical CIs

HEATMAP_GRIDS = {'full': {'eps': [4, 8], 'n_images': 1000}, 'pilot': {'eps': [1, 2, 4, 8, 16], 'n_images': 200}}
REPR_KINDS = ('cka_pair', 'db')

PROBE_EXTRACTORS = ('imnet_raw', 'imnet_raw_native', 'random', 'ft_pre', 'ft_scr', 'tin_std', 'tin_photo', 'tin_photo_heldout')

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
    if t in ('stitch', 'probe_layers', 'cka_ft'):
        _validate_layerwise(job)
    if t == 'linprobe':
        _validate_linprobe(job)
    if t in ('heatmap', 'cue_conflict', 'repr'):
        _validate_s08(job)
    if t == 'a01':
        if job['arch'] not in ARCH_NAMES or job['what'] not in A01_KINDS:
            raise JobSpecError(f"job {job.get('job_id')!r} (a01): arch must be one of {sorted(ARCH_NAMES)} and what one of "
                               f"{A01_KINDS}, got {job['arch']!r}/{job['what']!r}")
        if 'B' in job and (not isinstance(job['B'], int) or isinstance(job['B'], bool) or job['B'] < 1):
            raise JobSpecError(f"job {job.get('job_id')!r} (a01): B must be a positive integer")
        if job['what'] == 'contrast':
            from .a04jobs import validate_spec
            try:
                validate_spec(job)
            except ValueError as e:
                raise JobSpecError(str(e)) from None
    if t == 'import_ckpt':
        if job['arch'] not in ARCH_NAMES or job['seed'] not in (42, 123, 2026):
            raise JobSpecError(f"job {job.get('job_id')!r}: import_ckpt needs a long arch name and a "
                               f"phase0 seed (42/123/2026), got {job['arch']!r}/{job['seed']!r}")
    return job


AUG_POLICIES = ('augmix', 'pixmix', 'photo', 'photo_heldout', 'webp_only', 'bright_only', 'augmix_photo', 'lowpass')  # = augment.POLICIES (tested)
TRAIN_IMG_SIZE = {'c10': 128, 'gt': 128, 'fd': 224, 'ta': 128, 'tb': 128, 'ti': 128}     # = xfer.IMG_SIZE (tested)
TRAIN_EPOCHS = {'c10': 12, 'gt': 12, 'fd': 12, 'ta': 30, 'tb': 12, 'ti': 30}              # = xfer.EPOCHS (tested)


STEP_BUDGET = 2112                                         # = data.STEP_BUDGET (tested)
SUBSET_SIZES = (500, 1000, 2250, 5000, 10000)              # = data.SUBSET_SIZES (tested)
TIN_PRETRAIN_VARIANT = {'base': 'tinstd', 'photo': 'tinphoto', 'photo_heldout': 'tinphotoho'}   # X14 branches (aug -> variant)


def step_matched_epochs(n, steps=STEP_BUDGET, batch=256):
    """epochs = ceil(steps / ceil(n / batch)) (EXPERIMENTS X13b); = data.step_matched_epochs (tested)."""
    return -(-steps // -(-n // batch))


def _validate_train(job):
    jid = job.get('job_id')
    t = job['type']

    def bad(msg):
        raise JobSpecError(f'job {jid!r} ({t}): {msg}')
    ds = job['dataset']
    if ds not in TRAIN_IMG_SIZE or (t == 'train' and ds == 'ta') or (t == 'pretrain' and ds not in ('ta', 'ti')):
        bad(f"dataset {ds!r} is not valid for a {t} job ({'ta, ti' if t == 'pretrain' else 'c10, gt, fd, tb, ti'})")
    if job['arch'] not in ARCH_NAMES:
        bad(f"arch {job['arch']!r} must be one of {sorted(ARCH_NAMES)}")
    regime = job.get('regime', 'scr')
    if not (regime in ('pre', 'scr') or (isinstance(regime, str) and regime.startswith('init:') and len(regime) > 5)):
        bad(f"regime {regime!r} must be 'pre', 'scr' or 'init:<model_id>'")
    if regime.startswith('init:') and ds not in ('tb', 'c10'):
        bad('init:<model_id> transfer is defined for the Tiny-ImageNet B target (tb) and CIFAR-10 (c10) only')
    aug = job['aug']
    if aug != 'base' and aug not in AUG_POLICIES:
        bad(f"aug {aug!r} must be 'base' or one of {AUG_POLICIES}")
    ti_pretrain = t == 'pretrain' and ds == 'ti'
    if aug != 'base' and not ti_pretrain and (t != 'train' or ds != 'c10'):
        bad('augmentation policies (X10) are defined for c10 train jobs (and X14 ti pre-training) only')
    if ti_pretrain and aug not in TIN_PRETRAIN_VARIANT:
        bad(f"a Tiny-ImageNet-200 pre-training uses aug in {sorted(TIN_PRETRAIN_VARIANT)}")
    sub_n = job.get('subset_n')
    if ('steps' in job or 'subset_mode' in job or 'subset_seed' in job or sub_n is not None) and (t != 'train' or ds != 'c10'):
        bad('subset_n / subset_seed / subset_mode / steps are defined for c10 train jobs only')
    if ('steps' in job or 'subset_mode' in job or 'subset_seed' in job) and sub_n is None:
        bad('steps / subset_mode / subset_seed need subset_n')
    init_ps = None                                          # pre-training seed of a Tiny-ImageNet-200 source (X14 transfers)
    if regime.startswith('init:') and ds == 'c10':
        from .config import ARCH_SHORT
        src = regime[5:].split('__')
        if (len(src) != 5 or src[0] != 'ti' or src[1] != ARCH_SHORT[job['arch']] or src[2] != 'scr'
                or src[4] not in TIN_PRETRAIN_VARIANT.values() or not (src[3][:1] == 's' and src[3][1:].isdigit())):
            bad(f"a CIFAR-10 transfer starts from a Tiny-ImageNet-200 pre-training of this architecture "
                f"('init:ti__<arch>__scr__s<seed>__{{{'|'.join(TIN_PRETRAIN_VARIANT.values())}}}'), got {regime!r}")
        init_ps = src[3][1:]
    if job['img_size'] != TRAIN_IMG_SIZE[ds]:
        bad(f'img_size must be {TRAIN_IMG_SIZE[ds]} for {ds} (frozen recipe / dataset definition)')
    want_eval = 'traj' if ds == 'c10' else 'none'
    if t == 'train' and job['eval_profile'] != want_eval:
        bad(f"eval_profile must be {want_eval!r} for {ds} (banks are separate bank jobs)")
    if not isinstance(job['epochs'], int) or job['epochs'] < 1:
        bad('epochs must be a positive integer')
    variant = job.get('variant', 'base')
    iv = job.get('intervention')
    if ti_pretrain:
        # X14: Tiny-ImageNet-200 (all classes), 30 epochs; the variant names the branch (tinstd / tinphoto / tinphotoho)
        if variant != TIN_PRETRAIN_VARIANT[aug] or job['epochs'] != TRAIN_EPOCHS[ds]:
            bad(f"a ti pre-training with aug {aug!r} has variant {TIN_PRETRAIN_VARIANT[aug]!r} and {TRAIN_EPOCHS[ds]} epochs")
    elif sub_n is not None:
        # X13b: step-matched stratified subset (variant dn{n}) or the v1 protocol (first 2,250 images, 8 epochs, v1de); a
        # transfer from a Tiny-ImageNet-200 backbone adds ps{pre-training seed} to the variant
        mode = job.get('subset_mode', 'stratified')
        suffix = f'ps{init_ps}' if init_ps else ''
        if aug != 'base' or iv is not None or job.get('start_ckpt'):
            bad('a subset run is the base recipe on fewer images: no policy / intervention / start_ckpt')
        if job.get('subset_seed', 42) != 42:
            bad('the subset seed is pre-declared as 42 (the same subset for both regimes and every seed)')
        if mode == 'first':
            if sub_n != 2250 or job['epochs'] != 8 or 'steps' in job or variant != 'v1de' + suffix:
                bad(f"the v1 protocol is subset_n 2250, 8 epochs, no `steps`, variant {'v1de' + suffix!r}")
        elif mode == 'stratified':
            if sub_n not in SUBSET_SIZES:
                bad(f'subset_n must be one of {SUBSET_SIZES}')
            if job.get('steps') != STEP_BUDGET or job['epochs'] != step_matched_epochs(sub_n):
                bad(f"a step-matched run needs steps={STEP_BUDGET} and epochs={step_matched_epochs(sub_n)} for n={sub_n}")
            if variant != f'dn{sub_n}{suffix}':
                bad(f"variant must be {f'dn{sub_n}{suffix}'!r}")
        else:
            bad("subset_mode must be 'stratified' or 'first'")
    elif init_ps is not None:
        if aug != 'base' or iv is not None or job.get('start_ckpt') or job['epochs'] != TRAIN_EPOCHS[ds] or variant != f'ps{init_ps}':
            bad(f"a transfer from a Tiny-ImageNet-200 pre-training is the base recipe, {TRAIN_EPOCHS[ds]} epochs, variant 'ps{init_ps}'")
    elif aug != 'base':
        # X10: the frozen recipe plus exactly one named policy; the model id carries the policy as its variant
        if iv is not None or job.get('start_ckpt'):
            bad('a policy run is the base recipe plus the policy: no intervention / start_ckpt')
        if variant != aug:
            bad(f'variant must be the policy name {aug!r}')
        if job['epochs'] != TRAIN_EPOCHS[ds]:
            bad(f'policy runs use the frozen {TRAIN_EPOCHS[ds]} epochs')
    elif variant == 'native':
        # F23 control: the base recipe with the pretrained MobileViT weights fed their native un-normalised input
        if job['arch'] != 'mobilevit' or job['regime'] != 'pre' or ds != 'c10' or iv is not None or job.get('start_ckpt') or job['epochs'] != TRAIN_EPOCHS[ds]:
            bad("variant 'native' is the base recipe, 12 epochs, of the pretrained mobilevit on c10")
    elif iv is not None or job.get('start_ckpt'):
        _validate_intervention(job, bad)
    elif (job['epochs'] != TRAIN_EPOCHS[ds]) == (variant == 'base'):
        bad(f"epochs={job['epochs']} needs a named variant (e.g. 'long60'); 'base' means exactly {TRAIN_EPOCHS[ds]} epochs for {ds}")
    snaps = job.get('snapshots', [])
    if snaps and (variant != 'base' or ds != 'c10' or aug != 'base'):
        bad('snapshots are only defined for the base variant of c10')
    if any((not isinstance(e, int)) or e < 1 or e > job['epochs'] for e in snaps):
        bad(f"snapshots {snaps} must be epochs within 1..{job['epochs']}")
    if job.get('log_traj') and ds != 'c10':
        bad('log_traj (clean / JPEG-q5 trajectory) is defined for c10 only')


def _validate_s08(job):
    jid, t = job.get('job_id'), job['type']

    def bad(msg):
        raise JobSpecError(f'job {jid!r} ({t}): {msg}')
    from .config import ARCH_SHORT
    models = job['models']
    if not isinstance(models, list) or not models or len(set(models)) != len(models):
        bad('models must be a non-empty list of distinct model ids')
    archs = set()
    for m in models:
        p = m.split('__') if isinstance(m, str) else []
        if len(p) != 5 or p[0] != 'c10' or p[2] not in ('pre', 'scr') or p[4] != 'base' or p[1] not in ARCH_SHORT.values() \
                or not (p[3][:1] == 's' and p[3][1:].isdigit()):
            bad(f'{m!r} is not a CIFAR-10 base pre / scr model id (c10__<arch>__<pre|scr>__s<seed>__base)')
        archs.add(p[1])
    if t in ('heatmap', 'repr'):
        if job['arch'] not in ARCH_NAMES:
            bad(f"arch {job['arch']!r} must be one of {sorted(ARCH_NAMES)}")
        if archs != {ARCH_SHORT[job['arch']]}:
            bad(f"models must all be {job['arch']} models, got {sorted(archs)}")
    if t == 'heatmap':
        g = HEATMAP_GRIDS.get(job['grid'])
        if g is None:
            bad(f'grid must be one of {sorted(HEATMAP_GRIDS)}')
        if list(job['eps']) != g['eps'] or job['n_images'] != g['n_images']:
            bad(f"grid {job['grid']!r} uses eps {g['eps']} and {g['n_images']} images")
    if t == 'repr':
        if job['what'] not in REPR_KINDS:
            bad(f'what must be one of {REPR_KINDS}')
        if job['what'] == 'cka_pair':
            regimes = {(m.split('__')[2], m.split('__')[3]) for m in models}
            seeds = {s for _r, s in regimes}
            if len(seeds) < 2 or any((r, s) not in regimes for s in seeds for r in ('pre', 'scr')):
                bad('cka_pair needs the pre and the scr model of at least two seeds')


def _validate_linprobe(job):
    jid = job.get('job_id')

    def bad(msg):
        raise JobSpecError(f'job {jid!r} (linprobe): {msg}')
    if job['arch'] not in ARCH_NAMES:
        bad(f"arch {job['arch']!r} must be one of {sorted(ARCH_NAMES)}")
    ex, seed = job['extractor'], job['seed']
    if ex not in PROBE_EXTRACTORS:
        bad(f'extractor must be one of {PROBE_EXTRACTORS}')
    if ex in ('imnet_raw', 'imnet_raw_native') and seed != 0:
        bad('the raw ImageNet backbone is one deterministic extractor: seed 0')
    if ex == 'imnet_raw_native' and job['arch'] != 'mobilevit':
        bad('imnet_raw_native (the weights on their native un-normalised input) is defined for MobileViT only')
    if ex in ('random', 'ft_pre', 'ft_scr') and seed not in (42, 123, 2026, 0, 1, 2, 3, 4, 5, 6):
        bad('seed must be a core seed')
    if ex.startswith('tin_') and seed not in (42, 123):
        bad('a Tiny-ImageNet-200 backbone exists for the pre-training seeds 42 and 123')


INTERVENTION_KEYS = ('reinit_first', 'reinit_last', 'reinit_only', 'freeze_first', 'lr_mult', 'shrink_perturb',
                     'transplant_from')


def intervention_variant(iv):
    """Model-id variant of an X8 intervention (ARCHITECTURE section 3): reinitF{k}, reinitL{k}, reinitO{i}, freezeF{k},
    lrx{m}, shrink, transplant. Exactly one key per intervention."""
    keys = [k for k in iv if k in INTERVENTION_KEYS]
    if len(keys) != 1 or set(iv) != set(keys):
        raise JobSpecError(f'an intervention has exactly one of {INTERVENTION_KEYS}, got {sorted(iv)}')
    k = keys[0]
    v = iv[k]
    if k == 'reinit_first':
        return f'reinitF{int(v)}'
    if k == 'reinit_last':
        return f'reinitL{int(v)}'
    if k == 'reinit_only':
        return f'reinitO{int(v)}'
    if k == 'freeze_first':
        return f'freezeF{int(v)}'
    if k == 'lr_mult':
        return f"lrx{int(v['mult']) if float(v['mult']).is_integer() else v['mult']}"
    return 'shrink' if k == 'shrink_perturb' else 'transplant'


def _validate_intervention(job, bad):
    """X8 runs: base recipe on CIFAR-10, started from a saved CIFAR-fine-tuned pretrained model, one named intervention."""
    iv = job.get('intervention')
    if job['type'] != 'train' or job['dataset'] != 'c10':
        bad('interventions are defined for c10 train jobs only')
    if not isinstance(iv, dict) or not job.get('start_ckpt'):
        bad('an intervention run needs both `intervention` (dict) and `start_ckpt` (model id)')
    if job['regime'] != 'pre' or job['epochs'] != TRAIN_EPOCHS['c10']:
        bad("intervention runs start from a pretrained model: regime 'pre' and the base 12 epochs")
    from .config import ARCH_SHORT
    sp = job['start_ckpt'].split('__')
    if len(sp) != 5 or sp[0] != 'c10' or sp[1] != ARCH_SHORT[job['arch']] or sp[2] != 'pre' or sp[3] != f's{job["seed"]}':
        bad(f"start_ckpt {job['start_ckpt']!r} must be the c10 pretrained model of the same arch and seed")
    try:
        want = intervention_variant(iv)
    except JobSpecError as e:
        bad(str(e))
    if job.get('variant') != want:
        bad(f"variant must be {want!r} for intervention {iv}")
    if 'transplant_from' in iv:
        d = str(iv['transplant_from'].get('model', '')).split('__')
        if len(d) != 5 or d[0] != 'c10' or d[1] != ARCH_SHORT[job['arch']] or d[2] != 'scr' or d[3] != f's{job["seed"]}':
            bad("transplant_from needs {'first': k, 'model': <c10 scratch model of the same arch and seed>}")


def _validate_layerwise(job):
    jid, t = job.get('job_id'), job['type']

    def bad(msg):
        raise JobSpecError(f'job {jid!r} ({t}): {msg}')
    from .config import ARCH_SHORT
    if job['arch'] not in ARCH_NAMES:
        bad(f"arch {job['arch']!r} must be one of {sorted(ARCH_NAMES)}")

    def c10_model(m, regimes):
        p = m.split('__') if isinstance(m, str) else []
        return len(p) == 5 and p[0] == 'c10' and p[1] == ARCH_SHORT[job['arch']] and p[2] in regimes
    if t == 'stitch':
        if job['front'] == 'imagenet_native' and job['arch'] != 'mobilevit':
            bad("front 'imagenet_native' (the weights' un-normalised input, F23) is defined for mobilevit only")
        if job['front'] not in ('imagenet', 'imagenet_native') and not c10_model(job['front'], ('pre', 'scr')):
            bad("front must be 'imagenet' / 'imagenet_native' (raw backbone) or a c10 pre / scr model id of this arch")
        if not c10_model(job['back'], ('pre', 'scr')):
            bad('back must be a c10 pre / scr model id of this arch')
        if not isinstance(job['cut'], int) or not 1 <= job['cut'] <= STAGE_COUNT[job['arch']] - 1:
            bad(f"cut must be an integer in 1..{STAGE_COUNT[job['arch']] - 1}")
        if job['epochs'] != 2:
            bad('the stitch layer trains for 2 epochs (X8c)')
    elif t == 'probe_layers':
        if job['what'] not in PROBE_KINDS:
            bad(f'what must be one of {sorted(PROBE_KINDS)}')
        if not job['models'] or not all(m in ('imagenet', 'imagenet_native') or c10_model(m, ('pre', 'scr')) for m in job['models']):
            bad("models must be 'imagenet' / 'imagenet_native' or c10 pre / scr model ids of this arch")
        if 'imagenet_native' in job['models'] and job['arch'] != 'mobilevit':
            bad("'imagenet_native' (F23) is defined for mobilevit only")
        if not isinstance(job['n_images'], int) or job['n_images'] < 10:
            bad('n_images must be an integer >= 10')
    else:
        if job['seed'] not in (42, 123, 2026, 0, 1, 2, 3, 4, 5, 6):
            bad('seed must be a core seed')
        if job.get('epochs', 12) != 12:
            bad('cka_ft fine-tunes for the full 12 epochs (X8f)')


STAGE_COUNT = {'mobilenetv3': 13, 'shufflenetv2': 5, 'mobilevit': 7}       # = len(models.stages) (tested)
PROBE_KINDS = {'rdelta', 'cka_jpeg', 'gratings', 'band'}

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
                or parts[2] not in ('pre', 'scr', 'tinA', 'stch', *TIN_PRETRAIN_VARIANT.values()) or not (parts[3].startswith('s') and parts[3][1:].isdigit())):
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


def stitch_model_id(arch, front, back, cut):
    """Model id of a stitched network (X8c): c10__<arch>__stch__s<back seed>__F<front>B<back>c<cut>, where a donor is written
    <regime><seed> (pre42, scr123) and the raw ImageNet backbone is `raw`."""
    from .config import ARCH_SHORT

    def tag(m):
        if m == 'imagenet':
            return 'raw'
        if m == 'imagenet_native':
            return 'rawn'
        p = m.split('__')
        return f'{p[2]}{p[3][1:]}'
    return f"c10__{ARCH_SHORT[arch]}__stch__{back.split('__')[3]}__F{tag(front)}B{tag(back)}c{cut}"
