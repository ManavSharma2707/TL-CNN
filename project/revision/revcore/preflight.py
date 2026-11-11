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


def _tin():
    from .data import tin_layout
    return tin_layout()


def _food():
    from .data import food101_layout
    return food101_layout()[0]


def _gtsrb():
    from .data import gtsrb_tables
    return gtsrb_tables()[0]


def _exdark():
    from .data import exdark_image_index
    return f'{len(exdark_image_index())} images'


def _imageclasslist():
    from .data import _unique_dir
    return _unique_dir(config.find_input('imageclasslist'), 'imageclasslist.txt', 'ExDark annotation list')


def _stl10():
    """STL-10 with class labels: the binary release (test_X.bin + test_y.bin) is the expected copy; the
    loader also accepts class folders / flat PNGs with a label file, but a copy without any labels
    (e.g. images only) fails here, in the first minute, instead of after the earlier jobs."""
    from .data import _walk_find
    root = config.find_input('stl10')
    bins = _walk_find(root, 'test_X.bin')
    if bins and os.path.exists(os.path.join(bins[0], 'test_y.bin')):
        return f'{root} (binary release with labels)'
    if any(r for r, _d, fs in os.walk(root) if any(q.lower().startswith('test') for q in r.split(os.sep))
           and os.path.basename(r).lower() in ('airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey',
                                               'ship', 'truck')):
        return f'{root} (class folders)'
    raise config.InputNotFound(f'STL-10 under {root} has no test labels (need test_X.bin + test_y.bin, or test*/<class>/ '
                               f'folders); top level: {sorted(os.listdir(root))[:10]}')


def _weights(archs):
    def resolve():
        if config.SMOKE:
            return 'SMOKE: random stand-in weights'
        from .models import find_weights_file, weights_filename
        missing = [weights_filename(a) for a in archs if not find_weights_file(a)]
        if missing:
            raise config.InputNotFound(f'missing {missing}')
        return f'{len(archs)} files'
    return resolve


def _models(ids):
    def resolve():
        if config.SMOKE:
            return 'SMOKE: missing checkpoints become announced random stand-ins'
        from .evalbank import missing_checkpoints
        missing = missing_checkpoints(ids)
        if missing:
            raise config.InputNotFound(f'{len(missing)} of {len(ids)} checkpoints not found, e.g. {missing[:3]}')
        return f'{len(ids)} checkpoints'
    return resolve


def _cifar10c():
    from .data import cifar10c_dir
    return cifar10c_dir()


def _single(fragment, aliases=()):
    def resolve():
        return config.find_input(fragment, aliases=aliases)
    return resolve


def _cache_has(group, cond_ids):
    """The cache dataset `tlcnn-cache-<group>` holding a complete (npz + json) file for every condition."""
    def resolve():
        root = config.find_cache(group)
        names = set(os.listdir(root))
        miss = [c for c in cond_ids if f'{c}.npz' not in names or f'{c}.json' not in names]
        if miss:
            raise config.InputNotFound(f'{root} lacks {len(miss)} of {len(cond_ids)} cached conditions, e.g. {miss[:3]}')
        return f'{root} ({len(cond_ids)} conditions)'
    return resolve


def _ext_index():
    root = config.find_cache('ext', must_contain='exdark4_index.csv')
    return os.path.join(root, 'exdark4_index.csv')


def _xfer_eval(prefix):
    from . import xfer
    return xfer.check_eval_inputs(prefix)


def _produced_models(jobs):
    """Model ids that train / pretrain jobs of the same manifest create (they need no checkpoint input)."""
    from .jobs import model_id as mk_model_id
    from .trainjobs import regime_code
    out = set()
    for j in jobs:
        if j['type'] in ('train', 'pretrain'):
            out.add(mk_model_id(j['dataset'], j['arch'], regime_code(j.get('regime', 'scr')), j['seed'],
                                j.get('variant', 'base')))
        elif j['type'] == 'import_ckpt':
            out.update(mk_model_id('c10', j['arch'], r, j['seed'], 'base') for r in ('pre', 'scr'))
        elif j['type'] == 'stitch':
            from .jobs import stitch_model_id
            out.add(stitch_model_id(j['arch'], j['front'], j['back'], j['cut']))
        elif j['type'] == 'cka_ft':
            out.add(mk_model_id('c10', j['arch'], 'pre', j['seed'], 'jpegft'))
    return out


LAYERWISE_TYPES = ('stitch', 'probe_layers', 'cka_ft', 'linprobe', 'heatmap', 'cue_conflict', 'repr')


def _layerwise_inputs(jobs):
    """(model ids whose checkpoints the S05 job types read, architectures needing the raw ImageNet weights)."""
    from .jobs import model_id as mk_model_id
    need, raw = set(), set()
    for j in jobs:
        t = j['type']
        if t == 'train' and j.get('start_ckpt'):
            need.add(j['start_ckpt'])
            need.add((j.get('intervention') or {}).get('transplant_from', {}).get('model', ''))
        elif t == 'stitch':
            need.add(j['back'])
            (raw.add(j['arch']) if j['front'] in ('imagenet', 'imagenet_native') else need.add(j['front']))
        elif t == 'probe_layers':
            for m in j['models']:
                (raw.add(j['arch']) if m in ('imagenet', 'imagenet_native') else need.add(m))
        elif t == 'cka_ft':
            need.add(mk_model_id('c10', j['arch'], 'pre', j['seed'], 'base'))
        elif t in ('heatmap', 'cue_conflict', 'repr'):
            need.update(j['models'])
        elif t == 'linprobe':
            ex = j['extractor']
            if ex in ('imnet_raw', 'imnet_raw_native'):
                raw.add(j['arch'])
            elif ex in ('ft_pre', 'ft_scr'):
                need.add(mk_model_id('c10', j['arch'], ex[3:], j['seed'], 'base'))
            elif ex.startswith('tin_'):
                from .linprobe import TIN_EXTRACTORS
                need.add(mk_model_id('ti', j['arch'], 'scr', j['seed'], TIN_EXTRACTORS[ex]))
    return sorted(need - {''} - _produced_models(jobs)), sorted(raw)


def _ext_has(files):
    def resolve():
        root = config.find_cache('ext')
        miss = [f for f in files if not os.path.exists(os.path.join(root, f))]
        if miss:
            raise config.InputNotFound(f'{root} lacks {miss}')
        return root
    return resolve


def _xfer_requirements(jobs):
    """Data inputs of the transfer-dataset jobs (X6): the ext cache indices, the image datasets, and for the
    evaluation of tb / ti also Tiny-ImageNet-C."""
    ds = set()
    for j in jobs:
        if j['type'] in ('train', 'pretrain') and j['dataset'] != 'c10':
            ds.add(j['dataset'])
        if j['type'] == 'bank' and not j['models'][0].startswith('c10__'):
            ds.add(j['models'][0].split('__')[0])
    if not ds:
        return []
    reqs = []
    banks = {j['models'][0].split('__')[0] for j in jobs if j['type'] == 'bank'}
    ext_files = []
    if 'gt' in ds:
        ext_files += ['gtsrb_index.csv'] + (['cstyle/gtsrb/index.csv'] if 'gt' in banks else [])
    if 'fd' in ds:
        ext_files += ['food_disjoint_index.csv'] + (['cstyle/food/index.csv'] if 'fd' in banks else [])
    if ds & {'ta', 'tb'}:                       # the all-class `ti` set needs no split file
        ext_files += ['tin_split.json']
    if not config.SMOKE and ext_files:
        reqs.append((f'tlcnn-cache-ext (holds {", ".join(ext_files)})', _ext_has(ext_files),
                     'R01b pieces (R01c-R01g) merged by the publisher, published as a dataset'))
    if 'gt' in ds:
        reqs.append(('gtsrb (holds Train.csv, Test.csv)', _gtsrb, 'public GTSRB dataset'))
    if 'fd' in ds:
        reqs.append(('food-101 (holds meta/classes.txt and images/)', _food, 'public Food-101 dataset'))
    if ds & {'ta', 'tb', 'ti'}:
        reqs.append(('tiny-imagenet (holds wnids.txt)', _tin, 'public Tiny-ImageNet dataset'))
    if banks & {'tb', 'ti'} and not config.SMOKE:
        reqs.append(('tiny-imagenet-c', _single('tiny-imagenet-c'), 'public Tiny-ImageNet-C dataset'))
    if not config.SMOKE:
        for p in sorted(banks - {'c10'}):              # every evaluation input of the banks, before any training starts
            reqs.append((f'evaluation inputs of {p} (test files, cached C-style / Tiny-ImageNet-C cells)',
                         (lambda p=p: _xfer_eval(p)), 'the datasets above'))
    return reqs


def _bank_requirements(jobs):
    """Data inputs of `bank` jobs: checkpoints of the models, CIFAR-10 (and -C), the bitstream / array
    caches, the OOD sets and ExDark, as far as the profiles' conditions need them."""
    from . import evalbank
    from .conditions import get as get_cond
    from .jobs import model_id as mk_model_id
    reqs = []
    bank_jobs = [j for j in jobs if j['type'] == 'bank']
    ids = sorted({m for j in bank_jobs for m in j['models']} - _produced_models(jobs))
    if ids:
        reqs.append((f'model checkpoints ({len(ids)}) <model_id>.pt', _models(ids),
                     'training notebook outputs (R02a/b/c, R04-R07), published as datasets'))
    c10_bank = [j for j in bank_jobs if j['models'][0].startswith('c10__')]
    if c10_bank:
        reqs.append(('cifar10 (folder name contains cifar-10 / cifar10, holds cifar-10-batches-py)', _cifar10,
                     'public CIFAR-10 dataset'))
    bank_jobs = c10_bank
    if config.SMOKE or not bank_jobs:
        return reqs          # smoke evaluates only the conditions that need no external data (D-040)
    conds = sorted({c for j in bank_jobs for c in evalbank.profile_conditions(j['profile'], include_optional=True)})
    fam = {get_cond(c).family for c in conds}
    if 'c10c' in fam:
        reqs.append(('cifar-10-c (holds <corruption>.npy + labels.npy)', _cifar10c, 'public CIFAR-10-C dataset'))
    c10_ids = [c for c in conds if get_cond(c).cache == 'c10']
    if c10_ids:
        reqs.append(('tlcnn-cache-c10 (bitstreams, C-bar, CIFAR-10.1)', _cache_has('c10', c10_ids),
                     'R01a output, published as a dataset'))
    if 'ood' in fam:
        reqs += [('cifar-100', _single('cifar-100', ('cifar100',)), 'public CIFAR-100 dataset'),
                 ('svhn', _single('svhn'), 'SVHN dataset'), ('dtd', _single('dtd'), 'DTD dataset')]
    if 'exdark' in fam:
        reqs += [('tlcnn-cache-ext (holds exdark4_index.csv)', _ext_index, 'R01b output, published as a dataset'),
                 ('exdark images', _exdark, 'public ExDark dataset')]
    return reqs


def _a01_bank(arch, conds, ext_conds=()):
    """The logit-bank files `<...>/bank/<arch>/<cond>.npz` of every condition the a01 jobs of this architecture read
    (`ext_conds`: the conditions that only the 10 ext5 models of the extended bank have)."""
    def resolve():
        from .evalbank import input_bank_files, _model_list_of
        found = input_bank_files()
        miss = [c for c in list(conds) + list(ext_conds) if (arch, c) not in found]
        if miss:
            raise config.InputNotFound(f'the bank of {arch} lacks {len(miss)} of {len(conds) + len(ext_conds)} condition files, e.g. {miss[:4]}')
        out = []
        for group, want in ((conds, 20), (ext_conds, 10)):
            if group:
                models = _model_list_of(found[(arch, sorted(group)[0])])
                if not models or len(models) != want:
                    raise config.InputNotFound(f'the bank of {arch} holds {len(models or [])} models in {sorted(group)[0]}, expected {want}')
                out.append(f'{len(group)} files x {len(models)} models')
        return f'{arch}: ' + ', '.join(out)
    return resolve


def _a01_requirements(jobs):
    from . import a01jobs, a02jobs, a03jobs, a04jobs
    need, need_ext, exdark = {}, {}, False
    contrast = []
    for j in jobs:
        if j['type'] != 'a01':
            continue
        if j['what'] in a04jobs.WHATS:
            contrast.append(j)
            continue
        if j['what'] in a03jobs.WHATS:
            need.setdefault(j['arch'], set()).update(a03jobs.conditions() + ['clean_val'])
            if j['arch'] == 'mobilenetv3':
                need[j['arch']].update(a01jobs.evalbank.MCDROP_PREFIX + c for c in a03jobs.mcdrop_conditions())
            continue
        if j['what'] in a02jobs.WHATS:
            if j['what'] == 'lowlight':
                core_c, ext_c = a02jobs.lowlight_conditions()
                need.setdefault(j['arch'], set()).update(core_c + [a02jobs.exdark_condition()])
                need_ext.setdefault(j['arch'], set()).update(ext_c)
                exdark = True
            else:
                kind, conds = a02jobs.all_conditions(j['what'])
                (need if kind == 'core' else need_ext).setdefault(j['arch'], set()).update(conds)
            continue
        conds = {'cells': a01jobs.cells_conditions, 'hboot': a01jobs.unit_conditions,
                 'ood': lambda: ['clean_test'] + a01jobs.OOD_SOURCES}[j['what']]()
        need.setdefault(j['arch'], set()).update(conds)
    reqs = [(f'logit bank of {arch} (bank/{arch}/<cond_id>.npz, core 20 models' + (', ext5 10 models' if need_ext.get(arch) else '') + ')',
             _a01_bank(arch, sorted(need.get(arch, ())), sorted(need_ext.get(arch, ()))),
             'the R03 bank notebooks of this architecture (core: R03a / R03b / R03c shard 1; ext: R03a / R03b / R03c shard 2), '
             'published as datasets')
            for arch in sorted(set(need) | set(need_ext))]
    if exdark:
        reqs.append(('tlcnn-cache-ext (holds exdark4_index.csv)', _ext_index, 'R01b output, published as a dataset'))
    banked = {(j['arch']) for j in jobs if j['type'] == 'bank'}                          # banks produced by this notebook itself are not inputs
    for j in contrast:
        if j['arch'] in banked:
            continue
        reqs.append((f'logit banks for the contrast job {j["job_id"]} ({len(a04jobs.spec_models(j))} models, {len(a04jobs.spec_conditions(j))} conditions of {j["arch"]})',
                     (lambda jj=j: a04jobs.check_inputs(jj)), 'the output datasets of the notebooks that trained / banked these models (see the notebook header)'))
    return reqs


def _cache_requirements(jobs):
    """Data inputs of build_cache jobs (R01a / R01b)."""
    reqs = []
    caches = {j['cache'] for j in jobs if j['type'] == 'build_cache'}
    subsets = {j.get('subset') for j in jobs if j['type'] == 'build_cache' and j['cache'] == 'ext_cstyle'}
    if caches & {'c10_jpeg', 'c10_codecs', 'c10_cbar'}:
        reqs.append(('cifar10 (folder name contains cifar-10 / cifar10, holds cifar-10-batches-py)', _cifar10,
                     'public CIFAR-10 dataset'))
    if 'ext_tin_split' in caches:
        reqs.append(('tiny-imagenet (holds wnids.txt)', _tin, 'public Tiny-ImageNet dataset'))
    if 'ext_food' in caches or 'food' in subsets:
        reqs.append(('food-101 (holds meta/classes.txt and images/)', _food, 'public Food-101 dataset'))
    if 'ext_gtsrb' in caches or 'gtsrb' in subsets:
        reqs.append(('gtsrb (holds Train.csv, Test.csv)', _gtsrb, 'public GTSRB dataset'))
    if 'ext_exdark' in caches:
        reqs.append(('exdark images', _exdark, 'public ExDark dataset'))
        reqs.append(('imageclasslist (holds imageclasslist.txt)', _imageclasslist,
                     'small annotation dataset (official ExDark list)'))
    if 'ext_style' in caches:
        reqs.append(('stl10', _stl10, 'public STL-10 dataset'))
    return reqs


def requirements_for_jobs(jobs):
    """List of (name, resolver, producer) needed by a job list."""
    reqs = []
    types = {j['type'] for j in jobs}
    c10_train = any(j['type'] == 'train' and j['dataset'] == 'c10' for j in jobs)
    if types & {'gate_eval', 'gate_train', 'timing', 'import_ckpt', *LAYERWISE_TYPES} or c10_train:
        reqs.append(('cifar10 (folder name contains cifar-10 / cifar10, holds cifar-10-batches-py)',
                     _cifar10, 'public CIFAR-10 dataset'))
    if any(j['type'] == 'train' and j.get('aug') == 'pixmix' for j in jobs) and not config.SMOKE:
        reqs.append(('tlcnn-cache-c10 (holds the fractal images fractals_ifs128.npz for PixMix)',
                     _cache_has('c10', ['fractals_ifs128']), 'R01a output, published as a dataset'))
    if any(j['type'] == 'linprobe' for j in jobs) and not config.SMOKE:
        from .conditions import get as get_cond
        from .linprobe import PROBE_TEST_CONDS
        reqs.append(('tlcnn-cache-c10 (holds the JPEG caches of the linear probe)',
                     _cache_has('c10', [c for c in PROBE_TEST_CONDS if get_cond(c).cache == 'c10']),
                     'R01a output, published as a dataset'))
    if any(j['type'] == 'cue_conflict' for j in jobs) and not config.SMOKE:
        reqs.append(('tlcnn-cache-ext (holds style_pool.npz and the AdaIN weights)',
                     _ext_has(['style_pool.npz', 'adain/vgg_normalised.pth', 'adain/decoder.pth']),
                     'R01c output (STL-10 style pool, AdaIN weights), merged into the ext cache dataset'))
    xr = _xfer_requirements(jobs)
    have = {r[0] for r in reqs}
    reqs += [r for r in xr if r[0] not in have]
    init_src = sorted({j['regime'].split(':', 1)[1] for j in jobs if j['type'] == 'train' and
                       str(j.get('regime', '')).startswith('init:')} - _produced_models(jobs))
    if init_src:
        reqs.append((f'pre-training checkpoints ({len(init_src)}) <model_id>.pt', _models(init_src),
                     'the pre-training notebook output (R05a), published as a dataset'))
    lw_ids, lw_raw = _layerwise_inputs(jobs)
    if lw_ids:
        reqs.append((f'checkpoints of the starting / donor models ({len(lw_ids)}) <model_id>.pt', _models(lw_ids),
                     'the X1 training outputs (R02a/b/c; the phase0 seeds are imported there), published as datasets'))
    if 'bank' in types:
        bank_reqs = _bank_requirements(jobs)
        have = {r[0] for r in reqs}
        reqs += [r for r in bank_reqs if r[0] not in have]
    reqs += _cache_requirements(jobs)
    if 'a01' in types and not config.SMOKE:
        reqs += _a01_requirements(jobs)
    pre_archs = sorted({j['arch'] for j in jobs if j['type'] == 'train' and j['regime'] == 'pre' and not j.get('start_ckpt')}
                       | set(lw_raw))
    if pre_archs:
        reqs.append(('tlcnn-weights (holds imagenet__<arch>.pt)', _weights(pre_archs),
                     'R00 output (weights/), published as a dataset'))
    from .jobs import phase0_ckpt_name
    ck = sorted({j['ckpt_name'] for j in jobs if j['type'] == 'gate_eval'} |
                {phase0_ckpt_name(j['arch'], r, j['seed']) for j in jobs if j['type'] == 'import_ckpt'
                 for r in ('pretrained', 'scratch')})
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
