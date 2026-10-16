"""Evaluation-condition registry (CONDITIONS.md is the specification of this file).

Every evaluation input is a `Condition` with a stable `cond_id`. The registry is the only
place conditions are defined; profiles are named lists of cond_ids. `make_dataset` (S03)
turns a condition into batches; this module only describes them.
"""
from dataclasses import dataclass, field

from .config import CIFAR10C_CORRUPTIONS

# ------------------------------------------------------------------------------ grids
QFULL = list(range(1, 31)) + list(range(35, 101, 5))          # 44 levels
QSUB = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 90]                # 11 levels
QXFER = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 90]           # section 6
LL_B = [1.00, 0.60, 0.40, 0.25, 0.15, 0.08]
LL_S = [0.00, 0.03, 0.06, 0.10, 0.15]
PG_B = [0.40, 0.25, 0.15, 0.08]
PG_A = [1000, 300, 100]
PG_G = [0, 1]
LP_R = [2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64]
MJPEG_QV = [2, 4, 8, 12, 16, 20, 24, 31]
MJPEG_QV_EXTRA = [40, 60, 90, 120]                           # only if F2 confirms bpp keeps falling
WEBP_Q = [0, 5, 10, 20, 30, 50, 75, 90]
CRF = [18, 24, 30, 36, 42, 48, 51]
CBAR_CORRUPTIONS = ['blue_noise_sample', 'brownish_noise', 'checkerboard_cutout',
                    'circular_motion_blur', 'inverse_sparkles', 'lines', 'pinch_and_twirl',
                    'ripple', 'sparkles', 'transverse_chromatic_abberation']
CSTYLE_CORRUPTIONS = ['gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
                      'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
                      'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression']
XFER_PREFIXES = {'gt': 'GTSRB', 'fd': 'Food-disjoint', 'tb': 'Tiny-IN-B', 'ti': 'Tiny-IN-200'}
XFER_WEBP = [0, 10, 30, 75]
XFER_MJPEG = [2, 12, 24, 31]
XFER_PG = [(0.25, 300), (0.25, 100), (0.08, 300), (0.08, 100)]   # x G in {0,1} -> 8 cells


def q3(q):
    return f'{int(q):03d}'


def ll_id(b, s):
    return f'll_add_b{b:.2f}_n{s:.2f}'


def pg_id(b, a, g):
    return f'll_pg_b{b:.2f}_a{int(a)}_g{int(g)}'


@dataclass(frozen=True)
class Condition:
    cond_id: str
    family: str
    params: dict = field(default_factory=dict, compare=False, hash=False)
    source: str = 'cifar10'
    n_images: int = 10000
    resolution_encoded: int = 0          # codec conditions: side of the encoded image, else 0
    label_space: str = 'c10'
    kind: str = 'on_the_fly'             # cached_bitstream | cached_array | on_the_fly | external
    cache: str = ''                      # '' | 'c10' | 'ext' (cache group holding it)
    optional: bool = False               # built only when a pre-registered finding allows (F2)


CONDITIONS = {}


def _add(c):
    if c.cond_id in CONDITIONS:
        raise ValueError(f'duplicate cond_id {c.cond_id}')
    CONDITIONS[c.cond_id] = c


def _build():
    # --- section 1: clean and standard sets
    _add(Condition('clean_test', 'clean', {}, 'cifar10', 10000, kind='on_the_fly'))
    _add(Condition('clean_val', 'clean', {}, 'cifar10', 5000, kind='on_the_fly'))
    for c in CIFAR10C_CORRUPTIONS:
        for s in range(1, 6):
            _add(Condition(f'c10c_{c}_s{s}', 'c10c', {'corruption': c, 'severity': s}, 'cifar-10-c',
                           kind='external'))
    _add(Condition('mblur9', 'mblur', {'kernel': 9}, 'cifar10', kind='on_the_fly'))
    _add(Condition('c101', 'c101', {'version': 'v6'}, 'cifar10.1', 2000, kind='cached_array', cache='c10'))
    for c in CBAR_CORRUPTIONS:
        for s in range(1, 6):
            _add(Condition(f'cbar_{c}_s{s}', 'cbar', {'corruption': c, 'severity': s}, 'cifar10-c-bar',
                           kind='cached_array', cache='c10'))
    _add(Condition('ood_c100', 'ood', {'set': 'cifar100'}, 'cifar-100', 10000, label_space='ood', kind='external'))
    _add(Condition('ood_svhn', 'ood', {'set': 'svhn'}, 'svhn', 26032, label_space='ood', kind='external'))
    _add(Condition('ood_dtd', 'ood', {'set': 'dtd'}, 'dtd', 5640, label_space='ood', kind='external'))
    _add(Condition('exdark4', 'exdark', {'classes': ['Boat', 'Car', 'Cat', 'Dog']}, 'exdark', 2853,
                   label_space='c10_masked4', kind='external', cache='ext'))

    # --- section 2: JPEG (Pillow / OpenCV)
    for q in QFULL:
        _add(Condition(f'jpeg128_pil420_q{q3(q)}', 'jpeg', {'lib': 'pil', 'subsampling': '420', 'quality': q},
                       resolution_encoded=128, kind='cached_bitstream', cache='c10'))
        _add(Condition(f'jpeg32_pil420_q{q3(q)}', 'jpeg', {'lib': 'pil', 'subsampling': '420', 'quality': q},
                       resolution_encoded=32, kind='cached_bitstream', cache='c10'))
    for q in QSUB:
        _add(Condition(f'jpeg128_pil444_q{q3(q)}', 'jpeg', {'lib': 'pil', 'subsampling': '444', 'quality': q},
                       resolution_encoded=128, kind='cached_bitstream', cache='c10'))
        _add(Condition(f'jpeg128_cv2_q{q3(q)}', 'jpeg', {'lib': 'cv2', 'subsampling': '420', 'quality': q},
                       resolution_encoded=128, kind='cached_bitstream', cache='c10'))

    # --- section 3: other codecs
    for res in (128, 32):
        for qv in MJPEG_QV + MJPEG_QV_EXTRA:
            _add(Condition(f'mjpeg{res}_qv{qv:02d}', 'mjpeg', {'qscale': qv}, resolution_encoded=res,
                           kind='cached_bitstream', cache='c10', optional=qv in MJPEG_QV_EXTRA))
        for q in WEBP_Q:
            _add(Condition(f'webp{res}_q{q3(q)}', 'webp', {'quality': q, 'method': 4}, resolution_encoded=res,
                           kind='cached_bitstream', cache='c10'))
        for crf in CRF:
            _add(Condition(f'x264{res}_crf{crf}', 'x264', {'crf': crf}, resolution_encoded=res,
                           kind='cached_bitstream', cache='c10'))
            _add(Condition(f'x265{res}_crf{crf}', 'x265', {'crf': crf}, resolution_encoded=res,
                           kind='cached_bitstream', cache='c10'))

    # --- section 4: low-light
    for b in LL_B:
        for s in LL_S:
            _add(Condition(ll_id(b, s), 'll_add', {'brightness': b, 'sigma': s}, kind='on_the_fly'))
    for b in PG_B:
        for a in PG_A:
            for g in PG_G:
                _add(Condition(pg_id(b, a, g), 'll_pg', {'brightness': b, 'photons': a, 'gain': g, 'read_sigma': 0.01},
                               kind='on_the_fly'))

    # --- section 5: frequency probes
    for r in LP_R:
        _add(Condition(f'lp_r{r:02d}', 'lp', {'radius': r}, kind='on_the_fly'))
        _add(Condition(f'hp_r{r:02d}', 'hp', {'radius': r}, kind='on_the_fly'))

    # --- section 6: transfer datasets (n_images is set by the dataset at run time; 0 = dataset-dependent)
    for p, name in XFER_PREFIXES.items():
        src = name.lower()
        _add(Condition(f'{p}clean', 'xfer_clean', {'prefix': p}, src, 0, label_space=p, kind='external'))
        for q in QXFER:
            _add(Condition(f'{p}jpegN_q{q3(q)}', 'xfer_jpegN', {'prefix': p, 'quality': q}, src, 0,
                           label_space=p, kind='external'))
            if p in ('gt', 'tb', 'ti'):
                _add(Condition(f'{p}jpegR_q{q3(q)}', 'xfer_jpegR', {'prefix': p, 'quality': q}, src, 0,
                               label_space=p, kind='external'))
        for q in XFER_WEBP:
            _add(Condition(f'{p}webpN_q{q3(q)}', 'xfer_webpN', {'prefix': p, 'quality': q}, src, 0,
                           label_space=p, kind='external'))
        for qv in XFER_MJPEG:
            _add(Condition(f'{p}mjpegN_qv{qv:02d}', 'xfer_mjpegN', {'prefix': p, 'qscale': qv}, src, 0,
                           label_space=p, kind='external'))
        for b in LL_B:
            for s in LL_S:
                _add(Condition(f'{p}{ll_id(b, s)}', 'xfer_ll_add', {'prefix': p, 'brightness': b, 'sigma': s},
                               src, 0, label_space=p, kind='on_the_fly'))
        for b, a in XFER_PG:
            for g in PG_G:
                _add(Condition(f'{p}{pg_id(b, a, g)}', 'xfer_ll_pg', {'prefix': p, 'brightness': b, 'photons': a, 'gain': g},
                               src, 0, label_space=p, kind='on_the_fly'))
        if p in ('gt', 'fd'):
            for c in CSTYLE_CORRUPTIONS:
                for s in range(1, 6):
                    _add(Condition(f'{p}cstyle_{c}_s{s}', 'cstyle', {'prefix': p, 'corruption': c, 'severity': s},
                                   src, 1000, label_space=p, kind='cached_array', cache='ext'))
        else:
            for c in CSTYLE_CORRUPTIONS:
                for s in range(1, 6):
                    _add(Condition(f'{p}tinc_{c}_s{s}', 'tinc', {'prefix': p, 'corruption': c, 'severity': s},
                                   'tiny-imagenet-c', 0, label_space=p, kind='external'))


_build()


# ---------------------------------------------------------------------------- profiles
def _ids(pred):
    return [c for c, v in CONDITIONS.items() if pred(v)]


def _fam(*fams, **kw):
    def pred(c):
        return c.family in fams and all(c.params.get(k) == v for k, v in kw.items())
    return pred


def _build_profiles():
    P = {}
    c10c = [f'c10c_{c}_s{s}' for c in CIFAR10C_CORRUPTIONS for s in range(1, 6)]
    jpeg128 = [f'jpeg128_pil420_q{q3(q)}' for q in QFULL]
    ll_add = [ll_id(b, s) for b in LL_B for s in LL_S]
    lp = [f'lp_r{r:02d}' for r in LP_R]
    hp = [f'hp_r{r:02d}' for r in LP_R]
    cbar = [f'cbar_{c}_s{s}' for c in CBAR_CORRUPTIONS for s in range(1, 6)]
    ood = ['ood_c100', 'ood_svhn', 'ood_dtd']
    P['core'] = (['clean_test', 'clean_val'] + c10c + ['mblur9'] + jpeg128 + ll_add + lp + hp
                 + ood + ['c101', 'exdark4'])
    ext = ([f'jpeg32_pil420_q{q3(q)}' for q in QFULL]
           + [f'jpeg128_pil444_q{q3(q)}' for q in QSUB] + [f'jpeg128_cv2_q{q3(q)}' for q in QSUB]
           + _ids(lambda c: c.family in ('mjpeg', 'webp', 'x264', 'x265') and not c.optional)
           + [pg_id(b, a, g) for b in PG_B for a in PG_A for g in PG_G] + cbar)
    P['extended'] = ext
    P['extended_f2'] = _ids(lambda c: c.family == 'mjpeg' and c.optional)      # added iff F2 confirms
    P['mcdrop'] = (['clean_test', 'clean_val'] + [f'c10c_{c}_s2' for c in CIFAR10C_CORRUPTIONS]
                   + [f'c10c_{c}_s4' for c in CIFAR10C_CORRUPTIONS]
                   + ['jpeg128_pil420_q005', ll_id(0.25, 0.06), ll_id(0.08, 0.0)])
    P['aug'] = (['clean_test', 'clean_val'] + c10c + cbar + ['c101'] + jpeg128
                + [f'webp128_q{q3(q)}' for q in WEBP_Q] + ll_add + lp + ood)
    P['ladder'] = (['clean_test', 'clean_val'] + [f'jpeg128_pil420_q{q3(q)}' for q in (3, 5, 8, 10, 20, 50)]
                   + ['jpeg32_pil420_q005'] + [f'c10c_{c}_s3' for c in CIFAR10C_CORRUPTIONS]
                   + [ll_id(0.25, 0.06), ll_id(0.08, 0.0)])
    P['stitch'] = (['clean_test'] + [f'jpeg128_pil420_q{q3(q)}' for q in (3, 5, 8, 10)]
                   + ['c10c_gaussian_noise_s3', ll_id(0.25, 0.06)])
    P['traj'] = ['clean_test', 'jpeg128_pil420_q005']
    P['dataeff'] = ['clean_test', 'clean_val', 'jpeg128_pil420_q005', 'jpeg128_pil420_q010']
    for p in XFER_PREFIXES:
        P[f'xfer_{p}'] = _ids(lambda c, p=p: c.params.get('prefix') == p)
    P['xfer'] = P['xfer_gt'] + P['xfer_fd']
    P['tin'] = P['xfer_tb'] + P['xfer_ti']
    return P


PROFILES = _build_profiles()


def profile(name, include_optional=False):
    """cond_ids of a profile. `extended` excludes the F2-gated MJPEG levels unless
    include_optional (then `extended_f2` is appended)."""
    ids = list(PROFILES[name])
    if name == 'extended' and include_optional:
        ids += PROFILES['extended_f2']
    return ids


def get(cond_id):
    return CONDITIONS[cond_id]


def cache_conditions(group, family=None):
    """All registry conditions stored in cache group `group` ('c10' or 'ext')."""
    return [c for c in CONDITIONS.values() if c.cache == group and (family is None or c.family == family)]
