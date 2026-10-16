"""Registry and profiles (CONDITIONS.md): every id builds, profiles reference existing ids,
and the counts quoted in CONDITIONS.md hold."""
import re

from revcore import conditions as C
from revcore.config import CIFAR10C_CORRUPTIONS


def count(prefix):
    return sum(1 for k in C.CONDITIONS if k.startswith(prefix))


def test_all_profile_members_exist():
    for name, ids in C.PROFILES.items():
        missing = [i for i in ids if i not in C.CONDITIONS]
        assert not missing, (name, missing[:5])
        assert len(ids) == len(set(ids)), f'duplicate ids in profile {name}'


def test_section1_counts():
    assert count('c10c_') == 75 and count('cbar_') == 50
    assert {c.params['corruption'] for c in C.CONDITIONS.values() if c.family == 'c10c'} == set(CIFAR10C_CORRUPTIONS)
    assert {c.params['corruption'] for c in C.CONDITIONS.values() if c.family == 'cbar'} == set(C.CBAR_CORRUPTIONS)
    for cid in ('clean_test', 'clean_val', 'mblur9', 'c101', 'ood_c100', 'ood_svhn', 'ood_dtd', 'exdark4'):
        assert cid in C.CONDITIONS
    assert C.CONDITIONS['exdark4'].label_space == 'c10_masked4' and C.CONDITIONS['exdark4'].n_images == 2853


def test_jpeg_grids():
    assert len(C.QFULL) == 44 and C.QFULL[:3] == [1, 2, 3] and C.QFULL[-1] == 100 and 31 not in C.QFULL
    assert len(C.QSUB) == 11
    assert count('jpeg128_pil420_q') == 44 and count('jpeg32_pil420_q') == 44
    assert count('jpeg128_pil444_q') == 11 and count('jpeg128_cv2_q') == 11
    assert 'jpeg128_pil420_q005' in C.CONDITIONS and 'jpeg128_pil420_q035' in C.CONDITIONS


def test_codec_conditions():
    for res in (128, 32):
        assert sum(1 for c in C.CONDITIONS.values() if c.family == 'mjpeg' and c.resolution_encoded == res
                   and not c.optional) == 8
        assert sum(1 for c in C.CONDITIONS.values() if c.family == 'mjpeg' and c.resolution_encoded == res
                   and c.optional) == 4
        for fam, n in (('webp', 8), ('x264', 7), ('x265', 7)):
            assert sum(1 for c in C.CONDITIONS.values() if c.family == fam and c.resolution_encoded == res) == n
    assert 'mjpeg128_qv31' in C.CONDITIONS and 'x264128_crf51' in C.CONDITIONS and 'webp32_q000' in C.CONDITIONS
    assert all(c.optional for c in C.CONDITIONS.values() if c.family == 'mjpeg' and c.params['qscale'] > 31)


def test_lowlight_and_frequency():
    assert count('ll_add_') == 30 and count('ll_pg_') == 24
    assert 'll_add_b0.25_n0.06' in C.CONDITIONS and 'll_add_b1.00_n0.00' in C.CONDITIONS
    assert 'll_pg_b0.08_a100_g1' in C.CONDITIONS
    assert count('lp_r') == 14 and count('hp_r') == 14 and 'lp_r02' in C.CONDITIONS


def test_transfer_conditions():
    for p in ('gt', 'fd', 'tb', 'ti'):
        assert f'{p}clean' in C.CONDITIONS
        assert sum(1 for k in C.CONDITIONS if re.fullmatch(f'{p}jpegN_q\\d+', k)) == 12
        assert sum(1 for k in C.CONDITIONS if re.fullmatch(f'{p}webpN_q\\d+', k)) == 4
        assert sum(1 for k in C.CONDITIONS if re.fullmatch(f'{p}mjpegN_qv\\d+', k)) == 4
        assert sum(1 for k in C.CONDITIONS if k.startswith(f'{p}ll_add_')) == 30
        assert sum(1 for k in C.CONDITIONS if k.startswith(f'{p}ll_pg_')) == 8
    assert sum(1 for k in C.CONDITIONS if re.fullmatch('(gt|tb|ti)jpegR_q\\d+', k)) == 36
    assert not any(k.startswith('fdjpegR_') for k in C.CONDITIONS)             # Tiny-IN and GTSRB only
    assert count('gtcstyle_') == 75 and count('fdcstyle_') == 75
    assert count('tbtinc_') == 75 and count('titinc_') == 75
    assert not any(k.startswith(('gttinc_', 'fdtinc_')) for k in C.CONDITIONS)


def test_profile_sizes():
    assert len(C.PROFILES['core']) == 2 + 75 + 1 + 44 + 30 + 14 + 14 + 3 + 1 + 1
    ext = C.profile('extended')
    assert len(ext) == 44 + 11 + 11 + 2 * (8 + 8 + 7 + 7) + 24 + 50
    assert len(C.profile('extended', include_optional=True)) == len(ext) + 8
    assert len(C.PROFILES['mcdrop']) == 2 + 15 + 15 + 3
    assert len(C.PROFILES['ladder']) == 2 + 6 + 1 + 15 + 2
    assert len(C.PROFILES['stitch']) == 1 + 4 + 2
    assert C.PROFILES['traj'] == ['clean_test', 'jpeg128_pil420_q005']
    assert len(C.PROFILES['dataeff']) == 4
    assert len(C.PROFILES['aug']) == 2 + 75 + 50 + 1 + 44 + 8 + 30 + 14 + 3


def test_cache_groups():
    assert all(c.kind.startswith('cached') or c.kind in ('on_the_fly', 'external') for c in C.CONDITIONS.values())
    c10 = {c.cond_id for c in C.cache_conditions('c10')}
    assert 'c101' in c10 and 'jpeg32_pil420_q100' in c10 and 'cbar_ripple_s3' in c10 and 'x265128_crf18' in c10
    ext = {c.cond_id for c in C.cache_conditions('ext')}
    assert 'gtcstyle_fog_s1' in ext and 'exdark4' in ext
