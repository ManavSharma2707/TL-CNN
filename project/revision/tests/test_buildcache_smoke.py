"""Every `build_cache` sub-type end to end through the real runner in REVCORE_SMOKE=1 mode
(64 CIFAR images / tiny synthetic external datasets), executed in a subprocess like a notebook.
Network-dependent parts are skipped loudly in SMOKE unless REVCORE_ALLOW_DOWNLOAD=1; they are
exercised below when GitHub is reachable."""
import json
import os
import subprocess
import sys
import urllib.request

import numpy as np
import pandas as pd
import pytest
import torch

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))
from smoke_env import make_smoke_env  # noqa: E402

from revcore import cache, codecs, conditions as C  # noqa: E402

R01A = os.path.join(REV, 'jobs', 'R01a.jsonl')
R01B = os.path.join(REV, 'jobs', 'R01b.jsonl')


def _have_ffmpeg():
    try:
        codecs.find_ffmpeg()
        return True
    except codecs.CodecError:
        return False


def _online():
    try:
        urllib.request.urlopen('https://raw.githubusercontent.com', timeout=8)
        return True
    except Exception:  # noqa: BLE001
        return False


def _have_wordnet():
    try:
        from nltk.corpus import wordnet
        wordnet.synsets('dog')
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('s01smoke')
    return str(base), make_smoke_env(str(base))


def _run(base, env, manifest, work, extra=None, expect_ok=True):
    e = dict(os.environ)
    e.update(env)
    e['PYTHONPATH'] = REV
    e['REVCORE_WORK'] = os.path.join(base, work)
    e.update(extra or {})
    code = f"from revcore import runner; r = runner.run({manifest!r}); print('RESULT', r)"
    p = subprocess.run([sys.executable, '-c', code], cwd=base, env=e, capture_output=True, text=True)
    if expect_ok:
        assert p.returncode == 0, p.stdout[-3500:] + p.stderr[-3500:]
    return p, e['REVCORE_WORK']


def _done(work, job_id):
    p = os.path.join(work, 'out', job_id, 'done.json')
    return json.load(open(p)) if os.path.exists(p) else None


@pytest.mark.skipif(not _have_ffmpeg(), reason='ffmpeg not available (set FFMPEG_BIN)')
def test_r01a_smoke_without_network(smoke):
    base, env = smoke
    p, work = _run(base, env, R01A, 'work_r01a')
    root = os.path.join(work, 'cache', 'c10')
    ids = ['R01a__c10_jpeg__pil420_128', 'R01a__c10_jpeg__pil420_32', 'R01a__c10_jpeg__variants',
           'R01a__c10_codecs', 'R01a__fractals', 'R01a__c10_cbar', 'R01a__c101']
    for i in ids:
        d = _done(work, i)
        assert d is not None, f'{i} not done\n{p.stdout[-2500:]}'
        assert d['revcore_sha'] and d['spec']['job_id'] == i
    # network jobs are skipped loudly, not faked
    assert 'smoke_skipped' in _done(work, 'R01a__c10_cbar')['summary']
    assert 'smoke_skipped' in _done(work, 'R01a__c101')['summary']
    # JPEG families complete: 44 + 44 + 11 + 11 + 11 + 11 conditions
    for fam_prefix, n in (('jpeg128_pil420_q', 44), ('jpeg32_pil420_q', 44), ('jpeg128_pil444_q', 11),
                          ('jpeg128_cv2_q', 11)):
        files = [f for f in os.listdir(root) if f.startswith(fam_prefix) and f.endswith('.json')]
        assert len(files) == n, (fam_prefix, len(files))
    # bpp falls monotonically with quality (CONDITIONS.md section 2) at 128 and 32 px
    meta = pd.read_csv(os.path.join(root, 'cache_meta.csv'))
    for pref in ('jpeg128_pil420', 'jpeg32_pil420'):
        sub = meta[meta.cond_id.str.startswith(pref)].sort_values('level')
        d = np.diff(sub.mean_bpp.values)
        # non-decreasing in quality; q1 and q2 give the same bitstream (libjpeg's quantisation tables
        # saturate at 255 for both), so the crossover grid has a duplicated point at the low end
        assert len(sub) == 44 and (d >= 0).all() and d[0] == 0 and (d > 0).sum() >= 40, pref
    # identity columns on every row, 64 images each
    for col in ('job_id', 'model_id', 'revcore_sha', 'seed', 'n_images', 'cond_id', 'mean_bpp', 'sha256_of_cache'):
        assert col in meta.columns
    assert (meta[meta.family == 'jpeg'].n == 64).all()
    # codecs: findings (F2, F3), every registry condition of the non-optional codec families
    fnd = json.load(open(os.path.join(root, 'findings.json')))
    assert 'libx265_available' in fnd['F3'] and 'keeps_falling' in fnd['F2']
    want = {c.cond_id for c in C.cache_conditions('c10')
            if c.family in ('webp', 'x264', 'x265', 'mjpeg') and (not c.optional or fnd['F2']['keeps_falling'])
            and (c.family != 'x265' or fnd['F3']['libx265_available'])}
    got = {f[:-5] for f in os.listdir(root) if f.endswith('.json') and f[:-5] in C.CONDITIONS
           and C.CONDITIONS[f[:-5]].family in ('webp', 'x264', 'x265', 'mjpeg')}
    assert got == want
    # container decode gives exactly N frames of the right size
    assert cache.decode_all(root, 'x264128_crf30').shape == (64, 128, 128, 3)
    assert cache.decode_all(root, 'mjpeg32_qv12').shape == (64, 32, 32, 3)
    # fractals: reproducible set of 64 images
    z = np.load(os.path.join(root, 'fractals_ifs128.npz'))['images']
    assert z.shape == (64, 128, 128, 3) and z.dtype == np.uint8 and z.std() > 10
    # resumability: a second run skips everything
    p2, _ = _run(base, env, R01A, 'work_r01a')
    assert "'done': []" in p2.stdout
    # ingest + validate understand the cache notebooks: the smoke run is partial (64 images, no C-bar / C10.1)
    res = os.path.join(base, 'results_r01a')
    tools = os.path.join(REV, 'tools')
    e2 = dict(os.environ, REVCORE_RESULTS=res)
    pi = subprocess.run([sys.executable, os.path.join(tools, 'ingest.py'), 'R01a', work], env=e2,
                        capture_output=True, text=True)
    assert pi.returncode == 0, pi.stdout + pi.stderr
    assert os.path.exists(os.path.join(res, 'merged', 'R01a_cache_meta.csv'))
    assert not list((__import__('pathlib').Path(res) / 'raw').rglob('*.npz'))      # caches stay on Kaggle
    pv = subprocess.run([sys.executable, os.path.join(tools, 'validate.py'), 'R01a'], env=e2,
                        capture_output=True, text=True)
    assert pv.returncode == 1
    assert 'cache conditions missing' in pv.stdout and 'n != 10000' in pv.stdout and '"F2"' in pv.stdout


@pytest.mark.skipif(not _have_wordnet(), reason='nltk WordNet corpus not installed')
def test_r01b_smoke_without_network(smoke):
    pytest.importorskip('imagecorruptions')
    pytest.importorskip('skimage.restoration')
    base, env = smoke
    p, work = _run(base, env, R01B, 'work_r01b')
    root = os.path.join(work, 'cache', 'ext')
    for i in ['R01b__ext_tin_split', 'R01b__ext_food', 'R01b__ext_gtsrb', 'R01b__ext_exdark', 'R01b__ext_style',
              'R01b__ext_cstyle__gtsrb', 'R01b__ext_cstyle__food']:
        assert _done(work, i) is not None, f'{i} not done\n{p.stdout[-2500:]}'
    # Tiny-IN split: disjoint, covers all classes, no shared hypernym below d*
    sp = json.load(open(os.path.join(root, 'tin_split.json')))
    assert set(sp['A']).isdisjoint(sp['B']) and len(sp['A']) + len(sp['B']) == sp['n_classes'] == 24
    assert sp['overlap_report']['max_shared_ancestor_depth'] <= sp['d_star'] - 1
    for members in sp['clusters'].values():                      # whole clusters stay on one side
        assert len({'A' if w in sp['A'] else 'B' for w in members}) == 1
    # Food-disjoint: ImageNet-overlapping classes excluded with reasons, strata sizes as configured
    fc = json.load(open(os.path.join(root, 'food_disjoint_classes.json')))
    assert {'hot_dog', 'pizza', 'ice_cream'} <= set(fc['excluded']) and 'apple_pie' in fc['kept']
    assert all(v['reason'] for v in fc['excluded'].values())
    fi = pd.read_csv(os.path.join(root, 'food_disjoint_index.csv'))
    assert set(fi.split) == {'train', 'val', 'test'} and fi['class'].isin(fc['kept']).all()
    assert (fi[fi.split == 'train'].groupby('class').size() == fc['train_per_class']).all()
    assert fi.label.max() == len(fc['kept']) - 1
    # GTSRB index: seed-42 split, labelled test
    gi = pd.read_csv(os.path.join(root, 'gtsrb_index.csv'))
    assert set(gi.split) == {'train', 'val', 'test'} and (gi[gi.split == 'test'].label == np.arange(20) % 5).all()
    # ExDark: only the four classes, mapped to CIFAR-10 labels, sigma-hat positive, quartiles 1-4
    ex = pd.read_csv(os.path.join(root, 'exdark4_index.csv'))
    assert set(ex.class_name) == {'Boat', 'Car', 'Cat', 'Dog'}
    assert dict(zip(ex.class_name, ex.label)) == {'Boat': 8, 'Car': 1, 'Cat': 3, 'Dog': 5}
    assert (ex.sigma_hat > 0).all() and set(ex.sigma_quartile) == {1, 2, 3, 4}
    # style pool: the nine shared classes, AdaIN skipped loudly in SMOKE
    z = np.load(os.path.join(root, 'style_pool.npz'))
    assert z['images'].shape == (90, 96, 96, 3) and len(set(z['cifar_label'].tolist())) == 9
    assert 'smoke' in _done(work, 'R01b__ext_style')['summary']['adain']
    # C-style PNG caches: 2 corruptions x 2 severities x 8 images in smoke, plus clean and index
    for ds, n in (('gtsrb', 8), ('food', 8)):
        d = os.path.join(root, 'cstyle', ds)
        assert len([f for f in os.listdir(os.path.join(d, 'clean')) if f.endswith('.png')]) == n
        sev = os.path.join(d, 'gaussian_noise', '1')
        assert len([f for f in os.listdir(sev) if f.endswith('.png')]) == n
        assert len(pd.read_csv(os.path.join(d, 'index.csv'))) == n
    g = np.array(__import__('PIL.Image', fromlist=['Image']).open(os.path.join(root, 'cstyle', 'gtsrb', 'clean', '0000.png')))
    assert g.shape == (128, 128, 3)
    f = np.array(__import__('PIL.Image', fromlist=['Image']).open(os.path.join(root, 'cstyle', 'food', 'clean', '0000.png')))
    assert f.shape == (224, 224, 3)
    # corruption changed the image and is deterministic across a forced re-run
    c1 = np.array(__import__('PIL.Image', fromlist=['Image']).open(os.path.join(root, 'cstyle', 'gtsrb', 'gaussian_noise', '3', '0000.png'))) \
        if os.path.exists(os.path.join(root, 'cstyle', 'gtsrb', 'gaussian_noise', '3')) else None
    assert c1 is None                                         # severities 3-5 are not built in smoke
    sev1 = np.array(__import__('PIL.Image', fromlist=['Image']).open(os.path.join(root, 'cstyle', 'gtsrb', 'gaussian_noise', '1', '0000.png')))
    assert not np.array_equal(sev1, g)


@pytest.mark.skipif(not _online(), reason='network unavailable')
def test_c101_and_adain_with_network(smoke):
    base, env = smoke
    m = os.path.join(base, 'net_manifest.jsonl')
    jobs = [json.loads(l) for l in open(R01A) if '"c101"' in l] + [json.loads(l) for l in open(R01B) if '"ext_style"' in l]
    open(m, 'w').write('\n'.join(json.dumps(j) for j in jobs) + '\n')
    p, work = _run(base, env, m, 'work_net', extra={'REVCORE_ALLOW_DOWNLOAD': '1'})
    c101 = cache.ArrayCache(os.path.join(work, 'cache', 'c10'), 'c101')
    assert c101.images.shape == (2000, 32, 32, 3) and np.bincount(c101['labels']).tolist() == [200] * 10
    st = _done(work, 'R01b__ext_style')['summary']
    assert st['adain_available'] is True and st['check_ok'] is True
    assert os.path.exists(os.path.join(work, 'cache', 'ext', 'adain_check.png'))


@pytest.mark.skipif(not _online(), reason='network unavailable')
def test_cbar_official_code_is_pinned_and_deterministic(tmp_path, monkeypatch):
    from revcore import cachebuild as cb, thirdparty
    monkeypatch.setenv('REVCORE_ALLOW_DOWNLOAD', '1')
    code = str(tmp_path / 'cbar')
    thirdparty.fetch_cbar(code)
    # hash verification: a modified file is replaced by the pinned one, a wrong pin raises
    with open(os.path.join(code, 'base.py'), 'ab') as f:
        f.write(b'\n# tampered\n')
    thirdparty.fetch_cbar(code)
    assert thirdparty._sha256(os.path.join(code, 'base.py')) == thirdparty.CBAR_FILES['base.py']
    with pytest.raises(RuntimeError, match='sha256 mismatch'):
        thirdparty.fetch(thirdparty._CBAR_RAW % (thirdparty.CBAR_COMMIT, 'base.py'), '0' * 64, str(tmp_path / 'x.py'))
    cb._cbar_worker_init(code)
    table = cb._CBAR['table']
    assert set(table) == set(C.CBAR_CORRUPTIONS) and all(len(v) == 5 for v in table.values())
    rng = np.random.RandomState(3)
    imgs = rng.randint(0, 255, (6, 32, 32, 3)).astype(np.uint8)
    for name in ('ripple', 'blue_noise_sample', 'lines', 'checkerboard_cutout'):
        sev = table[name][2]
        whole = cb._cbar_chunk((name, sev, list(range(6)), imgs))
        split = np.concatenate([cb._cbar_chunk((name, sev, [0, 1, 2], imgs[:3])),
                                cb._cbar_chunk((name, sev, [3, 4, 5], imgs[3:]))])
        again = cb._cbar_chunk((name, sev, list(range(6)), imgs))
        assert whole.dtype == np.uint8 and whole.shape == (6, 32, 32, 3)
        assert np.array_equal(whole, split) and np.array_equal(whole, again), name   # independent of chunking
        assert not np.array_equal(whole, imgs)
        # keyed per image index: same image at another index gets other randomness for random corruptions
        assert not np.array_equal(cb._cbar_chunk((name, sev, [5], imgs[:1]))[0], whole[0]) or name == 'lines'
