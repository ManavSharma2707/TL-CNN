"""S04: transfer datasets (GTSRB, Food-disjoint, Tiny-ImageNet A/B/200), their training chain and their evaluation
conditions on the synthetic smoke datasets (tools/smoke_env.py). In-process with config.SMOKE switched on."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))
from smoke_env import make_smoke_env  # noqa: E402

from revcore import codecs, condsets, config, conditions as C, evalbank, jobs, xfer  # noqa: E402
from revcore.corruptions import low_light  # noqa: E402
from revcore.models import build_model  # noqa: E402
from revcore.transforms import build_transforms  # noqa: E402


def _have_ffmpeg():
    try:
        codecs.find_ffmpeg()
        return True
    except codecs.CodecError:
        return False


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp('xfer')
    e = make_smoke_env(str(base))
    mp = pytest.MonkeyPatch()
    mp.setattr(config, 'SMOKE', True)
    mp.setenv('REVCORE_INPUT', e['REVCORE_INPUT'])
    mp.setenv('REVCORE_WORK', e['REVCORE_WORK'])
    xfer.smoke_indices()
    yield {'base': str(base), 'env': e, 'src': xfer.XferSources()}
    mp.undo()


def test_constants_agree_between_jobs_and_xfer():
    assert jobs.TRAIN_IMG_SIZE == xfer.IMG_SIZE and jobs.TRAIN_EPOCHS == xfer.EPOCHS


def test_split_sizes_labels_and_disjointness(env):
    src = env['src']
    for p in ('gt', 'fd', 'ta', 'tb', 'ti'):
        d = src.info(p)
        tr, va, te = ({x for x, _ in s} for s in (d.train, d.val, d.test))
        assert not tr & va and not tr & te and not va & te, p
        labels = {y for _, y in d.train + d.val + d.test}
        assert labels <= set(range(d.num_classes)) and d.num_classes == len(d.classes)
        assert bool(d.test) == (p != 'ta')
    ta, tb, ti = src.info('ta'), src.info('tb'), src.info('ti')
    assert set(ta.extra['wnids']).isdisjoint(tb.extra['wnids']) and ti.num_classes == ta.num_classes + tb.num_classes
    assert len(ti.test) == 24 and len(tb.test) == 12            # the official val images of the classes
    assert {x for x, _ in ta.train}.isdisjoint({x for x, _ in tb.train})
    assert 'pizza' not in src.info('fd').classes


def test_loaders_use_the_recipe_geometry(env):
    for p, size in (('gt', 128), ('fd', 224), ('tb', 128)):
        d, tr, va, te = xfer.xfer_loaders(p, 42, env['src'])
        x, y = next(iter(tr))
        assert x.shape[1:] == (3, size, size) and y.max() < d.num_classes
        x, _ = next(iter(te))
        assert x.shape[1:] == (3, size, size)


def test_holdout_is_reproducible_and_ten_percent():
    items = [(str(i), i % 3) for i in range(100)]
    a, b = xfer._holdout(items), xfer._holdout(items)
    assert a == b and len(a[1]) == 10 and not set(a[0]) & set(a[1]) and len(a[0]) + len(a[1]) == 100


def test_jobs_schema_for_transfer_datasets():
    base = {'job_id': 'T', 'type': 'train', 'dataset': 'tb', 'arch': 'mobilenetv3', 'regime': 'scr', 'seed': 42,
            'epochs': 12, 'img_size': 128, 'aug': 'base', 'eval_profile': 'none'}
    jobs.validate_job(base)
    jobs.validate_job({**base, 'regime': 'init:ta__mnv3__scr__s42__base'})
    jobs.validate_job({**base, 'dataset': 'fd', 'img_size': 224})
    jobs.validate_job({**base, 'dataset': 'ti', 'epochs': 30})
    jobs.validate_job({'job_id': 'P', 'type': 'pretrain', 'dataset': 'ta', 'arch': 'mobilenetv3', 'seed': 42, 'epochs': 30,
                       'img_size': 128, 'aug': 'base'})
    for bad, msg in [({'dataset': 'fd'}, 'img_size must be 224'), ({'epochs': 30}, 'named variant'),
                     ({'dataset': 'ta'}, 'not valid for a train'), ({'regime': 'init:x'}, 'defined for the Tiny-ImageNet B target')
                     if False else ({'dataset': 'gt', 'regime': 'init:ta__mnv3__scr__s42__base'}, 'c10\\) only'),
                     ({'eval_profile': 'traj'}, 'eval_profile'), ({'log_traj': True}, 'c10 only')]:
        with pytest.raises(jobs.JobSpecError, match=msg):
            jobs.validate_job({**base, **bad})
    with pytest.raises(jobs.JobSpecError, match='not valid for a pretrain'):
        jobs.validate_job({'job_id': 'P', 'type': 'pretrain', 'dataset': 'tb', 'arch': 'mobilenetv3', 'seed': 1,
                           'epochs': 30, 'img_size': 128, 'aug': 'base'})


def test_bank_job_schema_for_transfer_profiles():
    ids = ['gt__mnv3__pre__s42__base', 'gt__mnv3__scr__s42__base']
    base = {'job_id': 'B', 'type': 'bank', 'arch': 'mobilenetv3', 'models': ids, 'profile': 'xfer_gt'}
    jobs.validate_job(base)
    with pytest.raises(jobs.JobSpecError, match='does not fit'):
        jobs.validate_job({**base, 'profile': 'core'})
    with pytest.raises(jobs.JobSpecError, match='does not fit'):
        jobs.validate_job({**base, 'profile': 'xfer_fd'})
    with pytest.raises(jobs.JobSpecError, match='share one dataset'):
        jobs.validate_job({**base, 'models': ids + ['fd__mnv3__pre__s42__base']})
    jobs.validate_job({**base, 'models': ['tb__mnv3__tinA__s42__base'], 'profile': 'xfer_tb'})


# ----------------------------------------------------------------------------------- evaluation conditions
def _cs(env, cid):
    return condsets.make_dataset(cid, condsets.Sources(xfer=env['src']))


def test_clean_condition_equals_the_eval_transform(env):
    cs = _cs(env, 'gtclean')
    d = env['src'].info('gt')
    t = build_transforms(128)[2]
    for i in (0, 3):
        with Image.open(d.test[i][0]) as im:
            assert torch.equal(cs.dataset[i][0], t(im.convert('RGB')))
    assert list(cs.labels) == [y for _, y in d.test] and len(cs) == len(d.test)
    cs = _cs(env, 'fdclean')
    assert cs.dataset[0][0].shape == (3, 224, 224)


def test_native_jpeg_is_applied_before_the_resize_and_jpegR_after(env):
    d = env['src'].info('gt')
    t = build_transforms(128)[2]
    with Image.open(d.test[2][0]) as im:
        native = np.array(im.convert('RGB'))
    want_n = t(Image.fromarray(codecs.jpeg_roundtrip(native, 5)))
    assert torch.equal(_cs(env, 'gtjpegN_q005').dataset[2][0], want_n)
    arr = (t(Image.fromarray(native)) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    want_r = codecs.uint8_to_tensor(codecs.jpeg_roundtrip(arr, 5))
    assert torch.equal(_cs(env, 'gtjpegR_q005').dataset[2][0], want_r)
    assert not torch.equal(want_n, want_r)                  # the two stages differ
    assert torch.equal(_cs(env, 'gtwebpN_q030').dataset[1][0],
                       t(Image.fromarray(codecs.webp_roundtrip(np.array(Image.open(d.test[1][0]).convert('RGB')), 30))))


@pytest.mark.skipif(not _have_ffmpeg(), reason='ffmpeg not available')
def test_native_mjpeg_goes_through_ffmpeg(env):
    d = env['src'].info('tb')
    t = build_transforms(128)[2]
    native = np.array(Image.open(d.test[0][0]).convert('RGB'))
    want = t(Image.fromarray(codecs.mjpeg_roundtrip(native, 12)))
    assert torch.equal(_cs(env, 'tbmjpegN_qv12').dataset[0][0], want)


def test_low_light_on_the_eval_geometry_uses_the_keyed_noise(env):
    cs = _cs(env, 'tbll_add_b0.25_n0.06')
    clean = _cs(env, 'tbclean')
    assert torch.equal(cs.dataset[3][0], low_light(clean.dataset[3][0], 0.25, 0.06, 3, seed=condsets.LL_SEED))
    pg = _cs(env, 'tbll_pg_b0.25_a300_g1')
    assert pg.dataset[3][0].shape == clean.dataset[3][0].shape and not torch.equal(pg.dataset[3][0], clean.dataset[3][0])


def test_cstyle_reads_the_cached_png_subset(env):
    root = os.path.join(env['src'].ext(), 'cstyle', 'gtsrb')
    cell = os.path.join(root, 'gaussian_noise', '3')
    os.makedirs(cell, exist_ok=True)
    rng = np.random.RandomState(0)
    for i in range(6):
        Image.fromarray(rng.randint(0, 255, (128, 128, 3)).astype(np.uint8)).save(os.path.join(cell, f'{i:04d}.png'))
    pd.DataFrame({'index': range(6), 'label': [0, 1, 2, 3, 4, 0]}).to_csv(os.path.join(root, 'index.csv'), index=False)
    cs = _cs(env, 'gtcstyle_gaussian_noise_s3')
    assert len(cs) == 6 and list(cs.labels) == [0, 1, 2, 3, 4, 0] and cs.dataset[1][0].shape == (3, 128, 128)
    want = codecs.uint8_to_tensor(np.array(Image.open(os.path.join(cell, '0001.png'))))
    assert torch.equal(cs.dataset[1][0], want)


def test_tinc_cell_uses_only_the_target_classes_and_a_stratified_subset(env):
    d = env['src'].info('tb')
    root = os.path.join(env['base'], 'input', 'tinc-smoke')
    rng = np.random.RandomState(1)
    for w in d.extra['wnids'] + ['n99999999']:                       # one class that does not belong to B
        for k in range(4):
            p = os.path.join(root, 'fog', '2', w)
            os.makedirs(p, exist_ok=True)
            Image.fromarray(rng.randint(0, 255, (64, 64, 3)).astype(np.uint8)).save(os.path.join(p, f'{w}_{k}.JPEG'))
    env['src']._o['tinc'] = root
    try:
        cs = _cs(env, 'tbtinc_fog_s2')
        assert 0 < len(cs) <= 16 and set(cs.labels) <= set(range(d.num_classes))
        assert all(os.path.basename(os.path.dirname(p)) in d.extra['wnids'] for p in cs.dataset.paths)
        assert cs.dataset[0][0].shape == (3, 128, 128)
    finally:
        env['src']._o.pop('tinc')


# ------------------------------------------------------------------------------------------------ the chain
def _run(base, env, manifest, work):
    e = dict(os.environ)
    e.update(env)
    e['PYTHONPATH'] = REV
    e['REVCORE_WORK'] = os.path.join(base, work)
    p = subprocess.run([sys.executable, '-c', f"from revcore import runner; r = runner.run({manifest!r}); print('RESULT', r)"],
                       cwd=base, env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return e['REVCORE_WORK']


def test_pretrain_transfer_bank_chain_through_the_runner(env, tmp_path):
    ta = {'job_id': 'C__pre', 'type': 'pretrain', 'dataset': 'ta', 'arch': 'shufflenetv2', 'seed': 42, 'epochs': 30,
          'img_size': 128, 'aug': 'base'}
    tr = {'job_id': 'C__tb', 'type': 'train', 'dataset': 'tb', 'arch': 'shufflenetv2', 'regime': 'init:ta__shuf__scr__s42__base',
          'seed': 42, 'epochs': 12, 'img_size': 128, 'aug': 'base', 'eval_profile': 'none', 'after': 'C__pre'}
    bk = {'job_id': 'C__bank', 'type': 'bank', 'arch': 'shufflenetv2', 'models': ['tb__shuf__tinA__s42__base', 'tb__shuf__scr__s42__base'],
          'profile': 'xfer_tb', 'after': 'C__tb'}
    m = tmp_path / 'm.jsonl'
    m.write_text(jobs.dump_manifest([ta, tr, bk]))
    work = _run(env['base'], env['env'], str(m), 'work_chain')
    out = os.path.join(work, 'out')
    models = pd.read_csv(os.path.join(out, 'C__tb', 'models.csv')).iloc[0]
    assert models.model_id == 'tb__shuf__tinA__s42__base' and models.start_ckpt == 'ta__shuf__scr__s42__base'
    assert models.num_classes == 12 and models.regime == 'tinA' and models.n_images == 12
    pre = json.load(open(os.path.join(out, 'C__pre', 'done.json')))['summary']
    assert pre['model_id'] == 'ta__shuf__scr__s42__base' and pre['test_clean_acc'] is None and pre['num_classes'] == 12
    # the transfer model starts from the saved backbone: its first training epoch cannot be a random init
    ck = torch.load(os.path.join(work, 'ckpt', 'ta__shuf__scr__s42__base.pt'), weights_only=False)
    assert ck['num_classes'] == 12 and 'best_model' in ck
    met = pd.read_csv(os.path.join(out, 'C__bank', 'metrics.csv'))
    assert set(met.cond_id) >= {'tbclean', 'tbll_add_b0.25_n0.06', 'tbjpegR_q005', 'tbjpegN_q005', 'tbwebpN_q030'}
    assert set(met.model_id) == {'tb__shuf__tinA__s42__base', 'tb__shuf__scr__s42__base'}
    z = np.load(os.path.join(work, 'bank', 'shufflenetv2', 'tbclean.npz'))
    assert z['logits'].shape == (2, 12, 12) and z['labels'].shape == (12,)


def test_start_model_keeps_the_backbone_and_replaces_the_head(env, tmp_path):
    from revcore import trainjobs
    src = xfer.XferSources()
    base = build_model('mobilenetv3', False, num_classes=12)
    torch.save({'best_model': base.state_dict(), 'model': base.state_dict()}, tmp_path / 'ta__mnv3__scr__s42__base.pt')
    m = trainjobs.build_start_model('mobilenetv3', 'init:ta__mnv3__scr__s42__base', 7, src, str(tmp_path))
    assert m.classifier[-1].out_features == 7
    a, b = base.state_dict(), m.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a if not k.startswith('classifier.3'))
    assert not torch.equal(a['classifier.3.weight'][:7], b['classifier.3.weight'])
    with pytest.raises(config.InputNotFound):
        trainjobs.build_start_model('mobilenetv3', 'init:ta__mnv3__scr__s99__base', 7, src, str(tmp_path))
    with pytest.raises(ValueError, match='Tiny-ImageNet A model'):
        trainjobs.regime_code('init:c10__mnv3__scr__s1__base')


def test_bank_pred_dtype_holds_200_classes(tmp_path):
    z = np.zeros((1, 4, 200), np.float16)
    evalbank.write_bank_file(str(tmp_path / 'x.npz'), z, np.full((1, 4), 199), ['m'], np.zeros(4), np.arange(4), {'cond_id': 'x'})
    got = np.load(tmp_path / 'x.npz')
    assert got['pred'].dtype == np.int16 and int(got['pred'].max()) == 199


def test_tinc_root_finds_the_nested_public_layout(tmp_path):
    base = tmp_path / 'tiny-imagenet-c' / 'Tiny-ImageNet-C'
    (base / 'brightness' / '1' / 'n01').mkdir(parents=True)
    assert xfer._find_tinc_root(str(tmp_path / 'tiny-imagenet-c')) == str(base)
    flat = tmp_path / 'flat'
    (flat / 'brightness').mkdir(parents=True)
    assert xfer._find_tinc_root(str(flat)) == str(flat)
    with pytest.raises(config.InputNotFound, match='no folder with the corruption folders'):
        xfer._find_tinc_root(str(tmp_path / 'nothing'))


def test_eval_input_check_names_what_is_missing(env):
    src = env['src']
    # smoke: gt needs the C-style cache, which this module only partly builds
    with pytest.raises(config.InputNotFound, match='C-style cache'):
        xfer.check_eval_inputs('gt', src)
    root = os.path.join(env['base'], 'input', 'tinc-full')
    d = src.info('tb')
    for c in C.CSTYLE_CORRUPTIONS:
        for s in range(1, 6):
            for w in d.extra['wnids']:
                os.makedirs(os.path.join(root, c, str(s), w), exist_ok=True)
    src._o['tinc'] = root
    try:
        assert '75 Tiny-ImageNet-C cells' in xfer.check_eval_inputs('tb', src)
        os.rmdir(os.path.join(root, 'fog', '3', d.extra['wnids'][0]))
        with pytest.raises(config.InputNotFound, match='lacks 1 class folders'):
            xfer.check_eval_inputs('tb', src)
    finally:
        src._o.pop('tinc')
