"""The publisher notebook script (tools/make_publisher.py) run on a fake attached output, for every kind."""
import json
import os
import subprocess
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(TESTS), 'tools')
sys.path.insert(0, TOOLS)
import make_publisher  # noqa: E402


def _run(kind, tmp_path, layout):
    inp, work = tmp_path / 'input', tmp_path / 'work'
    work.mkdir()
    for rel, data in layout.items():
        p = inp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    nb = make_publisher.build('T', kind, str(tmp_path / 'nb'))
    code = ''.join(json.load(open(nb))['cells'][1]['source'])
    env = dict(os.environ, PUBLISH_INPUT=str(inp), PUBLISH_WORK=str(work))
    p = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    return p, work


def test_bank_kind_copies_bank_and_out_but_not_code_or_archives(tmp_path):
    layout = {'tlcnn-rev-x/bank/mobilenetv3/clean_test.npz': b'n', 'tlcnn-rev-x/out/J/done.json': b'{}',
              'tlcnn-rev-x/out/J/metrics.csv': b'a', 'tlcnn-rev-x/env.json': b'{}', 'tlcnn-rev-x/run_log.txt': b'l',
              'tlcnn-rev-x/revcore_src/revcore/x.py': b'c', 'tlcnn-rev-x/results_bundle.zip': b'z'}
    p, work = _run('bank', tmp_path, layout)
    assert p.returncode == 0 and 'PUBLISHER-OK' in p.stdout, p.stdout + p.stderr
    got = sorted(os.path.relpath(os.path.join(r, f), work).replace(os.sep, '/') for r, _d, fs in os.walk(work) for f in fs)
    assert got == ['bank/mobilenetv3/clean_test.npz', 'env.json', 'out/J/done.json', 'out/J/metrics.csv', 'run_log.txt',
                   'source_notebook.txt']


def test_full_kind_copies_ckpt_bank_and_out(tmp_path):
    layout = {'x/ckpt/m.pt': b'w', 'x/bank/mobilenetv3/clean.npz': b'n', 'x/out/J/done.json': b'{}', 'x/env.json': b'{}',
              'x/run_log.txt': b'l', 'x/revcore_src/revcore/a.py': b'c'}
    p, work = _run('full', tmp_path, layout)
    assert p.returncode == 0 and 'PUBLISHER-OK' in p.stdout, p.stdout + p.stderr
    got = sorted(os.path.relpath(os.path.join(r, f), work).replace(os.sep, '/') for r, _d, fs in os.walk(work) for f in fs)
    assert got == ['bank/mobilenetv3/clean.npz', 'ckpt/m.pt', 'env.json', 'out/J/done.json', 'run_log.txt', 'source_notebook.txt']
    (tmp_path / 'b').mkdir()
    p2, _ = _run('full', tmp_path / 'b', {'x/bank/a.npz': b'n', 'x/out/J/d.json': b'{}'})     # no ckpt/: not an attached output
    assert p2.returncode != 0


def test_cache_kind_merges_several_outputs_and_their_cache_meta(tmp_path):
    layout = {'a/cache/ext/x.csv': b'1', 'a/out/J1/d.json': b'{}', 'a/cache/ext/cache_meta.csv': b'cond_id,v\nc1,1\n',
              'b/cache/ext/y.csv': b'2', 'b/out/J2/d.json': b'{}', 'b/cache/ext/cache_meta.csv': b'cond_id,v\nc2,2\n'}
    p, work = _run('cache', tmp_path, layout)
    assert p.returncode == 0 and 'PUBLISHER-OK' in p.stdout, p.stdout + p.stderr
    assert (work / 'cache' / 'ext' / 'x.csv').exists() and (work / 'cache' / 'ext' / 'y.csv').exists()
    meta = (work / 'cache' / 'ext' / 'cache_meta.csv').read_text()
    assert 'c1' in meta and 'c2' in meta


def test_publisher_fails_loudly_without_an_attached_output(tmp_path):
    p, _ = _run('bank', tmp_path, {'other/readme.txt': b'x'})
    assert p.returncode != 0 and 'no attached output' in (p.stdout + p.stderr)


def test_out_kind_copies_out_and_cue_cache_for_outputs_without_ckpt_or_bank(tmp_path):
    layout = {'x/out/J/done.json': b'{}', 'x/out/J/heatmaps/m_eps4.npz': b'h', 'x/cue_cache/cue_set.npz': b'c',
              'x/env.json': b'{}', 'x/run_log.txt': b'l', 'x/revcore_src/revcore/a.py': b'code', 'x/results_bundle.zip': b'z',
              'x/weights/imagenet.pt': b'w'}
    p, work = _run('out', tmp_path, layout)
    assert p.returncode == 0 and 'PUBLISHER-OK' in p.stdout, p.stdout + p.stderr
    got = sorted(os.path.relpath(os.path.join(r, f), work).replace(os.sep, '/') for r, _d, fs in os.walk(work) for f in fs)
    assert got == ['cue_cache/cue_set.npz', 'env.json', 'out/J/done.json', 'out/J/heatmaps/m_eps4.npz', 'run_log.txt',
                   'source_notebook.txt']
    (tmp_path / 'b').mkdir()
    p2, work2 = _run('out', tmp_path / 'b', {'x/out/J/done.json': b'{}'})                       # an output without cue_cache is fine
    assert p2.returncode == 0 and not (work2 / 'cue_cache').exists()
