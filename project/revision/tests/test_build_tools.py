"""build_notebook / check_selfcontained negative checks, and ingest + validate on smoke output."""
import json
import os
import subprocess
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
TOOLS = os.path.join(REV, 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, REV)

import check_selfcontained as cs  # noqa: E402
from smoke_env import make_smoke_env  # noqa: E402



@pytest.fixture(scope='module')
def nb(tmp_path_factory):
    # built into a temp dir: the committed notebooks are the ones that were pushed and must not change
    out = tmp_path_factory.mktemp('nb')
    subprocess.run([sys.executable, os.path.join(TOOLS, 'build_notebook.py'),
                    os.path.join(REV, 'jobs', 'R00.jsonl'), '--internet', '--out-dir', str(out)],
                   check=True, capture_output=True)
    return json.load(open(out / 'rev_R00.ipynb', encoding='utf-8'))


def _fresh():
    cs.results.clear()


def test_clean_notebook_passes_static_rules(nb):
    _fresh()
    mods = cs.check_b(nb, 'rev_R00.ipynb')
    cs.check_d(nb, mods)
    assert all(cs.results), cs.results
    assert len(mods) >= 15


def test_truncated_module_is_detected(nb):
    _fresh()
    bad = json.loads(json.dumps(nb))
    tampered = False
    for c in bad['cells']:
        s = ''.join(c['source'])
        if s.startswith('%%writefile') and s.split('\n', 1)[0].endswith('revcore/train.py'):
            c['source'] = [s.replace('import torch\n', 'import torch\nTAMPER = 1\n', 1)]
            tampered = True
    assert tampered
    mods = cs.check_b(bad, 'rev_R00.ipynb')
    cs.check_d(bad, mods)
    # constant still equals the repo sha, but the notebook's own module cells no longer hash to it
    assert cs.results[-2:] == [True, False]


@pytest.mark.parametrize('snippet', ['import requests', 'git clone https://x/y', 'import mylib',
                                     "sys.path.insert(0, '/kaggle/input/code')"])
def test_forbidden_content_is_detected(nb, snippet):
    _fresh()
    bad = json.loads(json.dumps(nb))
    bad['cells'].append({'cell_type': 'code', 'metadata': {}, 'outputs': [], 'execution_count': None,
                         'id': 'zz', 'source': [snippet]})
    cs.check_b(bad, 'rev_R00.ipynb')
    assert cs.results == [False]


def test_pip_only_allowed_in_cache_notebooks(nb):
    _fresh()
    bad = json.loads(json.dumps(nb))
    bad['cells'].append({'cell_type': 'code', 'metadata': {}, 'outputs': [], 'execution_count': None,
                         'id': 'zz', 'source': ['import subprocess\nsubprocess.run(["pip install foo"])']})
    cs.check_b(bad, 'rev_R00.ipynb')
    assert cs.results == [False]
    _fresh()
    cs.check_b(bad, 'rev_R01a.ipynb')
    assert cs.results == [True]


def test_ingest_and_validate_smoke_output(tmp_path):
    env = make_smoke_env(str(tmp_path))
    e = dict(os.environ, **env, PYTHONPATH=REV)
    code = f"from revcore import runner; runner.run({os.path.join(REV, 'jobs', 'R00.jsonl')!r})"
    p = subprocess.run([sys.executable, '-c', code], env=e, cwd=str(tmp_path), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    res = tmp_path / 'results'
    e2 = dict(os.environ, REVCORE_RESULTS=str(res))
    p = subprocess.run([sys.executable, os.path.join(TOOLS, 'ingest.py'), 'R00', env['REVCORE_WORK']],
                       env=e2, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    rep = json.load(open(res / 'raw' / 'R00' / 'ingest_report.json'))
    assert len(rep['revcore_shas']) == 1 and rep['problems'] == []
    assert (res / 'merged' / 'R00_gate.csv').exists() and (res / 'merged' / 'R00_timing.csv').exists()
    assert not list((res / 'raw' / 'R00').rglob('*.pt'))
    p = subprocess.run([sys.executable, os.path.join(TOOLS, 'validate.py'), 'R00'], env=e2,
                       capture_output=True, text=True)
    assert p.returncode == 1                                   # smoke is a partial, failing-gate run
    assert 'missing jobs' in p.stdout and 'GATE FAIL' in p.stdout


@pytest.mark.parametrize('name,pip', [('R01a', False), ('R01b', True)])
def test_r01_notebooks_build_and_pass_static_rules(tmp_path, name, pip):
    subprocess.run([sys.executable, os.path.join(TOOLS, 'build_notebook.py'),
                    os.path.join(REV, 'jobs', f'{name}.jsonl'), '--out-dir', str(tmp_path)],
                   check=True, capture_output=True)
    raw = json.load(open(tmp_path / f'rev_{name}.ipynb', encoding='utf-8'))
    _fresh()
    mods = cs.check_b(raw, f'rev_{name}.ipynb')
    cs.check_d(raw, mods)
    assert all(cs.results), cs.results
    code = ''.join(''.join(c['source']) for c in raw['cells'] if c['cell_type'] == 'code')
    head = ''.join(raw['cells'][0]['source'])
    assert ('pip' in code and "'--no-deps'" in code) == pip
    assert 'CPU (no GPU)' in head and '**ON**' in head and 'tlcnn-cache-' in head
    # the same notebook may not use pip when it is called R00 (rule is name based)
    _fresh()
    cs.check_b(raw, 'rev_R00.ipynb')
    assert cs.results == [not pip]


@pytest.mark.parametrize('shard,job', [('1/2', 'R03c__bank__mvit__core'), ('2/2', 'R03c__bank__mvit__ext')])
def test_sharded_notebook_embeds_its_own_jobs_and_does_not_shard_again(tmp_path, shard, job):
    """S03 fix: the embedded manifest already holds only the shard's jobs, so the run cell must not shard
    a second time (that dropped the only job of shard 2)."""
    subprocess.run([sys.executable, os.path.join(TOOLS, 'build_notebook.py'), os.path.join(REV, 'jobs', 'R03c.jsonl'),
                    '--shard', shard, '--out-dir', str(tmp_path)], check=True, capture_output=True)
    name = f"rev_R03c_s{shard[0]}.ipynb"
    cells = [''.join(c['source']) for c in json.load(open(tmp_path / name, encoding='utf-8'))['cells']]
    man = [c for c in cells if c.startswith('%%writefile') and c.split('\n', 1)[0].endswith('manifest.jsonl')]
    assert len(man) == 1 and man[0].count('"type"') == 1 and job in man[0]
    run = [c for c in cells if 'runner.run(' in c]
    assert len(run) == 1 and 'shard=None' in run[0]


def test_failed_jobs_do_not_turn_the_notebook_red(tmp_path):
    """D-047: the final cell records failures but does not raise, so the output of a partly failed run stays usable."""
    subprocess.run([sys.executable, os.path.join(TOOLS, 'build_notebook.py'), os.path.join(REV, 'jobs', 'R03b.jsonl'),
                    '--out-dir', str(tmp_path)], check=True, capture_output=True)
    cells = [''.join(c['source']) for c in json.load(open(tmp_path / 'rev_R03b.ipynb', encoding='utf-8'))['cells']]
    last = [c for c in cells if 'FAILED_JOBS.txt' in c]
    assert len(last) == 1 and "raise RuntimeError(f'failed jobs" not in last[0] and 'JOBS FAILED' in last[0]
    assert "raise RuntimeError(f'gate failures" in last[0]          # the R00 gate still fails the run
