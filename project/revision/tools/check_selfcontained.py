"""Self-containment gate for a generated notebook (CLAUDE.md section 3).

usage: python tools/check_selfcontained.py notebooks/rev_R00.ipynb

Rules (each prints OK / FAIL, exit status 1 if any FAIL):
  (a) the file parses as a valid notebook, outputs are cleared;
  (b) static scan: imports only stdlib / allowed third-party / the embedded modules; no
      `git clone`, no code-dataset paths, no pip install outside internet notebooks, no
      account / owner identifiers or credentials;
  (c) executed alone in an empty temp dir in REVCORE_SMOKE=1 mode, repository off
      PYTHONPATH (python -I), network blocked, synthetic CIFAR-10 + stand-in phase0
      checkpoints as the only inputs -> the first jobs complete;
  (d) the embedded sha equals the sha of the repository sources and of the notebook's own
      embedded module sources.
"""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from bundle_sha import bundle_sha  # noqa: E402

THIRD_PARTY = {'torch', 'torchvision', 'timm', 'numpy', 'pandas', 'scipy', 'sklearn', 'statsmodels',
               'skimage', 'cv2', 'nltk', 'PIL', 'matplotlib', 'tqdm', 'imagecorruptions'}
PIP_ALLOWED_IN = ('R01a', 'R01b', 'R01f', 'R01g')      # R01f / R01g are pieces of R01b (same libraries)
# Third-party reference code fetched at run time by R01a from a pinned commit and verified against
# sha256 constants embedded in revcore/thirdparty.py (D-025). Allowed as an import only when those
# pins are present in the notebook's own sources.
PINNED_FETCHED = {'transform_finder': 'CBAR_COMMIT = '}
FORBIDDEN_RE = [
    (re.compile(r'git\s+clone'), 'git clone'),
    (re.compile(r'/kaggle/input/[^\'"\s]*revcore', re.I), 'revcore code-dataset path'),
    (re.compile(r'kernel-metadata|dataset-metadata'), 'push metadata'),
    (re.compile(r'K' r'GAT_|api[_-]?key|access[_-]?token|\bpassword\b', re.I), 'credential-like token'),
    (re.compile(r'kaggle\.json|KAGGLE_(USERNAME|KEY|API)', re.I), 'kaggle credential reference'),
]

PIP_RE = re.compile(r"pip\s+install|['\"]pip['\"]\s*,\s*['\"]install['\"]")

results = []


def report(rule, ok, detail=''):
    results.append(ok)
    print(f"  [{'OK  ' if ok else 'FAIL'}] {rule}" + (f' -- {detail}' if detail else ''))


def stdlib_names():
    return set(sys.stdlib_module_names)


def check_a(nb_path):
    try:
        import nbformat
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
    except Exception as e:  # noqa: BLE001
        report('(a) notebook JSON parses and validates', False, f'{type(e).__name__}: {e}')
        return None
    raw = json.load(open(nb_path, encoding='utf-8'))
    dirty = [i for i, c in enumerate(raw['cells'])
             if c['cell_type'] == 'code' and (c.get('outputs') or c.get('execution_count'))]
    report('(a) notebook JSON parses and validates', True, f"{len(raw['cells'])} cells")
    report('(a) outputs cleared', not dirty, f'cells with outputs: {dirty}' if dirty else '')
    return raw


def module_cells(raw):
    mods = {}
    for c in raw['cells']:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source'])
        if s.startswith('%%writefile ') and '/revcore_src/revcore/' in s.split('\n', 1)[0]:
            first, _, body = s.partition('\n')
            mods[os.path.basename(first.split()[-1])] = body
    return mods


def check_b(raw, nb_name):
    mods = module_cells(raw)
    bad = []
    allowed = stdlib_names() | THIRD_PARTY | {'revcore'}
    pinned_src = ''.join(mods.values())
    allowed |= {m for m, pin in PINNED_FETCHED.items() if pin in pinned_src and 'CBAR_FILES = {' in pinned_src}
    for c in raw['cells']:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source'])
        body = s.partition('\n')[2] if s.startswith('%%writefile ') else s
        is_manifest = s.startswith('%%writefile ') and s.split('\n', 1)[0].endswith('.jsonl')
        if not is_manifest:
            try:
                tree = ast.parse(body)
            except SyntaxError as e:
                bad.append(f'syntax error: {e}')
                continue
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name.split('.')[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split('.')[0]]
                bad += [f'import of {n!r} not allowed' for n in names if n not in allowed]
        for rx, what in FORBIDDEN_RE:
            if rx.search(s):
                bad.append(what)
        if PIP_RE.search(s) and not any(k in nb_name for k in PIP_ALLOWED_IN):
            bad.append('pip install outside R01a/R01b')
        for m in re.finditer(r'sys\.path\.(insert|append)\(([^)]*)\)', s):
            if 'SRC_ROOT' not in m.group(2) and not s.startswith('%%writefile'):
                bad.append(f'sys.path points outside the written directory: {m.group(0)}')
    if os.sep == '\\':
        pass
    report('(b) static scan (imports, git clone, code datasets, credentials, pip)', not bad,
           '; '.join(sorted(set(bad))[:6]))
    return mods


def check_d(raw, mods):
    embedded = None
    for c in raw['cells']:
        s = ''.join(c['source'])
        m = re.search(r"EMBEDDED_SHA = '([0-9a-f]{64})'", s)
        if m:
            embedded = m.group(1)
    repo_sha = bundle_sha(os.path.join(REV, 'revcore'))
    own = hashlib.sha256()
    for rel, body in sorted(mods.items()):
        own.update(rel.encode() + b'\0' + body.replace('\r\n', '\n').rstrip('\n').encode() + b'\n\0')
    report('(d) embedded sha equals repository sources', embedded == repo_sha,
           f'embedded={str(embedded)[:12]} repo={repo_sha[:12]}')
    report('(d) embedded sha equals the notebook\'s own module cells', embedded == own.hexdigest(),
           f'own={own.hexdigest()[:12]}')
    return embedded


def check_c(nb_path):
    sys.path.insert(0, REV)
    from smoke_env import make_smoke_env
    tmp = tempfile.mkdtemp(prefix='selfcontained_')
    try:
        # data-only inputs (synthetic CIFAR-10, stand-in phase0 checkpoints) are generated
        # in a separate process; the notebook run below never sees the repository.
        gen = subprocess.run([sys.executable, '-c',
                              f"import sys; sys.path.insert(0, {HERE!r}); from smoke_env import make_smoke_env; "
                              f"make_smoke_env({tmp!r})"], capture_output=True, text=True)
        if gen.returncode != 0:
            report('(c) smoke execution in an empty directory', False, 'smoke env failed: ' + gen.stderr[-500:])
            return
        nb_dir = os.path.join(tmp, 'only_the_notebook')
        os.makedirs(nb_dir)
        shutil.copy(nb_path, nb_dir)
        shutil.copy(os.path.join(HERE, '_nb_exec.py'), os.path.join(tmp, '_nb_exec.py'))
        env = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'REVCORE'))}
        env.update({'REVCORE_SMOKE': '1', 'REVCORE_INPUT': os.path.join(tmp, 'input'),
                    'HF_HUB_OFFLINE': '1', 'TORCH_HOME': os.path.join(tmp, 'torch_home')})
        work = os.path.join(tmp, 'kaggle_working')
        p = subprocess.run([sys.executable, '-I', os.path.join(tmp, '_nb_exec.py'),
                            os.path.join(nb_dir, os.path.basename(nb_path)), '--work', work],
                           cwd=nb_dir, env=env, capture_output=True, text=True, timeout=3000)
        tail = (p.stdout[-1500:] + p.stderr[-2500:])
        if os.environ.get('CHECK_VERBOSE'):
            print(p.stdout[-6000:], p.stderr[-4000:])
        ran_ok = p.returncode == 0 and 'EXEC-OK revcore-from-notebook' in p.stdout
        n_done = len([d for d in (os.listdir(os.path.join(work, 'out')) if os.path.isdir(os.path.join(work, 'out')) else [])
                      if os.path.exists(os.path.join(work, 'out', d, 'done.json'))])
        sha_line = next((l for l in p.stdout.splitlines() if l.startswith('revcore_sha (recomputed')), '')
        report('(c) executed alone, repo off the path, network blocked, REVCORE_SMOKE=1', ran_ok,
               f'{n_done} job(s) completed; {sha_line[-20:]}' if ran_ok else tail)
        if ran_ok:
            report('(c) first jobs completed (done.json written)', n_done >= 1, f'{n_done} done')
    except subprocess.TimeoutExpired:
        report('(c) smoke execution in an empty directory', False, 'timed out')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    nb_path = os.path.abspath(argv[1])
    print(f'check_selfcontained: {os.path.basename(nb_path)}')
    raw = check_a(nb_path)
    if raw is None:
        return 1
    mods = check_b(raw, os.path.basename(nb_path))
    check_d(raw, mods)
    check_c(nb_path)
    ok = all(results)
    print('SELF-CONTAINED: ' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
