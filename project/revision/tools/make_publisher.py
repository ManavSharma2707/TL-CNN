"""Generate a 'publisher' notebook that re-packages a finished notebook's output so it can be turned
into a dataset from the Kaggle web page (New Dataset on the notebook output).

Why: creating a dataset straight from a runner notebook's output fails with "Directory already exists:
summary" (Kaggle unpacks summary.zip into summary/, which already exists) and the file picker cannot
deselect it. The publisher attaches the runner's output as an input and copies only the data folders
(`ckpt`, `out`, or `cache` for the cache notebooks) plus the small result files into its own working
folder -- no zip files, no `summary/`, no embedded code.

usage: python tools/make_publisher.py <id> <kind> <out_dir>
  <id>    notebook id used for the title, e.g. R02a
  <kind>  `train` (copies ckpt/ out/) or `cache` (copies cache/ out/)
The notebook contains no account or dataset-owner identifiers; the source notebook is attached through
the push metadata (kernel_sources), generated into the private push folder by the caller.
"""
import json
import os
import sys

SCRIPT = r'''import os, shutil, sys

KIND = {kind!r}
NOTEBOOK_ID = {nb_id!r}
KEEP_DIRS = {{'train': ['ckpt', 'out'], 'cache': ['cache', 'out']}}[KIND]
KEEP_FILES = ['env.json', 'manifest.jsonl']          # run_log*.txt are added below
INPUT = os.environ.get('PUBLISH_INPUT', '/kaggle/input')
WORK = os.environ.get('PUBLISH_WORK', '/kaggle/working')


def find_source(base, max_depth=6):
    """The directory holding all of KEEP_DIRS (the attached runner output)."""
    best = None
    for root, dirs, _files in os.walk(base):
        if root[len(base):].count(os.sep) >= max_depth:
            dirs[:] = []
            continue
        if all(d in dirs for d in KEEP_DIRS):
            if best is None or len(root) < len(best):
                best = root
    return best


src = find_source(INPUT)
if src is None:
    listing = [os.path.join(r, d) for r, ds, _ in os.walk(INPUT) for d in ds][:40]
    raise SystemExit(f'no attached output with folders {{KEEP_DIRS}} found under {{INPUT}}; saw {{listing}}')
print('source output:', src)

for d in KEEP_DIRS:
    dst = os.path.join(WORK, d)
    shutil.copytree(os.path.join(src, d), dst, dirs_exist_ok=True)
    n = sum(len(fs) for _, _, fs in os.walk(dst))
    mb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dst) for f in fs) / 1e6
    print(f'copied {{d}}/: {{n}} files, {{mb:.1f}} MB')
for f in sorted(os.listdir(src)):
    p = os.path.join(src, f)
    if os.path.isfile(p) and (f in KEEP_FILES or (f.startswith('run_log') and f.endswith('.txt'))):
        shutil.copy2(p, os.path.join(WORK, f))
        print('copied', f)
open(os.path.join(WORK, 'source_notebook.txt'), 'w').write(NOTEBOOK_ID + chr(10))

# the dataset must not contain anything Kaggle would unpack into an existing folder
bad = [os.path.join(r, f) for r, _, fs in os.walk(WORK) for f in fs if f.lower().endswith(('.zip', '.tar', '.gz'))]
assert not bad, f'archives in the output: {{bad}}'
assert not os.path.exists(os.path.join(WORK, 'summary')), 'summary/ must not be copied'
top = sorted(os.listdir(WORK))
print('output top level:', top)
print('PUBLISHER-OK')
'''


def build(nb_id, kind, out_dir):
    assert kind in ('train', 'cache')
    os.makedirs(out_dir, exist_ok=True)
    md = (f'# publisher for {nb_id}\n\nCopies only the data folders of the attached {nb_id} output into this '
          f'notebook\'s working folder so a dataset can be created from this notebook\'s output '
          f'(New Dataset on the Output tab). No zip files, no `summary/`. CPU, internet off.\n')
    code = SCRIPT.format(kind=kind, nb_id=nb_id)
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True), 'id': 'cell000'},
                    {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                     'source': code.splitlines(keepends=True), 'id': 'cell001'}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    path = os.path.join(out_dir, f'pub_{nb_id}.ipynb')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, indent=1)
        f.write('\n')
    return path


if __name__ == '__main__':
    print(build(*sys.argv[1:4]))
