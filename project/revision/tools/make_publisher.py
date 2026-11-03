"""Generate a 'publisher' notebook that re-packages finished notebook outputs.

Why: creating a dataset straight from a runner notebook's output fails with "Directory already exists:
summary" (Kaggle unpacks summary.zip into summary/, which already exists) and the file picker cannot
deselect it. The publisher attaches the runner output (or several outputs) as inputs and copies only the
data into its own working folder -- no zip files, no `summary/`, no embedded code.

usage: python tools/make_publisher.py <id> <kind> <out_dir>
  <id>    label used for the title / marker file, e.g. R02a or R01b+R01c
  <kind>  `train`  copies ckpt/ and out/          (one or more attached outputs, merged)
          `cache`  copies cache/ and out/         (one or more attached outputs, merged)
          `bank`   copies bank/ and out/          (logit banks of a bank notebook, S03)
          `full`   copies ckpt/, bank/ and out/   (a train + bank notebook, S04)
          `out`    copies out/ (and cue_cache/ when present)   (notebooks without checkpoints or banks, S08: heat maps, R12b)
          `meta`   copies only the small result files (csv/json/jsonl/txt/log <= 5 MB) with their relative
                   paths, skipping embedded code -- a fast-to-fetch results bundle for ingestion
Several attached outputs are merged; the same file in two outputs is an error unless the contents are
identical or it is `cache_meta.csv` (rows are merged, the later output wins per cond_id).
The notebook contains no account or dataset-owner identifiers; the sources are attached through the push
metadata (kernel_sources), generated into the private push folder by the caller.
"""
import json
import os
import sys

SCRIPT = r'''import filecmp, os, shutil, sys

KIND = {kind!r}
NOTEBOOK_ID = {nb_id!r}
DATA_DIRS = {{'train': ['ckpt', 'out'], 'cache': ['cache', 'out'], 'bank': ['bank', 'out'], 'full': ['ckpt', 'bank', 'out'],
             'out': ['out'], 'meta': ['out']}}[KIND]
OPTIONAL_DIRS = ['cue_cache']                         # copied when an attached output has it (R12b: the 3,600 stylised stimuli)
KEEP_FILES = ['env.json', 'manifest.jsonl']          # run_log*.txt are added below
SMALL_EXT = ('.csv', '.json', '.jsonl', '.txt', '.log')
MAX_SMALL = 5_000_000
SKIP_DIRS = {{'revcore_src', '__pycache__', 'third_party', 'weights', 'summary'}}
INPUT = os.environ.get('PUBLISH_INPUT', '/kaggle/input')
WORK = os.environ.get('PUBLISH_WORK', '/kaggle/working')


def find_sources(base, max_depth=6):
    """Every directory holding all of DATA_DIRS (an attached runner output), outermost only."""
    found = []
    for root, dirs, _files in os.walk(base):
        if root[len(base):].count(os.sep) >= max_depth:
            dirs[:] = []
            continue
        if all(d in dirs for d in DATA_DIRS):
            found.append(root)
            dirs[:] = []                           # do not look inside an output
    return sorted(found)


def merge_cache_meta(dst, src):
    import pandas as pd
    a, b = pd.read_csv(dst), pd.read_csv(src)
    out = pd.concat([a[~a.cond_id.isin(b.cond_id)], b], ignore_index=True)
    out.to_csv(dst, index=False)


def copy_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        if filecmp.cmp(src, dst, shallow=False):
            return
        if os.path.basename(dst) == 'cache_meta.csv':
            merge_cache_meta(dst, src)
            return
        raise SystemExit(f'conflict: {{dst}} exists with different content (from another attached output)')
    shutil.copy2(src, dst)


sources = find_sources(INPUT)
if not sources:
    listing = [os.path.join(r, d) for r, ds, _ in os.walk(INPUT) for d in ds][:40]
    raise SystemExit(f'no attached output with folders {{DATA_DIRS}} found under {{INPUT}}; saw {{listing}}')
print('attached outputs:', sources)

for src in sources:
    n_files = 0
    if KIND == 'meta':
        for root, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                p = os.path.join(root, f)
                if f.lower().endswith(SMALL_EXT) and os.path.getsize(p) <= MAX_SMALL:
                    rel = os.path.relpath(p, src)
                    if len(sources) > 1 and os.sep not in rel:      # env.json / run_log.txt of each output
                        rel = os.path.basename(src.rstrip('/')) + '__' + rel
                    copy_file(p, os.path.join(WORK, rel))
                    n_files += 1
    else:
        for d in DATA_DIRS + [x for x in OPTIONAL_DIRS if os.path.isdir(os.path.join(src, x))]:
            for root, _dirs, files in os.walk(os.path.join(src, d)):
                for f in files:
                    p = os.path.join(root, f)
                    copy_file(p, os.path.join(WORK, os.path.relpath(p, src)))
                    n_files += 1
        for f in sorted(os.listdir(src)):
            p = os.path.join(src, f)
            if os.path.isfile(p) and (f in KEEP_FILES or (f.startswith('run_log') and f.endswith('.txt'))):
                tag = os.path.basename(src.rstrip('/'))
                shutil.copy2(p, os.path.join(WORK, f if len(sources) == 1 else f'{{tag}}__{{f}}'))
    print(f'copied {{n_files}} files from', src)
open(os.path.join(WORK, 'source_notebook.txt'), 'w').write(NOTEBOOK_ID + chr(10))

# the dataset must not contain anything Kaggle would unpack into an existing folder
bad = [os.path.join(r, f) for r, _, fs in os.walk(WORK) for f in fs if f.lower().endswith(('.zip', '.tar', '.gz'))]
assert not bad, f'archives in the output: {{bad[:5]}}'
assert not os.path.exists(os.path.join(WORK, 'summary')), 'summary/ must not be copied'
total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(WORK) for f in fs)
print('output top level:', sorted(os.listdir(WORK)), f'{{total / 1e9:.2f}} GB')
print('PUBLISHER-OK')
'''


def build(nb_id, kind, out_dir):
    assert kind in ('train', 'cache', 'bank', 'full', 'out', 'meta')
    os.makedirs(out_dir, exist_ok=True)
    md = (f'# publisher for {nb_id} ({kind})\n\nCopies only the data of the attached output(s) into this notebook\'s '
          f'working folder (no zip files, no `summary/`). CPU, internet off.\n')
    code = SCRIPT.format(kind=kind, nb_id=nb_id)
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True), 'id': 'cell000'},
                    {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                     'source': code.splitlines(keepends=True), 'id': 'cell001'}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    path = os.path.join(out_dir, f"pub_{nb_id.replace('+', '_')}_{kind}.ipynb")
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, indent=1)
        f.write('\n')
    return path


if __name__ == '__main__':
    print(build(*sys.argv[1:4]))
