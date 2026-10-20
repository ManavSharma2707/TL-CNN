"""Generate a 'dataset check' notebook: after a dataset has been created on Kaggle, attach it to this CPU notebook and
it verifies that the dataset really contains what the consumers expect (not just that it exists).

usage: python tools/make_dataset_check.py <out_dir> <fragment> [<fragment> ...]
       fragments: tlcnn-weights tlcnn-cache-c10 tlcnn-cache-ext tlcnn-out-r02a tlcnn-out-r02b tlcnn-out-r02c-s1
                  tlcnn-out-r02c-s2 tlcnn-out-r07a tlcnn-out-r07b tlcnn-out-r03a tlcnn-out-r03b tlcnn-out-r03c-s1
                  tlcnn-out-r03c-s2 tlcnn-out-r07c

The expectations are generated here from the registry and the job manifests and embedded in the notebook (no code is
imported from elsewhere). The notebook locates each attached dataset by folder-name fragment, checks the files and,
for banks, opens every file's `model_ids` / array shapes; it prints a table and raises (red run) if anything is missing.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)

from revcore import conditions as C, evalbank, jobs as J  # noqa: E402
from revcore.config import ARCH_SHORT, CIFAR10C_CORRUPTIONS  # noqa: E402

TRAIN_SETS = {'tlcnn-out-r02a': 'R02a', 'tlcnn-out-r02b': 'R02b', 'tlcnn-out-r02c-s1': 'R02c_s1',
              'tlcnn-out-r02c-s2': 'R02c_s2', 'tlcnn-out-r07a': 'R07a', 'tlcnn-out-r07b': 'R07b'}
S04_SETS = ('R04a', 'R04b', 'R04c', 'R04d', 'R05a', 'R05b', 'R05c', 'R06a', 'R06b', 'R06c', 'R06d')    # train + bank
CLASSES = {'gt': 43, 'fd': 90, 'tb': 100, 'ti': 200}
BANK_SETS = {'tlcnn-out-r03a': ('R03a', None), 'tlcnn-out-r03b': ('R03b', None), 'tlcnn-out-r03c-s1': ('R03c', 0),
             'tlcnn-out-r03c-s2': ('R03c', 1), 'tlcnn-out-r07c': ('R07c', None)}


def man(nb):
    return J.load_manifest(os.path.join(REV, 'jobs', f'{nb}.jsonl'))


def spec_for(fragment):
    if fragment == 'tlcnn-weights':
        return {'kind': 'files', 'files': [f'imagenet__{a}.pt' for a in ('mobilenetv3', 'shufflenetv2', 'mobilevit')]}
    if fragment == 'tlcnn-cache-c10':
        ids = [c.cond_id for c in C.cache_conditions('c10')] + ['fractals_ifs128']
        return {'kind': 'cache', 'subdir': 'cache/c10', 'pairs': ids, 'files': ['cache_meta.csv', 'findings.json'],
                'min_pairs': len(ids)}
    if fragment == 'tlcnn-cache-ext':
        files = ['cache_meta.csv', 'exdark4_index.csv', 'style_pool.npz', 'adain/decoder.pth', 'adain/vgg_normalised.pth',
                 'tin_split.json', 'food_disjoint_index.csv', 'gtsrb_index.csv', 'cstyle/gtsrb/index.csv',
                 'cstyle/food/index.csv']
        return {'kind': 'ext', 'subdir': 'cache/ext', 'files': files,
                'cstyle': {'datasets': ['gtsrb', 'food'], 'corruptions': C.CSTYLE_CORRUPTIONS, 'severities': 5, 'n': 1000}}
    if fragment in TRAIN_SETS:
        jl = man(TRAIN_SETS[fragment])
        ck, ids = [], []
        for j in jl:
            ids.append(j['job_id'])
            if j['type'] == 'train':
                mid = J.model_id(j['dataset'], j['arch'], j['regime'], j['seed'], j.get('variant', 'base'))
                ck.append(mid)
                ck += [J.model_id(j['dataset'], j['arch'], j['regime'], j['seed'], f'ep{e}') for e in j.get('snapshots', [])]
            elif j['type'] == 'import_ckpt':
                ck += [J.model_id('c10', j['arch'], r, j['seed'], 'base') for r in ('pre', 'scr')]
        if fragment == 'tlcnn-out-r07a':
            # the dataset is the output of the resume run: it holds all six final checkpoints but the done.json of the
            # one job that ran in it (the other five finished in the earlier run)
            ids = ['R07a__train__shuf__scr__s2026__long60']
        return {'kind': 'train', 'jobs': ids, 'ckpts': [f'{m}.pt' for m in ck]}
    s04 = {n.lower(): n for n in S04_SETS}
    if fragment.startswith('tlcnn-out-') and fragment[len('tlcnn-out-'):] in s04:
        nb = s04[fragment[len('tlcnn-out-'):]]
        jl = man(nb)
        ck, ids, banks = [], [], []
        for j in jl:
            ids.append(j['job_id'])
            if j['type'] in ('train', 'pretrain'):
                code = 'tinA' if str(j.get('regime', '')).startswith('init:') else j.get('regime', 'scr')
                ck.append(f"{J.model_id(j['dataset'], j['arch'], code, j['seed'], j.get('variant', 'base'))}.pt")
            elif j['type'] == 'bank':
                ds = j['models'][0].split('__')[0]
                banks.append({'job': j['job_id'], 'arch': j['arch'], 'models': j['models'], 'mc': False,
                              'files': [c for c in evalbank.profile_conditions(j['profile'])], 'classes': CLASSES[ds]})
        return {'kind': 'mixed', 'train': {'jobs': ids, 'ckpts': ck}, 'banks': banks}
    if fragment in BANK_SETS:
        nb, shard = BANK_SETS[fragment]
        jl = man(nb)
        if shard is not None:
            jl = [j for k, j in enumerate(jl) if k % 2 == shard]
        out = []
        for j in jl:
            conds = evalbank.profile_conditions(j['profile'], include_optional=True)
            pre = 'mcdrop__' if j.get('mcdrop_passes') else ''
            out.append({'job': j['job_id'], 'arch': j['arch'], 'models': j['models'],
                        'files': [f'{pre}{c}' for c in conds], 'mc': bool(pre)})
        return {'kind': 'bank', 'banks': out}
    raise SystemExit(f'unknown dataset fragment {fragment!r}')


SCRIPT = r'''import json, os, sys
import numpy as np

SPECS = json.loads(%(specs)r)
INPUT = os.environ.get('CHECK_INPUT', '/kaggle/input')


def dirs_with(fragment):
    hits = []
    for root, dirs, _f in os.walk(INPUT):
        if root[len(INPUT):].count(os.sep) >= 4:
            dirs[:] = []
            continue
        for d in dirs:
            if fragment in d.lower():
                hits.append(os.path.join(root, d))
    return [h for h in hits if not any(o != h and h.startswith(o + os.sep) for o in hits)]


def locate(root, rel):
    """root/rel, or root/<one folder>/rel (datasets created from a notebook output may nest the output folder)."""
    if os.path.exists(os.path.join(root, rel)):
        return os.path.join(root, rel)
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, rel)
        if os.path.exists(p):
            return p
    return None


problems, report = [], []


def need(cond, msg):
    if not cond:
        problems.append(msg)
    return cond


def check_files(ds, base, files):
    miss = [f for f in files if not os.path.exists(os.path.join(base, f))]
    need(not miss, f'{ds}: {len(miss)} of {len(files)} files missing, e.g. {miss[:4]}')
    return len(files) - len(miss)


for frag, spec in SPECS.items():
    found = dirs_with(frag)
    if not need(len(found) == 1, f'{frag}: expected exactly one attached dataset folder, found {found}'):
        report.append((frag, 'NOT FOUND / AMBIGUOUS'))
        continue
    root, kind = found[0], spec['kind']
    n_before = len(problems)
    if kind == 'files':
        have = check_files(frag, root, spec['files'])
        detail = f'{have}/{len(spec["files"])} files'
        # state dicts must load
        import torch
        for f in spec['files']:
            p = os.path.join(root, f)
            if os.path.exists(p):
                need(len(torch.load(p, map_location='cpu', weights_only=True)) > 10, f'{frag}: {f} is not a state_dict')
    elif kind in ('cache', 'ext'):
        base = locate(root, spec['subdir'])
        if not need(base is not None, f'{frag}: no {spec["subdir"]} folder'):
            report.append((frag, 'NO CACHE FOLDER'))
            continue
        names = set(os.listdir(base))
        if kind == 'cache':
            miss = [c for c in spec['pairs'] if f'{c}.npz' not in names or f'{c}.json' not in names]
            need(len(spec['pairs']) - len(miss) >= spec['min_pairs'], f'{frag}: {len(miss)} of {len(spec["pairs"])} cached conditions missing, e.g. {miss[:4]}')
            check_files(frag, base, spec['files'])
            detail = f'{len(spec["pairs"]) - len(miss)}/{len(spec["pairs"])} conditions'
        else:
            check_files(frag, base, spec['files'])
            cs = spec['cstyle']
            parts = []
            for ds in cs['datasets']:
                n_ok = 0
                for c in cs['corruptions']:
                    for s in range(1, cs['severities'] + 1):
                        d = os.path.join(base, 'cstyle', ds, c, str(s))
                        if os.path.isdir(d) and os.path.exists(os.path.join(d, '_done')) and \
                                sum(f.endswith('.png') for f in os.listdir(d)) == cs['n']:
                            n_ok += 1
                total = len(cs['corruptions']) * cs['severities']
                need(n_ok == total, f'{frag}: cstyle/{ds}: {n_ok} of {total} corruption-severity folders complete (1,000 PNGs + _done)')
                parts.append(f'{ds} {n_ok}/{total}')
            detail = 'files ok; C-style ' + ', '.join(parts)
    elif kind in ('train', 'mixed', 'bank'):
        dparts = []
        if kind in ('train', 'mixed'):
            tspec = spec if kind == 'train' else spec['train']
            out = locate(root, 'out')
            ck = locate(root, 'ckpt')
            need(out is not None and ck is not None, f'{frag}: needs out/ and ckpt/ folders')
            if out and ck:
                miss_j = [j for j in tspec['jobs'] if not os.path.exists(os.path.join(out, j, 'done.json'))]
                have = set(os.listdir(ck))
                miss_c = [c for c in tspec['ckpts'] if c not in have]
                need(not miss_j, f'{frag}: {len(miss_j)} jobs without done.json, e.g. {miss_j[:3]}')
                need(not miss_c, f'{frag}: {len(miss_c)} checkpoints missing, e.g. {miss_c[:3]}')
                dparts.append(f'{len(tspec["jobs"]) - len(miss_j)}/{len(tspec["jobs"])} jobs, {len(tspec["ckpts"]) - len(miss_c)}/{len(tspec["ckpts"])} checkpoints')
        if kind in ('bank', 'mixed'):
            parts = []
            for b in spec['banks']:
                bank = locate(root, f'bank/{b["arch"]}')
                out = locate(root, f'out/{b["job"]}/done.json')
                need(out is not None, f'{frag}: {b["job"]} has no done.json')
                if not need(bank is not None, f'{frag}: no bank/{b["arch"]} folder'):
                    continue
                have = set(os.listdir(bank))
                miss = [f for f in b['files'] if f + '.npz' not in have]
                need(not miss, f'{frag}: {b["job"]}: {len(miss)} of {len(b["files"])} bank files missing, e.g. {miss[:3]}')
                bad = 0
                for f in b['files']:
                    p = os.path.join(bank, f + '.npz')
                    if not os.path.exists(p):
                        continue
                    try:
                        z = np.load(p, allow_pickle=False)
                        ids = [str(m) for m in z['model_ids']]
                        arr = z['probs'] if b['mc'] else z['logits']
                        if ids != b['models'] or arr.shape[0] != len(ids) or arr.shape[2] != b.get('classes', 10) or not z['labels'].shape[0] == arr.shape[1]:
                            bad += 1
                    except Exception:
                        bad += 1
                need(bad == 0, f'{frag}: {b["job"]}: {bad} bank files unreadable or with a wrong model list / shape')
                parts.append(f'{b["arch"]} {len(b["files"]) - len(miss)}/{len(b["files"])} files, {bad} bad')
            dparts.append('; '.join(parts))
        detail = ' | '.join(dparts)
    report.append((frag, ('OK ' if len(problems) == n_before else 'PROBLEMS ') + detail))

print('DATASET CHECK')
for frag, d in report:
    print(f'  {frag:22s} {d}')
if problems:
    raise SystemExit('DATASET CHECK FAILED:\n  - ' + '\n  - '.join(problems))
print('DATASET-CHECK-OK')
'''


def build(out_dir, fragments):
    os.makedirs(out_dir, exist_ok=True)
    specs = {f: spec_for(f) for f in fragments}
    code = SCRIPT % {'specs': json.dumps(specs)}
    md = ('# dataset check\n\nAttach the datasets named below; the notebook verifies that each holds what its consumers '
          'expect and fails (red run) otherwise. CPU, internet off.\n\n' + '\n'.join(f'- `{f}`' for f in fragments) + '\n')
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True), 'id': 'cell000'},
                    {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                     'source': code.splitlines(keepends=True), 'id': 'cell001'}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    path = os.path.join(out_dir, 'check_' + '_'.join(f.replace('tlcnn-', '').replace('-', '') for f in fragments)[:60] + '.ipynb')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, indent=1)
        f.write('\n')
    return path


if __name__ == '__main__':
    print(build(sys.argv[1], sys.argv[2:]))
