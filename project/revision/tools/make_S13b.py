"""Generate the manifests of the contrast notebooks C_* (hierarchical seed x image CIs for the A04 / A05 contrasts; job type `a01`, kind `contrast`,
see revcore/a04jobs.py). usage: python tools/make_S13b.py --owners FILE [--shares FILE]   (writes jobs/C_*.jsonl, tools/contrast_index.json and tools/contrast_blocked.json)

Blocks (one notebook each unless stated): transfer banks R04a / R04b / R04c / R04d / R05a / R05b / R05c / R06a / R06bc / R06d (pretrained vs scratch, A-pretrained),
augmentation policies (one per architecture), prevention at source, data efficiency, layer ladders (one per architecture), stitching.
The arms and metrics mirror analysis/A04_*.py and A05_layerwise.py, so the notebook output replaces their per-seed intervals by hierarchical ones.
"""
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import jobs  # noqa: E402

MERGED = os.path.join(REV, 'results', 'merged')
CORR = ['gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog', 'brightness',
        'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression']
DISJOINT = [c for c in CORR if c not in ('jpeg_compression', 'brightness', 'contrast', 'gaussian_noise', 'shot_noise', 'impulse_noise')]
LONG = {'mnv3': 'mobilenetv3', 'shuf': 'shufflenetv2', 'mvit': 'mobilevit'}
SEEDS = [42, 123, 2026]
# dataset fragment (the folder-name fragment of the Kaggle output dataset) per source notebook. Datasets are private to an account, so every contrast pair has to run
# where ALL the datasets of its models are visible: the owner of each fragment (a label p1..p4) comes from a JSON file given on the command line (--owners FILE), the
# datasets shared with an account from --shares FILE ({label: [fragment, ...]}); neither file is part of the repository.
DS = {'R03a': 'tlcnn-out-r03a', 'R03b': 'tlcnn-out-r03b', 'R03c_s1': 'tlcnn-out-r03c-s1', 'R03c_s2': 'tlcnn-out-r03c-s2',
      'R04a': 'tlcnn-out-r04a-s1', 'R04b': 'tlcnn-out-r04b', 'R04c': 'tlcnn-out-r04c', 'R04d': 'tlcnn-out-r04d',
      'R05a': 'tlcnn-out-r05a', 'R05b': 'tlcnn-out-r05b', 'R05c': 'tlcnn-out-r05c',
      'R06a': 'tlcnn-out-r06a', 'R06b': 'tlcnn-out-r06b', 'R06c': 'tlcnn-out-r06c', 'R06d': 'tlcnn-out-r06d',
      'R08a_s1': 'tlcnn-out-r08a-s1', 'R08a_s2': 'tlcnn-out-r08a-s2', 'R08b_s1': 'tlcnn-out-r08b-s1', 'R08b_s2': 'tlcnn-out-r08b-s2', 'R08c_s2': 'tlcnn-out-r08c-s2',
      'R09a_s1': 'tlcnn-out-r09a-s1', 'R09a_s2': 'tlcnn-out-r09a-s2', 'R09a_s3': 'tlcnn-out-r09a-s3', 'R09a_s4': 'tlcnn-out-r09a-s4',
      'R09b_s1': 'tlcnn-out-r09b-s1', 'R09b_s2': 'tlcnn-out-r09b-s2', 'R09b_s3': 'tlcnn-out-r09b-s3', 'R09b_s4': 'tlcnn-out-r09b-s4',
      'R10_s1': 'tlcnn-out-r10-s1', 'R10_s2': 'tlcnn-out-r10-s2', 'R10_s3': 'tlcnn-out-r10-s3',
      'R11_s1': 'tlcnn-out-r11-s1', 'R11_s2': 'tlcnn-out-r11-s2', 'R11_s3': 'tlcnn-out-r11-s3'}
OWNERS = {}                                                                        # fragment -> label of the account that owns it (from --owners)
SHARES = {}                                                                        # label -> set of fragments shared with it (from --shares)
LABELS = ['p1', 'p2', 'p3', 'p4']
OWNER_OF = {}
BLOCKED = []


def table(names):
    """(models DataFrame, {model_id: set(cond_ids)}) of the metrics tables `names` (mcdrop rows left out)."""
    parts = []
    for n in names:
        d = pd.read_csv(os.path.join(MERGED, f'{n}_metrics.csv'), usecols=['job_id', 'model_id', 'cond_id'])
        for mid in d.model_id.unique():
            OWNER_OF.setdefault(mid, set()).add(DS[n])                              # a model can live in several datasets (core and extended banks)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df = df[~df.job_id.str.contains('mcdrop')].dropna(subset=['cond_id'])
    conds = df.groupby('model_id').cond_id.agg(set).to_dict()
    p = pd.Series(sorted(conds)).str.split('__', expand=True)
    m = pd.DataFrame({'model_id': sorted(conds), 'ds': p[0], 'arch': p[1], 'regime': p[2], 'seed': p[3].str[1:].astype(int), 'variant': p[4]})
    return m, conds


def acc(name, conds):
    return {'name': name, 'kind': 'acc', 'conds': sorted(conds)}


def specs(conds, prefix=''):
    """metric specs available in the condition set `conds` (the conditions common to the models of a job)."""
    p, out = prefix, []

    def have(cs):
        return all(c in conds for c in cs)

    def corr_ids(names, cs):
        return [[f'{cs}_{c}_s{s}' for s in range(1, 6)] for c in names]
    if p:
        clean, j5, j5r = f'{p}clean', f'{p}jpegN_q005', f'{p}jpegR_q005'
        jle = [c for c in conds if re.fullmatch(rf'{p}jpegN_q\d+', c) and int(c[-3:]) <= 10]
        mj = [c for c in conds if c.startswith(f'{p}mjpegN_qv')]
        wp = [c for c in conds if re.fullmatch(rf'{p}webpN_q\d+', c) and int(c.rsplit('q', 1)[1]) <= 10]
        cs = 'cstyle' if any(c.startswith(f'{p}cstyle_') for c in conds) else 'tinc'
        pre = f'{p}{cs}'
    else:
        clean, j5, j5r = 'clean_test', 'jpeg128_pil420_q005', None
        jle = [c for c in conds if re.fullmatch(r'jpeg128_pil420_q\d+', c) and int(c[-3:]) <= 10]
        wp = [c for c in conds if re.fullmatch(r'webp128_q\d+', c) and int(c[-3:]) <= 10]
        mj, pre = [], 'c10c'
    if have([clean]):
        out.append(acc('clean', [clean]))
    if have([j5]):
        out.append(acc('jpeg5', [j5]))
    if j5r and have([j5r]):
        out.append(acc('jpeg5_trainres', [j5r]))
    if jle:
        out.append(acc('jpeg_le10', jle))
    if mj:
        out.append(acc('mjpeg_mean', mj))
    if wp:
        out.append(acc('webp_le10', wp))
    g = corr_ids(CORR, pre)
    if all(have(x) for x in g):
        out.append({'name': 'mce', 'kind': 'ce', 'groups': g})
        out.append({'name': 'mce_disjoint', 'kind': 'ce', 'groups': corr_ids(DISJOINT, pre)})
    cb = sorted({re.fullmatch(r'cbar_(.+)_s\d', c).group(1) for c in conds if re.fullmatch(r'cbar_.+_s\d', c)})
    if len(cb) == 10 and all(have(x) for x in corr_ids(cb, 'cbar')):
        out.append({'name': 'cbar_mce', 'kind': 'ce', 'groups': corr_ids(cb, 'cbar')})
    if have(['c101']):
        out.append(acc('c101', ['c101']))
    hi = [c for c in conds if re.search(r'll_add_b[\d.]+_n[\d.]+$', c) and c.rsplit('_n', 1)[1] in ('0.06', '0.10', '0.15')]
    n0 = [c for c in conds if re.search(r'll_add_b[\d.]+_n0\.00$', c)]
    if hi:
        out.append(acc('lowlight_hi_noise', hi))
    if n0:
        out.append(acc('lowlight_noise0', n0))
    if have([clean, j5]):
        out.append({'name': 'retention', 'kind': 'ratio', 'num': [j5], 'den': [clean]})
    return out


def common(conds, ids):
    s = None
    for i in ids:
        s = set(conds[i]) if s is None else s & set(conds[i])
    return s or set()


def pair(name, a, b, family, a_label='', b_label='', metrics=None):
    """a, b: DataFrames of models; paired by seed order over the common seeds."""
    seeds = sorted(set(a.seed) & set(b.seed))
    ia = [a[a.seed == s].model_id.iloc[0] for s in seeds]
    ib = [b[b.seed == s].model_id.iloc[0] for s in seeds]
    if len(seeds) < 2:
        return None
    p = {'name': name, 'a': ia, 'b': ib, 'family': family, 'a_label': a_label, 'b_label': b_label}
    if metrics:
        p['metrics'] = metrics
    return p


def sel(m, **kw):
    q = m
    for k, v in kw.items():
        q = q[q[k] == v] if not isinstance(v, (list, set)) else q[q[k].isin(v)]
    return q


def job(jid, arch, mspec, pairs):
    pairs = [p for p in pairs if p]
    ids = {i for p in pairs for i in p['a'] + p['b']}
    return {'job_id': jid, 'type': 'a01', 'arch': LONG[arch], 'what': 'contrast', 'metrics': mspec, 'pairs': pairs}, ids


def _emit(nb, joblist, sources, label, datasets):
    for j in joblist:
        jobs.validate_job(j)
    with open(os.path.join(REV, 'jobs', f'{nb}.jsonl'), 'w', newline=chr(10)) as f:
        f.write(jobs.dump_manifest(joblist))
    return {'notebook': nb, 'part': label, 'jobs': len(joblist), 'pairs': sum(len(j['pairs']) for j in joblist), 'datasets': sorted(datasets)}


def visible():
    """{label: set of dataset fragments it can attach}: its own plus the ones shared with it."""
    v = {lab: {d for d in DS.values() if OWNERS[d] == lab} for lab in LABELS}
    for lab, frags in SHARES.items():
        v[lab] |= set(frags)
    return v


def write(nb, joblist, sources):
    """A notebook can attach only the datasets visible to its account: every pair goes to a part (label) that sees ALL the datasets holding its models (preferring the
    label that owns most of them); the notebook is named `nb` when the whole block runs in one part, else `nb_<label>`. Pairs that no part sees completely are recorded
    in tools/contrast_blocked.json with the dataset fragments that would have to be shared."""
    vis = visible()
    per = {}
    for j in joblist:
        by = {}
        for p in j['pairs']:
            need = set().union(*[OWNER_OF[m] for m in p['a'] + p['b']])
            cands = [lab for lab in vis if need <= vis[lab]]
            if cands:
                lab = max(cands, key=lambda x: sum(OWNERS[d] == x for d in need))
                by.setdefault(lab, []).append(p)
            else:
                BLOCKED.append({'notebook': nb, 'job': j['job_id'], 'pair': p['name'], 'owners': sorted({OWNERS[d] for d in need}), 'datasets': sorted(need)})
        for lab, ps in by.items():
            per.setdefault(lab, []).append(dict(j, pairs=ps))
    out = []
    for lab, jl in sorted(per.items()):
        name = nb if len(per) == 1 and not any(b['notebook'] == nb for b in BLOCKED) else f'{nb}_{lab}'
        need = set().union(*[OWNER_OF[m] for j in jl for p in j['pairs'] for m in p['a'] + p['b']])
        out.append(_emit(name, jl, sources, lab, need))
    return out


def transfer_blocks():
    out = []
    plans = [('C_R04a', ['R04a'], 'gt', 'gtsrb', ['pre', 'scr'], ['mnv3', 'shuf', 'mvit']), ('C_R04b', ['R04b'], 'fd', 'food_disjoint', ['pre', 'scr'], ['mvit']),
             ('C_R04c', ['R04c'], 'fd', 'food_disjoint', ['pre', 'scr'], ['mnv3']), ('C_R04d', ['R04d'], 'fd', 'food_disjoint', ['pre', 'scr'], ['shuf']),
             ('C_R05a', ['R05a'], 'tb', 'tin_AtoB', ['pre', 'scr', 'tinA'], ['mnv3']), ('C_R05b', ['R05b'], 'tb', 'tin_AtoB', ['pre', 'scr', 'tinA'], ['mvit']),
             ('C_R05c', ['R05c'], 'tb', 'tin_AtoB', ['pre', 'scr', 'tinA'], ['shuf']), ('C_R06a', ['R06a'], 'ti', 'tin200', ['pre', 'scr'], ['mnv3']),
             ('C_R06bc', ['R06b', 'R06c'], 'ti', 'tin200', ['pre', 'scr'], ['mvit']), ('C_R06d', ['R06d'], 'ti', 'tin200', ['pre', 'scr'], ['shuf'])]
    for nb, srcs, prefix, label, regimes, archs in plans:
        m, conds = table(srcs)
        jl = []
        for arch in archs:
            mm = sel(m, arch=arch, ds=prefix)
            ids = list(mm.model_id)
            ms = specs(common(conds, ids), prefix)
            arms = {r: sel(mm, regime=r) for r in regimes}
            prs = [pair(f'{label}:{a}-{b}', arms[a], arms[b], f'{label}', a, b) for a, b in (('pre', 'scr'), ('tinA', 'scr'), ('pre', 'tinA')) if a in arms and b in arms]
            j, _ = job(f'{nb}__a01__{arch}__contrast', arch, ms, prs)
            jl.append(j)
        out += write(nb, jl, srcs)
    return out


def aug_blocks():
    out = []
    plans = {'mnv3': (['R09a_s1', 'R09b_s1', 'R09b_s3'], ['R03a']), 'shuf': (['R09a_s2', 'R09b_s2', 'R09b_s4'], ['R03b']), 'mvit': (['R09a_s3', 'R09a_s4', 'R09b_s4'], ['R03c_s1', 'R03c_s2'])}
    for arch, (aug_nb, base_nb) in plans.items():
        ma, ca = table(aug_nb)
        mb, cb = table(base_nb)
        ma, mb = sel(ma, arch=arch), sel(mb, arch=arch, variant='base')
        mb = mb[mb.seed.isin(SEEDS)]
        ma = ma[ma.seed.isin(SEEDS)]
        m = pd.concat([ma, mb], ignore_index=True)
        conds = {**ca, **cb}
        m['arm'] = m.regime + '_' + m.variant
        arm = {a: g for a, g in m.groupby('arm')}
        pol = ['photo', 'photo_heldout', 'webp_only', 'bright_only', 'augmix_photo', 'lowpass', 'augmix', 'pixmix']
        ids = list(m.model_id)
        ms = specs(common(conds, ids))
        prs = []
        for p in pol:
            if f'pre_{p}' in arm:
                prs.append(pair(f'pre_{p}-pre_base', arm[f'pre_{p}'], arm['pre_base'], 'targeted', f'pre_{p}', 'pre_base'))
            if f'pre_{p}' in arm and f'scr_{p}' in arm:
                prs.append(pair(f'pre_{p}-scr_{p}', arm[f'pre_{p}'], arm[f'scr_{p}'], 'targeted', f'pre_{p}', f'scr_{p}'))
        for a, b in (('pre_photo', 'pre_augmix'), ('pre_photo', 'pre_pixmix')):
            if a in arm and b in arm:
                prs.append(pair(f'{a}-{b}', arm[a], arm[b], 'general', a, b))
        j, _ = job(f'C_aug_{arch}__a01__{arch}__contrast', arch, ms, prs)
        out += write(f'C_aug_{arch}', [j], aug_nb + base_nb)
    return out


def prevention_block():
    m, conds = table(['R11_s1', 'R11_s2', 'R11_s3'])
    m = sel(m, ds='c10', arch='mnv3')
    m['ps'] = m.variant.str.extract(r'ps(\d+)')[0].astype(int)
    m['de'] = m.variant.str.startswith('dn2250')
    base, cb = table(['R03a'])
    base = sel(base, arch='mnv3', variant='base')
    base = base[base.seed.isin(SEEDS)]
    r10, c10 = table(['R10_s1'])
    r10 = sel(r10, arch='mnv3', variant='dn2250')
    allc = {**conds, **cb, **c10}

    def arm(frame, regime, de):
        a = sel(frame, regime=regime)
        a = a[a.de == de] if 'de' in a else a
        return a

    def pairs_for(de, ms_names, regimes_ref):
        prs = []
        t = {r: arm(m, r, de) for r in ('tinstd', 'tinphoto', 'tinphotoho')}
        for a, b, role in (('tinphoto', 'tinstd', 'primary'), ('tinphotoho', 'tinstd', 'secondary'), ('tinphoto', 'tinphotoho', 'secondary')):
            if len(t[a]) and len(t[b]):
                aa, bb = t[a].assign(seed=t[a].ps * 10000 + t[a].seed), t[b].assign(seed=t[b].ps * 10000 + t[b].seed)         # pairs (pre-training seed, fine-tuning seed)
                prs.append(pair(f'{"n2250" if de else "full"}:{a}-{b}', aa, bb, f'{"n2250" if de else "full"}_{role}', a, b, ms_names))
        ref = (r10 if de else base)
        for a in ('tinphoto', 'tinstd'):
            for rname, rr in (('imagenet', 'pre'), ('random', 'scr')):
                refm = sel(ref, regime=rr)
                ta = t[a].copy()
                if not len(ta) or not len(refm):
                    continue
                ia, ib = [], []
                for _, r in ta.sort_values(['ps', 'seed']).iterrows():
                    if (refm.seed == r.seed).any():
                        ia.append(r.model_id)
                        ib.append(refm[refm.seed == r.seed].model_id.iloc[0])
                if len(ia) >= 2:
                    prs.append({'name': f'{"n2250" if de else "full"}:{a}-{rname}', 'a': ia, 'b': ib, 'family': f'{"n2250" if de else "full"}_reference', 'a_label': a, 'b_label': rname,
                                **({'metrics': ms_names} if ms_names else {})})
        return prs
    full_ids = [i for i in list(m[~m.de].model_id) + list(base.model_id) if i in allc]
    de_ids = [i for i in list(m[m.de].model_id) + list(r10.model_id) if i in allc]
    ms_full = specs(common(allc, full_ids))
    ms_de = [x for x in specs(common(allc, de_ids)) if x['name'] in ('clean', 'jpeg5', 'retention')]
    j1, _ = job('C_prev_full__a01__mnv3__contrast', 'mnv3', ms_full, pairs_for(False, None, None))
    j2, _ = job('C_prev_n2250__a01__mnv3__contrast', 'mnv3', ms_de, pairs_for(True, None, None))
    return write('C_prev', [j1, j2], ['R11_s1', 'R11_s2', 'R11_s3', 'R03a', 'R10_s1'])


def dataeff_block():
    jl, srcs = [], []
    for arch, nb, base_nb in (('mnv3', 'R10_s1', 'R03a'), ('shuf', 'R10_s2', 'R03b'), ('mvit', 'R10_s3', 'R03c_s1')):
        m, c = table([nb])
        m = sel(m, arch=arch)
        b, cb = table([base_nb])
        b = sel(b, arch=arch, variant='base')
        b = b[b.seed.isin(SEEDS)].assign(variant='dn45000')
        conds = {**c, **cb}
        mm = pd.concat([m, b], ignore_index=True)
        ms = [x for x in specs(common(conds, list(mm.model_id))) if x['name'] in ('clean', 'jpeg5', 'retention')]
        prs = [pair(f'n={v}:pre-scr', sel(mm, variant=v, regime='pre'), sel(mm, variant=v, regime='scr'), 'dataeff', 'pre', 'scr') for v in ('dn500', 'dn2250', 'dn10000', 'v1de', 'dn45000')]
        j, _ = job(f'C_dataeff__a01__{arch}__contrast', arch, ms, prs)
        jl.append(j)
        srcs += [nb, base_nb]
    return write('C_dataeff', jl, srcs)


def ladder_blocks():
    out = []
    plans = {'mnv3': (['R08a_s1', 'R08a_s2', 'R08b_s1'], 'R03a'), 'shuf': (['R08b_s1'], 'R03b'), 'mvit': (['R08b_s2'], 'R03c_s1')}
    for arch, (lad, base_nb) in plans.items():
        m, c = table(lad)
        m = sel(m, arch=arch)
        b, cb = table([base_nb])
        b = sel(b, arch=arch, variant='base')
        b = b[b.seed.isin(SEEDS)]
        b = b.assign(variant=b.regime + '_base')
        conds = {**c, **cb}
        mm = pd.concat([m, b], ignore_index=True)
        ms = [acc('clean', ['clean_test']), acc('jpeg5', ['jpeg128_pil420_q005']), acc('jpeg_mean', [f'jpeg128_pil420_q{q:03d}' for q in (3, 5, 8, 10)]),
              {'name': 'ce_s3', 'kind': 'ce', 'groups': [[f'c10c_{x}_s3'] for x in CORR]}, {'name': 'retention', 'kind': 'ratio', 'num': ['jpeg128_pil420_q005'], 'den': ['clean_test']}]
        arms = {v: g for v, g in mm.groupby('variant')}
        prs = []
        for v in sorted(arms):
            if v in ('pre_base', 'scr_base'):
                continue
            for ref in ('reinitF0', 'scr_base'):
                if ref in arms and v != ref:
                    prs.append(pair(f'{v}-{ref}', arms[v], arms[ref], 'ladder', v, ref))
        j, _ = job(f'C_ladder_{arch}__a01__{arch}__contrast', arch, ms, prs)
        out += write(f'C_ladder_{arch}', [j], lad + [base_nb])
    return out


def stitch_block():
    m, c = table(['R08c_s2'])
    jl = []
    for arch in ('mnv3', 'shuf', 'mvit'):
        mm = sel(m, arch=arch)
        p = mm.variant.str.extract(r'F(?P<front>pre|scr|raw)(?P<fs>\d*)B(?P<back>pre|scr)(?P<bs>\d+)c(?P<cut>\d+)$')
        mm = pd.concat([mm, p], axis=1)
        mm['cut'] = mm.cut.astype(int)
        mm['seed'] = mm.bs.astype(int)                                                    # paired by the back receiver
        ms = [acc('clean', ['clean_test']), acc('jpeg5', ['jpeg128_pil420_q005']), {'name': 'retention', 'kind': 'ratio', 'num': ['jpeg128_pil420_q005'], 'den': ['clean_test']}]
        prs = []
        for cut, g in mm.groupby('cut'):
            def t(front, back, same):
                x = g[(g.front == front) & (g.back == back)]
                return x[(x.fs == x.bs) == same] if front != 'raw' else x
            prs.append(pair(f'cut{cut}:scrF-preF|backpre', t('scr', 'pre', True), t('pre', 'pre', False), 'stitching', 'scr front', 'pre front (back pre)'))
            prs.append(pair(f'cut{cut}:scrF-preF|backscr', t('scr', 'scr', False), t('pre', 'scr', True), 'stitching', 'scr front', 'pre front (back scr)'))
            if arch != 'mvit':
                prs.append(pair(f'cut{cut}:rawF-scrF|backscr', t('raw', 'scr', True), t('scr', 'scr', False), 'stitching', 'raw ImageNet front', 'scr front (back scr)'))
        j, _ = job(f'C_stitch__a01__{arch}__contrast', arch, ms, prs)
        jl.append(j)
    return write('C_stitch', jl, ['R08c_s2'])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--owners', required=True, help='JSON {dataset fragment: owner label p1..p4}')
    ap.add_argument('--shares', help='JSON {label: [dataset fragment, ...]} datasets shared with a label')
    a = ap.parse_args()
    OWNERS.update(json.load(open(a.owners)))
    if a.shares:
        SHARES.update({k: set(v) for k, v in json.load(open(a.shares)).items()})
    info = transfer_blocks() + aug_blocks() + prevention_block() + dataeff_block() + ladder_blocks() + stitch_block()
    json.dump(info, open(os.path.join(HERE, 'contrast_index.json'), 'w'), indent=1)
    json.dump(BLOCKED, open(os.path.join(HERE, 'contrast_blocked.json'), 'w'), indent=1)
    for i in info:
        print(f"{i['notebook']:20s} part={i['part']} jobs={i['jobs']} pairs={i['pairs']:3d} datasets={len(i['datasets'])}")
    print(len(info), 'notebooks,', sum(i['pairs'] for i in info), 'pairs runnable;', len(BLOCKED), 'pairs blocked (need shared datasets)')


if __name__ == '__main__':
    main()
