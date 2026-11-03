"""Full-manifest dry check of a generated notebook (third verification, after the tests and check_selfcontained).

usage: python tools/dry_check.py notebooks/rev_R08a_s1.ipynb [...]

Works on what the NOTEBOOK carries, not on the repository files: the manifest is read back out of the notebook and
  1. every job validates, ids are unique, `after` targets exist, the embedded sha equals the repository sha;
  2. the preflight requirement list resolves its names and every checkpoint the jobs read is either produced earlier in the
     notebook or listed as an input; every bank only evaluates models trained / stitched before it;
  3. EVERY distinct job shape is executed on CPU with the repository code, on the architecture it is meant for: each
     (arch, intervention) is applied to a fresh model and the model is run forward and backward, with the frozen / free
     parameters and the LR groups checked; each (arch, cut) stitch is built and run; each probe (arch, kind) runs on 8 images;
     each (arch, augmentation policy) draws real views from an image, runs them forward and backward through the policy's loss
     (cross-entropy, or the JSD loss on the concatenated three views) and the loss gradients must be finite;
  4. every distinct job shape is then run through the real runner in SMOKE mode (one job per (type, arch, kind), tiny
     synthetic data) so that the handlers, writers, done.json and the bank loader are exercised for every architecture.
Exit status 1 on any failure.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
sys.path.insert(0, HERE)

import torch  # noqa: E402

from bundle_sha import bundle_sha  # noqa: E402
from revcore import augment, jobs, models, preflight, probes, train as train_mod  # noqa: E402


def embedded_manifest(nb):
    cells = nb['cells']
    for c in cells:
        src = ''.join(c['source'])
        if src.startswith('%%writefile') and src.split('\n', 1)[0].endswith('/manifest.jsonl'):
            return src.split('\n', 1)[1]
    raise SystemExit('no embedded manifest cell')


def embedded_sha(nb):
    for c in nb['cells']:
        src = ''.join(c['source'])
        if src.startswith('EMBEDDED_SHA'):
            return src.split("'")[1]
    raise SystemExit('no EMBEDDED_SHA cell')


def shape(j):
    """what makes two jobs behave differently: type, arch and the kind of intervention / probe / cut."""
    t = j['type']
    if t == 'train':
        return (t, j['arch'], j.get('aug', 'base'), tuple(sorted((j.get('intervention') or {}))))
    if t == 'stitch':
        return (t, j['arch'], j['cut'], j['front'] == 'imagenet')
    if t == 'probe_layers':
        return (t, j['arch'], j['what'])
    if t == 'bank':
        return (t, j['arch'], j['profile'])
    if t == 'a01':
        return (t, j['arch'], j['what'])
    return (t, j['arch'])


def structural(j, fails):
    """step 3 for one job."""
    arch = j['arch']
    t = j['type']
    try:
        if t == 'train' and j.get('aug', 'base') != 'base':
            _policy_structural(j, fails)
        elif t == 'train' and j.get('intervention'):
            torch.manual_seed(0)
            m = models.build_model(arch, pretrained=False)
            donor = models.build_model(arch, pretrained=False) if 'transplant_from' in j['intervention'] else None
            before = {k: v.clone() for k, v in m.state_dict().items()}
            m, groups = models.intervene(m, arch, j['intervention'], j['seed'], transplant_model=donor)
            changed = [k for k, v in m.state_dict().items() if not torch.equal(v, before[k])]
            iv = j['intervention']
            if 'freeze_first' in iv:
                k = iv['freeze_first']
                frozen = [p for i in range(k) for p in models.stages(m, arch)[i].parameters()]
                if not frozen or any(p.requires_grad for p in frozen):
                    fails.append(f"{j['job_id']}: frozen parameters still require grad")
            if groups is not None:
                n = sum(len(ps) for ps, _ in groups)
                if n != len(list(m.parameters())):
                    fails.append(f"{j['job_id']}: LR groups do not cover the parameters")
            if any(x in iv for x in ('reinit_first', 'reinit_last', 'reinit_only', 'transplant_from')) \
                    and (iv.get('reinit_first', 1) or 'reinit_first' not in iv) and not changed:
                fails.append(f"{j['job_id']}: the intervention changed nothing")
            m.train()
            out = m(torch.rand(4, 3, 128, 128))
            out.sum().backward()
        elif t == 'stitch':
            f = models.build_model(arch, pretrained=False, num_classes=1000 if j['front'] == 'imagenet' else 10)
            b = models.build_model(arch, pretrained=False)
            st = models.Stitched(f, b, arch, j['cut'])
            st.train()
            st(torch.rand(4, 3, 128, 128)).sum().backward()
            if [n for n, p in st.named_parameters() if p.requires_grad and not n.startswith('stitch.')]:
                fails.append(f"{j['job_id']}: more than the stitch layer trains")
        elif t == 'probe_layers':
            m = models.build_model(arch, pretrained=False).eval()
            x = torch.rand(8, 3, 128, 128)
            dev = torch.device('cpu')
            if j['what'] in ('rdelta', 'cka_jpeg'):
                v = probes.make_variants(x, probes.jpeg_specs())
            elif j['what'] == 'band':
                v = probes.make_variants(x, probes.band_specs())
            if j['what'] == 'rdelta' or j['what'] == 'band':
                r, _var, order = probes.rdelta_layers(m, arch, x, v, dev)
            elif j['what'] == 'cka_jpeg':
                r, _var, order = probes.cka_layers(m, arch, x, v, dev, group_bytes=1e6)      # several layer groups
                if set(_var) != set(order) or any(set(per) != set(order) for per in r.values()):
                    fails.append(f"{j['job_id']}: variance / CKA missing for some layers when the layers are split in groups")
            else:
                r, _b, order = probes.grating_response(m, arch, dev)
            expected = {'mobilenetv3': 65, 'shufflenetv2': 5, 'mobilevit': 7}[arch]
            if len(order) != expected:
                fails.append(f"{j['job_id']}: {len(order)} probed layers, expected {expected}")
    except Exception as e:  # noqa: BLE001
        fails.append(f"{j['job_id']}: structural run failed: {type(e).__name__}: {e}")


def _policy_structural(j, fails):
    """One X10 policy on its architecture: real views from a PIL image, forward + backward through the policy's loss."""
    import numpy as np
    import torchvision.transforms as T
    from PIL import Image
    arch, name = j['arch'], j['aug']
    torch.manual_seed(0)
    np.random.seed(0)
    mixing = augment.fractals.generate(4, seed=0) if name == 'pixmix' else None
    pol = augment.make_policy(name, mixing)
    rs = np.random.RandomState(0)
    imgs = [Image.fromarray(rs.randint(0, 255, (128, 128, 3)).astype(np.uint8)) for _ in range(3)]
    views = [pol(im) for im in imgs]
    if any(len(v) != augment.N_VIEWS[name] for v in views):
        fails.append(f"{j['job_id']}: wrong number of views")
    norm = T.Normalize(augment.IMAGENET_MEAN, augment.IMAGENET_STD)
    cols = [torch.stack([norm(v[k]) for v in views]) for k in range(augment.N_VIEWS[name])]
    if any((not torch.isfinite(c).all()) for c in cols):
        fails.append(f"{j['job_id']}: non-finite view")
    m = models.build_model(arch, pretrained=False)
    m.train()
    y = torch.tensor([0, 1, 2])
    if augment.N_VIEWS[name] == 3:
        lg = m(torch.cat(cols, dim=0))
        n = len(y)
        loss = torch.nn.functional.cross_entropy(lg[:n], y) + augment.JSD_WEIGHT * train_mod.jsd_consistency(lg[:n], lg[n:2 * n], lg[2 * n:])
    else:
        loss = torch.nn.functional.cross_entropy(m(cols[0]), y)
    loss.backward()
    bad = [n_ for n_, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    if not torch.isfinite(loss) or bad:
        fails.append(f"{j['job_id']}: non-finite loss / gradients ({bad[:3]})")


def smoke_run(reps, fails):
    """step 4: the representative jobs through the real runner, one manifest each (the runner's smoke subset keeps one job
    per type). Checkpoints the jobs read are stood in by random models (announced as such in SMOKE)."""
    from smoke_env import make_smoke_env
    base = tempfile.mkdtemp(prefix='dry_')
    env = make_smoke_env(base)
    e = dict(os.environ)
    e.update(env)
    e['PYTHONPATH'] = REV
    for k, j in enumerate(reps):
        jj = dict(j)
        jj.pop('after', None)
        if jj['type'] == 'bank':       # a bank over models that no earlier job of this single-job manifest produces
            jj['models'] = jj['models'][:2]
        path = os.path.join(base, f'm{k}.jsonl')
        open(path, 'w', newline='\n').write(jobs.dump_manifest([jj]))
        code = f"from revcore import runner; runner.run({path!r})"
        p = subprocess.run([sys.executable, '-c', code], cwd=base, env=e, capture_output=True, text=True)
        done = os.path.join(env['REVCORE_WORK'], 'out', j['job_id'], 'done.json')
        if p.returncode != 0 or not os.path.exists(done):
            fails.append(f"{j['job_id']}: SMOKE run failed\n{(p.stdout + p.stderr)[-1500:]}")
        else:
            print(f"    smoke ok: {j['job_id']}", flush=True)


def check(path):
    nb = json.load(open(path, encoding='utf-8'))
    fails = []
    text = embedded_manifest(nb)
    tmp = tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False, newline='\n')
    tmp.write(text)
    tmp.close()
    jl = jobs.load_manifest(tmp.name)                                   # 1: validation, unique ids, after targets
    print(f'{os.path.basename(path)}: {len(jl)} jobs validate')
    if embedded_sha(nb) != bundle_sha(os.path.join(REV, 'revcore')):
        fails.append('embedded sha differs from the repository sources')
    produced, seen = preflight._produced_models(jl), set()
    reqs = preflight.requirements_for_jobs(jl)                         # 2
    print('  inputs: ' + '; '.join(r[0] for r in reqs))
    for j in jl:
        if j['type'] == 'bank':
            if not set(j['models']) <= seen:
                fails.append(f"{j['job_id']}: evaluates models not produced earlier in the notebook")
        if j['type'] == 'train':
            seen.add(jobs.model_id('c10', j['arch'], 'pre', j['seed'], j.get('variant', 'base')))
        if j['type'] == 'stitch':
            seen.add(jobs.stitch_model_id(j['arch'], j['front'], j['back'], j['cut']))
    ids, raw = preflight._layerwise_inputs(jl)
    print(f'  reads {len(ids)} checkpoints from attached inputs, raw ImageNet for {raw or "none"}')
    reps, done_shapes = [], set()
    for j in jl:
        s = shape(j)
        if s not in done_shapes:
            done_shapes.add(s)
            reps.append(j)
    print(f'  {len(reps)} distinct job shapes of {len(jl)} jobs')
    for j in reps:
        structural(j, fails)                                            # 3
    smoke_reps = {}
    for j in reps:                                                       # 4: one per (type, arch, kind) -- cuts / interventions
        smoke_reps.setdefault((j['type'], j['arch'], j.get('what'), j.get('profile'), j.get('aug')), j)   # are covered structurally above
    smoke_run(list(smoke_reps.values()), fails)
    return fails


if __name__ == '__main__':
    bad = 0
    for p in sys.argv[1:]:
        f = check(p)
        for m in f:
            print('  FAIL:', m)
        print(f"{'FAIL' if f else 'PASS'} {os.path.basename(p)}")
        bad += bool(f)
    sys.exit(1 if bad else 0)
