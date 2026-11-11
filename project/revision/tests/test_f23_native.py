"""F23: native (un-normalised) input option for the MobileViT ImageNet weights: the forward pre-hook, Stitched with a native raw front,
the job validation, and R13a / R13b through the real runner in SMOKE mode."""
import os
import shutil
import sys

import pandas as pd
import pytest
import torch

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
sys.path.insert(0, REV)
sys.path.insert(0, os.path.join(REV, 'tools'))

from revcore import config, jobs, models  # noqa: E402
from test_a01 import IDENTITY, run_manifest, smoke  # noqa: E402,F401


def _norm(x):
    mean = torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def test_native_hook_gives_the_raw_input_to_the_first_stage():
    torch.manual_seed(0)
    plain = models.build_model('mobilevit', pretrained=False).eval()
    native = models.make_native_input(models.build_model('mobilevit', pretrained=False), 'mobilevit').eval()
    native.load_state_dict(plain.state_dict())
    x_raw = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        # a native model fed the normalised batch computes exactly what the plain model computes on the raw image
        assert torch.allclose(native(_norm(x_raw)), plain(x_raw), atol=1e-5)
        # and the option matters: without it the normalised batch gives a different output
        assert not torch.allclose(plain(_norm(x_raw)), plain(x_raw), atol=1e-3)
        # the stage-by-stage path (stitching, probes) is covered too
        assert torch.allclose(models.forward_units(native, 'mobilevit', _norm(x_raw), 0, 2), models.forward_units(plain, 'mobilevit', x_raw, 0, 2), atol=1e-5)
    assert set(native.state_dict()) == set(plain.state_dict())            # no new state-dict keys


def test_stitched_native_front_and_its_shell():
    torch.manual_seed(1)
    front, back = models.build_model('mobilevit', pretrained=False, num_classes=1000), models.build_model('mobilevit', pretrained=False)
    st = models.Stitched(front, back, 'mobilevit', 2, 64, front_native=True).eval()
    st_plain = models.Stitched(front, back, 'mobilevit', 2, 64).eval()
    st_plain.load_state_dict(st.state_dict())
    x_raw = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(st(_norm(x_raw)), st_plain(x_raw), atol=1e-5)
        assert not torch.allclose(st_plain(_norm(x_raw)), st_plain(x_raw), atol=1e-3)
    shell = models.Stitched.shell('mobilevit', 2, 1000, 64, front_native=True).eval()
    shell.load_state_dict(st.state_dict())
    with torch.no_grad():
        assert torch.allclose(shell(_norm(x_raw)), st(_norm(x_raw)), atol=1e-5)


def load(nb):
    return jobs.load_manifest(os.path.join(REV, 'jobs', f'{nb}.jsonl'))


def test_manifests_are_valid_and_scoped():
    a, b = load('R13a'), load('R13b')
    assert {j['type'] for j in a} == {'stitch', 'bank', 'probe_layers'} and sum(j['type'] == 'stitch' for j in a) == 6
    assert all(j['front'] == 'imagenet_native' for j in a if j['type'] == 'stitch')
    assert [j['variant'] for j in b if j['type'] == 'train'] == ['native'] * 3
    bad = dict(a[0], arch='mobilenetv3', back='c10__mnv3__scr__s42__base')
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job(bad)                                            # native raw front is MobileViT only
    t = dict(b[0], arch='mobilenetv3')
    with pytest.raises(jobs.JobSpecError):
        jobs.validate_job(t)
    assert jobs.stitch_model_id('mobilevit', 'imagenet_native', 'c10__mvit__scr__s42__base', 2).endswith('__FrawnBscr42c2')


@pytest.mark.skipif(shutil.disk_usage(os.path.expanduser('~')).free < 1.5e9,
                    reason='SMOKE training crashes (access violation) on this machine when less than 1.5 GB of disk is free')
def test_r13_jobs_run_in_smoke(smoke):
    base, env = smoke
    a = os.path.join(base, 'w_r13a')
    run_manifest(base, env, a, load('R13a'))
    out = os.path.join(a, 'out')
    done = sorted(d for d in os.listdir(out) if os.path.exists(os.path.join(out, d, 'done.json')))
    assert any('stitch' in d for d in done) and any('bank' in d for d in done) and any('probe' in d for d in done), done
    probe = [d for d in done if 'probe' in d][0]
    csvs = [f for f in os.listdir(os.path.join(out, probe)) if f.endswith('.csv') and 'probe' in f]
    df = pd.read_csv(os.path.join(out, probe, csvs[0]))
    assert set(df.regime) == {'raw_native'} and df.model_id.str.startswith('imagenet_native__').all()
    st = [d for d in done if 'stitch' in d][0]
    mdl = pd.read_csv(os.path.join(out, st, 'models.csv'))
    assert mdl.variant.iloc[0].startswith('FrawnB')
    b = os.path.join(base, 'w_r13b')
    run_manifest(base, env, b, load('R13b'))
    done_b = [d for d in os.listdir(os.path.join(b, 'out')) if os.path.exists(os.path.join(b, 'out', d, 'done.json'))]
    assert any('train' in d for d in done_b)
