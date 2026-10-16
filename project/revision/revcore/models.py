"""Model construction. `build_model` reproduces the v1 core block (cell 5) exactly.

Pretrained weights come from one of (in priority order):
  1. ImageNet state_dict files exported by R00 (dataset fragment `tlcnn-weights`, or the
     directory in REVCORE_WEIGHTS); loading them is verified in R00 to give a model that
     is parameter-identical to the v1 library download path.
  2. The torchvision / timm library download (v1 path) -- only when
     REVCORE_ALLOW_DOWNLOAD=1 (internet-on notebooks: R00).
  3. SMOKE mode only: random initialisation, announced loudly. Never used in real runs.
Anything else raises (no silent fallbacks).
"""
import hashlib
import os
import warnings

import torch
import torch.nn as nn
import timm
from torchvision.models import (mobilenet_v3_small, MobileNet_V3_Small_Weights,
                                shufflenet_v2_x0_5, ShuffleNet_V2_X0_5_Weights)

from . import config

EXPECTED_PARAM_COUNTS = {
    'mobilenetv3': 1_528_106,
    'shufflenetv2': 352_042,
    'mobilevit': 954_234,
}


class WeightsUnavailable(RuntimeError):
    pass


def weights_filename(arch):
    return f'imagenet__{arch}.pt'


def _weights_dirs():
    dirs = []
    if os.environ.get('REVCORE_WEIGHTS'):
        dirs.append(os.environ['REVCORE_WEIGHTS'])
    dirs.append(config.weights_dir())
    found = config.find_input('tlcnn-weights', required=False)
    if found:
        dirs.append(found)
    return dirs


def find_weights_file(arch):
    name = weights_filename(arch)
    for d in _weights_dirs():
        for root, _dirs, files in os.walk(d):
            if name in files:
                return os.path.join(root, name)
    return None


def _build_tv(arch, weights):
    if arch == 'mobilenetv3':
        return mobilenet_v3_small(weights=weights)
    return shufflenet_v2_x0_5(weights=weights)


def _tv_weights_enum(arch):
    return MobileNet_V3_Small_Weights.IMAGENET1K_V1 if arch == 'mobilenetv3' \
        else ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1


def _replace_head(model, arch, num_classes):
    if arch == 'mobilenetv3':
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _pretrained_source(arch, source='auto'):
    if source == 'download':
        return 'download', None
    wf = find_weights_file(arch)
    if source == 'file':
        if not wf:
            raise WeightsUnavailable(f"no exported weights file for '{arch}'")
        return 'file', wf
    if wf:
        return 'file', wf
    if os.environ.get('REVCORE_ALLOW_DOWNLOAD') == '1':
        return 'download', None
    if config.SMOKE:
        return 'smoke', None
    raise WeightsUnavailable(
        f"pretrained weights for '{arch}' not found: attach the dataset whose folder name "
        f"contains 'tlcnn-weights' (produced by R00) or run with internet on and "
        f"REVCORE_ALLOW_DOWNLOAD=1")


def build_model(arch: str, pretrained: bool, num_classes: int = 10, source: str = 'auto') -> nn.Module:
    if arch not in EXPECTED_PARAM_COUNTS:
        raise KeyError(f"Unknown arch '{arch}'")
    src, path = _pretrained_source(arch, source) if pretrained else ('none', None)

    if arch in ('mobilenetv3', 'shufflenetv2'):
        if src == 'download':
            model = _build_tv(arch, _tv_weights_enum(arch))
        else:
            model = _build_tv(arch, None)
            if src == 'file':
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        _replace_head(model, arch, num_classes)
    else:
        if src == 'download':
            model = timm.create_model('mobilevit_xxs', pretrained=True, num_classes=num_classes)
        else:
            model = timm.create_model('mobilevit_xxs', pretrained=False, num_classes=num_classes)
            if src == 'file':
                sd = torch.load(path, map_location='cpu', weights_only=True)
                skip = {k for k in sd if k.startswith('head.fc.') or k.startswith('classifier.')}
                sd = {k: v for k, v in sd.items() if k not in skip}
                missing, unexpected = model.load_state_dict(sd, strict=False)
                bad_missing = [k for k in missing if not (k.startswith('head.fc.') or k.startswith('classifier.'))]
                if bad_missing or unexpected:
                    raise RuntimeError(f"mobilevit weights mismatch: missing={bad_missing} "
                                       f"unexpected={list(unexpected)}")
    if src == 'smoke':
        warnings.warn(f"SMOKE: pretrained weights for {arch} replaced by random init "
                      f"(never valid for real runs)")
        print(f"[SMOKE] pretrained weights for {arch} replaced by random init", flush=True)

    if num_classes == 10 and arch in EXPECTED_PARAM_COUNTS:
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        expected = EXPECTED_PARAM_COUNTS[arch]
        assert n == expected, (
            f"{arch}: param count {n:,} != expected {expected:,} -- torchvision/timm "
            "version drift. This model is not the one the paper's ground-truth numbers "
            "were measured on."
        )
    return model


def export_imagenet_weights(arch, out_dir):
    """Download the 1000-class ImageNet weights through the library (v1 path) and write the
    state_dict to `out_dir/imagenet__{arch}.pt`. Returns a metadata dict (sha256, tag)."""
    os.makedirs(out_dir, exist_ok=True)
    if arch in ('mobilenetv3', 'shufflenetv2'):
        enum = _tv_weights_enum(arch)
        model = _build_tv(arch, enum)
        tag = f'torchvision:{enum.__class__.__name__}.{enum.name}'
        url = enum.url
    else:
        model = timm.create_model('mobilevit_xxs', pretrained=True)
        cfg = model.pretrained_cfg
        tag = f"timm:{cfg.get('architecture', 'mobilevit_xxs')}.{cfg.get('tag', '')}"
        url = cfg.get('hf_hub_id') or cfg.get('url') or ''
    path = os.path.join(out_dir, weights_filename(arch))
    torch.save(model.state_dict(), path)
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    return {'arch': arch, 'file': os.path.basename(path), 'sha256': sha, 'tag': tag,
            'source': url, 'timm_version': timm.__version__, 'torch_version': torch.__version__}


def stages(model, arch):
    """Stage partition used by layer-wise interventions (EXPERIMENTS X8). Only mnv3 is
    defined in S00; shuf and mvit are added in S02/S05 (F8)."""
    if arch == 'mobilenetv3':
        return [model.features[i] for i in range(len(model.features))]
    raise NotImplementedError(f"stages() for '{arch}' is added in a later session (F8)")
