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


def replace_head(model, arch, num_classes):
    """Swap the classification layer for a freshly initialised one with `num_classes` outputs (the init draws
    from the global torch RNG, so seed before calling). Public form of the head swap used by `build_model`;
    also handles MobileViT (timm `reset_classifier`)."""
    if arch == 'mobilevit':
        model.reset_classifier(num_classes)
        return model
    return _replace_head(model, arch, num_classes)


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


STAGE_NAMES = {
    'mobilenetv3': [f'features.{i}' for i in range(13)],
    'shufflenetv2': ['conv1', 'stage2', 'stage3', 'stage4', 'conv5'],
    'mobilevit': ['stem', 'stages.0', 'stages.1', 'stages.2', 'stages.3', 'stages.4', 'final_conv'],
}


def stages(model, arch):
    """Stage partition used by layer-wise interventions (EXPERIMENTS X8), in forward order.

    mnv3: features[0..12] (13 units); the head (avgpool + classifier) is not a stage.
    shuf: conv1, stage2, stage3, stage4, conv5 (5 units); maxpool has no parameters or buffers,
          so it needs no unit of its own; the head is `fc`.
    mvit (timm mobilevit_xxs, F8 resolved in S02): stem, stages.0 ... stages.4, final_conv
          (7 units); the head is `head`.
    The stages together with `head_module(model, arch)` cover every parameter and buffer of
    the model exactly once (tests/test_stages.py)."""
    if arch == 'mobilenetv3':
        return [model.features[i] for i in range(len(model.features))]
    if arch == 'shufflenetv2':
        return [model.conv1, model.stage2, model.stage3, model.stage4, model.conv5]
    if arch == 'mobilevit':
        return [model.stem] + [model.stages[i] for i in range(len(model.stages))] + [model.final_conv]
    raise KeyError(f"Unknown arch '{arch}'")


def head_module(model, arch):
    """The classification head (the part replaced when the class count changes)."""
    if arch == 'mobilenetv3':
        return nn.ModuleList([model.avgpool, model.classifier])
    if arch == 'shufflenetv2':
        return model.fc
    if arch == 'mobilevit':
        return model.head
    raise KeyError(f"Unknown arch '{arch}'")


# ============================================================================ S05: layer-wise interventions (X8)
import copy  # noqa: E402
import types  # noqa: E402

from .seeding import deterministic_rng  # noqa: E402


def _fresh_model(arch, num_classes, seed, tag='reinit'):
    """A pretrained=False model of `arch` built under a torch seed derived from deterministic_rng(tag, seed) (D-007).
    The global torch RNG is restored afterwards, so an intervention never shifts the training RNG stream."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(deterministic_rng(tag, seed).integers(2 ** 31)))
        return build_model(arch, pretrained=False, num_classes=num_classes)


def _num_classes_of(model, arch):
    head = head_module(model, arch)
    for m in reversed(list(head.modules())):
        if isinstance(m, nn.Linear):
            return m.out_features
    raise RuntimeError('no Linear layer in the head')


def _check_idx(model, arch, idx):
    n = len(stages(model, arch))
    idx = sorted(set(int(i) for i in idx))
    if any(i < 0 or i >= n for i in idx):
        raise IndexError(f'{arch}: stage indices {idx} outside 0..{n - 1}')
    return idx


def first_k(model, arch, k):
    return list(range(min(k, len(stages(model, arch)))))


def last_k(model, arch, k):
    n = len(stages(model, arch))
    return list(range(n - k, n))


def reinit_stages(model, arch, idx, seed):
    """D-007: copy the weights AND buffers of the stages `idx` from a freshly constructed pretrained=False model built under
    deterministic_rng('reinit', seed), i.e. exactly the scratch initialisation distribution. Every other parameter and buffer
    (other stages, head) is left untouched. Returns the model."""
    idx = _check_idx(model, arch, idx)
    fresh = stages(_fresh_model(arch, _num_classes_of(model, arch), seed), arch)
    mine = stages(model, arch)
    for i in idx:
        mine[i].load_state_dict(fresh[i].state_dict())
    return model


def reinit_only(model, arch, i, seed):
    """Re-initialise ONLY stage i (X8b)."""
    return reinit_stages(model, arch, [i], seed)


def _stay_eval(self, mode=True):
    """`train()` replacement of a frozen stage: the stage and everything below it stays in eval mode, so its BatchNorm
    running statistics do not move while the rest of the network trains."""
    for m in self.modules():
        m.training = False
    return self


def freeze_stages(model, arch, idx):
    """Freeze the stages `idx`: requires_grad False on every parameter AND BatchNorm in eval mode (running statistics are
    buffers that would otherwise still update in train mode). The eval pinning is an instance-level `train` on the stage
    module, which the parent's train(True) calls cannot override. Returns the model."""
    idx = _check_idx(model, arch, idx)
    mine = stages(model, arch)
    for i in idx:
        for p in mine[i].parameters():
            p.requires_grad_(False)
        mine[i].train = types.MethodType(_stay_eval, mine[i])
        mine[i].train(False)
    return model


def param_groups_lr_mult(model, arch, idx, mult):
    """[(params, multiplier)] with `mult` for the stages `idx` and 1.0 for everything else (head included), covering every
    parameter once. The training loop scales the schedule's peak LR per group."""
    idx = _check_idx(model, arch, idx)
    sel = [p for i in idx for p in stages(model, arch)[i].parameters()]
    ids = {id(p) for p in sel}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return [(sel, float(mult)), (rest, 1.0)]


def shrink_perturb(model, arch, idx, seed, lam=0.5, sigma=0.01):
    """Ash & Adams 2020 on the stages `idx`: theta <- lam * theta + sigma * theta_fresh for every floating-point PARAMETER
    (theta_fresh from the D-007 fresh model, tag 'shrink'). BatchNorm running statistics are buffers, not parameters, and
    stay as they are; the fine-tuning re-estimates them. Returns the model."""
    idx = _check_idx(model, arch, idx)
    fresh = stages(_fresh_model(arch, _num_classes_of(model, arch), seed, tag='shrink'), arch)
    mine = stages(model, arch)
    with torch.no_grad():
        for i in idx:
            for p, q in zip(mine[i].parameters(), fresh[i].parameters()):
                p.mul_(lam).add_(q, alpha=sigma)
    return model


def transplant_stages(src, dst, arch, idx):
    """Copy the stages `idx` (parameters and buffers) from the model `src` into `dst`. Returns dst."""
    idx = _check_idx(dst, arch, idx)
    s, d = stages(src, arch), stages(dst, arch)
    for i in idx:
        d[i].load_state_dict(s[i].state_dict())
    return dst


def raw_imagenet_backbone(arch):
    """ImageNet-pretrained model that was NOT fine-tuned on CIFAR (1000-class head, never used by stitching / probes)."""
    return build_model(arch, pretrained=True, num_classes=1000)


class _Unnormalise:
    """Forward pre-hook: x_normalised * std + mean = the raw [0, 1] image (F23)."""

    def __call__(self, module, args):
        x = args[0]
        mean = torch.tensor(config.IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(config.IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return (x * std + mean,) + tuple(args[1:])


def make_native_input(model, arch):
    """F23: let a model that receives ImageNet-normalised batches (every pipeline of the frozen recipe) see the raw [0, 1] image its
    weights were trained on (timm mobilevit_xxs.cvnets_in1k has mean 0 / std 1). The inverse normalisation is a forward pre-hook on
    the first stage, so it also holds when the stages are run one by one (`forward_units`, stitching, layer probes). No parameter or
    state-dict key changes; loading a saved state needs the same call on the freshly built model."""
    stages(model, arch)[0].register_forward_pre_hook(_Unnormalise())
    return model


def intervene(model, arch, iv, seed, transplant_model=None):
    """Apply the `intervention` dict of a train spec. Keys: reinit_first k, reinit_last k, reinit_only i, shrink_perturb
    {first: k}, transplant_from {first: k} (the donor model is `transplant_model`), freeze_first k, lr_mult {first: k, mult: m}.
    Returns (model, lr_groups or None)."""
    if 'reinit_first' in iv:
        reinit_stages(model, arch, first_k(model, arch, iv['reinit_first']), seed)
    if 'reinit_last' in iv:
        reinit_stages(model, arch, last_k(model, arch, iv['reinit_last']), seed)
    if 'reinit_only' in iv:
        reinit_only(model, arch, iv['reinit_only'], seed)
    if 'shrink_perturb' in iv:
        shrink_perturb(model, arch, first_k(model, arch, iv['shrink_perturb']['first']), seed)
    if 'transplant_from' in iv:
        if transplant_model is None:
            raise ValueError("intervention 'transplant_from' needs the donor model")
        transplant_stages(transplant_model, model, arch, first_k(model, arch, iv['transplant_from']['first']))
    if 'freeze_first' in iv:
        freeze_stages(model, arch, first_k(model, arch, iv['freeze_first']))
    groups = None
    if 'lr_mult' in iv:
        groups = param_groups_lr_mult(model, arch, first_k(model, arch, iv['lr_mult']['first']), iv['lr_mult']['mult'])
    return model, groups


# ---- forward through a stage range (Stitched, probes). The input is the NORMALISED image, as for the whole model.
def forward_units(model, arch, x, start=0, stop=None):
    """Run stages[start:stop] on `x` (stop=None -> all stages; the head is not included). shuf's parameter-free maxpool runs
    after unit 0."""
    units = stages(model, arch)
    stop = len(units) if stop is None else stop
    for i in range(start, stop):
        x = units[i](x)
        if arch == 'shufflenetv2' and i == 0:
            x = model.maxpool(x)
    return x


def forward_head(model, arch, h):
    if arch == 'mobilenetv3':
        return model.classifier(torch.flatten(model.avgpool(h), 1))
    if arch == 'shufflenetv2':
        return model.fc(h.mean([2, 3]))
    return model.forward_head(h)


class Stitched(nn.Module):
    """front stages[:cut] of `front_model` -> trainable 1x1 conv + BN -> stages[cut:] + head of `back_model` (Bansal et al.
    2021, X8c). Donors are deep-copied. Only the stitch layer trains; front and back are frozen AND pinned to eval mode
    (train() leaves them in eval). The stitch layer starts from the default init. Input: normalised images.
    `front_model` may be a 1000-class raw ImageNet backbone (its head is never used); `front_nc` records its class count so
    that `Stitched.shell` can rebuild the module for loading a saved state."""

    def __init__(self, front_model, back_model, arch, cut, img_size=128, front_native=False):
        super().__init__()
        self.arch, self.cut, self.front_native = arch, cut, bool(front_native)
        self.front_nc = _num_classes_of(front_model, arch)
        self.front, self.back = copy.deepcopy(front_model), copy.deepcopy(back_model)
        if self.front_native:                         # F23: the raw front sees the un-normalised input of its weights
            make_native_input(self.front, arch)
        for p in list(self.front.parameters()) + list(self.back.parameters()):
            p.requires_grad_(False)
        with torch.no_grad():
            x = torch.zeros(1, 3, img_size, img_size)
            self.front.eval()
            self.back.eval()
            c_in = forward_units(self.front, arch, x, 0, cut).shape[1]
            c_out = forward_units(self.back, arch, x, 0, cut).shape[1]
        self.stitch = nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out))

    @classmethod
    def shell(cls, arch, cut, front_nc=10, img_size=128, front_native=False):
        """Randomly initialised Stitched of the right shapes, to `load_state_dict` a saved one into."""
        return cls(build_model(arch, pretrained=False, num_classes=front_nc), build_model(arch, pretrained=False),
                   arch, cut, img_size, front_native)

    def train(self, mode=True):
        super().train(mode)
        self.front.eval()
        self.back.eval()
        return self

    def forward(self, x):
        h = forward_units(self.front, self.arch, x, 0, self.cut)
        h = self.stitch(h)
        h = forward_units(self.back, self.arch, h, self.cut, None)
        return forward_head(self.back, self.arch, h)
