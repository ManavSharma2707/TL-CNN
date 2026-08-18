"""build_model(arch, pretrained, num_classes). Asserts param counts at construction
(when num_classes==10) to catch torchvision/timm version drift -- see AUDIT.md /
ARCHITECTURE.md. Also exposes the Grad-CAM / embedding target layer per architecture."""
from __future__ import annotations

import timm
import torch.nn as nn
from torchvision.models import (
    MobileNet_V3_Small_Weights, ShuffleNet_V2_X0_5_Weights,
    mobilenet_v3_small, shufflenet_v2_x0_5,
)

from src.config import EXPECTED_PARAM_COUNTS


def _mobilenetv3(pretrained: bool, num_classes: int) -> nn.Module:
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def _shufflenetv2(pretrained: bool, num_classes: int) -> nn.Module:
    model = shufflenet_v2_x0_5(weights=ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _mobilevit(pretrained: bool, num_classes: int) -> nn.Module:
    return timm.create_model("mobilevit_xxs", pretrained=pretrained, num_classes=num_classes)


_BUILDERS = {
    "mobilenetv3": _mobilenetv3,
    "shufflenetv2": _shufflenetv2,
    "mobilevit": _mobilevit,
}

GRADCAM_TARGET_LAYER = {
    "mobilenetv3": lambda m: [m.features[-1]],
    "shufflenetv2": lambda m: [m.conv5],
    "mobilevit": lambda m: [m.final_conv] if hasattr(m, "final_conv") else [list(m.stages.children())[-1]],
}


def build_model(arch: str, pretrained: bool, num_classes: int = 10) -> nn.Module:
    if arch not in _BUILDERS:
        raise KeyError(f"Unknown arch '{arch}'. Available: {sorted(_BUILDERS)}")
    model = _BUILDERS[arch](pretrained=pretrained, num_classes=num_classes)
    if num_classes == 10 and arch in EXPECTED_PARAM_COUNTS:
        n = count_params(model)
        expected = EXPECTED_PARAM_COUNTS[arch]
        assert n == expected, (
            f"{arch}: param count {n:,} != expected {expected:,}. This usually means a "
            "torchvision/timm version drift -- pin versions per requirements.txt."
        )
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_target_layer(model: nn.Module, arch: str):
    return GRADCAM_TARGET_LAYER[arch](model)
