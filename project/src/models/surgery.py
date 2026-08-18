"""E6 layer-wise localisation utilities: get_stages / reinit_stages / freeze_stages.
'Stage' is not a uniform concept across architectures -- documented per-arch below.
E6 uses MobileNetV3 only (see Context/CLAUDE.md phase 6), but the other two mappings
are provided for completeness / future extension.
"""
from __future__ import annotations

import torch.nn as nn


def get_stages(model: nn.Module, arch: str) -> list[nn.Module]:
    """Ordered top-level stages, shallow -> deep."""
    if arch == "mobilenetv3":
        # model.features is a Sequential of InvertedResidual blocks (+ stem conv,
        # + final 1x1 conv). Each top-level child is one "stage".
        return list(model.features.children())
    if arch == "shufflenetv2":
        # stem conv -> maxpool -> stage2 -> stage3 -> stage4 -> conv5
        return [model.conv1, model.maxpool, model.stage2, model.stage3, model.stage4, model.conv5]
    if arch == "mobilevit":
        # timm MobileViT: stem -> stages (list of MobileViT blocks) -> final_conv
        stages = [model.stem] if hasattr(model, "stem") else []
        stages += list(model.stages.children())
        if hasattr(model, "final_conv"):
            stages.append(model.final_conv)
        return stages
    raise KeyError(f"Unknown arch '{arch}' for get_stages")


def _reinit_module(module: nn.Module) -> None:
    """Re-initialise a module's own parameters with the architecture's own default
    init (each submodule type's own reset_parameters), recursively."""
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()


def reinit_stages(model: nn.Module, arch: str, indices: list[int]) -> nn.Module:
    stages = get_stages(model, arch)
    for i in indices:
        _reinit_module(stages[i])
    return model


def freeze_stages(model: nn.Module, arch: str, indices: list[int]) -> nn.Module:
    stages = get_stages(model, arch)
    for i in indices:
        for p in stages[i].parameters():
            p.requires_grad = False
    return model


def unfreeze_all(model: nn.Module) -> nn.Module:
    for p in model.parameters():
        p.requires_grad = True
    return model
