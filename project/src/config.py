"""Single source of truth for experiment configuration.

Frozen dataclasses, YAML-loadable. `base.yaml` encodes the frozen original CIFAR-10
recipe (Context/CLAUDE.md invariant 3: never modify it). Every experiment config
inherits from base and overrides only what it needs.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import yaml

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 12
    resolution: int = 128
    batch_size: int = 256
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    schedule: str = "onecycle"
    peak_lr: float = 1e-3
    warmup_frac: float = 0.30
    amp: bool = True
    num_workers: int = 2
    augment: str = "standard"  # standard | augmix | pixmix | photometric


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "cifar10"
    train_split: int = 45_000
    val_split: int = 5_000
    test_split: int = 10_000
    val_split_seed: int = 42  # ALWAYS 42 regardless of train_seed -- see AUDIT.md sec 3.9
    normalize: str = "imagenet"  # BOTH regimes -- CLAUDE.md invariant 2, never change


@dataclass(frozen=True)
class PathConfig:
    checkpoint_dir: str = "/kaggle/working/ckpt"
    results_dir: str = "./results"
    figures_dir: str = "./results/figs"
    latex_dir: str = "./results/latex"
    logs_dir: str = "./results/logs"
    data_dir: str = "./data"
    # Kaggle input mounts -- verify at session start, see KAGGLE_GUIDE.md
    cifar10_root: str = "/kaggle/input/datasets/ibrahimalobaid/the-cifar-10-dataset"
    cifar10c_dir: str = "/kaggle/input/datasets/harshadakhatu/cifar-10-c/CIFAR-10-C"
    cifar100_root: str = "/kaggle/input/datasets/fedesoriano/cifar100"
    tiny_imagenet_root: str = "/kaggle/input/tiny-imagenet/tiny-imagenet-200"
    tiny_imagenet_c_root: str = "/kaggle/input/tiny-imagenet-c"
    exdark_root: str = "/kaggle/input/exdark-dataset"
    svhn_root: str = "/kaggle/input/svhn-dataset"
    dtd_root: str = "/kaggle/input/dtd-dataset"


@dataclass(frozen=True)
class ExperimentConfig:
    exp_id: str
    arch: str  # mobilenetv3 | shufflenetv2 | mobilevit
    regime: str  # scratch | pretrained
    seed: int = 42
    num_classes: int = 10
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    @property
    def run_name(self) -> str:
        return f"{self.exp_id}_{self.arch}_{self.regime}_{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> "ExperimentConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        raw.update(overrides)
        train = TrainConfig(**raw.pop("train", {}))
        data = DataConfig(**raw.pop("data", {}))
        paths = PathConfig(**raw.pop("paths", {}))
        return cls(train=train, data=data, paths=paths, **raw)


ARCHS = ["mobilenetv3", "shufflenetv2", "mobilevit"]
REGIMES = ["scratch", "pretrained"]

# Param counts asserted at model construction (AUDIT.md / ARCHITECTURE.md contract) --
# a mismatch means a torchvision/timm version drift.
EXPECTED_PARAM_COUNTS = {
    "mobilenetv3": 1_528_106,
    "shufflenetv2": 352_042,
    "mobilevit": 954_234,
}

CIFAR10C_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

CORRUPTION_CATEGORIES = {
    "Noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "Blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "Weather": ["snow", "frost", "fog", "brightness"],
    "Digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
