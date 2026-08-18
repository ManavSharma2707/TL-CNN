#!/usr/bin/env python
"""Single CLI entry point for every experiment.

    python experiments/run.py --exp e2 --arch mobilenetv3 --regime pretrained --seed 42 --resume

Dispatches to the registered `run(cfg, **kwargs)` function for `--exp`. Every
experiment module registers itself via `@register_experiment("eN")` on import, so
this file only needs to import the experiment package once.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ExperimentConfig  # noqa: E402
from src.utils.registry import get_experiment  # noqa: E402

# Importing this package registers e1..e9 via decorators.
import experiments  # noqa: E402,F401


def setup_logging(exp_id: str, logs_dir: str) -> None:
    os.makedirs(logs_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(logs_dir, f"{exp_id}_{ts}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)],
    )
    logging.info(f"Logging to {log_path}")


def parse_args():
    p = argparse.ArgumentParser(description="TL-CNN experiment runner")
    p.add_argument("--exp", required=True, help="e1..e9")
    p.add_argument("--arch", default="mobilenetv3", choices=["mobilenetv3", "shufflenetv2", "mobilevit"])
    p.add_argument("--regime", default="pretrained", choices=["scratch", "pretrained"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", default=None, help="path to a configs/*.yaml; defaults to configs/{exp}_*.yaml")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--augment", default=None, help="override train.augment (standard|augmix|pixmix|photometric)")
    p.add_argument("--quick", action="store_true", help="smoke-test: tiny subsamples, 1 epoch")
    args, unknown = p.parse_known_args()
    # forward any --key value pairs not recognised above straight to the experiment fn
    extra = {}
    it = iter(unknown)
    for tok in it:
        if tok.startswith("--"):
            key = tok.lstrip("-").replace("-", "_")
            try:
                val = next(it)
            except StopIteration:
                val = True
            extra[key] = val
    return args, extra


CONFIG_DEFAULTS = {
    "e1": "configs/e1_tinyimagenet.yaml",
    "e2": "configs/e2_frequency.yaml",
    "e3": "configs/e3_shapebias.yaml",
    "e4": "configs/e4_sota.yaml",
    "e5": "configs/e5_statistics.yaml",
    "e6": "configs/e6_localization.yaml",
    "e7": "configs/e7_calibration.yaml",
    "e8": "configs/e8_prevention.yaml",
    "e9": "configs/e9_realdata.yaml",
}


def main():
    args, extra = parse_args()
    config_path = args.config or CONFIG_DEFAULTS.get(args.exp, "configs/base.yaml")

    overrides = {"arch": args.arch, "regime": args.regime, "seed": args.seed}
    cfg = ExperimentConfig.from_yaml(config_path, **overrides)
    if args.augment:
        cfg = ExperimentConfig.from_yaml(
            config_path, arch=args.arch, regime=args.regime, seed=args.seed,
        )
        object.__setattr__(cfg.train, "augment", args.augment)  # frozen dataclass field override

    setup_logging(args.exp, cfg.paths.logs_dir)
    logging.info(f"Running {args.exp} | arch={args.arch} regime={args.regime} seed={args.seed} resume={args.resume}")

    run_fn = get_experiment(args.exp)
    run_fn(cfg, resume=args.resume, quick=args.quick, **extra)


if __name__ == "__main__":
    main()
