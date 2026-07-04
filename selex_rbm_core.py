#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Legacy compatibility wrapper delegating to the refactored training engine."""

from __future__ import annotations

import argparse
import warnings
from typing import Optional

from selex_rbm.config import TrainingConfig, load_training_config
from selex_rbm.training import run_training


def main(config: Optional[TrainingConfig] = None) -> None:
    """Execute the SELEX RBM training workflow via the engine."""

    run_training(config)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SELEX RBM pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        help="Path to TOML config file overriding defaults.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint in the output directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        help="Device override such as 'cpu' or 'cuda:0'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed override (updates torch/np/random).",
    )
    parser.add_argument(
        "--no-config-copy",
        action="store_true",
        help="Skip copying the input config file to the output directory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    warnings.simplefilter("default", DeprecationWarning)
    warnings.warn(
        "The selex_rbm_core.py entry point is deprecated; use 'python -m selex_rbm.cli.train' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    args = _parse_cli_args()
    cfg = load_training_config(args.config)
    if args.resume:
        cfg.runtime.resume = True
    if args.device:
        cfg.runtime.device = args.device
    if args.seed is not None:
        cfg.runtime.seed = args.seed
    if args.no_config_copy:
        cfg.runtime.save_config_copy = False
    main(cfg)
