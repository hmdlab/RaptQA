"""Public CLI wrapper for running SELEX RBM training."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from selex_rbm.cli._struct_feature_args import (
    add_struct_feature_args,
    struct_feature_overrides_from_args,
)
from selex_rbm.training.config import (
    apply_runtime_overrides,
    apply_struct_feature_overrides,
    load_training_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raptqa-train",
        description="Train SELEX RBM models using a TOML configuration file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to a TOML configuration file overriding default settings.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint in the output directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        help="Device override, e.g. 'cpu' or 'cuda:0'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed override applied to torch/numpy/random modules.",
    )
    parser.add_argument(
        "--no-config-copy",
        action="store_true",
        help="Skip storing the input configuration snapshot alongside outputs.",
    )
    add_struct_feature_args(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the configured training workflow."""

    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = load_training_config(args.config)
    struct_overrides = struct_feature_overrides_from_args(args)
    if struct_overrides:
        apply_struct_feature_overrides(cfg, **struct_overrides)

    apply_runtime_overrides(
        cfg,
        resume=True if args.resume else None,
        device=args.device,
        seed=args.seed,
        save_config_copy=False if args.no_config_copy else None,
    )

    # Lazy import keeps startup fast if the CLI is not invoked directly.
    from selex_rbm.training import Trainer

    Trainer(cfg).run()
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via entry point
    sys.exit(main())
