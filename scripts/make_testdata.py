#!/usr/bin/env python3
"""CLI wrapper for synthetic dataset generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.preprocess import (
    ToyDatasetConfig,
    generate_toy_dataset,
    load_toy_dataset_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic SELEX round counts for testing.",
    )
    parser.add_argument("config", type=Path, help="Path to a TOML configuration file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: ToyDatasetConfig = load_toy_dataset_config(args.config)
    outputs = generate_toy_dataset(cfg)
    for path in outputs:
        print(f"Wrote: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
