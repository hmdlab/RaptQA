#!/usr/bin/env python3
"""CLI entry point for motif contribution analysis using the modular engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.analysis.contribution import (
    QuboContributionConfig,
    load_contribution_config,
    run_from_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute hidden-unit contribution metrics for selected sequences.",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a TOML configuration file compatible with QuboContributionConfig.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: QuboContributionConfig = load_contribution_config(args.config)
    output_dir = run_from_config(cfg)
    print(f"Contribution analysis outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
