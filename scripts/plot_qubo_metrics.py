#!/usr/bin/env python3
"""CLI entry point for visualising QUBO optimisation metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.analysis.qubo_metrics import (
    QuboMetricsConfig,
    load_qubo_metrics_config,
    run_from_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate QUBO optimisation metric reports and plots.",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a TOML configuration file matching QuboMetricsConfig.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: QuboMetricsConfig = load_qubo_metrics_config(args.config)
    output = run_from_config(cfg)
    print(f"QUBO metrics written to: {output.output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
