#!/usr/bin/env python3
"""CLI entry-point for the hidden-unit diagnostics pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.analysis.hidden_units import (
    HiddenUnitDiagnostics,
    HiddenUnitPlotConfig,
    load_hidden_unit_config,
    run_from_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the SELEX RBM hidden-unit diagnostics pipeline.",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a TOML configuration file matching HiddenUnitPlotConfig.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: HiddenUnitPlotConfig = load_hidden_unit_config(args.config)
    diagnostics: HiddenUnitDiagnostics = run_from_config(cfg)
    print(f"Hidden-unit diagnostics written to: {diagnostics.output_dir}")
    print(f"Summary CSV: {diagnostics.stats_csv}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
