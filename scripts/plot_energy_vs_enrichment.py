#!/usr/bin/env python3
"""CLI entry-point for energy vs enrichment analytics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.analysis.energy_vs_enrichment import (
    EnergyVsEnrichmentConfig,
    load_energy_config,
    run_from_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the energy vs enrichment analytics pipeline.",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a TOML configuration file matching EnergyVsEnrichmentConfig.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: EnergyVsEnrichmentConfig = load_energy_config(args.config)
    result = run_from_config(cfg)
    print(f"Energy vs enrichment outputs written to: {result.output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
