#!/usr/bin/env python3
"""CLI entry-point for the sequence diversity analytics pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.analysis.diversity import (
    SequenceDiversityConfig,
    SequenceDiversityResult,
    load_diversity_config,
    run_from_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualise sequence diversity metrics from QUBO outputs.",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a TOML configuration file matching SequenceDiversityConfig.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: SequenceDiversityConfig = load_diversity_config(args.config)
    result: SequenceDiversityResult = run_from_config(cfg)
    print(f"Sequence diversity outputs written to: {result.output_dir}")
    print(f"Summary JSON: {result.summary_json}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
