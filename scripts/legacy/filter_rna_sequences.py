#!/usr/bin/env python3
"""CLI wrapper for distance-based RNA sequence filtering."""

from __future__ import annotations

import argparse
import sys
import warnings

warnings.simplefilter("default", DeprecationWarning)

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.legacy.filter_rna_sequences import main


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Legacy wrapper around the modular sequence filter.",
    )
    parser.add_argument(
        "config",
        type=Path,
        nargs="?",
        default=Path("config/filter_rna_sequences.toml"),
        help="Path to a TOML configuration file (default: config/filter_rna_sequences.toml).",
    )
    return parser


if __name__ == "__main__":  # pragma: no cover
    parser = _build_parser()
    args = parser.parse_args()
    sys.exit(main(str(args.config)))
