#!/usr/bin/env python3
"""CLI wrapper for the modular sequence filtering utility."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.preprocess import (
    SequenceFilterConfig,
    filter_sequences,
    load_sequence_filter_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Filter RNA sequences by edit distance and emit a detail-rich CSV.",
    )
    parser.add_argument("config", type=Path, help="Path to a TOML configuration file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: SequenceFilterConfig = load_sequence_filter_config(args.config)
    output = filter_sequences(cfg)
    print(f"Filtered sequences written to: {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
