#!/usr/bin/env python3
"""CLI wrapper for the HT-SELEX dataset extractor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.preprocess import (
    HtSelexExtractorConfig,
    extract_htselex_dataset,
    load_extractor_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract SELEX dataset artefacts (CSV/plots/LaTeX) from FASTQ files.",
    )
    parser.add_argument("config", type=Path, help="Path to a TOML configuration file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg: HtSelexExtractorConfig = load_extractor_config(args.config)
    outputs = extract_htselex_dataset(cfg)
    for path in outputs:
        print(f"Generated: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
