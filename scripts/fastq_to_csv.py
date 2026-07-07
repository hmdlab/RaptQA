#!/usr/bin/env python3
"""CLI wrapper for converting FASTQ files to SELEX RBM CSV format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.preprocess import batch_fastq_to_csv


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert FASTQ files into CSV summaries of random-region counts.",
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing .fastq files.")
    parser.add_argument(
        "--prefix",
        required=True,
        help="Prefix sequence that appears immediately before the random region.",
    )
    parser.add_argument(
        "--suffix",
        required=True,
        help="Suffix sequence that appears immediately after the random region.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination directory for generated CSV files (defaults to input_dir).",
    )
    parser.add_argument(
        "--alphabet",
        choices=("dna", "rna"),
        default="dna",
        help="Alphabet for stored sequences (default: dna matches legacy CSV output).",
    )
    index_group = parser.add_mutually_exclusive_group()
    index_group.add_argument(
        "--index",
        dest="use_index",
        action="store_true",
        help="Persist the Pandas index column in the output CSV (legacy behaviour).",
    )
    index_group.add_argument(
        "--no-index",
        dest="use_index",
        action="store_false",
        help="Drop the Pandas index column from the output CSV.",
    )
    parser.set_defaults(use_index=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    prefix = args.prefix.upper().replace("T", "U")
    suffix = args.suffix.upper().replace("T", "U")

    written = batch_fastq_to_csv(
        args.input_dir,
        prefix=prefix,
        suffix=suffix,
        output_dir=args.output_dir,
    )

    use_index = args.use_index if args.use_index is not None else args.alphabet == "dna"

    if args.alphabet == "dna" or use_index:
        import pandas as pd

        for path in written:
            df = pd.read_csv(path)
            if args.alphabet == "dna":
                df["Aptamer_sequence"] = (
                    df["Aptamer_sequence"].astype(str).str.replace("U", "T", regex=False)
                )
            df.to_csv(path, index=use_index)

    for path in written:
        print(path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
