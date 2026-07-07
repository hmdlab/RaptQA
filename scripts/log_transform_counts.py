#!/usr/bin/env python3
"""CLI utility for applying log transforms to SELEX read-count tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.preprocess import log_transform_read_counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply log1p transform to read-count columns in CSV files.",
    )
    parser.add_argument("input_dir", help="Directory containing input CSV files.")
    parser.add_argument("output_dir", help="Directory to write transformed CSV files.")
    parser.add_argument(
        "--column",
        default="read_counts",
        help="Name of the column containing raw counts (default: read_counts).",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip files that already exist in the output directory.",
    )
    parser.add_argument(
        "--alphabet",
        choices=("dna", "rna"),
        default="rna",
        help="Alphabet to use when writing sequences (default: rna).",
    )
    parser.add_argument(
        "--keep-seqid",
        action="store_true",
        help="Retain the SeqID column values instead of blank placeholders.",
    )
    parser.add_argument(
        "--keep-freq",
        action="store_true",
        help="Retain the frequency column if present in the input CSV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    written = log_transform_read_counts(
        args.input_dir,
        args.output_dir,
        column=args.column,
        overwrite=not args.no_overwrite,
    )

    if (not args.keep_seqid or not args.keep_freq) or args.alphabet != "rna":
        import pandas as pd

        for path in written:
            df = pd.read_csv(path)
            if "Unnamed: 0" in df.columns:
                df["Unnamed: 0"] = ""
            if not args.keep_seqid and "SeqID" in df.columns:
                df["SeqID"] = ""
                df.rename(columns={"SeqID": "Unnamed: 1"}, inplace=True)
            if not args.keep_freq and "Freq" in df.columns:
                df = df.drop(columns=["Freq"])
            if args.alphabet == "rna" and "Aptamer_sequence" in df.columns:
                df["Aptamer_sequence"] = (
                    df["Aptamer_sequence"].astype(str).str.replace("T", "U", regex=False)
                )
            elif args.alphabet == "dna" and "Aptamer_sequence" in df.columns:
                df["Aptamer_sequence"] = (
                    df["Aptamer_sequence"].astype(str).str.replace("U", "T", regex=False)
                )
            df.to_csv(path, index=False)

    for path in written:
        print(path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
