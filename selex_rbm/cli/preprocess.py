"""CLI helpers for data preprocessing tasks."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from selex_rbm.preprocess import batch_fastq_to_csv, log_transform_read_counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raptqa-preprocess",
        description="Run preprocessing routines for SELEX RBM workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fastq_parser = subparsers.add_parser(
        "fastq-to-csv",
        help="Convert FASTQ files into CSV summaries of random regions.",
    )
    fastq_parser.add_argument("input_dir", type=str, help="Directory containing FASTQ files.")
    fastq_parser.add_argument(
        "prefix", type=str, help="Prefix sequence preceding the random region."
    )
    fastq_parser.add_argument(
        "suffix", type=str, help="Suffix sequence following the random region."
    )
    fastq_parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory in which to place generated CSV files (defaults to the input directory).",
    )
    fastq_parser.add_argument(
        "--min-length",
        type=int,
        help="Discard extracted random regions shorter than this length.",
    )
    fastq_parser.add_argument(
        "--max-length",
        type=int,
        help="Discard extracted random regions longer than this length.",
    )

    log_parser = subparsers.add_parser(
        "log-transform",
        help="Apply log1p transform to read-count columns across CSV files.",
    )
    log_parser.add_argument("input_dir", type=str, help="Directory containing CSV files.")
    log_parser.add_argument("output_dir", type=str, help="Directory for transformed CSV files.")
    log_parser.add_argument(
        "--column",
        default="read_counts",
        help="Name of the column containing read counts (default: read_counts).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "fastq-to-csv":
        prefix = args.prefix.upper().replace("T", "U")
        suffix = args.suffix.upper().replace("T", "U")
        written = batch_fastq_to_csv(
            args.input_dir,
            prefix=prefix,
            suffix=suffix,
            output_dir=args.output_dir,
            min_length=args.min_length,
            max_length=args.max_length,
        )
        for path in written:
            print(path)
        return 0

    if args.command == "log-transform":
        written = log_transform_read_counts(
            args.input_dir,
            args.output_dir,
            column=args.column,
        )
        for path in written:
            print(path)
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2  # pragma: no cover - parser.error raises SystemExit


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
