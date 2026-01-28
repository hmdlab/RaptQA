#!/usr/bin/env python3
"""Prepare FASTA inputs for running RaptRanker."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable, List, Sequence


def _parse_stages(raw: str) -> List[str]:
    """Parse stage spec like '6R,7R' or '6-8' into stage identifiers."""
    if not raw or not raw.strip():
        return []
    stages: List[str] = []
    for chunk in re.split(r"[,\s]+", raw.strip()):
        if not chunk:
            continue
        token = chunk.strip()
        if "-" in token:
            start, end = token.split("-", 1)
            try:
                start_i = int(start.replace("R", "").replace("r", ""))
                end_i = int(end.replace("R", "").replace("r", ""))
            except ValueError:
                stages.append(token)
                continue
            if start_i <= end_i:
                for num in range(start_i, end_i + 1):
                    stages.append(f"{num}R")
            else:
                for num in range(start_i, end_i - 1, -1):
                    stages.append(f"{num}R")
        else:
            cleaned = token.replace(".csv", "")
            if cleaned.isdigit():
                cleaned = f"{cleaned}R"
            stages.append(cleaned)
    # Deduplicate while preserving order.
    seen = set()
    result: List[str] = []
    for stage in stages:
        if stage not in seen:
            seen.add(stage)
            result.append(stage)
    return result


def _find_stage_csvs(data_dir: Path, stages: Sequence[str]) -> List[Path]:
    csvs = sorted(data_dir.glob("*.csv"))
    if not stages:
        return csvs
    stage_set = {stage.replace(".csv", "") for stage in stages}
    filtered = []
    for path in csvs:
        stem = path.stem
        if stem in stage_set:
            filtered.append(path)
    return filtered


def _extract_sequences(csv_path: Path) -> List[str]:
    sequences: List[str] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return sequences
        seq_key = None
        for name in reader.fieldnames:
            if name is None:
                continue
            lower = name.lower()
            if "aptamer_sequence" in lower or lower.endswith("sequence"):
                seq_key = name
                break
        if seq_key is None:
            # fallback to first column
            seq_key = reader.fieldnames[0]
        for row in reader:
            seq = (row.get(seq_key) or "").strip()
            if not seq:
                continue
            sequences.append(seq.upper())
    return sequences


def prepare_raptranker_inputs(
    *,
    data_dir: Path,
    output_dir: Path,
    stages: Sequence[str],
    max_sequences: int | None = None,
) -> Path:
    """Build a combined FASTA file for RaptRanker input."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_files = _find_stage_csvs(data_dir, stages)
    if not stage_files:
        raise FileNotFoundError(f"No stage CSVs found in {data_dir}")

    entries: List[tuple[str, str]] = []
    for stage_path in stage_files:
        stage_name = stage_path.stem
        sequences = _extract_sequences(stage_path)
        for idx, seq in enumerate(sequences):
            header = f"{stage_name}_{idx}"
            entries.append((header, seq))

    if max_sequences is not None:
        entries = entries[: max(0, max_sequences)]

    fasta_path = output_dir / "raptranker.fasta"
    with fasta_path.open("w", encoding="utf-8") as handle:
        for header, seq in entries:
            handle.write(f">{header}\n{seq}\n")
    return fasta_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stages", default="", help="Comma separated stages (e.g. 6R,7R or 6-8)")
    parser.add_argument("--max-sequences", type=int, default=None)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    prepare_raptranker_inputs(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        stages=_parse_stages(args.stages),
        max_sequences=args.max_sequences,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
