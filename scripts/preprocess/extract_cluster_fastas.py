#!/usr/bin/env python3
"""Extract per-cluster FASTA files from Louvain/Leiden assignment tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def _read_fasta(path: Path) -> Dict[str, List[str]]:
    records: Dict[str, List[str]] = {}
    header: str | None = None
    body: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records[header] = body
                header = line[1:].split()[0]
                body = []
            else:
                body.append(line)
    if header is not None:
        records[header] = body
    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    return records


def _slugify(value: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z_-]+", "_", value).strip("_")
    return slug or "cluster"


def _load_assignments(path: Path) -> Dict[str, List[str]]:
    clusters: Dict[str, List[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            node_id = row.get("node_id") or row.get("id")
            cluster = row.get("cluster_id") or row.get("cluster")
            if node_id is None or cluster is None:
                continue
            clusters[str(cluster)].append(node_id)
    if not clusters:
        raise ValueError(f"No assignments found in {path}")
    return clusters


def _write_fasta(output_path: Path, entries: Iterable[Tuple[str, List[str]]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for header, body in entries:
            handle.write(f">{header}\n")
            for line in body:
                handle.write(f"{line}\n")


def extract(
    assignments: Dict[str, List[str]],
    fasta_records: Dict[str, List[str]],
    output_root: Path,
    *,
    assignment_name: str,
    min_size: int,
    metadata_path: Path | None,
) -> None:
    assignment_dir = output_root / assignment_name
    assignment_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {"assignment": assignment_name, "clusters": []}

    missing_global: List[str] = []
    for cluster_id, node_ids in sorted(assignments.items(), key=lambda item: item[0]):
        if len(node_ids) < min_size:
            continue
        missing_local: List[str] = []
        entries: List[Tuple[str, List[str]]] = []
        for node_id in node_ids:
            key = node_id.split()[0]
            record = fasta_records.get(key)
            if record is None:
                missing_local.append(node_id)
                continue
            entries.append((key, record))
        if not entries:
            continue
        slug = _slugify(str(cluster_id))
        output_path = assignment_dir / f"cluster_{slug}.fasta"
        _write_fasta(output_path, entries)
        summary["clusters"].append(
            {
                "cluster_id": cluster_id,
                "size": len(entries),
                "missing": missing_local,
                "fasta": str(output_path),
            }
        )
        missing_global.extend(missing_local)

    summary["total_clusters"] = len(summary["clusters"])  # type: ignore[index]
    summary["missing_sequences"] = missing_global
    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assignment", action="append", default=[], help="Assignment TSV in the form NAME=path.tsv"
    )
    parser.add_argument(
        "--fasta", type=Path, required=True, help="Source FASTA containing seq_x headers"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory to store cluster FASTA files"
    )
    parser.add_argument(
        "--metadata-dir", type=Path, help="Optional directory for JSON metadata per assignment"
    )
    parser.add_argument(
        "--min-size", type=int, default=1, help="Minimum cluster size to emit (default: 1)"
    )

    args = parser.parse_args(argv)
    if not args.assignment:
        raise SystemExit("At least one --assignment NAME=path.tsv must be provided")

    fasta_records = _read_fasta(args.fasta)

    assignments_map = {}
    for spec in args.assignment:
        if "=" not in spec:
            raise SystemExit("--assignment must be given as NAME=path.tsv")
        name, path_str = spec.split("=", 1)
        assignments_map[name] = Path(path_str)

    for name, path in assignments_map.items():
        clusters = _load_assignments(path)
        metadata_path = None
        if args.metadata_dir is not None:
            metadata_path = args.metadata_dir / f"{name}_metadata.json"
        extract(
            clusters,
            fasta_records,
            args.output_dir,
            assignment_name=name,
            min_size=args.min_size,
            metadata_path=metadata_path,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
