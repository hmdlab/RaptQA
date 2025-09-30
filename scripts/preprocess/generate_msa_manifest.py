#!/usr/bin/env python3
"""Generate an MSA manifest JSON from a directory of alignment outputs."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class ClusterEntry:
    cluster_id: str
    alignment_path: Path
    reliability_path: Optional[Path]
    consensus_path: Optional[Path]
    sequence_ids: List[int]


_NAME_PATTERN = re.compile(r"seq_(\d+)")


def parse_alignment(alignment_path: Path) -> List[int]:
    seq_ids: List[int] = []
    seen: set[int] = set()
    with alignment_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.upper().startswith("CLUSTAL") or line.startswith("*"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            match = _NAME_PATTERN.match(parts[0])
            if match:
                seq_id = int(match.group(1))
                if seq_id not in seen:
                    seq_ids.append(seq_id)
                    seen.add(seq_id)
    return seq_ids


def discover_clusters(root: Path) -> Iterable[ClusterEntry]:
    candidates: Dict[str, ClusterEntry] = {}
    for aln_path in sorted(root.rglob("result.aln")):
        cluster_dir = aln_path.parent
        if cluster_dir.name == "results":
            cluster_dir = cluster_dir.parent
        cluster_id = cluster_dir.name
        match = re.search(r"(\d+)", cluster_id)
        cluster_key = match.group(1) if match else cluster_id
        results_dir = cluster_dir / "results"
        search_root = results_dir if results_dir.exists() else cluster_dir
        reliability = search_root / "result.bmreliability"
        if not reliability.exists():
            reliability = None
        consensus = None
        for name in ("consensus.json", "result.consensus.json"):
            candidate = search_root / name
            if candidate.exists():
                consensus = candidate
                break
        seq_ids = parse_alignment(aln_path)
        if not seq_ids:
            continue
        candidates[cluster_key] = ClusterEntry(
            cluster_id=cluster_key,
            alignment_path=aln_path.resolve(),
            reliability_path=reliability.resolve() if reliability else None,
            consensus_path=consensus.resolve() if consensus else None,
            sequence_ids=seq_ids,
        )
    return candidates.values()


def build_manifest(alignment_root: Path, sequence_length: Optional[int]) -> Dict[str, object]:
    clusters = []
    for entry in discover_clusters(alignment_root):
        cluster_payload = {
            "cluster_id": entry.cluster_id,
            "alignment_path": str(entry.alignment_path),
            "seq_ids": entry.sequence_ids,
        }
        if entry.reliability_path is not None:
            cluster_payload["reliability_path"] = str(entry.reliability_path)
        if entry.consensus_path is not None:
            cluster_payload["consensus_path"] = str(entry.consensus_path)
        clusters.append(cluster_payload)
    manifest: Dict[str, object] = {"clusters": clusters}
    if sequence_length is not None:
        manifest["sequence_length"] = int(sequence_length)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manifest for LocARNA-based MSA caches")
    parser.add_argument("alignment_root", type=Path, help="Directory containing cluster alignment outputs")
    parser.add_argument("--output", type=Path, required=True, help="Path to output manifest JSON")
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Optional expected sequence length for validation",
    )
    args = parser.parse_args()

    alignment_root: Path = args.alignment_root.expanduser().resolve()
    if not alignment_root.is_dir():
        raise SystemExit(f"Alignment root {alignment_root} is not a directory")

    manifest = build_manifest(alignment_root, args.sequence_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
