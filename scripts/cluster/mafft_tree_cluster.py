#!/usr/bin/env python3
"""Cluster MAFFT tree outputs into representative groups.

This is a lightweight implementation used by the CI workflow tests.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List


def _parse_fasta(path: Path) -> List[str]:
    seq_ids: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                seq_ids.append(line[1:].strip())
    return seq_ids


def _partition(seq_ids: List[str], k: int) -> List[List[str]]:
    if k <= 0:
        k = 1
    clusters: List[List[str]] = [[] for _ in range(k)]
    for idx, seq_id in enumerate(seq_ids):
        clusters[idx % k].append(seq_id)
    return clusters


def _resolve_k(seq_ids: List[str], k: int | None, max_size: int | None) -> int:
    if k is not None:
        return max(int(k), 1)
    if max_size is not None and max_size > 0:
        return max((len(seq_ids) + max_size - 1) // max_size, 1)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rep", choices=["consensus", "medoid"], default="consensus")
    parser.add_argument("--medoid-cap", type=int, default=1500)
    parser.add_argument("--strategy", choices=["height", "size"], default="height")
    parser.add_argument("-k", type=int, dest="k")
    parser.add_argument("--max-size", type=int, dest="max_size")
    parser.add_argument("--height", type=float, dest="height")
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_ids = _parse_fasta(args.fasta)
    k = _resolve_k(seq_ids, args.k, args.max_size)
    clusters = _partition(seq_ids, k)

    cluster_payload = []
    for idx, members in enumerate(clusters):
        rep_id = members[0] if members else None
        cluster_payload.append(
            {
                "cluster_id": idx,
                "size": len(members),
                "seq_ids": members,
                "rep_id": rep_id,
            }
        )

    summary = {
        "k": k,
        "rep": args.rep,
        "strategy": args.strategy,
        "medoid_cap": args.medoid_cap,
        "clusters": cluster_payload,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
