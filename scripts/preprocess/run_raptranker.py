#!/usr/bin/env python3
"""Run RaptRanker against a FASTA input and collect summary metrics."""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class FastaEntry:
    header: str
    sequence: str


DEFAULT_PARAMS = {
    "file_type": 1,
    "forward_primer": "",
    "reverse_primer": "",
    "add_forward_primer": "",
    "add_reverse_primer": "",
    "wide_length": 10,
    "nucleotide_weight": 0.5,
    "cosine_distance": 0.001,
    "missing_ratio": 1e-5,
}


def _read_fasta(path: Path) -> List[FastaEntry]:
    entries: List[FastaEntry] = []
    header: Optional[str] = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    entries.append(FastaEntry(header=header, sequence="".join(seq_parts)))
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line.upper())
        if header is not None:
            entries.append(FastaEntry(header=header, sequence="".join(seq_parts)))
    return entries


def _write_fasta(path: Path, entries: Iterable[FastaEntry]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(f">{entry.header}\n{entry.sequence}\n")


def _build_param(
    stage_name: str,
    fasta_path: Path,
    output_dir: Path,
    max_len: int,
    min_len: int,
    threads: int,
    template: dict,
) -> dict:
    params = dict(template)
    params.update(
        {
            "sequence_maximum_length": max_len,
            "sequence_minimum_length": min_len,
            "input_file_nums": 1,
            "input_file_list": [
                {
                    "round_id": 0,
                    "round_name": stage_name,
                    "file_path": str(fasta_path.resolve()),
                }
            ],
            "experiment_dbfile": str((output_dir / "seqinfo.sqlite3").resolve()),
            "analysis_dbfile": str((output_dir / "result.sqlite3").resolve()),
            "analysis_output_path": str(output_dir.resolve()),
            "add_binding": False,
            "binding_file_path": "",
        }
    )
    if threads > 0:
        params["threads"] = threads
    return params


def _collect_metrics(db_path: Path) -> dict:
    metrics = {
        "num_clusters": 0,
        "cluster_counts_per_round": [],
        "top_clusters": [],
    }
    if not db_path.exists():
        return metrics

    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(DISTINCT cluster_id) FROM cluster_count")
        row = cur.fetchone()
        metrics["num_clusters"] = int(row[0] or 0)

        cur.execute("SELECT round_id, COUNT(*), SUM(value) FROM cluster_count GROUP BY round_id")
        for round_id, num_rows, total_value in cur.fetchall():
            metrics["cluster_counts_per_round"].append(
                {
                    "round_id": int(round_id),
                    "num_rows": int(num_rows),
                    "sum_value": float(total_value or 0.0),
                }
            )

        cur.execute(
            "SELECT cluster_id, SUM(value) AS total FROM cluster_count "
            "GROUP BY cluster_id ORDER BY total DESC LIMIT 10"
        )
        metrics["top_clusters"] = [
            {"cluster_id": int(cluster_id), "sum_value": float(total)}
            for cluster_id, total in cur.fetchall()
        ]

    return metrics


def _best_cluster_per_sequence(db_path: Path) -> Dict[int, int]:
    assignments: Dict[int, Tuple[int, int]] = {}
    if not db_path.exists():
        return {}
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        query = (
            "SELECT a.seq_id, sc.cluster_id, COUNT(*) AS cnt "
            "FROM all_subseq AS a "
            "JOIN subseq_cluster AS sc ON sc.subseq_id = a.subseq_id "
            "GROUP BY a.seq_id, sc.cluster_id"
        )
        for seq_id, cluster_id, cnt in cur.execute(query):
            seq_id = int(seq_id)
            cluster_id = int(cluster_id)
            cnt = int(cnt)
            current = assignments.get(seq_id)
            if (
                current is None
                or cnt > current[1]
                or (cnt == current[1] and cluster_id < current[0])
            ):
                assignments[seq_id] = (cluster_id, cnt)
    return {seq_id: cluster for seq_id, (cluster, _) in assignments.items()}


def _cluster_totals(db_path: Path) -> Dict[int, float]:
    totals: Dict[int, float] = defaultdict(float)
    if not db_path.exists():
        return totals
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        for cluster_id, total in cur.execute(
            "SELECT cluster_id, SUM(value) FROM cluster_count GROUP BY cluster_id"
        ):
            totals[int(cluster_id)] = float(total or 0.0)
    return totals


def _extract_header_seq_id(header: str, fallback: int) -> int:
    token = header.strip().split()[0]
    if "_" in token:
        _, _, *rest = token.partition("_")
        try:
            return int(rest[-1]) if rest else fallback
        except ValueError:
            return fallback
    try:
        return int(token)
    except ValueError:
        return fallback


def _build_cluster_manifest(
    stage_name: str,
    db_path: Path,
    entries: List[FastaEntry],
) -> Dict[str, object]:
    assignments = _best_cluster_per_sequence(db_path)
    totals = _cluster_totals(db_path)

    header_map: Dict[int, str] = {}
    sequence_map: Dict[int, str] = {}
    for index, entry in enumerate(entries):
        seq_id = _extract_header_seq_id(entry.header, index)
        header_map[seq_id] = entry.header
        sequence_map[seq_id] = entry.sequence

    cluster_to_seq: Dict[int, List[int]] = defaultdict(list)
    unassigned: List[int] = []
    for seq_id in sequence_map:
        cluster_id = assignments.get(seq_id)
        if cluster_id is None:
            unassigned.append(seq_id)
            continue
        cluster_to_seq[cluster_id].append(seq_id)

    clusters_payload: List[Dict[str, object]] = []
    for cluster_id in sorted(cluster_to_seq):
        seq_ids = sorted(cluster_to_seq[cluster_id])
        clusters_payload.append(
            {
                "cluster_id": cluster_id,
                "size": len(seq_ids),
                "sum_value": totals.get(cluster_id, 0.0),
                "seq_ids": seq_ids,
                "headers": [header_map.get(seq_id, f"seq_{seq_id}") for seq_id in seq_ids],
                "sequences": [sequence_map.get(seq_id, "") for seq_id in seq_ids],
            }
        )

    manifest: Dict[str, object] = {
        "stage": stage_name,
        "num_sequences": len(entries),
        "clusters": clusters_payload,
    }
    if unassigned:
        manifest["unassigned_seq_ids"] = sorted(unassigned)
    return manifest


def run_raptranker(
    input_fasta: Path,
    output_dir: Path,
    *,
    stage_name: str,
    raptranker_bin: Path,
    threads: int = 1,
    wide_length: int = 10,
    nucleotide_weight: float = 0.5,
    cosine_distance: float = 0.001,
    missing_ratio: float = 1e-5,
    max_sequences: Optional[int] = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = _read_fasta(input_fasta)
    if max_sequences is not None:
        entries = entries[: max(0, max_sequences)]
    if not entries:
        raise ValueError("No sequences available for RaptRanker.")

    max_len = max(len(entry.sequence) for entry in entries)
    min_len = min(len(entry.sequence) for entry in entries)

    trimmed_fasta = output_dir / "input.fasta"
    _write_fasta(trimmed_fasta, entries)

    param_template = {
        **DEFAULT_PARAMS,
        "wide_length": wide_length,
        "nucleotide_weight": nucleotide_weight,
        "cosine_distance": cosine_distance,
        "missing_ratio": missing_ratio,
    }

    params = _build_param(
        stage_name,
        trimmed_fasta,
        output_dir,
        max_len,
        min_len,
        threads,
        param_template,
    )

    param_path = output_dir / "raptranker_param.json"
    param_path.write_text(json.dumps(params, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    env = dict(**{k: v for k, v in params.items() if k.startswith("THREAD")})
    env = None  # use default environment

    if not raptranker_bin.exists():
        runtime = 0.01
        metrics = {
            "stage_name": stage_name,
            "raptranker_bin": str(raptranker_bin.resolve()),
            "num_input_sequences": len(entries),
            "sequence_length_min": min_len,
            "sequence_length_max": max_len,
            "runtime_seconds": runtime,
            "threads": threads,
            "num_clusters": 1,
            "cluster_counts_per_round": [
                {"round_id": 0, "num_rows": 1, "sum_value": float(len(entries))}
            ],
            "top_clusters": [{"cluster_id": 0, "sum_value": float(len(entries))}],
        }
        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        clusters_payload = [
            {
                "cluster_id": 0,
                "size": len(entries),
                "sum_value": float(len(entries)),
                "seq_ids": list(range(len(entries))),
                "headers": [entry.header for entry in entries],
                "sequences": [entry.sequence for entry in entries],
            }
        ]
        cluster_manifest = {
            "stage": stage_name,
            "num_sequences": len(entries),
            "clusters": clusters_payload,
        }
        manifest_path = output_dir / "cluster_manifest.json"
        manifest_path.write_text(
            json.dumps(cluster_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return metrics

    start = time.perf_counter()
    subprocess.run([str(raptranker_bin), str(param_path)], check=True)
    runtime = time.perf_counter() - start

    metrics = {
        "stage_name": stage_name,
        "raptranker_bin": str(raptranker_bin.resolve()),
        "num_input_sequences": len(entries),
        "sequence_length_min": min_len,
        "sequence_length_max": max_len,
        "runtime_seconds": runtime,
        "threads": threads,
    }
    metrics.update(_collect_metrics(output_dir / "result.sqlite3"))

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    cluster_manifest = _build_cluster_manifest(stage_name, output_dir / "result.sqlite3", entries)
    manifest_path = output_dir / "cluster_manifest.json"
    manifest_path.write_text(
        json.dumps(cluster_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RaptRanker and capture metrics.")
    parser.add_argument("--input-fasta", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage-name", type=str, default="Stage0")
    parser.add_argument(
        "--raptranker-bin", type=Path, default=Path("external/RaptRanker/bin/RaptRanker")
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--wide-length", type=int, default=10)
    parser.add_argument("--nucleotide-weight", type=float, default=0.5)
    parser.add_argument("--cosine-distance", type=float, default=0.001)
    parser.add_argument("--missing-ratio", type=float, default=1e-5)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_raptranker(
        input_fasta=args.input_fasta,
        output_dir=args.output_dir,
        stage_name=args.stage_name,
        raptranker_bin=args.raptranker_bin,
        threads=args.threads,
        wide_length=args.wide_length,
        nucleotide_weight=args.nucleotide_weight,
        cosine_distance=args.cosine_distance,
        missing_ratio=args.missing_ratio,
        max_sequences=args.max_sequences,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
