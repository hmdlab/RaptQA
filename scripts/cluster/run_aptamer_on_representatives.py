#!/usr/bin/env python3
"""Run AptamerRunner on representative FASTA sequences and build relation files."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PREDICT = [
    sys.executable,
    str(REPO_ROOT / "tools" / "aptamer_pkg" / "aptamer" / "predict_structures.py"),
]
DEFAULT_CREATE_GRAPH = [
    sys.executable,
    str(REPO_ROOT / "tools" / "aptamer_pkg" / "aptamer" / "create_graph.py"),
]


@dataclass
class CommandResult:
    command: List[str]
    exit_code: int
    runtime_seconds: float
    stdout: Optional[str]
    stderr: Optional[str]
    outputs: Dict[str, str]


def _parse_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representatives-fasta", type=Path, required=True)
    parser.add_argument("--clusters-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--predict-runner", nargs="+", help="Override predict runner command")
    parser.add_argument(
        "--create-graph-runner", nargs="+", help="Override create-graph runner command"
    )
    parser.add_argument(
        "--predict-extra", nargs="*", default=[], help="Extra args appended to predict command"
    )
    parser.add_argument(
        "--create-graph-extra",
        nargs="*",
        default=[],
        help="Extra args appended to create-graph command",
    )
    parser.add_argument("--edge-type", default="both")
    parser.add_argument("--max-edit-dist", type=int, default=6)
    parser.add_argument("--max-tree-dist", type=int, default=20)
    parser.add_argument("--num-batches", type=int, default=1)
    parser.add_argument("--spawn", action="store_true", help="Pass --spawn to create-graph")
    parser.add_argument(
        "--timeout", type=float, default=None, help="Optional timeout per command (seconds)"
    )
    parser.add_argument("--summary", type=Path, help="Optional path for summary JSON")
    parser.add_argument("--relation-tsv", type=Path, help="Optional path for relation TSV output")
    parser.add_argument("--relation-json", type=Path, help="Optional path for relation JSON output")
    return parser


def _run_command(cmd: List[str], *, cwd: Path, timeout: Optional[float]) -> CommandResult:
    start = time.perf_counter()
    completed = subprocess.run(
        cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout, check=False
    )
    runtime = time.perf_counter() - start
    return CommandResult(
        command=cmd,
        exit_code=completed.returncode,
        runtime_seconds=runtime,
        stdout=completed.stdout,
        stderr=completed.stderr,
        outputs={},
    )


def _read_fasta(path: Path) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    current: Optional[str] = None
    seq_chunks: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    headers[current] = "".join(seq_chunks)
                current = line[1:]
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if current is not None:
            headers[current] = "".join(seq_chunks)
    return headers


def _load_clusters(path: Path) -> Dict[str, List[Dict[str, str]]]:
    clusters: Dict[str, List[Dict[str, str]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cluster_id = row.get("cluster_id") or ""
            clusters.setdefault(cluster_id, []).append(row)
    return clusters


def _write_relation_tsv(path: Path, mapping: Dict[str, Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["cluster_id", "representative_id", "cluster_size", "member_header", "fasta_index"]
        )

        def _sort_key(item: tuple[str, Dict[str, object]]) -> tuple[int, str]:
            key, _ = item
            return (int(key), "") if key.isdigit() else (0, key)

        for cluster_id, payload in sorted(mapping.items(), key=_sort_key):
            rep_id = payload["representative_id"]
            members = payload["members"]
            cluster_size = payload["cluster_size"]
            for member in members:
                writer.writerow(
                    [
                        cluster_id,
                        rep_id,
                        cluster_size,
                        member.get("header", ""),
                        member.get("fasta_index", ""),
                    ]
                )


def _write_relation_json(path: Path, mapping: Dict[str, Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = _parse_cli()
    args = parser.parse_args(list(argv) if argv is not None else None)

    output_root: Path = args.output_root.resolve()
    predict_dir = output_root / "predict"
    graph_dir = output_root / "graph"
    predict_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    work_fasta = predict_dir / args.representatives_fasta.name
    shutil.copy2(args.representatives_fasta, work_fasta)

    predict_cmd = list(args.predict_runner or DEFAULT_PREDICT)
    if "predict_structures.py" in predict_cmd[-1] and predict_cmd == DEFAULT_PREDICT:
        # nothing extra
        pass
    predict_cmd.extend(
        [
            str(work_fasta),
            "-o",
            str(predict_dir / f"{work_fasta.stem}.struct.fa"),
            "--stats",
            str(predict_dir / f"{work_fasta.stem}.properties"),
            "--log",
            str(predict_dir / f"{work_fasta.stem}.log"),
        ]
    )
    predict_cmd.extend(args.predict_extra)

    predict_result = _run_command(predict_cmd, cwd=predict_dir, timeout=args.timeout)
    predict_result.outputs = {
        "struct_fasta": str(predict_dir / f"{work_fasta.stem}.struct.fa"),
        "stats": str(predict_dir / f"{work_fasta.stem}.properties"),
        "log": str(predict_dir / f"{work_fasta.stem}.log"),
    }

    if predict_result.exit_code != 0:
        summary = {
            "predict": predict_result.__dict__,
            "create_graph": None,
            "relation": None,
        }
        summary_path = args.summary or (output_root / "aptamer_workflow_summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return predict_result.exit_code

    struct_fasta_path = Path(predict_result.outputs["struct_fasta"]).resolve()

    graph_cmd = list(args.create_graph_runner or DEFAULT_CREATE_GRAPH)
    graph_cmd.extend(
        [
            str(struct_fasta_path),
            "-o",
            str(graph_dir / f"{struct_fasta_path.stem}.xgmml"),
            "-t",
            args.edge_type,
            "-e",
            str(args.max_edit_dist),
            "-d",
            str(args.max_tree_dist),
            "--num_batches",
            str(args.num_batches),
        ]
    )
    if args.spawn:
        graph_cmd.append("--spawn")
    graph_cmd.extend(args.create_graph_extra)

    graph_result = _run_command(graph_cmd, cwd=graph_dir, timeout=args.timeout)
    graph_result.outputs = {
        "xgmml": str(graph_dir / f"{struct_fasta_path.stem}.xgmml"),
        "stdout_log": str(graph_dir / f"{struct_fasta_path.stem}.stdout.log"),
        "stderr_log": str(graph_dir / f"{struct_fasta_path.stem}.stderr.log"),
    }
    Path(graph_result.outputs["stdout_log"]).write_text(graph_result.stdout or "", encoding="utf-8")
    Path(graph_result.outputs["stderr_log"]).write_text(graph_result.stderr or "", encoding="utf-8")

    clusters = _load_clusters(args.clusters_csv)
    representatives = _read_fasta(args.representatives_fasta)

    relation: Dict[str, Dict[str, object]] = {}
    for cluster_id, members in clusters.items():
        rep_id = next(
            (header for header in representatives if header.startswith(f"cluster_{cluster_id}_")),
            None,
        )
        relation[cluster_id] = {
            "representative_id": rep_id or "",
            "cluster_size": len(members),
            "members": members,
        }

    relation_tsv_path = args.relation_tsv or (output_root / "representative_relation.tsv")
    relation_json_path = args.relation_json or (output_root / "representative_relation.json")
    _write_relation_tsv(relation_tsv_path, relation)
    _write_relation_json(relation_json_path, relation)

    summary = {
        "predict": predict_result.__dict__,
        "create_graph": graph_result.__dict__,
        "relation": {
            "tsv": str(relation_tsv_path),
            "json": str(relation_json_path),
            "clusters": len(relation),
        },
    }
    summary_path = args.summary or (output_root / "aptamer_workflow_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return 0 if graph_result.exit_code == 0 else graph_result.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
