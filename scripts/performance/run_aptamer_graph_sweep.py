#!/usr/bin/env python3
"""Run AptamerRunner create-graph sweeps and collect metrics."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.performance.aptamer_graph_utils import GraphStats, validate_xgmml


@dataclass
class SweepResult:
    edge_type: str
    edit_distance: int
    tree_distance: int
    command: List[str]
    output_path: str
    runtime_seconds: float
    return_code: int
    node_count: Optional[int]
    edge_count: Optional[int]
    node_attributes: Optional[List[str]]
    edge_attributes: Optional[List[str]]
    stdout_log: Optional[str]
    stderr_log: Optional[str]


def _parse_edge_types(values: Iterable[str]) -> List[str]:
    edge_types: List[str] = []
    for value in values:
        value = value.strip()
        if not value:
            continue
        edge_types.append(value)
    if not edge_types:
        raise argparse.ArgumentTypeError("--edge-types requires at least one value")
    return edge_types


def _parse_ints(values: Iterable[str], flag: str) -> List[int]:
    ints: List[int] = []
    for value in values:
        try:
            ints.append(int(value, 10))
        except ValueError as exc:  # pragma: no cover - guarded by argparse
            raise argparse.ArgumentTypeError(
                f"{flag} expects integer values, got '{value}'"
            ) from exc
    if not ints:
        raise argparse.ArgumentTypeError(f"{flag} requires at least one value")
    return ints


def _build_output_name(struct_fasta: Path, edge_type: str, edit: int, tree: int) -> str:
    base = struct_fasta.name.replace(".", "_")
    return f"{base}_t{edge_type}_e{edit}_d{tree}.xgmml"


def run_sweep(args: argparse.Namespace) -> dict:
    struct_fasta = args.struct_fasta.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    log_dir = args.log_dir.resolve() if args.log_dir else output_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    workdir = args.workdir.resolve() if args.workdir else struct_fasta.parent

    edge_types = _parse_edge_types(args.edge_types)
    edit_dists = _parse_ints(args.edit_dists, "--edit-dists")
    tree_dists = _parse_ints(args.tree_dists, "--tree-dists")

    extra_args: List[str] = []
    for token in args.extra_args:
        extra_args.extend(shlex.split(token))

    runner = list(args.runner)
    if not runner:
        raise ValueError("--runner must contain at least one token")

    results: List[SweepResult] = []

    for edge_type, edit, tree in product(edge_types, edit_dists, tree_dists):
        output_name = _build_output_name(struct_fasta, edge_type, edit, tree)
        graph_path = output_dir / output_name
        stdout_path = log_dir / f"{output_name}.stdout.log"
        stderr_path = log_dir / f"{output_name}.stderr.log"

        if args.skip_existing and graph_path.exists():
            stats = validate_xgmml(graph_path)
            results.append(
                SweepResult(
                    edge_type=edge_type,
                    edit_distance=edit,
                    tree_distance=tree,
                    command=[],
                    output_path=str(graph_path),
                    runtime_seconds=0.0,
                    return_code=0,
                    node_count=stats.node_count,
                    edge_count=stats.edge_count,
                    node_attributes=sorted(stats.node_attributes),
                    edge_attributes=sorted(stats.edge_attributes),
                    stdout_log=str(stdout_path if stdout_path.exists() else ""),
                    stderr_log=str(stderr_path if stderr_path.exists() else ""),
                )
            )
            continue

        cmd = runner + [
            "create-graph",
            str(struct_fasta),
            "-t",
            edge_type,
            "-e",
            str(edit),
            "-d",
            str(tree),
            "-o",
            str(graph_path),
        ]
        if extra_args:
            cmd.extend(extra_args)

        start = time.perf_counter()
        completed = subprocess.run(
            cmd,
            check=False,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=args.timeout,
        )
        runtime = time.perf_counter() - start

        stdout_path.write_text(completed.stdout or "", encoding="utf-8")
        stderr_path.write_text(completed.stderr or "", encoding="utf-8")

        if completed.returncode != 0:
            raise RuntimeError(
                f"Command {' '.join(cmd)} failed with return code {completed.returncode}. "
                f"See {stderr_path} for details."
            )

        stats: Optional[GraphStats] = None
        if graph_path.exists():
            stats = validate_xgmml(graph_path)

        results.append(
            SweepResult(
                edge_type=edge_type,
                edit_distance=edit,
                tree_distance=tree,
                command=cmd,
                output_path=str(graph_path),
                runtime_seconds=runtime,
                return_code=completed.returncode,
                node_count=stats.node_count if stats else None,
                edge_count=stats.edge_count if stats else None,
                node_attributes=sorted(stats.node_attributes) if stats else None,
                edge_attributes=sorted(stats.edge_attributes) if stats else None,
                stdout_log=str(stdout_path),
                stderr_log=str(stderr_path),
            )
        )

    metrics_output = args.metrics_output
    if metrics_output is None:
        metrics_output = output_dir / "aptamer_runner_graph_sweep.json"
    metrics_output = metrics_output.resolve()
    metrics_output.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "struct_fasta": str(struct_fasta),
        "output_dir": str(output_dir),
        "log_dir": str(log_dir),
        "runner": runner,
        "edge_types": edge_types,
        "edit_distances": edit_dists,
        "tree_distances": tree_dists,
        "results": [asdict(result) for result in results],
    }

    metrics_output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--struct-fasta", type=Path, required=True, help="Path to *.struct.fa file")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory to write XGMML outputs"
    )
    parser.add_argument(
        "--runner",
        nargs="+",
        default=["AptamerRunner"],
        help="Command tokens used to invoke AptamerRunner (default: %(default)s)",
    )
    parser.add_argument(
        "--edge-types",
        nargs="+",
        default=["both"],
        help="Edge types to sweep (e.g. both edit tree)",
    )
    parser.add_argument(
        "--edit-dists",
        nargs="+",
        required=True,
        help="Edit distance thresholds to sweep",
    )
    parser.add_argument(
        "--tree-dists",
        nargs="+",
        required=True,
        help="Tree distance thresholds to sweep",
    )
    parser.add_argument(
        "--extra-args",
        nargs="*",
        default=[],
        help="Additional argument strings appended to the runner command",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        help="Path to summary JSON (default: <output-dir>/aptamer_runner_graph_sweep.json)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="Directory to write stdout/stderr logs (default: output dir)",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        help="Working directory for runner (default: directory containing struct-fasta)",
    )
    parser.add_argument("--timeout", type=float, help="Optional timeout per run (seconds)")
    parser.add_argument(
        "--skip-existing", action="store_true", help="Reuse existing XGMML without re-running"
    )

    parsed = parser.parse_args(argv)
    run_sweep(parsed)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
