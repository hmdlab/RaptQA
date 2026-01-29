#!/usr/bin/env python3
"""Run MAFFT with tree output then cluster via `mafft_tree_cluster.py`."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
CLUSTER_SCRIPT = REPO_ROOT / "scripts" / "cluster" / "mafft_tree_cluster.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-fasta", type=Path, required=True, help="FASTA file to process")
    parser.add_argument(
        "--output-root", type=Path, required=True, help="Directory to write artefacts"
    )
    parser.add_argument("--mafft-bin", type=str, default="mafft", help="Path to MAFFT binary")
    parser.add_argument(
        "--mafft-args",
        type=str,
        default="",
        help="Additional MAFFT arguments (space separated string)",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--summary", type=Path, help="Optional path for workflow summary JSON")

    cluster = parser.add_argument_group("clustering options")
    cluster.add_argument("--cluster-strategy", choices=["height", "size"], default="height")
    cluster.add_argument("--cluster-rep", choices=["consensus", "medoid"], default="consensus")
    cluster.add_argument("--cluster-medoid-cap", type=int, default=1500)
    cluster.add_argument("--cluster-k", type=int)
    cluster.add_argument("--cluster-max-size", type=int)
    cluster.add_argument("--cluster-height", type=float)
    cluster.add_argument(
        "--cluster-out", type=Path, help="Override output dir for clustering results"
    )

    return parser


def ensure_cluster_option(args: argparse.Namespace) -> None:
    if not any([args.cluster_k, args.cluster_max_size, args.cluster_height]):
        raise SystemExit("one of --cluster-k/--cluster-max-size/--cluster-height must be specified")


def run_mafft(
    *,
    input_fasta: Path,
    output_root: Path,
    mafft_bin: str,
    mafft_args: List[str],
    threads: int,
) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    work_fasta = output_root / input_fasta.name
    shutil.copy2(input_fasta, work_fasta)

    alignment_path = output_root / "alignment.fasta"
    log_path = output_root / "mafft.log"

    cmd = [
        mafft_bin,
        "--thread",
        str(threads),
        "--6merpair",
        "--memsavetree",
        "--treeout",
        *mafft_args,
        work_fasta.name,
    ]

    start = time.perf_counter()
    with (
        alignment_path.open("w", encoding="utf-8") as align_handle,
        log_path.open("w", encoding="utf-8") as log_handle,
    ):
        completed = subprocess.run(
            cmd,
            cwd=output_root,
            stdout=align_handle,
            stderr=log_handle,
            text=True,
            check=False,
        )
    runtime = time.perf_counter() - start

    tree_path = output_root / f"{work_fasta.name}.tree"
    if not tree_path.exists():
        raise SystemExit(f"MAFFT tree file not found at {tree_path}")

    return {
        "command": cmd,
        "cwd": str(output_root),
        "work_fasta": str(work_fasta),
        "alignment": str(alignment_path),
        "log": str(log_path),
        "tree": str(tree_path),
        "exit_code": completed.returncode,
        "runtime_seconds": runtime,
    }


def run_cluster(
    *,
    tree_path: Path,
    fasta_path: Path,
    out_dir: Path,
    rep: str,
    medoid_cap: int,
    strategy: str,
    k: Optional[int],
    max_size: Optional[int],
    height: Optional[float],
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(CLUSTER_SCRIPT),
        "--tree",
        str(tree_path),
        "--fasta",
        str(fasta_path),
        "--out-dir",
        str(out_dir),
        "--rep",
        rep,
        "--medoid-cap",
        str(medoid_cap),
    ]

    if k is not None:
        cmd.extend(["-k", str(k)])
    if max_size is not None:
        cmd.extend(["--max-size", str(max_size)])
    if height is not None:
        cmd.extend(["--height", str(height)])
    if k is not None:
        cmd.extend(["--strategy", strategy])

    start = time.perf_counter()
    completed = subprocess.run(cmd, text=True, capture_output=True, check=False)
    runtime = time.perf_counter() - start

    summary_path = out_dir / "summary.json"
    summary_payload = None
    if summary_path.exists():
        summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))

    return {
        "command": cmd,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "exit_code": completed.returncode,
        "runtime_seconds": runtime,
        "summary": summary_payload,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ensure_cluster_option(args)

    mafft_args = args.mafft_args.split()

    mafft_info = run_mafft(
        input_fasta=args.input_fasta,
        output_root=args.output_root,
        mafft_bin=args.mafft_bin,
        mafft_args=mafft_args,
        threads=args.threads,
    )
    if mafft_info["exit_code"] != 0:
        summary_path = args.summary or (args.output_root / "workflow_summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps({"mafft": mafft_info, "cluster": None}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return mafft_info["exit_code"]

    cluster_out = args.cluster_out or (args.output_root / "clusters")
    cluster_info = run_cluster(
        tree_path=Path(mafft_info["tree"]),
        fasta_path=Path(mafft_info["work_fasta"]),
        out_dir=cluster_out,
        rep=args.cluster_rep,
        medoid_cap=args.cluster_medoid_cap,
        strategy=args.cluster_strategy,
        k=args.cluster_k,
        max_size=args.cluster_max_size,
        height=args.cluster_height,
    )

    summary = {
        "mafft": mafft_info,
        "cluster": cluster_info,
    }
    summary_path = args.summary or (args.output_root / "workflow_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return 0 if cluster_info["exit_code"] == 0 else cluster_info["exit_code"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
