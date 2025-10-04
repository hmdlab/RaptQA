#!/usr/bin/env python3
"""Run MAFFT (--xinsi) on cluster FASTA directories and record metadata."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

ALLOWED_CHARS = set("ACGUTNRYSWKMBDHV-".lower())


@dataclass
class ClusterJob:
    assignment: str
    fasta_path: Path
    output_dir: Path
    metadata_path: Path


@dataclass
class JobResult:
    job: ClusterJob
    status: str
    runtime_seconds: float
    exit_code: Optional[int]
    error: Optional[str]
    alignment_path: Optional[Path]
    log_path: Optional[Path]


def discover_jobs(input_root: Path, output_root: Path, metadata_root: Optional[Path]) -> List[ClusterJob]:
    jobs: List[ClusterJob] = []
    for assignment_dir in sorted(input_root.iterdir()):
        if not assignment_dir.is_dir():
            continue
        assignment = assignment_dir.name
        for fasta_path in sorted(assignment_dir.glob("*.fasta")):
            cluster_name = fasta_path.stem
            out_dir = output_root / assignment / cluster_name
            meta_dir = metadata_root / assignment if metadata_root else None
            meta_path = (meta_dir / f"{cluster_name}.json") if meta_dir else output_root / assignment / f"{cluster_name}.json"
            jobs.append(ClusterJob(assignment, fasta_path, out_dir, meta_path))
    return jobs


def _sanitize_fasta(source: Path, destination: Path) -> None:
    with source.open("r", encoding="utf-8") as fin, destination.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                fout.write(line + "\n")
                continue
            filtered = "".join(ch.upper() for ch in line if ch.lower() in ALLOWED_CHARS)
            if filtered:
                fout.write(filtered + "\n")


def run_mafft(job: ClusterJob, *, mafft_bin: str, mafft_args: List[str], threads: int, timeout: Optional[float], skip_existing: bool) -> JobResult:
    job.output_dir.mkdir(parents=True, exist_ok=True)
    if job.metadata_path:
        job.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    alignment_path = job.output_dir / "alignment.fasta"
    log_path = job.output_dir / "mafft.log"
    sanitized_path = job.output_dir / "input_sanitized.fasta"

    if skip_existing and alignment_path.exists():
        return JobResult(job, "skipped", 0.0, 0, None, alignment_path, log_path)

    _sanitize_fasta(job.fasta_path, sanitized_path)

    cmd = [mafft_bin, "--thread", str(threads), *mafft_args, str(sanitized_path)]
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        runtime = time.perf_counter() - start
    except subprocess.TimeoutExpired as exc:
        runtime = time.perf_counter() - start
        log_path.write_text(exc.stderr or "", encoding="utf-8")
        metadata = {
            "assignment": job.assignment,
            "cluster": job.fasta_path.stem,
            "status": "timeout",
            "command": cmd,
            "runtime_seconds": runtime,
        }
        job.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return JobResult(job, "timeout", runtime, None, "timeout", None, log_path)

    alignment_path.write_text(completed.stdout, encoding="utf-8")
    log_path.write_text(completed.stderr or "", encoding="utf-8")

    status = "ok" if completed.returncode == 0 else "error"
    error_msg = None if status == "ok" else f"mafft exited with {completed.returncode}"

    metadata = {
        "assignment": job.assignment,
        "cluster": job.fasta_path.stem,
        "status": status,
        "command": cmd,
        "runtime_seconds": runtime,
        "exit_code": completed.returncode,
        "alignment": str(alignment_path),
        "log": str(log_path),
        "sanitized_input": str(sanitized_path),
    }
    job.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return JobResult(job, status, runtime, completed.returncode, error_msg, alignment_path, log_path)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="Directory containing assignment/cluster_*.fasta structure")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory to place MAFFT outputs")
    parser.add_argument("--metadata-root", type=Path, help="Directory to place per-cluster metadata JSON")
    parser.add_argument("--mafft-bin", default=os.environ.get("MAFFT_BIN", "mafft-xinsi"))
    parser.add_argument("--mafft-args", default="", help="Additional MAFFT arguments (quoted string)")
    parser.add_argument("--threads", type=int, default=1, help="Threads per MAFFT invocation")
    parser.add_argument("--max-workers", type=int, default=1, help="Parallel workers")
    parser.add_argument("--timeout", type=float, default=600.0, help="Timeout per cluster in seconds")
    parser.add_argument("--skip-existing", action="store_true", help="Skip clusters with existing alignment")
    parser.add_argument("--summary", type=Path, help="Optional path for run summary JSON")

    args = parser.parse_args(argv)

    jobs = discover_jobs(args.input_root, args.output_root, args.metadata_root)
    if not jobs:
        raise SystemExit("No cluster FASTA files found under input root")

    extra_args = shlex.split(args.mafft_args)

    results: List[JobResult] = []
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
        futures = {
            executor.submit(
                run_mafft,
                job,
                mafft_bin=args.mafft_bin,
                mafft_args=extra_args,
                threads=args.threads,
                timeout=args.timeout,
                skip_existing=args.skip_existing,
            ): job
            for job in jobs
        }
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as exc:
                job = futures[future]
                results.append(
                    JobResult(job, "error", 0.0, None, str(exc), None, None)
                )

    if args.summary:
        summary_payload = {
            "mafft_bin": args.mafft_bin,
            "mafft_args": extra_args,
            "threads": args.threads,
            "max_workers": args.max_workers,
            "timeout": args.timeout,
            "results": [
                {
                    "assignment": res.job.assignment,
                    "cluster": res.job.fasta_path.stem,
                    "status": res.status,
                    "runtime_seconds": res.runtime_seconds,
                    "exit_code": res.exit_code,
                    "error": res.error,
                    "alignment": str(res.alignment_path) if res.alignment_path else None,
                    "log": str(res.log_path) if res.log_path else None,
                }
                for res in results
            ],
        }
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    failures = [res for res in results if res.status not in {"ok", "skipped"}]
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
