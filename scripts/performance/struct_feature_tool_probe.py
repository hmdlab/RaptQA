"""Measure runtime/memory footprint of structural-feature external tools."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

ARTIFACT_ROOT = Path("artifacts/struct_cache/tool_checks")
COUNTS_DEFAULT = Path("data/RAPT3/processed/counts/RAPT3-3R_Result_Counts.csv")
TIME_REGEX = {
    "elapsed": re.compile(r"Elapsed .*: ([0-9:.]+)"),
    "max_rss": re.compile(r"Maximum resident set size \\(kbytes\\): (\\d+)"),
    "user": re.compile(r"User time \\(seconds\\): ([0-9.]+)"),
    "system": re.compile(r"System time \\(seconds\\): ([0-9.]+)"),
    "cpu_percent": re.compile(r"Percent of CPU this job got: ([0-9.]+)%"),
}


def read_sequences(path: Path, limit: int) -> List[str]:
    sequences: List[str] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            seq = row.get("Aptamer_sequence") or row.get("sequence")
            if not seq:
                continue
            sequences.append(seq.strip().upper())
            if len(sequences) >= limit:
                break
    if not sequences:
        raise RuntimeError(f"No sequences found in {path}")
    return sequences


def write_fasta(sequences: Iterable[str], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for idx, seq in enumerate(sequences, start=1):
            handle.write(f">seq{idx}\n{seq}\n")


def run_time_command(
    name: str,
    cmd: List[str],
    *,
    cwd: Path,
    stdin_data: str | None = None,
    env: Dict[str, str] | None = None,
) -> Dict[str, object]:
    log_path = cwd / f"{name}_time.txt"
    combined_env = os.environ.copy()
    if env:
        combined_env.update(env)
    time_command = os.environ.get("SELEX_RBM_TIME_COMMAND", "")
    if time_command:
        time_prefix = shlex.split(time_command)
    else:
        resolved_time = shutil.which("time")
        if not resolved_time:
            raise RuntimeError(
                "Unable to locate `time` command; set SELEX_RBM_TIME_COMMAND "
                "to a GNU time binary (e.g. `time` or `gtime`)."
            )
        time_prefix = [resolved_time]
    process = subprocess.run(
        [*time_prefix, "-v", *cmd],
        input=stdin_data,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=combined_env,
    )
    log_path.write_text(process.stdout + "\n" + process.stderr, encoding="utf-8")
    metrics: Dict[str, object] = {
        "command": cmd,
        "returncode": process.returncode,
        "stdout_path": str(log_path),
    }
    for key, pattern in TIME_REGEX.items():
        match = pattern.search(process.stderr)
        if match:
            metrics[key] = match.group(1)
    if process.returncode != 0:
        metrics["error"] = process.stderr.strip()
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counts",
        type=Path,
        default=COUNTS_DEFAULT,
        help="Counts CSV containing Aptamer_sequence column (default: RAPT3 3R)",
    )
    parser.add_argument(
        "--num-seqs", type=int, default=10, help="Number of sequences to sample for the probe"
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Output directory (default: artifacts/struct_cache/tool_checks/YYYYMMDD)",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Custom tag for the output directory (default: YYYYMMDD)",
    )
    parser.add_argument(
        "--locarna-bin",
        type=Path,
        default=Path.home() / "local/locarna/bin",
        help="Path containing locarna executables",
    )
    parser.add_argument(
        "--rnaclust-bin",
        type=Path,
        default=Path.home() / "local/rnaclust/bin",
        help="Path containing RNAclust executables",
    )
    args = parser.parse_args()

    sequences = read_sequences(args.counts, args.num_seqs)
    tag = args.tag or datetime.now().strftime("%Y%m%d")
    outdir = args.outdir or ARTIFACT_ROOT / tag
    outdir.mkdir(parents=True, exist_ok=True)

    multi_fasta = outdir / "probe_sequences.fa"
    write_fasta(sequences, multi_fasta)

    pair_a = outdir / "probe_seqA.fa"
    pair_b = outdir / "probe_seqB.fa"
    write_fasta([sequences[0]], pair_a)
    write_fasta([sequences[1 if len(sequences) > 1 else 0]], pair_b)

    metrics: Dict[str, object] = {
        "counts": str(args.counts),
        "num_sequences": len(sequences),
        "outputs": {},
    }

    home = os.path.expanduser("~")
    default_perl = os.environ.get("PERL5LIB", "")
    probe_perl = os.pathsep.join(
        filter(None, [default_perl, f"{home}/local/rnaclust/lib/perl", f"{home}/lib_old/perl"])
    )
    path_env = {
        "PATH": f"{home}/local/capr/bin:{args.rnaclust_bin}:{args.locarna_bin}:{os.environ.get('PATH', '')}",
        "PERL5LIB": probe_perl,
        "LOCARNA_BIN": str(args.locarna_bin),
    }

    # RNAfold (process entire FASTA)
    metrics["outputs"]["rnafold"] = run_time_command(
        "rnafold",
        ["RNAfold", "--noPS"],
        cwd=outdir,
        stdin_data=multi_fasta.read_text(encoding="utf-8"),
        env=path_env,
    )

    # CapR (per-base features)
    capr_output = outdir / "capr_output.txt"
    metrics["outputs"]["capr"] = run_time_command(
        "capr",
        ["capr", "-i", str(multi_fasta), "-o", str(capr_output)],
        cwd=outdir,
        env=path_env,
    )

    # LocARNA (pairwise alignment for first two sequences)
    metrics["outputs"]["locarna"] = run_time_command(
        "locarna",
        ["locarna", str(pair_a), str(pair_b)],
        cwd=outdir,
        env=path_env,
    )

    # RNAclust (cluster small set)
    rnaclust_dir = outdir / "rnaclust_probe"
    if rnaclust_dir.exists():
        subprocess.run(["rm", "-rf", str(rnaclust_dir)], check=False)
    metrics["outputs"]["rnaclust"] = run_time_command(
        "rnaclust",
        [
            "RNAclust",
            "--fasta",
            str(multi_fasta),
            "--dir",
            str(rnaclust_dir),
            "--cpu",
            "1",
            "--malig",
            "--localbin",
            str(args.rnaclust_bin),
        ],
        cwd=outdir,
        env=path_env,
    )

    summary_path = outdir / "tool_probe_summary.json"
    summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
