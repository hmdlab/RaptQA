#!/usr/bin/env python3
"""Build MSA alignments per pseudo-cluster directly from a SELEX dataset.

This utility partitions sequences into deterministic buckets and runs mlocarna
to produce per-cluster alignments. It is a pragmatic fallback when a curated
RNAclust partition is not available. After alignment, you can generate a
manifest via `scripts/preprocess/generate_msa_manifest.py`.

Example:
  python -m scripts.preprocess.build_msa_from_dataset \
    --data-dir data/RAPT3/processed/counts \
    --output-root artifacts/struct_cache/rapt3/aln_clusters \
    --clusters 200 --max-per-cluster 200 --threads 4
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def _load_sequences(data_dir: Path) -> Dict[int, str]:
    from selex_rbm.data import RnaSeqBetaDataset

    ds = RnaSeqBetaDataset(str(data_dir))
    seqs: Dict[int, str] = {}
    for seq_id, seq in enumerate(ds.id_to_seq):
        seqs[int(seq_id)] = seq
    return seqs


def _hash_cluster(seq: str, clusters: int) -> int:
    h = hashlib.blake2b(seq.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % max(1, clusters)


def _partition(
    sequences: Dict[int, str], *, clusters: int, max_per_cluster: int | None
) -> Dict[int, List[Tuple[int, str]]]:
    buckets: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    for sid, seq in sequences.items():
        cid = _hash_cluster(seq, clusters)
        lst = buckets[cid]
        if max_per_cluster is None or len(lst) < max_per_cluster:
            lst.append((sid, seq))
    return buckets


def _write_fasta(entries: Iterable[Tuple[int, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for sid, seq in entries:
            fh.write(f">seq_{sid}\n{seq}\n")


def _run_mlocarna(fasta: Path, results_dir: Path, *, threads: int, mlocarna: str | None = None) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    # Prefer an explicit target directory to simplify discovery.
    exe = mlocarna or "mlocarna"
    cmd = [
        exe,
        str(fasta),
        "--tgtdir",
        str(results_dir),
    ]
    if threads and threads > 1:
        cmd += ["--threads", str(int(threads))]
    subprocess.run(cmd, check=True)


def _run_mafft(
    fasta: Path,
    results_dir: Path,
    *,
    threads: int,
    mafft: str,
    mafft_mode: str,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    aln_path = results_dir / "result.aln"
    cmd = [
        mafft,
        "--clustalout",
        "--thread",
        str(max(1, threads)),
    ]
    if mafft_mode:
        cmd.append(mafft_mode)
    cmd.append(str(fasta))
    with aln_path.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build MSA alignments from a dataset")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--clusters", type=int, default=200)
    ap.add_argument("--max-per-cluster", type=int, default=200)
    ap.add_argument(
        "--max-clusters",
        type=int,
        default=None,
        help="Optional limit on the number of clusters processed (for smoke runs)",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mlocarna", type=str, help="Explicit path to mlocarna executable")
    ap.add_argument("--mafft", type=str, help="Explicit path to MAFFT executable (structure-aware mode)")
    ap.add_argument(
        "--mafft-mode",
        type=str,
        default="--xinsi",
        help="Additional MAFFT mode flag (e.g. --xinsi, --linsi). Ignored if --mafft 未指定",
    )
    ap.add_argument(
        "--identity",
        action="store_true",
        help="Do not call external tools; write identity alignments (no gaps)",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--log-root",
        type=Path,
        default=None,
        help="Directory to store MSA runtime metrics (default: <output_root>/../msa_runs)",
    )
    ap.add_argument(
        "--cluster-timeout",
        type=float,
        default=600.0,
        help="Abort processing if a single cluster runtime exceeds this many seconds (<=0 to disable)",
    )
    args = ap.parse_args()

    sequences = _load_sequences(args.data_dir)
    buckets = _partition(sequences, clusters=args.clusters, max_per_cluster=args.max_per_cluster)

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    log_root = args.log_root or (output_root.parent / "msa_runs")
    timestamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    log_dir = log_root / timestamp
    if log_dir.exists():
        log_dir = log_root / f"{timestamp}_{int(time.time() * 1e6) % 1000000}"
    log_dir.mkdir(parents=True, exist_ok=True)

    run_summary: Dict[str, object] = {
        "started_at": dt.datetime.utcnow().isoformat() + "Z",
        "data_dir": str(args.data_dir.resolve()),
        "output_root": str(output_root.resolve()),
        "clusters_requested": args.clusters,
        "max_per_cluster": args.max_per_cluster,
        "max_clusters": args.max_clusters,
        "threads": args.threads,
        "identity": bool(args.identity),
        "use_mafft": bool(args.mafft and not args.identity),
        "use_mlocarna": bool(args.mlocarna and not args.identity and not args.mafft),
        "resume": bool(args.resume),
        "cluster_timeout_seconds": args.cluster_timeout,
        "entries": [],
    }

    aborted = False

    for processed, (cid, items) in enumerate(sorted(buckets.items())):
        if args.max_clusters is not None and processed >= args.max_clusters:
            break
        cluster_dir = output_root / f"cluster_{cid:04d}" / "results"
        aln_path = cluster_dir / "result.aln"
        reliability_path = cluster_dir / "result.bmreliability"
        entry: Dict[str, object] = {
            "cluster_index": int(cid),
            "num_sequences": len(items),
            "alignment_path": str(aln_path),
            "status": "pending",
        }
        start_time = time.perf_counter()

        if args.resume and aln_path.exists():
            entry["status"] = "skipped"
            entry["runtime_seconds"] = 0.0
            entry["tool"] = "resume"
            run_summary["entries"].append(entry)
            continue
        cluster_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = cluster_dir / "cluster.fa"
        _write_fasta(items, fasta_path)
        tool_used = "identity" if args.identity else ("mafft" if args.mafft else "mlocarna")
        if args.identity:
            aln_path = cluster_dir / "result.aln"
            # Write a minimal CLUSTAL-like alignment with no gaps
            with aln_path.open("w", encoding="utf-8") as fh:
                fh.write("CLUSTAL W (1.83) multiple sequence alignment\n\n")
                for sid, seq in items:
                    fh.write(f"seq_{sid}    {seq}\n")
                fh.write("\n")
            # Optional: provide uniform reliability values
            rel_path = cluster_dir / "result.bmreliability"
            L = len(items[0][1]) if items else 0
            with rel_path.open("w", encoding="utf-8") as fh:
                for i in range(1, L + 1):
                    fh.write(f"{i} 0.95\n")
            reliability_path = rel_path
        elif args.mafft:
            _run_mafft(
                fasta_path,
                cluster_dir,
                threads=args.threads,
                mafft=args.mafft,
                mafft_mode=args.mafft_mode,
            )
            rel_path = cluster_dir / "result.bmreliability"
            L = len(items[0][1]) if items else 0
            with rel_path.open("w", encoding="utf-8") as fh:
                for i in range(1, L + 1):
                    fh.write(f"{i} 0.95\n")
            reliability_path = rel_path
        else:
            _run_mlocarna(fasta_path, cluster_dir, threads=args.threads, mlocarna=args.mlocarna)

        elapsed = time.perf_counter() - start_time
        entry["runtime_seconds"] = elapsed
        entry["status"] = "ok"
        entry["tool"] = tool_used
        entry["reliability_path"] = str(reliability_path) if reliability_path.exists() else None
        entry["sequence_length"] = len(items[0][1]) if items else 0
        run_summary["entries"].append(entry)

        if args.cluster_timeout > 0 and elapsed > args.cluster_timeout:
            entry["status"] = "timeout"
            aborted = True
            break

    run_summary["completed_at"] = dt.datetime.utcnow().isoformat() + "Z"
    if aborted:
        run_summary["aborted"] = True

    metrics_path = log_dir / "metrics.json"
    metrics_path.write_text(json.dumps(run_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(str(output_root))


if __name__ == "__main__":  # pragma: no cover
    main()
