"""MMseqs2 easy-linclust backend implementation."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional

from .base import (
    BackendDescriptor,
    ExecutionContext,
    SequenceClusteringBackend,
    SequenceClusteringInput,
    SequenceClusteringResult,
)


@dataclass
class MMseqsEasyLinclustBackend(SequenceClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="mmseqs",
        display_name="MMseqs2 easy-linclust",
        required_binaries=("mmseqs",),
        notes="Generates clusters using mmseqs easy-linclust.",
    )

    min_seq_id: float = 0.8
    coverage: float = 0.8

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        db_dir = work_dir / "mmseqs_db"
        cluster_dir = work_dir / "clusters"
        tmp_dir = context.tmp_dir or work_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        self._run_mmseqs(
            fasta=inputs.fasta_path,
            db=db_dir,
            cluster=cluster_dir,
            tmp=tmp_dir,
            threads=context.threads,
        )
        clusters = self._parse_cluster_tsv(cluster_dir / "cluster.tsv")
        metrics = {
            "backend": self.descriptor.id,
            "min_seq_id": self.min_seq_id,
            "coverage": self.coverage,
        }
        return SequenceClusteringResult(clusters=clusters, metrics=metrics)

    def _run_mmseqs(
        self,
        *,
        fasta: Path,
        db: Path,
        cluster: Path,
        tmp: Path,
        threads: int,
    ) -> None:
        cmd = [
            "mmseqs",
            "easy-linclust",
            str(fasta),
            str(db),
            str(cluster),
            str(tmp),
            "--min-seq-id",
            str(self.min_seq_id),
            "-c",
            str(self.coverage),
            "--threads",
            str(threads),
            "--cluster-mode",
            "2",
            "--format-output",
            "query,target",
        ]
        subprocess.run(cmd, check=True)

    @staticmethod
    def _parse_cluster_tsv(path: Path) -> Mapping[str, str]:
        clusters: Dict[str, str] = {}
        if not path.exists():
            return clusters
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    query, target = parts[0], parts[1]
                    clusters[query] = target
        return clusters


__all__ = ["MMseqsEasyLinclustBackend"]

