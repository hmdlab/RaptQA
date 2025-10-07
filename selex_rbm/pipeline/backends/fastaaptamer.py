"""FASTAptamerR sequence clustering backend implementation."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence

from .base import (
    BackendDescriptor,
    ExecutionContext,
    SequenceClusteringBackend,
    SequenceClusteringInput,
    SequenceClusteringResult,
)


@dataclass
class FASTAptamerBackend(SequenceClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="fastaaptamer",
        display_name="FASTAptamerR",
        required_binaries=("FASTAptamer_cluster.R",),
        notes="Runs FASTAptamerR scripts to cluster sequences.",
    )

    script: str = "FASTAptamer_cluster.R"
    extra_args: Sequence[str] = ()

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "fastaaptamer"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_tsv = output_dir / "clusters.tsv"

        self._run_fastaaptamer(
            fasta=inputs.fasta_path,
            output=output_tsv,
            threads=context.threads,
        )
        clusters = self._parse_cluster_tsv(output_tsv)
        metrics = {
            "backend": self.descriptor.id,
        }
        return SequenceClusteringResult(clusters=clusters, metrics=metrics)

    def _run_fastaaptamer(
        self,
        *,
        fasta: Path,
        output: Path,
        threads: int,
    ) -> None:
        cmd = [
            self.script,
            "--input",
            str(fasta),
            "--output",
            str(output),
            "--threads",
            str(threads),
        ]
        cmd.extend(self.extra_args)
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
                    seq, cluster = parts[0], parts[1]
                    clusters[seq] = cluster
        return clusters


__all__ = ["FASTAptamerBackend"]

