"""Complet+ sequence clustering backend implementation."""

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
class CompletPlusBackend(SequenceClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="complet_plus",
        display_name="Complet+",
        required_binaries=("complet",),
        notes="Runs the Complet+ clustering tool (Java CLI).",
    )

    binary: str = "complet"
    extra_args: Sequence[str] = ()

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "complet"
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = context.tmp_dir or work_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        output_tsv = output_dir / "clusters.tsv"
        self._run_complet(
            fasta=inputs.fasta_path,
            output=output_tsv,
            tmp=tmp_dir,
            threads=context.threads,
        )
        clusters = self._parse_cluster_tsv(output_tsv)
        metrics = {
            "backend": self.descriptor.id,
        }
        return SequenceClusteringResult(clusters=clusters, metrics=metrics)

    def _run_complet(
        self,
        *,
        fasta: Path,
        output: Path,
        tmp: Path,
        threads: int,
    ) -> None:
        cmd = [
            self.binary,
            "--input",
            str(fasta),
            "--output",
            str(output),
            "--tmp",
            str(tmp),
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


__all__ = ["CompletPlusBackend"]

