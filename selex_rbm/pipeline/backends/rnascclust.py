"""RNAscClust structure clustering backend (skeleton)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .base import (
    BackendDescriptor,
    ExecutionContext,
    SequenceClusteringResult,
    StructureClusteringBackend,
    StructureClusteringInput,
    StructureClusteringResult,
)


@dataclass
class RNAscClustBackend(StructureClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="rnascclust",
        display_name="RNAscClust",
        required_binaries=("rnascclust",),
        notes="Runs RNAscClust (LocARNA pipeline) to derive structure-aware clusters.",
    )

    command: Iterable[str] = ("rnascclust", "run")

    def run(
        self,
        inputs: StructureClusteringInput,
        context: ExecutionContext,
    ) -> StructureClusteringResult:
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "rnascclust"
        output_dir.mkdir(parents=True, exist_ok=True)

        self._run_rnascclust(
            sequence_clusters=inputs.sequence_clusters,
            output_dir=output_dir,
            context=context,
        )
        clusters = self._parse_result(output_dir / "clusters.tsv")
        return StructureClusteringResult(clusters=clusters)

    def _run_rnascclust(
        self,
        *,
        sequence_clusters: SequenceClusteringResult,
        output_dir: Path,
        context: ExecutionContext,
    ) -> None:
        subprocess.run(list(self.command), check=True)

    @staticmethod
    def _parse_result(path: Path) -> Mapping[str, Iterable[str]]:
        clusters = {}
        if not path.exists():
            return clusters
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                seq_id, cluster_id = line.strip().split("\t")
                clusters.setdefault(cluster_id, []).append(seq_id)
        return clusters


__all__ = ["RNAscClustBackend"]

