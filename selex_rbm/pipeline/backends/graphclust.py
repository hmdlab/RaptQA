"""GraphClust2 structure clustering backend (skeleton)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping

from .base import (
    BackendDescriptor,
    ExecutionContext,
    SequenceClusteringResult,
    StructureClusteringBackend,
    StructureClusteringInput,
    StructureClusteringResult,
)


@dataclass
class GraphClust2Backend(StructureClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="graphclust2",
        display_name="GraphClust2",
        required_binaries=("graphclust2",),
        notes="Runs GraphClust2 workflow (requires container environment).",
    )

    command: Iterable[str] = ("graphclust2", "run")

    def run(
        self,
        inputs: StructureClusteringInput,
        context: ExecutionContext,
    ) -> StructureClusteringResult:
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "graphclust2"
        output_dir.mkdir(parents=True, exist_ok=True)

        self._run_graphclust(
            sequence_clusters=inputs.sequence_clusters,
            output_dir=output_dir,
            context=context,
        )
        clusters = self._parse_result(output_dir / "clusters.tsv")
        return StructureClusteringResult(clusters=clusters)

    def _run_graphclust(
        self,
        *,
        sequence_clusters: SequenceClusteringResult,
        output_dir: Path,
        context: ExecutionContext,
    ) -> None:
        csv_path = output_dir / "clusters.tsv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8") as handle:
            for seq_id, cluster_id in sequence_clusters.clusters.items():
                handle.write(f"{seq_id}\t{cluster_id}\n")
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


__all__ = ["GraphClust2Backend"]
