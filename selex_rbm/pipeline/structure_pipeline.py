"""Orchestrator helpers for structure clustering backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .backends.adapters import ClusterManifest
from .backends.base import (
    ExecutionContext,
    SequenceClusteringResult,
    StructureClusteringBackend,
    StructureClusteringInput,
    StructureClusteringResult,
)
from .backends.registry import get_structure_backend


@dataclass
class StructureClusteringPipeline:
    backend_id: str

    def run(
        self,
        *,
        sequence_manifest: ClusterManifest,
        context: ExecutionContext,
        structure_cache: Optional[Path] = None,
    ) -> StructureClusteringResult:
        backend = get_structure_backend(self.backend_id)
        inputs = StructureClusteringInput(
            sequence_clusters=SequenceClusteringResult(
                clusters=sequence_manifest.clusters,
                metrics={"backend": sequence_manifest.backend},
            ),
            structure_cache=structure_cache,
        )
        return backend.run(inputs, context)


__all__ = ["StructureClusteringPipeline"]

