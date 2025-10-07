"""Orchestrator helpers for structure clustering backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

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
        sequences: Optional[Mapping[str, str]] = None,
        fasta_path: Optional[Path] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> StructureClusteringResult:
        backend = get_structure_backend(self.backend_id)
        input_metrics = {"backend": sequence_manifest.backend}
        inputs = StructureClusteringInput(
            sequence_clusters=SequenceClusteringResult(
                clusters=sequence_manifest.clusters,
                metrics=input_metrics,
            ),
            structure_cache=structure_cache,
            sequences=sequences,
            fasta_path=fasta_path,
            extra_metadata=extra_metadata,
        )
        return backend.run(inputs, context)


__all__ = ["StructureClusteringPipeline"]

