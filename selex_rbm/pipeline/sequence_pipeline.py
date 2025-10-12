"""Orchestrator helpers for sequence clustering backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from .backends.adapters import ClusterManifest, to_manifest
from .backends.base import ExecutionContext, SequenceClusteringBackend, SequenceClusteringInput, SequenceClusteringResult
from .backends.registry import get_sequence_backend


@dataclass
class SequenceClusteringPipeline:
    backend_id: str

    def run(
        self,
        *,
        fasta_path: Path,
        context: ExecutionContext,
        max_clusters: Optional[int] = None,
        sequence_context: Optional[Mapping[str, object]] = None,
    ) -> ClusterManifest:
        backend = get_sequence_backend(self.backend_id)
        inputs = SequenceClusteringInput(
            fasta_path=fasta_path,
            sequence_context=sequence_context,
            max_clusters=max_clusters,
        )
        result = backend.run(inputs, context)
        return to_manifest(result)


__all__ = ["SequenceClusteringPipeline"]
