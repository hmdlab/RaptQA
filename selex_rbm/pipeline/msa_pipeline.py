"""Orchestrator helpers for structure MSA backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from .backends.base import (
    ExecutionContext,
    StructureClusteringResult,
    StructureMSABackend,
    StructureMSAInput,
    StructureMSAResult,
)
from .backends.registry import get_msa_backend


@dataclass
class StructureMSAPipeline:
    backend_id: str

    def run(
        self,
        *,
        clustering_result: StructureClusteringResult,
        context: ExecutionContext,
        output_dir: Optional[Path] = None,
        sequences: Optional[Mapping[str, str]] = None,
    ) -> StructureMSAResult:
        backend = get_msa_backend(self.backend_id)
        context.work_dir.mkdir(parents=True, exist_ok=True)
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
        inputs = StructureMSAInput(structure_clusters=clustering_result, sequences=sequences)
        return backend.run(inputs, context)


__all__ = ["StructureMSAPipeline"]
