"""Abstract interfaces and data models for clustering/MSA backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Protocol, Tuple


@dataclass(frozen=True)
class BackendDescriptor:
    """Lightweight metadata describing a backend implementation."""

    id: str
    display_name: str
    required_binaries: Tuple[str, ...] = ()
    requires_docker: bool = False
    notes: str = ""


@dataclass
class ExecutionContext:
    """Common execution context passed to backends."""

    work_dir: Path
    tmp_dir: Optional[Path] = None
    threads: int = 1
    env: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SequenceClusteringInput:
    fasta_path: Path
    sequence_context: Optional[Mapping[str, Any]] = None
    max_clusters: Optional[int] = None


@dataclass
class SequenceClusteringResult:
    clusters: Mapping[str, str]
    representatives: Optional[Mapping[str, str]] = None
    metrics: Optional[Mapping[str, Any]] = None


class SequenceClusteringBackend(Protocol):
    descriptor: BackendDescriptor

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        ...


@dataclass
class StructureClusteringInput:
    sequence_clusters: SequenceClusteringResult
    structure_cache: Optional[Path] = None
    sequences: Optional[Mapping[str, str]] = None
    fasta_path: Optional[Path] = None
    extra_metadata: Optional[Mapping[str, Any]] = None


@dataclass
class StructureClusteringResult:
    clusters: Mapping[str, Iterable[str]]
    consensus_structures: Optional[Mapping[str, str]] = None
    metrics: Optional[Mapping[str, Any]] = None


class StructureClusteringBackend(Protocol):
    descriptor: BackendDescriptor

    def run(
        self,
        inputs: StructureClusteringInput,
        context: ExecutionContext,
    ) -> StructureClusteringResult:
        ...


@dataclass
class StructureMSAInput:
    structure_clusters: StructureClusteringResult
    sequence_context: Optional[Mapping[str, Any]] = None
    sequences: Optional[Mapping[str, str]] = None


@dataclass
class StructureMSAResult:
    alignments: Mapping[str, Path]
    consensus: Optional[Mapping[str, str]] = None
    metrics: Optional[Mapping[str, Any]] = None


class StructureMSABackend(Protocol):
    descriptor: BackendDescriptor

    def run(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> StructureMSAResult:
        ...
