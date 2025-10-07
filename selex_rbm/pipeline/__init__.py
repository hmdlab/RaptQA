"""Pipeline interfaces for modular clustering/MSA backends."""

from .backends.base import (
    BackendDescriptor,
    ExecutionContext,
    StructureClusteringBackend,
    StructureClusteringInput,
    StructureClusteringResult,
    StructureMSABackend,
    StructureMSAInput,
    StructureMSAResult,
    SequenceClusteringBackend,
    SequenceClusteringInput,
    SequenceClusteringResult,
)
from .backends.registry import (
    register_sequence_backend,
    get_sequence_backend,
    list_sequence_backends,
    register_structure_backend,
    get_structure_backend,
    list_structure_backends,
    register_msa_backend,
    get_msa_backend,
    list_msa_backends,
)

__all__ = [
    "BackendDescriptor",
    "ExecutionContext",
    "SequenceClusteringBackend",
    "SequenceClusteringInput",
    "SequenceClusteringResult",
    "StructureClusteringBackend",
    "StructureClusteringInput",
    "StructureClusteringResult",
    "StructureMSABackend",
    "StructureMSAInput",
    "StructureMSAResult",
    "register_sequence_backend",
    "get_sequence_backend",
    "list_sequence_backends",
    "register_structure_backend",
    "get_structure_backend",
    "list_structure_backends",
    "register_msa_backend",
    "get_msa_backend",
    "list_msa_backends",
]
