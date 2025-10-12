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
from .backends.mmseqs import MMseqsEasyLinclustBackend
from .backends.complet import CompletPlusBackend
from .backends.fastaaptamer import FASTAptamerBackend
from .backends.mafft_tree import MafftTreeBackend
from .backends.readcount_filter import ReadCountFilterBackend
from .backends.graphclust import GraphClust2Backend
from .backends.rnascclust import RNAscClustBackend
from .backends.locarna import LocarnaBackend
from .backends.mafft_xinsi import MafftXinsiBackend
from .backends.linearturbo import LinearTurboFoldBackend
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
from .feature_records import MSAConversionError, structure_msa_to_feature_records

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
    "structure_msa_to_feature_records",
    "MSAConversionError",
]


def _register_default_backends() -> None:
    sequence_backends = (
        ReadCountFilterBackend(),
        MMseqsEasyLinclustBackend(),
        CompletPlusBackend(),
        FASTAptamerBackend(),
        MafftTreeBackend(),
    )
    structure_backends = (
        GraphClust2Backend(),
        RNAscClustBackend(),
    )
    msa_backends = (
        LocarnaBackend(),
        MafftXinsiBackend(),
        LinearTurboFoldBackend(),
    )

    for backend in sequence_backends:
        try:
            register_sequence_backend(backend)
        except ValueError:
            pass

    for backend in structure_backends:
        try:
            register_structure_backend(backend)
        except ValueError:
            pass

    for backend in msa_backends:
        try:
            register_msa_backend(backend)
        except ValueError:
            pass


_register_default_backends()
