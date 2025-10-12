"""Backend registries for clustering/MSA toolchains."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, TypeVar

from .base import (
    BackendDescriptor,
    SequenceClusteringBackend,
    StructureClusteringBackend,
    StructureMSABackend,
)

T = TypeVar("T")

_sequence_backends: Dict[str, SequenceClusteringBackend] = {}
_structure_backends: Dict[str, StructureClusteringBackend] = {}
_msa_backends: Dict[str, StructureMSABackend] = {}


def _ensure_unique(descriptor: BackendDescriptor, registry: Mapping[str, object]) -> None:
    if descriptor.id in registry:
        raise ValueError(f"Backend id '{descriptor.id}' already registered")


def register_sequence_backend(backend: SequenceClusteringBackend) -> None:
    _ensure_unique(backend.descriptor, _sequence_backends)
    _sequence_backends[backend.descriptor.id] = backend


def get_sequence_backend(backend_id: str) -> SequenceClusteringBackend:
    try:
        return _sequence_backends[backend_id]
    except KeyError as exc:
        raise KeyError(f"Sequence backend '{backend_id}' is not registered") from exc


def list_sequence_backends() -> Iterable[BackendDescriptor]:
    return (backend.descriptor for backend in _sequence_backends.values())


def register_structure_backend(backend: StructureClusteringBackend) -> None:
    _ensure_unique(backend.descriptor, _structure_backends)
    _structure_backends[backend.descriptor.id] = backend


def get_structure_backend(backend_id: str) -> StructureClusteringBackend:
    try:
        return _structure_backends[backend_id]
    except KeyError as exc:
        raise KeyError(f"Structure backend '{backend_id}' is not registered") from exc


def list_structure_backends() -> Iterable[BackendDescriptor]:
    return (backend.descriptor for backend in _structure_backends.values())


def register_msa_backend(backend: StructureMSABackend) -> None:
    _ensure_unique(backend.descriptor, _msa_backends)
    _msa_backends[backend.descriptor.id] = backend


def get_msa_backend(backend_id: str) -> StructureMSABackend:
    try:
        return _msa_backends[backend_id]
    except KeyError as exc:
        raise KeyError(f"MSA backend '{backend_id}' is not registered") from exc


def list_msa_backends() -> Iterable[BackendDescriptor]:
    return (backend.descriptor for backend in _msa_backends.values())


__all__ = [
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
