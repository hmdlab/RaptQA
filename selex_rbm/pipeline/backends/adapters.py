"""Utilities to normalize sequence clustering backend outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping

from .base import SequenceClusteringResult, StructureClusteringResult


@dataclass
class ClusterManifest:
    clusters: Dict[str, str]
    backend: str


def to_manifest(result: SequenceClusteringResult) -> ClusterManifest:
    clusters = dict(result.clusters)
    backend = str(result.metrics.get("backend", "unknown")) if result.metrics else "unknown"
    return ClusterManifest(clusters=clusters, backend=backend)


__all__ = ["ClusterManifest", "to_manifest"]


@dataclass
class StructureClusterManifest:
    clusters: Mapping[str, Iterable[str]]
    backend: str


def to_structure_manifest(result: StructureClusteringResult) -> StructureClusterManifest:
    clusters = {cluster_id: list(members) for cluster_id, members in result.clusters.items()}
    backend = str(result.metrics.get("backend", "unknown")) if result.metrics else "unknown"
    return StructureClusterManifest(clusters=clusters, backend=backend)


__all__.extend(["StructureClusterManifest", "to_structure_manifest"])
