"""Utilities to normalize sequence clustering backend outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

from .base import SequenceClusteringResult


@dataclass
class ClusterManifest:
    clusters: Dict[str, str]
    backend: str


def to_manifest(result: SequenceClusteringResult) -> ClusterManifest:
    clusters = dict(result.clusters)
    backend = str(result.metrics.get("backend", "unknown")) if result.metrics else "unknown"
    return ClusterManifest(clusters=clusters, backend=backend)


__all__ = ["ClusterManifest", "to_manifest"]

