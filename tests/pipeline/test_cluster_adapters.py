from __future__ import annotations

from selex_rbm.pipeline.backends.adapters import (
    ClusterManifest,
    StructureClusterManifest,
    to_manifest,
    to_structure_manifest,
)
from selex_rbm.pipeline import SequenceClusteringResult, StructureClusteringResult


def test_to_manifest_with_metrics() -> None:
    result = SequenceClusteringResult(
        clusters={"SEQ1": "C1"},
        metrics={"backend": "mmseqs"},
    )
    manifest = to_manifest(result)
    assert isinstance(manifest, ClusterManifest)
    assert manifest.clusters == {"SEQ1": "C1"}
    assert manifest.backend == "mmseqs"


def test_to_manifest_without_metrics() -> None:
    result = SequenceClusteringResult(clusters={"SEQ1": "C1"})
    manifest = to_manifest(result)
    assert manifest.backend == "unknown"


def test_to_structure_manifest_with_metrics() -> None:
    result = StructureClusteringResult(
        clusters={"cluster-0": ["SEQ1", "SEQ2"]},
        metrics={"backend": "graphclust2"},
    )
    manifest = to_structure_manifest(result)
    assert isinstance(manifest, StructureClusterManifest)
    assert manifest.clusters == {"cluster-0": ["SEQ1", "SEQ2"]}
    assert manifest.backend == "graphclust2"


def test_to_structure_manifest_without_metrics() -> None:
    result = StructureClusteringResult(clusters={"cluster-0": ["SEQ1"]})
    manifest = to_structure_manifest(result)
    assert manifest.backend == "unknown"
