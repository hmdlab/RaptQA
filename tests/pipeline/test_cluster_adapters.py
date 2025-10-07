from __future__ import annotations

from selex_rbm.pipeline.backends.adapters import ClusterManifest, to_manifest
from selex_rbm.pipeline import SequenceClusteringResult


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
