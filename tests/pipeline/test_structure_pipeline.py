from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from selex_rbm.pipeline import (
    ExecutionContext,
    StructureClusteringResult,
    register_structure_backend,
    list_structure_backends,
)
from selex_rbm.pipeline.backends.adapters import ClusterManifest
from selex_rbm.pipeline.structure_pipeline import StructureClusteringPipeline
from selex_rbm.pipeline.backends.base import (
    BackendDescriptor,
    StructureClusteringBackend,
    StructureClusteringInput,
)


@dataclass
class DummyStructureBackend(StructureClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="dummy-structure", display_name="Dummy Structure"
    )

    def run(self, inputs: StructureClusteringInput, context: ExecutionContext) -> StructureClusteringResult:  # type: ignore[override]
        clusters = {"cluster-0": list(inputs.sequence_clusters.clusters.keys())}
        return StructureClusteringResult(clusters=clusters)


@pytest.fixture(scope="function")
def backend():
    try:
        return next(desc for desc in list_structure_backends() if desc.id == "dummy-structure")
    except StopIteration:
        register_structure_backend(DummyStructureBackend())
        return next(desc for desc in list_structure_backends() if desc.id == "dummy-structure")


def test_structure_pipeline_invokes_backend(tmp_path: Path, backend) -> None:  # type: ignore[no-untyped-def]
    manifest = ClusterManifest(clusters={"SEQ1": "C1"}, backend="mmseqs")
    pipeline = StructureClusteringPipeline(backend_id="dummy-structure")
    context = ExecutionContext(work_dir=tmp_path)
    result = pipeline.run(sequence_manifest=manifest, context=context)
    assert result.clusters == {"cluster-0": ["SEQ1"]}
