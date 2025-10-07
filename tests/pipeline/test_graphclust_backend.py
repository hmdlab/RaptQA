from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from selex_rbm.pipeline import ExecutionContext, SequenceClusteringResult, get_structure_backend
from selex_rbm.pipeline.backends.graphclust import GraphClust2Backend
from selex_rbm.pipeline.structure_pipeline import StructureClusteringPipeline
from selex_rbm.pipeline.backends.base import StructureClusteringInput


def test_graphclust_backend_placeholder(tmp_path: Path) -> None:
    backend = get_structure_backend("graphclust2")
    assert isinstance(backend, GraphClust2Backend)

    result_path = tmp_path / "graphclust2" / "clusters.tsv"

    def fake_run(cmd, check):  # type: ignore[no-untyped-def]
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text("SEQ1\tC1\nSEQ2\tC1\n", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        pipeline = StructureClusteringPipeline(backend_id="graphclust2")
        context = ExecutionContext(work_dir=tmp_path)
        manifest = SequenceClusteringResult(clusters={"SEQ1": "C1", "SEQ2": "C1"})
        result = backend.run(StructureClusteringInput(sequence_clusters=manifest), context)
        assert result.clusters == {"C1": ["SEQ1", "SEQ2"]}
