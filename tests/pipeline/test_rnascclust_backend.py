from __future__ import annotations

from pathlib import Path
from unittest import mock

from selex_rbm.pipeline import ExecutionContext, SequenceClusteringResult, get_structure_backend
from selex_rbm.pipeline.backends.rnascclust import RNAscClustBackend
from selex_rbm.pipeline.backends.base import StructureClusteringInput


def test_rnascclust_backend_placeholder(tmp_path: Path) -> None:
    backend = get_structure_backend("rnascclust")
    assert isinstance(backend, RNAscClustBackend)

    result_path = tmp_path / "rnascclust" / "clusters.tsv"

    def fake_run(cmd, check):  # type: ignore[no-untyped-def]
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text("SEQ1\tcluster1\nSEQ2\tcluster2\n", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        result = backend.run(
            StructureClusteringInput(
                sequence_clusters=SequenceClusteringResult(clusters={"SEQ1": "C1", "SEQ2": "C1"})
            ),
            context,
        )

    assert result.clusters == {"cluster1": ["SEQ1"], "cluster2": ["SEQ2"]}
