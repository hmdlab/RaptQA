from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from selex_rbm.pipeline import ExecutionContext, SequenceClusteringResult, get_structure_backend
from selex_rbm.pipeline.backends.graphclust import GraphClust2Backend
from selex_rbm.pipeline.backends.base import StructureClusteringInput


def test_graphclust_backend_runs_with_sequences(tmp_path: Path) -> None:
    backend = get_structure_backend("graphclust2")
    assert isinstance(backend, GraphClust2Backend)

    context = ExecutionContext(work_dir=tmp_path)
    clusters = SequenceClusteringResult(clusters={"SEQ1": "C0", "SEQ2": "C0"})
    inputs = StructureClusteringInput(
        sequence_clusters=clusters,
        sequences={"SEQ1": "AAAA", "SEQ2": "GGGG"},
    )

    def fake_run(cmd, check, env):  # type: ignore[no-untyped-def]
        assert "--input" in cmd
        assert "--output" in cmd
        output_dir = Path(cmd[cmd.index("--output") + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / backend.clusters_filename).write_text(
            "SEQ1	cluster-1\nSEQ2	cluster-1\n", encoding="utf-8"
        )

    with mock.patch("subprocess.run", side_effect=fake_run) as run_mock:
        result = backend.run(inputs, context)

    run_mock.assert_called_once()
    assert result.clusters == {"cluster-1": ["SEQ1", "SEQ2"]}
    assert result.metrics and result.metrics["sequence_count"] == 2
    assert result.metrics["max_cluster_size"] == backend.max_cluster_size
    assert result.metrics["split_clusters"] == 0

    fasta_path = tmp_path / backend.descriptor.id / backend.input_filename
    manifest_path = tmp_path / backend.descriptor.id / backend.manifest_filename
    assert fasta_path.exists()
    assert manifest_path.exists()
    assert "SEQ1" in fasta_path.read_text(encoding="utf-8")
    assert "SEQ1	C0" in manifest_path.read_text(encoding="utf-8")


def test_graphclust_backend_missing_sequences(tmp_path: Path) -> None:
    backend = get_structure_backend("graphclust2")
    context = ExecutionContext(work_dir=tmp_path)
    clusters = SequenceClusteringResult(clusters={"SEQ1": "C0"})
    inputs = StructureClusteringInput(sequence_clusters=clusters)

    with pytest.raises(ValueError):
        backend.run(inputs, context)
