from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from selex_rbm.pipeline import ExecutionContext, SequenceClusteringResult, get_structure_backend
from selex_rbm.pipeline.backends.base import StructureClusteringInput
from selex_rbm.pipeline.backends.rnascclust import RNAscClustBackend


def test_rnascclust_backend_runs_with_sequences(tmp_path: Path) -> None:
    backend = get_structure_backend("rnascclust")
    assert isinstance(backend, RNAscClustBackend)

    context = ExecutionContext(work_dir=tmp_path)
    clusters = SequenceClusteringResult(clusters={"SEQ1": "C0", "SEQ2": "C1"})
    inputs = StructureClusteringInput(
        sequence_clusters=clusters,
        sequences={"SEQ1": "AAAA", "SEQ2": "CCCC"},
    )

    def fake_run(cmd, check, env):  # type: ignore[no-untyped-def]
        output_dir = Path(cmd[cmd.index("--output") + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / backend.clusters_filename).write_text(
            "SEQ1	cluster-1\nSEQ2	cluster-2\n", encoding="utf-8"
        )

    with mock.patch("subprocess.run", side_effect=fake_run):
        result = backend.run(inputs, context)

    assert result.clusters == {"cluster-1": ["SEQ1"], "cluster-2": ["SEQ2"]}
    assert result.metrics and result.metrics["sequence_count"] == 2
    assert result.metrics["max_cluster_size"] == backend.max_cluster_size
    assert result.metrics["split_clusters"] == 0


def test_rnascclust_backend_missing_sequences(tmp_path: Path) -> None:
    backend = get_structure_backend("rnascclust")
    context = ExecutionContext(work_dir=tmp_path)
    clusters = SequenceClusteringResult(clusters={"SEQ1": "C0"})
    inputs = StructureClusteringInput(sequence_clusters=clusters)

    with pytest.raises(ValueError):
        backend.run(inputs, context)
