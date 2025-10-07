from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from selex_rbm.pipeline import (
    ExecutionContext,
    SequenceClusteringInput,
    get_sequence_backend,
    register_sequence_backend,
)
from selex_rbm.pipeline.backends.mmseqs import MMseqsEasyLinclustBackend


@pytest.fixture(scope="function")
def backend():
    try:
        return get_sequence_backend("mmseqs")
    except KeyError:
        backend = MMseqsEasyLinclustBackend()
        register_sequence_backend(backend)
        return backend


def test_mmseqs_backend_runs_and_parses(tmp_path: Path, backend: MMseqsEasyLinclustBackend) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n>SEQ2\nAAAA\n", encoding="utf-8")

    cluster_tsv = tmp_path / "clusters" / "cluster.tsv"

    def fake_run(cmd, check):  # type: ignore[no-untyped-def]
        cluster_tsv.parent.mkdir(parents=True, exist_ok=True)
        cluster_tsv.write_text("SEQ1\tSEQ1\nSEQ2\tSEQ1\n", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        result = backend.run(SequenceClusteringInput(fasta_path=fasta), context)

    assert result.clusters == {"SEQ1": "SEQ1", "SEQ2": "SEQ1"}
    assert result.metrics["backend"] == "mmseqs"


def test_mmseqs_backend_registered(backend: MMseqsEasyLinclustBackend) -> None:
    retrieved = get_sequence_backend("mmseqs")
    assert retrieved is backend
