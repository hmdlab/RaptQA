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
from selex_rbm.pipeline.backends.fastaaptamer import FASTAptamerBackend


@pytest.fixture(scope="function")
def backend():
    try:
        return get_sequence_backend("fastaaptamer")
    except KeyError:
        backend = FASTAptamerBackend()
        register_sequence_backend(backend)
        return backend


def test_fastaaptamer_backend_runs_and_parses(tmp_path: Path, backend: FASTAptamerBackend) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n>SEQ2\nAAAU\n", encoding="utf-8")

    output_tsv = tmp_path / "fastaaptamer" / "clusters.tsv"

    def fake_run(cmd, check):  # type: ignore[no-untyped-def]
        output_tsv.parent.mkdir(parents=True, exist_ok=True)
        output_tsv.write_text("SEQ1\tclusterA\nSEQ2\tclusterA\n", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        result = backend.run(SequenceClusteringInput(fasta_path=fasta), context)

    assert result.clusters == {"SEQ1": "clusterA", "SEQ2": "clusterA"}
    assert result.metrics["backend"] == "fastaaptamer"


def test_fastaaptamer_backend_registered(backend: FASTAptamerBackend) -> None:
    retrieved = get_sequence_backend("fastaaptamer")
    assert retrieved is backend
