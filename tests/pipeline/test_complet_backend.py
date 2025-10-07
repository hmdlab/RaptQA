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
from selex_rbm.pipeline.backends.complet import CompletPlusBackend


@pytest.fixture(scope="function")
def backend():
    try:
        return get_sequence_backend("complet_plus")
    except KeyError:
        backend = CompletPlusBackend()
        register_sequence_backend(backend)
        return backend


def test_complet_backend_runs_and_parses(tmp_path: Path, backend: CompletPlusBackend) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n>SEQ2\nAAAU\n", encoding="utf-8")

    output_tsv = tmp_path / "complet" / "clusters.tsv"

    def fake_run(cmd, check):  # type: ignore[no-untyped-def]
        output_tsv.parent.mkdir(parents=True, exist_ok=True)
        output_tsv.write_text("SEQ1\tC1\nSEQ2\tC1\n", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        result = backend.run(SequenceClusteringInput(fasta_path=fasta), context)

    assert result.clusters == {"SEQ1": "C1", "SEQ2": "C1"}
    assert result.metrics["backend"] == "complet_plus"


def test_complet_backend_registered(backend: CompletPlusBackend) -> None:
    retrieved = get_sequence_backend("complet_plus")
    assert retrieved is backend
