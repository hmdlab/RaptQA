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
from selex_rbm.pipeline.backends.mafft_tree import MafftTreeBackend


@pytest.fixture(scope="function")
def backend():
    try:
        return get_sequence_backend("mafft_tree")
    except KeyError:
        backend = MafftTreeBackend()
        register_sequence_backend(backend)
        return backend


def test_mafft_tree_backend_runs_and_parses(tmp_path: Path, backend: MafftTreeBackend) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n>SEQ2\nAAAU\n", encoding="utf-8")

    alignment = tmp_path / "aligned.fa"
    tree_file = Path(f"{fasta}.tree")

    def fake_run(cmd, check, stdout):  # type: ignore[no-untyped-def]
        stdout.write(">SEQ1\nAAAA\n>SEQ2\nAAAU\n")
        tree_file.write_text("(SEQ1:0.1,SEQ2:0.1);", encoding="utf-8")

    with mock.patch("subprocess.run", side_effect=fake_run):
        context = ExecutionContext(work_dir=tmp_path)
        result = backend.run(SequenceClusteringInput(fasta_path=fasta), context)

    assert result.clusters == {"SEQ1": "SEQ1", "SEQ2": "SEQ2"}
    assert result.metrics["backend"] == "mafft_tree"


def test_mafft_tree_backend_registered(backend: MafftTreeBackend) -> None:
    retrieved = get_sequence_backend("mafft_tree")
    assert retrieved is backend
