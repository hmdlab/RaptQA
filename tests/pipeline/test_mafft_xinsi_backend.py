from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from selex_rbm.pipeline import ExecutionContext, StructureClusteringResult, get_msa_backend
from selex_rbm.pipeline.backends.base import StructureMSAInput
from selex_rbm.pipeline.backends.mafft_xinsi import MafftXinsiBackend
from selex_rbm.pipeline.msa_pipeline import StructureMSAPipeline


def test_mafft_xinsi_backend_generates_alignment(tmp_path: Path) -> None:
    backend = get_msa_backend("mafft_xinsi")
    assert isinstance(backend, MafftXinsiBackend)

    commands: list[list[str]] = []

    def fake_run(cmd, check, stdout, env):  # type: ignore[no-untyped-def]
        commands.append(list(cmd))
        stdout.write(">SEQ1\nAAAA\n>SEQ2\nAAAU\n")

    clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1", "SEQ2"]})
    sequences = {"SEQ1": "AAAA", "SEQ2": "AAAU"}

    context = ExecutionContext(work_dir=tmp_path / "msa", threads=4)
    pipeline = StructureMSAPipeline(backend_id="mafft_xinsi")

    with mock.patch("subprocess.run", side_effect=fake_run):
        result = pipeline.run(clustering_result=clustering, context=context, sequences=sequences)

    assert result.alignments.keys() == {"cluster-0"}
    alignment_path = result.alignments["cluster-0"]
    assert alignment_path.exists()
    assert alignment_path.read_text(encoding="utf-8").startswith(">SEQ1")

    fasta_path = alignment_path.parent / "cluster-0.fa"
    assert fasta_path.exists()
    fasta_text = fasta_path.read_text(encoding="utf-8")
    assert ">SEQ1" in fasta_text and ">SEQ2" in fasta_text

    assert result.metrics is not None
    assert result.metrics["backend"] == "mafft_xinsi"
    assert result.metrics["aligned_clusters"] == 1

    assert commands, "MAFFT command was not invoked"
    command = commands[0]
    assert command[0] == "mafft"
    assert "--xinsi" in command
    assert "--thread" in command and str(context.threads) in command
    assert command[-1] == str(fasta_path)


def test_mafft_xinsi_backend_accepts_extra_args(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def fake_run(cmd, check, stdout, env):  # type: ignore[no-untyped-def]
        commands.append(list(cmd))
        stdout.write(">SEQ1\nAAAA\n")

    clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1"]})
    sequences = {"SEQ1": "AAAA"}

    context = ExecutionContext(
        work_dir=tmp_path / "msa",
        threads=1,
        metadata={"mafft_xinsi_args": ["--op", "1.2"], "mafft_xinsi_command": ["/opt/mafft"]},
    )
    pipeline = StructureMSAPipeline(backend_id="mafft_xinsi")

    with mock.patch("subprocess.run", side_effect=fake_run):
        pipeline.run(clustering_result=clustering, context=context, sequences=sequences)

    assert commands
    command = commands[0]
    assert command[0] == "/opt/mafft"
    assert "--op" in command and "1.2" in command


def test_mafft_xinsi_backend_missing_sequence(tmp_path: Path) -> None:
    backend = get_msa_backend("mafft_xinsi")
    assert isinstance(backend, MafftXinsiBackend)

    clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1", "SEQ2"]})
    sequences = {"SEQ1": "AAAA"}

    context = ExecutionContext(work_dir=tmp_path / "msa")

    with pytest.raises(ValueError):
        backend.run(
            StructureMSAInput(
                structure_clusters=clustering,
                sequences=sequences,
            ),
            context,
        )
