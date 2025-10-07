from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from selex_rbm.pipeline import ExecutionContext, StructureClusteringResult, get_msa_backend
from selex_rbm.pipeline.backends.base import StructureMSAInput
from selex_rbm.pipeline.backends.linearturbo import LinearTurboFoldBackend
from selex_rbm.pipeline.msa_pipeline import StructureMSAPipeline


def test_linear_turbo_backend_generates_alignment(tmp_path: Path) -> None:
    backend = get_msa_backend("linearturbo")
    assert isinstance(backend, LinearTurboFoldBackend)

    commands: list[list[str]] = []

    def fake_run(cmd, check, stdout, env):  # type: ignore[no-untyped-def]
        commands.append(list(cmd))
        stdout.write(">SEQ1\nAAAA\n")

    clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1"]})
    sequences = {"SEQ1": "AAAA"}
    context = ExecutionContext(work_dir=tmp_path / "ltb", threads=2)
    pipeline = StructureMSAPipeline(backend_id="linearturbo")

    with mock.patch("subprocess.run", side_effect=fake_run):
        result = pipeline.run(clustering_result=clustering, context=context, sequences=sequences)

    assert result.alignments.keys() == {"cluster-0"}
    alignment_path = result.alignments["cluster-0"]
    assert alignment_path.exists()
    assert alignment_path.read_text(encoding="utf-8").startswith(">SEQ1")

    fasta_path = alignment_path.parent / "cluster-0.fa"
    assert fasta_path.exists()
    assert ">SEQ1" in fasta_path.read_text(encoding="utf-8")

    assert result.metrics is not None
    assert result.metrics["backend"] == "linearturbo"
    assert result.metrics["aligned_clusters"] == 1

    assert commands
    command = commands[0]
    assert command[0] == "linear_turbo"
    assert "--threads" in command and "2" in command
    assert command[-1] == str(fasta_path)


def test_linear_turbo_backend_respects_overrides(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def fake_run(cmd, check, stdout, env):  # type: ignore[no-untyped-def]
        commands.append(list(cmd))
        stdout.write(">SEQ1\nAAAA\n")

    clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1"]})
    sequences = {"SEQ1": "AAAA"}

    context = ExecutionContext(
        work_dir=tmp_path / "ltb",
        metadata={
            "linearturbo_command": ["/opt/LinearSankoff"],
            "linearturbo_args": ["--beam", "100"],
            "linearturbo_mode": "LinearSankoff",
        },
    )
    pipeline = StructureMSAPipeline(backend_id="linearturbo")

    with mock.patch("subprocess.run", side_effect=fake_run):
        result = pipeline.run(clustering_result=clustering, context=context, sequences=sequences)

    assert result.metrics is not None
    assert result.metrics.get("mode") == "LinearSankoff"

    assert commands
    command = commands[0]
    assert command[0] == "/opt/LinearSankoff"
    assert "--beam" in command and "100" in command


def test_linear_turbo_backend_missing_sequences(tmp_path: Path) -> None:
    backend = get_msa_backend("linearturbo")
    assert isinstance(backend, LinearTurboFoldBackend)

    clustering = StructureClusteringResult(clusters={"cluster-0": ["SEQ1", "SEQ2"]})
    sequences = {"SEQ1": "AAAA"}
    context = ExecutionContext(work_dir=tmp_path / "ltb")

    with pytest.raises(ValueError):
        backend.run(
            StructureMSAInput(structure_clusters=clustering, sequences=sequences),
            context,
        )
