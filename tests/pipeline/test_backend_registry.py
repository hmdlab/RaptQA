from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import pytest

from selex_rbm.pipeline import (
    BackendDescriptor,
    ExecutionContext,
    SequenceClusteringBackend,
    SequenceClusteringInput,
    SequenceClusteringResult,
    StructureClusteringBackend,
    StructureClusteringInput,
    StructureClusteringResult,
    StructureMSABackend,
    StructureMSAInput,
    StructureMSAResult,
    get_msa_backend,
    get_sequence_backend,
    get_structure_backend,
    list_msa_backends,
    list_sequence_backends,
    list_structure_backends,
    register_msa_backend,
    register_sequence_backend,
    register_structure_backend,
)


def _make_context(tmp_path: Path) -> ExecutionContext:
    return ExecutionContext(work_dir=tmp_path, tmp_dir=tmp_path / "tmp", threads=2)


@dataclass
class DummySequenceBackend:
    descriptor: BackendDescriptor = BackendDescriptor(id="dummy-seq", display_name="Dummy Sequence")

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        return SequenceClusteringResult(clusters={"SEQ1": "cluster-0"})


@dataclass
class DummyStructureBackend:
    descriptor: BackendDescriptor = BackendDescriptor(
        id="dummy-struct", display_name="Dummy Structure"
    )

    def run(
        self,
        inputs: StructureClusteringInput,
        context: ExecutionContext,
    ) -> StructureClusteringResult:
        return StructureClusteringResult(clusters={"cluster-0": ["SEQ1"]})


@dataclass
class DummyMSABackend:
    descriptor: BackendDescriptor = BackendDescriptor(id="dummy-msa", display_name="Dummy MSA")

    def run(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> StructureMSAResult:
        return StructureMSAResult(alignments={"cluster-0": context.work_dir / "aln.fa"})


def test_sequence_backend_registry(tmp_path: Path) -> None:
    backend = DummySequenceBackend()
    register_sequence_backend(backend)

    listed = list(list_sequence_backends())
    assert backend.descriptor in listed

    retrieved = get_sequence_backend("dummy-seq")
    result = retrieved.run(
        SequenceClusteringInput(fasta_path=tmp_path / "seqs.fa"), _make_context(tmp_path)
    )
    assert result.clusters == {"SEQ1": "cluster-0"}

    with pytest.raises(ValueError):
        register_sequence_backend(backend)

    with pytest.raises(KeyError):
        get_sequence_backend("missing")


def test_structure_backend_registry(tmp_path: Path) -> None:
    backend = DummyStructureBackend()
    register_structure_backend(backend)

    listed = list(list_structure_backends())
    assert backend.descriptor in listed

    retrieved = get_structure_backend("dummy-struct")
    result = retrieved.run(
        StructureClusteringInput(
            sequence_clusters=SequenceClusteringResult(clusters={"SEQ1": "cluster-0"})
        ),
        _make_context(tmp_path),
    )
    assert result.clusters == {"cluster-0": ["SEQ1"]}

    with pytest.raises(ValueError):
        register_structure_backend(backend)

    with pytest.raises(KeyError):
        get_structure_backend("missing")


def test_msa_backend_registry(tmp_path: Path) -> None:
    backend = DummyMSABackend()
    register_msa_backend(backend)

    listed = list(list_msa_backends())
    assert backend.descriptor in listed

    retrieved = get_msa_backend("dummy-msa")
    result = retrieved.run(
        StructureMSAInput(
            structure_clusters=StructureClusteringResult(clusters={"cluster-0": ["SEQ1"]})
        ),
        _make_context(tmp_path),
    )
    assert "cluster-0" in result.alignments

    with pytest.raises(ValueError):
        register_msa_backend(backend)

    with pytest.raises(KeyError):
        get_msa_backend("missing")
