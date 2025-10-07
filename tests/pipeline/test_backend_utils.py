from __future__ import annotations

from pathlib import Path

import pytest

from selex_rbm.pipeline.backends.base import StructureClusteringInput, SequenceClusteringResult
from selex_rbm.pipeline.backends.utils import resolve_sequences, write_cluster_manifest, write_fasta


def test_resolve_sequences_prefers_inline_mapping(tmp_path: Path) -> None:
    clusters = SequenceClusteringResult(clusters={"SEQ1": "C0"})
    inputs = StructureClusteringInput(sequence_clusters=clusters, sequences={"SEQ1": "AAAA"})
    assert resolve_sequences(inputs) == {"SEQ1": "AAAA"}


def test_resolve_sequences_reads_fasta(tmp_path: Path) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n", encoding="utf-8")
    clusters = SequenceClusteringResult(clusters={"SEQ1": "C0"})
    inputs = StructureClusteringInput(sequence_clusters=clusters, fasta_path=fasta)
    assert resolve_sequences(inputs) == {"SEQ1": "AAAA"}


def test_resolve_sequences_missing_entry(tmp_path: Path) -> None:
    fasta = tmp_path / "input.fa"
    fasta.write_text(">SEQ1\nAAAA\n", encoding="utf-8")
    clusters = SequenceClusteringResult(clusters={"SEQ2": "C0"})
    inputs = StructureClusteringInput(sequence_clusters=clusters, fasta_path=fasta)
    with pytest.raises(ValueError):
        resolve_sequences(inputs)


def test_write_helpers(tmp_path: Path) -> None:
    fasta_path = tmp_path / "out.fa"
    manifest_path = tmp_path / "manifest.tsv"
    clusters = SequenceClusteringResult(clusters={"SEQ1": "C0"})

    write_fasta(fasta_path, {"SEQ1": "AAAA"})
    write_cluster_manifest(manifest_path, clusters)

    assert fasta_path.read_text(encoding="utf-8").strip() == ">SEQ1\nAAAA"
    assert manifest_path.read_text(encoding="utf-8").strip() == "SEQ1\tC0"
