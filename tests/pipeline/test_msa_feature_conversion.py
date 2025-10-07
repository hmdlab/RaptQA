from __future__ import annotations

from pathlib import Path

import pytest
import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.pipeline.backends.base import StructureClusteringResult, StructureMSAResult
from selex_rbm.pipeline.feature_records import MSAConversionError, structure_msa_to_feature_records


def _write_fasta(path: Path, entries: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for name, seq in entries.items():
            handle.write(f">{name}\n{seq}\n")


def test_structure_msa_to_feature_records_from_fasta(tmp_path: Path) -> None:
    cluster = StructureClusteringResult(clusters={"cluster-0": ["SEQ1", "SEQ2"]})
    alignment_path = tmp_path / "cluster-0.fa"
    _write_fasta(alignment_path, {"SEQ1": "ACGU", "SEQ2": "ACUU"})

    msa_result = StructureMSAResult(alignments={"cluster-0": alignment_path})
    sequences = {"SEQ1": "ACGU", "SEQ2": "ACUU"}
    id_mapping = {"SEQ1": 1, "SEQ2": 2}

    records = structure_msa_to_feature_records(
        clustering=cluster,
        msa_result=msa_result,
        sequences=sequences,
        id_mapping=id_mapping,
    )

    reverse_map = {value: key for key, value in id_mapping.items()}
    assert set(records.keys()) == {1, 2}
    for key in (1, 2):
        record = records[key]
        assert isinstance(record, FeatureRecord)
        assert record.msa is not None
        assert record.msa_mask is not None
        label = reverse_map[key]
        assert record.msa.shape == (len(sequences[label]), 5)
        assert torch.allclose(record.msa.sum(dim=1), torch.ones(record.msa.shape[0]))
        assert torch.all(record.msa_mask == 0)


def test_structure_msa_to_feature_records_single_alignment_key(tmp_path: Path) -> None:
    cluster = StructureClusteringResult(clusters={"cluster-0": ["SEQ"]})
    alignment_path = tmp_path / "alignment.fa"
    _write_fasta(alignment_path, {"SEQ": "ATU-"})
    msa_result = StructureMSAResult(alignments={"default": alignment_path}, consensus={"cluster-0": {"structure": "((("}})
    sequences = {"SEQ": "ATUU"}

    records = structure_msa_to_feature_records(
        clustering=cluster,
        msa_result=msa_result,
        sequences=sequences,
    )

    record = records["SEQ"]
    assert record.consensus == {"structure": "((("}
    assert record.msa is not None
    # ensure T treated as U (token index 3)
    assert record.msa[1, 3] == 1.0


def test_structure_msa_to_feature_records_stockholm(tmp_path: Path) -> None:
    cluster = StructureClusteringResult(clusters={"cluster-0": ["S1", "S2"]})
    alignment_path = tmp_path / "alignment.sto"
    alignment_path.write_text(
        "# STOCKHOLM 1.0\n"
        "S1 AC-GU\n"
        "S2 ACUGU\n"
        "//\n",
        encoding="utf-8",
    )
    msa_result = StructureMSAResult(alignments={"cluster-0": alignment_path})
    sequences = {"S1": "ACGU", "S2": "ACUGU"}

    records = structure_msa_to_feature_records(
        clustering=cluster,
        msa_result=msa_result,
        sequences=sequences,
    )

    assert set(records.keys()) == {"S1", "S2"}
    for seq_id, record in records.items():
        assert record.msa is not None
        assert record.msa.shape[0] == len(sequences[seq_id])


def test_structure_msa_to_feature_records_missing_sequence(tmp_path: Path) -> None:
    cluster = StructureClusteringResult(clusters={"cluster-0": ["SEQ1", "SEQ2"]})
    alignment_path = tmp_path / "alignment.fa"
    _write_fasta(alignment_path, {"SEQ1": "AAAA", "SEQ2": "AAAA"})
    msa_result = StructureMSAResult(alignments={"cluster-0": alignment_path})
    sequences = {"SEQ1": "AAAA"}

    with pytest.raises(MSAConversionError):
        structure_msa_to_feature_records(
            clustering=cluster,
            msa_result=msa_result,
            sequences=sequences,
            strict=True,
        )
