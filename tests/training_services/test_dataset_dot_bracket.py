from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from selex_rbm.config import TrainingConfig
from selex_rbm.preprocess.struct_features.command_runner import (
    CommandResult,
    StructFeatureCommandRunner,
)
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.training.services.dataset import DatasetService


@dataclass
class _DatasetStub:
    sequences: dict[int, str]

    def __post_init__(self) -> None:
        self.num_seqs = len(self.sequences)
        self.sequence_length = len(next(iter(self.sequences.values()))) if self.sequences else 0

    def id_to_sequence(self, seq_id: int) -> str:
        return self.sequences[int(seq_id)]

    def __len__(self) -> int:
        return self.num_seqs

    def get_mode_length(self) -> int:
        return self.sequence_length


def _write_fasta(path: Path, entries: dict[str, tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for header, (sequence, structure) in entries.items():
            handle.write(f">{header}\n{sequence}\n{structure}\n")


def _make_struct_context(tmp_path: Path, sequence_length: int) -> StructFeatureBuildContext:
    cfg = TrainingConfig().runtime.struct_features
    cfg.enabled = ["dot_bracket"]
    return StructFeatureBuildContext(
        config=cfg,
        command_runner=StructFeatureCommandRunner(),
        cache_root=tmp_path,
        tool_versions={},
        sequence_length=sequence_length,
        num_sequences=2,
    )


def test_load_dot_bracket_mapping_normalises_thymine(tmp_path: Path) -> None:
    dataset = _DatasetStub({0: "GACT", 1: "TTGC"})
    fasta_path = tmp_path / "structures.fa"
    _write_fasta(
        fasta_path,
        {
            "seq0": ("GACU", "(() )".replace(" ", "")),
            "seq1": ("UUGC", "..()"),
        },
    )

    cfg = TrainingConfig()
    cfg.runtime.struct_features.enabled = ["dot_bracket"]
    cfg.runtime.struct_features.dot_bracket.fasta = str(fasta_path)
    cfg.runtime.struct_features.dot_bracket.alphabet = [".", "(", ")", "?"]
    cfg.runtime.struct_features.dot_bracket.source = "aptamer_runner"
    cfg.runtime.struct_features.cache_root = str(tmp_path / "cache")

    service = DatasetService(cfg)

    mapping, alphabet = service._load_dot_bracket_mapping(dataset, cfg.runtime.struct_features)

    assert mapping == {0: "(() )".replace(" ", ""), 1: "..()"}
    assert alphabet.tokens == [".", "(", ")", "?"]


def test_load_dot_bracket_mapping_raises_for_missing_sequence(tmp_path: Path) -> None:
    dataset = _DatasetStub({0: "AAAA"})
    fasta_path = tmp_path / "structures.fa"
    _write_fasta(
        fasta_path,
        {
            "seq0": ("GACU", "(())"),
            "seq1": ("UUGC", "..()"),
        },
    )

    cfg = TrainingConfig()
    cfg.runtime.struct_features.enabled = ["dot_bracket"]
    cfg.runtime.struct_features.dot_bracket.fasta = str(fasta_path)
    cfg.runtime.struct_features.dot_bracket.source = "aptamer_runner"
    cfg.runtime.struct_features.cache_root = str(tmp_path / "cache")

    service = DatasetService(cfg)

    with pytest.raises(KeyError):
        service._load_dot_bracket_mapping(dataset, cfg.runtime.struct_features)


def test_default_builders_include_dot_bracket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _DatasetStub({0: "GACT", 1: "TTGC"})
    fasta_path = tmp_path / "structures.fa"
    _write_fasta(
        fasta_path,
        {
            "seq0": ("GACU", "(())"),
            "seq1": ("UUGC", "..()"),
        },
    )

    cfg = TrainingConfig()
    cfg.runtime.struct_features.enabled = ["dot_bracket"]
    cfg.runtime.struct_features.dot_bracket.fasta = str(fasta_path)
    cfg.runtime.struct_features.dot_bracket.source = "rnafold"
    cfg.runtime.struct_features.cache_root = str(tmp_path / "cache")

    service = DatasetService(cfg)
    builders = service._default_struct_feature_builders(
        dataset, cfg.runtime.struct_features, cache_root=tmp_path
    )

    assert "dot_bracket" in builders
    context = _make_struct_context(tmp_path, sequence_length=4)

    structures = {0: "(())", 1: "..()"}

    def _fake_run(self, label, command, cwd=None, env=None, timeout=None, check=True):
        seq_idx = int(Path(command[-1]).stem.split("_")[-1])
        seq = dataset.id_to_sequence(seq_idx).upper().replace("T", "U")
        stdout = f">seq_{seq_idx}\n{seq}\n{structures[seq_idx]} -1.30\n"
        return CommandResult(stdout=stdout, stderr="", returncode=0, duration=0.01)

    monkeypatch.setattr(StructFeatureCommandRunner, "run", _fake_run)

    records = builders["dot_bracket"].build([0], context=context)
    assert 0 in records
    assert records[0].dot_bracket is not None
    assert records[0].dot_bracket_mask is not None
    meta = context.metadata.get("dot_bracket")
    assert meta is not None
    assert meta.get("source") == "rnafold"
    assert meta.get("fasta_path") is None
    assert meta.get("concat_base_one_hot") is False


def test_dot_bracket_builder_concat_base_one_hot(tmp_path: Path) -> None:
    dataset = _DatasetStub({0: "GACT", 1: "TTGC"})
    fasta_path = tmp_path / "structures.fa"
    _write_fasta(
        fasta_path,
        {
            "seq0": ("GACU", "(())"),
            "seq1": ("UUGC", "..()"),
        },
    )

    cfg = TrainingConfig()
    cfg.runtime.struct_features.enabled = ["dot_bracket"]
    cfg.runtime.struct_features.dot_bracket.fasta = str(fasta_path)
    cfg.runtime.struct_features.dot_bracket.source = "aptamer_runner"
    cfg.runtime.struct_features.dot_bracket.concat_base_one_hot = True
    cfg.runtime.struct_features.cache_root = str(tmp_path / "cache")

    service = DatasetService(cfg)
    builders = service._default_struct_feature_builders(
        dataset, cfg.runtime.struct_features, cache_root=tmp_path
    )

    context = _make_struct_context(tmp_path, sequence_length=4)
    context.config.dot_bracket.concat_base_one_hot = True

    records = builders["dot_bracket"].build([0], context=context)
    assert 0 in records
    tensor = records[0].dot_bracket
    assert tensor is not None
    assert tensor.shape == (4, 7)
    mask = records[0].dot_bracket_mask
    assert mask is not None
    assert mask.sum() == 0
    meta = context.metadata.get("dot_bracket")
    assert meta is not None
    assert meta.get("concat_base_one_hot") is True
