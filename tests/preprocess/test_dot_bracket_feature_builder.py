from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.preprocess.struct_features.command_runner import (
    CommandResult,
    StructFeatureCommandRunner,
)
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features.dot_bracket import (
    DotBracketAlphabet,
    DotBracketFeatureBuilder,
    RNAfoldDotBracketBuilder,
)


def _make_context(tmp_path: Path) -> StructFeatureBuildContext:
    config = StructFeatureConfig(enabled=["dot_bracket"])
    runner = StructFeatureCommandRunner()
    return StructFeatureBuildContext(
        config=config,
        command_runner=runner,
        cache_root=tmp_path,
        tool_versions={},
        sequence_length=4,
        num_sequences=2,
    )


def test_dot_bracket_builder_emits_one_hot_and_mask(tmp_path: Path) -> None:
    alphabet = DotBracketAlphabet(tokens=[".", "(", ")"])
    builder = DotBracketFeatureBuilder(
        sequence_length=4,
        seq_to_structure={0: ".()(", 1: "(())"},
        alphabet=alphabet,
        source="aptamer_runner",
        fasta_path="/tmp/structures.fa",
    )
    context = _make_context(tmp_path)

    records = builder.build([0, 1], context=context)

    assert set(records.keys()) == {0, 1}
    first = records[0]
    second = records[1]

    assert first.dot_bracket is not None
    assert first.dot_bracket.shape == (4, 3)
    assert torch.allclose(first.dot_bracket[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(first.dot_bracket[1], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(first.dot_bracket[2], torch.tensor([0.0, 0.0, 1.0]))
    assert first.dot_bracket_mask is not None
    assert torch.allclose(first.dot_bracket_mask, torch.zeros(4, dtype=torch.float32))

    assert second.dot_bracket is not None
    assert torch.all(second.dot_bracket.sum(dim=1) == 1.0)
    assert second.dot_bracket_mask is not None
    assert torch.allclose(second.dot_bracket_mask, torch.zeros(4, dtype=torch.float32))

    meta = context.metadata.get("dot_bracket")
    assert meta is not None
    assert meta.get("alphabet") == list(alphabet.tokens)
    assert meta.get("source") == "aptamer_runner"
    assert meta.get("fasta_path") == "/tmp/structures.fa"
    assert meta.get("concat_base_one_hot") is False


def test_dot_bracket_builder_concatenates_base_channels(tmp_path: Path) -> None:
    alphabet = DotBracketAlphabet(tokens=[".", "(", ")"])
    builder = DotBracketFeatureBuilder(
        sequence_length=4,
        seq_to_structure={0: ".()(", 1: "(())"},
        alphabet=alphabet,
        source="aptamer_runner",
        concat_base_one_hot=True,
        sequence_fetcher=lambda sid: {0: "GACU", 1: "UGGC"}[int(sid)],
    )
    context = _make_context(tmp_path)

    records = builder.build([0, 1], context=context)

    tensor = records[0].dot_bracket
    assert tensor is not None
    # 4 base channels + 3 dot-bracket channels
    assert tensor.shape == (4, 7)
    # First position base 'G' (index 2) and dot token '.' (index 4 when concatenated)
    base_part = tensor[0, :4]
    struct_part = tensor[0, 4:]
    assert torch.allclose(base_part, torch.tensor([0.0, 0.0, 1.0, 0.0]))
    assert torch.allclose(struct_part, torch.tensor([1.0, 0.0, 0.0]))

    mask = records[0].dot_bracket_mask
    assert mask is not None
    assert torch.allclose(mask, torch.zeros(4, dtype=torch.float32))

    meta = context.metadata.get("dot_bracket")
    assert meta is not None
    assert meta.get("concat_base_one_hot") is True


class _DatasetStub:
    def __init__(self, mapping):
        self._mapping = {int(k): str(v) for k, v in mapping.items()}
        self.num_seqs = len(self._mapping)

    def id_to_sequence(self, seq_id: int) -> str:
        return self._mapping[int(seq_id)]


def test_rnafold_builder_generates_structures(tmp_path: Path, monkeypatch) -> None:
    dataset = _DatasetStub({0: "GACU", 1: "UGGC"})
    stub = tmp_path / "rnafold_stub.sh"
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    builder = RNAfoldDotBracketBuilder(dataset, sequence_length=4, rnafold_cmd=str(stub))
    context = StructFeatureBuildContext(
        config=StructFeatureConfig(enabled=["dot_bracket"]),
        command_runner=StructFeatureCommandRunner(),
        cache_root=tmp_path,
        tool_versions={},
        sequence_length=4,
        num_sequences=2,
    )

    structures = {0: "(())", 1: "..()"}

    def _fake_run(self, label, command, cwd=None, env=None, timeout=None, check=True):
        seq_index = int(Path(command[-1]).stem.split("_")[-1])
        stdout = f">seq_{seq_index}\n{dataset.id_to_sequence(seq_index)}\n{structures[seq_index]} -1.20\n"
        return CommandResult(stdout=stdout, stderr="", returncode=0, duration=0.01)

    monkeypatch.setattr(StructFeatureCommandRunner, "run", _fake_run)

    records = builder.build([0, 1], context=context)
    assert set(records.keys()) == {0, 1}
    assert records[0].dot_bracket is not None
    assert records[0].dot_bracket.shape[0] == 4
    vec = records[0].dot_bracket[0]
    assert torch.isclose(vec.sum(), torch.tensor(1.0))
    assert torch.isclose(vec.max(), torch.tensor(1.0))
    assert torch.all(records[1].dot_bracket.sum(dim=1) == 1.0)
    assert records[0].dot_bracket_mask is not None
    meta = context.metadata.get("dot_bracket")
    assert meta is not None
    assert meta.get("source") == "rnafold"
    assert "fasta_path" not in meta
