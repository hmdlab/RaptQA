from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.preprocess.struct_features.command_runner import StructFeatureCommandRunner
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features.dot_bracket import (
    DotBracketAlphabet,
    DotBracketFeatureBuilder,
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
