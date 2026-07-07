from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from selex_rbm.preprocess.struct_features.dot_bracket import RNAfoldDotBracketBuilder
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features.command_runner import (
    CommandResult,
    StructFeatureCommandRunner,
)
from selex_rbm.config import StructFeatureConfig


@dataclass
class _MockDataset:
    seqs: list[str]

    @property
    def num_seqs(self) -> int:
        return len(self.seqs)

    def id_to_sequence(self, idx: int) -> str:
        return self.seqs[idx]

    def get_mode_length(self) -> int:
        return len(self.seqs[0])


class _StubRunner(StructFeatureCommandRunner):
    def run(self, label, command, *, cwd=None, env=None, timeout=None, check=True) -> CommandResult:  # type: ignore[override]
        # Emit a structure line matching the expected full length taken from input fasta name
        # We ignore the actual sequence and return a fixed-length structure of parentheses/dots.
        # The builder validates length; we craft a 6-char structure here.
        stdout = ">seq\n((..))\n"  # second line consumed as structure
        return CommandResult(stdout=stdout, stderr="", returncode=0, duration=0.01)


def test_rnafolddot_with_prefix_suffix_slices_to_random_region(tmp_path: Path) -> None:
    ds = _MockDataset(["AC"])  # random-region length = 2

    cfg = StructFeatureConfig()
    ctx = StructFeatureBuildContext(
        config=cfg,
        command_runner=_StubRunner(),
        cache_root=tmp_path,
        tool_versions={"rnafold": "stub"},
        sequence_length=ds.get_mode_length(),
        num_sequences=ds.num_seqs,
        input_files=["counts.csv"],
    )

    builder = RNAfoldDotBracketBuilder(
        ds,
        sequence_length=ds.get_mode_length(),
        rnafold_cmd="RNAfold",
        concat_base_one_hot=False,
        prefix="GG",
        suffix="UU",
    )

    records = builder.build([0], context=ctx)
    assert 0 in records
    rec = records[0]
    assert rec.dot_bracket is not None
    # Sliced back to random region length (2)
    assert tuple(rec.dot_bracket.shape) == (2, rec.dot_bracket.shape[1])
    # one-hot rows
    assert torch.all((rec.dot_bracket.sum(dim=1) <= 1.0 + 1e-5))
