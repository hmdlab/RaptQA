from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import math
import pytest
import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.preprocess.struct_features.builders import LocarnaMsaBuilder
from selex_rbm.preprocess.struct_features.command_runner import CommandResult
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext


def _make_stub(tmp_path: Path, name: str) -> str:
    path = tmp_path / f"{name}_stub.sh"
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


class _DatasetStub:
    def __init__(self, sequences: Dict[int, str]) -> None:
        self._sequences = {idx: self._normalise(seq) for idx, seq in sequences.items()}
        self.seq_to_id = {seq: idx for idx, seq in self._sequences.items()}
        self.num_seqs = len(self._sequences)

    @staticmethod
    def _normalise(seq: str) -> str:
        return seq.upper().replace("T", "U")

    def id_to_sequence(self, seq_id: int) -> str:
        return self._sequences[int(seq_id)]


class _CommandRunnerStub:
    def __init__(self) -> None:
        self.calls: List[tuple[str, List[str], str | None, dict | None]] = []
        self._handlers = {}

    def add_handler(self, label: str, handler) -> None:
        self._handlers[label] = handler

    def run(
        self,
        label: str,
        command: Iterable[str],
        *,
        cwd: str | None = None,
        env=None,
        timeout: float | None = None,
        check: bool = True,
    ) -> CommandResult:
        cmd_list = list(command)
        env_map = dict(env) if env is not None else None
        self.calls.append((label, cmd_list, cwd, env_map))
        handler = self._handlers.get(label)
        if handler is None:
            raise AssertionError(f"Unexpected command label {label}")
        return handler(cmd_list, Path(cwd) if cwd else Path.cwd())


@pytest.fixture(name="msa_builder")
def fixture_msa_builder(tmp_path: Path) -> LocarnaMsaBuilder:
    sequences = {
        0: "ACGU",
        1: "ACGU",
    }
    dataset = _DatasetStub(sequences)
    mlocarna_stub = _make_stub(tmp_path, "mlocarna")
    rnaalifold_stub = _make_stub(tmp_path, "rnaalifold")
    rnafold_stub = _make_stub(tmp_path, "rnafold")
    builder = LocarnaMsaBuilder(
        dataset,
        cache_root=tmp_path,
        mlocarna_cmd=mlocarna_stub,
        rnaalifold_cmd=rnaalifold_stub,
        rnafold_cmd=rnafold_stub,
        threads=1,
    )
    return builder


@pytest.fixture(name="command_runner")
def fixture_command_runner(tmp_path: Path) -> _CommandRunnerStub:
    runner = _CommandRunnerStub()

    def _handle_mlocarna(cmd: List[str], cwd: Path) -> CommandResult:
        if "--tgtdir" in cmd:
            target = Path(cmd[cmd.index("--tgtdir") + 1])
        else:
            target = cwd / "mlocarna_out"
        assert target.is_absolute()
        results_dir = target / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        alignment = (
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    ACGU\n"
            "seq_1    ACGU\n\n"
        )
        (results_dir / "result.aln").write_text(alignment, encoding="utf-8")
        reliability_lines = [
            "1 0.92 0.80\n",
            "2 0.70 0.60\n",
            "3 0.95 0.90\n",
            "4 0.65 0.55\n",
        ]
        (results_dir / "result.bmreliability").write_text(
            "".join(reliability_lines),
            encoding="utf-8",
        )
        return CommandResult(stdout="mlocarna ok", stderr="", returncode=0, duration=0.1)

    def _handle_rnafold(cmd: List[str], cwd: Path) -> CommandResult:
        fasta_name = cmd[-1]
        fasta_path = cwd / fasta_name
        seq = "".join(
            line.strip()
            for line in fasta_path.read_text(encoding="utf-8").splitlines()
            if not line.startswith(">")
        )
        energy = -2.0 if fasta_name.endswith("0.fa") else -3.0
        output = f">seq\n{seq}\n.... ({energy:6.2f})\n"
        return CommandResult(stdout=output, stderr="", returncode=0, duration=0.05)

    def _handle_rnaalifold(cmd: List[str], cwd: Path) -> CommandResult:
        output = "ACGU\n((..)) ( -4.00 =  -4.00 +   0.00)\n2 sequences; length of alignment 4.\n"
        return CommandResult(stdout=output, stderr="", returncode=0, duration=0.05)

    runner.add_handler("mlocarna", _handle_mlocarna)
    runner.add_handler("rnafold", _handle_rnafold)
    runner.add_handler("rnaalifold", _handle_rnaalifold)
    return runner


@pytest.fixture(name="build_context")
def fixture_build_context(command_runner: _CommandRunnerStub, tmp_path: Path) -> StructFeatureBuildContext:
    config = StructFeatureConfig(enabled=["msa"], msa_confidence_threshold=0.8, enable_msa_consensus=True)
    return StructFeatureBuildContext(
        config=config,
        command_runner=command_runner,
        cache_root=tmp_path,
        tool_versions={},
        sequence_length=4,
        num_sequences=2,
    )


def test_locarna_msa_builder_generates_records(
    msa_builder: LocarnaMsaBuilder,
    build_context: StructFeatureBuildContext,
    command_runner: _CommandRunnerStub,
) -> None:
    records = msa_builder.build([0, 1], context=build_context)
    assert set(records) == {0, 1}

    record0 = records[0]
    assert record0.msa is not None
    assert record0.msa.shape == (4, 5)
    # Column mapping: first position 'A'
    assert torch.isclose(record0.msa[0, 0], torch.tensor(1.0))
    assert torch.isclose(record0.msa[1, 1], torch.tensor(1.0))
    assert torch.isclose(record0.msa[2, 2], torch.tensor(1.0))
    assert torch.isclose(record0.msa[3, 3], torch.tensor(1.0))

    assert record0.msa_mask is not None
    assert torch.allclose(record0.msa_mask, torch.tensor([0.0, 1.0, 0.0, 1.0]))

    assert record0.consensus is not None
    assert record0.consensus["structure"] == "((..))"
    assert math.isclose(record0.consensus["delta_g"], -4.0, rel_tol=1e-6)
    assert math.isclose(record0.consensus["sci"], 1.6, rel_tol=1e-6)

    assert command_runner.calls[0][0] == "mlocarna"
    assert any(call[0] == "rnaalifold" for call in command_runner.calls)


def test_locarna_msa_builder_handles_nonzero_exit_when_alignment_exists(
    msa_builder: LocarnaMsaBuilder,
    build_context: StructFeatureBuildContext,
    command_runner: _CommandRunnerStub,
) -> None:
    def _handle_mlocarna_seg_fault(cmd: List[str], cwd: Path) -> CommandResult:
        if "--tgtdir" in cmd:
            target = Path(cmd[cmd.index("--tgtdir") + 1])
        else:
            target = cwd / "mlocarna_out"
        assert target.is_absolute()
        results_dir = target / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        alignment = (
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    ACGU\n"
            "seq_1    ACGU\n\n"
        )
        (results_dir / "result.aln").write_text(alignment, encoding="utf-8")
        return CommandResult(stdout="segfault", stderr="Segmentation fault", returncode=139, duration=0.2)

    command_runner.add_handler("mlocarna", _handle_mlocarna_seg_fault)
    command_runner.add_handler(
        "rnafold",
        lambda cmd, cwd: CommandResult(
            stdout=">seq\nACGU\n.... ( -2.00)\n",
            stderr="",
            returncode=0,
            duration=0.05,
        ),
    )
    command_runner.add_handler(
        "rnaalifold",
        lambda cmd, cwd: CommandResult(
            stdout="ACGU\n((..)) ( -3.00 =  -3.00 +   0.00)\n",
            stderr="",
            returncode=0,
            duration=0.05,
        ),
    )

    records = msa_builder.build([0, 1], context=build_context)
    assert set(records) == {0, 1}
    assert records[0].msa is not None


def test_locarna_msa_builder_gap_columns_are_skipped(
    msa_builder: LocarnaMsaBuilder,
    build_context: StructFeatureBuildContext,
    command_runner: _CommandRunnerStub,
) -> None:
    def _handle_mlocarna_with_gaps(cmd: List[str], cwd: Path) -> CommandResult:
        if "--tgtdir" in cmd:
            target = Path(cmd[cmd.index("--tgtdir") + 1])
        else:
            target = cwd / "mlocarna_out"
        assert target.is_absolute()
        results_dir = target / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        alignment = (
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    A-CGU\n"
            "seq_1    ACC-U\n\n"
        )
        (results_dir / "result.aln").write_text(alignment, encoding="utf-8")
        reliability_lines = [
            "1 0.95\n",
            "2 0.40\n",
            "3 0.90\n",
            "4 0.75\n",
            "5 0.88\n",
        ]
        (results_dir / "result.bmreliability").write_text("".join(reliability_lines), encoding="utf-8")
        return CommandResult(stdout="mlocarna ok", stderr="", returncode=0, duration=0.1)

    command_runner.add_handler("mlocarna", _handle_mlocarna_with_gaps)

    records = msa_builder.build([0, 1], context=build_context)
    gap_index = LocarnaMsaBuilder._TOKEN_INDEX["-"]

    for record in records.values():
        assert record.msa is not None
        # Gap token channel remains zero for sequence-length-aligned tensors.
        assert torch.all(record.msa[:, gap_index] == 0.0)

    record0 = records[0]
    assert torch.isclose(record0.msa[0, LocarnaMsaBuilder._TOKEN_INDEX["A"]], torch.tensor(1.0))
    assert torch.isclose(record0.msa[1, LocarnaMsaBuilder._TOKEN_INDEX["C"]], torch.tensor(1.0))
    assert torch.isclose(record0.msa[2, LocarnaMsaBuilder._TOKEN_INDEX["G"]], torch.tensor(1.0))
    assert torch.isclose(record0.msa[3, LocarnaMsaBuilder._TOKEN_INDEX["U"]], torch.tensor(1.0))

    assert torch.allclose(
        record0.msa_mask,
        torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32),
    )


def test_locarna_msa_builder_uses_manifest_without_invoking_tools(
    tmp_path: Path,
) -> None:
    dataset = _DatasetStub({0: "ACGU", 1: "ACGU"})
    alignment_path = tmp_path / "cluster1.aln"
    alignment_path.write_text(
        "CLUSTAL W (1.83) multiple sequence alignment\n\n"
        "seq_0    ACGU\n"
        "seq_1    ACGU\n\n",
        encoding="utf-8",
    )
    reliability_path = tmp_path / "cluster1.bmreliability"
    reliability_path.write_text(
        "1 0.95\n2 0.60\n3 0.95\n4 0.60\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_payload = {
        "sequence_length": 4,
        "clusters": [
            {
                "cluster_id": 7,
                "alignment_path": str(alignment_path),
                "reliability_path": str(reliability_path),
                "seq_ids": [0, 1],
                "consensus": {"structure": "....", "delta_g": -1.0},
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    builder = LocarnaMsaBuilder(
        dataset,
        cache_root=tmp_path,
        manifest_path=manifest_path,
    )
    runner = _CommandRunnerStub()
    context = StructFeatureBuildContext(
        config=StructFeatureConfig(enabled=["msa"], msa_confidence_threshold=0.8),
        command_runner=runner,
        cache_root=tmp_path,
        tool_versions={},
        sequence_length=4,
        num_sequences=2,
    )

    records = builder.build([0, 1], context=context)
    assert not runner.calls
    assert set(records) == {0, 1}
    assert records[0].msa is not None
    assert torch.isclose(records[0].msa[1, 1], torch.tensor(1.0))
    assert records[0].consensus is not None
    assert records[0].consensus["structure"] == "...."


def test_locarna_msa_builder_manifest_maps_seq_sequences(tmp_path: Path) -> None:
    dataset = _DatasetStub({0: "ACGU", 1: "UAGC"})
    alignment_path = tmp_path / "cluster2.aln"
    alignment_path.write_text(
        "CLUSTAL W (1.83) multiple sequence alignment\n\n"
        "seq_0    ACGU\n"
        "seq_1    UAGC\n\n",
        encoding="utf-8",
    )
    reliability_path = tmp_path / "cluster2.bmreliability"
    reliability_path.write_text("1 0.90\n2 0.95\n3 0.85\n4 0.80\n", encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest_payload = {
        "sequence_length": 4,
        "clusters": [
            {
                "cluster_id": 7,
                "alignment_path": str(alignment_path),
                "reliability_path": str(reliability_path),
                "seq_sequences": ["ACGU", "UAGC"],
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    builder = LocarnaMsaBuilder(
        dataset,
        cache_root=tmp_path,
        manifest_path=manifest_path,
    )

    runner = _CommandRunnerStub()
    context = StructFeatureBuildContext(
        config=StructFeatureConfig(enabled=["msa"], msa_confidence_threshold=0.8),
        command_runner=runner,
        cache_root=tmp_path,
        tool_versions={},
        sequence_length=4,
        num_sequences=2,
    )

    records = builder.build([0, 1], context=context)
    assert not runner.calls
    assert set(records) == {0, 1}
    assert torch.isclose(records[0].msa[0, LocarnaMsaBuilder._TOKEN_INDEX["A"]], torch.tensor(1.0))
    assert torch.isclose(records[1].msa[1, LocarnaMsaBuilder._TOKEN_INDEX["A"]], torch.tensor(1.0))


def test_locarna_msa_builder_propagates_environment(
    tmp_path: Path,
    command_runner: _CommandRunnerStub,
    build_context: StructFeatureBuildContext,
) -> None:
    dataset = _DatasetStub({0: "ACGU", 1: "ACGU"})
    requested_env = {
        "PERL5LIB": "/opt/locarna/lib/perl5",
        "LD_LIBRARY_PATH": "/opt/locarna/lib",
    }
    mlocarna_stub = _make_stub(tmp_path, "mlocarna_env")
    rnaalifold_stub = _make_stub(tmp_path, "rnaalifold_env")
    rnafold_stub = _make_stub(tmp_path, "rnafold_env")
    builder = LocarnaMsaBuilder(
        dataset,
        cache_root=tmp_path,
        mlocarna_cmd=mlocarna_stub,
        rnaalifold_cmd=rnaalifold_stub,
        rnafold_cmd=rnafold_stub,
        threads=1,
        env=requested_env,
    )

    records = builder.build([0, 1], context=build_context)
    assert records
    first_call = command_runner.calls[0]
    env_map = first_call[3]
    assert env_map is not None
    assert env_map is not requested_env
    assert env_map["PERL5LIB"] == "/opt/locarna/lib/perl5"
    assert env_map["LD_LIBRARY_PATH"] == "/opt/locarna/lib"


def test_locarna_msa_builder_defaults_mask_when_reliability_missing(
    msa_builder: LocarnaMsaBuilder,
    build_context: StructFeatureBuildContext,
    command_runner: _CommandRunnerStub,
    tmp_path: Path,
) -> None:
    def _handle_mlocarna_missing(cmd: List[str], cwd: Path) -> CommandResult:
        target = Path(cmd[cmd.index("--tgtdir") + 1])
        assert target.is_absolute()
        results_dir = target / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        alignment = (
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    ACGU\n"
            "seq_1    ACGU\n\n"
        )
        (results_dir / "result.aln").write_text(alignment, encoding="utf-8")
        return CommandResult(stdout="mlocarna ok", stderr="", returncode=0, duration=0.1)

    command_runner.add_handler("mlocarna", _handle_mlocarna_missing)
    command_runner.add_handler(
        "rnafold",
        lambda cmd, cwd: CommandResult(
            stdout=">seq\nACGU\n.... ( -2.00)\n",
            stderr="",
            returncode=0,
            duration=0.05,
        ),
    )
    command_runner.add_handler(
        "rnaalifold",
        lambda cmd, cwd: CommandResult(
            stdout="ACGU\n((..)) ( -3.00 =  -3.00 +   0.00)\n",
            stderr="",
            returncode=0,
            duration=0.05,
        ),
    )

    records = msa_builder.build([0, 1], context=build_context)
    assert torch.allclose(records[0].msa_mask, torch.zeros(4))


def test_locarna_msa_builder_raises_on_length_mismatch(
    msa_builder: LocarnaMsaBuilder,
    build_context: StructFeatureBuildContext,
    command_runner: _CommandRunnerStub,
) -> None:
    def _handle_bad_alignment(cmd: List[str], cwd: Path) -> CommandResult:
        target = Path(cmd[cmd.index("--tgtdir") + 1])
        assert target.is_absolute()
        results_dir = target / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        alignment = (
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    ACG-\n"
            "seq_1    AC-G\n\n"
        )
        (results_dir / "result.aln").write_text(alignment, encoding="utf-8")
        (results_dir / "result.bmreliability").write_text("1 0.9 0.8\n2 0.9 0.8\n3 0.9 0.8\n", encoding="utf-8")
        return CommandResult(stdout="mlocarna ok", stderr="", returncode=0, duration=0.1)

    command_runner.add_handler("mlocarna", _handle_bad_alignment)
    build_context = StructFeatureBuildContext(
        config=StructFeatureConfig(enabled=["msa"], strict_mode=True),
        command_runner=command_runner,
        cache_root=build_context.cache_root,
        tool_versions={},
        sequence_length=4,
        num_sequences=2,
    )

    with pytest.raises(ValueError):
        msa_builder.build([0, 1], context=build_context)
