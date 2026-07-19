from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Dict, Iterable, List, Sequence

import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.command_runner import CommandResult
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features import builders as builders_module
from selex_rbm.preprocess.struct_features import external as external_module
from selex_rbm.preprocess.struct_features.external import ExternalPerBaseBuilder


def test_capr_install_hints_use_the_upstream_source_repository() -> None:
    expected = "https://github.com/fukunagatsu/CapR"

    assert external_module._TOOL_INSTALL_URLS["capr"] == expected
    assert builders_module._TOOL_INSTALL_URLS["capr"] == expected


def test_mlocarna_install_hint_uses_the_live_project_page() -> None:
    assert (
        builders_module._TOOL_INSTALL_URLS["mlocarna"]
        == "https://rna.informatik.uni-freiburg.de/LocARNA/"
    )


class _DatasetStub:
    def __init__(self, sequences: Dict[int, str]) -> None:
        self._sequences = sequences

    def id_to_sequence(self, seq_id: int) -> str:
        return self._sequences[seq_id]


class _RecordingRunner:
    def __init__(
        self, capr_payload: Dict[int, Sequence[List[float]]], structures: Dict[int, str]
    ) -> None:
        self.calls: List[str] = []
        self._capr_payload = capr_payload
        self._structures = structures
        self.env: Dict[str, str] = {}

    def run(
        self,
        label: str,
        command: Sequence[str],
        *,
        cwd: str | None = None,
        env: Dict[str, str] | None = None,
        timeout: float | None = None,
        check: bool = True,
    ) -> CommandResult:
        self.calls.append(label)
        work_dir = Path(cwd or ".")
        if label == "capr":
            output_path = work_dir / command[2]
            with output_path.open("w", encoding="utf-8") as handle:
                for seq_id, rows in self._capr_payload.items():
                    handle.write(f">seq_{seq_id}\n")
                    for name, values in zip(
                        ["bulge", "exterior", "hairpin", "internal", "multibranch", "stem"], rows
                    ):
                        formatted = " ".join(str(value) for value in values)
                        handle.write(f"{name} {formatted}\n")
            return CommandResult(stdout="", stderr="", returncode=0, duration=0.0)
        if label == "rnafold":
            fasta_path = work_dir / command[2]
            seq_id = int(fasta_path.stem.split("_")[-1])
            structure = self._structures[seq_id]
            stdout = f">seq_{seq_id}\n{structure}\n -0.0 kcal/mol\n"
            return CommandResult(stdout=stdout, stderr="", returncode=0, duration=0.0)
        raise AssertionError(f"Unexpected label: {label}")


def _expected_feature(record: FeatureRecord, total_dim: int) -> None:
    assert record.per_base is not None
    assert record.per_base.shape == (4, total_dim)
    assert record.per_base_mask is not None
    torch.testing.assert_close(record.per_base_mask, torch.zeros(4))


def test_external_per_base_builder_invokes_command_runner(tmp_path) -> None:
    sequences = {0: "AUGC", 1: "UUUU"}
    dataset = _DatasetStub(sequences)

    capr_payload = {
        0: [
            [0.1, 0.2, 0.3, 0.4],
            [0.3, 0.2, 0.1, 0.0],
            [0.5, 0.1, 0.1, 0.3],
            [0.0, 0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4, 0.1],
            [0.4, 0.3, 0.2, 0.1],
        ],
        1: [
            [0.4, 0.4, 0.1, 0.1],
            [0.3, 0.2, 0.3, 0.2],
            [0.2, 0.3, 0.2, 0.3],
            [0.1, 0.1, 0.4, 0.4],
            [0.3, 0.1, 0.1, 0.5],
            [0.4, 0.3, 0.1, 0.2],
        ],
    }
    structures = {
        0: ".()?",
        1: "????",
    }

    runner = _RecordingRunner(capr_payload, structures)

    config = StructFeatureConfig(enabled=["per_base"])
    context = StructFeatureBuildContext(
        config=config,
        command_runner=runner,  # type: ignore[arg-type]
        cache_root=tmp_path,
        tool_versions={},
        sequence_length=4,
        num_sequences=2,
    )

    def _create_stub(name: str) -> Path:
        path = tmp_path / name
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    capr_stub = _create_stub("capr_stub.sh")
    rnafold_stub = _create_stub("rnafold_stub.sh")

    builder = ExternalPerBaseBuilder(
        dataset,
        capr_cmd=str(capr_stub),
        rnafold_cmd=str(rnafold_stub),
        work_root=tmp_path,
    )

    records = builder.build([0, 1], context=context)

    assert runner.calls.count("capr") == 1
    assert runner.calls.count("rnafold") == 2

    assert 0 in records
    assert 1 in records

    _expected_feature(records[0], 10)
    _expected_feature(records[1], 10)

    capr_tensor = records[0].per_base
    assert capr_tensor is not None
    torch.testing.assert_close(
        capr_tensor[0, :6],
        torch.tensor([0.1, 0.3, 0.5, 0.0, 0.2, 0.4], dtype=torch.float32),
    )
    torch.testing.assert_close(
        capr_tensor[1, 6:],
        torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32),
    )
    torch.testing.assert_close(
        records[1].per_base[2, 6:],
        torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32),
    )
