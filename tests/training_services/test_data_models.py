from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import pytest
import torch

from selex_rbm.data import SplitMetadata
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.training.services.annealing import TemperatureScheduleSpec
from selex_rbm.training.services.context import TrainingRunContext
from selex_rbm.training.services.resource_guard import (
    VRAMDecision,
    VRAMGuardConfig,
)
from selex_rbm.training.services.single_beta import SingleBetaConfig


class _DummyDataset:
    def __init__(self, identifier: str) -> None:
        self.identifier = identifier


class _DummyGuard:
    def __init__(self, name: str) -> None:
        self.name = name


@pytest.fixture()
def sample_split() -> SplitLoadResult:
    metadata = SplitMetadata(
        seed=123,
        created_at="2025-09-01T00:00:00Z",
        dataset_dir="/tmp/data",
        dataset_files=["train.csv", "test.csv"],
        num_train=10,
        num_test=5,
        split_fraction=0.33,
        version=1,
    )
    report = ValidationReport(
        passed=True,
        warnings=[],
        summary={"notes": "ok"},
    )
    return SplitLoadResult(
        train_indices=[0, 1, 2],
        test_indices=[3, 4],
        metadata=metadata,
        report=report,
    )


def test_temperature_schedule_linear_from_config() -> None:
    spec = TemperatureScheduleSpec.from_config(
        {
            "mode": "linear",
            "start": 1.0,
            "end": 0.1,
            "steps": 5,
        }
    )
    assert spec.mode == "linear"
    values = spec.values_sequence()
    assert len(values) == 5
    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.1)
    assert values[1] < values[0]


def test_temperature_schedule_exponential_sequence() -> None:
    spec = TemperatureScheduleSpec.from_config(
        {
            "mode": "exponential",
            "start": 1.0,
            "end": 0.01,
            "steps": 3,
        }
    )
    values = spec.values_sequence()
    assert len(values) == 3
    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.01)
    ratio = values[1] / values[0]
    assert math.isclose(ratio, values[2] / values[1])


def test_temperature_schedule_list_mode_requires_matching_lengths() -> None:
    with pytest.raises(ValueError, match="list mode requires"):
        TemperatureScheduleSpec.from_config(
            {
                "mode": "list",
                "values": [1.0, 0.5, 0.25],
                "steps": 2,
            }
        )


def test_temperature_schedule_requires_end_for_linear() -> None:
    with pytest.raises(ValueError, match="end value"):
        TemperatureScheduleSpec.from_config(
            {
                "mode": "linear",
                "start": 1.0,
                "steps": 4,
            }
        )


def test_vram_guard_config_validation() -> None:
    with pytest.raises(ValueError, match="threshold_mib"):
        VRAMGuardConfig(threshold_mib=0, soft_margin_mib=256, retry=1, fallback="cpu")

    with pytest.raises(ValueError, match="soft_margin"):
        VRAMGuardConfig(threshold_mib=512, soft_margin_mib=-1, retry=1, fallback="cpu")

    cfg = VRAMGuardConfig(threshold_mib=512, soft_margin_mib=128, retry=2, fallback="cpu")
    assert cfg.threshold_mib == 512
    assert cfg.soft_margin_mib == 128
    assert cfg.retry == 2
    assert cfg.fallback == "cpu"


def test_vram_decision_to_dict_roundtrips() -> None:
    decision = VRAMDecision(
        status="chunked",
        chunk_size=2048,
        reason="soft limit",
        telemetry={"free_mib": 512, "required_mib": 640},
    )
    payload = decision.to_dict()
    assert payload["status"] == "chunked"
    assert payload["chunk_size"] == 2048
    assert payload["reason"] == "soft limit"
    assert payload["telemetry"]["free_mib"] == 512


def test_training_run_context_holds_references(sample_split: SplitLoadResult) -> None:
    dataset = _DummyDataset("toy")
    guard = _DummyGuard("guard")
    schedule = TemperatureScheduleSpec(
        mode="list", start=0.0, end=0.0, steps=2, values=[1.0, 0.5], clamp=False
    )
    context = TrainingRunContext(
        device=torch.device("cpu"),
        dataset_ref=dataset,  # type: ignore[arg-type]
        split=sample_split,
        vram_guard=guard,  # type: ignore[arg-type]
        temperature_schedule=schedule,
    )
    assert context.dataset_ref is dataset
    assert context.split is sample_split
    assert context.temperature_schedule is schedule
    assert context.snapshot()["device"] == "cpu"


def test_single_beta_config_validation(tmp_path: Path) -> None:
    input_dir = tmp_path / "counts"
    input_dir.mkdir()
    cfg = SingleBetaConfig(
        round_id="round1",
        input_counts_path=input_dir,
        output_suffix="round1",
        inherit_eval=True,
    )
    assert cfg.round_id == "round1"
    assert cfg.input_counts_path == input_dir
    assert cfg.output_suffix == "round1"

    with pytest.raises(ValueError, match="round_id"):
        SingleBetaConfig(
            round_id="",
            input_counts_path=input_dir,
            output_suffix="round1",
            inherit_eval=False,
        )

    with pytest.raises(ValueError, match="input_counts_path"):
        SingleBetaConfig(
            round_id="r",
            input_counts_path=input_dir / "missing",
            output_suffix="r",
            inherit_eval=False,
        )


@dataclass
class _MutableSummary:
    round_id: str
    metrics: Dict[str, Any]


def test_single_beta_summary_serialisation(tmp_path: Path) -> None:
    from selex_rbm.training.services.single_beta import write_single_beta_summary

    output_dir = tmp_path / "Result_test"
    output_dir.mkdir()
    summary = _MutableSummary(round_id="round2", metrics={"loss": 1.23, "epochs": 5})

    json_path, markdown_path = write_single_beta_summary(
        output_dir,
        summary_data={
            "run_id": "test-run",
            "round_id": summary.round_id,
            "metrics": summary.metrics,
            "notes": "ok",
        },
    )

    assert json_path.exists()
    assert markdown_path.exists()

    json_payload = json_path.read_text(encoding="utf-8")
    assert '"run_id": "test-run"' in json_payload

    markdown_payload = markdown_path.read_text(encoding="utf-8")
    assert "round2" in markdown_payload
    assert "loss" in markdown_payload


__all__ = [
    "sample_split",
]
