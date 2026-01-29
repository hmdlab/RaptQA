from __future__ import annotations

from typing import Any, Dict

import pytest

from selex_rbm.cli import train as train_cli
from selex_rbm import training as training_module


class _DummyTrainer:
    def __init__(self, cfg) -> None:
        self.config = cfg
        self.run_called = False

    def run(self) -> None:  # pragma: no cover - trivial
        self.run_called = True


@pytest.mark.parametrize(
    "args,expected",  # type: ignore[var-annotated]
    [
        (
            [
                "--single-beta",
                "roundA",
                "--annealing-schedule",
                "mode=linear,start=1.0,end=0.1,steps=3",
                "--vram-threshold",
                "2048",
            ],
            {
                "single_beta_round": "roundA",
                "vram_threshold_mib": 2048,
                "annealing": {
                    "mode": "linear",
                    "start": 1.0,
                    "end": 0.1,
                    "steps": 3,
                },
            },
        )
    ],
)
def test_train_cli_overrides(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: Dict[str, Any]
) -> None:
    captured: Dict[str, Any] = {}

    def _fake_trainer(cfg):
        captured["config"] = cfg
        return _DummyTrainer(cfg)

    monkeypatch.setattr(training_module, "Trainer", _fake_trainer)

    exit_code = train_cli.main(args)
    assert exit_code == 0
    cfg = captured["config"]
    runtime = cfg.runtime
    assert runtime.single_beta is not None
    assert runtime.single_beta.round_id == expected["single_beta_round"]
    assert runtime.vram_guard is not None
    assert runtime.vram_guard.threshold_mib == expected["vram_threshold_mib"]
    assert runtime.annealing_schedule is not None
    assert runtime.annealing_schedule.mode == expected["annealing"]["mode"]
    assert runtime.annealing_schedule.start == pytest.approx(expected["annealing"]["start"])
    assert runtime.annealing_schedule.end == pytest.approx(expected["annealing"]["end"])
    assert runtime.annealing_schedule.steps == expected["annealing"]["steps"]
