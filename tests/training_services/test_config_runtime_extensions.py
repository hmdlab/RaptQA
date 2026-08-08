from __future__ import annotations

import pytest

from selex_rbm.config import TrainingConfig
from selex_rbm.training.config import resolve_training_config


def test_training_config_parses_runtime_sections() -> None:
    payload = {
        "runtime": {
            "use_trainer_services": True,
            "vram_guard": {
                "threshold_mib": 8192,
                "soft_margin_mib": 4096,
                "fallback": "cpu",
                "retry": 3,
            },
            "annealing_schedule": {
                "mode": "linear",
                "start": 1.0,
                "end": 0.1,
                "steps": 5,
            },
            "single_beta": {
                "round_id": "roundA",
                "input_counts_path": "/tmp/counts",
                "output_suffix": "roundA",
                "inherit_eval": True,
            },
        }
    }
    cfg = TrainingConfig.from_dict(payload)
    assert cfg.runtime.vram_guard is not None
    assert cfg.runtime.vram_guard.threshold_mib == 8192
    assert cfg.runtime.annealing_schedule is not None
    assert cfg.runtime.annealing_schedule.mode == "linear"
    assert cfg.runtime.single_beta is not None
    assert cfg.runtime.single_beta.round_id == "roundA"


def test_resolve_training_config_rejects_invalid_guard() -> None:
    cfg = TrainingConfig.from_dict(
        {
            "runtime": {
                "vram_guard": {
                    "threshold_mib": 0,
                }
            }
        }
    )
    with pytest.raises(ValueError):
        resolve_training_config(cfg)
