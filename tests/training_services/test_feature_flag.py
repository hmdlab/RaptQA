from __future__ import annotations

import os
from typing import Final

import pytest

from selex_rbm.config import TrainingConfig
from selex_rbm.training.engine import Trainer


_FLAG_ENV: Final = "SELEX_RBM_TRAINER_SERVICES"


def test_trainer_services_flag_invokes_services(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TrainingConfig()
    cfg.runtime.use_trainer_services = True
    trainer = Trainer(cfg)

    called = {}

    def _fake_run(config):  # pragma: no cover - simple test helper
        called["config"] = config

    monkeypatch.setattr(
        "selex_rbm.training.engine.run_trainer_with_services",
        _fake_run,
    )

    trainer.run()

    assert called.get("config") is trainer.config


def test_trainer_services_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TrainingConfig()
    trainer = Trainer(cfg)

    monkeypatch.setenv(_FLAG_ENV, "1")

    called = {}

    def _fake_run(config):  # pragma: no cover - simple test helper
        called["config"] = config

    monkeypatch.setattr(
        "selex_rbm.training.engine.run_trainer_with_services",
        _fake_run,
    )

    trainer.run()

    assert called.get("config") is trainer.config

    monkeypatch.delenv(_FLAG_ENV, raising=False)


def test_trainer_services_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_FLAG_ENV, raising=False)
    cfg = TrainingConfig()
    trainer = Trainer(cfg)

    assert not trainer._should_use_services()
