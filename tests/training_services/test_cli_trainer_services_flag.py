from __future__ import annotations

import pytest

from selex_rbm.cli import train as train_cli
from selex_rbm.config import TrainingConfig
from selex_rbm.training.config import apply_runtime_overrides
from selex_rbm import training as training_module


def test_train_parser_trainer_services_defaults_none() -> None:
    parser = train_cli._build_parser()
    args = parser.parse_args([])
    assert args.trainer_services is None


def test_train_parser_trainer_services_enable_disable() -> None:
    parser = train_cli._build_parser()
    args = parser.parse_args(["--trainer-services"])
    assert args.trainer_services is True
    parser = train_cli._build_parser()
    args = parser.parse_args(["--no-trainer-services"])
    assert args.trainer_services is False


def test_apply_runtime_overrides_sets_trainer_services() -> None:
    cfg = TrainingConfig()
    assert cfg.runtime.use_trainer_services is False
    apply_runtime_overrides(cfg, use_trainer_services=True)
    assert cfg.runtime.use_trainer_services is True
    apply_runtime_overrides(cfg, use_trainer_services=False)
    assert cfg.runtime.use_trainer_services is False


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ([], None),
        (["--trainer-services"], True),
        (["--no-trainer-services"], False),
    ],
)
def test_cli_main_propagates_trainer_services_override(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], expected: bool | None
) -> None:
    recorded: dict[str, object] = {}

    def fake_load_training_config(path: str | None) -> TrainingConfig:
        recorded["config_path"] = path
        return TrainingConfig()

    def fake_apply_runtime_overrides(cfg: TrainingConfig, **kwargs: object) -> TrainingConfig:
        recorded["use_trainer_services"] = kwargs.get("use_trainer_services")
        return cfg

    class DummyTrainer:
        def __init__(self, cfg: TrainingConfig) -> None:
            recorded["trainer_cfg"] = cfg

        def run(self) -> None:
            recorded["ran"] = True

    recorded["ran"] = False
    monkeypatch.setattr(train_cli, "load_training_config", fake_load_training_config)
    monkeypatch.setattr(train_cli, "apply_runtime_overrides", fake_apply_runtime_overrides)
    monkeypatch.setattr(training_module, "Trainer", DummyTrainer)

    exit_code = train_cli.main(arguments)
    assert exit_code == 0
    assert recorded["ran"] is True
    assert recorded.get("use_trainer_services") is expected
