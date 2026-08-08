from __future__ import annotations

from selex_rbm.cli import train as train_cli
from selex_rbm import training as training_module


class _DummyTrainer:
    def __init__(self, cfg) -> None:
        self.config = cfg
        self.run_called = False

    def run(self) -> None:  # pragma: no cover - trivial
        self.run_called = True


def test_train_cli_applies_supported_runtime_overrides(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def _fake_trainer(cfg):
        captured["config"] = cfg
        return _DummyTrainer(cfg)

    monkeypatch.setattr(training_module, "Trainer", _fake_trainer)

    exit_code = train_cli.main(["--resume", "--device", "cpu", "--seed", "42", "--no-config-copy"])
    assert exit_code == 0
    cfg = captured["config"]
    runtime = cfg.runtime  # type: ignore[union-attr]
    assert runtime.resume is True
    assert runtime.device == "cpu"
    assert runtime.seed == 42
    assert runtime.save_config_copy is False
