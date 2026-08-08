from __future__ import annotations

from pathlib import Path

import pytest

from selex_rbm.cli import eval as eval_cli
from selex_rbm.eval import EvalRunConfig


def _run_with_args(monkeypatch, tmp_path: Path, extra_args: list[str]) -> EvalRunConfig:
    base_cfg = EvalRunConfig(
        data_dir=tmp_path / "data",
        checkpoint_dir=tmp_path / "checkpoints",
        epoch=1,
        read_count_threshold=5,
    )
    captured: dict[str, EvalRunConfig] = {}
    monkeypatch.setattr(eval_cli, "load_eval_config", lambda path: base_cfg)

    def _fake_run(cfg: EvalRunConfig) -> Path:
        captured["config"] = cfg
        return tmp_path

    monkeypatch.setattr(eval_cli, "run_from_config", _fake_run)
    args = ["--config", str(tmp_path / "eval.toml"), *extra_args]
    assert eval_cli.main(args) == 0
    return captured["config"]


def test_read_count_threshold_cli_selects_threshold_cohort(monkeypatch, tmp_path: Path) -> None:
    config = _run_with_args(monkeypatch, tmp_path, ["--read-count-threshold", "10"])

    assert config.read_count_threshold == 10


def test_top_n_cli_switches_reference_config_to_auxiliary_top_n(
    monkeypatch, tmp_path: Path
) -> None:
    config = _run_with_args(monkeypatch, tmp_path, ["--top-n", "200"])

    assert config.top_n == 200
    assert config.read_count_threshold is None


def test_cli_rejects_two_cohort_selectors(monkeypatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc_info:
        _run_with_args(
            monkeypatch,
            tmp_path,
            ["--top-n", "200", "--read-count-threshold", "5"],
        )

    assert exc_info.value.code == 2
