from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.annealer.run_annealer_sampling as runner
from selex_rbm.qubo.config import QuboRunConfig, SolverConfig


@pytest.fixture()
def base_cfg(tmp_path: Path) -> QuboRunConfig:
    return QuboRunConfig(
        data_dir=tmp_path,
        checkpoint_dir=tmp_path,
        epoch=0,
        solver=SolverConfig(mode="sqbm"),
    )


def test_run_for_modes_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base_cfg: QuboRunConfig
) -> None:
    def fake_run(cfg: QuboRunConfig) -> Path:
        out_dir = cfg.output_dir
        assert out_dir is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        # Simulate solver output
        (out_dir / "marker.txt").write_text("ok", encoding="utf-8")
        return out_dir

    monkeypatch.setattr(runner, "run_from_config", fake_run)

    output_root = tmp_path / "outputs"
    results = runner._run_for_modes(
        base_cfg,
        ["sqbm"],
        output_root,
        top_k=5,
        num_solves=5,
        timeout_ms=2000,
    )

    summary_path = output_root / "annealer_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))

    assert len(results) == 1
    assert results[0]["status"] == "success"
    assert results[0]["mode"] == "sqbm"
    assert payload["runs"][0]["status"] == "success"


def test_run_for_modes_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base_cfg: QuboRunConfig
) -> None:
    class Boom(RuntimeError):
        pass

    def fake_run(cfg: QuboRunConfig) -> Path:
        raise Boom("401 Unauthorized")

    monkeypatch.setattr(runner, "run_from_config", fake_run)

    output_root = tmp_path / "outputs"
    results = runner._run_for_modes(
        base_cfg,
        ["fujitsu-da4"],
        output_root,
        top_k=None,
        num_solves=None,
        timeout_ms=None,
    )

    assert len(results) == 1
    failure = results[0]
    assert failure["status"] == "error"
    assert "401 Unauthorized" in failure["error"]

    summary_payload = json.loads(
        (output_root / "annealer_summary.json").read_text(encoding="utf-8")
    )
    assert summary_payload["runs"][0]["status"] == "error"


def test_main_propagates_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base_cfg: QuboRunConfig
) -> None:
    config_path = tmp_path / "qubo.toml"
    config_path.write_text("", encoding="utf-8")

    def fake_load(path: str) -> QuboRunConfig:
        assert path == str(config_path)
        return base_cfg

    def fake_run(cfg: QuboRunConfig) -> Path:
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "load_qubo_config", fake_load)
    monkeypatch.setattr(runner, "run_from_config", fake_run)

    output_root = tmp_path / "outputs"
    exit_code = runner.main(
        [
            "--config",
            str(config_path),
            "--output-root",
            str(output_root),
            "--solver-modes",
            "sqbm",
        ]
    )

    assert exit_code == 1
    summary_payload = json.loads(
        (output_root / "annealer_summary.json").read_text(encoding="utf-8")
    )
    assert summary_payload["runs"][0]["status"] == "error"


def test_main_ignore_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base_cfg: QuboRunConfig
) -> None:
    config_path = tmp_path / "qubo.toml"
    config_path.write_text("", encoding="utf-8")

    def fake_load(path: str) -> QuboRunConfig:
        return base_cfg

    def fake_run(cfg: QuboRunConfig) -> Path:
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "load_qubo_config", fake_load)
    monkeypatch.setattr(runner, "run_from_config", fake_run)

    output_root = tmp_path / "outputs"
    exit_code = runner.main(
        [
            "--config",
            str(config_path),
            "--output-root",
            str(output_root),
            "--solver-modes",
            "sqbm",
            "--ignore-failures",
        ]
    )

    assert exit_code == 0
