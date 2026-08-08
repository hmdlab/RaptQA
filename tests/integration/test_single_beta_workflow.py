from __future__ import annotations

import json
from pathlib import Path

import pytest

from selex_rbm.config import load_training_config
from selex_rbm.training.services import run_trainer_with_services


def test_single_beta_workflow_runs_with_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_training_config("config/tests/toy_single_beta.toml")
    cfg.runtime.device = "cpu"
    cfg.runtime.use_trainer_services = True

    result_root = tmp_path / "Result_R6"
    checkpoint_dir = result_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "single_beta_epoch_0.pth").write_text("stub")

    import selex_rbm.training.services.orchestrator as orchestrator

    def _stub_eval(cfg):
        out_dir = cfg.output_dir or (result_root / "single_beta" / "eval")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics_summary.csv").write_text("metric,value\n")
        return out_dir

    def _stub_sampling(cfg):
        out_dir = cfg.output_dir or (result_root / "single_beta" / "samples")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "samples.csv").write_text("seq,count\n")
        return out_dir

    def _stub_qubo(cfg):
        out_dir = cfg.output_dir or (result_root / "single_beta" / "qubo")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "qubo_results.json").write_text("{}\n")
        return out_dir

    monkeypatch.setattr(orchestrator, "_run_single_beta_eval", _stub_eval)
    monkeypatch.setattr(orchestrator, "_run_single_beta_sampling", _stub_sampling)
    monkeypatch.setattr(orchestrator, "_run_single_beta_qubo", _stub_qubo)

    run_trainer_with_services(cfg, output_dir=tmp_path)

    summary_path = result_root / "single_beta" / "single_beta_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["round_id"] == "R6"
    assert set(summary["metrics"]) == {"train", "eval", "sample", "qubo"}
    for stage in ("train", "eval", "sample", "qubo"):
        assert summary["metrics"][stage]["status"] == "completed"
