from __future__ import annotations

from pathlib import Path

from selex_rbm.config import TrainingConfig
from selex_rbm.training.run_io import create_training_run_io


def test_create_training_run_io_persists_metadata(tmp_path: Path) -> None:
    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False
    output_dir = tmp_path / "Result_test"

    run_io = create_training_run_io(cfg, output_dir)

    assert run_io.output_dir == output_dir
    assert run_io.artifact_manager.base_dir == output_dir
    assert run_io.checkpoint_manager.output_dir == output_dir
    assert run_io.experiment_logger.root_dir == output_dir
    assert (output_dir / "run_metadata.json").exists()
    assert (output_dir / "config_resolved.toml").exists()
