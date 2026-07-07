from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from selex_rbm.config import TrainingConfig
from selex_rbm.training.engine import Trainer


@pytest.fixture()
def toy_training_config(tmp_path: Path) -> TrainingConfig:
    source = Path(__file__).resolve().parents[2] / "selex_data" / "toy_data_10"
    target = tmp_path / "toy_data_10"
    shutil.copytree(source, target)

    data_dir = target / "processed" / "csv"

    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"
    cfg.runtime.use_trainer_services = False
    cfg.runtime.save_config_copy = False

    cfg.data.data_dir = str(data_dir)
    cfg.data.test_fraction = 0.2
    cfg.data.split_seed = 42

    cfg.pretrain.enable_E = False
    cfg.pretrain.enable_G = False
    cfg.pretrain.epochs_E = 0
    cfg.pretrain.epochs_G = 0

    cfg.main.epochs = 1
    cfg.main.use_gpu_sampling = False
    cfg.main.batch_size = 8
    cfg.main.samples_per_round = 16
    cfg.main.samples_for_distribution = 16
    cfg.main.light_interval = 1
    cfg.main.heavy_interval = 1
    cfg.main.enable_heavy_logging = False

    return cfg


def test_trainer_legacy_summary_contains_epoch_metrics(toy_training_config: TrainingConfig) -> None:
    trainer = Trainer(toy_training_config)

    summary = trainer._run_legacy()  # Characterization test for legacy flow

    assert summary["epochs_requested"] == toy_training_config.main.epochs
    assert summary["epochs_completed"] == toy_training_config.main.epochs
    assert summary["result_dir"]
    epoch_metrics = summary["epoch_metrics"]
    assert len(epoch_metrics) == toy_training_config.main.epochs
    final_metrics = summary["final_epoch_metrics"]
    assert final_metrics["epoch_index"] == toy_training_config.main.epochs - 1
    assert final_metrics["train_loss"] == pytest.approx(final_metrics["loss_estimate"])
    result_path = Path(summary["result_dir"]).resolve()
    assert result_path.exists()
    metrics_path = result_path / "training_curves_epoch_0.png"
    assert metrics_path.exists()
