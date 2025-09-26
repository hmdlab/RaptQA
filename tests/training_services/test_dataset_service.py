from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetService


def _toy_data_dir() -> Path:
    return (
        Path(__file__).resolve().parent.parent.parent
        / "data"
        / "toy_data_10"
        / "processed"
        / "counts"
    )


def test_dataset_service_produces_expected_artifacts() -> None:
    cfg = TrainingConfig()
    cfg.data.data_dir = str(_toy_data_dir())
    cfg.main.batch_size = 128
    cfg.main.use_gpu_sampling = False
    cfg.data.test_fraction = 0.2

    resolved = resolve_training_config(cfg)
    split_path = Path(resolved.data.split_file)
    split_existed = split_path.exists()
    context = TrainingServicesContext(config=resolved, device=torch.device("cpu"))

    service = DatasetService(resolved)
    try:
        artifacts = service.build(context)

        assert len(artifacts.train_indices) + len(artifacts.test_indices) == len(artifacts.dataset)
        assert artifacts.train_eval_loader is not None
        assert artifacts.test_eval_loader is not None
        assert artifacts.use_gpu_sampling is False
        assert artifacts.gpu_sampling is None
        assert artifacts.D == artifacts.dataset.get_mode_length()
        assert artifacts.num_betas == artifacts.dataset.get_num_betas()
    finally:
        if not split_existed and split_path.exists():
            split_path.unlink()
