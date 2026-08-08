from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetService
from selex_rbm.training.services.sampler import SamplerService


def _toy_data_dir() -> Path:
    return (
        Path(__file__).resolve().parent.parent.parent
        / "selex_data"
        / "toy_data_10"
        / "processed"
        / "counts"
    )


def test_sampler_service_prepares_resources_cpu_only() -> None:
    cfg = TrainingConfig()
    cfg.data.data_dir = str(_toy_data_dir())
    cfg.main.batch_size = 64
    cfg.main.use_gpu_sampling = False

    resolved = resolve_training_config(cfg)
    split_path = Path(resolved.data.split_file)
    split_existed = split_path.exists()
    context = TrainingServicesContext(config=resolved, device=torch.device("cpu"))

    dataset_service = DatasetService(resolved)
    sampler_service = SamplerService(resolved)

    try:
        dataset_artifacts = dataset_service.build(context)
        sampler_artifacts = sampler_service.prepare(context, dataset_artifacts)

        assert sampler_artifacts.use_gpu_sampling is False
        assert sampler_artifacts.train_eval_loader is not None
        assert sampler_artifacts.test_eval_loader is not None
        assert sampler_artifacts.gpu_sampling is None
        assert sampler_artifacts.train_weights.shape[0] == len(dataset_artifacts.train_indices)
        assert sampler_artifacts.test_weights.shape[0] == len(dataset_artifacts.test_indices)
    finally:
        if not split_existed and split_path.exists():
            split_path.unlink()
