from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetService
from selex_rbm.training.services.sampler import SamplerService


def _toy_counts_dir() -> Path:
    return (
        Path(__file__).resolve().parent.parent.parent
        / "data"
        / "toy_data_10"
        / "processed"
        / "counts"
    )


def test_sampler_service_step_returns_metadata() -> None:
    cfg = TrainingConfig()
    cfg.data.data_dir = str(_toy_counts_dir())
    cfg.main.batch_size = 64
    cfg.main.use_gpu_sampling = False
    cfg.runtime.device = "cpu"

    resolved = resolve_training_config(cfg)
    context = TrainingServicesContext(config=resolved, device=torch.device("cpu"))

    dataset_service = DatasetService(resolved)
    split_path = Path(resolved.data.split_file)
    split_existed = split_path.exists()
    try:
        artifacts = dataset_service.build(context)

        sampler_service = SamplerService(resolved)
        sampler_artifacts = sampler_service.prepare(context, artifacts)
        assert sampler_artifacts.sampling_resources is not None

        dummy_batch = torch.zeros(1, artifacts.D, artifacts.Q)
        result = sampler_service.step(context, dummy_batch)

        assert result.v_pos is dummy_batch
        assert result.metadata is not None
        assert "use_gpu_sampling" in result.metadata
        assert context.metadata.get("sampler", {}).get("use_gpu_sampling") == result.metadata["use_gpu_sampling"]
    finally:
        if not split_existed and split_path.exists():
            split_path.unlink()
