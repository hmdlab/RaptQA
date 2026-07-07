from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetService


class _CallTracker:
    def __init__(self) -> None:
        self.called = False

    def wrap(self, func):
        def _wrapper(*args, **kwargs):
            self.called = True
            return func(*args, **kwargs)

        return _wrapper


def _toy_data_dir() -> Path:
    return (
        Path(__file__).resolve().parent.parent.parent
        / "selex_data"
        / "toy_data_10"
        / "processed"
        / "counts"
    )


def test_dataset_service_produces_expected_artifacts(monkeypatch) -> None:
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
    from selex_rbm.data import shared as shared_utils

    tracker = _CallTracker()
    monkeypatch.setattr(
        shared_utils,
        "load_or_prepare_split",
        tracker.wrap(shared_utils.load_or_prepare_split),
    )
    try:
        artifacts = service.build(context)

        assert len(artifacts.train_indices) + len(artifacts.test_indices) == len(artifacts.dataset)
        assert artifacts.D == artifacts.dataset.get_mode_length()
        assert artifacts.num_betas == artifacts.dataset.get_num_betas()
        assert artifacts.train_sequences
        assert artifacts.test_sequences
        assert tracker.called
        assert artifacts.counts_bundle is not None
        assert artifacts.counts_decision is not None
        assert artifacts.train_counts_map is not None
        assert artifacts.test_counts_map is not None
        assert artifacts.train_counts_map.shape == artifacts.counts_bundle.counts.shape
        assert artifacts.test_counts_map.shape == artifacts.counts_bundle.counts.shape
        assert sum(artifacts.round_weight_train) > 0
        assert sum(artifacts.round_weight_test) > 0
    finally:
        if not split_existed and split_path.exists():
            split_path.unlink()
