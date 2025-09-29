"""Shared training run IO helpers for legacy and services pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from selex_rbm.config import TrainingConfig
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.checkpointing import CheckpointManager
from selex_rbm.training.logging import ExperimentLogger
from selex_rbm.training.metadata import persist_run_metadata


@dataclass(frozen=True)
class TrainingRunIO:
    """Container for filesystem/logging helpers used during training."""

    artifact_manager: ArtifactManager
    checkpoint_manager: CheckpointManager
    experiment_logger: ExperimentLogger
    output_dir: Path


def create_training_run_io(config: TrainingConfig, output_dir: Path) -> TrainingRunIO:
    """Create IO helpers for a training run, persisting resolved metadata."""

    artifact_manager = ArtifactManager.from_path(output_dir)
    persist_run_metadata(artifact_manager.base_dir, config, config.runtime.device or "")
    checkpoint_manager = CheckpointManager(artifact_manager.base_dir)
    experiment_logger = ExperimentLogger(artifact_manager.base_dir)
    return TrainingRunIO(
        artifact_manager=artifact_manager,
        checkpoint_manager=checkpoint_manager,
        experiment_logger=experiment_logger,
        output_dir=artifact_manager.base_dir,
    )


__all__ = ["TrainingRunIO", "create_training_run_io"]
