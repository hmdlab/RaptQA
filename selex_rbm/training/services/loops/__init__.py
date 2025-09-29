"""Reusable training loop helpers for the modular services pipeline."""

from __future__ import annotations

from selex_rbm.config import TrainingConfig
from selex_rbm.training.run_io import TrainingRunIO
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.sampler import SamplerArtifacts


def execute_training_run(
    config: TrainingConfig,
    services_context: TrainingServicesContext,
    dataset_artifacts: DatasetArtifacts,
    sampler_artifacts: SamplerArtifacts,
    run_io: TrainingRunIO,
    diagnostics: DiagnosticsService,
) -> dict:
    """Execute the trainer using preassembled service artefacts."""

    from selex_rbm.training.engine import Trainer  # local import to avoid cycle

    trainer = Trainer(config)
    summary = trainer.run_with_services(
        services_context=services_context,
        dataset_artifacts=dataset_artifacts,
        sampler_artifacts=sampler_artifacts,
        run_io=run_io,
        diagnostics=diagnostics,
    )
    return summary or {}


__all__ = ["execute_training_run"]
