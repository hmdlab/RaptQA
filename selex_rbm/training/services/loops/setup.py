"""Shared setup helpers for the internal training-services harness."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Type

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.training.run_io import TrainingRunIO, create_training_run_io
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts, DatasetService
from selex_rbm.training.services.sampler import SamplerArtifacts, SamplerService


def ensure_services_context(
    config: TrainingConfig,
    device: torch.device,
    *,
    existing: Optional[TrainingServicesContext] = None,
) -> TrainingServicesContext:
    """Return an existing services context or create a new one."""

    if existing is not None:
        return existing
    return TrainingServicesContext(config=config, device=device)


def ensure_dataset_artifacts(
    config: TrainingConfig,
    services_context: TrainingServicesContext,
    *,
    existing: Optional[DatasetArtifacts] = None,
    dataset_service_cls: Type[DatasetService] = DatasetService,
) -> DatasetArtifacts:
    """Return dataset artefacts, building them when not provided."""

    if existing is not None:
        return existing
    service = dataset_service_cls(config)
    return service.build(services_context)


def ensure_sampler_artifacts(
    config: TrainingConfig,
    services_context: TrainingServicesContext,
    dataset_artifacts: DatasetArtifacts,
    *,
    existing: Optional[SamplerArtifacts] = None,
    sampler_service_cls: Type[SamplerService] = SamplerService,
) -> SamplerArtifacts:
    """Return sampler artefacts, preparing them when not provided."""

    if existing is not None:
        return existing
    service = sampler_service_cls(config)
    return service.prepare(services_context, dataset_artifacts)


def ensure_training_run_io(
    config: TrainingConfig,
    output_dir: Path,
    *,
    existing: Optional[TrainingRunIO] = None,
) -> TrainingRunIO:
    """Return run IO helpers, creating them when missing."""

    if existing is not None:
        return existing
    return create_training_run_io(config, output_dir)


__all__ = [
    "ensure_dataset_artifacts",
    "ensure_sampler_artifacts",
    "ensure_services_context",
    "ensure_training_run_io",
]
