"""Service-oriented training pipeline scaffolding."""

from __future__ import annotations

from .context import TrainingServicesContext
from .dataset import DatasetArtifacts, DatasetService
from .orchestrator import run_trainer_with_services

__all__ = [
    "TrainingServicesContext",
    "DatasetArtifacts",
    "DatasetService",
    "run_trainer_with_services",
]
