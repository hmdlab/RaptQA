"""Dataset service scaffolding for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from selex_rbm.config import TrainingConfig
from selex_rbm.training.services.context import TrainingServicesContext


@dataclass
class DatasetArtifacts:
    """Placeholder for dataset-related artefacts used by downstream services."""

    train_loader: Optional[object] = None
    test_loader: Optional[object] = None
    sampling_loader: Optional[object] = None


class DatasetService:
    """Prepare dataset resources for the service-based trainer path."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def build(self, context: TrainingServicesContext) -> DatasetArtifacts:
        """Construct dataset artefacts.

        The implementation will be populated during Objective A once the
        legacy logic from `training.engine` is extracted.
        """

        raise NotImplementedError(
            "DatasetService.build is not yet implemented; keep \n"
            "`config.runtime.use_trainer_services` disabled until Objective A"
            " extraction completes."
        )

