"""Sampler service scaffolding for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from selex_rbm.config import TrainingConfig
from selex_rbm.training.services.context import TrainingServicesContext


@dataclass
class SamplerResult:
    """Placeholder result for sampler invocations."""

    v_pos: Optional[object] = None
    v_neg: Optional[object] = None
    metadata: Optional[dict] = None


class SamplerService:
    """Drive contrastive divergence / Gibbs steps for the modular trainer."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def step(self, context: TrainingServicesContext, batch: object) -> SamplerResult:
        """Perform one sampler step.

        The implementation will be ported from `training.sampling` during
        Objective C after the services scaffolding matures.
        """

        raise NotImplementedError(
            "SamplerService.step is not yet implemented; keep \n"
            "`config.runtime.use_trainer_services` disabled until Objective A"
            " extraction completes."
        )

