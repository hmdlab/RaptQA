"""Entry point for the service-based training orchestrator."""

from __future__ import annotations

import textwrap

from selex_rbm.config import TrainingConfig


def run_trainer_with_services(config: TrainingConfig) -> None:
    """Placeholder implementation for the modular trainer path.

    This function will delegate to the service orchestration once the
    Dataset/Sampler/MainLoop services are fully extracted.
    """

    message = textwrap.dedent(
        """
        Trainer services mode is not yet implemented. Leave
        `runtime.use_trainer_services` unset/false until Objective A merges
        the service orchestrator. Refer to docs/rfcs/training_services_rfc.md
        for the rollout timeline.
        """
    ).strip()
    raise NotImplementedError(message)

