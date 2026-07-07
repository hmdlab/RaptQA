"""Context objects shared across training services."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, TYPE_CHECKING

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data.shared import SplitLoadResult

if TYPE_CHECKING:  # pragma: no cover
    from selex_rbm.data import RnaSeqBetaDataset
    from selex_rbm.training.services.annealing import TemperatureScheduleSpec
else:
    RnaSeqBetaDataset = Any  # type: ignore[assignment]
    TemperatureScheduleSpec = Any  # type: ignore[assignment]


@dataclass(slots=True)
class TrainingRunContext:
    """Runtime context materialised for modular trainer services."""

    device: torch.device
    dataset_ref: "RnaSeqBetaDataset"
    split: SplitLoadResult
    vram_guard: Any
    temperature_schedule: Optional["TemperatureScheduleSpec"] = None

    def snapshot(self) -> Dict[str, Any]:
        """Return a lightweight serialisable snapshot for telemetry hooks."""

        dataset_name = (
            getattr(self.dataset_ref, "identifier", None) or self.dataset_ref.__class__.__name__
        )
        return {
            "device": str(self.device),
            "dataset": dataset_name,
            "num_train": len(self.split.train_indices),
            "num_test": len(self.split.test_indices),
            "has_schedule": self.temperature_schedule is not None,
        }


@dataclass
class TrainingServicesContext:
    """Aggregates immutable configuration and runtime handles for services."""

    config: TrainingConfig
    device: torch.device
    metadata: Dict[str, Any] = field(default_factory=dict)
    dataset_cache: Optional[Any] = None
    sampler_state: Optional[Any] = None


__all__ = [
    "TrainingRunContext",
    "TrainingServicesContext",
]
