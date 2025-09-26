"""Context objects shared across training services."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch

from selex_rbm.config import TrainingConfig


@dataclass
class TrainingServicesContext:
    """Aggregates immutable configuration and runtime handles for services."""

    config: TrainingConfig
    device: torch.device
    metadata: Dict[str, Any] = field(default_factory=dict)
    dataset_cache: Optional[Any] = None
    sampler_state: Optional[Any] = None

