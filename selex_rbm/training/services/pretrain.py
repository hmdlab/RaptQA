"""Pretrain service scaffolding for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from selex_rbm.config import TrainingConfig
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts


@dataclass(slots=True)
class PretrainResult:
    """Outcome of a (possibly skipped) pretrain stage."""

    executed: bool
    epochs: int
    checkpoint_path: Optional[Path] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "executed": self.executed,
            "epochs": self.epochs,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "metadata": self.metadata,
        }


class PretrainService:
    """Placeholder implementation until the modular pretrain loop is wired in."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def maybe_run(
        self,
        context: TrainingServicesContext,
        dataset_artifacts: DatasetArtifacts,
    ) -> PretrainResult:
        """Execute optional pretrain stages.

        The current scaffolding does not perform work; it returns metadata so the
        orchestrator can surface telemetry. Concrete logic will arrive with
        Objective A Phase 2.
        """

        context.metadata.setdefault("pretrain", {})
        context.metadata["pretrain"]["status"] = "skipped"
        return PretrainResult(executed=False, epochs=0)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "class": self.__class__.__name__,
            "config": {
                "pretrain_epochs": getattr(self.config.pretrain, "epochs", None),
                "use_pretrain": bool(getattr(self.config.pretrain, "epochs", 0)),
            },
        }


__all__ = ["PretrainResult", "PretrainService"]
