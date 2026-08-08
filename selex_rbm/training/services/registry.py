"""Service registry utilities for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .dataset import DatasetService
    from .diagnostics import DiagnosticsService
    from .main_loop import MainLoopService
    from .pretrain import PretrainService
    from .sampler import SamplerService
else:
    DatasetService = Any  # type: ignore[assignment]
    DiagnosticsService = Any  # type: ignore[assignment]
    MainLoopService = Any  # type: ignore[assignment]
    PretrainService = Any  # type: ignore[assignment]
    SamplerService = Any  # type: ignore[assignment]


@dataclass(slots=True)
class ServiceRegistry:
    """Collect service instances for telemetry and dependency wiring."""

    dataset: DatasetService
    sampler: SamplerService
    main_loop: MainLoopService
    diagnostics: DiagnosticsService
    pretrain: Optional[PretrainService] = None

    def snapshot(self) -> Dict[str, Optional[str]]:
        return {
            "dataset": self._class_name(self.dataset),
            "sampler": self._class_name(self.sampler),
            "main_loop": self._class_name(self.main_loop),
            "diagnostics": self._class_name(self.diagnostics),
            "pretrain": self._class_name(self.pretrain) if self.pretrain else None,
        }

    @staticmethod
    def _class_name(obj: Any) -> Optional[str]:
        if obj is None:
            return None
        return obj.__class__.__name__


__all__ = ["ServiceRegistry"]
