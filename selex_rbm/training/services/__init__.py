"""Internal integration harness for service-oriented training components."""

from __future__ import annotations

from .annealing import TemperatureScheduleSpec
from .context import TrainingRunContext, TrainingServicesContext
from .dataset import DatasetArtifacts, DatasetService
from .diagnostics import DiagnosticsService
from .main_loop import MainLoopService
from .pretrain import PretrainResult, PretrainService
from .orchestrator import run_trainer_with_services
from .registry import ServiceRegistry
from .resource_guard import (
    ChunkedCountsBuilder,
    VRAMDecision,
    VRAMGuardConfig,
    VRAMResourceGuard,
    append_vram_decision_record,
)
from .sampler import SamplerArtifacts, SamplerService
from .single_beta import SingleBetaConfig, SingleBetaWorkflowAdapter, write_single_beta_summary

__all__ = [
    "TemperatureScheduleSpec",
    "TrainingRunContext",
    "TrainingServicesContext",
    "DatasetArtifacts",
    "DatasetService",
    "DiagnosticsService",
    "MainLoopService",
    "PretrainService",
    "PretrainResult",
    "ServiceRegistry",
    "ChunkedCountsBuilder",
    "VRAMResourceGuard",
    "run_trainer_with_services",
    "VRAMDecision",
    "VRAMGuardConfig",
    "append_vram_decision_record",
    "SamplerArtifacts",
    "SamplerService",
    "SingleBetaConfig",
    "SingleBetaWorkflowAdapter",
    "write_single_beta_summary",
]
