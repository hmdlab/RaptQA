"""Sampling helpers for SELEX RBM models."""

from __future__ import annotations

from pathlib import Path

from .annealing import AnnealingSchedule, default_schedule, simulated_annealing_samples
from .compare import (
    SamplingComparison,
    compare_top_sequences,
    load_reference_counts,
    load_top_sequences,
)
from .config import SampleRunConfig, load_sample_config, serialise_sample_config
from .engine import SamplingEngine, SamplingResult


def run_from_config(cfg: SampleRunConfig) -> Path:
    engine = SamplingEngine(cfg)
    result = engine.run()
    return result.output_dir


__all__ = [
    "SampleRunConfig",
    "SamplingEngine",
    "SamplingResult",
    "load_sample_config",
    "serialise_sample_config",
    "run_from_config",
    "AnnealingSchedule",
    "default_schedule",
    "simulated_annealing_samples",
    "SamplingComparison",
    "compare_top_sequences",
    "load_reference_counts",
    "load_top_sequences",
]
