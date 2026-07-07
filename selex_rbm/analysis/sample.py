"""Backward-compatible wrappers redirecting to the sampling module."""

from __future__ import annotations

from selex_rbm.sampling import (
    SampleRunConfig,
    SamplingEngine,
    SamplingResult,
    load_sample_config,
    run_from_config,
)

SampleRbmConfig = SampleRunConfig

__all__ = [
    "SampleRunConfig",
    "SampleRbmConfig",
    "SamplingEngine",
    "SamplingResult",
    "load_sample_config",
    "run_from_config",
]
