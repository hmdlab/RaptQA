"""QUBO conversion and submission helpers."""

from __future__ import annotations

from pathlib import Path

from .config import QuboRunConfig, SolverConfig, load_qubo_config, serialise_qubo_config
from .engine import QuboEngine, QuboResult


def run_from_config(cfg: QuboRunConfig) -> Path:
    engine = QuboEngine(cfg)
    result = engine.run()
    return result.output_dir


__all__ = [
    "QuboRunConfig",
    "SolverConfig",
    "QuboEngine",
    "QuboResult",
    "load_qubo_config",
    "serialise_qubo_config",
    "run_from_config",
]
