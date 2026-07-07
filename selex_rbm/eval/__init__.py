"""Evaluation helpers for SELEX RBM models."""

from __future__ import annotations

from pathlib import Path

from .config import (
    EvalRunConfig,
    discover_single_checkpoint,
    extract_hidden_factor,
    load_eval_config,
    serialise_eval_config,
)
from .engine import EvaluationEngine, EvaluationResult


def run_from_config(cfg: EvalRunConfig) -> Path:
    """Execute an evaluation run and return the output directory."""

    engine = EvaluationEngine(cfg)
    result = engine.run()
    return result.output_dir


__all__ = [
    "EvalRunConfig",
    "EvaluationEngine",
    "EvaluationResult",
    "discover_single_checkpoint",
    "extract_hidden_factor",
    "load_eval_config",
    "serialise_eval_config",
    "run_from_config",
]
