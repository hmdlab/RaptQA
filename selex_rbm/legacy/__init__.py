"""Legacy standalone scripts retained for backward compatibility."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

__all__ = [
    "calculate_qubo_contribution",
    "eval_selex_rbm",
    "fastq_htselex_dataset_extractor",
    "filter_rna_sequences",
    "find_checkpoints",
    "inspect_rna_seq_beta",
    "make_testdata",
    "plot_energy_vs_enrichment",
    "plot_qubo_metrics",
    "plot_rbm_hidden",
    "rbm",
    "run_qubo",
    "sample_rbm",
    "visualize_sequence_diversity",
]


_DEPRECATION_MESSAGE = (
    "selex_rbm.legacy is deprecated and will be removed in v0.3.0 "
    "(target date 2025-10-05). Migrate to selex_rbm.cli / preprocess / analysis "
    "as documented in docs/README.md and docs/developer_guide.md."
)


def __getattr__(name: str) -> Any:
    if name in __all__:
        warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
        module = importlib.import_module(f"selex_rbm.legacy.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'selex_rbm.legacy' has no attribute '{name}'")
