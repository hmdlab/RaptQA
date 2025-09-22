"""Structured wrappers around legacy analysis pipelines."""

from __future__ import annotations

from .contribution import (
    QuboContributionConfig,
    load_contribution_config,
    run_from_config as run_qubo_contribution,
)
from .diversity import (
    SequenceDiversityConfig,
    load_diversity_config,
    run_from_config as run_sequence_diversity,
    run_diversity_analysis,
)
from .energy_vs_enrichment import (
    EnergyVsEnrichmentConfig,
    load_energy_config,
    run_from_config as run_energy_vs_enrichment,
)
from .hidden_units import (
    HiddenUnitDiagnostics,
    HiddenUnitPlotConfig,
    load_hidden_unit_config,
    run_from_config as run_hidden_unit_diagnostics,
    run_hidden_unit_plots,
)
from .qubo_metrics import (
    QuboMetricsConfig,
    load_qubo_metrics_config,
    run_from_config as run_qubo_metrics,
)
from .sample import (
    SampleRbmConfig,
    load_sample_config,
    run_from_config as run_sample_rbm,
)

__all__ = [
    "SampleRbmConfig",
    "load_sample_config",
    "run_sample_rbm",
    "QuboContributionConfig",
    "load_contribution_config",
    "run_qubo_contribution",
    "EnergyVsEnrichmentConfig",
    "load_energy_config",
    "run_energy_vs_enrichment",
    "QuboMetricsConfig",
    "load_qubo_metrics_config",
    "run_qubo_metrics",
    "HiddenUnitDiagnostics",
    "HiddenUnitPlotConfig",
    "load_hidden_unit_config",
    "run_hidden_unit_diagnostics",
    "run_hidden_unit_plots",
    "SequenceDiversityConfig",
    "load_diversity_config",
    "run_sequence_diversity",
    "run_diversity_analysis",
]
