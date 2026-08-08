"""Metrics aggregation helpers for evaluation workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from selex_rbm.eval.metrics import AggregatedMetrics, MetricSamples, weighted_mean


@dataclass(slots=True)
class AggregationResult:
    """Wrapper capturing aggregated metrics and supporting metadata."""

    metrics: AggregatedMetrics


def aggregate_metric_samples(
    samples: MetricSamples,
    rc_weights: np.ndarray,
    *,
    ais_weighted_value: Optional[float],
) -> AggregationResult:
    """Aggregate metric samples using weighted/unweighted reductions."""

    recon = samples.reconstruction
    pseudo = samples.pseudo_neg_loglik
    ais = samples.ais_neg_loglik

    recon_unweighted = float(np.nanmean(recon))
    recon_weighted = weighted_mean(recon, rc_weights)

    pseudo_unweighted = float(np.nanmean(pseudo))
    pseudo_weighted = weighted_mean(pseudo, rc_weights)

    if ais is not None:
        ais_unweighted = float(np.nanmean(ais))
        ais_weighted = ais_weighted_value
    else:
        ais_unweighted = None
        ais_weighted = None

    aggregated = AggregatedMetrics(
        recon_error_unweighted=recon_unweighted,
        recon_error_weighted=recon_weighted,
        pseudo_neglog_unweighted=pseudo_unweighted,
        pseudo_neglog_weighted=pseudo_weighted,
        ais_neglog_unweighted=ais_unweighted,
        ais_neglog_weighted=ais_weighted,
    )
    return AggregationResult(metrics=aggregated)


__all__ = [
    "AggregationResult",
    "aggregate_metric_samples",
]
