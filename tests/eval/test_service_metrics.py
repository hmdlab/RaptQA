from __future__ import annotations

import numpy as np

from selex_rbm.eval.metrics import MetricSamples
from selex_rbm.eval.services import aggregate_metric_samples


def _samples(include_ais: bool) -> MetricSamples:
    recon = np.array([0.1, 0.2, 0.3])
    pseudo = np.array([1.0, 1.2, 0.8])
    if include_ais:
        ais = np.array([2.0, 2.2, 1.8])
    else:
        ais = None
    return MetricSamples(reconstruction=recon, pseudo_neg_loglik=pseudo, ais_neg_loglik=ais)


def test_aggregate_metric_samples_with_ais() -> None:
    samples = _samples(True)
    weights = np.array([1.0, 2.0, 1.0])
    aggregated = aggregate_metric_samples(samples, weights, ais_weighted_value=2.05).metrics
    assert aggregated.recon_error_unweighted == np.mean(samples.reconstruction)
    assert aggregated.pseudo_neglog_weighted == 1.05
    assert aggregated.ais_neglog_unweighted == np.mean(samples.ais_neg_loglik)
    assert aggregated.ais_neglog_weighted == 2.05


def test_aggregate_metric_samples_without_ais() -> None:
    samples = _samples(False)
    weights = np.array([1.0, 1.0, 1.0])
    aggregated = aggregate_metric_samples(samples, weights, ais_weighted_value=None).metrics
    assert aggregated.ais_neglog_unweighted is None
    assert aggregated.ais_neglog_weighted is None
    assert aggregated.recon_error_weighted == np.mean(samples.reconstruction)
