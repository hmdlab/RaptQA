from __future__ import annotations

import numpy as np

from selex_rbm.eval.metrics import MetricSamples
from selex_rbm.eval.services import build_metric_table, compute_statistical_summary


def _metric_samples(include_ais: bool) -> MetricSamples:
    recon = np.array([0.1, 0.2, 0.3, 0.4])
    pseudo = np.array([1.0, 0.9, 1.1, 1.2])
    ais = np.array([2.0, 2.1, 1.9, 2.2]) if include_ais else None
    return MetricSamples(reconstruction=recon, pseudo_neg_loglik=pseudo, ais_neg_loglik=ais)


def test_build_metric_table_formats_cells() -> None:
    from selex_rbm.eval.metrics import AggregatedMetrics

    single = AggregatedMetrics(
        recon_error_unweighted=0.25,
        recon_error_weighted=0.23,
        pseudo_neglog_unweighted=1.05,
        pseudo_neglog_weighted=0.98,
        ais_neglog_unweighted=1.20,
        ais_neglog_weighted=1.15,
    )
    potts = AggregatedMetrics(
        recon_error_unweighted=0.12,
        recon_error_weighted=0.11,
        pseudo_neglog_unweighted=0.90,
        pseudo_neglog_weighted=0.82,
        ais_neglog_unweighted=1.05,
        ais_neglog_weighted=0.97,
    )

    table = build_metric_table(
        top_n=5,
        single=single,
        potts=potts,
        ais_sem_single=0.01,
        ais_sem_potts=0.02,
    )

    assert table.title.startswith("Top-5")
    assert table.headers[0] == "Model"
    assert "±" in table.rows[0][5]


def test_build_metric_table_uses_explicit_cohort_label() -> None:
    from selex_rbm.eval.metrics import AggregatedMetrics

    metrics = AggregatedMetrics(
        recon_error_unweighted=0.25,
        recon_error_weighted=0.23,
        pseudo_neglog_unweighted=1.05,
        pseudo_neglog_weighted=0.98,
        ais_neglog_unweighted=1.20,
        ais_neglog_weighted=1.15,
    )

    table = build_metric_table(
        top_n=69,
        cohort_label="Final-round fixed-test sequences with read count >= 5 (n=69)",
        single=metrics,
        potts=metrics,
        ais_sem_single=0.01,
        ais_sem_potts=0.02,
    )

    assert table.title == (
        "Final-round fixed-test sequences with read count >= 5 (n=69): " "Mean Performance Metrics"
    )


def test_compute_statistical_summary_includes_recommendations() -> None:
    samples_single = _metric_samples(include_ais=True)
    offset = np.array([0.1, 0.06, 0.08, 0.12])
    samples_potts = MetricSamples(
        reconstruction=samples_single.reconstruction + offset,
        pseudo_neg_loglik=samples_single.pseudo_neg_loglik + offset / 2,
        ais_neg_loglik=samples_single.ais_neg_loglik + offset / 3,
    )
    rc_weights = np.array([10.0, 20.0, 15.0, 5.0])
    diff_re = samples_potts.reconstruction - samples_single.reconstruction
    diff_pl = samples_potts.pseudo_neg_loglik - samples_single.pseudo_neg_loglik
    diff_ais = samples_potts.ais_neg_loglik - samples_single.ais_neg_loglik

    summary = compute_statistical_summary(
        diff_re=diff_re,
        diff_pl=diff_pl,
        diff_ais=diff_ais,
        samples_single=samples_single,
        samples_potts=samples_potts,
        rc_weights=rc_weights,
        include_weighted=True,
    )

    assert any("Reconstruction Error" in line for line in summary.shapiro_lines)
    assert summary.unweighted_t_rows
    assert summary.weighted_t_rows
    assert summary.weighted_w_rows
