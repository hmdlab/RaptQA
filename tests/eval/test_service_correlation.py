from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr

from selex_rbm.eval.metrics import MetricSamples, format_p_value
from selex_rbm.eval.services import build_correlation_table


def _metric_samples(include_ais: bool) -> tuple[MetricSamples, MetricSamples]:
    recon_single = np.array([0.12, 0.08, 0.15, 0.11])
    pseudo_single = np.array([1.2, 0.9, 1.0, 1.1])
    ais_single = np.array([2.1, 1.9, 2.0, 2.2]) if include_ais else None
    recon_potts = recon_single + np.array([0.01, -0.02, 0.03, -0.01])
    pseudo_potts = pseudo_single + np.array([-0.05, 0.02, -0.01, 0.03])
    ais_potts = ais_single + np.array([0.02, -0.03, 0.01, -0.01]) if include_ais else None

    single = MetricSamples(
        reconstruction=recon_single,
        pseudo_neg_loglik=pseudo_single,
        ais_neg_loglik=ais_single,
    )
    potts = MetricSamples(
        reconstruction=recon_potts,
        pseudo_neg_loglik=pseudo_potts,
        ais_neg_loglik=ais_potts,
    )
    return single, potts


def test_build_correlation_table_formats_values() -> None:
    rc_weights = np.array([10.0, 25.0, 60.0, 5.0])
    single, potts = _metric_samples(include_ais=True)

    table = build_correlation_table(
        rc_weights=rc_weights,
        metrics_single=single,
        metrics_potts=potts,
        freq_already_log=False,
    )

    assert table.title.endswith("log10(RC+1) )")
    assert table.headers == ["Metric", "Pearson r", "p-value", "Spearman ρ", "p-value"]

    rows = {row[0]: row[1:] for row in table.rows}
    log_counts = np.log10(rc_weights + 1)
    mask_recon = ~np.isnan(log_counts) & ~np.isnan(single.reconstruction)

    pearson_val, pearson_p = pearsonr(log_counts[mask_recon], single.reconstruction[mask_recon])
    spearman_val, spearman_p = spearmanr(log_counts[mask_recon], single.reconstruction[mask_recon])

    assert rows["Single-β ReconErr"][0] == f"{pearson_val:+.3f}"
    assert rows["Single-β ReconErr"][1] == format_p_value(pearson_p)
    assert rows["Single-β ReconErr"][2] == f"{spearman_val:+.3f}"
    assert rows["Single-β ReconErr"][3] == format_p_value(spearman_p)
    assert "Multi-β AIS neg-logLL" in rows


def test_build_correlation_table_handles_missing_values() -> None:
    rc_weights = np.array([1.0, np.nan, 4.0])
    single = MetricSamples(
        reconstruction=np.array([0.1, np.nan, 0.4]),
        pseudo_neg_loglik=np.array([0.9, np.nan, 1.2]),
        ais_neg_loglik=None,
    )
    potts = MetricSamples(
        reconstruction=np.array([0.2, np.nan, 0.5]),
        pseudo_neg_loglik=np.array([0.8, np.nan, 1.1]),
        ais_neg_loglik=None,
    )

    table = build_correlation_table(
        rc_weights=rc_weights,
        metrics_single=single,
        metrics_potts=potts,
        freq_already_log=True,
    )

    assert table.title.endswith("RC (log10-transformed) )")
    rows = {row[0]: row[1:] for row in table.rows}
    assert rows["Single-β ReconErr"][0] == "N/A"
    assert rows["Multi-β PseudoNegLogPL"][2] == "N/A"
    assert "Single-β AIS neg-logLL" not in rows
