"""Reporting helpers for evaluation metrics and statistical summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, cast

import numpy as np
import numpy.typing as npt
from scipy.stats import pearsonr, shapiro, spearmanr, ttest_rel, wilcoxon

from selex_rbm.eval.metrics import (
    AggregatedMetrics,
    MetricSamples,
    d_cohen_z,
    format_p_value,
    get_magnitude_description,
    rank_biserial,
    recommend_statistical_test,
    weighted_cohens_d,
    weighted_paired_ttest,
    weighted_wilcoxon_signedrank_test,
)


@dataclass(slots=True)
class MetricTable:
    """Structured representation of the evaluation-cohort metric table."""

    title: str
    headers: List[str]
    rows: List[List[str]]


@dataclass(slots=True)
class CorrelationTable:
    """Structured representation of metric vs read count correlations."""

    title: str
    headers: List[str]
    rows: List[List[str]]


@dataclass(slots=True)
class StatisticalSummary:
    """Container for statistical test outputs."""

    shapiro_lines: List[str]
    recommendations: List[str]
    unweighted_t_rows: List[List[str]]
    unweighted_w_rows: List[List[str]]
    weighted_t_rows: List[List[str]]
    weighted_w_rows: List[List[str]]


def build_metric_table(
    *,
    top_n: int,
    single: AggregatedMetrics,
    potts: AggregatedMetrics,
    ais_sem_single: float,
    ais_sem_potts: float,
    cohort_label: Optional[str] = None,
) -> MetricTable:
    """Create the metric summary table rows/headers used by the reporter."""

    def _ais_cell(value: Optional[float], sem: float) -> str:
        if value is None:
            return "N/A"
        return f"{value:.4f} ± {sem:.4f}"

    headers = [
        "Model",
        "Recon Err (uw)",
        "Recon Err (w)",
        "Pseudo nll (uw)",
        "Pseudo nll (w)",
        "AIS neg-ll (uw)",
        "AIS neg-ll (w)",
    ]
    title_prefix = cohort_label or f"Top-{top_n} Sequences"
    title = f"{title_prefix}: Mean Performance Metrics"
    rows = [
        [
            "Single-β",
            f"{single.recon_error_unweighted:.4f}",
            f"{single.recon_error_weighted:.4f}",
            f"{single.pseudo_neglog_unweighted:.4f}",
            f"{single.pseudo_neglog_weighted:.4f}",
            _ais_cell(single.ais_neglog_unweighted, ais_sem_single),
            (
                f"{single.ais_neglog_weighted:.4f}"
                if single.ais_neglog_weighted is not None
                else "N/A"
            ),
        ],
        [
            "Multi-β",
            f"{potts.recon_error_unweighted:.4f}",
            f"{potts.recon_error_weighted:.4f}",
            f"{potts.pseudo_neglog_unweighted:.4f}",
            f"{potts.pseudo_neglog_weighted:.4f}",
            _ais_cell(potts.ais_neglog_unweighted, ais_sem_potts),
            (
                f"{potts.ais_neglog_weighted:.4f}"
                if potts.ais_neglog_weighted is not None
                else "N/A"
            ),
        ],
    ]
    return MetricTable(title=title, headers=headers, rows=rows)


def build_correlation_table(
    *,
    rc_weights: Sequence[float] | npt.NDArray[np.float64],
    metrics_single: MetricSamples,
    metrics_potts: MetricSamples,
    freq_already_log: bool,
) -> CorrelationTable:
    """Create correlation summary rows mirroring the legacy evaluation output."""

    rc_array = np.asarray(rc_weights, dtype=float)
    log_counts = rc_array if freq_already_log else np.log10(rc_array + 1)

    def _formatted_value(value: float) -> str:
        return "N/A" if np.isnan(value) else f"{value:+.3f}"

    metrics: List[Tuple[Optional[np.ndarray], str]] = [
        (metrics_single.reconstruction, "Single-β ReconErr"),
        (metrics_potts.reconstruction, "Multi-β ReconErr"),
        (metrics_single.pseudo_neg_loglik, "Single-β PseudoNegLogPL"),
        (metrics_potts.pseudo_neg_loglik, "Multi-β PseudoNegLogPL"),
    ]
    if metrics_single.ais_neg_loglik is not None:
        metrics += ((metrics_single.ais_neg_loglik, "Single-β AIS neg-logLL"),)
    if metrics_potts.ais_neg_loglik is not None:
        metrics += ((metrics_potts.ais_neg_loglik, "Multi-β AIS neg-logLL"),)

    rows: List[List[str]] = []
    for values, label in metrics:
        if values is None:
            continue
        arr = np.asarray(values, dtype=float)
        valid = ~np.isnan(arr) & ~np.isnan(log_counts)
        if valid.sum() < 3:
            pearson_r = pearson_p = np.nan
            spearman_r = spearman_p = np.nan
        else:
            pearson_r, pearson_p = pearsonr(log_counts[valid], arr[valid])
            spearman_r, spearman_p = spearmanr(log_counts[valid], arr[valid])
        rows.append(
            [
                label,
                _formatted_value(pearson_r),
                format_p_value(pearson_p),
                _formatted_value(spearman_r),
                format_p_value(spearman_p),
            ]
        )

    title_suffix = "log10(RC+1)" if not freq_already_log else "RC (log10-transformed)"
    title = f"Correlation: Metrics vs. Read Count ( {title_suffix} )"
    headers = ["Metric", "Pearson r", "p-value", "Spearman ρ", "p-value"]
    return CorrelationTable(title=title, headers=headers, rows=rows)


def _format_shapiro_line(name: str, p_value: float) -> str:
    verdict = "Reject normality" if p_value < 0.05 else "Normality plausible"
    return f" {name} diff: p={format_p_value(p_value)} -> {verdict}"


def compute_statistical_summary(
    *,
    diff_re: np.ndarray,
    diff_pl: np.ndarray,
    diff_ais: Optional[np.ndarray],
    samples_single: MetricSamples,
    samples_potts: MetricSamples,
    rc_weights: np.ndarray,
    include_weighted: bool,
) -> StatisticalSummary:
    """Calculate statistical comparisons mirroring the legacy engine output."""

    def _clean(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        cleaned = arr[~np.isnan(arr)]
        return cleaned if cleaned.size else None

    diff_re_clean = _clean(diff_re)
    diff_pl_clean = _clean(diff_pl)
    diff_ais_clean = _clean(diff_ais)

    p_shapiro_re = (
        shapiro(diff_re_clean)[1]
        if diff_re_clean is not None and diff_re_clean.size >= 3
        else np.nan
    )
    p_shapiro_pl = (
        shapiro(diff_pl_clean)[1]
        if diff_pl_clean is not None and diff_pl_clean.size >= 3
        else np.nan
    )
    p_shapiro_ais = (
        shapiro(diff_ais_clean)[1]
        if diff_ais_clean is not None and diff_ais_clean.size >= 3
        else np.nan
    )

    shapiro_lines = [
        _format_shapiro_line("Reconstruction Error", p_shapiro_re),
        _format_shapiro_line("Pseudo neg-logPL", p_shapiro_pl),
    ]
    if diff_ais is not None:
        shapiro_lines.append(_format_shapiro_line("AIS neg-logLL", p_shapiro_ais))

    recommendations = [
        " "
        + recommend_statistical_test(p_shapiro_re, "Reconstruction Error difference")
        + (" (weighted)" if include_weighted else " (unweighted)")
    ]
    recommendations.append(
        " "
        + recommend_statistical_test(p_shapiro_pl, "Pseudo neg-logPL difference")
        + (" (weighted)" if include_weighted else " (unweighted)")
    )
    if diff_ais is not None:
        recommendations.append(
            " "
            + recommend_statistical_test(p_shapiro_ais, "AIS neg-logLL difference")
            + (" (weighted)" if include_weighted else " (unweighted)")
        )

    metric_pairs = [
        (
            "Recon Error",
            diff_re,
            samples_single.reconstruction,
            samples_potts.reconstruction,
        ),
        (
            "Pseudo neg-logPL",
            diff_pl,
            samples_single.pseudo_neg_loglik,
            samples_potts.pseudo_neg_loglik,
        ),
    ]
    if diff_ais is not None and samples_single.ais_neg_loglik is not None:
        metric_pairs.append(
            (
                "AIS neg-logLL",
                diff_ais,
                samples_single.ais_neg_loglik,
                cast(npt.NDArray[np.float64], samples_potts.ais_neg_loglik),
            )
        )

    unweighted_t_rows: List[List[str]] = []
    unweighted_w_rows: List[List[str]] = []
    weighted_t_rows: List[List[str]] = []
    weighted_w_rows: List[List[str]] = []

    for name, diff, single_vals, potts_vals in metric_pairs:
        mask = ~np.isnan(diff)
        diff_clean = diff[mask]
        if diff_clean.size < 2:
            continue
        single_clean = single_vals[mask]
        potts_clean = potts_vals[mask]

        t_stat, p_val = ttest_rel(potts_clean, single_clean, nan_policy="omit")
        d_val = d_cohen_z(diff)
        unweighted_t_rows.append(
            [
                name,
                f"{t_stat:+.3f}",
                format_p_value(p_val),
                f"{d_val:+.3f}",
                get_magnitude_description(d_val, "d"),
            ]
        )

        try:
            w_stat, p_w = wilcoxon(diff_clean, nan_policy="propagate", zero_method="wilcox")
        except ValueError:
            w_stat, p_w = np.nan, np.nan
        rb = rank_biserial(diff_clean)
        unweighted_w_rows.append(
            [
                name,
                f"{w_stat:.1f}" if not np.isnan(w_stat) else "N/A",
                format_p_value(p_w),
                f"{rb:+.3f}",
                get_magnitude_description(rb, "r"),
            ]
        )

        if include_weighted:
            weight_clean = rc_weights[mask]
            t_stat_w, p_val_w, df_eff = weighted_paired_ttest(diff_clean, weight_clean)
            d_val_w = weighted_cohens_d(diff_clean, weight_clean)
            weighted_t_rows.append(
                [
                    name,
                    f"{t_stat_w:+.3f} (df≈{df_eff:.1f})" if not np.isnan(t_stat_w) else "N/A",
                    format_p_value(p_val_w),
                    f"{d_val_w:+.3f}" if not np.isnan(d_val_w) else "N/A",
                    get_magnitude_description(d_val_w, "d") if not np.isnan(d_val_w) else "unknown",
                ]
            )
            z_stat_w, p_w_weighted, rb_weighted = weighted_wilcoxon_signedrank_test(
                single_clean,
                potts_clean,
                weight_clean,
            )
            weighted_w_rows.append(
                [
                    name,
                    f"{z_stat_w:+.3f}" if not np.isnan(z_stat_w) else "N/A",
                    format_p_value(p_w_weighted),
                    f"{rb_weighted:+.3f}",
                    get_magnitude_description(rb_weighted, "r"),
                ]
            )

    return StatisticalSummary(
        shapiro_lines=shapiro_lines,
        recommendations=recommendations,
        unweighted_t_rows=unweighted_t_rows,
        unweighted_w_rows=unweighted_w_rows,
        weighted_t_rows=weighted_t_rows,
        weighted_w_rows=weighted_w_rows,
    )


__all__ = [
    "MetricTable",
    "CorrelationTable",
    "StatisticalSummary",
    "build_metric_table",
    "build_correlation_table",
    "compute_statistical_summary",
]
