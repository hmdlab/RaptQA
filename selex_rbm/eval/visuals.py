"""Visualization helpers for SELEX RBM evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


def scatter_plot_metrics_vs_rc(
    read_counts_for_x: np.ndarray,
    recon_err_s: Optional[np.ndarray],
    pseudo_neg_logpl_s: Optional[np.ndarray],
    ais_neg_logll_s: Optional[np.ndarray],
    recon_err_p: Optional[np.ndarray],
    pseudo_neg_logpl_p: Optional[np.ndarray],
    ais_neg_logll_p: Optional[np.ndarray],
    base_output_filename: Path,
    *,
    total_rc_for_baseline: Optional[float] = None,
    is_rc_log_transformed_input: bool = False,
    marker_plot_size: int = 40,
    seq_len_for_norm: Optional[int] = None,
    plot_title_prefix: str = "",
) -> Path:
    metrics_info: Sequence[Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]] = [
        ("Recon Error", recon_err_s, recon_err_p),
        ("Pseudo neg-logPL", pseudo_neg_logpl_s, pseudo_neg_logpl_p),
        ("AIS neg-logLL", ais_neg_logll_s, ais_neg_logll_p),
    ]

    existing_metrics = [m for m in metrics_info if m[1] is not None or m[2] is not None]
    if not existing_metrics:
        return base_output_filename

    x_values = read_counts_for_x if is_rc_log_transformed_input else np.log10(read_counts_for_x + 1)
    x_label = "RC (log10-transformed)" if is_rc_log_transformed_input else "log10(RC+1)"

    fig, axes = plt.subplots(len(existing_metrics), 1, figsize=(8, 4 * len(existing_metrics)))
    if len(existing_metrics) == 1:
        axes = [axes]

    for ax, (metric_label, single_vals, potts_vals) in zip(axes, existing_metrics):
        if single_vals is not None:
            ax.scatter(
                x_values,
                single_vals,
                color="#0077BB",
                alpha=0.7,
                s=marker_plot_size,
                label="Single-β RBM",
            )
        if potts_vals is not None:
            ax.scatter(
                x_values,
                potts_vals,
                color="#EE7733",
                alpha=0.7,
                s=marker_plot_size,
                label="Multi-β RBM",
            )
        ax.set_ylabel(metric_label)
        if seq_len_for_norm is not None:
            ax.set_ylabel(f"{metric_label} / Site")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best")

    axes[-1].set_xlabel(x_label)

    title_suffix = (
        f"Total RC final round={total_rc_for_baseline:.2f}, L={seq_len_for_norm}"
        if total_rc_for_baseline is not None and seq_len_for_norm is not None
        else None
    )
    if title_suffix:
        axes[0].set_title(f"{plot_title_prefix}{title_suffix}")
    else:
        axes[0].set_title(f"{plot_title_prefix}Top sequences")

    base_output_filename.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(base_output_filename, dpi=200)
    plt.close(fig)
    return base_output_filename


def plot_difference_histogram(
    diff_values: np.ndarray,
    *,
    metric_name: str,
    unit: str,
    output_filename: Path,
    bins: int = 30,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.hist(diff_values, bins=bins, color="#0077BB", alpha=0.7, edgecolor="white")
    ax.axvline(0, color="#CC3311", linestyle="--", linewidth=1.5)
    ax.set_xlabel(f"Difference in {metric_name} {unit}")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title(f"Distribution of Differences: {metric_name}")
    output_filename.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_filename)
    plt.close(fig)
    return output_filename


def plot_model_scatter(
    metric_single: np.ndarray,
    metric_potts: np.ndarray,
    *,
    metric_name: str,
    unit: str,
    output_filename: Path,
    raw_read_counts_for_color: Optional[np.ndarray] = None,
    color_bar_label: str = "Read Count",
    log_scale: bool = False,
    marker_size: int = 60,
) -> Path:
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    colors = (
        raw_read_counts_for_color
        if raw_read_counts_for_color is not None
        else np.ones_like(metric_single)
    )
    if raw_read_counts_for_color is not None and not np.allclose(colors, 0):
        norm = mcolors.LogNorm(vmin=max(colors.min(), 1e-3), vmax=colors.max())
    else:
        norm = None
    scatter = ax.scatter(
        metric_single,
        metric_potts,
        s=marker_size,
        alpha=0.7,
        c=colors,
        cmap="coolwarm",
        norm=norm,
        edgecolors="w",
        linewidths=0.5,
    )
    if norm is not None:
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label(color_bar_label)

    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
        min_val = min(ax.get_xlim()[0], ax.get_ylim()[0])
        max_val = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            "#CC3311",
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
        )
    else:
        lims = [
            np.min([ax.get_xlim(), ax.get_ylim()]),
            np.max([ax.get_xlim(), ax.get_ylim()]),
        ]
        ax.plot(lims, lims, "#CC3311", linestyle="--", linewidth=1.5, alpha=0.9)

    ax.set_xlabel(f"{metric_name} {unit}\n(single-β RBM)")
    ax.set_ylabel(f"{metric_name} {unit}\n(multi-β RBM)")
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, color="grey")
    ax.set_aspect("equal", adjustable="box")
    suffix = " (Log-Log Scale)" if log_scale else " (Linear Scale)"
    ax.set_title(f"Model Performance Comparison{suffix}")
    output_filename.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_filename)
    plt.close(fig)
    return output_filename


def plot_overlap_curve(
    n_values: Sequence[int],
    overlap_single: Sequence[float],
    overlap_potts: Sequence[float],
    *,
    output_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(
        n_values,
        overlap_single,
        label="single-β RBM",
        marker="o",
        markersize=6,
        alpha=0.8,
        color="#0077BB",
    )
    ax.plot(
        n_values,
        overlap_potts,
        label="multi-β RBM",
        marker="s",
        markersize=6,
        alpha=0.8,
        color="#EE7733",
    )
    ax.set_xlabel("Rank Cutoff (N)")
    ax.set_ylabel("Overlap@N with Top Test Sequences")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(fontsize="small")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
