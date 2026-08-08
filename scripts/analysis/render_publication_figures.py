#!/usr/bin/env python3
"""Render manuscript-style scientific panels from the public source-data bundle.

These renderers consume only files under ``paper_results/source_data``.  They
are intended to reproduce the data content and panel relationships without
requiring private training directories or the manuscript repository.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATASET_ORDER = ("RAPT3", "RAPT4", "RAPT1")
TARGET_LABELS = {"RAPT3": "Integrin αVβ3", "RAPT4": "hFGF9", "RAPT1": "TG2"}
DATASET_COLORS = {"RAPT3": "#2C7FB8", "RAPT4": "#31A354", "RAPT1": "#D95F0E"}
MODEL_ORDER = ("single_beta_rbm", "multi_beta_rbm", "potts_dca_pcd")
MODEL_LABELS = {
    "single_beta_rbm": "single-β RBM",
    "multi_beta_rbm": "multi-β RBM",
    "potts_dca_pcd": "Potts DCA",
}
MODEL_COLORS = {
    "single_beta_rbm": "#A6CEE3",
    "multi_beta_rbm": "#1F78B4",
    "potts_dca_pcd": "#FB9A99",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, output_dir: Path, stem: str, formats: tuple[str, ...]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        fig.savefig(output_dir / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plotted_rows(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame["plot"]
    if values.dtype == bool:
        return frame.loc[values]
    return frame.loc[values.astype(str).str.lower().eq("true")]


def render_model_comparison(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    frame = _plotted_rows(pd.read_csv(source_data / "model_comparison/source_data.csv"))
    metrics = (
        ("nll_nats_per_nt", "NLL (nats nt$^{-1}$)"),
        ("reconstruction_hamming_per_nt", "Reconstruction error nt$^{-1}$"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    x = np.arange(len(DATASET_ORDER), dtype=float)
    width = 0.23
    offsets = np.linspace(-width, width, len(MODEL_ORDER))

    for ax, (metric, ylabel) in zip(axes, metrics, strict=True):
        metric_rows = frame.loc[frame["metric"] == metric]
        for offset, model in zip(offsets, MODEL_ORDER, strict=True):
            means: list[float] = []
            errors: list[float] = []
            shown: list[bool] = []
            for dataset in DATASET_ORDER:
                selected = metric_rows.loc[
                    (metric_rows["dataset"] == dataset) & (metric_rows["model"] == model)
                ]
                shown.append(not selected.empty)
                means.append(float(selected.iloc[0]["mean"]) if not selected.empty else np.nan)
                errors.append(
                    float(selected.iloc[0]["sd"])
                    if not selected.empty and pd.notna(selected.iloc[0]["sd"])
                    else np.nan
                )
            positions = x + offset
            bars = ax.bar(
                positions,
                means,
                width=width * 0.9,
                color=MODEL_COLORS[model],
                edgecolor="white",
                linewidth=0.5,
                label=MODEL_LABELS[model],
                zorder=2,
            )
            for position, mean, error, visible in zip(positions, means, errors, shown, strict=True):
                if visible and np.isfinite(error):
                    ax.errorbar(position, mean, yerr=error, color="black", lw=0.8, capsize=2)
            for bar, visible in zip(bars, shown, strict=True):
                if not visible:
                    bar.set_visible(False)

        # Overlay seed-level values when they are part of the released source data.
        dca_column = (
            "nll_per_nt_mean" if metric == "nll_nats_per_nt" else "recon_hamming_per_nt_mean"
        )
        for dataset_index, dataset in enumerate(DATASET_ORDER):
            dca_row = metric_rows.loc[
                (metric_rows["dataset"] == dataset) & (metric_rows["model"] == "potts_dca_pcd")
            ]
            if not dca_row.empty:
                dca = pd.read_csv(source_data / f"dca/{dataset}/seed_summary.csv")
                jitter = np.linspace(-0.035, 0.035, len(dca))
                ax.scatter(
                    dataset_index + offsets[2] + jitter,
                    dca[dca_column],
                    s=9,
                    color="#B2182B",
                    edgecolor="white",
                    linewidth=0.25,
                    zorder=4,
                )
        if metric == "nll_nats_per_nt":
            tg2 = pd.read_csv(source_data / "threshold/tg2_ten_seed_seedwise.csv")
            tg2 = tg2.loc[
                (tg2["scope"] == "threshold")
                & (tg2["scope_value"] == 5)
                & (tg2["metric"] == metric)
            ]
            for model_index, column in ((0, "single_mean"), (1, "multi_mean")):
                jitter = np.linspace(-0.035, 0.035, len(tg2))
                ax.scatter(
                    2 + offsets[model_index] + jitter,
                    tg2[column],
                    s=9,
                    color="#333333",
                    edgecolor="white",
                    linewidth=0.25,
                    zorder=4,
                )
        else:
            tg2 = pd.read_csv(source_data / "rbm/tg2_ten_seed/seedwise_summary.csv")
            for model_index, column in (
                (0, "top_n_reconstruction_single_mean"),
                (1, "top_n_reconstruction_multi_mean"),
            ):
                jitter = np.linspace(-0.035, 0.035, len(tg2))
                ax.scatter(
                    2 + offsets[model_index] + jitter,
                    tg2[column],
                    s=9,
                    color="#333333",
                    edgecolor="white",
                    linewidth=0.25,
                    zorder=4,
                )

        ax.set_xticks(x, [TARGET_LABELS[dataset] for dataset in DATASET_ORDER])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5, zorder=0)
    axes[0].legend(frameon=False, ncol=1)
    _save(fig, output_dir, "model_comparison", formats)


def render_per_sequence(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    metrics = (
        (
            "single_reconstruction_hamming_per_nt",
            "multi_reconstruction_hamming_per_nt",
            "Reconstruction error nt$^{-1}$",
        ),
        ("single_nll_nats_per_nt", "multi_nll_nats_per_nt", "NLL (nats nt$^{-1}$)"),
    )
    fig, axes = plt.subplots(3, 2, figsize=(6.8, 8.2), constrained_layout=True)
    scatter = None
    for row, dataset in enumerate(DATASET_ORDER):
        frame = pd.read_csv(source_data / f"rbm/per_sequence/{dataset}_rc5.csv")
        for column, (x_column, y_column, label) in enumerate(metrics):
            ax = axes[row, column]
            lower = min(frame[x_column].min(), frame[y_column].min())
            upper = max(frame[x_column].max(), frame[y_column].max())
            padding = max((upper - lower) * 0.04, 1e-6)
            scatter = ax.scatter(
                frame[x_column],
                frame[y_column],
                c=frame["log10_read_count_plus_1"],
                cmap="viridis",
                s=14,
                alpha=0.8,
                edgecolor="none",
            )
            ax.plot(
                [lower - padding, upper + padding],
                [lower - padding, upper + padding],
                linestyle="--",
                color="#555555",
                linewidth=0.8,
            )
            ax.set_xlim(lower - padding, upper + padding)
            ax.set_ylim(lower - padding, upper + padding)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(f"single-β RBM {label}")
            ax.set_ylabel(f"multi-β RBM {label}")
            ax.set_title(TARGET_LABELS[dataset])
    if scatter is not None:
        colorbar = fig.colorbar(scatter, ax=axes, shrink=0.55, pad=0.02)
        colorbar.set_label("log$_{10}$(read count + 1)")
    _save(fig, output_dir, "per_sequence_comparison", formats)


def _render_spr_panels(
    frame: pd.DataFrame,
    groups: tuple[tuple[str, str, str], ...],
    output_dir: Path,
    stem: str,
    formats: tuple[str, ...],
) -> None:
    fig, axes = plt.subplots(1, len(groups), figsize=(3.9 * len(groups), 3.8))
    scatter = None
    for ax, (dataset, solver, title) in zip(np.asarray(axes).ravel(), groups, strict=True):
        selected = frame.loc[(frame["dataset"] == dataset) & (frame["solver"] == solver)].copy()
        if selected.empty:
            raise ValueError(f"missing SPR panel source rows for {dataset}/{solver}")

        x = selected["objective_checkpoint_rescore"].to_numpy(dtype=float)
        y = selected["relative_binding_reported_percent"].to_numpy(dtype=float)
        distance = selected["distance_all"].to_numpy(dtype=float)
        positive = selected["response_positive"].to_numpy(dtype=bool)
        candidate_ids = selected["candidate_id"].astype(str).to_numpy()

        ax.axhline(0.0, color="0.6", lw=0.8, zorder=1)
        ax.axhline(10.0, color="#c0392b", lw=1.0, ls="--", zorder=1)
        scatter = ax.scatter(
            x,
            y,
            c=distance,
            cmap="viridis",
            vmin=0,
            vmax=9,
            s=60,
            edgecolors="none",
            zorder=3,
        )
        ax.scatter(
            x[positive],
            y[positive],
            s=110,
            facecolors="none",
            edgecolors="k",
            linewidths=1.1,
            zorder=4,
        )

        ax.margins(x=0.18, y=0.14)
        x_left, x_right = ax.get_xlim()
        x_midpoint = 0.5 * (x_left + x_right)
        target = str(selected.iloc[0]["target"])
        for index, candidate_id in enumerate(candidate_ids):
            if not positive[index]:
                continue
            note = ""
            if target == "Integrin alphaVbeta3" and candidate_id in {"#2", "2"}:
                note = " (=B-PC)"
            if target == "hFGF9" and candidate_id in {"#3", "3"}:
                note = " (boundary)"
            offset, alignment = (-6, "right") if x[index] > x_midpoint else (6, "left")
            ax.annotate(
                f"{candidate_id}{note}",
                (x[index], y[index]),
                textcoords="offset points",
                xytext=(offset, 4),
                fontsize=6.5,
                ha=alignment,
                zorder=5,
            )

        rho, _ = spearmanr(x, y)
        ax.text(
            0.03,
            0.97,
            rf"Spearman $\rho$ = {rho:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "0.7", "lw": 0.5},
        )
        if target == "TG2" and solver.startswith("Fixstars"):
            ax.text(
                0.03,
                0.03,
                "all candidates: Distance = 0",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7,
                style="italic",
                color="0.3",
            )

        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"$E_{\mathrm{design}}$ (analytic rescore)", fontsize=8)
        ax.set_ylabel("Relative binding (%)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    fig.subplots_adjust(left=0.085, right=0.85, top=0.90, bottom=0.20, wspace=0.30)
    if scatter is None:
        raise ValueError("no SPR panels were rendered")
    colorbar_axis = fig.add_axes([0.885, 0.20, 0.02, 0.70])
    colorbar = fig.colorbar(scatter, cax=colorbar_axis)
    colorbar.set_label("Distance to observed set (all rounds)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    handles = [
        Line2D([0], [0], color="#c0392b", ls="--", lw=1.0, label="10% reference line"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="k",
            markersize=8,
            label="above reference line",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.47, 0.005),
    )
    _save(fig, output_dir, stem, formats)


def render_spr(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    frame = pd.read_csv(source_data / "spr/candidate_source_data.csv")
    _render_spr_panels(
        frame,
        (
            ("RAPT3", "SQBM+", r"(a) Integrin $\alpha_V\beta_3$ (SQBM+)"),
            ("RAPT4", "SQBM+", "(b) hFGF9 (SQBM+)"),
        ),
        output_dir,
        "fig_spr_main",
        formats,
    )
    _render_spr_panels(
        frame,
        (
            ("RAPT1", "SQBM+", "(a) TG2 (SQBM+)"),
            ("RAPT1", "Fixstars Amplify AE", "(b) TG2 (Fixstars Amplify AE)"),
        ),
        output_dir,
        "fig_spr_tg2_supp",
        formats,
    )


def render_solver_ranks(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    frame = pd.read_csv(source_data / "solver/rank_curves.csv")
    method_order = (
        "sqbm_ns1000",
        "fixstars_constraint_ns1000",
        "fujitsu_da_ns1000",
        "rbm_gibbs_sa_10x",
        "neal",
        "ptemcee",
    )
    method_labels = {
        "sqbm_ns1000": "SQBM+",
        "fixstars_constraint_ns1000": "Fixstars",
        "fujitsu_da_ns1000": "Digital annealer",
        "rbm_gibbs_sa_10x": "RBM direct",
        "neal": "neal",
        "ptemcee": "ptemcee",
    }
    colors = plt.get_cmap("tab10")(np.linspace(0, 0.8, len(method_order)))
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8), constrained_layout=True)
    for ax, dataset in zip(axes, DATASET_ORDER, strict=True):
        selected = frame.loc[frame["dataset"] == dataset]
        for color, method in zip(colors, method_order, strict=True):
            values = selected.loc[selected["method"] == method].sort_values("rank")
            if values.empty:
                continue
            ax.plot(
                values["rank"],
                values["energy_design"],
                color=color,
                lw=1,
                label=method_labels[method],
            )
        ax.set_xscale("log")
        ax.set_xlim(1, 1000)
        ax.set_xlabel("Rank")
        ax.set_ylabel("Design objective $E_{design}$")
        ax.set_title(TARGET_LABELS[dataset])
        ax.grid(color="#E5E5E5", linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=6)
    _save(fig, output_dir, "solver_rank_curves", formats)


def render_learning_curves(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    frame = pd.read_csv(
        source_data / "figures/learning_curves.csv",
        usecols=["dataset", "epoch", "source_split", "display_series", "loss"],
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), constrained_layout=True)
    split_style = {"train": ("#1F78B4", 0.7), "test": ("#D95F02", 1.0)}
    for ax, dataset in zip(axes, DATASET_ORDER, strict=True):
        selected = frame.loc[frame["dataset"] == dataset]
        for split, (color, alpha) in split_style.items():
            values = selected.loc[selected["source_split"] == split].sort_values("epoch")
            if values.empty:
                continue
            ax.plot(values["epoch"], values["loss"], color=color, alpha=alpha, lw=0.75, label=split)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training/evaluation objective")
        ax.set_title(TARGET_LABELS[dataset])
    axes[0].legend(frameon=False)
    _save(fig, output_dir, "learning_curves", formats)


def render_beta_schedules(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    frame = pd.read_csv(source_data / "figures/beta_schedules.csv")
    fig, ax = plt.subplots(figsize=(4.3, 3.1), constrained_layout=True)
    for dataset in DATASET_ORDER:
        values = frame.loc[frame["dataset"] == dataset].sort_values("round_index")
        ax.plot(
            values["actual_selex_round"],
            values["beta"],
            marker="o",
            ms=3,
            lw=1.3,
            color=DATASET_COLORS[dataset],
            label=TARGET_LABELS[dataset],
        )
    ax.set_xlabel("SELEX round")
    ax.set_ylabel("Learned inverse temperature β")
    ax.legend(frameon=False)
    ax.grid(color="#E5E5E5", linewidth=0.5)
    _save(fig, output_dir, "beta_schedules", formats)


def render_energy_distributions(
    source_data: Path, output_dir: Path, formats: tuple[str, ...]
) -> None:
    frame = pd.read_csv(source_data / "figures/energy_distribution_histograms.csv")
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.2), constrained_layout=True)
    for row, dataset in enumerate(DATASET_ORDER):
        subset = frame.loc[frame["dataset"] == dataset]
        rounds = (int(subset["actual_selex_round"].min()), int(subset["actual_selex_round"].max()))
        for column, round_number in enumerate(rounds):
            ax = axes[row, column]
            round_data = subset.loc[subset["actual_selex_round"] == round_number]
            for group, color in (("train", "#1F78B4"), ("test", "#D95F02")):
                values = round_data.loc[round_data["group"] == group].sort_values("bin_index")
                if values.empty:
                    continue
                centers = (values["left_edge"].to_numpy() + values["right_edge"].to_numpy()) / 2
                ax.plot(centers, values["percentage"], color=color, lw=1, label=group)
            ax.set_xlabel("Free energy")
            ax.set_ylabel("Sequences (%)")
            ax.set_title(f"{TARGET_LABELS[dataset]}, round {round_number}")
    axes[0, 0].legend(frameon=False)
    _save(fig, output_dir, "energy_distributions", formats)


def render_integrin_weights(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    histogram = pd.read_csv(source_data / "figures/integrin_weight_histogram.csv")
    visible = pd.read_csv(source_data / "figures/integrin_visible_bias_by_position.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    for component, label, color in (
        ("background_U", "Background weights", "#756BB1"),
        ("fitness_W", "Fitness weights", "#31A354"),
    ):
        values = histogram.loc[histogram["component"] == component].sort_values("bin_index")
        centers = (values["left_edge"].to_numpy() + values["right_edge"].to_numpy()) / 2
        axes[0].plot(centers, values["count"], color=color, lw=1.2, label=label)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Absolute weight")
    axes[0].set_ylabel("Count")
    axes[0].legend(frameon=False)
    for component, label, color in (
        ("background", "Background bias", "#756BB1"),
        ("fitness", "Fitness bias", "#31A354"),
    ):
        values = visible.loc[visible["component"] == component]
        axes[1].plot(
            values["position_1based"],
            values["variance_across_bases_ddof0"],
            color=color,
            lw=1.2,
            label=label,
        )
    axes[1].set_xlabel("Sequence position (1-based)")
    axes[1].set_ylabel("Variance across bases")
    axes[1].legend(frameon=False)
    _save(fig, output_dir, "integrin_weights", formats)


def render_integrin_motifs(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    frame = pd.read_csv(source_data / "figures/integrin_motif_logo_weights.csv")
    units = (66, 81, 85)
    bases = ("A", "C", "G", "U")
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 4.8), constrained_layout=True)
    image = None
    vmax = float(frame.loc[frame["unit"].isin(units), "weight"].abs().max())
    for ax, unit in zip(axes, units, strict=True):
        selected = frame.loc[frame["unit"] == unit]
        matrix = (
            selected.pivot(index="base", columns="position_1based", values="weight")
            .reindex(index=bases)
            .to_numpy()
        )
        image = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_yticks(range(len(bases)), bases)
        ax.set_ylabel(f"Unit {unit}")
        ax.set_xlabel("Sequence position (1-based)")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, shrink=0.65, pad=0.02)
        colorbar.set_label("Weight")
    _save(fig, output_dir, "integrin_motif_weights", formats)


def render_qubo(source_data: Path, output_dir: Path, formats: tuple[str, ...]) -> None:
    frame = pd.read_csv(source_data / "distance/top1000_candidates.csv")
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.4), constrained_layout=True)
    for row, dataset in enumerate(DATASET_ORDER):
        values = frame.loc[frame["dataset"] == dataset]
        axes[row, 0].scatter(
            values["rank"],
            values["objective"],
            c=values["distance_all"],
            cmap="viridis",
            s=7,
            alpha=0.75,
            edgecolor="none",
        )
        axes[row, 0].set_xscale("log")
        axes[row, 0].set_xlabel("QUBO solution rank")
        axes[row, 0].set_ylabel("Design objective")
        axes[row, 0].set_title(TARGET_LABELS[dataset])
        distances = values["distance_all"].astype(int)
        bins = np.arange(distances.min() - 0.5, distances.max() + 1.5)
        axes[row, 1].hist(distances, bins=bins, color=DATASET_COLORS[dataset], alpha=0.85)
        axes[row, 1].set_xlabel("Distance to all-round observed set")
        axes[row, 1].set_ylabel("Solutions")
        axes[row, 1].set_title(TARGET_LABELS[dataset])
    _save(fig, output_dir, "qubo_candidate_summary", formats)


RENDERERS: dict[str, Callable[[Path, Path, tuple[str, ...]], None]] = {
    "model-comparison": render_model_comparison,
    "per-sequence": render_per_sequence,
    "spr": render_spr,
    "solver-ranks": render_solver_ranks,
    "learning-curves": render_learning_curves,
    "beta-schedules": render_beta_schedules,
    "energy-distributions": render_energy_distributions,
    "integrin-weights": render_integrin_weights,
    "integrin-motifs": render_integrin_motifs,
    "qubo": render_qubo,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-data",
        type=Path,
        default=repository_root / "paper_results/source_data",
    )
    parser.add_argument("--output-dir", type=Path, default=repository_root / "reproduced_figures")
    parser.add_argument(
        "--figures",
        default="all",
        help=f"Comma-separated renderers or 'all': {', '.join(RENDERERS)}",
    )
    parser.add_argument("--formats", default="pdf", help="Comma-separated output formats")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_data = args.source_data.resolve()
    if not (source_data / "manifest.json").is_file():
        raise FileNotFoundError(f"publication source-data bundle not found: {source_data}")
    requested = list(RENDERERS) if args.figures == "all" else args.figures.split(",")
    unknown = sorted(set(requested) - set(RENDERERS))
    if unknown:
        raise ValueError(f"unknown figure renderer(s): {', '.join(unknown)}")
    formats = tuple(value.strip().lstrip(".") for value in args.formats.split(",") if value.strip())
    if not formats:
        raise ValueError("at least one output format is required")

    _style()
    for name in requested:
        RENDERERS[name](source_data, args.output_dir, formats)
    print(f"Rendered {len(requested)} publication figure set(s) in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
