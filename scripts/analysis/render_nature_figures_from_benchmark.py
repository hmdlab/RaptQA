"""Render Nature-style camera-ready figures from fair benchmark outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MM_TO_IN = 1.0 / 25.4
NATURE_SINGLE_COL_IN = 89.0 * MM_TO_IN
NATURE_DOUBLE_COL_IN = 183.0 * MM_TO_IN
COLORS = {
    "sqbm": "#111111",
    "neal": "#0072B2",
    "ptemcee": "#D55E00",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 220,
            "savefig.dpi": 600,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.14,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _render_main_overview(
    method_summary: pd.DataFrame,
    seed_df: pd.DataFrame,
    out_base: Path,
) -> None:
    datasets = sorted(method_summary["dataset"].unique().tolist())

    fig, axes = plt.subplots(1, 2, figsize=(NATURE_DOUBLE_COL_IN, 2.8))
    ax_a, ax_b = axes

    x = np.arange(len(datasets), dtype=float)
    width = 0.35
    for idx, method in enumerate(["neal", "ptemcee"]):
        rows = method_summary[method_summary["method"] == method].set_index("dataset").loc[datasets]
        mean_gap = rows["gap_to_sqbm_mean"].to_numpy(dtype=float)
        std_gap = rows["gap_to_sqbm_std"].to_numpy(dtype=float)
        offset = (idx - 0.5) * width
        ax_a.bar(
            x + offset,
            mean_gap,
            width=width,
            color=COLORS[method],
            alpha=0.78,
            label=method,
        )
        ax_a.errorbar(
            x + offset,
            mean_gap,
            yerr=std_gap,
            fmt="none",
            ecolor=COLORS[method],
            elinewidth=0.9,
            capsize=2.5,
        )
    ax_a.axhline(0.0, color=COLORS["sqbm"], linewidth=1.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(datasets)
    ax_a.set_ylabel("Gap to SQBM min energy")
    ax_a.set_title("Minimum Energy Gap (Mean ± s.d., 10 seeds)")
    ax_a.grid(True, axis="y")
    ax_a.legend(frameon=False, loc="upper left")
    _panel_label(ax_a, "A")

    # Violin + jitter by dataset and method
    pos_base = np.arange(len(datasets), dtype=float)
    off = {"neal": -0.18, "ptemcee": 0.18}
    for method in ["neal", "ptemcee"]:
        positions = pos_base + off[method]
        values = [
            seed_df[(seed_df["dataset"] == ds) & (seed_df["method"] == method)][
                "min_energy"
            ].to_numpy(dtype=float)
            for ds in datasets
        ]
        violins = ax_b.violinplot(
            values,
            positions=positions,
            widths=0.3,
            showmeans=True,
            showextrema=False,
        )
        for body in violins["bodies"]:
            body.set_facecolor(COLORS[method])
            body.set_edgecolor(COLORS[method])
            body.set_alpha(0.20)
            body.set_linewidth(0.7)

        rng = np.random.default_rng(2718 + (1 if method == "neal" else 2))
        for pos, vals in zip(positions, values):
            if vals.size == 0:
                continue
            jitter = rng.normal(0.0, 0.025, size=vals.size)
            ax_b.scatter(
                np.full(vals.size, pos) + jitter,
                vals,
                s=10,
                color=COLORS[method],
                alpha=0.55,
                linewidths=0.0,
            )

    sqbm_lookup = (
        method_summary.groupby("dataset", as_index=True)["sqbm_min_energy"].first().to_dict()
    )
    sqbm_vals = np.asarray([float(sqbm_lookup[ds]) for ds in datasets], dtype=float)
    ax_b.plot(
        pos_base,
        sqbm_vals,
        marker="o",
        markersize=3.0,
        linewidth=1.0,
        color=COLORS["sqbm"],
        label="sqbm",
    )

    ax_b.set_xticks(pos_base)
    ax_b.set_xticklabels(datasets)
    ax_b.set_ylabel("Minimum energy")
    ax_b.set_title("Seed-wise Minima Distribution")
    ax_b.grid(True, axis="y")
    ax_b.legend(frameon=False, loc="lower left")
    _panel_label(ax_b, "B")

    fig.tight_layout()
    _save(fig, out_base)


def _render_rank_grid(
    rank_stats: Dict[str, pd.DataFrame],
    *,
    top_n: int,
    out_base: Path,
) -> None:
    datasets = sorted(rank_stats.keys())
    fig, axes = plt.subplots(1, len(datasets), figsize=(NATURE_DOUBLE_COL_IN, 2.5), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for idx, (ax, ds) in enumerate(zip(axes, datasets)):
        df = rank_stats[ds]
        limit = min(int(top_n), len(df))
        sub = df.iloc[:limit]
        x = sub["rank"].to_numpy(dtype=int)
        ax.plot(x, sub["sqbm"], color=COLORS["sqbm"], linewidth=1.4, label="sqbm")
        ax.plot(x, sub["neal_median"], color=COLORS["neal"], linewidth=1.2, label="neal")
        ax.fill_between(x, sub["neal_q25"], sub["neal_q75"], color=COLORS["neal"], alpha=0.18)
        ax.plot(
            x,
            sub["ptemcee_median"],
            color=COLORS["ptemcee"],
            linewidth=1.2,
            label="ptemcee",
        )
        ax.fill_between(
            x,
            sub["ptemcee_q25"],
            sub["ptemcee_q75"],
            color=COLORS["ptemcee"],
            alpha=0.18,
        )
        ax.set_title(ds)
        ax.set_xlabel("Rank")
        if idx == 0:
            ax.set_ylabel("Energy")
        ax.grid(True, axis="both")
        if idx == 0:
            _panel_label(ax, "A")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05)
    )
    fig.tight_layout()
    _save(fig, out_base)


def _quantile_series(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if values.size == 0:
        n = values.shape[1] if values.ndim == 2 else 0
        nan = np.full((n,), np.nan, dtype=np.float64)
        return nan, nan, nan
    med = np.nanmedian(values, axis=0)
    q25 = np.nanpercentile(values, 25, axis=0)
    q75 = np.nanpercentile(values, 75, axis=0)
    return med, q25, q75


def _make_eval_matrix(df: pd.DataFrame, method: str, x_max: int) -> np.ndarray:
    rows: List[np.ndarray] = []
    subset = df[df["method"] == method]
    for _, s in subset.groupby("seed"):
        vals = s.sort_values("eval_idx")["best_so_far"].to_numpy(dtype=float)
        if vals.size == 0:
            continue
        row = np.full((x_max,), np.nan, dtype=np.float64)
        upto = min(x_max, vals.size)
        row[:upto] = vals[:upto]
        if upto < x_max:
            row[upto:] = vals[upto - 1]
        rows.append(row)
    return np.vstack(rows) if rows else np.empty((0, x_max), dtype=np.float64)


def _make_time_matrix(df: pd.DataFrame, method: str, t_grid: np.ndarray) -> np.ndarray:
    rows: List[np.ndarray] = []
    subset = df[df["method"] == method]
    for _, s in subset.groupby("seed"):
        ordered = s.sort_values("time_ratio")
        t = ordered["time_ratio"].to_numpy(dtype=float)
        e = ordered["best_so_far"].to_numpy(dtype=float)
        if t.size == 0:
            continue
        idx = np.searchsorted(t, t_grid, side="right") - 1
        row = np.full((t_grid.size,), np.nan, dtype=np.float64)
        valid = idx >= 0
        row[valid] = e[idx[valid]]
        rows.append(row)
    return np.vstack(rows) if rows else np.empty((0, t_grid.size), dtype=np.float64)


def _render_convergence_grid(
    progress: Dict[str, pd.DataFrame],
    dataset_meta: Dict[str, dict],
    *,
    out_eval_base: Path,
    out_time_base: Path,
) -> None:
    datasets = sorted(progress.keys())

    # Evaluation-count grid
    fig_eval, axes_eval = plt.subplots(1, len(datasets), figsize=(NATURE_DOUBLE_COL_IN, 2.5))
    if len(datasets) == 1:
        axes_eval = [axes_eval]
    for idx, (ax, ds) in enumerate(zip(axes_eval, datasets)):
        meta = dataset_meta[ds]
        sqbm_min = float(meta["sqbm_min_energy"])
        x_max = int(meta["sqbm_condition"]["num_solves"])
        x = np.arange(1, x_max + 1, dtype=int)
        neal = _make_eval_matrix(progress[ds], "neal", x_max=x_max)
        pt = _make_eval_matrix(progress[ds], "ptemcee", x_max=x_max)
        n_med, n_q25, n_q75 = _quantile_series(neal)
        p_med, p_q25, p_q75 = _quantile_series(pt)

        ax.axhline(sqbm_min, color=COLORS["sqbm"], linewidth=1.3, label="sqbm min")
        ax.plot(x, n_med, color=COLORS["neal"], linewidth=1.2, label="neal")
        ax.fill_between(x, n_q25, n_q75, color=COLORS["neal"], alpha=0.18)
        ax.plot(x, p_med, color=COLORS["ptemcee"], linewidth=1.2, label="ptemcee")
        ax.fill_between(x, p_q25, p_q75, color=COLORS["ptemcee"], alpha=0.18)
        ax.set_title(ds)
        ax.set_xlabel("Evaluations")
        if idx == 0:
            ax.set_ylabel("Best-so-far energy")
            _panel_label(ax, "A")
        ax.grid(True, axis="both")

    handles, labels = axes_eval[0].get_legend_handles_labels()
    fig_eval.legend(
        handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05)
    )
    fig_eval.tight_layout()
    _save(fig_eval, out_eval_base)

    # Normalized-time grid
    fig_time, axes_time = plt.subplots(1, len(datasets), figsize=(NATURE_DOUBLE_COL_IN, 2.5))
    if len(datasets) == 1:
        axes_time = [axes_time]
    for idx, (ax, ds) in enumerate(zip(axes_time, datasets)):
        meta = dataset_meta[ds]
        sqbm_min = float(meta["sqbm_min_energy"])
        sqbm_nominal_sec = (float(meta["sqbm_condition"]["timeout_ms"]) / 1000.0) * float(
            meta["sqbm_condition"]["num_solves"]
        )
        df = progress[ds].copy()
        df["time_ratio"] = df["time_sec"] / max(sqbm_nominal_sec, 1e-9)
        upper = max(1.0, float(df["time_ratio"].max()) * 1.3)
        t_grid = np.logspace(np.log10(1e-4), np.log10(upper), 220)
        neal = _make_time_matrix(df, "neal", t_grid=t_grid)
        pt = _make_time_matrix(df, "ptemcee", t_grid=t_grid)
        n_med, n_q25, n_q75 = _quantile_series(neal)
        p_med, p_q25, p_q75 = _quantile_series(pt)

        ax.axhline(sqbm_min, color=COLORS["sqbm"], linewidth=1.3, label="sqbm min")
        ax.axvline(1.0, color="#666666", linestyle="--", linewidth=0.95, label="sqbm budget")
        ax.plot(t_grid, n_med, color=COLORS["neal"], linewidth=1.2, label="neal")
        ax.fill_between(t_grid, n_q25, n_q75, color=COLORS["neal"], alpha=0.18)
        ax.plot(t_grid, p_med, color=COLORS["ptemcee"], linewidth=1.2, label="ptemcee")
        ax.fill_between(t_grid, p_q25, p_q75, color=COLORS["ptemcee"], alpha=0.18)
        ax.set_xscale("log")
        ax.set_title(ds)
        ax.set_xlabel("Elapsed / (sqbm timeout × solves)")
        if idx == 0:
            ax.set_ylabel("Best-so-far energy")
            _panel_label(ax, "B")
        ax.grid(True, which="both", axis="both")

    handles, labels = axes_time[0].get_legend_handles_labels()
    fig_time.legend(
        handles, labels, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05)
    )
    fig_time.tight_layout()
    _save(fig_time, out_time_base)


def _load_inputs(
    input_dir: Path,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, dict]
]:
    method_summary = pd.read_csv(input_dir / "method_summary.csv")
    seed_df = pd.read_csv(input_dir / "seedwise_min_energy.csv")
    run_meta = json.loads((input_dir / "run_metadata.json").read_text(encoding="utf-8"))
    datasets = list(run_meta.get("datasets", []))

    rank_stats: Dict[str, pd.DataFrame] = {}
    progress: Dict[str, pd.DataFrame] = {}
    details: Dict[str, dict] = {}
    for ds in datasets:
        ds_dir = input_dir / ds
        rank_stats[ds] = pd.read_csv(ds_dir / "rank_energy_stats.csv")
        progress[ds] = pd.read_csv(ds_dir / "progress_trace.csv")
        details[ds] = json.loads((ds_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    return method_summary, seed_df, rank_stats, progress, details


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render integrated Nature-style figures from benchmark outputs.",
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Benchmark result directory.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure output directory (default: <input-dir>/nature_ready).",
    )
    parser.add_argument(
        "--top-n-rank",
        type=int,
        default=200,
        help="Top-N ranks to show in rank profile grid.",
    )
    args = parser.parse_args(argv)

    _configure_style()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (input_dir / "nature_ready").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    method_summary, seed_df, rank_stats, progress, details = _load_inputs(input_dir)

    _render_main_overview(
        method_summary=method_summary,
        seed_df=seed_df,
        out_base=output_dir / "fig_main_overview",
    )
    _render_rank_grid(
        rank_stats=rank_stats,
        top_n=int(args.top_n_rank),
        out_base=output_dir / "fig_rank_profiles_grid",
    )
    _render_convergence_grid(
        progress=progress,
        dataset_meta=details,
        out_eval_base=output_dir / "fig_eval_convergence_grid",
        out_time_base=output_dir / "fig_time_budget_grid",
    )

    (output_dir / "render_metadata.json").write_text(
        json.dumps(
            {
                "input_dir": str(input_dir),
                "top_n_rank": int(args.top_n_rank),
                "generated_files": sorted([p.name for p in output_dir.iterdir() if p.is_file()]),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[INFO] Nature-style figures written to: {output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
