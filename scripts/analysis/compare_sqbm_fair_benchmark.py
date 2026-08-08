"""Fair SQBM vs classical sampler benchmark with publication-ready plots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.analysis.compare_sqbm_classical_samplers import (
    SamplerRanking,
    _find_checkpoint,
    _load_sqbm_conditions,
    _load_sqbm_sequences,
    infer_datasets,
    rank_sequences_by_energy,
    run_neal_sampling,
    run_ptemcee_sampling,
)
from selex_rbm.qubo.builder import load_rbm_parameters

NATURE_SINGLE_COL_IN = 89.0 / 25.4
NATURE_DOUBLE_COL_IN = 183.0 / 25.4
_PROGRESS_TRACE_COLUMNS = ["dataset", "method", "seed", "eval_idx", "best_so_far", "time_sec"]
_RANK_AUDIT_COLUMNS = [
    "dataset",
    "method",
    "seed_base",
    "sampler_seed",
    "rank",
    "sequence",
    "energy",
]
_METADATA_AUDIT_COLUMNS = [
    "dataset",
    "method",
    "seed_base",
    "sampler_seed",
    "status",
    "elapsed_sec",
    "ranked_sequences",
    "metadata_json",
]


@dataclass(frozen=True)
class FairBudget:
    weight_constraint: float
    sqbm_num_solves: int
    sqbm_timeout_ms: int
    neal_num_reads: int
    ptemcee_target_samples: int
    ptemcee_nwalkers: int
    ptemcee_iterations: int


@dataclass(frozen=True)
class ClassicalSeedResult:
    seed_base: int
    neal: SamplerRanking
    ptemcee: SamplerRanking


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_provenance(path: Path) -> Dict[str, str]:
    resolved = path.expanduser().resolve()
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def _condition_source_path(
    *,
    model_data_dir: Path,
    condition: Mapping[str, object],
) -> Optional[Path]:
    source = str(condition.get("source", ""))
    if source.startswith("manifest:"):
        return model_data_dir / "postprocess_manifests" / source.removeprefix("manifest:")
    if source.startswith("log:"):
        return model_data_dir / "logs" / source.removeprefix("log:")
    if source == "provenance":
        return model_data_dir / "PROVENANCE.md"
    return None


def _sampler_completion_status(
    *,
    method: str,
    metadata: Mapping[str, object],
    ranked_sequences: int,
) -> str:
    if ranked_sequences <= 0:
        return "no_ranked_sequences"
    if method == "neal":
        requested = int(metadata.get("num_reads", 0))
        completed = int(metadata.get("num_reads_completed", requested))
        if completed < requested:
            return "time_limit_reached"
    elif method == "ptemcee":
        burn_in = int(metadata.get("burn_in", 0))
        burn_in_executed = int(metadata.get("burn_in_executed", burn_in))
        iterations = int(metadata.get("iterations", 0))
        iterations_executed = int(metadata.get("iterations_executed", iterations))
        if burn_in_executed < burn_in or iterations_executed < iterations:
            return "time_limit_reached"
    return "completed"


def build_seed_audit_records(
    *,
    dataset: str,
    result: ClassicalSeedResult,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rank_rows: List[Dict[str, object]] = []
    metadata_rows: List[Dict[str, object]] = []
    samplers = (
        ("neal", int(result.seed_base) + 1, result.neal),
        ("ptemcee", int(result.seed_base) + 2, result.ptemcee),
    )
    for method, sampler_seed, sampler in samplers:
        for rank, (sequence, energy) in enumerate(sampler.ranked, start=1):
            rank_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "seed_base": int(result.seed_base),
                    "sampler_seed": int(sampler_seed),
                    "rank": int(rank),
                    "sequence": str(sequence),
                    "energy": float(energy),
                }
            )

        metadata = dict(sampler.metadata)
        metadata_row: Dict[str, object] = {
            "dataset": dataset,
            "method": method,
            "seed_base": int(result.seed_base),
            "sampler_seed": int(sampler_seed),
            "status": _sampler_completion_status(
                method=method,
                metadata=metadata,
                ranked_sequences=len(sampler.ranked),
            ),
            "elapsed_sec": float(metadata.get("elapsed_sec", float("nan"))),
            "ranked_sequences": int(len(sampler.ranked)),
            "metadata_json": json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        }
        for key, value in metadata.items():
            if key not in metadata_row:
                metadata_row[key] = value
        metadata_rows.append(metadata_row)
    return rank_rows, metadata_rows


def write_dataset_seed_audit(
    *,
    dataset_dir: Path,
    dataset: str,
    results: Sequence[ClassicalSeedResult],
) -> List[Dict[str, object]]:
    rank_path = dataset_dir / "seedwise_ranked_sequences.csv"
    metadata_records: List[Dict[str, object]] = []
    with rank_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_RANK_AUDIT_COLUMNS)
        writer.writeheader()
        for result in results:
            rank_rows, rows = build_seed_audit_records(dataset=dataset, result=result)
            writer.writerows(rank_rows)
            metadata_records.extend(rows)

    metadata_frame = pd.DataFrame(metadata_records)
    metadata_extras = sorted(
        column for column in metadata_frame.columns if column not in _METADATA_AUDIT_COLUMNS
    )
    metadata_frame = metadata_frame[_METADATA_AUDIT_COLUMNS + metadata_extras]
    metadata_frame.to_csv(
        dataset_dir / "seedwise_sampler_metadata.csv",
        index=False,
        encoding="utf-8",
    )
    return metadata_records


_CLASSICAL_WORKER_CTX: Optional[Dict[str, object]] = None


def _init_classical_worker(
    params: object,
    weight_constraint: float,
    seed_top_k: int,
    budget: FairBudget,
    classical_time_limit_sec: Optional[float],
    neal_num_sweeps: int,
    neal_batch_reads: int,
    ptemcee_ntemps: int,
    ptemcee_burn_in: int,
    ptemcee_thin: int,
    ptemcee_tmax: float,
    trace_max_points: Optional[int],
) -> None:
    global _CLASSICAL_WORKER_CTX
    _CLASSICAL_WORKER_CTX = {
        "params": params,
        "weight_constraint": float(weight_constraint),
        "seed_top_k": int(seed_top_k),
        "budget": budget,
        "classical_time_limit_sec": classical_time_limit_sec,
        "neal_num_sweeps": int(neal_num_sweeps),
        "neal_batch_reads": int(neal_batch_reads),
        "ptemcee_ntemps": int(ptemcee_ntemps),
        "ptemcee_burn_in": int(ptemcee_burn_in),
        "ptemcee_thin": int(ptemcee_thin),
        "ptemcee_tmax": float(ptemcee_tmax),
        "trace_max_points": trace_max_points,
    }


def _run_classical_seed_worker(seed_base: int) -> ClassicalSeedResult:
    ctx = _CLASSICAL_WORKER_CTX
    if ctx is None:
        raise RuntimeError("Classical worker context is not initialized.")
    return _run_classical_seed(seed_base=int(seed_base), **ctx)


def _run_classical_seed(
    *,
    params: object,
    weight_constraint: float,
    seed_base: int,
    seed_top_k: int,
    budget: FairBudget,
    classical_time_limit_sec: Optional[float],
    neal_num_sweeps: int,
    neal_batch_reads: int,
    ptemcee_ntemps: int,
    ptemcee_burn_in: int,
    ptemcee_thin: int,
    ptemcee_tmax: float,
    trace_max_points: Optional[int],
) -> ClassicalSeedResult:
    neal = run_neal_sampling(
        params=params,
        weight_constraint=float(weight_constraint),
        top_k=int(seed_top_k),
        num_reads=int(budget.neal_num_reads),
        num_sweeps=int(neal_num_sweeps),
        seed=int(seed_base) + 1,
        max_time_sec=classical_time_limit_sec,
        batch_reads=int(neal_batch_reads),
        record_energies=False,
        trace_max_points=trace_max_points,
    )
    ptemcee = run_ptemcee_sampling(
        params=params,
        top_k=int(seed_top_k),
        ntemps=int(ptemcee_ntemps),
        nwalkers=int(budget.ptemcee_nwalkers),
        burn_in=int(ptemcee_burn_in),
        iterations=int(budget.ptemcee_iterations),
        thin=max(1, int(ptemcee_thin)),
        tmax=float(ptemcee_tmax),
        seed=int(seed_base) + 2,
        max_time_sec=classical_time_limit_sec,
        record_energies=False,
        trace_max_points=trace_max_points,
    )
    return ClassicalSeedResult(seed_base=int(seed_base), neal=neal, ptemcee=ptemcee)


def resolve_ptemcee_nwalkers(sequence_length: int, requested: Optional[int]) -> int:
    if requested is None:
        nwalkers = (2 * sequence_length) + 2
    else:
        nwalkers = int(requested)

    if nwalkers <= 2 * sequence_length:
        nwalkers = (2 * sequence_length) + 2
    if nwalkers % 2 != 0:
        nwalkers += 1
    return nwalkers


def resolve_ptemcee_iterations_for_target_samples(
    *,
    target_samples: int,
    nwalkers: int,
    thin: int,
) -> int:
    if target_samples <= 0:
        return 1
    thin_resolved = max(1, int(thin))
    steps = int(math.ceil(float(target_samples) / float(max(1, nwalkers))))
    return max(1, steps * thin_resolved)


def aggregate_rank_statistics(
    rankings: Sequence[Sequence[Tuple[str, float]]],
    *,
    top_k: int,
    prefix: str,
) -> pd.DataFrame:
    matrix = np.full((len(rankings), top_k), np.nan, dtype=np.float64)
    for i, ranked in enumerate(rankings):
        energies = [float(energy) for _, energy in ranked[:top_k]]
        if energies:
            matrix[i, : len(energies)] = energies

    median = np.full((top_k,), np.nan, dtype=np.float64)
    q25 = np.full((top_k,), np.nan, dtype=np.float64)
    q75 = np.full((top_k,), np.nan, dtype=np.float64)
    mean = np.full((top_k,), np.nan, dtype=np.float64)
    std = np.full((top_k,), np.nan, dtype=np.float64)
    n = np.sum(np.isfinite(matrix), axis=0)

    for rank_idx in range(top_k):
        if n[rank_idx] <= 0:
            continue
        col = matrix[:, rank_idx]
        valid = col[np.isfinite(col)]
        if valid.size == 0:
            continue
        median[rank_idx] = float(np.median(valid))
        q25[rank_idx] = float(np.percentile(valid, 25))
        q75[rank_idx] = float(np.percentile(valid, 75))
        mean[rank_idx] = float(np.mean(valid))
        std[rank_idx] = float(np.std(valid, ddof=0))

    return pd.DataFrame(
        {
            "rank": np.arange(1, top_k + 1, dtype=int),
            f"{prefix}_median": median,
            f"{prefix}_q25": q25,
            f"{prefix}_q75": q75,
            f"{prefix}_mean": mean,
            f"{prefix}_std": std,
            f"{prefix}_n": n,
        }
    )


def pool_rankings(
    rankings: Sequence[Sequence[Tuple[str, float]]],
    *,
    top_k: int,
) -> List[Tuple[str, float]]:
    best: Dict[str, float] = {}
    for ranked in rankings:
        for seq, energy in ranked:
            try:
                score = float(energy)
            except (TypeError, ValueError):
                continue
            previous = best.get(seq)
            if previous is None or score < previous:
                best[seq] = score
    ordered = sorted(best.items(), key=lambda item: (item[1], item[0]))
    return ordered[: int(top_k)]


def build_best_so_far_trace(
    *,
    energies: Sequence[float],
    elapsed_sec: float,
    max_points: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray([float(e) for e in energies if np.isfinite(float(e))], dtype=np.float64)
    if values.size == 0:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
    if max_points is not None and max_points > 0:
        values = values[: int(max_points)]
    eval_idx = np.arange(1, values.size + 1, dtype=np.int64)
    best = np.minimum.accumulate(values)
    if values.size == 1:
        times = np.array([max(float(elapsed_sec), 1e-9)], dtype=np.float64)
    else:
        times = np.linspace(
            float(elapsed_sec) / float(values.size),
            max(float(elapsed_sec), 1e-9),
            values.size,
            dtype=np.float64,
        )
    return eval_idx, best, times


def downsample_trace(
    eval_idx: np.ndarray,
    best: np.ndarray,
    times: np.ndarray,
    *,
    max_points: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_points is None:
        return eval_idx, best, times
    limit = int(max_points)
    if limit <= 0:
        return eval_idx[:0], best[:0], times[:0]
    if eval_idx.size <= limit:
        return eval_idx, best, times
    selector = np.unique(np.linspace(0, eval_idx.size - 1, limit).round().astype(int))
    return eval_idx[selector], best[selector], times[selector]


def _build_eval_matrix(
    progress_df: pd.DataFrame,
    *,
    method: str,
    x_max: int,
) -> np.ndarray:
    rows: List[np.ndarray] = []
    subset = progress_df[progress_df["method"] == method]
    for _, seed_df in subset.groupby("seed"):
        ordered = seed_df.sort_values("eval_idx")
        vals = ordered["best_so_far"].to_numpy(dtype=np.float64)
        row = np.full((x_max,), np.nan, dtype=np.float64)
        if vals.size == 0:
            continue
        upto = min(x_max, vals.size)
        row[:upto] = vals[:upto]
        if upto < x_max:
            row[upto:] = vals[upto - 1]
        rows.append(row)
    if not rows:
        return np.empty((0, x_max), dtype=np.float64)
    return np.vstack(rows)


def _build_time_matrix(
    progress_df: pd.DataFrame,
    *,
    method: str,
    t_grid: np.ndarray,
    time_col: str,
) -> np.ndarray:
    rows: List[np.ndarray] = []
    subset = progress_df[progress_df["method"] == method]
    for _, seed_df in subset.groupby("seed"):
        ordered = seed_df.sort_values(time_col)
        t_vals = ordered[time_col].to_numpy(dtype=np.float64)
        e_vals = ordered["best_so_far"].to_numpy(dtype=np.float64)
        if t_vals.size == 0:
            continue
        row = np.full((t_grid.size,), np.nan, dtype=np.float64)
        idx = np.searchsorted(t_vals, t_grid, side="right") - 1
        valid = idx >= 0
        row[valid] = e_vals[idx[valid]]
        rows.append(row)
    if not rows:
        return np.empty((0, t_grid.size), dtype=np.float64)
    return np.vstack(rows)


def _quantiles_from_matrix(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matrix.size == 0 or matrix.shape[0] == 0:
        shape = matrix.shape[1] if matrix.ndim == 2 else 0
        nan = np.full((shape,), np.nan, dtype=np.float64)
        return nan, nan, nan

    med = np.full((matrix.shape[1],), np.nan, dtype=np.float64)
    q25 = np.full((matrix.shape[1],), np.nan, dtype=np.float64)
    q75 = np.full((matrix.shape[1],), np.nan, dtype=np.float64)
    for idx in range(matrix.shape[1]):
        col = matrix[:, idx]
        valid = col[np.isfinite(col)]
        if valid.size == 0:
            continue
        med[idx] = float(np.median(valid))
        q25[idx] = float(np.percentile(valid, 25))
        q75[idx] = float(np.percentile(valid, 75))
    return med, q25, q75


def configure_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 220,
            "savefig.dpi": 600,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 8.0,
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


def _save_figure_variants(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")


def plot_rank_curve_publication(
    *,
    dataset: str,
    rank_df: pd.DataFrame,
    plot_top_n: int,
    out_base: Path,
) -> None:
    x = rank_df["rank"].to_numpy(dtype=int)
    limit = min(plot_top_n, len(x))
    x = x[:limit]
    sqbm = rank_df["sqbm"].to_numpy(dtype=float)[:limit]
    neal_med = rank_df["neal_median"].to_numpy(dtype=float)[:limit]
    neal_q25 = rank_df["neal_q25"].to_numpy(dtype=float)[:limit]
    neal_q75 = rank_df["neal_q75"].to_numpy(dtype=float)[:limit]
    pt_med = rank_df["ptemcee_median"].to_numpy(dtype=float)[:limit]
    pt_q25 = rank_df["ptemcee_q25"].to_numpy(dtype=float)[:limit]
    pt_q75 = rank_df["ptemcee_q75"].to_numpy(dtype=float)[:limit]

    fig, ax = plt.subplots(figsize=(NATURE_DOUBLE_COL_IN, 2.5))
    ax.plot(x, sqbm, color="#111111", linewidth=2.0, label="SQBM")
    ax.plot(x, neal_med, color="#1f77b4", linewidth=1.8, label="neal median")
    ax.fill_between(x, neal_q25, neal_q75, color="#1f77b4", alpha=0.20, linewidth=0.0)
    ax.plot(x, pt_med, color="#d62728", linewidth=1.8, label="ptemcee median")
    ax.fill_between(x, pt_q25, pt_q75, color="#d62728", alpha=0.20, linewidth=0.0)

    ax.set_xlabel("Rank")
    ax.set_ylabel("Energy (lower is better)")
    ax.set_title(f"{dataset} top-rank energy profile (median ± IQR)")
    ax.grid(True, axis="both")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    _save_figure_variants(fig, out_base)
    plt.close(fig)


def plot_min_energy_publication(
    *,
    seed_df: pd.DataFrame,
    sqbm_min_map: Mapping[str, float],
    datasets: Sequence[str],
    out_base: Path,
) -> None:
    fig, axes = plt.subplots(1, len(datasets), figsize=(NATURE_DOUBLE_COL_IN, 2.8), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        subset = seed_df[seed_df["dataset"] == dataset]
        neal_vals = subset[subset["method"] == "neal"]["min_energy"].to_numpy(dtype=float)
        pt_vals = subset[subset["method"] == "ptemcee"]["min_energy"].to_numpy(dtype=float)
        neal_vals = neal_vals[np.isfinite(neal_vals)]
        pt_vals = pt_vals[np.isfinite(pt_vals)]
        colors = ["#1f77b4", "#d62728"]
        for position, values, color in zip(
            [1, 2],
            [neal_vals, pt_vals],
            colors,
        ):
            if values.size < 2:
                continue
            parts = ax.violinplot(
                [values],
                positions=[position],
                widths=0.8,
                showmeans=True,
                showextrema=False,
            )
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_alpha(0.22)
                body.set_edgecolor(color)
                body.set_linewidth(0.8)

        rng = np.random.default_rng(12345 + sum(ord(ch) for ch in dataset))
        for x0, values, color in [(1, neal_vals, "#1f77b4"), (2, pt_vals, "#d62728")]:
            if values.size == 0:
                continue
            jitter = rng.normal(loc=0.0, scale=0.04, size=values.size)
            ax.scatter(
                np.full(values.size, x0, dtype=float) + jitter,
                values,
                s=12,
                color=color,
                alpha=0.55,
                linewidths=0,
            )

        sqbm_min = float(sqbm_min_map[dataset])
        ax.axhline(sqbm_min, color="#111111", linestyle="--", linewidth=1.5, label="SQBM min")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["neal", "ptemcee"])
        ax.set_title(dataset)
        ax.grid(True, axis="y")
        ax.set_ylabel("Minimum energy across top-1000")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, frameon=False, loc="upper center", ncol=1)
    fig.suptitle("Fair benchmark minima by dataset", y=1.03, fontsize=8.5)
    fig.tight_layout()
    _save_figure_variants(fig, out_base)
    plt.close(fig)


def plot_gap_to_sqbm(
    *,
    method_summary: pd.DataFrame,
    out_base: Path,
) -> None:
    methods = ["neal", "ptemcee"]
    datasets = sorted(method_summary["dataset"].unique().tolist())
    x = np.arange(len(datasets))
    width = 0.36

    fig, ax = plt.subplots(figsize=(NATURE_DOUBLE_COL_IN, 2.5))
    for idx, method in enumerate(methods):
        rows = method_summary[method_summary["method"] == method].set_index("dataset").loc[datasets]
        mean_gap = rows["gap_to_sqbm_mean"].to_numpy(dtype=float)
        std_gap = rows["gap_to_sqbm_std"].to_numpy(dtype=float)
        offset = (idx - 0.5) * width
        color = "#1f77b4" if method == "neal" else "#d62728"
        ax.bar(x + offset, mean_gap, width=width, color=color, alpha=0.75, label=method)
        ax.errorbar(
            x + offset,
            mean_gap,
            yerr=std_gap,
            fmt="none",
            ecolor=color,
            elinewidth=1.0,
            capsize=3.0,
        )

    ax.axhline(0.0, color="#111111", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Gap to SQBM minimum (classical - SQBM)")
    ax.set_title("Classical samplers relative to SQBM (mean ± s.d. across seeds)")
    ax.grid(True, axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_figure_variants(fig, out_base)
    plt.close(fig)


def plot_eval_convergence_publication(
    *,
    dataset: str,
    progress_df: pd.DataFrame,
    sqbm_min: float,
    sqbm_num_solves: int,
    out_base: Path,
) -> None:
    x_max = int(max(1, sqbm_num_solves))
    x = np.arange(1, x_max + 1, dtype=int)

    neal_matrix = _build_eval_matrix(progress_df, method="neal", x_max=x_max)
    pt_matrix = _build_eval_matrix(progress_df, method="ptemcee", x_max=x_max)
    neal_med, neal_q25, neal_q75 = _quantiles_from_matrix(neal_matrix)
    pt_med, pt_q25, pt_q75 = _quantiles_from_matrix(pt_matrix)

    fig, ax = plt.subplots(figsize=(NATURE_DOUBLE_COL_IN, 2.5))
    if np.isfinite(sqbm_min):
        ax.axhline(float(sqbm_min), color="#111111", linewidth=1.8, label="SQBM min")
    ax.plot(x, neal_med, color="#1f77b4", linewidth=1.6, label="neal median")
    ax.fill_between(x, neal_q25, neal_q75, color="#1f77b4", alpha=0.20, linewidth=0.0)
    ax.plot(x, pt_med, color="#d62728", linewidth=1.6, label="ptemcee median")
    ax.fill_between(x, pt_q25, pt_q75, color="#d62728", alpha=0.20, linewidth=0.0)

    ax.set_xlabel("Evaluations (matched to SQBM solves)")
    ax.set_ylabel("Best-so-far energy")
    ax.set_title(f"{dataset} convergence by evaluation count")
    ax.grid(True, axis="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_figure_variants(fig, out_base)
    plt.close(fig)


def plot_time_budget_context_publication(
    *,
    dataset: str,
    progress_df: pd.DataFrame,
    sqbm_min: float,
    sqbm_nominal_sec: float,
    out_base: Path,
) -> None:
    if progress_df.empty:
        print(f"[WARN] {dataset}: progress trace is empty; skipping time-budget plot.")
        return
    t_ref = max(float(sqbm_nominal_sec), 1e-9)
    prepared = progress_df.copy()
    prepared["time_ratio"] = prepared["time_sec"] / t_ref
    max_ratio = float(np.nanmax(prepared["time_ratio"].to_numpy(dtype=np.float64)))
    upper = max(1.0, max_ratio * 1.2)
    lower = 1e-4
    t_grid = np.logspace(np.log10(lower), np.log10(upper), 240)

    neal_matrix = _build_time_matrix(prepared, method="neal", t_grid=t_grid, time_col="time_ratio")
    pt_matrix = _build_time_matrix(prepared, method="ptemcee", t_grid=t_grid, time_col="time_ratio")
    neal_med, neal_q25, neal_q75 = _quantiles_from_matrix(neal_matrix)
    pt_med, pt_q25, pt_q75 = _quantiles_from_matrix(pt_matrix)

    fig, ax = plt.subplots(figsize=(NATURE_DOUBLE_COL_IN, 2.5))
    if np.isfinite(sqbm_min):
        ax.axhline(float(sqbm_min), color="#111111", linewidth=1.8, label="SQBM min")
    ax.axvline(1.0, color="#555555", linewidth=1.1, linestyle="--", label="SQBM nominal cap")
    ax.plot(t_grid, neal_med, color="#1f77b4", linewidth=1.6, label="neal median")
    ax.fill_between(t_grid, neal_q25, neal_q75, color="#1f77b4", alpha=0.20, linewidth=0.0)
    ax.plot(t_grid, pt_med, color="#d62728", linewidth=1.6, label="ptemcee median")
    ax.fill_between(t_grid, pt_q25, pt_q75, color="#d62728", alpha=0.20, linewidth=0.0)

    ax.set_xscale("log")
    ax.set_xlabel("Elapsed time / (SQBM timeout × num_solves)")
    ax.set_ylabel("Best-so-far energy")
    ax.set_title(f"{dataset} convergence in normalized time budget")
    ax.grid(True, which="both", axis="both")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    _save_figure_variants(fig, out_base)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fair SQBM vs neal/ptemcee benchmark and publication figures.",
    )
    parser.add_argument(
        "--model-data-dir",
        type=Path,
        default=Path("../model-data"),
        help="Path to model-data directory.",
    )
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated dataset list.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory.")

    parser.add_argument("--top-k", type=int, default=1000, help="Top-K ranking size.")
    parser.add_argument("--plot-top-n", type=int, default=200, help="Top-N ranks plotted.")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of random seeds.")
    parser.add_argument("--seed", type=int, default=20260220, help="Base random seed.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Parallel worker processes over seeds (per dataset).",
    )
    parser.add_argument(
        "--seed-top-k",
        type=int,
        default=None,
        help="Per-seed Top-K retained for pooled ranking (default: --top-k).",
    )

    parser.add_argument("--sqbm-timeout-ms", type=int, default=10_000, help="SQBM timeout (ms).")
    parser.add_argument(
        "--fallback-sqbm-num-solves",
        type=int,
        default=1_000,
        help="Fallback SQBM num_solves when metadata is missing.",
    )
    parser.add_argument(
        "--weight-constraint-default",
        type=float,
        default=1.0,
        help="Fallback weight constraint when metadata is missing.",
    )

    parser.add_argument(
        "--fair-match-sqbm-solves",
        action="store_true",
        help="Match neal reads / ptemcee target samples to SQBM num_solves.",
    )
    parser.add_argument("--neal-num-reads", type=int, default=None, help="Override neal num_reads.")
    parser.add_argument("--neal-num-sweeps", type=int, default=1000, help="neal num_sweeps.")
    parser.add_argument("--ptemcee-target-samples", type=int, default=None, help="Target samples.")
    parser.add_argument("--ptemcee-ntemps", type=int, default=8, help="ptemcee ntemps.")
    parser.add_argument(
        "--ptemcee-nwalkers",
        type=int,
        default=None,
        help="ptemcee nwalkers (auto when omitted).",
    )
    parser.add_argument("--ptemcee-burn-in", type=int, default=500, help="ptemcee burn-in.")
    parser.add_argument(
        "--ptemcee-iterations",
        type=int,
        default=None,
        help="ptemcee iterations (auto from target samples when omitted).",
    )
    parser.add_argument("--ptemcee-thin", type=int, default=1, help="ptemcee thinning interval.")
    parser.add_argument("--ptemcee-tmax", type=float, default=10.0, help="ptemcee Tmax.")
    parser.add_argument(
        "--classical-budget-mode",
        type=str,
        default="solves",
        choices=("solves", "time"),
        help=(
            "Budget definition for classical baselines (neal/ptemcee). "
            "'solves': match SQBM num_solves (default). "
            "'time': run until a wall-clock time limit."
        ),
    )
    parser.add_argument(
        "--classical-timeout-sec",
        type=float,
        default=None,
        help=(
            "Wall-clock limit per seed (seconds) for classical baselines when "
            "--classical-budget-mode=time. Defaults to "
            "(SQBM timeout × num_solves) / num_seeds."
        ),
    )
    parser.add_argument(
        "--classical-total-time-sec",
        type=float,
        default=None,
        help=(
            "Total wall-clock budget summed across seeds (seconds) for classical baselines "
            "when --classical-budget-mode=time. Per-seed limit becomes "
            "classical_total_time_sec / num_seeds. Mutually exclusive with "
            "--classical-timeout-sec."
        ),
    )
    parser.add_argument(
        "--neal-batch-reads",
        type=int,
        default=1000,
        help="Batch size for neal sampling (used for time-budgeted runs).",
    )
    parser.add_argument(
        "--progress-trace-max-points",
        type=int,
        default=1000,
        help="Maximum number of progress trace points recorded per (dataset, method, seed).",
    )
    return parser


def _resolve_budget(
    *,
    sequence_length: int,
    condition: Mapping[str, object],
    args: argparse.Namespace,
) -> FairBudget:
    sqbm_num_solves = int(condition.get("num_solves", args.fallback_sqbm_num_solves))
    weight_constraint = float(condition.get("weight_constraint", args.weight_constraint_default))
    sqbm_timeout_ms = int(condition.get("timeout_ms", args.sqbm_timeout_ms))

    if args.fair_match_sqbm_solves:
        neal_num_reads = sqbm_num_solves
        ptemcee_target_samples = sqbm_num_solves
    else:
        neal_num_reads = (
            int(args.neal_num_reads) if args.neal_num_reads is not None else sqbm_num_solves
        )
        ptemcee_target_samples = (
            int(args.ptemcee_target_samples)
            if args.ptemcee_target_samples is not None
            else sqbm_num_solves
        )

    nwalkers = resolve_ptemcee_nwalkers(sequence_length, args.ptemcee_nwalkers)

    classical_mode = str(args.classical_budget_mode).strip().lower()
    if classical_mode == "time":
        if args.neal_num_reads is None:
            neal_num_reads = 10_000_000
        if args.ptemcee_target_samples is None:
            ptemcee_target_samples = 10_000_000

    if args.ptemcee_iterations is not None:
        ptemcee_iterations = int(args.ptemcee_iterations)
    else:
        ptemcee_iterations = resolve_ptemcee_iterations_for_target_samples(
            target_samples=ptemcee_target_samples,
            nwalkers=nwalkers,
            thin=max(1, int(args.ptemcee_thin)),
        )
        if classical_mode == "time":
            # In time-budget mode, ensure that the iteration cap is large enough that
            # wall-clock time (max_time_sec) is the binding constraint, not the
            # requested iteration count.
            ptemcee_iterations = max(ptemcee_iterations, 10_000_000)

    return FairBudget(
        weight_constraint=weight_constraint,
        sqbm_num_solves=sqbm_num_solves,
        sqbm_timeout_ms=sqbm_timeout_ms,
        neal_num_reads=neal_num_reads,
        ptemcee_target_samples=ptemcee_target_samples,
        ptemcee_nwalkers=nwalkers,
        ptemcee_iterations=ptemcee_iterations,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    configure_publication_style()

    model_data_dir = args.model_data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = infer_datasets(model_data_dir, args.datasets)
    sqbm_conditions = _load_sqbm_conditions(model_data_dir)

    seed_records: List[Dict[str, object]] = []
    progress_records: List[Dict[str, object]] = []
    sampler_metadata_records: List[Dict[str, object]] = []
    method_summary_rows: List[Dict[str, object]] = []
    sqbm_min_map: Dict[str, float] = {}
    run_details: Dict[str, object] = {}

    for dataset_idx, dataset in enumerate(datasets):
        print(f"[INFO] Processing {dataset}")
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)

        sqbm_csv_path, sqbm_sequences = _load_sqbm_sequences(model_data_dir, dataset)
        checkpoint_path = _find_checkpoint(model_data_dir, dataset)
        params = load_rbm_parameters(checkpoint_path)
        condition = sqbm_conditions.get(dataset, {})
        budget = _resolve_budget(
            sequence_length=params.sequence_length,
            condition=condition,
            args=args,
        )
        classical_budget_mode = str(args.classical_budget_mode).strip().lower()
        if classical_budget_mode == "time":
            if args.classical_timeout_sec is not None and args.classical_total_time_sec is not None:
                raise ValueError(
                    "Use only one of --classical-timeout-sec or --classical-total-time-sec."
                )
            if args.classical_total_time_sec is not None:
                classical_time_limit_sec = float(args.classical_total_time_sec) / float(
                    max(1, int(args.num_seeds))
                )
            elif args.classical_timeout_sec is not None:
                classical_time_limit_sec = float(args.classical_timeout_sec)
            else:
                sqbm_nominal_sec = (float(budget.sqbm_timeout_ms) / 1000.0) * float(
                    budget.sqbm_num_solves
                )
                classical_time_limit_sec = sqbm_nominal_sec / float(max(1, int(args.num_seeds)))
        else:
            classical_time_limit_sec = None

        sqbm_ranked = rank_sequences_by_energy(
            params=params,
            sequences=sqbm_sequences,
            top_k=int(args.top_k),
        )
        sqbm_energies = [energy for _, energy in sqbm_ranked]
        sqbm_energies += [float("nan")] * max(0, int(args.top_k) - len(sqbm_energies))
        sqbm_min = float(np.nanmin(np.asarray(sqbm_energies, dtype=np.float64)))
        sqbm_min_map[dataset] = sqbm_min

        neal_rankings: List[Sequence[Tuple[str, float]]] = []
        ptemcee_rankings: List[Sequence[Tuple[str, float]]] = []

        base_top_k = int(args.top_k)
        seed_top_k = int(args.seed_top_k) if args.seed_top_k is not None else base_top_k
        seed_top_k = max(seed_top_k, base_top_k)
        trace_max_points = int(args.progress_trace_max_points)

        num_seeds = int(args.num_seeds)
        seed_bases = [
            int(args.seed) + (dataset_idx * 10_000) + offset for offset in range(num_seeds)
        ]
        num_workers = max(1, int(args.num_workers))
        if num_workers > num_seeds:
            num_workers = num_seeds

        results: List[ClassicalSeedResult] = []
        if num_workers <= 1:
            for done_idx, seed_base in enumerate(seed_bases, start=1):
                result = _run_classical_seed(
                    params=params,
                    weight_constraint=budget.weight_constraint,
                    seed_base=seed_base,
                    seed_top_k=seed_top_k,
                    budget=budget,
                    classical_time_limit_sec=classical_time_limit_sec,
                    neal_num_sweeps=int(args.neal_num_sweeps),
                    neal_batch_reads=int(args.neal_batch_reads),
                    ptemcee_ntemps=int(args.ptemcee_ntemps),
                    ptemcee_burn_in=int(args.ptemcee_burn_in),
                    ptemcee_thin=int(args.ptemcee_thin),
                    ptemcee_tmax=float(args.ptemcee_tmax),
                    trace_max_points=trace_max_points,
                )
                results.append(result)
                neal_min = float(result.neal.ranked[0][1]) if result.neal.ranked else float("nan")
                ptemcee_min = (
                    float(result.ptemcee.ranked[0][1]) if result.ptemcee.ranked else float("nan")
                )
                print(
                    f"[INFO] {dataset} seed={done_idx}/{num_seeds}: "
                    f"neal_min={neal_min:.4f}, ptemcee_min={ptemcee_min:.4f}"
                )
        else:
            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_init_classical_worker,
                initargs=(
                    params,
                    budget.weight_constraint,
                    seed_top_k,
                    budget,
                    classical_time_limit_sec,
                    int(args.neal_num_sweeps),
                    int(args.neal_batch_reads),
                    int(args.ptemcee_ntemps),
                    int(args.ptemcee_burn_in),
                    int(args.ptemcee_thin),
                    float(args.ptemcee_tmax),
                    trace_max_points,
                ),
            ) as executor:
                futures = {
                    executor.submit(_run_classical_seed_worker, base): base for base in seed_bases
                }
                for done_idx, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    results.append(result)
                    neal_min = (
                        float(result.neal.ranked[0][1]) if result.neal.ranked else float("nan")
                    )
                    ptemcee_min = (
                        float(result.ptemcee.ranked[0][1])
                        if result.ptemcee.ranked
                        else float("nan")
                    )
                    print(
                        f"[INFO] {dataset} seed={done_idx}/{num_seeds}: "
                        f"neal_min={neal_min:.4f}, ptemcee_min={ptemcee_min:.4f}"
                    )

        results.sort(key=lambda item: item.seed_base)
        sampler_metadata_records.extend(
            write_dataset_seed_audit(
                dataset_dir=dataset_dir,
                dataset=dataset,
                results=results,
            )
        )
        for result in results:
            seed_base = int(result.seed_base)
            neal_rankings.append(result.neal.ranked)
            ptemcee_rankings.append(result.ptemcee.ranked)

            neal_seed = seed_base + 1
            ptemcee_seed = seed_base + 2

            neal_min = float(result.neal.ranked[0][1]) if result.neal.ranked else float("nan")
            ptemcee_min = (
                float(result.ptemcee.ranked[0][1]) if result.ptemcee.ranked else float("nan")
            )
            neal_elapsed = float(result.neal.metadata.get("elapsed_sec", float("nan")))
            ptemcee_elapsed = float(result.ptemcee.metadata.get("elapsed_sec", float("nan")))

            for eval_idx, best_val, t_sec in result.neal.progress_trace:
                progress_records.append(
                    {
                        "dataset": dataset,
                        "method": "neal",
                        "seed": int(neal_seed),
                        "eval_idx": int(eval_idx),
                        "best_so_far": float(best_val),
                        "time_sec": float(t_sec),
                    }
                )
            for eval_idx, best_val, t_sec in result.ptemcee.progress_trace:
                progress_records.append(
                    {
                        "dataset": dataset,
                        "method": "ptemcee",
                        "seed": int(ptemcee_seed),
                        "eval_idx": int(eval_idx),
                        "best_so_far": float(best_val),
                        "time_sec": float(t_sec),
                    }
                )

            seed_records.append(
                {
                    "dataset": dataset,
                    "method": "neal",
                    "seed": int(neal_seed),
                    "min_energy": float(neal_min),
                    "gap_to_sqbm": float(neal_min - sqbm_min),
                    "elapsed_sec": float(neal_elapsed),
                    "unique_topk": int(len(result.neal.ranked)),
                }
            )
            seed_records.append(
                {
                    "dataset": dataset,
                    "method": "ptemcee",
                    "seed": int(ptemcee_seed),
                    "min_energy": float(ptemcee_min),
                    "gap_to_sqbm": float(ptemcee_min - sqbm_min),
                    "elapsed_sec": float(ptemcee_elapsed),
                    "unique_topk": int(len(result.ptemcee.ranked)),
                }
            )

        rank_df = pd.DataFrame(
            {
                "rank": np.arange(1, int(args.top_k) + 1, dtype=int),
                "sqbm": sqbm_energies[: int(args.top_k)],
            }
        )
        neal_pooled = pool_rankings(neal_rankings, top_k=int(args.top_k))
        ptemcee_pooled = pool_rankings(ptemcee_rankings, top_k=int(args.top_k))
        neal_pooled_values = [float(energy) for _, energy in neal_pooled]
        pt_pooled_values = [float(energy) for _, energy in ptemcee_pooled]
        if len(neal_pooled_values) < int(args.top_k):
            neal_pooled_values += [float("nan")] * (int(args.top_k) - len(neal_pooled_values))
        if len(pt_pooled_values) < int(args.top_k):
            pt_pooled_values += [float("nan")] * (int(args.top_k) - len(pt_pooled_values))
        rank_df["neal_pooled"] = neal_pooled_values[: int(args.top_k)]
        rank_df["ptemcee_pooled"] = pt_pooled_values[: int(args.top_k)]

        neal_stats = aggregate_rank_statistics(neal_rankings, top_k=int(args.top_k), prefix="neal")
        pt_stats = aggregate_rank_statistics(
            ptemcee_rankings, top_k=int(args.top_k), prefix="ptemcee"
        )
        rank_df = rank_df.merge(neal_stats, on="rank", how="left").merge(
            pt_stats, on="rank", how="left"
        )
        rank_df.to_csv(dataset_dir / "rank_energy_stats.csv", index=False, encoding="utf-8")

        plot_rank_curve_publication(
            dataset=dataset,
            rank_df=rank_df,
            plot_top_n=int(args.plot_top_n),
            out_base=dataset_dir / "fig_rank_curve",
        )
        dataset_progress_records = [row for row in progress_records if row["dataset"] == dataset]
        dataset_progress = pd.DataFrame(dataset_progress_records, columns=_PROGRESS_TRACE_COLUMNS)
        if not dataset_progress.empty:
            dataset_progress = dataset_progress.sort_values(["method", "seed", "eval_idx"])
        dataset_progress.to_csv(dataset_dir / "progress_trace.csv", index=False, encoding="utf-8")

        if classical_budget_mode != "time":
            plot_eval_convergence_publication(
                dataset=dataset,
                progress_df=dataset_progress,
                sqbm_min=sqbm_min,
                sqbm_num_solves=budget.sqbm_num_solves,
                out_base=dataset_dir / "fig_eval_convergence",
            )
        sqbm_nominal_sec = (float(budget.sqbm_timeout_ms) / 1000.0) * float(budget.sqbm_num_solves)
        plot_time_budget_context_publication(
            dataset=dataset,
            progress_df=dataset_progress,
            sqbm_min=sqbm_min,
            sqbm_nominal_sec=sqbm_nominal_sec,
            out_base=dataset_dir / "fig_time_budget_context",
        )

        input_provenance = {
            "sqbm_csv": _file_provenance(sqbm_csv_path),
            "checkpoint": _file_provenance(checkpoint_path),
        }
        condition_source_path = _condition_source_path(
            model_data_dir=model_data_dir,
            condition=condition,
        )
        if condition_source_path is not None and condition_source_path.exists():
            input_provenance["sqbm_condition_source"] = _file_provenance(condition_source_path)

        dataset_summary = {
            "dataset": dataset,
            "sqbm_csv": str(sqbm_csv_path),
            "checkpoint": str(checkpoint_path),
            "sqbm_condition": {
                "weight_constraint": budget.weight_constraint,
                "num_solves": budget.sqbm_num_solves,
                "timeout_ms": budget.sqbm_timeout_ms,
            },
            "fair_budget": {
                "fair_match_sqbm_solves": bool(args.fair_match_sqbm_solves),
                "classical_budget_mode": classical_budget_mode,
                "num_seeds": int(args.num_seeds),
                "num_workers": int(num_workers),
                "seed_top_k": int(seed_top_k),
                "classical_time_limit_sec_per_seed": classical_time_limit_sec,
                "classical_timeout_sec": args.classical_timeout_sec,
                "classical_total_time_sec": args.classical_total_time_sec,
                "neal_num_reads": budget.neal_num_reads,
                "ptemcee_target_samples": budget.ptemcee_target_samples,
                "ptemcee_nwalkers": budget.ptemcee_nwalkers,
                "ptemcee_iterations": budget.ptemcee_iterations,
                "progress_trace_max_points": int(args.progress_trace_max_points),
            },
            "sqbm_min_energy": sqbm_min,
            "input_provenance": input_provenance,
        }
        (dataset_dir / "dataset_summary.json").write_text(
            json.dumps(dataset_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        run_details[dataset] = dataset_summary

    seed_df = (
        pd.DataFrame(seed_records).sort_values(["dataset", "method", "seed"]).reset_index(drop=True)
    )
    seed_df.to_csv(output_dir / "seedwise_min_energy.csv", index=False, encoding="utf-8")
    progress_df = pd.DataFrame(progress_records, columns=_PROGRESS_TRACE_COLUMNS)
    if not progress_df.empty:
        progress_df = progress_df.sort_values(["dataset", "method", "seed", "eval_idx"])
    progress_df.to_csv(output_dir / "seedwise_progress_trace.csv", index=False, encoding="utf-8")
    sampler_metadata_frame = pd.DataFrame(sampler_metadata_records)
    metadata_extras = sorted(
        column for column in sampler_metadata_frame.columns if column not in _METADATA_AUDIT_COLUMNS
    )
    sampler_metadata_frame = sampler_metadata_frame[_METADATA_AUDIT_COLUMNS + metadata_extras]
    sampler_metadata_frame.to_csv(
        output_dir / "seedwise_sampler_metadata.csv",
        index=False,
        encoding="utf-8",
    )

    for dataset in datasets:
        subset = seed_df[seed_df["dataset"] == dataset]
        run_cfg = run_details[dataset]["sqbm_condition"]
        sqbm_nominal_sec = (float(run_cfg["timeout_ms"]) / 1000.0) * float(run_cfg["num_solves"])
        for method in ["neal", "ptemcee"]:
            rows = subset[subset["method"] == method]
            method_summary_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "n_seeds": int(len(rows)),
                    "min_energy_mean": float(rows["min_energy"].mean()),
                    "min_energy_std": float(rows["min_energy"].std(ddof=0)),
                    "min_energy_median": float(rows["min_energy"].median()),
                    "gap_to_sqbm_mean": float(rows["gap_to_sqbm"].mean()),
                    "gap_to_sqbm_std": float(rows["gap_to_sqbm"].std(ddof=0)),
                    "elapsed_sec_mean": float(rows["elapsed_sec"].mean()),
                    "elapsed_sec_std": float(rows["elapsed_sec"].std(ddof=0)),
                    "elapsed_vs_sqbm_budget_mean": float(
                        rows["elapsed_sec"].mean() / sqbm_nominal_sec
                    ),
                    "elapsed_vs_sqbm_budget_std": float(
                        rows["elapsed_sec"].std(ddof=0) / sqbm_nominal_sec
                    ),
                    "sqbm_min_energy": float(sqbm_min_map[dataset]),
                    "sqbm_nominal_sec": float(sqbm_nominal_sec),
                }
            )

    method_summary = pd.DataFrame(method_summary_rows).sort_values(["dataset", "method"])
    method_summary.to_csv(output_dir / "method_summary.csv", index=False, encoding="utf-8")

    plot_min_energy_publication(
        seed_df=seed_df,
        sqbm_min_map=sqbm_min_map,
        datasets=datasets,
        out_base=output_dir / "fig_min_energy_violin",
    )
    plot_gap_to_sqbm(
        method_summary=method_summary,
        out_base=output_dir / "fig_gap_to_sqbm",
    )

    classical_mode = str(args.classical_budget_mode).strip().lower()
    if classical_mode == "time":
        fairness_note = (
            "Classical baselines are timeboxed per seed. SQBM server-side "
            "parallelization is unknown, so wall-clock matching uses the nominal "
            "(timeout × num_solves) budget rather than measured SQBM runtime."
        )
    else:
        fairness_note = (
            "Server-side SQBM parallelization is unknown, so fairness is defined by "
            "matching SQBM num_solves (trial count) rather than wall-clock time."
        )

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_data_dir": str(model_data_dir),
        "datasets": datasets,
        "top_k": int(args.top_k),
        "seed_top_k": int(
            max(
                int(args.top_k),
                int(args.seed_top_k) if args.seed_top_k is not None else int(args.top_k),
            )
        ),
        "plot_top_n": int(args.plot_top_n),
        "num_seeds": int(args.num_seeds),
        "num_workers": int(args.num_workers),
        "seed": int(args.seed),
        "sqbm_timeout_ms": int(args.sqbm_timeout_ms),
        "classical_budget_mode": str(args.classical_budget_mode).strip().lower(),
        "classical_timeout_sec": args.classical_timeout_sec,
        "classical_total_time_sec": args.classical_total_time_sec,
        "neal_num_sweeps": int(args.neal_num_sweeps),
        "neal_batch_reads": int(args.neal_batch_reads),
        "ptemcee_ntemps": int(args.ptemcee_ntemps),
        "ptemcee_burn_in": int(args.ptemcee_burn_in),
        "ptemcee_thin": int(args.ptemcee_thin),
        "ptemcee_tmax": float(args.ptemcee_tmax),
        "progress_trace_max_points": int(args.progress_trace_max_points),
        "fairness_note": fairness_note,
        "argv": raw_argv,
        "software_provenance": {
            "benchmark_script": _file_provenance(Path(__file__)),
            "sampler_script": _file_provenance(
                _PROJECT_ROOT / "scripts" / "analysis" / "compare_sqbm_classical_samplers.py"
            ),
        },
        "run_details": run_details,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[INFO] Fair benchmark outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
