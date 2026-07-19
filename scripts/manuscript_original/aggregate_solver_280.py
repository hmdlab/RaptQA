#!/usr/bin/env python3
"""Validate and aggregate the three-target 280-seed solver benchmark.

By default, figures are written below the output bundle. ``--publish-figures``
writes to the configured publication directory after all datasets pass the
same validation checks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


REPOSITORY_ROOT = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
ROOT = Path(os.environ.get("RAPTQA_MANUSCRIPT_ROOT", REPOSITORY_ROOT)).resolve()
RAPTQA_ROOT = ROOT.parent
DEFAULT_PRODUCTION_ROOT = ROOT / "outputs" / "analysis_completion_20260714" / "solver_280"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "analysis_completion_20260714" / "solver_280_aggregate"
DEFAULT_RBM_ROOT = ROOT / "outputs" / "analysis_completion_20260714" / "rbm_direct"
DEFAULT_LEGACY_CURVES = RAPTQA_ROOT / "model-data" / "solver_comparison"
DEFAULT_PUBLIC_FIGURE_DIR = ROOT / "figs"
PROVENANCE_REGISTRY = ROOT / "inputs" / "solver_comparison_provenance.json"
DATASET_ORDER = ("RAPT3", "RAPT4", "RAPT1")
DATASET_LENGTHS = {"RAPT3": 40, "RAPT4": 35, "RAPT1": 30}
DATASET_LABELS = {
    "RAPT3": r"Integrin $\alpha_V\beta_3$",
    "RAPT4": "hFGF9",
    "RAPT1": "TG2",
}
CLASSICAL_METHODS = ("neal", "ptemcee")
FIXED_PDF_DATE = datetime(2026, 7, 14, tzinfo=UTC)
BOOTSTRAP_SEED = 20260714
DEFAULT_BOOTSTRAP_REPLICATES = 100_000
ANALYTIC_ENERGY_TOLERANCE = 1e-9
ANALYTIC_ENERGY_DEFINITION = "analytic_E_design_from_visible_sequence"
PRODUCTION_WORKERS = {"RAPT3": 28, "RAPT4": 28, "RAPT1": 56}
COMMON_RANK_METHODS = {
    "sqbm_ns1000",
    "fujitsu_da_ns1000",
    "fixstars_constraint_ns1000",
    "neal",
    "ptemcee",
    "rbm_gibbs_sa_10x",
}
RANKED_FIELDS = (
    "dataset",
    "method",
    "seed_base",
    "sampler_seed",
    "rank",
    "sequence",
    "energy",
)
REQUIRED_METADATA_FIELDS = {
    "dataset",
    "method",
    "seed_base",
    "sampler_seed",
    "status",
    "elapsed_sec",
    "ranked_sequences",
    "metadata_json",
    "time_limit_sec",
}
LEGACY_METHODS = {
    "sqbm": {
        "method": "sqbm_ns1000",
        "label": "SQBM+ (ns=1000)",
    },
    "fujitsu-da-ns1000": {
        "method": "fujitsu_da_ns1000",
        "label": "Fujitsu DA (ns=1000)",
    },
    "fixstars-constraint": {
        "method": "fixstars_constraint_ns1000",
        "label": "Fixstars Amplify AE (ns=1000)",
    },
}
METHOD_LABELS = {
    "neal": "neal SA (pooled)",
    "ptemcee": "ptemcee PT (pooled)",
    **{value["method"]: value["label"] for value in LEGACY_METHODS.values()},
    "rbm_gibbs_sa_10x": r"RBM direct annealing (block-Gibbs, $10\beta_{final}$)",
}
METHOD_STYLES = {
    "sqbm_ns1000": {"color": "#111111", "linewidth": 2.2},
    "fujitsu_da_ns1000": {"color": "#009E73", "linewidth": 1.8},
    "fixstars_constraint_ns1000": {"color": "#CC79A7", "linewidth": 1.8},
    "neal": {"color": "#0072B2", "linewidth": 1.8},
    "ptemcee": {"color": "#D55E00", "linewidth": 1.8},
    "rbm_gibbs_sa_10x": {
        "color": "#E69F00",
        "linewidth": 1.8,
        "linestyle": "--",
    },
}

# The Appendix places each target-specific rank curve at 0.49\textwidth.  A
# compact source canvas and explicit font sizes keep ticks and the long method
# legend legible after that down-scaling without changing any plotted series.
RANK_FIGURE_SIZE_INCHES = (4.25, 3.20)
RANK_FIGURE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.5,
    "legend.fontsize": 9.25,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


class AuditError(RuntimeError):
    """Raised when an input artifact violates the production contract."""


@dataclass(frozen=True)
class RunExpectation:
    """Expected schema and protocol values for one benchmark run."""

    num_seeds: int = 280
    top_k: int = 1000
    time_limit_sec: float = 1000.0
    base_seed: int = 20260220
    plot_top_n: int = 200
    num_workers: int | None = None
    neal_num_sweeps: int | None = None
    neal_batch_reads: int | None = None
    ptemcee_ntemps: int | None = None
    ptemcee_burn_in: int | None = None
    ptemcee_thin: int | None = None
    ptemcee_tmax: float | None = None
    progress_trace_max_points: int | None = None


@dataclass
class AuditedRun:
    """Validated data retained for downstream aggregation."""

    dataset: str
    validation: dict[str, Any]
    pooled_curves: dict[str, list[float]]
    pooled_metrics: dict[str, dict[str, Any]]
    seedwise_minima: list[dict[str, Any]]
    seed_summaries: dict[str, dict[str, Any]]
    paired_wilcoxon: dict[str, Any]
    source_artifacts: dict[str, dict[str, Any]]
    input_provenance: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class AnalyticEnergyParameters:
    """Float64 parameters for independent visible-sequence E_design rescoring."""

    weights: np.ndarray
    visible_bias: np.ndarray
    hidden_bias: np.ndarray


def production_expectation(dataset: str) -> RunExpectation:
    """Return the target-specific fixed Appendix production protocol."""
    _require(dataset in DATASET_ORDER, f"unsupported dataset: {dataset}")
    return RunExpectation(
        num_seeds=280,
        top_k=1000,
        time_limit_sec=1000.0,
        base_seed=20260220,
        plot_top_n=200,
        num_workers=PRODUCTION_WORKERS[dataset],
        neal_num_sweeps=1000,
        neal_batch_reads=1000,
        ptemcee_ntemps=8,
        ptemcee_burn_in=500,
        ptemcee_thin=1,
        ptemcee_tmax=10.0,
        progress_trace_max_points=1000,
    )


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict[str, Any]:
    """Describe a materialized file."""
    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AuditError(f"cannot read JSON artifact {path}: {error}") from error
    _require(isinstance(payload, dict), f"JSON root must be an object: {path}")
    return payload


def _load_provenance_registry() -> dict[str, Any]:
    registry = _load_json(PROVENANCE_REGISTRY)
    _require(registry.get("schema_version") == 1, "unsupported provenance registry")
    return registry


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
    except OSError as error:
        raise AuditError(f"cannot read CSV artifact {path}: {error}") from error
    return fields, rows


def _as_int(value: Any, context: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise AuditError(f"{context} is not numeric: {value!r}") from error
    _require(number.is_integer(), f"{context} is not an integer: {value!r}")
    return int(number)


def _as_float(value: Any, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise AuditError(f"{context} is not numeric: {value!r}") from error
    _require(math.isfinite(number), f"{context} is not finite: {value!r}")
    return number


def _same_float(left: float, right: float, *, tolerance: float = 1e-9) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=tolerance)


def _verify_embedded_artifact(record: Mapping[str, Any], context: str) -> dict[str, Any]:
    path = Path(str(record.get("path", ""))).expanduser().resolve()
    _require(path.is_file(), f"{context} path does not exist: {path}")
    observed = artifact_record(path)
    _require(
        observed["sha256"] == record.get("sha256"),
        f"{context} SHA-256 mismatch for {path}",
    )
    return observed


def _expected_groups(expectation: RunExpectation) -> list[tuple[int, str, int]]:
    groups: list[tuple[int, str, int]] = []
    for seed_base in range(
        expectation.base_seed,
        expectation.base_seed + expectation.num_seeds,
    ):
        groups.extend(
            [
                (seed_base, "neal", seed_base + 1),
                (seed_base, "ptemcee", seed_base + 2),
            ]
        )
    return groups


def _rank_metrics(values: Sequence[float], requested_top_k: int) -> dict[str, Any]:
    _require(bool(values), "cannot summarize an empty rank curve")
    summary_top_k = min(requested_top_k, len(values))
    top_200 = min(200, summary_top_k)
    return {
        "e_at_1": float(values[0]),
        "e_at_10": float(values[min(9, summary_top_k - 1)]),
        "e_at_200": float(values[top_200 - 1]),
        "mean_top_200": float(statistics.fmean(values[:top_200])),
        "n_unique": len(values),
        "summary_top_k": summary_top_k,
    }


def _load_analytic_energy_parameters(checkpoint_path: Path) -> AnalyticEnergyParameters:
    """Load the single E-side RBM parameter triplet from a pinned checkpoint."""
    import torch

    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = raw.get("model_state_dict", raw)
    matches: dict[str, list[Any]] = {"W": [], "b_v": [], "b_h": []}
    for key, value in state.items():
        for suffix in matches:
            if key.endswith(suffix):
                matches[suffix].append(value)
    for suffix, values in matches.items():
        _require(
            len(values) == 1,
            f"checkpoint must contain exactly one {suffix} tensor; found {len(values)}",
        )
    weights = matches["W"][0].detach().cpu().numpy().astype(np.float64, copy=True)
    visible_bias = matches["b_v"][0].detach().cpu().numpy().astype(np.float64, copy=True)
    hidden_bias = matches["b_h"][0].detach().cpu().numpy().astype(np.float64, copy=True)
    _require(weights.ndim == 3, "checkpoint W tensor must be D x Q x H")
    _require(visible_bias.shape == weights.shape[:2], "checkpoint b_v shape mismatch")
    _require(hidden_bias.shape == (weights.shape[2],), "checkpoint b_h shape mismatch")
    _require(weights.shape[1] == 4, "checkpoint alphabet size must be four")
    return AnalyticEnergyParameters(
        weights=weights,
        visible_bias=visible_bias,
        hidden_bias=hidden_bias,
    )


def _score_analytic_energy_batch(
    parameters: AnalyticEnergyParameters,
    sequences: Sequence[str],
) -> np.ndarray:
    """Vectorize the producer's exact zero-temperature E_design formula."""
    if not sequences:
        return np.empty(0, dtype=np.float64)
    length = int(parameters.visible_bias.shape[0])
    encoded = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    _require(
        encoded.size == len(sequences) * length,
        "analytic E_design sequence batch has inconsistent lengths",
    )
    encoded = encoded.reshape(len(sequences), length)
    lookup = np.full(256, -1, dtype=np.int8)
    for index, base in enumerate(b"ACGU"):
        lookup[base] = index
    indices = lookup[encoded]
    _require(np.all(indices >= 0), "analytic E_design sequence batch has invalid bases")
    positions = np.arange(length)[None, :]
    visible = parameters.visible_bias[positions, indices].sum(axis=1)
    hidden_linear = np.broadcast_to(
        parameters.hidden_bias,
        (len(sequences), parameters.hidden_bias.size),
    ).copy()
    for position in range(length):
        hidden_linear += parameters.weights[position, indices[:, position], :]
    return -visible - np.maximum(hidden_linear, 0.0).sum(axis=1)


def paired_bootstrap_ci(
    values: Sequence[float],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Percentile CI from deterministic seed resampling."""
    array = np.asarray(values, dtype=np.float64)
    _require(array.size > 0, "bootstrap requires at least one value")
    _require(replicates > 0, "bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    chunk_size = 2000
    for start in range(0, replicates, chunk_size):
        stop = min(replicates, start + chunk_size)
        indices = rng.integers(0, array.size, size=(stop - start, array.size))
        means[start:stop] = array[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975], method="linear")
    return {
        "method": "paired_seed_resampling_percentile",
        "replicates": replicates,
        "seed": seed,
        "confidence_level": 0.95,
        "low": float(low),
        "high": float(high),
    }


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average
        start = end
    return ranks


def exact_wilcoxon(differences: Sequence[float]) -> dict[str, Any]:
    """Exact two-sided signed-rank test via integer dynamic programming."""
    finite = [float(value) for value in differences]
    _require(all(math.isfinite(value) for value in finite), "Wilcoxon input is non-finite")
    nonzero = [value for value in finite if value != 0.0]
    n_zero = len(finite) - len(nonzero)
    if not nonzero:
        return {
            "method": "exact_signed_rank_dynamic_programming",
            "n_pairs": len(finite),
            "n_nonzero": 0,
            "n_zero": n_zero,
            "w_two_sided": 0.0,
            "positive_rank_sum": 0.0,
            "negative_rank_sum": 0.0,
            "p_two_sided": 1.0,
            "rank_biserial_correlation": 0.0,
            "sign_assignments": 1,
        }
    ranks = _average_ranks([abs(value) for value in nonzero])
    scaled_ranks = [int(round(rank * 2.0)) for rank in ranks]
    total_scaled = sum(scaled_ranks)
    positive_scaled = sum(rank for rank, value in zip(scaled_ranks, nonzero) if value > 0.0)
    negative_scaled = total_scaled - positive_scaled
    observed_scaled = min(positive_scaled, negative_scaled)

    counts = [0] * (total_scaled + 1)
    counts[0] = 1
    reachable = 0
    for rank in scaled_ranks:
        for value in range(reachable, -1, -1):
            if counts[value]:
                counts[value + rank] += counts[value]
        reachable += rank
    assignments = 1 << len(nonzero)
    tail = sum(counts[: observed_scaled + 1])
    p_value = min(1.0, 2.0 * tail / assignments)
    rank_biserial = (positive_scaled - negative_scaled) / total_scaled
    return {
        "method": "exact_signed_rank_dynamic_programming",
        "n_pairs": len(finite),
        "n_nonzero": len(nonzero),
        "n_zero": n_zero,
        "w_two_sided": observed_scaled / 2.0,
        "positive_rank_sum": positive_scaled / 2.0,
        "negative_rank_sum": negative_scaled / 2.0,
        "p_two_sided": p_value,
        "rank_biserial_correlation": rank_biserial,
        "sign_assignments": assignments,
    }


def _summarize_seed_minima(
    values: Sequence[float],
    *,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    _require(array.size > 0, "seed minimum summary is empty")
    q25, median, q75 = np.quantile(
        array,
        [0.25, 0.5, 0.75],
        method="linear",
    )
    return {
        "n_seeds": int(array.size),
        "mean": float(array.mean()),
        "sd_sample": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "bootstrap_ci95": paired_bootstrap_ci(
            array.tolist(),
            replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        ),
    }


def _validate_run_metadata(
    *,
    run: Mapping[str, Any],
    summary: Mapping[str, Any],
    dataset: str,
    expectation: RunExpectation,
) -> dict[str, Any]:
    _require(run.get("datasets") == [dataset], f"{dataset}: run datasets mismatch")
    checks = {
        "num_seeds": expectation.num_seeds,
        "top_k": expectation.top_k,
        "seed_top_k": expectation.top_k,
        "seed": expectation.base_seed,
        "plot_top_n": expectation.plot_top_n,
        "classical_budget_mode": "time",
        "classical_timeout_sec": expectation.time_limit_sec,
        "classical_total_time_sec": None,
    }
    for key, expected in checks.items():
        _require(run.get(key) == expected, f"{dataset}: run_metadata {key} mismatch")
    optional_checks = {
        "neal_num_sweeps": expectation.neal_num_sweeps,
        "neal_batch_reads": expectation.neal_batch_reads,
        "ptemcee_ntemps": expectation.ptemcee_ntemps,
        "ptemcee_burn_in": expectation.ptemcee_burn_in,
        "ptemcee_thin": expectation.ptemcee_thin,
        "ptemcee_tmax": expectation.ptemcee_tmax,
        "progress_trace_max_points": expectation.progress_trace_max_points,
    }
    for key, expected in optional_checks.items():
        if expected is not None:
            _require(run.get(key) == expected, f"{dataset}: run_metadata {key} mismatch")
    _require(
        run.get("run_details", {}).get(dataset) == summary,
        f"{dataset}: summary mismatch",
    )
    _require(summary.get("dataset") == dataset, f"{dataset}: dataset_summary mismatch")
    fair_budget = summary.get("fair_budget", {})
    fair_checks = {
        "classical_budget_mode": "time",
        "num_seeds": expectation.num_seeds,
        "seed_top_k": expectation.top_k,
        "classical_time_limit_sec_per_seed": expectation.time_limit_sec,
        "classical_timeout_sec": expectation.time_limit_sec,
        "classical_total_time_sec": None,
    }
    for key, expected in fair_checks.items():
        _require(fair_budget.get(key) == expected, f"{dataset}: fair_budget {key} mismatch")
    if expectation.num_workers is None:
        return {
            "worker_count_verified": False,
            "expected_num_workers": None,
        }
    expected_workers = int(expectation.num_workers)
    _require(
        run.get("num_workers") == expected_workers,
        f"{dataset}: run_metadata num_workers mismatch",
    )
    _require(
        fair_budget.get("num_workers") == expected_workers,
        f"{dataset}: fair_budget num_workers mismatch",
    )
    argv = run.get("argv")
    _require(
        isinstance(argv, list) and "--num-workers" in argv,
        f"{dataset}: run_metadata argv lacks --num-workers",
    )
    _require(
        argv.count("--num-workers") == 1,
        f"{dataset}: run_metadata argv must contain exactly one --num-workers",
    )
    worker_index = argv.index("--num-workers")
    _require(
        worker_index + 1 < len(argv)
        and _as_int(argv[worker_index + 1], f"{dataset} argv num_workers") == expected_workers,
        f"{dataset}: argv num_workers mismatch",
    )
    return {
        "worker_count_verified": True,
        "expected_num_workers": expected_workers,
        "run_metadata_num_workers": int(run["num_workers"]),
        "fair_budget_num_workers": int(fair_budget["num_workers"]),
        "argv_num_workers": expected_workers,
    }


def _validate_metadata_rows(
    *,
    path: Path,
    dataset: str,
    expectation: RunExpectation,
) -> tuple[dict[tuple[int, str], dict[str, Any]], dict[str, Any]]:
    fields, rows = _read_csv(path)
    _require(
        REQUIRED_METADATA_FIELDS.issubset(fields),
        f"{dataset}: sampler metadata fields are incomplete",
    )
    expected_groups = _expected_groups(expectation)
    _require(
        len(rows) == len(expected_groups),
        f"{dataset}: expected {len(expected_groups)} sampler metadata rows, found {len(rows)}",
    )
    by_pair: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows:
        method = row["method"]
        seed_base = _as_int(row["seed_base"], f"{dataset} metadata seed_base")
        sampler_seed = _as_int(row["sampler_seed"], f"{dataset} metadata sampler_seed")
        _require(row["dataset"] == dataset, f"{dataset}: metadata dataset mismatch")
        _require(method in CLASSICAL_METHODS, f"{dataset}: unknown method {method}")
        expected_sampler_seed = seed_base + (1 if method == "neal" else 2)
        _require(
            sampler_seed == expected_sampler_seed,
            f"{dataset}: sampler seed does not match seed_base for {method}",
        )
        key = (seed_base, method)
        _require(key not in by_pair, f"{dataset}: duplicate sampler metadata pair {key}")
        status = row["status"]
        _require(
            status == "time_limit_reached",
            f"{dataset}: unexpected {method} status {status!r} for seed {seed_base}",
        )
        elapsed = _as_float(row["elapsed_sec"], f"{dataset} metadata elapsed_sec")
        time_limit = _as_float(
            row["time_limit_sec"],
            f"{dataset} metadata time_limit_sec",
        )
        _require(
            _same_float(time_limit, expectation.time_limit_sec, tolerance=1e-12),
            f"{dataset}: timebox mismatch for {key}",
        )
        _require(
            elapsed >= expectation.time_limit_sec,
            f"{dataset}: {method} seed {seed_base} ended before its timebox",
        )
        ranked_sequences = _as_int(
            row["ranked_sequences"],
            f"{dataset} metadata ranked_sequences",
        )
        _require(
            ranked_sequences == expectation.top_k,
            f"{dataset}: {method} seed {seed_base} does not retain Top{expectation.top_k}",
        )
        try:
            embedded = json.loads(row["metadata_json"])
        except json.JSONDecodeError as error:
            raise AuditError(f"{dataset}: invalid metadata_json for {key}") from error
        _require(
            _same_float(
                _as_float(embedded.get("time_limit_sec"), f"{dataset} embedded timebox"),
                expectation.time_limit_sec,
                tolerance=1e-12,
            ),
            f"{dataset}: embedded timebox mismatch for {key}",
        )
        if method == "neal":
            requested = _as_int(embedded.get("num_reads"), f"{dataset} neal num_reads")
            completed = _as_int(
                embedded.get("num_reads_completed"),
                f"{dataset} neal num_reads_completed",
            )
            _require(completed < requested, f"{dataset}: neal did not end by timebox")
        else:
            requested = _as_int(embedded.get("iterations"), f"{dataset} PT iterations")
            completed = _as_int(
                embedded.get("iterations_executed"),
                f"{dataset} PT iterations_executed",
            )
            _require(completed < requested, f"{dataset}: PT did not end by timebox")
        by_pair[key] = {
            "sampler_seed": sampler_seed,
            "elapsed_sec": elapsed,
            "status": status,
        }
    expected_pairs = {(seed, method) for seed, method, _ in expected_groups}
    _require(set(by_pair) == expected_pairs, f"{dataset}: metadata seed coverage mismatch")
    return by_pair, {
        "n_sampler_pairs": len(rows),
        "all_statuses_time_limit_reached": True,
        "all_timeboxes_verified": True,
    }


def _stream_ranked_rows(
    *,
    path: Path,
    dataset: str,
    expectation: RunExpectation,
    energy_parameters: AnalyticEnergyParameters,
    energy_tolerance: float = ANALYTIC_ENERGY_TOLERANCE,
) -> tuple[
    dict[str, list[float]],
    dict[tuple[int, str], float],
    int,
    dict[str, Any],
]:
    expected_groups = _expected_groups(expectation)
    pools: dict[str, dict[str, float]] = {method: {} for method in CLASSICAL_METHODS}
    seed_minima: dict[tuple[int, str], float] = {}
    expected_row_count = len(expected_groups) * expectation.top_k
    row_count = 0
    group_index = 0
    rank_in_group = 0
    group_sequences: set[str] = set()
    last_energy = -math.inf
    energy_batch: list[tuple[int, str, float]] = []
    energy_rows_verified = 0
    max_abs_error = 0.0

    def verify_energy_batch() -> None:
        nonlocal energy_rows_verified, max_abs_error
        if not energy_batch:
            return
        recomputed = _score_analytic_energy_batch(
            energy_parameters,
            [item[1] for item in energy_batch],
        )
        observed = np.asarray([item[2] for item in energy_batch], dtype=np.float64)
        errors = np.abs(recomputed - observed)
        worst_index = int(np.argmax(errors))
        worst_error = float(errors[worst_index])
        max_abs_error = max(max_abs_error, worst_error)
        if worst_error > energy_tolerance:
            ranked_row, _, stored = energy_batch[worst_index]
            raise AuditError(
                f"{dataset}: analytic E_design mismatch at ranked row {ranked_row}: "
                f"stored={stored:.17g}, recomputed={recomputed[worst_index]:.17g}, "
                f"abs_error={worst_error:.3g}, tolerance={energy_tolerance:.3g}"
            )
        energy_rows_verified += len(energy_batch)
        energy_batch.clear()

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(
            tuple(reader.fieldnames or ()) == RANKED_FIELDS,
            f"{dataset}: seedwise ranked fields changed",
        )
        for row in reader:
            row_count += 1
            _require(group_index < len(expected_groups), f"{dataset}: excess ranked rows")
            seed_base, method, sampler_seed = expected_groups[group_index]
            observed_group = (
                _as_int(row["seed_base"], f"{dataset} ranked seed_base"),
                row["method"],
                _as_int(row["sampler_seed"], f"{dataset} ranked sampler_seed"),
            )
            _require(
                observed_group == (seed_base, method, sampler_seed),
                f"{dataset}: ranked group order/coverage mismatch at row {row_count}",
            )
            _require(row["dataset"] == dataset, f"{dataset}: ranked dataset mismatch")
            rank = _as_int(row["rank"], f"{dataset} ranked rank")
            _require(
                rank == rank_in_group + 1,
                f"{dataset}: rank sequence mismatch for {(seed_base, method)}",
            )
            sequence = row["sequence"].upper()
            _require(
                len(sequence) == DATASET_LENGTHS[dataset]
                and set(sequence).issubset({"A", "C", "G", "U"}),
                f"{dataset}: invalid ranked sequence at row {row_count}",
            )
            _require(
                sequence not in group_sequences,
                f"{dataset}: duplicate sequence within {(seed_base, method)}",
            )
            group_sequences.add(sequence)
            energy = _as_float(row["energy"], f"{dataset} ranked energy")
            energy_batch.append((row_count, sequence, energy))
            if len(energy_batch) >= 4096:
                verify_energy_batch()
            _require(
                energy + 1e-12 >= last_energy,
                f"{dataset}: energies are not sorted within {(seed_base, method)}",
            )
            if rank == 1:
                seed_minima[(seed_base, method)] = energy
            previous = pools[method].get(sequence)
            if previous is None or energy < previous:
                pools[method][sequence] = energy
            last_energy = energy
            rank_in_group += 1
            if rank_in_group == expectation.top_k:
                group_index += 1
                rank_in_group = 0
                group_sequences = set()
                last_energy = -math.inf
    verify_energy_batch()
    _require(
        row_count == expected_row_count,
        f"{dataset}: ranked row count mismatch; expected {expected_row_count}, found {row_count}",
    )
    _require(
        group_index == len(expected_groups) and rank_in_group == 0,
        f"{dataset}: incomplete final rank sequence",
    )
    curves: dict[str, list[float]] = {}
    for method, pool in pools.items():
        ordered = sorted(pool.items(), key=lambda item: (item[1], item[0]))
        _require(
            len(ordered) >= expectation.top_k,
            f"{dataset}: pooled {method} has fewer than Top{expectation.top_k} unique rows",
        )
        curves[method] = [float(energy) for _, energy in ordered]
    return (
        curves,
        seed_minima,
        row_count,
        {
            "analytic_energy_definition": ANALYTIC_ENERGY_DEFINITION,
            "analytic_energy_tolerance": energy_tolerance,
            "analytic_energy_recomputed_rows": energy_rows_verified,
            "analytic_energy_recomputed_all_rows": energy_rows_verified == expected_row_count,
            "analytic_energy_max_abs_error": max_abs_error,
            "analytic_energy_strict_absolute_tolerance": True,
        },
    )


def _crosscheck_seedwise_minimum(
    *,
    path: Path,
    dataset: str,
    expectation: RunExpectation,
    metadata: Mapping[tuple[int, str], Mapping[str, Any]],
    seed_minima: Mapping[tuple[int, str], float],
) -> None:
    fields, rows = _read_csv(path)
    _require(
        fields
        == [
            "dataset",
            "method",
            "seed",
            "min_energy",
            "gap_to_sqbm",
            "elapsed_sec",
            "unique_topk",
        ],
        f"{dataset}: seedwise minimum schema changed",
    )
    _require(
        len(rows) == expectation.num_seeds * 2,
        f"{dataset}: seedwise minimum row count mismatch",
    )
    observed: set[tuple[int, str]] = set()
    for row in rows:
        _require(row["dataset"] == dataset, f"{dataset}: minimum dataset mismatch")
        method = row["method"]
        sampler_seed = _as_int(row["seed"], f"{dataset} minimum seed")
        offset = 1 if method == "neal" else 2
        seed_base = sampler_seed - offset
        key = (seed_base, method)
        _require(key in seed_minima, f"{dataset}: unmatched minimum row {key}")
        _require(key not in observed, f"{dataset}: duplicate minimum row {key}")
        observed.add(key)
        _require(
            _same_float(
                _as_float(row["min_energy"], f"{dataset} minimum energy"),
                seed_minima[key],
            ),
            f"{dataset}: minimum energy cross-check failed for {key}",
        )
        _require(
            _as_int(row["unique_topk"], f"{dataset} unique_topk") == expectation.top_k,
            f"{dataset}: minimum TopK mismatch for {key}",
        )
        _require(
            _same_float(
                _as_float(row["elapsed_sec"], f"{dataset} minimum elapsed"),
                float(metadata[key]["elapsed_sec"]),
            ),
            f"{dataset}: elapsed time cross-check failed for {key}",
        )
    _require(set(seed_minima) == observed, f"{dataset}: minimum seed coverage mismatch")


def _crosscheck_rank_curve(
    *,
    path: Path,
    dataset: str,
    expectation: RunExpectation,
    pooled_curves: Mapping[str, Sequence[float]],
) -> list[float]:
    fields, rows = _read_csv(path)
    required = {"rank", "sqbm", "neal_pooled", "ptemcee_pooled"}
    _require(required.issubset(fields), f"{dataset}: rank curve fields are incomplete")
    _require(len(rows) == expectation.top_k, f"{dataset}: rank curve is not TopK")
    sqbm: list[float] = []
    for index, row in enumerate(rows, start=1):
        _require(
            _as_int(row["rank"], f"{dataset} pooled rank") == index,
            f"{dataset}: pooled rank sequence mismatch",
        )
        sqbm.append(_as_float(row["sqbm"], f"{dataset} SQBM energy"))
        for method, column in (("neal", "neal_pooled"), ("ptemcee", "ptemcee_pooled")):
            observed = _as_float(row[column], f"{dataset} {method} pooled energy")
            _require(
                _same_float(observed, pooled_curves[method][index - 1]),
                f"{dataset}: independent pooled {method} cross-check failed at rank {index}",
            )
    _require(
        all(right + 1e-12 >= left for left, right in zip(sqbm, sqbm[1:])),
        f"{dataset}: SQBM curve is not sorted",
    )
    return sqbm


def audit_run(
    *,
    run_dir: Path,
    dataset: str,
    expectation: RunExpectation,
    bootstrap_replicates: int = 10_000,
) -> AuditedRun:
    """Strictly validate one completed fair-benchmark run."""
    _require(dataset in DATASET_ORDER, f"unsupported dataset: {dataset}")
    run_dir = run_dir.expanduser().resolve()
    dataset_dir = run_dir / dataset
    required_paths = {
        "run_metadata": run_dir / "run_metadata.json",
        "dataset_summary": dataset_dir / "dataset_summary.json",
        "seedwise_ranked_sequences": dataset_dir / "seedwise_ranked_sequences.csv",
        "dataset_sampler_metadata": dataset_dir / "seedwise_sampler_metadata.csv",
        "seedwise_min_energy": run_dir / "seedwise_min_energy.csv",
        "root_sampler_metadata": run_dir / "seedwise_sampler_metadata.csv",
        "rank_energy_stats": dataset_dir / "rank_energy_stats.csv",
    }
    for name, path in required_paths.items():
        _require(path.is_file(), f"{dataset}: missing required artifact {name}: {path}")

    run = _load_json(required_paths["run_metadata"])
    summary = _load_json(required_paths["dataset_summary"])
    run_validation = _validate_run_metadata(
        run=run,
        summary=summary,
        dataset=dataset,
        expectation=expectation,
    )
    metadata, metadata_validation = _validate_metadata_rows(
        path=required_paths["dataset_sampler_metadata"],
        dataset=dataset,
        expectation=expectation,
    )
    _, root_metadata_rows = _read_csv(required_paths["root_sampler_metadata"])
    _require(
        len(root_metadata_rows) == expectation.num_seeds * 2,
        f"{dataset}: root sampler metadata count mismatch",
    )
    dataset_metadata_sha = sha256_file(required_paths["dataset_sampler_metadata"])
    root_metadata_sha = sha256_file(required_paths["root_sampler_metadata"])
    _require(
        dataset_metadata_sha == root_metadata_sha,
        f"{dataset}: root and dataset sampler metadata differ",
    )

    input_provenance: dict[str, dict[str, Any]] = {}
    for name, record in summary.get("input_provenance", {}).items():
        input_provenance[name] = _verify_embedded_artifact(
            record,
            f"{dataset} input_provenance.{name}",
        )
    _require(
        {"sqbm_csv", "checkpoint"}.issubset(input_provenance),
        f"{dataset}: checkpoint/SQBM provenance is incomplete",
    )
    provenance_registry = _load_provenance_registry()
    canonical_inputs = provenance_registry["production_run_inputs"][dataset]
    for name, expected in canonical_inputs.items():
        _require(name in input_provenance, f"{dataset}: missing canonical input {name}")
        observed = input_provenance[name]
        _require(
            observed["sha256"] == expected["sha256"],
            f"{dataset}: canonical {name} SHA-256 mismatch",
        )
        _require(
            Path(observed["path"]).resolve() == Path(expected["path"]).resolve(),
            f"{dataset}: canonical {name} path mismatch",
        )
    for name, record in run.get("software_provenance", {}).items():
        input_provenance[f"software_{name}"] = _verify_embedded_artifact(
            record,
            f"{dataset} software_provenance.{name}",
        )
    canonical_software = provenance_registry.get("classical_benchmark_software", {})
    _require(
        set(canonical_software) == {"benchmark_script", "sampler_script"},
        f"{dataset}: registered classical software provenance is incomplete",
    )
    for name, expected in canonical_software.items():
        key = f"software_{name}"
        _require(key in input_provenance, f"{dataset}: missing software provenance {name}")
        observed = input_provenance[key]
        _require(
            observed["sha256"] == expected["sha256"],
            f"{dataset}: registered {name} SHA-256 mismatch",
        )
        _require(
            Path(observed["path"]).resolve() == Path(expected["path"]).resolve(),
            f"{dataset}: registered {name} path mismatch",
        )

    energy_parameters = _load_analytic_energy_parameters(
        Path(input_provenance["checkpoint"]["path"])
    )
    _require(
        energy_parameters.visible_bias.shape[0] == DATASET_LENGTHS[dataset],
        f"{dataset}: checkpoint sequence length mismatch",
    )
    pooled_curves, seed_minima, row_count, energy_validation = _stream_ranked_rows(
        path=required_paths["seedwise_ranked_sequences"],
        dataset=dataset,
        expectation=expectation,
        energy_parameters=energy_parameters,
    )
    _crosscheck_seedwise_minimum(
        path=required_paths["seedwise_min_energy"],
        dataset=dataset,
        expectation=expectation,
        metadata=metadata,
        seed_minima=seed_minima,
    )
    sqbm_curve = _crosscheck_rank_curve(
        path=required_paths["rank_energy_stats"],
        dataset=dataset,
        expectation=expectation,
        pooled_curves=pooled_curves,
    )

    pooled_metrics = {
        method: _rank_metrics(values, expectation.top_k) for method, values in pooled_curves.items()
    }
    seedwise_rows: list[dict[str, Any]] = []
    seed_summaries: dict[str, dict[str, Any]] = {}
    by_method: dict[str, list[float]] = {method: [] for method in CLASSICAL_METHODS}
    paired_differences: list[float] = []
    for seed_base in range(
        expectation.base_seed,
        expectation.base_seed + expectation.num_seeds,
    ):
        neal_min = seed_minima[(seed_base, "neal")]
        pt_min = seed_minima[(seed_base, "ptemcee")]
        paired_differences.append(neal_min - pt_min)
        for method, value in (("neal", neal_min), ("ptemcee", pt_min)):
            by_method[method].append(value)
            seedwise_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "seed_base": seed_base,
                    "sampler_seed": int(metadata[(seed_base, method)]["sampler_seed"]),
                    "min_energy": value,
                    "elapsed_sec": float(metadata[(seed_base, method)]["elapsed_sec"]),
                    "status": str(metadata[(seed_base, method)]["status"]),
                }
            )
    dataset_offset = DATASET_ORDER.index(dataset) * 10
    for method_index, method in enumerate(CLASSICAL_METHODS):
        seed_summaries[method] = _summarize_seed_minima(
            by_method[method],
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=BOOTSTRAP_SEED + dataset_offset + method_index,
        )
    paired = exact_wilcoxon(paired_differences)
    paired.update(
        {
            "dataset": dataset,
            "pair_key": "seed_base",
            "difference_direction": "neal_min_minus_ptemcee_min",
            "mean_difference": float(statistics.fmean(paired_differences)),
            "median_difference": float(statistics.median(paired_differences)),
            "paired_bootstrap_ci95": paired_bootstrap_ci(
                paired_differences,
                replicates=bootstrap_replicates,
                seed=BOOTSTRAP_SEED + dataset_offset + 2,
            ),
        }
    )
    source_artifacts = {name: artifact_record(path) for name, path in required_paths.items()}
    source_artifacts.update({f"input_{name}": record for name, record in input_provenance.items()})
    validation = {
        "status": "passed",
        "dataset": dataset,
        **run_validation,
        **energy_validation,
        "expected_num_seeds": expectation.num_seeds,
        "expected_top_k_per_seed": expectation.top_k,
        "n_sampler_pairs": metadata_validation["n_sampler_pairs"],
        "n_ranked_rows": row_count,
        "all_statuses_time_limit_reached": metadata_validation["all_statuses_time_limit_reached"],
        "all_timeboxes_verified": metadata_validation["all_timeboxes_verified"],
        "seed_pairing_verified_by_seed_base": True,
        "ranked_sequence_groups_complete": True,
        "pooled_duplicate_sequences_removed": True,
        "pooled_rank_curve_crosscheck": True,
        "seedwise_minimum_crosscheck": True,
        "input_hashes_verified": True,
        "checkpoint_hash_verified": True,
        "energy_semantics_verified": True,
        "sqbm_source_hash_verified": True,
        "classical_software_provenance_verified": True,
        "sqbm_top_k": len(sqbm_curve),
    }
    return AuditedRun(
        dataset=dataset,
        validation=validation,
        pooled_curves=pooled_curves,
        pooled_metrics=pooled_metrics,
        seedwise_minima=seedwise_rows,
        seed_summaries=seed_summaries,
        paired_wilcoxon=paired,
        source_artifacts=source_artifacts,
        input_provenance=input_provenance,
    )


def _normalise_candidate_sequence(raw: Any, *, dataset: str, context: str) -> str:
    sequence = str(raw).strip().upper().replace("T", "U")
    _require(sequence.isascii(), f"{dataset}: non-ASCII sequence in {context}")
    _require(
        len(sequence) == DATASET_LENGTHS[dataset] and set(sequence).issubset({"A", "C", "G", "U"}),
        f"{dataset}: invalid sequence in {context}",
    )
    return sequence


def _git_blob_bytes(
    *,
    source: Mapping[str, Any],
    record: Mapping[str, Any],
    context: str,
) -> tuple[bytes, dict[str, Any]]:
    """Read and verify an immutable local Git blob without checking it out."""
    repository = Path(str(source.get("repository_path", ""))).expanduser().resolve()
    commit = str(source.get("commit", ""))
    git_path = str(record.get("git_path", ""))
    _require(repository.is_dir(), f"{context}: Git repository is unavailable")

    def git(*arguments: str) -> bytes:
        completed = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=False,
            capture_output=True,
        )
        _require(
            completed.returncode == 0,
            f"{context}: local Git object lookup failed",
        )
        return completed.stdout

    resolved_commit = git("rev-parse", f"{commit}^{{commit}}").decode().strip()
    _require(resolved_commit == commit, f"{context}: Git commit mismatch")
    observed_blob = git("rev-parse", f"{commit}:{git_path}").decode().strip()
    _require(observed_blob == record.get("git_blob"), f"{context}: Git blob mismatch")
    payload = git("cat-file", "blob", observed_blob)
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    _require(
        observed_sha256 == record.get("sha256"),
        f"{context}: recovered CSV SHA-256 mismatch",
    )
    _require(
        len(payload) == record.get("size_bytes"),
        f"{context}: recovered CSV size mismatch",
    )
    return payload, {
        "repository_path": str(repository),
        "commit": commit,
        "git_path": git_path,
        "git_blob": observed_blob,
        "size_bytes": len(payload),
        "sha256": observed_sha256,
    }


def _parse_transposed_sqbm_candidates(
    path: Path,
    *,
    dataset: str,
) -> list[tuple[int, str, float]]:
    """Parse the pinned SQBM transposed candidate CSV."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except OSError as error:
        raise AuditError(f"{dataset}: cannot read SQBM candidate CSV: {error}") from error
    _require(bool(rows), f"{dataset}: empty SQBM candidate CSV")
    width = len(rows[0])
    _require(
        width > 1 and all(len(row) == width for row in rows),
        f"{dataset}: ragged SQBM candidate CSV",
    )
    header = rows[0]
    _require(header[0] == "", f"{dataset}: SQBM index header is not blank")
    _require(
        header[1:] == [str(index) for index in range(1, width)],
        f"{dataset}: SQBM sample identifiers are not sequential",
    )
    row_keys = [row[0] for row in rows[1:]]
    _require(len(row_keys) == len(set(row_keys)), f"{dataset}: duplicate SQBM row key")
    _require(
        row_keys.count("sequence") == 1 and row_keys.count("objective") == 1,
        f"{dataset}: SQBM sequence/objective row is missing",
    )
    by_key = {row[0]: row[1:] for row in rows[1:]}
    _require(width - 1 == 1000, f"{dataset}: SQBM source is not 1000 candidates")
    candidates: list[tuple[int, str, float]] = []
    for source_id, (raw_sequence, raw_objective) in enumerate(
        zip(by_key["sequence"], by_key["objective"], strict=True),
        start=1,
    ):
        sequence = _normalise_candidate_sequence(
            raw_sequence,
            dataset=dataset,
            context=f"SQBM sample {source_id}",
        )
        objective = _as_float(raw_objective, f"{dataset} SQBM objective {source_id}")
        candidates.append((source_id, sequence, objective))
    return candidates


def _parse_long_git_candidates(
    payload: bytes,
    *,
    dataset: str,
    method: str,
    expected_rows: int,
    expected_schema: Sequence[str],
) -> list[tuple[int, str, float]]:
    """Parse one recovered external solver rank/sequence/energy blob."""
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise AuditError(f"{dataset} {method}: recovered CSV is not UTF-8") from error
    reader = csv.DictReader(io.StringIO(text, newline=""))
    _require(
        list(reader.fieldnames or []) == list(expected_schema),
        f"{dataset} {method}: recovered CSV schema mismatch",
    )
    rows = list(reader)
    _require(
        len(rows) == expected_rows,
        f"{dataset} {method}: recovered CSV row count mismatch",
    )
    candidates: list[tuple[int, str, float]] = []
    for expected_rank, row in enumerate(rows, start=1):
        _require(None not in row, f"{dataset} {method}: ragged recovered CSV")
        rank = _as_int(row["rank"], f"{dataset} {method} rank")
        _require(
            rank == expected_rank,
            f"{dataset} {method}: recovered ranks are not sequential",
        )
        sequence = _normalise_candidate_sequence(
            row["sequence"],
            dataset=dataset,
            context=f"{method} rank {rank}",
        )
        reported = _as_float(row["energy"], f"{dataset} {method} energy")
        candidates.append((rank, sequence, reported))
    return candidates


def _rescore_candidate_set(
    *,
    candidates: Sequence[tuple[int, str, float]],
    parameters: AnalyticEnergyParameters,
    dataset: str,
    method: str,
    minimum_unique: int,
    require_joint_upper_bound: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate and rank retained candidates by canonical analytic E_design."""
    best_reported: dict[str, tuple[float, int]] = {}
    for source_rank, sequence, reported in candidates:
        current = best_reported.get(sequence)
        proposed = (reported, source_rank)
        if current is None or proposed < current:
            best_reported[sequence] = proposed
    _require(
        len(best_reported) >= minimum_unique,
        f"{dataset} {method}: fewer than {minimum_unique} unique candidates",
    )
    sequences = sorted(best_reported)
    energies = _score_analytic_energy_batch(parameters, sequences)
    _require(
        np.all(np.isfinite(energies)),
        f"{dataset} {method}: non-finite analytic E_design",
    )
    rescored: list[dict[str, Any]] = []
    gaps: list[float] = []
    for sequence, design_energy in zip(sequences, energies, strict=True):
        reported, source_rank = best_reported[sequence]
        gap = float(reported - design_energy)
        gaps.append(gap)
        if require_joint_upper_bound:
            _require(
                gap >= -1e-10,
                f"{dataset} {method}: joint objective is below analytic E_design",
            )
        rescored.append(
            {
                "source_rank": source_rank,
                "sequence": sequence,
                "legacy_joint_energy": reported,
                "energy_design": float(design_energy),
            }
        )
    rescored.sort(key=lambda row: (row["energy_design"], row["sequence"]))
    return rescored, {
        "status": "passed",
        "dataset": dataset,
        "method": method,
        "n_source_rows": len(candidates),
        "n_unique_sequences": len(rescored),
        "n_duplicates_removed": len(candidates) - len(rescored),
        "minimum_unique_required": minimum_unique,
        "energy_definition": ANALYTIC_ENERGY_DEFINITION,
        "energy_validation_status": "independently_recomputed_from_checkpoint",
        "stored_minus_design_min": min(gaps),
        "stored_minus_design_max": max(gaps),
        "joint_objective_upper_bound_verified": require_joint_upper_bound,
        "deterministic_sort": "energy_design_then_sequence",
    }


def load_existing_solver_curves(
    *,
    legacy_curve_dir: Path,
    datasets: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Recover candidate sequences and put all retained methods on E_design."""
    rows_out: list[dict[str, Any]] = []
    sources: dict[str, dict[str, Any]] = {}
    registry = _load_provenance_registry()
    expected_exports = registry["existing_rank_curve_exports"]
    external = registry["external_solver_sequence_exports"]
    git_source = external["git_source"]
    metadata_payload, metadata_source = _git_blob_bytes(
        source=git_source,
        record=external["merged_export_metadata"],
        context="external solver merged-export metadata",
    )
    try:
        merged_metadata = json.loads(metadata_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError("external solver merged-export metadata is invalid") from error
    _require(
        isinstance(merged_metadata, Mapping),
        "external solver merged-export metadata root is not an object",
    )
    _require(
        set(merged_metadata.get("datasets", [])) == set(DATASET_ORDER),
        "external solver merged-export metadata datasets mismatch",
    )
    _require(
        merged_metadata.get("sqbm_base_solves") == 1000
        and merged_metadata.get("fixstars_base_num_solves") == 1000,
        "external solver merged-export metadata solve counts mismatch",
    )
    da_sources = merged_metadata.get("da_dirs_by_method", {}).get("fujitsu-da-ns1000", {})
    fixstars_root = str(merged_metadata.get("fixstars_run_dir", ""))
    _require(
        isinstance(da_sources, Mapping) and set(da_sources) == set(DATASET_ORDER),
        "external solver Fujitsu source mapping is incomplete",
    )
    for dataset in DATASET_ORDER:
        configured = external["datasets"][dataset]
        fujitsu_git_path = str(configured["fujitsu-da-ns1000"]["git_path"])
        fixstars_git_path = str(configured["fixstars-constraint"]["git_path"])
        marker = f"/{dataset}/top_sequences_"
        _require(
            marker in fujitsu_git_path and marker in fixstars_git_path,
            f"{dataset}: external candidate Git path is malformed",
        )
        fujitsu_run_root = fujitsu_git_path.split(marker, 1)[0]
        fixstars_run_root = fixstars_git_path.split(marker, 1)[0]
        _require(
            str(da_sources[dataset]).rstrip("/").endswith(fujitsu_run_root),
            f"{dataset}: Fujitsu candidate path disagrees with merged metadata",
        )
        _require(
            fixstars_root.rstrip("/").endswith(fixstars_run_root),
            f"{dataset}: Fixstars candidate path disagrees with merged metadata",
        )
    sources["external_merged_export_metadata"] = metadata_source
    sources["external_merged_export_metadata_validation"] = {
        "status": "passed",
        "datasets_verified": list(DATASET_ORDER),
        "fujitsu_source_mapping_verified": True,
        "fixstars_source_mapping_verified": True,
        "sqbm_base_solves": 1000,
        "fujitsu_base_solves": 1000,
        "fixstars_base_solves": 1000,
        "metadata_sha256": metadata_source["sha256"],
    }

    for dataset in datasets:
        _require(dataset in DATASET_ORDER, f"unsupported dataset: {dataset}")
        legacy_path = legacy_curve_dir / f"{dataset}_rank_curve_merged.csv"
        _require(
            legacy_path.is_file(),
            f"{dataset}: missing legacy merged provenance export {legacy_path}",
        )
        legacy_source = artifact_record(legacy_path)
        expected_legacy = expected_exports[dataset]
        _require(
            legacy_source["sha256"] == expected_legacy["sha256"],
            f"{dataset}: legacy merged export SHA-256 mismatch",
        )
        _require(
            Path(legacy_source["path"]).resolve() == Path(expected_legacy["path"]).resolve(),
            f"{dataset}: legacy merged export path mismatch",
        )
        legacy_source["publication_role"] = "derived_provenance_only"
        sources[f"existing_curve_{dataset}"] = legacy_source
        legacy_fields, legacy_rows = _read_csv(legacy_path)
        _require(
            len(legacy_rows) == 1000 and {"rank", "sqbm"}.issubset(legacy_fields),
            f"{dataset}: legacy SQBM rank provenance is incomplete",
        )
        legacy_sqbm = []
        for expected_rank, legacy_row in enumerate(legacy_rows, start=1):
            _require(
                _as_int(legacy_row["rank"], f"{dataset} legacy rank") == expected_rank,
                f"{dataset}: legacy ranks are not sequential",
            )
            legacy_sqbm.append(_as_float(legacy_row["sqbm"], f"{dataset} legacy SQBM energy"))

        production_inputs = registry["production_run_inputs"][dataset]
        checkpoint_source = _verify_embedded_artifact(
            production_inputs["checkpoint"], f"{dataset} canonical checkpoint"
        )
        sqbm_source = _verify_embedded_artifact(
            production_inputs["sqbm_csv"], f"{dataset} canonical SQBM CSV"
        )
        sources[f"existing_{dataset}_checkpoint"] = checkpoint_source
        sources[f"existing_{dataset}_sqbm_candidates"] = sqbm_source
        parameters = _load_analytic_energy_parameters(Path(checkpoint_source["path"]))
        _require(
            parameters.visible_bias.shape[0] == DATASET_LENGTHS[dataset],
            f"{dataset}: canonical checkpoint sequence length mismatch",
        )

        sqbm_candidates = _parse_transposed_sqbm_candidates(
            Path(sqbm_source["path"]), dataset=dataset
        )
        sqbm_ranked, sqbm_validation = _rescore_candidate_set(
            candidates=sqbm_candidates,
            parameters=parameters,
            dataset=dataset,
            method="sqbm",
            minimum_unique=1000,
            require_joint_upper_bound=False,
        )
        sqbm_max_abs_error = max(
            abs(row["energy_design"] - expected)
            for row, expected in zip(sqbm_ranked, legacy_sqbm, strict=True)
        )
        _require(
            sqbm_max_abs_error <= ANALYTIC_ENERGY_TOLERANCE,
            f"{dataset}: rescored SQBM curve differs from pinned merged curve",
        )
        sqbm_validation.update(
            {
                "rank_curve_max_abs_error": sqbm_max_abs_error,
                "rank_curve_tolerance": ANALYTIC_ENERGY_TOLERANCE,
                "raw_stored_minus_design_min": min(
                    row["legacy_joint_energy"] - row["energy_design"] for row in sqbm_ranked
                ),
                "raw_stored_minus_design_max": max(
                    row["legacy_joint_energy"] - row["energy_design"] for row in sqbm_ranked
                ),
                "source_sha256": sqbm_source["sha256"],
                "checkpoint_sha256": checkpoint_source["sha256"],
            }
        )
        sources[f"existing_{dataset}_sqbm_analytic_validation"] = sqbm_validation
        for rank, row in enumerate(sqbm_ranked, start=1):
            rows_out.append(
                {
                    "dataset": dataset,
                    "method": LEGACY_METHODS["sqbm"]["method"],
                    "method_label": LEGACY_METHODS["sqbm"]["label"],
                    "rank": rank,
                    "energy": row["energy_design"],
                    "energy_design": row["energy_design"],
                    "legacy_joint_energy": None,
                    "energy_definition": ANALYTIC_ENERGY_DEFINITION,
                    "energy_validation_status": "independently_recomputed_from_checkpoint",
                    "source_status": "verified_raw_sequence_rescore",
                    "source_path": sqbm_source["path"],
                    "source_sha256": sqbm_source["sha256"],
                    "source_locator": f"sample[{row['source_rank']}]",
                }
            )

        configured_external = external["datasets"][dataset]
        _require(
            set(configured_external) == {"fujitsu-da-ns1000", "fixstars-constraint"},
            f"{dataset}: external solver sequence registry is incomplete",
        )
        for column in ("fujitsu-da-ns1000", "fixstars-constraint"):
            record = configured_external[column]
            _require(
                record["checkpoint_sha256"] == checkpoint_source["sha256"],
                f"{dataset} {column}: checkpoint provenance mismatch",
            )
            payload, git_record = _git_blob_bytes(
                source=git_source,
                record=record,
                context=f"{dataset} {column} sequence candidates",
            )
            sources[f"external_{dataset}_{column}_candidates"] = git_record
            candidates = _parse_long_git_candidates(
                payload,
                dataset=dataset,
                method=column,
                expected_rows=int(record["expected_rows"]),
                expected_schema=record["schema"],
            )
            ranked, validation = _rescore_candidate_set(
                candidates=candidates,
                parameters=parameters,
                dataset=dataset,
                method=column,
                minimum_unique=200,
                require_joint_upper_bound=True,
            )
            validation.update(
                {
                    "git_commit": git_source["commit"],
                    "git_blob": git_record["git_blob"],
                    "source_sha256": git_record["sha256"],
                    "checkpoint_sha256": checkpoint_source["sha256"],
                    "candidate_set_scope": "reranked_within_retained_joint_objective_candidates",
                }
            )
            sources[f"external_{dataset}_{column}_analytic_validation"] = validation
            method_info = LEGACY_METHODS[column]
            for rank, row in enumerate(ranked, start=1):
                rows_out.append(
                    {
                        "dataset": dataset,
                        "method": method_info["method"],
                        "method_label": method_info["label"],
                        "rank": rank,
                        "energy": row["energy_design"],
                        "energy_design": row["energy_design"],
                        "legacy_joint_energy": row["legacy_joint_energy"],
                        "energy_definition": ANALYTIC_ENERGY_DEFINITION,
                        "energy_validation_status": "independently_recomputed_from_checkpoint",
                        "source_status": "verified_git_candidate_rescore",
                        "source_path": (
                            f"{git_record['repository_path']}@{git_record['commit']}:"
                            f"{git_record['git_path']}"
                        ),
                        "source_sha256": git_record["sha256"],
                        "source_locator": f"original_rank[{row['source_rank']}]",
                    }
                )
    return rows_out, sources


def _resolve_rbm_script_snapshot(
    *,
    dataset: str,
    declared_script: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Resolve a run's producer hash to an immutable, dataset-scoped snapshot."""
    registry = _load_provenance_registry().get("rbm_direct_gibbs", {})
    versions = registry.get("script_versions", [])
    _require(
        isinstance(versions, list) and bool(versions),
        "RBM script_versions provenance registry is missing",
    )
    declared_sha = str(declared_script.get("sha256", ""))
    matches = [
        version
        for version in versions
        if isinstance(version, Mapping) and version.get("sha256") == declared_sha
    ]
    _require(
        len(matches) == 1,
        f"{dataset}: RBM script hash is not uniquely registered",
    )
    version = matches[0]
    registered_datasets = version.get("datasets", [])
    _require(
        isinstance(registered_datasets, list) and dataset in registered_datasets,
        f"{dataset}: RBM script version is not registered for this dataset",
    )
    _require(
        version.get("temperature_scaling") == "both_conditionals",
        f"{dataset}: RBM script version lacks both-conditionals temperature scaling",
    )
    snapshot = version.get("snapshot", {})
    _require(
        isinstance(snapshot, Mapping),
        f"{dataset}: RBM script snapshot record is missing",
    )
    _require(
        snapshot.get("sha256") == declared_sha,
        f"{dataset}: RBM script snapshot hash differs from declared script",
    )
    verified_snapshot = _verify_embedded_artifact(
        snapshot,
        f"{dataset} RBM script snapshot",
    )
    _require(
        snapshot.get("size_bytes") == verified_snapshot["size_bytes"],
        f"{dataset}: RBM script snapshot size mismatch",
    )

    historical_path = Path(str(declared_script.get("path", ""))).expanduser()
    if historical_path.is_file() and sha256_file(historical_path) == declared_sha:
        path_status = "current"
    else:
        path_status = "historical_path_stale"
    return verified_snapshot, path_status


def _resolve_rbm_annealing_snapshot(
    *,
    dataset: str,
    declared_module: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Resolve the temperature-scaling implementation to a pinned snapshot."""
    registry = _load_provenance_registry().get("rbm_direct_gibbs", {})
    versions = registry.get("annealing_versions", [])
    _require(
        isinstance(versions, list) and bool(versions),
        "RBM annealing_versions provenance registry is missing",
    )
    declared_sha = str(declared_module.get("sha256", ""))
    matches = [
        version
        for version in versions
        if isinstance(version, Mapping) and version.get("sha256") == declared_sha
    ]
    _require(
        len(matches) == 1,
        f"{dataset}: RBM annealing module hash is not uniquely registered",
    )
    version = matches[0]
    _require(
        dataset in version.get("datasets", []),
        f"{dataset}: RBM annealing module is not registered for this dataset",
    )
    _require(
        version.get("temperature_scaling") == "both_conditionals",
        f"{dataset}: registered RBM temperature scaling is not both-conditionals",
    )
    snapshot = version.get("snapshot", {})
    _require(
        isinstance(snapshot, Mapping) and snapshot.get("sha256") == declared_sha,
        f"{dataset}: RBM annealing snapshot record mismatch",
    )
    verified_snapshot = _verify_embedded_artifact(
        snapshot,
        f"{dataset} RBM annealing snapshot",
    )
    _require(
        snapshot.get("size_bytes") == verified_snapshot["size_bytes"],
        f"{dataset}: RBM annealing snapshot size mismatch",
    )
    historical_path = Path(str(declared_module.get("path", ""))).expanduser()
    if historical_path.is_file() and sha256_file(historical_path) == declared_sha:
        path_status = "current"
    else:
        path_status = "historical_path_stale"
    return verified_snapshot, path_status


def _verify_manifest_output(
    *,
    record: Mapping[str, Any],
    expected_path: Path,
    context: str,
) -> dict[str, Any]:
    """Verify path, size, and digest for an output declared by a run manifest."""
    declared_path = Path(str(record.get("path", ""))).expanduser().resolve()
    _require(
        declared_path == expected_path.resolve(),
        f"{context} path mismatch",
    )
    verified = _verify_embedded_artifact(record, context)
    _require(
        record.get("size_bytes") == verified["size_bytes"],
        f"{context} size mismatch",
    )
    return verified


def load_rbm_direct_curve(
    *,
    rbm_root: Path | None,
    dataset: str,
    checkpoint_record: Mapping[str, Any],
    required: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    """Load and strictly validate one SA/10x direct-Gibbs Top-200 curve."""
    if rbm_root is None:
        _require(not required, f"{dataset}: required RBM Gibbs root was not supplied")
        return [], {}, "not_requested"
    run_dir = rbm_root / dataset / "sa_10x"
    if not run_dir.exists():
        _require(not required, f"{dataset}: required RBM Gibbs run is missing")
        return [], {}, "optional_missing"
    paths = {
        "manifest": run_dir / "run_manifest.json",
        "result": run_dir / "benchmark_result.json",
        "top200": run_dir / "top200.json",
    }
    for name, path in paths.items():
        _require(path.is_file(), f"{dataset}: partial RBM Gibbs input missing {name}")
    manifest = _load_json(paths["manifest"])
    result = _load_json(paths["result"])
    _require(manifest.get("schema_version") == 1, f"{dataset}: RBM manifest schema mismatch")
    _require(manifest.get("status") == "completed", f"{dataset}: RBM manifest incomplete")
    _require(manifest.get("dataset") == dataset, f"{dataset}: RBM manifest dataset mismatch")
    _require(bool(manifest.get("completed_at")), f"{dataset}: RBM completion time is missing")
    _require(manifest.get("error") is None, f"{dataset}: RBM manifest retains an error")
    _require(
        manifest.get("validation", {}).get("status") == "passed",
        f"{dataset}: RBM manifest validation failed",
    )
    resolved_device = str(manifest.get("resolved_device", ""))
    _require(
        resolved_device.startswith("cuda:"),
        f"{dataset}: RBM production run was not resolved to a CUDA device",
    )
    validation_checks = {
        "n_top_sequences": 200,
        "top200_sorted_unique": True,
        "top200_metrics_crosschecked": True,
        "top200_full_precision": True,
    }
    for key, expected in validation_checks.items():
        _require(
            manifest.get("validation", {}).get(key) == expected,
            f"{dataset}: RBM manifest validation {key} mismatch",
        )
    settings = manifest.get("settings", {})
    checks = {
        "dataset": dataset,
        "method": "sa",
        "beta_mult": 10.0,
        "wall_seconds": 10000.0,
        "num_chains": 8192,
        "sa_steps_per_temp": 20,
        "sa_burn_in": 100,
        "temperature_scaling": "both_conditionals",
    }
    for key, expected in checks.items():
        _require(settings.get(key) == expected, f"{dataset}: RBM setting {key} mismatch")
    _require(manifest.get("seed") == 20260220, f"{dataset}: RBM seed mismatch")
    checkpoint = manifest.get("input_artifacts", {}).get("checkpoint", {})
    _require(
        checkpoint.get("sha256") == checkpoint_record.get("sha256"),
        f"{dataset}: RBM and solver checkpoint hashes differ",
    )
    _require(
        Path(str(checkpoint.get("path", ""))).expanduser().resolve()
        == Path(str(checkpoint_record.get("path", ""))).expanduser().resolve(),
        f"{dataset}: RBM and solver checkpoint paths differ",
    )
    _verify_embedded_artifact(checkpoint, f"{dataset} RBM checkpoint")
    script_record = manifest.get("input_artifacts", {}).get("script", {})
    script_snapshot, script_path_status = _resolve_rbm_script_snapshot(
        dataset=dataset,
        declared_script=script_record,
    )
    annealing_record = manifest.get("input_artifacts", {}).get("annealing_module", {})
    annealing_snapshot, annealing_path_status = _resolve_rbm_annealing_snapshot(
        dataset=dataset,
        declared_module=annealing_record,
    )
    for key, artifact_name in (("benchmark_result", "result"), ("top200", "top200")):
        embedded = manifest.get("output_artifacts", {}).get(key, {})
        _verify_manifest_output(
            record=embedded,
            expected_path=paths[artifact_name],
            context=f"{dataset} RBM {key}",
        )
    _require(result.get("dataset") == dataset, f"{dataset}: RBM result dataset mismatch")
    _require(result.get("method") == "sa", f"{dataset}: RBM method mismatch")
    _require(result.get("beta_mult") == 10.0, f"{dataset}: RBM beta mismatch")
    _require(result.get("wall_seconds") == 10000.0, f"{dataset}: RBM wall time mismatch")
    _require(result.get("e_only") is True, f"{dataset}: RBM result is not E-only")
    _require(
        result.get("temperature_scaling") == "both_conditionals",
        f"{dataset}: RBM result did not scale both Gibbs conditionals",
    )
    _require(
        Path(str(result.get("checkpoint", ""))).expanduser().resolve()
        == Path(str(checkpoint_record.get("path", ""))).expanduser().resolve(),
        f"{dataset}: RBM result checkpoint path mismatch",
    )
    ranked = json.loads(paths["top200"].read_text(encoding="utf-8"))
    _require(isinstance(ranked, list), f"{dataset}: RBM Top200 root is not a list")
    _require(len(ranked) == 200, f"{dataset}: RBM curve is not Top200")
    _require(
        all(isinstance(row, list) and len(row) == 2 for row in ranked),
        f"{dataset}: malformed RBM Top200 row",
    )
    sequences = [str(row[0]) for row in ranked]
    energies = [_as_float(row[1], f"{dataset} RBM energy") for row in ranked]
    _require(len(set(sequences)) == 200, f"{dataset}: duplicate RBM sequences")
    _require(
        all(
            len(sequence) == DATASET_LENGTHS[dataset]
            and set(sequence).issubset({"A", "C", "G", "U"})
            for sequence in sequences
        ),
        f"{dataset}: RBM sequence alphabet/length mismatch",
    )
    _require(
        all(right + 1e-12 >= left for left, right in zip(energies, energies[1:])),
        f"{dataset}: RBM curve is not sorted",
    )
    parameters = _load_analytic_energy_parameters(Path(str(checkpoint_record["path"])))
    recomputed = _score_analytic_energy_batch(parameters, sequences)
    _require(
        np.isfinite(recomputed).all(),
        f"{dataset}: RBM Top200 contains non-finite recomputed E_design",
    )
    energy_errors = np.abs(recomputed - np.asarray(energies, dtype=np.float64))
    max_energy_error = float(energy_errors.max())
    _require(
        max_energy_error <= ANALYTIC_ENERGY_TOLERANCE,
        f"{dataset}: RBM Top200 analytic E_design mismatch",
    )
    metrics = result.get("metrics", {})
    actual_elapsed_s = _as_float(metrics.get("elapsed_s"), f"{dataset} RBM metrics.elapsed_s")
    _require(
        actual_elapsed_s >= 10000.0,
        f"{dataset}: RBM metrics.elapsed_s is shorter than the 10000-s protocol",
    )
    _require(
        _as_int(metrics.get("n_unique"), f"{dataset} RBM n_unique") >= 200,
        f"{dataset}: RBM result has fewer than 200 unique sequences",
    )
    _require(
        _as_int(metrics.get("total_seen"), f"{dataset} RBM total_seen")
        >= _as_int(metrics.get("n_unique"), f"{dataset} RBM n_unique"),
        f"{dataset}: RBM total_seen is smaller than n_unique",
    )
    expected_metrics = _rank_metrics(energies, 200)
    for result_key, expected_key in (
        ("E@1", "e_at_1"),
        ("E@10", "e_at_10"),
        ("E@200", "e_at_200"),
        ("mean_top200", "mean_top_200"),
    ):
        _require(
            _same_float(
                float(metrics[result_key]),
                expected_metrics[expected_key],
                tolerance=1e-12,
            ),
            f"{dataset}: RBM {result_key} cross-check failed",
        )
    source = artifact_record(paths["top200"])
    rows = [
        {
            "dataset": dataset,
            "method": "rbm_gibbs_sa_10x",
            "method_label": METHOD_LABELS["rbm_gibbs_sa_10x"],
            "rank": rank,
            "energy": energy,
            "energy_design": energy,
            "legacy_joint_energy": None,
            "energy_definition": ANALYTIC_ENERGY_DEFINITION,
            "energy_validation_status": "independently_recomputed_from_checkpoint",
            "source_status": "verified_manifest_primary_artifact",
            "source_path": source["path"],
            "source_sha256": source["sha256"],
            "source_locator": f"row[{rank - 1}]",
        }
        for rank, energy in enumerate(energies, start=1)
    ]
    return (
        rows,
        {f"rbm_{dataset}_{name}": artifact_record(path) for name, path in paths.items()}
        | {
            f"rbm_{dataset}_script_snapshot": script_snapshot,
            f"rbm_{dataset}_annealing_snapshot": annealing_snapshot,
            f"rbm_{dataset}_declared_script": {
                "path": str(script_record.get("path", "")),
                "size_bytes": script_record.get("size_bytes"),
                "sha256": str(script_record.get("sha256", "")),
                "path_status": script_path_status,
            },
            f"rbm_{dataset}_declared_annealing_module": {
                "path": str(annealing_record.get("path", "")),
                "size_bytes": annealing_record.get("size_bytes"),
                "sha256": str(annealing_record.get("sha256", "")),
                "path_status": annealing_path_status,
            },
            f"rbm_{dataset}_analytic_validation": {
                "status": "passed",
                "energy_definition": ANALYTIC_ENERGY_DEFINITION,
                "energy_validation_status": "independently_recomputed_from_checkpoint",
                "n_rows": len(energies),
                "tolerance": ANALYTIC_ENERGY_TOLERANCE,
                "max_abs_error": max_energy_error,
                "temperature_scaling": "both_conditionals",
                "gpu_device_verified": True,
                "resolved_device": resolved_device,
                "actual_wall_time_verified": True,
                "required_wall_seconds": 10000.0,
                "actual_elapsed_s": actual_elapsed_s,
            },
        },
        "verified",
    )


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _plot_rank_curve(
    *,
    dataset: str,
    rank_rows: Sequence[Mapping[str, Any]],
    png_path: Path,
    pdf_path: Path,
    plot_top_n: int,
) -> None:
    methods: dict[str, list[tuple[int, float]]] = {}
    for row in rank_rows:
        if row["dataset"] != dataset or int(row["rank"]) > plot_top_n:
            continue
        methods.setdefault(str(row["method"]), []).append((int(row["rank"]), float(row["energy"])))
    _require(bool(methods), f"{dataset}: no rows available for plotting")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(RANK_FIGURE_STYLE)
    figure, axis = plt.subplots(figsize=RANK_FIGURE_SIZE_INCHES)
    ordered_methods = [
        "sqbm_ns1000",
        "fujitsu_da_ns1000",
        "fixstars_constraint_ns1000",
        "neal",
        "ptemcee",
        "rbm_gibbs_sa_10x",
    ]
    for method in ordered_methods:
        points = methods.get(method)
        if not points:
            continue
        points.sort()
        ranks, energies = zip(*points)
        style = METHOD_STYLES[method]
        axis.plot(
            ranks,
            energies,
            label=METHOD_LABELS[method],
            **style,
        )
    axis.set_xlabel("Rank")
    axis.set_ylabel(r"Design energy $E_{design}$")
    axis.set_title(DATASET_LABELS[dataset])
    axis.set_xlim(1, plot_top_n)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, loc="best")
    figure.tight_layout()
    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "RaptQA deterministic solver aggregation"},
    )
    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        metadata={
            "Creator": "RaptQA deterministic solver aggregation",
            "Producer": "Matplotlib",
            "CreationDate": FIXED_PDF_DATE,
            "ModDate": FIXED_PDF_DATE,
        },
    )
    plt.close(figure)


def _publish_figures_transactionally(
    publications: Mapping[str, tuple[Path, Path]],
) -> dict[str, Path]:
    """Stage and atomically replace the complete six-file public figure set."""
    expected_keys = {
        f"{dataset}_{suffix}" for dataset in DATASET_ORDER for suffix in ("png", "pdf")
    }
    _require(
        set(publications) == expected_keys,
        "public figure transaction does not contain all three PNG/PDF pairs",
    )
    targets = [target.expanduser().resolve() for _, target in publications.values()]
    _require(
        len(set(targets)) == len(targets),
        "public figure transaction contains duplicate targets",
    )
    target_parents = {target.parent for target in targets}
    _require(
        len(target_parents) == 1,
        "public figure targets must share one directory/filesystem",
    )
    public_dir = next(iter(target_parents))
    public_dir.mkdir(parents=True, exist_ok=True)
    stage_root = Path(tempfile.mkdtemp(prefix=".solver-figure-publish-", dir=public_dir))
    staged_dir = stage_root / "staged"
    backup_dir = stage_root / "backup"
    staged_dir.mkdir()
    backup_dir.mkdir()
    staged: dict[str, Path] = {}
    backups: dict[str, Path] = {}
    resolved_targets: dict[str, Path] = {}
    preview_hashes: dict[str, str] = {}
    installed: list[str] = []
    ordered_keys = [f"{dataset}_{suffix}" for dataset in DATASET_ORDER for suffix in ("png", "pdf")]
    try:
        for key in ordered_keys:
            preview_raw, target_raw = publications[key]
            preview = preview_raw.expanduser().resolve()
            target = target_raw.expanduser().resolve()
            _require(
                preview.is_file() and preview.stat().st_size > 0,
                f"public figure preview is missing or empty: {preview}",
            )
            _require(
                target.parent == public_dir,
                f"public figure target escaped publication directory: {target}",
            )
            if target.exists():
                _require(target.is_file(), f"public figure target is not a file: {target}")
                backup = backup_dir / key
                shutil.copy2(target, backup)
                backups[key] = backup
            staged_path = staged_dir / key
            shutil.copy2(preview, staged_path)
            preview_hash = sha256_file(preview)
            _require(
                sha256_file(staged_path) == preview_hash,
                f"staged public figure hash mismatch for {key}",
            )
            staged[key] = staged_path
            resolved_targets[key] = target
            preview_hashes[key] = preview_hash

        for key in ordered_keys:
            os.replace(staged[key], resolved_targets[key])
            installed.append(key)

        for key in ordered_keys:
            _require(
                resolved_targets[key].is_file()
                and sha256_file(resolved_targets[key]) == preview_hashes[key],
                f"published public figure verification failed for {key}",
            )
    except Exception as error:
        rollback_errors: list[str] = []
        for key in reversed(installed):
            target = resolved_targets[key]
            try:
                if key in backups:
                    os.replace(backups[key], target)
                else:
                    target.unlink(missing_ok=True)
            except OSError as rollback_error:
                rollback_errors.append(f"{key}: {rollback_error}")
        if rollback_errors:
            raise AuditError(
                "public figure publication transaction failed and rollback was "
                f"incomplete: {rollback_errors}"
            ) from error
        raise AuditError(f"public figure publication transaction failed: {error}") from error
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return resolved_targets


def _is_production_configuration(
    run_dirs: Mapping[str, Path],
    expectations: Mapping[str, RunExpectation],
) -> bool:
    if set(run_dirs) != set(DATASET_ORDER):
        return False
    return all(
        expectations.get(dataset) == production_expectation(dataset) for dataset in DATASET_ORDER
    )


def build_bundle(
    *,
    run_dirs: Mapping[str, Path],
    expectations: Mapping[str, RunExpectation],
    legacy_curve_dir: Path,
    output_dir: Path,
    public_figure_dir: Path,
    publish_figures: bool,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    rbm_root: Path | None = None,
) -> dict[str, Any]:
    """Build the audited source-data bundle and dry-run/public figures."""
    datasets = [dataset for dataset in DATASET_ORDER if dataset in run_dirs]
    _require(datasets, "no production/smoke run directories were supplied")
    _require(
        set(datasets) == set(expectations),
        "run_dirs and expectations cover different datasets",
    )
    production_configuration = _is_production_configuration(run_dirs, expectations)
    if production_configuration:
        _require(
            rbm_root is not None,
            "production aggregation requires three completed RBM Gibbs runs",
        )

    output_dir = output_dir.expanduser().resolve()
    public_figure_dir = public_figure_dir.expanduser().resolve()
    audited: dict[str, AuditedRun] = {}
    source_artifacts: dict[str, dict[str, Any]] = {
        "aggregator_script": artifact_record(Path(__file__)),
    }
    provenance_registry = PROVENANCE_REGISTRY
    if provenance_registry.is_file():
        source_artifacts["provenance_registry"] = artifact_record(provenance_registry)
    rank_rows: list[dict[str, Any]] = []
    rank_summary_rows: list[dict[str, Any]] = []
    seedwise_rows: list[dict[str, Any]] = []
    seed_summary_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    paired_payload: dict[str, Any] = {}
    audit_payload: dict[str, Any] = {}
    rbm_status: dict[str, str] = {}

    existing_rows, existing_sources = load_existing_solver_curves(
        legacy_curve_dir=legacy_curve_dir,
        datasets=datasets,
    )
    rank_rows.extend(existing_rows)
    source_artifacts.update(existing_sources)

    for dataset in datasets:
        result = audit_run(
            run_dir=run_dirs[dataset],
            dataset=dataset,
            expectation=expectations[dataset],
            bootstrap_replicates=bootstrap_replicates,
        )
        audited[dataset] = result
        audit_payload[dataset] = result.validation
        for name, record in result.source_artifacts.items():
            source_artifacts[f"production_{dataset}_{name}"] = record
        ranked_source = result.source_artifacts["seedwise_ranked_sequences"]
        for method, energies in result.pooled_curves.items():
            for rank, energy in enumerate(energies[: expectations[dataset].top_k], start=1):
                rank_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "rank": rank,
                        "energy": energy,
                        "energy_design": energy,
                        "legacy_joint_energy": None,
                        "energy_definition": ANALYTIC_ENERGY_DEFINITION,
                        "energy_validation_status": "independently_recomputed_from_checkpoint",
                        "source_status": (
                            "verified_280_seed_primary_artifact"
                            if production_configuration
                            else "verified_smoke_primary_artifact"
                        ),
                        "source_path": ranked_source["path"],
                        "source_sha256": ranked_source["sha256"],
                        "source_locator": f"pooled_unique_rank[{rank}]",
                    }
                )
        seedwise_rows.extend(result.seedwise_minima)
        for method, summary in result.seed_summaries.items():
            seed_summary_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "n_seeds": summary["n_seeds"],
                    "mean": summary["mean"],
                    "sd_sample": summary["sd_sample"],
                    "median": summary["median"],
                    "q25": summary["q25"],
                    "q75": summary["q75"],
                    "iqr": summary["iqr"],
                    "bootstrap_ci95_low": summary["bootstrap_ci95"]["low"],
                    "bootstrap_ci95_high": summary["bootstrap_ci95"]["high"],
                    "bootstrap_replicates": summary["bootstrap_ci95"]["replicates"],
                    "bootstrap_seed": summary["bootstrap_ci95"]["seed"],
                }
            )
        paired_payload[dataset] = result.paired_wilcoxon
        paired_rows.append(
            {
                "dataset": dataset,
                "n_pairs": result.paired_wilcoxon["n_pairs"],
                "n_nonzero": result.paired_wilcoxon["n_nonzero"],
                "n_zero": result.paired_wilcoxon["n_zero"],
                "difference_direction": result.paired_wilcoxon["difference_direction"],
                "mean_difference": result.paired_wilcoxon["mean_difference"],
                "median_difference": result.paired_wilcoxon["median_difference"],
                "w_two_sided": result.paired_wilcoxon["w_two_sided"],
                "p_two_sided": result.paired_wilcoxon["p_two_sided"],
                "rank_biserial_correlation": result.paired_wilcoxon["rank_biserial_correlation"],
                "bootstrap_ci95_low": result.paired_wilcoxon["paired_bootstrap_ci95"]["low"],
                "bootstrap_ci95_high": result.paired_wilcoxon["paired_bootstrap_ci95"]["high"],
            }
        )

        rbm_rows, rbm_sources, status = load_rbm_direct_curve(
            rbm_root=rbm_root,
            dataset=dataset,
            checkpoint_record=result.input_provenance["checkpoint"],
            required=production_configuration,
        )
        rank_rows.extend(rbm_rows)
        source_artifacts.update(rbm_sources)
        rbm_status[dataset] = status

    all_rbm_direct_runs_verified = set(datasets) == set(DATASET_ORDER) and all(
        rbm_status.get(dataset) == "verified" for dataset in DATASET_ORDER
    )
    all_rbm_gpu_devices_verified = set(datasets) == set(DATASET_ORDER) and all(
        source_artifacts.get(f"rbm_{dataset}_analytic_validation", {}).get("gpu_device_verified")
        is True
        for dataset in DATASET_ORDER
    )
    all_rbm_actual_wall_times_verified = set(datasets) == set(DATASET_ORDER) and all(
        source_artifacts.get(f"rbm_{dataset}_analytic_validation", {}).get(
            "actual_wall_time_verified"
        )
        is True
        for dataset in DATASET_ORDER
    )
    worker_counts_verified = all(
        audited[dataset].validation.get("worker_count_verified") is True for dataset in datasets
    )
    classical_analytic_energies_verified = all(
        audited[dataset].validation.get("analytic_energy_recomputed_all_rows") is True
        and audited[dataset].validation.get("energy_semantics_verified") is True
        for dataset in datasets
    )
    classical_software_provenance_verified = all(
        audited[dataset].validation.get("classical_software_provenance_verified") is True
        for dataset in datasets
    )
    included_methods_by_dataset = {
        dataset: sorted({str(row["method"]) for row in rank_rows if row["dataset"] == dataset})
        for dataset in datasets
    }
    common_rank_energy_semantics_verified = all(
        row.get("energy_definition") == ANALYTIC_ENERGY_DEFINITION
        and row.get("energy_validation_status") == "independently_recomputed_from_checkpoint"
        and _same_float(
            float(row["energy"]),
            float(row["energy_design"]),
            tolerance=0.0,
        )
        for row in rank_rows
    )
    common_method_coverage_verified = set(datasets) == set(DATASET_ORDER) and all(
        set(included_methods_by_dataset[dataset]) == COMMON_RANK_METHODS
        for dataset in DATASET_ORDER
    )
    production_ready = (
        production_configuration
        and all_rbm_direct_runs_verified
        and all_rbm_gpu_devices_verified
        and all_rbm_actual_wall_times_verified
        and worker_counts_verified
        and classical_analytic_energies_verified
        and classical_software_provenance_verified
        and common_rank_energy_semantics_verified
        and common_method_coverage_verified
    )
    if production_configuration:
        _require(
            all_rbm_direct_runs_verified,
            "production aggregation requires three completed RBM Gibbs runs",
        )
        _require(
            all_rbm_gpu_devices_verified,
            "production aggregation requires CUDA-backed RBM direct runs",
        )
        _require(
            all_rbm_actual_wall_times_verified,
            "production aggregation requires measured 10000-s RBM direct runs",
        )
        _require(worker_counts_verified, "production worker-count audit failed")
        _require(
            classical_analytic_energies_verified,
            "production classical analytic-energy audit failed",
        )
        _require(
            classical_software_provenance_verified,
            "production classical software-provenance audit failed",
        )
        _require(
            common_rank_energy_semantics_verified,
            "production common-rank energy semantics audit failed",
        )
        _require(
            common_method_coverage_verified,
            "production common-rank method coverage is incomplete",
        )
    if publish_figures:
        _require(
            production_ready,
            "public figures require three strict solver and RBM Gibbs runs",
        )

    for dataset in datasets:
        grouped: dict[str, list[float]] = {}
        source_lookup: dict[str, dict[str, Any]] = {}
        for row in rank_rows:
            if row["dataset"] != dataset:
                continue
            grouped.setdefault(str(row["method"]), []).append(float(row["energy"]))
            source_lookup[str(row["method"])] = row
        for method, energies in grouped.items():
            if method in CLASSICAL_METHODS:
                metrics = audited[dataset].pooled_metrics[method]
            else:
                metrics = _rank_metrics(energies, min(1000, len(energies)))
            source = source_lookup[method]
            rank_summary_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    **metrics,
                    "energy_definition": source["energy_definition"],
                    "energy_validation_status": source["energy_validation_status"],
                    "source_status": source["source_status"],
                    "source_path": source["source_path"],
                    "source_sha256": source["source_sha256"],
                }
            )

    rank_rows.sort(
        key=lambda row: (
            DATASET_ORDER.index(row["dataset"]),
            row["method"],
            row["rank"],
        )
    )
    rank_summary_rows.sort(key=lambda row: (DATASET_ORDER.index(row["dataset"]), row["method"]))
    seedwise_rows.sort(
        key=lambda row: (
            DATASET_ORDER.index(row["dataset"]),
            row["method"],
            row["seed_base"],
        )
    )
    seed_summary_rows.sort(key=lambda row: (DATASET_ORDER.index(row["dataset"]), row["method"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "rank_curves_csv": output_dir / "rank_curves.csv",
        "rank_summary_csv": output_dir / "rank_summary.csv",
        "seedwise_minimum_csv": output_dir / "seedwise_minimum.csv",
        "seedwise_minimum_summary_csv": output_dir / "seedwise_minimum_summary.csv",
        "paired_wilcoxon_csv": output_dir / "paired_wilcoxon.csv",
        "paired_wilcoxon_json": output_dir / "paired_wilcoxon.json",
        "audit_json": output_dir / "audit.json",
        "source_data_json": output_dir / "source_data.json",
    }
    _write_csv(
        paths["rank_curves_csv"],
        (
            "dataset",
            "method",
            "method_label",
            "rank",
            "energy",
            "energy_design",
            "legacy_joint_energy",
            "energy_definition",
            "energy_validation_status",
            "source_status",
            "source_path",
            "source_sha256",
            "source_locator",
        ),
        rank_rows,
    )
    _write_csv(
        paths["rank_summary_csv"],
        (
            "dataset",
            "method",
            "method_label",
            "e_at_1",
            "e_at_10",
            "e_at_200",
            "mean_top_200",
            "n_unique",
            "summary_top_k",
            "energy_definition",
            "energy_validation_status",
            "source_status",
            "source_path",
            "source_sha256",
        ),
        rank_summary_rows,
    )
    _write_csv(
        paths["seedwise_minimum_csv"],
        (
            "dataset",
            "method",
            "seed_base",
            "sampler_seed",
            "min_energy",
            "elapsed_sec",
            "status",
        ),
        seedwise_rows,
    )
    _write_csv(
        paths["seedwise_minimum_summary_csv"],
        (
            "dataset",
            "method",
            "n_seeds",
            "mean",
            "sd_sample",
            "median",
            "q25",
            "q75",
            "iqr",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
            "bootstrap_replicates",
            "bootstrap_seed",
        ),
        seed_summary_rows,
    )
    _write_csv(
        paths["paired_wilcoxon_csv"],
        tuple(paired_rows[0]),
        paired_rows,
    )
    _write_json(paths["paired_wilcoxon_json"], paired_payload)
    _write_json(
        paths["audit_json"],
        {
            "validation": audit_payload,
            "rbm_direct_status": rbm_status,
            "production_ready": production_ready,
            "all_rbm_direct_runs_verified": all_rbm_direct_runs_verified,
            "all_rbm_gpu_devices_verified": all_rbm_gpu_devices_verified,
            "all_rbm_actual_wall_times_verified": all_rbm_actual_wall_times_verified,
            "worker_counts_verified": worker_counts_verified,
            "classical_analytic_energies_verified": classical_analytic_energies_verified,
            "classical_software_provenance_verified": classical_software_provenance_verified,
            "common_rank_energy_semantics_verified": common_rank_energy_semantics_verified,
            "common_method_coverage_verified": common_method_coverage_verified,
            "included_methods_by_dataset": included_methods_by_dataset,
        },
    )
    _write_json(
        paths["source_data_json"],
        {
            "rank_curves": rank_rows,
            "rank_summary": rank_summary_rows,
            "seedwise_minimum": seedwise_rows,
            "seedwise_minimum_summary": seed_summary_rows,
            "paired_wilcoxon": paired_payload,
        },
    )

    figure_paths: dict[str, Path] = {}
    for dataset in datasets:
        stem = f"fig_rank_curve_{dataset.lower()}_solver_compare"
        preview_png = output_dir / "figures" / f"{stem}.png"
        preview_pdf = output_dir / "figures" / f"{stem}.pdf"
        _plot_rank_curve(
            dataset=dataset,
            rank_rows=rank_rows,
            png_path=preview_png,
            pdf_path=preview_pdf,
            plot_top_n=min(200, expectations[dataset].top_k),
        )
        figure_paths[f"preview_{dataset}_png"] = preview_png
        figure_paths[f"preview_{dataset}_pdf"] = preview_pdf

    public_figure_transaction_verified = False
    if publish_figures:
        publications: dict[str, tuple[Path, Path]] = {}
        for dataset in DATASET_ORDER:
            stem = f"fig_rank_curve_{dataset.lower()}_solver_compare"
            for suffix in ("png", "pdf"):
                publications[f"{dataset}_{suffix}"] = (
                    figure_paths[f"preview_{dataset}_{suffix}"],
                    public_figure_dir / f"{stem}.{suffix}",
                )
        published = _publish_figures_transactionally(publications)
        for key, path in published.items():
            dataset, suffix = key.rsplit("_", 1)
            figure_paths[f"public_{dataset}_{suffix}"] = path
        public_figure_transaction_verified = True

    output_artifacts = {
        name: artifact_record(path) for name, path in {**paths, **figure_paths}.items()
    }
    validation = {
        "status": "passed",
        "datasets": datasets,
        "all_run_audits_passed": True,
        "production_ready": production_ready,
        "all_rbm_direct_runs_verified": all_rbm_direct_runs_verified,
        "all_rbm_gpu_devices_verified": all_rbm_gpu_devices_verified,
        "all_rbm_actual_wall_times_verified": all_rbm_actual_wall_times_verified,
        "worker_counts_verified": worker_counts_verified,
        "worker_counts_by_dataset": {
            dataset: audited[dataset].validation.get("expected_num_workers") for dataset in datasets
        },
        "classical_analytic_energies_verified": classical_analytic_energies_verified,
        "classical_software_provenance_verified": classical_software_provenance_verified,
        "classical_analytic_energy_rows_by_dataset": {
            dataset: audited[dataset].validation.get("analytic_energy_recomputed_rows")
            for dataset in datasets
        },
        "common_rank_energy_semantics_verified": common_rank_energy_semantics_verified,
        "common_method_coverage_verified": common_method_coverage_verified,
        "included_methods_by_dataset": included_methods_by_dataset,
        "public_figures_untouched": not publish_figures,
        "public_figure_transaction_verified": public_figure_transaction_verified,
        "pooled_duplicate_removal_verified": True,
        "seed_pairing_verified": True,
        "source_hashes_verified": True,
    }
    manifest = {
        "schema_version": 1,
        "command": "scripts/aggregate_solver_280.py",
        "deterministic_build_date": "2026-07-14",
        "validation": validation,
        "publication": {
            "mode": "published" if publish_figures else "dry_run",
            "public_figure_dir": str(public_figure_dir),
            "energy_axis": "Design energy E_design",
            "transactional_publication": True,
            "transaction_status": ("committed" if publish_figures else "not_requested"),
        },
        "rbm_direct_status": rbm_status,
        "source_artifacts": source_artifacts,
        "output_artifacts": output_artifacts,
        "limitations": [
            "SQBM+, Fujitsu, and Fixstars candidate sequences are hash-pinned and independently reranked by analytic E_design; legacy merged energy columns are retained only as provenance.",
            "Fujitsu and Fixstars analytic curves are exact within candidates retained after the original joint-objective ranking, but cannot recover solver returns discarded before the retained CSV was written.",
            "RBM direct annealing (block-Gibbs) at 10x beta_final is required for all three datasets and is accepted only from CUDA-resolved runs when both Gibbs conditionals use the temperature schedule and completed Top200 artifacts pass hash and analytic-energy validation.",
        ],
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def preflight_production(
    production_root: Path,
    *,
    rbm_root: Path | None = None,
) -> dict[str, Any]:
    """Inventory solver and direct-RBM completion artifacts without reading them."""
    dataset_reports: list[dict[str, Any]] = []
    ready: list[str] = []
    missing: list[str] = []
    for dataset in DATASET_ORDER:
        run_dir = production_root / f"{dataset}_run"
        solver_required = [
            run_dir / "run_metadata.json",
            run_dir / "seedwise_min_energy.csv",
            run_dir / "seedwise_sampler_metadata.csv",
            run_dir / dataset / "dataset_summary.json",
            run_dir / dataset / "seedwise_ranked_sequences.csv",
            run_dir / dataset / "seedwise_sampler_metadata.csv",
            run_dir / dataset / "rank_energy_stats.csv",
        ]
        solver_missing = [str(path) for path in solver_required if not path.is_file()]
        rbm_run_dir = rbm_root / dataset / "sa_10x" if rbm_root is not None else None
        rbm_required = (
            [
                rbm_run_dir / "run_manifest.json",
                rbm_run_dir / "benchmark_result.json",
                rbm_run_dir / "top200.json",
            ]
            if rbm_run_dir is not None
            else []
        )
        rbm_missing = (
            [str(path) for path in rbm_required if not path.is_file()]
            if rbm_root is not None
            else [f"RBM root not supplied for {dataset}"]
        )
        missing_files = solver_missing + rbm_missing
        solver_ready = not solver_missing
        rbm_ready = not rbm_missing
        is_ready = solver_ready and rbm_ready
        if is_ready:
            ready.append(dataset)
        else:
            missing.append(dataset)
        dataset_reports.append(
            {
                "dataset": dataset,
                "run_dir": str(run_dir.resolve()),
                "rbm_run_dir": (str(rbm_run_dir.resolve()) if rbm_run_dir is not None else None),
                "completion_artifacts_present": is_ready,
                "solver_completion_artifacts_present": solver_ready,
                "rbm_direct_completion_artifacts_present": rbm_ready,
                "missing_files": missing_files,
                "public_figures_untouched": True,
            }
        )
    return {
        "schema_version": 1,
        "status": "ready" if not missing else "incomplete",
        "production_root": str(production_root.resolve()),
        "rbm_root": str(rbm_root.resolve()) if rbm_root is not None else None,
        "ready_datasets": ready,
        "missing_datasets": missing,
        "datasets": dataset_reports,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-root", type=Path, default=DEFAULT_PRODUCTION_ROOT)
    parser.add_argument("--legacy-curve-dir", type=Path, default=DEFAULT_LEGACY_CURVES)
    parser.add_argument("--rbm-root", type=Path, default=DEFAULT_RBM_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--public-figure-dir",
        type=Path,
        default=DEFAULT_PUBLIC_FIGURE_DIR,
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Inventory completion files without rendering or publishing figures.",
    )
    parser.add_argument(
        "--publish-figures",
        action="store_true",
        help="After strict three-target validation, replace Appendix PNG/PDF files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.preflight:
        report = preflight_production(args.production_root, rbm_root=args.rbm_root)
        output_path = args.output_dir / "preflight.json"
        _write_json(output_path, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    report = preflight_production(args.production_root, rbm_root=args.rbm_root)
    if report["status"] != "ready":
        output_path = args.output_dir / "preflight.json"
        _write_json(output_path, report)
        raise AuditError(
            "production artifacts are incomplete; run --preflight for the machine-readable inventory"
        )
    manifest = build_bundle(
        run_dirs={dataset: args.production_root / f"{dataset}_run" for dataset in DATASET_ORDER},
        expectations={dataset: production_expectation(dataset) for dataset in DATASET_ORDER},
        legacy_curve_dir=args.legacy_curve_dir,
        rbm_root=args.rbm_root,
        output_dir=args.output_dir,
        public_figure_dir=args.public_figure_dir,
        publish_figures=args.publish_figures,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(manifest["validation"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
