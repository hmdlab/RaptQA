#!/usr/bin/env python3
"""Build Figure 3 model-comparison source data and rendered outputs.

Each row retains its provenance class. Unavailable RAPT3/RAPT4 reconstruction
standard deviations remain null and are omitted from the corresponding error
bars.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Embed text as TrueType (Type 42) rather than Type 3 in vector outputs, per
# Nature Portfolio figure requirements.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


REPOSITORY_ROOT = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
ROOT = Path(os.environ.get("RAPTQA_MANUSCRIPT_ROOT", REPOSITORY_ROOT)).resolve()
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "analysis_completion_20260714" / "model_comparison"
DEFAULT_FIGURE_PDF = ROOT / "figs" / "fig_model_comparison_summary.pdf"
DEFAULT_FIGURE_PNG = ROOT / "figs" / "fig_model_comparison_summary.png"
LEGACY_CONFIG = Path("inputs/model_comparison_legacy_values.json")
DATASET_ORDER = ("RAPT3", "RAPT4", "RAPT1")
DATASET_LABELS = {
    "RAPT3": "Integrin $\\alpha_V\\beta_3$\n(40 nt)",
    "RAPT4": "hFGF9\n(35 nt)",
    "RAPT1": "TG2\n(30 nt)",
}
TARGET_NAMES = {
    "RAPT3": "Integrin alphaVbeta3",
    "RAPT4": "hFGF9",
    "RAPT1": "TG2",
}
MODEL_ORDER = ("single_beta_rbm", "multi_beta_rbm", "potts_dca_pcd")
MODEL_LABELS = {
    "single_beta_rbm": "single-$\\beta$ RBM",
    "multi_beta_rbm": "multi-$\\beta$ RBM",
    "potts_dca_pcd": "Potts DCA (PCD)",
}
MODEL_COLORS = {
    "single_beta_rbm": "#95a5a6",
    "multi_beta_rbm": "#3498db",
    "potts_dca_pcd": "#e67e22",
}
CSV_FIELDS = (
    "dataset",
    "target",
    "metric",
    "model",
    "mean",
    "sd",
    "n_seeds",
    "n_sequences_per_seed",
    "source_status",
    "source_path",
    "source_sha256",
    "source_locator",
    "uncertainty_status",
    "value_precision",
    "plot",
)
ALLOWED_STATUSES = {
    "verified_primary_artifact",
    "legacy_manuscript",
    "recovered_git",
    "legacy_git_exact_primary_incomplete",
    "legacy_figure_rounded_primary_missing",
}
FIXED_PDF_DATE = datetime(2026, 7, 14, tzinfo=UTC)
CANONICAL_SEEDS = (123, 456, 789, 1337, 4242, 9001, 10007, 16180339, 27182818, 31415926)
PAIRED_BOOTSTRAP_SEED = 20260714
PAIRED_BOOTSTRAP_REPLICATES = 100_000


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict[str, Any]:
    """Describe a materialized artifact."""
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _source_row(
    *,
    dataset: str,
    target: str,
    metric: str,
    model: str,
    mean: float,
    sd: float,
    n_seeds: int,
    n_sequences_per_seed: int,
    source_path: Path,
    source_locator: str,
    plot: bool,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "target": target,
        "metric": metric,
        "model": model,
        "mean": mean,
        "sd": sd,
        "n_seeds": n_seeds,
        "n_sequences_per_seed": n_sequences_per_seed,
        "source_status": "verified_primary_artifact",
        "source_path": _relative(source_path, ROOT),
        "source_sha256": sha256_file(source_path),
        "source_locator": source_locator,
        "uncertainty_status": "sample_sd_across_training_seeds",
        "value_precision": "full_precision",
        "plot": plot,
    }


def _load_dca_rows(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sources: dict[str, Any] = {}
    for dataset in DATASET_ORDER:
        path = (
            root / "outputs" / "analysis_completion_20260714" / "dca" / dataset / "aggregate.json"
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["n_seeds"] != 10:
            raise ValueError(f"{dataset} DCA aggregate does not contain 10 seeds")
        sources[f"dca_{dataset}"] = artifact_record(path)
        target = TARGET_NAMES[dataset]
        nll = payload["metrics"]["nll_per_nt"]
        reconstruction = payload["metrics"]["recon_hamming_per_nt"]
        rows.append(
            _source_row(
                dataset=dataset,
                target=target,
                metric="nll_nats_per_nt",
                model="potts_dca_pcd",
                mean=nll["mean"],
                sd=nll["sd_sample"],
                n_seeds=payload["n_seeds"],
                n_sequences_per_seed=payload["n_sequences_per_seed"],
                source_path=path,
                source_locator="metrics.nll_per_nt",
                plot=True,
            )
        )
        rows.append(
            _source_row(
                dataset=dataset,
                target=target,
                metric="reconstruction_hamming_per_nt",
                model="potts_dca_pcd",
                mean=reconstruction["mean"],
                sd=reconstruction["sd_sample"],
                n_seeds=payload["n_seeds"],
                n_sequences_per_seed=payload["reconstruction_n_sequences_per_seed"],
                source_path=path,
                source_locator="metrics.recon_hamming_per_nt",
                plot=False,
            )
        )
    return rows, sources


def _load_tg2_rbm_rows(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = (
        root
        / "outputs"
        / "analysis_completion_20260714"
        / "rbm"
        / "RAPT1"
        / "aggregate"
        / "aggregate_summary.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["validation"]["status"] != "passed":
        raise ValueError("TG2 RBM aggregate validation did not pass")
    aggregate_rows = payload["aggregate_rows"]
    reconstruction = next(
        row
        for row in aggregate_rows
        if row["scope"] == "top_n" and row["metric"] == "reconstruction_hamming_per_nt"
    )
    nll = next(
        row
        for row in aggregate_rows
        if row["scope"] == "threshold"
        and row["scope_value"] == "5"
        and row["metric"] == "nll_nats_per_nt"
    )
    rows: list[dict[str, Any]] = []
    for metric, aggregate, locator in (
        (
            "reconstruction_hamming_per_nt",
            reconstruction,
            "aggregate_rows[top_n=200,reconstruction_hamming_per_nt]",
        ),
        (
            "nll_nats_per_nt",
            nll,
            "aggregate_rows[threshold=5,nll_nats_per_nt]",
        ),
    ):
        for prefix, model in (
            ("single", "single_beta_rbm"),
            ("multi", "multi_beta_rbm"),
        ):
            rows.append(
                _source_row(
                    dataset="RAPT1",
                    target="TG2",
                    metric=metric,
                    model=model,
                    mean=aggregate[f"{prefix}_mean"],
                    sd=aggregate[f"{prefix}_sd"],
                    n_seeds=aggregate["n_seeds"],
                    n_sequences_per_seed=aggregate["n_sequences_per_seed"],
                    source_path=path,
                    source_locator=locator,
                    plot=True,
                )
            )
    return rows, {"rbm_RAPT1": artifact_record(path)}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = ((start + 1) + end) / 2.0
        for index in order[start:end]:
            ranks[index] = average
        start = end
    return ranks


def exact_wilcoxon(differences: list[float]) -> dict[str, Any]:
    """Compute a paired, two-sided exact Wilcoxon test by sign enumeration."""
    nonzero = [value for value in differences if value != 0.0]
    ranks = _average_ranks([abs(value) for value in nonzero])
    positive = sum(rank for rank, value in zip(ranks, nonzero, strict=True) if value > 0)
    negative = sum(rank for rank, value in zip(ranks, nonzero, strict=True) if value < 0)
    observed = min(positive, negative)
    total = sum(ranks)
    extreme = 0
    assignments = 2 ** len(ranks)
    for signs in itertools.product((False, True), repeat=len(ranks)):
        trial_positive = sum(
            rank for rank, is_positive in zip(ranks, signs, strict=True) if is_positive
        )
        trial = min(trial_positive, total - trial_positive)
        if trial <= observed + 1e-12:
            extreme += 1
    return {
        "method": "exact_sign_enumeration",
        "alternative": "two-sided",
        "zero_method": "wilcox_discard",
        "tie_ranking": "average",
        "n_nonzero": len(nonzero),
        "n_zero": len(differences) - len(nonzero),
        "positive_rank_sum": positive,
        "negative_rank_sum": negative,
        "w_two_sided": observed,
        "p_two_sided": extreme / assignments,
        "enumerated_sign_assignments": assignments,
        "rank_biserial_signed": (positive - negative) / total if total else 0.0,
    }


def paired_bootstrap_ci(
    differences: list[float],
    *,
    seed: int = PAIRED_BOOTSTRAP_SEED,
    replicates: int = PAIRED_BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Return a deterministic percentile CI from paired seed resampling."""
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    bootstrap_means = values[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "method": "paired_seed_resampling_percentile",
        "confidence_level": 0.95,
        "seed": seed,
        "replicates": replicates,
        "low": float(low),
        "high": float(high),
    }


def build_tg2_paired_nll(
    root: Path = ROOT,
    *,
    bootstrap_replicates: int = PAIRED_BOOTSTRAP_REPLICATES,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Pair standard-AIS TG2 DCA and multi-RBM NLL by training seed."""
    dca_path = (
        root / "outputs" / "analysis_completion_20260714" / "dca" / "RAPT1" / "seed_summary.csv"
    )
    rbm_path = (
        root
        / "outputs"
        / "analysis_completion_20260714"
        / "rbm"
        / "RAPT1"
        / "aggregate"
        / "threshold_seedwise.csv"
    )
    dca_by_seed = {int(row["training_seed"]): row for row in _read_csv(dca_path)}
    rbm_by_seed = {
        int(row["training_seed"]): row
        for row in _read_csv(rbm_path)
        if row["scope"] == "threshold"
        and row["scope_value"] == "5"
        and row["metric"] == "nll_nats_per_nt"
    }
    expected = set(CANONICAL_SEEDS)
    if set(dca_by_seed) != expected or set(rbm_by_seed) != expected:
        raise ValueError("TG2 paired NLL inputs do not share the canonical seed set")

    rows: list[dict[str, Any]] = []
    for seed in CANONICAL_SEEDS:
        dca = dca_by_seed[seed]
        rbm = rbm_by_seed[seed]
        if int(dca["nll_n_sequences"]) != 58 or int(rbm["n_sequences"]) != 58:
            raise ValueError(f"TG2 seed {seed} does not use the canonical RC>=5 n=58 set")
        dca_value = float(dca["nll_per_nt_mean"])
        rbm_value = float(rbm["multi_mean"])
        rows.append(
            {
                "dataset": "RAPT1",
                "target": "TG2",
                "training_seed": seed,
                "n_sequences": 58,
                "dca_nll_per_nt": dca_value,
                "multi_rbm_nll_per_nt": rbm_value,
                "difference_dca_minus_multi_rbm": dca_value - rbm_value,
                "dca_eval_result_sha256": dca["eval_result_sha256"],
            }
        )
    differences = [row["difference_dca_minus_multi_rbm"] for row in rows]
    dca_values = [row["dca_nll_per_nt"] for row in rows]
    rbm_values = [row["multi_rbm_nll_per_nt"] for row in rows]
    summary = {
        "schema_version": 1,
        "dataset": "RAPT1",
        "target": "TG2",
        "metric": "nll_nats_per_nt",
        "selection": "final-round fixed-test sequences with read count >=5 (n=58)",
        "ais_source": "standard",
        "high_precision_ais_role": "excluded_from_primary_pairing; sensitivity analysis only",
        "difference_direction": "dca_minus_multi_rbm",
        "canonical_training_seeds": list(CANONICAL_SEEDS),
        "n_paired_training_seeds": len(rows),
        "dca_mean": statistics.fmean(dca_values),
        "multi_rbm_mean": statistics.fmean(rbm_values),
        "mean_difference": statistics.fmean(differences),
        "sd_difference_sample": statistics.stdev(differences),
        "median_difference": statistics.median(differences),
        "dca_higher_seed_fraction": sum(value > 0 for value in differences) / len(differences),
        "wilcoxon": exact_wilcoxon(differences),
        "paired_bootstrap_ci95": paired_bootstrap_ci(differences, replicates=bootstrap_replicates),
    }
    sources = {
        "tg2_paired_dca_standard_ais": artifact_record(dca_path),
        "tg2_paired_multi_rbm_standard_ais": artifact_record(rbm_path),
    }
    return rows, summary, sources


def _sort_key(row: dict[str, Any]) -> tuple[int, int, int]:
    metric_order = {
        "reconstruction_hamming_per_nt": 0,
        "nll_nats_per_nt": 1,
    }
    return (
        DATASET_ORDER.index(row["dataset"]),
        metric_order[row["metric"]],
        MODEL_ORDER.index(row["model"]),
    )


def validate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate completeness and the missing-uncertainty policy."""
    keys = [(row["dataset"], row["metric"], row["model"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate model-comparison source-data rows")
    if len(rows) != 18:
        raise ValueError(f"expected 18 model-comparison rows, found {len(rows)}")
    for row in rows:
        if row["source_status"] not in ALLOWED_STATUSES:
            raise ValueError(f"unknown source status: {row['source_status']}")
        if not math.isfinite(float(row["mean"])):
            raise ValueError("all plotted/source means must be finite")
        if row["sd"] is not None and (not math.isfinite(float(row["sd"])) or float(row["sd"]) < 0):
            raise ValueError("SD must be null or a finite non-negative number")
    unsupported = [
        row
        for row in rows
        if row["dataset"] in {"RAPT3", "RAPT4"}
        and row["metric"] == "reconstruction_hamming_per_nt"
        and row["model"] in {"single_beta_rbm", "multi_beta_rbm"}
    ]
    if len(unsupported) != 4 or any(row["sd"] is not None for row in unsupported):
        raise ValueError("RAPT3/RAPT4 RBM reconstruction SDs must remain null")
    return {
        "status": "passed",
        "n_source_rows": len(rows),
        "all_source_statuses_explicit": True,
        "unsupported_reconstruction_error_bars_omitted": True,
        "dca_rows_verified_from_completed_artifacts": True,
        "tg2_rbm_rows_verified_from_completed_artifact": True,
        "publication_readiness": "conditional_mixed_provenance",
    }


def load_source_rows(root: Path = ROOT) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load model-comparison rows with their provenance status."""
    config_path = root / LEGACY_CONFIG
    legacy = json.loads(config_path.read_text(encoding="utf-8"))
    rows = [dict(row) for row in legacy["rows"]]
    config_hash = sha256_file(config_path)
    for row in rows:
        row["source_sha256"] = config_hash

    dca_rows, dca_sources = _load_dca_rows(root)
    tg2_rows, tg2_sources = _load_tg2_rbm_rows(root)
    rows.extend(dca_rows)
    rows.extend(tg2_rows)
    rows.sort(key=_sort_key)
    validate_rows(rows)

    sources: dict[str, Any] = {
        "generator_script": artifact_record(
            root / "scripts" / "generate_model_comparison_figure.py"
        ),
        "legacy_registry": artifact_record(config_path),
        "legacy_figure_record": {
            **legacy["legacy_figure"],
            "verification": "historical hash recorded before regeneration",
        },
        **dca_sources,
        **tg2_sources,
    }
    return rows, sources


def _find_row(rows: list[dict[str, Any]], dataset: str, metric: str, model: str) -> dict[str, Any]:
    return next(
        row
        for row in rows
        if row["dataset"] == dataset and row["metric"] == metric and row["model"] == model
    )


def _draw_bar(
    ax: Any,
    *,
    x: float,
    width: float,
    row: dict[str, Any],
    label: str | None,
    precision: int,
    show_error: bool,
) -> None:
    yerr = None if not show_error or row["sd"] is None else float(row["sd"])
    ax.bar(
        x,
        row["mean"],
        width,
        yerr=yerr,
        color=MODEL_COLORS[row["model"]],
        edgecolor="black",
        linewidth=0.5,
        capsize=2 if yerr is not None else 0,
        error_kw={"linewidth": 0.8},
        label=label,
    )
    ax.text(
        x,
        float(row["mean"]) * 0.5,
        f"{float(row['mean']):.{precision}f}",
        ha="center",
        va="center",
        fontsize=5.6,
        color="white",
        fontweight="bold",
    )


def plot_figure(rows: list[dict[str, Any]], pdf_path: Path, png_path: Path) -> None:
    """Render the two-panel comparison figure from validated source rows."""
    validate_rows(rows)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.35))
    x_values = np.arange(len(DATASET_ORDER))

    ax = axes[0]
    width = 0.34
    for index, dataset in enumerate(DATASET_ORDER):
        for offset, model in (
            (-width / 2, "single_beta_rbm"),
            (width / 2, "multi_beta_rbm"),
        ):
            row = _find_row(rows, dataset, "reconstruction_hamming_per_nt", model)
            _draw_bar(
                ax,
                x=index + offset,
                width=width,
                row=row,
                label=MODEL_LABELS[model] if index == 0 else None,
                precision=2,
                show_error=False,
            )
    ax.set_xticks(x_values)
    ax.set_xticklabels([DATASET_LABELS[item] for item in DATASET_ORDER], fontsize=8)
    ax.set_ylabel("Reconstruction error\n(Hamming / nt)", fontsize=9)
    ax.set_title("Reconstruction error", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right")
    ax.tick_params(axis="both", labelsize=8)
    ax.set_ylim(0, 0.72)

    ax = axes[1]
    width = 0.24
    for index, dataset in enumerate(DATASET_ORDER):
        for offset, model in zip((-width, 0.0, width), MODEL_ORDER, strict=True):
            row = _find_row(rows, dataset, "nll_nats_per_nt", model)
            _draw_bar(
                ax,
                x=index + offset,
                width=width,
                row=row,
                label=MODEL_LABELS[model] if index == 0 else None,
                precision=2,
                show_error=True,
            )
    ax.axhline(
        math.log(4),
        color="black",
        linewidth=0.8,
        linestyle="--",
        label="uniform (ln 4)",
    )
    ax.set_xticks(x_values)
    ax.set_xticklabels([DATASET_LABELS[item] for item in DATASET_ORDER], fontsize=8)
    ax.set_ylabel("AIS NLL / nt (nats)", fontsize=9)
    ax.set_title("AIS NLL / nt", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.6, loc="upper right", framealpha=0.92)
    ax.tick_params(axis="both", labelsize=8)
    ax.set_ylim(0, 1.48)

    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(
            -0.14,
            1.04,
            label,
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            va="top",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        dpi=300,
        metadata={
            "Creator": "scripts/generate_model_comparison_figure.py",
            "CreationDate": FIXED_PDF_DATE,
            "ModDate": FIXED_PDF_DATE,
        },
    )
    fig.savefig(
        png_path,
        bbox_inches="tight",
        dpi=180,
        metadata={"Software": "scripts/generate_model_comparison_figure.py"},
    )
    plt.close(fig)


def _json_payload(
    rows: list[dict[str, Any]],
    sources: dict[str, Any],
    paired_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "dataset_order": list(DATASET_ORDER),
        "metric_definitions": {
            "nll_nats_per_nt": "AIS-estimated negative log-likelihood in natural-log nats per nucleotide; final-round fixed-test sequences with read count >=5",
            "reconstruction_hamming_per_nt": "one Gibbs reconstruction step; one-hot L1 divided by 2D; final-round fixed-test Top-200 by read count",
        },
        "uncertainty_definition": "sample SD across 10 independent training seeds when supported; null when the seedwise primary source is unavailable",
        "sources": sources,
        "paired_comparisons": {"tg2_dca_vs_multi_rbm_nll": paired_summary},
        "rows": rows,
    }


def _write_source_data(
    rows: list[dict[str, Any]],
    sources: dict[str, Any],
    paired_summary: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "source_data.csv"
    json_path = output_dir / "source_data.json"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {field: "" if row.get(field) is None else row.get(field) for field in CSV_FIELDS}
            )
    json_path.write_text(
        json.dumps(_json_payload(rows, sources, paired_summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return csv_path, json_path


def _write_paired_data(
    rows: list[dict[str, Any]], summary: dict[str, Any], output_dir: Path
) -> tuple[Path, Path]:
    csv_path = output_dir / "tg2_paired_seedwise_nll.csv"
    json_path = output_dir / "tg2_paired_nll_summary.json"
    fields = (
        "dataset",
        "target",
        "training_seed",
        "n_sequences",
        "dca_nll_per_nt",
        "multi_rbm_nll_per_nt",
        "difference_dca_minus_multi_rbm",
        "dca_eval_result_sha256",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return csv_path, json_path


def build_bundle(
    *,
    root: Path = ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    figure_pdf: Path = DEFAULT_FIGURE_PDF,
    figure_png: Path = DEFAULT_FIGURE_PNG,
) -> dict[str, Any]:
    """Build source data, figures, and a hash manifest."""
    rows, sources = load_source_rows(root)
    validation = validate_rows(rows)
    paired_rows, paired_summary, paired_sources = build_tg2_paired_nll(root)
    sources.update(paired_sources)
    validation["tg2_seedwise_pairing_validated"] = True
    validation["rapt3_rapt4_pseudo_pairing_prohibited"] = True
    source_csv, source_json = _write_source_data(rows, sources, paired_summary, output_dir)
    paired_csv, paired_json = _write_paired_data(paired_rows, paired_summary, output_dir)
    plot_figure(rows, figure_pdf, figure_png)
    outputs = {
        "source_data_csv": artifact_record(source_csv),
        "source_data_json": artifact_record(source_json),
        "figure_pdf": artifact_record(figure_pdf),
        "figure_png": artifact_record(figure_png),
        "tg2_paired_seedwise_nll_csv": artifact_record(paired_csv),
        "tg2_paired_nll_summary_json": artifact_record(paired_json),
    }
    manifest = {
        "schema_version": 1,
        "command": "scripts/generate_model_comparison_figure.py",
        "validation": validation,
        "source_artifacts": sources,
        "output_artifacts": outputs,
        "limitations": [
            "RAPT3/RAPT4 RBM reconstruction seedwise sources are incomplete; their displayed means are legacy and no error bars are drawn.",
            "RAPT3 and RAPT4 RBM NLL values retain explicit legacy/recovered status until complete primary seedwise bundles are materialized.",
            "The source data mix verified completed artifacts with explicitly classified legacy/recovered RBM values; provenance status is intentionally kept out of the public figure.",
            "Only TG2 has a paired DCA-versus-RBM seedwise comparison; RAPT3/RAPT4 pseudo-pairing is prohibited because their RBM seedwise primary artifacts are incomplete.",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-pdf", type=Path, default=DEFAULT_FIGURE_PDF)
    parser.add_argument("--figure-png", type=Path, default=DEFAULT_FIGURE_PNG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_bundle(
        root=args.root,
        output_dir=args.output_dir,
        figure_pdf=args.figure_pdf,
        figure_png=args.figure_png,
    )
    print(json.dumps(manifest["validation"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
