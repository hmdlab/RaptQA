#!/usr/bin/env python3
"""Regenerate representative per-sequence RBM comparison scatter plots.

The evaluation-only workflow uses the final-round fixed-test subset with read
count >= 5. All targets use the same representative training seed and AIS
settings.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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


REPOSITORY_ROOT = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
ROOT = Path(os.environ.get("RAPTQA_MANUSCRIPT_ROOT", REPOSITORY_ROOT)).resolve()
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "analysis_completion_20260714" / "rbm_per_sequence_scatter"
DEFAULT_FIGURE_DIR = ROOT / "figs"
TRAINING_SEED = 27182818
DATASET_ORDER = ("RAPT3", "RAPT4", "RAPT1")
TARGETS = {"RAPT3": "Integrin", "RAPT4": "hFGF9", "RAPT1": "TG2"}
FIGURE_SUFFIX = {"RAPT3": "", "RAPT4": "_RAPT4", "RAPT1": "_RAPT1"}
EXPECTED_N_RC5 = {"RAPT3": 69, "RAPT4": 79, "RAPT1": 58}
EXPECTED_SEQUENCE_LENGTH = {"RAPT3": 40, "RAPT4": 35, "RAPT1": 30}
EXPECTED_AIS = {
    "chains": 128,
    "intermediates": 1000,
    "gibbs_steps": 2,
    "alpha": 4.0,
    "seed": 1234,
}
FIXED_PDF_DATE = datetime(2026, 7, 14, tzinfo=UTC)
SINGLE_COLOR = "#0072B2"
MULTI_COLOR = "#E69F00"

SOURCE_FIELDS = (
    "dataset",
    "target",
    "training_seed",
    "dataset_index",
    "sequence_id",
    "sequence",
    "round",
    "read_count",
    "read_count_rank",
    "log10_read_count_plus_1",
    "read_count_ge_5",
    "sequence_length",
    "ais_chains",
    "ais_intermediates",
    "ais_gibbs_steps",
    "ais_alpha",
    "ais_seed",
    "single_reconstruction_hamming_per_nt",
    "multi_reconstruction_hamming_per_nt",
    "delta_reconstruction_multi_minus_single",
    "single_nll_nats_per_nt",
    "multi_nll_nats_per_nt",
    "delta_nll_multi_minus_single",
)

SUMMARY_FIELDS = (
    "dataset",
    "target",
    "training_seed",
    "metric",
    "n_sequences",
    "single_mean",
    "multi_mean",
    "mean_difference_multi_minus_single",
    "median_difference_multi_minus_single",
    "multi_lower_fraction",
    "n_equal",
    "ais_chains",
    "ais_intermediates",
    "ais_gibbs_steps",
    "ais_alpha",
    "ais_seed",
    "validation_status",
)

METRICS = {
    "reconstruction": {
        "single": "single_reconstruction_hamming_per_nt",
        "multi": "multi_reconstruction_hamming_per_nt",
        "delta": "delta_reconstruction_multi_minus_single",
        "ylabel": "Reconstruction error (Hamming / nt)",
        "direct_xlabel": "Single-$\\beta$ RBM",
        "direct_ylabel": "Multi-$\\beta$ RBM",
        "versus_stem": "fig_model_comp_recon_vs_rc",
        "direct_stem": "fig_model_comp_recon_direct",
    },
    "nll": {
        "single": "single_nll_nats_per_nt",
        "multi": "multi_nll_nats_per_nt",
        "delta": "delta_nll_multi_minus_single",
        "ylabel": "NLL (nats / nt)",
        "direct_xlabel": "Single-$\\beta$ RBM NLL (nats / nt)",
        "direct_ylabel": "Multi-$\\beta$ RBM NLL (nats / nt)",
        "versus_stem": "fig_model_comp_ais_vs_rc",
        "direct_stem": "fig_model_comp_ais_direct",
    },
}


def sha256_file(path: Path) -> str:
    """Return the streaming SHA-256 digest for *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict[str, Any]:
    """Return a self-contained record for a materialized artifact."""
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _source_paths(root: Path, dataset: str) -> tuple[Path, Path, Path]:
    source_dir = (
        root / "outputs" / "analysis_completion_20260714" / "rbm" / dataset / f"seed{TRAINING_SEED}"
    )
    return (
        source_dir / "per_sequence.csv",
        source_dir / "seed_summary.json",
        source_dir / "manifest.json",
    )


def _validate_source_manifest(
    *, per_sequence: Path, summary_path: Path, manifest_path: Path
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_per_sequence = manifest["outputs"]["per_sequence"]
    expected_summary = manifest["outputs"]["seed_summary"]
    if expected_per_sequence["sha256"] != sha256_file(per_sequence):
        raise ValueError(f"source hash mismatch: {per_sequence}")
    if expected_summary["sha256"] != sha256_file(summary_path):
        raise ValueError(f"source hash mismatch: {summary_path}")
    for model_key in ("multi_checkpoint", "single_checkpoint"):
        record = manifest["inputs"][model_key]
        checkpoint = Path(record["path"])
        if not checkpoint.is_file():
            raise ValueError(f"missing source checkpoint: {checkpoint}")
        if checkpoint.stat().st_size != record["size_bytes"]:
            raise ValueError(f"checkpoint size mismatch: {checkpoint}")
        if sha256_file(checkpoint) != record["sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {checkpoint}")
    return manifest


def _parse_rc5_rows(
    raw_rows: list[dict[str, str]], summary: dict[str, Any], dataset: str
) -> list[dict[str, Any]]:
    ais = summary["ais"]
    for key, expected in EXPECTED_AIS.items():
        if ais[key] != expected:
            raise ValueError(f"{dataset}: AIS {key}={ais[key]!r}; expected {expected!r}")
    if summary["training_seed"] != TRAINING_SEED:
        raise ValueError(f"{dataset}: unexpected training seed")
    if summary["sequence_length"] != EXPECTED_SEQUENCE_LENGTH[dataset]:
        raise ValueError(f"{dataset}: unexpected sequence length")
    if summary["target"] != TARGETS[dataset]:
        raise ValueError(f"{dataset}: unexpected target label")

    parsed: list[dict[str, Any]] = []
    for raw in raw_rows:
        include = raw["read_count_ge_5"] in {"1", "True", "true"}
        if not include:
            continue
        read_count = float(raw["read_count"])
        row: dict[str, Any] = {
            "dataset": raw["dataset"],
            "target": raw["target"],
            "training_seed": int(raw["training_seed"]),
            "dataset_index": int(raw["dataset_index"]),
            "sequence_id": int(raw["sequence_id"]),
            "sequence": raw["sequence"],
            "round": int(raw["round"]),
            "read_count": read_count,
            "read_count_rank": int(raw["read_count_rank"]),
            "log10_read_count_plus_1": math.log10(read_count + 1.0),
            "read_count_ge_5": True,
            "sequence_length": summary["sequence_length"],
            "ais_chains": ais["chains"],
            "ais_intermediates": ais["intermediates"],
            "ais_gibbs_steps": ais["gibbs_steps"],
            "ais_alpha": ais["alpha"],
            "ais_seed": ais["seed"],
        }
        for key in (
            "single_reconstruction_hamming_per_nt",
            "multi_reconstruction_hamming_per_nt",
            "delta_reconstruction_multi_minus_single",
            "single_nll_nats_per_nt",
            "multi_nll_nats_per_nt",
            "delta_nll_multi_minus_single",
        ):
            row[key] = float(raw[key])
            if not math.isfinite(row[key]):
                raise ValueError(f"{dataset}: non-finite {key}")
        parsed.append(row)

    parsed.sort(key=lambda row: (row["read_count_rank"], row["dataset_index"]))
    return parsed


def _metric_summary(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    config = METRICS[metric]
    single = [float(row[config["single"]]) for row in rows]
    multi = [float(row[config["multi"]]) for row in rows]
    differences = [observed - baseline for observed, baseline in zip(multi, single)]
    return {
        "n": len(rows),
        "single_mean": statistics.fmean(single),
        "multi_mean": statistics.fmean(multi),
        "mean_difference": statistics.fmean(differences),
        "median_difference": statistics.median(differences),
        "multi_lower_fraction": sum(value < 0 for value in differences) / len(rows),
        "n_equal": sum(value == 0 for value in differences),
    }


def _validate_dataset(
    dataset: str,
    rows: list[dict[str, Any]],
    rebuilt: dict[str, Any],
    canonical: dict[str, Any],
) -> None:
    expected_n = EXPECTED_N_RC5[dataset]
    problems: list[str] = []
    if len(rows) != expected_n:
        problems.append(f"n={len(rows)}, expected {expected_n}")
    if canonical["thresholds"]["5"]["n"] != expected_n:
        problems.append("canonical RC>=5 cohort size mismatch")
    if len({row["sequence"] for row in rows}) != len(rows):
        problems.append("duplicate sequence in RC>=5 table")
    if any(row["dataset"] != dataset for row in rows):
        problems.append("dataset label mismatch")
    if any(row["target"] != TARGETS[dataset] for row in rows):
        problems.append("target label mismatch")
    if any(row["training_seed"] != TRAINING_SEED for row in rows):
        problems.append("training seed mismatch")

    for row in rows:
        expected_recon_delta = (
            row["multi_reconstruction_hamming_per_nt"] - row["single_reconstruction_hamming_per_nt"]
        )
        expected_nll_delta = row["multi_nll_nats_per_nt"] - row["single_nll_nats_per_nt"]
        if not math.isclose(
            row["delta_reconstruction_multi_minus_single"],
            expected_recon_delta,
            rel_tol=0.0,
            abs_tol=1e-14,
        ):
            problems.append("reconstruction delta mismatch")
            break
        if not math.isclose(
            row["delta_nll_multi_minus_single"],
            expected_nll_delta,
            rel_tol=0.0,
            abs_tol=1e-14,
        ):
            problems.append("NLL delta mismatch")
            break

    for metric in ("reconstruction", "nll"):
        canonical_metric = canonical["thresholds"]["5"][metric]
        observed = rebuilt[metric]
        for field in (
            "single_mean",
            "multi_mean",
            "mean_difference",
            "multi_lower_fraction",
        ):
            if not math.isclose(
                observed[field],
                canonical_metric[field],
                rel_tol=0.0,
                abs_tol=1e-14,
            ):
                problems.append(f"{metric} {field} does not reproduce seed summary")
    if problems:
        raise ValueError(f"{dataset}: " + "; ".join(problems))


def build_source_data(
    root: Path = ROOT,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    """Load, validate, and filter the three canonical evaluation artifacts."""
    tables: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, Any]] = {}

    for dataset in DATASET_ORDER:
        per_sequence, summary_path, manifest_path = _source_paths(root, dataset)
        evaluation_manifest = _validate_source_manifest(
            per_sequence=per_sequence,
            summary_path=summary_path,
            manifest_path=manifest_path,
        )
        canonical = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = _parse_rc5_rows(_read_csv(per_sequence), canonical, dataset)
        rebuilt: dict[str, Any] = {
            "dataset": dataset,
            "target": TARGETS[dataset],
            "training_seed": TRAINING_SEED,
            "sequence_length": EXPECTED_SEQUENCE_LENGTH[dataset],
            "n_sequences": len(rows),
            "ais_chains": canonical["ais"]["chains"],
            "ais_intermediates": canonical["ais"]["intermediates"],
            "ais_gibbs_steps": canonical["ais"]["gibbs_steps"],
            "ais_alpha": canonical["ais"]["alpha"],
            "ais_seed": canonical["ais"]["seed"],
            "reconstruction": _metric_summary(rows, "reconstruction"),
            "nll": _metric_summary(rows, "nll"),
            "validation_status": "passed",
        }
        _validate_dataset(dataset, rows, rebuilt, canonical)
        tables[dataset] = rows
        summaries[dataset] = rebuilt
        sources[dataset] = {
            "per_sequence": artifact_record(per_sequence),
            "seed_summary": artifact_record(summary_path),
            "source_manifest": artifact_record(manifest_path),
            "multi_checkpoint": evaluation_manifest["inputs"]["multi_checkpoint"],
            "single_checkpoint": evaluation_manifest["inputs"]["single_checkpoint"],
            "fixed_split": evaluation_manifest["inputs"]["split"],
        }
    return tables, summaries, sources


def _style() -> dict[str, Any]:
    return {
        # Arimo is a metrically compatible substitute for Arial.
        "font.family": "Arimo",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }


def _save_figure(fig: plt.Figure, stem: Path) -> tuple[Path, Path]:
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={
            "Title": stem.name,
            "Author": "RaptQA analysis",
            "Creator": "generate_per_sequence_model_scatter.py",
            "CreationDate": FIXED_PDF_DATE,
            "ModDate": FIXED_PDF_DATE,
        },
    )
    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"Software": "generate_per_sequence_model_scatter.py"},
    )
    plt.close(fig)
    return pdf_path, png_path


def _plot_vs_read_count(rows: list[dict[str, Any]], metric: str, stem: Path) -> tuple[Path, Path]:
    config = METRICS[metric]
    x = np.asarray([row["log10_read_count_plus_1"] for row in rows], dtype=float)
    single = np.asarray([row[config["single"]] for row in rows], dtype=float)
    multi = np.asarray([row[config["multi"]] for row in rows], dtype=float)
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(4.25, 3.15))
        ax.scatter(
            x,
            single,
            s=23,
            facecolor=SINGLE_COLOR,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.72,
            label="Single-$\\beta$ RBM",
            zorder=2,
        )
        ax.scatter(
            x,
            multi,
            s=23,
            facecolor=MULTI_COLOR,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.72,
            label="Multi-$\\beta$ RBM",
            zorder=3,
        )
        ax.set_xlabel(r"$\log_{10}(\mathrm{read\ count}+1)$")
        ax.set_ylabel(config["ylabel"])
        ax.legend(frameon=False, loc="best", handletextpad=0.25)
        ax.margins(x=0.04, y=0.08)
        if metric == "reconstruction":
            ax.set_ylim(bottom=0.0)
        ax.tick_params(direction="out", length=3)
        fig.tight_layout(pad=0.3)
        return _save_figure(fig, stem)


def _plot_direct(rows: list[dict[str, Any]], metric: str, stem: Path) -> tuple[Path, Path]:
    config = METRICS[metric]
    single = np.asarray([row[config["single"]] for row in rows], dtype=float)
    multi = np.asarray([row[config["multi"]] for row in rows], dtype=float)
    log_count = np.asarray([row["log10_read_count_plus_1"] for row in rows], dtype=float)
    lower = float(min(single.min(), multi.min()))
    upper = float(max(single.max(), multi.max()))
    span = max(upper - lower, 1e-6)
    lower -= 0.05 * span
    upper += 0.05 * span
    if metric == "reconstruction":
        lower = max(0.0, lower)

    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(3.75, 3.25))
        scatter = ax.scatter(
            single,
            multi,
            c=log_count,
            cmap="viridis",
            s=25,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.82,
            zorder=3,
        )
        ax.plot(
            [lower, upper],
            [lower, upper],
            color="#4D4D4D",
            linewidth=0.8,
            linestyle=(0, (4, 3)),
            zorder=1,
        )
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(config["direct_xlabel"])
        ax.set_ylabel(config["direct_ylabel"])
        ax.tick_params(direction="out", length=3)
        colorbar = fig.colorbar(scatter, ax=ax, fraction=0.047, pad=0.04)
        colorbar.set_label(r"$\log_{10}(\mathrm{read\ count}+1)$", fontsize=7)
        colorbar.ax.tick_params(labelsize=6, width=0.6, length=2.5)
        fig.tight_layout(pad=0.3)
        return _save_figure(fig, stem)


def _summary_csv_rows(summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in DATASET_ORDER:
        summary = summaries[dataset]
        for metric in ("reconstruction", "nll"):
            values = summary[metric]
            rows.append(
                {
                    "dataset": dataset,
                    "target": summary["target"],
                    "training_seed": summary["training_seed"],
                    "metric": metric,
                    "n_sequences": summary["n_sequences"],
                    "single_mean": values["single_mean"],
                    "multi_mean": values["multi_mean"],
                    "mean_difference_multi_minus_single": values["mean_difference"],
                    "median_difference_multi_minus_single": values["median_difference"],
                    "multi_lower_fraction": values["multi_lower_fraction"],
                    "n_equal": values["n_equal"],
                    "ais_chains": summary["ais_chains"],
                    "ais_intermediates": summary["ais_intermediates"],
                    "ais_gibbs_steps": summary["ais_gibbs_steps"],
                    "ais_alpha": summary["ais_alpha"],
                    "ais_seed": summary["ais_seed"],
                    "validation_status": summary["validation_status"],
                }
            )
    return rows


def generate_bundle(
    root: Path = ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    figure_dir: Path = DEFAULT_FIGURE_DIR,
) -> dict[str, Any]:
    """Write source tables, summaries, figures, and a hash manifest."""
    output_dir = output_dir.resolve()
    figure_dir = figure_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    tables, summaries, sources = build_source_data(root)

    output_paths: dict[str, Path] = {}
    for dataset in DATASET_ORDER:
        table_path = output_dir / f"{dataset}_rc5_per_sequence.csv"
        _write_csv(table_path, tables[dataset], SOURCE_FIELDS)
        output_paths[f"source_table_{dataset}"] = table_path

    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    _write_csv(summary_csv, _summary_csv_rows(summaries), SUMMARY_FIELDS)
    _write_json(summary_json, summaries)
    output_paths["summary_csv"] = summary_csv
    output_paths["summary_json"] = summary_json

    for dataset in DATASET_ORDER:
        suffix = FIGURE_SUFFIX[dataset]
        for metric in ("reconstruction", "nll"):
            config = METRICS[metric]
            versus_stem = figure_dir / f"{config['versus_stem']}{suffix}"
            direct_stem = figure_dir / f"{config['direct_stem']}{suffix}"
            versus_pdf, versus_png = _plot_vs_read_count(tables[dataset], metric, versus_stem)
            direct_pdf, direct_png = _plot_direct(tables[dataset], metric, direct_stem)
            output_paths[f"figure_{dataset}_{metric}_vs_read_pdf"] = versus_pdf
            output_paths[f"figure_{dataset}_{metric}_vs_read_png"] = versus_png
            output_paths[f"figure_{dataset}_{metric}_direct_pdf"] = direct_pdf
            output_paths[f"figure_{dataset}_{metric}_direct_png"] = direct_png

    manifest = {
        "schema_version": 1,
        "analysis_date": "2026-07-14",
        "analysis_script": artifact_record(Path(__file__)),
        "protocol": {
            "operation": "evaluation-only rendering from existing RBM checkpoints",
            "model_training_performed": False,
            "cohort": "fixed test split; final round; read_count >= 5",
            "training_seed": TRAINING_SEED,
            "reconstruction": "one Gibbs step; one-hot L1 divided by 2D",
            "ais": {
                "chains": EXPECTED_AIS["chains"],
                "intermediates": EXPECTED_AIS["intermediates"],
                "gibbs_steps": EXPECTED_AIS["gibbs_steps"],
                "alpha": EXPECTED_AIS["alpha"],
                "evaluation_seed": EXPECTED_AIS["seed"],
            },
        },
        "sources": sources,
        "datasets": summaries,
        "outputs": {key: artifact_record(path) for key, path in sorted(output_paths.items())},
        "validation": {
            "status": "passed",
            "checks": [
                "source hashes match their evaluation manifests",
                "existing multi-beta and single-beta checkpoint hashes match",
                "all three source evaluations use training seed 27182818",
                "all three source evaluations use AIS M=128, K=1000, S=2, alpha=4",
                "canonical RC>=5 cohort sizes are 69, 79, and 58",
                "source rows contain unique sequences and finite metrics",
                "per-sequence deltas reproduce the model differences",
                "rebuilt metric summaries reproduce the evaluation summaries",
            ],
        },
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_bundle(args.root, args.output_dir, args.figure_dir)
    print(
        json.dumps(
            {
                "status": manifest["validation"]["status"],
                "output_dir": str(args.output_dir.resolve()),
                "figure_dir": str(args.figure_dir.resolve()),
                "n_output_artifacts": len(manifest["outputs"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
