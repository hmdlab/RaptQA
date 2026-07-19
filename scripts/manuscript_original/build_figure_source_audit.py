#!/usr/bin/env python3
"""Collect and validate source data for manuscript figures.

The program is evaluation-only. It records input hashes, provenance classes,
and machine-readable values available from the supplied logs, checkpoints, and
analysis artifacts. Missing experimental time series remain unpopulated.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib
from typing import Any, Iterable


REPOSITORY_ROOT = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
ROOT = Path(os.environ.get("RAPTQA_MANUSCRIPT_ROOT", REPOSITORY_ROOT)).resolve()
PROJECT_ROOT = ROOT.parent
DEFAULT_OUTPUT = ROOT / "outputs" / "analysis_completion_20260714" / "figure_source_audit"

CLASSIFICATIONS = {
    "verified_current",
    "recovered_legacy",
    "excluded_retraining",
    "excluded_new_spr",
    "conceptual",
}

ENERGY_GROUP_LABELS = {
    "train": "Training",
    "test": "Fixed evaluation",
    "random": "Random",
}


@dataclass(frozen=True)
class TargetSpec:
    dataset: str
    target: str
    metrics_path: Path
    checkpoint_path: Path
    config_path: Path
    run_metadata_path: Path
    data_dir: Path
    split_path: Path
    actual_rounds: tuple[int, ...]


TARGETS = {
    "RAPT3": TargetSpec(
        dataset="RAPT3",
        target="Integrin alphaVbeta3",
        metrics_path=PROJECT_ROOT / "source/paper_results/models/RAPT3/multi_beta/metrics.jsonl",
        checkpoint_path=PROJECT_ROOT
        / "source/paper_results/models/RAPT3/multi_beta/checkpoint_epoch_19999.pth",
        config_path=PROJECT_ROOT
        / "source/paper_results/models/RAPT3/multi_beta/config_resolved.toml",
        run_metadata_path=PROJECT_ROOT
        / "source/paper_results/models/RAPT3/multi_beta/run_metadata.json",
        data_dir=PROJECT_ROOT / "source/selex_data/RAPT3/processed/counts",
        split_path=PROJECT_ROOT / "source/selex_data/RAPT3/metadata/split_info.json",
        actual_rounds=(3, 4, 5, 6),
    ),
    "RAPT4": TargetSpec(
        dataset="RAPT4",
        target="hFGF9",
        metrics_path=PROJECT_ROOT / "source/paper_results/models/RAPT4/multi_beta/metrics.jsonl",
        checkpoint_path=PROJECT_ROOT
        / "source/paper_results/models/RAPT4/multi_beta/checkpoint_epoch_19999.pth",
        config_path=PROJECT_ROOT
        / "source/paper_results/models/RAPT4/multi_beta/config_resolved.toml",
        run_metadata_path=PROJECT_ROOT
        / "source/paper_results/models/RAPT4/multi_beta/run_metadata.json",
        data_dir=PROJECT_ROOT / "source/selex_data/RAPT4/processed/counts",
        split_path=PROJECT_ROOT / "source/selex_data/RAPT4/metadata/split_info.json",
        actual_rounds=(1, 2, 3, 4, 5, 6),
    ),
    "RAPT1": TargetSpec(
        dataset="RAPT1",
        target="TG2",
        metrics_path=PROJECT_ROOT / "model-data/RAPT1/multi_beta/metrics.jsonl",
        checkpoint_path=PROJECT_ROOT / "model-data/RAPT1/multi_beta/checkpoint_epoch_19999.pth",
        config_path=PROJECT_ROOT / "model-data/RAPT1/multi_beta/config_resolved.toml",
        run_metadata_path=PROJECT_ROOT / "model-data/RAPT1/multi_beta/run_metadata.json",
        data_dir=PROJECT_ROOT.parent / "RaptQA-run/data/RAPT1/processed/counts",
        split_path=PROJECT_ROOT.parent / "RaptQA-run/data/RAPT1/processed/counts/split_info.json",
        actual_rounds=tuple(range(9)),
    ),
}


GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def parse_graphics_occurrences(tex_paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tex_path in tex_paths:
        text = tex_path.read_text(encoding="utf-8")
        for match in GRAPHICS_RE.finditer(text):
            figure_path = match.group(1).strip()
            rows.append(
                {
                    "tex_path": _relative(tex_path),
                    "tex_line": text.count("\n", 0, match.start()) + 1,
                    "figure_path": figure_path,
                }
            )
    return rows


def read_learning_metrics(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            if not {"timestamp", "epoch", "split", "metrics"} <= record.keys():
                continue
            if "loss" not in record["metrics"]:
                continue
            loss = float(record["metrics"]["loss"])
            if not math.isfinite(loss):
                raise ValueError(f"non-finite loss at {path}:{line_number}")
            rows.append(
                {
                    "timestamp": str(record["timestamp"]),
                    "epoch": int(record["epoch"]),
                    "source_split": str(record["split"]),
                    "loss": loss,
                    "source_line": line_number,
                }
            )
    return rows


def _classification_for_path(path: str, *, solver_current: bool) -> tuple[str, str, str]:
    """Return classification, limitation class, and machine-source status."""

    name = Path(path).name
    if name in {"overview.png", "overview.pdf"}:
        return "conceptual", "", "code-generated schematic; no empirical source data"
    if name == "fig_spr_main.pdf":
        return (
            "verified_current",
            "",
            "current candidate-level SPR source-data and plotting bundle",
        )
    if "sensorgram" in name:
        return (
            "recovered_legacy",
            "excluded_new_spr",
            "exact graphic recoverable from PPT embedded media; numeric time-series raw absent",
        )
    if name.startswith("fig_rank_curve_"):
        if solver_current:
            return "verified_current", "", "current solver aggregate source bundle"
        return "recovered_legacy", "", "legacy source CSV; current 280-seed rerun pending"
    if name == "fig_model_comparison_summary.pdf":
        return "verified_current", "", "analysis_completion model-comparison bundle"
    if name.startswith("fig_model_comp_"):
        return "verified_current", "", "analysis_completion per-sequence scatter bundle"
    if name == "fig_learning_curves_all_targets.pdf":
        return "verified_current", "", "complete metrics.jsonl recovered for all three targets"
    if name == "fig_beta_schedule_overlay.pdf":
        return "verified_current", "", "checkpoint-derived beta schedule source data"
    if name == "fig_g_rbm_stats_weight_distributions.pdf":
        return "verified_current", "", "checkpoint tensors and positionwise statistics"
    if name.startswith("fig_energy_hist_"):
        return "verified_current", "", "existing checkpoint, split, and count data"
    if name.startswith("fig_qubo_"):
        return "verified_current", "", "canonical top-1000 objective/distance audit"
    if name.startswith("fig_seq1_unit"):
        return "verified_current", "", "checkpoint-derived hidden-unit weight matrices"
    raise ValueError(f"unclassified manuscript figure: {path}")


SOLVER_DATASETS = ("RAPT3", "RAPT4", "RAPT1")
SOLVER_REQUIRED_TRUE_FLAGS = (
    "all_run_audits_passed",
    "production_ready",
    "all_rbm_direct_runs_verified",
    "all_rbm_gpu_devices_verified",
    "all_rbm_actual_wall_times_verified",
    "worker_counts_verified",
    "classical_analytic_energies_verified",
    "classical_software_provenance_verified",
    "common_rank_energy_semantics_verified",
    "common_method_coverage_verified",
    "source_hashes_verified",
    "seed_pairing_verified",
    "pooled_duplicate_removal_verified",
    "public_figure_transaction_verified",
)
SOLVER_CORE_OUTPUT_KEYS = (
    "rank_curves_csv",
    "rank_summary_csv",
    "seedwise_minimum_csv",
    "seedwise_minimum_summary_csv",
    "paired_wilcoxon_csv",
    "paired_wilcoxon_json",
    "audit_json",
    "source_data_json",
)


def _verified_artifact_path(record: Any, *, manifest_path: Path) -> Path:
    if not isinstance(record, dict):
        raise ValueError("solver artifact descriptor is not an object")
    raw_path = record.get("path")
    sha256 = record.get("sha256")
    size_bytes = record.get("size_bytes")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("solver artifact descriptor has no path")
    if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError("solver artifact descriptor has no valid SHA-256")
    if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0:
        raise ValueError("solver artifact descriptor has no valid size")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = manifest_path.parent / path
    path = path.resolve()
    if not path.is_file() or path.stat().st_size != size_bytes:
        raise ValueError("solver artifact is missing or has the wrong size")
    if sha256_file(path) != sha256:
        raise ValueError("solver artifact SHA-256 mismatch")
    return path


def _verified_artifact_paths(value: Any, *, manifest_path: Path) -> list[Path]:
    if isinstance(value, dict):
        descriptor_keys = {"path", "sha256", "size_bytes"}
        if {"sha256", "size_bytes"}.issubset(value):
            path_status = str(value.get("path_status", "")).lower()
            git_fields = {"repository_path", "commit", "git_path", "git_blob"}
            historical = path_status.startswith("historical") or path_status in {
                "stale",
                "missing",
                "unavailable",
                "archived",
            }
            git_blob = "path" not in value and git_fields.issubset(value)
            if historical or git_blob:
                return []
            if not descriptor_keys.issubset(value):
                raise ValueError("current solver artifact descriptor has no path")
            return [_verified_artifact_path(value, manifest_path=manifest_path)]
        if descriptor_keys & set(value):
            raise ValueError("incomplete solver artifact descriptor")
        paths: list[Path] = []
        for child in value.values():
            paths.extend(_verified_artifact_paths(child, manifest_path=manifest_path))
        return paths
    if isinstance(value, list):
        paths = []
        for child in value:
            paths.extend(_verified_artifact_paths(child, manifest_path=manifest_path))
        return paths
    return []


def _solver_publication_artifact_paths(root: Path) -> tuple[Path, ...]:
    manifest_path = root / "outputs/analysis_completion_20260714/solver_280_aggregate/manifest.json"
    if not manifest_path.is_file():
        return ()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validation = manifest["validation"]
        publication = manifest["publication"]
        source_artifacts = manifest["source_artifacts"]
        output_artifacts = manifest["output_artifacts"]
        public_dir = (root / "figs").resolve()
        if not (
            manifest.get("schema_version") == 1
            and validation.get("status") in {"pass", "passed"}
            and validation.get("datasets") == list(SOLVER_DATASETS)
            and all(validation.get(flag) is True for flag in SOLVER_REQUIRED_TRUE_FLAGS)
            and validation.get("worker_counts_by_dataset")
            == {"RAPT3": 28, "RAPT4": 28, "RAPT1": 56}
            and manifest.get("rbm_direct_status")
            == {dataset: "verified" for dataset in SOLVER_DATASETS}
            and publication.get("mode") == "published"
            and publication.get("energy_axis") == "Design energy E_design"
            and publication.get("transactional_publication") is True
            and publication.get("transaction_status") == "committed"
            and Path(publication["public_figure_dir"]).expanduser().resolve() == public_dir
            and isinstance(source_artifacts, dict)
            and bool(source_artifacts)
            and isinstance(output_artifacts, dict)
        ):
            return ()

        required_outputs = set(SOLVER_CORE_OUTPUT_KEYS)
        required_outputs.update(
            f"{role}_{dataset}_{suffix}"
            for role in ("preview", "public")
            for dataset in SOLVER_DATASETS
            for suffix in ("png", "pdf")
        )
        if not required_outputs.issubset(output_artifacts):
            return ()

        verified_paths = [manifest_path.resolve()]
        source_paths = _verified_artifact_paths(source_artifacts, manifest_path=manifest_path)
        output_paths = _verified_artifact_paths(output_artifacts, manifest_path=manifest_path)
        if not source_paths or len(output_paths) < len(required_outputs):
            return ()
        verified_paths.extend(source_paths)
        verified_paths.extend(output_paths)

        for dataset in SOLVER_DATASETS:
            stem = f"fig_rank_curve_{dataset.lower()}_solver_compare"
            for suffix in ("png", "pdf"):
                public_key = f"public_{dataset}_{suffix}"
                preview_key = f"preview_{dataset}_{suffix}"
                public_record = output_artifacts[public_key]
                preview_record = output_artifacts[preview_key]
                expected_public = (public_dir / f"{stem}.{suffix}").resolve()
                if Path(public_record["path"]).expanduser().resolve() != expected_public:
                    return ()
                if public_record["sha256"] != preview_record["sha256"]:
                    return ()
        return tuple(sorted(set(verified_paths), key=lambda path: path.as_posix()))
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
        OSError,
    ):
        return ()


def _solver_publication_is_current(root: Path) -> bool:
    return bool(_solver_publication_artifact_paths(root))


def build_inventory(occurrences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    solver_current = _solver_publication_is_current(ROOT)

    by_path: dict[str, list[dict[str, Any]]] = {}
    for occurrence in occurrences:
        by_path.setdefault(occurrence["figure_path"], []).append(occurrence)

    inventory: list[dict[str, Any]] = []
    for figure_path in sorted(by_path):
        full_path = ROOT / figure_path
        classification, limitation, source_status = _classification_for_path(
            figure_path, solver_current=solver_current
        )
        refs = by_path[figure_path]
        inventory.append(
            {
                "figure_path": figure_path,
                "classification": classification,
                "limitation_class": limitation,
                "machine_readable_source_status": source_status,
                "published_asset_exists": full_path.is_file(),
                "published_asset_sha256": sha256_file(full_path) if full_path.is_file() else "",
                "tex_reference_count": len(refs),
                "tex_references": ";".join(f"{row['tex_path']}:{row['tex_line']}" for row in refs),
            }
        )
    return inventory


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"cannot infer CSV columns for empty rows: {path}")
        fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _iso_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def collect_learning_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    for dataset, spec in TARGETS.items():
        rows = read_learning_metrics(spec.metrics_path)
        train = [row for row in rows if row["source_split"] == "train"]
        test = [row for row in rows if row["source_split"] == "test"]
        config = tomllib.loads(spec.config_path.read_text(encoding="utf-8"))
        run_meta = json.loads(spec.run_metadata_path.read_text(encoding="utf-8"))
        expected_epochs = int(config["main"]["epochs"])
        seed = int(config["runtime"]["seed"])
        checkpoint_epoch = int(re.search(r"epoch_(\d+)", spec.checkpoint_path.name).group(1))
        train_complete = [row["epoch"] for row in train] == list(range(expected_epochs))
        test_final_present = any(row["epoch"] == checkpoint_epoch for row in test)
        run_start = _iso_timestamp(str(run_meta["timestamp"]))
        metrics_start = min(_iso_timestamp(row["timestamp"]) for row in rows)
        metrics_end = max(_iso_timestamp(row["timestamp"]) for row in rows)
        timestamp_order_valid = run_start <= metrics_start <= metrics_end
        same_directory_bundle = (
            len(
                {
                    spec.metrics_path.parent.resolve(),
                    spec.checkpoint_path.parent.resolve(),
                    spec.config_path.parent.resolve(),
                    spec.run_metadata_path.parent.resolve(),
                }
            )
            == 1
        )
        pass_status = all(
            [
                expected_epochs == 20_000,
                checkpoint_epoch == 19_999,
                seed == 27_182_818,
                len(train) == 20_000,
                len(test) == 101,
                train_complete,
                test_final_present,
                timestamp_order_valid,
                same_directory_bundle,
            ]
        )
        validations.append(
            {
                "dataset": dataset,
                "target": spec.target,
                "status": "pass" if pass_status else "fail",
                "training_seed": seed,
                "config_epochs": expected_epochs,
                "checkpoint_epoch": checkpoint_epoch,
                "train_loss_rows": len(train),
                "test_monitor_rows": len(test),
                "train_epoch_min": min(row["epoch"] for row in train),
                "train_epoch_max": max(row["epoch"] for row in train),
                "test_epoch_min": min(row["epoch"] for row in test),
                "test_epoch_max": max(row["epoch"] for row in test),
                "run_start": run_meta["timestamp"],
                "metrics_start": min(row["timestamp"] for row in rows),
                "metrics_end": max(row["timestamp"] for row in rows),
                "same_directory_bundle": same_directory_bundle,
                "metrics_sha256": sha256_file(spec.metrics_path),
                "checkpoint_sha256": sha256_file(spec.checkpoint_path),
                "config_sha256": sha256_file(spec.config_path),
                "run_metadata_sha256": sha256_file(spec.run_metadata_path),
                "run_git_revision": run_meta.get("git_revision", ""),
            }
        )
        for row in rows:
            all_rows.append(
                {
                    "dataset": dataset,
                    "target": spec.target,
                    "training_seed": seed,
                    "epoch": row["epoch"],
                    "source_split": row["source_split"],
                    "display_series": (
                        "training_contrastive_objective"
                        if row["source_split"] == "train"
                        else "fixed_evaluation_monitoring_objective"
                    ),
                    "loss": format(row["loss"], ".17g"),
                    "timestamp": row["timestamp"],
                    "source_line": row["source_line"],
                    "source_metrics_path": _relative(spec.metrics_path),
                }
            )
    all_rows.sort(key=lambda row: (row["dataset"], row["epoch"], row["source_split"]))
    return all_rows, validations


def render_learning_curve(rows: list[dict[str, Any]], path: Path) -> None:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.compression": 6,
        }
    )
    order = ["RAPT3", "RAPT4", "RAPT1"]
    titles = {
        "RAPT3": "Integrin αVβ3 (40 nt)",
        "RAPT4": "hFGF9 (35 nt)",
        "RAPT1": "TG2 (30 nt)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), sharex=True)
    for ax, dataset in zip(axes, order, strict=True):
        target_rows = [row for row in rows if row["dataset"] == dataset]
        for split, color, label, width in [
            ("train", "#0077BB", "Training", 0.7),
            ("test", "#EE7733", "Fixed-evaluation monitor", 1.2),
        ]:
            selected = [row for row in target_rows if row["source_split"] == split]
            ax.plot(
                [int(row["epoch"]) for row in selected],
                [float(row["loss"]) for row in selected],
                color=color,
                linewidth=width,
                alpha=0.85,
                label=label,
            )
        ax.set_title(titles[dataset])
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    axes[0].set_ylabel("Contrastive / monitoring objective")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "Creator": "build_figure_source_audit.py",
        "Producer": "Matplotlib",
        "CreationDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
        "ModDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
    }
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05, metadata=metadata)
    plt.close(fig)


def collect_checkpoint_parameter_sources(out_dir: Path) -> dict[str, Any]:
    """Copy validated lightweight products and extract full Integrin tensors.

    Torch is imported only here so the provenance-only path remains cheap.  No
    sampling or optimisation is performed.
    """

    import numpy as np
    import torch

    internal_dir = ROOT / "outputs/analysis_completion_20260714/rbm_internal"
    copied = []
    for name in [
        "beta_schedules.csv",
        "integrin_motif_audit.csv",
        "integrin_visible_bias_audit.csv",
        "summary.json",
    ]:
        source = internal_dir / name
        target = out_dir / name
        shutil.copyfile(source, target)
        copied.append(target)

    checkpoint = TARGETS["RAPT3"].checkpoint_path
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = loaded.get("model_state_dict", loaded)
    required = {"U", "W", "c_v", "b_v"}
    missing = required - set(state)
    if missing:
        raise KeyError(f"checkpoint missing tensors: {sorted(missing)}")
    u = state["U"].detach().cpu().numpy().astype(np.float64)
    w = state["W"].detach().cpu().numpy().astype(np.float64)
    c_v = state["c_v"].detach().cpu().numpy().astype(np.float64)
    b_v = state["b_v"].detach().cpu().numpy().astype(np.float64)

    weight_rows: list[dict[str, Any]] = []
    for component, array in [("background_U", u), ("fitness_W", w)]:
        for position, base_index, unit in np.ndindex(array.shape):
            weight_rows.append(
                {
                    "component": component,
                    "position_1based": position + 1,
                    "base": "ACGU"[base_index],
                    "hidden_unit": unit,
                    "weight": format(float(array[position, base_index, unit]), ".17g"),
                }
            )
    _write_csv(out_dir / "integrin_rbm_weights.csv", weight_rows)

    bias_rows: list[dict[str, Any]] = []
    for component, key, array in [
        ("background", "c_v", c_v),
        ("fitness", "b_v", b_v),
    ]:
        for position in range(array.shape[0]):
            bias_rows.append(
                {
                    "component": component,
                    "state_key": key,
                    "position_1based": position + 1,
                    "variance_across_bases_ddof0": format(
                        float(np.var(array[position], ddof=0)), ".17g"
                    ),
                    **{
                        f"bias_{base}": format(float(array[position, index]), ".17g")
                        for index, base in enumerate("ACGU")
                    },
                }
            )
    _write_csv(out_dir / "integrin_visible_bias_by_position.csv", bias_rows)

    all_values = np.concatenate([u.ravel(), w.ravel()])
    edges = np.linspace(float(all_values.min()), float(all_values.max()), 50)
    hist_rows: list[dict[str, Any]] = []
    for component, array in [("background_U", u), ("fitness_W", w)]:
        counts, _ = np.histogram(array.ravel(), bins=edges)
        for index, count in enumerate(counts):
            hist_rows.append(
                {
                    "component": component,
                    "bin_index": index,
                    "left_edge": format(float(edges[index]), ".17g"),
                    "right_edge": format(float(edges[index + 1]), ".17g"),
                    "count": int(count),
                }
            )
    _write_csv(out_dir / "integrin_weight_histogram.csv", hist_rows)

    distribution_summary_rows: list[dict[str, Any]] = []
    quantiles = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    near_zero_thresholds = (0.001, 0.01, 0.05, 0.1)
    for component, array in [("background_U", u), ("fitness_W", w)]:
        flat = array.ravel()
        for quantile in quantiles:
            distribution_summary_rows.append(
                {
                    "component": component,
                    "metric": "signed_quantile",
                    "parameter": format(quantile, ".17g"),
                    "value": format(float(np.quantile(flat, quantile)), ".17g"),
                    "n_weights": flat.size,
                }
            )
        for threshold in near_zero_thresholds:
            distribution_summary_rows.append(
                {
                    "component": component,
                    "metric": "fraction_abs_le_threshold",
                    "parameter": format(threshold, ".17g"),
                    "value": format(float(np.mean(np.abs(flat) <= threshold)), ".17g"),
                    "n_weights": flat.size,
                }
            )
    _write_csv(
        out_dir / "integrin_weight_distribution_summary.csv",
        distribution_summary_rows,
    )

    reference = "GCUGUGUCUACGUCCGGAUUGGGGACCUGCACGGCCCAUG"
    motif_units = [66, 81, 85]
    logo_rows: list[dict[str, Any]] = []
    for unit in motif_units:
        for position in range(w.shape[0]):
            for base_index, base in enumerate("ACGU"):
                logo_rows.append(
                    {
                        "unit": unit,
                        "position_1based": position + 1,
                        "base": base,
                        "reference_base": reference[position],
                        "is_reference_base": base == reference[position],
                        "weight": format(float(w[position, base_index, unit]), ".17g"),
                    }
                )
    _write_csv(out_dir / "integrin_motif_logo_weights.csv", logo_rows)
    parameter_figure = out_dir / "fig_g_rbm_stats_weight_distributions_regenerated.pdf"
    render_integrin_parameter_figure(hist_rows, bias_rows, parameter_figure)

    # Independently reconstruct beta schedules directly from all checkpoints.
    beta_rows: list[dict[str, Any]] = []
    for dataset, spec in TARGETS.items():
        loaded_target = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=False)
        target_state = loaded_target.get("model_state_dict", loaded_target)
        betas = _betas_from_state(target_state)
        if len(betas) != len(spec.actual_rounds):
            raise ValueError(f"beta/round mismatch for {dataset}")
        for index, (actual_round, beta) in enumerate(zip(spec.actual_rounds, betas, strict=True)):
            beta_rows.append(
                {
                    "dataset": dataset,
                    "target": spec.target,
                    "round_index": index,
                    "actual_selex_round": actual_round,
                    "beta": format(float(beta), ".17g"),
                    "increment_from_previous": (
                        "" if index == 0 else format(float(beta - betas[index - 1]), ".17g")
                    ),
                }
            )
    _write_csv(out_dir / "beta_schedules_from_checkpoints.csv", beta_rows)
    return {
        "checkpoint_tensor_extraction": "pass",
        "integrin_weight_rows": len(weight_rows),
        "integrin_visible_bias_rows": len(bias_rows),
        "integrin_motif_logo_rows": len(logo_rows),
        "integrin_weight_distribution_summary_rows": len(distribution_summary_rows),
        "beta_rows": len(beta_rows),
        "published_parameter_figure_sha256": sha256_file(
            ROOT / "figs/fig_g_rbm_stats_weight_distributions.pdf"
        ),
        "regenerated_parameter_figure_sha256": sha256_file(parameter_figure),
        "legacy_generation_script_git_ref": ("aabe95a7f^:plot_g_rbm_extended_new.py"),
        "legacy_generation_script_git_blob_sha1": subprocess.check_output(
            [
                "git",
                "rev-parse",
                "aabe95a7f^:plot_g_rbm_extended_new.py",
            ],
            cwd=ROOT,
            text=True,
        ).strip(),
        "current_generation_script_sha256": sha256_file(Path(__file__)),
        "copied_validation_products": [_relative(path) for path in copied],
    }


def render_integrin_parameter_figure(
    histogram_rows: list[dict[str, Any]],
    bias_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.compression": 6,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for component, color, label, alpha in [
        ("background_U", "#777777", "Background U", 0.65),
        ("fitness_W", "#EE7733", "Fitness W", 0.5),
    ]:
        selected = [row for row in histogram_rows if row["component"] == component]
        left = [float(row["left_edge"]) for row in selected]
        width = [float(row["right_edge"]) - float(row["left_edge"]) for row in selected]
        axes[0].bar(
            left,
            [int(row["count"]) for row in selected],
            width=width,
            align="edge",
            color=color,
            alpha=alpha,
            label=label,
            linewidth=0,
        )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Weight value")
    axes[0].set_ylabel("Count (log scale)")
    axes[0].legend(frameon=False)

    for component, color, marker, label in [
        ("background", "#777777", "s", "Background d"),
        ("fitness", "#EE7733", "o", "Fitness b"),
    ]:
        selected = [row for row in bias_rows if row["component"] == component]
        axes[1].plot(
            [int(row["position_1based"]) for row in selected],
            [float(row["variance_across_bases_ddof0"]) for row in selected],
            color=color,
            marker=marker,
            markersize=3.5,
            linewidth=1.0,
            label=label,
        )
    axes[1].set_xlabel("Position (nt)")
    axes[1].set_ylabel("Variance across four bases")
    axes[1].legend(frameon=False)
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.12, 1.03, label, transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    metadata = {
        "Creator": "build_figure_source_audit.py",
        "Producer": "Matplotlib",
        "CreationDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
        "ModDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
    }
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05, metadata=metadata)
    plt.close(fig)


def _copy_qubo_source(out_dir: Path) -> dict[str, Any]:
    source = ROOT / "outputs/analysis_completion_20260714/distance/top1000_distances.csv"
    rows: list[dict[str, Any]] = []
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    if len(rows) != 3_000:
        raise ValueError(f"expected 3000 canonical QUBO rows, got {len(rows)}")
    _write_csv(out_dir / "qubo_source_data.csv", rows)
    summary_source = ROOT / "outputs/analysis_completion_20260714/distance/dataset_summary.csv"
    shutil.copyfile(summary_source, out_dir / "qubo_distance_summary.csv")
    baseline_by_dataset: dict[str, float] = {}
    legacy_summary_inputs: list[dict[str, Any]] = []
    for dataset, source_name in [
        ("RAPT3", "fig_qubo_summary.json"),
        ("RAPT4", "fig_qubo_summary_RAPT4.json"),
    ]:
        legacy_summary = ROOT / "figs" / source_name
        payload = json.loads(legacy_summary.read_text(encoding="utf-8"))
        baseline_by_dataset[dataset] = float(payload["baseline_best_objective_final_round"])
        legacy_summary_inputs.append(
            {
                "dataset": dataset,
                "path": _relative(legacy_summary),
                "sha256": sha256_file(legacy_summary),
                "baseline_best_objective_final_round": baseline_by_dataset[dataset],
            }
        )
    figure_parameters = {
        "objective_bins": 40,
        "distance_bins": "integer centered",
        "baseline_by_dataset": baseline_by_dataset,
        "legacy_summary_inputs": legacy_summary_inputs,
        "TG2_baseline_line": "not shown in the published figure/caption",
    }
    _write_json(out_dir / "qubo_figure_parameters.json", figure_parameters)
    render_qubo_figures(rows, baseline_by_dataset, out_dir / "qubo_figures")
    return {
        "rows": len(rows),
        "datasets": sorted({row["dataset"] for row in rows}),
        "source_sha256": sha256_file(source),
        "summary_source_sha256": sha256_file(summary_source),
        "regenerated_figure_count": 6,
        "baseline_by_dataset": baseline_by_dataset,
    }


def render_qubo_figures(
    rows: list[dict[str, Any]],
    baseline_by_dataset: dict[str, float],
    figure_dir: Path,
) -> None:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.compression": 6,
        }
    )
    figure_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "Creator": "build_figure_source_audit.py",
        "Producer": "Matplotlib",
        "CreationDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
        "ModDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
    }
    for dataset in ("RAPT3", "RAPT4", "RAPT1"):
        selected = [row for row in rows if row["dataset"] == dataset]
        objective = np.asarray([float(row["objective"]) for row in selected])
        distance = np.asarray([int(row["distance_all"]) for row in selected])

        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        ax.hist(
            objective,
            bins=40,
            color="#4C72B0",
            alpha=0.85,
            edgecolor="white",
            linewidth=0.3,
        )
        if dataset in baseline_by_dataset:
            ax.axvline(
                baseline_by_dataset[dataset],
                color="#222222",
                linestyle="--",
                linewidth=1.2,
            )
        ax.set_xlabel("QUBO objective (lower is better)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(
            figure_dir / f"fig_qubo_objective_{dataset}.pdf",
            bbox_inches="tight",
            pad_inches=0.05,
            metadata=metadata,
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        bins = np.arange(distance.min(), distance.max() + 2) - 0.5
        ax.hist(
            distance,
            bins=bins,
            color="#55A868",
            alpha=0.9,
            edgecolor="white",
            linewidth=0.3,
        )
        ax.set_xlabel("Edit distance to nearest observed sequence (all rounds)")
        ax.set_ylabel("Count")
        ax.set_xticks(np.arange(distance.min(), distance.max() + 1))
        fig.tight_layout()
        fig.savefig(
            figure_dir / f"fig_qubo_distance_{dataset}.pdf",
            bbox_inches="tight",
            pad_inches=0.05,
            metadata=metadata,
        )
        plt.close(fig)


def _betas_from_state(state: Any) -> list[float]:
    import torch
    import torch.nn.functional as torch_f

    if "beta_schedule.fixed_betas" in state:
        return [
            float(value) for value in state["beta_schedule.fixed_betas"].detach().cpu().flatten()
        ]
    head = state["beta_schedule.head"].detach().cpu().float().flatten()
    if head.numel() != 2:
        raise ValueError("beta_schedule.head must contain the two gauge-fixed values")
    diff = state["beta_schedule.diff_params"].detach().cpu().float().flatten()
    tail = head[1] + torch.cumsum(torch_f.softplus(diff), dim=0)
    return [float(value) for value in torch.cat((head, tail), dim=0)]


def collect_energy_distribution_sources(out_dir: Path) -> dict[str, Any]:
    """Re-evaluate the bounded samples used by the free-energy histograms.

    The original plots capped each train/test group at 2,500 and used 2,500
    uniform random sequences. This function retains those sampling rules while
    making index selection and random-sequence generation deterministic.
    """

    import numpy as np
    import torch

    from selex_rbm.data import RnaSeqBetaDataset
    from selex_rbm.data import shared as shared_utils
    from selex_rbm.models import MultiTemperatureRBM

    torch.set_num_threads(1)
    max_samples = 2_500
    random_samples = 2_500
    bin_count = 50
    seed = 1_234
    values_rows: list[dict[str, Any]] = []
    histogram_rows: list[dict[str, Any]] = []

    def free_energy(
        model: MultiTemperatureRBM,
        vectors: torch.Tensor,
        beta_index: int,
    ) -> np.ndarray:
        if vectors.numel() == 0:
            return np.asarray([], dtype=np.float64)
        output: list[np.ndarray] = []
        for start in range(0, vectors.shape[0], 512):
            batch = vectors[start : start + 512].detach().cpu().float()
            beta_indices = torch.full((batch.shape[0],), beta_index, dtype=torch.long)
            with torch.no_grad():
                energy = model.free_energy(batch, beta_indices)
            output.append(energy.detach().cpu().numpy().astype(np.float64, copy=False))
        return np.concatenate(output)

    for dataset_name, spec in TARGETS.items():
        dataset = RnaSeqBetaDataset(str(spec.data_dir))
        split = shared_utils.load_or_prepare_split(
            dataset,
            spec.split_path,
            test_fraction=0.0,
            random_seed=0,
        )
        train_mask = np.zeros(len(dataset), dtype=bool)
        test_mask = np.zeros(len(dataset), dtype=bool)
        train_mask[np.asarray(split.train_indices, dtype=int)] = True
        test_mask[np.asarray(split.test_indices, dtype=int)] = True
        checkpoint = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        d, q, hidden = state["W"].shape
        model = MultiTemperatureRBM(
            d,
            q,
            hidden,
            len(spec.actual_rounds),
            hidden_units_g=state["U"].shape[2],
        )
        model.load_state_dict(state, strict=False)
        model.eval()
        betas = [float(value) for value in model.beta_schedule().detach().cpu()]
        if dataset.get_rounds_sorted() != list(spec.actual_rounds):
            raise ValueError(f"dataset round mismatch for {dataset_name}")
        if len(betas) != len(spec.actual_rounds):
            raise ValueError(f"checkpoint beta mismatch for {dataset_name}")
        rng = np.random.default_rng(seed)

        for beta_index, (actual_round, beta) in enumerate(
            zip(spec.actual_rounds, betas, strict=True)
        ):
            round_mask = dataset.bidx_cpu.numpy() == beta_index
            selected_by_group: dict[str, tuple[np.ndarray, torch.Tensor, list[str]]] = {}
            for group, membership in [("train", train_mask), ("test", test_mask)]:
                indices = np.flatnonzero(round_mask & membership)
                if indices.size > max_samples:
                    indices = np.sort(rng.choice(indices, size=max_samples, replace=False))
                vectors = dataset.onehot_cpu[indices]
                sequences = [
                    dataset.id_to_sequence(int(dataset.seq_id_cpu[index])) for index in indices
                ]
                selected_by_group[group] = (indices, vectors, sequences)

            d = dataset.get_mode_length()
            random_base_indices = rng.integers(0, 4, size=(random_samples, d), endpoint=False)
            random_vectors_np = np.zeros((random_samples, d, 4), dtype=np.float32)
            random_vectors_np[
                np.arange(random_samples)[:, None],
                np.arange(d)[None, :],
                random_base_indices,
            ] = 1.0
            random_vectors = torch.from_numpy(random_vectors_np.reshape(random_samples, d * 4))
            random_sequences = [
                "".join("ACGU"[index] for index in row) for row in random_base_indices
            ]
            selected_by_group["random"] = (
                np.arange(random_samples, dtype=int),
                random_vectors,
                random_sequences,
            )

            energy_by_group: dict[str, np.ndarray] = {}
            for group, (indices, vectors, sequences) in selected_by_group.items():
                energies = free_energy(model, vectors, beta_index)
                energy_by_group[group] = energies
                for sample_order, (index, sequence, energy) in enumerate(
                    zip(indices.tolist(), sequences, energies.tolist(), strict=True)
                ):
                    values_rows.append(
                        {
                            "dataset": dataset_name,
                            "target": spec.target,
                            "round_index": beta_index,
                            "actual_selex_round": actual_round,
                            "beta": format(beta, ".17g"),
                            "group": group,
                            "sample_order": sample_order,
                            "dataset_index": "" if group == "random" else index,
                            "sequence": sequence,
                            "free_energy": format(energy, ".17g"),
                            "sampling_seed": seed,
                        }
                    )

            combined = np.concatenate(list(energy_by_group.values()))
            edges = np.linspace(float(combined.min()), float(combined.max()), bin_count + 1)
            for group in ("train", "test", "random"):
                counts, _ = np.histogram(energy_by_group[group], bins=edges)
                denominator = max(1, len(energy_by_group[group]))
                for bin_index, count in enumerate(counts.tolist()):
                    histogram_rows.append(
                        {
                            "dataset": dataset_name,
                            "target": spec.target,
                            "round_index": beta_index,
                            "actual_selex_round": actual_round,
                            "group": group,
                            "bin_index": bin_index,
                            "left_edge": format(float(edges[bin_index]), ".17g"),
                            "right_edge": format(float(edges[bin_index + 1]), ".17g"),
                            "count": count,
                            "percentage": format(100.0 * count / denominator, ".17g"),
                            "n_group": denominator,
                        }
                    )

    _write_csv(out_dir / "energy_distribution_values.csv", values_rows)
    _write_csv(out_dir / "energy_distribution_histograms.csv", histogram_rows)
    render_energy_histograms(histogram_rows, out_dir / "energy_histogram_figures")
    spot_rows_by_key: dict[tuple[str, int, str], dict[str, str]] = {}
    for row in values_rows:
        key = (str(row["dataset"]), int(row["actual_selex_round"]), str(row["group"]))
        spot_rows_by_key.setdefault(key, {name: str(value) for name, value in row.items()})
    model_delta, beta_delta, model_check_count = validate_energy_formula_against_model(
        list(spot_rows_by_key.values())
    )
    numerical_tolerance = 2.0e-4
    if model_delta >= numerical_tolerance or beta_delta >= 1.0e-6:
        raise ValueError(
            f"model API energy validation failed: energy={model_delta}, beta={beta_delta}"
        )
    return {
        "status": "pass",
        "sampling_seed_base": seed,
        "max_train_test_per_round": max_samples,
        "random_per_round": random_samples,
        "rounds": 19,
        "value_rows": len(values_rows),
        "histogram_rows": len(histogram_rows),
        "histogram_bins": bin_count,
        "model_formula_check": "pass",
        "model_formula_spot_checks": model_check_count,
        "model_formula_max_abs_delta": model_delta,
        "model_formula_abs_tolerance": numerical_tolerance,
        "beta_schedule_max_abs_delta": beta_delta,
    }


def render_energy_histograms(rows: list[dict[str, Any]], figure_dir: Path) -> None:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.compression": 6,
        }
    )
    colors = {"train": "#0077BB", "test": "#EE7733", "random": "#888888"}
    suffix = {"RAPT3": "RAPT3", "RAPT4": "RAPT4", "RAPT1": "RAPT1"}
    keys = sorted(
        {(str(row["dataset"]), int(row["actual_selex_round"])) for row in rows},
        key=lambda item: (item[0], item[1]),
    )
    metadata = {
        "Creator": "build_figure_source_audit.py",
        "Producer": "Matplotlib",
        "CreationDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
        "ModDate": datetime(1970, 1, 1, tzinfo=timezone.utc),
    }
    for dataset, actual_round in keys:
        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        for group in ("train", "test", "random"):
            selected = [
                row
                for row in rows
                if row["dataset"] == dataset
                and int(row["actual_selex_round"]) == actual_round
                and row["group"] == group
            ]
            left = [float(row["left_edge"]) for row in selected]
            width = [float(row["right_edge"]) - float(row["left_edge"]) for row in selected]
            height = [float(row["percentage"]) for row in selected]
            ax.bar(
                left,
                height,
                width=width,
                align="edge",
                alpha=0.62 if group != "random" else 0.48,
                color=colors[group],
                label=ENERGY_GROUP_LABELS[group],
                linewidth=0,
            )
        ax.set_xlabel("Free energy")
        ax.set_ylabel("Percentage (%)")
        ax.legend(frameon=False)
        fig.tight_layout()
        out = figure_dir / f"fig_energy_hist_{suffix[dataset]}_round{actual_round}.pdf"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.05, metadata=metadata)
        plt.close(fig)


def validate_existing_energy_sources(out_dir: Path) -> dict[str, Any]:
    values_path = out_dir / "energy_distribution_values.csv"
    histogram_path = out_dir / "energy_distribution_histograms.csv"
    if not values_path.is_file() or not histogram_path.is_file():
        raise FileNotFoundError("cannot reuse energy sources before a complete evaluation")
    value_rows = 0
    random_counts: dict[tuple[str, str], int] = {}
    spot_rows: dict[tuple[str, str, str], dict[str, str]] = {}
    with values_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value_rows += 1
            spot_rows.setdefault((row["dataset"], row["actual_selex_round"], row["group"]), row)
            if row["group"] == "random":
                key = (row["dataset"], row["actual_selex_round"])
                random_counts[key] = random_counts.get(key, 0) + 1
    with histogram_path.open(newline="", encoding="utf-8") as handle:
        histogram_source_rows = list(csv.DictReader(handle))
    histogram_rows = len(histogram_source_rows)
    figure_count = len(list((out_dir / "energy_histogram_figures").glob("*.pdf")))
    if len(random_counts) != 19 or set(random_counts.values()) != {2_500}:
        raise ValueError("existing random energy sample coverage is incomplete")
    if histogram_rows != 19 * 3 * 50 or figure_count != 19:
        raise ValueError("existing energy histogram bundle is incomplete")
    model_delta, beta_delta, model_check_count = validate_energy_formula_against_model(
        list(spot_rows.values())
    )
    numerical_tolerance = 2.0e-4
    if model_delta >= numerical_tolerance or beta_delta >= 1.0e-6:
        raise ValueError(
            f"manual/model free-energy mismatch: energy={model_delta}, beta={beta_delta}"
        )
    with tempfile.TemporaryDirectory(prefix="energy_figure_determinism_") as temp_dir:
        second_figure_dir = Path(temp_dir) / "figures"
        render_energy_histograms(histogram_source_rows, second_figure_dir)
        figure_hash_mismatches = []
        for published in sorted((out_dir / "energy_histogram_figures").glob("*.pdf")):
            regenerated = second_figure_dir / published.name
            if sha256_file(published) != sha256_file(regenerated):
                figure_hash_mismatches.append(published.name)
    if figure_hash_mismatches:
        raise ValueError(f"non-deterministic energy figures: {figure_hash_mismatches}")
    return {
        "status": "pass_reused_existing",
        "rounds": 19,
        "value_rows": value_rows,
        "histogram_rows": histogram_rows,
        "regenerated_figure_count": figure_count,
        "values_sha256": sha256_file(values_path),
        "histograms_sha256": sha256_file(histogram_path),
        "model_formula_check": "pass",
        "model_formula_spot_checks": model_check_count,
        "model_formula_max_abs_delta": model_delta,
        "model_formula_abs_tolerance": numerical_tolerance,
        "beta_schedule_max_abs_delta": beta_delta,
        "figure_determinism": "pass",
        "figure_hash_mismatches": [],
    }


def validate_energy_formula_against_model(
    rows: list[dict[str, str]],
) -> tuple[float, float, int]:
    import torch

    from selex_rbm.models import MultiTemperatureRBM

    torch.set_num_threads(1)
    max_energy_delta = 0.0
    max_beta_delta = 0.0
    check_count = 0
    for dataset, spec in TARGETS.items():
        payload = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload)
        d, q, hidden = state["W"].shape
        hidden_g = state["U"].shape[2]
        expected_betas = _betas_from_state(state)
        model = MultiTemperatureRBM(
            d,
            q,
            hidden,
            len(expected_betas),
            hidden_units_g=hidden_g,
        )
        model.load_state_dict(state, strict=False)
        model.eval()
        actual_betas = [float(value) for value in model.beta_schedule().detach().cpu()]
        max_beta_delta = max(
            max_beta_delta,
            max(
                abs(left - right) for left, right in zip(expected_betas, actual_betas, strict=True)
            ),
        )
        target_rows = [row for row in rows if row["dataset"] == dataset]
        base_to_index = {base: index for index, base in enumerate("ACGU")}
        vectors = torch.zeros(len(target_rows), d * q, dtype=torch.float32)
        beta_indices = torch.empty(len(target_rows), dtype=torch.long)
        expected_energy = torch.empty(len(target_rows), dtype=torch.float64)
        round_to_index = {
            round_value: index for index, round_value in enumerate(spec.actual_rounds)
        }
        for row_index, row in enumerate(target_rows):
            for position, base in enumerate(row["sequence"]):
                vectors[row_index, position * q + base_to_index[base]] = 1.0
            beta_indices[row_index] = round_to_index[int(row["actual_selex_round"])]
            expected_energy[row_index] = float(row["free_energy"])
        with torch.no_grad():
            actual_energy = model.free_energy(vectors, beta_indices).double()
        if len(target_rows):
            max_energy_delta = max(
                max_energy_delta,
                float(torch.max(torch.abs(actual_energy - expected_energy))),
            )
        check_count += len(target_rows)
    return max_energy_delta, max_beta_delta, check_count


def _spr_provenance() -> dict[str, Any]:
    pptx_candidates = sorted((ROOT / "ppt").glob("*.pptx"))
    extraction_script = ROOT / "scripts/extract_experimental_figures.py"
    return {
        "embedded_graphic_extraction_script": _relative(extraction_script),
        "embedded_graphic_extraction_script_sha256": sha256_file(extraction_script),
        "pptx_candidates": [
            {"path": _relative(path), "sha256": sha256_file(path)} for path in pptx_candidates
        ],
        "machine_readable_sensorgram_time_series_found": False,
        "raw_trace_policy": "do_not_reconstruct_or_digitize; new data recovery/experiment excluded",
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _output_hashes(out_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            rows.append(
                {
                    "path": path.relative_to(out_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return rows


def build_bundle(
    out_dir: Path,
    *,
    extract_checkpoint_tensors: bool = True,
    evaluate_energy_histograms: bool = True,
    publish_learning_curve: bool = False,
    publish_energy_histograms: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    occurrences = parse_graphics_occurrences(
        [ROOT / "tex/manuscript.tex", ROOT / "tex/appendix.tex"]
    )
    inventory = build_inventory(occurrences)
    _write_csv(out_dir / "figure_occurrences.csv", occurrences)
    _write_csv(out_dir / "figure_inventory.csv", inventory)
    _write_json(out_dir / "figure_inventory.json", inventory)

    learning_rows, learning_validation = collect_learning_data()
    _write_csv(out_dir / "learning_curves.csv", learning_rows)
    _write_csv(out_dir / "learning_curve_run_validation.csv", learning_validation)
    learning_pdf = out_dir / "fig_learning_curves_all_targets_regenerated.pdf"
    render_learning_curve(learning_rows, learning_pdf)
    with tempfile.TemporaryDirectory(prefix="figure_audit_") as temp_dir:
        second = Path(temp_dir) / learning_pdf.name
        render_learning_curve(learning_rows, second)
        deterministic_learning_pdf = sha256_file(learning_pdf) == sha256_file(second)
    if not deterministic_learning_pdf:
        raise RuntimeError("learning-curve PDF regeneration is not byte-deterministic")
    if publish_learning_curve:
        published_learning_pdf = ROOT / "figs/fig_learning_curves_all_targets.pdf"
        shutil.copyfile(learning_pdf, published_learning_pdf)
        for row in inventory:
            if row["figure_path"] == "figs/fig_learning_curves_all_targets.pdf":
                row["published_asset_sha256"] = sha256_file(published_learning_pdf)
                row["machine_readable_source_status"] = (
                    "complete metrics.jsonl; deterministic replacement published"
                )
        _write_csv(out_dir / "figure_inventory.csv", inventory)
        _write_json(out_dir / "figure_inventory.json", inventory)

    qubo_validation = _copy_qubo_source(out_dir)
    energy_validation: dict[str, Any]
    if evaluate_energy_histograms:
        energy_validation = collect_energy_distribution_sources(out_dir)
    else:
        energy_validation = validate_existing_energy_sources(out_dir)
    if publish_energy_histograms:
        for source_figure in sorted((out_dir / "energy_histogram_figures").glob("*.pdf")):
            shutil.copyfile(source_figure, ROOT / "figs" / source_figure.name)
        for row in inventory:
            if Path(row["figure_path"]).name.startswith("fig_energy_hist_"):
                published_path = ROOT / row["figure_path"]
                row["published_asset_sha256"] = sha256_file(published_path)
                row["machine_readable_source_status"] = (
                    "fixed-seed bounded source CSV; deterministic replacement published"
                )
        _write_csv(out_dir / "figure_inventory.csv", inventory)
        _write_json(out_dir / "figure_inventory.json", inventory)
    parameter_validation: dict[str, Any]
    if extract_checkpoint_tensors:
        parameter_validation = collect_checkpoint_parameter_sources(out_dir)
    else:
        parameter_validation = {"checkpoint_tensor_extraction": "skipped"}

    spr = _spr_provenance()
    _write_json(out_dir / "spr_sensorgram_provenance.json", spr)

    validation_errors: list[str] = []
    if not occurrences:
        validation_errors.append("no TeX figure occurrences found")
    if len(inventory) != len({row["figure_path"] for row in occurrences}):
        validation_errors.append("inventory does not cover every unique TeX figure")
    if any(row["classification"] not in CLASSIFICATIONS for row in inventory):
        validation_errors.append("inventory contains an unknown classification")
    if any(row["status"] != "pass" for row in learning_validation):
        validation_errors.append("one or more learning-run bundles failed validation")
    if len(learning_rows) != 3 * (20_000 + 101):
        validation_errors.append("unexpected learning-curve row count")
    if not all(row["published_asset_exists"] for row in inventory):
        validation_errors.append("one or more TeX-referenced assets are missing")

    counts: dict[str, int] = {}
    for row in inventory:
        counts[row["classification"]] = counts.get(row["classification"], 0) + 1

    input_paths = [ROOT / "tex/manuscript.tex", ROOT / "tex/appendix.tex"]
    for spec in TARGETS.values():
        input_paths.extend(
            [
                spec.metrics_path,
                spec.checkpoint_path,
                spec.config_path,
                spec.run_metadata_path,
                spec.split_path,
            ]
        )
        input_paths.extend(sorted(spec.data_dir.glob("*.csv")))
    input_paths.extend(
        [
            ROOT / "outputs/analysis_completion_20260714/distance/top1000_distances.csv",
            ROOT / "outputs/analysis_completion_20260714/distance/dataset_summary.csv",
            ROOT / "scripts/extract_experimental_figures.py",
        ]
    )
    input_paths.extend(_solver_publication_artifact_paths(ROOT))
    manifest = {
        "schema_version": 1,
        "analysis": "manuscript_figure_source_audit",
        "scope": {
            "tex_files": ["tex/manuscript.tex", "tex/appendix.tex"],
            "rbm_retraining_performed": False,
            "new_spr_experiment_performed": False,
            "updated_scatter_model_comparison_solver_figures_touched": False,
            "tex_edited": False,
            "learning_curve_published": publish_learning_curve,
            "energy_histograms_published": publish_energy_histograms,
        },
        "summary": {
            "tex_occurrences": len(occurrences),
            "unique_figure_assets": len(inventory),
            "classification_counts": counts,
        },
        "learning_curve_validation": {
            "all_targets_current": all(row["status"] == "pass" for row in learning_validation),
            "deterministic_regeneration": deterministic_learning_pdf,
            "source_logs_are_complete": True,
            "published_pdf_byte_identity_claimed": False,
            "note": (
                "The original plotting script was not archived. The exact complete logs, "
                "resolved configs, run metadata and final checkpoints form coherent same-directory "
                "bundles; a deterministic replacement PDF is supplied."
            ),
            "targets": learning_validation,
        },
        "qubo_validation": qubo_validation,
        "energy_histogram_validation": energy_validation,
        "checkpoint_parameter_validation": parameter_validation,
        "spr_sensorgram_validation": spr,
        "input_files": [
            {"path": _relative(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in sorted(set(input_paths), key=lambda item: item.as_posix())
        ],
        "validation": {
            "status": "pass" if not validation_errors else "fail",
            "errors": validation_errors,
        },
    }
    manifest["output_files"] = _output_hashes(out_dir)
    manifest["hash_validation"] = {"mismatches": []}
    _write_json(out_dir / "manifest.json", manifest)

    # Independent immediate read-back of every recorded output hash.
    mismatches = []
    for row in manifest["output_files"]:
        actual = sha256_file(out_dir / row["path"])
        if actual != row["sha256"]:
            mismatches.append({"path": row["path"], "expected": row["sha256"], "actual": actual})
    if mismatches:
        manifest["hash_validation"]["mismatches"] = mismatches
        manifest["validation"] = {"status": "fail", "errors": ["output hash mismatch"]}
        _write_json(out_dir / "manifest.json", manifest)
        raise RuntimeError(f"output hash mismatch: {mismatches}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--skip-checkpoint-tensors",
        action="store_true",
        help="Build only the provenance/log bundle (for a CPU-constrained preflight).",
    )
    parser.add_argument(
        "--skip-energy-histograms",
        action="store_true",
        help="Reuse and validate an existing complete bounded-energy bundle.",
    )
    parser.add_argument(
        "--publish-learning-curve",
        action="store_true",
        help="Publish the deterministic learning curve to the TeX figure path.",
    )
    parser.add_argument(
        "--publish-energy-histograms",
        action="store_true",
        help="Publish the 19 deterministic free-energy histograms to figs/.",
    )
    args = parser.parse_args()
    manifest = build_bundle(
        args.output_dir.resolve(),
        extract_checkpoint_tensors=not args.skip_checkpoint_tensors,
        evaluate_energy_histograms=not args.skip_energy_histograms,
        publish_learning_curve=args.publish_learning_curve,
        publish_energy_histograms=args.publish_energy_histograms,
    )
    print(json.dumps({"status": manifest["validation"]["status"], "output": str(args.output_dir)}))
    return 0 if manifest["validation"]["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
