#!/usr/bin/env python3
"""Build the curated source-data bundle for the RaptQA manuscript.

The script selects the scientific outputs needed to reproduce manuscript
figures and tables from the analysis snapshot and normalizes local paths for
the public repository.

Numeric fields are never parsed and re-serialized for copied CSV/JSON inputs.
Only workstation path prefixes and selected provenance labels are normalized.
The reported numeric strings therefore remain identical to their canonical
inputs. Two aggregate tables are validated directly against the manuscript
appendix during every build.
"""

from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Iterable


SNAPSHOT_NAME = "analysis_completion_20260714"
PAPER_SEEDS = (
    123,
    456,
    789,
    1337,
    4242,
    9001,
    10007,
    16180339,
    27182818,
    31415926,
)


@dataclass(frozen=True)
class FileSpec:
    source_root: str
    source_path: str
    destination: str


SNAPSHOT_FILES = (
    # Model comparisons and paired RBM evaluation.
    FileSpec("snapshot", "model_comparison/source_data.csv", "model_comparison/source_data.csv"),
    FileSpec(
        "snapshot",
        "model_comparison/tg2_paired_seedwise_nll.csv",
        "model_comparison/tg2_paired_seedwise_nll.csv",
    ),
    FileSpec(
        "snapshot",
        "model_comparison/tg2_paired_nll_summary.json",
        "model_comparison/tg2_paired_nll_summary.json",
    ),
    FileSpec(
        "snapshot",
        "rbm_per_sequence_scatter/RAPT1_rc5_per_sequence.csv",
        "rbm/per_sequence/RAPT1_rc5.csv",
    ),
    FileSpec(
        "snapshot",
        "rbm_per_sequence_scatter/RAPT3_rc5_per_sequence.csv",
        "rbm/per_sequence/RAPT3_rc5.csv",
    ),
    FileSpec(
        "snapshot",
        "rbm_per_sequence_scatter/RAPT4_rc5_per_sequence.csv",
        "rbm/per_sequence/RAPT4_rc5.csv",
    ),
    FileSpec("snapshot", "rbm_per_sequence_scatter/summary.csv", "rbm/per_sequence_summary.csv"),
    FileSpec("snapshot", "rbm_per_sequence_scatter/summary.json", "rbm/per_sequence_summary.json"),
    FileSpec(
        "snapshot",
        "rbm/RAPT1/aggregate/aggregate_summary.csv",
        "rbm/tg2_ten_seed/aggregate_summary.csv",
    ),
    FileSpec(
        "snapshot",
        "rbm/RAPT1/aggregate/aggregate_summary.json",
        "rbm/tg2_ten_seed/aggregate_summary.json",
    ),
    FileSpec(
        "snapshot",
        "rbm/RAPT1/aggregate/per_sequence_combined.csv",
        "rbm/tg2_ten_seed/per_sequence_combined.csv",
    ),
    FileSpec(
        "snapshot",
        "rbm/RAPT1/aggregate/seedwise_summary.csv",
        "rbm/tg2_ten_seed/seedwise_summary.csv",
    ),
    FileSpec(
        "snapshot",
        "rbm/RAPT1/aggregate/threshold_seedwise.csv",
        "rbm/tg2_ten_seed/threshold_seedwise.csv",
    ),
    FileSpec("snapshot", "rbm_ais_precision/comparison.csv", "rbm/ais_precision_comparison.csv"),
    FileSpec("snapshot", "rbm_ais_precision/comparison.json", "rbm/ais_precision_comparison.json"),
    # Uniform ten-seed PCD-DCA retraining and higher-precision AIS checks.
    *tuple(
        spec
        for dataset in ("RAPT1", "RAPT3", "RAPT4")
        for spec in (
            FileSpec("snapshot", f"dca/{dataset}/aggregate.json", f"dca/{dataset}/aggregate.json"),
            FileSpec(
                "snapshot",
                f"dca/{dataset}/nll_source_data_long.csv",
                f"dca/{dataset}/nll_source_data_long.csv",
            ),
            FileSpec(
                "snapshot",
                f"dca/{dataset}/reconstruction_source_data_long.csv",
                f"dca/{dataset}/reconstruction_source_data_long.csv",
            ),
            FileSpec(
                "snapshot", f"dca/{dataset}/seed_summary.csv", f"dca/{dataset}/seed_summary.csv"
            ),
        )
    ),
    FileSpec("snapshot", "dca_ais_precision/dataset_summary.csv", "dca/ais_precision_summary.csv"),
    FileSpec(
        "snapshot", "dca_ais_precision/dataset_summary.json", "dca/ais_precision_summary.json"
    ),
    FileSpec("snapshot", "dca_ais_precision/seedwise.csv", "dca/ais_precision_seedwise.csv"),
    FileSpec(
        "snapshot",
        "dca/RAPT3/partial_correlation/partial_correlation_per_seed.csv",
        "dca/RAPT3/partial_correlation/per_seed.csv",
    ),
    FileSpec(
        "snapshot",
        "dca/RAPT3/partial_correlation/partial_correlation_source_data.csv",
        "dca/RAPT3/partial_correlation/per_sequence.csv",
    ),
    FileSpec(
        "snapshot",
        "dca/RAPT3/partial_correlation/partial_correlation_summary.json",
        "dca/RAPT3/partial_correlation/summary.json",
    ),
    # Read-count threshold sensitivity.
    FileSpec(
        "snapshot",
        "threshold_sensitivity/representative/per_sequence_long.csv",
        "threshold/representative_per_sequence.csv",
    ),
    FileSpec(
        "snapshot",
        "threshold_sensitivity/representative/threshold_statistics.csv",
        "threshold/representative_statistics.csv",
    ),
    FileSpec(
        "snapshot",
        "threshold_sensitivity/tg2_across_seeds/threshold_seedwise.csv",
        "threshold/tg2_ten_seed_seedwise.csv",
    ),
    FileSpec(
        "snapshot",
        "threshold_sensitivity/tg2_across_seeds/threshold_statistics.csv",
        "threshold/tg2_ten_seed_statistics.csv",
    ),
    # Candidate novelty and objective rescoring.
    FileSpec("snapshot", "distance/dataset_summary.csv", "distance/dataset_summary.csv"),
    FileSpec("snapshot", "distance/measured_candidates.csv", "distance/measured_candidates.csv"),
    FileSpec("snapshot", "distance/objective_audit.csv", "distance/objective_rescoring.csv"),
    FileSpec("snapshot", "distance/top1000_distances.csv", "distance/top1000_candidates.csv"),
    # Capacity/data-matching baselines and partial correlations.
    FileSpec(
        "snapshot", "fairness/checkpoint_metric_summary.csv", "fairness/checkpoint_metrics.csv"
    ),
    FileSpec("snapshot", "fairness/pairwise_comparisons.csv", "fairness/pairwise_comparisons.csv"),
    FileSpec(
        "snapshot",
        "fairness/partial_correlation_source_data.csv",
        "fairness/partial_correlation_source_data.csv",
    ),
    FileSpec(
        "snapshot",
        "fairness/partial_correlation_summary.csv",
        "fairness/partial_correlation_summary.csv",
    ),
    FileSpec("snapshot", "fairness/per_sequence_metrics.csv", "fairness/per_sequence_metrics.csv"),
    # SPR measurements and analyses.
    FileSpec("snapshot", "spr/spr_source_data.csv", "spr/spr_measurements.csv"),
    FileSpec(
        "snapshot",
        "spr_relationships/candidate_source_data.csv",
        "spr/candidate_source_data.csv",
    ),
    FileSpec(
        "snapshot",
        "spr_relationships/objective_response_correlations.csv",
        "spr/objective_response_correlations.csv",
    ),
    FileSpec(
        "snapshot",
        "spr_relationships/integrin_positive_match_sensitivity.csv",
        "spr/integrin_positive_match_sensitivity.csv",
    ),
    # Canonical solver aggregate.  Raw 280-seed run directories, smoke runs,
    # and duplicated JSON payloads are intentionally excluded.
    FileSpec("snapshot", "solver_280_aggregate/rank_curves.csv", "solver/rank_curves.csv"),
    FileSpec("snapshot", "solver_280_aggregate/rank_summary.csv", "solver/rank_summary.csv"),
    FileSpec(
        "snapshot", "solver_280_aggregate/seedwise_minimum.csv", "solver/seedwise_minimum.csv"
    ),
    FileSpec(
        "snapshot",
        "solver_280_aggregate/seedwise_minimum_summary.csv",
        "solver/seedwise_minimum_summary.csv",
    ),
    FileSpec("snapshot", "solver_280_aggregate/paired_wilcoxon.csv", "solver/paired_wilcoxon.csv"),
    FileSpec(
        "snapshot", "solver_280_aggregate/paired_wilcoxon.json", "solver/paired_wilcoxon.json"
    ),
    # Figure-level data.  The large value tables are retained because they
    # permit plots to be re-binned without re-running a trained model.
    FileSpec(
        "snapshot",
        "figure_source_audit/beta_schedules_from_checkpoints.csv",
        "figures/beta_schedules.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/energy_distribution_histograms.csv",
        "figures/energy_distribution_histograms.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/energy_distribution_values.csv",
        "figures/energy_distribution_values.csv",
    ),
    FileSpec("snapshot", "figure_source_audit/learning_curves.csv", "figures/learning_curves.csv"),
    FileSpec(
        "snapshot",
        "figure_source_audit/learning_curve_run_validation.csv",
        "figures/learning_curve_run_validation.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/integrin_motif_logo_weights.csv",
        "figures/integrin_motif_logo_weights.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/integrin_rbm_weights.csv",
        "figures/integrin_rbm_weights.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/integrin_visible_bias_by_position.csv",
        "figures/integrin_visible_bias_by_position.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/integrin_weight_distribution_summary.csv",
        "figures/integrin_weight_distribution_summary.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/integrin_weight_histogram.csv",
        "figures/integrin_weight_histogram.csv",
    ),
    FileSpec(
        "snapshot",
        "figure_source_audit/qubo_figure_parameters.json",
        "figures/qubo_figure_parameters.json",
    ),
    # Preprocessing values used by the supplementary plot and sequence tables.
    *tuple(
        FileSpec(
            "manuscript",
            f"inputs/enrichment__topk_vs_round_{dataset}.csv",
            f"preprocessing/enrichment_topk_{dataset}.csv",
        )
        for dataset in ("RAPT1", "RAPT3", "RAPT4")
    ),
)


NON_PUBLIC_BUNDLE_PATHS = frozenset(
    {
        "fairness/summary.json",
        "figures/beta_schedules_from_checkpoints.csv",
        "figures/figure_inventory.csv",
        "figures/figure_occurrences.csv",
        "model_comparison/legacy_values.json",
        "preprocessing/readcount_histogram_RAPT1.csv",
        "preprocessing/readcount_histogram_RAPT3.csv",
        "preprocessing/readcount_histogram_RAPT4.csv",
        "preprocessing/round_audit.csv",
        "preprocessing/summary.json",
        "spr/formula_checks.csv",
        "spr/measurement_summary.json",
        "spr/relationship_summary.json",
        "threshold/summary.json",
    }
)


README_TEXT = """# Publication source data

This directory contains the machine-readable values underlying the empirical
figures and tables in the RaptQA manuscript. The bundle covers all three
targets (Integrin alphaVbeta3, hFGF9, and TG2), including RBM and PCD-DCA
evaluations, threshold and distance analyses, SPR measurements, and the
canonical 280-seed solver benchmark.

`figure_table_source_map.csv` maps manuscript items to their data files.
`manifest.json` records the SHA-256 digest of every bundled file and its
canonical input. Full per-round count tables are available under
`selex_data/<dataset>/processed/counts/`, with a compact top-sequence view in
`preprocessing/top50_sequences_by_round.csv`.

`spr/spr_measurements.csv` contains all tabulated candidate-level SPR
measurements. `spr/sensorgram_provenance.json` identifies the selected
presentation deck and embedded Integrin and hFGF9 graphics; numeric sensorgram
time series are not included in this bundle.

`ablation/integrin_component_ablation_aggregates.csv` and
`ablation/integrin_l1sq_sensitivity_aggregates.csv` contain the manuscript's
ten-seed aggregate statistics. Seedwise rows are not part of this bundle.

To rebuild the bundle:

```bash
python scripts/analysis/build_publication_source_data.py \\
  --manuscript-root ../manuscript
```

To regenerate data-driven figure panels from this public bundle:

```bash
python scripts/analysis/render_publication_figures.py \\
  --source-data paper_results/source_data \\
  --output-dir reproduced_figures
```
"""


TABLE_SOURCES = (
    ("tab:energy_notation", "method_definition", ""),
    ("tab:framework_io", "method_definition", ""),
    ("tab:round_to_r_mapping", "method_definition", ""),
    (
        "tab:ais_sem",
        "empirical",
        "rbm/ais_precision_comparison.csv;dca/ais_precision_summary.csv",
    ),
    ("tab:hyperparams_pertarget", "method_definition", ""),
    ("tab:hyperparams_rbm", "method_definition", ""),
    ("tab:aux_eval_design", "empirical", "rbm/per_sequence_summary.csv"),
    (
        "tab:ablation_rapt3",
        "empirical",
        "ablation/integrin_component_ablation_aggregates.csv",
    ),
    (
        "tab:l1sq_sensitivity",
        "empirical",
        "ablation/integrin_l1sq_sensitivity_aggregates.csv",
    ),
    (
        "tab:baseline_fairness",
        "empirical",
        "fairness/checkpoint_metrics.csv;fairness/pairwise_comparisons.csv",
    ),
    (
        "tab:dca_comparison",
        "empirical",
        "model_comparison/source_data.csv;dca/RAPT3/partial_correlation/summary.json;"
        "dca/RAPT3/partial_correlation/per_seed.csv",
    ),
    (
        "tab:threshold_sensitivity",
        "empirical",
        "threshold/representative_statistics.csv;threshold/tg2_ten_seed_statistics.csv",
    ),
    (
        "tab:threshold_nll_performance",
        "empirical",
        "threshold/representative_statistics.csv;threshold/tg2_ten_seed_statistics.csv",
    ),
    (
        "tab:threshold_model_performance",
        "empirical",
        "threshold/representative_statistics.csv;threshold/tg2_ten_seed_statistics.csv",
    ),
    ("tab:spr_tg2_fixstars_supp", "empirical", "spr/candidate_source_data.csv"),
    ("tab:spr_tg2_sqbm_supp", "empirical", "spr/candidate_source_data.csv"),
    ("tab:solver_benchmark_protocol_supp", "method_definition", ""),
    ("tab:solver_rank_summary_supp", "empirical", "solver/rank_summary.csv"),
    (
        "tab:solver_paired_wilcoxon_supp",
        "empirical",
        "solver/paired_wilcoxon.csv;solver/seedwise_minimum.csv",
    ),
    ("tab:sqbm_ns_convergence_supp", "empirical", "solver/sampling_budget_minima.csv"),
    (
        "tab:spr_objective_response_correlation_supp",
        "empirical",
        "spr/objective_response_correlations.csv",
    ),
    ("tab:spr_rapt3_summary_supp", "empirical", "spr/candidate_source_data.csv"),
    ("tab:spr_rapt4_summary_supp", "empirical", "spr/candidate_source_data.csv"),
    (
        "tab:spr_tg2_sqbm_measurement_supp",
        "empirical",
        "spr/candidate_source_data.csv",
    ),
    ("tab:spr_cross_target_full_supp", "empirical", "spr/candidate_source_data.csv"),
    (
        "supplementary_top_sequence_tables",
        "empirical",
        "preprocessing/top50_sequences_by_round.csv",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _combined_sha256(paths: Iterable[Path], base: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        try:
            label = path.relative_to(base).as_posix()
        except ValueError:
            label = path.name
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _sanitize_paths(text: str, manuscript_root: Path, repository_root: Path) -> str:
    replacements = (
        (str(manuscript_root.resolve()) + "/", "manuscript://"),
        (str(repository_root.resolve()) + "/", "repository://"),
    )
    for old, new in replacements:
        text = text.replace(old, new)

    patterns = (
        (
            r"/(?:home/[^/]+|Users/[^/]+)/Work/AIST-RNA-annealer/RaptQA/source@([^:]+):",
            r"repository-history://\1/",
        ),
        (
            r"/(?:home/[^/]+|Users/[^/]+)/Work/AIST-RNA-annealer/RaptQA/manuscript/",
            "manuscript://",
        ),
        (
            r"/(?:home/[^/]+|Users/[^/]+)/Work/AIST-RNA-annealer/RaptQA/model-data/",
            "model-data://",
        ),
        (
            r"/(?:home/[^/]+|Users/[^/]+)/Work/AIST-RNA-annealer/RaptQA/source/",
            "repository://",
        ),
        (
            r"/(?:home/[^/]+|Users/[^/]+)/Work/AIST-RNA-annealer/RaptQA-run/",
            "training-run://",
        ),
        (
            r"/(?:home/[^/]+|Users/[^/]+)/Work/AIST-RNA-annealer/RaptQA-dev/",
            "development-repo://",
        ),
        (
            r"/(?:home/[^/]+|Users/[^/]+)/Work/AIST-RNA-annealer/ABCIQ-RaptQA/",
            "compute-artifact://",
        ),
        (r"/(?:home/[^/]+|Users/[^/]+)/", "workstation://"),
        (r"/tmp/", "temporary://"),
        (r"[A-Za-z]:\\Users\\[^\\]+\\", "workstation://"),
    )
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)
    return text


def _source_label(path: Path, manuscript_root: Path, repository_root: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(manuscript_root.resolve()):
        return resolved.relative_to(manuscript_root.resolve()).as_posix()
    if resolved.is_relative_to(repository_root.resolve()):
        relative = resolved.relative_to(repository_root.resolve()).as_posix()
        return f"repository://{relative}"
    raise ValueError(f"source is outside declared roots: {path}")


def _copy_curated_file(
    source: Path,
    destination: Path,
    manuscript_root: Path,
    repository_root: Path,
) -> bool:
    raw = source.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"curated input must be UTF-8 text: {source}") from exc
    sanitized = _sanitize_paths(text, manuscript_root, repository_root).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(sanitized)
    return sanitized != raw


_MODEL_COMPARISON_PROVENANCE = {
    "legacy_git_exact_primary_incomplete": {
        "source_status": "git_archived_aggregate",
        "source_locator": (
            "git:c9554af78:plot_model_comparison_summary.py "
            "(stored aggregate mean; SD not reported)"
        ),
        "uncertainty_status": "not_reported",
        "value_precision": "reported_4dp",
    },
    "legacy_figure_rounded_primary_missing": {
        "source_status": "figure_label_aggregate",
        "uncertainty_status": "not_reported",
    },
    "legacy_manuscript": {
        "source_status": "manuscript_reported_aggregate",
        "uncertainty_status": "reported_sample_sd",
    },
    "recovered_git": {
        "source_status": "git_archived_aggregate",
        "source_locator": "ten-seed aggregate preserved in Git history",
        "uncertainty_status": "sample_sd_from_archived_aggregate",
        "value_precision": "reported_4dp",
    },
}


def _normalize_model_comparison_provenance(path: Path) -> None:
    """Use neutral public provenance labels without changing numeric fields."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if fieldnames is None:
        raise ValueError(f"model-comparison source table has no header: {path}")

    for row in rows:
        original_status = row["source_status"]
        replacement = _MODEL_COMPARISON_PROVENANCE.get(original_status)
        if replacement is not None:
            row.update(replacement)
        if original_status == "legacy_manuscript":
            row["source_locator"] = (
                "tex/manuscript.tex:47 and tex/appendix.tex"
                if row["model"] == "multi_beta_rbm" and row["dataset"] == "RAPT3"
                else "ten-seed aggregate reported in the manuscript"
            )
            row["value_precision"] = row["value_precision"].replace("legacy_exact_", "reported_")

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _trim_qubo_figure_parameters(path: Path) -> None:
    """Keep only settings needed to reproduce the published QUBO panels."""

    parameters = json.loads(path.read_text(encoding="utf-8"))
    public_keys = (
        "TG2_baseline_line",
        "baseline_by_dataset",
        "distance_bins",
        "objective_bins",
    )
    missing = [key for key in public_keys if key not in parameters]
    if missing:
        raise ValueError(f"missing QUBO figure parameters in {path}: {missing}")
    path.write_text(
        json.dumps(
            {key: parameters[key] for key in public_keys},
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_sensorgram_provenance(repository_root: Path, destination: Path) -> tuple[Path, str]:
    """Write the public provenance record from the pinned extraction script."""

    script = repository_root / "scripts/manuscript_original/extract_experimental_figures.py"
    script_text = script.read_text(encoding="utf-8")
    tree = ast.parse(script_text, filename=str(script))
    assignments = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    try:
        deck_sha256 = ast.literal_eval(assignments["PPTX_SHA256"])
        sensorgram_node = assignments["SENSORGRAM_SOURCES"]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"pinned sensorgram metadata is missing from {script}") from exc
    if not isinstance(deck_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", deck_sha256):
        raise ValueError(f"invalid PPTX_SHA256 in {script}")
    if "260227 解析結果.pptx" not in script_text or not isinstance(sensorgram_node, ast.Dict):
        raise ValueError(f"unexpected selected sensorgram deck in {script}")

    graphics: list[dict[str, str]] = []
    for key_node, value_node in zip(sensorgram_node.keys, sensorgram_node.values, strict=True):
        figure_id = ast.literal_eval(key_node)
        if not isinstance(figure_id, str) or not isinstance(value_node, ast.Call):
            raise ValueError(f"unexpected SENSORGRAM_SOURCES entry in {script}")
        values = {keyword.arg: ast.literal_eval(keyword.value) for keyword in value_node.keywords}
        member = values.get("member")
        sha256 = values.get("sha256")
        if not isinstance(member, str) or not isinstance(sha256, str):
            raise ValueError(f"incomplete SENSORGRAM_SOURCES entry for {figure_id}")
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError(f"invalid embedded-graphic SHA-256 for {figure_id}")
        graphics.append({"figure_id": figure_id, "pptx_member": member, "sha256": sha256})

    payload = {
        "selected_measurement_deck": {
            "filename": "260227 解析結果.pptx",
            "sha256": deck_sha256,
        },
        "embedded_sensorgram_graphics": graphics,
        "extraction_script": {
            "path": "scripts/manuscript_original/extract_experimental_figures.py",
            "sha256": _sha256(script),
        },
        "numeric_sensorgram_time_series_included": False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return script, _sha256(script)


def _round_number(filename: str) -> int:
    match = re.search(r"-(\d+)R", filename)
    if match is None:
        raise ValueError(f"cannot determine SELEX round from {filename}")
    return int(match.group(1))


def _write_top_sequences(repository_root: Path, destination: Path) -> tuple[list[Path], str]:
    count_paths = sorted(repository_root.glob("selex_data/RAPT*/processed/counts/*.csv"))
    if not count_paths:
        raise FileNotFoundError("no released per-round count tables were found")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ("dataset", "round", "rank", "sequence", "read_count", "frequency")
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for path in count_paths:
            dataset = path.parts[-4]
            round_number = _round_number(path.name)
            with path.open("r", encoding="utf-8-sig", newline="") as source_handle:
                reader = csv.DictReader(source_handle)
                for rank, row in enumerate(reader, start=1):
                    if rank > 50:
                        break
                    writer.writerow(
                        {
                            "dataset": dataset,
                            "round": round_number,
                            "rank": rank,
                            "sequence": row["Aptamer_sequence"],
                            "read_count": row["read_counts"],
                            "frequency": row["Freq"],
                        }
                    )
    return count_paths, _combined_sha256(count_paths, repository_root)


def _write_sampling_budget_table(repository_root: Path, destination: Path) -> tuple[Path, str]:
    source = repository_root / "paper_results/source_inputs/solver_sampling_budget_minima.csv"
    expected_header = ("dataset", "method", "n_samples", "minimum_energy")
    expected_methods = {
        f"{method}_ns{n_samples}"
        for method in ("sqbm", "fujitsu_da", "fixstars")
        for n_samples in (1, 10, 100, 1000)
    }
    with source.open("r", encoding="utf-8-sig", newline="") as source_handle:
        reader = csv.DictReader(source_handle)
        if tuple(reader.fieldnames or ()) != expected_header:
            raise ValueError(f"unexpected sampling-budget header in {source}")
        rows = list(reader)
    if len(rows) != 3 * len(expected_methods):
        raise ValueError(f"expected 36 sampling-budget rows in {source}, found {len(rows)}")
    for dataset in ("RAPT1", "RAPT3", "RAPT4"):
        methods = {row["method"] for row in rows if row["dataset"] == dataset}
        if methods != expected_methods:
            raise ValueError(f"sampling-budget method set mismatch for {dataset}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return source, _sha256(source)


AGGREGATE_PROVENANCE_FIELDS = {
    "dataset": "RAPT3",
    "target": "Integrin alphaVbeta3",
    "n_training_seeds": "10",
    "nll_evaluation_set": "fixed_validation_final_round_read_count_ge_5",
    "gc_partial_n_sequences_per_seed": "60",
    "provenance_status": "exact_published_aggregate_transcribed_from_tex",
    "source_tex_path": "tex/appendix.tex",
    "seedwise_rows_included": "false",
}

ABLATION_AGGREGATES = (
    {
        "condition_id": "reference",
        "condition_label": "Reference model",
        "background_component": "learned",
        "negative_phase": "PCD-2",
        "lambda_sq": "1e-3",
        "nll_mean_nats_per_nt": "0.929",
        "nll_sd_sample": "0.012",
        "delta_nll_vs_reference_nats_per_nt": "0.000",
        "delta_nll_as_published": "---",
        "gc_partial_r_mean": "-0.556",
        "gc_partial_r_sd_sample": "0.022",
        "gc_partial_nominal_p_lt_0_05_seed_count": "10",
        "gc_partial_nominal_p_ge_0_05_seed_count": "0",
    },
    {
        "condition_id": "freeze_g",
        "condition_label": "freeze-G ((U,d,e)=0)",
        "background_component": "fixed_zero",
        "negative_phase": "PCD-2",
        "lambda_sq": "1e-3",
        "nll_mean_nats_per_nt": "0.990",
        "nll_sd_sample": "0.007",
        "delta_nll_vs_reference_nats_per_nt": "+0.061",
        "delta_nll_as_published": "+0.061",
        "gc_partial_r_mean": "-0.480",
        "gc_partial_r_sd_sample": "0.011",
        "gc_partial_nominal_p_lt_0_05_seed_count": "10",
        "gc_partial_nominal_p_ge_0_05_seed_count": "0",
    },
    {
        "condition_id": "minus_pcd",
        "condition_label": "-PCD (CD-2)",
        "background_component": "learned",
        "negative_phase": "CD-2",
        "lambda_sq": "1e-3",
        "nll_mean_nats_per_nt": "1.610",
        "nll_sd_sample": "0.022",
        "delta_nll_vs_reference_nats_per_nt": "+0.681",
        "delta_nll_as_published": "+0.681",
        "gc_partial_r_mean": "+0.039",
        "gc_partial_r_sd_sample": "0.169",
        "gc_partial_nominal_p_lt_0_05_seed_count": "2",
        "gc_partial_nominal_p_ge_0_05_seed_count": "8",
    },
)

L1SQ_AGGREGATES = (
    ("0", "false", "0.880", "0.018", "-0.049", "-0.049", "-0.492", "0.016"),
    ("1e-4", "false", "0.900", "0.021", "-0.029", "-0.029", "-0.498", "0.016"),
    ("3e-4", "false", "0.922", "0.009", "-0.007", "-0.007", "-0.506", "0.023"),
    ("1e-3", "true", "0.929", "0.012", "0.000", "---", "-0.556", "0.022"),
    ("3e-3", "false", "0.945", "0.004", "+0.016", "+0.016", "-0.544", "0.025"),
    ("1e-2", "false", "0.985", "0.006", "+0.056", "+0.056", "-0.381", "0.015"),
)

PUBLISHED_AGGREGATE_TEX_LITERALS = (
    r"\label{tab:ablation_rapt3}",
    r"Reference model（標準モデル） & $0.929 \pm 0.012$ & --- & $-0.556 \pm 0.022$",
    r"freeze-G（$(U,d,e)=0$） & $0.990 \pm 0.007$ & $+0.061$ & $-0.480 \pm 0.011$",
    r"$-$PCD（CD-2） & $1.610 \pm 0.022$ & $+0.681$ & $+0.039 \pm 0.169$",
    r"$-$PCD条件のGC偏相関は10シード中2シードのみで名目上$p < 0.05$",
    r"\label{tab:l1sq_sensitivity}",
    r"$0$           & $0.880 \pm 0.018$ & $-0.049$ & $-0.492 \pm 0.016$",
    r"$10^{-4}$     & $0.900 \pm 0.021$ & $-0.029$ & $-0.498 \pm 0.016$",
    r"$3\times 10^{-4}$ & $0.922 \pm 0.009$ & $-0.007$ & $-0.506 \pm 0.023$",
    r"$10^{-3}$（標準モデル） & $0.929 \pm 0.012$ & ---      & $-0.556 \pm 0.022$",
    r"$3\times 10^{-3}$ & $0.945 \pm 0.004$ & $+0.016$ & $-0.544 \pm 0.025$",
    r"$10^{-2}$     & $0.985 \pm 0.006$ & $+0.056$ & $-0.381 \pm 0.015$",
    r"全条件のGC偏相関は10シード全てで名目上$p < 0.05$であった。",
)


def _write_csv_rows(destination: Path, rows: list[dict[str, str]]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_published_aggregate_tables(
    manuscript_root: Path, output_root: Path
) -> tuple[Path, str, list[Path]]:
    appendix = manuscript_root / "tex/appendix.tex"
    appendix_text = appendix.read_text(encoding="utf-8")
    missing = [
        literal for literal in PUBLISHED_AGGREGATE_TEX_LITERALS if literal not in appendix_text
    ]
    if missing:
        raise ValueError(
            "published aggregate values have drifted from the transcription contract: "
            + repr(missing)
        )
    source_sha256 = _sha256(appendix)

    ablation_rows = []
    for aggregate in ABLATION_AGGREGATES:
        ablation_rows.append(
            {
                **AGGREGATE_PROVENANCE_FIELDS,
                **aggregate,
                "source_table_label": "tab:ablation_rapt3",
                "source_tex_sha256": source_sha256,
            }
        )
    ablation_path = output_root / "ablation/integrin_component_ablation_aggregates.csv"
    _write_csv_rows(ablation_path, ablation_rows)

    l1sq_rows = []
    for (
        lambda_sq,
        reference_setting,
        nll_mean,
        nll_sd,
        delta_nll,
        delta_as_published,
        gc_mean,
        gc_sd,
    ) in L1SQ_AGGREGATES:
        l1sq_rows.append(
            {
                **AGGREGATE_PROVENANCE_FIELDS,
                "lambda_sq": lambda_sq,
                "reference_setting": reference_setting,
                "nll_mean_nats_per_nt": nll_mean,
                "nll_sd_sample": nll_sd,
                "delta_nll_vs_reference_nats_per_nt": delta_nll,
                "delta_nll_as_published": delta_as_published,
                "gc_partial_r_mean": gc_mean,
                "gc_partial_r_sd_sample": gc_sd,
                "gc_partial_nominal_p_lt_0_05_seed_count": "10",
                "gc_partial_nominal_p_ge_0_05_seed_count": "0",
                "source_table_label": "tab:l1sq_sensitivity",
                "source_tex_sha256": source_sha256,
            }
        )
    l1sq_path = output_root / "ablation/integrin_l1sq_sensitivity_aggregates.csv"
    _write_csv_rows(l1sq_path, l1sq_rows)
    return appendix, source_sha256, [ablation_path, l1sq_path]


def _figure_source(figure_path: str) -> tuple[str, str, str]:
    name = Path(figure_path).name.lower()
    render = ""
    if name == "overview.png":
        return "conceptual", "", ""
    if "beta_schedule" in name:
        render = "beta-schedules"
        sources = "figures/beta_schedules.csv"
    elif "energy_hist" in name:
        render = "energy-distributions"
        sources = "figures/energy_distribution_histograms.csv"
    elif "g_rbm_stats" in name:
        render = "integrin-weights"
        sources = (
            "figures/integrin_weight_histogram.csv;"
            "figures/integrin_weight_distribution_summary.csv;"
            "figures/integrin_visible_bias_by_position.csv"
        )
    elif "learning_curves" in name:
        render = "learning-curves"
        sources = "figures/learning_curves.csv;figures/learning_curve_run_validation.csv"
    elif "model_comparison_summary" in name:
        render = "model-comparison"
        sources = "model_comparison/source_data.csv"
    elif "model_comp_" in name:
        render = "per-sequence"
        sources = (
            "rbm/per_sequence/RAPT1_rc5.csv;rbm/per_sequence/RAPT3_rc5.csv;"
            "rbm/per_sequence/RAPT4_rc5.csv"
        )
    elif "qubo_" in name:
        render = "qubo"
        sources = (
            "distance/top1000_candidates.csv;distance/dataset_summary.csv;"
            "figures/qubo_figure_parameters.json"
        )
    elif "rank_curve" in name:
        render = "solver-ranks"
        sources = "solver/rank_curves.csv;solver/rank_summary.csv"
    elif "unit0" in name and "logo" in name:
        render = "integrin-motifs"
        sources = "figures/integrin_motif_logo_weights.csv"
    elif name == "fig_spr_main.pdf":
        render = "spr"
        sources = "spr/candidate_source_data.csv;spr/objective_response_correlations.csv"
    elif "sensorgram" in name:
        return (
            "empirical",
            "spr/sensorgram_provenance.json;spr/spr_measurements.csv",
            "",
        )
    else:
        raise ValueError(f"no public source-data rule for {figure_path}")
    return "empirical", sources, render


def _figure_note(figure: dict[str, str]) -> str:
    name = Path(figure["figure_path"]).name.lower()
    if name == "overview.png":
        return "manual slide-1 PPTX export; conceptual figure, no empirical source data"
    if "sensorgram" in name:
        return "published sensorgram graphic; numeric time series are not included"
    return figure["machine_readable_source_status"]


def _write_figure_table_map(snapshot_root: Path, destination: Path) -> tuple[Path, str]:
    inventory = snapshot_root / "figure_source_audit/figure_inventory.csv"
    rows: list[dict[str, str]] = []
    with inventory.open("r", encoding="utf-8-sig", newline="") as handle:
        for figure in csv.DictReader(handle):
            requirement, source_data, render_key = _figure_source(figure["figure_path"])
            render_command = (
                "python scripts/analysis/render_publication_figures.py " f"--figures {render_key}"
                if render_key
                else ""
            )
            rows.append(
                {
                    "item_type": "figure",
                    "item_id": figure["figure_path"],
                    "source_requirement": requirement,
                    "source_data": source_data,
                    "render_command": render_command,
                    "note": _figure_note(figure),
                }
            )
    rows.append(
        {
            "item_type": "figure",
            "item_id": "fig:enrichment_topk_vs_round",
            "source_requirement": "empirical",
            "source_data": (
                "preprocessing/enrichment_topk_RAPT1.csv;"
                "preprocessing/enrichment_topk_RAPT3.csv;"
                "preprocessing/enrichment_topk_RAPT4.csv"
            ),
            "render_command": "",
            "note": "TeX-native supplementary plot",
        }
    )
    for table_id, requirement, sources in TABLE_SOURCES:
        rows.append(
            {
                "item_type": "table",
                "item_id": table_id,
                "source_requirement": requirement,
                "source_data": sources,
                "render_command": "",
                "note": "",
            }
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return inventory, _sha256(inventory)


def _generated_entry(
    root: Path,
    path: Path,
    source_path: str,
    source_sha256: str,
    transformations: list[str],
) -> dict[str, object]:
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "source": {"path": source_path, "sha256": source_sha256},
        "transformations": transformations,
    }


def _validate_bundle(root: Path) -> None:
    unexpected = sorted(
        relative for relative in NON_PUBLIC_BUNDLE_PATHS if (root / relative).exists()
    )
    if unexpected:
        raise ValueError(f"non-public analysis files found in source-data bundle: {unexpected}")

    forbidden = (b"/home/", b"/Users/", b"C:\\Users\\")
    for path in root.rglob("*"):
        if path.is_file() and path.name != "manifest.json":
            payload = path.read_bytes()
            if any(marker in payload for marker in forbidden):
                raise ValueError(f"private absolute path remains in {path}")

    with (root / "dca/ais_precision_seedwise.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    for dataset in ("RAPT1", "RAPT3", "RAPT4"):
        seeds = {int(row["training_seed"]) for row in rows if row["dataset"] == dataset}
        if seeds != set(PAPER_SEEDS):
            raise ValueError(f"DCA seed set mismatch for {dataset}: {sorted(seeds)}")

    with (root / "solver/seedwise_minimum.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        solver_rows = list(csv.DictReader(handle))
    if len(solver_rows) != 3 * 2 * 280:
        raise ValueError(f"expected 1680 solver seed rows, found {len(solver_rows)}")


def build_bundle(manuscript_root: Path, repository_root: Path, output_root: Path) -> None:
    manuscript_root = manuscript_root.resolve()
    repository_root = repository_root.resolve()
    snapshot_root = manuscript_root / "outputs" / SNAPSHOT_NAME
    if not snapshot_root.is_dir():
        raise FileNotFoundError(f"analysis snapshot not found: {snapshot_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    roots = {
        "snapshot": snapshot_root,
        "manuscript": manuscript_root,
        "repository": repository_root,
    }
    for spec in SNAPSHOT_FILES:
        source = roots[spec.source_root] / spec.source_path
        if not source.is_file():
            raise FileNotFoundError(f"required canonical source is missing: {source}")
        destination = output_root / spec.destination
        changed = _copy_curated_file(source, destination, manuscript_root, repository_root)
        transformations = ["workstation_path_aliases_only"] if changed else ["copied_byte_for_byte"]
        if spec.destination == "model_comparison/source_data.csv":
            _normalize_model_comparison_provenance(destination)
            transformations = [
                *(["workstation_path_aliases"] if changed else []),
                "normalized_public_provenance_labels",
            ]
        elif spec.destination == "figures/qubo_figure_parameters.json":
            _trim_qubo_figure_parameters(destination)
            transformations = [
                *(["workstation_path_aliases"] if changed else []),
                "selected_reproduction_parameters",
            ]
        entries.append(
            _generated_entry(
                output_root,
                destination,
                _source_label(source, manuscript_root, repository_root),
                _sha256(source),
                transformations,
            )
        )

    appendix, appendix_sha, aggregate_paths = _write_published_aggregate_tables(
        manuscript_root, output_root
    )
    for aggregate_path in aggregate_paths:
        entries.append(
            _generated_entry(
                output_root,
                aggregate_path,
                _source_label(appendix, manuscript_root, repository_root),
                appendix_sha,
                [
                    "transcribed_exact_published_ten_seed_aggregate_values",
                    "verified_against_tex_literals",
                    "no_seedwise_rows_inferred",
                ],
            )
        )

    top_path = output_root / "preprocessing/top50_sequences_by_round.csv"
    count_sources, count_sha = _write_top_sequences(repository_root, top_path)
    entries.append(
        _generated_entry(
            output_root,
            top_path,
            "repository://selex_data/RAPT*/processed/counts/*.csv",
            count_sha,
            ["selected_first_50_rows_from_count_sorted_tables", f"inputs={len(count_sources)}"],
        )
    )

    budget_path = output_root / "solver/sampling_budget_minima.csv"
    budget_source, budget_sha = _write_sampling_budget_table(repository_root, budget_path)
    entries.append(
        _generated_entry(
            output_root,
            budget_path,
            _source_label(budget_source, manuscript_root, repository_root),
            budget_sha,
            ["copied_byte_for_byte", "validated_sampling_budget_grid"],
        )
    )

    sensorgram_path = output_root / "spr/sensorgram_provenance.json"
    sensorgram_source, sensorgram_sha = _write_sensorgram_provenance(
        repository_root, sensorgram_path
    )
    entries.append(
        _generated_entry(
            output_root,
            sensorgram_path,
            _source_label(sensorgram_source, manuscript_root, repository_root),
            sensorgram_sha,
            ["selected_pinned_sensorgram_provenance"],
        )
    )

    mapping_path = output_root / "figure_table_source_map.csv"
    mapping_source, mapping_sha = _write_figure_table_map(snapshot_root, mapping_path)
    entries.append(
        _generated_entry(
            output_root,
            mapping_path,
            _source_label(mapping_source, manuscript_root, repository_root),
            mapping_sha,
            ["mapped_manuscript_items_to_curated_public_files"],
        )
    )

    readme_path = output_root / "README.md"
    readme_path.write_text(README_TEXT, encoding="utf-8")
    script_path = Path(__file__).resolve()
    entries.append(
        _generated_entry(
            output_root,
            readme_path,
            "repository://scripts/analysis/build_publication_source_data.py",
            _sha256(script_path),
            ["generated_documentation"],
        )
    )

    _validate_bundle(output_root)
    manifest = {
        "schema_version": 1,
        "bundle_version": "1.0.0",
        "source_snapshot": SNAPSHOT_NAME,
        "generated_by": "scripts/analysis/build_publication_source_data.py",
        "selection_policy": {
            "included": "scientific source data used by manuscript figures and tables",
            "path_policy": "workstation prefixes replaced; original input SHA-256 retained",
        },
        "paper_training_seeds": list(PAPER_SEEDS),
        "files": sorted(entries, key=lambda entry: str(entry["path"])),
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in root.rglob("*")
        if path.is_file()
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manuscript-root",
        type=Path,
        default=repository_root.parent / "manuscript",
        help="Manuscript repository containing outputs/analysis_completion_20260714",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root / "paper_results/source_data",
        help="Destination for the curated bundle",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Build in a temporary directory and fail if committed output differs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repository_root = Path(__file__).resolve().parents[2]
    output_root = args.output_dir.resolve()
    if output_root == repository_root or repository_root not in output_root.parents:
        raise ValueError("output directory must be a child of the source repository")

    if args.check:
        if not output_root.is_dir():
            raise FileNotFoundError(f"bundle does not exist: {output_root}")
        with tempfile.TemporaryDirectory(prefix="raptqa-source-data-") as temporary:
            rebuilt = Path(temporary) / "source_data"
            build_bundle(args.manuscript_root, repository_root, rebuilt)
            expected = _tree_hashes(output_root)
            actual = _tree_hashes(rebuilt)
            if expected != actual:
                missing = sorted(set(actual) - set(expected))
                extra = sorted(set(expected) - set(actual))
                changed = sorted(
                    path for path in set(expected) & set(actual) if expected[path] != actual[path]
                )
                print(f"missing={missing}\nextra={extra}\nchanged={changed}", file=sys.stderr)
                return 1
        print(f"Publication source-data bundle is current: {output_root}")
        return 0

    temporary = output_root.parent / f".{output_root.name}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    build_bundle(args.manuscript_root, repository_root, temporary)
    if output_root.exists():
        shutil.rmtree(output_root)
    temporary.rename(output_root)
    print(f"Wrote publication source-data bundle: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
