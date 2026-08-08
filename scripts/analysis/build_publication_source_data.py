#!/usr/bin/env python3
"""Build the curated source-data bundle for the RaptQA manuscript.

The script selects the scientific outputs needed to reproduce manuscript
figures and tables from the analysis snapshot and normalizes local paths for
the public repository.

Numeric fields are never parsed and re-serialized for copied CSV/JSON inputs.
Only workstation path prefixes and selected provenance labels are normalized.
The reported numeric strings therefore remain identical to their canonical
inputs. Integrin preprocessing, DCA, fairness, and ablation outputs are
validated against their complete 36-nt computational contracts before they
enter the bundle.
"""

from __future__ import annotations

import argparse
import ast
import bz2
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
from typing import Iterable

import numpy as np
from scipy.stats import pearsonr, rankdata, t as student_t, wilcoxon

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
INTEGRIN_ABLATION_CONDITIONS = (
    "reference",
    "freeze_g",
    "cd2",
    "l1sq_0",
    "l1sq_1e-4",
    "l1sq_3e-4",
    "l1sq_3e-3",
    "l1sq_1e-2",
)
INTEGRIN_PARTIAL_N = 61
INTEGRIN_PARTIAL_DF = 58
INTEGRIN_NLL_N = 69
INTEGRIN_DCA_PARTIAL_R_MEAN = -0.5087395595842426
INTEGRIN_DCA_PARTIAL_R_SD_SAMPLE = 0.0020136313610938255
INTEGRIN_SPLIT_SHA256 = "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"
INTEGRIN_FORWARD_ANCHOR_DNA = "AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
INTEGRIN_REVERSE_ANCHOR_DNA = "TATGTGCGCATACATGGATCCTC"
INTEGRIN_FORWARD_ANCHOR_RNA = "AAUACGACUCACUAUAGGGAGAACUUCGACCAGAAG"
INTEGRIN_REVERSE_ANCHOR_RNA = "UAUGUGCGCAUACAUGGAUCCUC"
INTEGRIN_FORWARD_FILTERING_MOTIF_DNA_REPORTED_37NT = f"T{INTEGRIN_FORWARD_ANCHOR_DNA}"
INTEGRIN_FORWARD_ANCHOR_MATCH = "exact substring anywhere in read; upstream bases unconstrained"
INTEGRIN_STUDY_ACCESSION = "DRA009384"
INTEGRIN_ROUND_RUN_ACCESSIONS = {
    3: "DRR201870",
    4: "DRR201871",
    5: "DRR201872",
    6: "DRR201873",
}
PARTIAL_COHORT_FIELDS = (
    "sequence",
    "read_count_previous",
    "read_count_final",
    "frequency_previous",
    "frequency_final",
    "enrichment",
    "log10_enrichment",
    "gc_fraction",
)
NLL_COHORT_FIELDS = (
    "dataset_index",
    "sequence_id",
    "sequence",
    "final_round_read_count",
    "beta_index",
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

INTEGRIN_DCA_FILES = (
    FileSpec(
        "integrin_dca",
        "partial_correlation_per_seed.csv",
        "dca/RAPT3/partial_correlation/per_seed.csv",
    ),
    FileSpec(
        "integrin_dca",
        "partial_correlation_source_data.csv",
        "dca/RAPT3/partial_correlation/per_sequence.csv",
    ),
    FileSpec(
        "integrin_dca",
        "partial_correlation_summary.json",
        "dca/RAPT3/partial_correlation/summary.json",
    ),
)

INTEGRIN_FAIRNESS_FILES = (
    FileSpec(
        "integrin_fairness",
        "checkpoint_metric_summary.csv",
        "fairness/checkpoint_metrics.csv",
    ),
    FileSpec(
        "integrin_fairness",
        "pairwise_comparisons.csv",
        "fairness/pairwise_comparisons.csv",
    ),
    FileSpec(
        "integrin_fairness",
        "partial_correlation_source_data.csv",
        "fairness/partial_correlation_source_data.csv",
    ),
    FileSpec(
        "integrin_fairness",
        "partial_correlation_summary.csv",
        "fairness/partial_correlation_summary.csv",
    ),
    FileSpec(
        "integrin_fairness",
        "per_sequence_metrics.csv",
        "fairness/per_sequence_metrics.csv",
    ),
)

INTEGRIN_ABLATION_FILES = (
    FileSpec(
        "integrin_ablation",
        "condition_aggregate.csv",
        "ablation/evaluator/condition_aggregate.csv",
    ),
    FileSpec(
        "integrin_ablation",
        "condition_aggregate.json",
        "ablation/evaluator/condition_aggregate.json",
    ),
    FileSpec(
        "integrin_ablation",
        "per_seed.csv",
        "ablation/evaluator/per_seed.csv",
    ),
    FileSpec(
        "integrin_ablation",
        "partial_correlation_per_sequence.csv",
        "ablation/evaluator/partial_correlation_per_sequence.csv",
    ),
    FileSpec(
        "integrin_ablation",
        "nll_per_sequence.csv",
        "ablation/evaluator/nll_per_sequence.csv",
    ),
    FileSpec("integrin_ablation", "manifest.json", "ablation/evaluator/manifest.json"),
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
targets (Integrin αVβ3, hFGF9, and TG2), including evaluations of restricted
Boltzmann machines (RBMs) and direct coupling analysis (DCA) models trained by
persistent contrastive divergence (PCD), threshold and distance analyses,
surface plasmon resonance (SPR) measurements, and the 280-seed solver comparison
reported in the manuscript.

`figure_table_source_map.csv` maps manuscript items to their data files.
`manifest.json` records the SHA-256 digest of every bundled file and the source
record used to assemble it. Full per-round count tables are available under
`selex_data/<dataset>/processed/counts/`, with a compact top-sequence view in
`preprocessing/top50_sequences_by_round.csv`.

Three model-comparison results are available only as ten-seed means and sample
standard deviations because their individual seed values were not retained.
`model_comparison/aggregate_only_values.json` records these summaries, their
reported precision, and the archived source record used during bundle
assembly.

`spr/spr_measurements.csv` contains all tabulated candidate-level SPR
measurements. `spr/sensorgram_provenance.json` identifies the selected
presentation deck and embedded TG2, Integrin, and hFGF9 graphics; numeric
sensorgram time series are not included in this bundle.

`ablation/integrin_component_ablation_aggregates.csv` and
`ablation/integrin_l1sq_sensitivity_aggregates.csv` come from the same
8-condition × 10-seed evaluation. Complete aggregate and seed-level outputs,
including the n=61 partial-correlation and n=69 negative log-likelihood (NLL)
analyses, are retained under `ablation/evaluator/`.

`preprocessing/RAPT3_36nt_contract.json` records the 36-nt forward extraction
motif, which is the suffix of the reported 37-nt filtering motif and is used to
locate the 40-nt variable region. `preprocessing/RAPT3_36nt_qc_by_round.csv`
contains the R3–R6 filtering counts and the unweighted mean GC fraction across
unique 40-nt sequences.

## Maintainer-only bundle assembly

Rebuilding the complete bundle requires maintainer-side analysis outputs that
are not included in this repository. A public clone can inspect the released
tables, verify their checksums with
`(cd paper_results && sha256sum -c SHA256SUMS.txt)`, and run the figure renderer
described below.

Maintainers can assemble the bundle with:

```bash
python scripts/analysis/build_publication_source_data.py \\
  --manuscript-root ../manuscript \\
  --snapshot-root ../manuscript/outputs/analysis_completion_20260714 \\
  --integrin-dca-root <recompute-root>/dca_partial_correlation \\
  --integrin-fairness-root <recompute-root>/fairness \\
  --integrin-ablation-root <recompute-root>/ablation_l1_evaluation \\
  --integrin-preprocessing-root <recompute-root>/preprocessing_qc
```

Author-owned source-data artifacts are provided under the repository's
`DATA_LICENSE.md`; third-party data and solver-service terms remain subject to
`THIRD_PARTY_LICENSES.md`. Include both notices when distributing this bundle
separately from the repository.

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
        "tab:round_summary_RAPT3",
        "empirical",
        "preprocessing/RAPT3_36nt_qc_by_round.csv",
    ),
    (
        "tab:filter_failures_RAPT3",
        "empirical",
        "preprocessing/RAPT3_36nt_qc_by_round.csv",
    ),
    (
        "tab:filtering_parameters_RAPT3",
        "method_definition",
        "preprocessing/RAPT3_36nt_contract.json",
    ),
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
        "ablation/integrin_component_ablation_aggregates.csv;"
        "ablation/evaluator/condition_aggregate.csv;ablation/evaluator/per_seed.csv;"
        "ablation/evaluator/partial_correlation_per_sequence.csv;"
        "ablation/evaluator/nll_per_sequence.csv",
    ),
    (
        "tab:l1sq_sensitivity",
        "empirical",
        "ablation/integrin_l1sq_sensitivity_aggregates.csv;"
        "ablation/evaluator/condition_aggregate.csv;ablation/evaluator/per_seed.csv;"
        "ablation/evaluator/partial_correlation_per_sequence.csv;"
        "ablation/evaluator/nll_per_sequence.csv",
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


def _sanitize_paths(
    text: str,
    manuscript_root: Path,
    repository_root: Path,
    declared_roots: dict[str, Path] | None = None,
) -> str:
    replacements = [
        (str(manuscript_root.resolve()) + "/", "manuscript://"),
        (str(repository_root.resolve()) + "/", "repository://"),
    ]
    if declared_roots is not None:
        replacements.extend(
            (str(root.resolve()) + "/", f"{label}://") for label, root in declared_roots.items()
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


def _source_label(
    path: Path,
    manuscript_root: Path,
    repository_root: Path,
    declared_roots: dict[str, Path] | None = None,
) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(manuscript_root.resolve()):
        return resolved.relative_to(manuscript_root.resolve()).as_posix()
    if resolved.is_relative_to(repository_root.resolve()):
        relative = resolved.relative_to(repository_root.resolve()).as_posix()
        return f"repository://{relative}"
    if declared_roots is not None:
        for label, root in declared_roots.items():
            resolved_root = root.resolve()
            if resolved.is_relative_to(resolved_root):
                relative = resolved.relative_to(resolved_root).as_posix()
                return f"{label}://{relative}"
    raise ValueError(f"source is outside declared roots: {path}")


def _copy_curated_file(
    source: Path,
    destination: Path,
    manuscript_root: Path,
    repository_root: Path,
    declared_roots: dict[str, Path] | None = None,
) -> bool:
    raw = source.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"curated input must be UTF-8 text: {source}") from exc
    sanitized = _sanitize_paths(
        text,
        manuscript_root,
        repository_root,
        declared_roots,
    ).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(sanitized)
    return sanitized != raw


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required canonical source is missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV source has no header: {path}")
        return list(reader)


def _require_columns(
    rows: list[dict[str, str]],
    required: Iterable[str],
    *,
    path: Path,
) -> None:
    if not rows:
        raise ValueError(f"CSV source has no data rows: {path}")
    missing = sorted(set(required) - set(rows[0]))
    if missing:
        raise ValueError(f"CSV source lacks required columns {missing}: {path}")


def _parse_int(row: dict[str, str], field: str, *, path: Path) -> int:
    try:
        value = int(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid integer {field!r} in {path}: {row.get(field)!r}") from exc
    return value


def _parse_bool(row: dict[str, str], field: str, *, path: Path) -> bool:
    value = row.get(field, "").strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"invalid boolean {field!r} in {path}: {row.get(field)!r}")


def _parse_float(row: dict[str, str], field: str, *, path: Path) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid numeric {field!r} in {path}: {row.get(field)!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite {field!r} in {path}: {row.get(field)!r}")
    return value


def _require_close(
    observed: float,
    expected: float,
    *,
    label: str,
    absolute_tolerance: float = 1e-14,
) -> None:
    if not math.isclose(
        observed,
        expected,
        rel_tol=0.0,
        abs_tol=absolute_tolerance,
    ):
        raise ValueError(f"{label} is {observed!r}, expected {expected!r}")


def _group_row_counts(
    rows: Iterable[dict[str, str]],
    fields: tuple[str, ...],
) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _group_rows(
    rows: Iterable[dict[str, str]],
    fields: tuple[str, ...],
) -> dict[tuple[str, ...], list[dict[str, str]]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        grouped.setdefault(key, []).append(row)
    return grouped


def _validate_rna_sequence(sequence: str, *, path: Path) -> None:
    if len(sequence) != 40 or set(sequence) - {"A", "C", "G", "U"}:
        raise ValueError(f"expected a 40-nt ACGU-only sequence in {path}: {sequence!r}")


def _validate_invariant_sequence_groups(
    rows: list[dict[str, str]],
    *,
    group_fields: tuple[str, ...],
    expected_keys: set[tuple[str, ...]],
    expected_n: int,
    invariant_fields: tuple[str, ...],
    path: Path,
) -> dict[tuple[str, ...], list[dict[str, str]]]:
    grouped = _group_rows(rows, group_fields)
    if set(grouped) != expected_keys:
        raise ValueError(f"{path.name} group set is incomplete")

    canonical: dict[str, tuple[str, ...]] | None = None
    for key, selected in grouped.items():
        if len(selected) != expected_n:
            raise ValueError(f"{path.name} group {key} must contain {expected_n} rows")
        sequences = [row["sequence"] for row in selected]
        if len(set(sequences)) != expected_n:
            raise ValueError(f"{path.name} group {key} contains duplicate sequences")
        for sequence in sequences:
            _validate_rna_sequence(sequence, path=path)
        cohort = {
            row["sequence"]: tuple(row[field] for field in invariant_fields) for row in selected
        }
        if canonical is None:
            canonical = cohort
        elif cohort != canonical:
            raise ValueError(f"{path.name} cohort columns vary across groups")
    return grouped


def _partial_pearson_statistics(
    score: Iterable[float],
    response: Iterable[float],
    control: Iterable[float],
) -> dict[str, float | int]:
    score_array = np.asarray(list(score), dtype=np.float64)
    response_array = np.asarray(list(response), dtype=np.float64)
    control_array = np.asarray(list(control), dtype=np.float64)
    if (
        score_array.ndim != 1
        or score_array.shape != response_array.shape
        or score_array.shape != control_array.shape
        or len(score_array) < 4
        or not np.isfinite(np.column_stack([score_array, response_array, control_array])).all()
    ):
        raise ValueError("partial-Pearson inputs must be equal finite one-dimensional arrays")

    raw = pearsonr(score_array, response_array)
    design = np.column_stack([np.ones(len(control_array)), control_array])
    residual_score = (
        score_array
        - design
        @ np.linalg.lstsq(
            design,
            score_array,
            rcond=None,
        )[0]
    )
    residual_response = (
        response_array
        - design
        @ np.linalg.lstsq(
            design,
            response_array,
            rcond=None,
        )[0]
    )
    partial_r = float(pearsonr(residual_score, residual_response).statistic)
    degrees_of_freedom = len(score_array) - 3
    if abs(partial_r) >= 1.0:
        partial_p = 0.0
    else:
        statistic = partial_r * math.sqrt(
            degrees_of_freedom / max(1.0 - partial_r * partial_r, np.finfo(float).tiny)
        )
        partial_p = float(2.0 * student_t.sf(abs(statistic), df=degrees_of_freedom))
    values = {
        "n": len(score_array),
        "degrees_of_freedom": degrees_of_freedom,
        "raw_r": float(raw.statistic),
        "raw_p": float(raw.pvalue),
        "partial_r": partial_r,
        "partial_p": partial_p,
    }
    if not all(
        math.isfinite(float(value))
        for name, value in values.items()
        if name not in {"n", "degrees_of_freedom"}
    ):
        raise ValueError("Pearson statistics are non-finite")
    return values


def _validate_partial_group_math(
    rows: list[dict[str, str]],
    *,
    score_field: str,
    path: Path,
) -> dict[str, float | int]:
    ordered = sorted(rows, key=lambda row: row["sequence"])
    scores: list[float] = []
    responses: list[float] = []
    controls: list[float] = []
    for row in ordered:
        sequence = row["sequence"]
        previous_count = _parse_int(row, "read_count_previous", path=path)
        final_count = _parse_int(row, "read_count_final", path=path)
        if previous_count < 5 or final_count < 5:
            raise ValueError(f"partial-correlation row violates RC>=5 in both rounds: {path}")
        previous_frequency = _parse_float(row, "frequency_previous", path=path)
        final_frequency = _parse_float(row, "frequency_final", path=path)
        enrichment = _parse_float(row, "enrichment", path=path)
        log_enrichment = _parse_float(row, "log10_enrichment", path=path)
        gc_fraction = _parse_float(row, "gc_fraction", path=path)
        if previous_frequency <= 0.0 or final_frequency <= 0.0:
            raise ValueError(f"partial-correlation frequencies must be positive: {path}")
        _require_close(
            enrichment,
            final_frequency / previous_frequency,
            label=f"{path.name} enrichment for {sequence}",
            absolute_tolerance=1e-12,
        )
        _require_close(
            log_enrichment,
            math.log10(enrichment),
            label=f"{path.name} log10 enrichment for {sequence}",
            absolute_tolerance=1e-12,
        )
        expected_gc = (sequence.count("G") + sequence.count("C")) / 40.0
        _require_close(
            gc_fraction,
            expected_gc,
            label=f"{path.name} GC fraction for {sequence}",
        )
        scores.append(_parse_float(row, score_field, path=path))
        responses.append(log_enrichment)
        controls.append(gc_fraction)
    return _partial_pearson_statistics(scores, responses, controls)


def _validate_nll_group_math(
    rows: list[dict[str, str]],
    *,
    path: Path,
    require_beta_index: bool = True,
) -> tuple[float, float]:
    if len(rows) != INTEGRIN_NLL_N:
        raise ValueError(f"{path.name} NLL group must contain {INTEGRIN_NLL_N} rows")
    values: list[float] = []
    for row in rows:
        _validate_rna_sequence(row["sequence"], path=path)
        if require_beta_index and _parse_int(row, "beta_index", path=path) != 3:
            raise ValueError(f"{path.name} NLL rows must use beta_index=3")
        if _parse_float(row, "final_round_read_count", path=path) < 5.0:
            raise ValueError(f"{path.name} NLL rows must have final-round read count >=5")
        values.append(_parse_float(row, "nll_nats_per_nt", path=path))
    return statistics.fmean(values), statistics.stdev(values)


def _paired_statistics(
    first: Iterable[float],
    second: Iterable[float],
) -> dict[str, float | int]:
    first_array = np.asarray(list(first), dtype=np.float64)
    second_array = np.asarray(list(second), dtype=np.float64)
    if (
        first_array.ndim != 1
        or first_array.shape != second_array.shape
        or len(first_array) == 0
        or not np.isfinite(np.column_stack([first_array, second_array])).all()
    ):
        raise ValueError("paired arrays must be equal, non-empty, and finite")
    difference = first_array - second_array
    nonzero = difference != 0
    if nonzero.any():
        test = wilcoxon(
            difference,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method="auto",
        )
        statistic = float(test.statistic)
        p_value = float(test.pvalue)
        ranks = rankdata(np.abs(difference[nonzero]), method="average")
        positive = float(ranks[difference[nonzero] > 0].sum())
        negative = float(ranks[difference[nonzero] < 0].sum())
        signed_rank_biserial = (positive - negative) / (positive + negative)
    else:
        statistic = 0.0
        p_value = 1.0
        signed_rank_biserial = 0.0
    n_value = len(difference)
    legacy_denominator = n_value * (n_value + 1) / 2.0
    return {
        "n": n_value,
        "first_mean": float(first_array.mean()),
        "second_mean": float(second_array.mean()),
        "mean_difference_first_minus_second": float(difference.mean()),
        "median_difference_first_minus_second": float(np.median(difference)),
        "first_lower_fraction": float(np.mean(difference < 0)),
        "wilcoxon_w_two_sided": statistic,
        "wilcoxon_p_two_sided": p_value,
        "rank_biserial_signed_first_minus_second": float(signed_rank_biserial),
        "rank_biserial_abs_legacy": float(abs(1.0 - 2.0 * statistic / legacy_denominator)),
        "n_zero_differences": int(np.sum(~nonzero)),
    }


def _load_json_mapping(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"required canonical source is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON source: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON source root must be an object: {path}")
    return payload


def _validate_manifest_outputs(
    manifest_path: Path,
    source_root: Path,
    required_names: Iterable[str],
) -> dict[str, object]:
    manifest = _load_json_mapping(manifest_path)
    raw_outputs = manifest.get("outputs")
    if isinstance(raw_outputs, dict):
        records = list(raw_outputs.values())
    elif isinstance(raw_outputs, list):
        records = raw_outputs
    else:
        raise ValueError(f"manifest outputs must be a mapping or list: {manifest_path}")

    output_records: list[tuple[Path, dict[str, object]]] = []
    for raw_record in records:
        if not isinstance(raw_record, dict):
            raise ValueError(f"invalid manifest output record: {manifest_path}")
        path_value = raw_record.get("path")
        if not isinstance(path_value, str):
            raise ValueError(f"manifest output path must be a string: {manifest_path}")
        output_records.append((Path(path_value).expanduser().resolve(), raw_record))

    for name in required_names:
        source = (source_root / name).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"required canonical source is missing: {source}")
        matching = [record for archived_path, record in output_records if archived_path == source]
        if len(matching) != 1:
            raise ValueError(
                f"manifest must bind required output {source} exactly once: {manifest_path}"
            )
        record = matching[0]
        if record.get("sha256") != _sha256(source):
            raise ValueError(f"manifest SHA-256 mismatch for {source}")
        if record.get("size_bytes") != source.stat().st_size:
            raise ValueError(f"manifest size mismatch for {source}")
    return manifest


def _validate_integrin_dca_outputs(root: Path) -> None:
    root = root.expanduser().resolve()
    summary_path = root / "partial_correlation_summary.json"
    per_seed_path = root / "partial_correlation_per_seed.csv"
    per_sequence_path = root / "partial_correlation_source_data.csv"
    summary = _load_json_mapping(summary_path)
    per_seed = _read_csv_rows(per_seed_path)
    per_sequence = _read_csv_rows(per_sequence_path)
    _require_columns(
        per_seed,
        (
            "training_seed",
            "checkpoint_sha256",
            "n_sequences",
            "raw_pearson_r",
            "raw_pearson_p",
            "gc_partial_pearson_r",
            "gc_partial_pearson_p_df_n_minus_3",
            "partial_test_degrees_of_freedom",
        ),
        path=per_seed_path,
    )
    _require_columns(
        per_sequence,
        (
            "training_seed",
            "checkpoint_sha256",
            *PARTIAL_COHORT_FIELDS,
            "fitness_energy_E",
        ),
        path=per_sequence_path,
    )

    if summary.get("n_training_seeds") != len(PAPER_SEEDS):
        raise ValueError("Integrin DCA summary must contain exactly 10 training seeds")
    if set(summary.get("training_seeds", [])) != set(PAPER_SEEDS):
        raise ValueError("Integrin DCA summary seed set does not match the paper seed set")
    if summary.get("n_sequences_per_seed") != INTEGRIN_PARTIAL_N:
        raise ValueError(f"Integrin DCA summary must use {INTEGRIN_PARTIAL_N} sequences per seed")
    enrichment = summary.get("enrichment_metadata")
    if not isinstance(enrichment, dict):
        raise ValueError("Integrin DCA summary lacks enrichment_metadata")
    if enrichment.get("n_test_sequences_both_rounds_at_threshold") != INTEGRIN_PARTIAL_N:
        raise ValueError(
            f"Integrin DCA enrichment cohort must contain {INTEGRIN_PARTIAL_N} sequences"
        )
    if enrichment.get("forward_primer") != INTEGRIN_FORWARD_ANCHOR_RNA:
        raise ValueError("Integrin DCA output does not use the canonical 36-nt forward anchor")
    provenance = summary.get("run_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Integrin DCA summary lacks run_provenance")
    contract = provenance.get("canonical_contract")
    if not isinstance(contract, dict):
        raise ValueError("Integrin DCA run provenance lacks canonical_contract")
    expected_contract = {
        "dataset": "RAPT3",
        "previous_round": 5,
        "final_round": 6,
        "sequence_length": 40,
        "rc_threshold_both_rounds": 5,
        "expected_n": INTEGRIN_PARTIAL_N,
        "split_sha256": INTEGRIN_SPLIT_SHA256,
    }
    for field, expected in expected_contract.items():
        if contract.get(field) != expected:
            raise ValueError(f"Integrin DCA canonical {field} is inconsistent")
    if set(contract.get("training_seeds", [])) != set(PAPER_SEEDS):
        raise ValueError("Integrin DCA canonical training seed set is inconsistent")
    primers = contract.get("primers")
    if not isinstance(primers, dict):
        raise ValueError("Integrin DCA canonical primers are missing")
    if primers.get("forward") != INTEGRIN_FORWARD_ANCHOR_RNA:
        raise ValueError("Integrin DCA provenance does not use the canonical 36-nt forward anchor")
    if primers.get("reverse") != INTEGRIN_REVERSE_ANCHOR_RNA:
        raise ValueError("Integrin DCA provenance does not use the canonical reverse anchor")

    if len(per_seed) != len(PAPER_SEEDS):
        raise ValueError(f"Integrin DCA per-seed table must contain 10 rows, found {len(per_seed)}")
    observed_seeds = {_parse_int(row, "training_seed", path=per_seed_path) for row in per_seed}
    if observed_seeds != set(PAPER_SEEDS):
        raise ValueError(f"Integrin DCA per-seed seed set mismatch: {sorted(observed_seeds)}")
    partial_values: list[float] = []
    checkpoint_by_seed: dict[str, str] = {}
    for row in per_seed:
        seed = row["training_seed"]
        if _parse_int(row, "n_sequences", path=per_seed_path) != INTEGRIN_PARTIAL_N:
            raise ValueError(
                f"Integrin DCA seed {seed} must contain {INTEGRIN_PARTIAL_N} sequences"
            )
        if (
            _parse_int(row, "partial_test_degrees_of_freedom", path=per_seed_path)
            != INTEGRIN_PARTIAL_DF
        ):
            raise ValueError(
                f"Integrin DCA seed {seed} must use {INTEGRIN_PARTIAL_DF} degrees of freedom"
            )
        partial_values.append(_parse_float(row, "gc_partial_pearson_r", path=per_seed_path))
        checkpoint_by_seed[seed] = row["checkpoint_sha256"]

    mean = statistics.fmean(partial_values)
    sample_sd = statistics.stdev(partial_values)
    _require_close(
        mean,
        INTEGRIN_DCA_PARTIAL_R_MEAN,
        label="Integrin DCA partial-correlation mean",
    )
    _require_close(
        sample_sd,
        INTEGRIN_DCA_PARTIAL_R_SD_SAMPLE,
        label="Integrin DCA partial-correlation sample SD",
    )
    _require_close(
        float(summary.get("gc_partial_pearson_r_mean", math.nan)),
        mean,
        label="Integrin DCA summary mean",
    )
    _require_close(
        float(summary.get("gc_partial_pearson_r_sd_sample_ddof1", math.nan)),
        sample_sd,
        label="Integrin DCA summary sample SD",
    )
    summary_per_seed = summary.get("per_seed")
    if not isinstance(summary_per_seed, list) or len(summary_per_seed) != len(PAPER_SEEDS):
        raise ValueError("Integrin DCA summary must archive all ten per-seed rows")
    summary_by_seed = {
        int(row.get("training_seed")): row
        for row in summary_per_seed
        if isinstance(row, dict) and row.get("training_seed") is not None
    }
    if set(summary_by_seed) != set(PAPER_SEEDS):
        raise ValueError("Integrin DCA summary per-seed set is incomplete")
    for row in per_seed:
        seed = int(row["training_seed"])
        summary_row = summary_by_seed[seed]
        if (
            summary_row.get("checkpoint_sha256") != row["checkpoint_sha256"]
            or summary_row.get("n_sequences") != INTEGRIN_PARTIAL_N
            or summary_row.get("partial_test_degrees_of_freedom") != INTEGRIN_PARTIAL_DF
        ):
            raise ValueError(f"Integrin DCA summary row for seed {seed} is inconsistent")
        for field in (
            "raw_pearson_r",
            "raw_pearson_p",
            "gc_partial_pearson_r",
            "gc_partial_pearson_p_df_n_minus_3",
        ):
            value = summary_row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Integrin DCA summary {field} for seed {seed} is invalid")
            _require_close(
                float(value),
                _parse_float(row, field, path=per_seed_path),
                label=f"Integrin DCA summary {field} for seed {seed}",
            )

    expected_keys = {(str(seed),) for seed in PAPER_SEEDS}
    groups = _validate_invariant_sequence_groups(
        per_sequence,
        group_fields=("training_seed",),
        expected_keys=expected_keys,
        expected_n=INTEGRIN_PARTIAL_N,
        invariant_fields=PARTIAL_COHORT_FIELDS,
        path=per_sequence_path,
    )
    for row in per_sequence:
        if row["checkpoint_sha256"] != checkpoint_by_seed[row["training_seed"]]:
            raise ValueError(
                "Integrin DCA per-sequence checkpoint hash differs from its per-seed row"
            )
    per_seed_by_seed = {row["training_seed"]: row for row in per_seed}
    for key, selected in groups.items():
        seed = key[0]
        statistics_row = _validate_partial_group_math(
            selected,
            score_field="fitness_energy_E",
            path=per_sequence_path,
        )
        archived = per_seed_by_seed[seed]
        expected_statistics = {
            "n_sequences": statistics_row["n"],
            "partial_test_degrees_of_freedom": statistics_row["degrees_of_freedom"],
        }
        for field, expected in expected_statistics.items():
            if _parse_int(archived, field, path=per_seed_path) != expected:
                raise ValueError(f"Integrin DCA seed {seed} {field} is inconsistent")
        numeric_statistics = {
            "raw_pearson_r": statistics_row["raw_r"],
            "raw_pearson_p": statistics_row["raw_p"],
            "gc_partial_pearson_r": statistics_row["partial_r"],
            "gc_partial_pearson_p_df_n_minus_3": statistics_row["partial_p"],
        }
        for field, expected in numeric_statistics.items():
            _require_close(
                _parse_float(archived, field, path=per_seed_path),
                float(expected),
                label=f"Integrin DCA seed {seed} {field}",
                absolute_tolerance=1e-7,
            )


def _validate_integrin_fairness_outputs(root: Path) -> None:
    root = root.expanduser().resolve()
    required_names = (
        "checkpoint_metric_summary.csv",
        "pairwise_comparisons.csv",
        "partial_correlation_source_data.csv",
        "partial_correlation_summary.csv",
        "per_sequence_metrics.csv",
        "summary.json",
    )
    manifest = _validate_manifest_outputs(root / "manifest.json", root, required_names)
    if manifest.get("schema_version") != 1:
        raise ValueError("Integrin fairness manifest schema_version must be 1")
    if manifest.get("evaluation_only") is not True:
        raise ValueError("Integrin fairness artifact must be evaluation-only")
    if manifest.get("checkpoint_parameters_updated") is not False:
        raise ValueError("Integrin fairness evaluation must not update checkpoint parameters")
    protocol = manifest.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Integrin fairness manifest lacks protocol")
    fixed_split = protocol.get("fixed_split")
    if (
        not isinstance(fixed_split, dict)
        or fixed_split.get("exact_partition") is not True
        or fixed_split.get("split_sha256") != INTEGRIN_SPLIT_SHA256
    ):
        raise ValueError("Integrin fairness manifest does not use the canonical fixed split")
    inputs = manifest.get("inputs")
    split_input = inputs.get("split") if isinstance(inputs, dict) else None
    if not isinstance(split_input, dict) or split_input.get("sha256") != INTEGRIN_SPLIT_SHA256:
        raise ValueError("Integrin fairness input split provenance is not canonical")
    expected_protocol_sizes = {
        "partial_correlation": INTEGRIN_PARTIAL_N,
        "nll": INTEGRIN_NLL_N,
        "reconstruction": 200,
    }
    for section, expected_n in expected_protocol_sizes.items():
        payload = protocol.get(section)
        if not isinstance(payload, dict) or payload.get("n") != expected_n:
            raise ValueError(
                f"Integrin fairness {section} cohort must contain {expected_n} sequences"
            )

    expected_conditions = {
        "multi_beta",
        "single_r6_h160",
        "single_all_h160",
        "single_all_h320",
    }
    metric_path = root / "checkpoint_metric_summary.csv"
    metrics = _read_csv_rows(metric_path)
    _require_columns(
        metrics,
        (
            "condition_id",
            "checkpoint_sha256",
            "top200_re_n",
            "top200_re_mean_hamming_per_nt",
            "rc5_re_n",
            "rc5_re_mean_hamming_per_nt",
            "rc5_nll_n",
            "rc5_nll_mean_nats_per_nt",
            "partial_n",
            "gc_partial_pearson_r",
            "gc_partial_pearson_p",
        ),
        path=metric_path,
    )
    if len(metrics) != len(expected_conditions):
        raise ValueError("Integrin fairness checkpoint summary must contain four conditions")
    if {row["condition_id"] for row in metrics} != expected_conditions:
        raise ValueError("Integrin fairness condition set is not canonical")
    metrics_by_condition = {row["condition_id"]: row for row in metrics}
    for row in metrics:
        condition = row["condition_id"]
        expected = {
            "top200_re_n": 200,
            "rc5_re_n": INTEGRIN_NLL_N,
            "rc5_nll_n": INTEGRIN_NLL_N,
            "partial_n": INTEGRIN_PARTIAL_N,
        }
        for field, expected_n in expected.items():
            if _parse_int(row, field, path=metric_path) != expected_n:
                raise ValueError(f"Integrin fairness {condition} {field} must be {expected_n}")

    partial_summary_path = root / "partial_correlation_summary.csv"
    partial_summary = _read_csv_rows(partial_summary_path)
    _require_columns(
        partial_summary,
        (
            "condition_id",
            "n",
            "raw_pearson_r",
            "raw_pearson_p",
            "gc_partial_pearson_r",
            "gc_partial_pearson_p_df_n_minus_3",
            "degrees_of_freedom",
        ),
        path=partial_summary_path,
    )
    if {row["condition_id"] for row in partial_summary} != expected_conditions:
        raise ValueError("Integrin fairness partial-correlation conditions are incomplete")
    for row in partial_summary:
        condition = row["condition_id"]
        if _parse_int(row, "n", path=partial_summary_path) != INTEGRIN_PARTIAL_N:
            raise ValueError(
                f"Integrin fairness partial correlation must use {INTEGRIN_PARTIAL_N} sequences"
            )
        if _parse_int(row, "degrees_of_freedom", path=partial_summary_path) != INTEGRIN_PARTIAL_DF:
            raise ValueError(
                f"Integrin fairness partial correlation must use df={INTEGRIN_PARTIAL_DF}"
            )
        _require_close(
            _parse_float(
                row,
                "gc_partial_pearson_r",
                path=partial_summary_path,
            ),
            _parse_float(
                metrics_by_condition[condition],
                "gc_partial_pearson_r",
                path=metric_path,
            ),
            label=f"Integrin fairness {condition} partial-correlation r",
        )

    partial_source_path = root / "partial_correlation_source_data.csv"
    partial_source = _read_csv_rows(partial_source_path)
    _require_columns(
        partial_source,
        (
            "condition_id",
            "checkpoint_sha256",
            *PARTIAL_COHORT_FIELDS,
            "zero_temperature_design_score",
        ),
        path=partial_source_path,
    )
    expected_condition_keys = {(condition,) for condition in expected_conditions}
    partial_groups = _validate_invariant_sequence_groups(
        partial_source,
        group_fields=("condition_id",),
        expected_keys=expected_condition_keys,
        expected_n=INTEGRIN_PARTIAL_N,
        invariant_fields=PARTIAL_COHORT_FIELDS,
        path=partial_source_path,
    )
    for row in partial_source:
        if (
            row["checkpoint_sha256"]
            != metrics_by_condition[row["condition_id"]]["checkpoint_sha256"]
        ):
            raise ValueError(
                "Integrin fairness partial source checkpoint hash differs from its summary"
            )
    partial_summary_by_condition = {row["condition_id"]: row for row in partial_summary}
    for key, selected in partial_groups.items():
        condition = key[0]
        recomputed = _validate_partial_group_math(
            selected,
            score_field="zero_temperature_design_score",
            path=partial_source_path,
        )
        archived = partial_summary_by_condition[condition]
        integer_fields = {
            "n": recomputed["n"],
            "degrees_of_freedom": recomputed["degrees_of_freedom"],
        }
        for field, expected in integer_fields.items():
            if _parse_int(archived, field, path=partial_summary_path) != expected:
                raise ValueError(f"Integrin fairness {condition} partial {field} is inconsistent")
        numeric_fields = {
            "raw_pearson_r": recomputed["raw_r"],
            "raw_pearson_p": recomputed["raw_p"],
            "gc_partial_pearson_r": recomputed["partial_r"],
            "gc_partial_pearson_p_df_n_minus_3": recomputed["partial_p"],
        }
        for field, expected in numeric_fields.items():
            _require_close(
                _parse_float(archived, field, path=partial_summary_path),
                float(expected),
                label=f"Integrin fairness {condition} {field}",
                absolute_tolerance=1e-12,
            )
        _require_close(
            _parse_float(
                metrics_by_condition[condition],
                "gc_partial_pearson_p",
                path=metric_path,
            ),
            float(recomputed["partial_p"]),
            label=f"Integrin fairness {condition} checkpoint-summary partial p",
            absolute_tolerance=1e-12,
        )

    per_sequence_path = root / "per_sequence_metrics.csv"
    per_sequence = _read_csv_rows(per_sequence_path)
    _require_columns(
        per_sequence,
        (
            "condition_id",
            "checkpoint_sha256",
            "dataset_index",
            "sequence_id",
            "sequence",
            "final_round_read_count",
            "final_round_rank",
            "in_top_200",
            "read_count_ge_5",
            "reconstruction_hamming_per_nt",
            "nll_nats_per_nt",
        ),
        path=per_sequence_path,
    )
    top_cohort_fields = (
        "dataset_index",
        "sequence_id",
        "sequence",
        "final_round_read_count",
        "final_round_rank",
        "in_top_200",
        "read_count_ge_5",
    )
    per_sequence_groups = _validate_invariant_sequence_groups(
        per_sequence,
        group_fields=("condition_id",),
        expected_keys=expected_condition_keys,
        expected_n=200,
        invariant_fields=top_cohort_fields,
        path=per_sequence_path,
    )
    summary_payload = _load_json_mapping(root / "summary.json")
    raw_condition_results = summary_payload.get("condition_results")
    if not isinstance(raw_condition_results, dict) or set(raw_condition_results) != {
        *expected_conditions
    }:
        raise ValueError("Integrin fairness summary.json condition set is incomplete")
    condition_results = raw_condition_results
    per_condition_values: dict[str, dict[str, dict[str, float]]] = {}
    for key, selected in per_sequence_groups.items():
        condition = key[0]
        if any(
            row["checkpoint_sha256"] != metrics_by_condition[condition]["checkpoint_sha256"]
            for row in selected
        ):
            raise ValueError(
                f"Integrin fairness {condition} per-sequence checkpoint hash is inconsistent"
            )
        if any(not _parse_bool(row, "in_top_200", path=per_sequence_path) for row in selected):
            raise ValueError(f"Integrin fairness {condition} contains a non-Top-200 row")
        for row in selected:
            expected_rc5 = (
                _parse_float(row, "final_round_read_count", path=per_sequence_path) >= 5.0
            )
            if _parse_bool(row, "read_count_ge_5", path=per_sequence_path) != expected_rc5:
                raise ValueError(f"Integrin fairness {condition} RC>=5 flag is inconsistent")
        rc5_rows = [
            row for row in selected if _parse_bool(row, "read_count_ge_5", path=per_sequence_path)
        ]
        nll_rows = [row for row in selected if row["nll_nats_per_nt"].strip()]
        if len(rc5_rows) != INTEGRIN_NLL_N or len(nll_rows) != INTEGRIN_NLL_N:
            raise ValueError(
                f"Integrin fairness {condition} must contain {INTEGRIN_NLL_N} RC>=5 NLL rows"
            )
        if {row["sequence"] for row in rc5_rows} != {row["sequence"] for row in nll_rows}:
            raise ValueError(f"Integrin fairness {condition} NLL rows differ from the RC>=5 cohort")
        nll_mean, nll_sd = _validate_nll_group_math(
            nll_rows,
            path=per_sequence_path,
            require_beta_index=False,
        )
        reconstruction = [
            _parse_float(
                row,
                "reconstruction_hamming_per_nt",
                path=per_sequence_path,
            )
            for row in selected
        ]
        rc5_reconstruction = [
            _parse_float(
                row,
                "reconstruction_hamming_per_nt",
                path=per_sequence_path,
            )
            for row in rc5_rows
        ]
        top_mean = statistics.fmean(reconstruction)
        top_sd = statistics.stdev(reconstruction)
        rc5_mean = statistics.fmean(rc5_reconstruction)
        rc5_sd = statistics.stdev(rc5_reconstruction)
        checkpoint_summary = metrics_by_condition[condition]
        checkpoint_values = {
            "top200_re_mean_hamming_per_nt": top_mean,
            "rc5_re_mean_hamming_per_nt": rc5_mean,
            "rc5_nll_mean_nats_per_nt": nll_mean,
        }
        for field, expected in checkpoint_values.items():
            _require_close(
                _parse_float(checkpoint_summary, field, path=metric_path),
                expected,
                label=f"Integrin fairness {condition} {field}",
                absolute_tolerance=1e-12,
            )
        result = condition_results[condition]
        if not isinstance(result, dict):
            raise ValueError(f"Integrin fairness summary result is invalid: {condition}")
        archived_checkpoint = result.get("checkpoint_sha256")
        if archived_checkpoint != checkpoint_summary["checkpoint_sha256"]:
            raise ValueError(
                f"Integrin fairness summary checkpoint hash is inconsistent: {condition}"
            )
        summary_sections = {
            "top_200_reconstruction": {
                "n": 200,
                "mean_hamming_per_nt": top_mean,
                "sd_across_sequences_ddof1": top_sd,
            },
            "rc5_reconstruction_secondary": {
                "n": INTEGRIN_NLL_N,
                "mean_hamming_per_nt": rc5_mean,
                "sd_across_sequences_ddof1": rc5_sd,
            },
            "rc5_ais_nll": {
                "n": INTEGRIN_NLL_N,
                "mean_nats_per_nt": nll_mean,
                "sd_across_sequences_ddof1": nll_sd,
            },
        }
        for section_name, expected_fields in summary_sections.items():
            section = result.get(section_name)
            if not isinstance(section, dict):
                raise ValueError(f"Integrin fairness summary lacks {condition}.{section_name}")
            for field, expected in expected_fields.items():
                value = section.get(field)
                if field == "n":
                    if value != expected:
                        raise ValueError(
                            f"Integrin fairness summary {condition}.{section_name}.n "
                            f"must be {expected}"
                        )
                else:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(
                            f"Integrin fairness summary {condition}.{section_name}.{field} "
                            "is invalid"
                        )
                    _require_close(
                        float(value),
                        float(expected),
                        label=(f"Integrin fairness summary " f"{condition}.{section_name}.{field}"),
                        absolute_tolerance=1e-12,
                    )
        partial_result = result.get("partial_correlation")
        if not isinstance(partial_result, dict):
            raise ValueError(f"Integrin fairness summary lacks {condition}.partial_correlation")
        recomputed_partial = _validate_partial_group_math(
            partial_groups[(condition,)],
            score_field="zero_temperature_design_score",
            path=partial_source_path,
        )
        for field, statistics_key in (
            ("n", "n"),
            ("degrees_of_freedom", "degrees_of_freedom"),
            ("r", "partial_r"),
            ("p_value", "partial_p"),
        ):
            value = partial_result.get(field)
            expected = recomputed_partial[statistics_key]
            if field in {"n", "degrees_of_freedom"}:
                if value != expected:
                    raise ValueError(
                        f"Integrin fairness summary {condition}.partial_correlation.{field} "
                        "is inconsistent"
                    )
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"Integrin fairness summary {condition}.partial_correlation.{field} "
                        "is invalid"
                    )
                _require_close(
                    float(value),
                    float(expected),
                    label=(
                        f"Integrin fairness summary " f"{condition}.partial_correlation.{field}"
                    ),
                    absolute_tolerance=1e-12,
                )
        per_condition_values[condition] = {
            row["sequence"]: {
                "reconstruction": _parse_float(
                    row,
                    "reconstruction_hamming_per_nt",
                    path=per_sequence_path,
                ),
                "nll": (
                    _parse_float(row, "nll_nats_per_nt", path=per_sequence_path)
                    if row["nll_nats_per_nt"].strip()
                    else math.nan
                ),
                "rc5": float(_parse_bool(row, "read_count_ge_5", path=per_sequence_path)),
            }
            for row in selected
        }

    pairwise_path = root / "pairwise_comparisons.csv"
    pairwise_rows = _read_csv_rows(pairwise_path)
    pairwise_numeric_fields = (
        "first_mean",
        "second_mean",
        "mean_difference_first_minus_second",
        "median_difference_first_minus_second",
        "first_lower_fraction",
        "wilcoxon_w_two_sided",
        "wilcoxon_p_two_sided",
        "rank_biserial_signed_first_minus_second",
        "rank_biserial_abs_legacy",
    )
    _require_columns(
        pairwise_rows,
        (
            "metric",
            "first_condition",
            "second_condition",
            "n",
            *pairwise_numeric_fields,
            "n_zero_differences",
        ),
        path=pairwise_path,
    )
    comparators = expected_conditions - {"multi_beta"}
    expected_pairwise_keys = {
        (metric, "multi_beta", comparator)
        for comparator in comparators
        for metric in (
            "reconstruction_top200",
            "reconstruction_rc5_secondary",
            "nll_rc5",
        )
    }
    observed_pairwise_keys = {
        (row["metric"], row["first_condition"], row["second_condition"]) for row in pairwise_rows
    }
    if len(pairwise_rows) != 9 or observed_pairwise_keys != expected_pairwise_keys:
        raise ValueError("Integrin fairness pairwise table must contain the canonical nine rows")
    for row in pairwise_rows:
        metric = row["metric"]
        comparator = row["second_condition"]
        reference_values = per_condition_values["multi_beta"]
        comparator_values = per_condition_values[comparator]
        sequences = sorted(reference_values)
        if metric == "reconstruction_top200":
            selected_sequences = sequences
            value_field = "reconstruction"
        elif metric == "reconstruction_rc5_secondary":
            selected_sequences = [
                sequence for sequence in sequences if reference_values[sequence]["rc5"] == 1.0
            ]
            value_field = "reconstruction"
        else:
            selected_sequences = [
                sequence for sequence in sequences if reference_values[sequence]["rc5"] == 1.0
            ]
            value_field = "nll"
        recomputed = _paired_statistics(
            [reference_values[sequence][value_field] for sequence in selected_sequences],
            [comparator_values[sequence][value_field] for sequence in selected_sequences],
        )
        if _parse_int(row, "n", path=pairwise_path) != recomputed["n"]:
            raise ValueError(f"Integrin fairness pairwise {metric}/{comparator} n is inconsistent")
        if (
            _parse_int(row, "n_zero_differences", path=pairwise_path)
            != recomputed["n_zero_differences"]
        ):
            raise ValueError(
                f"Integrin fairness pairwise {metric}/{comparator} zero count is inconsistent"
            )
        for field in pairwise_numeric_fields:
            _require_close(
                _parse_float(row, field, path=pairwise_path),
                float(recomputed[field]),
                label=f"Integrin fairness pairwise {metric}/{comparator} {field}",
                absolute_tolerance=1e-12,
            )


_MODEL_COMPARISON_PROVENANCE = {
    "legacy_git_exact_primary_incomplete": {
        "source_status": "archived_source_aggregate",
        "source_locator": (
            "aggregate from an archived analysis source " "(stored mean; sample SD not reported)"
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
        "source_status": "archived_source_aggregate",
        "source_locator": (
            "ten-seed aggregate from an archived analysis source; "
            "individual seed values are unavailable"
        ),
        "uncertainty_status": "sample_sd_from_archived_aggregate",
        "value_precision": "reported_4dp",
    },
}


def _normalize_model_comparison_provenance(path: Path) -> tuple[Path, str, str]:
    """Make aggregate-only model-comparison provenance self-contained.

    The aggregate values and their decimal strings are copied unchanged.  The
    public sidecar records the rows whose individual seed values are not part
    of the release. The archived source used during bundle assembly is
    identified by path and hash but is not distributed.
    """

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if fieldnames is None:
        raise ValueError(f"model-comparison source table has no header: {path}")

    aggregate_only_rows: list[dict[str, str]] = []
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

        if row["source_status"] in {
            "manuscript_reported_aggregate",
            "archived_source_aggregate",
        }:
            aggregate_only_rows.append(row)

    if not aggregate_only_rows:
        raise ValueError("model-comparison table contains no aggregate-only provenance rows")
    original_sources = {(row["source_path"], row["source_sha256"]) for row in aggregate_only_rows}
    if len(original_sources) != 1:
        raise ValueError(
            "aggregate-only model-comparison rows must share one archived source record"
        )
    original_source_path, original_source_sha256 = next(iter(original_sources))

    provenance_path = path.with_name("aggregate_only_values.json")
    provenance_rows = [
        {
            key: row[key]
            for key in (
                "dataset",
                "target",
                "metric",
                "model",
                "mean",
                "sd",
                "n_seeds",
                "n_sequences_per_seed",
                "source_status",
                "source_locator",
                "uncertainty_status",
                "value_precision",
            )
        }
        for row in aggregate_only_rows
    ]
    provenance_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "description": (
                    "Aggregate-only NLL values retained for the publication model comparison"
                ),
                "seed_level_values_in_release": False,
                "reported_decimal_strings_preserved": True,
                "limitation": (
                    "The release does not contain the ten individual seed values for these "
                    "rows; mean and sample SD are retained at their reported precision."
                ),
                "archived_source_record": {
                    "path_in_archived_workspace": original_source_path,
                    "sha256": original_source_sha256,
                    "source_available_in_release": False,
                },
                "rows": provenance_rows,
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    provenance_sha256 = _sha256(provenance_path)
    for row in aggregate_only_rows:
        row["source_path"] = "model_comparison/aggregate_only_values.json"
        row["source_sha256"] = provenance_sha256
        row["source_locator"] = f"rows[dataset={row['dataset']},model={row['model']}]"

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return provenance_path, original_source_path, original_source_sha256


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


def _write_csv_rows(destination: Path, rows: list[dict[str, str]]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _normalise_extraction_sequence(value: str) -> str:
    return value.strip().upper().replace("T", "U")


def _recompute_integrin_fastq_counts(
    path: Path,
) -> tuple[Counter[str], dict[str, int]]:
    """Re-run the canonical anchor extraction over one four-line FASTQ."""

    if path.suffix != ".bz2":
        raise ValueError(f"Integrin raw FASTQ must be bzip2-compressed: {path}")
    forward = _normalise_extraction_sequence(INTEGRIN_FORWARD_ANCHOR_DNA)
    reverse = _normalise_extraction_sequence(INTEGRIN_REVERSE_ANCHOR_DNA)
    retained: Counter[str] = Counter()
    raw_reads = 0
    no_forward_anchor = 0
    no_reverse_anchor = 0
    wrong_length_or_invalid = 0

    try:
        with bz2.open(path, "rt", encoding="utf-8") as handle:
            while True:
                header = handle.readline()
                if not header:
                    break
                sequence_line = handle.readline()
                separator = handle.readline()
                quality = handle.readline()
                if not sequence_line or not separator or not quality:
                    raise ValueError(f"truncated four-line FASTQ record in {path}")
                sequence_text = sequence_line.rstrip("\r\n")
                quality_text = quality.rstrip("\r\n")
                if not header.startswith("@") or not separator.startswith("+"):
                    raise ValueError(f"invalid four-line FASTQ structure in {path}")
                if len(sequence_text) != len(quality_text):
                    raise ValueError(f"FASTQ sequence/quality length mismatch in {path}")

                raw_reads += 1
                sequence = _normalise_extraction_sequence(sequence_text)
                start = sequence.find(forward)
                if start < 0:
                    no_forward_anchor += 1
                    continue
                start += len(forward)
                end = sequence.find(reverse, start)
                if end < 0:
                    no_reverse_anchor += 1
                    continue
                variable = sequence[start:end]
                if len(variable) != 40 or set(variable) - {"A", "C", "G", "U"}:
                    wrong_length_or_invalid += 1
                    continue
                retained[variable] += 1
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read bzip2-compressed Integrin raw FASTQ: {path}") from exc

    return retained, {
        "raw_reads": raw_reads,
        "no_forward_anchor": no_forward_anchor,
        "no_reverse_anchor": no_reverse_anchor,
        "wrong_length_or_invalid": wrong_length_or_invalid,
        "filtered_fixed_length_reads": sum(retained.values()),
        "filtered_fixed_length_unique": len(retained),
    }


def _write_integrin_preprocessing_qc(
    qc_root: Path,
    output_root: Path,
) -> list[Path]:
    """Validate the local QC record and emit path-free public source data."""

    qc_root = qc_root.expanduser().resolve()
    qc_path = qc_root / "rapt3_36nt_qc.json"
    payload = _load_json_mapping(qc_path)

    expected_top_level = {
        "schema_version": 1,
        "analysis": "RAPT3 raw-FASTQ preprocessing QC with canonical 36-nt anchor",
        "dataset": "RAPT3",
        "study_accession": INTEGRIN_STUDY_ACCESSION,
        "forward_extraction_anchor_dna": INTEGRIN_FORWARD_ANCHOR_DNA,
        "forward_anchor_length_nt": len(INTEGRIN_FORWARD_ANCHOR_DNA),
        "forward_anchor_match": INTEGRIN_FORWARD_ANCHOR_MATCH,
        "reverse_anchor_dna": INTEGRIN_REVERSE_ANCHOR_DNA,
        "reverse_anchor_length_nt": len(INTEGRIN_REVERSE_ANCHOR_DNA),
        "intervening_region_length_nt": 40,
    }
    for field, expected in expected_top_level.items():
        if payload.get(field) != expected:
            if field.startswith("forward_"):
                raise ValueError(
                    "Integrin preprocessing QC does not use the canonical "
                    "36-nt forward anchor contract"
                )
            raise ValueError(
                f"Integrin preprocessing QC field {field!r} is "
                f"{payload.get(field)!r}, expected {expected!r}"
            )

    validation = payload.get("validation")
    if not isinstance(validation, dict):
        raise ValueError("Integrin preprocessing QC lacks validation metadata")
    expected_validation = {
        "status": "passed",
        "round_count": len(INTEGRIN_ROUND_RUN_ACCESSIONS),
        "all_fixed_length_counts_match": True,
    }
    for field, expected in expected_validation.items():
        if validation.get(field) != expected:
            raise ValueError(f"Integrin preprocessing QC validation field {field!r} did not pass")

    raw_rounds = payload.get("rounds")
    if not isinstance(raw_rounds, list):
        raise ValueError("Integrin preprocessing QC rounds must be a list")
    if len(raw_rounds) != len(INTEGRIN_ROUND_RUN_ACCESSIONS):
        raise ValueError("Integrin preprocessing QC must contain exactly rounds R3-R6")

    def verified_artifact(
        raw_record: object,
        *,
        label: str,
    ) -> tuple[Path, dict[str, object]]:
        if not isinstance(raw_record, dict):
            raise ValueError(f"Integrin preprocessing QC lacks {label} metadata")
        recorded_path = raw_record.get("path")
        if not isinstance(recorded_path, str) or not recorded_path:
            raise ValueError(f"Integrin preprocessing QC has no {label} path")
        artifact = Path(recorded_path).expanduser()
        if not artifact.is_absolute():
            artifact = qc_root / artifact
        artifact = artifact.resolve()
        if not artifact.is_file():
            raise FileNotFoundError(f"Integrin preprocessing {label} is missing: {artifact}")

        recorded_size = raw_record.get("size_bytes")
        if type(recorded_size) is not int or recorded_size < 0:
            raise ValueError(f"Integrin preprocessing {label} has invalid size metadata")
        if artifact.stat().st_size != recorded_size:
            raise ValueError(f"Integrin preprocessing {label} size mismatch: {artifact}")

        recorded_sha = raw_record.get("sha256")
        if not isinstance(recorded_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded_sha):
            raise ValueError(f"Integrin preprocessing {label} has invalid SHA-256 metadata")
        observed_sha = _sha256(artifact)
        if observed_sha != recorded_sha:
            raise ValueError(f"Integrin preprocessing {label} SHA-256 mismatch: {artifact}")
        return artifact, {
            "sha256": observed_sha,
            "size_bytes": recorded_size,
        }

    portable_artifacts: list[dict[str, object]] = []
    public_rows: list[dict[str, str]] = []
    observed_rounds: set[int] = set()
    for raw_round in raw_rounds:
        if not isinstance(raw_round, dict):
            raise ValueError("Integrin preprocessing QC round record must be an object")
        round_number = raw_round.get("round")
        if type(round_number) is not int or round_number not in INTEGRIN_ROUND_RUN_ACCESSIONS:
            raise ValueError(f"unexpected Integrin preprocessing round: {round_number!r}")
        if round_number in observed_rounds:
            raise ValueError(f"duplicate Integrin preprocessing round: R{round_number}")
        observed_rounds.add(round_number)

        expected_accession = INTEGRIN_ROUND_RUN_ACCESSIONS[round_number]
        run_accession = raw_round.get("run_accession")
        if run_accession != expected_accession:
            raise ValueError(
                f"R{round_number} run accession is {run_accession!r}, "
                f"expected {expected_accession!r}"
            )
        raw_fastq, raw_fastq_record = verified_artifact(
            raw_round.get("raw_fastq"),
            label="raw FASTQ",
        )
        count_csv, count_csv_record = verified_artifact(
            raw_round.get("canonical_count_csv"),
            label="canonical count CSV",
        )
        expected_fastq_name = f"{expected_accession}.fastq.bz2"
        expected_count_name = f"RAPT3-{round_number}R_Result_Counts.csv"
        if raw_fastq.name != expected_fastq_name:
            raise ValueError(
                f"R{round_number} raw FASTQ filename is {raw_fastq.name!r}, "
                f"expected {expected_fastq_name!r}"
            )
        if count_csv.name != expected_count_name:
            raise ValueError(
                f"R{round_number} canonical count CSV filename is {count_csv.name!r}, "
                f"expected {expected_count_name!r}"
            )
        if raw_round.get("fixed_length_sequence_counts_match_canonical_csv_exactly") is not True:
            raise ValueError(
                f"R{round_number} fixed-length counts were not validated "
                "against the canonical count CSV"
            )

        filtering = raw_round.get("filtering")
        if not isinstance(filtering, dict):
            raise ValueError(f"R{round_number} lacks filtering counts")
        count_fields = (
            "raw_reads",
            "no_forward_anchor",
            "no_reverse_anchor",
            "wrong_length_or_invalid",
            "filtered_fixed_length_reads",
            "filtered_fixed_length_unique",
        )
        counts: dict[str, int] = {}
        for field in count_fields:
            value = filtering.get(field)
            if type(value) is not int or value < 0:
                raise ValueError(f"R{round_number} filtering count {field!r} is invalid: {value!r}")
            counts[field] = value

        excluded = (
            counts["no_forward_anchor"]
            + counts["no_reverse_anchor"]
            + counts["wrong_length_or_invalid"]
        )
        if excluded + counts["filtered_fixed_length_reads"] != counts["raw_reads"]:
            raise ValueError(f"R{round_number} exclusion categories do not sum to raw reads")
        if counts["filtered_fixed_length_unique"] > counts["filtered_fixed_length_reads"]:
            raise ValueError(f"R{round_number} unique fixed-length count exceeds retained reads")
        if (
            counts["raw_reads"] == 0
            or counts["filtered_fixed_length_reads"] == 0
            or counts["filtered_fixed_length_unique"] == 0
        ):
            raise ValueError(f"R{round_number} filtering counts must be positive")

        fastq_sequence_counts, recomputed_counts = _recompute_integrin_fastq_counts(raw_fastq)
        if recomputed_counts != counts:
            differences = {
                field: {
                    "recorded": counts[field],
                    "recomputed": recomputed_counts[field],
                }
                for field in count_fields
                if recomputed_counts[field] != counts[field]
            }
            raise ValueError(
                f"R{round_number} FASTQ recomputation differs from recorded "
                f"filtering counts: {differences}"
            )

        count_rows = _read_csv_rows(count_csv)
        _require_columns(
            count_rows,
            ("Aptamer_sequence", "read_counts"),
            path=count_csv,
        )
        fixed_sequence_counts: dict[str, int] = {}
        fixed_read_total = 0
        fixed_gc_fractions: list[float] = []
        for count_row in count_rows:
            sequence = count_row["Aptamer_sequence"].strip().upper()
            if len(sequence) != 40:
                continue
            if set(sequence) - {"A", "C", "G", "T"}:
                raise ValueError(
                    f"canonical count CSV contains a non-DNA 40-nt sequence: {count_csv}"
                )
            normalized_sequence = _normalise_extraction_sequence(sequence)
            if normalized_sequence in fixed_sequence_counts:
                raise ValueError(
                    f"canonical count CSV contains a duplicate 40-nt sequence: {count_csv}"
                )
            read_count = _parse_int(count_row, "read_counts", path=count_csv)
            if read_count <= 0:
                raise ValueError(f"canonical count CSV has a non-positive read count: {count_csv}")
            fixed_sequence_counts[normalized_sequence] = read_count
            fixed_read_total += read_count
            fixed_gc_fractions.append((sequence.count("G") + sequence.count("C")) / len(sequence))

        if fixed_read_total != counts["filtered_fixed_length_reads"]:
            raise ValueError(
                f"R{round_number} canonical count CSV 40-nt read total is "
                f"{fixed_read_total}, expected {counts['filtered_fixed_length_reads']}"
            )
        if len(fixed_sequence_counts) != counts["filtered_fixed_length_unique"]:
            raise ValueError(
                f"R{round_number} canonical count CSV contains {len(fixed_sequence_counts)} "
                "unique 40-nt sequences, expected "
                f"{counts['filtered_fixed_length_unique']}"
            )
        if dict(fastq_sequence_counts) != fixed_sequence_counts:
            differing_sequences = sorted(
                sequence
                for sequence in set(fastq_sequence_counts) | set(fixed_sequence_counts)
                if fastq_sequence_counts.get(sequence, 0) != fixed_sequence_counts.get(sequence, 0)
            )
            raise ValueError(
                f"R{round_number} raw FASTQ and canonical count CSV have "
                "different 40-nt sequence counts "
                f"(n_differing={len(differing_sequences)}, "
                f"examples={differing_sequences[:3]})"
            )
        if not fixed_gc_fractions:
            raise ValueError(f"R{round_number} canonical count CSV has no retained 40-nt sequences")

        raw_reads = counts["raw_reads"]
        retained_reads = counts["filtered_fixed_length_reads"]
        unique_sequences = counts["filtered_fixed_length_unique"]
        public_rows.append(
            {
                "dataset": "RAPT3",
                "study_accession": INTEGRIN_STUDY_ACCESSION,
                "round": str(round_number),
                "run_accession": expected_accession,
                **{field: str(counts[field]) for field in count_fields},
                "filtered_over_raw_fraction": format(retained_reads / raw_reads, ".17g"),
                "unique_over_raw_fraction": format(unique_sequences / raw_reads, ".17g"),
                "unique_over_filtered_fraction": format(unique_sequences / retained_reads, ".17g"),
                "unique_sequence_gc_fraction_mean_unweighted": format(
                    statistics.fmean(fixed_gc_fractions), ".17g"
                ),
                "raw_fastq_sha256": str(raw_fastq_record["sha256"]),
                "canonical_count_csv_sha256": str(count_csv_record["sha256"]),
            }
        )
        portable_artifacts.append(
            {
                "round": round_number,
                "run_accession": expected_accession,
                "raw_fastq": {
                    **raw_fastq_record,
                    "archive_locator": (f"{INTEGRIN_STUDY_ACCESSION}/{expected_accession}"),
                    "file_name": expected_fastq_name,
                },
                "canonical_count_csv": {
                    **count_csv_record,
                    "repository_path": (
                        "selex_data/RAPT3/processed/counts/" f"{expected_count_name}"
                    ),
                },
            }
        )
    if observed_rounds != set(INTEGRIN_ROUND_RUN_ACCESSIONS):
        raise ValueError("Integrin preprocessing QC round set is not R3-R6")

    public_rows.sort(key=lambda row: int(row["round"]))
    portable_artifacts.sort(key=lambda row: int(row["round"]))
    contract = {
        "schema_version": 1,
        "analysis": expected_top_level["analysis"],
        "dataset": "RAPT3",
        "study_accession": INTEGRIN_STUDY_ACCESSION,
        "forward_extraction_anchor_dna": INTEGRIN_FORWARD_ANCHOR_DNA,
        "forward_anchor_length_nt": len(INTEGRIN_FORWARD_ANCHOR_DNA),
        "forward_anchor_match": INTEGRIN_FORWARD_ANCHOR_MATCH,
        "reverse_anchor_dna": INTEGRIN_REVERSE_ANCHOR_DNA,
        "reverse_anchor_length_nt": len(INTEGRIN_REVERSE_ANCHOR_DNA),
        "intervening_region_length_nt": 40,
        "reported_37nt_forward_filtering_motif_dna": (
            INTEGRIN_FORWARD_FILTERING_MOTIF_DNA_REPORTED_37NT
        ),
        "reported_to_operational_relationship": (
            "reported 37-nt filtering motif is T plus the operational 36-nt "
            "extraction anchor; extraction does not require or constrain any "
            "upstream base"
        ),
        "source_artifacts": portable_artifacts,
        "validation": {
            **expected_validation,
            "canonical_artifact_hashes_and_sizes_verified": True,
            "filtering_counts_recomputed_from_raw_fastq": True,
            "fixed_length_counts_recomputed_from_canonical_csv": True,
            "raw_fastq_and_canonical_csv_sequence_counts_match": True,
            "absolute_paths_removed": True,
        },
    }

    contract_path = output_root / "preprocessing/RAPT3_36nt_contract.json"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(
        json.dumps(contract, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    qc_table_path = output_root / "preprocessing/RAPT3_36nt_qc_by_round.csv"
    _write_csv_rows(qc_table_path, public_rows)
    return [contract_path, qc_table_path]


def _validate_integrin_ablation_outputs(root: Path) -> dict[str, dict[str, str]]:
    root = root.expanduser().resolve()
    required_names = (
        "condition_aggregate.csv",
        "condition_aggregate.json",
        "per_seed.csv",
        "partial_correlation_per_sequence.csv",
        "nll_per_sequence.csv",
    )
    manifest = _validate_manifest_outputs(root / "manifest.json", root, required_names)
    expected_condition_set = set(INTEGRIN_ABLATION_CONDITIONS)
    if manifest.get("schema_version") != 1:
        raise ValueError("Integrin ablation manifest schema_version must be 1")
    if manifest.get("analysis") != "integrin_ablation_l1_canonical_36nt":
        raise ValueError("Integrin ablation artifact has the wrong analysis identifier")
    if manifest.get("status") != "complete":
        raise ValueError("Integrin ablation evaluator manifest is not complete")
    if (
        manifest.get("evaluation_only") is not True
        or manifest.get("training_performed") is not False
    ):
        raise ValueError("Integrin ablation artifact must be evaluation-only")
    if manifest.get("partial_only") is not False:
        raise ValueError(
            "Integrin ablation Source Data requires full partial-correlation and NLL output"
        )
    selection = manifest.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("Integrin ablation manifest lacks selection")
    if set(selection.get("conditions", [])) != expected_condition_set:
        raise ValueError("Integrin ablation manifest does not select all eight conditions")
    if set(selection.get("seeds", [])) != set(PAPER_SEEDS):
        raise ValueError("Integrin ablation manifest seed set does not match the paper seeds")
    if (
        selection.get("n_runs") != 80
        or selection.get("is_full_8_condition_10_seed_sweep") is not True
    ):
        raise ValueError(
            "Integrin ablation manifest must describe the complete 8 x 10 = 80 run grid"
        )
    protocol = manifest.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Integrin ablation manifest lacks protocol")
    partial_protocol = protocol.get("partial_correlation")
    if not isinstance(partial_protocol, dict):
        raise ValueError("Integrin ablation manifest lacks the partial-correlation protocol")
    expected_partial_protocol = {
        "n_selected": INTEGRIN_PARTIAL_N,
        "previous_round": 5,
        "final_round": 6,
        "read_count_threshold_both_rounds": 5,
        "sequence_length": 40,
        "forward_anchor_match": "exact substring; upstream bases unconstrained",
        "forward_extraction_anchor_dna": INTEGRIN_FORWARD_ANCHOR_DNA,
        "reverse_anchor_dna": INTEGRIN_REVERSE_ANCHOR_DNA,
    }
    for field, expected in expected_partial_protocol.items():
        if partial_protocol.get(field) != expected:
            if field == "forward_extraction_anchor_dna":
                raise ValueError(
                    "Integrin ablation manifest does not use the canonical 36-nt forward anchor"
                )
            raise ValueError(f"Integrin ablation partial-correlation {field} is inconsistent")
    if protocol.get("aggregate_standard_deviation") != "sample SD across training seeds, ddof=1":
        raise ValueError("Integrin ablation aggregates must use sample SD with ddof=1")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Integrin ablation manifest lacks inputs")
    split_input = inputs.get("split_json")
    if not isinstance(split_input, dict) or split_input.get("sha256") != INTEGRIN_SPLIT_SHA256:
        raise ValueError("Integrin ablation input split provenance is not canonical")
    launcher_manifest = inputs.get("launcher_manifest")
    expected_launcher_fields = {
        "schema_version": 2,
        "full_grid_semantically_validated": True,
        "runtime_sources_current_filesystem_validated": True,
        "selected_generated_config_hashes_validated": 80,
        "selected_job_record_hashes_validated": 80,
    }
    if not isinstance(launcher_manifest, dict):
        raise ValueError("Integrin ablation manifest lacks launcher provenance")
    for field, expected in expected_launcher_fields.items():
        if launcher_manifest.get(field) != expected:
            raise ValueError(f"Integrin ablation launcher provenance {field} is inconsistent")
    run_provenance = inputs.get("runs")
    if not isinstance(run_provenance, list) or len(run_provenance) != 80:
        raise ValueError("Integrin ablation manifest must archive 80 run provenance records")
    validation = manifest.get("validation")
    if not isinstance(validation, dict) or validation.get("status") != "passed":
        raise ValueError("Integrin ablation manifest validation did not pass")
    required_validation_flags = (
        "all_selected_checkpoints_present_and_strictly_loaded",
        "all_selected_resolved_configs_match_condition_and_seed",
        "all_selected_generated_configs_match_full_launcher_contract",
        "all_selected_checkpoint_and_config_hashes_match_launcher_job_records",
        "launcher_runtime_sources_match_current_filesystem",
        "evaluation_data_match_launcher_frozen_training_inputs",
        "all_inputs_hash_pinned_and_unchanged",
    )
    for field in required_validation_flags:
        if validation.get(field) is not True:
            raise ValueError(f"Integrin ablation manifest validation flag {field} did not pass")
    expected_validation = {
        "partial_cohort_n": INTEGRIN_PARTIAL_N,
        "nll_cohort_n": INTEGRIN_NLL_N,
        "per_seed_row_count": 80,
        "partial_per_sequence_row_count": 80 * INTEGRIN_PARTIAL_N,
        "nll_per_sequence_row_count": 80 * INTEGRIN_NLL_N,
    }
    for field, expected in expected_validation.items():
        if validation.get(field) != expected:
            raise ValueError(f"Integrin ablation manifest {field} must be {expected}")

    per_seed_path = root / "per_seed.csv"
    per_seed = _read_csv_rows(per_seed_path)
    _require_columns(
        per_seed,
        (
            "condition",
            "seed",
            "checkpoint_sha256",
            "partial_n",
            "partial_test_degrees_of_freedom",
            "raw_pearson_r",
            "raw_pearson_p",
            "partial_r",
            "partial_p",
            "nll_n",
            "nll_mean_nats_per_nt",
            "nll_per_sequence_sd_sample_ddof1",
        ),
        path=per_seed_path,
    )
    if len(per_seed) != 80:
        raise ValueError(
            f"Integrin ablation per-seed table must contain 80 rows, found {len(per_seed)}"
        )
    expected_grid = {
        (condition, str(seed)) for condition in INTEGRIN_ABLATION_CONDITIONS for seed in PAPER_SEEDS
    }
    observed_grid = {(row["condition"], row["seed"]) for row in per_seed}
    if observed_grid != expected_grid:
        raise ValueError("Integrin ablation per-seed table is not the complete 8 x 10 grid")
    if len(observed_grid) != len(per_seed):
        raise ValueError("Integrin ablation per-seed table contains duplicate condition/seed rows")
    per_seed_by_key = {(row["condition"], row["seed"]): row for row in per_seed}
    run_provenance_by_key: dict[tuple[str, str], dict[str, object]] = {}
    for index, raw_run in enumerate(run_provenance):
        if not isinstance(raw_run, dict):
            raise ValueError(f"Integrin ablation run provenance record {index} is invalid")
        condition = raw_run.get("condition")
        seed = raw_run.get("seed")
        if not isinstance(condition, str) or isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Integrin ablation run provenance record {index} is invalid")
        key = (condition, str(seed))
        if key in run_provenance_by_key:
            raise ValueError("Integrin ablation run provenance contains a duplicate grid row")
        run_provenance_by_key[key] = raw_run
    if set(run_provenance_by_key) != expected_grid:
        raise ValueError("Integrin ablation run provenance is not the complete 8 x 10 grid")
    for key, archived in per_seed_by_key.items():
        raw_checkpoint = run_provenance_by_key[key].get("checkpoint")
        if (
            not isinstance(raw_checkpoint, dict)
            or raw_checkpoint.get("sha256") != archived["checkpoint_sha256"]
        ):
            raise ValueError(f"Integrin ablation checkpoint provenance is inconsistent for {key}")
    for row in per_seed:
        if _parse_int(row, "partial_n", path=per_seed_path) != INTEGRIN_PARTIAL_N:
            raise ValueError(
                f"Integrin ablation partial cohort must contain {INTEGRIN_PARTIAL_N} sequences"
            )
        if (
            _parse_int(row, "partial_test_degrees_of_freedom", path=per_seed_path)
            != INTEGRIN_PARTIAL_DF
        ):
            raise ValueError(f"Integrin ablation partial test must use df={INTEGRIN_PARTIAL_DF}")
        if _parse_int(row, "nll_n", path=per_seed_path) != INTEGRIN_NLL_N:
            raise ValueError(
                f"Integrin ablation NLL cohort must contain {INTEGRIN_NLL_N} sequences"
            )
        for field in ("partial_r", "partial_p", "nll_mean_nats_per_nt"):
            _parse_float(row, field, path=per_seed_path)

    aggregate_path = root / "condition_aggregate.csv"
    aggregate_rows = _read_csv_rows(aggregate_path)
    _require_columns(
        aggregate_rows,
        (
            "condition",
            "n_seeds",
            "seeds",
            "partial_n_sequences_per_seed",
            "partial_r_mean",
            "partial_r_sd_sample_ddof1",
            "partial_nominal_p_lt_0_05_seed_count",
            "partial_nominal_p_ge_0_05_seed_count",
            "nll_n_sequences_per_seed",
            "nll_n_seeds",
            "nll_mean_nats_per_nt",
            "nll_sd_sample_ddof1",
        ),
        path=aggregate_path,
    )
    if len(aggregate_rows) != len(INTEGRIN_ABLATION_CONDITIONS):
        raise ValueError("Integrin ablation aggregate table must contain eight conditions")
    aggregates = {row["condition"]: row for row in aggregate_rows}
    if set(aggregates) != expected_condition_set:
        raise ValueError("Integrin ablation aggregate condition set is incomplete")
    for condition, aggregate in aggregates.items():
        selected = [row for row in per_seed if row["condition"] == condition]
        if _parse_int(aggregate, "n_seeds", path=aggregate_path) != 10:
            raise ValueError(f"Integrin ablation {condition} aggregate must contain 10 seeds")
        archived_seeds = {int(value) for value in aggregate["seeds"].split(",")}
        if archived_seeds != set(PAPER_SEEDS):
            raise ValueError(f"Integrin ablation {condition} aggregate seed set is incorrect")
        expected_sizes = {
            "partial_n_sequences_per_seed": INTEGRIN_PARTIAL_N,
            "nll_n_sequences_per_seed": INTEGRIN_NLL_N,
            "nll_n_seeds": 10,
        }
        for field, expected in expected_sizes.items():
            if _parse_int(aggregate, field, path=aggregate_path) != expected:
                raise ValueError(f"Integrin ablation {condition} {field} must be {expected}")

        partial_values = [_parse_float(row, "partial_r", path=per_seed_path) for row in selected]
        partial_p_values = [_parse_float(row, "partial_p", path=per_seed_path) for row in selected]
        nll_values = [
            _parse_float(row, "nll_mean_nats_per_nt", path=per_seed_path) for row in selected
        ]
        expected_numeric = {
            "partial_r_mean": statistics.fmean(partial_values),
            "partial_r_sd_sample_ddof1": statistics.stdev(partial_values),
            "nll_mean_nats_per_nt": statistics.fmean(nll_values),
            "nll_sd_sample_ddof1": statistics.stdev(nll_values),
        }
        for field, expected in expected_numeric.items():
            _require_close(
                _parse_float(aggregate, field, path=aggregate_path),
                expected,
                label=f"Integrin ablation {condition} {field}",
            )
        expected_lt = sum(value < 0.05 for value in partial_p_values)
        if (
            _parse_int(
                aggregate,
                "partial_nominal_p_lt_0_05_seed_count",
                path=aggregate_path,
            )
            != expected_lt
        ):
            raise ValueError(f"Integrin ablation {condition} nominal p-value count is incorrect")
        if (
            _parse_int(
                aggregate,
                "partial_nominal_p_ge_0_05_seed_count",
                path=aggregate_path,
            )
            != 10 - expected_lt
        ):
            raise ValueError(
                f"Integrin ablation {condition} complementary p-value count is incorrect"
            )

    aggregate_json = _load_json_mapping(root / "condition_aggregate.json")
    if aggregate_json.get("analysis") != "integrin_ablation_l1_canonical_36nt":
        raise ValueError("Integrin ablation aggregate JSON has the wrong analysis identifier")
    if aggregate_json.get("partial_only") is not False:
        raise ValueError(
            "Integrin ablation aggregate JSON unexpectedly describes a partial-only run"
        )
    json_conditions = aggregate_json.get("conditions")
    if not isinstance(json_conditions, list):
        raise ValueError("Integrin ablation aggregate JSON conditions must be a list")
    json_by_condition = {
        row.get("condition"): row for row in json_conditions if isinstance(row, dict)
    }
    if set(json_by_condition) != expected_condition_set:
        raise ValueError("Integrin ablation aggregate JSON condition set is incomplete")
    for condition, csv_row in aggregates.items():
        json_row = json_by_condition[condition]
        for field in (
            "n_seeds",
            "partial_n_sequences_per_seed",
            "partial_nominal_p_lt_0_05_seed_count",
            "partial_nominal_p_ge_0_05_seed_count",
            "nll_n_sequences_per_seed",
            "nll_n_seeds",
        ):
            value = json_row.get(field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"Integrin ablation aggregate JSON {condition} {field} is invalid")
            if value != _parse_int(csv_row, field, path=aggregate_path):
                raise ValueError(
                    f"Integrin ablation aggregate JSON {condition} {field} is inconsistent"
                )
        if json_row.get("seeds") != csv_row["seeds"]:
            raise ValueError(f"Integrin ablation aggregate JSON {condition} seeds are inconsistent")
        for field in (
            "partial_r_mean",
            "partial_r_sd_sample_ddof1",
            "partial_nominal_alpha",
            "nll_mean_nats_per_nt",
            "nll_sd_sample_ddof1",
        ):
            value = json_row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Integrin ablation aggregate JSON {condition} {field} is invalid")
            _require_close(
                float(value),
                _parse_float(csv_row, field, path=aggregate_path),
                label=f"Integrin ablation aggregate JSON {condition} {field}",
            )

    partial_path = root / "partial_correlation_per_sequence.csv"
    partial_rows = _read_csv_rows(partial_path)
    _require_columns(
        partial_rows,
        (
            "condition",
            "seed",
            "checkpoint_sha256",
            *PARTIAL_COHORT_FIELDS,
            "design_score_e_zero_temperature",
        ),
        path=partial_path,
    )
    partial_groups = _validate_invariant_sequence_groups(
        partial_rows,
        group_fields=("condition", "seed"),
        expected_keys=expected_grid,
        expected_n=INTEGRIN_PARTIAL_N,
        invariant_fields=PARTIAL_COHORT_FIELDS,
        path=partial_path,
    )
    for key, selected in partial_groups.items():
        archived = per_seed_by_key[key]
        if any(row["checkpoint_sha256"] != archived["checkpoint_sha256"] for row in selected):
            raise ValueError(f"{partial_path.name} checkpoint hash differs from its per-seed row")
        recomputed = _validate_partial_group_math(
            selected,
            score_field="design_score_e_zero_temperature",
            path=partial_path,
        )
        integer_fields = {
            "partial_n": recomputed["n"],
            "partial_test_degrees_of_freedom": recomputed["degrees_of_freedom"],
        }
        for field, expected in integer_fields.items():
            if _parse_int(archived, field, path=per_seed_path) != expected:
                raise ValueError(f"Integrin ablation {key} {field} is inconsistent")
        numeric_fields = {
            "raw_pearson_r": recomputed["raw_r"],
            "raw_pearson_p": recomputed["raw_p"],
            "partial_r": recomputed["partial_r"],
            "partial_p": recomputed["partial_p"],
        }
        for field, expected in numeric_fields.items():
            _require_close(
                _parse_float(archived, field, path=per_seed_path),
                float(expected),
                label=f"Integrin ablation {key} {field}",
                absolute_tolerance=1e-12,
            )

    nll_path = root / "nll_per_sequence.csv"
    nll_rows = _read_csv_rows(nll_path)
    _require_columns(
        nll_rows,
        (
            "condition",
            "seed",
            "checkpoint_sha256",
            *NLL_COHORT_FIELDS,
            "nll_nats_per_nt",
        ),
        path=nll_path,
    )
    nll_groups = _validate_invariant_sequence_groups(
        nll_rows,
        group_fields=("condition", "seed"),
        expected_keys=expected_grid,
        expected_n=INTEGRIN_NLL_N,
        invariant_fields=NLL_COHORT_FIELDS,
        path=nll_path,
    )
    for key, selected in nll_groups.items():
        archived = per_seed_by_key[key]
        if any(row["checkpoint_sha256"] != archived["checkpoint_sha256"] for row in selected):
            raise ValueError(f"{nll_path.name} checkpoint hash differs from its per-seed row")
        mean, sample_sd = _validate_nll_group_math(selected, path=nll_path)
        if _parse_int(archived, "nll_n", path=per_seed_path) != INTEGRIN_NLL_N:
            raise ValueError(f"Integrin ablation {key} nll_n is inconsistent")
        _require_close(
            _parse_float(
                archived,
                "nll_mean_nats_per_nt",
                path=per_seed_path,
            ),
            mean,
            label=f"Integrin ablation {key} per-sequence NLL mean",
            absolute_tolerance=1e-12,
        )
        _require_close(
            _parse_float(
                archived,
                "nll_per_sequence_sd_sample_ddof1",
                path=per_seed_path,
            ),
            sample_sd,
            label=f"Integrin ablation {key} per-sequence NLL sample SD",
            absolute_tolerance=1e-12,
        )
    return aggregates


def _format_delta(value: float) -> str:
    if math.isclose(value, 0.0, rel_tol=0.0, abs_tol=1e-15):
        return "0"
    return format(value, ".17g")


def _aggregate_provenance(
    aggregate: dict[str, str],
    *,
    source_sha256: str,
) -> dict[str, str]:
    return {
        "dataset": "RAPT3",
        "target": "Integrin alphaVbeta3",
        "n_training_seeds": aggregate["n_seeds"],
        "nll_evaluation_set": "fixed_validation_final_round_read_count_ge_5",
        "nll_n_sequences_per_seed": aggregate["nll_n_sequences_per_seed"],
        "gc_partial_n_sequences_per_seed": aggregate["partial_n_sequences_per_seed"],
        "provenance_status": "recomputed_from_seedwise_evaluator_outputs",
        "seedwise_rows_included": "true",
        "source_evaluator_aggregate_sha256": source_sha256,
    }


def _aggregate_metrics(
    aggregate: dict[str, str],
    reference: dict[str, str],
) -> dict[str, str]:
    delta = _parse_float(
        aggregate,
        "nll_mean_nats_per_nt",
        path=Path("condition_aggregate.csv"),
    ) - _parse_float(
        reference,
        "nll_mean_nats_per_nt",
        path=Path("condition_aggregate.csv"),
    )
    delta_text = _format_delta(delta)
    return {
        "nll_mean_nats_per_nt": aggregate["nll_mean_nats_per_nt"],
        "nll_sd_sample": aggregate["nll_sd_sample_ddof1"],
        "delta_nll_vs_reference_nats_per_nt": delta_text,
        "delta_nll_as_published": "---" if delta_text == "0" else f"{delta:+.3f}",
        "gc_partial_r_mean": aggregate["partial_r_mean"],
        "gc_partial_r_sd_sample": aggregate["partial_r_sd_sample_ddof1"],
        "gc_partial_nominal_p_lt_0_05_seed_count": aggregate[
            "partial_nominal_p_lt_0_05_seed_count"
        ],
        "gc_partial_nominal_p_ge_0_05_seed_count": aggregate[
            "partial_nominal_p_ge_0_05_seed_count"
        ],
    }


def _write_integrin_ablation_tables(
    evaluator_root: Path,
    output_root: Path,
) -> list[Path]:
    evaluator_root = evaluator_root.expanduser().resolve()
    aggregates = _validate_integrin_ablation_outputs(evaluator_root)
    source_sha256 = _sha256(evaluator_root / "condition_aggregate.csv")
    reference = aggregates["reference"]

    component_specs = (
        ("reference", "reference", "Reference model", "learned", "PCD-2"),
        ("freeze_g", "freeze_g", "freeze-G ((U,d,e)=0)", "fixed_zero", "PCD-2"),
        ("minus_pcd", "cd2", "-PCD (CD-2)", "learned", "CD-2"),
    )
    component_rows: list[dict[str, str]] = []
    for output_id, evaluator_id, label, background, negative_phase in component_specs:
        aggregate = aggregates[evaluator_id]
        component_rows.append(
            {
                **_aggregate_provenance(aggregate, source_sha256=source_sha256),
                "condition_id": output_id,
                "evaluator_condition_id": evaluator_id,
                "condition_label": label,
                "background_component": background,
                "negative_phase": negative_phase,
                "lambda_sq": "1e-3",
                **_aggregate_metrics(aggregate, reference),
            }
        )
    component_path = output_root / "ablation/integrin_component_ablation_aggregates.csv"
    _write_csv_rows(component_path, component_rows)

    l1_specs = (
        ("0", "l1sq_0"),
        ("1e-4", "l1sq_1e-4"),
        ("3e-4", "l1sq_3e-4"),
        ("1e-3", "reference"),
        ("3e-3", "l1sq_3e-3"),
        ("1e-2", "l1sq_1e-2"),
    )
    l1_rows: list[dict[str, str]] = []
    for lambda_sq, evaluator_id in l1_specs:
        aggregate = aggregates[evaluator_id]
        l1_rows.append(
            {
                **_aggregate_provenance(aggregate, source_sha256=source_sha256),
                "lambda_sq": lambda_sq,
                "evaluator_condition_id": evaluator_id,
                "reference_setting": str(evaluator_id == "reference").lower(),
                **_aggregate_metrics(aggregate, reference),
            }
        )
    l1_path = output_root / "ablation/integrin_l1sq_sensitivity_aggregates.csv"
    _write_csv_rows(l1_path, l1_rows)
    return [component_path, l1_path]


def _figure_source(figure_path: str) -> tuple[str, str, str]:
    name = Path(figure_path).name.lower()
    render = ""
    if name in {"overview.png", "overview.pdf"}:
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
    elif name in {"fig_spr_main.pdf", "fig_spr_tg2_supp.pdf"}:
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
    if name in {"overview.png", "overview.pdf"}:
        return "manual slide-1 PPTX export; conceptual figure, no empirical source data"
    if name == "fig_learning_curves_all_targets.pdf":
        return "learning-curve metrics for all three targets"
    if name == "fig_model_comparison_summary.pdf":
        return "model-comparison summary values"
    if name.startswith("fig_model_comp_"):
        return "per-sequence model-comparison values for all three targets"
    if name.startswith("fig_qubo_"):
        return "top-1,000 design-score and distance analysis"
    if "rank_curve" in name:
        return "280-seed solver comparison reported in the manuscript"
    if name in {"fig_spr_main.pdf", "fig_spr_tg2_supp.pdf"}:
        return "candidate-level SPR measurements and design scores"
    if "sensorgram" in name:
        return "sensorgram graphic used in the manuscript; numeric time series are not included"
    return figure["machine_readable_source_status"]


def _write_figure_table_map(snapshot_root: Path, destination: Path) -> tuple[Path, str]:
    inventory = snapshot_root / "figure_source_audit/figure_inventory.csv"
    rows: list[dict[str, str]] = []
    mapped_figure_paths: set[str] = set()
    with inventory.open("r", encoding="utf-8-sig", newline="") as handle:
        for figure in csv.DictReader(handle):
            figure_path = figure["figure_path"]
            if figure_path in mapped_figure_paths:
                raise ValueError(f"duplicate figure in source inventory: {figure_path}")
            mapped_figure_paths.add(figure_path)
            requirement, source_data, render_key = _figure_source(figure_path)
            render_command = (
                "python scripts/analysis/render_publication_figures.py " f"--figures {render_key}"
                if render_key
                else ""
            )
            rows.append(
                {
                    "item_type": "figure",
                    "item_id": figure_path,
                    "source_requirement": requirement,
                    "source_data": source_data,
                    "render_command": render_command,
                    "note": _figure_note(figure),
                }
            )
    current_spr_figure = {
        "figure_path": "figs/fig_spr_tg2_supp.pdf",
        "machine_readable_source_status": "current candidate-level SPR source data",
    }
    if current_spr_figure["figure_path"] not in mapped_figure_paths:
        requirement, source_data, render_key = _figure_source(current_spr_figure["figure_path"])
        rows.append(
            {
                "item_type": "figure",
                "item_id": current_spr_figure["figure_path"],
                "source_requirement": requirement,
                "source_data": source_data,
                "render_command": (
                    "python scripts/analysis/render_publication_figures.py "
                    f"--figures {render_key}"
                ),
                "note": _figure_note(current_spr_figure),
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


def build_bundle(
    manuscript_root: Path,
    repository_root: Path,
    output_root: Path,
    *,
    snapshot_root: Path,
    integrin_dca_root: Path,
    integrin_fairness_root: Path,
    integrin_ablation_root: Path,
    integrin_preprocessing_root: Path,
) -> None:
    manuscript_root = manuscript_root.resolve()
    repository_root = repository_root.resolve()
    snapshot_root = snapshot_root.expanduser().resolve()
    integrin_dca_root = integrin_dca_root.expanduser().resolve()
    integrin_fairness_root = integrin_fairness_root.expanduser().resolve()
    integrin_ablation_root = integrin_ablation_root.expanduser().resolve()
    integrin_preprocessing_root = integrin_preprocessing_root.expanduser().resolve()
    if not snapshot_root.is_dir():
        raise FileNotFoundError(f"analysis snapshot not found: {snapshot_root}")
    _validate_integrin_dca_outputs(integrin_dca_root)
    _validate_integrin_fairness_outputs(integrin_fairness_root)
    _validate_integrin_ablation_outputs(integrin_ablation_root)

    output_root.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    roots = {
        "snapshot": snapshot_root,
        "manuscript": manuscript_root,
        "repository": repository_root,
        "integrin_dca": integrin_dca_root,
        "integrin_fairness": integrin_fairness_root,
        "integrin_ablation": integrin_ablation_root,
        "integrin_preprocessing": integrin_preprocessing_root,
    }
    declared_roots = {
        "analysis-snapshot": snapshot_root,
        "integrin-dca": integrin_dca_root,
        "integrin-fairness": integrin_fairness_root,
        "integrin-ablation": integrin_ablation_root,
        "integrin-preprocessing": integrin_preprocessing_root,
    }
    for spec in (
        *SNAPSHOT_FILES,
        *INTEGRIN_DCA_FILES,
        *INTEGRIN_FAIRNESS_FILES,
        *INTEGRIN_ABLATION_FILES,
    ):
        source = roots[spec.source_root] / spec.source_path
        if not source.is_file():
            raise FileNotFoundError(f"required canonical source is missing: {source}")
        destination = output_root / spec.destination
        changed = _copy_curated_file(
            source,
            destination,
            manuscript_root,
            repository_root,
            declared_roots,
        )
        transformations = ["workstation_path_aliases_only"] if changed else ["copied_byte_for_byte"]
        aggregate_provenance: tuple[Path, str, str] | None = None
        if spec.destination == "model_comparison/source_data.csv":
            aggregate_provenance = _normalize_model_comparison_provenance(destination)
            transformations = [
                *(["workstation_path_aliases"] if changed else []),
                "normalized_public_provenance_labels",
                "linked_aggregate_only_rows_to_public_sidecar",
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
                _source_label(
                    source,
                    manuscript_root,
                    repository_root,
                    declared_roots,
                ),
                _sha256(source),
                transformations,
            )
        )
        if aggregate_provenance is not None:
            provenance_path, provenance_source_path, provenance_source_sha256 = aggregate_provenance
            entries.append(
                _generated_entry(
                    output_root,
                    provenance_path,
                    f"manuscript://{provenance_source_path}",
                    provenance_source_sha256,
                    [
                        "selected_aggregate_only_model_comparison_rows",
                        "preserved_reported_decimal_strings",
                        "documented_missing_seed_level_values",
                    ],
                )
            )

    aggregate_source = integrin_ablation_root / "condition_aggregate.csv"
    aggregate_source_sha = _sha256(aggregate_source)
    aggregate_paths = _write_integrin_ablation_tables(integrin_ablation_root, output_root)
    for aggregate_path in aggregate_paths:
        entries.append(
            _generated_entry(
                output_root,
                aggregate_path,
                _source_label(
                    aggregate_source,
                    manuscript_root,
                    repository_root,
                    declared_roots,
                ),
                aggregate_source_sha,
                [
                    "selected_conditions_from_evaluator_aggregate",
                    "validated_against_complete_seedwise_and_per_sequence_outputs",
                    "sample_sd_recomputed_from_ten_seed_rows",
                ],
            )
        )

    preprocessing_source = integrin_preprocessing_root / "rapt3_36nt_qc.json"
    preprocessing_paths = _write_integrin_preprocessing_qc(
        integrin_preprocessing_root,
        output_root,
    )
    for preprocessing_path in preprocessing_paths:
        entries.append(
            _generated_entry(
                output_root,
                preprocessing_path,
                _source_label(
                    preprocessing_source,
                    manuscript_root,
                    repository_root,
                    declared_roots,
                ),
                _sha256(preprocessing_source),
                [
                    "validated_bound_artifact_hashes_and_sizes",
                    "recomputed_fixed_length_counts_from_canonical_csv",
                    "removed_private_absolute_paths",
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
            _source_label(
                mapping_source,
                manuscript_root,
                repository_root,
                declared_roots,
            ),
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
        "source_snapshot": snapshot_root.name,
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
        help="Manuscript repository used for manuscript inputs and path sanitization",
    )
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=repository_root.parent / "manuscript" / "outputs" / SNAPSHOT_NAME,
        help=f"Canonical bulk analysis snapshot (default: outputs/{SNAPSHOT_NAME})",
    )
    parser.add_argument(
        "--integrin-dca-root",
        type=Path,
        required=True,
        help="Canonical 36-nt Integrin DCA partial-correlation output directory",
    )
    parser.add_argument(
        "--integrin-fairness-root",
        type=Path,
        required=True,
        help="Canonical 36-nt Integrin representative-checkpoint fairness output directory",
    )
    parser.add_argument(
        "--integrin-ablation-root",
        type=Path,
        required=True,
        help="Complete 8-condition x 10-seed Integrin ablation evaluator output directory",
    )
    parser.add_argument(
        "--integrin-preprocessing-root",
        type=Path,
        required=True,
        help="Canonical R3-R6 Integrin 36-nt preprocessing QC output directory",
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
            build_bundle(
                args.manuscript_root,
                repository_root,
                rebuilt,
                snapshot_root=args.snapshot_root,
                integrin_dca_root=args.integrin_dca_root,
                integrin_fairness_root=args.integrin_fairness_root,
                integrin_ablation_root=args.integrin_ablation_root,
                integrin_preprocessing_root=args.integrin_preprocessing_root,
            )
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
    build_bundle(
        args.manuscript_root,
        repository_root,
        temporary,
        snapshot_root=args.snapshot_root,
        integrin_dca_root=args.integrin_dca_root,
        integrin_fairness_root=args.integrin_fairness_root,
        integrin_ablation_root=args.integrin_ablation_root,
        integrin_preprocessing_root=args.integrin_preprocessing_root,
    )
    if output_root.exists():
        shutil.rmtree(output_root)
    temporary.rename(output_root)
    print(f"Wrote publication source-data bundle: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
