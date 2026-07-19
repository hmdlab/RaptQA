from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DATA_ROOT = REPO_ROOT / "paper_results" / "source_data"
PAPER_SEEDS = {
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
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_publication_source_data_manifest_is_complete_and_valid() -> None:
    manifest_path = SOURCE_DATA_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 1
    assert manifest["source_snapshot"] == "analysis_completion_20260714"
    recorded = {entry["path"]: entry for entry in manifest["files"]}
    expected = {
        path.relative_to(SOURCE_DATA_ROOT).as_posix()
        for path in SOURCE_DATA_ROOT.rglob("*")
        if path.is_file() and path != manifest_path
    }

    assert set(recorded) == expected
    for relative, entry in recorded.items():
        path = SOURCE_DATA_ROOT / relative
        assert entry["size_bytes"] == path.stat().st_size
        assert entry["sha256"] == _sha256(path)
        assert re.fullmatch(r"[0-9a-f]{64}", entry["source"]["sha256"])
        assert not Path(entry["source"]["path"]).is_absolute()


def test_publication_source_data_contains_no_private_absolute_paths() -> None:
    forbidden = (b"/home/", b"/Users/", b"C:\\Users\\")
    for path in SOURCE_DATA_ROOT.rglob("*"):
        if path.is_file():
            payload = path.read_bytes()
            assert not any(marker in payload for marker in forbidden), path


def test_publication_source_data_covers_all_targets_and_training_seeds() -> None:
    dca = pd.read_csv(SOURCE_DATA_ROOT / "dca" / "ais_precision_seedwise.csv")
    rbm_tg2 = pd.read_csv(SOURCE_DATA_ROOT / "rbm" / "tg2_ten_seed" / "seedwise_summary.csv")
    spr = pd.read_csv(SOURCE_DATA_ROOT / "spr" / "candidate_source_data.csv")

    assert set(dca["dataset"]) == {"RAPT1", "RAPT3", "RAPT4"}
    for dataset in ("RAPT1", "RAPT3", "RAPT4"):
        assert set(dca.loc[dca["dataset"] == dataset, "training_seed"]) == PAPER_SEEDS
    assert set(rbm_tg2["training_seed"]) == PAPER_SEEDS
    assert set(spr["dataset"]) == {"RAPT1", "RAPT3", "RAPT4"}


def test_integrin_dca_partial_correlation_source_data_are_included() -> None:
    root = SOURCE_DATA_ROOT / "dca" / "RAPT3" / "partial_correlation"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    seedwise = pd.read_csv(root / "per_seed.csv")
    per_sequence = pd.read_csv(root / "per_sequence.csv")

    assert summary["n_training_seeds"] == 10
    assert set(summary["training_seeds"]) == PAPER_SEEDS
    assert summary["n_sequences_per_seed"] == 60
    assert summary["gc_partial_pearson_r_mean"] == pytest.approx(-0.5051023237007313)
    assert summary["gc_partial_pearson_r_sd_sample_ddof1"] == pytest.approx(0.0018158110186061297)
    assert set(seedwise["training_seed"]) == PAPER_SEEDS
    assert len(seedwise) == 10
    assert len(per_sequence) == 600


def test_publication_solver_data_are_the_canonical_280_seed_results() -> None:
    seedwise = pd.read_csv(SOURCE_DATA_ROOT / "solver" / "seedwise_minimum.csv")
    rank_summary = pd.read_csv(SOURCE_DATA_ROOT / "solver" / "rank_summary.csv")

    assert len(seedwise) == 3 * 2 * 280
    assert set(seedwise["dataset"]) == {"RAPT1", "RAPT3", "RAPT4"}
    assert set(seedwise["method"]) == {"neal", "ptemcee"}
    assert (seedwise.groupby(["dataset", "method"]).size() == 280).all()
    assert set(rank_summary["method"]) == {
        "fixstars_constraint_ns1000",
        "fujitsu_da_ns1000",
        "neal",
        "ptemcee",
        "rbm_gibbs_sa_10x",
        "sqbm_ns1000",
    }


def test_figure_and_table_source_map_has_no_unmapped_empirical_items() -> None:
    mapping = pd.read_csv(SOURCE_DATA_ROOT / "figure_table_source_map.csv")

    assert {"figure", "table"}.issubset(set(mapping["item_type"]))
    assert "pending_external_archive" not in set(mapping["source_requirement"])
    empirical = mapping.loc[mapping["source_requirement"] == "empirical"]
    assert not empirical.empty
    assert empirical["source_data"].notna().all()
    assert (empirical["source_data"].str.strip() != "").all()
    for value in empirical["source_data"]:
        for relative in value.split(";"):
            assert (SOURCE_DATA_ROOT / relative.strip()).is_file(), relative


def test_overview_provenance_identifies_the_manual_presentation_export() -> None:
    mapping = pd.read_csv(SOURCE_DATA_ROOT / "figure_table_source_map.csv")
    row = mapping.loc[mapping["item_id"] == "figs/overview.png"].iloc[0]

    assert row["source_requirement"] == "conceptual"
    assert "manual" in row["note"].lower()
    assert "pptx" in row["note"].lower()
    assert "code-generated" not in row["note"].lower()


def test_qubo_figure_parameters_contain_only_reproduction_settings() -> None:
    parameters = json.loads(
        (SOURCE_DATA_ROOT / "figures" / "qubo_figure_parameters.json").read_text(encoding="utf-8")
    )

    assert set(parameters) == {
        "TG2_baseline_line",
        "baseline_by_dataset",
        "distance_bins",
        "objective_bins",
    }


def _csv_rows(relative: str) -> list[dict[str, str]]:
    with (SOURCE_DATA_ROOT / relative).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_published_ablation_aggregates_are_transcribed_exactly() -> None:
    rows = _csv_rows("ablation/integrin_component_ablation_aggregates.csv")
    selected = {
        row["condition_id"]: (
            row["nll_mean_nats_per_nt"],
            row["nll_sd_sample"],
            row["delta_nll_vs_reference_nats_per_nt"],
            row["delta_nll_as_published"],
            row["gc_partial_r_mean"],
            row["gc_partial_r_sd_sample"],
            row["gc_partial_nominal_p_lt_0_05_seed_count"],
            row["gc_partial_nominal_p_ge_0_05_seed_count"],
        )
        for row in rows
    }

    assert selected == {
        "reference": ("0.929", "0.012", "0.000", "---", "-0.556", "0.022", "10", "0"),
        "freeze_g": ("0.990", "0.007", "+0.061", "+0.061", "-0.480", "0.011", "10", "0"),
        "minus_pcd": ("1.610", "0.022", "+0.681", "+0.681", "+0.039", "0.169", "2", "8"),
    }
    assert {row["n_training_seeds"] for row in rows} == {"10"}
    assert {row["seedwise_rows_included"] for row in rows} == {"false"}


def test_published_l1sq_sensitivity_aggregates_are_transcribed_exactly() -> None:
    rows = _csv_rows("ablation/integrin_l1sq_sensitivity_aggregates.csv")
    selected = {
        row["lambda_sq"]: (
            row["nll_mean_nats_per_nt"],
            row["nll_sd_sample"],
            row["delta_nll_vs_reference_nats_per_nt"],
            row["delta_nll_as_published"],
            row["gc_partial_r_mean"],
            row["gc_partial_r_sd_sample"],
            row["gc_partial_nominal_p_lt_0_05_seed_count"],
        )
        for row in rows
    }

    assert selected == {
        "0": ("0.880", "0.018", "-0.049", "-0.049", "-0.492", "0.016", "10"),
        "1e-4": ("0.900", "0.021", "-0.029", "-0.029", "-0.498", "0.016", "10"),
        "3e-4": ("0.922", "0.009", "-0.007", "-0.007", "-0.506", "0.023", "10"),
        "1e-3": ("0.929", "0.012", "0.000", "---", "-0.556", "0.022", "10"),
        "3e-3": ("0.945", "0.004", "+0.016", "+0.016", "-0.544", "0.025", "10"),
        "1e-2": ("0.985", "0.006", "+0.056", "+0.056", "-0.381", "0.015", "10"),
    }
    assert {row["gc_partial_nominal_p_ge_0_05_seed_count"] for row in rows} == {"0"}
    assert {row["seedwise_rows_included"] for row in rows} == {"false"}


def test_transcribed_aggregate_provenance_is_pinned_in_manifest() -> None:
    manifest = json.loads((SOURCE_DATA_ROOT / "manifest.json").read_text(encoding="utf-8"))
    entries = {entry["path"]: entry for entry in manifest["files"]}
    for relative in (
        "ablation/integrin_component_ablation_aggregates.csv",
        "ablation/integrin_l1sq_sensitivity_aggregates.csv",
    ):
        rows = _csv_rows(relative)
        assert {row["provenance_status"] for row in rows} == {
            "exact_published_aggregate_transcribed_from_tex"
        }
        assert {row["source_tex_path"] for row in rows} == {"tex/appendix.tex"}
        assert {row["source_tex_sha256"] for row in rows} == {entries[relative]["source"]["sha256"]}
        assert entries[relative]["source"]["path"] == "tex/appendix.tex"


def test_publication_figure_renderer_smoke(tmp_path: Path) -> None:
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/analysis/render_publication_figures.py"),
        "--source-data",
        str(SOURCE_DATA_ROOT),
        "--output-dir",
        str(tmp_path),
        "--figures",
        "model-comparison,per-sequence,spr,solver-ranks",
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)

    assert {path.name for path in tmp_path.glob("*.pdf")} == {
        "model_comparison.pdf",
        "per_sequence_comparison.pdf",
        "solver_rank_curves.pdf",
        "spr_relationships.pdf",
    }
