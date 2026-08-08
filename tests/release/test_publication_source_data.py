from __future__ import annotations

import bz2
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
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
BUILDER_PATH = REPO_ROOT / "scripts/analysis/build_publication_source_data.py"
BUILDER_SPEC = importlib.util.spec_from_file_location(
    "build_publication_source_data",
    BUILDER_PATH,
)
assert BUILDER_SPEC is not None and BUILDER_SPEC.loader is not None
builder = importlib.util.module_from_spec(BUILDER_SPEC)
sys.modules[BUILDER_SPEC.name] = builder
BUILDER_SPEC.loader.exec_module(builder)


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


def test_aggregate_only_model_comparison_provenance_is_self_contained() -> None:
    source_table = SOURCE_DATA_ROOT / "model_comparison" / "source_data.csv"
    rows = list(csv.DictReader(source_table.open(encoding="utf-8", newline="")))
    aggregate_only = [
        row
        for row in rows
        if row["source_status"] in {"manuscript_reported_aggregate", "archived_source_aggregate"}
    ]

    assert {(row["dataset"], row["model"], row["source_status"]) for row in aggregate_only} == {
        ("RAPT3", "single_beta_rbm", "manuscript_reported_aggregate"),
        ("RAPT4", "single_beta_rbm", "manuscript_reported_aggregate"),
        ("RAPT4", "multi_beta_rbm", "archived_source_aggregate"),
    }
    assert not any(row["source_status"] == "git_archived_aggregate" for row in rows)

    provenance_path = SOURCE_DATA_ROOT / "model_comparison" / "aggregate_only_values.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["schema_version"] == 1
    assert provenance["seed_level_values_in_release"] is False
    assert provenance["archived_source_record"]["source_available_in_release"] is False
    assert re.fullmatch(r"[0-9a-f]{64}", provenance["archived_source_record"]["sha256"])
    assert len(provenance["rows"]) == 3
    provenance_rows = {(row["dataset"], row["model"]): row for row in provenance["rows"]}
    compared_fields = (
        "dataset",
        "target",
        "metric",
        "model",
        "mean",
        "sd",
        "n_seeds",
        "n_sequences_per_seed",
        "source_status",
        "uncertainty_status",
        "value_precision",
    )
    for row in aggregate_only:
        assert row["source_path"] == "model_comparison/aggregate_only_values.json"
        assert row["source_sha256"] == _sha256(provenance_path)
        sidecar_row = provenance_rows[(row["dataset"], row["model"])]
        assert {field: sidecar_row[field] for field in compared_fields} == {
            field: row[field] for field in compared_fields
        }


def test_publication_source_data_contains_no_private_absolute_paths() -> None:
    forbidden = (b"/home/", b"/Users/", b"C:\\Users\\")
    for path in SOURCE_DATA_ROOT.rglob("*"):
        if path.is_file():
            payload = path.read_bytes()
            assert not any(marker in payload for marker in forbidden), path


def test_publication_source_data_includes_validated_integrin_36nt_qc() -> None:
    contract_path = SOURCE_DATA_ROOT / "preprocessing" / "RAPT3_36nt_contract.json"
    table_path = SOURCE_DATA_ROOT / "preprocessing" / "RAPT3_36nt_qc_by_round.csv"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(table_path.open(encoding="utf-8", newline="")))

    assert contract["forward_extraction_anchor_dna"] == ("AATACGACTCACTATAGGGAGAACTTCGACCAGAAG")
    assert contract["forward_anchor_match"] == (
        "exact substring anywhere in read; upstream bases unconstrained"
    )
    assert contract["validation"]["canonical_artifact_hashes_and_sizes_verified"] is True
    assert contract["validation"]["filtering_counts_recomputed_from_raw_fastq"] is True
    assert contract["validation"]["fixed_length_counts_recomputed_from_canonical_csv"] is True
    assert contract["validation"]["raw_fastq_and_canonical_csv_sequence_counts_match"] is True
    assert [
        (
            int(row["round"]),
            row["run_accession"],
            int(row["raw_reads"]),
            int(row["no_forward_anchor"]),
            int(row["no_reverse_anchor"]),
            int(row["wrong_length_or_invalid"]),
            int(row["filtered_fixed_length_reads"]),
            int(row["filtered_fixed_length_unique"]),
            row["raw_fastq_sha256"],
            row["canonical_count_csv_sha256"],
        )
        for row in rows
    ] == [
        (
            3,
            "DRR201870",
            146_505,
            10_315,
            31_902,
            28_672,
            75_616,
            73_521,
            "9098e01f7cc50ca61cd8720d14df3ffedea1c50d072f9c60b6929e0883b663dd",
            "c101ce39f4a3f4b8ebdc1894346cdaaa08f62d5295a93b03011e8e1849cc4aa5",
        ),
        (
            4,
            "DRR201871",
            121_185,
            8_178,
            28_299,
            25_675,
            59_033,
            31_662,
            "6b44594eed3eb81aee885e77a35f420b0049a99c9db277c99bd122c922ea778c",
            "cd358d427dcec05055fd211bc08d0a9ea5557490ff5aade50bc5a0c29fdcbc03",
        ),
        (
            5,
            "DRR201872",
            116_917,
            7_111,
            24_253,
            26_744,
            58_809,
            13_792,
            "ac43efcf2ce1764fd2b7616e4a1301697927ebaeded9dcd93bd72d760a86b84c",
            "46374ce753e998ea150ca03f5db7b9001643f7202aeb03cb7b2f61cbb7f49753",
        ),
        (
            6,
            "DRR201873",
            82_488,
            6_572,
            16_612,
            24_168,
            35_136,
            6_181,
            "ea2f56e3b9cfbf9d135b62b442fe950f31bc23fb7df41c993280239cd81f69c3",
            "2b42c95d5649943544be0ae65778c96765b9e5523af88e56e31a49ca3f930002",
        ),
    ]
    for row in rows:
        raw = int(row["raw_reads"])
        filtered = int(row["filtered_fixed_length_reads"])
        unique = int(row["filtered_fixed_length_unique"])
        assert float(row["filtered_over_raw_fraction"]) == pytest.approx(filtered / raw)
        assert float(row["unique_over_raw_fraction"]) == pytest.approx(unique / raw)
        assert float(row["unique_over_filtered_fraction"]) == pytest.approx(unique / filtered)
    assert [
        round(float(row["unique_sequence_gc_fraction_mean_unweighted"]), 2) for row in rows
    ] == [
        0.55,
        0.54,
        0.54,
        0.54,
    ]
    mappings = {
        row["item_id"]: row["source_data"]
        for row in csv.DictReader(
            (SOURCE_DATA_ROOT / "figure_table_source_map.csv").open(
                encoding="utf-8",
                newline="",
            )
        )
    }
    assert mappings["tab:round_summary_RAPT3"] == ("preprocessing/RAPT3_36nt_qc_by_round.csv")
    assert mappings["tab:filter_failures_RAPT3"] == ("preprocessing/RAPT3_36nt_qc_by_round.csv")
    assert mappings["tab:filtering_parameters_RAPT3"] == ("preprocessing/RAPT3_36nt_contract.json")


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
    assert set(seedwise["training_seed"]) == PAPER_SEEDS
    assert len(seedwise) == 10
    partial_values = seedwise["gc_partial_pearson_r"].tolist()
    assert summary["gc_partial_pearson_r_mean"] == pytest.approx(statistics.fmean(partial_values))
    assert summary["gc_partial_pearson_r_sd_sample_ddof1"] == pytest.approx(
        statistics.stdev(partial_values)
    )
    expected_n = summary["n_sequences_per_seed"]
    assert set(seedwise["n_sequences"]) == {expected_n}
    assert set(per_sequence.groupby("training_seed").size()) == {expected_n}
    if (SOURCE_DATA_ROOT / "ablation" / "evaluator" / "manifest.json").is_file():
        assert expected_n == builder.INTEGRIN_PARTIAL_N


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

    mapping = pd.read_csv(SOURCE_DATA_ROOT / "figure_table_source_map.csv")
    rank_figures = mapping.loc[
        (mapping["item_type"] == "figure") & mapping["item_id"].str.contains("rank_curve")
    ]
    assert len(rank_figures) == 4
    assert set(rank_figures["note"]) == {"280-seed solver comparison reported in the manuscript"}
    assert (
        builder._figure_note(
            {
                "figure_path": "figs/fig_rank_curve_legend.pdf",
                "machine_readable_source_status": "legacy source CSV; rerun pending",
            }
        )
        == "280-seed solver comparison reported in the manuscript"
    )


def test_publication_source_data_uses_reader_facing_provenance_language() -> None:
    readme = (SOURCE_DATA_ROOT / "README.md").read_text(encoding="utf-8")
    provenance = (SOURCE_DATA_ROOT / "model_comparison" / "aggregate_only_values.json").read_text(
        encoding="utf-8"
    )
    mapping = pd.read_csv(SOURCE_DATA_ROOT / "figure_table_source_map.csv")
    notes = "\n".join(mapping["note"].fillna("").astype(str))

    for text in (readme, provenance, notes):
        assert "pre-release provenance audit" not in text
        assert "pre_release" not in text
    assert "analysis_completion" not in notes
    assert "canonical top-1000 objective/distance audit" not in notes
    assert "published sensorgram graphic" not in notes


def test_figure_and_table_source_map_has_no_unmapped_empirical_items() -> None:
    mapping = pd.read_csv(SOURCE_DATA_ROOT / "figure_table_source_map.csv")

    assert {"figure", "table"}.issubset(set(mapping["item_type"]))
    assert "pending_external_archive" not in set(mapping["source_requirement"])
    assert "figs/fig_spr_tg2_supp.pdf" in set(mapping["item_id"])
    assert "tab:threshold_model_performance" not in set(mapping["item_id"])
    empirical = mapping.loc[mapping["source_requirement"] == "empirical"]
    assert not empirical.empty
    assert empirical["source_data"].notna().all()
    assert (empirical["source_data"].str.strip() != "").all()
    for value in empirical["source_data"]:
        for relative in value.split(";"):
            assert (SOURCE_DATA_ROOT / relative.strip()).is_file(), relative


def test_sensorgram_provenance_covers_all_mapped_graphics() -> None:
    provenance_path = SOURCE_DATA_ROOT / "spr" / "sensorgram_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    graphics = {
        entry["figure_id"]: (entry["pptx_member"], entry["sha256"])
        for entry in provenance["embedded_sensorgram_graphics"]
    }
    assert graphics == {
        "fig_spr_rapt1_sensorgram_a": (
            "ppt/media/image4.emf",
            "ee9e9de5d4027ab4ed2ac85f2c81468abebcc291aac382a6547656a86e90f8d7",
        ),
        "fig_spr_rapt1_sensorgram_b": (
            "ppt/media/image5.emf",
            "2c27c22063a4c117e4e574f05d3447db8b9554e59968371a3a466f18d93cdb4a",
        ),
        "fig_spr_rapt3_sensorgram": (
            "ppt/media/image6.emf",
            "18c0c9303bdb4b5ea6f1dccca28b8061162429126aa64006b6d2ecf8b3fbf768",
        ),
        "fig_spr_rapt4_sensorgram": (
            "ppt/media/image7.emf",
            "2879f03a90239526078d499400f135be8efa44d6921426c253e4ee45869f9ecb",
        ),
    }
    mapping = pd.read_csv(SOURCE_DATA_ROOT / "figure_table_source_map.csv")
    mapped_sensorgrams = {
        Path(item_id).stem
        for item_id in mapping.loc[
            (mapping["item_type"] == "figure") & mapping["item_id"].str.contains("sensorgram"),
            "item_id",
        ]
    }
    assert mapped_sensorgrams == set(graphics)
    assert provenance["selected_measurement_deck"] == {
        "filename": "260227 解析結果.pptx",
        "sha256": "3830de15fe96e8c9d46de0da8ee33bbd6fe033894c445148a261362aabf16f9b",
    }
    assert provenance["numeric_sensorgram_time_series_included"] is False
    extraction_script = REPO_ROOT / provenance["extraction_script"]["path"]
    assert provenance["extraction_script"]["sha256"] == _sha256(extraction_script)


def test_overview_pdf_is_treated_as_a_conceptual_manual_export() -> None:
    figure = {
        "figure_path": "figs/overview.pdf",
        "machine_readable_source_status": "conceptual figure",
    }

    assert builder._figure_source(figure["figure_path"]) == ("conceptual", "", "")
    note = builder._figure_note(figure).lower()
    assert "manual" in note
    assert "pptx" in note


def test_overview_provenance_identifies_the_manual_presentation_export() -> None:
    mapping = pd.read_csv(SOURCE_DATA_ROOT / "figure_table_source_map.csv")
    row = mapping.loc[mapping["item_id"] == "figs/overview.pdf"].iloc[0]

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


def test_published_ablation_aggregates_are_derived_from_evaluator_when_present() -> None:
    rows = _csv_rows("ablation/integrin_component_ablation_aggregates.csv")
    assert [row["condition_id"] for row in rows] == [
        "reference",
        "freeze_g",
        "minus_pcd",
    ]
    evaluator_path = SOURCE_DATA_ROOT / "ablation" / "evaluator" / "condition_aggregate.csv"
    if not evaluator_path.is_file():
        return

    evaluator_rows = {
        row["condition"]: row for row in _csv_rows("ablation/evaluator/condition_aggregate.csv")
    }
    mapping = {"reference": "reference", "freeze_g": "freeze_g", "minus_pcd": "cd2"}
    for row in rows:
        evaluator = evaluator_rows[mapping[row["condition_id"]]]
        assert row["nll_mean_nats_per_nt"] == evaluator["nll_mean_nats_per_nt"]
        assert row["nll_sd_sample"] == evaluator["nll_sd_sample_ddof1"]
        assert row["gc_partial_r_mean"] == evaluator["partial_r_mean"]
        assert row["gc_partial_r_sd_sample"] == evaluator["partial_r_sd_sample_ddof1"]
        assert (
            row["gc_partial_nominal_p_lt_0_05_seed_count"]
            == evaluator["partial_nominal_p_lt_0_05_seed_count"]
        )
        assert (
            row["gc_partial_nominal_p_ge_0_05_seed_count"]
            == evaluator["partial_nominal_p_ge_0_05_seed_count"]
        )
        assert row["gc_partial_n_sequences_per_seed"] == str(builder.INTEGRIN_PARTIAL_N)
        assert row["nll_n_sequences_per_seed"] == str(builder.INTEGRIN_NLL_N)
        assert row["provenance_status"] == "recomputed_from_seedwise_evaluator_outputs"
        assert row["seedwise_rows_included"] == "true"
    assert rows[0]["delta_nll_as_published"] == "---"
    assert all(re.fullmatch(r"[+-]\d+\.\d{3}", row["delta_nll_as_published"]) for row in rows[1:])


def test_published_l1sq_sensitivity_aggregates_are_derived_when_present() -> None:
    rows = _csv_rows("ablation/integrin_l1sq_sensitivity_aggregates.csv")
    assert [row["lambda_sq"] for row in rows] == [
        "0",
        "1e-4",
        "3e-4",
        "1e-3",
        "3e-3",
        "1e-2",
    ]
    evaluator_path = SOURCE_DATA_ROOT / "ablation" / "evaluator" / "condition_aggregate.csv"
    if not evaluator_path.is_file():
        return

    evaluator_rows = {
        row["condition"]: row for row in _csv_rows("ablation/evaluator/condition_aggregate.csv")
    }
    mapping = {
        "0": "l1sq_0",
        "1e-4": "l1sq_1e-4",
        "3e-4": "l1sq_3e-4",
        "1e-3": "reference",
        "3e-3": "l1sq_3e-3",
        "1e-2": "l1sq_1e-2",
    }
    for row in rows:
        evaluator = evaluator_rows[mapping[row["lambda_sq"]]]
        assert row["nll_mean_nats_per_nt"] == evaluator["nll_mean_nats_per_nt"]
        assert row["nll_sd_sample"] == evaluator["nll_sd_sample_ddof1"]
        assert row["gc_partial_r_mean"] == evaluator["partial_r_mean"]
        assert row["gc_partial_r_sd_sample"] == evaluator["partial_r_sd_sample_ddof1"]
        assert row["provenance_status"] == "recomputed_from_seedwise_evaluator_outputs"
        assert row["seedwise_rows_included"] == "true"
    reference = next(row for row in rows if row["reference_setting"] == "true")
    assert reference["delta_nll_as_published"] == "---"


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
        "fig_spr_main.pdf",
        "fig_spr_tg2_supp.pdf",
        "model_comparison.pdf",
        "per_sequence_comparison.pdf",
        "solver_rank_curves.pdf",
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _materialize_integrin_preprocessing_qc_fixture(root: Path) -> Path:
    runs = {
        3: ("DRR201870", 7, 1, 2, 1, 3, 1),
        4: ("DRR201871", 7, 1, 2, 1, 3, 1),
        5: ("DRR201872", 7, 1, 2, 1, 3, 1),
        6: ("DRR201873", 7, 1, 2, 1, 3, 1),
    }
    rounds: list[dict[str, object]] = []
    for round_number, values in runs.items():
        (
            accession,
            raw_reads,
            no_forward,
            no_reverse,
            wrong_length,
            filtered_reads,
            unique_sequences,
        ) = values
        raw_path = root / "private_raw" / f"{accession}.fastq.bz2"
        count_path = root / "counts" / f"RAPT3-{round_number}R_Result_Counts.csv"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        count_path.parent.mkdir(parents=True, exist_ok=True)
        forward = "AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
        reverse = "TATGTGCGCATACATGGATCCTC"
        sequences = [
            "C" * 60,
            forward + "A" * 40,
            forward + "C" * 40,
            forward + "A" * 39 + reverse,
            forward + "A" * 40 + reverse,
            forward + "A" * 40 + reverse,
            forward + "A" * 40 + reverse,
        ]
        fastq = "".join(
            f"@read_{index}\n{sequence}\n+\n{'I' * len(sequence)}\n"
            for index, sequence in enumerate(sequences)
        )
        raw_path.write_bytes(bz2.compress(fastq.encode()))
        count_path.write_text(
            "Aptamer_sequence,read_counts\n" f"{'A' * 40},{filtered_reads}\n",
            encoding="utf-8",
        )
        rounds.append(
            {
                "round": round_number,
                "run_accession": accession,
                "raw_fastq": {
                    "path": str(raw_path.resolve()),
                    "sha256": _sha256(raw_path),
                    "size_bytes": raw_path.stat().st_size,
                },
                "canonical_count_csv": {
                    "path": str(count_path.resolve()),
                    "sha256": _sha256(count_path),
                    "size_bytes": count_path.stat().st_size,
                },
                "filtering": {
                    "raw_reads": raw_reads,
                    "no_forward_anchor": no_forward,
                    "no_reverse_anchor": no_reverse,
                    "wrong_length_or_invalid": wrong_length,
                    "filtered_fixed_length_reads": filtered_reads,
                    "filtered_fixed_length_unique": unique_sequences,
                },
                "fixed_length_sequence_counts_match_canonical_csv_exactly": True,
            }
        )
    qc_path = root / "rapt3_36nt_qc.json"
    qc_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "analysis": "RAPT3 raw-FASTQ preprocessing QC with canonical 36-nt anchor",
                "dataset": "RAPT3",
                "study_accession": "DRA009384",
                "forward_extraction_anchor_dna": ("AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"),
                "forward_anchor_length_nt": 36,
                "forward_anchor_match": (
                    "exact substring anywhere in read; upstream bases unconstrained"
                ),
                "reverse_anchor_dna": "TATGTGCGCATACATGGATCCTC",
                "reverse_anchor_length_nt": 23,
                "intervening_region_length_nt": 40,
                "rounds": rounds,
                "validation": {
                    "status": "passed",
                    "round_count": 4,
                    "all_fixed_length_counts_match": True,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return qc_path


def test_integrin_preprocessing_qc_is_validated_and_made_portable(
    tmp_path: Path,
) -> None:
    qc_root = tmp_path / "qc"
    _materialize_integrin_preprocessing_qc_fixture(qc_root)
    output_root = tmp_path / "source_data"

    generated = builder._write_integrin_preprocessing_qc(qc_root, output_root)

    assert {path.relative_to(output_root).as_posix() for path in generated} == {
        "preprocessing/RAPT3_36nt_contract.json",
        "preprocessing/RAPT3_36nt_qc_by_round.csv",
    }
    rows = list(
        csv.DictReader(
            (output_root / "preprocessing/RAPT3_36nt_qc_by_round.csv").open(
                encoding="utf-8",
                newline="",
            )
        )
    )
    assert [int(row["round"]) for row in rows] == [3, 4, 5, 6]
    assert [row["run_accession"] for row in rows] == [
        "DRR201870",
        "DRR201871",
        "DRR201872",
        "DRR201873",
    ]
    for row in rows:
        assert int(row["raw_reads"]) == (
            int(row["no_forward_anchor"])
            + int(row["no_reverse_anchor"])
            + int(row["wrong_length_or_invalid"])
            + int(row["filtered_fixed_length_reads"])
        )
        assert int(row["filtered_fixed_length_unique"]) <= int(row["filtered_fixed_length_reads"])
        assert row["unique_sequence_gc_fraction_mean_unweighted"] == "0"
    contract = json.loads(
        (output_root / "preprocessing/RAPT3_36nt_contract.json").read_text(encoding="utf-8")
    )
    assert contract["forward_extraction_anchor_dna"] == ("AATACGACTCACTATAGGGAGAACTTCGACCAGAAG")
    assert contract["forward_anchor_match"] == (
        "exact substring anywhere in read; upstream bases unconstrained"
    )
    assert contract["study_accession"] == "DRA009384"
    assert contract["reported_37nt_forward_filtering_motif_dna"] == (
        "TAATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
    )
    assert contract["reported_to_operational_relationship"] == (
        "reported 37-nt filtering motif is T plus the operational 36-nt extraction "
        "anchor; extraction does not require or constrain any upstream base"
    )
    assert contract["source_artifacts"][0]["raw_fastq"]["archive_locator"] == (
        "DRA009384/DRR201870"
    )
    assert (
        contract["source_artifacts"][0]["canonical_count_csv"]["repository_path"]
        == "selex_data/RAPT3/processed/counts/RAPT3-3R_Result_Counts.csv"
    )
    for path in generated:
        payload = path.read_bytes()
        assert b"/home/" not in payload
        assert str(tmp_path).encode() not in payload


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("published_37nt_anchor", "36-nt forward anchor"),
        ("category_arithmetic", "exclusion categories"),
        ("input_hash", "raw FASTQ"),
        ("count_hash", "canonical count CSV"),
        ("category_redistribution", "FASTQ recomputation"),
        ("count_sequence_swap", "different 40-nt sequence counts"),
        ("truncated_fastq", "truncated four-line FASTQ"),
    ),
)
def test_integrin_preprocessing_qc_fails_closed(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    qc_root = tmp_path / "qc"
    qc_path = _materialize_integrin_preprocessing_qc_fixture(qc_root)
    payload = json.loads(qc_path.read_text(encoding="utf-8"))
    if mutation == "published_37nt_anchor":
        payload["forward_extraction_anchor_dna"] = "TAATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
        payload["forward_anchor_length_nt"] = 37
    elif mutation == "category_arithmetic":
        payload["rounds"][0]["filtering"]["no_forward_anchor"] += 1
    elif mutation == "input_hash":
        payload["rounds"][0]["raw_fastq"]["sha256"] = "f" * 64
    elif mutation == "count_hash":
        payload["rounds"][0]["canonical_count_csv"]["sha256"] = "f" * 64
    elif mutation == "category_redistribution":
        payload["rounds"][0]["filtering"]["no_forward_anchor"] += 1
        payload["rounds"][0]["filtering"]["no_reverse_anchor"] -= 1
    elif mutation == "count_sequence_swap":
        count_path = Path(payload["rounds"][0]["canonical_count_csv"]["path"])
        count_path.write_text(
            "Aptamer_sequence,read_counts\n" f"{'C' * 40},3\n",
            encoding="utf-8",
        )
        payload["rounds"][0]["canonical_count_csv"].update(
            {
                "sha256": _sha256(count_path),
                "size_bytes": count_path.stat().st_size,
            }
        )
    elif mutation == "truncated_fastq":
        raw_path = Path(payload["rounds"][0]["raw_fastq"]["path"])
        raw_path.write_bytes(bz2.compress(b"@truncated\nACGU\n+\n"))
        payload["rounds"][0]["raw_fastq"].update(
            {
                "sha256": _sha256(raw_path),
                "size_bytes": raw_path.stat().st_size,
            }
        )
    else:
        raise AssertionError(mutation)
    qc_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        builder._write_integrin_preprocessing_qc(
            qc_root,
            tmp_path / "source_data",
        )


def _fixture_sequence(index: int) -> str:
    alphabet = "ACGU"
    suffix: list[str] = []
    value = index
    for _ in range(12):
        suffix.append(alphabet[value % 4])
        value //= 4
    return "ACGU" * 7 + "".join(reversed(suffix))


def _partial_fixture_cohort() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sequence_index in range(builder.INTEGRIN_PARTIAL_N):
        sequence = _fixture_sequence(sequence_index)
        previous_count = 5 + (sequence_index * 3) % 47
        final_count = 5 + (sequence_index * 7 + 2) % 53
        previous_frequency = (previous_count + 0.5) / 100_003.0
        final_frequency = (final_count + 0.5) / 90_001.0
        enrichment = final_frequency / previous_frequency
        rows.append(
            {
                "sequence": sequence,
                "read_count_previous": previous_count,
                "read_count_final": final_count,
                "frequency_previous": previous_frequency,
                "frequency_final": final_frequency,
                "enrichment": enrichment,
                "log10_enrichment": math.log10(enrichment),
                "gc_fraction": (sequence.count("G") + sequence.count("C")) / 40.0,
            }
        )
    return rows


def _fixture_design_score(
    row: dict[str, object],
    row_index: int,
    group_index: int,
) -> float:
    return (
        -0.45 * float(row["log10_enrichment"])
        + 0.3 * float(row["gc_fraction"])
        + math.sin((row_index + 1) * (group_index + 2) * 0.173)
    )


def _refresh_manifest_output(root: Path, filename: str) -> None:
    path = root / filename
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_outputs = manifest["outputs"]
    records = raw_outputs.values() if isinstance(raw_outputs, dict) else raw_outputs
    matching = [record for record in records if Path(record["path"]).name == filename]
    assert len(matching) == 1
    matching[0]["sha256"] = _sha256(path)
    matching[0]["size_bytes"] = path.stat().st_size
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")


def _materialize_dca_36nt_fixture(root: Path) -> tuple[float, float]:
    seeds = sorted(PAPER_SEEDS)
    checkpoint_hashes = {seed: f"{index + 1:064x}" for index, seed in enumerate(seeds)}
    cohort = _partial_fixture_cohort()
    per_seed: list[dict[str, object]] = []
    per_sequence: list[dict[str, object]] = []
    for seed_index, seed in enumerate(seeds):
        selected: list[dict[str, object]] = []
        for sequence_index, cohort_row in enumerate(cohort):
            row = {
                "training_seed": seed,
                "checkpoint_sha256": checkpoint_hashes[seed],
                **cohort_row,
                "fitness_energy_E": _fixture_design_score(
                    cohort_row,
                    sequence_index,
                    seed_index,
                ),
            }
            selected.append(row)
            per_sequence.append(row)
        computed = builder._partial_pearson_statistics(
            [float(row["fitness_energy_E"]) for row in selected],
            [float(row["log10_enrichment"]) for row in selected],
            [float(row["gc_fraction"]) for row in selected],
        )
        per_seed.append(
            {
                "training_seed": seed,
                "checkpoint": f"/training/seed_{seed}/checkpoint_epoch_19999.pth",
                "checkpoint_sha256": checkpoint_hashes[seed],
                "n_sequences": computed["n"],
                "raw_pearson_r": computed["raw_r"],
                "raw_pearson_p": computed["raw_p"],
                "gc_partial_pearson_r": computed["partial_r"],
                "gc_partial_pearson_p_df_n_minus_3": computed["partial_p"],
                "partial_test_degrees_of_freedom": computed["degrees_of_freedom"],
            }
        )
    partial_values = [float(row["gc_partial_pearson_r"]) for row in per_seed]
    mean = statistics.fmean(partial_values)
    sample_sd = statistics.stdev(partial_values)
    _write_rows(root / "partial_correlation_per_seed.csv", per_seed)
    _write_rows(root / "partial_correlation_source_data.csv", per_sequence)
    (root / "partial_correlation_summary.json").write_text(
        json.dumps(
            {
                "n_training_seeds": 10,
                "training_seeds": seeds,
                "n_sequences_per_seed": builder.INTEGRIN_PARTIAL_N,
                "gc_partial_pearson_r_mean": mean,
                "gc_partial_pearson_r_sd_sample_ddof1": sample_sd,
                "per_seed": per_seed,
                "enrichment_metadata": {
                    "n_test_sequences_both_rounds_at_threshold": (builder.INTEGRIN_PARTIAL_N),
                    "forward_primer": builder.INTEGRIN_FORWARD_ANCHOR_RNA,
                },
                "run_provenance": {
                    "schema_version": 1,
                    "canonical_contract": {
                        "dataset": "RAPT3",
                        "previous_round": 5,
                        "final_round": 6,
                        "sequence_length": 40,
                        "rc_threshold_both_rounds": 5,
                        "expected_n": builder.INTEGRIN_PARTIAL_N,
                        "training_seeds": seeds,
                        "primers": {
                            "forward": builder.INTEGRIN_FORWARD_ANCHOR_RNA,
                            "reverse": "UAUGUGCGCAUACAUGGAUCCUC",
                        },
                        "split_sha256": (
                            "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"
                        ),
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return mean, sample_sd


def _materialize_fairness_36nt_fixture(root: Path) -> None:
    conditions = (
        "multi_beta",
        "single_r6_h160",
        "single_all_h160",
        "single_all_h320",
    )
    partial_cohort = _partial_fixture_cohort()
    partial_rows: list[dict[str, object]] = []
    partial_summary: list[dict[str, object]] = []
    partial_statistics: dict[str, dict[str, float | int]] = {}
    per_sequence: list[dict[str, object]] = []
    condition_results: dict[str, dict[str, object]] = {}
    metric_rows: list[dict[str, object]] = []
    per_condition_values: dict[str, dict[str, list[float]]] = {}

    for condition_index, condition in enumerate(conditions):
        checkpoint_sha256 = f"{condition_index + 1:064x}"
        selected_partial: list[dict[str, object]] = []
        for sequence_index, cohort_row in enumerate(partial_cohort):
            row = {
                "condition_id": condition,
                "checkpoint_sha256": checkpoint_sha256,
                **cohort_row,
                "zero_temperature_design_score": _fixture_design_score(
                    cohort_row,
                    sequence_index,
                    condition_index + 20,
                ),
            }
            selected_partial.append(row)
            partial_rows.append(row)
        computed = builder._partial_pearson_statistics(
            [float(row["zero_temperature_design_score"]) for row in selected_partial],
            [float(row["log10_enrichment"]) for row in selected_partial],
            [float(row["gc_fraction"]) for row in selected_partial],
        )
        partial_statistics[condition] = computed
        partial_summary.append(
            {
                "condition_id": condition,
                "n": computed["n"],
                "raw_pearson_r": computed["raw_r"],
                "raw_pearson_p": computed["raw_p"],
                "gc_partial_pearson_r": computed["partial_r"],
                "gc_partial_pearson_p_df_n_minus_3": computed["partial_p"],
                "degrees_of_freedom": computed["degrees_of_freedom"],
                "score_definition": "fixture zero-temperature design score",
            }
        )

        reconstruction_values: list[float] = []
        rc5_reconstruction_values: list[float] = []
        nll_values: list[float] = []
        for sequence_index in range(200):
            sequence = _fixture_sequence(300 + sequence_index)
            is_rc5 = sequence_index < builder.INTEGRIN_NLL_N
            reconstruction = (
                0.12
                + 0.001 * (sequence_index % 17)
                + 0.004 * condition_index
                + 0.0001 * condition_index * (sequence_index % 5)
            )
            nll = (
                0.82
                + 0.002 * (sequence_index % 13)
                + 0.011 * condition_index
                + 0.0002 * condition_index * (sequence_index % 7)
            )
            per_sequence.append(
                {
                    "condition_id": condition,
                    "model_kind": "multi" if condition == "multi_beta" else "single",
                    "checkpoint_sha256": checkpoint_sha256,
                    "dataset_index": sequence_index,
                    "sequence_id": sequence_index,
                    "sequence": sequence,
                    "final_round_read_count": 8 if is_rc5 else 4,
                    "final_round_rank": sequence_index + 1,
                    "in_top_200": True,
                    "read_count_ge_5": is_rc5,
                    "reconstruction_hamming_per_nt": reconstruction,
                    "nll_nats_per_nt": nll if is_rc5 else "",
                }
            )
            reconstruction_values.append(reconstruction)
            if is_rc5:
                rc5_reconstruction_values.append(reconstruction)
                nll_values.append(nll)

        per_condition_values[condition] = {
            "reconstruction_top200": reconstruction_values,
            "reconstruction_rc5_secondary": rc5_reconstruction_values,
            "nll_rc5": nll_values,
        }
        top_mean = statistics.fmean(reconstruction_values)
        rc5_mean = statistics.fmean(rc5_reconstruction_values)
        nll_mean = statistics.fmean(nll_values)
        metric_rows.append(
            {
                "condition_id": condition,
                "checkpoint_sha256": checkpoint_sha256,
                "n_available_training_checkpoints": 1,
                "top200_re_n": 200,
                "top200_re_mean_hamming_per_nt": top_mean,
                "rc5_re_n": builder.INTEGRIN_NLL_N,
                "rc5_re_mean_hamming_per_nt": rc5_mean,
                "rc5_nll_n": builder.INTEGRIN_NLL_N,
                "rc5_nll_mean_nats_per_nt": nll_mean,
                "ais_sem_log_z": 0.1,
                "ais_sem_nll_per_nt": 0.0025,
                "partial_n": builder.INTEGRIN_PARTIAL_N,
                "gc_partial_pearson_r": computed["partial_r"],
                "gc_partial_pearson_p": computed["partial_p"],
            }
        )
        condition_results[condition] = {
            "checkpoint_sha256": checkpoint_sha256,
            "top_200_reconstruction": {
                "n": 200,
                "mean_hamming_per_nt": top_mean,
                "sd_across_sequences_ddof1": statistics.stdev(reconstruction_values),
            },
            "rc5_reconstruction_secondary": {
                "n": builder.INTEGRIN_NLL_N,
                "mean_hamming_per_nt": rc5_mean,
                "sd_across_sequences_ddof1": statistics.stdev(rc5_reconstruction_values),
            },
            "rc5_ais_nll": {
                "n": builder.INTEGRIN_NLL_N,
                "mean_nats_per_nt": nll_mean,
                "sd_across_sequences_ddof1": statistics.stdev(nll_values),
            },
            "partial_correlation": {
                "n": computed["n"],
                "degrees_of_freedom": computed["degrees_of_freedom"],
                "r": computed["partial_r"],
                "p_value": computed["partial_p"],
            },
        }

    pairwise_rows: list[dict[str, object]] = []
    for comparator in conditions[1:]:
        for metric in (
            "reconstruction_top200",
            "reconstruction_rc5_secondary",
            "nll_rc5",
        ):
            paired = builder._paired_statistics(
                per_condition_values["multi_beta"][metric],
                per_condition_values[comparator][metric],
            )
            pairwise_rows.append(
                {
                    "metric": metric,
                    "first_condition": "multi_beta",
                    "second_condition": comparator,
                    **paired,
                }
            )

    _write_rows(root / "checkpoint_metric_summary.csv", metric_rows)
    _write_rows(root / "partial_correlation_summary.csv", partial_summary)
    _write_rows(root / "partial_correlation_source_data.csv", partial_rows)
    _write_rows(root / "per_sequence_metrics.csv", per_sequence)
    _write_rows(root / "pairwise_comparisons.csv", pairwise_rows)
    (root / "summary.json").write_text(
        json.dumps({"analysis": "fixture", "condition_results": condition_results}) + "\n",
        encoding="utf-8",
    )
    outputs = [
        root / name
        for name in (
            "checkpoint_metric_summary.csv",
            "partial_correlation_summary.csv",
            "partial_correlation_source_data.csv",
            "per_sequence_metrics.csv",
            "pairwise_comparisons.csv",
            "summary.json",
        )
    ]
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evaluation_only": True,
                "checkpoint_parameters_updated": False,
                "protocol": {
                    "fixed_split": {
                        "exact_partition": True,
                        "split_sha256": (
                            "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"
                        ),
                    },
                    "nll": {"n": builder.INTEGRIN_NLL_N},
                    "partial_correlation": {"n": builder.INTEGRIN_PARTIAL_N},
                    "reconstruction": {"n": 200},
                },
                "inputs": {
                    "split": {
                        "sha256": (
                            "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"
                        ),
                    },
                },
                "outputs": [
                    {
                        "path": str(path.resolve()),
                        "sha256": _sha256(path),
                        "size_bytes": path.stat().st_size,
                    }
                    for path in outputs
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _materialize_ablation_36nt_fixture(root: Path) -> None:
    conditions = tuple(builder.INTEGRIN_ABLATION_CONDITIONS)
    seeds = tuple(builder.PAPER_SEEDS)
    partial_cohort = _partial_fixture_cohort()
    nll_cohort = [
        {
            "dataset_index": 1000 + sequence_index,
            "sequence_id": 2000 + sequence_index,
            "sequence": _fixture_sequence(600 + sequence_index),
            "final_round_read_count": 5 + sequence_index % 19,
            "beta_index": 3,
        }
        for sequence_index in range(builder.INTEGRIN_NLL_N)
    ]
    per_seed_rows: list[dict[str, object]] = []
    aggregate_rows: list[dict[str, object]] = []
    partial_rows: list[dict[str, object]] = []
    nll_rows: list[dict[str, object]] = []
    for condition_index, condition in enumerate(conditions):
        condition_rows: list[dict[str, object]] = []
        for seed_index, seed in enumerate(seeds):
            group_index = condition_index * len(seeds) + seed_index
            checkpoint_sha256 = f"{group_index + 1:064x}"
            selected_partial: list[dict[str, object]] = []
            for sequence_index, cohort_row in enumerate(partial_cohort):
                row = {
                    "condition": condition,
                    "seed": seed,
                    "checkpoint_sha256": checkpoint_sha256,
                    **cohort_row,
                    "design_score_e_zero_temperature": _fixture_design_score(
                        cohort_row,
                        sequence_index,
                        group_index + 40,
                    ),
                }
                selected_partial.append(row)
                partial_rows.append(row)
            partial = builder._partial_pearson_statistics(
                [float(row["design_score_e_zero_temperature"]) for row in selected_partial],
                [float(row["log10_enrichment"]) for row in selected_partial],
                [float(row["gc_fraction"]) for row in selected_partial],
            )

            selected_nll: list[float] = []
            for sequence_index, cohort_row in enumerate(nll_cohort):
                nll = (
                    0.82
                    + 0.03 * condition_index
                    + 0.0015 * seed_index
                    + 0.0007 * (sequence_index % 17)
                    + 0.0002 * math.sin((sequence_index + 1) * (group_index + 1) * 0.11)
                )
                nll_rows.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "checkpoint_sha256": checkpoint_sha256,
                        **cohort_row,
                        "nll_nats_per_nt": nll,
                    }
                )
                selected_nll.append(nll)
            per_seed_row = {
                "condition": condition,
                "seed": seed,
                "checkpoint_sha256": checkpoint_sha256,
                "config_sha256": f"{group_index + 101:064x}",
                "partial_n": partial["n"],
                "partial_test_degrees_of_freedom": partial["degrees_of_freedom"],
                "raw_pearson_r": partial["raw_r"],
                "raw_pearson_p": partial["raw_p"],
                "partial_r": partial["partial_r"],
                "partial_p": partial["partial_p"],
                "nll_n": len(selected_nll),
                "nll_mean_nats_per_nt": statistics.fmean(selected_nll),
                "nll_per_sequence_sd_sample_ddof1": statistics.stdev(selected_nll),
                "ais_sem_log_z": 0.1,
                "ais_sem_nll_per_nt": 0.0025,
            }
            per_seed_rows.append(per_seed_row)
            condition_rows.append(per_seed_row)
        partial_values = [float(row["partial_r"]) for row in condition_rows]
        partial_p_values = [float(row["partial_p"]) for row in condition_rows]
        nll_values = [float(row["nll_mean_nats_per_nt"]) for row in condition_rows]
        significant_count = sum(value < 0.05 for value in partial_p_values)
        aggregate_rows.append(
            {
                "condition": condition,
                "n_seeds": len(seeds),
                "seeds": ",".join(str(seed) for seed in seeds),
                "partial_n_sequences_per_seed": builder.INTEGRIN_PARTIAL_N,
                "partial_r_mean": statistics.fmean(partial_values),
                "partial_r_sd_sample_ddof1": statistics.stdev(partial_values),
                "partial_nominal_alpha": 0.05,
                "partial_nominal_p_lt_0_05_seed_count": significant_count,
                "partial_nominal_p_ge_0_05_seed_count": (len(seeds) - significant_count),
                "nll_n_sequences_per_seed": builder.INTEGRIN_NLL_N,
                "nll_n_seeds": len(seeds),
                "nll_mean_nats_per_nt": statistics.fmean(nll_values),
                "nll_sd_sample_ddof1": statistics.stdev(nll_values),
            }
        )
    _write_rows(root / "per_seed.csv", per_seed_rows)
    _write_rows(root / "condition_aggregate.csv", aggregate_rows)
    _write_rows(root / "partial_correlation_per_sequence.csv", partial_rows)
    _write_rows(root / "nll_per_sequence.csv", nll_rows)
    (root / "condition_aggregate.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "analysis": "integrin_ablation_l1_canonical_36nt",
                "partial_only": False,
                "conditions": aggregate_rows,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    outputs = [
        root / name
        for name in (
            "per_seed.csv",
            "condition_aggregate.csv",
            "condition_aggregate.json",
            "partial_correlation_per_sequence.csv",
            "nll_per_sequence.csv",
        )
    ]
    per_run_results = [
        root / "runs/reference/seed_123/result.json",
        root / "runs/freeze_g/seed_123/result.json",
    ]
    for path in per_run_results:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"status":"complete"}\n', encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "analysis": "integrin_ablation_l1_canonical_36nt",
                "status": "complete",
                "evaluation_only": True,
                "training_performed": False,
                "partial_only": False,
                "selection": {
                    "conditions": list(conditions),
                    "seeds": list(seeds),
                    "n_runs": 80,
                    "is_full_8_condition_10_seed_sweep": True,
                },
                "protocol": {
                    "partial_correlation": {
                        "n_selected": builder.INTEGRIN_PARTIAL_N,
                        "previous_round": 5,
                        "final_round": 6,
                        "read_count_threshold_both_rounds": 5,
                        "sequence_length": 40,
                        "forward_anchor_match": ("exact substring; upstream bases unconstrained"),
                        "forward_extraction_anchor_dna": ("AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"),
                        "reverse_anchor_dna": "TATGTGCGCATACATGGATCCTC",
                    },
                    "nll": {"n": builder.INTEGRIN_NLL_N},
                    "aggregate_standard_deviation": ("sample SD across training seeds, ddof=1"),
                },
                "inputs": {
                    "split_json": {
                        "sha256": (
                            "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785"
                        ),
                    },
                    "launcher_manifest": {
                        "schema_version": 2,
                        "full_grid_semantically_validated": True,
                        "runtime_sources_current_filesystem_validated": True,
                        "selected_generated_config_hashes_validated": 80,
                        "selected_job_record_hashes_validated": 80,
                    },
                    "runs": [
                        {
                            "condition": row["condition"],
                            "seed": row["seed"],
                            "checkpoint": {"sha256": row["checkpoint_sha256"]},
                        }
                        for row in per_seed_rows
                    ],
                },
                "outputs": {
                    path.relative_to(root).as_posix(): {
                        "path": str(path.resolve()),
                        "sha256": _sha256(path),
                        "size_bytes": path.stat().st_size,
                    }
                    for path in (*outputs, *per_run_results)
                },
                "validation": {
                    "status": "passed",
                    "all_selected_checkpoints_present_and_strictly_loaded": True,
                    "all_selected_resolved_configs_match_condition_and_seed": True,
                    "all_selected_generated_configs_match_full_launcher_contract": True,
                    "all_selected_checkpoint_and_config_hashes_match_launcher_job_records": True,
                    "launcher_runtime_sources_match_current_filesystem": True,
                    "evaluation_data_match_launcher_frozen_training_inputs": True,
                    "all_inputs_hash_pinned_and_unchanged": True,
                    "partial_cohort_n": builder.INTEGRIN_PARTIAL_N,
                    "nll_cohort_n": builder.INTEGRIN_NLL_N,
                    "per_seed_row_count": len(conditions) * len(seeds),
                    "partial_per_sequence_row_count": (
                        len(conditions) * len(seeds) * builder.INTEGRIN_PARTIAL_N
                    ),
                    "nll_per_sequence_row_count": (
                        len(conditions) * len(seeds) * builder.INTEGRIN_NLL_N
                    ),
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_new_integrin_artifact_contracts_require_36nt_cohorts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dca_root = tmp_path / "dca"
    fairness_root = tmp_path / "fairness"
    dca_mean, dca_sd = _materialize_dca_36nt_fixture(dca_root)
    _materialize_fairness_36nt_fixture(fairness_root)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_MEAN", dca_mean)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_SD_SAMPLE", dca_sd)

    builder._validate_integrin_dca_outputs(dca_root)
    builder._validate_integrin_fairness_outputs(fairness_root)

    dca_rows = pd.read_csv(dca_root / "partial_correlation_source_data.csv")
    fairness_rows = pd.read_csv(fairness_root / "partial_correlation_source_data.csv")
    assert len(dca_rows) == 10 * 61
    assert len(fairness_rows) == 4 * 61


def test_new_integrin_artifact_contracts_reject_old_n60_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dca_root = tmp_path / "dca"
    fairness_root = tmp_path / "fairness"
    dca_mean, dca_sd = _materialize_dca_36nt_fixture(dca_root)
    _materialize_fairness_36nt_fixture(fairness_root)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_MEAN", dca_mean)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_SD_SAMPLE", dca_sd)

    dca_summary_path = dca_root / "partial_correlation_summary.json"
    dca_summary = json.loads(dca_summary_path.read_text(encoding="utf-8"))
    dca_summary["n_sequences_per_seed"] = 60
    dca_summary_path.write_text(json.dumps(dca_summary), encoding="utf-8")
    with pytest.raises(ValueError, match="61"):
        builder._validate_integrin_dca_outputs(dca_root)

    fairness_summary_path = fairness_root / "partial_correlation_summary.csv"
    fairness_summary = pd.read_csv(fairness_summary_path)
    fairness_summary.loc[0, "n"] = 60
    fairness_summary.to_csv(fairness_summary_path, index=False)
    fairness_manifest_path = fairness_root / "manifest.json"
    fairness_manifest = json.loads(fairness_manifest_path.read_text(encoding="utf-8"))
    for record in fairness_manifest["outputs"]:
        if Path(record["path"]).name == fairness_summary_path.name:
            record["sha256"] = _sha256(fairness_summary_path)
            record["size_bytes"] = fairness_summary_path.stat().st_size
    fairness_manifest_path.write_text(
        json.dumps(fairness_manifest),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="61"):
        builder._validate_integrin_fairness_outputs(fairness_root)


def test_dca_validation_rejects_invalid_rna_sequence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "dca"
    dca_mean, dca_sd = _materialize_dca_36nt_fixture(root)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_MEAN", dca_mean)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_SD_SAMPLE", dca_sd)
    path = root / "partial_correlation_source_data.csv"
    rows = pd.read_csv(path, dtype=str)
    rows.loc[0, "sequence"] = "T" + str(rows.loc[0, "sequence"])[1:]
    rows.to_csv(path, index=False)

    with pytest.raises(ValueError, match="40-nt ACGU-only"):
        builder._validate_integrin_dca_outputs(root)


def test_dca_validation_rejects_noncanonical_split_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "dca"
    dca_mean, dca_sd = _materialize_dca_36nt_fixture(root)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_MEAN", dca_mean)
    monkeypatch.setattr(builder, "INTEGRIN_DCA_PARTIAL_R_SD_SAMPLE", dca_sd)
    summary_path = root / "partial_correlation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["run_provenance"]["canonical_contract"]["split_sha256"] = "0" * 64
    summary_path.write_text(json.dumps(summary) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="split"):
        builder._validate_integrin_dca_outputs(root)


def test_fairness_validation_recomputes_partial_statistics_after_hash_refresh(
    tmp_path: Path,
) -> None:
    root = tmp_path / "fairness"
    _materialize_fairness_36nt_fixture(root)
    path = root / "partial_correlation_source_data.csv"
    rows = pd.read_csv(path, dtype=str)
    rows.loc[0, "zero_temperature_design_score"] = str(
        float(rows.loc[0, "zero_temperature_design_score"]) + 0.25
    )
    rows.to_csv(path, index=False)
    _refresh_manifest_output(root, path.name)

    with pytest.raises(ValueError, match="raw_pearson|gc_partial"):
        builder._validate_integrin_fairness_outputs(root)


def test_fairness_validation_rejects_duplicate_sequence_after_hash_refresh(
    tmp_path: Path,
) -> None:
    root = tmp_path / "fairness"
    _materialize_fairness_36nt_fixture(root)
    path = root / "per_sequence_metrics.csv"
    rows = pd.read_csv(path, dtype=str)
    selected = rows.index[rows["condition_id"] == "single_r6_h160"]
    rows.loc[selected[0], "sequence"] = rows.loc[selected[1], "sequence"]
    rows.to_csv(path, index=False)
    _refresh_manifest_output(root, path.name)

    with pytest.raises(ValueError, match="duplicate sequences"):
        builder._validate_integrin_fairness_outputs(root)


def test_fairness_validation_recomputes_pairwise_fields_after_hash_refresh(
    tmp_path: Path,
) -> None:
    root = tmp_path / "fairness"
    _materialize_fairness_36nt_fixture(root)
    path = root / "pairwise_comparisons.csv"
    rows = pd.read_csv(path, dtype=str)
    rows.loc[0, "wilcoxon_p_two_sided"] = str(float(rows.loc[0, "wilcoxon_p_two_sided"]) + 0.1)
    rows.to_csv(path, index=False)
    _refresh_manifest_output(root, path.name)

    with pytest.raises(ValueError, match="pairwise"):
        builder._validate_integrin_fairness_outputs(root)


def test_fairness_validation_rejects_noncanonical_split_provenance(
    tmp_path: Path,
) -> None:
    root = tmp_path / "fairness"
    _materialize_fairness_36nt_fixture(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["protocol"]["fixed_split"]["split_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="split"):
        builder._validate_integrin_fairness_outputs(root)


def test_ablation_validation_recomputes_nll_statistics_after_hash_refresh(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ablation"
    _materialize_ablation_36nt_fixture(root)
    path = root / "nll_per_sequence.csv"
    rows = pd.read_csv(path, dtype=str)
    rows.loc[0, "nll_nats_per_nt"] = str(float(rows.loc[0, "nll_nats_per_nt"]) + 0.05)
    rows.to_csv(path, index=False)
    _refresh_manifest_output(root, path.name)

    with pytest.raises(ValueError, match="per-sequence NLL (mean|sample SD)"):
        builder._validate_integrin_ablation_outputs(root)


def test_ablation_validation_rejects_changed_sequence_cohort_after_hash_refresh(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ablation"
    _materialize_ablation_36nt_fixture(root)
    path = root / "nll_per_sequence.csv"
    rows = pd.read_csv(path, dtype=str)
    rows.loc[0, "sequence"] = _fixture_sequence(10_000)
    rows.to_csv(path, index=False)
    _refresh_manifest_output(root, path.name)

    with pytest.raises(ValueError, match="cohort columns vary across groups"):
        builder._validate_integrin_ablation_outputs(root)


def test_ablation_validation_requires_exact_nll_cohort_after_hash_refresh(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ablation"
    _materialize_ablation_36nt_fixture(root)
    path = root / "nll_per_sequence.csv"
    rows = pd.read_csv(path, dtype=str)
    rows.iloc[1:].to_csv(path, index=False)
    _refresh_manifest_output(root, path.name)

    with pytest.raises(ValueError, match="must contain 69 rows"):
        builder._validate_integrin_ablation_outputs(root)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("beta_index", 2, "beta_index=3"),
        ("final_round_read_count", 4, "final-round read count >=5"),
    ),
)
def test_ablation_validation_enforces_nll_row_contract_after_hash_refresh(
    tmp_path: Path,
    field: str,
    value: int,
    message: str,
) -> None:
    root = tmp_path / "ablation"
    _materialize_ablation_36nt_fixture(root)
    path = root / "nll_per_sequence.csv"
    rows = pd.read_csv(path, dtype=str)
    rows.loc[rows["dataset_index"] == "1000", field] = str(value)
    rows.to_csv(path, index=False)
    _refresh_manifest_output(root, path.name)

    with pytest.raises(ValueError, match=message):
        builder._validate_integrin_ablation_outputs(root)


def test_ablation_validation_rejects_population_sd_labeled_as_sample_sd(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ablation"
    _materialize_ablation_36nt_fixture(root)
    per_seed = pd.read_csv(root / "per_seed.csv")
    reference_nll = per_seed.loc[
        per_seed["condition"] == "reference",
        "nll_mean_nats_per_nt",
    ].tolist()
    population_sd = statistics.pstdev(reference_nll)

    aggregate_path = root / "condition_aggregate.csv"
    aggregate_rows = pd.read_csv(aggregate_path)
    aggregate_rows.loc[
        aggregate_rows["condition"] == "reference",
        "nll_sd_sample_ddof1",
    ] = population_sd
    aggregate_rows.to_csv(aggregate_path, index=False)

    aggregate_json_path = root / "condition_aggregate.json"
    aggregate_json = json.loads(aggregate_json_path.read_text(encoding="utf-8"))
    reference_json = next(
        row for row in aggregate_json["conditions"] if row["condition"] == "reference"
    )
    reference_json["nll_sd_sample_ddof1"] = population_sd
    aggregate_json_path.write_text(json.dumps(aggregate_json) + "\n", encoding="utf-8")
    _refresh_manifest_output(root, aggregate_path.name)
    _refresh_manifest_output(root, aggregate_json_path.name)

    with pytest.raises(ValueError, match="nll_sd_sample_ddof1"):
        builder._validate_integrin_ablation_outputs(root)


def test_ablation_validation_rejects_noncanonical_36nt_protocol(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ablation"
    _materialize_ablation_36nt_fixture(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["protocol"]["partial_correlation"][
        "forward_extraction_anchor_dna"
    ] = "TAATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="36-nt forward anchor"):
        builder._validate_integrin_ablation_outputs(root)


def test_ablation_validation_cross_checks_run_checkpoint_provenance(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ablation"
    _materialize_ablation_36nt_fixture(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["inputs"]["runs"][0]["checkpoint"]["sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checkpoint provenance"):
        builder._validate_integrin_ablation_outputs(root)


def test_ablation_tables_are_derived_from_full_evaluator_outputs(
    tmp_path: Path,
) -> None:
    evaluator_root = tmp_path / "evaluation"
    output_root = tmp_path / "bundle"
    _materialize_ablation_36nt_fixture(evaluator_root)

    generated = builder._write_integrin_ablation_tables(
        evaluator_root,
        output_root,
    )

    assert {path.name for path in generated} == {
        "integrin_component_ablation_aggregates.csv",
        "integrin_l1sq_sensitivity_aggregates.csv",
    }
    component = pd.read_csv(generated[0])
    l1sq = pd.read_csv(generated[1], dtype=str)
    assert component["condition_id"].tolist() == ["reference", "freeze_g", "minus_pcd"]
    assert l1sq["lambda_sq"].astype(str).tolist() == [
        "0",
        "1e-4",
        "3e-4",
        "1e-3",
        "3e-3",
        "1e-2",
    ]
    assert set(component["n_training_seeds"]) == {10}
    assert set(component["gc_partial_n_sequences_per_seed"]) == {61}
    assert set(component["nll_n_sequences_per_seed"]) == {69}
    assert set(l1sq["n_training_seeds"]) == {"10"}
    assert set(l1sq["gc_partial_n_sequences_per_seed"]) == {"61"}
    assert set(l1sq["nll_n_sequences_per_seed"]) == {"69"}
    assert set(component["provenance_status"]) == {"recomputed_from_seedwise_evaluator_outputs"}
    assert (
        component.loc[
            component["condition_id"] == "reference",
            "delta_nll_as_published",
        ].item()
        == "---"
    )
    assert all(
        re.fullmatch(r"[+-]\d+\.\d{3}", value)
        for value in component.loc[
            component["condition_id"] != "reference",
            "delta_nll_as_published",
        ]
    )
    assert l1sq.loc[l1sq["reference_setting"] == "true", "delta_nll_as_published"].item() == "---"
    assert all(
        re.fullmatch(r"[+-]\d+\.\d{3}", value)
        for value in l1sq.loc[
            l1sq["reference_setting"] == "false",
            "delta_nll_as_published",
        ]
    )


def test_ablation_ingestion_fails_closed_on_incomplete_grid(tmp_path: Path) -> None:
    evaluator_root = tmp_path / "evaluation"
    _materialize_ablation_36nt_fixture(evaluator_root)
    per_seed = pd.read_csv(evaluator_root / "per_seed.csv")
    per_seed.iloc[:-1].to_csv(evaluator_root / "per_seed.csv", index=False)
    manifest_path = evaluator_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["outputs"]["per_seed.csv"]
    record["sha256"] = _sha256(evaluator_root / "per_seed.csv")
    record["size_bytes"] = (evaluator_root / "per_seed.csv").stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="80"):
        builder._write_integrin_ablation_tables(
            evaluator_root,
            tmp_path / "bundle",
        )

    missing_root = tmp_path / "missing_evaluation"
    _materialize_ablation_36nt_fixture(missing_root)
    (missing_root / "nll_per_sequence.csv").unlink()
    with pytest.raises(FileNotFoundError, match="nll_per_sequence.csv"):
        builder._write_integrin_ablation_tables(
            missing_root,
            tmp_path / "missing_bundle",
        )


def test_publication_builder_cli_accepts_explicit_analysis_roots(
    tmp_path: Path,
) -> None:
    args = builder.parse_args(
        [
            "--snapshot-root",
            str(tmp_path / "snapshot"),
            "--integrin-dca-root",
            str(tmp_path / "dca"),
            "--integrin-fairness-root",
            str(tmp_path / "fairness"),
            "--integrin-ablation-root",
            str(tmp_path / "ablation"),
            "--integrin-preprocessing-root",
            str(tmp_path / "preprocessing"),
        ]
    )

    assert args.snapshot_root == tmp_path / "snapshot"
    assert args.integrin_dca_root == tmp_path / "dca"
    assert args.integrin_fairness_root == tmp_path / "fairness"
    assert args.integrin_ablation_root == tmp_path / "ablation"
    assert args.integrin_preprocessing_root == tmp_path / "preprocessing"
