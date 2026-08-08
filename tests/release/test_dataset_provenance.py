from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tomllib

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

DATASET_CONTRACTS = {
    "RAPT3": {
        "target": "Integrin αVβ3",
        "accession": "DRA009384",
        "runs_by_round": {
            "R3": "DRR201870",
            "R4": "DRR201871",
            "R5": "DRR201872",
            "R6": "DRR201873",
        },
        "count_files": [
            "RAPT3-3R_Result_Counts.csv",
            "RAPT3-4R_Result_Counts.csv",
            "RAPT3-5R_Result_Counts.csv",
            "RAPT3-6R_Result_Counts.csv",
        ],
        "target_length": 40,
        "round_specific_records": 125_156,
        "unique_sequences": 117_423,
        "total_reads": 228_594,
        "training_sequences": 105_681,
        "test_sequences": 11_742,
        "split_sha256": "850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785",
        "training_sha256": "93367779451d7b9a8dc30850b0cced6844def8880e69c8825a4bf2acc135c8c9",
        "test_sha256": "f8663062f54ad7c02618a97ab863c4158a6df5ca9c1eee27d398e9191a9c3f7b",
    },
    "RAPT4": {
        "target": "hFGF9",
        "accession": "DRA019577",
        "runs_by_round": {
            "R1": "DRR615208",
            "R2": "DRR615209",
            "R3": "DRR615210",
            "R4": "DRR615211",
            "R5": "DRR615212",
            "R6": "DRR615213",
        },
        "count_files": [
            "RAPT4-1R.csv",
            "RAPT4-2R.csv",
            "RAPT4-3R.csv",
            "RAPT4-4R.csv",
            "RAPT4-5R.csv",
            "RAPT4-6R.csv",
        ],
        "target_length": 35,
        "round_specific_records": 123_166,
        "unique_sequences": 121_460,
        "total_reads": 152_589,
        "training_sequences": 109_314,
        "test_sequences": 12_146,
        "split_sha256": "b6de6b10eff21f3d580031660f99c7540479ce1cb131beb3f577cfef05998efd",
        "training_sha256": "9db9fc472c98a4f3d933fdbfa2b878ed988cf6e29e5d32f00a45a433b608c7ef",
        "test_sha256": "1840d1c496d58fe033f76f9a94faa17d2d91d15c9d9fca64dcaa761f053da8bf",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ordered_sequence_sha256(sequences: list[str]) -> str:
    digest = hashlib.sha256()
    for sequence in sequences:
        digest.update(sequence.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


@pytest.mark.parametrize("dataset", sorted(DATASET_CONTRACTS))
def test_dataset_release_provenance_matches_frozen_split(dataset: str) -> None:
    contract = DATASET_CONTRACTS[dataset]
    dataset_root = REPO_ROOT / "selex_data" / dataset
    split_path = dataset_root / "metadata" / "split_info.json"
    provenance_path = dataset_root / "metadata" / "release_provenance.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    assert set(split) == {"train_seqs", "test_seqs"}
    assert provenance["schema_version"] == 1
    assert provenance["dataset_id"] == dataset
    assert provenance["target"] == contract["target"]
    assert provenance["source"]["study_accession"] == contract["accession"]
    assert provenance["source"]["runs_by_round"] == contract["runs_by_round"]
    assert provenance["processed_dataset_version"]["identifier"] is None

    split_contract = provenance["split"]
    assert split_contract["configured_seed"] == 1234
    assert split_contract["seed_embedded_in_split_file"] is False
    assert len(split["train_seqs"]) == contract["training_sequences"]
    assert len(split["test_seqs"]) == contract["test_sequences"]
    assert split_contract["training_sequences"] == contract["training_sequences"]
    assert split_contract["test_sequences"] == contract["test_sequences"]
    assert _sha256(split_path) == contract["split_sha256"]
    assert split_contract["split_file_sha256"] == contract["split_sha256"]
    assert _ordered_sequence_sha256(split["train_seqs"]) == contract["training_sha256"]
    assert _ordered_sequence_sha256(split["test_seqs"]) == contract["test_sha256"]
    assert split_contract["ordered_training_sequences_sha256"] == contract["training_sha256"]
    assert split_contract["ordered_test_sequences_sha256"] == contract["test_sha256"]

    target_length = contract["target_length"]
    assert split["train_seqs"] == sorted(split["train_seqs"])
    assert split["test_seqs"] == sorted(split["test_seqs"])
    assert {len(sequence) for sequence in split["train_seqs"]} == {target_length}
    assert {len(sequence) for sequence in split["test_seqs"]} == {target_length}
    assert set(split["train_seqs"]).isdisjoint(split["test_seqs"])

    for evidence in split_contract["seed_evidence"]:
        evidence_path = REPO_ROOT / evidence["path"]
        assert _sha256(evidence_path) == evidence["sha256"]
        config = tomllib.loads(evidence_path.read_text(encoding="utf-8"))
        assert config["data"]["split_seed"] == 1234

    readme = (dataset_root / "README.md").read_text(encoding="utf-8")
    normalized_readme = " ".join(readme.split())
    assert contract["split_sha256"] in readme
    assert contract["training_sha256"] in readme
    assert contract["test_sha256"] in readme
    assert "split file contains the complete membership but no generation metadata" in (
        normalized_readme
    )
    assert "processed dataset has no separate version identifier" in normalized_readme


@pytest.mark.parametrize("dataset", sorted(DATASET_CONTRACTS))
def test_dataset_release_provenance_matches_selected_count_data(dataset: str) -> None:
    contract = DATASET_CONTRACTS[dataset]
    dataset_root = REPO_ROOT / "selex_data" / dataset
    counts_root = dataset_root / "processed" / "counts"
    provenance = json.loads(
        (dataset_root / "metadata" / "release_provenance.json").read_text(encoding="utf-8")
    )
    split = json.loads((dataset_root / "metadata" / "split_info.json").read_text(encoding="utf-8"))
    round_stats = pd.read_csv(dataset_root / "processed" / "csv" / "round_stats.csv")

    target_length = contract["target_length"]
    selected_sequences: set[str] = set()
    selected_counts: list[pd.Series] = []
    length_read_counts: dict[int, int] = {}

    for round_label, filename in zip(
        contract["runs_by_round"], contract["count_files"], strict=True
    ):
        table = pd.read_csv(
            counts_root / filename,
            usecols=["Aptamer_sequence", "read_counts"],
            dtype={"Aptamer_sequence": "string", "read_counts": "float64"},
        )
        assert table["Aptamer_sequence"].notna().all()
        assert table["read_counts"].notna().all()
        assert (table["read_counts"] > 0).all()
        assert (table["read_counts"] % 1 == 0).all()

        sequences = table["Aptamer_sequence"].str.upper().str.strip().str.replace("T", "U")
        lengths = sequences.str.len()
        for length, read_count in table.groupby(lengths)["read_counts"].sum().items():
            length_read_counts[int(length)] = length_read_counts.get(int(length), 0) + int(
                read_count
            )

        selected = table.loc[lengths == target_length, "read_counts"]
        selected_round_sequences = set(sequences.loc[lengths == target_length])
        assert all(set(sequence) <= set("ACGU") for sequence in selected_round_sequences)
        selected_sequences.update(selected_round_sequences)
        selected_counts.append(selected)

        summary = round_stats.loc[round_stats["round"] == round_label].iloc[0]
        assert int(summary["seq_count"]) == len(selected)
        assert int(summary["unique_seq_count"]) == len(selected_round_sequences)
        assert int(summary["total_reads"]) == int(selected.sum())
        assert float(summary["reads_per_seq_mean"]) == pytest.approx(float(selected.mean()))
        assert float(summary["reads_per_seq_median"]) == pytest.approx(float(selected.median()))

    assert max(length_read_counts, key=length_read_counts.get) == target_length
    all_selected_counts = pd.concat(selected_counts, ignore_index=True)
    assert len(all_selected_counts) == contract["round_specific_records"]
    assert len(selected_sequences) == contract["unique_sequences"]
    assert int(all_selected_counts.sum()) == contract["total_reads"]
    assert selected_sequences == set(split["train_seqs"]) | set(split["test_seqs"])

    model_input = provenance["released_model_input"]
    assert model_input["target_length_nt"] == target_length
    assert model_input["round_specific_records"] == contract["round_specific_records"]
    assert model_input["unique_sequences"] == contract["unique_sequences"]
    assert model_input["total_reads"] == contract["total_reads"]
    assert [Path(path).name for path in model_input["count_files"]] == contract["count_files"]

    all_summary = round_stats.loc[round_stats["round"] == "ALL"].iloc[0]
    assert int(all_summary["seq_count"]) == len(all_selected_counts)
    assert int(all_summary["unique_seq_count"]) == len(selected_sequences)
    assert int(all_summary["total_reads"]) == int(all_selected_counts.sum())
    assert float(all_summary["reads_per_seq_mean"]) == pytest.approx(
        float(all_selected_counts.mean())
    )
    assert float(all_summary["reads_per_seq_median"]) == pytest.approx(
        float(all_selected_counts.median())
    )


@pytest.mark.parametrize("dataset", sorted(DATASET_CONTRACTS))
def test_dataset_checksum_manifest_is_complete_and_valid(dataset: str) -> None:
    contract = DATASET_CONTRACTS[dataset]
    dataset_root = REPO_ROOT / "selex_data" / dataset
    manifest_path = dataset_root / "SHA256SUMS.txt"
    rows = [line.split(maxsplit=1) for line in manifest_path.read_text().splitlines()]
    recorded = {relative.removeprefix("./"): digest for digest, relative in rows}
    expected = {
        "README.md",
        "metadata/release_provenance.json",
        "metadata/split_info.json",
        "processed/csv/round_stats.csv",
        *(f"processed/counts/{filename}" for filename in contract["count_files"]),
    }

    assert len(rows) == len(recorded)
    assert set(recorded) == expected
    for relative, digest in recorded.items():
        assert _sha256(dataset_root / relative) == digest

    download_script = (REPO_ROOT / "scripts" / "download_raw_data.sh").read_text(encoding="utf-8")
    ordered_runs = " ".join(f'"{run}"' for run in contract["runs_by_round"].values())
    assert f"{dataset}_RUNS=({ordered_runs})" in download_script
    assert contract["accession"] in download_script
