from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tomllib

import pandas as pd
import pytest

from selex_rbm.preprocess import filter_sequences, load_sequence_filter_config

REPO_ROOT = Path(__file__).resolve().parents[2]

PAPER_DATASETS = {
    "RAPT1": {
        "round_files": [f"RAPT1-{round_id}R.csv" for round_id in range(0, 9)],
        "target_length": 30,
    },
    "RAPT3": {
        "round_files": [
            "RAPT3-3R_Result_Counts.csv",
            "RAPT3-4R_Result_Counts.csv",
            "RAPT3-5R_Result_Counts.csv",
            "RAPT3-6R_Result_Counts.csv",
        ],
        "target_length": 40,
    },
    "RAPT4": {
        "round_files": [f"RAPT4-{round_id}R.csv" for round_id in range(1, 7)],
        "target_length": 35,
    },
}


@pytest.mark.parametrize("dataset", sorted(PAPER_DATASETS))
def test_paper_dataset_release_contract(dataset: str) -> None:
    contract = PAPER_DATASETS[dataset]
    dataset_root = REPO_ROOT / "selex_data" / dataset
    counts_root = dataset_root / "processed" / "counts"

    assert (dataset_root / "metadata" / "split_info.json").is_file()
    assert sorted(path.name for path in counts_root.glob("*.csv")) == sorted(
        contract["round_files"]
    )

    first_table = pd.read_csv(counts_root / contract["round_files"][0], nrows=5)
    assert {"Aptamer_sequence", "read_counts"}.issubset(first_table.columns)

    model_root = REPO_ROOT / "paper_results" / "models" / dataset
    assert list((model_root / "multi_beta").glob("checkpoint_epoch_19999.pth"))
    assert list((model_root / "single_beta").glob("*checkpoint_epoch_19999.pth"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sequence_list_sha256(sequences: list[str]) -> str:
    """Hash split membership and order without pinning incidental metadata."""
    digest = hashlib.sha256()
    for sequence in sequences:
        digest.update(sequence.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _assert_checksum_manifest_complete(root: Path, manifest_name: str) -> None:
    manifest_path = root / manifest_name
    rows = [line.split(maxsplit=1) for line in manifest_path.read_text().splitlines()]
    recorded = {relative.removeprefix("./"): digest for digest, relative in rows}
    expected = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }

    assert set(recorded) == expected
    for relative, digest in recorded.items():
        assert _sha256(root / relative) == digest


def test_rapt1_release_preserves_canonical_split_and_design_models() -> None:
    split_path = REPO_ROOT / "selex_data" / "RAPT1" / "metadata" / "split_info.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))

    assert len(split["train_seqs"]) == 276_291
    assert len(split["test_seqs"]) == 30_698
    train_sha256 = _sequence_list_sha256(split["train_seqs"])
    test_sha256 = _sequence_list_sha256(split["test_seqs"])
    assert train_sha256 == ("84624a90e6dc38357421b61a4ec2ba969a496b2821a5e4ce9085113d6f2efdcc")
    assert test_sha256 == "aa240eb6f778238a55bc85b5ad4fa610db7b19535d17e72025c24062fb1ba710"
    assert split["metadata"]["seed"] == 1234
    assert split["metadata"]["dataset_dir"] == "selex_data/RAPT1/processed/counts"
    dataset_readme = (split_path.parents[1] / "README.md").read_text(encoding="utf-8")
    assert _sha256(split_path) in dataset_readme
    assert train_sha256 in dataset_readme
    assert test_sha256 in dataset_readme

    model_root = REPO_ROOT / "paper_results" / "models" / "RAPT1"
    assert _sha256(model_root / "multi_beta" / "checkpoint_epoch_19999.pth") == (
        "9c19024574dec48737331157013c1c6bfd13b0660ab2edb340f05860ca0c73f5"
    )
    assert (
        _sha256(model_root / "single_beta" / "single_beta_checkpoint_epoch_19999.pth")
        == "a7ae10185abb98a17d7a467cda6df1e0c83c52217a7c8888db58166ff5765cea"
    )


def test_rapt1_counts_keep_raw_lengths_and_modal_thirty_nt_input() -> None:
    counts_root = REPO_ROOT / "selex_data" / "RAPT1" / "processed" / "counts"
    lengths: set[int] = set()
    modal_read_counts = 0
    for path in sorted(counts_root.glob("RAPT1-*R.csv")):
        table = pd.read_csv(path, usecols=["Aptamer_sequence", "read_counts"])
        sequence_lengths = table["Aptamer_sequence"].str.len()
        lengths.update(int(value) for value in sequence_lengths.unique())
        modal_read_counts += int(table.loc[sequence_lengths == 30, "read_counts"].sum())

    assert lengths == {28, 29, 30, 31, 32}
    assert modal_read_counts > 0


def test_release_checksum_manifests_are_complete_and_valid() -> None:
    _assert_checksum_manifest_complete(REPO_ROOT / "paper_results", "SHA256SUMS.txt")
    _assert_checksum_manifest_complete(REPO_ROOT / "selex_data" / "RAPT1", "SHA256SUMS.txt")


@pytest.mark.parametrize(
    "config_name",
    [
        "rapt3_prod.toml",
        "rapt4_main.toml",
        "rapt1_prod.toml",
        "eval_rapt3.toml",
        "eval_rapt4.toml",
        "eval_rapt1.toml",
        "qubo_rapt3.toml",
        "qubo_rapt4.toml",
        "qubo_rapt1.toml",
        "qubo_rapt1_fixstars.toml",
        "filter_rapt1_sqbm.toml",
        "filter_rapt1_fixstars.toml",
        "filter_rapt3.toml",
    ],
)
def test_paper_reference_configs_do_not_embed_local_absolute_paths(config_name: str) -> None:
    config_path = REPO_ROOT / "config" / "reference" / config_name
    payload = config_path.read_text(encoding="utf-8")

    tomllib.loads(payload)
    assert "/home/" not in payload
    assert "/Users/" not in payload


def test_rapt3_sampling_reference_uses_the_shipped_checkpoint() -> None:
    config_path = REPO_ROOT / "config" / "reference" / "rapt3_sampling.toml"
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)

    checkpoint_dir = REPO_ROOT / config["checkpoint_dir"]
    checkpoint = checkpoint_dir / f"checkpoint_epoch_{config['epoch']}.pth"

    assert checkpoint_dir == REPO_ROOT / "paper_results/models/RAPT3/multi_beta"
    assert config["epoch"] == 19_999
    assert checkpoint.is_file()


def test_rapt3_filter_selects_the_spr_candidate_order(tmp_path: Path) -> None:
    """Pin the selection semantics before removing the superseded 100-row table."""
    config = load_sequence_filter_config(REPO_ROOT / "config/reference/filter_rapt3.toml")
    output = filter_sequences(
        replace(
            config,
            max_selected=10,
            output_dir=tmp_path,
            output_filename="RAPT3_spr_tested_candidates.csv",
        )
    )
    selected = pd.read_csv(output)

    assert selected["Solution_ID"].tolist() == [
        1,
        445,
        663,
        1263,
        1598,
        1681,
        1691,
        1946,
        2274,
        2483,
    ]

    source_data = pd.read_csv(REPO_ROOT / "paper_results/source_data/spr/candidate_source_data.csv")
    measured = source_data.loc[
        (source_data["dataset"] == "RAPT3") & (source_data["role"] == "candidate")
    ]
    assert selected["Sequence"].tolist() == measured["sequence"].tolist()

    released = pd.read_csv(REPO_ROOT / "paper_results/candidates/RAPT3_spr_tested_candidates.csv")
    pd.testing.assert_frame_equal(selected, released)


def test_sampling_budget_input_matches_the_curated_source_data() -> None:
    source_input = pd.read_csv(
        REPO_ROOT / "paper_results/source_inputs/solver_sampling_budget_minima.csv"
    )
    released = pd.read_csv(
        REPO_ROOT / "paper_results/source_data/solver/sampling_budget_minima.csv"
    )

    pd.testing.assert_frame_equal(source_input, released)
    assert len(source_input) == 3 * 3 * 4
    assert set(source_input["dataset"]) == {"RAPT1", "RAPT3", "RAPT4"}
    assert set(source_input["method"].str.replace(r"_ns\d+$", "", regex=True)) == {
        "sqbm",
        "fujitsu_da",
        "fixstars",
    }
    assert set(source_input["n_samples"]) == {1, 10, 100, 1000}


def test_release_excludes_superseded_analysis_artifacts() -> None:
    superseded = [
        "paper_results/benchmarks/RAPT1_rank_curve_merged.csv",
        "paper_results/benchmarks/RAPT3_rank_curve_merged.csv",
        "paper_results/benchmarks/RAPT4_rank_curve_merged.csv",
        "paper_results/benchmarks/table_min_energy_by_dataset.csv",
        "paper_results/candidates/RAPT3_filtered_ed5.csv",
        "scripts/analysis/render_nature_figures_from_benchmark.py",
        "scripts/analysis/train_eval_potts_dca_multibeta.py",
        "scripts/analysis/eval_potts_dca_ais_final_round_topn.py",
        "scripts/analysis/train_fairness_single_seed.py",
        "scripts/analysis/eval_fairness_single_seed.py",
        "scripts/analysis/aggregate_fairness_results.py",
        ".github/workflows/gpu-smoke.yml",
        ".github/workflows/singlebeta-smoke.yml",
        "scripts/ci/nightly_retention.py",
        "scripts/ci/run_gpu_smoke.py",
        "scripts/ci/run_single_beta_smoke.py",
        "scripts/ci/run_struct_feature_smoke.py",
        "scripts/rbm.py",
        "scripts/eval_rbm.py",
        "scripts/run_qubo.py",
        "scripts/sample_rbm.py",
        "config/reference/rapt3_main_1000_fast.toml",
        "config/reference/rapt3_main_200.toml",
        "config/reference/rapt3_main_200_heavy.toml",
        "config/reference/rapt3_single_beta.toml",
        "config/tests/rapt3_gpu_ci.toml",
        "config/tests/rapt3_sampling_compare.toml",
        "config/tests/rapt3_sampling_compare_local.toml",
        "config/tests/rapt3_sampling_train.toml",
        "config/tests/rapt3_struct_msa_sampling.toml",
        "config/tests/rapt3_struct_msa_smoke.toml",
        "config/tests/rapt3_tiny_smoke.toml",
        "config/tests/toy_lowmem_policy.toml",
        "config/tests/toy_test.toml",
        "selex_data/toy_data_10/processed/csv/.gitkeep",
        "selex_data/toy_data_10/raw/csv/6R.csv",
        "selex_data/toy_data_10/raw/csv/7R.csv",
        "selex_data/toy_data_10/raw/csv/8R.csv",
    ]

    assert not [relative for relative in superseded if (REPO_ROOT / relative).exists()]


def test_release_uses_mpl_2_0() -> None:
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert license_text.startswith("Mozilla Public License Version 2.0")
    assert "Exhibit A - Source Code Form License Notice" in license_text
    assert "http://mozilla.org/MPL/2.0/" in license_text
    assert "Mozilla Public License 2.0" in readme_text
    assert project["project"]["license"] == "MPL-2.0"
    assert set(project["project"]["license-files"]) == {
        "LICENSE",
        "DATA_LICENSE.md",
        "LICENSES/CC-BY-4.0.txt",
        "THIRD_PARTY_LICENSES.md",
    }


def test_package_metadata_uses_manuscript_authors() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert [author["name"] for author in project["authors"]] == [
        "Shumpei Uno",
        "Shigetaka Nakamura",
        "Daiki Kawahara",
        "Yoshikazu Nakamura",
        "Tatsuhiko Shirai",
        "Dai Fujiwara",
        "Tatsuo Adachi",
        "Nozomu Togawa",
        "Michiaki Hamada",
    ]
    assert project["maintainers"] == [{"name": "Michiaki Hamada", "email": "mhamada@waseda.jp"}]


def test_public_data_license_attribution_uses_manuscript_authors() -> None:
    data_license = (REPO_ROOT / "DATA_LICENSE.md").read_text(encoding="utf-8")
    attribution = " ".join(
        line.removeprefix(">").strip()
        for line in data_license.split("A suggested attribution is:", maxsplit=1)[1].splitlines()
    )

    for author in (
        "Shumpei Uno",
        "Shigetaka Nakamura",
        "Daiki Kawahara",
        "Yoshikazu Nakamura",
        "Tatsuhiko Shirai",
        "Dai Fujiwara",
        "Tatsuo Adachi",
        "Nozomu Togawa",
        "Michiaki Hamada",
    ):
        assert author in attribution


def test_public_docs_distinguish_study_downloads_and_optional_fixtures() -> None:
    ignore_lines = set((REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert {".env", ".env.*", "*.pem", "*.key"}.issubset(ignore_lines)
    assert "!.env.example" in ignore_lines
    assert {
        "selex_data/RAPT1/raw/",
        "selex_data/RAPT3/raw/",
        "selex_data/RAPT4/raw/",
    }.issubset(ignore_lines)
    assert "selex_data/toy_data_10/raw/" not in ignore_lines
    assert "author-generated synthetic test fixture" in readme
    assert "Raw FASTQ files for the three study datasets are not duplicated" in readme


def test_public_docs_scope_source_data_assembly_and_msa_smoke() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    reproduction = (REPO_ROOT / "docs" / "REPRODUCTION.md").read_text(encoding="utf-8")
    third_party = (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")

    assert "Maintainer-only Source Data assembly" in reproduction
    assert "not expected to run from a standalone public clone" in reproduction
    for tool in ("mlocarna", "RNAalifold", "RNAfold"):
        assert tool in readme
        assert tool in third_party
    assert "SELEX_RBM_SMOKE_MSA=1" in readme
    assert "skipped when any of these executables is unavailable" in readme


def test_raw_data_helper_covers_tg2_rounds_and_primers() -> None:
    helper = (REPO_ROOT / "scripts" / "download_raw_data.sh").read_text(encoding="utf-8")

    assert "DRA009383" in helper
    for run in range(201861, 201870):
        assert f"DRR{run}" in helper
    assert 'RAPT1_FWD_PRIMER="GGGAGCAGGAGAGAGGTCAGATG"' in helper
    assert 'RAPT1_REV_PRIMER="CCTATGCGTGCTAGTGTGA"' in helper
    assert "RAPT1_MIN_LEN=28" in helper
    assert "RAPT1_MAX_LEN=32" in helper
    assert "log-transform" not in helper


def test_rapt1_raw_replay_docs_distinguish_replay_from_released_inputs() -> None:
    dataset_note = (REPO_ROOT / "selex_data" / "RAPT1" / "README.md").read_text(encoding="utf-8")
    reproduction = (REPO_ROOT / "docs" / "REPRODUCTION.md").read_text(encoding="utf-8")
    helper = (REPO_ROOT / "scripts" / "download_raw_data.sh").read_text(encoding="utf-8")
    combined = "\n".join((dataset_note, reproduction, helper))

    assert "reproduces the released sequence-to-read-count mapping" not in combined
    assert "produce the count CSVs used for RBM training" not in combined
    assert "does not overwrite the released count tables" in reproduction
    assert "released checksums identify" in dataset_note
    assert "model-input files byte for byte" in dataset_note
    assert "differ in row order" in dataset_note
    assert "different checksums" in dataset_note
