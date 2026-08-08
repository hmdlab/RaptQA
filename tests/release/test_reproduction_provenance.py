from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_historical_checkpoint_dirty_state_is_retained_and_disclosed() -> None:
    metadata = [
        json.loads(
            (
                REPO_ROOT
                / "paper_results"
                / "models"
                / dataset
                / "multi_beta"
                / "run_metadata.json"
            ).read_text(encoding="utf-8")
        )
        for dataset in ("RAPT1", "RAPT3", "RAPT4")
    ]

    assert {item["git_revision"] for item in metadata} == {
        "2aba01c5d8d23be3350f5e12009afbf893a616b9"
    }
    assert all(item["git_dirty"] is True for item in metadata)

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    reproduction = (REPO_ROOT / "docs" / "REPRODUCTION.md").read_text(encoding="utf-8")
    artifact_readme = (REPO_ROOT / "paper_results" / "README.md").read_text(encoding="utf-8")

    detailed = artifact_readme.lower()
    assert "uncommitted source diff" in detailed
    assert "protocol" in detailed
    assert "byte" in detailed

    for summary in (readme, reproduction):
        assert "paper_results/README.md" in summary
        assert "checkpoint provenance" in summary.lower()
        assert "exact file hashes" in summary.lower()
        assert "byte-identical" in summary.lower()

    assert "preserve\ntheir original training paths" not in reproduction


def test_partial_correlation_docs_fetch_the_pinned_dra_fastq_bytes() -> None:
    contract = json.loads(
        (
            REPO_ROOT
            / "paper_results"
            / "source_data"
            / "preprocessing"
            / "RAPT3_36nt_contract.json"
        ).read_text(encoding="utf-8")
    )
    reproduction = (REPO_ROOT / "docs" / "REPRODUCTION.md").read_text(encoding="utf-8")
    experiment_by_round = {5: "DRX192271", 6: "DRX192272"}

    artifacts = {
        int(record["round"]): record["raw_fastq"]
        for record in contract["source_artifacts"]
        if int(record["round"]) in experiment_by_round
    }
    assert set(artifacts) == set(experiment_by_round)
    for round_number, experiment in experiment_by_round.items():
        artifact = artifacts[round_number]
        file_name = artifact["file_name"]
        expected_url = (
            "https://ddbj.nig.ac.jp/public/ddbj_database/dra/fastq/"
            f"DRA009/DRA009384/{experiment}/{file_name}"
        )
        assert expected_url in reproduction
        assert artifact["sha256"] in reproduction

    assert "`fasterq-dump`" in reproduction
    assert "not byte-identical to these archived `.bz2` files" in reproduction
