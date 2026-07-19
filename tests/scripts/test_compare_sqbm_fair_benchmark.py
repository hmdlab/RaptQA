from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Skip entire module if dimod is not available (optional dependency)
pytest.importorskip("dimod", reason="dimod required for fair benchmark tests")

from scripts.analysis import compare_sqbm_fair_benchmark as fair


def test_resolve_ptemcee_nwalkers_auto_even() -> None:
    assert fair.resolve_ptemcee_nwalkers(sequence_length=40, requested=None) == 82
    assert fair.resolve_ptemcee_nwalkers(sequence_length=30, requested=61) == 62
    assert fair.resolve_ptemcee_nwalkers(sequence_length=30, requested=10) == 62


def test_resolve_ptemcee_iterations_for_target_samples() -> None:
    iterations = fair.resolve_ptemcee_iterations_for_target_samples(
        target_samples=1000,
        nwalkers=82,
        thin=1,
    )
    assert iterations == 13

    iterations_thin2 = fair.resolve_ptemcee_iterations_for_target_samples(
        target_samples=1000,
        nwalkers=82,
        thin=2,
    )
    assert iterations_thin2 == 26


def test_aggregate_rank_statistics() -> None:
    rankings = [
        [("S1", -5.0), ("S2", -4.0), ("S3", -3.0)],
        [("S1", -4.5), ("S2", -3.5)],
        [("S1", -6.0), ("S2", -5.0), ("S3", -4.0), ("S4", -1.0)],
    ]
    df = fair.aggregate_rank_statistics(rankings, top_k=4, prefix="neal")

    assert list(df.columns) == [
        "rank",
        "neal_median",
        "neal_q25",
        "neal_q75",
        "neal_mean",
        "neal_std",
        "neal_n",
    ]
    assert df.loc[0, "rank"] == 1
    assert np.isclose(df.loc[0, "neal_median"], -5.0)
    assert np.isclose(df.loc[0, "neal_q25"], -5.5)
    assert np.isclose(df.loc[0, "neal_q75"], -4.75)
    assert df.loc[3, "neal_n"] == 1


def test_build_best_so_far_trace_truncates_and_monotonic() -> None:
    eval_idx, best, t = fair.build_best_so_far_trace(
        energies=[-1.0, -0.5, -2.0, -1.5],
        elapsed_sec=8.0,
        max_points=3,
    )
    assert eval_idx.tolist() == [1, 2, 3]
    assert np.allclose(best, [-1.0, -1.0, -2.0])
    assert np.all(np.diff(t) > 0)


def test_build_seed_audit_records_preserves_rankings_and_sampler_metadata() -> None:
    result = fair.ClassicalSeedResult(
        seed_base=100,
        neal=fair.SamplerRanking(
            method="neal",
            ranked=(("AAAA", -3.0), ("CCCC", -2.0)),
            metadata={
                "num_reads": 10,
                "num_reads_completed": 10,
                "total_samples": 10,
                "valid_onehot_samples": 8,
                "elapsed_sec": 1.25,
            },
        ),
        ptemcee=fair.SamplerRanking(
            method="ptemcee",
            ranked=(("GGGG", -4.0),),
            metadata={
                "burn_in": 5,
                "burn_in_executed": 5,
                "iterations": 20,
                "iterations_executed": 7,
                "collected_samples": 14,
                "elapsed_sec": 2.5,
                "time_limit_sec": 2.0,
            },
        ),
    )

    rank_rows, metadata_rows = fair.build_seed_audit_records(dataset="RAPT3", result=result)

    assert rank_rows == [
        {
            "dataset": "RAPT3",
            "method": "neal",
            "seed_base": 100,
            "sampler_seed": 101,
            "rank": 1,
            "sequence": "AAAA",
            "energy": -3.0,
        },
        {
            "dataset": "RAPT3",
            "method": "neal",
            "seed_base": 100,
            "sampler_seed": 101,
            "rank": 2,
            "sequence": "CCCC",
            "energy": -2.0,
        },
        {
            "dataset": "RAPT3",
            "method": "ptemcee",
            "seed_base": 100,
            "sampler_seed": 102,
            "rank": 1,
            "sequence": "GGGG",
            "energy": -4.0,
        },
    ]
    assert metadata_rows[0]["status"] == "completed"
    assert metadata_rows[0]["elapsed_sec"] == 1.25
    assert metadata_rows[0]["num_reads_completed"] == 10
    assert metadata_rows[1]["status"] == "time_limit_reached"
    assert metadata_rows[1]["iterations_executed"] == 7
    assert metadata_rows[1]["collected_samples"] == 14
    assert metadata_rows[1]["ranked_sequences"] == 1


def test_build_seed_audit_records_marks_empty_ranking() -> None:
    empty = fair.SamplerRanking(
        method="neal",
        ranked=(),
        metadata={"num_reads": 3, "num_reads_completed": 3, "elapsed_sec": 0.1},
    )
    result = fair.ClassicalSeedResult(seed_base=7, neal=empty, ptemcee=empty)

    rank_rows, metadata_rows = fair.build_seed_audit_records(dataset="RAPT1", result=result)

    assert rank_rows == []
    assert [row["status"] for row in metadata_rows] == [
        "no_ranked_sequences",
        "no_ranked_sequences",
    ]


def test_sha256_file_records_exact_file_content(tmp_path: Path) -> None:
    artifact = tmp_path / "input.txt"
    artifact.write_bytes(b"RaptQA\n")

    assert (
        fair.sha256_file(artifact)
        == "707c0b3a99d619afaf0773201bf71be9b85b8212df7083085af712f48d4137c0"
    )


def test_plot_min_energy_handles_one_seed_and_missing_method(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    saved: list[Path] = []
    monkeypatch.setattr(fair, "_save_figure_variants", lambda _fig, path: saved.append(path))
    seed_df = pd.DataFrame([{"dataset": "RAPT3", "method": "neal", "min_energy": -3.0}])

    fair.plot_min_energy_publication(
        seed_df=seed_df,
        sqbm_min_map={"RAPT3": -4.0},
        datasets=["RAPT3"],
        out_base=tmp_path / "minima",
    )

    assert saved == [tmp_path / "minima"]
