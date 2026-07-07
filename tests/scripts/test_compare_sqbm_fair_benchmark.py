from __future__ import annotations

from pathlib import Path

import numpy as np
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
