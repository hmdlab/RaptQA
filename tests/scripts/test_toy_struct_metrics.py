from __future__ import annotations

from scripts.pipeline.run_toy_struct_end_to_end import compute_distribution_metrics


def test_compute_distribution_metrics_balanced_counts() -> None:
    truth = {
        "AAAAA": 100.0,
        "AAAAC": 50.0,
        "AAAAG": 25.0,
    }
    sample = {
        "AAAAA": 60.0,
        "AAAAC": 30.0,
        "AAAAT": 10.0,
    }

    metrics = compute_distribution_metrics(truth_counts=truth, sample_counts=sample, top_n=2)

    assert metrics["support_size"] == 4
    assert metrics["sample_unique"] == 3
    # The top sequence should overlap (AAAAA)
    assert metrics["top_overlap_count"] >= 1
    assert metrics["kl_truth_to_sample"] >= 0.0
    assert metrics["kl_sample_to_truth"] >= 0.0
