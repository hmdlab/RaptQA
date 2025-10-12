from __future__ import annotations

import math

import torch

from selex_rbm.data.struct_features import FeatureRecord, StructuralFeatureStore
from selex_rbm.data.struct_metrics import compute_dot_bracket_metrics


def _record(values: list[list[float]], mask: list[float] | None = None) -> FeatureRecord:
    tensor = torch.tensor(values, dtype=torch.float32)
    mask_tensor = torch.tensor(mask, dtype=torch.float32) if mask is not None else None
    return FeatureRecord(dot_bracket=tensor, dot_bracket_mask=mask_tensor)


def test_compute_dot_bracket_metrics_counts_and_coverage() -> None:
    records = {
        0: _record([[1, 0, 0], [0, 1, 0]]),
        1: _record([[0, 1, 0], [0, 0, 0]], mask=[0, 1]),
    }
    store = StructuralFeatureStore.from_records(
        base_dim=8,
        sequence_length=2,
        records=records,
    )

    metrics = compute_dot_bracket_metrics(store, sequence_ids=range(3))

    assert metrics["total"] == 3
    assert metrics["annotated"] == 2
    assert metrics["unannotated"] == 1
    assert math.isclose(metrics["match_ratio"], 2 / 3, rel_tol=1e-6)
    assert metrics["coverage_samples"] == 2
    assert math.isclose(metrics["coverage_mean"], 0.75, rel_tol=1e-6)
    assert math.isclose(metrics["coverage_std"], 0.25, rel_tol=1e-6)


def test_compute_dot_bracket_metrics_handles_empty_sequences() -> None:
    store = StructuralFeatureStore.from_records(
        base_dim=4,
        sequence_length=0,
        records={},
    )

    metrics = compute_dot_bracket_metrics(store)
    assert metrics["total"] == 0
    assert metrics["annotated"] == 0
    assert metrics["match_ratio"] == 0.0
    assert metrics["coverage_samples"] == 0
    assert metrics["coverage_mean"] is None
    assert metrics["coverage_std"] is None
