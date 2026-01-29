"""Structural feature metrics helpers."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import torch

from .struct_features import StructuralFeatureStore


def _normalise_ids(
    store: StructuralFeatureStore, sequence_ids: Optional[Iterable[int]]
) -> Iterable[int]:
    if sequence_ids is None:
        return store.record_ids()
    return list(sequence_ids)


def compute_dot_bracket_metrics(
    store: StructuralFeatureStore,
    *,
    sequence_ids: Optional[Iterable[int]] = None,
) -> Dict[str, object]:
    """Aggregate dot-bracket coverage/match metrics for the specified sequences."""

    seq_ids = list(_normalise_ids(store, sequence_ids))
    total = len(seq_ids)
    if total == 0:
        return {
            "total": 0,
            "annotated": 0,
            "unannotated": 0,
            "match_ratio": 0.0,
            "coverage_mean": None,
            "coverage_std": None,
            "coverage_samples": 0,
        }

    annotated = 0
    coverage_values = []

    for seq_id in seq_ids:
        try:
            record = store.get_record(seq_id)
        except KeyError:
            continue
        tensor = record.dot_bracket
        if tensor is None:
            continue
        annotated += 1
        arr = tensor.detach().cpu()
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        mask = record.dot_bracket_mask
        if mask is not None:
            mask_arr = mask.detach().cpu()
            valid_mask = mask_arr == 0
        else:
            valid_mask = torch.ones(arr.shape[0], dtype=torch.bool)
        present = arr.sum(dim=1) > 0
        valid = present & valid_mask
        coverage = float(valid.sum().item()) / max(1, arr.shape[0])
        coverage_values.append(coverage)

    unannotated = max(0, total - annotated)
    ratio = annotated / float(total)

    if coverage_values:
        coverage_array = np.asarray(coverage_values, dtype=np.float64)
        coverage_mean = float(coverage_array.mean())
        coverage_std = float(coverage_array.std())
    else:
        coverage_mean = None
        coverage_std = None

    return {
        "total": total,
        "annotated": annotated,
        "unannotated": unannotated,
        "match_ratio": ratio,
        "coverage_mean": coverage_mean,
        "coverage_std": coverage_std,
        "coverage_samples": len(coverage_values),
    }


__all__ = ["compute_dot_bracket_metrics"]
