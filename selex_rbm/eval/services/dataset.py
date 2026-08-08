"""Dataset-related helpers for evaluation workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils


@dataclass(frozen=True)
class EvaluationSplitArtifacts:
    """Hold train/test split artefacts for evaluation runs."""

    train_indices: List[int]
    test_indices: List[int]
    train_sequences: Set[str]
    test_sequences: Set[str]


def _indices_to_sequences(dataset: RnaSeqBetaDataset, indices: Iterable[int]) -> Set[str]:
    sequences: Set[str] = set()
    for idx in indices:
        _, _, _, seq_id = dataset.get_full_record(int(idx))
        sequences.add(dataset.id_to_sequence(seq_id))
    return sequences


def load_split_artifacts(
    dataset: RnaSeqBetaDataset,
    split_path: Path,
) -> EvaluationSplitArtifacts:
    """Load the evaluation split JSON and return indices + sequence sets."""

    if not split_path.exists():
        raise FileNotFoundError(split_path)

    split_result = shared_utils.load_or_prepare_split(
        dataset,
        split_path,
        test_fraction=0.0,
        random_seed=0,
    )

    train_indices = list(split_result.train_indices)
    test_indices = list(split_result.test_indices)

    return EvaluationSplitArtifacts(
        train_indices=train_indices,
        test_indices=test_indices,
        train_sequences=_indices_to_sequences(dataset, train_indices),
        test_sequences=_indices_to_sequences(dataset, test_indices),
    )


def dataset_top_n_sequences(
    dataset: RnaSeqBetaDataset,
    data_indices: Sequence[int],
    n_top_sequences: int,
) -> List[Tuple[int, str, float]]:
    """Return dataset-oriented top-N tuples sorted by read count."""

    entries = shared_utils.top_n_sequences(
        dataset,
        data_indices,
        n_top=n_top_sequences,
        source="data",
    )

    tuples: List[Tuple[int, str, float]] = []
    for entry in entries:
        dataset_index = int(entry.metadata.get("dataset_index", -1))
        tuples.append((dataset_index, entry.sequence, float(entry.weight)))
    return tuples


def dataset_read_count_threshold_sequences(
    dataset: RnaSeqBetaDataset,
    data_indices: Sequence[int],
    read_count_threshold: float,
    *,
    frequency_already_log: bool,
) -> List[Tuple[int, str, float]]:
    """Return all sequences meeting a raw read-count threshold.

    Entries are ordered by decreasing read count with the input order as the
    stable tie-break, matching :func:`dataset_top_n_sequences`. Returned
    weights retain the dataset representation so downstream weighted metrics
    preserve their existing semantics.
    """

    threshold = float(read_count_threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("read_count_threshold must be a finite non-negative value")
    if frequency_already_log:
        raise ValueError(
            "read-count threshold selection requires raw-count datasets; "
            "the stored log transform is not self-describing"
        )

    candidates: List[Tuple[int, str, float, int]] = []
    for order, idx in enumerate(data_indices):
        _, _, stored_count, seq_id = dataset.get_full_record(int(idx))
        weight = float(stored_count)
        if weight >= threshold:
            candidates.append((int(idx), dataset.id_to_sequence(int(seq_id)), weight, order))

    candidates.sort(key=lambda item: (-item[2], item[3]))
    return [(idx, sequence, weight) for idx, sequence, weight, _ in candidates]


__all__ = [
    "EvaluationSplitArtifacts",
    "dataset_read_count_threshold_sequences",
    "dataset_top_n_sequences",
    "load_split_artifacts",
]
