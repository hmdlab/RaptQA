"""Dataset-related helpers for evaluation workflows."""

from __future__ import annotations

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


__all__ = [
    "EvaluationSplitArtifacts",
    "dataset_top_n_sequences",
    "load_split_artifacts",
]
