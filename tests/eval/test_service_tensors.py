from __future__ import annotations

from typing import List

import pytest
import torch

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data.struct_features import FeatureRecord, StructuralFeatureStore
from selex_rbm.eval.services import prepare_count_tensors

DATASET_DIR = "selex_data/toy_data_10/processed/counts"


def _dataset() -> RnaSeqBetaDataset:
    return RnaSeqBetaDataset(DATASET_DIR)


def _struct_store(dataset: RnaSeqBetaDataset, extra_dim: int = 2) -> StructuralFeatureStore:
    length = dataset.get_mode_length()
    base_dim = length * 4
    records = {
        seq_id: FeatureRecord(msa=torch.zeros(length, extra_dim))
        for seq_id in range(dataset.num_seqs)
    }
    return StructuralFeatureStore.from_records(
        base_dim=base_dim,
        sequence_length=length,
        records=records,
    )


def test_prepare_count_tensors_shapes_and_device() -> None:
    dataset = _dataset()
    indices: List[int] = [0, 1, 2]
    bundle = prepare_count_tensors(
        dataset=dataset,
        indices=indices,
        device=torch.device("cpu"),
        round_count=len(dataset.get_rounds_sorted()),
    )

    assert bundle.onehot.shape[0] == len(indices)
    assert bundle.onehot.device.type == "cpu"
    assert bundle.beta_indices.tolist() == [dataset.get_full_record(i)[1] for i in indices]


def test_prepare_count_tensors_requires_indices() -> None:
    dataset = _dataset()
    with pytest.raises(ValueError):
        prepare_count_tensors(
            dataset=dataset,
            indices=[],
            device=torch.device("cpu"),
            round_count=len(dataset.get_rounds_sorted()),
        )


def test_prepare_count_tensors_validates_round_count() -> None:
    dataset = _dataset()
    indices: List[int] = [0, 1]
    with pytest.raises(ValueError):
        prepare_count_tensors(
            dataset=dataset,
            indices=indices,
            device=torch.device("cpu"),
            round_count=0,
        )

    indices_with_beta_one: List[int] = [0, 1027]
    with pytest.raises(ValueError):
        prepare_count_tensors(
            dataset=dataset,
            indices=indices_with_beta_one,
            device=torch.device("cpu"),
            round_count=1,
        )


def test_prepare_count_tensors_with_struct_store() -> None:
    dataset = _dataset()
    store = _struct_store(dataset, extra_dim=2)
    indices: List[int] = [0, 1]
    bundle = prepare_count_tensors(
        dataset=dataset,
        indices=indices,
        device=torch.device("cpu"),
        round_count=len(dataset.get_rounds_sorted()),
        struct_store=store,
        include_base_one_hot=True,
    )

    assert bundle.augmented is not None
    assert bundle.augmented.shape[0] == len(indices)
    expected_dim = bundle.onehot.shape[1] + dataset.get_mode_length() * 2
    assert bundle.augmented.shape[1] == expected_dim
