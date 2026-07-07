import math

import pytest
import torch

from selex_rbm.data import RnaSeqBetaDataset, build_data_counts_map_gpu
from selex_rbm.eval.services import dataset_top_n_sequences


def _dataset():
    return RnaSeqBetaDataset("selex_data/toy_data_10/processed/counts")


def test_top_n_sequences_matches_eval_helper():
    dataset = _dataset()
    indices = list(range(100))

    from selex_rbm.data import shared as shared_utils

    expected = dataset_top_n_sequences(dataset, indices, 10)
    result = shared_utils.top_n_sequences(
        dataset,
        indices,
        n_top=10,
        source="data",
    )

    assert len(result) == len(expected)
    for entry, (idx, seq, rc) in zip(result, expected):
        assert entry.sequence == seq
        assert math.isclose(entry.weight, rc, rel_tol=1e-6)
        assert entry.metadata["dataset_index"] == idx
        assert entry.source == "data"


def test_top_n_sequences_rejects_unknown_strategy():
    dataset = _dataset()
    from selex_rbm.data import shared as shared_utils

    with pytest.raises(ValueError):
        shared_utils.top_n_sequences(
            dataset, [0, 1, 2], n_top=1, source="data", tie_break="invalid"
        )

    with pytest.raises(ValueError):
        shared_utils.top_n_sequences(dataset, [0], n_top=1, source="data", weights="unknown")


def test_counts_tensor_aligns_with_legacy():
    dataset = _dataset()
    indices = list(range(0, 50, 2))
    device = torch.device("cpu")

    from selex_rbm.data import shared as shared_utils

    bundle = shared_utils.counts_tensor(
        dataset,
        indices,
        device=device,
    )

    expected = build_data_counts_map_gpu(dataset, dataset.get_rounds_sorted(), indices, device)
    assert torch.equal(bundle.counts, expected)
    assert bundle.metadata["device"] == str(device)
    assert bundle.index_map[indices[0]] == 0


def test_sequence_weight_vector_handles_log_space():
    dataset = _dataset()
    # construct synthetic log counts by overwriting weights temporarily
    indices = list(range(5))

    from selex_rbm.data import shared as shared_utils

    weights = shared_utils.sequence_weight_vector(dataset, indices, log_space=False)
    assert weights.shape[0] == len(indices)
    assert all(weight >= 0 for weight in weights)

    # create fake log-space dataset copy by monkeypatching read counts
    original_get_full_record = dataset.get_full_record

    def fake_full_record(idx):
        oh, beta_idx, rc, seq_id = original_get_full_record(idx)
        return oh, beta_idx, math.log10(rc + 1) if rc > 0 else -math.inf, seq_id

    dataset.get_full_record = fake_full_record  # type: ignore[attr-defined]
    log_weights = shared_utils.sequence_weight_vector(dataset, indices, log_space=True)
    dataset.get_full_record = original_get_full_record  # type: ignore[attr-defined]

    assert torch.all(log_weights >= 0)
    assert torch.all(log_weights >= weights)
