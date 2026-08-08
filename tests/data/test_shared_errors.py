import pytest

from selex_rbm.data import RnaSeqBetaDataset

DATASET_DIR = "selex_data/toy_data_10/processed/counts"


def test_load_or_prepare_split_wraps_errors(monkeypatch):
    from selex_rbm.data import shared as shared_utils

    dataset = RnaSeqBetaDataset(DATASET_DIR)
    split_path = "dummy.json"

    def boom(*args, **kwargs):
        raise RuntimeError("fail")

    monkeypatch.setattr(shared_utils, "prepare_train_test_split", boom)

    with pytest.raises(shared_utils.SharedSplitError):
        shared_utils.load_or_prepare_split(
            dataset,
            split_path,
            test_fraction=0.1,
            random_seed=1,
        )


def test_counts_tensor_wraps_runtime(monkeypatch):
    from selex_rbm.data import shared as shared_utils

    dataset = RnaSeqBetaDataset(DATASET_DIR)

    def boom(*args, **kwargs):
        raise RuntimeError("tensor fail")

    monkeypatch.setattr(shared_utils, "build_data_counts_map_gpu", boom)

    with pytest.raises(shared_utils.CountsTensorError):
        shared_utils.counts_tensor(dataset, [0, 1], device=shared_utils.torch.device("cpu"))
