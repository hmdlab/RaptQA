import json
import logging
from pathlib import Path

import pytest

from selex_rbm.data import RnaSeqBetaDataset


DATASET_DIR = Path("data/toy_data_10/processed/counts")


class DummyLogger:
    def __init__(self):
        self.messages = []

    def info(self, msg: str, *args, **kwargs):
        self.messages.append(("info", msg % args if args else msg))

    def warning(self, msg: str, *args, **kwargs):
        self.messages.append(("warning", msg % args if args else msg))

    def debug(self, msg: str, *args, **kwargs):
        self.messages.append(("debug", msg % args if args else msg))


@pytest.fixture(scope="module")
def shared_module():
    import importlib

    return importlib.import_module("selex_rbm.data.shared")


@pytest.fixture
def dataset():
    return RnaSeqBetaDataset(str(DATASET_DIR))


def _indices_to_sequences(dataset: RnaSeqBetaDataset, indices):
    seqs = set()
    for idx in indices:
        _, _, _, seq_id = dataset.get_full_record(idx)
        seqs.add(dataset.id_to_sequence(seq_id))
    return seqs


def test_load_or_prepare_split_creates_file(shared_module, dataset, tmp_path):
    logger = DummyLogger()
    split_path = tmp_path / "split.json"

    result = shared_module.load_or_prepare_split(
        dataset,
        split_path,
        test_fraction=0.2,
        random_seed=123,
        logger=logger,
    )

    assert split_path.exists()
    assert isinstance(result.train_indices, list)
    assert isinstance(result.metadata, shared_module.SplitMetadata)
    assert result.report.passed is True
    assert not result.report.warnings

    with split_path.open() as fp:
        payload = json.load(fp)
    assert set(payload["train_seqs"]) == _indices_to_sequences(dataset, result.train_indices)
    assert set(payload["test_seqs"]) == _indices_to_sequences(dataset, result.test_indices)

    # repeated call returns identical indices
    repeat = shared_module.load_or_prepare_split(
        dataset,
        split_path,
        test_fraction=0.2,
        random_seed=321,
        logger=logger,
    )
    assert result.train_indices == repeat.train_indices
    assert result.test_indices == repeat.test_indices
    assert repeat.report.passed is True


def test_load_or_prepare_split_warns_on_missing_metadata(shared_module, dataset, tmp_path):
    split_path = tmp_path / "split_missing_meta.json"
    payload = {
        "train_seqs": ["AAA"],
        "test_seqs": ["BBB"],
        # metadata intentionally missing to trigger warning path
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")

    logger = DummyLogger()
    result = shared_module.load_or_prepare_split(
        dataset,
        split_path,
        test_fraction=0.1,
        random_seed=0,
        logger=logger,
    )

    assert result.report.passed is False
    assert any("metadata" in warning for _, warning in logger.messages if _ == "warning")


def test_load_or_prepare_split_validates_fraction(shared_module, dataset, tmp_path):
    with pytest.raises(ValueError):
        shared_module.load_or_prepare_split(
            dataset,
            tmp_path / "split.json",
            test_fraction=-0.1,
            random_seed=0,
        )
