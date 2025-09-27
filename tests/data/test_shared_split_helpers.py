import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def shared_module():
    import importlib

    return importlib.import_module("selex_rbm.data.shared")


def test_metadata_payload_roundtrip(shared_module):
    metadata = shared_module.SplitMetadata(
        seed=42,
        created_at="2025-09-27T01:02:03+00:00",
        dataset_dir="/tmp/data",
        dataset_files=["a.csv", "b.csv"],
        num_train=10,
        num_test=5,
        split_fraction=0.3333,
        version=2,
    )

    payload = shared_module.metadata_to_payload(metadata)
    assert payload["seed"] == 42
    assert payload["dataset_files"] == ["a.csv", "b.csv"]

    restored = shared_module.metadata_from_payload(payload)
    assert restored == metadata


def test_dump_split_payload_sorting(shared_module, tmp_path):
    train = {"seq3", "seq1"}
    test = {"seq2"}
    metadata = shared_module.SplitMetadata(
        seed=0,
        created_at="2025-09-27T00:00:00+00:00",
        dataset_dir="/tmp",
        dataset_files=["data.csv"],
        num_train=2,
        num_test=1,
        split_fraction=0.5,
        version=1,
    )

    payload = shared_module.build_split_payload(train, test, metadata)
    assert payload["train_seqs"] == ["seq1", "seq3"]
    assert payload["test_seqs"] == ["seq2"]

    target = tmp_path / "split.json"
    shared_module.write_split_payload(target, payload)
    with target.open() as fp:
        disk_payload = json.load(fp)
    assert disk_payload["train_seqs"] == ["seq1", "seq3"]


def test_split_manager_bridge(shared_module, tmp_path):
    from selex_rbm.data import SplitManager

    metadata = shared_module.SplitMetadata(
        seed=1,
        created_at="2025-09-27T00:00:00+00:00",
        dataset_dir="/tmp",
        dataset_files=["x.csv"],
        num_train=1,
        num_test=0,
        split_fraction=0.0,
        version=1,
    )

    manager = SplitManager(tmp_path / "split.json")
    payload = shared_module.build_split_payload({"A"}, set(), metadata)
    shared_module.write_split_payload(manager.path, payload)

    train, test, loaded_metadata = manager.load()
    assert train == {"A"}
    assert test == set()
    assert loaded_metadata == metadata

