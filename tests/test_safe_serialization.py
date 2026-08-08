from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data.struct_features import FeatureRecord, load_feature_payload
from selex_rbm.serialization import load_tensor_payload

REPO_ROOT = Path(__file__).resolve().parents[1]


class UnexpectedPayload:
    pass


class UnexpectedFeature:
    pass


def _assert_payload_equal(expected: Any, actual: Any) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert expected.dtype == actual.dtype
        assert expected.shape == actual.shape
        assert torch.equal(expected, actual)
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert expected.keys() == actual.keys()
        for key in expected:
            _assert_payload_equal(expected[key], actual[key])
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected))
        assert len(expected) == len(actual)
        for expected_item, actual_item in zip(expected, actual):
            _assert_payload_equal(expected_item, actual_item)
        return
    assert expected == actual


@pytest.mark.parametrize(
    "relative_path",
    [
        Path("paper_results/models/RAPT1/multi_beta/checkpoint_epoch_19999.pth"),
        Path("paper_results/models/RAPT3/multi_beta/checkpoint_epoch_19999.pth"),
    ],
)
def test_tensor_only_loader_preserves_tracked_checkpoint(relative_path: Path) -> None:
    path = REPO_ROOT / relative_path
    expected = torch.load(path, map_location="cpu", weights_only=True)

    actual = load_tensor_payload(path, map_location="cpu")

    _assert_payload_equal(expected, actual)


def test_dataset_cache_loader_preserves_tensor_payload(tmp_path: Path) -> None:
    data_dir = tmp_path / "counts"
    data_dir.mkdir()
    csv_path = data_dir / "toy_1R_counts.csv"
    csv_path.write_text("Aptamer_sequence,read_counts\nA,3\n", encoding="utf-8")
    stat = csv_path.stat()
    onehot = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    cache_payload = {
        "metadata": {
            "version": 1,
            "files": [(csv_path.name, stat.st_size, int(stat.st_mtime))],
        },
        "state": {
            "mode_length": 1,
            "rounds_sorted": [1],
            "id_to_seq": ["A"],
            "data_list": [(0, 0, 3.0)],
            "weights": torch.tensor([3.0]),
            "onehot": onehot,
            "bidx": torch.tensor([0]),
            "seq_id": torch.tensor([0]),
        },
    }
    torch.save(cache_payload, data_dir / ".rna_seq_beta_cache_v1.pt")

    dataset = RnaSeqBetaDataset(str(data_dir))

    assert dataset.cache_hit is True
    assert dataset.id_to_seq == ["A"]
    assert dataset.data_list == [(0, 0, 3.0)]
    assert torch.equal(dataset.onehot_cpu, onehot)


def test_tensor_only_loader_rejects_unallowlisted_python_objects(tmp_path: Path) -> None:
    path = tmp_path / "untrusted.pt"
    torch.save(UnexpectedPayload(), path)

    with pytest.raises(Exception, match="Weights only load failed"):
        load_tensor_payload(path, map_location="cpu")


def test_feature_loader_allows_the_expected_record_type(tmp_path: Path) -> None:
    path = tmp_path / "features.pt"
    expected_record = FeatureRecord(sequence_attrs=torch.tensor([0.25, 0.75]))
    torch.save({"records": {7: expected_record}, "layout": {}}, path)

    payload = load_feature_payload(path)

    actual_record = payload["records"][7]
    assert isinstance(actual_record, FeatureRecord)
    assert torch.equal(actual_record.sequence_attrs, expected_record.sequence_attrs)


def test_feature_loader_rejects_other_custom_types(tmp_path: Path) -> None:
    path = tmp_path / "features.pt"
    torch.save({"records": {7: UnexpectedFeature()}, "layout": {}}, path)

    with pytest.raises(Exception, match="Weights only load failed"):
        load_feature_payload(path)
