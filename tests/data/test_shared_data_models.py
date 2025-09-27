import datetime as dt
from typing import Any, Dict, List

import importlib
import pytest


@pytest.fixture(scope="module")
def shared_module():
    return importlib.import_module("selex_rbm.data.shared")


@pytest.mark.parametrize(
    "fields",
    [
        ("SplitLoadResult", ["train_indices", "test_indices", "metadata", "report"]),
        ("ValidationReport", ["passed", "warnings", "summary", "checked_at"]),
        ("TopNEntry", ["sequence", "weight", "source", "rank", "metadata"]),
        ("CountsTensorBundle", ["counts", "index_map", "metadata"]),
    ],
)
def test_shared_data_models_shape(shared_module, fields):
    name, expected_fields = fields
    model = getattr(shared_module, name)
    instance_kwargs: Dict[str, Any]

    if name == "ValidationReport":
        instance_kwargs = {
            "passed": True,
            "warnings": [],
            "summary": {},
            "checked_at": dt.datetime(2025, 9, 27, tzinfo=dt.timezone.utc),
        }
    elif name == "SplitLoadResult":
        dummy_metadata = shared_module.SplitMetadata(
            seed=0,
            created_at="2025-09-27T00:00:00+00:00",
            dataset_dir="/tmp",
            dataset_files=["a.csv"],
            num_train=1,
            num_test=1,
            split_fraction=0.5,
            version=1,
        )
        instance_kwargs = {
            "train_indices": [0],
            "test_indices": [1],
            "metadata": dummy_metadata,
            "report": shared_module.ValidationReport(
                passed=True,
                warnings=[],
                summary={},
                checked_at=dt.datetime(2025, 9, 27, tzinfo=dt.timezone.utc),
            ),
        }
    elif name == "TopNEntry":
        instance_kwargs = {
            "sequence": "AUGC",
            "weight": 0.5,
            "source": "data",
            "rank": 1,
            "metadata": {"round": 3},
        }
    elif name == "CountsTensorBundle":
        import torch

        instance_kwargs = {
            "counts": torch.tensor([[1.0]]),
            "index_map": {0: 0},
            "metadata": {"device": "cpu"},
        }
    else:
        pytest.fail("unexpected name")

    obj = model(**instance_kwargs)
    for field in expected_fields:
        assert hasattr(obj, field)


def test_validation_report_defaults(shared_module):
    report = shared_module.ValidationReport(passed=False, warnings=["warn"], summary={})
    now = dt.datetime.now(tz=dt.timezone.utc)
    assert isinstance(report.checked_at, dt.datetime)
    assert report.checked_at.tzinfo is not None
    assert report.checked_at <= now


def test_topnentry_is_hashable(shared_module):
    entry = shared_module.TopNEntry("AUGC", 1.0, "data", 0, {"round": 3})
    entries: List[shared_module.TopNEntry] = [entry]
    assert entries[0].sequence == "AUGC"

