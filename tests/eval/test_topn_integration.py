from pathlib import Path

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.eval.services import dataset_top_n_sequences, load_split_artifacts

DATASET_DIR = "selex_data/toy_data_10/processed/counts"


class _CallTracker:
    def __init__(self, func):
        self.func = func
        self.called = False

    def __call__(self, *args, **kwargs):
        self.called = True
        return self.func(*args, **kwargs)


def test_eval_topn_routes_through_shared(monkeypatch):
    from selex_rbm.data import shared as shared_utils

    tracker = _CallTracker(shared_utils.top_n_sequences)
    monkeypatch.setattr(shared_utils, "top_n_sequences", tracker)

    dataset = RnaSeqBetaDataset(DATASET_DIR)

    result = dataset_top_n_sequences(dataset, list(range(10)), 3)

    assert tracker.called
    assert len(result) == 3


def test_eval_split_loader_uses_shared(monkeypatch, tmp_path):
    from selex_rbm.data import shared as shared_utils

    dataset = RnaSeqBetaDataset(DATASET_DIR)
    split_path = tmp_path / "split.json"
    dataset_files = [Path(p).name for p in dataset.get_source_files()]
    payload = shared_utils.build_split_payload(
        {"A"},
        {"C"},
        shared_utils.SplitMetadata(
            seed=0,
            created_at="2025-09-27T00:00:00+00:00",
            dataset_dir=str(Path(dataset.data_dir).resolve()),
            dataset_files=dataset_files,
            num_train=1,
            num_test=1,
            split_fraction=0.1,
            version=1,
        ),
    )
    shared_utils.write_split_payload(split_path, payload)

    tracker = _CallTracker(shared_utils.load_or_prepare_split)
    monkeypatch.setattr(shared_utils, "load_or_prepare_split", tracker)

    load_split_artifacts(dataset, split_path)
    assert tracker.called
