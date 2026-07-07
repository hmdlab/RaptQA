from __future__ import annotations

from pathlib import Path

import torch

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils
from selex_rbm.eval.config import EvalRunConfig, discover_single_checkpoint
from selex_rbm.eval.engine import EvaluationEngine
from selex_rbm.eval.services import dataset_top_n_sequences, prepare_count_tensors

DATASET_DIR = Path("selex_data/toy_data_10/processed/counts")


def _sequence_set(dataset: RnaSeqBetaDataset, indices: list[int]) -> set[str]:
    seqs: set[str] = set()
    for idx in indices:
        _, _, _, seq_id = dataset.get_full_record(idx)
        seqs.add(dataset.id_to_sequence(seq_id))
    return seqs


def test_get_top_n_sequences_respects_readcount_and_stable_ties() -> None:
    dataset = RnaSeqBetaDataset(str(DATASET_DIR))
    indices = [0, 1, 2, 3, 4, 9, 10]

    n = 6
    results = dataset_top_n_sequences(dataset, indices, n_top_sequences=n)

    assert len(results) == n
    weights = [entry[2] for entry in results]
    assert weights == sorted(weights, reverse=True)

    tie_indices = [entry[0] for entry in results if entry[2] == weights[-1]]
    assert tie_indices == sorted(tie_indices)


def test_get_tensors_from_indices_batches_in_dataset_order() -> None:
    dataset = RnaSeqBetaDataset(str(DATASET_DIR))
    indices = [5, 6, 7]

    bundle = prepare_count_tensors(
        dataset=dataset,
        indices=indices,
        device=torch.device("cpu"),
        round_count=len(dataset.get_rounds_sorted()),
    )
    vis, beta = bundle.onehot, bundle.beta_indices

    assert vis.shape[0] == len(indices)
    assert beta.shape == (len(indices),)
    assert beta.tolist() == [dataset.get_full_record(idx)[1] for idx in indices]

    expected_dim = dataset.get_mode_length() * 4
    assert vis.shape[1] == expected_dim


def test_evaluation_engine_resolve_config_infers_defaults(tmp_path: Path) -> None:
    dataset = RnaSeqBetaDataset(str(DATASET_DIR))

    checkpoint_dir = tmp_path / (
        "Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_hE8_hG4"
    )
    pretrain_path = checkpoint_dir / "pretrainE" / "pretrained_E_in_MultiTemperatureRBM.pth"
    pretrain_path.parent.mkdir(parents=True, exist_ok=True)
    pretrain_path.write_bytes(b"stub")

    split_path = tmp_path / "split_info.json"
    train_indices = list(range(5))
    test_indices = list(range(5, 8))
    metadata = shared_utils.SplitMetadata(
        seed=123,
        created_at="2025-09-28T00:00:00+00:00",
        dataset_dir=str(Path(dataset.data_dir).resolve()),
        dataset_files=[Path(p).name for p in dataset.get_source_files()],
        num_train=len(train_indices),
        num_test=len(test_indices),
        split_fraction=0.1,
        version=1,
    )
    payload = shared_utils.build_split_payload(
        _sequence_set(dataset, train_indices),
        _sequence_set(dataset, test_indices),
        metadata,
    )
    shared_utils.write_split_payload(split_path, payload)

    cfg = EvalRunConfig(
        data_dir=Path(dataset.data_dir),
        checkpoint_dir=checkpoint_dir,
        epoch=20,
        split_json=split_path,
        fac_hidden_unit_e=8,
        fac_hidden_unit_g=4,
        frequency_already_log=True,
        compute_ais=False,
    )

    engine = EvaluationEngine(cfg)
    resolved = engine._resolve_config()

    assert resolved.single_checkpoint == pretrain_path
    expected_output = checkpoint_dir / "eval_epoch_20_topN_50_samples_1000"
    assert resolved.output_dir == expected_output
    assert resolved.summary_path == expected_output / "evaluation_summary.txt"
    assert resolved.fac_hidden_unit_e == 8
    assert resolved.fac_hidden_unit_g == 4
    assert resolved.split_json == split_path


def test_discover_single_checkpoint_falls_back_to_latest_epoch(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "Result_lrMain0.1_hE4_hG4"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in (1, 9800, 19999):
        (checkpoint_dir / f"checkpoint_epoch_{epoch}.pth").write_bytes(b"stub")

    discovered = discover_single_checkpoint(checkpoint_dir)
    assert discovered.name == "checkpoint_epoch_19999.pth"
