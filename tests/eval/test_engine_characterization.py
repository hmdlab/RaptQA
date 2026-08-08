from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils
from selex_rbm.eval.config import (
    EvalRunConfig,
    discover_single_checkpoint,
    serialise_eval_config,
)
from selex_rbm.eval.engine import EvaluationEngine, _set_random_seed
from selex_rbm.eval.services import (
    dataset_read_count_threshold_sequences,
    dataset_top_n_sequences,
    prepare_count_tensors,
)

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


def test_get_read_count_threshold_sequences_keeps_all_eligible_stable_sorted() -> None:
    dataset = RnaSeqBetaDataset(str(DATASET_DIR))
    indices = [0, 1, 2, 3, 4, 9, 10]

    results = dataset_read_count_threshold_sequences(
        dataset,
        indices,
        read_count_threshold=2.0,
        frequency_already_log=False,
    )

    expected = [
        entry
        for entry in dataset_top_n_sequences(dataset, indices, n_top_sequences=len(indices))
        if entry[2] >= 2.0
    ]
    assert results == expected
    assert all(entry[2] >= 2.0 for entry in results)


def test_read_count_threshold_rejects_log_transformed_counts() -> None:
    dataset = RnaSeqBetaDataset(str(DATASET_DIR))

    with pytest.raises(ValueError, match="raw-count datasets"):
        dataset_read_count_threshold_sequences(
            dataset,
            [0, 1, 2],
            read_count_threshold=5,
            frequency_already_log=True,
        )


@pytest.mark.parametrize("threshold", [-1, float("nan"), float("inf")])
def test_eval_config_rejects_invalid_read_count_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="finite non-negative"):
        EvalRunConfig(
            data_dir=DATASET_DIR,
            checkpoint_dir=Path("checkpoints"),
            epoch=1,
            read_count_threshold=threshold,
        )


def test_serialised_config_records_only_active_cohort_selector() -> None:
    config = EvalRunConfig(
        data_dir=DATASET_DIR,
        checkpoint_dir=Path("checkpoints"),
        epoch=1,
        top_n=200,
        read_count_threshold=5,
    )

    evaluation = serialise_eval_config(config)["evaluation"]

    assert evaluation["read_count_threshold"] == 5
    assert "top_n" not in evaluation


def test_random_seed_reset_replays_torch_draws() -> None:
    _set_random_seed(1234, torch.device("cpu"))
    first = torch.rand(8)
    _set_random_seed(1234, torch.device("cpu"))
    second = torch.rand(8)

    torch.testing.assert_close(first, second, rtol=0, atol=0)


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


def test_evaluation_engine_names_read_count_threshold_output(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "Result_lrMain0.1_hE4_hG4"
    checkpoint_dir.mkdir(parents=True)
    single_checkpoint = tmp_path / "single.pth"
    single_checkpoint.write_bytes(b"stub")

    cfg = EvalRunConfig(
        data_dir=DATASET_DIR,
        checkpoint_dir=checkpoint_dir,
        single_checkpoint=single_checkpoint,
        epoch=20,
        split_json=tmp_path / "split_info.json",
        fac_hidden_unit_e=4,
        fac_hidden_unit_g=4,
        frequency_already_log=False,
        compute_ais=False,
        read_count_threshold=5,
    )

    resolved = EvaluationEngine(cfg)._resolve_config()

    expected_output = checkpoint_dir / "eval_epoch_20_rcGE5_samples_1000"
    assert resolved.output_dir == expected_output


def test_ignore_g_compatibility_option_only_changes_default_output_naming(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "Result_lrMain0.1_hE4_hG4"
    checkpoint_dir.mkdir(parents=True)
    single_checkpoint = tmp_path / "single.pth"
    single_checkpoint.write_bytes(b"stub")

    base_config = EvalRunConfig(
        data_dir=DATASET_DIR,
        checkpoint_dir=checkpoint_dir,
        single_checkpoint=single_checkpoint,
        epoch=20,
        split_json=tmp_path / "split_info.json",
        fac_hidden_unit_e=4,
        fac_hidden_unit_g=4,
        frequency_already_log=False,
        compute_ais=False,
    )

    standard = EvaluationEngine(base_config)._resolve_config()
    compatibility = EvaluationEngine(base_config.with_updates(ignore_g=True))._resolve_config()

    assert standard.output_dir == checkpoint_dir / "eval_epoch_20_topN_50_samples_1000"
    assert compatibility.output_dir == (checkpoint_dir / "eval_epoch_20_topN_50_samples_1000_Eonly")
    assert compatibility.summary_path == compatibility.output_dir / "evaluation_summary.txt"

    standard_fields = asdict(standard)
    compatibility_fields = asdict(compatibility)
    for naming_field in ("ignore_g", "output_dir", "summary_path"):
        standard_fields.pop(naming_field)
        compatibility_fields.pop(naming_field)
    assert compatibility_fields == standard_fields


def test_discover_single_checkpoint_falls_back_to_latest_epoch(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "Result_lrMain0.1_hE4_hG4"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in (1, 9800, 19999):
        (checkpoint_dir / f"checkpoint_epoch_{epoch}.pth").write_bytes(b"stub")

    discovered = discover_single_checkpoint(checkpoint_dir)
    assert discovered.name == "checkpoint_epoch_19999.pth"
