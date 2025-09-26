"""Dataset service for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Set

from selex_rbm.config import TrainingConfig
from selex_rbm.data import RnaSeqBetaDataset, prepare_train_test_split
from selex_rbm.training.services.context import TrainingServicesContext


@dataclass
class DatasetArtifacts:
    """Dataset-related artefacts made available to other services."""

    dataset: RnaSeqBetaDataset
    train_indices: List[int]
    test_indices: List[int]
    train_sequences: Set[str]
    test_sequences: Set[str]
    D: int
    Q: int
    num_betas: int
    round_list: Sequence[int]


class DatasetService:
    """Prepare dataset resources for the service-based trainer path."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def build(self, context: TrainingServicesContext) -> DatasetArtifacts:
        cfg = self.config
        data_cfg = cfg.data
        main_cfg = cfg.main
        device = context.device

        dataset = RnaSeqBetaDataset(data_cfg.data_dir)
        D = dataset.get_mode_length()
        Q = 4
        num_betas = dataset.get_num_betas()
        round_list = dataset.get_rounds_sorted()
        print(f"[INFO] round_list={round_list}, num_betas={num_betas}")

        train_seqs, test_seqs, split_metadata = prepare_train_test_split(
            dataset=dataset,
            split_file=data_cfg.split_file,
            test_fraction=data_cfg.test_fraction,
            random_seed=data_cfg.split_seed,
        )
        if split_metadata:
            print(
                f"[INFO] Split metadata -> seed={split_metadata.seed}, created_at={split_metadata.created_at}, "
                f"files={len(split_metadata.dataset_files)}"
            )

        train_indices: List[int] = []
        test_indices: List[int] = []
        for idx in range(len(dataset)):
            _, _, _, seq_id = dataset.get_full_record(idx)
            seq_str = dataset.id_to_seq[seq_id]
            if seq_str in test_seqs:
                test_indices.append(idx)
            else:
                train_indices.append(idx)

        return DatasetArtifacts(
            dataset=dataset,
            train_indices=train_indices,
            test_indices=test_indices,
            train_sequences=set(train_seqs),
            test_sequences=set(test_seqs),
            D=D,
            Q=Q,
            num_betas=num_betas,
            round_list=round_list,
        )
