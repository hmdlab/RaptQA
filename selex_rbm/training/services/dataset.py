"""Dataset service for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set

from selex_rbm.config import TrainingConfig
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils
from selex_rbm.data.shared import SplitLoadResult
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
    split_metadata: Optional[shared_utils.SplitMetadata] = None
    split_report: Optional[shared_utils.ValidationReport] = None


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

        split_result: SplitLoadResult = shared_utils.load_or_prepare_split(
            dataset,
            data_cfg.split_file,
            test_fraction=data_cfg.test_fraction,
            random_seed=data_cfg.split_seed,
        )
        split_metadata = split_result.metadata
        if split_metadata:
            print(
                f"[INFO] Split metadata -> seed={split_metadata.seed}, created_at={split_metadata.created_at}, "
                f"files={len(split_metadata.dataset_files)}"
            )
        if split_result.report.warnings:
            for warning in split_result.report.warnings:
                print(f"[WARN] shared-split: {warning}")

        train_indices = split_result.train_indices
        test_indices = split_result.test_indices

        def _indices_to_sequences(indices: Sequence[int]) -> Set[str]:
            seqs: Set[str] = set()
            for idx in indices:
                _, _, _, seq_id = dataset.get_full_record(idx)
                seqs.add(dataset.id_to_sequence(seq_id))
            return seqs

        train_sequences = _indices_to_sequences(train_indices)
        test_sequences = _indices_to_sequences(test_indices)

        return DatasetArtifacts(
            dataset=dataset,
            train_indices=train_indices,
            test_indices=test_indices,
            train_sequences=train_sequences,
            test_sequences=test_sequences,
            D=D,
            Q=Q,
            num_betas=num_betas,
            round_list=round_list,
            split_metadata=split_metadata,
            split_report=split_result.report,
        )
