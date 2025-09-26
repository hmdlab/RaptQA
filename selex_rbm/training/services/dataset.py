"""Dataset service for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set

import torch
from torch.utils.data import DataLoader

from selex_rbm.config import TrainingConfig
from selex_rbm.data import RnaSeqBetaDataset, prepare_train_test_split
from selex_rbm.training.sampling import (
    GpuSamplingTensors,
    SamplingResources,
    create_weighted_subset_loader,
    prepare_sampling_resources,
)
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.utils import log_cuda_memory


@dataclass
class DatasetArtifacts:
    """Dataset-related artefacts made available to other services."""

    dataset: RnaSeqBetaDataset
    train_indices: List[int]
    test_indices: List[int]
    train_sequences: Set[str]
    test_sequences: Set[str]
    sampling_resources: SamplingResources
    use_gpu_sampling: bool
    train_loader: Optional[DataLoader]
    test_loader: Optional[DataLoader]
    train_eval_loader: DataLoader
    test_eval_loader: DataLoader
    train_weights: torch.Tensor
    test_weights: torch.Tensor
    gpu_sampling: Optional[GpuSamplingTensors]
    all_onehot: Optional[torch.Tensor]
    all_bidx: Optional[torch.Tensor]
    train_idx_tensor: Optional[torch.Tensor]
    test_idx_tensor: Optional[torch.Tensor]
    subset_recycling: bool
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

        subset_recycling = main_cfg.recycle_gpu_sampling_caches
        buffer_shard_recycling = main_cfg.recycle_buffer_shards
        use_gpu_sampling = main_cfg.use_gpu_sampling

        sampling = prepare_sampling_resources(
            dataset,
            train_indices=train_indices,
            test_indices=test_indices,
            batch_size=main_cfg.batch_size,
            use_gpu_sampling=use_gpu_sampling,
            device=device,
            recycle_subsets=subset_recycling,
            recycle_buffer_shards=buffer_shard_recycling,
        )
        log_cuda_memory("trainer:after_sampling", device)

        if sampling.fallback_reason:
            print(f"[WARN] {sampling.fallback_reason}")
        if use_gpu_sampling and sampling.gpu is None:
            print(
                "[WARN] Falling back to CPU sampling for the current run; GPU sampling caches could not be initialised."
            )
            use_gpu_sampling = False

        train_loader = sampling.train_loader
        test_loader = sampling.test_loader
        train_loader_eval = self._ensure_eval_loader(
            dataset,
            train_indices,
            train_loader,
            main_cfg.batch_size,
        )
        test_loader_eval = self._ensure_eval_loader(
            dataset,
            test_indices,
            test_loader,
            main_cfg.batch_size,
        )

        gpu_sampling = sampling.gpu
        all_onehot = gpu_sampling.all_onehot if gpu_sampling else None
        all_bidx = gpu_sampling.all_bidx if gpu_sampling else None
        train_idx_tensor = gpu_sampling.train_indices if gpu_sampling else None
        test_idx_tensor = gpu_sampling.test_indices if gpu_sampling else None
        if gpu_sampling and subset_recycling:
            gpu_sampling.drop_subset_caches()

        return DatasetArtifacts(
            dataset=dataset,
            train_indices=train_indices,
            test_indices=test_indices,
            train_sequences=set(train_seqs),
            test_sequences=set(test_seqs),
            sampling_resources=sampling,
            use_gpu_sampling=use_gpu_sampling,
            train_loader=train_loader,
            test_loader=test_loader,
            train_eval_loader=train_loader_eval,
            test_eval_loader=test_loader_eval,
            train_weights=sampling.train_weights,
            test_weights=sampling.test_weights,
            gpu_sampling=gpu_sampling,
            all_onehot=all_onehot,
            all_bidx=all_bidx,
            train_idx_tensor=train_idx_tensor,
            test_idx_tensor=test_idx_tensor,
            subset_recycling=subset_recycling,
            D=D,
            Q=Q,
            num_betas=num_betas,
            round_list=round_list,
        )

    @staticmethod
    def _ensure_eval_loader(
        dataset: RnaSeqBetaDataset,
        indices: Sequence[int],
        loader: Optional[DataLoader],
        batch_size: int,
    ) -> DataLoader:
        if loader is not None:
            return loader
        return create_weighted_subset_loader(
            dataset,
            indices=indices,
            batch_size=batch_size,
            sample_multiplier=5,
            num_workers=0,
            pin_memory=False,
        )
