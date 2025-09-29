"""Dataset service for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils
from selex_rbm.data.shared import CountsTensorBundle, SplitLoadResult
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
    VRAMDecision,
    VRAMGuardConfig,
    VRAMResourceGuard,
)
from selex_rbm.utils import format_bytes, log_cuda_memory, memory_debug_enabled, tensor_nbytes

DEFAULT_GUARD_CONFIG = VRAMGuardConfig(
    threshold_mib=4096,
    soft_margin_mib=2048,
    retry=2,
    fallback="cpu",
)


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
    counts_bundle: Optional[CountsTensorBundle] = None
    counts_decision: Optional[VRAMDecision] = None
    round_weight_train: List[float] = field(default_factory=list)
    round_weight_test: List[float] = field(default_factory=list)
    train_counts_map: Optional[torch.Tensor] = None
    test_counts_map: Optional[torch.Tensor] = None


class DatasetService:
    """Prepare dataset resources for the service-based trainer path."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def build(self, context: TrainingServicesContext) -> DatasetArtifacts:
        cfg = self.config
        data_cfg = cfg.data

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

        round_weight_train = [0.0] * num_betas
        round_weight_test = [0.0] * num_betas
        for idx in train_indices:
            _, beta_idx, rc, _ = dataset.get_full_record(idx)
            round_weight_train[beta_idx] += rc
        for idx in test_indices:
            _, beta_idx, rc, _ = dataset.get_full_record(idx)
            round_weight_test[beta_idx] += rc

        runtime_guard_cfg = cfg.runtime.vram_guard
        guard_cfg = DEFAULT_GUARD_CONFIG
        if runtime_guard_cfg:
            guard_cfg = VRAMGuardConfig(
                threshold_mib=int(runtime_guard_cfg.threshold_mib),
                soft_margin_mib=int(runtime_guard_cfg.soft_margin_mib),
                retry=int(runtime_guard_cfg.retry),
                fallback=str(runtime_guard_cfg.fallback),
                chunk_candidates=tuple(runtime_guard_cfg.chunk_candidates)
                if runtime_guard_cfg.chunk_candidates
                else None,
            )

        device = context.device
        vram_guard = VRAMResourceGuard(guard_cfg, device)
        counts_builder = ChunkedCountsBuilder(dataset, round_list, device)

        total_sequences = len(dataset)
        bytes_per_value = 4  # float32 tensor entries
        counts_bytes = len(round_list) * dataset.num_seqs * bytes_per_value
        index_bytes = max(total_sequences, 1) * bytes_per_value
        margin_bytes = max(int((counts_bytes + index_bytes) * 0.1), 64 * 1024 * 1024)
        requested_mib = max(
            128,
            int((counts_bytes + index_bytes + margin_bytes) / (1024 * 1024) + 0.999),
        )
        chunk_candidates = (
            list(guard_cfg.chunk_candidates)
            if guard_cfg.chunk_candidates
            else [max(1, total_sequences // 4 or 1)]
        )

        decision = vram_guard.evaluate(
            requested_mib=requested_mib,
            chunk_candidates=chunk_candidates,
            metadata={"stage": "dataset_counts_global"},
        )
        counts_bundle = counts_builder.build(list(range(total_sequences)), decision)

        data_counts_map_all = counts_bundle.counts
        if memory_debug_enabled():
            extra = f"data_counts_map_all={format_bytes(tensor_nbytes(data_counts_map_all))}"
            log_cuda_memory("services:counts_map_all", device, extra=extra)

        M_all = dataset.num_seqs
        train_counts_map = torch.zeros((num_betas, M_all), device=device, dtype=torch.float32)
        test_counts_map = torch.zeros((num_betas, M_all), device=device, dtype=torch.float32)
        for i in train_indices:
            _, beta_idx, rc, seq_id = dataset.get_full_record(i)
            train_counts_map[beta_idx, seq_id] += rc
        for i in test_indices:
            _, beta_idx, rc, seq_id = dataset.get_full_record(i)
            test_counts_map[beta_idx, seq_id] += rc
        if memory_debug_enabled():
            extra = (
                f"train_counts={format_bytes(tensor_nbytes(train_counts_map))}, "
                f"test_counts={format_bytes(tensor_nbytes(test_counts_map))}"
            )
            log_cuda_memory("services:counts_map_train_test", device, extra=extra)

        context.metadata.setdefault("dataset", {})
        context.metadata["dataset"].update(
            {
                "round_weights": {
                    "train": round_weight_train,
                    "test": round_weight_test,
                },
                "counts_vram_decision": decision.to_dict(),
            }
        )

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
            counts_bundle=counts_bundle,
            counts_decision=decision,
            round_weight_train=round_weight_train,
            round_weight_test=round_weight_test,
            train_counts_map=train_counts_map,
            test_counts_map=test_counts_map,
        )
