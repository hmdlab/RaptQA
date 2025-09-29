"""Sampler services for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch.utils.data import DataLoader

from selex_rbm.config import TrainingConfig
from selex_rbm.training.heuristics import policy_from_config
from selex_rbm.training.sampling import (
    GpuSamplingTensors,
    SamplingResources,
    create_weighted_subset_loader,
    prepare_sampling_resources,
)
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts
from selex_rbm.utils import log_cuda_memory


@dataclass
class SamplerResult:
    """Placeholder result for sampler invocations."""

    v_pos: Optional[object] = None
    v_neg: Optional[object] = None
    metadata: Optional[dict] = None


@dataclass
class SamplerArtifacts:
    """Sampling artefacts exposed to downstream services."""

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


class SamplerService:
    """Drive contrastive divergence / Gibbs steps for the modular trainer."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self._artifacts: Optional[SamplerArtifacts] = None
        self._policy = policy_from_config(config.runtime.sampler_memory)

    def prepare(
        self,
        context: TrainingServicesContext,
        dataset_artifacts: DatasetArtifacts,
    ) -> SamplerArtifacts:
        cfg = self.config
        main_cfg = cfg.main
        device = context.device

        subset_recycling = main_cfg.recycle_gpu_sampling_caches
        buffer_shard_recycling = main_cfg.recycle_buffer_shards
        use_gpu_sampling = main_cfg.use_gpu_sampling

        sampling = prepare_sampling_resources(
            dataset_artifacts.dataset,
            train_indices=dataset_artifacts.train_indices,
            test_indices=dataset_artifacts.test_indices,
            batch_size=main_cfg.batch_size,
            use_gpu_sampling=use_gpu_sampling,
            device=device,
            recycle_subsets=subset_recycling,
            recycle_buffer_shards=buffer_shard_recycling,
            policy=self._policy,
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
            dataset_artifacts,
            train_loader,
            dataset_artifacts.train_indices,
            main_cfg.batch_size,
        )
        test_loader_eval = self._ensure_eval_loader(
            dataset_artifacts,
            test_loader,
            dataset_artifacts.test_indices,
            main_cfg.batch_size,
        )

        gpu_sampling = sampling.gpu
        all_onehot = gpu_sampling.all_onehot if gpu_sampling else None
        all_bidx = gpu_sampling.all_bidx if gpu_sampling else None
        train_idx_tensor = gpu_sampling.train_indices if gpu_sampling else None
        test_idx_tensor = gpu_sampling.test_indices if gpu_sampling else None
        if gpu_sampling and subset_recycling:
            gpu_sampling.drop_subset_caches()

        artifacts = SamplerArtifacts(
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
        )
        self._artifacts = artifacts
        return artifacts

    def step(self, context: TrainingServicesContext, batch: object) -> SamplerResult:
        """Perform one sampler step.

        This placeholder implementation records sampling metadata. The actual
        Gibbs / CD updates will be wired in during Objective A Phase 1. Until
        then, the feature flag remains disabled by default, but callers that
        exercise the service path receive structured telemetry instead of a
        runtime error.
        """

        if self._artifacts is None:
            raise RuntimeError("SamplerService.prepare must be called before step().")

        metadata = {
            "use_gpu_sampling": self._artifacts.use_gpu_sampling,
            "subset_recycling": self._artifacts.subset_recycling,
            "fallback_reason": self._artifacts.sampling_resources.fallback_reason,
        }
        context.metadata.setdefault("sampler", {})
        context.metadata["sampler"].update(metadata)
        return SamplerResult(v_pos=batch, v_neg=None, metadata=metadata)

    def _ensure_eval_loader(
        self,
        dataset_artifacts: DatasetArtifacts,
        loader: Optional[DataLoader],
        indices: Sequence[int],
        batch_size: int,
    ) -> DataLoader:
        if loader is not None:
            return loader
        return create_weighted_subset_loader(
            dataset_artifacts.dataset,
            indices=indices,
            batch_size=batch_size,
            sample_multiplier=5,
            num_workers=0,
            pin_memory=False,
        )
