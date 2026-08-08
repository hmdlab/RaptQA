"""Sampler services for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence, cast

import torch
import torch.nn.functional as F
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
class SamplerBatch:
    """Positive-phase batch passed into the sampler service."""

    v_pos: torch.Tensor
    beta_indices: torch.Tensor


@dataclass
class SamplerResult:
    """Outputs returned after performing a sampler step."""

    v_pos: torch.Tensor
    v_neg: torch.Tensor
    beta_indices: torch.Tensor
    neg_beta_indices: torch.Tensor
    metadata: dict[str, int | str | bool]


@dataclass
class SamplerArtifacts:
    """Sampling artefacts exposed to downstream services."""

    sampling_resources: SamplingResources
    use_gpu_sampling: bool
    train_loader: Optional[DataLoader[Any]]
    test_loader: Optional[DataLoader[Any]]
    train_eval_loader: DataLoader[Any]
    test_eval_loader: DataLoader[Any]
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
        self._dataset: Optional[DatasetArtifacts] = None
        self._policy = policy_from_config(config.runtime.sampler_memory)
        self._train_iter: Optional[Iterator[tuple[torch.Tensor, torch.Tensor]]] = None
        self._gpu_sampling: Optional[GpuSamplingTensors] = None
        self._train_weights: Optional[torch.Tensor] = None
        self._train_cum_weights: Optional[torch.Tensor] = None
        self._persistent_buffers: Optional[list[torch.Tensor]] = None
        self._chain_count: int = 0
        self._device: torch.device = torch.device("cpu")
        self._step_index: int = 0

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
        self._dataset = dataset_artifacts
        self._device = device
        self._step_index = 0
        self._chain_count = main_cfg.batch_size
        self._initialise_persistent_buffers(dataset_artifacts)
        self._setup_batch_sources(artifacts)

        context.metadata.setdefault("sampler", {})
        context.metadata["sampler"].update(
            {
                "use_gpu_sampling": use_gpu_sampling,
                "subset_recycling": subset_recycling,
                "fallback_reason": sampling.fallback_reason,
            }
        )

        return artifacts

    def step(
        self,
        context: TrainingServicesContext,
        model: torch.nn.Module,
        batch: Optional[SamplerBatch] = None,
    ) -> SamplerResult:
        if self._artifacts is None:
            raise RuntimeError("SamplerService.prepare must be called before step().")

        device = self._device
        if batch is None:
            batch = self._next_batch(device)
        else:
            v_pos = batch.v_pos.to(device)
            beta = batch.beta_indices.to(device).long()
            v_pos = v_pos.view(v_pos.size(0), -1).contiguous()
            batch = SamplerBatch(v_pos=v_pos, beta_indices=beta)

        v_pos = batch.v_pos
        beta_indices = batch.beta_indices.long()

        if self.config.main.use_pcd:
            v_neg = self._pcd_step(model, v_pos, beta_indices)
        else:
            v_neg = self._cd_step(model, v_pos, beta_indices)

        metadata = {
            "mode": "gpu" if self._artifacts.use_gpu_sampling else "cpu",
            "use_pcd": bool(self.config.main.use_pcd),
            "cd_steps": int(self.config.main.cd_steps),
            "batch_size": int(v_pos.size(0)),
            "step_index": self._step_index,
        }

        context.metadata.setdefault("sampler", {})
        context.metadata["sampler"].update(metadata)
        self._step_index += 1

        return SamplerResult(
            v_pos=v_pos,
            v_neg=v_neg,
            beta_indices=beta_indices,
            neg_beta_indices=beta_indices.clone(),
            metadata=metadata,
        )

    def _setup_batch_sources(self, artifacts: SamplerArtifacts) -> None:
        if artifacts.train_eval_loader is not None:
            self._train_iter = iter(artifacts.train_eval_loader)
        else:
            self._train_iter = None
        self._gpu_sampling = artifacts.gpu_sampling
        if artifacts.train_weights is not None:
            self._train_weights = artifacts.train_weights.to(self._device)
            self._train_cum_weights = self._train_weights.cumsum(dim=0)
        else:
            self._train_weights = None
            self._train_cum_weights = None

    def _initialise_persistent_buffers(self, dataset_artifacts: DatasetArtifacts) -> None:
        if not self.config.main.use_pcd:
            self._persistent_buffers = None
            return
        D = dataset_artifacts.D
        Q = dataset_artifacts.Q
        num_betas = dataset_artifacts.num_betas
        buffers: list[torch.Tensor] = []
        for _ in range(num_betas):
            cats = torch.randint(Q, (self._chain_count, D), device=self._device)
            one_hot = F.one_hot(cats, num_classes=Q).float().view(self._chain_count, D * Q)
            buffers.append(one_hot)
        self._persistent_buffers = buffers

    def _next_batch(self, device: torch.device) -> SamplerBatch:
        artifacts = cast(SamplerArtifacts, self._artifacts)
        if artifacts.use_gpu_sampling:
            return self._next_gpu_batch(device)
        return self._next_cpu_batch(device)

    def _next_cpu_batch(self, device: torch.device) -> SamplerBatch:
        if self._train_iter is None:
            raise RuntimeError("CPU sampler requested but no DataLoader available")
        try:
            v_batch, bidx_batch = next(self._train_iter)
        except StopIteration:
            artifacts = cast(SamplerArtifacts, self._artifacts)
            self._train_iter = iter(artifacts.train_eval_loader)
            v_batch, bidx_batch = next(self._train_iter)
        v_batch = v_batch.to(device)
        if v_batch.dim() == 3:
            v_batch = v_batch.view(v_batch.size(0), -1)
        return SamplerBatch(
            v_pos=v_batch.contiguous(),
            beta_indices=bidx_batch.to(device).long().view(-1),
        )

    def _next_gpu_batch(self, device: torch.device) -> SamplerBatch:
        if self._gpu_sampling is None or self._train_cum_weights is None:
            raise RuntimeError("GPU sampling requested but caches are unavailable")
        batch_size = self.config.main.batch_size
        rand_vals = torch.rand(batch_size, device=device) * self._train_cum_weights[-1]
        idxs = torch.searchsorted(self._train_cum_weights, rand_vals)
        sample_idxs = self._gpu_sampling.train_indices[idxs]
        v_batch = self._gpu_sampling.all_onehot[sample_idxs]
        bidx_batch = self._gpu_sampling.all_bidx[sample_idxs]
        if v_batch.dim() == 3:
            v_batch = v_batch.view(v_batch.size(0), -1)
        return SamplerBatch(
            v_pos=v_batch.contiguous(),
            beta_indices=bidx_batch.view(-1).long(),
        )

    def _pcd_step(
        self,
        model: torch.nn.Module,
        v_pos: torch.Tensor,
        beta_indices: torch.Tensor,
    ) -> torch.Tensor:
        if self._persistent_buffers is None:
            raise RuntimeError("Persistent buffers not initialised")
        neg_samples = torch.empty_like(v_pos)
        unique = cast(Callable[..., torch.Tensor], beta_indices.unique)
        unique_betas = unique(sorted=True)
        cd_steps = int(self.config.main.cd_steps)
        for beta in unique_betas:
            b_int = int(beta.item())
            mask = beta_indices == beta
            idxs = mask.nonzero(as_tuple=True)[0]
            if idxs.numel() == 0:
                continue
            buf = self._persistent_buffers[b_int]
            chain_count = buf.size(0)
            size_sub = min(chain_count, idxs.numel())
            sub_indices = idxs[:size_sub]
            buf_sub = buf[:size_sub]
            beta_tensor = torch.full((size_sub,), b_int, device=v_pos.device, dtype=torch.long)
            for _ in range(cd_steps):
                buf_sub, _ = model(buf_sub, beta_tensor)
            self._persistent_buffers[b_int][:size_sub] = buf_sub
            neg_samples[sub_indices] = buf_sub
        return neg_samples

    def _cd_step(
        self,
        model: torch.nn.Module,
        v_pos: torch.Tensor,
        beta_indices: torch.Tensor,
    ) -> torch.Tensor:
        v_neg = v_pos.clone()
        cd_steps = int(self.config.main.cd_steps)
        for _ in range(cd_steps):
            v_neg, _ = model(v_neg, beta_indices)
        return v_neg

    def _ensure_eval_loader(
        self,
        dataset_artifacts: DatasetArtifacts,
        loader: Optional[DataLoader[Any]],
        indices: Sequence[int],
        batch_size: int,
    ) -> DataLoader[Any]:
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
