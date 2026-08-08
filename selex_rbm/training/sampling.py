"""Sampling helpers used by the SELEX RBM training pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from selex_rbm.data import DatasetItem, RnaSeqBetaDataset, SeqSubset
from selex_rbm.training.heuristics import (
    MemoryDecision,
    SamplerMemoryPolicy,
    estimate_sampling_bytes,
    should_fallback_to_cpu,
)
from selex_rbm.utils import (
    format_bytes,
    log_cuda_memory,
    memory_debug_enabled,
    tensor_nbytes,
)


@dataclass
class GpuSamplingTensors:
    """GPU-side tensors cached for sampling-heavy computations."""

    all_onehot: torch.Tensor
    all_bidx: torch.Tensor
    train_indices: torch.Tensor
    test_indices: torch.Tensor
    train_onehot: Optional[torch.Tensor]
    train_bidx: Optional[torch.Tensor]
    test_onehot: Optional[torch.Tensor]
    test_bidx: Optional[torch.Tensor]
    recycle_subsets: bool = False
    shard_manager: Optional["BufferShardManager"] = None

    def materialise_train(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.train_onehot is None or self.train_bidx is None:
            if self.shard_manager is not None:
                self.train_onehot = self.shard_manager.materialise_subset(
                    "train_onehot", self.all_onehot, self.train_indices
                )
                self.train_bidx = self.shard_manager.materialise_subset(
                    "train_bidx", self.all_bidx, self.train_indices
                )
            else:
                self.train_onehot = torch.index_select(self.all_onehot, 0, self.train_indices)
                self.train_bidx = torch.index_select(self.all_bidx, 0, self.train_indices)
        return self.train_onehot, self.train_bidx

    def materialise_test(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.test_onehot is None or self.test_bidx is None:
            if self.shard_manager is not None:
                self.test_onehot = self.shard_manager.materialise_subset(
                    "test_onehot", self.all_onehot, self.test_indices
                )
                self.test_bidx = self.shard_manager.materialise_subset(
                    "test_bidx", self.all_bidx, self.test_indices
                )
            else:
                self.test_onehot = torch.index_select(self.all_onehot, 0, self.test_indices)
                self.test_bidx = torch.index_select(self.all_bidx, 0, self.test_indices)
        return self.test_onehot, self.test_bidx

    def drop_subset_caches(self) -> None:
        if not self.recycle_subsets:
            return
        self.train_onehot = None
        self.train_bidx = None
        self.test_onehot = None
        self.test_bidx = None
        if torch.cuda.is_available() and self.shard_manager is None:
            torch.cuda.empty_cache()


@dataclass
class SamplingResources:
    """Container bundling CPU/GPU sampling artefacts."""

    train_subset: SeqSubset
    test_subset: SeqSubset
    train_weights: torch.Tensor
    test_weights: torch.Tensor
    train_loader: Optional[DataLoader[Any]] = None
    test_loader: Optional[DataLoader[Any]] = None
    gpu: Optional[GpuSamplingTensors] = None
    fallback_reason: Optional[str] = None


class BufferShardManager:
    """Simple tensor pool keyed by tag to recycle persistent GPU buffers."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._buffers: Dict[str, torch.Tensor] = {}

    def _ensure(self, tag: str, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        tensor = self._buffers.get(tag)
        if (
            tensor is None
            or tuple(tensor.shape) != tuple(shape)
            or tensor.dtype != dtype
            or tensor.device != self.device
        ):
            tensor = torch.empty(shape, device=self.device, dtype=dtype)
            self._buffers[tag] = tensor
        return tensor

    def materialise_subset(
        self, tag: str, source: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        shape: Tuple[int, ...]
        if source.dim() == 1:
            shape = (indices.size(0),)
        else:
            shape = (indices.size(0), *source.shape[1:])
        shard = self._ensure(tag, shape, source.dtype)
        if indices.numel() == 0:
            shard.zero_()
            return shard
        torch.index_select(source, 0, indices, out=shard)
        return shard

    def clear(self) -> None:
        self._buffers.clear()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _create_weighted_loader(
    dataset: Dataset[Any],
    weights: Sequence[float],
    batch_size: int,
    *,
    sample_count: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
) -> DataLoader[Any]:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    weight_list = [float(w) for w in weights]
    sampler = WeightedRandomSampler(
        weights=weight_list,
        num_samples=sample_count,
        replacement=True,
    )
    if num_workers > 0:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_memory,
    )


def create_weighted_subset_loader(
    dataset: RnaSeqBetaDataset,
    indices: Sequence[int],
    batch_size: int,
    *,
    sample_multiplier: int = 5,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
) -> DataLoader[Any]:
    """Create a DataLoader that samples a subset proportionally to read counts."""

    subset: Subset[DatasetItem] = Subset(dataset, list(indices))
    weights = [dataset.get_full_record(i)[2] for i in indices]
    sample_count = len(weights) * sample_multiplier or batch_size
    return _create_weighted_loader(
        subset,
        weights,
        batch_size,
        sample_count=sample_count,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )


def prepare_sampling_resources(
    dataset: "RnaSeqBetaDataset",
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    batch_size: int,
    *,
    use_gpu_sampling: bool,
    device: torch.device,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
    recycle_subsets: bool = False,
    recycle_buffer_shards: bool = False,
    policy: SamplerMemoryPolicy | None = None,
) -> SamplingResources:
    """Build reusable sampling artefacts for the training pipeline."""

    train_subset = SeqSubset(dataset, list(train_indices))
    test_subset = SeqSubset(dataset, list(test_indices))

    log_cuda_memory("sampling:start", device)

    train_weights_list = [dataset.get_full_record(i)[2] for i in train_indices]
    test_weights_list = [dataset.get_full_record(i)[2] for i in test_indices]

    train_weights_cpu = torch.tensor(train_weights_list, dtype=torch.float32)
    test_weights_cpu = torch.tensor(test_weights_list, dtype=torch.float32)

    fallback_reason: Optional[str] = None
    train_loader_opt: Optional[DataLoader[Any]] = None
    test_loader_opt: Optional[DataLoader[Any]] = None

    if not use_gpu_sampling:
        sample_count_train = (len(train_indices) // batch_size + 1) * batch_size
        sample_count_test = (len(test_indices) // batch_size + 1) * batch_size
        train_loader_opt = _create_weighted_loader(
            train_subset,
            train_weights_list,
            batch_size,
            sample_count=sample_count_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )
        test_loader_opt = _create_weighted_loader(
            test_subset,
            test_weights_list,
            batch_size,
            sample_count=sample_count_test,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )
        gpu_tensors = None
        train_weights = train_weights_cpu
        test_weights = test_weights_cpu
    else:
        (
            gpu_tensors,
            train_weights,
            test_weights,
            train_loader_opt,
            test_loader_opt,
            fallback_reason,
        ) = _prepare_gpu_sampling_resources(
            dataset=dataset,
            train_weights_cpu=train_weights_cpu,
            test_weights_cpu=test_weights_cpu,
            train_indices=train_indices,
            test_indices=test_indices,
            batch_size=batch_size,
            device=device,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            recycle_subsets=recycle_subsets,
            recycle_buffer_shards=recycle_buffer_shards,
            train_weights_list=train_weights_list,
            test_weights_list=test_weights_list,
            policy=policy,
        )
        if gpu_tensors is None:
            # GPU setup failed; fall back to CPU loaders.
            if fallback_reason is not None:
                print(f"[WARN] {fallback_reason}")
            else:
                print("[WARN] Falling back to CPU sampling after GPU initialisation failure.")
            sample_count_train = (len(train_indices) // batch_size + 1) * batch_size
            sample_count_test = (len(test_indices) // batch_size + 1) * batch_size
            train_loader_opt = _create_weighted_loader(
                train_subset,
                train_weights_list,
                batch_size,
                sample_count=sample_count_train,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            )
            test_loader_opt = _create_weighted_loader(
                test_subset,
                test_weights_list,
                batch_size,
                sample_count=sample_count_test,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            )
            train_weights = train_weights_cpu
            test_weights = test_weights_cpu

    return SamplingResources(
        train_subset=train_subset,
        test_subset=test_subset,
        train_weights=train_weights,
        test_weights=test_weights,
        train_loader=train_loader_opt,
        test_loader=test_loader_opt,
        gpu=gpu_tensors,
        fallback_reason=fallback_reason if use_gpu_sampling else None,
    )


def _prepare_gpu_sampling_resources(
    *,
    dataset: RnaSeqBetaDataset,
    train_weights_cpu: torch.Tensor,
    test_weights_cpu: torch.Tensor,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    batch_size: int,
    device: torch.device,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int,
    recycle_subsets: bool,
    recycle_buffer_shards: bool,
    train_weights_list: Sequence[float],
    test_weights_list: Sequence[float],
    policy: SamplerMemoryPolicy | None,
) -> Tuple[
    Optional[GpuSamplingTensors],
    torch.Tensor,
    torch.Tensor,
    Optional[DataLoader[Any]],
    Optional[DataLoader[Any]],
    Optional[str],
]:
    """Attempt to build GPU-backed sampling artefacts. Returns (gpu_tensors, train_w, test_w, train_loader, test_loader, fallback_reason)."""

    fallback_reason: Optional[str] = None
    gpu_tensors: Optional[GpuSamplingTensors] = None

    try:
        train_weights = train_weights_cpu.to(device)
        test_weights = test_weights_cpu.to(device)
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            fallback_reason = (
                "CUDA OOM while transferring sampling weights; reverting to CPU loaders."
            )
            return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
        if _is_cuda_unavailable(exc):
            fallback_reason = (
                "CUDA unavailable while transferring sampling weights; "
                "reverting to CPU loaders (policy fallback)."
            )
            return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
        raise

    if memory_debug_enabled():
        extra = (
            f"train_weights={format_bytes(tensor_nbytes(train_weights))} (len={train_weights.numel()}), "
            f"test_weights={format_bytes(tensor_nbytes(test_weights))} (len={test_weights.numel()})"
        )
        log_cuda_memory("sampling:weights_gpu", device, extra=extra)

    train_loader: Optional[DataLoader[Any]] = None
    test_loader: Optional[DataLoader[Any]] = None

    try:
        log_cuda_memory("sampling:before_gpu_cache", device)
        all_onehot, all_bidx, _ = dataset.to_gpu_tensors(device)
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            fallback_reason = "CUDA OOM while caching dataset tensors; reverting to CPU sampling."
            dataset.clear_gpu_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
        if _is_cuda_unavailable(exc):
            fallback_reason = (
                "CUDA unavailable while caching dataset tensors; "
                "reverting to CPU sampling (policy fallback)."
            )
            dataset.clear_gpu_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
        raise

    if memory_debug_enabled():
        extra = (
            f"all_onehot={format_bytes(tensor_nbytes(all_onehot))} shape={tuple(all_onehot.shape)}, "
            f"all_bidx={format_bytes(tensor_nbytes(all_bidx))}"
        )
        log_cuda_memory("sampling:post_gpu_cache", device, extra=extra)

    decision = _should_fallback_due_to_memory(
        device,
        all_onehot,
        all_bidx,
        train_indices,
        test_indices,
        policy=policy,
    )
    if decision.should_fallback:
        fallback_reason = f"{decision.reason}; {decision.as_log_message()}"
        dataset.clear_gpu_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason

    try:
        train_idx_tensor = torch.tensor(train_indices, dtype=torch.long, device=device)
        test_idx_tensor = torch.tensor(test_indices, dtype=torch.long, device=device)
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            fallback_reason = "CUDA OOM while materialising sampling indices; using CPU loaders."
            dataset.clear_gpu_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
        if _is_cuda_unavailable(exc):
            fallback_reason = (
                "CUDA unavailable while materialising sampling indices; "
                "using CPU loaders (policy fallback)."
            )
            dataset.clear_gpu_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
        raise

    if memory_debug_enabled():
        extra = (
            f"train_idx_tensor={format_bytes(tensor_nbytes(train_idx_tensor))} (len={train_idx_tensor.numel()}), "
            f"test_idx_tensor={format_bytes(tensor_nbytes(test_idx_tensor))} (len={test_idx_tensor.numel()})"
        )
        log_cuda_memory("sampling:indices", device, extra=extra)

    shard_manager: Optional[BufferShardManager] = None
    if recycle_buffer_shards:
        shard_manager = BufferShardManager(device)
        print("[INFO] Enabled persistent buffer shard recycling for GPU sampling caches.")

    train_onehot_tensor: Optional[torch.Tensor]
    train_bidx_tensor: Optional[torch.Tensor]
    test_onehot_tensor: Optional[torch.Tensor]
    test_bidx_tensor: Optional[torch.Tensor]

    if recycle_subsets:
        train_onehot_tensor = None
        train_bidx_tensor = None
        test_onehot_tensor = None
        test_bidx_tensor = None
    else:
        try:
            if shard_manager is not None:
                train_onehot_tensor = shard_manager.materialise_subset(
                    "train_onehot", all_onehot, train_idx_tensor
                )
                train_bidx_tensor = shard_manager.materialise_subset(
                    "train_bidx", all_bidx, train_idx_tensor
                )
                test_onehot_tensor = shard_manager.materialise_subset(
                    "test_onehot", all_onehot, test_idx_tensor
                )
                test_bidx_tensor = shard_manager.materialise_subset(
                    "test_bidx", all_bidx, test_idx_tensor
                )
            else:
                train_onehot_tensor = torch.index_select(all_onehot, 0, train_idx_tensor)
                train_bidx_tensor = torch.index_select(all_bidx, 0, train_idx_tensor)
                test_onehot_tensor = torch.index_select(all_onehot, 0, test_idx_tensor)
                test_bidx_tensor = torch.index_select(all_bidx, 0, test_idx_tensor)
        except RuntimeError as exc:
            if _is_cuda_oom(exc):
                fallback_reason = (
                    "CUDA OOM while allocating sampling subset tensors; switching to CPU loaders."
                )
                dataset.clear_gpu_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
            if _is_cuda_unavailable(exc):
                fallback_reason = (
                    "CUDA unavailable while allocating sampling subset tensors; "
                    "switching to CPU loaders (policy fallback)."
                )
                dataset.clear_gpu_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return None, train_weights_cpu, test_weights_cpu, None, None, fallback_reason
            raise

    gpu_tensors = GpuSamplingTensors(
        all_onehot=all_onehot,
        all_bidx=all_bidx,
        train_indices=train_idx_tensor,
        test_indices=test_idx_tensor,
        train_onehot=train_onehot_tensor,
        train_bidx=train_bidx_tensor,
        test_onehot=test_onehot_tensor,
        test_bidx=test_bidx_tensor,
        recycle_subsets=recycle_subsets,
        shard_manager=shard_manager,
    )

    if memory_debug_enabled():
        extra = (
            f"train_indices={train_idx_tensor.numel()}, test_indices={test_idx_tensor.numel()}, "
            f"subset_cached={'no' if recycle_subsets else 'yes'}"
        )
        log_cuda_memory("sampling:gpu_slices", device, extra=extra)

    return (
        gpu_tensors,
        train_weights,
        test_weights,
        train_loader,
        test_loader,
        fallback_reason,
    )


def _should_fallback_due_to_memory(
    device: torch.device,
    all_onehot: torch.Tensor,
    all_bidx: torch.Tensor,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    *,
    policy: SamplerMemoryPolicy | None,
) -> MemoryDecision:
    feature_dim = all_onehot.shape[1] if all_onehot.dim() > 1 else 1
    required = estimate_sampling_bytes(
        train_size=len(train_indices),
        test_size=len(test_indices),
        feature_dim=feature_dim,
        onehot_element_size=all_onehot.element_size(),
        index_element_size=all_bidx.element_size(),
    )
    decision = should_fallback_to_cpu(
        device=device,
        required_bytes=required,
        policy=policy,
    )
    return decision


def _is_cuda_oom(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg and "cuda" in msg


def _is_cuda_unavailable(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    indicators = [
        "nvidia driver",
        "found no nvidia driver",
        "driver",
        "not available",
        "no cuda",
        "not compiled",
        "initialization error",
        "unknown error",
        "cudart",
    ]
    return any(token in msg for token in indicators)


__all__ = [
    "BufferShardManager",
    "GpuSamplingTensors",
    "SamplingResources",
    "create_weighted_subset_loader",
    "prepare_sampling_resources",
]
