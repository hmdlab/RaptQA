"""Sampling helpers used by the SELEX RBM training pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from selex_rbm.data import RnaSeqBetaDataset, SeqSubset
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
    train_onehot: torch.Tensor
    train_bidx: torch.Tensor
    test_onehot: torch.Tensor
    test_bidx: torch.Tensor


@dataclass
class SamplingResources:
    """Container bundling CPU/GPU sampling artefacts."""

    train_subset: SeqSubset
    test_subset: SeqSubset
    train_weights: torch.Tensor
    test_weights: torch.Tensor
    train_loader: Optional[DataLoader[Any]]
    test_loader: Optional[DataLoader[Any]]
    gpu: Optional[GpuSamplingTensors]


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

    subset: Subset[RnaSeqBetaDataset] = Subset(dataset, list(indices))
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
) -> SamplingResources:
    """Build reusable sampling artefacts for the training pipeline."""

    train_subset = SeqSubset(dataset, list(train_indices))
    test_subset = SeqSubset(dataset, list(test_indices))

    log_cuda_memory("sampling:start", device)

    train_weights_list = [dataset.get_full_record(i)[2] for i in train_indices]
    test_weights_list = [dataset.get_full_record(i)[2] for i in test_indices]

    train_weights = torch.tensor(train_weights_list, dtype=torch.float32, device=device)
    test_weights = torch.tensor(test_weights_list, dtype=torch.float32, device=device)

    if memory_debug_enabled():
        extra = (
            f"train_weights={format_bytes(tensor_nbytes(train_weights))} (len={train_weights.numel()}), "
            f"test_weights={format_bytes(tensor_nbytes(test_weights))} (len={test_weights.numel()})"
        )
        log_cuda_memory("sampling:weights", device, extra=extra)

    if not use_gpu_sampling:
        sample_count_train = (len(train_indices) // batch_size + 1) * batch_size
        sample_count_test = (len(test_indices) // batch_size + 1) * batch_size
        train_loader = _create_weighted_loader(
            train_subset,
            train_weights_list,
            batch_size,
            sample_count=sample_count_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )
        test_loader = _create_weighted_loader(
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
    else:
        train_loader = None
        test_loader = None

        log_cuda_memory("sampling:before_gpu_cache", device)
        all_onehot, all_bidx, _ = dataset.to_gpu_tensors(device)
        if memory_debug_enabled():
            extra = (
                f"all_onehot={format_bytes(tensor_nbytes(all_onehot))} shape={tuple(all_onehot.shape)}, "
                f"all_bidx={format_bytes(tensor_nbytes(all_bidx))}"
            )
            log_cuda_memory("sampling:post_gpu_cache", device, extra=extra)

        train_idx_tensor = torch.tensor(train_indices, dtype=torch.long, device=device)
        test_idx_tensor = torch.tensor(test_indices, dtype=torch.long, device=device)
        if memory_debug_enabled():
            extra = (
                f"train_idx_tensor={format_bytes(tensor_nbytes(train_idx_tensor))} (len={train_idx_tensor.numel()}), "
                f"test_idx_tensor={format_bytes(tensor_nbytes(test_idx_tensor))} (len={test_idx_tensor.numel()})"
            )
            log_cuda_memory("sampling:indices", device, extra=extra)
        gpu_tensors = GpuSamplingTensors(
            all_onehot=all_onehot,
            all_bidx=all_bidx,
            train_indices=train_idx_tensor,
            test_indices=test_idx_tensor,
            train_onehot=all_onehot[train_idx_tensor],
            train_bidx=all_bidx[train_idx_tensor],
            test_onehot=all_onehot[test_idx_tensor],
            test_bidx=all_bidx[test_idx_tensor],
        )
        if memory_debug_enabled():
            extra = (
                f"train_onehot={format_bytes(tensor_nbytes(gpu_tensors.train_onehot))} "
                f"shape={tuple(gpu_tensors.train_onehot.shape)}, "
                f"train_bidx={format_bytes(tensor_nbytes(gpu_tensors.train_bidx))}; "
                f"test_onehot={format_bytes(tensor_nbytes(gpu_tensors.test_onehot))}, "
                f"test_bidx={format_bytes(tensor_nbytes(gpu_tensors.test_bidx))}"
            )
            log_cuda_memory("sampling:gpu_slices", device, extra=extra)

    return SamplingResources(
        train_subset=train_subset,
        test_subset=test_subset,
        train_weights=train_weights,
        test_weights=test_weights,
        train_loader=train_loader,
        test_loader=test_loader,
        gpu=gpu_tensors,
    )


__all__ = [
    "GpuSamplingTensors",
    "SamplingResources",
    "create_weighted_subset_loader",
    "prepare_sampling_resources",
]
