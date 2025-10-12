"""Tensor preparation helpers for evaluation workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import torch

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data.struct_features import StructuralFeatureStore


@dataclass(slots=True)
class EvaluationTensorBundle:
    """Container for evaluation-ready tensors derived from dataset indices."""

    onehot: torch.Tensor
    beta_indices: torch.Tensor
    augmented: Optional[torch.Tensor] = None


def prepare_count_tensors(
    *,
    dataset: RnaSeqBetaDataset,
    indices: Sequence[int],
    device: torch.device,
    round_count: int,
    struct_store: Optional[StructuralFeatureStore] = None,
    include_base_one_hot: bool = True,
) -> EvaluationTensorBundle:
    """Materialise one-hot sequences and beta indices on the target device."""

    vis_tensors: List[torch.Tensor] = []
    beta_list: List[int] = []
    augmented_tensors: List[torch.Tensor] = []

    for idx in indices:
        onehot_vis, beta_idx, _, seq_id = dataset.get_full_record(int(idx))
        vis_tensors.append(onehot_vis.unsqueeze(0))
        beta_list.append(int(beta_idx))
        if struct_store is not None:
            base_tensor = onehot_vis.reshape(-1)
            if not include_base_one_hot:
                base_tensor = torch.empty(0, dtype=onehot_vis.dtype, device=onehot_vis.device)
            augmented = struct_store.concat_visible(int(seq_id), base_tensor)
            augmented_tensors.append(augmented.unsqueeze(0))

    if not vis_tensors:
        raise ValueError("prepare_count_tensors requires at least one index")

    v_batch = torch.cat(vis_tensors, dim=0).to(device)
    b_batch = torch.tensor(beta_list, dtype=torch.long, device=device)

    if round_count <= 0:
        raise ValueError("round_count must be positive")
    if torch.any(b_batch >= round_count):
        raise ValueError("beta index exceeds provided round count")
    augmented_batch = None
    if augmented_tensors:
        augmented_batch = torch.cat(augmented_tensors, dim=0).to(device)

    return EvaluationTensorBundle(onehot=v_batch, beta_indices=b_batch, augmented=augmented_batch)


__all__ = [
    "EvaluationTensorBundle",
    "prepare_count_tensors",
]
