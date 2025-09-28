"""Tensor preparation helpers for evaluation workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch

from selex_rbm.data import RnaSeqBetaDataset


@dataclass(slots=True)
class EvaluationTensorBundle:
    """Container for evaluation-ready tensors derived from dataset indices."""

    onehot: torch.Tensor
    beta_indices: torch.Tensor


def prepare_count_tensors(
    *,
    dataset: RnaSeqBetaDataset,
    indices: Sequence[int],
    device: torch.device,
    round_count: int,
) -> EvaluationTensorBundle:
    """Materialise one-hot sequences and beta indices on the target device."""

    vis_tensors: List[torch.Tensor] = []
    beta_list: List[int] = []

    for idx in indices:
        onehot_vis, beta_idx, _, _ = dataset.get_full_record(int(idx))
        vis_tensors.append(onehot_vis.unsqueeze(0))
        beta_list.append(int(beta_idx))

    if not vis_tensors:
        raise ValueError("prepare_count_tensors requires at least one index")

    v_batch = torch.cat(vis_tensors, dim=0).to(device)
    b_batch = torch.tensor(beta_list, dtype=torch.long, device=device)

    if round_count <= 0:
        raise ValueError("round_count must be positive")
    if torch.any(b_batch >= round_count):
        raise ValueError("beta index exceeds provided round count")

    return EvaluationTensorBundle(onehot=v_batch, beta_indices=b_batch)


__all__ = [
    "EvaluationTensorBundle",
    "prepare_count_tensors",
]
