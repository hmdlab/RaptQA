"""Dataset wrappers for structural feature augmentation."""

from __future__ import annotations

from typing import Any, Tuple

import torch
from torch.utils.data import Dataset

from selex_rbm.data.struct_features import StructuralFeatureStore


class FeatureAwareDataset(Dataset):
    """Wrap a base dataset and concatenate structural features when available."""

    def __init__(self, base_dataset: Dataset, struct_features: StructuralFeatureStore) -> None:
        self._base = base_dataset
        self._struct = struct_features

    def __len__(self) -> int:  # pragma: no cover - simple delegation
        return len(self._base)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Any, Any, Any]:
        base_visible, bidx, rc, seq_id = self._base[idx]  # type: ignore[index]
        base_dim = getattr(self._struct, "base_dim", base_visible.numel())
        if base_dim > 0:
            base_vector = base_visible.reshape(-1)
            if base_vector.numel() != base_dim:
                raise ValueError(
                    f"Base tensor expected dim {base_dim}, got {base_vector.numel()}"
                )
        else:
            base_vector = torch.empty(0, dtype=base_visible.dtype, device=base_visible.device)
        augmented = self._struct.concat_visible(int(seq_id), base_vector)
        return augmented, bidx, rc, seq_id

    def get_full_record(self, idx: int) -> Tuple[torch.Tensor, Any, Any, Any]:
        """Return augmented visible units alongside metadata.

        Evaluation workflows rely on :meth:`RnaSeqBetaDataset.get_full_record` to
        obtain flattened visible tensors. When structural features are present we
        need to surface the concatenated representation instead of just the base
        four-state one-hot encoding.
        """

        base_visible, bidx, rc, seq_id = self._base.get_full_record(idx)  # type: ignore[attr-defined]
        base_flat = base_visible.reshape(-1)
        base_dim = getattr(self._struct, "base_dim", base_flat.numel())
        if base_dim == 0:
            base_flat = torch.empty(0, dtype=base_visible.dtype, device=base_visible.device)
        elif base_flat.numel() != base_dim:
            raise ValueError(f"Base tensor expected dim {base_dim}, got {base_flat.numel()}")
        augmented = self._struct.concat_visible(int(seq_id), base_flat)
        return augmented, bidx, rc, seq_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


__all__ = ["FeatureAwareDataset"]
