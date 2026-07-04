"""Per-base structural feature assembly."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext


class PerBaseFeatureBuilder:
    """Combine per-base structural tensors into FeatureRecords."""

    def __init__(
        self,
        *,
        sequence_length: int,
        capr_states: Mapping[int, torch.Tensor] | None = None,
        rnafold_tokens: Mapping[int, torch.Tensor] | None = None,
        default_mask_value: float = 0.0,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self._capr_states = {int(k): v for k, v in (capr_states or {}).items()}
        self._rnafold_tokens = {int(k): v for k, v in (rnafold_tokens or {}).items()}
        self._default_mask_value = float(default_mask_value)
        self._capr_dim = self._infer_dim(self._capr_states)
        self._rnafold_dim = self._infer_dim(self._rnafold_tokens)

    @staticmethod
    def _infer_dim(mapping: Mapping[int, torch.Tensor]) -> int:
        for tensor in mapping.values():
            return int(tensor.shape[1])
        return 0

    def _ensure_tensor(self, tensor: torch.Tensor | None, dim: int) -> torch.Tensor:
        if tensor is None:
            return torch.zeros((self.sequence_length, dim), dtype=torch.float32)
        if tensor.shape[0] != self.sequence_length:
            raise ValueError("per-base tensor length mismatch")
        if tensor.shape[1] != dim:
            raise ValueError("per-base tensor state dimension mismatch")
        return tensor.to(dtype=torch.float32)

    def build(
        self,
        seq_ids: Sequence[int],
        *,
        context: StructFeatureBuildContext | None = None,
    ) -> Dict[int, FeatureRecord]:
        results: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            seq_id_int = int(seq_id)
            capr_tensor = self._ensure_tensor(self._capr_states.get(seq_id_int), self._capr_dim)
            rnafold_tensor = self._ensure_tensor(
                self._rnafold_tokens.get(seq_id_int), self._rnafold_dim
            )

            parts = []
            if self._capr_dim:
                parts.append(capr_tensor)
            if self._rnafold_dim:
                parts.append(rnafold_tensor)
            if not parts:
                continue
            per_base = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
            mask = torch.full(
                (self.sequence_length,), self._default_mask_value, dtype=torch.float32
            )
            results[seq_id_int] = FeatureRecord(per_base=per_base, per_base_mask=mask)
        return results


__all__ = ["PerBaseFeatureBuilder"]
