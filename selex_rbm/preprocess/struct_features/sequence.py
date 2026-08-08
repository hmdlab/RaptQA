"""Sequence-level structural feature builders."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, cast

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext


class SequenceAttributeBuilder:
    """Encode per-sequence attributes as a feature vector."""

    def __init__(
        self,
        *,
        metadata: Mapping[int, Mapping[str, object]],
        required_metrics: Sequence[str],
        optional_metrics: Sequence[str] | None = None,
    ) -> None:
        self._metadata = {int(key): dict(value) for key, value in metadata.items()}
        self._required = [str(metric) for metric in required_metrics]
        self._optional = [str(metric) for metric in (optional_metrics or [])]

        self._required_categories: Dict[str, list[str]] = {}
        for metric in self._required:
            values = {str(attrs.get(metric, "unknown")) for attrs in self._metadata.values()}
            self._required_categories[metric] = sorted(values)

        self.cluster_dim = sum(len(values) for values in self._required_categories.values())
        self.total_numeric_dim = len(self._optional)

    def _encode_required(self, attrs: Mapping[str, object]) -> list[torch.Tensor]:
        encoded: list[torch.Tensor] = []
        for metric in self._required:
            categories = self._required_categories.get(metric, [])
            vector = torch.zeros(len(categories), dtype=torch.float32)
            value = str(attrs.get(metric, "unknown"))
            if value in categories:
                vector[categories.index(value)] = 1.0
            encoded.append(vector)
        return encoded

    def _encode_optional(self, attrs: Mapping[str, object]) -> torch.Tensor:
        values: list[float] = []
        for metric in self._optional:
            raw = attrs.get(metric, 0.0)
            try:
                values.append(float(cast(Any, raw)))
            except (TypeError, ValueError):
                values.append(0.0)
        return torch.tensor(values, dtype=torch.float32)

    def build(
        self,
        seq_ids: Sequence[int],
        *,
        context: StructFeatureBuildContext | None = None,
    ) -> Dict[int, FeatureRecord]:
        if self.cluster_dim + self.total_numeric_dim == 0:
            return {}

        records: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            attrs = self._metadata.get(int(seq_id), {})
            parts: list[torch.Tensor] = []
            parts.extend(self._encode_required(attrs))
            if self.total_numeric_dim:
                parts.append(self._encode_optional(attrs))
            if not parts:
                continue
            vector = torch.cat(parts) if len(parts) > 1 else parts[0]
            records[int(seq_id)] = FeatureRecord(sequence_attrs=vector)

        if context is not None:
            meta = context.metadata.setdefault("sequence_attrs", {})
            meta.setdefault("cluster_dim", int(self.cluster_dim))
            meta.setdefault("numeric_dim", int(self.total_numeric_dim))
        return records


__all__ = ["SequenceAttributeBuilder"]
