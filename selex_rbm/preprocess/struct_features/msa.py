"""Multiple sequence alignment feature builder."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext


class MsaFeatureBuilder:
    """Convert alignment strings into MSA feature tensors."""

    _TOKEN_ORDER = ["A", "C", "G", "U", "-"]
    _TOKEN_INDEX = {token: idx for idx, token in enumerate(_TOKEN_ORDER)} | {"T": 3}

    def __init__(
        self,
        *,
        sequence_length: int,
        alignment_map: Mapping[int, str],
        column_confidence: Sequence[float] | None = None,
        confidence_threshold: float = 1.0,
        strict: bool = False,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self._alignment_map = {int(k): str(v) for k, v in alignment_map.items()}
        self._column_confidence = list(column_confidence) if column_confidence is not None else []
        self._threshold = float(confidence_threshold)
        self._strict = bool(strict)

    def build(
        self,
        seq_ids: Sequence[int],
        *,
        context: StructFeatureBuildContext | None = None,
    ) -> Dict[int, FeatureRecord]:
        records: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            alignment = self._alignment_map.get(int(seq_id))
            if alignment is None:
                if self._strict:
                    raise KeyError(f"alignment missing for sequence {seq_id}")
                continue
            tensor = torch.zeros(
                (self.sequence_length, len(self._TOKEN_ORDER)), dtype=torch.float32
            )
            mask = torch.zeros(self.sequence_length, dtype=torch.float32)
            pos = 0
            for col, char in enumerate(alignment.strip().upper()):
                if char == "-":
                    continue
                if pos >= self.sequence_length:
                    if self._strict:
                        raise ValueError("alignment longer than expected sequence length")
                    break
                token_idx = self._TOKEN_INDEX.get(char, self._TOKEN_INDEX["-"])
                tensor[pos, token_idx] = 1.0
                conf = self._column_confidence[col] if col < len(self._column_confidence) else 1.0
                mask[pos] = 1.0 if conf < self._threshold else 0.0
                pos += 1
            if self._strict and pos != self.sequence_length:
                raise ValueError("alignment shorter than expected sequence length")
            records[int(seq_id)] = FeatureRecord(msa=tensor, msa_mask=mask)
        return records


__all__ = ["MsaFeatureBuilder"]
