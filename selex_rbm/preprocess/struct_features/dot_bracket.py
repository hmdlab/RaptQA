"""Dot-bracket structural feature builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext


@dataclass(frozen=True)
class DotBracketAlphabet:
    tokens: Sequence[str]

    def __post_init__(self) -> None:
        if not self.tokens:
            raise ValueError("DotBracketAlphabet requires at least one token")

    @property
    def size(self) -> int:
        return len(self.tokens)

    def index(self, token: str) -> int:
        try:
            return self.tokens.index(token)
        except ValueError as exc:  # pragma: no cover - defensive guard
            raise KeyError(f"Unknown dot-bracket token '{token}'") from exc


class DotBracketFeatureBuilder:
    """Convert dot-bracket secondary structures into per-position one-hot tensors."""

    def __init__(
        self,
        *,
        sequence_length: int,
        seq_to_structure: Mapping[int, str],
        alphabet: DotBracketAlphabet,
        source: Optional[str] = None,
        fasta_path: Optional[str] = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self._structures = dict(seq_to_structure)
        self._alphabet = alphabet
        self._source = source
        self._fasta_path = fasta_path

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: Optional[StructFeatureBuildContext] = None,
    ) -> Dict[int, FeatureRecord]:
        records: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            structure = self._structures.get(int(seq_id))
            if structure is None:
                raise KeyError(f"Dot-bracket structure missing for sequence id {seq_id}")
            tensor = self._encode_structure(structure)
            mask = torch.zeros(self.sequence_length, dtype=torch.float32)
            records[int(seq_id)] = FeatureRecord(dot_bracket=tensor, dot_bracket_mask=mask)

        if context is not None:
            meta = context.metadata.setdefault("dot_bracket", {})
            meta.setdefault("alphabet", list(self._alphabet.tokens))
            if self._source is not None:
                meta.setdefault("source", self._source)
            if self._fasta_path is not None:
                meta.setdefault("fasta_path", self._fasta_path)
        return records

    def _encode_structure(self, structure: str) -> torch.Tensor:
        clean = structure.strip()
        if len(clean) != self.sequence_length:
            raise ValueError(
                "Dot-bracket structure length mismatch: expected "
                f"{self.sequence_length}, got {len(clean)}"
            )
        tensor = torch.zeros((self.sequence_length, self._alphabet.size), dtype=torch.float32)
        for idx, token in enumerate(clean):
            try:
                channel = self._alphabet.index(token)
            except KeyError as exc:
                raise ValueError(f"Unsupported dot-bracket token '{token}'") from exc
            tensor[idx, channel] = 1.0
        return tensor


__all__ = ["DotBracketFeatureBuilder", "DotBracketAlphabet"]
