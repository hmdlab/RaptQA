"""Dot-bracket structural feature builders."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, Dict, Iterable, Mapping, Optional, Protocol, Sequence

import shutil
import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features.command_runner import CommandResult

_RNAFOLD_INSTALL_URL = "https://www.tbi.univie.ac.at/RNA/"


def _resolve_rnafold(candidate: str) -> str:
    fallback = Path.home() / "local/viennarna/bin/RNAfold"
    resolved = shutil.which(candidate)
    if resolved:
        return resolved
    candidate_path = Path(candidate)
    if candidate_path.exists():
        return str(candidate_path)
    if fallback.exists():
        return str(fallback)
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("SELEX_RBM_ALLOW_MISSING_TOOLS"):
        return candidate
    raise RuntimeError(
        f"Unable to locate command '{candidate}'. Tried fallback '{fallback}'. Install instructions: {_RNAFOLD_INSTALL_URL}"
    )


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


_BASE_ALPHABET = ("A", "C", "G", "U")
_BASE_INDEX = {base: idx for idx, base in enumerate(_BASE_ALPHABET)}


class _SequenceDataset(Protocol):
    def id_to_sequence(self, seq_id: int) -> str: ...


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
        concat_base_one_hot: bool = False,
        sequence_fetcher: Optional[Callable[[int], str]] = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self._structures = dict(seq_to_structure)
        self._alphabet = alphabet
        self._source = source
        self._fasta_path = fasta_path
        self._concat_base_one_hot = bool(concat_base_one_hot)
        self._sequence_fetcher: Optional[Callable[[int], str]] = sequence_fetcher
        if self._concat_base_one_hot:
            if sequence_fetcher is None:
                raise ValueError("sequence_fetcher is required when concat_base_one_hot is enabled")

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
            structure_tensor, structure_mask = self._encode_structure(structure)
            tensor = structure_tensor
            mask = structure_mask
            if self._concat_base_one_hot:
                assert self._sequence_fetcher is not None  # for type checkers
                raw_seq = self._sequence_fetcher(int(seq_id))
                base_tensor, base_mask = self._encode_base_sequence(raw_seq)
                tensor = torch.cat([base_tensor, structure_tensor], dim=1)
                mask = torch.maximum(base_mask, structure_mask)
            records[int(seq_id)] = FeatureRecord(dot_bracket=tensor, dot_bracket_mask=mask)

        if context is not None:
            meta = context.metadata.setdefault("dot_bracket", {})
            meta.setdefault("alphabet", list(self._alphabet.tokens))
            if self._source is not None:
                meta.setdefault("source", self._source)
            if self._fasta_path is not None:
                meta.setdefault("fasta_path", self._fasta_path)
            meta.setdefault("concat_base_one_hot", self._concat_base_one_hot)
        return records

    def _encode_structure(self, structure: str) -> tuple[torch.Tensor, torch.Tensor]:
        clean = structure.strip()
        if len(clean) != self.sequence_length:
            raise ValueError(
                "Dot-bracket structure length mismatch: expected "
                f"{self.sequence_length}, got {len(clean)}"
            )
        tensor = torch.zeros((self.sequence_length, self._alphabet.size), dtype=torch.float32)
        mask = torch.zeros(self.sequence_length, dtype=torch.float32)
        for idx, token in enumerate(clean):
            try:
                channel = self._alphabet.index(token)
            except KeyError:
                mask[idx] = 1.0
                continue
            tensor[idx, channel] = 1.0
        return tensor, mask

    def _encode_base_sequence(self, sequence: str) -> tuple[torch.Tensor, torch.Tensor]:
        normalised = sequence.strip().upper().replace("T", "U")
        if len(normalised) != self.sequence_length:
            raise ValueError(
                "Sequence length mismatch for dot-bracket builder: expected "
                f"{self.sequence_length}, got {len(normalised)}"
            )
        tensor = torch.zeros((self.sequence_length, len(_BASE_ALPHABET)), dtype=torch.float32)
        mask = torch.zeros(self.sequence_length, dtype=torch.float32)
        for idx, base in enumerate(normalised):
            channel = _BASE_INDEX.get(base)
            if channel is None:
                mask[idx] = 1.0
                continue
            tensor[idx, channel] = 1.0
        return tensor, mask


__all__ = ["DotBracketFeatureBuilder", "DotBracketAlphabet", "RNAfoldDotBracketBuilder"]


class RNAfoldDotBracketBuilder:
    """Generate dot-bracket encodings by invoking RNAfold for each sequence."""

    def __init__(
        self,
        dataset: _SequenceDataset,
        *,
        sequence_length: int,
        rnafold_cmd: str = "RNAfold",
        concat_base_one_hot: bool = False,
        prefix: str | None = None,
        suffix: str | None = None,
    ) -> None:
        self._dataset = dataset
        # Length of the random region (RBM visible layer slice)
        self.sequence_length = int(sequence_length)
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self._rnafold_exec = _resolve_rnafold(rnafold_cmd)
        self._concat_base_one_hot = bool(concat_base_one_hot)
        self._prefix = (prefix or "").upper().replace("T", "U")
        self._suffix = (suffix or "").upper().replace("T", "U")

    @staticmethod
    def _normalise_sequence(sequence: str) -> str:
        return sequence.strip().upper().replace("T", "U")

    def _work_dir(self, cache_root: Path) -> Path:
        path = cache_root / "dot_bracket_rnafold"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _run_rnafold(
        self,
        *,
        seq_id: int,
        sequence: str,
        context: StructFeatureBuildContext,
        expected_length: int,
    ) -> str:
        work_dir = self._work_dir(context.cache_root)
        fasta_path = work_dir / f"seq_{seq_id}.fa"
        with fasta_path.open("w", encoding="utf-8") as handle:
            handle.write(f">seq_{seq_id}\n{sequence}\n")

        result: CommandResult = context.command_runner.run(
            label="rnafold-dot-bracket",
            command=[self._rnafold_exec, "--noPS", fasta_path.name],
            cwd=str(work_dir),
        )
        fasta_path.unlink(missing_ok=True)

        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            raise RuntimeError("RNAfold output missing structure line")
        structure_line = lines[1 if lines[0].startswith(">") else 0]
        structure = structure_line.split()[0]
        if len(structure) != expected_length:
            raise ValueError(
                "RNAfold structure length mismatch: expected "
                f"{expected_length}, got {len(structure)}"
            )
        return structure

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: Optional[StructFeatureBuildContext] = None,
    ) -> Dict[int, FeatureRecord]:
        if context is None:
            raise ValueError("StructFeatureBuildContext is required for RNAfold builder")

        structures: Dict[int, str] = {}
        tokens: set[str] = set()
        sequences: Dict[int, str] = {}
        for seq_id in seq_ids:
            raw_seq = self._dataset.id_to_sequence(int(seq_id))
            rand_seq = self._normalise_sequence(raw_seq)
            full_seq = f"{self._prefix}{rand_seq}{self._suffix}"
            structure_full = self._run_rnafold(
                seq_id=int(seq_id),
                sequence=full_seq,
                context=context,
                expected_length=len(full_seq),
            )
            # Slice back to random-region window
            start = len(self._prefix)
            end = start + len(rand_seq)
            structure = structure_full[start:end]
            structures[int(seq_id)] = structure
            tokens.update(structure)
            sequences[int(seq_id)] = rand_seq

        alphabet = DotBracketAlphabet(tokens=sorted(tokens or ["."]))
        sequence_fetcher: Optional[Callable[[int], str]]
        if self._concat_base_one_hot:

            def _fetch_sequence(idx: int) -> str:
                return sequences[int(idx)]

            sequence_fetcher = _fetch_sequence
        else:
            sequence_fetcher = None
        builder = DotBracketFeatureBuilder(
            sequence_length=self.sequence_length,
            seq_to_structure=structures,
            alphabet=alphabet,
            source="rnafold",
            concat_base_one_hot=self._concat_base_one_hot,
            sequence_fetcher=sequence_fetcher,
        )
        return builder.build(seq_ids, context=context)
