"""Concrete structural feature builders backed by external tools."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from shutil import which
from typing import Dict, Iterable, List, Mapping

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features.per_base import PerBaseFeatureBuilder

_CAPR_ORDER = ["bulge", "exterior", "hairpin", "internal", "multibranch", "stem"]
_RNAFOLD_TOKENS = [".", "(", ")", "?"]


class CompositionSequenceBuilder:
    """Compute simple sequence-level attributes from nucleotide composition."""

    def __init__(self, dataset) -> None:  # dataset: RnaSeqBetaDataset
        self._dataset = dataset

    @staticmethod
    def _normalise_sequence(seq: str) -> str:
        return seq.strip().upper().replace("T", "U")

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: StructFeatureBuildContext | None = None,
    ) -> Dict[int, FeatureRecord]:
        results: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            raw_seq = self._dataset.id_to_sequence(seq_id)
            seq = self._normalise_sequence(raw_seq)
            length = max(len(seq), 1)
            counts = {base: 0 for base in "ACGU"}
            for char in seq:
                if char in counts:
                    counts[char] += 1
            freq = [counts[base] / length for base in "ACGU"]
            gc_content = (counts["G"] + counts["C"]) / length
            vector = torch.tensor([*freq, gc_content], dtype=torch.float32)
            results[int(seq_id)] = FeatureRecord(sequence_attrs=vector)
        return results


class ExternalPerBaseBuilder:
    """Invoke CapR and RNAfold to produce per-base structural features."""

    def __init__(
        self,
        dataset,
        *,
        cache_root: Path,
        capr_cmd: str = "capr",
        rnafold_cmd: str = "RNAfold",
        capr_args: List[str] | None = None,
    ) -> None:
        self._dataset = dataset
        self._cache_root = cache_root
        self._capr_exec = self._resolve_command(capr_cmd, Path.home() / "local/capr/bin/capr")
        self._rnafold_exec = self._resolve_command(rnafold_cmd, Path.home() / "local/viennarna/bin/RNAfold")
        self._capr_args = list(capr_args) if capr_args else []

    @staticmethod
    def _resolve_command(candidate: str, fallback: Path) -> str:
        if which(candidate):
            return candidate
        candidate_path = Path(candidate)
        if candidate_path.exists():
            return str(candidate_path)
        if fallback.exists():
            return str(fallback)
        raise FileNotFoundError(f"Unable to locate command '{candidate}'. Tried fallback '{fallback}'.")

    @staticmethod
    def _normalise_sequence(seq: str) -> str:
        return seq.strip().upper().replace("T", "U")

    def _work_dir(self) -> Path:
        path = self._cache_root / f"per_base_{uuid.uuid4().hex}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_fasta(self, sequences: Mapping[int, str], path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for seq_id, seq in sequences.items():
                handle.write(f">seq_{seq_id}\n{seq}\n")

    def _run_capr(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        fasta_path: Path,
        max_span: int,
    ) -> Dict[int, torch.Tensor]:
        output_path = work_dir / "capr_output.txt"
        command = [self._capr_exec, fasta_path.name, output_path.name, str(max_span), *self._capr_args]
        context.command_runner.run(
            label="capr",
            command=command,
            cwd=str(work_dir),
        )
        return self._parse_capr_output(output_path)

    def _parse_capr_output(self, output_path: Path) -> Dict[int, torch.Tensor]:
        tensors: Dict[int, torch.Tensor] = {}
        current_id: int | None = None
        state_values: Dict[str, List[float]] = {}
        with output_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_id is not None:
                        tensors[current_id] = self._assemble_capr_matrix(state_values)
                    state_values = {}
                    suffix = line.split("_")[-1]
                    current_id = int(suffix)
                else:
                    tokens = line.split()
                    label = tokens[0].lower()
                    values = [float(tok) for tok in tokens[1:]]
                    state_values[label] = values
            if current_id is not None:
                tensors[current_id] = self._assemble_capr_matrix(state_values)
        return tensors

    def _assemble_capr_matrix(self, state_values: Mapping[str, List[float]]) -> torch.Tensor:
        matrices: List[List[float]] = []
        length = None
        for label in _CAPR_ORDER:
            values = state_values.get(label)
            if values is None:
                raise RuntimeError(f"CapR output missing block '{label}'")
            if length is None:
                length = len(values)
            matrices.append(values)
        tensor = torch.tensor(matrices, dtype=torch.float32).T
        return tensor

    def _run_rnafold_tokens(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        seq_id: int,
        sequence: str,
    ) -> torch.Tensor:
        fasta_path = work_dir / f"seq_{seq_id}.fa"
        with fasta_path.open("w", encoding="utf-8") as handle:
            handle.write(f">seq_{seq_id}\n{sequence}\n")
        result = context.command_runner.run(
            label="rnafold",
            command=[self._rnafold_exec, "--noPS", fasta_path.name],
            cwd=str(work_dir),
        )
        fasta_path.unlink(missing_ok=True)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            raise RuntimeError("RNAfold output missing structure line")
        structure = lines[1].split()[0]
        tokens = torch.zeros((len(sequence), len(_RNAFOLD_TOKENS)), dtype=torch.float32)
        for idx, char in enumerate(structure):
            if char == ".":
                tokens[idx, 0] = 1.0
            elif char == "(":
                tokens[idx, 1] = 1.0
            elif char == ")":
                tokens[idx, 2] = 1.0
            else:
                tokens[idx, 3] = 1.0
        return tokens

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        seq_map = {int(seq_id): self._normalise_sequence(self._dataset.id_to_sequence(seq_id)) for seq_id in seq_ids}
        if not seq_map:
            return {}
        work_dir = self._work_dir()
        try:
            fasta_path = work_dir / "input.fa"
            self._write_fasta(seq_map, fasta_path)
            max_span = max(len(seq) for seq in seq_map.values())
            capr_states = self._run_capr(context, work_dir, fasta_path, max_span)
            rnafold_tokens = {
                seq_id: self._run_rnafold_tokens(context, work_dir, seq_id, seq)
                for seq_id, seq in seq_map.items()
            }
            per_base_builder = PerBaseFeatureBuilder(
                sequence_length=context.sequence_length,
                capr_states=capr_states,
                rnafold_tokens=rnafold_tokens,
                default_mask_value=0.0,
            )
            return per_base_builder.build(seq_ids, context=context)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


__all__ = [
    "CompositionSequenceBuilder",
    "ExternalPerBaseBuilder",
]
