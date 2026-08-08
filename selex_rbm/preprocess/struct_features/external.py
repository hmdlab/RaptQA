"""External-tool-backed builders for structural feature extraction."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features.per_base import PerBaseFeatureBuilder

_CAPR_ORDER = ["bulge", "exterior", "hairpin", "internal", "multibranch", "stem"]
_RNAFOLD_SYMBOLS = [".", "(", ")", "?"]

_TOOL_INSTALL_URLS = {
    "capr": "https://github.com/fukunagatsu/CapR",
    "rnafold": "https://www.tbi.univie.ac.at/RNA/",
}


def _resolve_command(candidate: str, fallback: Path, *, tool_name: str) -> str:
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
    help_url = _TOOL_INSTALL_URLS.get(tool_name.lower())
    message = [f"Unable to locate command '{candidate}' for {tool_name}."]
    message.append(f"Tried fallback '{fallback}'.")
    if help_url:
        message.append(f"Install instructions: {help_url}")
    raise RuntimeError(" ".join(message))


@dataclass
class SequenceFeatureOptions:
    include_log_length: bool = False


class ExternalSequenceBuilder:
    """Generate simple sequence-level attributes from nucleotide composition."""

    def __init__(self, dataset, options: SequenceFeatureOptions | None = None) -> None:
        self._dataset = dataset
        self._options = options or SequenceFeatureOptions()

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
            features = freq + [gc_content]
            if self._options.include_log_length:
                features.append(math.log(length))
            tensor = torch.tensor(features, dtype=torch.float32)
            results[int(seq_id)] = FeatureRecord(sequence_attrs=tensor)
        return results


class ExternalPerBaseBuilder:
    """Invoke CapR + RNAfold to produce per-base structural features."""

    def __init__(
        self,
        dataset,
        *,
        capr_cmd: str = "capr",
        rnafold_cmd: str = "RNAfold",
        capr_args: List[str] | None = None,
        work_root: Path | None = None,
    ) -> None:
        self._dataset = dataset
        self._capr_cmd = _resolve_command(
            capr_cmd, Path.home() / "local/capr/bin/capr", tool_name="capr"
        )
        self._rnafold_cmd = _resolve_command(
            rnafold_cmd, Path.home() / "local/viennarna/bin/RNAfold", tool_name="rnafold"
        )
        self._capr_args = list(capr_args) if capr_args else []
        self._work_root = Path(work_root) if work_root is not None else Path(tempfile.gettempdir())
        self._work_root.mkdir(parents=True, exist_ok=True)

    def _write_fasta(self, seq_map: Mapping[int, str], path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for seq_id, seq in seq_map.items():
                handle.write(f">seq_{seq_id}\n{seq}\n")

    def _resolve_command_env(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
    ) -> Optional[Dict[str, str]]:
        base_env = getattr(context.command_runner, "env", None)
        if base_env is None:
            return None
        env = dict(base_env)  # shallow copy to avoid caller mutation
        work_dir_str = str(work_dir)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{work_dir_str}:{existing_path}" if existing_path else work_dir_str
        return env

    def _run_capr(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        fasta_path: Path,
        max_span: int,
    ) -> Dict[int, torch.Tensor]:
        output_path = work_dir / "capr_output.txt"
        command = [self._capr_cmd, fasta_path.name, output_path.name, str(max_span)]
        command.extend(self._capr_args)
        env = self._resolve_command_env(context, work_dir)
        context.command_runner.run(
            label="capr",
            command=command,
            cwd=str(work_dir),
            env=env,
        )
        return self._parse_capr_output(output_path)

    def _parse_capr_output(self, output_path: Path) -> Dict[int, torch.Tensor]:
        tensors: Dict[int, torch.Tensor] = {}
        current_seq = None
        matrix: Dict[str, List[float]] = {}
        with output_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith(">"):
                    if current_seq is not None:
                        tensors[current_seq] = self._assemble_capr_matrix(matrix)
                    matrix = {}
                    current_seq = int(stripped.split("_")[-1])
                else:
                    tokens = stripped.split()
                    label = tokens[0].lower()
                    values = [float(token) for token in tokens[1:]]
                    matrix[label] = values
            if current_seq is not None:
                tensors[current_seq] = self._assemble_capr_matrix(matrix)
        return tensors

    def _assemble_capr_matrix(self, matrix: Mapping[str, List[float]]) -> torch.Tensor:
        rows: List[List[float]] = []
        for label in _CAPR_ORDER:
            values = matrix.get(label)
            if values is None:
                raise RuntimeError(f"CapR did not emit probabilities for '{label}'")
            rows.append(values)
        tensor = torch.tensor(rows, dtype=torch.float32).T
        return tensor

    def _run_rnafold_tokens(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        seq_id: int,
        sequence: str,
    ) -> torch.Tensor:
        fasta_path = work_dir / f"rnafold_seq_{seq_id}.fa"
        with fasta_path.open("w", encoding="utf-8") as handle:
            handle.write(f">seq_{seq_id}\n{sequence}\n")
        result = context.command_runner.run(
            label="rnafold",
            command=[self._rnafold_cmd, "--noPS", fasta_path.name],
            cwd=str(work_dir),
        )
        fasta_path.unlink(missing_ok=True)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            raise RuntimeError("RNAfold output missing structure line")
        structure = lines[1].split()[0]
        tokens = torch.zeros((len(sequence), len(_RNAFOLD_SYMBOLS)), dtype=torch.float32)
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
        seq_list = [int(seq_id) for seq_id in seq_ids]
        seq_map = {
            seq_id: self._dataset.id_to_sequence(seq_id).upper().replace("T", "U")
            for seq_id in seq_list
        }
        if not seq_map:
            return {}
        work_dir = self._work_root / f"per_base_{uuid.uuid4().hex}"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            fasta_path = work_dir / "input.fa"
            self._write_fasta(seq_map, fasta_path)
            max_span = max(len(seq) for seq in seq_map.values())
            capr_states = self._run_capr(context, work_dir, fasta_path, max_span)
            rnafold_tokens = {
                seq_id: self._run_rnafold_tokens(context, work_dir, seq_id, seq)
                for seq_id, seq in seq_map.items()
            }
            builder = PerBaseFeatureBuilder(
                sequence_length=context.sequence_length,
                capr_states=capr_states,
                rnafold_tokens=rnafold_tokens,
                default_mask_value=0.0,
            )
            return builder.build(seq_list, context=context)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


__all__ = [
    "ExternalSequenceBuilder",
    "ExternalPerBaseBuilder",
]
