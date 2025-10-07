"""LinearSankoff / LinearTurboFold structure MSA backend (skeleton)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence

from .base import (
    BackendDescriptor,
    ExecutionContext,
    StructureMSABackend,
    StructureMSAInput,
    StructureMSAResult,
)


@dataclass
class LinearTurboFoldBackend(StructureMSABackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="linearturbo",
        display_name="LinearTurboFold",
        required_binaries=("linear_turbo",),
        notes="Runs LinearTurboFold to generate structure-aware alignments.",
    )

    command: Sequence[str] = ("linear_turbo",)

    def run(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> StructureMSAResult:
        if inputs.sequences is None:
            raise ValueError("LinearTurboFold backend requires sequence data")

        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "linearturbo"
        output_dir.mkdir(parents=True, exist_ok=True)

        alignments: Dict[str, Path] = {}
        for cluster_id, members in inputs.structure_clusters.clusters.items():
            fasta_path = output_dir / f"{cluster_id}.fa"
            alignment_path = output_dir / f"{cluster_id}_aln.fa"
            sequences = [inputs.sequences.get(member) for member in members]
            sequences = [seq for seq in sequences if seq]
            if len(sequences) < 1:
                continue
            self._write_fasta(fasta_path, members, sequences)
            self._run_linear_turbo(fasta_path, alignment_path)
            alignments[cluster_id] = alignment_path

        return StructureMSAResult(alignments=alignments)

    def _run_linear_turbo(self, fasta: Path, alignment: Path) -> None:
        cmd = [*self.command, str(fasta)]
        with alignment.open("w", encoding="utf-8") as handle:
            subprocess.run(cmd, check=True, stdout=handle)

    @staticmethod
    def _write_fasta(path: Path, names: Sequence[str], sequences: Sequence[str]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for name, seq in zip(names, sequences):
                handle.write(f">{name}\n{seq}\n")


__all__ = ["LinearTurboFoldBackend"]

