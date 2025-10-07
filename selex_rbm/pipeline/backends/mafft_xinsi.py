"""MAFFT --xinsi structure MSA backend (skeleton)."""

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
class MafftXinsiBackend(StructureMSABackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="mafft_xinsi",
        display_name="MAFFT --xinsi",
        required_binaries=("mafft",),
        notes="Runs MAFFT --xinsi for structure-aware alignment.",
    )

    binary: str = "mafft"
    extra_args: tuple[str, ...] = ("--xinsi",)

    def run(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> StructureMSAResult:
        if inputs.sequences is None:
            raise ValueError("MAFFT --xinsi backend requires sequence data")

        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "mafft_xinsi"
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
            self._run_mafft(fasta_path, alignment_path)
            alignments[cluster_id] = alignment_path

        return StructureMSAResult(alignments=alignments)

    def _run_mafft(self, fasta: Path, alignment: Path) -> None:
        cmd = [self.binary, *self.extra_args, str(fasta)]
        with alignment.open("w", encoding="utf-8") as handle:
            subprocess.run(cmd, check=True, stdout=handle)

    @staticmethod
    def _write_fasta(path: Path, names: Sequence[str], sequences: Sequence[str]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for name, seq in zip(names, sequences):
                handle.write(f">{name}\n{seq}\n")


__all__ = ["MafftXinsiBackend"]
