"""MAFFT --xinsi structure MSA backend (skeleton)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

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
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "mafft_xinsi"
        output_dir.mkdir(parents=True, exist_ok=True)
        alignment_path = output_dir / "alignment.fa"

        self._run_mafft(alignment_path)
        alignments: Mapping[str, Path] = {"default": alignment_path}
        return StructureMSAResult(alignments=alignments)

    def _run_mafft(self, alignment: Path) -> None:
        cmd = [self.binary, *self.extra_args]
        with alignment.open("w", encoding="utf-8") as handle:
            subprocess.run(cmd, check=True, stdout=handle)


__all__ = ["MafftXinsiBackend"]

