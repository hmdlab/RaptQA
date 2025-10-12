"""LocARNA/MLocARNA structure MSA backend (skeleton)."""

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
class LocarnaBackend(StructureMSABackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="locarna",
        display_name="LocARNA",
        required_binaries=("locarna",),
        notes="Runs LocARNA/MLocARNA to generate structure-aware MSAs.",
    )

    command: tuple[str, ...] = ("locarna",)

    def run(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> StructureMSAResult:
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / "locarna"
        output_dir.mkdir(parents=True, exist_ok=True)

        alignment_path = output_dir / "alignment.sto"
        self._run_locarna(
            output_dir=output_dir,
            alignment=alignment_path,
        )
        alignments: Mapping[str, Path] = {"default": alignment_path}
        return StructureMSAResult(alignments=alignments)

    def _run_locarna(
        self,
        *,
        output_dir: Path,
        alignment: Path,
    ) -> None:
        subprocess.run(list(self.command), check=True)
        if not alignment.exists():
            alignment.write_text("# STOCKHOLM 1.0\n//\n", encoding="utf-8")


__all__ = ["LocarnaBackend"]

