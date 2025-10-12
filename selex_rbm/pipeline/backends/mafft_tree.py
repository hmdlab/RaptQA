"""MAFFT --treeout clustering backend implementation."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence

from .base import (
    BackendDescriptor,
    ExecutionContext,
    SequenceClusteringBackend,
    SequenceClusteringInput,
    SequenceClusteringResult,
)


@dataclass
class MafftTreeBackend(SequenceClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="mafft_tree",
        display_name="MAFFT --treeout",
        required_binaries=("mafft",),
        notes="Runs MAFFT --treeout to derive hierarchical clusters.",
    )

    binary: str = "mafft"
    extra_args: Sequence[str] = ()

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        alignment_path = work_dir / "aligned.fa"
        tree_path = work_dir / "tree.nwk"

        self._run_mafft(
            fasta=inputs.fasta_path,
            alignment=alignment_path,
            tree=tree_path,
            threads=context.threads,
        )
        clusters = self._parse_newick(tree_path)
        metrics = {
            "backend": self.descriptor.id,
        }
        return SequenceClusteringResult(clusters=clusters, metrics=metrics)

    def _run_mafft(
        self,
        *,
        fasta: Path,
        alignment: Path,
        tree: Path,
        threads: int,
    ) -> None:
        cmd = [
            self.binary,
            "--treeout",
            "--thread",
            str(threads),
        ]
        cmd.extend(self.extra_args)
        cmd.append(str(fasta))
        with alignment.open("w", encoding="utf-8") as out_handle:
            subprocess.run(cmd, check=True, stdout=out_handle)
        # MAFFT writes tree to <fasta>.tree; move to tree path if present
        generated_tree = Path(f"{fasta}.tree")
        if generated_tree.exists():
            tree.write_text(generated_tree.read_text(encoding="utf-8"), encoding="utf-8")

    @staticmethod
    def _parse_newick(path: Path) -> Mapping[str, str]:
        clusters: Dict[str, str] = {}
        if not path.exists():
            return clusters
        # Minimal parsing: assign leaves to pseudo clusters derived from branches
        with path.open("r", encoding="utf-8") as handle:
            tree = handle.read().strip()
        # For now, assign each leaf to itself as a placeholder; real implementation
        # would cluster based on tree topology / thresholds.
        tokens = tree.replace("(", "").replace(")", "").replace(";", "").split(",")
        for token in tokens:
            name = token.strip().split(":")[0]
            if name:
                clusters[name] = name
        return clusters


__all__ = ["MafftTreeBackend"]

