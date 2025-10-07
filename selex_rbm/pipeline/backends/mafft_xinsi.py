"""MAFFT --xinsi structure MSA backend implementation."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .base import (
    BackendDescriptor,
    ExecutionContext,
    StructureMSABackend,
    StructureMSAInput,
    StructureMSAResult,
)
from .utils import build_env, write_fasta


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
    extra_args_key: str = "mafft_xinsi_args"
    command_override_key: str = "mafft_xinsi_command"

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

        sequences = inputs.sequences
        clusters = inputs.structure_clusters.clusters
        alignments: dict[str, Path] = {}
        metrics: dict[str, object] = {
            "backend": self.descriptor.id,
            "clusters": len(clusters),
            "threads": context.threads,
        }

        for cluster_id, members in clusters.items():
            cluster_members = list(members)
            missing = [member for member in cluster_members if member not in sequences]
            if missing:
                raise ValueError(
                    f"MAFFT --xinsi missing sequences for cluster '{cluster_id}': {', '.join(missing)}"
                )
            member_sequences = [sequences[member] for member in cluster_members]
            if not member_sequences:
                continue

            cluster_dir = output_dir / cluster_id
            cluster_dir.mkdir(parents=True, exist_ok=True)
            fasta_path = cluster_dir / f"{cluster_id}.fa"
            alignment_path = cluster_dir / f"{cluster_id}_aln.fasta"

            write_fasta(
                fasta_path,
                {member: seq for member, seq in zip(cluster_members, member_sequences)},
            )
            command = self._build_command(inputs, context, fasta_path)
            with alignment_path.open("w", encoding="utf-8") as handle:
                subprocess.run(command, check=True, stdout=handle, env=build_env(context))
            alignments[cluster_id] = alignment_path

        metrics["aligned_clusters"] = len(alignments)
        return StructureMSAResult(alignments=alignments, metrics=metrics)

    def _build_command(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
        fasta: Path,
    ) -> list[str]:
        command = list(self._resolve_command(inputs, context))
        command.extend(self._threads_args(context))
        command.extend(self.extra_args)
        command.extend(self._collect_extra_args(inputs, context))
        command.append(str(fasta))
        return command

    def _resolve_command(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> Sequence[str]:
        for source in self._metadata_sources(inputs, context):
            override = source.get(self.command_override_key) if source else None
            if override:
                if isinstance(override, (list, tuple)):
                    return tuple(str(item) for item in override)
                return (str(override),)
        return (self.binary,)

    @staticmethod
    def _metadata_sources(
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> Iterable[Mapping[str, object] | None]:
        yield inputs.sequence_context if inputs.sequence_context else None
        yield context.metadata

    def _threads_args(self, context: ExecutionContext) -> list[str]:
        if context.threads and context.threads > 1:
            return ["--thread", str(context.threads)]
        return []

    def _collect_extra_args(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> list[str]:
        args: list[str] = []
        for source in self._metadata_sources(inputs, context):
            if not source:
                continue
            extra = source.get(self.extra_args_key)
            if not extra:
                continue
            if isinstance(extra, (list, tuple)):
                args.extend(str(item) for item in extra)
            else:
                args.append(str(extra))
        return args


__all__ = ["MafftXinsiBackend"]
