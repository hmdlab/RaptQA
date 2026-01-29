"""LinearSankoff / LinearTurboFold structure MSA backend implementation."""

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
class LinearTurboFoldBackend(StructureMSABackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="linearturbo",
        display_name="LinearTurboFold",
        required_binaries=("linear_turbo",),
        notes="Runs LinearTurboFold to generate structure-aware alignments.",
    )

    command: Sequence[str] = ("linear_turbo",)
    extra_args: Sequence[str] = ()
    extra_args_key: str = "linearturbo_args"
    command_override_key: str = "linearturbo_command"
    mode_key: str = "linearturbo_mode"
    threads_flag: str = "--threads"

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

        sequences = inputs.sequences
        clusters = inputs.structure_clusters.clusters
        alignments: dict[str, Path] = {}
        metrics: dict[str, object] = {
            "backend": self.descriptor.id,
            "clusters": len(clusters),
        }

        for cluster_id, members in clusters.items():
            cluster_members = list(members)
            _ensure_sequences_present(cluster_id, cluster_members, sequences)
            member_sequences = [sequences[member] for member in cluster_members]
            if not member_sequences:
                continue

            cluster_dir = output_dir / cluster_id
            cluster_dir.mkdir(parents=True, exist_ok=True)
            fasta_path = cluster_dir / f"{cluster_id}.fa"
            alignment_path = cluster_dir / f"{cluster_id}_aln.fasta"

            write_fasta(
                fasta_path, {member: seq for member, seq in zip(cluster_members, member_sequences)}
            )
            command = self._build_command(inputs, context, fasta_path)
            with alignment_path.open("w", encoding="utf-8") as handle:
                subprocess.run(command, check=True, stdout=handle, env=build_env(context))
            alignments[cluster_id] = alignment_path

        metrics["aligned_clusters"] = len(alignments)
        metrics.update(self._mode_metrics(inputs, context))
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
        return tuple(self.command)

    @staticmethod
    def _metadata_sources(
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> Iterable[Mapping[str, object] | None]:
        yield inputs.sequence_context if inputs.sequence_context else None
        yield context.metadata

    def _threads_args(self, context: ExecutionContext) -> list[str]:
        if context.threads and context.threads > 1:
            return [self.threads_flag, str(context.threads)]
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

    def _mode_metrics(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> dict[str, object]:
        for source in self._metadata_sources(inputs, context):
            if not source:
                continue
            mode = source.get(self.mode_key)
            if mode:
                return {"mode": mode}
        return {}


__all__ = ["LinearTurboFoldBackend"]


def _ensure_sequences_present(
    cluster_id: str,
    members: Sequence[str],
    sequences: Mapping[str, str],
) -> None:
    missing = [member for member in members if member not in sequences]
    if missing:
        raise ValueError(
            f"LinearTurboFold backend missing sequences for cluster '{cluster_id}': {', '.join(missing)}"
        )
