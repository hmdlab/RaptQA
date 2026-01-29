"""RNAscClust structure clustering backend implementation."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .base import (
    BackendDescriptor,
    ExecutionContext,
    StructureClusteringBackend,
    StructureClusteringInput,
    StructureClusteringResult,
)
from .utils import (
    build_env,
    enforce_cluster_size_limit,
    resolve_sequences,
    write_cluster_manifest,
    write_fasta,
)


@dataclass
class RNAscClustBackend(StructureClusteringBackend):
    descriptor: BackendDescriptor = BackendDescriptor(
        id="rnascclust",
        display_name="RNAscClust",
        required_binaries=("rnascclust",),
        notes="Runs RNAscClust (LocARNA pipeline) to derive structure-aware clusters.",
    )

    command: Sequence[str] = ("rnascclust", "run")
    input_filename: str = "rnascclust_input.fasta"
    manifest_filename: str = "sequence_manifest.tsv"
    clusters_filename: str = "clusters.tsv"
    extra_args_key: str = "rnascclust_args"
    command_override_key: str = "rnascclust_command"
    max_cluster_size: int = 100
    max_cluster_size_key: str = "max_cluster_size"

    def run(
        self,
        inputs: StructureClusteringInput,
        context: ExecutionContext,
    ) -> StructureClusteringResult:
        if not inputs.sequence_clusters.clusters:
            return StructureClusteringResult(
                clusters={},
                metrics={"backend": self.descriptor.id, "reason": "empty_sequence_clusters"},
            )

        work_dir = context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = work_dir / self.descriptor.id
        output_dir.mkdir(parents=True, exist_ok=True)

        sequences = resolve_sequences(inputs)
        input_fasta = output_dir / self.input_filename
        write_fasta(input_fasta, sequences)
        write_cluster_manifest(output_dir / self.manifest_filename, inputs.sequence_clusters)

        command = self._resolve_command(inputs, context)
        cmd = [*command, "--input", str(input_fasta), "--output", str(output_dir)]
        if inputs.structure_cache is not None:
            cmd.extend(["--structure-cache", str(inputs.structure_cache)])
        cmd.extend(self._collect_extra_args(inputs, context))

        subprocess.run(cmd, check=True, env=build_env(context))

        cluster_path = output_dir / self.clusters_filename
        clusters_raw = self._parse_result(cluster_path)
        limit = self._resolve_max_cluster_size(inputs, context)
        clusters, split_clusters, max_original = enforce_cluster_size_limit(clusters_raw, limit)
        metrics = {
            "backend": self.descriptor.id,
            "clusters_path": str(cluster_path),
            "input_fasta": str(input_fasta),
            "sequence_count": len(sequences),
            "max_cluster_size": limit,
            "split_clusters": split_clusters,
            "max_observed_cluster_size": max_original,
        }
        return StructureClusteringResult(clusters=clusters, metrics=metrics)

    def _resolve_command(
        self, inputs: StructureClusteringInput, context: ExecutionContext
    ) -> Sequence[str]:
        for source in (inputs.extra_metadata, context.metadata):
            if not source:
                continue
            override = source.get(self.command_override_key)
            if override:
                if isinstance(override, (list, tuple)):
                    return tuple(str(part) for part in override)
                return (str(override),)
        return tuple(self.command)

    def _collect_extra_args(
        self, inputs: StructureClusteringInput, context: ExecutionContext
    ) -> list[str]:
        args: list[str] = []
        for source in (inputs.extra_metadata, context.metadata):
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

    def _resolve_max_cluster_size(
        self, inputs: StructureClusteringInput, context: ExecutionContext
    ) -> int:
        for source in (inputs.extra_metadata, context.metadata):
            if not source:
                continue
            value = source.get(self.max_cluster_size_key)
            if value is None:
                continue
            try:
                limit = int(value)
            except (TypeError, ValueError):
                continue
            if limit > 0:
                return limit
        return self.max_cluster_size

    @staticmethod
    def _parse_result(path: Path) -> Mapping[str, Iterable[str]]:
        clusters: dict[str, list[str]] = {}
        if not path.exists():
            raise FileNotFoundError(f"RNAscClust result not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                seq_id, cluster_id = parts[0], parts[1]
                clusters.setdefault(cluster_id, []).append(seq_id)
        return clusters


__all__ = ["RNAscClustBackend"]
