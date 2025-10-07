"""Shared helper functions for structure clustering backends."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

from .base import ExecutionContext, StructureClusteringInput, SequenceClusteringResult


def resolve_sequences(inputs: StructureClusteringInput) -> Dict[str, str]:
    """Resolve the sequences required by a structure clustering backend."""
    required_ids = set(inputs.sequence_clusters.clusters.keys())
    if not required_ids:
        return {}

    if inputs.sequences:
        resolved = {seq_id: inputs.sequences[seq_id] for seq_id in required_ids if seq_id in inputs.sequences}
        _ensure_all_sequences_present(resolved, required_ids)
        return resolved

    fasta_path = _resolve_fasta_path(inputs)
    if fasta_path is None:
        raise ValueError("StructureClusteringInput requires sequences or a FASTA path")
    sequences = _read_fasta(fasta_path)
    resolved = {seq_id: sequences[seq_id] for seq_id in required_ids if seq_id in sequences}
    _ensure_all_sequences_present(resolved, required_ids, source=fasta_path)
    return resolved


def _resolve_fasta_path(inputs: StructureClusteringInput) -> Optional[Path]:
    candidates: Sequence[Optional[str | Path]] = (
        inputs.fasta_path,
        *(inputs.extra_metadata.get(key) if inputs.extra_metadata else None for key in ("fasta_path", "sequence_fasta")),
    )
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.exists():
            raise FileNotFoundError(f"Sequence FASTA not found: {path}")
        return path
    return None


def _read_fasta(path: Path) -> Dict[str, str]:
    sequences: Dict[str, str] = {}
    current_id: Optional[str] = None
    chunks: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(chunks)
                current_id = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if current_id is not None:
            sequences[current_id] = "".join(chunks)
    return sequences


def _ensure_all_sequences_present(resolved: Dict[str, str], required_ids: Iterable[str], *, source: Optional[Path] = None) -> None:
    required_set = set(required_ids)
    missing = sorted(required_set - set(resolved))
    if missing:
        location = f" from {source}" if source else ""
        raise ValueError(f"Missing sequences{location}: {', '.join(missing)}")


def write_fasta(path: Path, sequences: Mapping[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for seq_id, sequence in sequences.items():
            handle.write(f">{seq_id}\n{sequence}\n")


def write_cluster_manifest(path: Path, clusters: SequenceClusteringResult) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for seq_id, cluster_id in clusters.clusters.items():
            handle.write(f"{seq_id}\t{cluster_id}\n")


def build_env(context: ExecutionContext) -> Mapping[str, str]:
    env = os.environ.copy()
    env.update(context.env)
    return env


__all__ = ["resolve_sequences", "write_fasta", "write_cluster_manifest", "build_env"]
