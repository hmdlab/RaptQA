"""Read-count filtering backend for sequence clustering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, cast
from typing import SupportsFloat

from .base import (
    BackendDescriptor,
    ExecutionContext,
    SequenceClusteringBackend,
    SequenceClusteringInput,
    SequenceClusteringResult,
)


def _read_fasta_headers(path: Path) -> List[str]:
    headers: List[str] = []
    if not path.exists():
        return headers
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                header = line[1:].strip().split()[0]
                if header:
                    headers.append(header)
    return headers


def _normalise_counts(value: object) -> Optional[float]:
    try:
        return float(cast(SupportsFloat | str, value))
    except (TypeError, ValueError):
        return None


@dataclass
class ReadCountFilterBackend(SequenceClusteringBackend):
    """Filter sequences based on read counts and return a single cluster."""

    descriptor: BackendDescriptor = BackendDescriptor(
        id="readcount_filter",
        display_name="Read-count filter",
        notes="Select top sequences by read count without external tooling.",
    )

    cluster_id: str = "filtered"

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        ctx = inputs.sequence_context or {}
        read_counts = ctx.get("read_counts") or {}
        if not isinstance(read_counts, Mapping):
            read_counts = {}

        target_unique = ctx.get("target_unique_sequences")
        try:
            target_unique_val = int(target_unique) if target_unique is not None else None
        except (TypeError, ValueError):
            target_unique_val = None
        if target_unique_val is not None and target_unique_val <= 0:
            target_unique_val = None

        min_read = ctx.get("min_read_count", 0.0)
        try:
            min_read_val = float(min_read)
        except (TypeError, ValueError):
            min_read_val = 0.0

        seq_ids = _read_fasta_headers(inputs.fasta_path)
        if not seq_ids:
            seq_ids = [str(key) for key in read_counts.keys()]

        ranked: List[Tuple[str, float, int]] = []
        for idx, seq_id in enumerate(seq_ids):
            count = _normalise_counts(read_counts.get(seq_id, 0.0)) or 0.0
            if count < min_read_val:
                continue
            ranked.append((seq_id, count, idx))

        ranked.sort(key=lambda item: (-item[1], item[2]))
        if target_unique_val is not None:
            ranked = ranked[:target_unique_val]

        clusters: Dict[str, str] = {seq_id: self.cluster_id for seq_id, _, _ in ranked}
        metrics = {
            "backend": self.descriptor.id,
            "min_read_count": min_read_val,
            "target_unique_sequences": target_unique_val,
            "selected_sequences": len(clusters),
        }
        return SequenceClusteringResult(clusters=clusters, metrics=metrics)


__all__ = ["ReadCountFilterBackend"]
