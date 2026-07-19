"""Resource guard utilities for GPU VRAM monitoring and persistence."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

import torch

from selex_rbm.data import RnaSeqBetaDataset, build_data_counts_map_gpu
from selex_rbm.data.shared import CountsTensorBundle


FallbackPolicy = Literal["cpu", "skip", "error"]
DecisionStatus = Literal["ok", "chunked", "cpu", "abort"]


@dataclass(slots=True, frozen=True)
class VRAMGuardConfig:
    """Configuration describing VRAM thresholds and fallback policies."""

    threshold_mib: int
    soft_margin_mib: int
    retry: int
    fallback: FallbackPolicy
    chunk_candidates: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        if self.threshold_mib <= 0:
            raise ValueError("VRAMGuardConfig.threshold_mib must be positive")
        if self.soft_margin_mib < 0:
            raise ValueError("VRAMGuardConfig.soft_margin_mib must be non-negative")
        if self.soft_margin_mib > self.threshold_mib:
            raise ValueError("soft_margin_mib cannot exceed threshold_mib")
        if self.retry < 0:
            raise ValueError("VRAMGuardConfig.retry must be non-negative")
        if self.fallback not in {"cpu", "skip", "error"}:
            raise ValueError(f"Unsupported fallback policy: {self.fallback}")
        if self.chunk_candidates is not None:
            if not self.chunk_candidates:
                raise ValueError("chunk_candidates cannot be empty")
            coerced = []
            for value in self.chunk_candidates:
                ivalue = int(value)
                if ivalue <= 0:
                    raise ValueError("chunk candidate values must be positive")
                coerced.append(ivalue)
            object.__setattr__(self, "chunk_candidates", tuple(coerced))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "VRAMGuardConfig":
        """Instantiate configuration from mapping data."""

        chunk_candidates = payload.get("chunk_candidates")
        if chunk_candidates is not None:
            if isinstance(chunk_candidates, str):
                chunk_candidates = [int(part) for part in chunk_candidates.split(",") if part]
            else:
                chunk_candidates = [int(part) for part in chunk_candidates]
        return cls(
            threshold_mib=int(payload.get("threshold_mib", 0)),
            soft_margin_mib=int(payload.get("soft_margin_mib", 0)),
            retry=int(payload.get("retry", 0)),
            fallback=cast(FallbackPolicy, str(payload.get("fallback", "cpu"))),
            chunk_candidates=tuple(chunk_candidates) if chunk_candidates else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold_mib": self.threshold_mib,
            "soft_margin_mib": self.soft_margin_mib,
            "retry": self.retry,
            "fallback": self.fallback,
            "chunk_candidates": list(self.chunk_candidates) if self.chunk_candidates else None,
        }


@dataclass(slots=True)
class VRAMDecision:
    """Outcome produced by the VRAM guard after evaluating a request."""

    status: DecisionStatus
    chunk_size: Optional[int]
    reason: str
    telemetry: MutableMapping[str, Any]
    timestamp: dt.datetime | None = None

    def __post_init__(self) -> None:
        if self.status not in {"ok", "chunked", "cpu", "abort"}:
            raise ValueError(f"Unsupported VRAMDecision status: {self.status}")
        if self.chunk_size is not None and self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive when provided")
        if not self.reason:
            raise ValueError("VRAMDecision.reason must be non-empty")
        if self.timestamp is None:
            self.timestamp = dt.datetime.now(tz=dt.timezone.utc)
        elif self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=dt.timezone.utc)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": self.status,
            "chunk_size": self.chunk_size,
            "reason": self.reason,
            "telemetry": dict(self.telemetry),
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }
        return payload

    def as_log_message(self) -> str:
        free = self.telemetry.get("free_mib")
        total = self.telemetry.get("total_mib")
        requested = self.telemetry.get("requested_mib")
        parts = [
            f"status={self.status}",
            f"free={free:.1f}MiB" if isinstance(free, (int, float)) else f"free={free}",
            (
                f"requested={requested:.1f}MiB"
                if isinstance(requested, (int, float))
                else f"requested={requested}"
            ),
        ]
        if total is not None:
            parts.append(
                f"total={total:.1f}MiB" if isinstance(total, (int, float)) else f"total={total}"
            )
        if self.chunk_size is not None:
            parts.append(f"chunk_size={self.chunk_size}")
        for key, value in self.telemetry.items():
            if str(key).startswith("meta_"):
                parts.append(f"{key}={value}")
        return ", ".join(parts)


def append_vram_decision_record(
    base_dir: Path, decision: VRAMDecision, *, filename: str = "vram_decisions.jsonl"
) -> Path:
    """Append a VRAM decision to the telemetry JSONL file under the base directory."""

    telemetry_dir = base_dir / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    output_path = telemetry_dir / filename

    record = decision.to_dict()
    with output_path.open("a", encoding="utf-8") as fp:
        json.dump(record, fp, ensure_ascii=False)
        fp.write("\n")
    return output_path


# ---------------------------------------------------------------------------
# Runtime guard


MiB = 1024 * 1024


class VRAMResourceGuard:
    """Evaluate GPU memory usage and determine fallback plans."""

    def __init__(
        self,
        config: VRAMGuardConfig,
        device: torch.device,
        *,
        probe: Callable[[], Tuple[int, int]] | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self._probe = probe or self._default_probe
        self.history: List[VRAMDecision] = []

    def _default_probe(self) -> Tuple[int, int]:
        if self.device.type == "cuda" and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return int(free), int(total)
        # CPU fallback: treat as virtually unlimited for scheduling purposes.
        return 16 * MiB * 1024, 16 * MiB * 1024

    def evaluate(
        self,
        *,
        requested_mib: int,
        chunk_candidates: Optional[Sequence[int]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> VRAMDecision:
        free_bytes, total_bytes = self._probe()
        free_mib = free_bytes / MiB
        total_mib = total_bytes / MiB if total_bytes else None

        telemetry: Dict[str, Any] = {
            "free_mib": free_mib,
            "total_mib": total_mib,
            "requested_mib": requested_mib,
        }
        if metadata:
            telemetry.update({f"meta_{key}": value for key, value in metadata.items()})

        decision: VRAMDecision
        config_chunk_candidates = (
            list(self.config.chunk_candidates) if self.config.chunk_candidates else None
        )
        candidate_list = list(chunk_candidates or [])
        if not candidate_list and config_chunk_candidates:
            candidate_list = list(config_chunk_candidates)

        if free_mib >= self.config.threshold_mib:
            decision = VRAMDecision(
                status="ok",
                chunk_size=None,
                reason="within-threshold",
                telemetry=telemetry,
            )
        elif free_mib >= self.config.soft_margin_mib and candidate_list:
            chunk_size = min(max(int(c), 1) for c in candidate_list)
            telemetry["chunk_size"] = chunk_size
            decision = VRAMDecision(
                status="chunked",
                chunk_size=chunk_size,
                reason="soft-margin-chunk",
                telemetry=telemetry,
            )
        else:
            if self.config.fallback == "cpu":
                decision = VRAMDecision(
                    status="cpu",
                    chunk_size=None,
                    reason="fallback-to-cpu",
                    telemetry=telemetry,
                )
            elif self.config.fallback == "skip":
                decision = VRAMDecision(
                    status="abort",
                    chunk_size=None,
                    reason="fallback-skip",
                    telemetry=telemetry,
                )
            else:  # error policy
                decision = VRAMDecision(
                    status="abort",
                    chunk_size=None,
                    reason="fallback-error",
                    telemetry=telemetry,
                )

        self.history.append(decision)
        return decision


class ChunkedCountsBuilder:
    """Build counts tensors while honouring VRAM guard decisions."""

    def __init__(
        self,
        dataset: RnaSeqBetaDataset,
        round_list: Sequence[int],
        device: torch.device,
    ) -> None:
        self.dataset = dataset
        self.round_list = list(round_list)
        self.device = device

    def _target_device(self, decision: VRAMDecision) -> torch.device:
        if decision.status == "cpu":
            return torch.device("cpu")
        return self.device

    def _chunk_indices(
        self, indices: Sequence[int], chunk_size: Optional[int]
    ) -> Iterable[List[int]]:
        if not indices:
            return
        if not chunk_size or chunk_size <= 0:
            yield list(indices)
            return
        for start in range(0, len(indices), chunk_size):
            yield list(indices[start : start + chunk_size])

    def build(self, indices: Sequence[int], decision: VRAMDecision) -> CountsTensorBundle:
        target_device = self._target_device(decision)
        counts = torch.zeros(
            (len(self.round_list), self.dataset.num_seqs),
            device=target_device,
            dtype=torch.float32,
        )
        index_map: Dict[int, int] = {}
        next_position = 0

        chunk_count = 0
        for chunk in self._chunk_indices(indices, decision.chunk_size):
            if not chunk:
                continue
            chunk_count += 1
            partial = build_data_counts_map_gpu(
                self.dataset,
                self.round_list,
                list(chunk),
                target_device,
            )
            counts.add_(partial)
            for idx in chunk:
                # Preserve the stable positional mapping used by shared.counts_tensor.
                index_map[idx] = next_position
                next_position += 1

        metadata: MutableMapping[str, Any] = {
            "decision": decision.status,
            "chunks": chunk_count,
        }
        if decision.chunk_size:
            metadata["chunk_size"] = decision.chunk_size

        if target_device != self.device:
            counts = counts.to(self.device)

        return CountsTensorBundle(
            counts=counts,
            index_map=index_map,
            metadata=metadata,
        )


__all__ = [
    "VRAMGuardConfig",
    "VRAMDecision",
    "VRAMResourceGuard",
    "ChunkedCountsBuilder",
    "append_vram_decision_record",
]
