"""Checkpoint discovery utilities used by training workflows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, List, Optional


@dataclass
class CheckpointInfo:
    """Metadata describing a checkpoint file."""

    path: Path
    epoch: int
    modified_at: datetime


@dataclass
class CheckpointQueryConfig:
    """Configuration for searching checkpoints in a data directory."""

    data_dir: Path
    start_time: datetime
    end_time: datetime
    pattern: str = "checkpoint_epoch_*.pth"


def _iter_result_dirs(data_dir: Path) -> Iterator[Path]:
    for path in data_dir.glob("Result_*"):
        if path.is_dir():
            yield path


def _pick_latest_checkpoint(result_dir: Path, pattern: str) -> Optional[CheckpointInfo]:
    latest_path: Optional[Path] = None
    latest_epoch = -1

    for path in result_dir.glob(pattern):
        name = path.stem  # e.g. checkpoint_epoch_12
        try:
            epoch = int(name.split("_")[-1])
        except ValueError:
            continue
        if epoch > latest_epoch:
            latest_epoch = epoch
            latest_path = path

    if latest_path is None:
        return None
    modified = datetime.fromtimestamp(latest_path.stat().st_mtime)
    return CheckpointInfo(path=latest_path, epoch=latest_epoch, modified_at=modified)


def find_latest_checkpoints(config: CheckpointQueryConfig) -> List[CheckpointInfo]:
    """Return checkpoints modified within the supplied time window."""

    if not config.data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {config.data_dir}")

    hits: List[CheckpointInfo] = []
    for result_dir in _iter_result_dirs(config.data_dir):
        checkpoint = _pick_latest_checkpoint(result_dir, config.pattern)
        if checkpoint is None:
            continue
        if config.start_time <= checkpoint.modified_at <= config.end_time:
            hits.append(checkpoint)
    return hits


__all__ = [
    "CheckpointQueryConfig",
    "CheckpointInfo",
    "find_latest_checkpoints",
]
