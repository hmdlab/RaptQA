"""Backward compatible shim for the legacy find-checkpoints script."""

from __future__ import annotations

from selex_rbm.legacy._compat import warn_legacy_module

from datetime import datetime
from pathlib import Path

from selex_rbm.logging.checkpoints import (
    CheckpointInfo,
    CheckpointQueryConfig,
    find_latest_checkpoints,
)

__all__ = [
    "CheckpointQueryConfig",
    "CheckpointInfo",
    "find_latest_checkpoints",
]

warn_legacy_module(__name__)


def main() -> None:
    """Legacy entry point retained for compatibility."""

    start = datetime(2025, 9, 9, 12, 20, 0)
    end = datetime(2026, 7, 27, 13, 0, 0)
    data_dir = Path("./RAPT4")
    hits = find_latest_checkpoints(
        CheckpointQueryConfig(
            data_dir=data_dir,
            start_time=start,
            end_time=end,
        )
    )
    for hit in hits:
        rel_dir = hit.path.parent.relative_to(data_dir)
        print(f'# DATA_DIR = Path("./{data_dir.name}")')
        print(f'# CKPT_DIR = DATA_DIR / Path("{rel_dir}")')
        print(f"# EPOCH: int = {hit.epoch}")
        print("#" * 30)
