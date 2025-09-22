#!/usr/bin/env python3
"""CLI wrapper for locating checkpoints updated within a time window."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.logging import CheckpointQueryConfig, find_latest_checkpoints


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="List the latest checkpoints per Result_* directory within a time window.",
    )
    parser.add_argument("data_dir", type=Path, help="Directory containing Result_* subdirectories.")
    parser.add_argument(
        "--start",
        type=str,
        required=True,
        help="Start timestamp (ISO format, e.g. 2025-09-09T12:20:00).",
    )
    parser.add_argument(
        "--end",
        type=str,
        required=True,
        help="End timestamp (ISO format, e.g. 2025-09-10T00:00:00).",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="checkpoint_epoch_*.pth",
        help="Glob pattern used to locate checkpoint files (default: checkpoint_epoch_*.pth).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = CheckpointQueryConfig(
        data_dir=args.data_dir,
        start_time=datetime.fromisoformat(args.start),
        end_time=datetime.fromisoformat(args.end),
        pattern=args.pattern,
    )

    hits = find_latest_checkpoints(cfg)
    if not hits:
        print("No checkpoints matched the criteria.")
        return 0

    for hit in hits:
        rel_path = hit.path.relative_to(args.data_dir)
        print(f"{rel_path} (epoch={hit.epoch}, mtime={hit.modified_at.isoformat()})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
