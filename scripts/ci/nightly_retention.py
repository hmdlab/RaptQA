"""Utility to audit and prune nightly CPU regression artefacts."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List


DATE_FORMAT = "%Y%m%d"


def _iter_nightly_dirs(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return (child for child in root.iterdir() if child.is_dir())


def _parse_date(name: str) -> datetime | None:
    try:
        return datetime.strptime(name, DATE_FORMAT)
    except ValueError:
        return None


def collect_expired(
    root: Path, *, retention_days: int, today: datetime | None = None
) -> List[Path]:
    if retention_days <= 0:
        raise ValueError("retention_days must be positive")

    # Normalise "today" to a date boundary so retention is computed using
    # whole days, not time-of-day. This prevents directories stamped with the
    # threshold day (e.g., 20250925) from being treated as expired simply
    # because the current time is later in the day.
    today = today or datetime.utcnow()
    if isinstance(today, datetime):
        today = datetime.strptime(today.strftime(DATE_FORMAT), DATE_FORMAT)
    threshold = today - timedelta(days=retention_days)
    expired: List[Path] = []
    for directory in _iter_nightly_dirs(root):
        name = directory.name
        parsed = _parse_date(name.split("_", 1)[0])
        if parsed is None:
            continue
        if parsed < threshold:
            expired.append(directory)
    expired.sort()
    return expired


def _delete_directories(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.is_dir():
            for child in path.rglob("*"):
                if child.is_file() or child.is_symlink():
                    child.unlink(missing_ok=True)
            for child in sorted(
                path.glob("**/*"), key=lambda p: len(p.parts), reverse=True
            ):
                if child.is_dir():
                    child.rmdir()
            path.rmdir()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit/prune nightly artefact retention")
    parser.add_argument(
        "root",
        nargs="?",
        default="artifacts/nightly",
        help="Path to nightly artefacts root (default: artifacts/nightly)",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=14,
        help="Number of days to retain nightly directories (default: 14)",
    )
    parser.add_argument(
        "--today",
        type=str,
        help="Override today's date (YYYYMMDD) for deterministic audits.",
    )
    parser.add_argument("--apply", action="store_true", help="Delete expired directories")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary instead of human-readable output",
    )

    args = parser.parse_args(argv)
    root = Path(args.root)

    today_override = None
    if args.today:
        try:
            today_override = datetime.strptime(args.today, DATE_FORMAT)
        except ValueError as exc:
            parser.error(f"Invalid --today value ({args.today}): {exc}")
    try:
        expired = collect_expired(
            root,
            retention_days=args.retention_days,
            today=today_override,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.apply:
        _delete_directories(expired)

    summary = {
        "root": str(root),
        "retention_days": args.retention_days,
        "deleted": [str(path) for path in expired] if args.apply else [],
        "candidates": [str(path) for path in expired],
        "apply": args.apply,
    }

    if args.json:
        json.dump(summary, sys.stdout)
        sys.stdout.write("\n")
    else:
        if not root.exists():
            print(f"[WARN] Nightly artefact root not found: {root}")
        if expired:
            action = "Deleted" if args.apply else "Expired"
            for path in expired:
                print(f"{action}: {path}")
        else:
            print("No expired nightly artefacts found.")

        if not args.apply and expired:
            print("--apply to remove the above directories.")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
