"""Utility to append SingleBeta summary snippets to performance notes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


def append_summary_to_notes(*, doc_path: Path, summary_path: Path, heading: str) -> None:
    """Append a Markdown summary snippet to the performance notes document."""

    doc_path.parent.mkdir(parents=True, exist_ok=True)
    existing = doc_path.read_text(encoding="utf-8") if doc_path.exists() else ""

    summary_content = summary_path.read_text(encoding="utf-8")
    delimiter = "\n" if existing.endswith("\n") or not existing else "\n\n"

    compiled = existing + delimiter + f"## {heading}\n\n" + summary_content.strip() + "\n"
    doc_path.write_text(compiled, encoding="utf-8")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doc_path", type=Path, help="Path to docs/performance_notes.md")
    parser.add_argument("summary_path", type=Path, help="Markdown summary to append")
    parser.add_argument(
        "--heading",
        default="SingleBeta Summary",
        help="Heading to prepend before the summary snippet",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    append_summary_to_notes(
        doc_path=args.doc_path,
        summary_path=args.summary_path,
        heading=args.heading,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
