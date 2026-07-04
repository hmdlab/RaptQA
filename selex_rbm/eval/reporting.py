"""Reporting helpers for SELEX RBM evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence


@dataclass
class EvalReporter:
    """Collects log lines and writes them to a summary file."""

    summary_path: Path
    lines: List[str] = field(default_factory=list)

    def log(self, message: str = "") -> None:
        print(message)
        self.lines.append(message)

    def log_block(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.log(line)

    def log_table(self, title: str, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        self.log("")
        self.log(title)
        self.log("-" * len(title))
        col_widths = [
            max(len(str(header)), *(len(str(row[idx])) for row in rows if idx < len(row)))
            for idx, header in enumerate(headers)
        ]
        header_line = " | ".join(
            str(header).ljust(col_widths[idx]) for idx, header in enumerate(headers)
        )
        separator = "-+-".join("-" * width for width in col_widths)
        self.log(header_line)
        self.log(separator)
        for row in rows:
            row_line = " | ".join(
                (str(row[idx]) if idx < len(row) else "").ljust(col_widths[idx])
                for idx in range(len(headers))
            )
            self.log(row_line)
        self.log("")

    def flush(self) -> None:
        if not self.summary_path.parent.exists():
            self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(self.lines)
        self.summary_path.write_text(content + "\n", encoding="utf-8")
