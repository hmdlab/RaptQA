"""Reporting utilities for QUBO runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from .solvers import QuboSolution


@dataclass
class SummaryLogger:
    path: Path
    lines: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        print(message)
        self.lines.append(message)

    def extend(self, messages: Iterable[str]) -> None:
        for msg in messages:
            self.log(msg)

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def write_metadata(
    path: Path,
    *,
    checkpoint_path: Path,
    config_dict: dict,
    solutions: Sequence[QuboSolution],
    struct_summary: Optional[Mapping[str, object]] = None,
) -> None:
    metadata = {
        "checkpoint": str(checkpoint_path),
        "config": config_dict,
        "num_solutions": len(solutions),
    }
    if struct_summary:
        metadata["struct_summary"] = dict(struct_summary)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))


__all__ = ["SummaryLogger", "write_metadata"]
