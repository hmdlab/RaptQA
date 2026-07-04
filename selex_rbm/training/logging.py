"""Structured experiment logging utilities for SELEX RBM training."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = ["ExperimentLogger"]


class ExperimentLogger:
    """Lightweight structured logger that persists metrics to JSONL."""

    def __init__(self, root_dir: Path, filename: str = "metrics.jsonl") -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.root_dir / filename
        self._fp = open(self.path, "a", encoding="utf-8")
        self.history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def log(
        self,
        phase: str,
        *,
        epoch: int,
        step: Optional[int] = None,
        split: Optional[str] = None,
        metrics: Dict[str, Any],
        **extra: Any,
    ) -> None:
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "epoch": epoch,
        }
        if step is not None:
            record["step"] = step
        if split is not None:
            record["split"] = split
        if extra:
            record.update(extra)
        record["metrics"] = metrics
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fp.flush()

        history_entry: Dict[str, Any] = {"epoch": epoch}
        if split is not None:
            history_entry["split"] = split
        history_entry.update(metrics)
        self.history[phase].append(history_entry)

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __del__(self) -> None:  # pragma: no cover - guard close on GC
        try:
            self.close()
        except Exception:
            pass
