"""Context containers for structural feature preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from selex_rbm.config import StructFeatureConfig


@dataclass
class StructFeatureBuildContext:
    """Runtime context shared across structural feature builders."""

    config: StructFeatureConfig
    command_runner: Any
    cache_root: Path
    tool_versions: Dict[str, str] = field(default_factory=dict)
    sequence_length: int = 0
    num_sequences: int = 0
    input_files: Optional[Sequence[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cache_root = Path(self.cache_root)
        self.tool_versions = dict(self.tool_versions) if self.tool_versions else {}
        if self.input_files is not None:
            self.input_files = list(self.input_files)
        self.metadata = dict(self.metadata) if self.metadata else {}


__all__ = ["StructFeatureBuildContext"]
