"""Utilities for managing training artifact directories and file paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

PathLike = Union[str, Path]


@dataclass(frozen=True)
class ArtifactManager:
    """Provide convenience helpers for creating artifact directories and paths."""

    base_dir: Path

    def __post_init__(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_path(cls, base_dir: PathLike) -> "ArtifactManager":
        return cls(Path(base_dir))

    def subdir(self, *parts: str, exist_ok: bool = True) -> Path:
        path = self.base_dir.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=exist_ok)
        return path

    def path(self, *parts: str) -> Path:
        return self.base_dir.joinpath(*parts)

    def ensure(self, path: PathLike) -> Path:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        return path_obj


__all__ = ["ArtifactManager"]
