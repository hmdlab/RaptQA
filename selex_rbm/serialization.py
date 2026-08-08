"""Restricted PyTorch deserialization helpers for tensor-only artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def load_tensor_payload(
    path: str | Path,
    *,
    map_location: Any = None,
) -> Any:
    """Load a tensor-only artifact without permitting arbitrary Python globals."""

    return torch.load(path, map_location=map_location, weights_only=True)


__all__ = ["load_tensor_payload"]
