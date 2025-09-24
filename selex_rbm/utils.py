"""Utility helpers for SELEX RBM scripts."""

from __future__ import annotations

import random
from typing import Optional, Tuple

import numpy as np
import torch


def init_seed(seed: int = 1234) -> None:
    """Seed PRNGs for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def pick_free_gpu() -> str:
    """Return the CUDA device with the most free memory, or CPU if none available."""
    if not torch.cuda.is_available():
        return "cpu"
    try:
        device_count = torch.cuda.device_count()
        best_device = None
        best_free_mem = 0
        for i in range(device_count):
            free_mem, _ = torch.cuda.mem_get_info(i)
            if free_mem > best_free_mem:
                best_free_mem = free_mem
                best_device = i
        if best_device is None:
            return "cuda:0"
        return f"cuda:{best_device}"
    except RuntimeError:
        return "cuda:0"


def normalise_device(device_str: Optional[str]) -> Tuple[str, Optional[str]]:
    """Canonicalise CUDA device strings against the currently visible devices.

    Returns a tuple of the resolved device string and the original value when a
    remap was required (``None`` otherwise). CPU devices are returned unchanged.
    """

    if device_str is None:
        return "", None

    try:
        device = torch.device(device_str)
    except (RuntimeError, TypeError):  # pragma: no cover - mirrors torch semantics
        return device_str, None

    if device.type != "cuda":
        return device_str, None

    if not torch.cuda.is_available():
        return device_str, None

    index = device.index
    if index is None:
        return device_str, None

    try:
        visible_count = torch.cuda.device_count()
    except RuntimeError:
        return device_str, None

    if visible_count <= 0 or index < visible_count:
        return device_str, None

    remapped_index = visible_count - 1
    remapped = f"cuda:{remapped_index}"
    return remapped, device_str


__all__ = ["init_seed", "pick_free_gpu", "normalise_device"]
