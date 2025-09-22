"""Utility helpers for SELEX RBM scripts."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict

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


__all__ = ["init_seed", "pick_free_gpu"]

