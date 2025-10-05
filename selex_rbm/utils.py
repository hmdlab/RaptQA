"""Utility helpers for SELEX RBM scripts."""

from __future__ import annotations

import os
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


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



def strip_gap_characters(sequence: str) -> str:
    """Remove gap tokens from RNA sequences produced by downstream tooling."""

    return sequence.replace('-', '')


_MEMORY_DEBUG_FLAG = os.getenv("SELEX_RBM_MEMORY_DEBUG", "").strip()
_MEMORY_STATE: Dict[str, Tuple[int, int]] = {}


def memory_debug_enabled() -> bool:
    """Return True when CUDA memory logging is enabled via env flag."""

    return bool(_MEMORY_DEBUG_FLAG)


def _format_bytes(num_bytes: int) -> str:
    sign = "-" if num_bytes < 0 else ""
    value = float(abs(num_bytes))
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{sign}{value} {unit}"
            return f"{sign}{value:.2f} {unit}"
        value /= 1024
    return f"{sign}{value:.2f} TiB"


def tensor_nbytes(tensor: torch.Tensor) -> int:
    """Return the number of bytes occupied by a tensor (host or device)."""

    return tensor.element_size() * tensor.numel()


def format_bytes(num_bytes: int) -> str:
    """Public helper for rendering byte counts."""

    return _format_bytes(num_bytes)


def log_cuda_memory(stage: str, device: torch.device, *, extra: Optional[str] = None) -> None:
    """Emit CUDA memory statistics when debugging is enabled."""

    if not memory_debug_enabled():
        return
    if device.type != "cuda" or not torch.cuda.is_available():
        return

    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device=device)
    reserved = torch.cuda.memory_reserved(device=device)
    key = str(device)
    prev_alloc, prev_reserved = _MEMORY_STATE.get(key, (0, 0))
    delta_alloc = allocated - prev_alloc
    delta_reserved = reserved - prev_reserved
    _MEMORY_STATE[key] = (allocated, reserved)

    message = (
        f"[MEM][{stage}] alloc={_format_bytes(allocated)} (Δ{_format_bytes(delta_alloc)}), "
        f"reserved={_format_bytes(reserved)} (Δ{_format_bytes(delta_reserved)})"
    )
    if extra:
        message += f" | {extra}"
    print(message)


def random_one_hot_sequences(
    num_sequences: int,
    sequence_length: int,
    alphabet_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    flatten: bool = True,
) -> torch.Tensor:
    """Sample random one-hot sequences in a shared helper.

    Parameters
    ----------
    num_sequences:
        Number of sequences to draw.
    sequence_length:
        Length of each categorical sequence.
    alphabet_size:
        Cardinality of the categorical alphabet.
    device:
        Torch device used for the sampled tensors.
    dtype:
        Floating dtype for the returned one-hot matrix (default: float32).
    flatten:
        When ``True`` (default) the result is flattened to ``(N, D * Q)``;
        otherwise ``(N, D, Q)`` is returned.
    """

    indices = torch.randint(0, alphabet_size, (num_sequences, sequence_length), device=device)
    one_hot = F.one_hot(indices, num_classes=alphabet_size).to(dtype)
    if flatten:
        return one_hot.view(num_sequences, sequence_length * alphabet_size)
    return one_hot


__all__ = [
    "init_seed",
    "pick_free_gpu",
    "normalise_device",
    "memory_debug_enabled",
    "tensor_nbytes",
    "format_bytes",
    "log_cuda_memory",
    "random_one_hot_sequences",
    "strip_gap_characters",
]
