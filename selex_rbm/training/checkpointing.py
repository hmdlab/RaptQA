"""Checkpoint management helpers for SELEX RBM training."""

from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from selex_rbm.serialization import load_tensor_payload

__all__ = ["CheckpointManager"]


class CheckpointManager:
    """Manage saving and loading training checkpoints."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_path(self, epoch: int) -> Path:
        return self.output_dir / f"checkpoint_epoch_{epoch}.pth"

    def _pattern(self) -> str:
        return str(self.output_dir / "checkpoint_epoch_*.pth")

    def latest(self) -> Optional[Tuple[int, Path]]:
        matches = glob.glob(self._pattern())
        epochs: List[Tuple[int, Path]] = []
        for ckpt in matches:
            match = re.search(r"checkpoint_epoch_(\d+)\.pth", Path(ckpt).name)
            if match:
                epochs.append((int(match.group(1)), Path(ckpt)))
        if not epochs:
            return None
        epochs.sort(key=lambda item: item[0])
        return epochs[-1]

    def load_latest(self, device: torch.device) -> Optional[Dict[str, Any]]:
        latest = self.latest()
        if not latest:
            return None
        epoch, path = latest
        checkpoint = load_tensor_payload(path, map_location=device)
        checkpoint["epoch"] = epoch
        checkpoint["checkpoint_path"] = str(path)
        return checkpoint

    def save(
        self,
        epoch: int,
        model_state: Dict[str, Any],
        optimizer_state: Dict[str, Any],
        scheduler_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        payload = {
            "epoch": epoch,
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer_state,
        }
        if scheduler_state is not None:
            payload["scheduler_state_dict"] = scheduler_state
        path = self.checkpoint_path(epoch)
        torch.save(payload, str(path))
        print(f"[INFO] Saved checkpoint to {path}")
        return path
