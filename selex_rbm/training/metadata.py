"""Training metadata persistence helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch

from selex_rbm.config import TrainingConfig, write_toml_config

__all__ = ["persist_run_metadata"]


def _git_metadata(repo_dir: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=repo_dir,
        ).stdout.strip()
        meta["git_revision"] = rev
        status = subprocess.run(
            ["git", "status", "--short"],
            check=True,
            capture_output=True,
            text=True,
            cwd=repo_dir,
        ).stdout.strip()
        meta["git_dirty"] = bool(status)
    except (subprocess.CalledProcessError, FileNotFoundError):
        meta["git_revision"] = None
        meta["git_dirty"] = None
    return meta


def persist_run_metadata(output_dir: Path, config: TrainingConfig, device: str) -> None:
    """Persist resolved configuration and environment metadata for a training run."""

    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(config)
    write_toml_config(config_dict, output_dir / "config_resolved.toml")

    if config.runtime.config_path and config.runtime.save_config_copy:
        src = Path(config.runtime.config_path)
        if src.is_file():
            dst = output_dir / "config_input_snapshot.toml"
            if dst.resolve() != src.resolve():
                shutil.copy(src, dst)

    repo_dir = Path(__file__).resolve().parent.parent
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "command": sys.argv,
        "python_version": sys.version,
        "torch_version": getattr(torch, "__version__", None),
        "config_input_path": config.runtime.config_path,
        "working_directory": str(Path.cwd()),
    }
    metadata.update(_git_metadata(repo_dir))

    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)
