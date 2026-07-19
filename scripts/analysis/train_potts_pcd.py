#!/usr/bin/env python3
"""Train a multi-β Potts DCA model using Persistent Contrastive Divergence.

This script is designed to produce a fair comparison with the multi-β RBM
by matching the learning algorithm (PCD) and regularisation scheme, leaving
only the model structure (pairwise vs hidden-unit mediated interactions) as
the variable under test.

Usage:
    python train_potts_pcd.py \
        --dataset RAPT3 \
        --data-dir selex_data/RAPT3/processed/counts \
        --split-json selex_data/RAPT3/metadata/split_info.json \
        --seed 123 \
        --output-dir runs/potts_pcd/rapt3_seed123
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec
from selex_rbm.data import RnaSeqBetaDataset, load_or_prepare_split
from selex_rbm.utils import random_one_hot_sequences


@dataclass(frozen=True)
class PottsPCDConfig:
    dataset: str = "RAPT3"
    data_dir: str = ""
    split_json: str = ""
    seed: int = 123
    device: str = "cuda"

    # Model
    include_g_fields: bool = True
    include_g_couplings: bool = False

    # Sampling. ``legacy_uniform`` preserves the historical unweighted loader;
    # publication runs can explicitly select read-count-weighted sampling.
    sampling_strategy: str = "legacy_uniform"

    # Training — matched to RBM defaults
    epochs: int = 20000
    batch_size: int = 65536
    lr: float = 1e-4
    cd_steps: int = 2
    l2_lambda: float = 1e-3  # Comparable to RBM l1_square_lambda
    log_interval: int = 500
    checkpoint_interval: int = 5000

    output_dir: str = ""


SAMPLING_STRATEGIES = ("legacy_uniform", "count_weighted")
_CHECKPOINT_GLOB = "checkpoint_epoch_*.pth"
_LOCK_FILENAME = ".train.lock"
_LAUNCHER_LOG_FILENAME = "train.log"
_CODE_DEPENDENCIES = (
    Path(__file__).resolve(),
    _PROJECT_ROOT / "selex_rbm/baselines/potts_dca.py",
    _PROJECT_ROOT / "selex_rbm/models.py",
    _PROJECT_ROOT / "selex_rbm/data/__init__.py",
    _PROJECT_ROOT / "selex_rbm/data/shared.py",
    _PROJECT_ROOT / "selex_rbm/utils.py",
)


def _validate_config(cfg: PottsPCDConfig) -> None:
    if cfg.sampling_strategy not in SAMPLING_STRATEGIES:
        raise ValueError(
            f"Unsupported sampling_strategy={cfg.sampling_strategy!r}; "
            f"choose one of {SAMPLING_STRATEGIES}"
        )
    positive_integers = {
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "cd_steps": cfg.cd_steps,
        "log_interval": cfg.log_interval,
        "checkpoint_interval": cfg.checkpoint_interval,
    }
    invalid_integers = {name: value for name, value in positive_integers.items() if value <= 0}
    if invalid_integers:
        raise ValueError(
            "Training integer parameters must be positive: "
            + json.dumps(invalid_integers, sort_keys=True)
        )
    if not math.isfinite(cfg.lr) or cfg.lr <= 0:
        raise ValueError(f"lr must be finite and positive, found {cfg.lr!r}")
    if not math.isfinite(cfg.l2_lambda) or cfg.l2_lambda < 0:
        raise ValueError(f"l2_lambda must be finite and non-negative, found {cfg.l2_lambda!r}")
    for name, value in {
        "dataset": cfg.dataset,
        "data_dir": cfg.data_dir,
        "split_json": cfg.split_json,
        "output_dir": cfg.output_dir,
        "device": cfg.device,
    }.items():
        if not str(value).strip():
            raise ValueError(f"{name} must not be empty")


@contextmanager
def _exclusive_run_lock(out_dir: Path) -> Iterator[None]:
    """Hold an OS-managed exclusive lock for one training output directory.

    The lock file intentionally remains on disk. ``flock`` is released by the
    kernel when the process exits, including SIGKILL, so a stale file never
    prevents a legitimate resume.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / _LOCK_FILENAME
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            holder = handle.read().strip() or "unknown holder"
            raise RuntimeError(f"Training output is already locked: {out_dir} ({holder})") from exc

        holder_payload = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(holder_payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve a requested device without silently changing CUDA to CPU."""
    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid device {requested!r}") from exc

    if device.type != "cuda":
        return device
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} was requested, but CUDA is unavailable")

    index = torch.cuda.current_device() if device.index is None else device.index
    if index < 0 or index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device index {index} is unavailable; visible device count="
            f"{torch.cuda.device_count()}"
        )
    # Force device initialisation now so a bad assignment fails before artifacts
    # are written.
    torch.cuda.get_device_properties(index)
    return torch.device("cuda", index)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _git_metadata() -> dict[str, Any]:
    def _run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT), *args],
            check=False,
            capture_output=True,
            text=True,
        )

    revision = _run("rev-parse", "HEAD")
    status = _run("status", "--porcelain", "--untracked-files=normal")
    return {
        "revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _build_provenance(cfg: PottsPCDConfig, device: torch.device) -> dict[str, Any]:
    data_dir = Path(cfg.data_dir).resolve()
    split_path = Path(cfg.split_json).resolve()
    data_files = sorted(data_dir.glob("*.csv"))
    if not data_files:
        raise FileNotFoundError(f"No CSV files found for provenance in {data_dir}")
    if not split_path.is_file():
        raise FileNotFoundError(f"Split JSON does not exist: {split_path}")

    file_records: list[dict[str, Any]] = []
    combined = hashlib.sha256()
    for path in data_files:
        digest = _sha256(path)
        stat = path.stat()
        record = {
            "path": str(path),
            "size_bytes": stat.st_size,
            "sha256": digest,
        }
        file_records.append(record)
        combined.update(path.name.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\n")

    device_payload: dict[str, Any] = {
        "requested": cfg.device,
        "resolved": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        device_payload.update(
            {
                "name": props.name,
                "total_memory_bytes": props.total_memory,
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )

    script_path = Path(__file__).resolve()
    code_records: list[dict[str, Any]] = []
    code_combined = hashlib.sha256()
    for path in _CODE_DEPENDENCIES:
        if not path.is_file():
            raise FileNotFoundError(f"Training dependency does not exist: {path}")
        relative_path = str(path.relative_to(_PROJECT_ROOT))
        digest = _sha256(path)
        code_records.append({"path": relative_path, "sha256": digest})
        code_combined.update(relative_path.encode("utf-8"))
        code_combined.update(b"\0")
        code_combined.update(digest.encode("ascii"))
        code_combined.update(b"\n")
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": cfg.dataset,
        "data": {
            "directory": str(data_dir),
            "combined_sha256": combined.hexdigest(),
            "files": file_records,
        },
        "split": {
            "path": str(split_path),
            "size_bytes": split_path.stat().st_size,
            "sha256": _sha256(split_path),
        },
        "script": {"path": str(script_path), "sha256": _sha256(script_path)},
        "code": {
            "combined_sha256": code_combined.hexdigest(),
            "files": code_records,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": device_payload,
        },
        "git": _git_metadata(),
    }


def _config_mismatches(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    keys = sorted(set(expected) | set(actual))
    return {
        key: {"expected": expected.get(key), "found": actual.get(key)}
        for key in keys
        if expected.get(key) != actual.get(key)
    }


def _assert_config_matches(config_path: Path, cfg: PottsPCDConfig) -> None:
    try:
        existing = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read existing configuration: {config_path}") from exc
    expected = asdict(cfg)
    mismatches = _config_mismatches(expected, existing)
    if mismatches:
        raise RuntimeError(
            "Existing output configuration does not match this run:\n"
            + json.dumps(mismatches, indent=2, sort_keys=True)
        )


def _assert_resume_provenance_matches(
    stored: Mapping[str, Any], current: Mapping[str, Any]
) -> None:
    checks = {
        "data.combined_sha256": (
            stored.get("data", {}).get("combined_sha256"),
            current.get("data", {}).get("combined_sha256"),
        ),
        "split.sha256": (
            stored.get("split", {}).get("sha256"),
            current.get("split", {}).get("sha256"),
        ),
        "script.sha256": (
            stored.get("script", {}).get("sha256"),
            current.get("script", {}).get("sha256"),
        ),
        "code.combined_sha256": (
            stored.get("code", {}).get("combined_sha256"),
            current.get("code", {}).get("combined_sha256"),
        ),
        "git.revision": (
            stored.get("git", {}).get("revision"),
            current.get("git", {}).get("revision"),
        ),
        "environment.torch": (
            stored.get("environment", {}).get("torch"),
            current.get("environment", {}).get("torch"),
        ),
        "environment.python": (
            stored.get("environment", {}).get("python"),
            current.get("environment", {}).get("python"),
        ),
        "environment.numpy": (
            stored.get("environment", {}).get("numpy"),
            current.get("environment", {}).get("numpy"),
        ),
        "environment.torch_cuda": (
            stored.get("environment", {}).get("torch_cuda"),
            current.get("environment", {}).get("torch_cuda"),
        ),
        "environment.device.name": (
            stored.get("environment", {}).get("device", {}).get("name"),
            current.get("environment", {}).get("device", {}).get("name"),
        ),
        "environment.device.compute_capability": (
            stored.get("environment", {}).get("device", {}).get("compute_capability"),
            current.get("environment", {}).get("device", {}).get("compute_capability"),
        ),
    }
    mismatches = {
        name: {"stored": old, "current": new} for name, (old, new) in checks.items() if old != new
    }
    if mismatches:
        raise RuntimeError(
            "Cannot resume because run provenance changed:\n"
            + json.dumps(mismatches, indent=2, sort_keys=True)
        )


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    np_state = np.random.get_state()
    payload: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": np_state[0],
            "state": torch.from_numpy(np_state[1].copy()),
            "position": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        payload["torch_cuda"] = torch.cuda.get_rng_state(device).cpu()
    return payload


def _restore_rng_state(payload: Mapping[str, Any], device: torch.device) -> None:
    required = {"python", "numpy", "torch_cpu"}
    missing = sorted(required - set(payload))
    if missing:
        raise RuntimeError(f"Checkpoint RNG state is incomplete: missing {missing}")
    random.setstate(payload["python"])
    np_payload = payload["numpy"]
    np.random.set_state(
        (
            str(np_payload["bit_generator"]),
            np_payload["state"].cpu().numpy(),
            int(np_payload["position"]),
            int(np_payload["has_gauss"]),
            float(np_payload["cached_gaussian"]),
        )
    )
    torch.set_rng_state(payload["torch_cpu"].cpu())
    if device.type == "cuda":
        if "torch_cuda" not in payload:
            raise RuntimeError("Checkpoint lacks CUDA RNG state required for CUDA resume")
        torch.cuda.set_rng_state(payload["torch_cuda"].cpu(), device)


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(dict(payload), tmp_path)
    os.replace(tmp_path, path)


def _checkpoint_epoch(path: Path) -> int:
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid checkpoint filename: {path.name}") from exc


def _latest_checkpoint(out_dir: Path) -> Path | None:
    checkpoints = list(out_dir.glob(_CHECKPOINT_GLOB))
    return max(checkpoints, key=_checkpoint_epoch) if checkpoints else None


def _write_metric(metrics_path: Path, record: Mapping[str, Any]) -> None:
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _truncate_metrics_for_resume(metrics_path: Path, start_epoch: int) -> None:
    if not metrics_path.exists():
        raise RuntimeError(
            f"Cannot resume epoch {start_epoch}: metrics JSONL is missing: {metrics_path}"
        )
    retained: dict[int, Mapping[str, Any]] = {}
    for line_number, line in enumerate(metrics_path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
            epoch = int(record["epoch"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            if set(retained) == set(range(start_epoch)):
                break
            raise RuntimeError(f"Invalid metrics JSONL at {metrics_path}:{line_number}") from exc
        if epoch < start_epoch:
            if epoch in retained:
                raise RuntimeError(f"Duplicate epoch {epoch} in metrics JSONL: {metrics_path}")
            retained[epoch] = record
    expected_epochs = set(range(start_epoch))
    if set(retained) != expected_epochs:
        raise RuntimeError(
            f"Metrics JSONL is incomplete before resume: expected epochs "
            f"0..{start_epoch - 1}, found {sorted(retained)}"
        )
    content = "\n".join(json.dumps(retained[epoch], sort_keys=True) for epoch in range(start_epoch))
    if content:
        content += "\n"
    tmp_path = metrics_path.with_name(f".{metrics_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, metrics_path)


class _TensorizedWeightedBatcher:
    """Draw count-weighted batches from pre-stacked CPU tensors.

    The draw deliberately mirrors the former ``DataLoader`` plus
    ``WeightedRandomSampler`` path.  In particular, each new iterator consumes
    the otherwise-unused DataLoader base seed before calling
    :func:`torch.multinomial`.  This preserves both sampled subset positions and
    the global torch RNG trajectory for a fixed state while avoiding Python
    ``Dataset.__getitem__`` and default-collate work on every sampled record.
    """

    def __init__(
        self,
        onehot: torch.Tensor,
        beta_idx: torch.Tensor,
        weights: torch.Tensor,
        *,
        batch_size: int,
    ) -> None:
        if onehot.device.type != "cpu" or beta_idx.device.type != "cpu":
            raise ValueError("Tensorized weighted batches must be backed by CPU tensors")
        if onehot.ndim < 2:
            raise ValueError(f"onehot records must have at least two dimensions: {onehot.shape}")
        if beta_idx.ndim != 1 or weights.ndim != 1:
            raise ValueError("beta indices and sampling weights must be vectors")
        if onehot.size(0) != beta_idx.numel() or onehot.size(0) != weights.numel():
            raise ValueError("Tensorized training records have inconsistent leading dimensions")
        if onehot.size(0) == 0:
            raise ValueError("Training split is empty")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, found {batch_size}")

        weights = weights.to(device="cpu", dtype=torch.float64).contiguous()
        if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(
                "Read-count sampling weights must be finite, non-negative, and non-zero"
            )

        self.onehot = onehot.contiguous()
        self.beta_idx = beta_idx.to(device="cpu", dtype=torch.long).contiguous()
        self.weights = weights
        self.batch_size = batch_size
        # Preserve the production RBM convention: one additional full batch is
        # drawn even when the split size is exactly divisible by batch_size.
        self.num_samples = (onehot.size(0) // batch_size + 1) * batch_size

    def __len__(self) -> int:
        return self.num_samples // self.batch_size

    def _draw_subset_positions(self) -> torch.Tensor:
        # _BaseDataLoaderIter draws this seed even for num_workers=0.  Retaining
        # the draw makes this sampler a drop-in RNG-compatible replacement.
        torch.empty((), dtype=torch.int64).random_(generator=None).item()
        return torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=True,
            generator=None,
        )

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        sampled_positions = self._draw_subset_positions()
        for positions in sampled_positions.split(self.batch_size):
            yield (
                self.onehot.index_select(0, positions),
                self.beta_idx.index_select(0, positions),
            )


def _build_tensorized_weighted_batcher(
    dataset: RnaSeqBetaDataset,
    train_indices: list[int],
    *,
    batch_size: int,
) -> _TensorizedWeightedBatcher:
    if not train_indices:
        raise ValueError("Training split is empty")

    get_record = getattr(dataset, "get_full_record", dataset.__getitem__)
    weights = torch.tensor(
        [float(get_record(index)[2]) for index in train_indices],
        dtype=torch.float64,
    )

    # RnaSeqBetaDataset already owns canonical stacked CPU tensors.  Index them
    # once at setup instead of materialising Python records every epoch.  The
    # fallback keeps this seam usable by compatible Dataset implementations.
    if hasattr(dataset, "onehot_cpu") and hasattr(dataset, "bidx_cpu"):
        index_tensor = torch.tensor(train_indices, dtype=torch.long)
        onehot = dataset.onehot_cpu.index_select(0, index_tensor)
        beta_idx = dataset.bidx_cpu.index_select(0, index_tensor)
    else:
        records = [get_record(index) for index in train_indices]
        onehot = torch.stack([record[0] for record in records])
        beta_idx = torch.tensor([record[1] for record in records], dtype=torch.long)

    return _TensorizedWeightedBatcher(
        onehot,
        beta_idx,
        weights,
        batch_size=batch_size,
    )


def load_data(cfg: PottsPCDConfig):
    """Load SELEX data and return training batches plus a test DataLoader."""
    if cfg.sampling_strategy not in SAMPLING_STRATEGIES:
        raise ValueError(
            f"Unsupported sampling_strategy={cfg.sampling_strategy!r}; "
            f"choose one of {SAMPLING_STRATEGIES}"
        )
    ds = RnaSeqBetaDataset(cfg.data_dir)
    D = ds.D
    Q = ds.Q
    num_betas = ds.num_betas

    split = load_or_prepare_split(
        ds,
        cfg.split_json,
        test_fraction=0.1,
        random_seed=1234,
    )
    train_indices = split.train_indices
    test_indices = split.test_indices

    train_subset = torch.utils.data.Subset(ds, train_indices)
    if cfg.sampling_strategy == "legacy_uniform":
        train_loader = torch.utils.data.DataLoader(
            train_subset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
        )
    else:
        train_loader = _build_tensorized_weighted_batcher(
            ds,
            train_indices,
            batch_size=cfg.batch_size,
        )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, test_indices),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader, D, Q, num_betas


def _assert_beta_values_valid(beta_values: torch.Tensor) -> None:
    values = beta_values.detach()
    if values.ndim != 1 or values.numel() == 0:
        raise RuntimeError(f"beta schedule must be a non-empty vector, found {tuple(values.shape)}")
    if not bool(torch.isfinite(values).all().item()):
        raise RuntimeError("beta schedule contains non-finite values")
    if values.numel() > 1 and not bool((values[1:] > values[:-1]).all().item()):
        raise RuntimeError("beta schedule must be strictly increasing")


def _assert_model_state_valid(model: MultiBetaPottsDCA) -> None:
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter.detach()).all().item()):
            raise RuntimeError(f"Model parameter {name!r} contains non-finite values")
    _assert_beta_values_valid(model.betas(device=next(model.parameters()).device))


def _assert_losses_finite(**losses: torch.Tensor) -> None:
    invalid = [
        name for name, value in losses.items() if not bool(torch.isfinite(value).all().item())
    ]
    if invalid:
        raise RuntimeError(f"Training loss contains non-finite values: {sorted(invalid)}")


def _mixed_beta_pcd_loss(
    model: MultiBetaPottsDCA,
    onehot: torch.Tensor,
    beta_idx: torch.Tensor,
    persistent: Mapping[int, torch.Tensor],
    *,
    cd_steps: int,
) -> torch.Tensor:
    """Advance active persistent chains and return the batch-mean CD loss.

    Rows remain grouped by beta so each result can be written back to the same
    prefix of its per-beta persistent buffer used by the historical loop.
    """
    data_chunks: list[torch.Tensor] = []
    chain_chunks: list[torch.Tensor] = []
    beta_chunks: list[torch.Tensor] = []
    buffer_layout: list[tuple[int, int]] = []

    for beta in beta_idx.unique(sorted=True):
        beta_int = int(beta.item())
        v_data = onehot[beta_idx == beta]
        n_chain = min(v_data.size(0), persistent[beta_int].size(0))
        if n_chain == 0:
            continue

        data_chunks.append(v_data[:n_chain])
        chain_chunks.append(persistent[beta_int][:n_chain])
        beta_chunks.append(
            torch.full(
                (n_chain,),
                beta_int,
                device=onehot.device,
                dtype=torch.long,
            )
        )
        buffer_layout.append((beta_int, n_chain))

    if not chain_chunks:
        raise RuntimeError("PCD batch contains no usable persistent chains")

    data_mixed = torch.cat(data_chunks, dim=0)
    chain_mixed = torch.cat(chain_chunks, dim=0)
    beta_mixed = torch.cat(beta_chunks, dim=0)

    # Gibbs transitions are row-independent, so mixing beta labels preserves the
    # product transition kernel and each persistent chain's semantics.  It does
    # change torch.multinomial call shapes, hence a fixed seed does not reproduce
    # the legacy per-beta RNG trajectory bit-for-bit.
    for _ in range(cd_steps):
        chain_mixed = model.gibbs_step(chain_mixed, beta_mixed)

    offset = 0
    for beta_int, n_chain in buffer_layout:
        persistent[beta_int][:n_chain] = chain_mixed[offset : offset + n_chain]
        offset += n_chain

    free_energy_data = model.free_energy(data_mixed, beta_mixed)
    free_energy_model = model.free_energy(chain_mixed.detach(), beta_mixed)
    return (free_energy_data - free_energy_model).sum() / float(onehot.size(0))


def _assert_persistent_tensor_one_hot(tensor: torch.Tensor, *, beta: int, D: int, Q: int) -> None:
    if tensor.ndim != 2 or tensor.size(1) != D * Q or tensor.size(0) <= 0:
        raise RuntimeError(
            f"Persistent chain beta={beta} has shape {tuple(tensor.shape)}; "
            f"expected (N, {D * Q}) with N>0"
        )
    if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Persistent chain beta={beta} contains non-finite values")
    if not bool(((tensor == 0) | (tensor == 1)).all().item()):
        raise RuntimeError(f"Persistent chain beta={beta} is not one-hot (values must be 0 or 1)")
    site_sums = tensor.reshape(tensor.size(0), D, Q).sum(dim=2)
    if not bool((site_sums == 1).all().item()):
        raise RuntimeError(f"Persistent chain beta={beta} is not one-hot at every position")


def _encode_persistent_state(
    persistent: Mapping[int, torch.Tensor], *, D: int, Q: int
) -> dict[int, torch.Tensor]:
    encoded: dict[int, torch.Tensor] = {}
    for beta, tensor in persistent.items():
        beta_int = int(beta)
        _assert_persistent_tensor_one_hot(tensor, beta=beta_int, D=D, Q=Q)
        # One-hot values are exactly 0/1, so uint8 is a lossless 4x reduction
        # relative to the float32 chains used during Gibbs sampling.
        encoded[beta_int] = tensor.detach().to(device="cpu", dtype=torch.uint8)
    return encoded


def _decode_persistent_state(
    persistent_state: Mapping[int, torch.Tensor], *, D: int, Q: int, device: torch.device
) -> dict[int, torch.Tensor]:
    decoded: dict[int, torch.Tensor] = {}
    for beta, tensor in persistent_state.items():
        beta_int = int(beta)
        _assert_persistent_tensor_one_hot(tensor, beta=beta_int, D=D, Q=Q)
        decoded[beta_int] = tensor.to(device=device, dtype=torch.float32)
    return decoded


def _checkpoint_payload(
    *,
    epoch: int,
    last_loss: float,
    model: MultiBetaPottsDCA,
    optimizer: torch.optim.Optimizer,
    persistent: Mapping[int, torch.Tensor],
    spec: PottsDCASpec,
    cfg: PottsPCDConfig,
    provenance: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "last_loss": last_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "persistent_state": _encode_persistent_state(persistent, D=spec.D, Q=spec.Q),
        "rng_state": _capture_rng_state(device),
        "spec": asdict(spec),
        "config": asdict(cfg),
        "provenance": dict(provenance),
    }


def _assert_nested_tensors_finite(value: Any, *, label: str) -> None:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all().item()):
            raise RuntimeError(f"{label} contains a non-finite tensor")
    elif isinstance(value, Mapping):
        for key, nested in value.items():
            _assert_nested_tensors_finite(nested, label=f"{label}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, nested in enumerate(value):
            _assert_nested_tensors_finite(nested, label=f"{label}[{index}]")


def _assert_checkpoint_payload_valid(
    checkpoint: Mapping[str, Any],
    *,
    cfg: PottsPCDConfig,
    spec: PottsDCASpec,
    provenance: Mapping[str, Any],
) -> None:
    required = {
        "epoch",
        "last_loss",
        "model_state_dict",
        "optimizer_state_dict",
        "persistent_state",
        "rng_state",
        "spec",
        "config",
        "provenance",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise RuntimeError(f"Checkpoint is not resumable; missing keys: {missing}")
    mismatches = _config_mismatches(asdict(cfg), checkpoint["config"])
    if mismatches:
        raise RuntimeError(
            "Checkpoint configuration mismatch:\n"
            + json.dumps(mismatches, indent=2, sort_keys=True)
        )
    if checkpoint["spec"] != asdict(spec):
        raise RuntimeError(
            "Checkpoint model specification mismatch:\n"
            + json.dumps(
                {"expected": asdict(spec), "found": checkpoint["spec"]},
                indent=2,
                sort_keys=True,
            )
        )
    _assert_resume_provenance_matches(checkpoint["provenance"], provenance)
    epoch = int(checkpoint["epoch"])
    if epoch < 0 or epoch >= cfg.epochs:
        raise RuntimeError(f"Checkpoint epoch {epoch} is outside configured epochs={cfg.epochs}")
    if not math.isfinite(float(checkpoint["last_loss"])):
        raise RuntimeError("Checkpoint last_loss is non-finite")
    _assert_nested_tensors_finite(checkpoint["model_state_dict"], label="model_state_dict")
    _assert_nested_tensors_finite(checkpoint["optimizer_state_dict"], label="optimizer_state_dict")

    persistent_state = checkpoint["persistent_state"]
    expected_betas = set(range(spec.num_betas))
    found_betas = {int(beta) for beta in persistent_state}
    if found_betas != expected_betas:
        raise RuntimeError(
            f"Persistent-chain beta indices mismatch: expected {sorted(expected_betas)}, "
            f"found {sorted(found_betas)}"
        )
    expected_shape = (cfg.batch_size, spec.D * spec.Q)
    for beta, tensor in persistent_state.items():
        if tensor.dtype != torch.uint8:
            raise RuntimeError(
                f"Persistent chain beta={beta} must use uint8 checkpoint encoding, "
                f"found {tensor.dtype}"
            )
        if tuple(tensor.shape) != expected_shape:
            raise RuntimeError(
                f"Persistent chain for beta={beta} has shape {tuple(tensor.shape)}, "
                f"expected {expected_shape}"
            )
        _assert_persistent_tensor_one_hot(tensor, beta=int(beta), D=spec.D, Q=spec.Q)


def _read_complete_metrics(metrics_path: Path, expected_epochs: int) -> list[dict[str, Any]]:
    if not metrics_path.is_file():
        raise RuntimeError(f"Metrics JSONL is missing: {metrics_path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(metrics_path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
            epoch = int(record["epoch"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid metrics JSONL at {metrics_path}:{line_number}") from exc
        if epoch != len(records):
            raise RuntimeError(
                f"Metrics epochs must be contiguous: expected {len(records)}, found {epoch}"
            )
        for key in ("loss_mean", "cd_loss_mean", "regularization_mean"):
            if key not in record or not math.isfinite(float(record[key])):
                raise RuntimeError(f"Metric {key!r} is missing or non-finite at epoch {epoch}")
        beta_values = torch.tensor(record.get("beta_values", []), dtype=torch.float64)
        _assert_beta_values_valid(beta_values)
        records.append(record)
    if len(records) != expected_epochs:
        raise RuntimeError(
            f"Metrics JSONL must contain {expected_epochs} epochs, found {len(records)}"
        )
    return records


def _assert_completed_result_valid(
    result_path: Path, cfg: PottsPCDConfig, provenance: Mapping[str, Any]
) -> None:
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read completed result: {result_path}") from exc
    required = {
        "dataset",
        "seed",
        "epochs",
        "sampling_strategy",
        "final_loss",
        "n_params",
        "checkpoint",
        "checkpoint_sha256",
        "metrics",
        "metrics_sha256",
        "spec",
        "provenance",
        "recovered_from_final_checkpoint",
    }
    missing = sorted(required - set(result))
    if missing:
        raise RuntimeError(f"Completed result is missing required fields: {missing}")
    expected_values = {
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "sampling_strategy": cfg.sampling_strategy,
        "checkpoint": f"checkpoint_epoch_{cfg.epochs - 1}.pth",
        "metrics": "metrics.jsonl",
    }
    mismatches = {
        key: {"expected": expected, "found": result.get(key)}
        for key, expected in expected_values.items()
        if result.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(
            "Completed result does not match configured run:\n"
            + json.dumps(mismatches, indent=2, sort_keys=True)
        )
    if not math.isfinite(float(result["final_loss"])) or int(result["n_params"]) <= 0:
        raise RuntimeError("Completed result has invalid final_loss or n_params")
    _assert_resume_provenance_matches(result["provenance"], provenance)

    out_dir = result_path.parent
    checkpoint_path = out_dir / result["checkpoint"]
    metrics_path = out_dir / result["metrics"]
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Completed checkpoint is missing: {checkpoint_path}")
    if _sha256(checkpoint_path) != result["checkpoint_sha256"]:
        raise RuntimeError(f"Completed checkpoint checksum mismatch: {checkpoint_path}")
    if _sha256(metrics_path) != result["metrics_sha256"]:
        raise RuntimeError(f"Completed metrics checksum mismatch: {metrics_path}")

    try:
        spec = PottsDCASpec(**result["spec"])
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Completed result has an invalid model specification") from exc
    if (
        spec.include_g_fields != cfg.include_g_fields
        or spec.include_g_couplings != cfg.include_g_couplings
    ):
        raise RuntimeError("Completed result model specification conflicts with configuration")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    _assert_checkpoint_payload_valid(checkpoint, cfg=cfg, spec=spec, provenance=provenance)
    if float(checkpoint["last_loss"]) != float(result["final_loss"]):
        raise RuntimeError("Completed result final_loss differs from its checkpoint")
    model = MultiBetaPottsDCA(spec)
    model.load_state_dict(checkpoint["model_state_dict"])
    _assert_model_state_valid(model)
    records = _read_complete_metrics(metrics_path, cfg.epochs)
    if float(records[-1]["loss_mean"]) != float(result["final_loss"]):
        raise RuntimeError("Completed result final_loss differs from final metrics epoch")


def _write_completed_result(
    *,
    result_path: Path,
    cfg: PottsPCDConfig,
    checkpoint_path: Path,
    metrics_path: Path,
    last_loss: float,
    n_params: int,
    spec: PottsDCASpec,
    provenance: Mapping[str, Any],
    elapsed_s: float,
    recovered: bool,
) -> None:
    _read_complete_metrics(metrics_path, cfg.epochs)
    result = {
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "sampling_strategy": cfg.sampling_strategy,
        "final_loss": last_loss,
        "n_params": n_params,
        "elapsed_s_this_process": elapsed_s,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "metrics": metrics_path.name,
        "metrics_sha256": _sha256(metrics_path),
        "spec": asdict(spec),
        "provenance": dict(provenance),
        "recovered_from_final_checkpoint": recovered,
    }
    _atomic_write_json(result_path, result)


def train(cfg: PottsPCDConfig, *, resume: bool = False) -> None:
    _validate_config(cfg)
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    with _exclusive_run_lock(out_dir):
        _train_locked(cfg, resume=resume, device=device, out_dir=out_dir)


def _train_locked(
    cfg: PottsPCDConfig, *, resume: bool, device: torch.device, out_dir: Path
) -> None:
    set_seeds(cfg.seed)
    result_path = out_dir / "result.json"
    config_path = out_dir / "config.json"
    metadata_path = out_dir / "run_metadata.json"
    metrics_path = out_dir / "metrics.jsonl"

    existing_entries = [
        path
        for path in out_dir.iterdir()
        if path.name not in {".gitkeep", _LOCK_FILENAME, _LAUNCHER_LOG_FILENAME}
    ]
    if config_path.exists():
        _assert_config_matches(config_path, cfg)
    elif existing_entries:
        raise RuntimeError(
            f"Output directory is non-empty but has no config.json: {out_dir}. "
            "Refusing to overwrite or mix runs."
        )

    provenance = _build_provenance(cfg, device)
    if metadata_path.exists():
        try:
            stored_provenance = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read existing run metadata: {metadata_path}") from exc
        _assert_resume_provenance_matches(stored_provenance, provenance)
        # Keep the original run timestamp/environment payload canonical after a
        # validated resume instead of replacing it with resume-process metadata.
        provenance = stored_provenance
    elif config_path.exists():
        raise RuntimeError(f"Existing run is missing run_metadata.json: {out_dir}")
    else:
        _atomic_write_json(config_path, asdict(cfg))
        _atomic_write_json(metadata_path, provenance)

    if result_path.exists():
        _assert_completed_result_valid(result_path, cfg, provenance)
        print(f"[SKIP] Completed result with matching configuration: {result_path}")
        return

    latest_checkpoint = _latest_checkpoint(out_dir)
    if resume and latest_checkpoint is None:
        raise RuntimeError(f"--resume requested but no checkpoint exists in {out_dir}")
    if not resume and (latest_checkpoint is not None or metrics_path.exists()):
        raise RuntimeError(
            f"Incomplete artifacts already exist in {out_dir}; use --resume after "
            "verifying the matching configuration"
        )

    train_loader, _test_loader, D, Q, num_betas = load_data(cfg)
    if len(train_loader) == 0:
        raise ValueError(
            "Training loader has zero complete batches; reduce batch_size or use "
            "count_weighted sampling"
        )
    print(f"D={D}, Q={Q}, num_betas={num_betas}")
    print(
        f"Train batches: {len(train_loader)}, batch_size: {cfg.batch_size}, "
        f"sampling={cfg.sampling_strategy}"
    )

    spec = PottsDCASpec(
        D=D,
        Q=Q,
        num_betas=num_betas,
        include_g_fields=cfg.include_g_fields,
        include_g_couplings=cfg.include_g_couplings,
    )
    model = MultiBetaPottsDCA(spec).to(device)
    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"Potts DCA params: {n_params:,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    _assert_model_state_valid(model)

    start_epoch = 0
    last_loss = float("nan")
    persistent: dict[int, torch.Tensor]
    if resume:
        assert latest_checkpoint is not None
        checkpoint = torch.load(latest_checkpoint, map_location=device, weights_only=True)
        _assert_checkpoint_payload_valid(checkpoint, cfg=cfg, spec=spec, provenance=provenance)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        _assert_model_state_valid(model)
        persistent = _decode_persistent_state(
            checkpoint["persistent_state"], D=D, Q=Q, device=device
        )
        start_epoch = int(checkpoint["epoch"]) + 1
        last_loss = float(checkpoint["last_loss"])
        _truncate_metrics_for_resume(metrics_path, start_epoch)
        _restore_rng_state(checkpoint["rng_state"], device)
        if start_epoch == cfg.epochs:
            _write_completed_result(
                result_path=result_path,
                cfg=cfg,
                checkpoint_path=latest_checkpoint,
                metrics_path=metrics_path,
                last_loss=last_loss,
                n_params=n_params,
                spec=spec,
                provenance=provenance,
                elapsed_s=0.0,
                recovered=True,
            )
            print(f"Recovered completed result from checkpoint: {latest_checkpoint}")
            return
        print(f"Resuming from {latest_checkpoint.name} at epoch {start_epoch + 1}")
    else:
        persistent = {
            beta_i: random_one_hot_sequences(
                cfg.batch_size,
                D,
                Q,
                device=device,
                dtype=torch.float32,
                flatten=True,
            )
            for beta_i in range(num_betas)
        }

    t0 = time.time()
    final_ckpt: Path | None = None
    for epoch_index in range(start_epoch, cfg.epochs):
        display_epoch = epoch_index + 1
        model.train()
        batch_losses: list[float] = []
        batch_cd_losses: list[float] = []
        batch_regularizers: list[float] = []

        for batch in train_loader:
            onehot = batch[0].to(device)
            beta_idx = batch[1].to(device).long()
            optimizer.zero_grad(set_to_none=True)

            total_loss = _mixed_beta_pcd_loss(
                model,
                onehot,
                beta_idx,
                persistent,
                cd_steps=cfg.cd_steps,
            )
            regularizer = cfg.l2_lambda * model.l2_regularization()
            loss = total_loss + regularizer
            _assert_losses_finite(
                cd_loss=total_loss,
                regularizer=regularizer,
                total_loss=loss,
            )
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().item()))
            batch_cd_losses.append(float(total_loss.detach().item()))
            batch_regularizers.append(float(regularizer.detach().item()))

        _assert_model_state_valid(model)
        last_loss = float(np.mean(batch_losses))
        elapsed = time.time() - t0
        metric = {
            "epoch": epoch_index,
            "display_epoch": display_epoch,
            "loss_mean": last_loss,
            "cd_loss_mean": float(np.mean(batch_cd_losses)),
            "regularization_mean": float(np.mean(batch_regularizers)),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "beta_values": [
                float(value) for value in model.betas(device=device).detach().cpu().tolist()
            ],
            "elapsed_s_this_process": elapsed,
        }
        _write_metric(metrics_path, metric)

        if display_epoch % cfg.log_interval == 0 or display_epoch == 1:
            print(
                f"Epoch {display_epoch:>6d}/{cfg.epochs} | loss={last_loss:.6f} | "
                f"elapsed={elapsed:.0f}s"
            )

        should_checkpoint = (
            display_epoch % cfg.checkpoint_interval == 0 or display_epoch == cfg.epochs
        )
        if should_checkpoint:
            final_ckpt = out_dir / f"checkpoint_epoch_{epoch_index}.pth"
            _atomic_torch_save(
                _checkpoint_payload(
                    epoch=epoch_index,
                    last_loss=last_loss,
                    model=model,
                    optimizer=optimizer,
                    persistent=persistent,
                    spec=spec,
                    cfg=cfg,
                    provenance=provenance,
                    device=device,
                ),
                final_ckpt,
            )

    if final_ckpt is None:
        raise RuntimeError("Training ended without producing a final checkpoint")

    _write_completed_result(
        result_path=result_path,
        cfg=cfg,
        checkpoint_path=final_ckpt,
        metrics_path=metrics_path,
        last_loss=last_loss,
        n_params=n_params,
        spec=spec,
        provenance=provenance,
        elapsed_s=time.time() - t0,
        recovered=False,
    )
    print(f"Training complete. Checkpoint: {final_ckpt}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Potts DCA with PCD")
    p.add_argument("--dataset", default="RAPT3")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split-json", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=65536)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cd-steps", type=int, default=2)
    p.add_argument("--l2-lambda", type=float, default=1e-3)
    p.add_argument("--include-g-fields", action="store_true", default=True)
    p.add_argument("--no-g-fields", dest="include_g_fields", action="store_false")
    g_couplings = p.add_mutually_exclusive_group(required=True)
    g_couplings.add_argument(
        "--include-g-couplings", dest="include_g_couplings", action="store_true"
    )
    g_couplings.add_argument("--no-g-couplings", dest="include_g_couplings", action="store_false")
    p.add_argument(
        "--sampling-strategy",
        choices=SAMPLING_STRATEGIES,
        required=True,
        help="legacy_uniform preserves the historical loader; count_weighted "
        "matches the production RBM read-count sampler",
    )
    p.add_argument("--log-interval", type=int, default=500)
    p.add_argument("--checkpoint-interval", type=int, default=5000)
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume the latest complete checkpoint after strict config/provenance validation",
    )
    return p


def main():
    args = _build_parser().parse_args()

    cfg = PottsPCDConfig(
        dataset=args.dataset,
        data_dir=args.data_dir,
        split_json=args.split_json,
        seed=args.seed,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        cd_steps=args.cd_steps,
        l2_lambda=args.l2_lambda,
        include_g_fields=args.include_g_fields,
        include_g_couplings=args.include_g_couplings,
        sampling_strategy=args.sampling_strategy,
        log_interval=args.log_interval,
        checkpoint_interval=args.checkpoint_interval,
        output_dir=args.output_dir,
    )
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
